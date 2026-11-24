"""Capture three real scene renders and robot state; never apply model actions.

The probe cameras look at the wheel. Their extrinsics are provisional, not
calibrated Unitree sensor extrinsics. Changes to the USD stage are not saved.
"""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--gpu", type=int, default=1)
args = parser.parse_args()
root = args.root.resolve()
out = root / "logs/wla_probe"
out.mkdir(parents=True, exist_ok=True)

from isaacsim import SimulationApp
app = SimulationApp({
    "headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu,
    "multi_gpu": False,
    "extra_args": ["--portable", "--portable-root", str(root / "runtime")],
})

try:
    import omni.usd
    import omni.timeline
    import omni.physics.tensors as tensors
    import omni.replicator.core as rep
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
    from PIL import Image
    from common import ee_in_base, dex1_proxy

    context = omni.usd.get_context()
    scene = root / "scene_and_example_trajectory"
    if not context.open_stage(str(scene / "scene.usda")):
        raise RuntimeError("Could not open scene.usda")
    for _ in range(30):
        app.update()
    stage = context.get_stage()

    # The same measured initial pose already used by the working replay.
    with np.load(scene / "recording/replay.npz", allow_pickle=False) as recording:
        initial = dict(zip(recording["joint_names"].tolist(), recording["initial_q_rad"]))
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in initial:
            degrees = float(np.rad2deg(initial[prim.GetName()]))
            state = PhysxSchema.JointStateAPI.Apply(prim, "angular")
            state.CreatePositionAttr(degrees)
            state.CreateVelocityAttr(0.0)
            UsdPhysics.DriveAPI.Apply(prim, "angular").CreateTargetPositionAttr(degrees)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(8):
        app.update()
    sim = tensors.create_simulation_view("numpy", stage_id=context.get_stage_id())
    robot = sim.create_articulation_view("/World/Robot/root_joint")
    if robot.count != 1:
        raise RuntimeError(f"Expected one robot, got {robot.count}")
    names = list(robot.shared_metatype.dof_names)
    links = list(robot.shared_metatype.link_names)
    q_all = robot.get_dof_positions().copy()
    robot.set_dof_position_targets(q_all, np.array([0], dtype=np.int32))
    timeline.pause()
    q = q_all[0].copy()
    limits = robot.get_dof_limits()[0].copy()
    transforms = robot.get_link_transforms()[0].copy()

    def body(name):
        if name not in links:
            raise RuntimeError(f"Missing link {name}; available: {links}")
        return transforms[links.index(name)]

    def matrix(transform):
        x, y, z, qx, qy, qz, qw = map(float, transform)
        result = Gf.Matrix4d(1.0)
        result.SetRotate(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
        result.SetTranslateOnly(Gf.Vec3d(x, y, z))
        return result

    # Diagnostic views, all linked to actual camera mounting bodies.
    mounts = [
        ("head_bgr", "d435_link", (0.06, 0.0, 0.02)),
        ("left_wrist_bgr", "left_hand_camera_base_link", (0.035, 0.0, 0.025)),
        ("right_wrist_bgr", "right_hand_camera_base_link", (0.035, 0.0, 0.025)),
    ]
    target = Gf.Vec3d(1.375284, 0.309738, 0.951970)
    cameras = []
    for key, mount, offset in mounts:
        parent_matrix = matrix(body(mount))
        eye = parent_matrix.Transform(Gf.Vec3d(*offset))
        world_matrix = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
        path = f"/World/Robot/{mount}/WLAProbeCamera"
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateFocalLengthAttr(18.0)
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(36.0 * 320 / 448)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 20.0))
        UsdGeom.Xformable(camera.GetPrim()).AddTransformOp().Set(
            world_matrix * parent_matrix.GetInverse())
        product = rep.create.render_product(path, (448, 320))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb.attach(product)
        cameras.append((key, rgb, product))

    for _ in range(4):
        rep.orchestrator.step(rt_subframes=4, delta_time=0.0)

    payload = {}
    for key, annotator, product in cameras:
        rgba = np.asarray(annotator.get_data())
        if rgba.ndim != 3 or rgba.shape[:2] != (320, 448) or rgba.shape[2] < 3:
            raise RuntimeError(f"Invalid camera frame {key}: {rgba.shape}")
        rgb = np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)
        if int(rgb.max()) == 0:
            raise RuntimeError(f"Black image from {key}; inspect rendering before inference")
        Image.fromarray(rgb).save(out / f"{key.removesuffix('_bgr')}.png")
        payload[key] = np.ascontiguousarray(rgb[..., ::-1])
        print(f"CAMERA_OK {key} {rgb.shape} mean={rgb.mean():.1f} std={rgb.std():.1f}", flush=True)

    base = body("pelvis")
    payload["left_ee_6d"] = ee_in_base(base, body("left_hand_base_link"))
    payload["right_ee_6d"] = ee_in_base(base, body("right_hand_base_link"))
    leg = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    lower_names = [f"{s}_{j}_joint" for s in ("left", "right") for j in leg]
    lower_names += ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    payload["lower_body"] = np.asarray([q[names.index(n)] for n in lower_names], dtype=np.float32)
    payload["left_gripper"] = dex1_proxy(q, limits, names, "L")
    payload["right_gripper"] = dex1_proxy(q, limits, names, "R")
    payload["joint_names"] = np.asarray(names)
    payload["joint_positions_rad"] = q
    payload["joint_limits_rad"] = limits
    np.savez_compressed(out / "observations.npz", **payload)
    try:
        jacobian_shape = list(robot.get_jacobians().shape)
    except Exception as error:
        jacobian_shape = None
        print("JACOBIAN_DIAGNOSTIC", repr(error), flush=True)
    metadata = {
        "purpose": "observation and Dex1 protocol probe; no model actions applied",
        "camera_extrinsics": "provisional wheel-facing views, not sensor calibration",
        "gripper_state": "scalar Inspire closure proxy, not an Inspire control adapter",
        "base_link": "pelvis", "ee_links": ["left_hand_base_link", "right_hand_base_link"],
        "tensor_quaternion_order": "xyzw", "link_names": links,
        "jacobian_shape": jacobian_shape,
        "fixed_base": bool(robot.shared_metatype.fixed_base),
    }
    (out / "capture_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("OBSERVATIONS_READY", out / "observations.npz", flush=True)
finally:
    app.close()
