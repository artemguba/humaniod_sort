"""Bounded fixed-base simulation control with WLA EE poses and Inspire hands.

Virtual wrist cameras are moved outside their own hand geometry. These views
are provisional; this adapter does not establish sensor calibration or task
success. Inference pauses simulation time, so wall time is not real time.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from math_utils import (ARM_SUFFIXES, bounded_ee_target, dls_delta, ee_in_base,
                        finger_indices, hand_state, hand_target, rotation)

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--gpu', type=int, default=1)
parser.add_argument('--gui', action='store_true')
parser.add_argument('--chunks', type=int, default=5)
parser.add_argument('--chunk-steps', type=int, default=15)
parser.add_argument('--observe-only', action='store_true')
parser.add_argument('--data', type=Path)
parser.add_argument('--end-time', type=float)
parser.add_argument('--hold-seconds', type=float, default=2.)
parser.add_argument('--max-frames', type=int)
args = parser.parse_args()
if not 1 <= args.chunks <= 20 or not 1 <= args.chunk_steps <= 30:
    parser.error('Use 1..20 chunks and 1..30 chunk-steps')
root = args.root.resolve()
out = args.data or (root / 'datasets/wheel_v1')
if (out / 'metadata.json').exists() and json.loads((out / 'metadata.json').read_text()).get('complete'):
    raise RuntimeError('Capture already complete; choose a new --data directory to recapture')
out.mkdir(parents=True, exist_ok=True)

from isaacsim import SimulationApp
app = SimulationApp({
    'headless': not args.gui, 'active_gpu': args.gpu, 'physics_gpu': args.gpu,
    'multi_gpu': False,
    'extra_args': ['--portable', '--portable-root', str(root / 'runtime')],
})
child = None
subscription = None
try:
    import omni.usd
    import omni.timeline
    import omni.physics.tensors as tensors
    import omni.replicator.core as rep
    import omni.physx
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    from PIL import Image
    from isaacsim.core.utils.viewports import set_camera_view

    scene = root / 'scene_and_example_trajectory'
    context = omni.usd.get_context()
    if not context.open_stage(str(scene / 'scene.usda')):
        raise RuntimeError('Could not load scene.usda')
    for _ in range(30):
        app.update()
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    with np.load(scene / 'recording/replay.npz', allow_pickle=False) as data:
        initial = dict(zip(data['joint_names'].tolist(), data['initial_q_rad']))
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in initial:
            degrees = float(np.rad2deg(initial[prim.GetName()]))
            state = PhysxSchema.JointStateAPI.Apply(prim, 'angular')
            state.CreatePositionAttr(degrees)
            state.CreateVelocityAttr(0.)
            UsdPhysics.DriveAPI.Apply(prim, 'angular').CreateTargetPositionAttr(degrees)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(8):
        app.update()
    sim = tensors.create_simulation_view('numpy', stage_id=context.get_stage_id())
    robot = sim.create_articulation_view('/World/Robot/root_joint')
    if robot.count != 1 or not robot.shared_metatype.fixed_base:
        raise RuntimeError('This adapter requires the single fixed-base G1 scene')
    names = list(robot.shared_metatype.dof_names)
    links = list(robot.shared_metatype.link_names)
    limits = robot.get_dof_limits()[0].copy()
    q_target = robot.get_dof_positions().copy()
    q_hold = q_target[0].copy()
    all_indices = np.array([0], dtype=np.int32)
    robot.set_dof_position_targets(q_target, all_indices)
    timeline.pause()
    set_camera_view(eye=np.array([2.6, 1.65, 2.45]), target=np.array([1.4, .15, 1.0]))

    arms = {s: np.array([names.index(f'{s}_{suffix}') for suffix in ARM_SUFFIXES])
            for s in ('left', 'right')}
    fingers = {s: finger_indices(names, prefix) for s, prefix in (('left', 'L'), ('right', 'R'))}
    ee_indices = {s: links.index(s + '_hand_base_link') for s in ('left', 'right')}
    movable = np.zeros(len(names), dtype=bool)
    for indices in list(arms.values()) + list(fingers.values()):
        movable[indices] = True
    mimic = []
    for prefix in ('L', 'R'):
        for finger in ('index', 'middle', 'ring', 'pinky'):
            mimic.append((names.index(f'{prefix}_{finger}_intermediate_joint'),
                          names.index(f'{prefix}_{finger}_proximal_joint'), 1.))
        for part, ratio in (('intermediate', 1.5), ('distal', 2.4)):
            mimic.append((names.index(f'{prefix}_thumb_{part}_joint'),
                          names.index(f'{prefix}_thumb_proximal_pitch_joint'), ratio))
    for target_index, source_index, ratio in mimic:
        movable[target_index] = True
    speed = np.full(len(names), .5, dtype=np.float32)
    for index, name in enumerate(names):
        if name.startswith(('L_', 'R_')):
            speed[index] = .6

    def transforms():
        return robot.get_link_transforms()[0].copy()

    def matrix(pose):
        x, y, z, qx, qy, qz, qw = map(float, pose)
        value = Gf.Matrix4d(1.)
        value.SetRotate(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
        value.SetTranslateOnly(Gf.Vec3d(x, y, z))
        return value

    physical = transforms()
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                  [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])

    def outside_hand_eye(side, mount):
        # A world-space envelope of the enclosure, palm and fingers avoids
        # placing the optical centre inside meshes (seen in the first probe).
        prefix = 'L_' if side == 'left' else 'R_'
        included = [n for n in links if n.startswith(prefix)]
        included += [mount, side + '_hand_base_link', side + '_wrist_yaw_link']
        corners = []
        for name in included:
            prim = stage.GetPrimAtPath('/World/Robot/' + name)
            box = bbox_cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
            if box.IsEmpty():
                continue
            low, high = box.GetMin(), box.GetMax()
            world = matrix(physical[links.index(name)])
            for x in (low[0], high[0]):
                for y in (low[1], high[1]):
                    for z in (low[2], high[2]):
                        corners.append(world.Transform(Gf.Vec3d(x, y, z)))
        if not corners:
            raise RuntimeError('Cannot determine hand bounds for ' + side)
        points = np.asarray([list(p) for p in corners])
        position = physical[links.index(mount), :3].astype(float).copy()
        # Move to the top of the hand envelope, then slightly towards the wheel.
        direction = np.array([1.375284, .309738]) - position[:2]
        position[:2] += .04 * direction / max(np.linalg.norm(direction), 1e-9)
        position[2] = points[:, 2].max() + .06
        return Gf.Vec3d(*position)

    cameras = []
    camera_placements = []
    for key, mount, side in (
        ('cam_left_high', 'd435_link', None),
        ('cam_left_wrist', 'left_hand_camera_base_link', 'left'),
        ('cam_right_wrist', 'right_hand_camera_base_link', 'right'),
    ):
        parent_world = matrix(physical[links.index(mount)])
        eye = (parent_world.Transform(Gf.Vec3d(.06, 0, .02))
               if side is None else outside_hand_eye(side, mount))
        camera_world = Gf.Matrix4d().SetLookAt(
            eye, Gf.Vec3d(1.375284, .309738, .951970), Gf.Vec3d(0, 0, 1)).GetInverse()
        path = '/World/Robot/' + mount + '/WLAControlCamera'
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr(18.)
        cam.CreateHorizontalApertureAttr(36.)
        cam.CreateVerticalApertureAttr(36. * 320 / 448)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.005, 20.))
        UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(camera_world * parent_world.GetInverse())
        product = rep.create.render_product(path, (448, 320))
        annotator = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu')
        annotator.attach(product)
        cameras.append((key, annotator, product))
        camera_placements.append({'camera': key, 'mount': mount, 'initial_eye_world': list(eye),
                                  'calibrated': False})
        print('CAMERA_PLACED', key, list(eye), flush=True)
    (out / 'camera_placements.json').write_text(json.dumps(camera_placements, indent=2), encoding='utf-8')

    lower_names = [f'{s}_{j}_joint' for s in ('left', 'right')
                   for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
    lower_names += ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']
    state = {'active': False, 'elapsed': 0., 'control_dt': 0., 'error': None}
    active_actions = None
    anchors = None

    def sample(tag):
        timeline.pause()
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=4, delta_time=0.)
        physical = transforms()
        base = physical[links.index('pelvis')]
        q = robot.get_dof_positions()[0].copy()
        obs = {}
        for key, annotator, product in cameras:
            frame = np.asarray(annotator.get_data())
            if frame.ndim != 3 or frame.shape[:2] != (320, 448):
                raise RuntimeError(f'Invalid frame {key}: {frame.shape}')
            rgb = np.ascontiguousarray(frame[..., :3], dtype=np.uint8)
            black_fraction = float(np.mean(np.max(rgb, axis=2) < 3))
            Image.fromarray(rgb).save(out / f'{tag}_{key}.png')
            if record_index % 60 == 0:
                print('CAMERA_OK', key, f'black_fraction={black_fraction:.3f}', flush=True)
            if black_fraction > .85:
                raise RuntimeError(f'{key} remains mostly obscured; see saved PNGs')
            obs['observation.images.' + key] = np.ascontiguousarray(rgb[..., ::-1])
        for side in ('left', 'right'):
            obs[f'observation.state.{side}_ee_6d'] = ee_in_base(base, physical[ee_indices[side]])
            obs[f'observation.state.{side}_fig6d'] = hand_state(q, limits, fingers[side])
        obs['observation.state.lower_body'] = np.array([q[names.index(n)] for n in lower_names], np.float32)
        gravity = rotation(base).T @ np.array([0., 0., -1.])
        # Root is physically fixed; angular velocity is zero.
        obs['observation.state.base_inertial'] = np.r_[gravity, [0., 0., 0.]].astype(np.float32)
        return obs

    from fk import JointFK
    from features import observation_state
    import hashlib

    with np.load(scene / 'recording/replay.npz', allow_pickle=False) as replay:
        replay_times = replay['time_s'].astype(float)
        replay_q = replay['q_rad'].copy()
        replay_names = replay['joint_names'].tolist()
    teacher_indices = [names.index(n) for n in replay_names]
    fk = JointFK(stage, 'pelvis', physical[links.index('pelvis')])
    check = fk.solve(names, robot.get_dof_positions()[0])
    fk_error = max(np.linalg.norm(check[n][:3] - physical[links.index(n), :3])
                   for n in ('left_hand_base_link', 'right_hand_base_link'))
    fk_angle_error = max((Rotation.from_quat(check[n][3:]) *
                          Rotation.from_quat(physical[links.index(n), 3:]).inv()).magnitude()
                         for n in ('left_hand_base_link', 'right_hand_base_link'))
    if fk_error > 2e-4 or fk_angle_error > 5e-4:
        raise RuntimeError(f'FK disagrees with physics: {fk_error} metres, {fk_angle_error} rad')
    print('FK_VALIDATED max_position_error_m=', fk_error, 'max_angle_error_rad=', fk_angle_error, flush=True)

    end_time = replay_times[-1] if args.end_time is None else min(args.end_time, replay_times[-1])
    if end_time < 0 or args.hold_seconds < 0:
        raise ValueError('Capture end and hold duration must be nonnegative')
    count = int(np.floor((end_time + args.hold_seconds) * 30 + 1e-4)) + 1
    if args.max_frames is not None:
        count = min(count, args.max_frames)
    if count < 60:
        raise ValueError('Capture must contain at least 60 frames')
    (out / 'frames').mkdir(exist_ok=True)
    metadata = {
        'version': 1, 'complete': False, 'task': 'Grasp the steering wheel with both hands.',
        'fps': 30, 'image_size': [320, 448], 'source': 'physics replay of recording/replay.npz',
        'replay_end_s': float(end_time), 'terminal_hold_s': args.hold_seconds,
        'source_sha256': hashlib.sha256((scene / 'recording/replay.npz').read_bytes()).hexdigest(),
        'action_source': 'FK of rate-limited expert joint targets; future SE3 relative to measured current EE',
        'waist_control': True, 'legs_control': False,
        'camera_placements': camera_placements, 'independent_validation_episodes': 0,
    }
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    clock = {'elapsed': 0., 'control_dt': 0., 'error': None}
    speeds = np.array([.8 if n.startswith(('L_', 'R_')) else
                       .6 if n == 'waist_yaw_joint' else 1. for n in names])

    def teacher_step(dt):
        try:
            clock['elapsed'] += dt
            clock['control_dt'] += dt
            if clock['control_dt'] < 1 / 120 - 1e-6:
                return
            index = max(0, min(np.searchsorted(replay_times, min(clock['elapsed'], end_time), side='right') - 1,
                               len(replay_times) - 1))
            desired = q_target.copy()
            desired[0, teacher_indices] = replay_q[index]
            np.clip(desired[0], limits[:, 0], limits[:, 1], out=desired[0])
            q_target[0] += np.clip(desired[0] - q_target[0],
                                   -speeds * clock['control_dt'], speeds * clock['control_dt'])
            robot.set_dof_position_targets(q_target, all_indices)
            clock['control_dt'] = 0.
        except Exception:
            clock['error'] = traceback.format_exc()

    subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(teacher_step)
    rows = {k: [] for k in ('time_s', 'state', 'joint_positions', 'joint_targets',
                             'target_left_ee', 'target_right_ee',
                             'target_left_hand', 'target_right_hand', 'target_waist')}
    for record_index in range(count):
        deadline = record_index / 30
        if record_index:
            timeline.play()
            while app.is_running() and clock['elapsed'] < deadline - 1e-6:
                app.update()
                if clock['error']:
                    raise RuntimeError(clock['error'])
            timeline.pause()
        if not app.is_running():
            raise RuntimeError('Capture interrupted')
        if abs(clock['elapsed'] - deadline) > 2e-4:
            raise RuntimeError(f'Capture clock is not 30 Hz: actual={clock["elapsed"]} target={deadline}')
        obs = sample(f'frames/{record_index:06d}')
        # Recompute command poses from expert targets, never from predicted WLA actions.
        command_poses = fk.solve(names, q_target[0])
        base_pose = command_poses['pelvis']
        rows['time_s'].append(clock['elapsed'])
        rows['state'].append(observation_state(obs))
        rows['joint_positions'].append(robot.get_dof_positions()[0].copy())
        rows['joint_targets'].append(q_target[0].copy())
        for side in ('left', 'right'):
            rows['target_' + side + '_ee'].append(
                ee_in_base(base_pose, command_poses[side + '_hand_base_link']))
            rows['target_' + side + '_hand'].append(hand_state(q_target[0], limits, fingers[side]))
        rows['target_waist'].append(np.array([q_target[0, names.index(n)]
                                             for n in lower_names[-3:]], np.float32))
        if record_index % 60 == 0 or record_index == count - 1:
            print(f'TEACHER_CAPTURE frame={record_index+1}/{count} sim_s={clock["elapsed"]:.3f}', flush=True)
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    np.savez_compressed(out / 'samples.npz', joint_names=np.asarray(names), **arrays)
    metadata.update(complete=True, frames=count, duration_s=float(arrays['time_s'][-1]))
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('TEACHER_CAPTURE_COMPLETE', out, flush=True)
finally:
    subscription = None
    app.close()
