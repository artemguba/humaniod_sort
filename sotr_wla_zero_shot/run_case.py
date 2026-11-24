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
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--mode', choices=['expert', 'policy'], required=True)
parser.add_argument('--reference', type=Path)
parser.add_argument('--duration', type=float, default=60.)
parser.add_argument('--port', type=int, default=8610)
args = parser.parse_args()
package = Path(__file__).resolve().parent
case = json.loads((package / 'case.json').read_text())
if not 3 <= args.duration <= 120:
    parser.error('Use 3..120 simulation seconds')
if not 1 <= args.chunk_steps <= 30:
    parser.error('Use 1..30 chunk-steps')
if args.mode == 'policy' and args.reference is None:
    parser.error('Policy requires a physically verified expert reference')
args.chunks = int(np.ceil(args.duration * 30 / args.chunk_steps))
reference = json.loads(args.reference.read_text()) if args.reference else None
if reference and not reference.get('reference_valid'):
    parser.error('Expert replay did not validate this physical case')
if not 1 <= args.chunks <= 1000 or not 1 <= args.chunk_steps <= 30:
    parser.error('Use 1..1000 chunks and 1..30 chunk-steps')
root = args.root.resolve()
out = args.output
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
    from trial_scene import build_scene
    built_scene = build_scene(scene / 'scene.usda', package / 'object.usda',
                              out / 'scene.usda', reference)
    if not context.open_stage(str(built_scene)):
        raise RuntimeError('Could not load scene.usda')
    for _ in range(30):
        app.update()
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    with np.load(package / case['recording'], allow_pickle=False) as data:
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
    objects = sim.create_rigid_body_view('/World/ZeroShotObject')
    if objects.count != 1:
        raise RuntimeError('Expected exactly one wooden block rigid body')
    trace = []
    trace_clock = {'elapsed': 0., 'last': -1.}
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
    waist_yaw = names.index('waist_yaw_joint')
    movable[waist_yaw] = True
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
    speed = np.full(len(names), 1., dtype=np.float32)
    for index, name in enumerate(names):
        if name.startswith(('L_', 'R_')):
            speed[index] = .8

    speed[waist_yaw] = .6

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
        # Move to the top of the hand envelope, then slightly towards the test object.
        direction = np.asarray(case['initial_object_position'][:2]) - position[:2]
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
        focus = np.asarray(case['initial_object_position'])
        focal = 18.
        if side is None and reference:
            from trial_scene import head_camera_view
            focus, focal = head_camera_view(list(eye), case['initial_object_position'],
                                            reference['goal_xyz_m'])
            print('HEAD_CAMERA_START_AND_GOAL_IN_VIEW focal_mm=', focal, flush=True)
        camera_world = Gf.Matrix4d().SetLookAt(
            eye, Gf.Vec3d(*focus), Gf.Vec3d(0, 0, 1)).GetInverse()
        path = '/World/Robot/' + mount + '/WLAControlCamera'
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(36.)
        cam.CreateVerticalApertureAttr(36. * 320 / 448)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.005, 20.))
        UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(camera_world * parent_world.GetInverse())
        product = rep.create.render_product(path, (448, 320))
        annotator = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu')
        annotator.attach(product)
        cameras.append((key, annotator, product))
        camera_placements.append({'camera': key, 'mount': mount, 'initial_eye_world': list(eye),
                                  'calibrated': False, 'focal_length_mm': focal, 'initial_look_at_world': list(map(float, focus))})
        print('CAMERA_PLACED', key, list(eye), flush=True)
    (out / 'camera_placements.json').write_text(json.dumps(camera_placements, indent=2), encoding='utf-8')

    lower_names = [f'{s}_{j}_joint' for s in ('left', 'right')
                   for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
    lower_names += ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']
    state = {'active': False, 'elapsed': 0., 'control_dt': 0., 'error': None}
    active_actions = None
    anchors = None

    # A fixed world camera is a diagnostic view, never a policy input.
    monitor_path = '/World/SOTRDiagnosticCamera'
    monitor_cam = UsdGeom.Camera.Define(stage, monitor_path)
    monitor_cam.CreateFocalLengthAttr(24.)
    monitor_cam.CreateHorizontalApertureAttr(36.)
    monitor_cam.CreateVerticalApertureAttr(36. * 720 / 1280)
    monitor_cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 30.))
    monitor_world = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(2.6, 1.65, 2.45), Gf.Vec3d(1.4, .15, 1.), Gf.Vec3d(0, 0, 1)).GetInverse()
    UsdGeom.Xformable(monitor_cam.GetPrim()).AddTransformOp().Set(monitor_world)
    monitor_product = rep.create.render_product(monitor_path, (1280, 720))
    monitor_rgb = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu')
    monitor_rgb.attach(monitor_product)
    black_frames = []

    def save_monitor(tag):
        pixels = np.asarray(monitor_rgb.get_data())
        if pixels.shape[:2] != (720, 1280):
            raise RuntimeError(f'Invalid external camera frame {pixels.shape}')
        Image.fromarray(np.ascontiguousarray(pixels[..., :3], dtype=np.uint8)).save(
            out / f'{tag}_external.jpg', quality=85)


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
            print('CAMERA_OK', key, f'black_fraction={black_fraction:.3f}', flush=True)
            if black_fraction > .85 and args.mode == 'policy':
                raise RuntimeError(f'{key} remains mostly obscured; see saved PNGs')
            obs['observation.images.' + key] = np.ascontiguousarray(rgb[..., ::-1])
        for side in ('left', 'right'):
            obs[f'observation.state.{side}_ee_6d'] = ee_in_base(base, physical[ee_indices[side]])
            obs[f'observation.state.{side}_fig6d'] = hand_state(q, limits, fingers[side])
        obs['observation.state.lower_body'] = np.array([q[names.index(n)] for n in lower_names], np.float32)
        gravity = rotation(base).T @ np.array([0., 0., -1.])
        # Root is physically fixed; angular velocity is zero.
        obs['observation.state.base_inertial'] = np.r_[gravity, [0., 0., 0.]].astype(np.float32)
        save_monitor(tag)
        return obs

    if args.mode == 'expert':
        with np.load(package / case['recording'], allow_pickle=False) as recording:
            replay_times = recording['time_s'].copy()
            replay_q = recording['q_rad'].copy()
            teacher_indices = [names.index(str(n)) for n in recording['joint_names']]
        expert_clock = {'elapsed': 0., 'control_dt': 0.}
        from oracle import advance_joint_teacher

    def trace_step(dt):
        trace_clock['elapsed'] += dt
        if trace_clock['elapsed'] - trace_clock['last'] < 1/30 - 1e-6:
            return
        trace_clock['last'] = trace_clock['elapsed']
        pose = objects.get_transforms()[0].copy()
        velocity = objects.get_velocities()[0].copy()
        measured = robot.get_dof_positions()[0].copy()
        if not (np.isfinite(pose).all() and np.isfinite(velocity).all() and np.isfinite(measured).all()):
            raise RuntimeError('Non-finite physical state')
        trace.append((trace_clock['elapsed'], pose, velocity, measured))

    def control_step(dt):
        if not state['active'] or state['error'] is not None:
            return
        try:
            trace_step(dt)
            if args.mode == 'expert':
                advance_joint_teacher(expert_clock, dt, q_target, replay_times, replay_q,
                                      teacher_indices, limits, speed, float(replay_times[-1]))
                robot.set_dof_position_targets(q_target, all_indices)
                state['elapsed'] += dt
                return
            state['elapsed'] += dt
            state['control_dt'] += dt
            if state['control_dt'] < 1 / 120 - 1e-6:
                return
            control_dt = state['control_dt']
            state['control_dt'] = 0.
            point = min(int(state['elapsed'] * 30), active_actions['action.left_ee_rpy'].shape[1] - 1)
            q = robot.get_dof_positions()[0].copy()
            if not np.isfinite(q).all():
                raise RuntimeError('Non-finite measured joint position')
            physical = transforms()
            base = physical[links.index('pelvis')]
            base_r = rotation(base)
            jacobians = robot.get_jacobians()[0]
            if jacobians.shape[0] != len(links) - 1 or jacobians.shape[2] != len(names):
                raise RuntimeError(f'Unexpected fixed-base Jacobian layout {jacobians.shape}')
            desired = q_target[0].copy()
            for side in ('left', 'right'):
                pose = physical[ee_indices[side]]
                base_pos, base_rot = bounded_ee_target(
                    active_actions[f'action.{side}_ee_rpy'][0, point], anchors[side])
                goal_pos = base[:3] + base_r @ base_pos
                goal_rot = base_r @ base_rot
                position_error = goal_pos - pose[:3]
                angular_error = Rotation.from_matrix(goal_rot @ rotation(pose).T).as_rotvec()
                jac = jacobians[ee_indices[side] - 1][:, arms[side]]
                delta = dls_delta(jac, position_error, angular_error)
                desired[arms[side]] = q[arms[side]] + np.clip(delta, -.12, .12)
                desired[fingers[side]] = hand_target(
                    active_actions[f'action.{side}_fig6d'][0, point], limits, fingers[side])
            lower_action = np.asarray(active_actions['action.lower_body'][0, point])
            if lower_action.shape != (15,) or not np.isfinite(lower_action).all():
                raise RuntimeError('Invalid waist action')
            desired[waist_yaw] = lower_action[12]
            for target_index, source_index, ratio in mimic:
                desired[target_index] = desired[source_index] * ratio
            desired[~movable] = q_hold[~movable]
            desired = np.clip(desired, limits[:, 0], limits[:, 1])
            q_target[0] += np.clip(desired - q_target[0], -speed * control_dt, speed * control_dt)
            q_target[0, ~movable] = q_hold[~movable]
            if not np.isfinite(q_target).all():
                raise RuntimeError('Non-finite joint target')
            robot.set_dof_position_targets(q_target, all_indices)
        except Exception:
            state['error'] = traceback.format_exc()

    subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(control_step)
    history = []
    if args.mode == 'expert':
        sample('initial')
        state.update(active=True, elapsed=0., control_dt=0., error=None)
        duration = float(replay_times[-1]) + 3.
        next_capture = 0.
        timeline.play()
        while app.is_running() and state['elapsed'] < duration:
            app.update()
            if state['error'] is not None:
                raise RuntimeError(state['error'])
            if state['elapsed'] >= next_capture:
                timeline.pause()
                for _ in range(2):
                    rep.orchestrator.step(rt_subframes=4, delta_time=0.)
                save_monitor(f'{int(next_capture):03d}_before')
                next_capture += 1.
                timeline.play()
        state['active'] = False
        timeline.pause()
        if state['elapsed'] < duration:
            raise RuntimeError('Expert replay interrupted')
    else:
        history = []
        for chunk in range(args.chunks):
            obs = sample(f'{chunk:03d}_before')
            observation_path = out / f'{chunk:03d}_observations.npz'
            prediction_path = out / f'{chunk:03d}_actions.npz'
            np.savez_compressed(observation_path, **obs)
            command = [str(root / 'envs/unifolm_wla/bin/python'), '-u',
                       str(Path(__file__).with_name('request_actions.py')), '--root', str(root),
                       '--observations', str(observation_path), '--output', str(prediction_path), '--port', str(args.port)]
            print('WBT_REQUEST', chunk, flush=True)
            with (out / f'{chunk:03d}_request.log').open('w', encoding='utf-8') as request_log:
                child = subprocess.Popen(command, stdout=request_log, stderr=subprocess.STDOUT)
                deadline = time.monotonic() + 650
                while child.poll() is None:
                    if not app.is_running() or time.monotonic() > deadline:
                        raise RuntimeError('Request interrupted or timed out')
                    app.update()
                    time.sleep(.01)
            request_text = (out / f'{chunk:03d}_request.log').read_text(encoding='utf-8')
            print(request_text[-8000:], flush=True)
            if child.returncode != 0:
                raise RuntimeError('Model request failed; see request log')
            child = None
            with np.load(prediction_path, allow_pickle=False) as predicted:
                active_actions = {k: predicted[k].copy() for k in predicted.files}
            anchors = {s: obs[f'observation.state.{s}_ee_6d'] for s in ('left', 'right')}
            if args.observe_only:
                print('OBSERVE_ONLY_COMPLETE: no predicted action applied', flush=True)
                break
            q_before = robot.get_dof_positions()[0].copy()
            state.update(active=True, elapsed=0., control_dt=0., error=None)
            duration = min(args.chunk_steps, active_actions['action.left_ee_rpy'].shape[1]) / 30
            timeline.play()
            print('CONTROL_CHUNK_STARTED', chunk, f'sim_seconds={duration:.3f}', flush=True)
            while app.is_running() and state['elapsed'] < duration:
                app.update()
                if state['error'] is not None:
                    raise RuntimeError(state['error'])
            state['active'] = False
            timeline.pause()
            if not app.is_running():
                break
            q_after = robot.get_dof_positions()[0].copy()
            if not np.isfinite(q_after).all():
                raise RuntimeError('Non-finite resulting robot state')
            history.append({'chunk': chunk, 'sim_seconds': state['elapsed'],
                            'max_joint_motion_rad': float(np.max(np.abs(q_after - q_before))),
                            'max_held_target_change_rad': float(np.max(np.abs(q_target[0, ~movable] - q_hold[~movable])))})
            np.savez_compressed(out / f'{chunk:03d}_joints.npz', joint_names=np.asarray(names),
                                before=q_before, after=q_after, target=q_target[0])
            (out / 'control_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
            print('CONTROL_CHUNK_COMPLETE', history[-1], flush=True)
    if app.is_running():
        sample('final')
    if args.mode == 'policy' and not args.observe_only and len(history) != args.chunks:
        raise RuntimeError('Evaluation interrupted before all chunks completed')
    from physical_metrics import write_result
    write_result(out, trace, args.mode, case, reference, complete=True)
    (out / 'completion.json').write_text(json.dumps({'complete': True, 'chunks': len(history), 'observe_only': args.observe_only}), encoding='utf-8')
    print('CONTROL_COMPLETE', out, flush=True)
except Exception:
    error_text = traceback.format_exc()
    print('ZERO_SHOT_RUN_FAILED\n' + error_text, flush=True)
    (out / 'error.txt').write_text(error_text, encoding='utf-8')
    from physical_metrics import write_result
    write_result(out, locals().get('trace', []), args.mode, case, reference,
                 complete=False, error=error_text)
    try:
        save_monitor('failure')
    except Exception:
        pass
    raise
finally:
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
    subscription = None
    app.close()
