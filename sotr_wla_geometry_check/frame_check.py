"""One bounded Isaac-only test of camera placement, frames, and +/- sign handling."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from fk import JointFK
from math_utils import ARM_SUFFIXES, ee_in_base, rotation, dls_delta
from probe_math import (pose_matrix, relative_camera, project_point, image_metrics,
                        eye_bbox_candidates, check_official_pose_math)

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--gpu', type=int, default=1)
parser.add_argument('--gui', action='store_true')
parser.add_argument('--compare-compact', action='store_true')
args = parser.parse_args()
root, source, out = args.root.resolve(), args.source.resolve(), args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
report = {'complete': False, 'model_loaded': False, 'training': False,
          'compact_comparison_requested':args.compare_compact,
          'source_run': str(source), 'simulation_gpu': args.gpu,
          'hardware_camera_and_TCP_calibration': 'not supplied; factory correspondence is not established',
          'axes': {'robot_base': 'x forward, y left, z up',
                   'USD_camera': 'x right, y up, -z optical forward',
                   'CV_camera': 'x right, y down, z optical forward',
                   'hand_axes_colors': 'red +X, green +Y, blue +Z',
                   'camera_axes_colors': 'red right, green down, blue optical forward'},
          'snapshots': [], 'ik_tests': []}
installed_math = root/'sotr_wla_zero_shot/math_utils.py'
local_math = Path(__file__).with_name('math_utils.py')
report['math_source'] = {'installed_path': str(installed_math),
                        'installed_sha256': hashlib.sha256(installed_math.read_bytes()).hexdigest(),
                        'diagnostic_sha256': hashlib.sha256(local_math.read_bytes()).hexdigest()}
if report['math_source']['installed_sha256'] != report['math_source']['diagnostic_sha256']:
    raise RuntimeError('Installed controller math differs from this diagnostic package')
initial = np.load(source / 'policy_01/000_joints.npz', allow_pickle=False)
source_names = initial['joint_names'].tolist()
initial_q = initial['before'].copy()
camera_metadata = json.loads((source / 'policy_01/camera_placements.json').read_text())
reference = json.loads((source / 'expert/result.json').read_text())
case = json.loads((source / 'case.json').read_text())
sys.path.insert(0, str(root / 'sotr_wla_zero_shot'))
from trial_scene import build_scene

from isaacsim import SimulationApp
app = SimulationApp({'headless': not args.gui, 'active_gpu': args.gpu, 'physics_gpu': args.gpu,
                     'multi_gpu': False,
                     'extra_args': ['--portable', '--portable-root', str(root / 'runtime')]})
subscription = None
try:
    import omni.usd
    import omni.timeline
    import omni.physx
    import omni.physics.tensors as tensors
    import omni.replicator.core as rep
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf
    from PIL import Image

    def gf(matrix):
        return Gf.Matrix4d(*np.asarray(matrix).T.reshape(-1).tolist())

    context = omni.usd.get_context()
    scene = build_scene(root / 'scene_and_example_trajectory/scene.usda',
                        root / 'sotr_wla_zero_shot/object.usda', out / 'scene.usda', reference)
    if not context.open_stage(str(scene)):
        raise RuntimeError('Cannot open the diagnostic scene wrapper')
    for _ in range(30):
        app.update()
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    q_by_name = dict(zip(source_names, initial_q))
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in q_by_name:
            angle = float(np.rad2deg(q_by_name[prim.GetName()]))
            state_api = PhysxSchema.JointStateAPI.Apply(prim, 'angular')
            state_api.CreatePositionAttr(angle)
            state_api.CreateVelocityAttr(0.)
            UsdPhysics.DriveAPI.Apply(prim, 'angular').CreateTargetPositionAttr(angle)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(8):
        app.update()
    simulation = tensors.create_simulation_view('numpy', stage_id=context.get_stage_id())
    robot = simulation.create_articulation_view('/World/Robot/root_joint')
    if robot.count != 1 or not robot.shared_metatype.fixed_base:
        raise RuntimeError('Expected one fixed-base G1')
    names, links = list(robot.shared_metatype.dof_names), list(robot.shared_metatype.link_names)
    if set(names) != set(source_names):
        raise ValueError('Recorded joint names differ from the installed robot')
    remap = [source_names.index(n) for n in names]
    initial_q = initial_q[remap]
    ids = np.array([0], np.int32)
    physical = robot.get_link_transforms()[0].copy()
    base_pose = physical[links.index('pelvis')].copy()
    fk = JointFK(stage, 'pelvis', base_pose)
    solved = fk.solve(names, robot.get_dof_positions()[0])
    live_errors = []
    for name, actual in zip(links, physical):
        expected = solved[name]
        live_errors.append({'link': name,
                            'position_error_m': float(np.linalg.norm(actual[:3]-expected[:3])),
                            'rotation_error_rad': float(Rotation.from_matrix(
                                rotation(actual) @ rotation(expected).T).magnitude())})
    report['live_FK_vs_PhysX'] = {'links': live_errors,
        'max_position_error_m': max(x['position_error_m'] for x in live_errors),
        'max_rotation_error_rad': max(x['rotation_error_rad'] for x in live_errors)}
    report['live_FK_vs_PhysX']['passed'] = (
        report['live_FK_vs_PhysX']['max_position_error_m'] < .001 and
        report['live_FK_vs_PhysX']['max_rotation_error_rad'] < .01)
    report['base_pose_xyz_xyzw'] = base_pose.tolist()
    report['official_pose_math'] = check_official_pose_math(root / 'unifolm-wla', base_pose,
        {s: physical[links.index(s+'_hand_base_link')] for s in ['left','right']}, ee_in_base)
    initial_poses = fk.solve(names, initial_q)
    report['candidate_hand_frames'] = {}
    for side in ['left','right']:
        wrist, hand = side+'_wrist_yaw_link', side+'_hand_base_link'
        report['candidate_hand_frames'][side] = {
            'adapter_EE_link': hand, 'wrist_to_adapter_EE_matrix': (
                np.linalg.inv(pose_matrix(initial_poses[wrist])) @ pose_matrix(initial_poses[hand])).tolist(),
            'factory_TCP_link_or_transform': 'not supplied to this diagnostic'}
    print('LIVE_FRAME_CHECK', report['live_FK_vs_PhysX']['passed'],
          report['live_FK_vs_PhysX']['max_position_error_m'], flush=True)

    # Verify actual movement signs through the same Jacobian rows and IK math.
    limits = robot.get_dof_limits()[0].copy()
    if np.any(initial_q < limits[:,0]-.02) or np.any(initial_q > limits[:,1]+.02):
        raise ValueError('Saved initial joints are outside the installed robot limits')
    initial_q = np.clip(initial_q, limits[:,0], limits[:,1])
    for side in ['left','right']:
        arm = np.array([names.index(side+'_'+suffix) for suffix in ARM_SUFFIXES])
        ee_index = links.index(side+'_hand_base_link')
        for axis in range(3):
            q_target = initial_q[None].copy()
            robot.set_dof_positions(q_target, ids)
            robot.set_dof_velocities(np.zeros_like(q_target), ids)
            robot.set_dof_position_targets(q_target, ids)
            timeline.play()
            for _ in range(4):
                app.update()
            timeline.pause()
            poses_before = robot.get_link_transforms()[0].copy()
            before = ee_in_base(poses_before[links.index('pelvis')], poses_before[ee_index])
            base_r = rotation(poses_before[links.index('pelvis')])
            delta = np.eye(3)[axis] * .02
            goal = poses_before[ee_index,:3] + base_r @ delta
            orientation = rotation(poses_before[ee_index])
            clock = {'elapsed': 0., 'control_dt': 0., 'error': None}

            def move_step(dt):
                try:
                    clock['elapsed'] += dt
                    clock['control_dt'] += dt
                    if clock['control_dt'] < 1/120 - 1e-6:
                        return
                    dt_control = clock['control_dt']; clock['control_dt'] = 0.
                    q = robot.get_dof_positions()[0].copy()
                    poses = robot.get_link_transforms()[0].copy()
                    jac = robot.get_jacobians()[0]
                    if jac.shape != (len(links)-1,6,len(names)):
                        raise ValueError('Unexpected fixed-base Jacobian shape')
                    position_error = goal-poses[ee_index,:3]
                    orientation_error = Rotation.from_matrix(orientation @ rotation(poses[ee_index]).T).as_rotvec()
                    dq = dls_delta(jac[ee_index-1][:,arm], position_error, orientation_error)
                    desired = initial_q.copy()
                    desired[arm] = q[arm] + np.clip(dq, -.12, .12)
                    desired = np.clip(desired, limits[:,0], limits[:,1])
                    q_target[0] += np.clip(desired-q_target[0], -dt_control, dt_control)
                    robot.set_dof_position_targets(q_target, ids)
                except Exception:
                    clock['error'] = traceback.format_exc()

            subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(move_step)
            timeline.play()
            while app.is_running() and clock['elapsed'] < .8:
                app.update()
                if clock['error']:
                    raise RuntimeError(clock['error'])
            timeline.pause()
            subscription = None
            if clock['elapsed'] < .8:
                raise RuntimeError('Coordinate check interrupted')
            after_poses = robot.get_link_transforms()[0].copy()
            after = ee_in_base(after_poses[links.index('pelvis')], after_poses[ee_index])
            measured = after[:3]-before[:3]
            item = {'side': side, 'axis_in_robot_base': 'XYZ'[axis],
                    'requested_delta_m': delta.tolist(), 'measured_delta_m': measured.tolist(),
                    'endpoint_error_m': float(np.linalg.norm(measured-delta)),
                    'positive_direction_correct': bool(measured[axis] > .005)}
            item['passed'] = item['positive_direction_correct'] and item['endpoint_error_m'] < .005
            report['ik_tests'].append(item)
            print('IK_AXIS_TEST', json.dumps(item), flush=True)

    # Stop physics before rendering exact saved joint snapshots. The scene and
    # all source logs are read-only; every override is in this stage session.
    timeline.stop()
    for _ in range(4):
        app.update()
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
        elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
    robot = None
    simulation = None
    cache = UsdGeom.XformCache()
    bounds = {}
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                           [UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
    link_ops, parents = {}, {}
    for link in links:
        prim = stage.GetPrimAtPath('/World/Robot/'+link)
        box = bbox.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if not box.IsEmpty():
            low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
            if np.isfinite(low).all() and np.isfinite(high).all():
                bounds[link] = (low, high)
        parents[link] = np.asarray(cache.GetLocalToWorldTransform(prim.GetParent())).T
        xf = UsdGeom.Xformable(prim); xf.ClearXformOpOrder(); xf.SetResetXformStack(False)
        link_ops[link] = xf.AddTransformOp(opSuffix='geometryCheck')
    object_prim = stage.GetPrimAtPath('/World/ZeroShotObject')
    object_parent = np.asarray(cache.GetLocalToWorldTransform(object_prim.GetParent())).T
    object_xf = UsdGeom.Xformable(object_prim); object_xf.ClearXformOpOrder()
    object_op = object_xf.AddTransformOp(opSuffix='geometryCheck')
    mesh_visibility = [(p, p.GetAttribute('visibility').Get() or 'inherited') for p in stage.Traverse()
                       if str(p.GetPath()).startswith('/World/Robot/') and p.IsA(UsdGeom.Gprim)]
    cameras = []
    render_camera_metadata = list(camera_metadata)
    if args.compare_compact:
        from camera_rig import compact_wrist_eye,rig_signature,RIG_ID
        current_case = json.loads((root/'sotr_wla_zero_shot/case.json').read_text())
        for key in ['object','recording','initial_object_position']:
            if current_case[key] != case[key]:
                raise ValueError('Recorded scene differs from current camera case: '+key)
        for item in camera_metadata:
            if item['camera'] not in ['cam_left_wrist','cam_right_wrist']:
                continue
            eye,placement = compact_wrist_eye(pose_matrix(initial_poses[item['mount']]),
                                               case['initial_object_position'],bounds[item['mount']])
            corrected = dict(item,camera=item['camera']+'_compact',
                             source_camera=item['camera'],initial_eye_world=eye.tolist(),
                             initial_look_at_world=case['initial_object_position'],
                             calibrated=False,placement=placement)
            render_camera_metadata.append(corrected)
        report['compact_rig_signature'] = rig_signature()
    for item in render_camera_metadata:
        mount = item['mount']
        local = relative_camera(initial_poses[mount], item)
        path = '/World/Robot/'+mount+'/GeometryCheck_'+item['camera']
        camera = UsdGeom.Camera.Define(stage,path)
        camera.CreateFocalLengthAttr(float(item['focal_length_mm']))
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(36.*320/448)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.005,20.))
        UsdGeom.Xformable(camera.GetPrim()).AddTransformOp().Set(gf(local))
        product = rep.create.render_product(path,(448,320))
        annotator = rep.AnnotatorRegistry.get_annotator('rgb',device='cpu'); annotator.attach(product)
        cameras.append((item,local,annotator))
    report['camera_extrinsics'] = [{'camera': item['camera'], 'mount': item['mount'],
        'placement':item.get('placement'),
        'mount_to_USD_camera_matrix': local.tolist(),
        'mount_to_CV_camera_matrix': (local @ np.diag([1.,-1.,-1.,1.])).tolist(),
        'optical_center_offset_m': float(np.linalg.norm(local[:3,3])),
        'focal_length_mm': item['focal_length_mm'], 'vendor_calibrated': False}
        for item,local,_ in cameras]
    monitor = UsdGeom.Camera.Define(stage,'/World/GeometryCheckExternal')
    monitor.CreateFocalLengthAttr(24.); monitor.CreateHorizontalApertureAttr(36.)
    monitor.CreateVerticalApertureAttr(36.*720/1280)
    monitor.CreateClippingRangeAttr(Gf.Vec2f(.01,30.))
    from probe_math import camera_matrix
    UsdGeom.Xformable(monitor.GetPrim()).AddTransformOp().Set(gf(camera_matrix([2.6,1.65,2.45],[1.4,.15,1.])))
    product = rep.create.render_product(str(monitor.GetPath()),(1280,720))
    external = rep.AnnotatorRegistry.get_annotator('rgb',device='cpu'); external.attach(product)
    axes = UsdGeom.Xform.Define(stage,'/World/GeometryCheckAxes')
    axis_curves = {}

    def warm_render():
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=4,delta_time=0.)

    def pixels(annotator):
        value = np.asarray(annotator.get_data())
        if value.ndim != 3 or value.shape[2] < 3 or value.size == 0:
            raise RuntimeError('Invalid render product')
        return np.ascontiguousarray(value[...,:3], dtype=np.uint8)

    def axis_line(name,start,end,color):
        if name not in axis_curves:
            line = UsdGeom.BasisCurves.Define(stage,'/World/GeometryCheckAxes/'+name)
            line.CreateTypeAttr('linear'); line.CreateCurveVertexCountsAttr([2])
            line.CreateWidthsAttr([.003]); line.SetWidthsInterpolation('constant')
            line.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            axis_curves[name] = line
        axis_curves[name].CreatePointsAttr([Gf.Vec3f(*map(float,start)),Gf.Vec3f(*map(float,end))])

    def draw_frame(name,matrix,length=.13):
        for index,color in enumerate([(1,0,0),(0,1,0),(0,0,1)]):
            axis_line(name+'_'+'XYZ'[index],matrix[:3,3],
                      matrix[:3,3]+matrix[:3,index]*length,color)

    samples = []
    for mode,times_wanted in [('policy_01',[0.,2.,5.,8.]),('expert',[10.,20.,40.])]:
        with np.load(source/mode/'physical_trace.npz',allow_pickle=False) as data:
            for t in times_wanted:
                index = int(np.argmin(np.abs(data['time_s']-t)))
                q = initial_q.copy() if mode=='policy_01' and t==0 else data['robot_joint_positions'][index,remap].copy()
                samples.append((f'{mode}_{t:04.1f}s'.replace('.','p'),q,
                                data['object_pose_xyzw'][index].copy(),mode=='policy_01' and t==0))
    last = sorted((source/'policy_01').glob('*_joints.npz'))[-1]
    with np.load(last,allow_pickle=False) as data:
        q = data['after'][remap].copy()
    with np.load(source/'policy_01/physical_trace.npz',allow_pickle=False) as data:
        object_pose = data['object_pose_xyzw'][-1].copy()
    samples.append(('policy_final',q,object_pose,True))
    np.savez_compressed(out/'snapshot_joints.npz',joint_names=np.asarray(names),
                        labels=np.asarray([s[0] for s in samples]),q=np.stack([s[1] for s in samples]))
    for tag,q,object_pose,hide_robot_test in samples:
        poses = fk.solve(names,q)
        for link,op in link_ops.items():
            op.Set(gf(np.linalg.inv(parents[link]) @ pose_matrix(poses[link])))
        object_op.Set(gf(np.linalg.inv(object_parent) @ pose_matrix(object_pose)))
        UsdGeom.Imageable(axes.GetPrim()).MakeInvisible()
        warm_render()
        snapshot = {'tag':tag,'EE':{},'cameras':{}}
        object_box = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_,UsdGeom.Tokens.render]).ComputeWorldBound(object_prim).ComputeAlignedRange()
        object_center = (np.asarray(object_box.GetMin()) + np.asarray(object_box.GetMax())) / 2
        snapshot['object_body_origin_world_m'] = object_pose[:3].tolist()
        snapshot['object_mesh_bound_center_world_m'] = object_center.tolist()
        for side in ['left','right']:
            hand = pose_matrix(poses[side+'_hand_base_link'])
            snapshot['EE'][side] = {'base_to_hand_matrix': (
                np.linalg.inv(pose_matrix(base_pose)) @ hand).tolist(),
                'state_xyz_rot6d':ee_in_base(base_pose,poses[side+'_hand_base_link']).tolist()}
        for item,local,annotator in cameras:
            world = pose_matrix(poses[item['mount']]) @ local
            rgb = pixels(annotator)
            Image.fromarray(rgb).save(out/(tag+'_'+item['camera']+'.png'))
            snapshot['cameras'][item['camera']] = dict(image_metrics(rgb),
                camera_world_matrix=world.tolist(),
                eye_inside_robot_AABB_candidates=eye_bbox_candidates(world[:3,3],poses,bounds),
                note='AABB containment is a broad-phase indicator, not exact mesh containment',
                object_center_projection=project_point(world,object_center,item['focal_length_mm']),
                goal_projection=project_point(world,reference['goal_xyz_m'],item['focal_length_mm']))
        Image.fromarray(pixels(external)).save(out/(tag+'_external.jpg'),quality=90)
        if hide_robot_test:
            for prim,_ in mesh_visibility:
                UsdGeom.Imageable(prim).MakeInvisible()
            warm_render()
            for item,local,annotator in cameras:
                rgb = pixels(annotator)
                Image.fromarray(rgb).save(out/(tag+'_robot_hidden_'+item['camera']+'.png'))
                snapshot['cameras'][item['camera']]['robot_hidden_image_metrics'] = image_metrics(rgb)
            for prim,visibility in mesh_visibility:
                prim.GetAttribute('visibility').Set(visibility)
        draw_frame('base',pose_matrix(base_pose),.22)
        for side in ['left','right']:
            draw_frame(side+'_hand',pose_matrix(poses[side+'_hand_base_link']))
        for item,local,_ in cameras:
            mount = pose_matrix(poses[item['mount']]); world = mount @ local
            draw_frame(item['camera'],world @ np.diag([1.,-1.,-1.,1.]),.1)
            axis_line(item['camera']+'_mount_offset',mount[:3,3],world[:3,3],(1.,.5,0.))
        UsdGeom.Imageable(axes.GetPrim()).MakeVisible()
        warm_render()
        Image.fromarray(pixels(external)).save(out/(tag+'_external_axes.jpg'),quality=90)
        report['snapshots'].append(snapshot)
        print('CAMERA_SNAPSHOT',tag,{k:round(v['black_fraction'],3) for k,v in snapshot['cameras'].items()},flush=True)
    if args.compare_compact:
        compact_keys = ['cam_left_wrist_compact','cam_right_wrist_compact']
        initial_snapshot = next(s for s in report['snapshots'] if s['tag']=='policy_01_00p0s')
        final_snapshot = next(s for s in report['snapshots'] if s['tag']=='policy_final')
        maximum_black = max(s['cameras'][k]['black_fraction'] for s in report['snapshots'] for k in compact_keys)
        initial_object_visible = all(initial_snapshot['cameras'][k]['object_center_projection']['in_frustum'] for k in compact_keys)
        max_offset = max(x['optical_center_offset_m'] for x in report['camera_extrinsics'] if x['camera'] in compact_keys)
        legacy_failure_reproduced = final_snapshot['cameras']['cam_left_wrist']['black_fraction']>.85
        check = {'rig_id':RIG_ID,'rig_signature':report['compact_rig_signature'],
                 'tested_snapshots':len(report['snapshots']),
                 'maximum_black_fraction':maximum_black,
                 'initial_object_in_both_wrist_frustums':initial_object_visible,
                 'maximum_optical_offset_m':max_offset,
                 'legacy_blackout_reproduced':legacy_failure_reproduced,
                 'factory_calibration_confirmed':False}
        check['passed'] = bool(maximum_black<=.85 and initial_object_visible and max_offset<=.12 and legacy_failure_reproduced)
        report['compact_camera_regression'] = check
        print('COMPACT_CAMERA_CHECK_PASS' if check['passed'] else 'COMPACT_CAMERA_CHECK_FAIL',json.dumps(check),flush=True)
    report['complete'] = True
    print('GEOMETRY_CHECK_COMPLETE',out,flush=True)
except BaseException:
    report['error'] = traceback.format_exc()
    print(report['error'],flush=True)
    (out/'error.txt').write_text(report['error'])
    raise
finally:
    subscription = None
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    app.close()
