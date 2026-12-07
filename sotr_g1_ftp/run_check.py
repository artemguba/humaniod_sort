"""Import FTP, replace the robot in the copied scene, run a bounded PhysX check."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys
import shutil
import time
import traceback
import zipfile
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sotr_g1_ftp.model import Model, ARM_SUFFIXES
from sotr_g1_ftp.fetch_assets import fetch
from sotr_g1_ftp.scene import named_prim, replace_robot, configure_robot


def pose_matrix(pose):
    result = np.eye(4)
    result[:3, 3] = pose[:3]
    result[:3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()
    return result


def import_robot(root, urdf, reimport=False):
    import omni.kit.app
    from pxr import Usd
    manifest = json.loads((Path(__file__).parent / 'source_manifest.json').read_text())
    record = root / 'assets/unitree_g1_ftp/import.json'
    if record.exists() and not reimport:
        previous = json.loads(record.read_text())
        asset = Path(previous['usd'])
        if previous['revision'] != manifest['revision'] or not asset.is_relative_to(root):
            raise ValueError('Stale or external robot import; use --reimport')
        if not asset.is_file() or not Usd.Stage.Open(str(asset)):
            raise ValueError('Saved robot USD is missing or unreadable; use --reimport')
        return asset
    manager = omni.kit.app.get_app().get_extension_manager()
    for extension in ('omni.scene.optimizer.core', 'isaacsim.robot.schema',
                      'isaacsim.asset.importer.urdf'):
        manager.set_extension_enabled_immediate(extension, True)
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    destination = root / 'assets/unitree_g1_ftp' / ('import_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    destination.mkdir(parents=True, exist_ok=False)
    config = URDFImporterConfig(
        urdf_path=str(urdf), usd_path=str(destination),
        merge_fixed_joints=False, merge_mesh=False,
        collision_from_visuals=False, allow_self_collision=False,
        fix_base=False, robot_type='Humanoid',
        joint_drive_type='force', joint_target_type='position',
        run_asset_transformer=True, run_multi_physics_conversion=True)
    print('FTP_IMPORT_STARTED', urdf, flush=True)
    result = URDFImporter(config).import_urdf()
    if not result:
        raise RuntimeError('Isaac URDF importer returned no asset')
    asset = Path(result).resolve()
    if not asset.is_relative_to(destination) or not asset.is_file():
        raise RuntimeError('Importer output is outside the dedicated directory')
    record.write_text(json.dumps({'usd': str(asset), 'revision': manifest['revision']}, indent=2) + '\n')
    print('FTP_IMPORT_COMPLETE', asset, flush=True)
    return asset


def diagnostic_cameras(stage):
    """Synthetic diagnostic views, never advertised as factory sensor extrinsics."""
    import omni.replicator.core as rep
    from pxr import UsdGeom, Gf
    root = '/World/Robot'
    focus = Gf.Vec3d(1.38, .20, 1.05)
    specs = [
        ('overview', None, (2.6, 1.65, 2.45), 24.),
        ('head', 'd435_link', (.06, 0, .02), 15.),
        ('left_wrist', 'left_base_link', (0., -.06, .025), 15.),
        ('right_wrist', 'right_base_link', (0., -.06, .025), 15.),
    ]
    cameras, descriptions = [], []
    for key, link, offset, focal in specs:
        if link:
            parent = named_prim(stage, root, link)
            parent_world = UsdGeom.XformCache().GetLocalToWorldTransform(parent)
            eye = parent_world.Transform(Gf.Vec3d(*offset))
            path = str(parent.GetPath()) + '/FTPDiagnosticCamera'
        else:
            parent_world = Gf.Matrix4d(1.)
            eye = Gf.Vec3d(*offset)
            path = '/World/FTPOverview'
        world = Gf.Matrix4d().SetLookAt(eye, focus, Gf.Vec3d(0, 0, 1)).GetInverse()
        local = world * parent_world.GetInverse()
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateFocalLengthAttr(focal)
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(36. * 336 / 448)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 30.))
        camera.AddTransformOp().Set(local)
        product = rep.create.render_product(path, (448, 336))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu')
        rgb.attach(product)
        cameras.append((key, rgb, product))
        descriptions.append({'name': key, 'path': path, 'mount': link,
                             'synthetic': True, 'factory_calibrated': False,
                             'mount_to_camera_matrix': np.asarray(local).T.tolist()})
    return cameras, descriptions


def check_physics(app, root, output, model, stage, report):
    import omni.timeline
    import omni.physics.tensors as tensors
    import omni.physx
    import omni.usd
    from PIL import Image
    from pxr import UsdGeom
    from isaacsim.core.utils.viewports import set_camera_view

    cameras, report['diagnostic_cameras'] = diagnostic_cameras(stage)
    set_camera_view(eye=np.array([2.6, 1.65, 2.45]), target=np.array([1.4, .15, 1.]))
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(8):
        app.update()
    context = omni.usd.get_context()
    sim = tensors.create_simulation_view('numpy', stage_id=context.get_stage_id())
    robot = sim.create_articulation_view('/World/Robot/root_joint')
    if robot.count != 1 or not robot.shared_metatype.fixed_base:
        raise RuntimeError('Expected one fixed-base FTP articulation')
    names = list(robot.shared_metatype.dof_names)
    links = list(robot.shared_metatype.link_names)
    report['physics_dof_names'], report['physics_link_names'] = names, links
    if set(names) != set(model.movable):
        raise RuntimeError('PhysX must expose the 53 FTP joints; see physics_dof_names')
    base_index = links.index('pelvis')
    for name in ('left_base_link', 'right_base_link', 'd435_link'):
        if name not in links:
            raise RuntimeError('Importer merged required link ' + name)
    timeline.pause()
    initial = report['robot_setup']['initial_q_rad']
    target = np.array([[initial[n] for n in names]], dtype=np.float32)
    indices = np.array([0], dtype=np.int32)
    robot.set_dof_position_targets(target, indices)
    base_start = robot.get_link_transforms()[0, base_index, :3].copy()
    speed = np.array([min(model.joints[n]['velocity'], .6) for n in names])
    lower = np.array([model.joints[n]['limits'][0] for n in names])
    upper = np.array([model.joints[n]['limits'][1] for n in names])
    trace, frames = [], []
    maxima = {'fk_position_m': 0., 'fk_rotation_rad': 0., 'base_drift_m': 0.,
              'joint_limit_excess_rad': 0., 'tracking_error_rad': 0.}
    state = {'elapsed': 0., 'error': None}
    sampled_joints = []
    compared = ['left_base_link', 'right_base_link', 'left_thumb_4', 'right_thumb_4',
                'left_index_2', 'right_index_2']

    def measure():
        measured = robot.get_dof_positions()[0].copy()
        physical = robot.get_link_transforms()[0].copy()
        if not np.isfinite(measured).all() or not np.isfinite(physical).all():
            raise RuntimeError('Nonfinite PhysX state')
        actual = dict(zip(names, measured))
        fk = model.fk(actual, mimic=False)
        base = pose_matrix(physical[base_index])
        position_error, rotation_error = [], []
        for name in compared:
            predicted = base @ fk[name]
            observed = pose_matrix(physical[links.index(name)])
            position_error.append(float(np.linalg.norm(predicted[:3, 3] - observed[:3, 3])))
            rotation_error.append(float(Rotation.from_matrix(
                predicted[:3, :3] @ observed[:3, :3].T).magnitude()))
        maxima['fk_position_m'] = max(maxima['fk_position_m'], *position_error)
        maxima['fk_rotation_rad'] = max(maxima['fk_rotation_rad'], *rotation_error)
        maxima['base_drift_m'] = max(maxima['base_drift_m'], float(np.linalg.norm(physical[base_index, :3] - base_start)))
        maxima['joint_limit_excess_rad'] = max(maxima['joint_limit_excess_rad'], float(np.max(np.maximum(lower - measured, measured - upper))))
        maxima['tracking_error_rad'] = max(maxima['tracking_error_rad'], float(np.max(np.abs(measured - target[0]))))
        sampled_joints.append(measured)
        trace.append({'time_s': state['elapsed'], 'q_rad': measured.tolist(),
                      'target_rad': target[0].tolist(),
                      'left_hand': model.hand_state('left', actual).tolist(),
                      'right_hand': model.hand_state('right', actual).tolist()})
        frames.append({'time_s': state['elapsed'],
                       'links': {name: pose_matrix(physical[links.index(name)]).tolist()
                                 for name in ['pelvis'] + compared}})
        if maxima['fk_position_m'] > .003 or maxima['fk_rotation_rad'] > .02:
            raise RuntimeError('URDF / PhysX hand frames disagree; see frames.json')
        if maxima['base_drift_m'] > .005 or maxima['joint_limit_excess_rad'] > .05:
            raise RuntimeError('Fixed-base or joint-limit check failed')

    def on_step(dt):
        try:
            state['elapsed'] += float(dt)
            amount = .20 * np.sin(np.pi * min(state['elapsed'], 8.) / 8.)**2
            command = dict(initial)
            for side in ('left', 'right'):
                command.update(model.hand_targets(side, np.full(6, 1 - amount)))
                name = f'{side}_wrist_roll_joint'
                lo, hi = model.joints[name]['limits']
                command[name] = float(np.clip(initial[name] + .04 * np.sin(2 * np.pi * state['elapsed'] / 8), lo, hi))
            expanded = model.complete(command)
            desired = np.array([expanded[n] for n in names])
            target[0] += np.clip(desired - target[0], -speed * dt, speed * dt)
            robot.set_dof_position_targets(target, indices)
        except Exception:
            state['error'] = traceback.format_exc()

    report['snapshots'] = []
    def snapshot(label):
        timeline.pause()
        for _ in range(15):
            app.update()
        values = {}
        folder = output / label
        folder.mkdir(exist_ok=True)
        for key, annotator, _ in cameras:
            data = np.asarray(annotator.get_data())
            if data.ndim != 3 or data.shape[:2] != (336, 448):
                raise RuntimeError('RTX camera has no valid image: ' + key)
            rgb = data[:, :, :3].astype(np.uint8)
            black = float(np.mean(np.max(rgb, axis=2) < 6))
            Image.fromarray(rgb).save(folder / (key + '.png'))
            values[key] = black
        report['snapshots'].append({'label': label, 'black_fraction': values})
        print('FTP_SNAPSHOT', label, values, flush=True)

    subscription = None
    try:
        measure()
        snapshot('open')
        subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
        started = time.monotonic()
        for checkpoint, label in ((4., 'partly_closed'), (8., 'open_again')):
            timeline.play()
            while state['elapsed'] < checkpoint:
                if not app.is_running() or time.monotonic() - started > 300:
                    raise RuntimeError('Physics check interrupted or timed out')
                app.update()
                if state['error']:
                    raise RuntimeError(state['error'])
                measure()
            snapshot(label)
        motion = np.ptp(np.stack(sampled_joints), axis=0)
        report['hand_motion_rad'] = {
            side: {n: float(motion[names.index(n)]) for n in model.hand_names(side)}
            for side in ('left', 'right')}
        if any(value < .02 for hand in report['hand_motion_rad'].values() for value in hand.values()):
            raise RuntimeError('One or more hand actuators did not move')
        report['physical_check_passed'] = True
        report['camera_check_passed'] = all(
            value < .85 for snapshot_report in report['snapshots']
            for value in snapshot_report['black_fraction'].values())
        print('FTP_PHYSICS_CHECK_PASS', maxima, flush=True)
    finally:
        timeline.stop()
        subscription = None
        report['metrics'] = maxima
        (output / 'trace.json').write_text(json.dumps(trace))
        (output / 'frames.json').write_text(json.dumps(frames))
        for _, annotator, product in cameras:
            annotator.detach(product)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--import-only', action='store_true')
    parser.add_argument('--reimport', action='store_true')
    parser.add_argument('--archive-dir', type=Path,
                        default=Path('/home/guba_av/IsaacLab/Archive_from_PC'))
    args = parser.parse_args()
    root = args.root.resolve()
    marker = json.loads((root / 'ftp_project.json').read_text())
    if marker['profile'] != 'g1_inspire_ftp' or root == Path(marker['source_root']).resolve():
        raise ValueError('Use the separate FTP runtime')
    output = root / 'logs' / ('g1_ftp_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    output.mkdir(parents=True)
    report = {'profile': 'g1_inspire_ftp', 'physical_check_passed': False,
              'wla_executed': False, 'old_camera_calibration_used': False,
              'factory_tcp_confirmed': False, 'root': str(root)}
    app, success = None, False
    try:
        urdf = fetch(root, verify_only=True)
        model = Model(urdf)
        report['urdf'] = str(urdf)
        report['source'] = json.loads((Path(__file__).parent / 'source_manifest.json').read_text())
        report['isaacsim_version'] = importlib.metadata.version('isaacsim')
        if not report['isaacsim_version'].startswith('6.0.'):
            raise RuntimeError('This importer integration targets Isaac Sim 6.0.x')
        from isaacsim import SimulationApp
        app = SimulationApp({'headless': not args.gui, 'active_gpu': 0,
                             'physics_gpu': 0, 'multi_gpu': False,
                             'extra_args': ['--portable', '--portable-root', str(root / 'runtime')]})
        asset = import_robot(root, urdf, args.reimport)
        destination = root / 'scene_and_example_trajectory/scene.usda'
        stage, initial, report['scene_replacement'] = replace_robot(
            root / 'source_scene/scene.usda', asset, destination, marker['source_root'])
        _, report['robot_setup'] = configure_robot(stage, model, initial)
        report['scene'], report['robot_asset'] = str(destination), str(asset)
        report['scene_ready'] = True
        print('FTP_SCENE_READY', destination, flush=True)
        if not args.import_only:
            import omni.usd
            if not omni.usd.get_context().open_stage(str(destination)):
                raise RuntimeError('Could not open the FTP scene')
            for _ in range(30):
                app.update()
            stage = omni.usd.get_context().get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
            check_physics(app, root, output, model, stage, report)
        success = True
    except Exception:
        report['error'] = traceback.format_exc()
        print(report['error'], flush=True)
    finally:
        report['command_completed'] = success
        log = root / 'logs/g1_ftp_latest.log'
        if log.is_file():
            shutil.copyfile(log, output / 'stdout.log')
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        args.archive_dir.mkdir(parents=True, exist_ok=True)
        archive = args.archive_dir / 'sotr_g1_ftp_result.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
            for path in output.rglob('*'):
                if path.is_file():
                    zipped.write(path, output.name + '/' + path.relative_to(output).as_posix())
        print('FTP_RESULT_ARCHIVE', archive, 'bytes=', archive.stat().st_size, flush=True)
        if app:
            app.close()
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
