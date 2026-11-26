"""Compact simulation-camera placement; not a factory camera/TCP calibration."""
import hashlib
import json
from pathlib import Path
import numpy as np

RIG_ID = 'wrist_housing_ray_v1'
CLEARANCE_M = .03
MAX_OFFSET_M = .12
# This producer completed the eight-pose RTX check on 2026-11-26. Its saved
# numeric extrinsics remain valid after fixing the runtime consumer below.
LEGACY_RENDER_SIGNATURE = '46a396ebd55d7c952edebb83620e513ed06d7eca0deae4a4651e5cf8bbdb6170'
LEGACY_CASE_FILES = {
    'case.json': 'aadf80011034059f6ffbee67e0400edc9d6b5f57013f36e58ed2c8640096bd8b',
    'trial_scene.py': 'fddabb8296b00289523da9c96322884807519ace6543b58f76bd461bbf8e9a67',
    'object.usda': '9970111569a92a02520e504e0adc8d65f78059e3261de4b86d092718809c5510',
}
WRIST_MOUNTS = {f'cam_{side}_wrist': f'{side}_hand_camera_base_link'
                for side in ('left', 'right')}
RENDER_TAGS = {'policy_01_00p0s', 'policy_01_02p0s', 'policy_01_05p0s',
               'policy_01_08p0s', 'expert_10p0s', 'expert_20p0s',
               'expert_40p0s', 'policy_final'}


def compact_wrist_eye(mount_world, focus_world, bounds):
    """Leave the camera housing along the initial viewing ray, in mount space.

    The old all-finger world-Z envelope put optical centres 30 cm away from
    their mounts. Only this mount's own housing determines the new offset.
    The result is fixed to the mount for the entire episode.
    """
    mount = np.asarray(mount_world, dtype=float)
    focus = np.asarray(focus_world, dtype=float)
    low, high = (np.asarray(x, dtype=float) for x in bounds)
    if (mount.shape != (4,4) or focus.shape != (3,) or low.shape != (3,) or high.shape != (3,)
            or not all(np.isfinite(x).all() for x in (mount,focus,low,high))):
        raise ValueError('Invalid camera mount, focus or housing bounds')
    rotation = mount[:3,:3]
    if not np.allclose(mount[3], [0,0,0,1], atol=1e-6) or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5):
        raise ValueError('Expected a rigid camera mount transform')
    if np.linalg.det(rotation) < .999 or np.any(low >= high) or np.any(low > 0) or np.any(high < 0):
        raise ValueError('Housing must enclose the origin of a right-handed mount frame')
    direction = rotation.T @ (focus-mount[:3,3])
    focus_distance = float(np.linalg.norm(direction))
    if focus_distance < 1e-6:
        raise ValueError('Camera focus coincides with the mount')
    direction /= focus_distance
    exits = [(high[i] if direction[i] > 0 else low[i])/direction[i]
             for i in range(3) if abs(direction[i]) > 1e-10]
    distance = float(min(exits)) + CLEARANCE_M
    if distance > MAX_OFFSET_M or distance >= focus_distance-.01:
        raise ValueError(f'Camera housing requires an unsupported optical offset: {distance:.4f} m')
    offset = direction*distance
    eye = mount[:3,3] + rotation@offset
    return eye, {'rig_id':RIG_ID, 'mount_offset_xyz_m':offset.tolist(),
                 'optical_center_offset_m':distance, 'housing_clearance_m':CLEARANCE_M,
                 'housing_bounds_m':[low.tolist(),high.tolist()], 'vendor_calibrated':False}


def rig_signature():
    """Cover placement, camera construction, head view, and case definition."""
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ['camera_rig.py','run_case.py','trial_scene.py','case.json','object.usda']:
        digest.update(name.encode()+b'\0')
        digest.update((package/name).read_bytes())
    return digest.hexdigest()


def load_render_check(path):
    """Load the actual rendered mount-to-camera matrices, never live bounds.

    The one explicitly supported predecessor is tied to its original case.
    A PASS flag alone cannot validate incomplete or inconsistent camera data.
    Matrices use column vectors; transpose once when constructing Gf.Matrix4d.
    """
    path = Path(path)
    content = path.read_bytes()
    report = json.loads(content)
    check = report.get('compact_camera_regression', {})
    signature = check.get('rig_signature')
    package = Path(__file__).resolve().parent
    legacy = signature == LEGACY_RENDER_SIGNATURE and all(
        hashlib.sha256((package/name).read_bytes()).hexdigest() == digest
        for name, digest in LEGACY_CASE_FILES.items())
    if (report.get('complete') is not True or check.get('passed') is not True
            or check.get('rig_id') != RIG_ID
            or not (signature == rig_signature() or legacy)):
        raise ValueError('Render check is incomplete, failed or belongs to a different camera case')
    snapshots = report['snapshots']
    if len(snapshots) != 8 or {s['tag'] for s in snapshots} != RENDER_TAGS:
        raise ValueError('Render check must contain the eight required poses')
    maximum_black = max(float(s['cameras'][key+'_compact']['black_fraction'])
                        for s in snapshots for key in WRIST_MOUNTS)
    fractions = [float(s['cameras'][key+'_compact']['black_fraction'])
                 for s in snapshots for key in WRIST_MOUNTS]
    initial = next(s for s in snapshots if s['tag'] == 'policy_01_00p0s')
    final = next(s for s in snapshots if s['tag'] == 'policy_final')
    if (not all(np.isfinite(f) and 0 <= f <= .85 for f in fractions)
            or not all(initial['cameras'][key+'_compact']['object_center_projection']['in_frustum'] is True
                       for key in WRIST_MOUNTS)
            or not .85 < float(final['cameras']['cam_left_wrist']['black_fraction']) <= 1
            or check['tested_snapshots'] != 8
            or check['initial_object_in_both_wrist_frustums'] is not True
            or check['legacy_blackout_reproduced'] is not True
            or not np.isclose(check['maximum_black_fraction'], maximum_black)):
        raise ValueError('Saved render measurements do not support the PASS result')
    cameras = {}
    for key, mount in WRIST_MOUNTS.items():
        matches = [item for item in report['camera_extrinsics'] if item['camera'] == key+'_compact']
        if len(matches) != 1:
            raise ValueError('Missing or duplicated compact camera: '+key)
        item = matches[0]
        local = np.asarray(item['mount_to_USD_camera_matrix'], dtype=float)
        if (local.shape != (4, 4) or not np.isfinite(local).all()
                or not np.allclose(local[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(local[:3,:3].T@local[:3,:3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(local[:3,:3]), 1., atol=1e-5)):
            raise ValueError('Saved camera transform must be rigid and right-handed: '+key)
        distance = float(np.linalg.norm(local[:3,3]))
        if (item['mount'] != mount or not 0 < distance <= MAX_OFFSET_M
                or not np.isclose(item['optical_center_offset_m'], distance)
                or item['focal_length_mm'] != 18.
                or item['placement']['rig_id'] != RIG_ID
                or not np.allclose(item['mount_to_CV_camera_matrix'], local@np.diag([1.,-1.,-1.,1.]), atol=1e-6)):
            raise ValueError('Saved camera mount, offset or optics do not match the validated rig: '+key)
        cameras[key] = item
    if not np.isclose(check['maximum_optical_offset_m'],
                      max(item['optical_center_offset_m'] for item in cameras.values())):
        raise ValueError('Saved camera offsets disagree with the render summary')
    return {'source_report': str(path.resolve()), 'source_sha256': hashlib.sha256(content).hexdigest(),
            'rig_signature': signature, 'cameras': cameras}


def require_render_check(root):
    for path in sorted((Path(root)/'logs').glob('wla_geometry_check_*/report.json'),reverse=True):
        try:
            load_render_check(path)
        except (OSError,ValueError,KeyError,TypeError):
            continue
        return path
    raise RuntimeError('Compact cameras have no matching successful render check. Run '
                       'sotr_wla_geometry_check/run.sh --gpu 1 --compare-compact first.')
