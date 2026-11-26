"""Compact simulation-camera placement; not a factory camera/TCP calibration."""
import hashlib
import json
from pathlib import Path
import numpy as np

RIG_ID = 'wrist_housing_ray_v1'
CLEARANCE_M = .03
MAX_OFFSET_M = .12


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
    for name in ['camera_rig.py','run_case.py','trial_scene.py','case.json']:
        digest.update(name.encode()+b'\0')
        digest.update((package/name).read_bytes())
    return digest.hexdigest()


def require_render_check(root):
    signature = rig_signature()
    for path in sorted((Path(root)/'logs').glob('wla_geometry_check_*/report.json'),reverse=True):
        try:
            report = json.loads(path.read_text())
        except (OSError,ValueError):
            continue
        check = report.get('compact_camera_regression',{})
        if report.get('complete') and check.get('passed') and check.get('rig_signature') == signature:
            return path
    raise RuntimeError('Compact cameras have no matching successful render check. Run '
                       'sotr_wla_geometry_check/run.sh --gpu 1 --compare-compact first.')
