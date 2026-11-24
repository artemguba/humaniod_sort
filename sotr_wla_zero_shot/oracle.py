"""Pure numerical teacher-chunk construction and tracking diagnostics; no model."""
import numpy as np
from scipy.spatial.transform import Rotation


def ee_matrix(ee9):
    ee9 = np.asarray(ee9)
    return np.stack([ee9[..., 3:6], ee9[..., 6:9],
                     np.cross(ee9[..., 3:6], ee9[..., 6:9])], axis=-1)


def teacher_actions(samples, start):
    indices = np.minimum(start + np.arange(30), len(samples['time_s']) - 1)
    result = {}
    for side in ('left', 'right'):
        ee = samples['target_' + side + '_ee'][indices]
        rpy = Rotation.from_matrix(ee_matrix(ee)).as_euler('xyz')
        result['action.' + side + '_ee_rpy'] = np.c_[ee[:, :3], rpy].astype(np.float32)[None]
        result['action.' + side + '_fig6d'] = samples['target_' + side + '_hand'][indices][None]
    lower = np.zeros((30, 15), np.float32)
    lower[:, 12:15] = samples['target_waist'][indices]
    result['action.lower_body'] = lower[None]
    return result


def pose_error(actual, desired):
    return {'position_mm': float(np.linalg.norm(actual[:3] - desired[:3]) * 1000),
            'rotation_deg': float(np.rad2deg(Rotation.from_matrix(
                ee_matrix(desired) @ ee_matrix(actual).T).magnitude()))}


def advance_joint_teacher(clock, dt, q_target, replay_times, replay_q,
                          teacher_indices, limits, speeds, end_time):
    """Exact rate-limited original replay at 120 Hz, including a terminal hold."""
    clock['elapsed'] += dt
    clock['control_dt'] += dt
    if clock['control_dt'] < 1 / 120 - 1e-6:
        return False
    index = max(0, min(np.searchsorted(replay_times, min(clock['elapsed'], end_time), side='right') - 1,
                       len(replay_times) - 1))
    desired = q_target.copy()
    desired[0, teacher_indices] = replay_q[index]
    np.clip(desired[0], limits[:, 0], limits[:, 1], out=desired[0])
    q_target[0] += np.clip(desired[0] - q_target[0],
                           -speeds * clock['control_dt'], speeds * clock['control_dt'])
    clock['control_dt'] = 0.
    return True
