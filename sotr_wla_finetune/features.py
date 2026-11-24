"""SOTR fixed-pelvis observation and relative-action contract (Unitree WBT)."""
import numpy as np
from scipy.spatial.transform import Rotation

TASK = 'Grasp the steering wheel with both hands.'
CAMERAS = ('cam_left_high', 'cam_left_wrist', 'cam_right_wrist')
ROLES = ('head_left', 'cam_wrist_left', 'cam_wrist_right')
ACTION = {'left_ee': slice(0, 6), 'left_hand': slice(7, 13),
          'right_ee': slice(13, 19), 'right_hand': slice(20, 26), 'waist': slice(26, 29)}
STATE = {'left_ee': slice(0, 9), 'left_hand': slice(10, 16),
         'right_ee': slice(16, 25), 'right_hand': slice(26, 32),
         'waist': slice(32, 35), 'inertial': slice(41, 47),
         'left_leg': slice(48, 54), 'right_leg': slice(54, 60)}


def action_mask():
    result = np.zeros(54, dtype=bool)
    for slot in ACTION.values():
        result[slot] = True
    return result


def state_mask():
    result = np.zeros(60, dtype=bool)
    for slot in STATE.values():
        result[slot] = True
    return result


def observation_state(obs):
    result = np.zeros(60, dtype=np.float32)
    for side in ('left', 'right'):
        result[STATE[side + '_ee']] = obs[f'observation.state.{side}_ee_6d']
        result[STATE[side + '_hand']] = obs[f'observation.state.{side}_fig6d']
    lower = obs['observation.state.lower_body']
    result[STATE['left_leg']] = lower[:6]
    result[STATE['right_leg']] = lower[6:12]
    result[STATE['waist']] = lower[12:15]
    result[STATE['inertial']] = obs['observation.state.base_inertial']
    if not np.isfinite(result).all():
        raise ValueError('Non-finite observation')
    return result


def ee_rotation(ee9):
    ee9 = np.asarray(ee9)
    return np.stack((ee9[..., 3:6], ee9[..., 6:9],
                     np.cross(ee9[..., 3:6], ee9[..., 6:9])), axis=-1)


def relative_ee(anchor, future):
    """T_rel = inverse(T_current_measured) @ T_future_command; NOT xyz subtraction."""
    anchor_r = ee_rotation(anchor)
    future_r = ee_rotation(future)
    translation = (np.asarray(future)[..., :3] - anchor[:3]) @ anchor_r
    rotvec = Rotation.from_matrix(anchor_r.T @ future_r).as_rotvec()
    return np.concatenate((translation, rotvec), axis=-1).astype(np.float32)


def chunk_arrays(data, index, stats):
    # Last pose is held at the end. Default sampling excludes padded windows.
    indices = np.minimum(index + np.arange(30), len(data['time_s']) - 1)
    current = data['state'][index]
    raw = np.zeros((30, 54), dtype=np.float32)
    for side in ('left', 'right'):
        raw[:, ACTION[side + '_ee']] = relative_ee(
            current[STATE[side + '_ee']], data['target_' + side + '_ee'][indices])
        raw[:, ACTION[side + '_hand']] = data['target_' + side + '_hand'][indices]
    raw[:, ACTION['waist']] = data['target_waist'][indices]
    norm = stats['UnifoLM_WBT']
    action = (raw - np.asarray(norm['action']['offset'], np.float32)) / (
        np.asarray(norm['action']['scale'], np.float32) + 1e-8)
    action[:, ~action_mask()] = 0
    state = (current - np.asarray(norm['state']['offset'], np.float32)) / (
        np.asarray(norm['state']['scale'], np.float32) + 1e-8)
    if not np.isfinite(action).all() or not np.isfinite(state).all():
        raise ValueError('Non-finite normalized example')
    return action.astype(np.float32), state.astype(np.float32)
