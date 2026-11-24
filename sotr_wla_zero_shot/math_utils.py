"""Numerical parts of the fixed-base G1 + Inspire simulation adapter."""
import numpy as np
from scipy.spatial.transform import Rotation

HAND_SUFFIXES = (
    'thumb_proximal_pitch_joint', 'thumb_proximal_yaw_joint',
    'index_proximal_joint', 'middle_proximal_joint',
    'ring_proximal_joint', 'pinky_proximal_joint',
)
ARM_SUFFIXES = ('shoulder_pitch_joint', 'shoulder_roll_joint', 'shoulder_yaw_joint',
                'elbow_joint', 'wrist_roll_joint', 'wrist_pitch_joint', 'wrist_yaw_joint')


def rotation(pose):
    return Rotation.from_quat(np.asarray(pose)[3:7]).as_matrix()


def ee_in_base(base, hand):
    base_r = rotation(base)
    hand_r = base_r.T @ rotation(hand)
    return np.r_[base_r.T @ (hand[:3] - base[:3]), hand_r[:, 0], hand_r[:, 1]].astype(np.float32)


def finger_indices(names, side):
    return np.array([names.index(side + '_' + suffix) for suffix in HAND_SUFFIXES])


def hand_state(q, limits, indices):
    # Matches the original scene recording's native Inspire convention:
    # q_rad = (1 - q_native) * (max - min) + min, where 1 is open.
    low, high = limits[indices, 0], limits[indices, 1]
    return np.clip((high - q[indices]) / np.maximum(high - low, 1e-6), 0, 1).astype(np.float32)


def hand_target(native, limits, indices):
    native = np.asarray(native, dtype=np.float64)
    if native.shape != (6,) or not np.isfinite(native).all():
        raise ValueError('Invalid six-channel Inspire command')
    low, high = limits[indices, 0], limits[indices, 1]
    return low + (1 - np.clip(native, 0, 1)) * (high - low)


def bounded_ee_target(raw, anchor, max_translation=0.035, max_rotation=0.25):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (6,) or not np.isfinite(raw).all():
        raise ValueError('Invalid end-effector command')
    delta = raw[:3] - anchor[:3]
    delta *= min(1., max_translation / max(np.linalg.norm(delta), 1e-12))
    anchor_r = Rotation.from_matrix(np.column_stack((anchor[3:6], anchor[6:9],
                                                    np.cross(anchor[3:6], anchor[6:9]))))
    desired_r = Rotation.from_euler('xyz', raw[3:6])
    angular = (desired_r * anchor_r.inv()).as_rotvec()
    angular *= min(1., max_rotation / max(np.linalg.norm(angular), 1e-12))
    desired_r = Rotation.from_rotvec(angular) * anchor_r
    return anchor[:3] + delta, desired_r.as_matrix()


def dls_delta(jacobian, position_error, orientation_error, damping=0.04):
    jacobian = np.asarray(jacobian, dtype=np.float64).copy()
    error = np.r_[position_error, orientation_error].astype(np.float64)
    # Use metres for translation and an explicit orientation weight.
    jacobian[3:] *= 0.2
    error[3:] *= 0.2
    return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2 * np.eye(6), error)
