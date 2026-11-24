"""Coordinate conversion for the observation-only WLA protocol probe."""
import numpy as np
from scipy.spatial.transform import Rotation


def ee_in_base(base_xyzw, hand_xyzw):
    base_xyzw = np.asarray(base_xyzw, dtype=np.float64)
    hand_xyzw = np.asarray(hand_xyzw, dtype=np.float64)
    base_r = Rotation.from_quat(base_xyzw[3:7]).as_matrix()
    hand_r = Rotation.from_quat(hand_xyzw[3:7]).as_matrix()
    pos = base_r.T @ (hand_xyzw[:3] - base_xyzw[:3])
    rot = base_r.T @ hand_r
    # Unitree uses the first two matrix COLUMNS, not row-major flattening.
    return np.concatenate((pos, rot[:, 0], rot[:, 1])).astype(np.float32)


def dex1_proxy(q, limits, names, side):
    """Scalar closure proxy for transport testing, NOT an Inspire policy adapter."""
    selected = [names.index(f"{side}_{f}_proximal_joint")
                for f in ("index", "middle", "ring", "pinky")]
    low, high = limits[selected, 0], limits[selected, 1]
    closure = (q[selected] - low) / np.maximum(high - low, 1e-6)
    return np.array([np.clip(closure, 0, 1).mean()], dtype=np.float32)
