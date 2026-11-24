"""Select observation starts without deleting any physical trajectory samples."""
import numpy as np

BLACK_THRESHOLD = .85


def valid_observation_starts(fractions, frame_count, horizon=30):
    count = frame_count - horizon + 1
    if count < 1:
        raise ValueError('Trajectory is shorter than one action window')
    if fractions is None:
        return np.arange(count, dtype=np.int64)
    fractions = np.asarray(fractions, dtype=np.float32)
    if fractions.shape != (frame_count, 3):
        raise ValueError('camera_black_fraction must have shape (frames, 3)')
    if not np.isfinite(fractions).all() or np.any(fractions < 0) or np.any(fractions > 1):
        raise ValueError('Invalid camera black fractions')
    good = np.all(fractions <= np.float32(BLACK_THRESHOLD), axis=1)
    result = np.flatnonzero(good[:count])
    if not len(result):
        raise ValueError('No camera-valid observation starts remain')
    return result
