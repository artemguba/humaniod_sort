"""Smooth bounded arm-target deviations; expert labels remain unperturbed."""
import numpy as np


def smoothstep(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


class TargetPerturbation:
    def __init__(self, arm_indices, limits, speeds, initial, seed, amplitude):
        if not 0 <= amplitude <= .12:
            raise ValueError('Arm perturbation amplitude must be 0..0.12 rad')
        self.indices = np.asarray(arm_indices, dtype=int)
        if len(self.indices) != 14 or len(set(self.indices.tolist())) != 14:
            raise ValueError('Exactly fourteen arm joints are required')
        self.limits = np.asarray(limits)
        self.speeds = np.asarray(speeds)
        self.applied = np.asarray(initial).copy()
        self.other = np.ones(self.applied.shape[1], dtype=bool)
        self.other[self.indices] = False
        self.amplitude = amplitude
        rng = np.random.default_rng(seed)
        weights = rng.uniform(-1, 1, (14, 3))
        self.weights = weights / np.maximum(np.sum(abs(weights), axis=1, keepdims=True), 1e-9)
        self.phases = rng.uniform(0, 2 * np.pi, (14, 3))
        self.frequencies = np.array([.13, .23, .37])

    def offset(self, elapsed):
        envelope = smoothstep(elapsed) * (1. - smoothstep((elapsed - 18.) / 4.))
        signal = np.sum(self.weights * np.sin(2 * np.pi * elapsed * self.frequencies + self.phases), axis=1)
        return self.amplitude * envelope * signal

    def step(self, expert, dt, elapsed):
        if dt <= 0:
            raise ValueError('Control dt must be positive')
        desired = np.asarray(expert).copy()
        desired[0, self.indices] += self.offset(elapsed).astype(desired.dtype)
        np.clip(desired[0], self.limits[:, 0], self.limits[:, 1], out=desired[0])
        self.applied[0] += np.clip(desired[0] - self.applied[0], -self.speeds * dt, self.speeds * dt)
        self.applied[0, self.other] = expert[0, self.other]
        if not np.isfinite(self.applied).all():
            raise ValueError('Non-finite perturbed target')
        return self.applied
