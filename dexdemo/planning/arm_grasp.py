"""CPU joint-space search, time parameterization and pose tracking for offline grasp trials."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np


def edge_free(a, b, free, *, step=.016):
    count = max(1, int(np.ceil(np.max(abs(b-a))/step)))
    return all(free(q) for q in np.linspace(a, b, count+1))


def find_path(start, goal, limits, free, *, seed=0, budget=900):
    """Shortest direct edge when clear, otherwise bounded seeded RRT."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    limits = np.asarray(limits)
    if not free(start):
        raise ValueError("InitialCollision")
    if not free(goal):
        raise ValueError("PregraspCollision")
    if edge_free(start, goal, free):
        return np.array([start, goal])
    rng = np.random.default_rng(seed)
    nodes, parents = [start], [-1]
    span = np.ptp(limits, axis=1)
    for i in range(budget):
        sample = goal if i % 5 == 0 else rng.uniform(*limits.T)
        parent = int(np.argmin(np.linalg.norm((np.asarray(nodes)-sample)/span, axis=1)))
        delta = sample - nodes[parent]
        vertex = nodes[parent] + delta/max(1., np.max(abs(delta))/.18)
        if not edge_free(nodes[parent], vertex, free):
            continue
        nodes.append(vertex)
        parents.append(parent)
        if edge_free(vertex, goal, free):
            chain = [goal]
            parent = len(nodes)-1
            while parent >= 0:
                chain.append(nodes[parent])
                parent = parents[parent]
            return np.array(chain[::-1])
    raise ValueError("JointPathUnavailable")


@dataclass(frozen=True)
class TimedPath:
    positions: np.ndarray
    times: np.ndarray

    @property
    def duration(self):
        return float(self.times[-1])

    def at(self, seconds):
        i = min(len(self.times)-2, max(0, np.searchsorted(self.times, seconds, side="right")-1))
        t = np.clip((seconds-self.times[i])/(self.times[i+1]-self.times[i]), 0, 1)
        return self.positions[i] + t*t*(3-2*t)*(self.positions[i+1]-self.positions[i])


@dataclass(frozen=True)
class FingerClosure:
    """Six driver targets on a normalized time axis for fixed-palm closure."""

    times: tuple
    positions: tuple
    channels: tuple | None = None
    arm_positions: tuple | None = None
    palm_poses: tuple | None = None

    def __post_init__(self):
        if self.arm_positions is not None or self.palm_poses is not None:
            raise ValueError("closure requires a fixed palm and arm")
        times = np.asarray(self.times, dtype=float)
        positions = np.asarray(self.positions, dtype=float)
        if (times.ndim != 1 or not 2 <= len(times) <= 4
                or times[0] != 0. or times[-1] != 1. or not np.all(np.diff(times) > 0)):
            raise ValueError("invalid closure times")
        if positions.shape != (len(times), 6) or not np.isfinite(positions).all():
            raise ValueError("invalid closure positions")
        if self.channels is not None:
            channels = tuple(self.channels)
            if (len(channels) != 6 or not all(isinstance(name, str) and name for name in channels)
                    or len(set(channels)) != 6):
                raise ValueError("invalid closure channel names")
            object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "times", tuple(times))
        object.__setattr__(self, "positions", tuple(map(tuple, positions)))

    def at(self, progress):
        if progress <= 0.:
            return np.asarray(self.positions[0])
        if progress >= 1.:
            return np.asarray(self.positions[-1])
        right = min(int(np.searchsorted(self.times, progress, side="right")), len(self.times) - 1)
        left = right - 1
        u = (progress - self.times[left]) / (self.times[right] - self.times[left])
        start, end = np.asarray(self.positions[left]), np.asarray(self.positions[right])
        return start + u*u*(3-2*u)*(end-start)

    def validate(self, opening, grip, bounds, channels):
        if self.channels != tuple(channels):
            raise ValueError("closure channel order does not match the hand")
        opening, grip = np.asarray(opening), np.asarray(grip)
        positions = np.asarray(self.positions)
        if (not np.array_equal(positions[0], opening) or not np.array_equal(positions[-1], grip)
                or np.any((positions < bounds[:, 0]) | (positions > bounds[:, 1]))):
            raise ValueError("closure endpoints or joint limits do not match the grasp")
        lower, upper = np.minimum(opening, grip), np.maximum(opening, grip)
        if (np.any((positions < lower) | (positions > upper))
                or np.any(np.diff(positions, axis=0) * np.sign(grip-opening) < 0.)):
            raise ValueError("closure must progress monotonically between grasp endpoints")


def time_path(path, velocity, *, minimum_total=0.):
    positions = np.asarray(path, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    if len(positions) < 2 or not np.isfinite(positions).all() or not np.all(velocity > 0):
        raise ValueError("invalid path or velocity")
    # Smoothstep peaks at 1.5; stretch the entire curve to retain the same spatial path.
    durations = np.maximum(.015, 1.5*np.max(abs(np.diff(positions, axis=0))/velocity, axis=1))
    durations *= max(1., minimum_total/sum(durations))
    return TimedPath(positions, np.r_[0., np.cumsum(durations)])


def pose_error(data, body, target):
    quat, angular = np.empty(4), np.empty(3)
    mj.mju_mat2Quat(quat, (target[:3, :3]@data.xmat[body].reshape(3, 3).T).ravel())
    mj.mju_quat2Vel(angular, quat, 1.)
    return np.r_[target[:3, 3]-data.xpos[body], angular]


class ArmIK:
    def __init__(self, model, limits, flange, *, qpos=slice(0,7), dofs=slice(0,7)):
        self.qpos, self.dofs = qpos, dofs
        self.model = model
        self.data = mj.MjData(model)
        self.limits = limits
        self.flange = flange

    def solve(self, flange_target, seed):
        q = np.array(seed, dtype=float)
        jac = np.zeros((6, self.model.nv))
        for _ in range(200):
            self.data.qpos[self.qpos] = q
            mj.mj_kinematics(self.model, self.data)
            mj.mj_comPos(self.model, self.data)
            error = pose_error(self.data, self.flange, flange_target)
            if np.max(abs(error)) < 3e-6:
                return q
            mj.mj_jacBody(self.model, self.data, jac[:3], jac[3:], self.flange)
            j = jac[:, self.dofs]
            delta = j.T @ np.linalg.solve(j@j.T + np.eye(6)*2e-6, error)
            q = np.clip(q+delta/max(1., np.max(abs(delta))/.12), *self.limits.T)
        self.failure_residual = error.copy()
        raise ValueError("KinematicUnreachable")
