"""Common experiment inputs, solver adapters and trajectory checks."""

from dataclasses import dataclass
from functools import cached_property
import json
import subprocess
from time import perf_counter_ns

import numpy as np
import toppra as ta
from toppra.algorithm import TOPPRA
from toppra.constraint import (
    DiscretizationType, JointAccelerationConstraint, JointTorqueConstraint,
    JointVelocityConstraint,
)

from panda import (
    PLANNING_ACCELERATION, KNOTS, PATH, PATH_SPEED_CAP, PLANNING_TORQUE, ROOT,
    PLANNING_VELOCITY, WAYPOINTS,
)

BINARY = ROOT / "target/release/arctempo"
LABELS = [
    f"{quantity} joint {joint + 1} {bound}"
    for quantity in ["acceleration", "torque"]
    for joint in range(7)
    for bound in ["upper", "lower"]
]


@dataclass
class Trajectory:
    grid: np.ndarray
    speed: np.ndarray
    time: np.ndarray

    @classmethod
    def from_speeds(cls, grid, speed):
        times = np.r_[0, np.cumsum(2 * np.diff(grid) / (speed[:-1] + speed[1:]))]
        return cls(grid, speed, times)

    @property
    def duration(self):
        return float(self.time[-1])

    @cached_property
    def acceleration(self):
        return np.diff(self.speed**2) / (2 * np.diff(self.grid))

    def state(self, t):
        if t >= self.duration:
            return self.grid[-1], self.speed[-1], 0.0
        i = self.time.searchsorted(t, side="right") - 1
        dt = t - self.time[i]
        u = self.acceleration[i]
        return self.grid[i] + dt * (self.speed[i] + 0.5 * u * dt), self.speed[i] + u * dt, u


@dataclass
class Quintic:
    duration: float

    def state(self, t):
        r = min(t / self.duration, 1.0)
        return (
            r**3 * (10 + r * (-15 + 6 * r)),
            30 * r**2 * (1 - r)**2 / self.duration,
            60 * r * (1 - r) * (1 - 2 * r) / self.duration**2,
        )


def prepare(dynamics, grid):
    nodes = []
    for s in grid:
        q1, q2 = PATH(s, 1), PATH(s, 2)
        active = abs(q1) > 1e-12
        cap = min(PATH_SPEED_CAP**2, np.min((PLANNING_VELOCITY[active] / q1[active])**2, initial=np.inf))
        rows = []
        for offset, a, b, c, limit in [
            (0, q1, q2, np.zeros(7), PLANNING_ACCELERATION),
            (14, *dynamics.coefficients(s), PLANNING_TORQUE),
        ]:
            for j in range(7):
                rows.append((a[j], b[j], limit[j] - c[j], offset + 2 * j))
                rows.append((-a[j], -b[j], limit[j] + c[j], offset + 2 * j + 1))
        nodes.append(dict(s=s, max_x=cap, rows=rows))
    return nodes


def rust_solve(nodes, repeat=1):
    result = subprocess.run(
        [BINARY], input=json.dumps(dict(nodes=nodes, repeat=repeat), allow_nan=False),
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    outcome = json.loads(result.stdout)
    if outcome["status"] != "feasible":
        label = outcome.get("label")
        outcome["constraint"] = LABELS[label] if label is not None else None
        return None, outcome
    grid, x, time = np.array(outcome.pop("nodes")).T
    return Trajectory(grid, np.sqrt(x), time), outcome


def reference_solve(dynamics, grid, repeat=1):
    constraints = [
        JointVelocityConstraint(PLANNING_VELOCITY),
        JointAccelerationConstraint(PLANNING_ACCELERATION, DiscretizationType.Interpolation),
        JointTorqueConstraint(
            dynamics.inverse, np.c_[-PLANNING_TORQUE, PLANNING_TORQUE], np.zeros(7),
            DiscretizationType.Interpolation,
        ),
    ]
    path = ta.SplineInterpolator(KNOTS, WAYPOINTS)
    method = TOPPRA(constraints, path, gridpoints=grid, solver_wrapper="seidel")
    timings = []
    for _ in range(repeat):
        begin = perf_counter_ns()
        _, speeds, _ = method.compute_parameterization(0, 0)
        timings.append(perf_counter_ns() - begin)
    if speeds is None or not np.isfinite(speeds).all():
        return None, dict(status="infeasible")
    return Trajectory.from_speeds(grid, speeds), dict(status="feasible", solve_ns=timings)


def static_violation(dynamics):
    """A mandatory rest boundary must support gravity even after retiming."""
    for endpoint in [0.0, 1.0]:
        gravity = dynamics.coefficients(endpoint)[2]
        index = int(np.argmax(abs(gravity) / PLANNING_TORQUE))
        if abs(gravity[index]) > PLANNING_TORQUE[index]:
            return dict(
                s=endpoint, joint=index + 1, required_nm=abs(gravity[index]),
                planning_limit_nm=PLANNING_TORQUE[index],
            )
    return None


def evaluate(dynamics, s, speed, acceleration):
    q = PATH(s)
    qd = PATH(s, 1) * speed
    qdd = PATH(s, 2) * speed**2 + PATH(s, 1) * acceleration
    return q, qd, qdd, dynamics.inverse(q, qd, qdd)


def utilization(dynamics, s, speed, acceleration):
    _, qd, qdd, effort = evaluate(dynamics, s, speed, acceleration)
    return np.array([
        np.max(abs(qd) / PLANNING_VELOCITY), np.max(abs(qdd) / PLANNING_ACCELERATION),
        np.max(abs(effort) / PLANNING_TORQUE),
    ])


def audit(dynamics, trajectory, interior=7):
    """Evaluate both one-sided accelerations and samples inside each stage."""
    ratios = []
    for i, acceleration in enumerate(trajectory.acceleration):
        left, right = trajectory.grid[i:i + 2]
        x_left, x_right = trajectory.speed[i:i + 2] ** 2
        ratios.append(np.max([
            utilization(dynamics, left + fraction * (right - left),
                        np.sqrt((1 - fraction) * x_left + fraction * x_right), acceleration)
            for fraction in np.linspace(0, 1, interior + 2)
        ], axis=0))
    return np.array(ratios)


def refined_solve(dynamics, grid, tolerance=0.002, max_rounds=6):
    history = []
    for _ in range(max_rounds + 1):
        trajectory, info = rust_solve(prepare(dynamics, grid))
        if trajectory is None:
            return None, info, history
        ratios = audit(dynamics, trajectory)
        peak = float(ratios.max())
        history.append(dict(nodes=len(grid), max_ratio=peak))
        bad = np.max(ratios, axis=1) > 1 + tolerance
        if not np.any(bad):
            return trajectory, info, history
        grid = np.sort(np.r_[grid, ((grid[:-1] + grid[1:]) / 2)[bad]])
    return None, dict(status="audit_failed"), history


def fixed_timing(dynamics):
    """Find a short feasible quintic using the same dense check for every load."""
    samples = [Quintic(1.0).state(t) for t in np.linspace(0, 1, 801)]
    static = np.array([dynamics.coefficients(s)[2] for s, _, _ in samples])
    dynamic = np.array([
        evaluate(dynamics, s, speed, acceleration)[3]
        for s, speed, acceleration in samples
    ]) - static
    peak_velocity = np.max([abs(PATH(s, 1) * sd) / PLANNING_VELOCITY for s, sd, _ in samples])
    peak_acceleration = np.max([
        abs(PATH(s, 2) * sd**2 + PATH(s, 1) * u) / PLANNING_ACCELERATION for s, sd, u in samples
    ])
    # All sampled limits are affine in 1 / duration². Intersect them exactly
    # so a torque bound that requires dynamic compensation is handled as well.
    lower, upper = 0.0, min(1 / peak_velocity**2, 1 / peak_acceleration)
    for value, slope, bound in zip(static.flat, dynamic.flat, np.broadcast_to(PLANNING_TORQUE, static.shape).flat):
        if abs(slope) < 1e-12:
            if abs(value) > bound:
                return None
            continue
        first, second = sorted(((-bound - value) / slope, (bound - value) / slope))
        lower, upper = max(lower, first), min(upper, second)
    return Quintic(1 / np.sqrt(upper)) if upper > 0 and upper >= lower else None
