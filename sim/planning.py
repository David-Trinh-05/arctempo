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

from extrema import kinematic_extrema
from panda import (
    PATH_SPEED_CAP, PLANNING_ACCELERATION, PLANNING_TORQUE, PLANNING_VELOCITY, ROOT,
)

BINARY = ROOT / "target/release/arctempo"
LABELS = [
    f"{quantity} joint {joint + 1} {bound}"
    for quantity in ["acceleration", "torque", "torque at upper payload mass"]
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


def bound_rows(offset, a, b, c, limit):
    for joint in range(len(limit)):
        yield a[joint], b[joint], limit[joint] - c[joint], offset + 2 * joint
        yield -a[joint], -b[joint], limit[joint] + c[joint], offset + 2 * joint + 1


def prepare(dynamics, grid, *, upper=None):
    """Discretize kinematics once and torque for each supplied endpoint model."""
    nodes = []
    for s in grid:
        q1, q2 = dynamics.path(s, 1), dynamics.path(s, 2)
        active = abs(q1) > 1e-12
        cap = min(PATH_SPEED_CAP**2, np.min((PLANNING_VELOCITY[active] / q1[active])**2, initial=np.inf))
        rows = list(bound_rows(0, q1, q2, np.zeros_like(q1), PLANNING_ACCELERATION))
        rows.extend(bound_rows(14, *dynamics.coefficients(s), PLANNING_TORQUE))
        if upper is not None:
            rows.extend(bound_rows(28, *upper.coefficients(s), PLANNING_TORQUE))
        nodes.append(dict(s=s, max_x=cap, rows=rows))
    return nodes


def plan_payload_interval(lower, upper, grid, repeat=1):
    """Retime one path for all masses between two models of the same rigid load."""
    if lower.path is not upper.path or lower.payload_kg > upper.payload_kg:
        raise ValueError("expected ordered mass endpoints on the same path")
    grid = np.asarray(grid, dtype=float)
    if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0) or grid[0] != lower.path.x[0]
            or grid[-1] != lower.path.x[-1]):
        raise ValueError("expected an increasing grid that spans the entire path")
    models = (lower,) if lower.payload_kg == upper.payload_kg else (lower, upper)
    for model in models:
        hold = static_violation(model)
        if hold is not None:
            return None, dict(status="static_hold", payload_kg=model.payload_kg, **hold)
    return rust_solve(prepare(lower, grid, upper=models[1] if len(models) > 1 else None), repeat)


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
    path = ta.SplineInterpolator(dynamics.path.x, dynamics.path(dynamics.path.x))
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
    for endpoint in (dynamics.path.x[0], dynamics.path.x[-1]):
        gravity = dynamics.coefficients(endpoint)[2]
        index = int(np.argmax(abs(gravity) / PLANNING_TORQUE))
        if abs(gravity[index]) > PLANNING_TORQUE[index]:
            return dict(
                s=endpoint, joint=index + 1, required_nm=abs(gravity[index]),
                planning_limit_nm=PLANNING_TORQUE[index],
            )
    return None


def evaluate(dynamics, s, speed, acceleration):
    path = dynamics.path
    q = path(s)
    qd = path(s, 1) * speed
    qdd = path(s, 2) * speed**2 + path(s, 1) * acceleration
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


def audit_extrema(dynamics, trajectory, interior=7):
    """Check polynomial kinematics at extrema and torque at sampled points."""
    sampled_torque = audit(dynamics, trajectory, interior=interior)[:, 2]
    return np.column_stack((kinematic_extrema(dynamics.path, trajectory), sampled_torque))


def refined_solve(dynamics, grid, tolerance=0.002, max_rounds=6, *, upper=None):
    history = []
    for _ in range(max_rounds + 1):
        if upper is None:
            trajectory, info = rust_solve(prepare(dynamics, grid))
        else:
            trajectory, info = plan_payload_interval(dynamics, upper, grid)
        if trajectory is None:
            return None, info, history
        ratios = audit_extrema(dynamics, trajectory)
        if upper is not None and upper.payload_kg != dynamics.payload_kg:
            ratios = np.maximum(ratios, audit_extrema(upper, trajectory))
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
    peak_velocity = np.max([abs(dynamics.path(s, 1) * sd) / PLANNING_VELOCITY for s, sd, _ in samples])
    peak_acceleration = np.max([
        abs(dynamics.path(s, 2) * sd**2 + dynamics.path(s, 1) * u) / PLANNING_ACCELERATION for s, sd, u in samples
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
