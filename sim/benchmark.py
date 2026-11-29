"""Write paired trial results, resolution ablations and replay traces."""

import argparse
import csv
from hashlib import sha256
import json
import platform
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
import scipy

from panda import Dynamics, OVERLOAD, PAYLOADS, ROOT, TORQUE, make_model
from planning import audit, fixed_timing, prepare, reference_solve, refined_solve, rust_solve, static_violation, utilization
from replay import replay


def dense_ratios(dynamics, profile):
    if hasattr(profile, "grid"):
        return audit(dynamics, profile, interior=31).max(axis=0)
    return np.max([
        utilization(dynamics, *profile.state(t))
        for t in np.linspace(0, profile.duration, 3001)
    ], axis=0)


def p95(ns):
    # Exclude the first solve from the repeated-workspace distribution.
    return float(np.quantile(ns[1:], 0.95) / 1e6) if len(ns) > 1 else None


def run_trial(dynamics, mass, method, profile, output, timings=None):
    if profile is None:
        raise RuntimeError(f"{method} could not find a profile for {mass} kg")
    ratios = dense_ratios(dynamics, profile)
    trace = replay(dynamics, profile)
    np.savez_compressed(output / f"{method}-{mass:g}kg.npz", **vars(trace), duration=profile.duration)
    result = dict(
        method=method, mass_kg=mass, duration_s=profile.duration,
        plan_velocity_ratio=float(ratios[0]), plan_acceleration_ratio=float(ratios[1]),
        plan_torque_ratio=float(ratios[2]), **trace.metrics(),
    )
    if timings:
        result["solve_p95_ms"] = p95(timings)
        result["solve_first_ms"] = timings[0] / 1e6
    return result


def resolution_study(dynamics, repeats):
    rows = []
    for segments in (8, 16, 32, 64, 128, 256):
        grid = np.linspace(0, 1, segments + 1)
        profile, info = rust_solve(prepare(dynamics, grid), repeats)
        rows.append(dict(
            nodes=len(grid), duration_s=profile.duration,
            node_ratio=float(audit(dynamics, profile, interior=0).max()),
            dense_ratio=float(audit(dynamics, profile, interior=31).max()),
            solve_p95_ms=p95(info["solve_ns"]),
        ))
    adapted, _, history = refined_solve(dynamics, np.linspace(0, 1, 9))
    return rows, dict(
        rounds=history, duration_s=adapted.duration,
        independent_dense_ratio=float(audit(dynamics, adapted, interior=31).max()),
    )


def verify(trials, refinement, overload):
    for trial in trials:
        method = trial["method"]
        if method == "stale":
            continue
        assert max(trial[name] for name in (
            "plan_velocity_ratio", "plan_acceleration_ratio", "plan_torque_ratio",
        )) <= 1.002
        assert trial["peak_error_rad"] < 0.015, trial
        assert trial["final_error_rad"] < 0.001, trial
        assert trial["contact_steps"] == 0, trial
        assert trial["saturation_steps"] == 0, trial
        assert trial["peak_acceleration_ratio"] <= 1.0, trial
        assert trial["peak_velocity_ratio"] <= 1.0, trial
    for mass in PAYLOADS:
        quintic, reference, candidate = [
            next(trial for trial in trials if trial["mass_kg"] == mass and trial["method"] == method)
            for method in ("quintic", "toppra", "arctempo")
        ]
        assert abs(reference["duration_s"] - candidate["duration_s"]) < 2e-6
        assert candidate["duration_s"] < quintic["duration_s"]
    stale = next(trial for trial in trials if trial["method"] == "stale")
    assert stale["plan_torque_ratio"] > 1.05
    assert stale["saturation_steps"] > 0
    assert len(refinement["rounds"]) > 1
    assert refinement["independent_dense_ratio"] <= 1.002
    assert overload["static_hold"]["required_nm"] > overload["physical_limit_nm"]


def machine(extra_inputs=()):
    cpu = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    inputs = [
        ROOT / "Cargo.toml", ROOT / "Cargo.lock", *sorted((ROOT / "src").rglob("*.rs")),
        *[ROOT / "sim" / name for name in (
            "benchmark.py", "extrema.py", "fetch_model.sh", "panda.py", "planning.py", "replay.py", "requirements.txt",
        )],
    ]
    return dict(
        cpu=cpu, platform=platform.system(), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, mujoco=mj.__version__,
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        input_sha256={str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in (*inputs, *extra_inputs)},
        model_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT / ".vendor/menagerie",
        ).strip(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/benchmark")
    parser.add_argument("--repeats", type=int, default=101)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.repeats <= 10_000:
        parser.error("--repeats must be between 2 and 10000")
    args.out.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0, 1, 65)
    trials = []
    profiles = {}
    for mass in PAYLOADS:
        dynamics = Dynamics(make_model(mass))
        assert static_violation(dynamics) is None
        candidate, candidate_info = rust_solve(prepare(dynamics, grid), args.repeats)
        reference, reference_info = reference_solve(dynamics, grid, args.repeats)
        profiles[mass] = candidate
        for method, profile, timings in (
            ("quintic", fixed_timing(dynamics), None),
            ("toppra", reference, reference_info.get("solve_ns")),
            ("arctempo", candidate, candidate_info.get("solve_ns")),
        ):
            trials.append(run_trial(dynamics, mass, method, profile, args.out, timings))
        print(f"{mass:g} kg: {[(record['method'], round(record['duration_s'], 3)) for record in trials[-3:]]}")

    heavy = Dynamics(make_model(PAYLOADS[-1]))
    trials.append(run_trial(heavy, PAYLOADS[-1], "stale", profiles[PAYLOADS[0]], args.out))
    sweep, refinement = resolution_study(heavy, args.repeats)
    static = static_violation(Dynamics(make_model(OVERLOAD)))
    overload = dict(mass_kg=OVERLOAD, status="infeasible", static_hold=static,
                    physical_limit_nm=float(TORQUE[static["joint"] - 1]))
    if args.verify:
        verify(trials, refinement, overload)
    result = dict(
        machine=machine(), repeats=args.repeats, fixed_grid_nodes=len(grid),
        trials=trials, resolution=sweep, refinement=refinement, overload=overload,
    )
    (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    columns = list(dict.fromkeys(key for row in trials for key in row))
    with (args.out / "trials.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(trials)


if __name__ == "__main__":
    main()
