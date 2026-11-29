"""Compare point-estimate, interval and exact-mass retiming on fixed path families."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from scipy.interpolate import CubicSpline

from benchmark import machine, p95
from panda import Dynamics, ROOT, make_model
from planning import audit_extrema, plan_payload_interval, refined_solve
from replay import replay

CORPUS = ROOT / "sim/data/payload_paths.json"
MASS_BANDS = ((1.2, 3.0), (3.0, 7.0))
METHODS = ("estimate", "interval", "exact_mass")
GRID_NODES = 129
PEAK_ERROR_LIMIT = 0.05
FINAL_ERROR_LIMIT = 0.03
AUDIT_TOLERANCE = 0.002


def load_paths(source=CORPUS):
    corpus = json.loads(source.read_text())
    for record in corpus["paths"]:
        yield record, CubicSpline(corpus["knots"], record["waypoints"])


def plan_for(lower, upper, grid, repeats):
    plan, info, history = refined_solve(lower, grid, upper=upper, tolerance=AUDIT_TOLERANCE)
    if plan is None:
        return None, info
    # Time the hot solver on the audited grid. All methods use the same
    # initial grid and refinement rule before their final timing run.
    plan, info = plan_payload_interval(lower, upper, plan.grid, repeats)
    return plan, dict(**info, nodes=len(plan.grid), refinements=len(history) - 1)


def run_motion(plant, controller, plan, info):
    if plan is None:
        return dict(status=info["status"], diagnostic=info)
    ratios = audit_extrema(plant, plan, interior=31).max(axis=0)
    trace = replay(plant, plan, controller=controller)
    metrics = trace.metrics()
    return dict(
        status="executed",
        duration_s=plan.duration,
        solve_p95_ms=p95(info["solve_ns"]),
        final_grid_nodes=info["nodes"], refinements=info["refinements"],
        plan_velocity_ratio=float(ratios[0]),
        plan_acceleration_ratio=float(ratios[1]),
        plan_torque_ratio=float(ratios[2]),
        tracking_pass=metrics["peak_error_rad"] <= PEAK_ERROR_LIMIT
        and metrics["final_error_rad"] <= FINAL_ERROR_LIMIT,
        **metrics,
    )


def run_path(record, path, repeats, bands=MASS_BANDS):
    grid = np.linspace(path.x[0], path.x[-1], GRID_NODES)
    models = {}
    for lower, upper in bands:
        estimate = (lower + upper) / 2
        for mass in (lower, estimate, upper):
            if mass not in models:
                models[mass] = Dynamics(make_model(mass, path), path)
        controller = models[estimate]
        nominal = plan_for(controller, controller, grid, repeats)
        interval = plan_for(models[lower], models[upper], grid, repeats)
        for actual in (lower, estimate, upper):
            plant = models[actual]
            exact = nominal if actual == estimate else plan_for(plant, plant, grid, repeats)
            for method, setup in zip(METHODS, (nominal, interval, exact)):
                yield dict(
                    path=record["id"], family=record["family"], split=record["split"],
                    min_kg=lower, max_kg=upper, estimated_kg=estimate, actual_kg=actual,
                    method=method, **run_motion(plant, controller, *setup),
                )


def summary(trials):
    result = {}
    for method in METHODS:
        rows = [t for t in trials if t["method"] == method]
        executed = [t for t in rows if t["status"] == "executed"]
        incurred = [t["solve_p95_ms"] for t in executed if t["solve_p95_ms"] is not None]
        result[method] = dict(
            offered=len(rows), executed=len(executed),
            refused=len(rows) - len(executed),
            saturation_runs=sum(t["saturation_steps"] > 0 for t in executed),
            tracking_failures=sum(not t["tracking_pass"] for t in executed),
            plant_velocity_overruns=sum(t["peak_velocity_ratio"] > 1 for t in executed),
            plant_acceleration_overruns=sum(t["peak_acceleration_ratio"] > 1 for t in executed),
            refined_runs=sum(t["refinements"] > 0 for t in executed),
            reference_torque_overruns=sum(t["plan_torque_ratio"] > 1 + AUDIT_TOLERANCE for t in executed),
            median_case_solve_p95_ms=float(np.median(incurred)) if incurred else None,
        )
    return result


def paired_cases(trials):
    grouped = defaultdict(dict)
    for t in trials:
        grouped[t["path"], t["min_kg"], t["max_kg"], t["actual_kg"]][t["method"]] = t
    return list(grouped.values())


def paired_summary(trials):
    comparable = [
        pair for pair in paired_cases(trials)
        if all(row["status"] == "executed" for row in pair.values())
    ]
    out = summary([row for case in comparable for row in case.values()])
    delta = [
        100 * (case["interval"]["duration_s"] / case["estimate"]["duration_s"] - 1)
        for case in comparable
    ]
    slowed = [change for change in delta if change > 1e-6]
    return dict(
        cases=len(comparable), methods=out, slowed_cases=len(slowed),
        median_slowed_time_change_pct=float(np.median(slowed)) if slowed else None,
        median_interval_time_change_pct=float(np.median(delta)) if delta else None,
        max_interval_time_change_pct=float(max(delta)) if delta else None,
    )


def verify(trials):
    evaluation = [t for t in trials if t["split"] == "evaluation"]
    comparison = paired_summary(evaluation)
    assert len({t["path"] for t in evaluation}) == 9
    assert comparison["methods"]["estimate"]["saturation_runs"] > 0
    assert comparison["methods"]["interval"]["saturation_runs"] == 0
    assert summary(evaluation)["interval"]["refused"] > 0
    for case in paired_cases(trials):
        assert set(case) == set(METHODS), case
        nominal, interval, exact = (case[m] for m in METHODS)
        if interval["status"] != "executed":
            continue
        assert nominal["status"] == exact["status"] == "executed", case
        assert max(interval[k] for k in (
            "plan_velocity_ratio", "plan_acceleration_ratio", "plan_torque_ratio",
        )) <= 1 + AUDIT_TOLERANCE, interval
        assert interval["contact_steps"] == 0, interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/payload")
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.repeats <= 10_000:
        parser.error("--repeats must be between 2 and 10000")
    trials = []
    for record, path in load_paths():
        trials.extend(run_path(record, path, args.repeats))
        print(f"Completed {record['id']}", flush=True)
    if args.verify:
        verify(trials)
    evaluation = [row for row in trials if row["split"] == "evaluation"]
    args.out.mkdir(parents=True, exist_ok=True)
    results = dict(
        machine=machine(extra_inputs=[Path(__file__), CORPUS]),
        repeats=args.repeats, initial_grid_nodes=GRID_NODES, peak_error_limit_rad=PEAK_ERROR_LIMIT,
        final_error_limit_rad=FINAL_ERROR_LIMIT, evaluation=summary(evaluation),
        paired_evaluation=paired_summary(evaluation), trials=trials,
    )
    (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results["paired_evaluation"], indent=2))


if __name__ == "__main__":
    main()
