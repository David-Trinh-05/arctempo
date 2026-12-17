"""Paired closed-loop ablation on the original interval plans."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from benchmark import machine
from benchmark_payload import (CORPUS, FINAL_ERROR_LIMIT, GRID_NODES, MASS_BANDS,
                               PEAK_ERROR_LIMIT, load_paths, plan_for)
from panda import ACCELERATION, VELOCITY, Dynamics, ROOT, make_model
from planning import Trajectory
from replay import replay

STRETCH = 1.03
MODES = ("midpoint", "oracle", "calibrated", "margin", "combined")


def identify(low, high, tau):
    """Project a static effort reading onto the line between two gravity models."""
    a, b = low.coefficients(low.path.x[0])[2], high.coefficients(high.path.x[0])[2]
    delta = b - a
    if delta @ delta < 1e-10 or tau.shape != a.shape or not np.isfinite(tau).all():
        raise ValueError("unobservable payload or invalid effort reading")
    weight = np.clip(delta @ (tau - a) / (delta @ delta), 0, 1)
    return float(low.payload_kg + weight * (high.payload_kg - low.payload_kg))


def excursion(trace, values, limits):
    ratio = abs(values) / limits
    i, j = np.unravel_index(ratio.argmax(), ratio.shape)
    hits = np.flatnonzero((ratio > 1).any(axis=1))
    return dict(joint=int(j + 1), time_s=float(trace.times[i]),
                first_s=float(trace.times[hits[0]]) if len(hits) else None,
                steps=len(hits), signed_peak=float(values[i, j]))


def run(item):
    record, path = item
    rows, stress = [], []
    for a, b in MASS_BANDS:
        def model(mass):
            return Dynamics(make_model(mass, path), path)
        low, mid, high = map(model, (a, (a+b)/2, b))
        plan, info = plan_for(low, high, np.linspace(*path.x[[0, -1]], GRID_NODES), 2)
        if plan is not None:
            slow = Trajectory(plan.grid, plan.speed / STRETCH, plan.time * STRETCH)
        for plant in (low, mid, high):
            case = dict(path=record["id"], split=record["split"], interval=[a, b],
                        actual_kg=plant.payload_kg)
            if plan is None:
                rows.append(dict(**case, status=info["status"]))
                continue
            # Synthetic static effort sensor. The estimator receives only
            # the rounded observation, the two endpoint models and the pose.
            reading = np.round(plant.coefficients(path.x[0])[2], 1)
            calibrated = model(identify(low, high, reading))
            trials = {}
            for mode, ctrl in zip(MODES, (mid, plant, calibrated, mid, calibrated)):
                profile = slow if mode in ("margin", "combined") else plan
                trace = replay(plant, profile, controller=ctrl)
                trials[mode] = dict(
                    duration_s=profile.duration, controller_kg=ctrl.payload_kg,
                    velocity=excursion(trace, trace.velocity, VELOCITY),
                    acceleration=excursion(trace, trace.acceleration, ACCELERATION),
                    **trace.metrics())
            rows.append(dict(**case, status="executed", trials=trials))
        if record["split"] == "evaluation" and plan is not None:
            # Probe the two untested quartiles. A coherent effort bias is
            # harder to distinguish from a mass change than random noise.
            direction = np.sign(high.coefficients(path.x[0])[2] - low.coefficients(path.x[0])[2])
            for fraction in (0.25, 0.75):
                plant = model(a + fraction * (b - a))
                for bias in (0., -0.5, 0.5, -1.5, 1.5):
                    reading = np.round(plant.coefficients(path.x[0])[2] + bias * direction, 1)
                    calibrated = model(identify(low, high, reading))
                    metrics = replay(plant, slow, controller=calibrated).metrics()
                    stress.append(dict(path=record["id"], interval=[a, b], bias_nm=bias,
                                       actual_kg=plant.payload_kg, controller_kg=calibrated.payload_kg,
                                       **metrics))
    return rows, stress


def summarize(rows):
    out = {}
    for mode in MODES:
        runs = [r["trials"][mode] for r in rows if "trials" in r]
        out[mode] = dict(
            executed=len(runs), refused=len(rows)-len(runs),
            saturation=sum(r["saturation_steps"] > 0 for r in runs),
            tracking_failures=sum(r["peak_error_rad"] > PEAK_ERROR_LIMIT or
                                  r["final_error_rad"] > FINAL_ERROR_LIMIT for r in runs),
            worst_error_rad=max(r["peak_error_rad"] for r in runs),
            **{f"{k}_overruns": sum(r[k]["steps"] > 0 for r in runs)
               for k in ("velocity", "acceleration")},
            **{f"max_{k}_ratio": max(r[f"peak_{k}_ratio"] for r in runs)
               for k in ("velocity", "acceleration")})
    return out


def verify(rows):
    baseline = json.loads((ROOT / "docs/results/payload.json").read_text())
    old = {(r["path"], r["min_kg"], r["actual_kg"]): r
           for r in baseline["trials"] if r["method"] == "interval"}
    for row in rows:
        reference = old.pop((row["path"], row["interval"][0], row["actual_kg"]))
        assert reference["status"] == row["status"]
        if "trials" not in row:
            continue
        for metric in ("peak_acceleration_ratio", "peak_velocity_ratio", "duration_s"):
            np.testing.assert_allclose(row["trials"]["midpoint"][metric], reference[metric],
                                       rtol=1e-6, atol=1e-9)
        assert all(t["contact_steps"] == 0 for t in row["trials"].values())
    assert not old
    stats = summarize([r for r in rows if r["split"] == "evaluation"])
    final = stats["combined"]
    assert final["executed"] == 42 and not final["saturation"] and not final["tracking_failures"]
    for k in ("velocity_overruns", "acceleration_overruns"):
        assert final[k] == 0 < stats["midpoint"][k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "build/p2/tracking.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        batches = list(pool.map(run, load_paths()))
    rows = [r for group, _ in batches for r in group]
    stress = [r for _, group in batches for r in group]
    assert len(stress) == 140
    summary = {s: summarize([r for r in rows if r["split"] == s])
               for s in ("development", "evaluation")}
    print(json.dumps(summary, indent=2), flush=True)
    verify(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(machine=machine([Path(__file__), CORPUS,
        ROOT / "sim/benchmark_payload.py"]), summary=summary, cases=rows, quartiles=stress),
        indent=2, allow_nan=False) + "\n")
