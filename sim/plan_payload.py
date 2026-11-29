"""Plan a MuJoCo Panda path for a bounded rigid payload mass."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from panda import Dynamics, PATH, make_model
from planning import refined_solve


def load_path(source):
    if source is None:
        return PATH
    data = json.loads(source.read_text())
    knots = np.asarray(data["knots"], dtype=float)
    waypoints = np.asarray(data["waypoints"], dtype=float)
    if knots.ndim != 1 or waypoints.shape != (len(knots), 7):
        raise ValueError("provide ordered spline knots and seven joint angles per waypoint")
    return CubicSpline(knots, waypoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-kg", type=float, required=True)
    parser.add_argument("--max-kg", type=float, required=True)
    parser.add_argument("--nodes", type=int, default=65, help="initial path grid size")
    parser.add_argument("--path", type=Path, help="JSON file with knots and waypoints")
    args = parser.parse_args()
    if not 0 < args.min_kg <= args.max_kg < float("inf"):
        parser.error("expected finite masses with 0 < min-kg <= max-kg")
    if not 3 <= args.nodes <= 4097:
        parser.error("nodes must be between 3 and 4097")
    try:
        path = load_path(args.path)
        lower = Dynamics(make_model(args.min_kg, path), path)
        upper = Dynamics(make_model(args.max_kg, path), path)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    grid = np.linspace(path.x[0], path.x[-1], args.nodes)
    profile, outcome, history = refined_solve(lower, grid, upper=upper)
    result = dict(
        interval_kg=[args.min_kg, args.max_kg], **outcome,
        audit_history=history, audit_tolerance=0.002,
    )
    if profile is not None:
        result["nodes"] = np.column_stack((profile.grid, profile.speed**2, profile.time)).tolist()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if profile is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
