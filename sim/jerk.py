"""Compare rest-to-rest scalar motions with common speed and acceleration limits."""
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np
import ruckig
import toppra as ta
from toppra.algorithm import TOPPRA
from toppra.constraint import JointVelocityConstraint, JointAccelerationConstraint

from benchmark import machine
from panda import ROOT

DISTANCES = [0.01, 0.125, 0.5, 1., 2., 5.]
REPEATS = 51


def run(distance, v, a, j):
    request = dict(distances=[distance], speed=v, acceleration=a, jerk=j, repeats=REPEATS)
    arc, = json.loads(subprocess.check_output(
        [ROOT / "target/release/scurve"], input=json.dumps(request), text=True))
    inp = ruckig.InputParameter(1)
    inp.current_position, inp.target_position = [0.], [distance]
    inp.max_velocity, inp.max_acceleration, inp.max_jerk = [v], [a], [j]
    otg, traj = ruckig.Ruckig(1), ruckig.Trajectory(1)
    path = ta.SplineInterpolator([0., 1.], [[0.], [distance]])
    grid = np.linspace(0., 1., 257)
    solver = TOPPRA([JointVelocityConstraint([v]), JointAccelerationConstraint([a])],
                    path, gridpoints=grid, solver_wrapper="seidel")
    timings = dict(arc=arc["solve_ns"], ruckig=[], toppra=[])
    for _ in range(REPEATS):
        start = perf_counter_ns()
        status = otg.calculate(inp, traj)
        timings["ruckig"].append(perf_counter_ns() - start)
        assert status in (ruckig.Result.Working, ruckig.Result.Finished)
        start = perf_counter_ns()
        _, speed, _ = solver.compute_parameterization(0., 0.)
        timings["toppra"].append(perf_counter_ns() - start)
    top = float(np.sum(2*np.diff(grid)/(speed[1:] + speed[:-1])))
    # Integrate the CLI's jerk phases independently. Test inside each phase
    # and at all switches against the continuous Ruckig trajectory.
    t = x = vel = acc = 0.
    for width, jerk in arc["phases"]:
        for dt in np.linspace(0., width, 11):
            sample = [x + vel*dt + acc*dt**2/2 + jerk*dt**3/6,
                      vel + acc*dt + jerk*dt**2/2, acc + jerk*dt]
            np.testing.assert_allclose(sample, np.ravel(traj.at_time(t+dt)), atol=1e-8)
            assert abs(sample[1]) <= v+1e-9 and abs(sample[2]) <= a+1e-9 and abs(jerk) <= j
        x, vel, acc = sample
        t += width
    np.testing.assert_allclose([x, vel, acc, t, t], [distance, 0., 0., traj.duration, arc["duration"]], atol=1e-9)
    assert 0 < top <= t + 1e-6
    return dict(distance=distance, limits=[v,a,j], arc_s=t, ruckig_s=traj.duration, toppra_s=top,
                phases=arc["phases"], median_us={k:float(np.median(r[1:])/1000)
                                                 for k,r in timings.items()})


if __name__ == "__main__":
    cases = [run(d, v, 2., 8.) for v in (0.2, 1., 4.) for d in DISTANCES]
    out = ROOT / "build/p2/jerk.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(machine=machine([Path(__file__)]), repeats=REPEATS,
                                   cases=cases), indent=2, allow_nan=False)+"\n")
    print("Verified", len(cases), "rest-to-rest moves")
