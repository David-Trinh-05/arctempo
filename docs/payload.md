# Retiming with a payload mass interval

The payload planner takes a lower and upper mass bound for one rigidly attached object. The Panda adapter keeps the object's geometry, center of mass and attachment transform fixed. It scales the object's inertia with mass. At a given path state under this model, inverse dynamics are affine in mass. For each joint, the signed torque at an intermediate mass is the same convex combination of the two endpoint torques. It follows that the two torque bounds at each endpoint imply the same bounds for all intermediate masses at a constrained path state. [Robot dynamics and inertial parameters](https://underactuated.mit.edu/sysid.html) · [Reachability-based path parameterization](https://arxiv.org/abs/1707.07239)

ArcTempo computes velocity and acceleration constraints once and appends torque rows from the two endpoint models at each node. The existing Rust solver intersects all rows during its backward and forward passes. A zero-width interval runs the nominal solver. Before retiming, the adapter evaluates the static gravity load at both rest poses for both endpoint masses. A failed static hold returns the joint, mass, path position, required torque and planning limit.

## Between-node audit

Within a trajectory stage, squared path speed is affine in path position. The audit splits at each stage boundary and at each interior spline knot. Within each resulting piece:

- Joint velocity is the product of a quadratic tangent and the square root of an affine function. The derivative of squared joint velocity is twice the product of the tangent and joint acceleration. An interior maximum of nonzero absolute velocity can therefore occur where joint acceleration vanishes.
- Joint acceleration is a quadratic polynomial in path position. Its maximum absolute value is attained at an endpoint or at its stationary point inside the piece.

The implementation evaluates the resulting candidates in float64. It evaluates each side of an acceleration jump independently. The torque check samples both segment endpoints and seven interior positions per segment during refinement. If a normalized ratio exceeds 1.002, the planner bisects the affected stages and retries, up to six times. The interval audit checks both endpoint models. A result that remains over the threshold returns an audit failure. The benchmark reevaluates the executed reference using 31 interior torque samples per stage. The polynomial checks apply to the reference kinematics. The sampled torque audit and closed-loop tracking results have the resolution of the stated experiments. [Extrema implementation](../sim/extrema.py) · [Regression tests](../sim/check_extrema.py)

## Evaluation protocol

The fixed corpus contains 12 joint-space splines from three path families covering cross-body transfer, lift and outward reach. The report uses nine evaluation paths. The other three serve as development examples. Each evaluation path receives two declared mass intervals, 1.2–3.0 kg and 3.0–7.0 kg. The second interval is a simulation stress test. The plant takes each endpoint and the midpoint, for 54 evaluation scenarios. The payload remains rigidly attached throughout. [Path corpus](../sim/data/payload_paths.json)

Each scenario offers the same path to three planners. The first receives the midpoint mass, the second receives the interval, and the third receives the actual plant mass. All three start with the same 129-node grid, use the same refinement policy on their input models and replay against the same plant. The feedback controller receives the midpoint mass in all three runs. The exact-mass comparator has privileged information at the planning stage only. Physical torque clipping, feedback gains, and simulation time step are common. The tracking threshold is 0.05 rad peak absolute joint error and 0.03 rad after 0.4 s of settling.

The report counts refusals across all offered scenarios and compares motion duration on the subset accepted by all three planners. The solver timer measures repeated Rust solves on the final grid after constraint preparation. It excludes refinement, Python process overhead and simulation. Plant velocity and acceleration excursions are recorded separately from reference checks and torque saturation. [Machine metadata and trial data](results/payload.json)

## Measured tradeoffs

On the 42 paired evaluation scenarios, interval retiming removed all five torque saturation cases and all four tracking failures observed with estimation only. The median change in planned cycle time was zero. Fifteen cases took longer, with a median increase of 6.47% and maximum increase of 31.84%. The median per-case p95 for the Rust solver was 1.18 ms for interval planning and 0.55 ms for midpoint planning on the recorded machine.

Four stress-band path/interval combinations were refused because the upper mass exceeded the configured planning limit at the destination hold. Each combination represents three possible plant masses, for 12 refused scenarios. Exact-mass retiming refused the four upper-mass scenarios. This is the availability cost of rejecting an interval whose full range cannot be supported.

The plant can exceed a kinematic envelope when its mass differs from the controller model. Interval replay exceeded velocity in 10 cases and acceleration in 28, even though all 42 references passed the audit. The maximum observed ratios were 1.012 for velocity and 1.515 for acceleration. In this test, retiming reduced saturation while imperfect plant tracking remained measurable. [Full trial records](results/payload.json)

## Reproduce

Set up the Panda model and build the Rust CLI using the [README](../README.md). Then run the tests, plan an interval and reproduce the report.

~~~sh
python sim/check_payload.py
python sim/check_extrema.py
python sim/plan_payload.py --min-kg 3 --max-kg 7 --nodes 17
python sim/benchmark_payload.py --verify
python sim/plot_payload.py
~~~

Specify an initial grid size with `--nodes` and an optional path JSON with `--path`. The JSON supplies an ordered `knots` array and a `waypoints` matrix with seven joint angles in radians per knot. A result includes the interval and the per-round peak ratio. For a feasible plan, `nodes` contains path position, squared path speed and time in seconds. A refused or unaudited profile returns status code 2 and its diagnostic.
