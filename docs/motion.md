# Why did the arm exceed its acceleration limit?

The [interval planner](payload.md) passed its reference checks in all 42 accepted evaluation runs. The MuJoCo arm exceeded a joint acceleration limit in 28. The worst event was the **first 1 ms step** of lift-3. The controller assumed 5 kg, the simulated load was 3 kg, and joint 2 accelerated at −9.088 rad/s² against a 6 rad/s² limit. A small position error can hide a large acceleration transient.

![Acceleration overruns by controller and payload path around a box](media/motion.png)

The two panels use separate experiments. The left compares controllers on fixed plans. The right projects one payload center path onto the y–z plane. The contact checks use the full 3D model.

## Which change helped?

I reran the original 12 paths, keeping the three development paths separate. Nine evaluation paths × two bands × three masses give 54 cases. Four path and band pairs failed the endpoint hold check, excluding 12 cases in every row. I checked each baseline duration and both peak ratios against the original interval records. All rows use the same 1 ms step, feedback gains and torque clipping. The 3% rows stretch motion time, leaving the 0.4 s settling period unchanged.

| Controller and timing | Velocity overruns | Acceleration overruns | Worst acceleration / limit | Worst joint error |
|---|---:|---:|---:|---:|
| Midpoint mass | 10/42 | 28/42 | 1.515 | 10.984 mrad |
| Midpoint, 3% more time | 0/42 | 14/42 | 1.465 | 10.637 mrad |
| Exact mass supplied to controller | 0/42 | 6/42 | 1.022 | 0.412 mrad |
| Static calibration | 0/42 | 6/42 | 1.022 | 0.442 mrad |
| Calibration, 3% more time | 0/42 | 0/42 | 0.953 | 0.410 mrad |

No row triggered saturation or failed the original tracking thresholds. An overrun counts any sample strictly above the configured limit. The midpoint runs accumulated 1,891 steps with at least one acceleration overrun. Joint numbers start at one. Acceleration time labels mark the start of a simulation step.

Even exact mass leaves six excursions. Mass mismatch explains much of the difference, while finite-step integration and tracking near acceleration switches remain possible sources of error. The experiment does not isolate those two effects. The original evaluation results informed the study design, so this is a paired follow-up on known paths.

### Calibration and the cost of bias

For gravity torques at the interval endpoints, let Δ = τ_high − τ_low. I simulated a static effort reading y at the initial pose by rounding plant gravity torques to 0.1 Nm. The estimator uses only y and the endpoint models. It projects (y − τ_low) onto Δ, divides by Δ·Δ, clips the coefficient to [0, 1] and interpolates mass. An unobservable direction fails explicitly. The inferred mass updates inverse dynamics and inertia-weighted feedback. Dividing reference speeds by 1.03 and multiplying timestamps by 1.03 reduces reference acceleration by a factor of 1/1.03².

For a separate stress test I placed the payload at 25% and 75% of the 14 accepted path and band pairs. Each of the 28 moves was replayed with five synthetic offsets. Before rounding, each joint received the listed bias multiplied by the sign of its gravity torque change with mass.

| Bias per sensitive joint | Peak mass error | Peak acceleration / limit | Overruns |
|---|---:|---:|---:|
| −1.5 Nm | 0.669 kg | 0.980 | 0/28 |
| −0.5 Nm | 0.227 kg | 0.953 | 0/28 |
| 0 Nm | 0.011 kg | 0.952 | 0/28 |
| +0.5 Nm | 0.220 kg | 0.995 | 0/28 |
| +1.5 Nm | 0.662 kg | 1.130 | **14/28** |

A coherent error can look like extra mass. This is a sensitivity test with a rigid payload and a known center of mass. Hardware friction, sensor bias distributions, calibration time and payload slip remain unmeasured. The original planner defaults are unchanged. [Estimator and experiment](../sim/tracking.py) · [All runs, peak times, joints and overrun counts](results/tracking.json)

## A separate jerk-limited solver

The [Rust S-curve](../src/scurve.rs) moves a positive scalar distance between two rest states with zero endpoint acceleration. A symmetric sequence of signed jerk phases ramps acceleration up, holds, ramps down, cruises and mirrors the first half. If the move is too short to cruise, the solver removes cruise, then reduces the acceleration plateau to zero if needed. For ramp time r and plateau h, distance without cruise is a(r + h)(2r + h). When h = 0 and peak acceleration is below the cap, r = (distance / (2 × jerk))^(1/3).

I tested six distances from 0.01 to 5 m with speed caps 0.2, 1 and 4 m/s, acceleration 2 m/s² and jerk 8 m/s³. Across **18 scalar moves**, durations matched Ruckig within 1 ns. Independent integration checks position, velocity and acceleration at each phase boundary and nine interior points. The median paired duration increase over TOPPRA was **17.95%**. TOPPRA used 257 grid points with only velocity and acceleration limits. Its piecewise acceleration can jump. The duration difference illustrates the cost of the additional constraints for these examples.

The [trial file](results/jerk.json) reports median solve times after discarding the first of 51 calls. Rust timing surrounds construction in process. Ruckig and TOPPRA timing includes Python calls with prepared problems. Timer overhead matters for such short solves. These measurements cannot establish library speed rankings. [Comparison code](../sim/jerk.py)

The scalar solver is useful for straight segments with a stop at each corner. The original reachability solver still handles curved paths and torque limits. Scalar jerk limits alone do not constrain joint jerk along a curved spline.

## Finding a path around a box

I used MuJoCo forward kinematics to define a payload pose and solved bounded numerical IK from a perturbed posture. Straight joint interpolation collides with the barrier. Two search trees alternately extend and connect in seven joint coordinates. A greedy shortcut stage checks edges every 0.02 rad or less in joint-space norm. A natural cubic spline through the retained nodes must pass 2,001 sampled configuration checks before retiming.

The existing Rust reachability solver retimes the spline with a known 1.2 kg payload. After a 3% time allowance I audit velocity, acceleration and sampled torque, then test the executed joint positions, contacts, tracking and torque saturation. **12/12 seeds** passed for this single start, goal and box. Median polyline length decreased from 4.132 to 2.718 rad after shortcuts. Median motion duration was 1.350 s.

This is a sampled collision check for one static scene with the model's self-contact settings, floor and workpiece. The IK target was constructed from a reachable pose. Different scenes, continuous clearance guarantees and physical operation remain open. [Planner](../sim/obstacles.py) · [Seeds, retained nodes and replay metrics](results/obstacles.json)

## Reproduce

Follow the [build instructions](../README.md#run-it), then run from the repository root.

~~~sh
cargo test --locked --all-features
python sim/check_motion.py
python sim/tracking.py --jobs 2
python sim/jerk.py
python sim/obstacles.py
python sim/plot_motion.py
echo '{"distances":[0.5,2],"speed":1,"acceleration":2,"jerk":8}' | target/release/scurve
~~~

The three studies write to the build/p2 directory. The plot reads the published JSON files under docs/results. The scurve CLI returns one profile per distance, including duration, seven (seconds, signed jerk) pairs and timing samples. Limits use consistent scalar units. The optional repeats field accepts integers from 1 to 10000.
