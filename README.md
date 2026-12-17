# ArcTempo

**Payload-aware trajectory retiming for robot arms, written in Rust.**

ArcTempo assigns a time law to a prescribed joint-space path. It uses reachability analysis to account for joint velocity, acceleration and payload-dependent torque limits. On a simulated Franka Panda transfer with a 7 kg stress load, it reduced planned motion time from **3.571 s to 2.234 s**, tracked the trajectory within **0.31 mrad** peak joint error, and completed the replay without torque saturation.

[![Two Panda arms replay a transfer under the same model limits, with live joint torque bars.](docs/media/preview.png)](docs/media/arctempo.mp4?raw=1)

[Watch the demo](docs/media/arctempo.mp4?raw=1) · [Read the derivation and protocol](docs/method.md) · [Inspect the raw results](docs/results/results.json) · [CI](../../actions)

## Payload uncertainty

A single plan can now cover a declared mass interval for a rigidly attached object. Across nine evaluation paths and 54 offered scenarios, the interval planner executed 42 scenarios without torque saturation and refused 12 at the gravity hold check. On the 42 scenarios accepted by all three planners, it reduced saturation from **5 cases to 0** and tracking failures from **4 to 0** versus midpoint-mass planning with the same controller.

| Evaluation outcome | Midpoint estimate | Payload interval | Exact mass |
| --- | ---: | ---: | ---: |
| Executed | 54 | 42 | 50 |
| Refused | 0 | 12 | 4 |
| Executed with torque saturation | 9 | 0 | 0 |
| Executed with tracking failure | 8 | 0 | 0 |

The median cycle-time change on paired scenarios was **0%**. Among the 15 slower plans it was **+6.47%**, with a worst case of **+31.84%**. The interval plan passed the reference audit in all 42 executed cases. Under controller mass mismatch, the simulated plant exceeded the velocity envelope in 10 and the acceleration envelope in 28 of those cases. [Protocol, audit and CLI usage](docs/payload.md) · [Trial data](docs/results/payload.json)

![Evaluation decisions and paired change in planned transfer time under payload uncertainty.](docs/media/payload-benchmark.png)

## From planning to execution

**[Why did 28 runs exceed acceleration limits?](docs/motion.md)** I estimated payload mass from simulated static torque readings and added 3% to the motion time. Acceleration overruns fell from **28/42 to 0/42**. A stronger positive calibration bias brought them back in 14 of 28 additional tests.

![Tracking comparison and a collision-checked arm motion](docs/media/motion.png)

- [Jerk-limited timing](docs/motion.md#a-separate-jerk-limited-solver) · A Rust S-curve matched Ruckig durations on 18 scalar rest-to-rest moves.
- [Obstacle avoidance](docs/motion.md#finding-a-path-around-a-box) · RRT-Connect, spline smoothing and torque-aware retiming passed MuJoCo replay for 12 seeds in one blocked scene.

## Benchmark

Each method retimes the same 7-DoF transfer from rest to rest. The quintic baseline gets its own tuned duration for each load. TOPPRA and ArcTempo use the same 65-node path grid and torque envelope.

| Simulated load | Tuned quintic | TOPPRA | ArcTempo | Time saved vs. quintic |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 kg | 2.608 s | 1.470 s | 1.470 s | 43.6% |
| 3.0 kg | 2.608 s | 1.470 s | 1.470 s | 43.6% |
| 7.0 kg | 3.571 s | 2.234 s | 2.234 s | 37.4% |

- **Reference agreement.** Time laws agree with TOPPRA within 0.4 µs in duration across the three loads. Repeated Rust solves on the 65-node grid took 0.30–0.64 ms p95 on an i7-13700H, measured after constraint preparation. [Trial CSV](docs/results/trials.csv)
- **Payload mismatch.** Replaying the 0.5 kg plan with a 7 kg load saturated the commanded effort in 1,347 control steps and produced 0.610 rad peak joint error. Retiming for 7 kg reduced these to zero saturation steps and 0.00031 rad. Both runs used a controller with the true payload model.
- **Infeasible target.** At 8.5 kg the requested rest pose requires 89.51 Nm at joint 2, above its 87 Nm actuator limit. The static hold check rejects the move before execution.
- **Between-node validation.** A 9-node profile met its limits at the nodes and exceeded them by 5.22% on a denser check. Targeted bisection reduced the peak sampled overshoot to 0.18% with 15 nodes.

![Transfer times for three methods and between-node overshoot versus grid size.](docs/media/benchmark.png)

## Run it

Use Rust 1.85 or newer for the library and examples.

```sh
cargo test --locked
cargo run --locked --example straight
```

Reproduce the Panda experiment on Linux with Python 3.12 and a C/C++ build toolchain for TOPPRA.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r sim/requirements.txt
./sim/fetch_model.sh
cargo build --release --locked --features cli
python sim/check_planning.py
python sim/benchmark.py --verify
python sim/plan_payload.py --min-kg 3 --max-kg 7 --nodes 17
python sim/benchmark_payload.py --verify
```

The original benchmark writes JSON metrics, a CSV and per-step NumPy replay traces under `build/benchmark/`. The interval benchmark writes paired trial results under `build/payload/`. To regenerate the plot and video, install FFmpeg, DejaVu fonts and a working EGL renderer.

```sh
python sim/plot_results.py
python sim/plot_payload.py
MUJOCO_GL=egl python sim/render_demo.py
```

## Integrate another robot

Construct a grid of `arctempo::Node` values from your geometric path and inverse dynamics. Each node supplies an upper bound on squared path speed and labeled affine constraints on path acceleration and squared speed. Call `Solver::solve` with the desired boundary speeds and sample the profile in seconds. Reuse the same solver to retain its workspace. The optional JSON CLI takes the same representation for controller or simulator adapters. [Rust example](examples/straight.rs) · [CLI contract](docs/method.md#json-interface)

The included workcell uses a rigidly attached part, a known payload model and ideal generalized torque actuation. The 7 kg and 8.5 kg cases are simulation stress tests. The original fixed-path benchmark excludes collision planning and jerk constraints. All experiments here use simulation. The numerical audit samples the trajectory and reports its tolerance. [Experimental protocol and limitations](docs/method.md#experimental-protocol)
