# Retiming method and experimental protocol

## Path dynamics

Let a twice-differentiable path be $q(s)$, with $s$ increasing along the path. ArcTempo solves for $x = \dot{s}^2$ and $u = \ddot{s}$.

```text
q_dot  = q'(s) sqrt(x)
q_ddot = q'(s) u + q''(s) x
tau    = M(q) q_ddot + C(q, q_dot) + g(q)
       = a(s) u + b(s) x + c(s)
```

The Coriolis and centrifugal terms are quadratic in joint velocity. With viscous damping and dry friction absent in the selected model, dynamics are affine in $u$ and $x$. The simulator adapter evaluates three coefficients using MuJoCo's generalized inertia and bias forces. At each node the joint velocity limits become bounds on $x$. Each acceleration or torque limit becomes two affine inequalities. Both endpoints constrain each segment's constant $u$. [MuJoCo dynamics documentation](https://mujoco.readthedocs.io/en/3.3.7/computation/index.html)

## Reachability solver

For an interval of path length $h_i$, constant $u_i$ implies $x_{i+1} = x_i + 2h_i u_i$. The final controllable interval is the requested terminal squared speed. The backward pass substitutes the state transition into all right-endpoint constraints, restricts $x_{i+1}$ to its controllable interval and projects the resulting two-variable polytope onto $x_i$.

The projection uses Fourier–Motzkin elimination. Each row with a negative $u$ coefficient is a lower bound on $u$. Each row with a positive coefficient is an upper bound. Pairing every lower and upper bound gives inequalities in $x_i$ alone. Rows with zero $u$ coefficient enter the projection directly. The maximum and minimum feasible $x_i$ define the new interval. With $N$ stages and at most $m$ rows per stage, the implementation takes $O(Nm^2)$ time and $O(N+m)$ working memory.

The forward pass fixes $x_0$, intersects the scalar bounds on $u_i$, and takes the largest acceleration compatible with the next controllable interval. Each stage takes $2h_i / (\sqrt{x_i} + \sqrt{x_{i+1}})$ seconds. The library uses the resulting piecewise quadratic time law for sampling. An empty interval or stalled segment yields a typed error. A row label in an infeasibility error identifies a constraint encountered while eliminating rows. A static hold diagnostic identifies the exact joint independently.

The implementation follows TOPP-RA's backward/forward structure. Node spacing and the behavior of the discrete transition map affect the quality of the resulting time law. Local bisection is a feasibility improvement and can leave a conservative coarse grid elsewhere. [Pham and Pham, IEEE Transactions on Robotics, 2018](https://arxiv.org/abs/1707.07239)

## Experimental protocol

- **Geometry.** Five joint-space waypoints define a single cubic spline. The blue and green pads mark the start and end, and the workpiece remains attached to the flange. The model is fetched from the Franka Emika Panda directory at a pinned revision. The scene retains arm collision geometry. The payload and markers use noncolliding visual geometry. [Panda asset and license](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/franka_emika_panda)
- **Limits.** Velocity limits and a declared acceleration envelope are shared. The planners use 99.8% of the velocity limit, 98% of the acceleration envelope and 96% of the simulated actuator limits. The tracking loop applies the full actuator envelope. The acceleration headroom was added after execution with unit margin produced peaks up to 1.015 times the envelope. A 0.2% velocity margin addresses the same issue for sampled execution. The validation step now requires both measured envelopes to hold during nominal replay.
- **Comparators.** The tuned fixed quintic uses a single normalized ramp. Its duration is fit against 801 samples under the same reference limits. TOPPRA 0.6.3 uses the same geometric spline, discretized acceleration and torque with interpolation, Seidel's solver and the same rest boundaries. The Rust path speed cap is nonbinding in these trials. [TOPPRA documentation](https://hungpham2511.github.io/toppra/)
- **Checks.** The dense audit evaluates both one-sided accelerations and 31 interior samples per segment for piecewise constant acceleration profiles, and 3,001 time samples for the quintic. The bisection experiment flags segments using seven interior samples and verifies the resulting profile on the denser grid. The 0.2% tolerance applies to sampled reference limits. A final static hold separately tests gravity for zero velocity and zero acceleration.
- **Execution.** MuJoCo integrates at 1 ms with inertia-weighted PD feedback and feedforward inverse dynamics. The torque clamp is enforced at every step. The command before clipping, the applied effort and the plant state are recorded. Each trace includes 0.4 s of settling. Tracking error is the maximum absolute joint error over the complete trace. Reported transfer time is the planned end time, consistent with sub-milliradian tracking in the nominal replays.
- **Timing.** Each p95 is over 100 warm solves, discarding the first. The Rust timer excludes serialization and stage-data preparation. The reference timer excludes TOPPRA construction and includes its Python call path. Runtime numbers characterize the measured setup and the respective APIs. Neither timestamp distinguishes CPU scheduling from compute. The result manifest records SHA-256 digests of the benchmark inputs and the fetched model revision.

The static diagnostic uses a known payload and rigid-body gravity compensation. Unknown mass, flexible grasps, dynamic collision checking and hardware actuator dynamics require validation beyond these experiments. Piecewise constant path acceleration can jump at knots. The benchmark constrains acceleration and torque amplitudes. Continuous-time peak bounds and jerk constraints require a different discretization or extra verification.

## Payload uncertainty

The interval planner uses the same Rust constraint representation with torque rows from two rigid payload models. The follow-up study extends the evaluation to multiple paths, controller mass mismatch and polynomial extrema checks. [Interval formulation and evaluation](payload.md)

## JSON interface

Build with `cargo build --release --locked --features cli` and pipe one JSON object to `target/release/arctempo`. The problem below uses a unit path with a midpoint and bounded path acceleration.

```json
{
  "nodes": [
    {"s": 0.0, "max_x": 4.0, "rows": [[1, 0, 1, 0], [-1, 0, 1, 1]]},
    {"s": 0.5, "max_x": 4.0, "rows": [[1, 0, 1, 0], [-1, 0, 1, 1]]},
    {"s": 1.0, "max_x": 4.0, "rows": [[1, 0, 1, 0], [-1, 0, 1, 1]]}
  ],
  "start_speed": 0.0,
  "end_speed": 0.0
}
```

A row is `[a, b, limit, label]` for `a*u + b*x <= limit`. The boundary speeds default to zero and optional `repeat` defaults to one. Feasible JSON results carry `duration_s`, `solve_ns` and `nodes` as `[path_position, squared_speed, time_seconds]` triples. Infeasible and stalled results carry a zero-based stage index. Invalid input exits with a nonzero code. Use finite, physically scaled values and monotonically increasing node positions.
