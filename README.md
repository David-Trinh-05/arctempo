# ArcTempo

ArcTempo computes a time law for an existing robot-arm path using reachability analysis. The Rust library accepts affine limits on path acceleration and squared path speed, and returns a piecewise-constant-acceleration trajectory.

```sh
cargo test --locked
```

The formulation follows [Pham and Pham, IEEE Transactions on Robotics, 2018](https://arxiv.org/abs/1707.07239). The implementation uses scalar interval elimination to solve each stage's linear programs.
