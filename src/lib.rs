//! Reachability-based retiming with piecewise constant path acceleration.
//!
//! A node stores rows of the form `a * s_ddot + b * s_dot² <= limit`.
//! Both endpoints of each segment constrain that segment's acceleration.

use std::fmt;

mod scurve;
mod solver;
pub use scurve::SCurve;
pub use solver::Solver;

/// One affine upper bound in path coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub a: f64,
    pub b: f64,
    pub limit: f64,
    /// Name included in infeasibility diagnostics.
    pub label: usize,
}

#[derive(Clone, Debug)]
pub struct Node {
    /// Strictly increasing path coordinate.
    pub s: f64,
    /// Finite upper bound on squared path speed.
    pub max_x: f64,
    pub rows: Vec<Row>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Invalid(&'static str),
    Infeasible { stage: usize, label: Option<usize> },
    Stalled { stage: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(f, "{reason}"),
            Self::Infeasible { stage, label } => {
                write!(
                    f,
                    "empty feasible set at stage {stage} (constraint {label:?})"
                )
            }
            Self::Stalled { stage } => write!(f, "zero speed throughout stage {stage}"),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug)]
pub struct State {
    pub s: f64,
    pub speed: f64,
    pub acceleration: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Profile {
    s: Vec<f64>,
    x: Vec<f64>,
    time: Vec<f64>,
}

impl Profile {
    /// Path positions, squared speeds and times share the same node indices.
    pub fn nodes(&self) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        self.s
            .iter()
            .copied()
            .zip(self.x.iter().copied())
            .zip(&self.time)
            .map(|((s, x), &t)| (s, x, t))
    }

    pub fn duration(&self) -> Option<f64> {
        self.time.last().copied()
    }

    /// Evaluate the exact piecewise quadratic time law. At knots, acceleration
    /// is right-continuous except at the final knot, where the left limit is used.
    pub fn sample(&self, t: f64) -> Option<State> {
        if !t.is_finite() || t < 0.0 || t > self.duration()? {
            return None;
        }
        let i = (self.time.partition_point(|&value| value <= t) - 1).min(self.s.len() - 2);
        let elapsed = t - self.time[i];
        let acceleration = (self.x[i + 1] - self.x[i]) / (2.0 * (self.s[i + 1] - self.s[i]));
        let initial_speed = self.x[i].sqrt();
        Some(State {
            s: (self.s[i] + elapsed * (initial_speed + 0.5 * acceleration * elapsed))
                .clamp(self.s[i], self.s[i + 1]),
            speed: (initial_speed + acceleration * elapsed).max(0.0),
            acceleration,
        })
    }
}
