//! Symmetric jerk-limited motion along one straight segment, at rest at both ends.
use crate::{Error, State};

#[derive(Clone, Debug)]
pub struct SCurve {
    distance: f64,
    phases: [(f64, f64); 7],
    duration: f64,
}

impl SCurve {
    /// Positive distance and positive upper bounds in consistent units.
    pub fn new(distance: f64, speed: f64, acceleration: f64, jerk: f64) -> Result<Self, Error> {
        if [distance, speed, acceleration, jerk]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
        {
            return Err(Error::Invalid(
                "expected positive finite distance and limits",
            ));
        }
        // First try to reach the speed cap. A short move may remove cruise,
        // then remove the constant-acceleration phases as well.
        let mut ramp = (acceleration / jerk).min((speed / jerk).sqrt());
        let mut hold = (speed / (jerk * ramp) - ramp).max(0.0);
        let mut cruise = distance / speed - (2.0 * ramp + hold);
        if cruise < 0.0 {
            cruise = 0.0;
            let triangular = (distance / (2.0 * jerk)).cbrt();
            if triangular <= acceleration / jerk {
                ramp = triangular;
                hold = 0.0;
            } else {
                ramp = acceleration / jerk;
                // distance = acceleration * (ramp + hold) * (2*ramp + hold).
                hold = ((ramp * ramp / 4.0 + distance / acceleration).sqrt() - 1.5 * ramp).max(0.0);
            }
        }
        let phases = [
            (ramp, jerk),
            (hold, 0.0),
            (ramp, -jerk),
            (cruise, 0.0),
            (ramp, -jerk),
            (hold, 0.0),
            (ramp, jerk),
        ];
        let duration: f64 = phases.iter().map(|p| p.0).sum();
        if !duration.is_finite() || ramp <= 0.0 || !(jerk * ramp).is_finite() {
            return Err(Error::Invalid("unrepresentable S-curve"));
        }
        Ok(Self {
            distance,
            phases,
            duration,
        })
    }

    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Ordered pairs of phase duration and signed jerk, including zero-length phases.
    pub fn phases(&self) -> &[(f64, f64); 7] {
        &self.phases
    }

    pub fn sample(&self, mut t: f64) -> Option<State> {
        if !t.is_finite() || t < 0.0 || t > self.duration {
            return None;
        }
        if t == self.duration {
            return Some(State {
                s: self.distance,
                speed: 0.0,
                acceleration: 0.0,
            });
        }
        let (mut s, mut speed, mut acceleration) = (0.0, 0.0, 0.0);
        for &(width, j) in &self.phases {
            let dt = width.min(t);
            s += dt * (speed + dt * (acceleration / 2.0 + dt * j / 6.0));
            speed += dt * (acceleration + dt * j / 2.0);
            acceleration += dt * j;
            t -= dt;
            if t <= 0.0 {
                break;
            }
        }
        Some(State {
            s,
            speed,
            acceleration,
        })
    }
}
