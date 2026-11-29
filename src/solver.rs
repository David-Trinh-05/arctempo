use crate::{Error, Node, Profile, Row};

const EPS: f64 = 1e-10;

#[derive(Clone, Copy, Debug)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    /// Intersect with k*x <= value.
    fn restrict(&mut self, k: f64, value: f64) -> bool {
        if k > 0.0 {
            self.hi = self.hi.min(value / k);
        } else if k < 0.0 {
            self.lo = self.lo.max(value / k);
        } else if value < -EPS {
            return false;
        }
        if self.lo <= self.hi + EPS {
            self.hi = self.hi.max(self.lo);
            true
        } else {
            false
        }
    }

    fn contains(self, x: f64) -> bool {
        x >= self.lo - EPS && x <= self.hi + EPS
    }
}

/// A reusable workspace. Calling `solve` again invalidates the previous profile.
#[derive(Default)]
pub struct Solver {
    controllable: Vec<Interval>,
    rows: Vec<Row>,
    profile: Profile,
}

impl Solver {
    /// Compute a rest-to-rest or moving-boundary time law. Speeds are in
    /// path units per second and must be nonnegative.
    pub fn solve(
        &mut self,
        nodes: &[Node],
        start_speed: f64,
        end_speed: f64,
    ) -> Result<&Profile, Error> {
        validate(nodes, start_speed, end_speed)?;
        let start = start_speed * start_speed;
        let end = end_speed * end_speed;
        let last = nodes.len() - 1;
        self.controllable
            .resize(nodes.len(), Interval { lo: 0.0, hi: 0.0 });
        if end > nodes[last].max_x {
            return Err(infeasible(last, None));
        }
        self.controllable[last] = Interval { lo: end, hi: end };

        for i in (0..last).rev() {
            stage_rows(
                &mut self.rows,
                &nodes[i],
                &nodes[i + 1],
                self.controllable[i + 1],
            );
            self.controllable[i] = project(&self.rows, nodes[i].max_x, i)?;
        }
        if !self.controllable[0].contains(start) {
            return Err(infeasible(0, None));
        }

        self.profile.s.clear();
        self.profile.x.clear();
        self.profile.time.clear();
        self.profile.s.push(nodes[0].s);
        self.profile.x.push(start);
        self.profile.time.push(0.0);
        let mut x = start;
        let mut time = 0.0;
        for i in 0..last {
            let h = nodes[i + 1].s - nodes[i].s;
            let target = self.controllable[i + 1];
            stage_rows(&mut self.rows, &nodes[i], &nodes[i + 1], target);
            let mut acceleration = Interval {
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
            };
            for row in &self.rows {
                if !acceleration.restrict(row.a, row.limit - row.b * x) {
                    return Err(infeasible(i, Some(row.label)));
                }
            }
            let next = (x + 2.0 * h * acceleration.hi).clamp(target.lo, target.hi);
            let speed_sum = x.sqrt() + next.sqrt();
            if speed_sum == 0.0 {
                return Err(Error::Stalled { stage: i });
            }
            let next_time = time + 2.0 * h / speed_sum;
            if !next_time.is_finite() || next_time <= time {
                return Err(Error::Invalid("unrepresentable time increment"));
            }
            time = next_time;
            self.profile.s.push(nodes[i + 1].s);
            self.profile.x.push(next);
            self.profile.time.push(time);
            x = next;
        }
        Ok(&self.profile)
    }
}

fn infeasible(stage: usize, label: Option<usize>) -> Error {
    Error::Infeasible {
        stage,
        label: label.filter(|&id| id != usize::MAX),
    }
}

fn stage_rows(rows: &mut Vec<Row>, left: &Node, right: &Node, target: Interval) {
    let two_h = 2.0 * (right.s - left.s);
    rows.clear();
    rows.extend_from_slice(&left.rows);
    // Substitute x_next = x + 2*h*u into the right endpoint constraints.
    rows.extend(right.rows.iter().map(|row| Row {
        a: row.b.mul_add(two_h, row.a),
        ..*row
    }));
    rows.push(Row {
        a: two_h,
        b: 1.0,
        limit: target.hi,
        label: usize::MAX,
    });
    rows.push(Row {
        a: -two_h,
        b: -1.0,
        limit: -target.lo,
        label: usize::MAX,
    });
}

fn project(rows: &[Row], max_x: f64, stage: usize) -> Result<Interval, Error> {
    let mut interval = Interval { lo: 0.0, hi: max_x };
    // Eliminate u. Every lower u bound must lie below every upper u bound.
    // Positive weights preserve inequality direction. The minimum and maximum
    // of the resulting scalar interval are the controllable endpoints.
    for row in rows {
        if row.a == 0.0 && !interval.restrict(row.b, row.limit) {
            return Err(infeasible(stage, Some(row.label)));
        }
    }
    for lower in rows.iter().filter(|row| row.a < 0.0) {
        for upper in rows.iter().filter(|row| row.a > 0.0) {
            let scale = upper.a.max(-lower.a);
            let l = upper.a / scale;
            let r = -lower.a / scale;
            if !interval.restrict(l * lower.b + r * upper.b, l * lower.limit + r * upper.limit) {
                return Err(infeasible(stage, Some(lower.label.min(upper.label))));
            }
        }
    }
    Ok(interval)
}

fn validate(nodes: &[Node], start: f64, end: f64) -> Result<(), Error> {
    if nodes.len() < 2
        || [start, end]
            .iter()
            .any(|&v| v < 0.0 || !(v * v).is_finite())
    {
        return Err(Error::Invalid(
            "expected two or more nodes and finite nonnegative boundary speeds",
        ));
    }
    if nodes.windows(2).any(|pair| {
        let step = 2.0 * (pair[1].s - pair[0].s);
        !step.is_finite() || step <= 0.0
    }) {
        return Err(Error::Invalid(
            "path coordinates must increase with finite steps",
        ));
    }
    if nodes.iter().any(|node| {
        !node.s.is_finite()
            || !node.max_x.is_finite()
            || node.max_x < 0.0
            || node
                .rows
                .iter()
                .any(|r| !r.a.is_finite() || !r.b.is_finite() || !r.limit.is_finite())
    }) {
        return Err(Error::Invalid(
            "expected finite constraint data and nonnegative speed bounds",
        ));
    }
    Ok(())
}
