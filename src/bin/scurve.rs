//! Batch of independent scalar rest-to-rest segments.
use arctempo::SCurve;
use serde::{Deserialize, Serialize};
use std::io;
use std::time::Instant;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    distances: Vec<f64>,
    speed: f64,
    acceleration: f64,
    jerk: f64,
    #[serde(default)]
    repeats: Option<usize>,
}
#[derive(Serialize)]
struct Motion {
    duration: f64,
    phases: [(f64, f64); 7],
    solve_ns: Vec<u128>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input: Request = serde_json::from_reader(io::stdin().lock())?;
    let repeats = input.repeats.unwrap_or(1);
    if input.distances.is_empty() || !(1..=10000).contains(&repeats) {
        return Err("expected distances and 1 to 10000 repeats".into());
    }
    let mut output = Vec::new();
    for distance in input.distances {
        let solve = || SCurve::new(distance, input.speed, input.acceleration, input.jerk);
        let profile = solve()?;
        let mut solve_ns = Vec::new();
        for _ in 0..repeats {
            let start = Instant::now();
            std::hint::black_box(solve())?;
            solve_ns.push(start.elapsed().as_nanos());
        }
        output.push(Motion {
            duration: profile.duration(),
            phases: *profile.phases(),
            solve_ns,
        });
    }
    serde_json::to_writer(io::stdout().lock(), &output)?;
    Ok(())
}
