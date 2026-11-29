//! Retiming a one-unit straight path with acceleration and speed bounds.

use arctempo::{Node, Row, Solver};

fn main() -> Result<(), arctempo::Error> {
    let nodes: Vec<_> = (0..=16)
        .map(|i| Node {
            s: f64::from(i) / 16.0,
            max_x: 0.25,
            rows: vec![
                Row {
                    a: 1.0,
                    b: 0.0,
                    limit: 1.0,
                    label: 0,
                },
                Row {
                    a: -1.0,
                    b: 0.0,
                    limit: 1.0,
                    label: 1,
                },
            ],
        })
        .collect();
    let mut solver = Solver::default();
    let profile = solver.solve(&nodes, 0.0, 0.0)?;
    let duration = profile.duration().unwrap();
    let midpoint = profile.sample(duration / 2.0).unwrap();
    println!(
        "duration: {duration:.3} s, midpoint: s={:.3}, speed={:.3}",
        midpoint.s, midpoint.speed,
    );
    Ok(())
}
