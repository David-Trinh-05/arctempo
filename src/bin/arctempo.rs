//! JSON bridge for precomputed path constraints. Reads one problem from stdin.

use arctempo::{Error, Node, Row, Solver};
use serde::{Deserialize, Serialize};
use std::io::{self, BufWriter, Write};
use std::time::Instant;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Problem {
    nodes: Vec<GridPoint>,
    #[serde(default)]
    start_speed: f64,
    #[serde(default)]
    end_speed: f64,
    #[serde(default = "one")]
    repeat: usize,
}

fn one() -> usize {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GridPoint {
    s: f64,
    max_x: f64,
    rows: Vec<(f64, f64, f64, usize)>,
}

#[derive(Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Outcome {
    Feasible {
        nodes: Vec<(f64, f64, f64)>,
        duration_s: f64,
        solve_ns: Vec<u64>,
    },
    Infeasible {
        stage: usize,
        label: Option<usize>,
    },
    Stalled {
        stage: usize,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let problem: Problem = serde_json::from_reader(io::stdin().lock())?;
    if !(1..=10_000).contains(&problem.repeat) {
        return Err("repeat must be between 1 and 10000".into());
    }
    let nodes: Vec<_> = problem
        .nodes
        .into_iter()
        .map(|node| Node {
            s: node.s,
            max_x: node.max_x,
            rows: node
                .rows
                .into_iter()
                .map(|(a, b, limit, label)| Row { a, b, limit, label })
                .collect(),
        })
        .collect();
    let mut solver = Solver::default();
    let mut solve_ns = Vec::with_capacity(problem.repeat);
    let mut outcome = None;
    for i in 0..problem.repeat {
        let begin = Instant::now();
        let result = solver.solve(&nodes, problem.start_speed, problem.end_speed);
        solve_ns.push(begin.elapsed().as_nanos().try_into()?);
        match result {
            Ok(profile) if i + 1 == problem.repeat => {
                outcome = Some(Outcome::Feasible {
                    nodes: profile.nodes().collect(),
                    duration_s: profile.duration().expect("successful solve has a profile"),
                    solve_ns,
                });
                break;
            }
            Ok(_) => {}
            Err(Error::Infeasible { stage, label }) => {
                outcome = Some(Outcome::Infeasible { stage, label });
                break;
            }
            Err(Error::Stalled { stage }) => {
                outcome = Some(Outcome::Stalled { stage });
                break;
            }
            Err(err) => return Err(err.into()),
        }
    }
    let mut output = BufWriter::new(io::stdout().lock());
    serde_json::to_writer(&mut output, &outcome.expect("nonempty repeat"))?;
    writeln!(&mut output)?;
    Ok(())
}
