use arctempo::{Error, Node, Row, Solver};

fn straight(segments: usize, cap: f64) -> Vec<Node> {
    (0..=segments)
        .map(|i| Node {
            s: i as f64 / segments as f64,
            max_x: cap,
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
        .collect()
}

#[test]
fn matches_closed_form_triangle_and_trapezoid() {
    let mut solver = Solver::default();
    for (cap, time) in [(4.0, 2.0), (0.25, 2.5)] {
        let result = solver.solve(&straight(16, cap), 0.0, 0.0).unwrap();
        assert!((result.duration().unwrap() - time).abs() < 1e-9);
        assert_eq!(result.sample(0.0).unwrap().speed, 0.0);
        let end = result.sample(time - 1e-12).unwrap();
        assert!((end.s - 1.0).abs() < 1e-9);
        assert!(end.speed < 1e-9);
        assert!(result.sample(f64::NAN).is_none());
    }
}

#[test]
fn accepts_moving_boundaries_and_rejects_unreachable_terminal_speed() {
    let mut solver = Solver::default();
    let nodes = straight(16, 9.0);
    let profile = solver.solve(&nodes, 0.5, 0.75).unwrap();
    assert_eq!(profile.nodes().next().unwrap().1, 0.25);
    assert_eq!(profile.nodes().last().unwrap().1, 0.75 * 0.75);
    assert!(matches!(
        solver.solve(&nodes, 0.0, 2.0),
        Err(Error::Infeasible { .. })
    ));
}

#[test]
fn reports_constraint_and_recovers_on_next_call() {
    let mut nodes = straight(4, 1.0);
    nodes[2].rows.push(Row {
        a: 0.0,
        b: 1.0,
        limit: -0.1,
        label: 42,
    });
    let mut solver = Solver::default();
    assert!(matches!(
        solver.solve(&nodes, 0.0, 0.0),
        Err(Error::Infeasible {
            label: Some(42),
            ..
        })
    ));
    nodes[2].rows.pop();
    assert!(solver.solve(&nodes, 0.0, 0.0).is_ok());
}
