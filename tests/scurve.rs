use arctempo::SCurve;

#[test]
fn covers_triangular_plateau_and_cruise_profiles() {
    for v in [0.1, 1.0, 4.0] {
        for d in [0.001, 0.125, 0.5, 1.0, 2.0, 10.0] {
            let m = SCurve::new(d, v, 2.0, 8.0).unwrap();
            let mut last = m.sample(0.0).unwrap();
            let dt = m.duration() / 2000.0;
            for i in 1..=2000 {
                let x = m.sample((dt * i as f64).min(m.duration())).unwrap();
                assert!(x.s >= last.s - 1e-10 && x.s <= d + 1e-10);
                assert!(x.speed >= -1e-10 && x.speed <= v + 1e-10);
                assert!(x.acceleration.abs() <= 2.0 + 1e-10);
                assert!((x.acceleration - last.acceleration).abs() <= 8.0 * dt + 1e-10);
                assert!((x.s - last.s - last.speed * dt).abs() <= dt * dt + 1e-10);
                last = x;
            }
            assert!((last.s - d).abs() < 1e-10 && last.speed.abs() < 1e-10);
            assert!(m.sample(-dt).is_none() && m.sample(m.duration() + dt).is_none());
        }
    }
}

#[test]
fn rejects_invalid_limits() {
    for x in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(SCurve::new(1.0, x, 1.0, 1.0).is_err());
        assert!(SCurve::new(x, 1.0, 1.0, 1.0).is_err());
    }
}
