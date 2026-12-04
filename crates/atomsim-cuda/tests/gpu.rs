//! CPU against GPU: the same solvers on both devices must agree. These
//! tests need an NVIDIA GPU; they pass trivially on a machine without one.

use atomsim_core::device::{Cpu, Device, Source, explicit, explicit_with, signal};
use atomsim_core::mech::{Fixed, Load, Mech, Solver};
use atomsim_core::model::{Model, ModelSpec, Region};
use atomsim_core::split::Split;
use atomsim_cuda::Cuda;

/// Two GPUs where the machine has them, else its one GPU opened twice.
fn pair() -> Option<(Cuda, Cuda)> {
    match atomsim_cuda::device_count() {
        Ok(n) if n > 0 => Some((Cuda::new(0).expect("opening GPU 0"), Cuda::new(if n > 1 { 1 } else { 0 }).expect("opening the second GPU"))),
        _ => {
            eprintln!("no CUDA device: skipping");
            None
        }
    }
}

fn gpu() -> Option<Cuda> {
    match atomsim_cuda::device_count() {
        Ok(n) if n > 0 => Some(Cuda::new(0).expect("opening GPU 0")),
        _ => {
            eprintln!("no CUDA device: skipping");
            None
        }
    }
}

/// A silicon cantilever with a nitride strip on top and a hole through it:
/// two materials, partly filled cells, a non-uniform grid.
fn model(cell: f64) -> Model {
    let spec: ModelSpec = serde_json::from_str(&format!(
        r#"{{"grid": {{"min": [0,0,0], "max": [40e-6, 10e-6, 4.5e-6], "cell": {cell}}},
            "bodies": [
              {{"type": "box", "min": [0,0,0], "max": [40e-6, 10e-6, 4e-6], "material": "si_110"}},
              {{"type": "box", "min": [5e-6, 2e-6, 4e-6], "max": [35e-6, 8e-6, 4.5e-6], "material": "si3n4"}},
              {{"type": "cylinder", "center": [20e-6, 5e-6], "radius": 2.2e-6, "span": [0, 5e-6], "material": "void"}}
            ]}}"#
    ))
    .unwrap();
    Model::build(&spec).unwrap()
}

fn clamp() -> Vec<Fixed> {
    vec![Fixed::clamp(Region::boxed([0.0, -1.0, -1.0], [0.0, 1.0, 1.0]))]
}

#[test]
fn operator_matches_the_cpu() {
    let Some(dev) = gpu() else { return };
    let model = model(1e-6);
    let mech = Mech::new(&model, &clamp(), true).unwrap();
    let n = mech.n_lattice();
    let x: Vec<f64> = (0..n).map(|d| (((d * 2654435761) % 1000) as f64 / 500.0 - 1.0) * 1e-9).collect();
    for op in [&mech.k, &mech.m] {
        let y_cpu = op.apply_vec(&x);
        let a = dev.operator(op).unwrap();
        let xd = dev.upload(&x).unwrap();
        let mut yd = dev.zeros(n).unwrap();
        dev.apply(&a, &xd, &mut yd).unwrap();
        let y = dev.download(&yd).unwrap();
        let scale = y_cpu.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let err = y.iter().zip(&y_cpu).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(err < 1e-12 * scale, "operator differs by {err} (scale {scale})");
        let d_cpu = Cpu.dot(&x, &y_cpu).unwrap();
        let d_gpu = dev.dot(&xd, &yd).unwrap();
        assert!((d_cpu - d_gpu).abs() < 1e-11 * d_cpu.abs());
        // several dot products read back together (more of them than one read-back holds): each as it is alone
        let alone = [d_gpu, dev.dot(&xd, &xd).unwrap(), dev.dot(&yd, &yd).unwrap()];
        let pairs: Vec<(&_, &_)> = (0..70).map(|i| [(&xd, &yd), (&xd, &xd), (&yd, &yd)][i % 3]).collect();
        let together = dev.dots(&pairs).unwrap();
        assert!(together.len() == 70 && together.iter().enumerate().all(|(i, v)| v.to_bits() == alone[i % 3].to_bits()), "dot products read back together");
        // combinations of vectors, one and several
        let (mut c1, mut c2) = (x.clone(), vec![0.0; n]);
        Cpu.combine_many(&[&x, &y_cpu], &[&[0.5, -0.25], &[0.0, 2.0]], &mut [&mut c1, &mut c2]).unwrap();
        let (mut d1, mut d2) = (dev.upload(&x).unwrap(), dev.zeros(n).unwrap());
        dev.combine_many(&[&xd, &yd], &[&[0.5, -0.25], &[0.0, 2.0]], &mut [&mut d1, &mut d2]).unwrap();
        for (got, want) in [(dev.download(&d1).unwrap(), &c1), (dev.download(&d2).unwrap(), &c2)] {
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12 * scale), "combination");
        }
    }
}

#[test]
fn static_and_modal_match_the_direct_solvers() {
    let Some(dev) = gpu() else { return };
    let model = model(1e-6);
    let mech = Mech::new(&model, &clamp(), true).unwrap();
    let f = mech.load_vector(&[Load::Force { region: Region::boxed([40e-6, -1.0, -1.0], [40e-6, 1.0, 1.0]), force: [0.0, 2e-7, -1e-6] }], None).unwrap();
    let direct = mech.solve_static(&f, Solver::Direct).unwrap();
    let gpu = mech.solve_static_on(&dev, &f, 1e-10, 50_000).unwrap();
    let scale = direct.u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let err = direct.u.iter().zip(&gpu.u).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(err < 1e-6 * scale, "static solution differs by {err} of {scale} ({:?})", gpu.info);
    let modes = mech.modal(4, None, None).unwrap();
    let block = mech.modal_on(&dev, 4, 1e-6, 5000).unwrap();
    for i in 0..4 {
        assert!((modes.freqs[i] - block.freqs[i]).abs() < 1e-5 * modes.freqs[i], "mode {i}: {} vs {}", block.freqs[i], modes.freqs[i]);
    }
}

#[test]
fn explicit_runs_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    let model = model(1e-6);
    let mech = Mech::new(&model, &clamp(), true).unwrap();
    let f = mech.load_vector(&[Load::Force { region: Region::boxed([40e-6, -1.0, -1.0], [40e-6, 1.0, 1.0]), force: [0.0, 0.0, 1e-6] }], None).unwrap();
    let mut run = mech.explicit(0.9, None, 400, None);
    run.sources = vec![Source { pattern: f, signal: signal::tone_burst(20e6, 3.0, run.dt, 400) }];
    let g = &model.grid;
    run.probes = vec![3 * g.node(g.nn()[0] - 1, 2, 2) + 2, 3 * g.node(g.nn()[0] / 2, 1, 1)];
    run.snapshots = vec![200];
    let cpu = explicit(&Cpu, &run).unwrap();
    for (name, r) in [("two passes", explicit_with(&dev, &run, false).unwrap()), ("fused", explicit(&dev, &run).unwrap())] {
        let scale = cpu.probes[0].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for p in 0..2 {
            let err = cpu.probes[p].iter().zip(&r.probes[p]).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(err < 1e-9 * scale, "{name}: probe {p} differs by {err} of {scale}");
        }
        let err = cpu.snapshots[0].iter().zip(&r.snapshots[0]).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(err < 1e-9 * scale, "{name}: snapshot differs by {err}");
    }
}

/// Several devices as one: the grid cut into slabs, one per device.
#[test]
fn two_devices_share_a_grid() {
    let Some((a, b)) = pair() else { return };
    let dev = Split::with_weights(vec![a, b], vec![2.0, 1.0]).unwrap();
    eprintln!("device: {}", dev.name());
    let model = model(1e-6);
    let mech = Mech::new(&model, &clamp(), true).unwrap();
    let n = mech.n_lattice();
    // the operator, with the planes between the slabs exchanged
    let x: Vec<f64> = (0..n).map(|d| (((d * 2654435761) % 1000) as f64 / 500.0 - 1.0) * 1e-9).collect();
    for op in [&mech.k, &mech.m] {
        let exact = op.apply_vec(&x);
        let ad = dev.operator(op).unwrap();
        let xd = dev.upload(&x).unwrap();
        let mut yd = dev.zeros(n).unwrap();
        dev.apply(&ad, &xd, &mut yd).unwrap();
        let y = dev.download(&yd).unwrap();
        let scale = exact.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let err = y.iter().zip(&exact).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
        assert!(err < 1e-12 * scale, "operator on two devices differs by {err} of {scale}");
        let (here, there) = (Cpu.dot(&x, &exact).unwrap(), dev.dot(&xd, &yd).unwrap());
        assert!((here - there).abs() < 100.0 * 1e-12 * here.abs(), "dot product: {there} against {here}");
    }
    assert_eq!(dev.slabs().unwrap(), vec![0, 27, 41]);
    // the static solution with the multigrid cycle, and the modes
    let f = mech.load_vector(&[Load::Force { region: Region::boxed([40e-6, -1.0, -1.0], [40e-6, 1.0, 1.0]), force: [0.0, 2e-7, -1e-6] }], None).unwrap();
    let direct = mech.solve_static(&f, Solver::Direct).unwrap();
    let cut = mech.solve_static_on(&dev, &f, 1e-10, 50_000).unwrap();
    let scale = direct.u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let err = direct.u.iter().zip(&cut.u).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
    eprintln!("two devices, static solution: differs from the direct solver by {:.1e} ({:?})", err / scale, cut.info);
    assert!(err < 1e-6 * scale, "static solution on two devices differs by {err} of {scale} ({:?})", cut.info);
    if dev.double() {
        let modes = mech.modal(4, None, None).unwrap();
        let block = mech.modal_on(&dev, 4, 1e-6, 5000).unwrap();
        for i in 0..4 {
            assert!((modes.freqs[i] - block.freqs[i]).abs() < 1e-5 * modes.freqs[i], "mode {i}: {} vs {}", block.freqs[i], modes.freqs[i]);
        }
    }
    // explicit time stepping with probes on both sides of the cut
    let mut run = mech.explicit(0.9, None, 400, None);
    run.sources = vec![Source { pattern: f, signal: signal::tone_burst(20e6, 3.0, run.dt, 400) }];
    let g = &model.grid;
    run.probes = vec![3 * g.node(g.nn()[0] - 1, 2, 2) + 2, 3 * g.node(g.nn()[0] / 2, 1, 1), 3 * g.node(3, 4, 2) + 1];
    run.snapshots = vec![200];
    let cpu = explicit(&Cpu, &run).unwrap();
    let r = explicit(&dev, &run).unwrap();
    let scale = cpu.probes[0].iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for p in 0..3 {
        let err = cpu.probes[p].iter().zip(&r.probes[p]).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
        assert!(err < 1e-9 * scale, "two devices: probe {p} differs by {err} of {scale}");
    }
    let err = cpu.snapshots[0].iter().zip(&r.snapshots[0]).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
    assert!(err < 1e-9 * scale, "two devices: snapshot differs by {err}");
}
