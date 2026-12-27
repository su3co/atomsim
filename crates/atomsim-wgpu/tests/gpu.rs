//! CPU against a Vulkan or Metal device: the same solvers on both must
//! agree. The tests run on the device named by `ATOMSIM_WGPU_DEVICE`
//! (`vulkan:0`, `metal:0`, ...; `auto` takes the first GPU listed) and pass
//! without running when it is not set: a test run must not take a GPU that
//! someone else is using. A device in double precision must agree with the
//! CPU as the CUDA backend does; one in single precision (Metal) to what
//! single precision allows.

use atomsim_core::device::{Cpu, Device, Source, explicit, explicit_with, signal};
use atomsim_core::mech::{Fixed, Load, Mech, Solver};
use atomsim_core::model::{Model, ModelSpec, Region};
use atomsim_core::split::Split;
use atomsim_wgpu::{Api, Wgpu};

/// The device opened twice, or with the device `ATOMSIM_WGPU_DEVICE2` names
/// as the second (another GPU of the machine).
fn pair() -> Option<(Wgpu, Wgpu)> {
    let a = gpu()?;
    let b = match std::env::var("ATOMSIM_WGPU_DEVICE2") {
        Ok(named) => {
            let (api, index) = Api::parse(&named).unwrap_or_else(|| panic!("ATOMSIM_WGPU_DEVICE2={named}: expected vulkan:N or metal:N"));
            Wgpu::new(api, index).expect("opening the second device")
        }
        Err(_) => Wgpu::new(a.info().api, a.info().index).expect("opening the device a second time"),
    };
    Some((a, b))
}

fn gpu() -> Option<Wgpu> {
    let named = match std::env::var("ATOMSIM_WGPU_DEVICE") {
        Ok(s) => s,
        Err(_) => {
            eprintln!("ATOMSIM_WGPU_DEVICE is not set: skipping");
            return None;
        }
    };
    let (api, index) = if named == "auto" {
        match atomsim_wgpu::all_devices().iter().find(|d| d.kind != "CPU") {
            Some(d) => (d.api, d.index),
            None => {
                eprintln!("no Vulkan or Metal GPU: skipping");
                return None;
            }
        }
    } else {
        Api::parse(&named).unwrap_or_else(|| panic!("ATOMSIM_WGPU_DEVICE={named}: expected vulkan:N, metal:N or auto"))
    };
    let dev = Wgpu::new(api, index).expect("opening the device");
    eprintln!("device: {}", dev.name());
    Some(dev)
}

/// Relative agreement asked of a device: rounding in double precision, a
/// few digits in single precision.
fn tol(dev: &Wgpu, double: f64, single: f64) -> f64 {
    if dev.double() { double } else { single }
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
fn vector_kernels_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    // more entries than one row of workgroups reaches on a small device, and not a multiple of the workgroup
    let n = 300_007;
    let a: Vec<f64> = (0..n).map(|i| ((i * 2654435761usize) % 1000) as f64 / 500.0 - 1.0).collect();
    let b: Vec<f64> = (0..n).map(|i| ((i * 40503usize) % 997) as f64 / 400.0 - 1.2).collect();
    let t = tol(&dev, 1e-13, 1e-5);
    let close = |got: &[f64], want: &[f64], what: &str| {
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let err = got.iter().zip(want).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(got.len() == want.len() && err <= t * scale, "{what} differs by {err} (scale {scale})");
    };
    let (da, db) = (dev.upload(&a).unwrap(), dev.upload(&b).unwrap());
    close(&dev.download(&da).unwrap(), &a, "upload and download");
    // dot products (also of a vector with itself)
    let want = Cpu.dot(&a, &b).unwrap();
    assert!((dev.dot(&da, &db).unwrap() - want).abs() <= tol(&dev, 1e-11, 1e-3) * a.len() as f64 * 1e-2, "dot");
    let norm = Cpu.dot(&a, &a).unwrap();
    assert!((dev.dot(&da, &da).unwrap() - norm).abs() <= tol(&dev, 1e-12, 1e-4) * norm, "norm");
    // several dot products read back together (more of them than one read-back holds, one of empty vectors): each as it is alone
    let empty = dev.zeros(0).unwrap();
    let alone = [dev.dot(&da, &db).unwrap(), dev.dot(&da, &da).unwrap(), dev.dot(&db, &db).unwrap()];
    let mut pairs: Vec<(&_, &_)> = (0..150).map(|i| [(&da, &db), (&da, &da), (&db, &db)][i % 3]).collect();
    pairs.insert(100, (&empty, &empty));
    let together = dev.dots(&pairs).unwrap();
    assert_eq!(together.len(), 151);
    assert!(together[100] == 0.0 && together.iter().enumerate().filter(|(i, _)| *i != 100).all(|(i, v)| v.to_bits() == alone[(if i > 100 { i - 1 } else { i }) % 3].to_bits()), "dot products read back together");
    assert!(dev.dots(&[]).unwrap().is_empty());
    // y += alpha x; y = x + beta y; y = a .* b; x *= d; x *= alpha; copy
    let (mut y, mut dy) = (b.clone(), dev.upload(&b).unwrap());
    Cpu.axpy(0.75, &a, &mut y).unwrap();
    dev.axpy(0.75, &da, &mut dy).unwrap();
    close(&dev.download(&dy).unwrap(), &y, "axpy");
    Cpu.xpby(&a, -0.4, &mut y).unwrap();
    dev.xpby(&da, -0.4, &mut dy).unwrap();
    close(&dev.download(&dy).unwrap(), &y, "xpby");
    let (mut p, mut dp) = (vec![0.0; n], dev.zeros(n).unwrap());
    Cpu.mul(&a, &y, &mut p).unwrap();
    dev.mul(&da, &dy, &mut dp).unwrap();
    Cpu.mul_assign(&b, &mut p).unwrap();
    dev.mul_assign(&db, &mut dp).unwrap();
    Cpu.scale(-3.5, &mut p).unwrap();
    dev.scale(-3.5, &mut dp).unwrap();
    close(&dev.download(&dp).unwrap(), &p, "mul, mul_assign, scale");
    let mut dc = dev.zeros(n).unwrap();
    dev.copy(&dp, &mut dc).unwrap();
    close(&dev.download(&dc).unwrap(), &p, "copy");
    // combinations of vectors, one and several
    let (mut c1, mut c2) = (b.clone(), vec![0.0; n]);
    Cpu.combine_many(&[&a, &y, &p], &[&[0.5, -0.25, 0.0], &[1.5, 0.0, -2.0]], &mut [&mut c1, &mut c2]).unwrap();
    let (mut d1, mut d2) = (dev.upload(&b).unwrap(), dev.zeros(n).unwrap());
    dev.combine_many(&[&da, &dy, &dp], &[&[0.5, -0.25, 0.0], &[1.5, 0.0, -2.0]], &mut [&mut d1, &mut d2]).unwrap();
    close(&dev.download(&d1).unwrap(), &c1, "combination");
    close(&dev.download(&d2).unwrap(), &c2, "second combination");
    // the explicit update and a gather with an offset
    let (mut uold, mut duold) = (b.clone(), dev.upload(&b).unwrap());
    Cpu.leapfrog(&a, &mut uold, &y, &b, &a, &p).unwrap();
    dev.leapfrog(&da, &mut duold, &dy, &db, &da, &dp).unwrap();
    close(&dev.download(&duold).unwrap(), &uold, "leapfrog");
    let idx: Vec<usize> = (0..1000).map(|i| (i * 7919) % n).collect();
    let didx = dev.upload_indices(&idx).unwrap();
    let (mut out, mut dout) = (vec![0.0; 1500], dev.zeros(1500).unwrap());
    Cpu.gather(&a, &idx, 1000, &mut out, 400).unwrap();
    dev.gather(&da, &didx, 1000, &mut dout, 400).unwrap();
    close(&dev.download(&dout).unwrap(), &out, "gather");
    // many kernels queued before a read: more than one submission, every number in its slot
    let (mut z, mut dz) = (a.clone(), dev.upload(&a).unwrap());
    for k in 0..3000 {
        let alpha = 1e-3 * ((k % 17) as f64 - 8.0);
        Cpu.axpy(alpha, &b, &mut z).unwrap();
        dev.axpy(alpha, &db, &mut dz).unwrap();
    }
    let t = tol(&dev, 1e-12, 1e-3);
    let scale = z.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let err = dev.download(&dz).unwrap().iter().zip(&z).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(err <= t * scale, "3000 queued kernels differ by {err} (scale {scale})");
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
        eprintln!("operator: differs from the CPU by {:.1e} of its largest entry", err / scale);
        assert!(err < tol(&dev, 1e-12, 2e-5) * scale, "operator differs by {err} (scale {scale})");
        let d_cpu = Cpu.dot(&x, &y_cpu).unwrap();
        let d_gpu = dev.dot(&xd, &yd).unwrap();
        assert!((d_cpu - d_gpu).abs() < tol(&dev, 1e-11, 1e-4) * d_cpu.abs());
    }
}

#[test]
fn static_and_modal_match_the_direct_solvers() {
    let Some(dev) = gpu() else { return };
    let model = model(1e-6);
    let mech = Mech::new(&model, &clamp(), true).unwrap();
    let f = mech.load_vector(&[Load::Force { region: Region::boxed([40e-6, -1.0, -1.0], [40e-6, 1.0, 1.0]), force: [0.0, 2e-7, -1e-6] }], None).unwrap();
    let direct = mech.solve_static(&f, Solver::Direct).unwrap();
    // (a device in single precision solves for corrections, and the CPU refines them in double: the same tolerance holds)
    let gpu = mech.solve_static_on(&dev, &f, 1e-10, 50_000).unwrap();
    let scale = direct.u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let err = direct.u.iter().zip(&gpu.u).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("static solution: differs from the direct solver by {:.1e} of the largest displacement ({:?})", err / scale, gpu.info);
    assert!(err < 1e-6 * scale, "static solution differs by {err} of {scale} ({:?})", gpu.info);
    let modes = mech.modal(4, None, None).unwrap();
    if !dev.double() {
        // the block eigen-solver is refused in single precision, and says why
        let e = mech.modal_on(&dev, 4, 1e-6, 5000).err().expect("refused").to_string();
        assert!(e.contains("single precision") && e.contains("direct method"), "{e}");
        return;
    }
    let block = mech.modal_on(&dev, 4, 1e-6, 5000).unwrap();
    eprintln!("modes: frequencies differ from the direct solver by {:?} ({:?})", (0..4).map(|i| format!("{:.1e}", (modes.freqs[i] - block.freqs[i]).abs() / modes.freqs[i])).collect::<Vec<_>>(), block.info);
    for i in 0..4 {
        assert!((modes.freqs[i] - block.freqs[i]).abs() < 1e-5 * modes.freqs[i], "mode {i}: {} vs {}", block.freqs[i], modes.freqs[i]);
    }
}

/// Checks of the validation suite on a device with double precision, and on one
/// without (the block eigen-solver needs doubles: four checks).
const CHECKS: usize = 116;
const CHECKS_SINGLE: usize = 112;

#[test]
fn the_validation_cases_pass_on_the_device() {
    // every closed-form case of `atomsim validate`, as the command runs it on a GPU
    let Some(dev) = gpu() else { return };
    let mut checks = 0;
    for name in atomsim_core::validation::names() {
        for c in atomsim_core::validation::run_case(name, &dev, true).unwrap_or_else(|e| panic!("{name}: {e:#}")) {
            assert!(c.passed(), "{name}: {} = {} against {} (error {:.2e}, tolerance {:.0e})", c.name, c.value, c.reference, c.error(), c.tolerance);
            checks += 1;
        }
    }
    eprintln!("validation: {checks} checks passed");
    // (the two of the block eigen-solver do not apply in single precision)
    assert_eq!(checks, if dev.double() { CHECKS } else { CHECKS_SINGLE });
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
            assert!(err < tol(&dev, 1e-9, 2e-2) * scale, "{name}: probe {p} differs by {err} of {scale}");
        }
        let err = cpu.snapshots[0].iter().zip(&r.snapshots[0]).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("explicit run ({name}): the field after 200 steps differs from the CPU by {:.1e} of the largest probe value; {:.0} million entries per second", err / scale, r.rate / 1e6);
        assert!(err < tol(&dev, 1e-9, 2e-2) * scale, "{name}: snapshot differs by {err}");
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
        assert!(err < (if dev.double() { 1e-12 } else { 2e-5 }) * scale, "operator on two devices differs by {err} of {scale}");
        let (here, there) = (Cpu.dot(&x, &exact).unwrap(), dev.dot(&xd, &yd).unwrap());
        assert!((here - there).abs() < 100.0 * (if dev.double() { 1e-12 } else { 2e-5 }) * here.abs(), "dot product: {there} against {here}");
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
        assert!(err < (if dev.double() { 1e-9 } else { 2e-2 }) * scale, "two devices: probe {p} differs by {err} of {scale}");
    }
    let err = cpu.snapshots[0].iter().zip(&r.snapshots[0]).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
    assert!(err < (if dev.double() { 1e-9 } else { 2e-2 }) * scale, "two devices: snapshot differs by {err}");
}
