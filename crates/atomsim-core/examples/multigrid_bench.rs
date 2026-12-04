//! Conjugate gradients with the diagonal and with the multigrid cycle as
//! preconditioner, on structures of three shapes.
//!
//!     cargo run --release -p atomsim-core --example multigrid_bench [PART OF A NAME] [DEGREE,RANGE,NODES ...]
//!
//! For each structure: the iterations and the operator applications of both
//! (a multigrid cycle of degree d applies the operator 2 d times, the
//! iteration once more), the time of the set-up and of the solve on the CPU,
//! and how far the solution lies from that of the direct solver.

use atomsim_core::device::{Cpu, pcg, pcg_with};
use atomsim_core::geometry::Shape;
use atomsim_core::mech::{Fixed, Load, Mech, Solver};
use atomsim_core::model::{Body, CellSize, GridSpec};
use atomsim_core::multigrid::{Multigrid, Options, Term};
use atomsim_core::{Material, Model, ModelSpec, Region};
use std::collections::BTreeMap;
use std::time::Instant;

fn block(size: [f64; 3], n: [usize; 3]) -> Model {
    let mut materials = BTreeMap::new();
    materials.insert("m".to_string(), Material::isotropic("m", 160e9, 0.22, 2320.0));
    Model::build(&ModelSpec {
        grid: GridSpec::Auto { min: [0.0; 3], max: size, cell: CellSize::PerAxis([size[0] / n[0] as f64, size[1] / n[1] as f64, size[2] / n[2] as f64]), snap: true },
        materials,
        bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: size }, material: "m".into() }],
        min_fill: 1e-3,
        temperature: None,
    })
    .unwrap()
}

fn face(axis: usize, v: f64) -> Region {
    let (mut min, mut max) = ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
    min[axis] = v;
    max[axis] = v;
    Region { min: Some(min), max: Some(max), material: None }
}

fn main() {
    let cases: [(&str, [f64; 3], [usize; 3]); 9] = [
        ("flat 30 x 30 x 2, cells 10 x 10 x 2", [300e-6, 300e-6, 4e-6], [30, 30, 2]),
        ("flat 60 x 60 x 2, cells 10 x 10 x 1", [600e-6, 600e-6, 2e-6], [60, 60, 2]),
        ("beam 200 x 4 x 4", [200e-6, 4e-6, 4e-6], [200, 4, 4]),
        ("plate 60 x 60 x 2", [300e-6, 300e-6, 4e-6], [60, 60, 2]),
        ("plate 120 x 120 x 2", [300e-6, 300e-6, 4e-6], [120, 120, 2]),
        ("plate 150 x 150 x 4, cubes", [300e-6, 300e-6, 8e-6], [150, 150, 4]),
        ("block 16 x 16 x 16", [50e-6; 3], [16, 16, 16]),
        ("block 36 x 36 x 36", [50e-6; 3], [36, 36, 36]),
        ("block 64 x 64 x 64", [50e-6; 3], [64, 64, 64]),
    ];
    let args: Vec<String> = std::env::args().skip(1).collect();
    let only = args.first().cloned();
    let mut variants: Vec<Options> = args
        .iter()
        .skip(1)
        .map(|a| {
            let p: Vec<f64> = a.split(',').map(|v| v.parse().expect("DEGREE,RANGE,NODES")).collect();
            Options { degree: p[0] as usize, range: p[1], nodes: p.get(2).copied().unwrap_or(0.0) as usize }
        })
        .collect();
    if variants.is_empty() {
        variants.push(Options::default());
    }
    let tol = 1e-10;
    println!("conjugate gradients to a relative residual of {tol:.0e} on the CPU ({} threads)\n", rayon::current_num_threads());
    for (name, size, n) in cases {
        if only.as_ref().is_some_and(|o| !o.is_empty() && !name.contains(o.as_str())) {
            continue;
        }
        let model = block(size, n);
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f = mech.load_vector(&[Load::Force { region: face(0, size[0]), force: [0.0, 1e-7, -1e-6] }], None).unwrap();
        let mask = mech.mask();
        let dinv: Vec<f64> = mech.k.diagonal().iter().map(|d| if *d > 0.0 { 1.0 / d } else { 0.0 }).collect();
        println!("{name}: {} unknowns", mech.nfree);
        let reference = if mech.nfree <= 400_000 {
            let t = Instant::now();
            let r = mech.solve_static(&f, Solver::Direct).unwrap();
            println!("  direct                      {:8.2} s", t.elapsed().as_secs_f64());
            Some(r.u)
        } else {
            None
        };
        let off = |x: &[f64]| match &reference {
            Some(u) => {
                let scale = u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                format!("{:.1e}", u.iter().zip(x).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / scale)
            }
            None => "-".into(),
        };
        if std::env::var_os("NO_JACOBI").is_none() {
            let t = Instant::now();
            let (x, info) = pcg(&Cpu, &mech.k, &f, &mask, &dinv, tol, 400_000).unwrap();
            println!("  diagonal                    {:8.2} s  {:6} iterations  {:7} applications  residual {:.1e}  off {}", t.elapsed().as_secs_f64(), info.iterations, info.iterations, info.residual, off(&x));
        }
        for o in &variants {
            let t = Instant::now();
            let mg = Multigrid::new(&model.grid, &[Term { op: &mech.k, coef: 1.0, stiffness: true }], &mech.free, *o).unwrap();
            let setup = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let (x, info) = pcg_with(&Cpu, &mech.k, &f, &mask, &dinv, Some(&mg), tol, 20_000).unwrap();
            println!(
                "  degree {} range {:4.1}: set-up {:6.2} s  solve {:8.2} s  {:6} iterations  {:7} applications  residual {:.1e}  off {}  {}",
                o.degree,
                o.range,
                setup,
                t.elapsed().as_secs_f64(),
                info.iterations,
                info.iterations * (1 + 2 * o.degree),
                info.residual,
                off(&x),
                format!("{}, factor of {} entries ({:.1} per unknown of the structure)", mg.describe(), mg.coarse_work().entries, mg.coarse_work().entries as f64 / mech.nfree as f64)
            );
        }
        println!();
    }
}
