//! The sparse direct solver on structures of three shapes, on one thread and
//! split into tasks.
//!
//!     cargo run --release -p atomsim-core --example direct_bench [PART OF A NAME]
//!
//! For each structure: the size of the largest dense block of the
//! elimination and its multiplications (what the solver decides the number
//! of tasks from), then the factorisation of the stiffness matrix and one
//! solution, on one thread and in eight tasks, and what the solver takes by
//! itself.

use atomsim_core::geometry::Shape;
use atomsim_core::model::{Body, CellSize, GridSpec};
use atomsim_core::linsolve::Direct;
use atomsim_core::mech::{Fixed, Mech};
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
    let cases: [(&str, [f64; 3], [usize; 3]); 6] = [
        ("beam 200 x 4 x 4", [200e-6, 4e-6, 4e-6], [200, 4, 4]),
        ("plate 60 x 60 x 2", [300e-6, 300e-6, 4e-6], [60, 60, 2]),
        ("plate 120 x 120 x 2", [300e-6, 300e-6, 4e-6], [120, 120, 2]),
        ("block 16 x 16 x 16", [50e-6; 3], [16, 16, 16]),
        ("block 28 x 28 x 28", [50e-6; 3], [28, 28, 28]),
        ("block 36 x 36 x 36", [50e-6; 3], [36, 36, 36]),
    ];
    println!("Cholesky factorisation of the stiffness matrix and one solution; seconds, best of three\n");
    // an argument keeps the cases whose name contains it
    let only = std::env::args().nth(1);
    for (name, size, n) in cases {
        if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
            continue;
        }
        let model = block(size, n);
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let k = mech.assemble(&mech.k);
        let rhs: Vec<f64> = (0..k.nrows).map(|i| ((i * 37 % 101) as f64 - 50.0) * 1e-9).collect();
        let auto = Direct::cholesky(&k).unwrap();
        let (work, reference) = (auto.work(), auto.solve(&rhs));
        let scale = reference.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        print!("{name:<20} {:>7} unknowns  largest block {:>5}  {:>8.2e} multiplications  takes {} task(s) ", k.nrows, work.front, work.flops, work.tasks);
        for tasks in [1, 8] {
            let best = |f: &mut dyn FnMut()| (0..3).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() }).fold(f64::MAX, f64::min);
            let mut fact = None;
            let t_factor = best(&mut || fact = Some(Direct::cholesky_with(&k, Some(tasks)).unwrap()));
            let fact = fact.unwrap();
            let mut x = vec![];
            let t_solve = best(&mut || x = fact.solve(&rhs));
            let diff = x.iter().zip(&reference).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / scale;
            print!("  {tasks} task(s): factor {t_factor:7.3} solve {t_solve:6.3} (differs by {diff:.0e})");
        }
        println!();
    }
}
