//! Pressure acoustics in the fluids of the model, and their coupling to the
//! structure. Cavity eigenmodes; the frequency-domain response with
//! radiating, impedance and vibrating walls, absorbing layers, a uniform
//! mean flow, and fluids with losses (narrow gaps and ducts with their
//! viscous and thermal boundary layers, porous absorbers); the coupled
//! structure-fluid response (the structure loads the fluid with its
//! acceleration, the fluid loads the structure with its pressure); the
//! pressure in time; and the field far outside the grid from the solution
//! on it.

use crate::blockop::{BlockOp, SizeClasses, active_nodes, build_table, number_free, real_sizes};
use crate::damping::{Pml, stretched_sizes};
use crate::eigen::{EigOptions, lanczos};
use crate::element::{advect_brick, gradient_brick, mass_brick, scalar_brick};
use crate::linsolve::Direct;
use crate::mech::{Damping, Mech};
use crate::model::{FaceDir, Model, Region, face_area, face_center, neighbour};
use crate::sparse::{Csr, bmat};
use anyhow::{Result, bail};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AcousticBc {
    /// Plane-wave radiation (impedance `rho c`) through the free faces of
    /// the fluid that face `face`.
    Radiation { region: Region, face: String },
    /// A wall of specific impedance `z` (Pa s/m).
    Impedance { region: Region, face: String, z: f64 },
    /// Pressure fixed on the nodes of a region (0: pressure release).
    Pressure { region: Region, value: f64 },
    /// A wall that accelerates into the fluid with amplitude `accel` (m/s^2).
    Acceleration { region: Region, face: String, accel: f64 },
}

/// What surrounds and moves the fluid in a frequency-domain study.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Medium {
    /// Absorbing layers at the outer faces of the grid: outgoing sound
    /// decays in them without reflection, as into open space.
    #[serde(default)]
    pub pml: Option<Pml>,
    /// Uniform mean flow of the fluid (m/s), slower than sound: the waves
    /// are carried along (the convected wave equation).
    #[serde(default)]
    pub flow: Option<[f64; 3]>,
}

pub struct Acoustic<'m> {
    pub model: &'m Model,
    /// `int grad N . grad N / rho` of the free fluids
    pub k: BlockOp<f64>,
    /// `int N N / (rho c^2)` of the free fluids
    pub m: BlockOp<f64>,
    pub active: Vec<bool>,
    classes: SizeClasses<f64>,
}

/// A quarter of a boundary face with an impedance.
struct Wall {
    node: usize,
    /// A quarter of the face area.
    area: f64,
    elem: usize,
    dir: FaceDir,
    /// Specific impedance; that of a plane wave in the fluid when absent.
    z: Option<f64>,
}

struct Setup {
    free: Vec<bool>,
    map: Vec<i32>,
    nfree: usize,
    prescribed: Vec<f64>,
    /// source vector (lattice): accelerating walls
    q: Vec<f64>,
    walls: Vec<Wall>,
}

const DIRS: [FaceDir; 6] = [FaceDir { axis: 0, plus: false }, FaceDir { axis: 0, plus: true }, FaceDir { axis: 1, plus: false }, FaceDir { axis: 1, plus: true }, FaceDir { axis: 2, plus: false }, FaceDir { axis: 2, plus: true }];

/// The fluid operators at one frequency, on the lattice.
struct Operators {
    k: BlockOp<Complex64>,
    m: BlockOp<Complex64>,
    /// `int N u . grad N / (rho c^2)` of a mean flow
    g: Option<BlockOp<Complex64>>,
}

impl Operators {
    /// `K - w^2 M + 2 i w G` applied to a lattice field.
    fn apply(&self, w: f64, x: &[Complex64]) -> Vec<Complex64> {
        let mut y = self.k.apply_vec(x);
        let my = self.m.apply_vec(x);
        for i in 0..y.len() {
            y[i] -= my[i] * (w * w);
        }
        if let Some(g) = &self.g {
            let gy = g.apply_vec(x);
            for i in 0..y.len() {
                y[i] += gy[i] * Complex64::new(0.0, 2.0 * w);
            }
        }
        y
    }

    /// The same as a matrix on the unknowns of `map`.
    fn assemble(&self, w: f64, map: &[i32], n: usize) -> Csr<Complex64> {
        let one = Complex64::new(1.0, 0.0);
        let mut a = self.k.assemble(map, map, n, n).add_scaled(one, &self.m.assemble(map, map, n, n), Complex64::new(-w * w, 0.0));
        if let Some(g) = &self.g {
            a = a.add_scaled(one, &g.assemble(map, map, n, n), Complex64::new(0.0, 2.0 * w));
        }
        a
    }
}

impl<'m> Acoustic<'m> {
    pub fn new(model: &'m Model) -> Result<Acoustic<'m>> {
        let grid = &model.grid;
        let classes = SizeClasses::new(&real_sizes(grid));
        let key = |e: usize| if model.is_fluid(e) { Some(model.mat[e] as u32) } else { None };
        let (eidx, kt) = build_table(grid, &classes, key, |h, m| {
            let r = 1.0 / model.materials[m as usize - 1].density;
            scalar_brick::<f64>(h, &[[r, 0.0, 0.0], [0.0, r, 0.0], [0.0, 0.0, r]])
        });
        if eidx.iter().all(|i| *i == 0) {
            bail!("the model has no fluid (a material with a speed of sound and no stiffness)");
        }
        let (_, mt) = build_table(grid, &classes, key, |h, m| {
            let mat = &model.materials[m as usize - 1];
            let c = mat.sound_speed.unwrap();
            mass_brick::<f64>(h).iter().map(|v| v / (mat.density * c * c)).collect()
        });
        let nn = grid.nn();
        let k = BlockOp { nn, dr: 1, dc: 1, kron: false, eidx: eidx.clone(), escale: vec![], table: kt };
        let m = BlockOp { nn, dr: 1, dc: 1, kron: false, eidx, escale: vec![], table: mt };
        let active = active_nodes(grid, &k.eidx);
        Ok(Acoustic { model, k, m, active, classes })
    }

    /// Whether a fluid of the model has losses that depend on the frequency
    /// (a narrow gap, a porous absorber): such a model has no real modes and
    /// no time-domain study.
    pub fn lossy(&self) -> bool {
        self.model.materials.iter().any(|m| m.is_fluid() && m.is_lossy_fluid())
    }

    fn free_faces(&self, region: &Region, face: &str) -> Result<Vec<(usize, FaceDir)>> {
        let g = &self.model.grid;
        let dir = FaceDir::parse(face)?;
        let bx = region.aabb();
        let out: Vec<(usize, FaceDir)> = (0..g.n_elems()).filter(|&e| self.k.eidx[e] != 0 && bx.contains(face_center(g, e, dir), g.tol()) && !neighbour(g, e, dir).is_some_and(|o| self.k.eidx[o] != 0)).map(|e| (e, dir)).collect();
        if out.is_empty() {
            bail!("an acoustic boundary condition finds no free {face} face of the fluid in its region");
        }
        Ok(out)
    }

    fn setup(&self, bcs: &[AcousticBc]) -> Result<Setup> {
        let model = self.model;
        let g = &model.grid;
        let n = g.n_nodes();
        let mut free = self.active.clone();
        let mut prescribed = vec![0.0; n];
        let mut q = vec![0.0; n];
        let mut walls = vec![];
        for bc in bcs {
            match bc {
                AcousticBc::Pressure { region, value } => {
                    let nodes = region.nodes(model, Some(&self.active))?;
                    if nodes.is_empty() {
                        bail!("a fixed pressure selects no node of the fluid");
                    }
                    for i in nodes {
                        free[i] = false;
                        prescribed[i] = *value;
                    }
                }
                AcousticBc::Radiation { region, face } | AcousticBc::Impedance { region, face, .. } => {
                    for (e, dir) in self.free_faces(region, face)? {
                        let z = match bc {
                            AcousticBc::Impedance { z, .. } => Some(*z),
                            _ => None,
                        };
                        let nodes = g.elem_nodes(e);
                        for a in dir.local_nodes() {
                            walls.push(Wall { node: nodes[a], area: face_area(g, e, dir) * 0.25, elem: e, dir, z });
                        }
                    }
                }
                AcousticBc::Acceleration { region, face, accel } => {
                    for (e, dir) in self.free_faces(region, face)? {
                        let nodes = g.elem_nodes(e);
                        for a in dir.local_nodes() {
                            q[nodes[a]] += accel * face_area(g, e, dir) * 0.25;
                        }
                    }
                }
            }
        }
        let (map, nfree) = number_free(&free);
        Ok(Setup { free, map, nfree, prescribed, q, walls })
    }

    /// Boundary admittance `A / z` on the nodes at the angular frequency `w`
    /// (lattice). A radiating face has the impedance of a plane wave in its
    /// fluid; a mean flow through it carries the wave out faster or slower.
    fn admittance(&self, s: &Setup, w: f64, medium: &Medium) -> Vec<Complex64> {
        let mut c = vec![Complex64::new(0.0, 0.0); self.active.len()];
        for wall in &s.walls {
            let y = match wall.z {
                Some(z) => Complex64::new(1.0 / z, 0.0),
                None => {
                    let mat = self.model.material(wall.elem).unwrap();
                    let (rho, bulk) = mat.acoustic_constants(w);
                    let mach = medium.flow.map_or(0.0, |u| u[wall.dir.axis] * if wall.dir.plus { 1.0 } else { -1.0 } / mat.sound_speed.unwrap());
                    (1.0 - mach) / (rho * bulk).sqrt()
                }
            };
            c[wall.node] += y * wall.area;
        }
        c
    }

    /// The fluid operators at the angular frequency `w`: complex where a
    /// layer absorbs, where a fluid has losses, and with a mean flow.
    fn operators(&self, w: f64, medium: &Medium) -> Result<Operators> {
        let model = self.model;
        let grid = &model.grid;
        let (sizes, _) = stretched_sizes(grid, medium.pml.as_ref());
        let classes = SizeClasses::new(&sizes);
        let key = |e: usize| if self.k.eidx[e] != 0 { Some(model.mat[e] as u32) } else { None };
        let consts: Vec<(Complex64, Complex64)> = model.materials.iter().map(|m| m.acoustic_constants(w)).collect();
        let flow = medium.flow.filter(|u| u.iter().any(|v| *v != 0.0));
        if let Some(u) = flow {
            let speed = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            for m in model.materials.iter().filter(|m| m.is_fluid()) {
                if m.is_lossy_fluid() {
                    bail!("a mean flow goes with free fluids: {:?} is a narrow gap or a porous absorber", m.name);
                }
                if speed >= m.sound_speed.unwrap() {
                    bail!("the mean flow ({speed} m/s) must be slower than sound in {:?}", m.name);
                }
            }
        }
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (eidx, kt) = build_table(grid, &classes, key, |h, m| {
            let (rho, bulk) = consts[m as usize - 1];
            let mut t: Vec<Complex64> = scalar_brick::<Complex64>(h, &eye).iter().map(|v| v / rho).collect();
            if let Some(u) = flow {
                // the wave carried by the flow: - (u . grad N)(u . grad N) / (rho c^2)
                let uu = [[u[0] * u[0], u[0] * u[1], u[0] * u[2]], [u[1] * u[0], u[1] * u[1], u[1] * u[2]], [u[2] * u[0], u[2] * u[1], u[2] * u[2]]];
                for (a, b) in t.iter_mut().zip(scalar_brick::<Complex64>(h, &uu)) {
                    *a -= b / bulk;
                }
            }
            t
        });
        let (_, mt) = build_table(grid, &classes, key, |h, m| mass_brick::<Complex64>(h).iter().map(|v| v / consts[m as usize - 1].1).collect());
        let nn = grid.nn();
        let g = flow.map(|u| {
            let (_, gt) = build_table(grid, &classes, key, |h, m| advect_brick::<Complex64>(h, u).iter().map(|v| v / consts[m as usize - 1].1).collect());
            BlockOp { nn, dr: 1, dc: 1, kron: false, eidx: eidx.clone(), escale: vec![], table: gt }
        });
        Ok(Operators { k: BlockOp { nn, dr: 1, dc: 1, kron: false, eidx: eidx.clone(), escale: vec![], table: kt }, m: BlockOp { nn, dr: 1, dc: 1, kron: false, eidx, escale: vec![], table: mt }, g })
    }

    /// Eigenfrequencies (Hz) and pressure shapes of the fluid with rigid
    /// walls, apart from the pressure-release conditions in `bcs`. The
    /// uniform pressure of a closed cavity (0 Hz) is included.
    pub fn modal(&self, nev: usize, bcs: &[AcousticBc]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        if self.lossy() {
            bail!("a fluid with losses (a narrow gap, a porous absorber) has no real modes: use the frequency response");
        }
        let s = self.setup(bcs)?;
        let k = self.k.assemble(&s.map, &s.map, s.nfree, s.nfree);
        let m = self.m.assemble(&s.map, &s.map, s.nfree, s.nfree);
        let (dk, dm) = (k.diagonal(), m.diagonal());
        let top = dk.iter().zip(&dm).map(|(a, b)| a / b).fold(0.0f64, f64::max);
        let sigma = -1e-8 * top;
        let fact = Direct::cholesky(&k.add_scaled(1.0, &m, -sigma))?;
        let r = lanczos(s.nfree, sigma, &mut |b| fact.solve(b), &mut |x| m.matvec(x), &EigOptions { nev, ..Default::default() })?;
        let mut order: Vec<usize> = (0..r.values.len()).collect();
        order.sort_by(|a, b| r.values[*a].partial_cmp(&r.values[*b]).unwrap());
        let n = self.active.len();
        let mut freqs = vec![];
        let mut shapes = vec![];
        for i in order {
            freqs.push(r.values[i].max(0.0).sqrt() / (2.0 * std::f64::consts::PI));
            let mut p = vec![0.0; n];
            let mut q = 0;
            for j in 0..n {
                if s.free[j] {
                    p[j] = r.vectors[i][q];
                    q += 1;
                }
            }
            shapes.push(p);
        }
        Ok((freqs, shapes))
    }

    /// Pressure response of the fluid alone at each frequency (Hz); `visit`
    /// receives the frequency index and the complex pressure per node.
    pub fn harmonic(&self, bcs: &[AcousticBc], freqs: &[f64], visit: &mut dyn FnMut(usize, &[Complex64])) -> Result<()> {
        self.harmonic_in(bcs, freqs, &Medium::default(), visit)
    }

    /// The same with absorbing layers or a mean flow (`medium`).
    pub fn harmonic_in(&self, bcs: &[AcousticBc], freqs: &[f64], medium: &Medium, visit: &mut dyn FnMut(usize, &[Complex64])) -> Result<()> {
        let s = self.setup(bcs)?;
        let n = self.active.len();
        let fixed: Vec<Complex64> = s.prescribed.iter().map(|v| Complex64::new(*v, 0.0)).collect();
        let driven = s.prescribed.iter().any(|v| *v != 0.0);
        for (i, fr) in freqs.iter().enumerate() {
            let w = 2.0 * std::f64::consts::PI * fr;
            let ops = self.operators(w, medium)?;
            let mut a = ops.assemble(w, &s.map, s.nfree);
            let adm = self.admittance(&s, w, medium);
            a.add_diagonal(&(0..n).filter(|j| s.free[*j]).map(|j| adm[j] * Complex64::new(0.0, w)).collect::<Vec<_>>());
            let lift = if driven { ops.apply(w, &fixed) } else { vec![] };
            let rhs: Vec<Complex64> = (0..n).filter(|j| s.free[*j]).map(|j| Complex64::new(s.q[j], 0.0) - if driven { lift[j] } else { Complex64::new(0.0, 0.0) }).collect();
            let x = Direct::lu(&a)?.solve(&rhs);
            let mut p = fixed.clone();
            let mut q = 0;
            for j in 0..n {
                if s.free[j] {
                    p[j] = x[q];
                    q += 1;
                }
            }
            visit(i, &p);
        }
        Ok(())
    }

    /// The pressure in time, from rest or from the field `start`, with the
    /// accelerating walls of `bcs` following `signal` (`signal[n]` at the
    /// time `(n + 1) dt`). Radiating and impedance walls take sound out;
    /// fixed pressures must be zero. Newmark's rule of the average
    /// acceleration: stable for every time step, no damping of its own.
    /// `visit` receives the step and the pressure per node after it.
    pub fn transient(&self, bcs: &[AcousticBc], signal: &[f64], dt: f64, start: Option<&[f64]>, visit: &mut dyn FnMut(usize, &[f64])) -> Result<()> {
        if !(dt > 0.0) {
            bail!("the time step of a transient run must be positive");
        }
        if self.lossy() {
            bail!("a fluid with losses that depend on the frequency (a narrow gap, a porous absorber) has no time-domain study");
        }
        let s = self.setup(bcs)?;
        if s.prescribed.iter().any(|v| *v != 0.0) {
            bail!("in time a fixed pressure must be zero (a pressure release)");
        }
        let n = self.active.len();
        let (nf, pick) = (s.nfree, |v: &[f64]| -> Vec<f64> { (0..n).filter(|j| s.free[*j]).map(|j| v[j]).collect() });
        let k = self.k.assemble(&s.map, &s.map, nf, nf);
        let m = self.m.assemble(&s.map, &s.map, nf, nf);
        let adm = self.admittance(&s, 0.0, &Medium::default());
        let c: Vec<f64> = pick(&adm.iter().map(|v| v.re).collect::<Vec<_>>());
        let q = pick(&s.q);
        let (a0, a1, a2) = (4.0 / (dt * dt), 2.0 / dt, 4.0 / dt);
        let mut lhs = k.add_scaled(1.0, &m, a0);
        lhs.add_diagonal(&c.iter().map(|v| a1 * v).collect::<Vec<_>>());
        let fact = Direct::cholesky(&lhs)?;
        let mut x = start.map_or(vec![0.0; nf], pick);
        let mut v = vec![0.0; nf];
        // the acceleration of the start: M a = - K p (no source before the first step)
        let mut acc = if start.is_some() { Direct::cholesky(&m)?.solve(&k.matvec(&x).iter().map(|y| -y).collect::<Vec<_>>()) } else { vec![0.0; nf] };
        let mut field = vec![0.0; n];
        for (step, sv) in signal.iter().enumerate() {
            let wm: Vec<f64> = (0..nf).map(|i| a0 * x[i] + a2 * v[i] + acc[i]).collect();
            let mut rhs = m.matvec(&wm);
            for i in 0..nf {
                rhs[i] += c[i] * (a1 * x[i] + v[i]) + sv * q[i];
            }
            let xn = fact.solve(&rhs);
            for i in 0..nf {
                let an = a0 * (xn[i] - x[i]) - a2 * v[i] - acc[i];
                v[i] += 0.5 * dt * (acc[i] + an);
                acc[i] = an;
            }
            x = xn;
            let mut j = 0;
            for i in 0..n {
                if s.free[i] {
                    field[i] = x[j];
                    j += 1;
                }
            }
            visit(step, &field);
        }
        Ok(())
    }

    /// The pressure at points outside the grid, from the solution `p` at the
    /// angular frequency `w`: the Helmholtz-Kirchhoff integral over the
    /// faces of the box `surface`, which must lie in a free fluid and
    /// enclose every source and scatterer. `mirror` names a rigid plane
    /// (axis, coordinate) that the box rests on, an infinite baffle: its
    /// image takes the place of the missing face.
    pub fn far_field(&self, p: &[Complex64], w: f64, surface: &Region, mirror: Option<(usize, f64)>, points: &[[f64; 3]]) -> Result<Vec<Complex64>> {
        let g = &self.model.grid;
        let bx = surface.aabb();
        // the surface is the boundary of the box: what the box holds (sources, bodies) is behind it
        let inside = |e: usize| bx.contains(g.elem_center(e), g.tol());
        let mut out = vec![Complex64::new(0.0, 0.0); points.len()];
        let mut speed: Option<f64> = None;
        let mut faces = 0;
        for e in (0..g.n_elems()).filter(|e| inside(*e)) {
            for d in DIRS {
                let other = neighbour(g, e, d);
                if other.is_some_and(inside) {
                    continue;
                }
                let on_mirror = mirror.is_some_and(|(axis, at)| axis == d.axis && (face_center(g, e, d)[axis] - at).abs() <= g.tol());
                if on_mirror {
                    continue;
                }
                let Some(o) = other.filter(|o| self.k.eidx[*o] != 0 && self.k.eidx[e] != 0) else {
                    bail!("the surface of the far-field integral must lie inside the fluid: its face at {:?} (normal {:?}) does not", face_center(g, e, d), d.normal());
                };
                let mat = self.model.material(e).unwrap();
                if mat.is_lossy_fluid() || self.model.mat[o] != self.model.mat[e] {
                    bail!("the surface of the far-field integral must lie in one free fluid");
                }
                let c = mat.sound_speed.unwrap();
                if speed.is_some_and(|s| s != c) {
                    bail!("the surface of the far-field integral must lie in one free fluid");
                }
                speed = Some(c);
                let k = w / c;
                let (h_in, h_out) = (g.elem_size(e)[d.axis], g.elem_size(o)[d.axis]);
                let nodes = g.elem_nodes(e);
                let onodes = g.elem_nodes(o);
                let near = d.local_nodes();
                let far = FaceDir { axis: d.axis, plus: !d.plus }.local_nodes();
                // the slope across the face from the planes of nodes on either side of it
                let mean = |ns: &[usize; 8], l: &[usize; 4]| l.iter().map(|a| p[ns[*a]]).sum::<Complex64>() * 0.25;
                let dpdn = (mean(&onodes, &near) - mean(&nodes, &far)) / (h_in + h_out);
                let mut normal = [0.0; 3];
                normal[d.axis] = if d.plus { 1.0 } else { -1.0 };
                let (t1, t2) = ((d.axis + 1) % 3, (d.axis + 2) % 3);
                let size = g.elem_size(e);
                let centre = face_center(g, e, d);
                let quarter = face_area(g, e, d) * 0.25;
                for gp in 0..4 {
                    let (s1, s2) = (if gp & 1 == 1 { crate::element::GP } else { -crate::element::GP }, if gp & 2 == 2 { crate::element::GP } else { -crate::element::GP });
                    let mut y = centre;
                    y[t1] += 0.5 * s1 * size[t1];
                    y[t2] += 0.5 * s2 * size[t2];
                    // the pressure on the face, bilinear between its four nodes
                    let pq: Complex64 = near.iter().map(|a| {
                        let (b1, b2) = (if (a >> t1) & 1 == 1 { 1.0 } else { -1.0 }, if (a >> t2) & 1 == 1 { 1.0 } else { -1.0 });
                        p[nodes[*a]] * (0.25 * (1.0 + b1 * s1) * (1.0 + b2 * s2))
                    }).sum();
                    for (x, acc) in points.iter().zip(out.iter_mut()) {
                        let mut images = vec![*x];
                        if let Some((axis, at)) = mirror {
                            let mut xm = *x;
                            xm[axis] = 2.0 * at - x[axis];
                            images.push(xm);
                        }
                        for x in images {
                            let r = [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
                            let dist = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                            if dist < 1e-12 {
                                bail!("a far-field point lies on the surface of the integral");
                            }
                            let green = Complex64::new(0.0, -k * dist).exp() / (4.0 * std::f64::consts::PI * dist);
                            let dgreen = Complex64::new(1.0 / dist, k) * green * ((r[0] * normal[0] + r[1] * normal[1] + r[2] * normal[2]) / dist);
                            *acc += (pq * dgreen - green * dpdn) * quarter;
                        }
                    }
                }
                faces += 1;
            }
        }
        if faces == 0 {
            bail!("the surface of the far-field integral selects no fluid");
        }
        Ok(out)
    }

    /// The coupling operator of the fluid-structure interface: the force on
    /// the displacements of the structure per unit pressure is `-R p`, with
    /// `R = int N_u n N_p` over the faces where a fluid element touches the
    /// solid (`n` points from the solid into the fluid). Returns `R` (3 x 1)
    /// and its transpose (1 x 3). A porous absorber whose frame is part of
    /// the structure is fluid and structure at once: it has such a face
    /// where it touches a solid without pores, and none towards the open
    /// fluid, where the pressure is continuous and the frame free.
    pub fn coupling(&self, mech: &Mech) -> (BlockOp<f64>, BlockOp<f64>) {
        let g = &self.model.grid;
        // variant of a fluid element: the set of its faces that touch the solid
        let mask = |e: usize| -> Option<u32> {
            if self.k.eidx[e] == 0 {
                return None;
            }
            let mut m = 0u32;
            for (b, d) in DIRS.iter().enumerate() {
                if neighbour(g, e, *d).is_some_and(|o| mech.k.eidx[o] != 0 && self.k.eidx[o] == 0) {
                    m |= 1 << b;
                }
            }
            if m == 0 { None } else { Some(m) }
        };
        let make = |h: [f64; 3], m: u32| -> Vec<f64> {
            let mut r = vec![0.0; 24 * 8];
            for (b, d) in DIRS.iter().enumerate() {
                if m & (1 << b) == 0 {
                    continue;
                }
                let area = h[(d.axis + 1) % 3] * h[(d.axis + 2) % 3];
                // the solid lies beyond this face: its outward normal points back into the fluid
                let ns = if d.plus { -1.0 } else { 1.0 };
                let nodes = d.local_nodes();
                for &a in &nodes {
                    for &c in &nodes {
                        // consistent face mass: 4, 2, 1 (same node, edge neighbour, diagonal) x A / 36
                        let w = match (a ^ c).count_ones() {
                            0 => 4.0,
                            1 => 2.0,
                            _ => 1.0,
                        };
                        r[(3 * a + d.axis) * 8 + c] += ns * w * area / 36.0;
                    }
                }
            }
            r
        };
        let (eidx, table) = build_table(g, &self.classes, mask, make);
        let mut tt = vec![0.0; table.len()];
        for q in 0..table.len() / 192 {
            for r in 0..24 {
                for c in 0..8 {
                    tt[q * 192 + c * 24 + r] = table[q * 192 + r * 8 + c];
                }
            }
        }
        let nn = g.nn();
        (BlockOp { nn, dr: 3, dc: 1, kron: false, eidx: eidx.clone(), escale: vec![], table }, BlockOp { nn, dr: 1, dc: 3, kron: false, eidx, escale: vec![], table: tt })
    }

    /// Coupled response of the structure and the fluid to the mechanical
    /// load `f` (lattice vector) and the acoustic conditions `bcs` at each
    /// frequency (Hz). `visit` receives the frequency index, the complex
    /// displacements (lattice vector) and the complex pressures (per node).
    pub fn harmonic_coupled(&self, mech: &Mech, f: &[f64], bcs: &[AcousticBc], freqs: &[f64], damping: Damping, visit: &mut dyn FnMut(usize, &[Complex64], &[Complex64])) -> Result<()> {
        self.harmonic_coupled_in(mech, f, bcs, freqs, damping, &Medium::default(), visit)
    }

    /// The same with absorbing layers or a mean flow (`medium`).
    #[allow(clippy::too_many_arguments)]
    pub fn harmonic_coupled_in(&self, mech: &Mech, f: &[f64], bcs: &[AcousticBc], freqs: &[f64], damping: Damping, medium: &Medium, visit: &mut dyn FnMut(usize, &[Complex64], &[Complex64])) -> Result<()> {
        let s = self.setup(bcs)?;
        if s.prescribed.iter().any(|v| *v != 0.0) || mech.prescribed.iter().any(|v| *v != 0.0) {
            bail!("the coupled response supports zero prescribed pressures and displacements only");
        }
        let n = self.active.len();
        let (r, rt) = self.coupling(mech);
        let (nu, np) = (mech.nfree, s.nfree);
        let ks = mech.assemble(&mech.k);
        let ms = mech.assemble(&mech.m);
        let model = mech.model;
        let (_, eta_t) = build_table(&model.grid, &mech.classes, |e| if mech.k.eidx[e] != 0 { Some(model.mat[e] as u32) } else { None }, |h, mi| {
            let mat = &model.materials[mi as usize - 1];
            crate::element::elastic_brick::<f64>(h, mat.stiffness.as_ref().unwrap(), mech.incompatible).iter().map(|v| v * mat.loss_factor).collect()
        });
        let kloss = mech.assemble(&BlockOp { table: eta_t, ..mech.k.clone() });
        let rup = r.assemble(&mech.map, &s.map, nu, np).to_complex();
        let rpu = rt.assemble(&s.map, &mech.map, np, nu).to_complex();
        // Porous absorbers whose frame is part of the structure (Biot's
        // model). The structure holds the frame with its stiffness in vacuum
        // and its own density; the density it has in the fluid and its
        // coupling to the pressure in its pores depend on the frequency:
        // per material, the mass of unit density and the coupling
        // `int N_u . grad N_p`.
        let mut frames: Vec<(usize, f64, Csr<Complex64>, Csr<Complex64>, Csr<Complex64>)> = vec![];
        for (mi, mat) in self.model.materials.iter().enumerate() {
            if mat.frame().is_none() {
                continue;
            }
            let key = |e: usize| if self.model.mat[e] as usize == mi + 1 && self.k.eidx[e] != 0 && mech.k.eidx[e] != 0 { Some(0u32) } else { None };
            let (eidx, mt) = build_table(&model.grid, &mech.classes, key, |h, _| mass_brick::<f64>(h));
            if eidx.iter().all(|i| *i == 0) {
                // (the structure was built without the frames: they stay at rest)
                continue;
            }
            let (_, gt) = build_table(&model.grid, &mech.classes, key, |h, _| gradient_brick::<f64>(h));
            let mut gtt = vec![0.0; gt.len()];
            for q in 0..gt.len() / 192 {
                for r in 0..24 {
                    for c in 0..8 {
                        gtt[q * 192 + c * 24 + r] = gt[q * 192 + r * 8 + c];
                    }
                }
            }
            let nn = model.grid.nn();
            let escale = mech.k.escale.clone();
            let mass = mech.assemble(&BlockOp { nn, dr: 3, dc: 3, kron: true, eidx: eidx.clone(), escale: escale.clone(), table: mt });
            let grad = BlockOp { nn, dr: 3, dc: 1, kron: false, eidx: eidx.clone(), escale: escale.clone(), table: gt }.assemble(&mech.map, &s.map, nu, np);
            let grad_t = BlockOp { nn, dr: 1, dc: 3, kron: false, eidx, escale, table: gtt }.assemble(&s.map, &mech.map, np, nu);
            frames.push((mi, model.materials[mi].density, mass.to_complex(), grad.to_complex(), grad_t.to_complex()));
        }
        let fu: Vec<f64> = (0..f.len()).filter(|d| mech.free[*d]).map(|d| f[d]).collect();
        let qp: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| s.q[i]).collect();
        let one = Complex64::new(1.0, 0.0);
        for (i, fr) in freqs.iter().enumerate() {
            let w = 2.0 * std::f64::consts::PI * fr;
            if w == 0.0 {
                bail!("the coupled response needs a positive frequency");
            }
            let mut a_s = ks.to_complex().scaled(Complex64::new(1.0, w * damping.beta)).add_scaled(one, &kloss.to_complex(), Complex64::new(0.0, 1.0)).add_scaled(one, &ms.to_complex(), Complex64::new(-w * w, w * damping.alpha));
            let (mut rup, mut rpu) = (rup.clone(), rpu.clone());
            for (mi, dry, mass, grad, grad_t) in &frames {
                let (rho, gamma) = self.model.materials[*mi].biot(w).unwrap();
                // the frame weighs `rho` in the fluid where the structure counted its own density
                a_s = a_s.add_scaled(one, mass, (rho - *dry) * (-w * w));
                rup = rup.add_scaled(one, grad, -gamma);
                rpu = rpu.add_scaled(one, grad_t, -gamma);
            }
            // fluid row divided by omega^2: the coupled matrix is symmetric (without a mean flow)
            let mut a_f = self.operators(w, medium)?.assemble(w, &s.map, np).scaled(Complex64::new(1.0 / (w * w), 0.0));
            let adm = self.admittance(&s, w, medium);
            a_f.add_diagonal(&(0..n).filter(|j| s.free[*j]).map(|j| adm[j] * Complex64::new(0.0, 1.0 / w)).collect::<Vec<_>>());
            let a: Csr<Complex64> = bmat(&[vec![Some(&a_s), Some(&rup)], vec![Some(&rpu), Some(&a_f)]], &[nu, np], &[nu, np]);
            let mut rhs: Vec<Complex64> = fu.iter().map(|v| Complex64::new(*v, 0.0)).collect();
            rhs.extend(qp.iter().map(|v| Complex64::new(v / (w * w), 0.0)));
            let x = Direct::lu_scaled(&a)?.solve(&rhs);
            let mut u = vec![Complex64::new(0.0, 0.0); f.len()];
            let mut q = 0;
            for d in 0..f.len() {
                if mech.free[d] {
                    u[d] = x[q];
                    q += 1;
                }
            }
            let mut p = vec![Complex64::new(0.0, 0.0); n];
            for j in 0..n {
                if s.free[j] {
                    p[j] = x[q];
                    q += 1;
                }
            }
            visit(i, &u, &p);
        }
        Ok(())
    }
}

/// Air in front of a layer of foam on a rigid wall, driven by a piston:
/// the plane-wave solution of Biot's equations. The foam carries two
/// compression waves (one mostly in the air of the pores, one mostly in
/// the frame); with the wave and its reflection in the air that is six
/// amplitudes, fixed by the piston, the continuity of the pressure and
/// of the flux at the surface of the foam, the free frame there, and
/// the wall (the frame held, no flux). Returns the pressure at the
/// surface and at the wall and the displacement of the frame at the
/// surface, per unit acceleration of the piston.
pub fn biot_layer(air: &crate::material::Material, foam: &crate::material::Material, la: f64, l: f64, w: f64) -> [Complex64; 3] {
    let i = Complex64::new(0.0, 1.0);
    let frame = foam.frame().unwrap();
    let (rho0, k0) = (air.density, w / air.sound_speed.unwrap());
    let (rho_eq, bulk_eq) = foam.acoustic_constants(w);
    let (rho, gamma) = foam.biot(w).unwrap();
    // the frame in vacuum, held sideways: its plane-wave modulus, with its loss
    let pw = frame.young * (1.0 - frame.poisson) / ((1.0 + frame.poisson) * (1.0 - 2.0 * frame.poisson)) * Complex64::new(1.0, frame.loss_factor);
    // P u'' + w^2 rho u + gamma p' = 0,  a p'' + b p - gamma u' = 0
    let (a, b) = (1.0 / (rho_eq * (w * w)), 1.0 / bulk_eq);
    // waves exp(-i k x): P a s^2 - (P b + w^2 rho a + gamma^2) s + w^2 rho b = 0 for s = k^2
    let (qa, qb, qc) = (pw * a, -(pw * b + rho * a * (w * w) + gamma * gamma), rho * b * (w * w));
    let disc = (qb * qb - 4.0 * qa * qc).sqrt();
    let k: Vec<Complex64> = [(-qb + disc) / (2.0 * qa), (-qb - disc) / (2.0 * qa)].iter().map(|s| s.sqrt()).collect();
    // pressure per displacement of a wave exp(-i k x)
    let r: Vec<Complex64> = k.iter().map(|k| (rho * (w * w) - pw * k * k) / (i * k * gamma)).collect();
    let e = |z: Complex64| z.exp();
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let mut m = vec![[zero; 6]; 6];
    let mut rhs = vec![zero; 6];
    // the piston: p' = -rho0 (acceleration 1) at x = -la
    m[0][0] = -i * k0 * e(i * k0 * la);
    m[0][1] = i * k0 * e(-i * k0 * la);
    rhs[0] = Complex64::new(-rho0, 0.0);
    // pressure continuous at x = 0
    (m[1][0], m[1][1]) = (one, one);
    for j in 0..2 {
        m[1][2 + 2 * j] = -r[j];
        m[1][3 + 2 * j] = r[j];
    }
    // displacement of the air = that of the foam as a whole, a p' - gamma u
    m[2][0] = -i * k0 / (rho0 * w * w);
    m[2][1] = i * k0 / (rho0 * w * w);
    for j in 0..2 {
        let c = i * a * r[j] * k[j] + gamma;
        (m[2][2 + 2 * j], m[2][3 + 2 * j]) = (c, c);
    }
    // the frame is free at the surface: u' = 0
    for j in 0..2 {
        (m[3][2 + 2 * j], m[3][3 + 2 * j]) = (-i * k[j], i * k[j]);
    }
    // at the wall the frame is held and nothing flows: u = 0, p' = 0
    for j in 0..2 {
        (m[4][2 + 2 * j], m[4][3 + 2 * j]) = (e(-i * k[j] * l), e(i * k[j] * l));
        (m[5][2 + 2 * j], m[5][3 + 2 * j]) = (-i * k[j] * r[j] * e(-i * k[j] * l), -i * k[j] * r[j] * e(i * k[j] * l));
    }
    let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
    for (p, row) in m.iter().enumerate() {
        for (q, v) in row.iter().enumerate() {
            rows.push(p);
            cols.push(q);
            vals.push(*v);
        }
    }
    let x = Direct::lu_scaled(&Csr::from_triplets(6, 6, &rows, &cols, &vals)).unwrap().solve(&rhs);
    let wall = (0..2).map(|j| r[j] * (x[2 + 2 * j] * e(-i * k[j] * l) - x[3 + 2 * j] * e(i * k[j] * l))).sum();
    [x[0] + x[1], wall, x[2] + x[3] + x[4] + x[5]]
}

/// Sound pressure level (dB re 20 uPa) of a pressure amplitude (Pa, peak).
pub fn spl(p: Complex64) -> f64 {
    20.0 * (p.norm() / 2f64.sqrt() / 20e-6).max(1e-300).log10()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::material::Material;
    use crate::mech::{Fixed, Load};
    use crate::model::{Body, CellSize, GridSpec, ModelSpec};
    use std::collections::BTreeMap;

    const W: f64 = 2e-6;

    fn tube(l: f64, n: usize) -> Model {
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [W, W, l], cell: CellSize::PerAxis([W, W, l / n as f64]), snap: true }, materials: BTreeMap::new(), bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [W, W, l] }, material: "air".into() }], min_fill: 1e-3, temperature: None }).unwrap()
    }

    fn plane(z: f64) -> Region {
        Region::boxed([-1.0, -1.0, z], [1.0, 1.0, z])
    }

    #[test]
    fn closed_tube_resonances() {
        let l = 1e-3;
        let model = tube(l, 80);
        let ac = Acoustic::new(&model).unwrap();
        let (f, _) = ac.modal(4, &[]).unwrap();
        assert!(f[0] < 1.0);
        for n in 1..4 {
            let exact = n as f64 * 343.2 / (2.0 * l);
            assert!((f[n] - exact).abs() < 2e-3 * exact, "{} vs {exact}", f[n]);
        }
        // open at one end: quarter-wave resonances
        let (f, _) = ac.modal(2, &[AcousticBc::Pressure { region: plane(l), value: 0.0 }]).unwrap();
        assert!((f[0] - 343.2 / (4.0 * l)).abs() < 2e-3 * f[0]);
    }

    #[test]
    fn piston_into_a_matched_tube() {
        // a wall with velocity v radiates a plane wave of pressure rho c v
        let l = 1e-3;
        let model = tube(l, 100);
        let ac = Acoustic::new(&model).unwrap();
        let fr = 100e3;
        let w = 2.0 * std::f64::consts::PI * fr;
        let v = 1e-3;
        let bcs = [AcousticBc::Acceleration { region: plane(0.0), face: "z-".into(), accel: w * v }, AcousticBc::Radiation { region: plane(l), face: "z+".into() }];
        let g = &model.grid;
        let mut amps = vec![];
        ac.harmonic(&bcs, &[fr], &mut |_, p| amps = (0..g.nn()[2]).map(|k| p[g.node(0, 0, k)].norm()).collect()).unwrap();
        let exact = 1.204 * 343.2 * v;
        for a in &amps {
            assert!((a - exact).abs() < 5e-3 * exact, "{a} vs {exact}");
        }
        assert!((spl(Complex64::new(exact, 0.0)) - 20.0 * (exact / 2f64.sqrt() / 20e-6).log10()).abs() < 1e-12);
    }

    #[test]
    fn an_absorbing_layer_ends_a_tube_without_reflection() {
        // the piston of the matched tube, with a layer instead of the radiation condition: the same travelling wave
        let l = 1e-3;
        let fr = 1e6;
        let lambda = 343.2 / fr;
        let model = tube(l, 250);
        let ac = Acoustic::new(&model).unwrap();
        let w = 2.0 * std::f64::consts::PI * fr;
        let v = 1e-3;
        let bcs = [AcousticBc::Acceleration { region: plane(0.0), face: "z-".into(), accel: w * v }];
        let medium = Medium { pml: Some(Pml { thickness: [[0.0, 0.0], [0.0, 0.0], [0.0, lambda]], strength: 6.0 }), flow: None };
        let g = &model.grid;
        let mut field = vec![];
        ac.harmonic_in(&bcs, &[fr], &medium, &mut |_, p| field = (0..g.nn()[2]).map(|k| (g.node_pos(g.node(0, 0, k))[2], p[g.node(0, 0, k)])).collect()).unwrap();
        let exact = 1.204 * 343.2 * v;
        for (z, p) in &field {
            if *z < l - lambda {
                // a wave travelling up the tube: rho c v exp(-i k z), the velocity being the acceleration over i w
                let want = Complex64::new(0.0, -w / 343.2 * z).exp() * exact * Complex64::new(0.0, -1.0);
                assert!((p - want).norm() < 1e-2 * exact, "{p} vs {want} at {z}");
            }
        }
        // and nothing is left at the far wall
        assert!(field.last().unwrap().1.norm() < 1e-3 * exact);
    }

    #[test]
    fn sound_carried_by_a_flow() {
        // a tone held at one end of a tube with a flow along it: the wave has the wavenumber k / (1 + M), downstream and up
        let l = 1e-3;
        let model = tube(l, 200);
        let ac = Acoustic::new(&model).unwrap();
        let fr = 400e3;
        let k = 2.0 * std::f64::consts::PI * fr / 343.2;
        let g = &model.grid;
        for mach in [0.3, -0.3] {
            let bcs = [AcousticBc::Pressure { region: plane(0.0), value: 1.0 }, AcousticBc::Radiation { region: plane(l), face: "z+".into() }];
            let medium = Medium { pml: None, flow: Some([0.0, 0.0, mach * 343.2]) };
            let mut end = Complex64::new(0.0, 0.0);
            ac.harmonic_in(&bcs, &[fr], &medium, &mut |_, p| end = p[g.node(0, 0, g.nn()[2] - 1)]).unwrap();
            let want = Complex64::new(0.0, -k * l / (1.0 + mach)).exp();
            assert!((end - want).norm() < 1e-2, "{end} vs {want} at Mach {mach}");
        }
        assert!(ac.harmonic_in(&[], &[fr], &Medium { pml: None, flow: Some([0.0, 0.0, 400.0]) }, &mut |_, _| {}).is_err());
    }

    fn column(parts: &[(&str, Material, f64)], cells: f64) -> Model {
        let mut materials = BTreeMap::new();
        let mut bodies = vec![];
        let mut z = 0.0;
        for (name, m, len) in parts {
            materials.insert(name.to_string(), m.clone());
            bodies.push(Body { shape: Shape::Box { min: [0.0, 0.0, z], max: [W, W, z + len] }, material: name.to_string() });
            z += len;
        }
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [W, W, z], cell: CellSize::PerAxis([W, W, cells]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap()
    }

    #[test]
    fn a_narrow_slit_with_its_boundary_layers() {
        // a slit one micrometre high, closed at the far end, driven by a piston: p / v = -i Zc cot(kc L)
        // with the complex density and compressibility of the slit
        use crate::material::{Narrow, library};
        let l = 200e-6;
        let slit = Material { narrow: Some(Narrow::Slit { height: 1e-6 }), ..library("air").unwrap() };
        let model = column(&[("slit", slit.clone(), l)], l / 200.0);
        let ac = Acoustic::new(&model).unwrap();
        assert!(ac.modal(2, &[]).is_err());
        for fr in [1e3, 1e5] {
            let w = 2.0 * std::f64::consts::PI * fr;
            let v = 1e-3;
            let mut got = Complex64::new(0.0, 0.0);
            ac.harmonic(&[AcousticBc::Acceleration { region: plane(0.0), face: "z-".into(), accel: w * v }], &[fr], &mut |_, p| got = p[0]).unwrap();
            // (the acceleration is the amplitude of i w v: the pressure in phase with the velocity is -i times this one)
            let (rho, bulk) = slit.acoustic_constants(w);
            let (zc, kc) = ((rho * bulk).sqrt(), w * (rho / bulk).sqrt());
            let want = Complex64::new(0.0, -1.0) * zc / (kc * l).tan() * v * Complex64::new(0.0, -1.0);
            assert!((got - want).norm() < 2e-3 * want.norm(), "{got} vs {want} at {fr}");
            // at 1 kHz the gap is all boundary layer: the air in it is compressed at constant temperature,
            // 1.4 times softer than free air
            let free = 1.204 * 343.2 / (w / 343.2 * l).tan() * v;
            assert!(fr > 1e4 || (got.re.abs() - free / 1.4).abs() < 0.02 * free, "{got} vs free {free}");
        }
    }

    /// The foam of the poroelastic tests: a soft polyurethane foam as in the
    /// textbooks on porous absorbers, with its frame.
    pub(crate) fn elastic_foam() -> Material {
        use crate::material::{Frame, Porous, library};
        let frame = Frame { young: 143e3, poisson: 0.3, density: 31.0, loss_factor: 0.055 };
        Material { name: "foam".into(), porous: Some(Porous { porosity: 0.97, resistivity: 87e3, tortuosity: 2.52, viscous_length: Some(37e-6), thermal_length: Some(119e-6), frame: Some(frame) }), ..library("air").unwrap() }
    }

    #[test]
    fn a_foam_whose_frame_moves() {
        use crate::material::library;
        let (la, l, h) = (0.05, 0.05, 0.5e-3);
        let (air, foam) = (library("air").unwrap(), elastic_foam());
        let mut materials = BTreeMap::new();
        materials.insert("foam".to_string(), foam.clone());
        let bodies = vec![Body { shape: Shape::Box { min: [0.0, 0.0, -la], max: [h, h, 0.0] }, material: "air".into() }, Body { shape: Shape::Box { min: [0.0; 3], max: [h, h, l] }, material: "foam".into() }];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0, 0.0, -la], max: [h, h, l], cell: CellSize::PerAxis([h, h, h]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let ac = Acoustic::new(&model).unwrap();
        let framed = model.framed().unwrap();
        // the frame is held at the wall and moves along the tube only
        let fixed = [Fixed::clamp(plane(l)), Fixed { region: Region::all(), dofs: "xy".into(), value: [0.0; 3] }];
        let mech = Mech::new(&framed, &fixed, true).unwrap();
        let g = &model.grid;
        let (surface, wall) = (g.node(0, 0, (la / h).round() as usize), g.node(0, 0, g.nn()[2] - 1));
        let piston = [AcousticBc::Acceleration { region: plane(-la), face: "z-".into(), accel: 1.0 }];
        let freqs = [200.0, 400.0, 800.0, 1600.0];
        let mut got = vec![];
        ac.harmonic_coupled(&mech, &vec![0.0; mech.n_lattice()], &piston, &freqs, Damping::default(), &mut |_, u, p| got.push([p[surface], p[wall], u[3 * surface + 2]])).unwrap();
        for (fr, fe) in freqs.iter().zip(&got) {
            let exact = biot_layer(&air, &foam, la, l, 2.0 * std::f64::consts::PI * fr);
            for (q, name) in ["pressure at the surface", "pressure at the wall", "displacement of the frame"].iter().enumerate() {
                assert!((fe[q] - exact[q]).norm() < 5e-3 * exact[q].norm(), "{name} at {fr} Hz: {} against {}", fe[q], exact[q]);
            }
        }
        // the frame matters: around its quarter-wave resonance (near 400 Hz for this layer) the pressure at
        // the wall differs from that behind a frame at rest
        let rigid = Material { porous: foam.porous.clone().map(|mut p| { p.frame = None; p }), ..foam.clone() };
        let mut materials = BTreeMap::new();
        materials.insert("foam".to_string(), rigid);
        let bodies = vec![Body { shape: Shape::Box { min: [0.0, 0.0, -la], max: [h, h, 0.0] }, material: "air".into() }, Body { shape: Shape::Box { min: [0.0; 3], max: [h, h, l] }, material: "foam".into() }];
        let at_rest = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0, 0.0, -la], max: [h, h, l], cell: CellSize::PerAxis([h, h, h]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        assert!(at_rest.framed().is_none());
        let mut still = vec![];
        Acoustic::new(&at_rest).unwrap().harmonic(&piston, &freqs, &mut |_, p| still.push(p[wall])).unwrap();
        let change = (got[1][1] - still[1]).norm() / still[1].norm();
        assert!(change > 0.05, "the frame changes the pressure at the wall by {change:.3} at 400 Hz");
    }

    #[test]
    fn a_porous_layer_on_a_wall() {
        // air, then a layer of absorber on the rigid end of a tube: the impedance seen by the piston
        use crate::material::{Porous, library};
        let (la, d) = (300e-6, 200e-6);
        let air = library("air").unwrap();
        let foam = Material { name: "foam".into(), porous: Some(Porous { porosity: 0.95, resistivity: 5e4, tortuosity: 1.2, viscous_length: Some(20e-6), thermal_length: Some(40e-6), frame: None }), ..air.clone() };
        let model = column(&[("air", air, la), ("foam", foam.clone(), d)], 2.5e-6);
        let ac = Acoustic::new(&model).unwrap();
        let fr = 200e3;
        let w = 2.0 * std::f64::consts::PI * fr;
        let v = 1e-3;
        let mut got = Complex64::new(0.0, 0.0);
        ac.harmonic(&[AcousticBc::Acceleration { region: plane(0.0), face: "z-".into(), accel: w * v }], &[fr], &mut |_, p| got = p[0]).unwrap();
        let i = Complex64::new(0.0, 1.0);
        let (rho, bulk) = foam.acoustic_constants(w);
        let (zc, kc) = ((rho * bulk).sqrt(), w * (rho / bulk).sqrt());
        let zs = -i * zc / (kc * d).tan();
        let (z0, k0) = (1.204 * 343.2, w / 343.2);
        let t = (k0 * la).tan();
        let zin = z0 * (zs + i * z0 * t) / (z0 + i * zs * t);
        let want = zin * v * (-i);
        assert!((got - want).norm() < 5e-3 * want.norm(), "{got} vs {want}");
        // the absorber takes power: the pressure has a part in phase with the velocity
        assert!((got * i).re > 0.05 * got.norm());
    }

    #[test]
    fn pressure_in_time() {
        // a closed tube started in its first mode swings with the period 2 L / c
        let l = 1e-3;
        let model = tube(l, 80);
        let ac = Acoustic::new(&model).unwrap();
        let g = &model.grid;
        let start: Vec<f64> = (0..g.n_nodes()).map(|n| (std::f64::consts::PI * g.node_pos(n)[2] / l).cos()).collect();
        let period = 2.0 * l / 343.2;
        let per = 400;
        let mut at = vec![];
        ac.transient(&[], &vec![0.0; per], period / per as f64, Some(&start), &mut |_, p| at.push(p[0])).unwrap();
        assert!((at[per / 2 - 1] + 1.0).abs() < 2e-3 && (at[per - 1] - 1.0).abs() < 2e-3, "{} {}", at[per / 2 - 1], at[per - 1]);
        // a piston that starts a tone into a tube with a radiating end: the travelling wave of the frequency response
        let fr = 500e3;
        let w = 2.0 * std::f64::consts::PI * fr;
        let v = 1e-3;
        let bcs = [AcousticBc::Acceleration { region: plane(0.0), face: "z-".into(), accel: w * v }, AcousticBc::Radiation { region: plane(l), face: "z+".into() }];
        let dt = 1.0 / (fr * 100.0);
        let steps = 1200;
        // the acceleration of a velocity v sin(w t), brought in over two periods: an abrupt start would leave the
        // shortest waves of the grid ringing (the rule does not damp them, and the end absorbs them poorly)
        let signal: Vec<f64> = (1..=steps).map(|n| {
            let t = n as f64 * dt;
            (w * t).cos() * if t * fr < 2.0 { (0.25 * std::f64::consts::PI * t * fr).sin().powi(2) } else { 1.0 }
        }).collect();
        let mid = g.node(0, 0, g.nn()[2] / 2);
        let (mut top, mut bottom) = (f64::NEG_INFINITY, f64::INFINITY);
        ac.transient(&bcs, &signal, dt, None, &mut |s, p| if s >= steps - 100 { (top, bottom) = (top.max(p[mid]), bottom.min(p[mid])) }).unwrap();
        // (the swing: a steady drift left by the start of the piston would show as a steady pressure)
        let exact = 1.204 * 343.2 * v;
        assert!((0.5 * (top - bottom) - exact).abs() < 5e-3 * exact, "{} vs {exact}", 0.5 * (top - bottom));
    }

    #[test]
    fn far_field_of_a_small_source() {
        // a cell that breathes in the middle of a box of air closed by absorbing layers. Outside the box the
        // pressure is that of a small pulsating sphere of the same volume and volume acceleration Q:
        // rho Q exp(-i k (r - a)) / (4 pi r (1 + i k a)), a point source but for 3 % at this size
        let h = 20e-6;
        let n = 21;
        let side = n as f64 * h;
        let mut materials = BTreeMap::new();
        materials.insert("air".to_string(), crate::material::library("air").unwrap());
        let c = 0.5 * side;
        let bodies = vec![Body { shape: Shape::Box { min: [0.0; 3], max: [side; 3] }, material: "air".into() }, Body { shape: Shape::Box { min: [c - 0.5 * h; 3], max: [c + 0.5 * h; 3] }, material: "void".into() }];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [side; 3], cell: CellSize::Uniform(h), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let ac = Acoustic::new(&model).unwrap();
        let fr = 343.2 / (16.0 * h);
        let w = 2.0 * std::f64::consts::PI * fr;
        let accel = 1.0;
        let hole = Region::boxed([c - h; 3], [c + h; 3]);
        let bcs: Vec<AcousticBc> = ["x-", "x+", "y-", "y+", "z-", "z+"].iter().map(|f| AcousticBc::Acceleration { region: hole.clone(), face: f.to_string(), accel }).collect();
        let t = 5.0 * h;
        let medium = Medium { pml: Some(Pml { thickness: [[t, t]; 3], strength: 6.0 }), flow: None };
        let mut p = vec![];
        ac.harmonic_in(&bcs, &[fr], &medium, &mut |_, f| p = f.to_vec()).unwrap();
        let surface = Region::boxed([c - 2.6 * h; 3], [c + 2.6 * h; 3]);
        let points = [[c + 40.0 * h, c, c], [c, c - 25.0 * h, c + 30.0 * h], [c - 300.0 * h, c + 100.0 * h, c]];
        let far = ac.far_field(&p, w, &surface, None, &points).unwrap();
        let strength = accel * 6.0 * h * h;
        let k = w / 343.2;
        let a = h * (3.0 / (4.0 * std::f64::consts::PI)).powf(1.0 / 3.0);
        let sphere = |r: f64| 1.204 * strength * Complex64::new(0.0, -k * (r - a)).exp() / (4.0 * std::f64::consts::PI * r * Complex64::new(1.0, k * a));
        for (x, got) in points.iter().zip(&far) {
            let r = ((x[0] - c).powi(2) + (x[1] - c).powi(2) + (x[2] - c).powi(2)).sqrt();
            assert!((got - sphere(r)).norm() < 0.03 * sphere(r).norm(), "{got} vs {} at {r}", sphere(r));
        }
        // inside the grid the integral gives back the solution there
        let g = &model.grid;
        let node = g.node(n / 2 + 5, n / 2, n / 2 + 1);
        let inside = ac.far_field(&p, w, &surface, None, &[g.node_pos(node)]).unwrap()[0];
        assert!((inside - p[node]).norm() < 0.02 * p[node].norm(), "{inside} vs {}", p[node]);
        // the same source on a rigid wall, an infinite baffle: its image doubles the pressure in front of it
        let bodies = vec![Body { shape: Shape::Box { min: [0.0; 3], max: [side; 3] }, material: "air".into() }, Body { shape: Shape::Box { min: [c - 0.5 * h, c - 0.5 * h, 0.0], max: [c + 0.5 * h, c + 0.5 * h, 0.5 * h] }, material: "void".into() }];
        let mut materials = BTreeMap::new();
        materials.insert("air".to_string(), crate::material::library("air").unwrap());
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [side; 3], cell: CellSize::PerAxis([h, h, 0.5 * h]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let ac = Acoustic::new(&model).unwrap();
        // (the faces of the hole only: the wall beside it stays still)
        let hole = Region::boxed([c - 0.6 * h, c - 0.6 * h, 0.1 * h], [c + 0.6 * h, c + 0.6 * h, 0.9 * h]);
        let bcs: Vec<AcousticBc> = ["x-", "x+", "y-", "y+", "z-"].iter().map(|f| AcousticBc::Acceleration { region: hole.clone(), face: f.to_string(), accel }).collect();
        let medium = Medium { pml: Some(Pml { thickness: [[t, t], [t, t], [0.0, t]], strength: 6.0 }), flow: None };
        ac.harmonic_in(&bcs, &[fr], &medium, &mut |_, f| p = f.to_vec()).unwrap();
        let surface = Region::boxed([c - 2.6 * h, c - 2.6 * h, -h], [c + 2.6 * h, c + 2.6 * h, 2.6 * h]);
        let x = [c + 60.0 * h, c - 20.0 * h, 80.0 * h];
        let got = ac.far_field(&p, w, &surface, Some((2, 0.0)), &[x]).unwrap()[0];
        // half the cell breathes into the half space: with its image, the whole cell in open space
        let r = ((x[0] - c).powi(2) + (x[1] - c).powi(2) + x[2].powi(2)).sqrt();
        assert!((got - sphere(r)).norm() < 0.04 * sphere(r).norm(), "{got} vs {} on a baffle", sphere(r));
        assert!(ac.far_field(&p, w, &surface, None, &[x]).is_err());
    }

    #[test]
    fn plate_on_a_spring_loaded_by_a_fluid_column() {
        // rod (fixed at z = 0) - rigid plate - closed fluid column, driven on
        // the plate: u = F / (k_rod - w^2 m + k_fluid)
        let (ls, tp, lf) = (20e-6, 2e-6, 10e-6);
        let (es, rs, rp) = (1e6, 1000.0, 2000.0);
        let mut materials = BTreeMap::new();
        materials.insert("soft".to_string(), Material::isotropic("soft", es, 0.0, rs));
        materials.insert("plate".to_string(), Material::isotropic("plate", 1e12, 0.0, rp));
        let bodies = vec![
            Body { shape: Shape::Box { min: [0.0; 3], max: [W, W, ls] }, material: "soft".into() },
            Body { shape: Shape::Box { min: [0.0, 0.0, ls], max: [W, W, ls + tp] }, material: "plate".into() },
            Body { shape: Shape::Box { min: [0.0, 0.0, ls + tp], max: [W, W, ls + tp + lf] }, material: "air".into() },
        ];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [W, W, ls + tp + lf], cell: CellSize::PerAxis([W, W, 0.5e-6]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let mech = Mech::new(&model, &[Fixed::clamp(plane(0.0)), Fixed::along(Region::all(), "xy")], true).unwrap();
        let ac = Acoustic::new(&model).unwrap();
        let force = 1e-9;
        let f = mech.load_vector(&[Load::Force { region: plane(ls + tp), force: [0.0, 0.0, force] }], None).unwrap();
        let fr = 126e3;
        let w = 2.0 * std::f64::consts::PI * fr;
        let area = W * W;
        let ks = w * (rs / es).sqrt();
        let k_rod = es * area * ks / (ks * ls).tan();
        let (rho, c) = (1.204, 343.2);
        let k_fluid = rho * w * c * area / (w * lf / c).tan();
        let u_exact = force / (k_rod - w * w * rp * area * tp + k_fluid);
        let p_exact = k_fluid / area * u_exact;
        let g = &model.grid;
        let kz = g.z.iter().position(|z| (z - (ls + tp)).abs() < 1e-12).unwrap();
        let node = g.node(0, 0, kz);
        let mut got = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
        ac.harmonic_coupled(&mech, &f, &[], &[fr], Damping::default(), &mut |_, u, p| got = (u[3 * node + 2], p[node])).unwrap();
        assert!((got.0.re - u_exact).abs() < 2e-3 * u_exact.abs(), "u {} vs {u_exact}", got.0.re);
        assert!((got.1.re - p_exact).abs() < 2e-3 * p_exact.abs(), "p {} vs {p_exact}", got.1.re);
        // without the fluid the plate moves more
        assert!((force / (k_rod - w * w * rp * area * tp)).abs() > u_exact.abs());
    }
}
