//! Pressure acoustics in the fluids of the model, and their coupling to the
//! structure. Cavity eigenmodes, frequency-domain response with radiating,
//! impedance and vibrating walls, and the coupled structure-fluid response
//! (the structure loads the fluid with its acceleration, the fluid loads the
//! structure with its pressure).

use crate::blockop::{BlockOp, SizeClasses, active_nodes, build_table, number_free, real_sizes};
use crate::eigen::{EigOptions, lanczos};
use crate::element::{mass_brick, scalar_brick};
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

pub struct Acoustic<'m> {
    pub model: &'m Model,
    /// `int grad N . grad N / rho`
    pub k: BlockOp<f64>,
    /// `int N N / (rho c^2)`
    pub m: BlockOp<f64>,
    pub active: Vec<bool>,
    classes: SizeClasses<f64>,
}

struct Setup {
    free: Vec<bool>,
    map: Vec<i32>,
    nfree: usize,
    prescribed: Vec<f64>,
    /// source vector (lattice): accelerating walls
    q: Vec<f64>,
    /// boundary admittance `A / z` lumped on the nodes (lattice)
    cdiag: Vec<f64>,
}

const DIRS: [FaceDir; 6] = [FaceDir { axis: 0, plus: false }, FaceDir { axis: 0, plus: true }, FaceDir { axis: 1, plus: false }, FaceDir { axis: 1, plus: true }, FaceDir { axis: 2, plus: false }, FaceDir { axis: 2, plus: true }];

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
        let mut cdiag = vec![0.0; n];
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
                        let mat = model.material(e).unwrap();
                        let z = match bc {
                            AcousticBc::Impedance { z, .. } => *z,
                            _ => mat.density * mat.sound_speed.unwrap(),
                        };
                        let nodes = g.elem_nodes(e);
                        for a in dir.local_nodes() {
                            cdiag[nodes[a]] += face_area(g, e, dir) * 0.25 / z;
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
        Ok(Setup { free, map, nfree, prescribed, q, cdiag })
    }

    /// Eigenfrequencies (Hz) and pressure shapes of the fluid with rigid
    /// walls, apart from the pressure-release conditions in `bcs`. The
    /// uniform pressure of a closed cavity (0 Hz) is included.
    pub fn modal(&self, nev: usize, bcs: &[AcousticBc]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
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
        let s = self.setup(bcs)?;
        let n = self.active.len();
        let k = self.k.assemble(&s.map, &s.map, s.nfree, s.nfree);
        let m = self.m.assemble(&s.map, &s.map, s.nfree, s.nfree);
        let cd: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| s.cdiag[i]).collect();
        let kp = self.k.apply_vec(&s.prescribed);
        let mp = self.m.apply_vec(&s.prescribed);
        for (i, fr) in freqs.iter().enumerate() {
            let w = 2.0 * std::f64::consts::PI * fr;
            let mut a = k.to_complex().add_scaled(Complex64::new(1.0, 0.0), &m.to_complex(), Complex64::new(-w * w, 0.0));
            a.add_diagonal(&cd.iter().map(|c| Complex64::new(0.0, w * c)).collect::<Vec<_>>());
            let rhs: Vec<Complex64> = (0..n).filter(|j| s.free[*j]).map(|j| Complex64::new(s.q[j] - kp[j] + w * w * mp[j], 0.0)).collect();
            let x = Direct::lu(&a)?.solve(&rhs);
            let mut p: Vec<Complex64> = s.prescribed.iter().map(|v| Complex64::new(*v, 0.0)).collect();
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

    /// The coupling operator of the fluid-structure interface: the force on
    /// the displacements of the structure per unit pressure is `-R p`, with
    /// `R = int N_u n N_p` over the faces where a fluid element touches the
    /// solid (`n` points from the solid into the fluid). Returns `R` (3 x 1)
    /// and its transpose (1 x 3).
    pub fn coupling(&self, mech: &Mech) -> (BlockOp<f64>, BlockOp<f64>) {
        let g = &self.model.grid;
        // variant of a fluid element: the set of its faces that touch the solid
        let mask = |e: usize| -> Option<u32> {
            if self.k.eidx[e] == 0 {
                return None;
            }
            let mut m = 0u32;
            for (b, d) in DIRS.iter().enumerate() {
                if neighbour(g, e, *d).is_some_and(|o| mech.k.eidx[o] != 0) {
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
        let kf = self.k.assemble(&s.map, &s.map, np, np);
        let mf = self.m.assemble(&s.map, &s.map, np, np);
        let rup = r.assemble(&mech.map, &s.map, nu, np).to_complex();
        let rpu = rt.assemble(&s.map, &mech.map, np, nu).to_complex();
        let cd: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| s.cdiag[i]).collect();
        let fu: Vec<f64> = (0..f.len()).filter(|d| mech.free[*d]).map(|d| f[d]).collect();
        let qp: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| s.q[i]).collect();
        let one = Complex64::new(1.0, 0.0);
        for (i, fr) in freqs.iter().enumerate() {
            let w = 2.0 * std::f64::consts::PI * fr;
            if w == 0.0 {
                bail!("the coupled response needs a positive frequency");
            }
            let a_s = ks.to_complex().scaled(Complex64::new(1.0, w * damping.beta)).add_scaled(one, &kloss.to_complex(), Complex64::new(0.0, 1.0)).add_scaled(one, &ms.to_complex(), Complex64::new(-w * w, w * damping.alpha));
            // fluid row divided by omega^2: the coupled matrix is symmetric
            let mut a_f = kf.to_complex().scaled(Complex64::new(1.0 / (w * w), 0.0)).add_scaled(one, &mf.to_complex(), Complex64::new(-1.0, 0.0));
            a_f.add_diagonal(&cd.iter().map(|c| Complex64::new(0.0, c / w)).collect::<Vec<_>>());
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
