//! Solid mechanics: linear elasticity of anisotropic solids on the voxel
//! model. Static, eigenfrequency (with prestress) and frequency-domain
//! analyses; loads, constraints, stresses and reactions.

use crate::blockop::{BlockOp, SizeClasses, active_nodes, build_table, number_free, real_sizes};
use crate::device::Device;
use crate::eigen::{EigOptions, lanczos};
use crate::element::{area_vector, center_strain, elastic_brick, mass_brick, scalar_brick, voigt_to_tensor};
use crate::linsolve::{Direct, IterInfo, pcg};
use crate::model::{FaceDir, Model, Region, face_area, face_center, neighbour};
use crate::sparse::Csr;
use anyhow::{Result, anyhow, bail};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

fn xyz() -> String {
    "xyz".into()
}

/// A displacement constraint on the nodes of a region.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fixed {
    #[serde(default)]
    pub region: Region,
    /// The constrained components: any of `x`, `y`, `z`.
    #[serde(default = "xyz")]
    pub dofs: String,
    /// Prescribed displacement (m) of those components.
    #[serde(default)]
    pub value: [f64; 3],
}

impl Fixed {
    pub fn clamp(region: Region) -> Fixed {
        Fixed { region, dofs: "xyz".into(), value: [0.0; 3] }
    }
    pub fn along(region: Region, dofs: &str) -> Fixed {
        Fixed { region, dofs: dofs.into(), value: [0.0; 3] }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Load {
    /// A total force (N) spread evenly over the nodes of a region.
    Force { region: Region, force: [f64; 3] },
    /// A pressure (Pa) on the free faces of the solid that face `face`
    /// (`x+`, `z-`, ...) and whose centres lie in the region. Positive
    /// pressure pushes into the solid.
    Pressure { region: Region, face: String, pressure: f64 },
    /// A uniform acceleration field (m/s^2): the body force `-rho a` of a
    /// frame accelerating with `a` is `Acceleration { accel: -a }`; gravity
    /// is `accel = g`.
    Acceleration { accel: [f64; 3] },
    /// A uniform temperature change (K) from the stress-free state.
    Thermal { delta_t: f64 },
    /// The residual stresses of the materials.
    ResidualStress,
}

/// How a linear system is solved.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Solver {
    /// Sparse direct factorisation: robust for thin, stiff structures.
    Direct,
    /// Matrix-free conjugate gradients with a Jacobi preconditioner.
    Cg { tol: f64, max_iter: usize },
}

impl Default for Solver {
    fn default() -> Self {
        Solver::Direct
    }
}

/// Rayleigh damping `C = alpha M + beta K`; the loss factors of the
/// materials are always applied in frequency-domain analyses.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Damping {
    #[serde(default)]
    pub alpha: f64,
    #[serde(default)]
    pub beta: f64,
}

/// The mechanical problem of a model: operators, unknowns and constraints.
pub struct Mech<'m> {
    pub model: &'m Model,
    /// Stiffness (3 x 3 blocks).
    pub k: BlockOp<f64>,
    /// Consistent mass.
    pub m: BlockOp<f64>,
    /// Nodes of the solid.
    pub active: Vec<bool>,
    /// Unknown entries of the lattice displacement vector.
    pub free: Vec<bool>,
    pub map: Vec<i32>,
    pub nfree: usize,
    /// Prescribed displacements (lattice vector; zero elsewhere).
    pub prescribed: Vec<f64>,
    pub incompatible: bool,
    pub(crate) classes: SizeClasses<f64>,
}

/// The factorised stiffness of a structure ([`Mech::factorised`]).
pub struct Factorised<'a, 'm> {
    mech: &'a Mech<'m>,
    fact: Direct<f64>,
}

impl Factorised<'_, '_> {
    /// Displacements (lattice vector) under the load `f` (lattice vector),
    /// with the prescribed displacements of the constraints.
    pub fn solve(&self, f: &[f64]) -> Vec<f64> {
        let m = self.mech;
        let kp = m.k.apply_vec(&m.prescribed);
        let rhs: Vec<f64> = (0..f.len()).map(|d| f[d] - kp[d]).collect();
        let x = self.fact.solve(&m.gather(&rhs));
        let mut u = m.prescribed.clone();
        m.scatter(&x, &mut u);
        u
    }
}

/// The preconditioner of the matrix-free solvers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preconditioner {
    /// The multigrid cycle of [`crate::multigrid`]: a coarse model of the
    /// structure takes the smooth part of the error.
    #[default]
    Multigrid,
    /// The diagonal of the stiffness.
    Jacobi,
}

#[derive(Clone, Debug)]
pub struct StaticResult {
    /// Displacements (lattice vector, 3 per node).
    pub u: Vec<f64>,
    /// Reaction forces at the constrained entries (lattice vector).
    pub reactions: Vec<f64>,
    /// `u^T K u / 2`
    pub strain_energy: f64,
    pub info: Option<IterInfo>,
}

#[derive(Clone, Debug)]
pub struct ModalResult {
    /// Eigenfrequencies (Hz), ascending.
    pub freqs: Vec<f64>,
    /// `omega^2` of each mode (negative values mark instability, as in buckling).
    pub lambda: Vec<f64>,
    /// Mode shapes (lattice vectors), normalised to unit modal mass.
    pub shapes: Vec<Vec<f64>>,
    /// Effective modal mass along x, y, z per mode (kg).
    pub effective_mass: Vec<[f64; 3]>,
    /// Iterations, residual and convergence of the block eigen-solver
    /// (none for the direct method).
    pub info: Option<crate::linsolve::IterInfo>,
}

impl<'m> Mech<'m> {
    pub fn new(model: &'m Model, fixed: &[Fixed], incompatible: bool) -> Result<Mech<'m>> {
        let grid = &model.grid;
        let classes = SizeClasses::new(&real_sizes(grid));
        let solid = |e: usize| if model.is_solid(e) { Some(model.mat[e] as u32) } else { None };
        let (eidx, ktable) = build_table(grid, &classes, solid, |h, m| elastic_brick::<f64>(h, model.materials[m as usize - 1].stiffness.as_ref().unwrap(), incompatible));
        if eidx.iter().all(|i| *i == 0) {
            bail!("the model has no solid material: nothing to solve in mechanics");
        }
        let escale: Vec<f64> = model.fill.iter().map(|f| *f as f64).collect();
        let (midx, mtable) = build_table(grid, &classes, solid, |h, m| mass_brick::<f64>(h).iter().map(|v| v * model.materials[m as usize - 1].density).collect());
        let k = BlockOp { nn: grid.nn(), dr: 3, dc: 3, kron: false, eidx, escale: escale.clone(), table: ktable };
        let m = BlockOp { nn: grid.nn(), dr: 3, dc: 3, kron: true, eidx: midx, escale, table: mtable };
        let active = active_nodes(grid, &k.eidx);
        let mut free: Vec<bool> = (0..grid.n_nodes() * 3).map(|d| active[d / 3]).collect();
        let mut prescribed = vec![0.0; grid.n_nodes() * 3];
        for f in fixed {
            let nodes = f.region.nodes(model, Some(&active))?;
            if nodes.is_empty() {
                bail!("a displacement constraint selects no node of the solid: check its region");
            }
            for c in f.dofs.chars() {
                let ci = match c {
                    'x' | 'X' => 0,
                    'y' | 'Y' => 1,
                    'z' | 'Z' => 2,
                    _ => bail!("constraint dofs {:?}: use x, y and z", f.dofs),
                };
                for &n in &nodes {
                    free[3 * n + ci] = false;
                    prescribed[3 * n + ci] = f.value[ci];
                }
            }
        }
        let (map, nfree) = number_free(&free);
        if nfree == 0 {
            bail!("every degree of freedom is constrained");
        }
        Ok(Mech { model, k, m, active, free, map, nfree, prescribed, incompatible, classes })
    }

    pub fn n_lattice(&self) -> usize {
        self.model.grid.n_nodes() * 3
    }

    /// Whether any displacement is constrained.
    pub fn is_constrained(&self) -> bool {
        (0..self.n_lattice()).any(|d| self.active[d / 3] && !self.free[d])
    }

    pub(crate) fn gather(&self, lattice: &[f64]) -> Vec<f64> {
        (0..lattice.len()).filter(|d| self.free[*d]).map(|d| lattice[d]).collect()
    }

    pub(crate) fn scatter(&self, x: &[f64], lattice: &mut [f64]) {
        let mut q = 0;
        for d in 0..lattice.len() {
            if self.free[d] {
                lattice[d] += x[q];
                q += 1;
            }
        }
    }

    /// Temperature change of each element from a nodal field (the mean of
    /// its eight nodes).
    pub fn element_delta_t(&self, nodal: &[f64]) -> Vec<f64> {
        let g = &self.model.grid;
        (0..g.n_elems()).map(|e| if self.k.eidx[e] == 0 { 0.0 } else { g.elem_nodes(e).iter().map(|n| nodal[*n]).sum::<f64>() / 8.0 }).collect()
    }

    /// The load vector (lattice) of a set of loads. `delta_t` is an optional
    /// temperature change per element, added to the uniform ones.
    pub fn load_vector(&self, loads: &[Load], delta_t: Option<&[f64]>) -> Result<Vec<f64>> {
        let model = self.model;
        let g = &model.grid;
        let mut f = vec![0.0; self.n_lattice()];
        let mut dt_uniform = 0.0;
        let mut residual = false;
        for l in loads {
            match l {
                Load::Force { region, force } => {
                    let nodes = region.nodes(model, Some(&self.active))?;
                    if nodes.is_empty() {
                        bail!("a force selects no node of the solid: check its region");
                    }
                    for &n in &nodes {
                        for c in 0..3 {
                            f[3 * n + c] += force[c] / nodes.len() as f64;
                        }
                    }
                }
                Load::Pressure { region, face, pressure } => {
                    let dir = FaceDir::parse(face)?;
                    let bx = region.aabb();
                    let tol = g.tol();
                    let mut count = 0;
                    for e in 0..g.n_elems() {
                        if self.k.eidx[e] == 0 || !bx.contains(face_center(g, e, dir), tol) {
                            continue;
                        }
                        if neighbour(g, e, dir).is_some_and(|o| self.k.eidx[o] != 0) {
                            continue;
                        }
                        count += 1;
                        let nodes = g.elem_nodes(e);
                        let fn_ = -pressure * face_area(g, e, dir) * 0.25 * if dir.plus { 1.0 } else { -1.0 };
                        for a in dir.local_nodes() {
                            f[3 * nodes[a] + dir.axis] += fn_;
                        }
                    }
                    if count == 0 {
                        bail!("a pressure load finds no free {face} face of the solid in its region");
                    }
                }
                Load::Acceleration { accel } => {
                    for e in 0..g.n_elems() {
                        if self.k.eidx[e] == 0 {
                            continue;
                        }
                        let mass = model.material(e).unwrap().density * g.elem_volume(e) * model.fill[e] as f64 / 8.0;
                        for n in g.elem_nodes(e) {
                            for c in 0..3 {
                                f[3 * n + c] += mass * accel[c];
                            }
                        }
                    }
                }
                Load::Thermal { delta_t } => dt_uniform += delta_t,
                Load::ResidualStress => residual = true,
            }
        }
        if dt_uniform != 0.0 || delta_t.is_some() || residual {
            for e in 0..g.n_elems() {
                if self.k.eidx[e] == 0 {
                    continue;
                }
                let mat = model.material(e).unwrap();
                let dt = dt_uniform + delta_t.map_or(0.0, |d| d[e]);
                let beta = mat.thermal_stress();
                let mut s = [0.0; 6];
                for i in 0..6 {
                    // an eigen-stress sigma* loads the element with +sigma* g_a
                    // for thermal expansion and -sigma0 g_a for residual stress
                    s[i] = beta[i] * dt - if residual { mat.residual_stress[i] } else { 0.0 };
                }
                if s.iter().all(|v| *v == 0.0) {
                    continue;
                }
                let t = voigt_to_tensor(&s);
                let h = g.elem_size(e);
                let fill = model.fill[e] as f64;
                for (a, n) in g.elem_nodes(e).into_iter().enumerate() {
                    let ga = area_vector(h, a);
                    for i in 0..3 {
                        f[3 * n + i] += fill * (t[i][0] * ga[0] + t[i][1] * ga[1] + t[i][2] * ga[2]);
                    }
                }
            }
        }
        Ok(f)
    }

    /// Assemble an operator on the unknowns.
    /// The load of a strain that each element takes on without stress
    /// (`strain[e]`, Voigt with engineering shears): electrostriction, the
    /// strain of a polarization, creep, plastic flow.
    pub fn eigenstrain_load(&self, strain: &[[f64; 6]]) -> Vec<f64> {
        let model = self.model;
        let g = &model.grid;
        let mut f = vec![0.0; self.n_lattice()];
        for e in 0..g.n_elems() {
            if self.k.eidx[e] == 0 || strain[e].iter().all(|v| *v == 0.0) {
                continue;
            }
            let c = model.material(e).unwrap().stiffness.as_ref().unwrap();
            let mut s = [0.0; 6];
            for i in 0..6 {
                for j in 0..6 {
                    s[i] += c[i][j] * strain[e][j];
                }
            }
            let t = voigt_to_tensor(&s);
            let h = g.elem_size(e);
            let fill = model.fill[e] as f64;
            for (a, n) in g.elem_nodes(e).into_iter().enumerate() {
                let ga = area_vector(h, a);
                for i in 0..3 {
                    f[3 * n + i] += fill * (t[i][0] * ga[0] + t[i][1] * ga[1] + t[i][2] * ga[2]);
                }
            }
        }
        f
    }

    /// Stress at the element centres with the strain `strain` taken on
    /// without stress: `C (eps - strain)`.
    pub fn stress_less(&self, u: &[f64], strain: &[[f64; 6]]) -> Vec<[f64; 6]> {
        let mut s = self.stress(u, None, false);
        for e in 0..s.len() {
            if self.k.eidx[e] != 0 {
                let c = self.model.material(e).unwrap().stiffness.as_ref().unwrap();
                for i in 0..6 {
                    for j in 0..6 {
                        s[e][i] -= c[i][j] * strain[e][j];
                    }
                }
            }
        }
        s
    }

    /// The stiffness factorised once, for many loads.
    pub fn factorised(&self) -> Result<Factorised<'_, 'm>> {
        if !self.is_constrained() {
            bail!("the structure can move freely: fix it somewhere");
        }
        Ok(Factorised { mech: self, fact: Direct::spd_or_lu(&self.assemble(&self.k))? })
    }

    pub fn assemble(&self, op: &BlockOp<f64>) -> Csr<f64> {
        op.assemble(&self.map, &self.map, self.nfree, self.nfree)
    }

    /// Solve `K u = f` with the constraints.
    pub fn solve_static(&self, f: &[f64], solver: Solver) -> Result<StaticResult> {
        self.solve_static_with(f, solver, None)
    }

    /// Solve `(K + K_extra) u = f`: `extra` is an additional stiffness
    /// operator on the same lattice (geometric stiffness of a prestress).
    pub fn solve_static_with(&self, f: &[f64], solver: Solver, extra: Option<&BlockOp<f64>>) -> Result<StaticResult> {
        let n = self.n_lattice();
        assert_eq!(f.len(), n);
        let apply = |x: &[f64], y: &mut [f64]| {
            self.k.apply(x, y);
            if let Some(g) = extra {
                let z = g.apply_vec(x);
                for i in 0..y.len() {
                    y[i] += z[i];
                }
            }
        };
        let mut kp = vec![0.0; n];
        apply(&self.prescribed, &mut kp);
        let rhs: Vec<f64> = (0..n).map(|d| f[d] - kp[d]).collect();
        let mut u = self.prescribed.clone();
        let mut info = None;
        match solver {
            Solver::Direct => {
                let mut a = self.assemble(&self.k);
                if let Some(g) = extra {
                    a = a.add_scaled(1.0, &self.assemble(g), 1.0);
                }
                let fact = Direct::spd_or_lu(&a)?;
                let x = fact.solve(&self.gather(&rhs));
                self.scatter(&x, &mut u);
            }
            Solver::Cg { tol, max_iter } => {
                let mut diag = self.k.diagonal();
                if let Some(g) = extra {
                    for (d, e) in diag.iter_mut().zip(g.diagonal()) {
                        *d += e;
                    }
                }
                let b: Vec<f64> = (0..n).map(|d| if self.free[d] { rhs[d] } else { 0.0 }).collect();
                let mut x = vec![0.0; n];
                let it = pcg(
                    &mut |v, y| {
                        apply(v, y);
                        for d in 0..n {
                            if !self.free[d] {
                                y[d] = 0.0;
                            }
                        }
                    },
                    &mut |r, z| {
                        for d in 0..n {
                            z[d] = if self.free[d] && diag[d] > 0.0 { r[d] / diag[d] } else { 0.0 };
                        }
                    },
                    &b,
                    &mut x,
                    tol,
                    max_iter,
                );
                if !it.converged {
                    bail!("conjugate gradients stopped at a relative residual of {:.2e} after {} iterations: use the direct solver, or raise max_iter", it.residual, it.iterations);
                }
                for d in 0..n {
                    u[d] += x[d];
                }
                info = Some(it);
            }
        }
        let mut ku = vec![0.0; n];
        apply(&u, &mut ku);
        let strain_energy = 0.5 * crate::sparse::dot(&u, &ku);
        let reactions: Vec<f64> = (0..n).map(|d| if self.active[d / 3] && !self.free[d] { ku[d] - f[d] } else { 0.0 }).collect();
        Ok(StaticResult { u, reactions, strain_energy, info })
    }

    /// The 24 nodal displacements of element `e`.
    #[inline]
    pub fn elem_u(&self, e: usize, u: &[f64]) -> [f64; 24] {
        let mut ue = [0.0; 24];
        for (a, n) in self.model.grid.elem_nodes(e).into_iter().enumerate() {
            ue[3 * a..3 * a + 3].copy_from_slice(&u[3 * n..3 * n + 3]);
        }
        ue
    }

    /// Strain at the centre of every element (zero outside the solid).
    pub fn strain(&self, u: &[f64]) -> Vec<[f64; 6]> {
        use rayon::prelude::*;
        let g = &self.model.grid;
        (0..g.n_elems()).into_par_iter().map(|e| if self.k.eidx[e] == 0 { [0.0; 6] } else { center_strain(g.elem_size(e), &self.elem_u(e, u)) }).collect()
    }

    /// Stress at the centre of every element: `c (strain - alpha dT) + sigma0`.
    /// `delta_t` is the temperature change per element; `residual` adds the
    /// residual stresses of the materials.
    pub fn stress(&self, u: &[f64], delta_t: Option<&[f64]>, residual: bool) -> Vec<[f64; 6]> {
        use rayon::prelude::*;
        let g = &self.model.grid;
        (0..g.n_elems())
            .into_par_iter()
            .map(|e| {
                if self.k.eidx[e] == 0 {
                    return [0.0; 6];
                }
                let mat = self.model.material(e).unwrap();
                let c = mat.stiffness.as_ref().unwrap();
                let eps = center_strain(g.elem_size(e), &self.elem_u(e, u));
                let mut s = [0.0; 6];
                for i in 0..6 {
                    for j in 0..6 {
                        s[i] += c[i][j] * eps[j];
                    }
                }
                if let Some(dt) = delta_t {
                    let beta = mat.thermal_stress();
                    for i in 0..6 {
                        s[i] -= beta[i] * dt[e];
                    }
                }
                if residual {
                    for i in 0..6 {
                        s[i] += mat.residual_stress[i];
                    }
                }
                s
            })
            .collect()
    }

    /// The geometric (stress) stiffness of a stress field given per element.
    pub fn geometric_stiffness(&self, stress: &[[f64; 6]]) -> BlockOp<f64> {
        let g = &self.model.grid;
        let mut eidx = vec![0u32; g.n_elems()];
        let mut table = vec![];
        let mut next = 0u32;
        for e in 0..g.n_elems() {
            if self.k.eidx[e] == 0 || stress[e].iter().all(|v| *v == 0.0) {
                continue;
            }
            table.extend_from_slice(&scalar_brick::<f64>(g.elem_size(e), &voigt_to_tensor(&stress[e])));
            next += 1;
            eidx[e] = next;
        }
        BlockOp { nn: g.nn(), dr: 3, dc: 3, kron: true, eidx, escale: self.k.escale.clone(), table }
    }

    /// The lowest `nev` eigenfrequencies and mode shapes. `shift_hz` moves
    /// the search to the modes nearest that frequency; `prestress` adds the
    /// geometric stiffness of a stress field (per element).
    pub fn modal(&self, nev: usize, shift_hz: Option<f64>, prestress: Option<&[[f64; 6]]>) -> Result<ModalResult> {
        let mut k = self.assemble(&self.k);
        if let Some(s) = prestress {
            k = k.add_scaled(1.0, &self.assemble(&self.geometric_stiffness(s)), 1.0);
        }
        self.modal_of(k, nev, shift_hz, prestress.is_none())
    }

    /// The imaginary part of the stiffness on the unknowns: the loss factors
    /// of the materials. None when no material has one.
    pub fn loss_matrix(&self) -> Option<Csr<f64>> {
        let model = self.model;
        let (_, table) = build_table(&model.grid, &self.classes, |e| if self.k.eidx[e] != 0 { Some(model.mat[e] as u32) } else { None }, |h, mi| {
            let mat = &model.materials[mi as usize - 1];
            elastic_brick::<f64>(h, mat.stiffness.as_ref().unwrap(), self.incompatible).iter().map(|v| v * mat.loss_factor).collect()
        });
        if table.iter().all(|v| *v == 0.0) {
            return None;
        }
        Some(self.assemble(&BlockOp { table, ..self.k.clone() }))
    }

    /// Eigenfrequencies and shapes with the stiffness `k` on the unknowns
    /// (the tangent stiffness of a deformed or loaded state) and the mass of
    /// the structure. `stable` says that `k` is known to be positive
    /// definite.
    pub fn modal_of(&self, k: Csr<f64>, nev: usize, shift_hz: Option<f64>, stable: bool) -> Result<ModalResult> {
        let m = self.assemble(&self.m);
        let sigma = match shift_hz {
            Some(f) => (2.0 * std::f64::consts::PI * f).powi(2),
            None if self.is_constrained() && stable => 0.0,
            None => {
                // unconstrained (rigid-body modes) or possibly unstable: a
                // small negative shift keeps the factorised matrix regular
                let (dk, dm) = (k.diagonal(), m.diagonal());
                let top = dk.iter().zip(&dm).map(|(a, b)| a / b).fold(0.0f64, f64::max);
                -1e-8 * top
            }
        };
        let a = if sigma == 0.0 { k.clone() } else { k.add_scaled(1.0, &m, -sigma) };
        let fact = Direct::spd_or_lu(&a)?;
        let r = lanczos(self.nfree, sigma, &mut |b| fact.solve(b), &mut |x| m.matvec(x), &EigOptions { nev, ..Default::default() })?;
        if !r.converged {
            log::warn!("the eigen-solver stopped before all {nev} modes met the tolerance");
        }
        // ascending in lambda
        let mut order: Vec<usize> = (0..r.values.len()).collect();
        order.sort_by(|a, b| r.values[*a].partial_cmp(&r.values[*b]).unwrap());
        let n = self.n_lattice();
        let mut out = ModalResult { freqs: vec![], lambda: vec![], shapes: vec![], effective_mass: vec![], info: None };
        for i in order {
            let lam = r.values[i];
            let mut shape = vec![0.0; n];
            self.scatter(&r.vectors[i], &mut shape);
            let mphi = self.m.apply_vec(&shape);
            let mut eff = [0.0; 3];
            for d in 0..n {
                eff[d % 3] += mphi[d];
            }
            out.freqs.push(lam.max(0.0).sqrt() / (2.0 * std::f64::consts::PI));
            out.lambda.push(lam);
            out.effective_mass.push([eff[0] * eff[0], eff[1] * eff[1], eff[2] * eff[2]]);
            out.shapes.push(shape);
        }
        Ok(out)
    }

    /// The Coriolis coupling of two displacement fields in a rotating frame:
    /// `g = integral rho (a x b) dV`. For mode shapes of unit modal mass, a
    /// rotation rate `Omega` (rad/s) puts the force `2 (Omega . g) dq_b/dt`
    /// on mode `a` and the opposite on mode `b`. Two orthogonal rigid
    /// translations of the same mass have `|g| = 1`: the angular gain of an
    /// ideal vibratory gyroscope.
    pub fn coriolis(&self, a: &[f64], b: &[f64]) -> [f64; 3] {
        let mb = self.m.apply_vec(b);
        let mut g = [0.0; 3];
        for (x, y) in a.chunks(3).zip(mb.chunks(3)) {
            g[0] += x[1] * y[2] - x[2] * y[1];
            g[1] += x[2] * y[0] - x[0] * y[2];
            g[2] += x[0] * y[1] - x[1] * y[0];
        }
        g
    }

    /// Frequencies (Hz, ascending) of the modes in a frame that turns at the
    /// constant rate `omega` (rad/s): the modes at rest coupled by the
    /// Coriolis force `-2 rho omega x v` and softened by the centrifugal one
    /// `-rho omega x (omega x u)`, within the space the modes span. Two
    /// degenerate modes at `f0` that move one mass along two axes across
    /// `omega` become `f0 - |omega| / 2 pi` and `f0 + |omega| / 2 pi`. A mode
    /// that the rotation makes unstable is reported at zero. (The stress of
    /// the steady centrifugal load is a prestress like any other: give the
    /// modal study that load to include its stiffening.)
    pub fn rotating(&self, modes: &ModalResult, omega: [f64; 3]) -> Result<Vec<f64>> {
        let n = modes.shapes.len();
        let dot3 = |c: &[f64]| omega[0] * c[0] + omega[1] * c[1] + omega[2] * c[2];
        let w2 = dot3(&omega);
        // the component of each mode along omega, in the x slot of a lattice vector (the mass operator is the same for every component)
        let along: Vec<Vec<f64>> = modes
            .shapes
            .iter()
            .map(|s| {
                let mut v = vec![0.0; s.len()];
                for (d, c) in v.chunks_mut(3).zip(s.chunks(3)) {
                    d[0] = dot3(c);
                }
                v
            })
            .collect();
        let m_along: Vec<Vec<f64>> = along.iter().map(|v| self.m.apply_vec(v)).collect();
        // q'' + 2 G q' + K q = 0 with G_ij = integral rho phi_i . (omega x phi_j) = -omega . g_ij
        // and K_ij = lambda_i delta_ij - integral rho (omega x phi_i) . (omega x phi_j)
        let (mut g, mut k) = (vec![0.0; n * n], vec![0.0; n * n]);
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    g[i * n + j] = -dot3(&self.coriolis(&modes.shapes[i], &modes.shapes[j]));
                }
                let both: f64 = along[i].iter().zip(&m_along[j]).map(|(a, b)| a * b).sum();
                k[i * n + j] = if i == j { modes.lambda[i] - w2 } else { 0.0 } + both;
            }
        }
        // first order: d/dt (q, q') = [0 I; -K -2G] (q, q'), with the time in units of 1 / scale
        // (unscaled, the entries span fourteen orders of magnitude and the eigenvalues lose their digits)
        let scale = modes.lambda.iter().fold(w2, |m, l| m.max(l.abs())).sqrt().max(1e-300);
        let a = faer::Mat::<f64>::from_fn(2 * n, 2 * n, |r, c| match (r < n, c < n) {
            (true, true) => 0.0,
            (true, false) => (r == c - n) as u8 as f64,
            (false, true) => -k[(r - n) * n + c] / (scale * scale),
            (false, false) => -2.0 * g[(r - n) * n + (c - n)] / scale,
        });
        let ev = a.eigenvalues().map_err(|e| anyhow::anyhow!("the eigenvalues of the rotating modes: {e:?}"))?;
        // pairs +- i w; a real pair is a mode the rotation has made unstable
        let mut f: Vec<f64> = ev.iter().filter(|e| e.im > 1e-9).map(|e| e.im * scale / (2.0 * std::f64::consts::PI)).collect();
        f.sort_by(|a, b| a.total_cmp(b));
        while f.len() < n {
            f.insert(0, 0.0);
        }
        f.truncate(n);
        Ok(f)
    }

    /// Participation of a displacement field in a rigid translation along
    /// each axis, `integral rho a . e dV`: an acceleration `acc` of the frame
    /// puts the force `-(participation . acc)` on a mode of unit modal mass.
    /// Its squares are the effective masses.
    pub fn participation(&self, a: &[f64]) -> [f64; 3] {
        let ma = self.m.apply_vec(a);
        let mut p = [0.0; 3];
        for c in ma.chunks(3) {
            p[0] += c[0];
            p[1] += c[1];
            p[2] += c[2];
        }
        p
    }

    /// Frequency response to the load `f` (the amplitude of a harmonic
    /// force) at each of `freqs` (Hz), solved directly with the complex
    /// dynamic stiffness `K (1 + i eta) + i omega C - omega^2 M`. `visit`
    /// receives the index of the frequency and the complex displacement
    /// amplitudes (lattice vector).
    pub fn harmonic(&self, f: &[f64], freqs: &[f64], damping: Damping, visit: &mut dyn FnMut(usize, &[Complex64])) -> Result<()> {
        let n = self.n_lattice();
        let k = self.assemble(&self.k);
        let m = self.assemble(&self.m);
        let ki = self.loss_matrix();
        // materials that relax: their part of the stiffness, to be scaled by the complex modulus of each frequency
        let relaxing: Vec<(usize, Csr<f64>)> = (0..self.model.materials.len())
            .filter(|mi| self.model.materials[*mi].is_solid() && !self.model.materials[*mi].viscoelastic.is_empty())
            .map(|mi| {
                let model = self.model;
                let (_, t) = build_table(&model.grid, &self.classes, |e| if self.k.eidx[e] != 0 { Some(model.mat[e] as u32) } else { None }, |h, m| {
                    let mat = &model.materials[m as usize - 1];
                    let k = elastic_brick::<f64>(h, mat.stiffness.as_ref().unwrap(), self.incompatible);
                    if m as usize - 1 == mi { k } else { vec![0.0; k.len()] }
                });
                (mi, self.assemble(&BlockOp { table: t, ..self.k.clone() }))
            })
            .collect();
        // the three matrices share one sparsity pattern
        debug_assert_eq!(k.indices, m.indices);
        let kp = self.k.apply_vec(&self.prescribed);
        let rhs_r = self.gather(&(0..n).map(|d| f[d] - kp[d]).collect::<Vec<f64>>());
        for (i, fr) in freqs.iter().enumerate() {
            let w = 2.0 * std::f64::consts::PI * fr;
            let ck = Complex64::new(1.0, w * damping.beta);
            let cm = Complex64::new(-w * w, w * damping.alpha);
            let mut values: Vec<Complex64> = (0..k.values.len()).map(|p| ck * k.values[p] + cm * m.values[p] + Complex64::new(0.0, ki.as_ref().map_or(0.0, |q| q.values[p]))).collect();
            for (mi, part) in &relaxing {
                // each branch holds its share only for motion faster than its time: i w tau / (1 + i w tau)
                let lost: Complex64 = self.model.materials[*mi].viscoelastic.iter().map(|[share, time]| *share / Complex64::new(1.0, w * time)).sum();
                for (v, kv) in values.iter_mut().zip(&part.values) {
                    *v -= ck * lost * *kv;
                }
            }
            let a = Csr { nrows: k.nrows, ncols: k.ncols, indptr: k.indptr.clone(), indices: k.indices.clone(), values };
            let fact = Direct::lu(&a).map_err(|e| anyhow!("frequency {fr} Hz: {e}"))?;
            let x = fact.solve(&rhs_r.iter().map(|v| Complex64::new(*v, 0.0)).collect::<Vec<_>>());
            let mut u: Vec<Complex64> = self.prescribed.iter().map(|v| Complex64::new(*v, 0.0)).collect();
            let mut q = 0;
            for d in 0..n {
                if self.free[d] {
                    u[d] += x[q];
                    q += 1;
                }
            }
            visit(i, &u);
        }
        Ok(())
    }

    /// Implicit time stepping of `M u'' + C u' + K u = f s(t)` from rest:
    /// the Newmark scheme with the average acceleration, which is stable for
    /// every time step, second-order accurate and adds no damping of its
    /// own. `C = alpha M + beta K` is the Rayleigh damping, `signal[n]` the
    /// load factor at the time `(n + 1) dt`. The matrix
    /// `K + 4/dt^2 M + 2/dt C` is factorised once. `visit` receives the
    /// step and the displacement (lattice vector) after it.
    pub fn implicit(&self, f: &[f64], signal: &[f64], dt: f64, damping: Damping, visit: &mut dyn FnMut(usize, &[f64])) -> Result<()> {
        if !(dt > 0.0) {
            anyhow::bail!("the time step of an implicit run must be positive");
        }
        let k = self.assemble(&self.k);
        let m = self.assemble(&self.m);
        let (a0, a1, a2) = (4.0 / (dt * dt), 2.0 / dt, 4.0 / dt);
        let a = k.add_scaled(1.0 + a1 * damping.beta, &m, a0 + a1 * damping.alpha);
        let fact = Direct::spd_or_lu(&a)?;
        // a prescribed displacement is held from the start
        let kp = self.k.apply_vec(&self.prescribed);
        let load = self.gather(f);
        let held = self.gather(&kp);
        let nf = self.nfree;
        let (mut u, mut v, mut acc) = (vec![0.0; nf], vec![0.0; nf], vec![0.0; nf]);
        let mut full = self.prescribed.clone();
        for (step, s) in signal.iter().enumerate() {
            // M (a0 u + a2 v + acc) + C (a1 u + v), with C = alpha M + beta K
            let wm: Vec<f64> = (0..nf).map(|i| a0 * u[i] + a2 * v[i] + acc[i] + damping.alpha * (a1 * u[i] + v[i])).collect();
            let mut rhs = m.matvec(&wm);
            if damping.beta != 0.0 {
                let wk: Vec<f64> = (0..nf).map(|i| damping.beta * (a1 * u[i] + v[i])).collect();
                for (r, x) in rhs.iter_mut().zip(k.matvec(&wk)) {
                    *r += x;
                }
            }
            for i in 0..nf {
                rhs[i] += s * load[i] - held[i];
            }
            let un = fact.solve(&rhs);
            for i in 0..nf {
                let an = a0 * (un[i] - u[i]) - a2 * v[i] - acc[i];
                v[i] += 0.5 * dt * (acc[i] + an);
                acc[i] = an;
            }
            u = un;
            full.copy_from_slice(&self.prescribed);
            self.scatter(&u, &mut full);
            visit(step, &full);
        }
        Ok(())
    }

    /// The mask of the unknowns (1) against fixed and inactive entries (0).
    pub fn mask(&self) -> Vec<f64> {
        self.free.iter().map(|f| if *f { 1.0 } else { 0.0 }).collect()
    }

    /// The multigrid preconditioner of `K + shift M` on the unknowns.
    pub fn multigrid(&self, shift: f64, options: crate::multigrid::Options) -> Result<crate::multigrid::Multigrid> {
        use crate::multigrid::Term;
        let mut terms = vec![Term { op: &self.k, coef: 1.0, stiffness: true }];
        if shift != 0.0 {
            terms.push(Term { op: &self.m, coef: shift, stiffness: false });
        }
        crate::multigrid::Multigrid::new(&self.model.grid, &terms, &self.free, options)
    }

    /// Solve `K u = f` on a device by matrix-free conjugate gradients with
    /// the multigrid preconditioner.
    pub fn solve_static_on<D: Device>(&self, dev: &D, f: &[f64], tol: f64, max_iter: usize) -> Result<StaticResult> {
        Ok(self.solve_static_pre(dev, f, tol, max_iter, Preconditioner::default())?.0)
    }

    /// [`Mech::solve_static_on`] with the preconditioner named; also returns
    /// what the preconditioner was. A structure that is held nowhere has no
    /// coarse problem to factorise: it is solved with the diagonal.
    pub fn solve_static_pre<D: Device>(&self, dev: &D, f: &[f64], tol: f64, max_iter: usize, pre: Preconditioner) -> Result<(StaticResult, String)> {
        let n = self.n_lattice();
        let kp = self.k.apply_vec(&self.prescribed);
        let rhs: Vec<f64> = (0..n).map(|d| f[d] - kp[d]).collect();
        let dinv: Vec<f64> = self.k.diagonal().iter().map(|d| if *d > 0.0 { 1.0 / d } else { 0.0 }).collect();
        let t0 = std::time::Instant::now();
        let mg = if pre == Preconditioner::Multigrid && self.is_constrained() { Some(self.multigrid(0.0, Default::default())?) } else { None };
        let setup = t0.elapsed().as_secs_f64();
        let (x, info) = crate::device::pcg_with(dev, &self.k, &rhs, &self.mask(), &dinv, mg.as_ref(), tol, max_iter)?;
        // (what the preconditioner was, with the time of its set-up and of the iteration)
        let what = match &mg {
            Some(m) => format!("{}, set up in {:.2} s, iteration {:.2} s", m.describe(), setup, t0.elapsed().as_secs_f64() - setup),
            None => format!("the diagonal, iteration {:.2} s", t0.elapsed().as_secs_f64()),
        };
        if !info.converged && !dev.double() {
            bail!("conjugate gradients on {} stopped at a relative residual of {:.2e} after {} iterations: single precision does not reach the tolerance on a system this ill-conditioned (a thin structure): use the direct solver on the CPU (method \"direct\"), or a GPU with double precision", dev.name(), info.residual, info.iterations);
        }
        if !info.converged {
            bail!("conjugate gradients on {} stopped at a relative residual of {:.2e} after {} iterations: raise max_iter, or use the direct solver on the CPU", dev.name(), info.residual, info.iterations);
        }
        let u: Vec<f64> = (0..n).map(|d| self.prescribed[d] + x[d]).collect();
        let ku = self.k.apply_vec(&u);
        let strain_energy = 0.5 * crate::sparse::dot(&u, &ku);
        let reactions = (0..n).map(|d| if self.active[d / 3] && !self.free[d] { ku[d] - f[d] } else { 0.0 }).collect();
        Ok((StaticResult { u, reactions, strain_energy, info: Some(info) }, what))
    }

    /// The lowest `nev` modes on a device, without a factorisation of the
    /// stiffness (block preconditioned conjugate gradients with the
    /// multigrid preconditioner).
    pub fn modal_on<D: Device>(&self, dev: &D, nev: usize, tol: f64, max_iter: usize) -> Result<ModalResult> {
        Ok(self.modal_pre(dev, nev, tol, max_iter, Preconditioner::default())?.0)
    }

    /// [`Mech::modal_on`] with the preconditioner named; also returns what
    /// the preconditioner was.
    pub fn modal_pre<D: Device>(&self, dev: &D, nev: usize, tol: f64, max_iter: usize, pre: Preconditioner) -> Result<(ModalResult, String)> {
        let n = self.n_lattice();
        let g = &self.model.grid;
        let dinv: Vec<f64> = self.k.diagonal().iter().map(|d| if *d > 0.0 { 1.0 / d } else { 0.0 }).collect();
        // smooth start vectors: low-order polynomials of the position
        let (lo, hi) = (g.min(), g.max());
        let nb = nev + nev.clamp(2, 6);
        let guess: Vec<Vec<f64>> = (0..nb)
            .map(|j| {
                (0..n)
                    .map(|d| {
                        let x = g.node_pos(d / 3);
                        let t: Vec<f64> = (0..3).map(|a| (x[a] - lo[a]) / (hi[a] - lo[a])).collect();
                        let c = (d % 3 + j) % 3;
                        let q = 1 + j / 3;
                        (t[0].powi(q as i32) + 0.37 * t[1] * (j as f64 + 1.0) + 0.21 * t[2]) * if c == 0 { 1.0 } else { 0.31 * c as f64 } + 0.05 * (((d * 2654435761 + j * 40503) % 1009) as f64 / 1009.0 - 0.5)
                    })
                    .collect()
            })
            .collect();
        // A structure that is held has a definite stiffness. A free one has
        // not: its coarse model is built for the stiffness and a little mass,
        // a millionth of what the start vectors weigh the two at.
        let mg = if pre == Preconditioner::Multigrid && dev.double() {
            let shift = if self.is_constrained() {
                0.0
            } else {
                let mask = self.mask();
                let lowest = guess
                    .iter()
                    .map(|v| {
                        let x: Vec<f64> = v.iter().zip(&mask).map(|(a, b)| a * b).collect();
                        crate::sparse::dot(&x, &self.k.apply_vec(&x)) / crate::sparse::dot(&x, &self.m.apply_vec(&x)).max(1e-300)
                    })
                    .fold(f64::INFINITY, f64::min);
                1e-6 * lowest
            };
            Some((self.multigrid(shift, Default::default())?, shift))
        } else {
            None
        };
        let t0 = std::time::Instant::now();
        let r = crate::device::lobpcg_with(dev, &self.k, &self.m, &self.mask(), &dinv, mg.as_ref().map(|m| (&m.0, m.1)), &guess, nev, tol, max_iter)?;
        let what = format!("{}, iteration {:.2} s", mg.as_ref().map_or("the diagonal".to_string(), |m| m.0.describe()), t0.elapsed().as_secs_f64());
        if !r.converged {
            log::warn!("the block eigen-solver on {} stopped at a relative residual of {:.2e} after {} iterations", dev.name(), r.residual, r.iterations);
        }
        let mut out = ModalResult { freqs: vec![], lambda: vec![], shapes: vec![], effective_mass: vec![], info: None };
        out.info = Some(crate::linsolve::IterInfo { iterations: r.iterations, residual: r.residual, converged: r.converged });
        for (lam, shape) in r.values.iter().zip(r.vectors) {
            let mphi = self.m.apply_vec(&shape);
            let mut eff = [0.0; 3];
            for d in 0..n {
                eff[d % 3] += mphi[d];
            }
            out.freqs.push(lam.max(0.0).sqrt() / (2.0 * std::f64::consts::PI));
            out.lambda.push(*lam);
            out.effective_mass.push([eff[0] * eff[0], eff[1] * eff[1], eff[2] * eff[2]]);
            out.shapes.push(shape);
        }
        Ok((out, what))
    }

    /// The largest stable time step of the explicit scheme: `2 / omega_max`,
    /// with the highest element frequency as the bound on `omega_max`.
    pub fn stable_dt(&self) -> f64 {
        let g = &self.model.grid;
        let ms = self.k.msize();
        let mut seen = std::collections::HashSet::new();
        let mut top = 0.0f64;
        for e in 0..g.n_elems() {
            let id = self.k.eidx[e];
            if id == 0 || !seen.insert(id) {
                continue;
            }
            let ke = &self.k.table[(id as usize - 1) * ms..id as usize * ms];
            let m = self.model.material(e).unwrap().density * g.elem_volume(e) / 8.0;
            top = top.max(crate::element::max_eigenvalue(ke, 24) / m);
        }
        2.0 / top.sqrt()
    }

    /// An explicit time-domain run of the structure: lumped mass, the
    /// constraints as fixed entries, a time step of `cfl` times the stable
    /// one (or `dt` when given) and mass-proportional damping `damp` per node
    /// (1/s; see [`absorbing_rates`]).
    pub fn explicit(&self, cfl: f64, dt: Option<f64>, steps: usize, damp: Option<&[f64]>) -> crate::device::Explicit {
        let n = self.n_lattice();
        let lumped = self.lumped_mass();
        let minv = (0..n).map(|d| if self.free[d] && lumped[d] > 0.0 { 1.0 / lumped[d] } else { 0.0 }).collect();
        let damp = match damp {
            Some(a) => (0..n).map(|d| a[d / 3]).collect(),
            None => vec![0.0; n],
        };
        crate::device::Explicit { k: self.k.clone(), minv, damp, dt: dt.unwrap_or(cfl * self.stable_dt()), steps, sources: vec![], probes: vec![], snapshots: vec![] }
    }

    /// Lumped (row-sum) mass per lattice entry.
    pub fn lumped_mass(&self) -> Vec<f64> {
        let g = &self.model.grid;
        let mut m = vec![0.0; self.n_lattice()];
        for e in 0..g.n_elems() {
            if self.k.eidx[e] == 0 {
                continue;
            }
            let me = self.model.material(e).unwrap().density * g.elem_volume(e) * self.model.fill[e] as f64 / 8.0;
            for n in g.elem_nodes(e) {
                for c in 0..3 {
                    m[3 * n + c] += me;
                }
            }
        }
        m
    }
}

/// Damping rates (1/s per node) of absorbing layers at the outer faces of
/// the grid for explicit runs: within `thickness` of a face (low and high
/// side per axis) the rate rises as `peak (d / thickness)^3`, which damps
/// outgoing waves with little reflection. A peak of a few times the angular
/// frequency of the waves and a layer of one to two wavelengths work well.
pub fn absorbing_rates(grid: &crate::grid::Grid, thickness: [[f64; 2]; 3], peak: f64) -> Vec<f64> {
    let (lo, hi) = (grid.min(), grid.max());
    (0..grid.n_nodes())
        .map(|n| {
            let x = grid.node_pos(n);
            let mut r = 0.0f64;
            for a in 0..3 {
                let t = thickness[a];
                if t[0] > 0.0 && x[a] < lo[a] + t[0] {
                    r = r.max(peak * ((lo[a] + t[0] - x[a]) / t[0]).powi(3));
                }
                if t[1] > 0.0 && x[a] > hi[a] - t[1] {
                    r = r.max(peak * ((x[a] - (hi[a] - t[1])) / t[1]).powi(3));
                }
            }
            r
        })
        .collect()
}

/// Frequency response by modal superposition: the displacement amplitude at
/// each frequency (Hz) from the modes, the load and one quality factor per
/// mode. `visit` receives the frequency index and the lattice vector.
pub fn modal_response(modes: &ModalResult, f: &[f64], freqs: &[f64], q: &[f64], visit: &mut dyn FnMut(usize, &[Complex64])) {
    let n = f.len();
    let force: Vec<f64> = modes.shapes.iter().map(|s| crate::sparse::dot(s, f)).collect();
    for (i, fr) in freqs.iter().enumerate() {
        let w = 2.0 * std::f64::consts::PI * fr;
        let mut u = vec![Complex64::new(0.0, 0.0); n];
        for (j, s) in modes.shapes.iter().enumerate() {
            let wj2 = modes.lambda[j];
            let wj = wj2.max(0.0).sqrt();
            let qj = q.get(j).copied().unwrap_or(f64::INFINITY);
            let den = Complex64::new(wj2 - w * w, if qj.is_finite() { w * wj / qj } else { 0.0 });
            let c = Complex64::new(force[j], 0.0) / den;
            for d in 0..n {
                if s[d] != 0.0 {
                    u[d] += c * s[d];
                }
            }
        }
        visit(i, &u);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::material::Material;
    use crate::model::{Body, CellSize, GridSpec, ModelSpec};
    use std::collections::BTreeMap;

    pub(crate) fn beam_model(l: f64, w: f64, t: f64, n: [usize; 3], mat: Material) -> Model {
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), mat);
        Model::build(&ModelSpec {
            grid: GridSpec::Auto { min: [0.0; 3], max: [l, w, t], cell: CellSize::PerAxis([l / n[0] as f64, w / n[1] as f64, t / n[2] as f64]), snap: true },
            materials,
            bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [l, w, t] }, material: "m".into() }],
            min_fill: 1e-3,
            temperature: None,
        })
        .unwrap()
    }

    pub(crate) fn face(axis: usize, v: f64) -> Region {
        let mut min = [f64::NEG_INFINITY; 3];
        let mut max = [f64::INFINITY; 3];
        min[axis] = v;
        max[axis] = v;
        Region { min: Some(min), max: Some(max), material: None }
    }

    #[test]
    fn uniaxial_tension_is_exact() {
        let (l, w, t, e, nu) = (10.0, 2.0, 1.0, 200e9, 0.3);
        let model = beam_model(l, w, t, [5, 2, 2], Material::isotropic("m", e, nu, 7800.0));
        let fixed = [Fixed::along(face(0, 0.0), "x"), Fixed::along(face(1, 0.0), "y"), Fixed::along(face(2, 0.0), "z")];
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let p = 1e6;
        let f = mech.load_vector(&[Load::Pressure { region: face(0, l), face: "x+".into(), pressure: -p }], None).unwrap();
        for solver in [Solver::Direct, Solver::Cg { tol: 1e-12, max_iter: 5000 }] {
            let r = mech.solve_static(&f, solver).unwrap();
            let g = &model.grid;
            for n in 0..g.n_nodes() {
                let x = g.node_pos(n);
                assert!((r.u[3 * n] - p / e * x[0]).abs() < 1e-9 * p / e * l);
                assert!((r.u[3 * n + 1] + nu * p / e * x[1]).abs() < 1e-9 * p / e * l);
                assert!((r.u[3 * n + 2] + nu * p / e * x[2]).abs() < 1e-9 * p / e * l);
            }
            let s = mech.stress(&r.u, None, false);
            for se in &s {
                assert!((se[0] - p).abs() < 1e-6 * p && se[1].abs() < 1e-6 * p && se[5].abs() < 1e-6 * p);
            }
            // reactions balance the applied force
            let rx: f64 = (0..g.n_nodes()).map(|n| r.reactions[3 * n]).sum();
            assert!((rx + p * w * t).abs() < 1e-6 * p * w * t);
            assert!((r.strain_energy - 0.5 * p * p / e * l * w * t).abs() < 1e-6 * r.strain_energy);
        }
    }

    #[test]
    fn coriolis_coupling_and_participation_of_rigid_motions() {
        let (l, w, t, rho) = (30e-6, 20e-6, 10e-6, 2320.0);
        let model = beam_model(l, w, t, [6, 4, 2], Material::isotropic("m", 160e9, 0.2, rho));
        let mech = Mech::new(&model, &[], true).unwrap();
        let n = mech.n_lattice();
        let mass = rho * l * w * t;
        let field = |f: &dyn Fn([f64; 3]) -> [f64; 3]| -> Vec<f64> { (0..n / 3).flat_map(|k| f(model.grid.node_pos(k))).collect() };
        let s = 1.0 / mass.sqrt();
        let (tx, ty) = (field(&|_| [s, 0.0, 0.0]), field(&|_| [0.0, s, 0.0]));
        // two orthogonal translations of unit modal mass: the angular gain is one, about z
        let g = mech.coriolis(&tx, &ty);
        assert!(g[0].abs() < 1e-12 && g[1].abs() < 1e-12 && (g[2] - 1.0).abs() < 1e-12, "{g:?}");
        let back = mech.coriolis(&ty, &tx);
        assert!((back[2] + 1.0).abs() < 1e-12);
        assert!(mech.coriolis(&tx, &tx).iter().all(|v| v.abs() < 1e-12));
        // a translation and the rotation about z through the origin: z times mass times the centroid's x
        let rot = field(&|p| [-p[1], p[0], 0.0]);
        let ux = field(&|_| [1.0, 0.0, 0.0]);
        let gr = mech.coriolis(&ux, &rot);
        assert!((gr[2] - mass * l / 2.0).abs() < 1e-9 * mass * l, "{gr:?}");
        // participation: the mass along the direction of a unit translation
        let px = mech.participation(&ux);
        assert!((px[0] - mass).abs() < 1e-12 * mass && px[1].abs() < 1e-24 && px[2].abs() < 1e-24, "{px:?}");
    }

    #[test]
    fn modes_in_a_rotating_frame() {
        // A square bar clamped at one end, turning about its own axis: its two first bending modes, degenerate at f0,
        // become f0 - W / 2 pi and f0 + W / 2 pi (each moves the bar across the axis: the Coriolis force couples them
        // with unit gain and the centrifugal force softens both by W^2).
        let (l, a) = (40e-6, 2e-6);
        let model = beam_model(l, a, a, [20, 2, 2], Material::isotropic("m", 160e9, 0.2, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let modes = mech.modal(2, None, None).unwrap();
        let f0 = modes.freqs[0];
        assert!((modes.freqs[1] - f0).abs() < 1e-6 * f0, "{:?}", modes.freqs);
        let w = 0.05 * 2.0 * std::f64::consts::PI * f0;
        let f = mech.rotating(&modes, [w, 0.0, 0.0]).unwrap();
        let df = w / (2.0 * std::f64::consts::PI);
        // (to 1e-4: a bending mode also turns the cross-sections, so its angular gain is 0.999, not 1)
        assert!((f[0] - (f0 - df)).abs() < 1e-4 * f0 && (f[1] - (f0 + df)).abs() < 1e-4 * f0, "{f:?} against {} and {}", f0 - df, f0 + df);
        // turning about an axis across the bar: the mode that moves along the axis keeps its frequency,
        // the other is softened to sqrt(f0^2 - (W / 2 pi)^2) (no Coriolis coupling between them: both lie in the plane across... of one normal)
        let across = mech.rotating(&modes, [0.0, w, 0.0]).unwrap();
        let soft = (f0 * f0 - df * df).sqrt();
        // (the bending modes also move the bar slightly along its axis, to second order: a looser comparison)
        assert!((across[0] - soft).abs() < 1e-3 * f0 && (across[1] - f0).abs() < 1e-3 * f0, "{across:?} against {soft} and {f0}");
        // no rotation, no change
        let still = mech.rotating(&modes, [0.0; 3]).unwrap();
        assert!((still[0] - f0).abs() < 1e-9 * f0 && (still[1] - f0).abs() < 1e-6 * f0);
    }

    #[test]
    fn cantilever_tip_deflection() {
        // Timoshenko: F L^3 / (3 E I) + F L / (kappa G A), nu = 0
        let (l, w, t, e) = (100e-6, 4e-6, 2e-6, 160e9);
        let model = beam_model(l, w, t, [50, 2, 2], Material::isotropic("m", e, 0.0, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let force = 1e-6;
        let f = mech.load_vector(&[Load::Force { region: face(0, l), force: [0.0, 0.0, -force] }], None).unwrap();
        let r = mech.solve_static(&f, Solver::Direct).unwrap();
        let g = &model.grid;
        let tip = g.node(g.nn()[0] - 1, 1, 1);
        let i = w * t.powi(3) / 12.0;
        let exact = force * l.powi(3) / (3.0 * e * i) + force * l / (5.0 / 6.0 * (e / 2.0) * w * t);
        let got = -r.u[3 * tip + 2];
        assert!((got - exact).abs() < 0.01 * exact, "tip deflection {got} vs {exact}");
        // one element through the thickness is as good: no shear locking
        let model1 = beam_model(l, w, t, [50, 1, 1], Material::isotropic("m", e, 0.0, 2320.0));
        let mech1 = Mech::new(&model1, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f1 = mech1.load_vector(&[Load::Force { region: face(0, l), force: [0.0, 0.0, -force] }], None).unwrap();
        let r1 = mech1.solve_static(&f1, Solver::Direct).unwrap();
        let got1 = -r1.u[3 * model1.grid.node(model1.grid.nn()[0] - 1, 0, 0) + 2];
        assert!((got1 - exact).abs() < 0.01 * exact, "one element through the thickness: {got1} vs {exact}");
        // the plain trilinear element locks
        let plain = Mech::new(&model1, &[Fixed::clamp(face(0, 0.0))], false).unwrap();
        let rp = plain.solve_static(&f1, Solver::Direct).unwrap();
        let gotp = -rp.u[3 * model1.grid.node(model1.grid.nn()[0] - 1, 0, 0) + 2];
        assert!(gotp < 0.8 * exact, "the plain element should lock: {gotp} vs {exact}");
    }

    #[test]
    fn the_block_eigen_solver_ends_when_it_has_converged() {
        // A stub of a cantilever, stiff and thin. Vectors used to leave the
        // search one by one as they converged, and the others then wandered
        // above the tolerance until the iteration limit, at some tolerances
        // and not at others.
        let (l, w, t, e, rho) = (50e-6, 10e-6, 2e-6, 160e9, 2320.0);
        let model = beam_model(l, w, t, [20, 2, 2], Material::isotropic("m", e, 0.0, rho));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let direct = mech.modal(3, None, None).unwrap();
        for (pre, most) in [(Preconditioner::Jacobi, 3000), (Preconditioner::Multigrid, 100)] {
            for tol in [1e-5, 1e-6, 1e-7] {
                let (r, _) = mech.modal_pre(&crate::device::Cpu, 3, tol, 50_000, pre).unwrap();
                let info = r.info.clone().unwrap();
                assert!(info.converged && info.residual <= tol && info.iterations < most, "{pre:?}, tolerance {tol}: {info:?}");
                for i in 0..3 {
                    assert!((r.freqs[i] - direct.freqs[i]).abs() < 1e-6 * direct.freqs[i], "{pre:?}, tolerance {tol}, mode {i}");
                }
            }
            // a tolerance that rounding does not allow: the iteration ends where rounding takes over, with the modes
            let (r, _) = mech.modal_pre(&crate::device::Cpu, 3, 1e-13, 50_000, pre).unwrap();
            let info = r.info.clone().unwrap();
            assert!(info.converged && info.iterations < 2 * most && info.residual < 1e-6, "{pre:?}: {info:?}");
            assert!((r.freqs[0] - direct.freqs[0]).abs() < 1e-8 * direct.freqs[0]);
        }
    }

    #[test]
    fn the_block_eigen_solver_with_the_diagonal_on_a_slender_beam() {
        // Twenty times longer than thick, with the diagonal: hundreds of
        // iterations, which stall when a search direction is not orthogonal
        // to the others to the last digits, or when its products with the
        // stiffness and the mass do not follow it there.
        let model = beam_model(200e-6, 20e-6, 10e-6, [40, 4, 2], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let direct = mech.modal(6, None, None).unwrap();
        let (r, _) = mech.modal_pre(&crate::device::Cpu, 6, 1e-6, 4000, Preconditioner::Jacobi).unwrap();
        let info = r.info.clone().unwrap();
        assert!(info.converged && info.iterations < 400, "{info:?}");
        for i in 0..6 {
            assert!((r.freqs[i] - direct.freqs[i]).abs() < 1e-6 * direct.freqs[i], "mode {i}: {} vs {}", r.freqs[i], direct.freqs[i]);
        }
    }

    #[test]
    fn the_block_eigen_solver_finds_the_modes_of_thin_and_free_structures() {
        use crate::device::Cpu;
        // a plate 75 times wider than thick: the diagonal as preconditioner
        // does not bring the block eigen-solver anywhere near its modes, the
        // multigrid cycle does in tens of iterations
        let model = beam_model(300e-6, 300e-6, 4e-6, [30, 30, 2], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let direct = mech.modal(4, None, None).unwrap();
        let (r, what) = mech.modal_pre(&Cpu, 4, 1e-6, 2000, Preconditioner::Multigrid).unwrap();
        let info = r.info.clone().unwrap();
        assert!(what.starts_with("multigrid") && info.converged && info.iterations < 60, "{what}: {info:?}");
        for i in 0..4 {
            assert!((r.freqs[i] - direct.freqs[i]).abs() < 1e-7 * direct.freqs[i], "mode {i}: {} vs {}", r.freqs[i], direct.freqs[i]);
        }
        let (plain, _) = mech.modal_pre(&Cpu, 4, 1e-6, 300, Preconditioner::Jacobi).unwrap();
        assert!(!plain.info.unwrap().converged);
        // the same plate held nowhere: six motions without stiffness, then the modes
        let free = Mech::new(&model, &[], true).unwrap();
        let direct = free.modal(9, Some(1.0), None).unwrap();
        let (r, _) = free.modal_pre(&Cpu, 9, 1e-6, 2000, Preconditioner::Multigrid).unwrap();
        let info = r.info.clone().unwrap();
        assert!(info.converged && info.iterations < 100, "{info:?}");
        for i in 0..6 {
            assert!(r.freqs[i] < 1e-3 * direct.freqs[6], "rigid motion {i} at {} Hz", r.freqs[i]);
        }
        for i in 6..9 {
            assert!((r.freqs[i] - direct.freqs[i]).abs() < 1e-6 * direct.freqs[i], "mode {i}: {} vs {}", r.freqs[i], direct.freqs[i]);
        }
    }

    #[test]
    fn cantilever_eigenfrequencies() {
        // Euler-Bernoulli: f_n = (beta_n L)^2 / (2 pi L^2) sqrt(E I / (rho A))
        let (l, w, t, e, rho) = (200e-6, 10e-6, 2e-6, 160e9, 2320.0);
        let model = beam_model(l, w, t, [80, 2, 2], Material::isotropic("m", e, 0.0, rho));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let r = mech.modal(6, None, None).unwrap();
        let eb = |bl: f64, thick: f64, wide: f64| bl * bl / (2.0 * std::f64::consts::PI * l * l) * (e * (wide * thick.powi(3) / 12.0) / (rho * wide * thick)).sqrt();
        // out-of-plane modes 1 and 2, in-plane mode 1
        let f1 = eb(1.875104, t, w);
        let f2 = eb(4.694091, t, w);
        let f_lat = eb(1.875104, w, t);
        assert!((r.freqs[0] - f1).abs() < 0.005 * f1, "{} vs {f1}", r.freqs[0]);
        assert!(r.freqs.iter().any(|f| (f - f2).abs() < 0.01 * f2), "{:?} lacks {f2}", r.freqs);
        assert!(r.freqs.iter().any(|f| (f - f_lat).abs() < 0.01 * f_lat), "{:?} lacks {f_lat}", r.freqs);
        // the first mode moves along z: its effective mass is 61.3 % of the beam
        let mass = rho * l * w * t;
        assert!((r.effective_mass[0][2] / mass - 0.613).abs() < 0.01, "{}", r.effective_mass[0][2] / mass);
        // modes are mass-orthonormal
        let m0 = mech.m.apply_vec(&r.shapes[0]);
        assert!((crate::sparse::dot(&r.shapes[0], &m0) - 1.0).abs() < 1e-8);
        assert!(crate::sparse::dot(&r.shapes[1], &m0).abs() < 1e-8);
    }

    #[test]
    fn free_body_has_six_rigid_modes() {
        let model = beam_model(10e-6, 4e-6, 2e-6, [10, 4, 2], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[], true).unwrap();
        let r = mech.modal(8, None, None).unwrap();
        for i in 0..6 {
            assert!(r.freqs[i] < 1e-3 * r.freqs[6], "mode {i}: {} Hz", r.freqs[i]);
        }
        assert!(r.freqs[6] > 1e6);
    }

    #[test]
    fn free_thermal_expansion_is_stress_free() {
        let mat = Material::isotropic("m", 70e9, 0.33, 2700.0).with_thermal(237.0, 900.0, 23e-6);
        let model = beam_model(10.0, 2.0, 1.0, [5, 2, 2], mat);
        let fixed = [Fixed::along(face(0, 0.0), "x"), Fixed::along(face(1, 0.0), "y"), Fixed::along(face(2, 0.0), "z")];
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let f = mech.load_vector(&[Load::Thermal { delta_t: 100.0 }], None).unwrap();
        let r = mech.solve_static(&f, Solver::Direct).unwrap();
        let g = &model.grid;
        for n in 0..g.n_nodes() {
            let x = g.node_pos(n);
            for c in 0..3 {
                assert!((r.u[3 * n + c] - 23e-6 * 100.0 * x[c]).abs() < 1e-9);
            }
        }
        let dt = vec![100.0; g.n_elems()];
        for s in mech.stress(&r.u, Some(&dt), false) {
            assert!(s.iter().all(|v| v.abs() < 1e-3), "{s:?}");
        }
    }

    #[test]
    fn tension_stiffens_a_pinned_beam() {
        // pinned-pinned beam with axial stress sigma:
        // f = (pi / (2 L^2)) sqrt(E I / (rho A)) sqrt(1 + sigma A L^2 / (pi^2 E I))
        let (l, w, t, e, rho) = (200e-6, 4e-6, 2e-6, 160e9, 2320.0);
        let model = beam_model(l, w, t, [100, 1, 2], Material::isotropic("m", e, 0.0, rho));
        let g = &model.grid;
        // pins on the mid-plane lines at both ends; no motion along y
        let line = |x: f64| Region { min: Some([x, f64::NEG_INFINITY, t / 2.0]), max: Some([x, f64::INFINITY, t / 2.0]), material: None };
        let fixed = [Fixed::along(line(0.0), "xz"), Fixed::along(line(l), "z"), Fixed::along(Region::all(), "y")];
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let i = w * t.powi(3) / 12.0;
        let f0 = std::f64::consts::PI / (2.0 * l * l) * (e * i / (rho * w * t)).sqrt();
        let r0 = mech.modal(1, None, None).unwrap();
        assert!((r0.freqs[0] - f0).abs() < 0.005 * f0, "{} vs {f0}", r0.freqs[0]);
        let sigma = 50e6;
        let stress = vec![[sigma, 0.0, 0.0, 0.0, 0.0, 0.0]; g.n_elems()];
        let r1 = mech.modal(1, None, Some(&stress)).unwrap();
        let f1 = f0 * (1.0 + sigma * w * t * l * l / (std::f64::consts::PI.powi(2) * e * i)).sqrt();
        assert!((r1.freqs[0] - f1).abs() < 0.005 * f1, "{} vs {f1}", r1.freqs[0]);
        // compression beyond the Euler load: the mode becomes unstable
        let crit = std::f64::consts::PI.powi(2) * e * i / (l * l * w * t);
        let stress = vec![[-1.2 * crit, 0.0, 0.0, 0.0, 0.0, 0.0]; g.n_elems()];
        let r2 = mech.modal(1, None, Some(&stress)).unwrap();
        assert!(r2.lambda[0] < 0.0, "buckled beam should have a negative eigenvalue: {}", r2.lambda[0]);
    }

    #[test]
    fn single_precision_solves_a_stub_and_refuses_a_thin_beam() {
        use crate::device::single::Single;
        let (w, t, e, rho) = (10e-6, 2e-6, 160e9, 2320.0);
        // a stub 25 thicknesses long: single precision reaches the tolerance through refinement in double
        let model = beam_model(50e-6, w, t, [20, 2, 2], Material::isotropic("m", e, 0.0, rho));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f = mech.load_vector(&[Load::Force { region: face(0, 50e-6), force: [0.0, 0.0, 1e-7] }], None).unwrap();
        let direct = mech.solve_static(&f, Solver::Direct).unwrap();
        let cg = mech.solve_static_on(&Single, &f, 1e-10, 20000).unwrap();
        let scale = direct.u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let off = direct.u.iter().zip(&cg.u).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / scale;
        assert!(off < 1e-6, "the refined solution differs from the direct one by {off:.1e}");
        // a beam 100 thicknesses long is beyond single precision: the solve says so instead of iterating to the limit
        let model = beam_model(200e-6, w, t, [40, 2, 4], Material::isotropic("m", e, 0.0, rho));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f = mech.load_vector(&[Load::Force { region: face(0, 200e-6), force: [0.0, 0.0, 1e-9] }], None).unwrap();
        let err = mech.solve_static_pre(&Single, &f, 1e-9, 200_000, Preconditioner::Jacobi).err().expect("a thin beam in single precision").to_string();
        assert!(err.contains("single precision does not reach the tolerance"), "{err}");
        let spent: usize = err.split(" after ").nth(1).and_then(|s| s.split(' ').next()).and_then(|s| s.parse().ok()).expect("iterations in the message");
        assert!(spent < 20_000, "{err}");
        // With the multigrid cycle it is not: the device computes the cycle in single precision, the host
        // keeps the residual in double, and the beam is solved as on a device with doubles.
        let direct = mech.solve_static(&f, Solver::Direct).unwrap();
        let (mixed, what) = mech.solve_static_pre(&Single, &f, 1e-9, 500, Preconditioner::Multigrid).unwrap();
        let info = mixed.info.clone().unwrap();
        assert!(what.starts_with("multigrid") && info.converged && info.iterations < 100, "{what}: {info:?}");
        let scale = direct.u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let off = direct.u.iter().zip(&mixed.u).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / scale;
        assert!(off < 1e-5, "the solution in mixed precision differs from the direct one by {off:.1e}");
    }

    #[test]
    fn device_solvers_match_the_direct_ones() {
        use crate::device::Cpu;
        let (l, w, t, e, rho) = (40e-6, 8e-6, 4e-6, 160e9, 2320.0);
        let model = beam_model(l, w, t, [20, 4, 2], Material::isotropic("m", e, 0.22, rho));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f = mech.load_vector(&[Load::Force { region: face(0, l), force: [0.0, 1e-7, -1e-6] }], None).unwrap();
        let direct = mech.solve_static(&f, Solver::Direct).unwrap();
        let scale = direct.u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for pre in [Preconditioner::Jacobi, Preconditioner::Multigrid] {
            let (cg, what) = mech.solve_static_pre(&Cpu, &f, 1e-11, 20000, pre).unwrap();
            assert_eq!(what.starts_with("multigrid"), pre == Preconditioner::Multigrid, "{what}");
            for d in 0..f.len() {
                assert!((direct.u[d] - cg.u[d]).abs() < 1e-7 * scale, "{pre:?}");
            }
        }
        let modes = mech.modal(4, None, None).unwrap();
        let block = mech.modal_on(&Cpu, 4, 1e-7, 4000).unwrap();
        for i in 0..4 {
            assert!((modes.freqs[i] - block.freqs[i]).abs() < 1e-6 * modes.freqs[i], "mode {i}: {} vs {}", block.freqs[i], modes.freqs[i]);
        }
    }

    #[test]
    fn explicit_run_rings_at_the_first_mode() {
        use crate::device::{Cpu, Source, explicit, signal};
        // a short, stubby cantilever released from a step load oscillates about
        // its static deflection at its first eigenfrequency
        let (l, w, t, e, rho) = (20e-6, 4e-6, 4e-6, 160e9, 2320.0);
        let model = beam_model(l, w, t, [10, 2, 2], Material::isotropic("m", e, 0.0, rho));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f = mech.load_vector(&[Load::Force { region: face(0, l), force: [0.0, 0.0, 1e-6] }], None).unwrap();
        let f1 = mech.modal(1, None, None).unwrap().freqs[0];
        let stat = mech.solve_static(&f, Solver::Direct).unwrap();
        let tip = 3 * model.grid.node(model.grid.nn()[0] - 1, 1, 1) + 2;
        let mut run = mech.explicit(0.9, None, 0, None);
        run.steps = (3.0 / f1 / run.dt).ceil() as usize;
        run.sources = vec![Source { pattern: f.clone(), signal: signal::step(run.steps) }];
        run.probes = vec![tip];
        let r = explicit(&Cpu, &run).unwrap();
        let s = &r.probes[0];
        // undamped step response: mean = static deflection, peak = twice that
        let mean = s.iter().sum::<f64>() / s.len() as f64;
        let peak = s.iter().fold(0.0f64, |m, v| m.max(*v));
        assert!((mean - stat.u[tip]).abs() < 0.03 * stat.u[tip], "mean {mean} vs {}", stat.u[tip]);
        assert!((peak - 2.0 * stat.u[tip]).abs() < 0.05 * 2.0 * stat.u[tip], "peak {peak}");
        // period from the upward crossings of the static level
        let cross: Vec<f64> = (1..s.len()).filter(|i| s[i - 1] < stat.u[tip] && s[*i] >= stat.u[tip]).map(|i| i as f64 * run.dt).collect();
        let period = (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64;
        assert!((1.0 / period - f1).abs() < 0.02 * f1, "{} vs {f1}", 1.0 / period);
    }

    #[test]
    fn implicit_run_takes_steps_far_above_the_explicit_limit() {
        // a slender cantilever under a step load: forty steps per period of
        // its first mode, each some hundreds of times the explicit limit
        let (l, w, t, e, rho) = (100e-6, 4e-6, 2e-6, 160e9, 2320.0);
        let model = beam_model(l, w, t, [25, 1, 2], Material::isotropic("m", e, 0.0, rho));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f = mech.load_vector(&[Load::Force { region: face(0, l), force: [0.0, 0.0, 1e-7] }], None).unwrap();
        let f1 = mech.modal(1, None, None).unwrap().freqs[0];
        let stat = mech.solve_static(&f, Solver::Direct).unwrap();
        let tip = 3 * model.grid.node(model.grid.nn()[0] - 1, 0, 1) + 2;
        let dt = 1.0 / (40.0 * f1);
        assert!(dt > 100.0 * mech.stable_dt(), "{dt} against {}", mech.stable_dt());
        let steps = 400;
        let mut s = vec![];
        mech.implicit(&f, &vec![1.0; steps], dt, Damping::default(), &mut |_, u| s.push(u[tip])).unwrap();
        // undamped: the tip swings between zero and about twice the static deflection (the first
        // mode carries 97 % of it; the faster modes do not peak together with it), for ten periods
        let peak = |part: &[f64]| part.iter().fold(0.0f64, |m, v| m.max(*v));
        assert!((peak(&s[..40]) - 2.0 * stat.u[tip]).abs() < 0.04 * 2.0 * stat.u[tip], "{} against {}", peak(&s[..40]), 2.0 * stat.u[tip]);
        // the scheme adds no damping of its own: after ten periods the tip still swings over the full range
        let low = s[320..].iter().fold(f64::INFINITY, |m, v| m.min(*v));
        assert!(peak(&s[320..]) > 1.9 * stat.u[tip] && low < 0.1 * stat.u[tip], "{} {low} against {}", peak(&s[320..]), stat.u[tip]);
        let mean = s.iter().sum::<f64>() / s.len() as f64;
        assert!((mean - stat.u[tip]).abs() < 0.02 * stat.u[tip], "mean {mean} against {}", stat.u[tip]);
        let cross: Vec<f64> = (1..s.len()).filter(|i| s[i - 1] < stat.u[tip] && s[*i] >= stat.u[tip]).map(|i| (i as f64 - (s[i] - stat.u[tip]) / (s[i] - s[i - 1])) * dt).collect();
        let period = (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64;
        // the average-acceleration rule lengthens a period by (omega dt)^2 / 12: 0.2 % here
        assert!((1.0 / period - f1).abs() < 0.005 * f1, "{} vs {f1}", 1.0 / period);
        // with damping (a quarter of critical at the first mode) the tip settles on the static deflection
        let alpha = 2.0 * 0.25 * 2.0 * std::f64::consts::PI * f1;
        let mut d = vec![];
        mech.implicit(&f, &vec![1.0; steps], dt, Damping { alpha, beta: 0.0 }, &mut |_, u| d.push(u[tip])).unwrap();
        assert!((d[steps - 1] - stat.u[tip]).abs() < 1e-3 * stat.u[tip], "{} against {}", d[steps - 1], stat.u[tip]);
        // overshoot of a second-order system with that damping ratio
        let over = (peak(&d) - stat.u[tip]) / stat.u[tip];
        let expect = (-std::f64::consts::PI * 0.25 / (1.0f64 - 0.25 * 0.25).sqrt()).exp();
        assert!((over - expect).abs() < 0.03, "{over} against {expect}");
    }

    #[test]
    fn harmonic_response_peaks_at_the_resonance() {
        let (l, w, t, e, rho) = (100e-6, 4e-6, 2e-6, 160e9, 2320.0);
        let mut mat = Material::isotropic("m", e, 0.0, rho);
        mat.loss_factor = 1e-2;
        let model = beam_model(l, w, t, [25, 1, 1], mat);
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let modes = mech.modal(3, None, None).unwrap();
        let f0 = modes.freqs[0];
        let f = mech.load_vector(&[Load::Force { region: face(0, l), force: [0.0, 0.0, 1e-6] }], None).unwrap();
        let tip = model.grid.node(model.grid.nn()[0] - 1, 0, 0);
        let freqs = [1e-3 * f0, f0];
        let mut amp = [Complex64::new(0.0, 0.0); 2];
        mech.harmonic(&f, &freqs, Damping::default(), &mut |i, u| amp[i] = u[3 * tip + 2]).unwrap();
        // quality factor 1 / eta: resonant amplitude = Q x static, in quadrature
        let q = amp[1].norm() / amp[0].norm();
        assert!((q - 100.0).abs() < 3.0, "amplification {q}");
        assert!(amp[1].re.abs() < 0.05 * amp[1].norm());
        // modal superposition agrees
        let mut amp_m = [Complex64::new(0.0, 0.0); 2];
        modal_response(&modes, &f, &freqs, &[100.0; 3], &mut |i, u| amp_m[i] = u[3 * tip + 2]);
        assert!((amp_m[1].norm() - amp[1].norm()).abs() < 0.03 * amp[1].norm());
    }
}
