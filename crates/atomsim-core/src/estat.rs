//! Electrostatics: the potential between conductors, capacitance matrices,
//! electrostatic forces on the structure (Maxwell stress), and the moving
//! mesh of the air gap that couples them to the mechanics.

use crate::blockop::{BlockOp, SizeClasses, active_nodes, build_table, number_free, real_sizes};
use crate::element::{maxwell_forces, scalar_brick, scalar_hex};
use crate::linsolve::Direct;
use crate::material::EPS0;
use crate::model::{Model, Region};
use anyhow::{Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// An electrode: the nodes of a region held at one potential.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Terminal {
    pub name: String,
    pub region: Region,
    /// Potential (V) of a driven terminal.
    #[serde(default)]
    pub voltage: f64,
    /// An isolated conductor: its potential follows from zero net charge.
    #[serde(default)]
    pub floating: bool,
}

pub struct Estat<'m> {
    pub model: &'m Model,
    pub terminals: Vec<Terminal>,
    /// Elements of the electrostatic domain (dielectrics and empty space).
    pub domain: Vec<bool>,
    /// Isotropic absolute permittivity per element (0 outside the domain).
    pub eps: Vec<f64>,
    /// Nodes of the domain.
    pub active: Vec<bool>,
    /// Terminal of each node (-1: none).
    pub term: Vec<i32>,
    /// Operator on the undeformed grid.
    kop: BlockOp<f64>,
    classes: SizeClasses<f64>,
}

#[derive(Clone, Debug)]
pub struct EstatSolution {
    /// Potential (V) per node (0 outside the domain).
    pub phi: Vec<f64>,
    /// Potential of each terminal (the solved value for floating ones).
    pub volts: Vec<f64>,
    /// Charge (C) on each terminal.
    pub charges: Vec<f64>,
    /// Field energy (J).
    pub energy: f64,
}

impl<'m> Estat<'m> {
    /// `domain` limits the region where the field is solved (the whole grid
    /// when it has no box). Empty cells are vacuum.
    pub fn new(model: &'m Model, terminals: &[Terminal], domain: &Region) -> Result<Estat<'m>> {
        let grid = &model.grid;
        let bx = domain.aabb();
        let in_domain: Vec<bool> = (0..grid.n_elems()).map(|e| bx.contains(grid.elem_center(e), 0.0) && !model.material(e).is_some_and(|m| m.conductor && model.fill[e] >= 0.5)).collect();
        let eps: Vec<f64> = (0..grid.n_elems())
            .map(|e| {
                if !in_domain[e] {
                    return 0.0;
                }
                match model.material(e) {
                    Some(m) if !m.conductor => {
                        let er = (m.permittivity[0][0] + m.permittivity[1][1] + m.permittivity[2][2]) / 3.0;
                        let f = model.fill[e] as f64;
                        EPS0 * (f * er + (1.0 - f))
                    }
                    _ => EPS0,
                }
            })
            .collect();
        let classes = SizeClasses::new(&real_sizes(grid));
        // one unit-permittivity matrix per size class, scaled per element
        let (eidx, table) = build_table(grid, &classes, |e| if in_domain[e] { Some(0) } else { None }, |h, _| scalar_brick::<f64>(h, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]));
        if eidx.iter().all(|i| *i == 0) {
            bail!("the electrostatic domain is empty");
        }
        let kop = BlockOp { nn: grid.nn(), dr: 1, dc: 1, kron: false, eidx, escale: eps.clone(), table };
        let active = active_nodes(grid, &kop.eidx);
        let mut term = vec![-1i32; grid.n_nodes()];
        for (t, tm) in terminals.iter().enumerate() {
            let nodes = tm.region.nodes(model, Some(&active))?;
            if nodes.is_empty() {
                bail!("terminal {:?} selects no node of the electrostatic domain", tm.name);
            }
            for n in nodes {
                term[n] = t as i32;
            }
        }
        // every conductor surface in the domain needs a terminal
        for e in 0..grid.n_elems() {
            if let Some(m) = model.material(e) {
                if m.conductor && model.fill[e] >= 0.5 && bx.contains(grid.elem_center(e), 0.0) {
                    for n in grid.elem_nodes(e) {
                        if active[n] && term[n] < 0 {
                            bail!("conductor {:?} has surface nodes without a terminal: add a terminal that covers it (floating if it is isolated)", m.name);
                        }
                    }
                }
            }
        }
        if !term.iter().any(|t| *t >= 0) {
            bail!("electrostatics needs at least one terminal");
        }
        Ok(Estat { model, terminals: terminals.to_vec(), domain: in_domain, eps, active, term, kop, classes })
    }

    /// Positions of the eight nodes of element `e`, moved by the mesh
    /// displacement `disp` (lattice vector, 3 per node).
    #[inline]
    fn coords(&self, e: usize, disp: Option<&[f64]>) -> [[f64; 3]; 8] {
        let g = &self.model.grid;
        let mut x = [[0.0; 3]; 8];
        for (a, n) in g.elem_nodes(e).into_iter().enumerate() {
            x[a] = g.node_pos(n);
            if let Some(d) = disp {
                for i in 0..3 {
                    x[a][i] += d[3 * n + i];
                }
            }
        }
        x
    }

    /// The operator on the mesh moved by `disp`. Fails when an element is
    /// inverted (the gap has closed).
    fn operator(&self, disp: Option<&[f64]>) -> Result<BlockOp<f64>> {
        let Some(d) = disp else { return Ok(self.kop.clone()) };
        let g = &self.model.grid;
        let elems: Vec<usize> = (0..g.n_elems()).filter(|e| self.domain[*e]).collect();
        let mats: Vec<Option<[f64; 64]>> = elems
            .par_iter()
            .map(|&e| {
                let x = self.coords(e, Some(d));
                // positive Jacobian at the corners: the element is not inverted
                for a in 0..8usize {
                    let xi = [crate::element::sgn(a, 0), crate::element::sgn(a, 1), crate::element::sgn(a, 2)];
                    if crate::element::hex_shape(&x, xi).2 <= 0.0 {
                        return None;
                    }
                }
                Some(scalar_hex(&x, self.eps[e]))
            })
            .collect();
        let mut eidx = vec![0u32; g.n_elems()];
        let mut table = Vec::with_capacity(elems.len() * 64);
        for (q, (e, m)) in elems.iter().zip(mats).enumerate() {
            let Some(m) = m else { bail!("the gap has closed: an element of the air mesh is inverted") };
            table.extend_from_slice(&m);
            eidx[*e] = q as u32 + 1;
        }
        Ok(BlockOp { nn: g.nn(), dr: 1, dc: 1, kron: false, eidx, escale: vec![], table })
    }

    /// Solve with all driven terminals at their own voltages scaled by
    /// `scale` (floating terminals follow).
    pub fn solve(&self, scale: f64, disp: Option<&[f64]>) -> Result<EstatSolution> {
        let volts: Vec<f64> = self.terminals.iter().map(|t| t.voltage * scale).collect();
        self.solve_volts(&volts, disp)
    }

    /// Solve with the given potential per terminal (entries of floating
    /// terminals are ignored and solved for).
    pub fn solve_volts(&self, volts: &[f64], disp: Option<&[f64]>) -> Result<EstatSolution> {
        let op = self.operator(disp)?;
        let n = self.model.grid.n_nodes();
        let free: Vec<bool> = (0..n).map(|i| self.active[i] && self.term[i] < 0).collect();
        let (map, nfree) = number_free(&free);
        let fact = if nfree > 0 { Some(Direct::cholesky(&op.assemble(&map, &map, nfree, nfree))?) } else { None };
        let solve_for = |v: &[f64]| -> Vec<f64> {
            let mut phi = vec![0.0; n];
            for i in 0..n {
                if self.term[i] >= 0 {
                    phi[i] = v[self.term[i] as usize];
                }
            }
            if let Some(f) = &fact {
                let kp = op.apply_vec(&phi);
                let rhs: Vec<f64> = (0..n).filter(|i| free[*i]).map(|i| -kp[i]).collect();
                let x = f.solve(&rhs);
                let mut q = 0;
                for i in 0..n {
                    if free[i] {
                        phi[i] = x[q];
                        q += 1;
                    }
                }
            }
            phi
        };
        let charges_of = |phi: &[f64]| -> Vec<f64> {
            let kp = op.apply_vec(phi);
            let mut q = vec![0.0; self.terminals.len()];
            for i in 0..n {
                if self.term[i] >= 0 {
                    q[self.term[i] as usize] += kp[i];
                }
            }
            q
        };
        let nt = self.terminals.len();
        let mut v: Vec<f64> = (0..nt).map(|t| if self.terminals[t].floating { 0.0 } else { volts[t] }).collect();
        let mut phi = solve_for(&v);
        let floating: Vec<usize> = (0..nt).filter(|t| self.terminals[*t].floating).collect();
        if !floating.is_empty() {
            // superposition: charges of the floating terminals are linear in their potentials
            let q0 = charges_of(&phi);
            let nf = floating.len();
            let mut a = vec![0.0; nf * nf];
            let mut unit_phi = vec![];
            for (c, &t) in floating.iter().enumerate() {
                let mut unit = vec![0.0; nt];
                unit[t] = 1.0;
                let p = solve_for(&unit);
                let q = charges_of(&p);
                for (r, &tr) in floating.iter().enumerate() {
                    a[r * nf + c] = q[tr];
                }
                unit_phi.push(p);
            }
            let mut b: Vec<f64> = floating.iter().map(|t| -q0[*t]).collect();
            if !crate::scalar::dense_solve(&mut a, nf, &mut b, 1) {
                bail!("the floating terminals have no capacitance to the driven ones");
            }
            for (c, &t) in floating.iter().enumerate() {
                v[t] = b[c];
                crate::sparse::axpy(b[c], &unit_phi[c], &mut phi);
            }
        }
        let kp = op.apply_vec(&phi);
        let energy = 0.5 * crate::sparse::dot(&phi, &kp);
        let charges = charges_of(&phi);
        Ok(EstatSolution { phi, volts: v, charges, energy })
    }

    /// A voltage history on a model with ferroelectrics: at each step the
    /// driven terminals are at their voltages times `scales[step]`, and the
    /// polarization of every ferroelectric element follows its hysteresis
    /// loop from where the step before left it (from zero at the start, or
    /// from `start`, per element). The field equation, nonlinear in the
    /// potential, is solved by Newton's method with a line search. `visit`
    /// receives the step, the potential, the charge on each terminal and
    /// the polarization of each element along its axis.
    pub fn ferroelectric(&self, scales: &[f64], start: Option<&[f64]>, visit: &mut dyn FnMut(usize, &[f64], &[f64], &[f64])) -> Result<()> {
        let model = self.model;
        let g = &model.grid;
        let n = g.n_nodes();
        if self.terminals.iter().any(|t| t.floating) {
            bail!("the ferroelectric study takes driven terminals only");
        }
        // the ferroelectric elements, their axes and volumes
        let ferro: Vec<(usize, &crate::material::Ferroelectric, [f64; 3], f64)> =
            (0..g.n_elems()).filter(|e| self.domain[*e]).filter_map(|e| model.material(e).and_then(|m| m.ferroelectric.as_ref()).map(|f| (e, f, f.direction(), model.fill[e] as f64))).collect();
        if ferro.is_empty() {
            bail!("no material of the electrostatic domain is ferroelectric");
        }
        // slope operator: (axis . g_a)(axis . g_b) / V per element, scaled by dP/dE
        let key = |e: usize| model.material(e).filter(|m| self.domain[e] && m.ferroelectric.is_some()).map(|_| model.mat[e] as u32);
        let (sidx, stable) = build_table(g, &self.classes, key, |h, m| {
            let axis = model.materials[m as usize - 1].ferroelectric.as_ref().unwrap().direction();
            let ga: Vec<f64> = (0..8).map(|a| (0..3).map(|i| axis[i] * crate::element::area_vector(h, a)[i]).sum()).collect();
            let vol = h[0] * h[1] * h[2];
            (0..64).map(|q| ga[q / 8] * ga[q % 8] / vol).collect()
        });
        let free: Vec<bool> = (0..n).map(|i| self.active[i] && self.term[i] < 0).collect();
        let (map, nfree) = number_free(&free);
        let k = self.kop.assemble(&map, &map, nfree, nfree);
        // field along the axis, polarization and slope of each ferroelectric element for a potential
        let state = |phi: &[f64], before: &[f64]| -> Vec<(f64, f64)> {
            ferro
                .iter()
                .map(|(e, f, axis, _)| {
                    let h = g.elem_size(*e);
                    let mut field = 0.0;
                    for (a, nd) in g.elem_nodes(*e).into_iter().enumerate() {
                        let gr = crate::element::center_grad(h, a);
                        field -= phi[nd] * (axis[0] * gr[0] + axis[1] * gr[1] + axis[2] * gr[2]);
                    }
                    f.polarization(before[*e], field)
                })
                .collect()
        };
        // what is out of balance at each node: K phi - int grad N . axis P
        let residual = |phi: &[f64], pol: &[(f64, f64)]| -> Vec<f64> {
            let mut r = self.kop.apply_vec(phi);
            for ((e, _, axis, fill), (p, _)) in ferro.iter().zip(pol) {
                let h = g.elem_size(*e);
                for (a, nd) in g.elem_nodes(*e).into_iter().enumerate() {
                    let ga = crate::element::area_vector(h, a);
                    r[nd] -= fill * p * (axis[0] * ga[0] + axis[1] * ga[1] + axis[2] * ga[2]);
                }
            }
            r
        };
        let norm_free = |r: &[f64]| (0..n).filter(|i| free[*i]).map(|i| r[i] * r[i]).sum::<f64>().sqrt();
        let mut before = start.map_or(vec![0.0; g.n_elems()], |s| s.to_vec());
        let mut phi = vec![0.0; n];
        for (step, scale) in scales.iter().enumerate() {
            for i in 0..n {
                if self.term[i] >= 0 {
                    phi[i] = self.terminals[self.term[i] as usize].voltage * scale;
                }
            }
            let mut pol = state(&phi, &before);
            let mut r = residual(&phi, &pol);
            // the scale of the charges: those of the linear dielectric at these voltages, or of the polarization
            let size = (0..n).filter(|i| self.term[*i] >= 0).map(|i| r[i].abs()).fold(1e-300, f64::max).max(ferro.iter().map(|(e, f, _, _)| f.saturation * g.elem_volume(*e).powf(2.0 / 3.0)).fold(0.0, f64::max));
            if nfree > 0 {
                for round in 0..100 {
                    if norm_free(&r) <= 1e-10 * size {
                        break;
                    }
                    let mut slope = vec![0.0; g.n_elems()];
                    for ((e, _, _, fill), (_, dp)) in ferro.iter().zip(&pol) {
                        slope[*e] = fill * dp;
                    }
                    let sop = BlockOp { nn: g.nn(), dr: 1, dc: 1, kron: false, eidx: sidx.clone(), escale: slope, table: stable.clone() };
                    let a = k.add_scaled(1.0, &sop.assemble(&map, &map, nfree, nfree), 1.0);
                    let rhs: Vec<f64> = (0..n).filter(|i| free[*i]).map(|i| -r[i]).collect();
                    let x = Direct::cholesky(&a)?.solve(&rhs);
                    // the longest step that brings the balance closer
                    let r0 = norm_free(&r);
                    let mut length = 1.0;
                    loop {
                        let mut trial = phi.clone();
                        let mut q = 0;
                        for i in 0..n {
                            if free[i] {
                                trial[i] += length * x[q];
                                q += 1;
                            }
                        }
                        let tp = state(&trial, &before);
                        let tr = residual(&trial, &tp);
                        if norm_free(&tr) <= (1.0 - 1e-4 * length) * r0 || length < 1e-4 {
                            (phi, pol, r) = (trial, tp, tr);
                            break;
                        }
                        length *= 0.5;
                    }
                    if round == 99 {
                        bail!("step {step} of the ferroelectric study did not settle (charge out of balance by {:.2e} of its scale): take smaller voltage steps", norm_free(&r) / size);
                    }
                }
            }
            let mut charges = vec![0.0; self.terminals.len()];
            for i in 0..n {
                if self.term[i] >= 0 {
                    charges[self.term[i] as usize] += r[i];
                }
            }
            for ((e, _, _, _), (p, _)) in ferro.iter().zip(&pol) {
                before[*e] = *p;
            }
            visit(step, &phi, &charges, &before);
        }
        Ok(())
    }

    /// The Maxwell capacitance matrix (F) between the terminals: `C[i][j]`
    /// is the charge on terminal `i` for one volt on terminal `j` with the
    /// others grounded. Floating terminals are treated as driven here.
    pub fn capacitance(&self, disp: Option<&[f64]>) -> Result<Vec<Vec<f64>>> {
        let nt = self.terminals.len();
        let driven = Estat { terminals: self.terminals.iter().map(|t| Terminal { floating: false, ..t.clone() }).collect(), model: self.model, domain: self.domain.clone(), eps: self.eps.clone(), active: self.active.clone(), term: self.term.clone(), kop: self.kop.clone(), classes: self.classes.clone() };
        let mut c = vec![vec![0.0; nt]; nt];
        for j in 0..nt {
            let mut v = vec![0.0; nt];
            v[j] = 1.0;
            let s = driven.solve_volts(&v, disp)?;
            for i in 0..nt {
                c[i][j] = s.charges[i];
            }
        }
        Ok(c)
    }

    /// Electrostatic force on every node (lattice vector, 3 per node, N).
    pub fn forces(&self, phi: &[f64], disp: Option<&[f64]>) -> Vec<f64> {
        let g = &self.model.grid;
        let elems: Vec<usize> = (0..g.n_elems()).filter(|e| self.domain[*e]).collect();
        let per: Vec<[[f64; 3]; 8]> = elems
            .par_iter()
            .map(|&e| {
                let x = self.coords(e, disp);
                let nodes = g.elem_nodes(e);
                let mut p = [0.0; 8];
                for a in 0..8 {
                    p[a] = phi[nodes[a]];
                }
                maxwell_forces(&x, &p, self.eps[e])
            })
            .collect();
        let mut f = vec![0.0; g.n_nodes() * 3];
        for (e, fe) in elems.iter().zip(per) {
            for (a, n) in g.elem_nodes(*e).into_iter().enumerate() {
                for i in 0..3 {
                    f[3 * n + i] += fe[a][i];
                }
            }
        }
        f
    }

    /// Electric field (V/m) at the centre of every element of the domain.
    pub fn field(&self, phi: &[f64]) -> Vec<[f64; 3]> {
        let g = &self.model.grid;
        (0..g.n_elems())
            .into_par_iter()
            .map(|e| {
                let mut ef = [0.0; 3];
                if self.domain[e] {
                    let h = g.elem_size(e);
                    for (a, n) in g.elem_nodes(e).into_iter().enumerate() {
                        let gr = crate::element::center_grad(h, a);
                        for i in 0..3 {
                            ef[i] -= phi[n] * gr[i];
                        }
                    }
                }
                ef
            })
            .collect()
    }

    /// Extend the displacement `u` of the structure (lattice vector; nodes of
    /// the solid are marked in `solid_nodes`) smoothly into the air: each
    /// component solves Laplace's equation with the structure's motion as
    /// boundary values, sliding along the outer faces of the domain.
    pub fn mesh_displacement(&self, solid_nodes: &[bool], u: &[f64]) -> Result<Vec<f64>> {
        let g = &self.model.grid;
        let n = g.n_nodes();
        let [nx, ny, nz] = g.nn();
        let lap = BlockOp { escale: vec![], ..self.kop.clone() };
        let mut d = vec![0.0; 3 * n];
        for i in 0..n {
            if solid_nodes[i] {
                d[3 * i..3 * i + 3].copy_from_slice(&u[3 * i..3 * i + 3]);
            }
        }
        // nodes on the outer faces of the grid do not move normal to them
        let on_face = |i: usize, c: usize| -> bool {
            let ijk = g.node_ijk(i);
            ijk[c] == 0 || ijk[c] == [nx, ny, nz][c] - 1
        };
        for c in 0..3 {
            let free: Vec<bool> = (0..n).map(|i| self.active[i] && !solid_nodes[i] && !on_face(i, c)).collect();
            let (map, nfree) = number_free(&free);
            if nfree == 0 {
                continue;
            }
            let known: Vec<f64> = (0..n).map(|i| if free[i] { 0.0 } else { d[3 * i + c] }).collect();
            let kp = lap.apply_vec(&known);
            let rhs: Vec<f64> = (0..n).filter(|i| free[*i]).map(|i| -kp[i]).collect();
            if rhs.iter().all(|v| *v == 0.0) {
                continue;
            }
            let x = Direct::cholesky(&lap.assemble(&map, &map, nfree, nfree))?.solve(&rhs);
            let mut q = 0;
            for i in 0..n {
                if free[i] {
                    d[3 * i + c] = x[q];
                    q += 1;
                }
            }
        }
        Ok(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::material::Material;
    use crate::model::{Body, CellSize, GridSpec, ModelSpec};
    use std::collections::BTreeMap;

    /// Two plates that span the cross-section, with a gap (and optionally a
    /// dielectric slab on the lower plate).
    fn plates(gap: f64, slab: f64, cells: usize) -> Model {
        let (a, t) = (10e-6, 1e-6);
        let mut materials = BTreeMap::new();
        materials.insert("metal".to_string(), Material::isotropic("metal", 70e9, 0.3, 2700.0).with_conductivity(3.5e7));
        materials.insert("oxide".to_string(), Material::isotropic("oxide", 70e9, 0.17, 2200.0).with_permittivity(3.9));
        let mut bodies = vec![
            Body { shape: Shape::Box { min: [0.0, 0.0, 0.0], max: [a, a, t] }, material: "metal".into() },
            Body { shape: Shape::Box { min: [0.0, 0.0, t + gap], max: [a, a, 2.0 * t + gap] }, material: "metal".into() },
        ];
        if slab > 0.0 {
            bodies.push(Body { shape: Shape::Box { min: [0.0, 0.0, t], max: [a, a, t + slab] }, material: "oxide".into() });
        }
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [a, a, 2.0 * t + gap], cell: CellSize::PerAxis([a / 4.0, a / 4.0, gap / cells as f64]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap()
    }

    fn terminals(gap: f64) -> Vec<Terminal> {
        let t = 1e-6;
        vec![
            Terminal { name: "bottom".into(), region: Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, t]), voltage: 0.0, floating: false },
            Terminal { name: "top".into(), region: Region::boxed([-1.0, -1.0, t + gap], [1.0, 1.0, 1.0]), voltage: 10.0, floating: false },
        ]
    }

    #[test]
    fn parallel_plate_capacitance_and_force() {
        let gap = 2e-6;
        let model = plates(gap, 0.0, 4);
        let es = Estat::new(&model, &terminals(gap), &Region::all()).unwrap();
        let area = 100e-12;
        let c0 = EPS0 * area / gap;
        let c = es.capacitance(None).unwrap();
        assert!((c[1][1] - c0).abs() < 1e-9 * c0 && (c[0][1] + c0).abs() < 1e-9 * c0, "{c:?} vs {c0}");
        let s = es.solve(1.0, None).unwrap();
        assert!((s.energy - 0.5 * c0 * 100.0).abs() < 1e-9 * s.energy);
        assert!((s.charges[1] - c0 * 10.0).abs() < 1e-9 * c0 * 10.0);
        // force on the top plate: eps A V^2 / (2 g^2), towards the bottom plate
        let f = es.forces(&s.phi, None);
        let g = &model.grid;
        let fz_top: f64 = (0..g.n_nodes()).filter(|n| g.node_pos(*n)[2] > 1e-6 + 0.5 * gap).map(|n| f[3 * n + 2]).sum();
        let exact = 0.5 * EPS0 * area * 100.0 / (gap * gap);
        assert!((fz_top + exact).abs() < 1e-9 * exact, "{fz_top} vs {exact}");
        let field = es.field(&s.phi);
        let mid = g.elem(1, 1, g.ne()[2] / 2);
        assert!((field[mid][2] + 10.0 / gap).abs() < 1e-6 * 10.0 / gap);
    }

    #[test]
    fn dielectric_slab_in_series() {
        let (gap, slab) = (2e-6, 0.5e-6);
        let model = plates(gap, slab, 4);
        let es = Estat::new(&model, &terminals(gap), &Region::all()).unwrap();
        let c = es.capacitance(None).unwrap();
        let exact = EPS0 * 100e-12 / ((gap - slab) + slab / 3.9);
        assert!((c[1][1] - exact).abs() < 1e-9 * exact, "{} vs {exact}", c[1][1]);
    }

    #[test]
    fn floating_plate_divides_the_voltage() {
        // three plates: the middle one floats at the capacitive divider value
        let (a, t, g1, g2) = (10e-6, 1e-6, 1e-6, 3e-6);
        let mut materials = BTreeMap::new();
        materials.insert("metal".to_string(), Material::isotropic("metal", 70e9, 0.3, 2700.0).with_conductivity(3.5e7));
        let z = [0.0, t, t + g1, 2.0 * t + g1, 2.0 * t + g1 + g2, 3.0 * t + g1 + g2];
        let bodies = (0..3).map(|i| Body { shape: Shape::Box { min: [0.0, 0.0, z[2 * i]], max: [a, a, z[2 * i + 1]] }, material: "metal".into() }).collect();
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [a, a, z[5]], cell: CellSize::PerAxis([a / 2.0, a / 2.0, 0.5e-6]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let term = |name: &str, i: usize, v: f64, floating: bool| Terminal { name: name.into(), region: Region::boxed([-1.0, -1.0, z[2 * i]], [1.0, 1.0, z[2 * i + 1]]), voltage: v, floating };
        let es = Estat::new(&model, &[term("a", 0, 0.0, false), term("f", 1, 0.0, true), term("b", 2, 8.0, false)], &Region::all()).unwrap();
        let s = es.solve(1.0, None).unwrap();
        // series capacitors: V_f = V g1 / (g1 + g2)
        assert!((s.volts[1] - 8.0 * g1 / (g1 + g2)).abs() < 1e-9, "{}", s.volts[1]);
        assert!(s.charges[1].abs() < 1e-9 * s.charges[2].abs());
    }

    #[test]
    fn moving_mesh_follows_a_rigid_plate() {
        let gap = 2e-6;
        let model = plates(gap, 0.0, 4);
        let es = Estat::new(&model, &terminals(gap), &Region::all()).unwrap();
        let g = &model.grid;
        let solid: Vec<bool> = {
            let mut s = vec![false; g.n_nodes()];
            for e in 0..g.n_elems() {
                if model.is_solid(e) {
                    for n in g.elem_nodes(e) {
                        s[n] = true;
                    }
                }
            }
            s
        };
        // lower the top plate by 0.5 um
        let dz = -0.5e-6;
        let mut u = vec![0.0; 3 * g.n_nodes()];
        for n in 0..g.n_nodes() {
            if g.node_pos(n)[2] > 1e-6 + 0.5 * gap {
                u[3 * n + 2] = dz;
            }
        }
        let d = es.mesh_displacement(&solid, &u).unwrap();
        // the gap is compressed uniformly
        for n in 0..g.n_nodes() {
            let z = g.node_pos(n)[2];
            if z >= 1e-6 && z <= 1e-6 + gap {
                assert!((d[3 * n + 2] - dz * (z - 1e-6) / gap).abs() < 1e-12);
            }
        }
        let c = es.capacitance(Some(&d)).unwrap();
        let exact = EPS0 * 100e-12 / (gap + dz);
        assert!((c[1][1] - exact).abs() < 1e-9 * exact);
        // closing the gap entirely is reported
        for v in u.iter_mut() {
            *v *= 4.4;
        }
        let d = es.mesh_displacement(&solid, &u).unwrap();
        assert!(es.capacitance(Some(&d)).is_err());
    }
}
