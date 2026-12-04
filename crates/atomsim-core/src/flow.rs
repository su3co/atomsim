//! Flow of a viscous fluid through the channels of the model, slow enough
//! that its inertia does not count (Stokes flow: the regime of
//! microchannels, where the Reynolds number is far below one), the forces
//! it puts on the structure, and the structure's answer.
//!
//! Velocity and pressure live on the nodes of the fluid cells, both
//! trilinear, with the pressure stabilised by a term in its gradient
//! (Brezzi and Pitkaranta; Hughes, Franca and Balestra) so that the two fit
//! together. Walls are wherever a fluid cell meets anything that is not a
//! fluid, or the edge of the grid; openings are faces with a given
//! pressure.
//!
//! The force of the fluid on each wall node comes out of the same
//! equations (it is what the momentum balance lacks there) and goes on the
//! structure as a load. When the structure moves, the fluid mesh follows it
//! and the flow is solved again, to and fro until they agree.

use crate::blockop::{BlockOp, SizeClasses, build_table, number_free, real_sizes};
use crate::element::{gauss_points, hex_shape};
use crate::linsolve::Direct;
use crate::model::{FaceDir, Model, Region, face_center, neighbour};
use crate::sparse::bmat;
use anyhow::{Result, bail};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FlowBc {
    /// An opening: the pressure (Pa) on the faces of the fluid at the edge
    /// of the grid that face `face`.
    Pressure { region: Region, face: String, value: f64 },
    /// The velocity (m/s) of the fluid on the nodes of a region: a moving
    /// wall, an inlet with a given flow.
    Velocity { region: Region, value: [f64; 3] },
    /// A plane of symmetry at the edge of the grid: the fluid slides along
    /// the faces that face `face` and does not cross them.
    Slip { region: Region, face: String },
}

/// Element matrices of creeping flow on a hexahedron with corners `x` and
/// undeformed edge lengths `h`: `int grad N_a . grad N_b` (8 x 8),
/// `int d_i N_a N_b` (24 x 8) and the pressure stabilisation
/// `h_min^2 int grad N_a . grad N_b / 12` (8 x 8).
///
/// The stabilisation lets the pressure seep through the mesh like a flow
/// through a slit as high as the smallest edge of a cell. With the largest
/// edge in its place a cell stretched along a narrow channel would leak
/// more than the channel carries.
pub fn stokes_hex(x: &[[f64; 3]; 8], h: [f64; 3]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut lap, mut div, mut stab) = (vec![0.0; 64], vec![0.0; 192], vec![0.0; 64]);
    let small = h[0].min(h[1]).min(h[2]);
    for xi in gauss_points() {
        let (n, g, det) = hex_shape(x, xi);
        for a in 0..8 {
            for b in 0..8 {
                lap[a * 8 + b] += det * (g[a][0] * g[b][0] + g[a][1] * g[b][1] + g[a][2] * g[b][2]);
                stab[a * 8 + b] += det * small * small * (g[a][0] * g[b][0] + g[a][1] * g[b][1] + g[a][2] * g[b][2]) / 12.0;
                for i in 0..3 {
                    div[(3 * a + i) * 8 + b] += det * g[a][i] * n[b];
                }
            }
        }
    }
    (lap, div, stab)
}

/// The flow problem of a model.
pub struct Flow<'m> {
    pub model: &'m Model,
    /// Fluid cells.
    pub fluid: Vec<bool>,
    /// Nodes of the fluid.
    pub active: Vec<bool>,
    classes: SizeClasses<f64>,
}

/// The conditions of a flow on the nodes.
struct Conditions {
    vfree: Vec<bool>,
    pfree: Vec<bool>,
    vk: Vec<f64>,
    pk: Vec<f64>,
    /// Pull of the openings on the fluid (lattice vector).
    traction: Vec<f64>,
    /// Per opening: its nodes with a quarter of the outward area vector of each face they share.
    openings: Vec<Vec<(usize, [f64; 3])>>,
    /// Nodes held by a wall.
    on_wall: Vec<bool>,
}

/// Sound in a viscous, heat-conducting gas at one frequency.
#[derive(Clone, Debug)]
pub struct GasSolution {
    /// Velocity (lattice vector, 3 per node), pressure and temperature
    /// (per node): complex amplitudes.
    pub v: Vec<Complex64>,
    pub p: Vec<Complex64>,
    pub t: Vec<Complex64>,
    /// Volume velocity out of the fluid through each opening (m^3/s).
    pub rates: Vec<Complex64>,
}

/// A flow field.
#[derive(Clone, Debug)]
pub struct FlowSolution {
    /// Velocity (lattice vector, 3 per node) and pressure (per node).
    pub v: Vec<f64>,
    pub p: Vec<f64>,
    /// Volume flow out of the fluid through each opening (m^3/s), in the
    /// order of the pressure conditions.
    pub rates: Vec<f64>,
    /// Force of the fluid on each node that a wall holds (lattice vector,
    /// N): the walls of the structure, the edge of the grid, a moving lid.
    pub force: Vec<f64>,
}

impl<'m> Flow<'m> {
    pub fn new(model: &'m Model) -> Result<Flow<'m>> {
        let g = &model.grid;
        let fluid: Vec<bool> = (0..g.n_elems()).map(|e| model.material(e).is_some_and(|m| m.is_fluid())).collect();
        if !fluid.iter().any(|f| *f) {
            bail!("the model has no fluid (a material with a speed of sound and no stiffness)");
        }
        for e in (0..g.n_elems()).filter(|e| fluid[*e]) {
            if !(model.material(e).unwrap().viscosity > 0.0) {
                bail!("fluid {:?} needs a viscosity for a flow", model.material(e).unwrap().name);
            }
        }
        let mut active = vec![false; g.n_nodes()];
        for e in (0..g.n_elems()).filter(|e| fluid[*e]) {
            for n in g.elem_nodes(e) {
                active[n] = true;
            }
        }
        Ok(Flow { model, fluid, active, classes: SizeClasses::new(&real_sizes(g)) })
    }

    /// The three operators on the lattice (viscous, divergence, stabilisation
    /// with the viscosities in), on the grid moved by `disp`.
    fn operators(&self, disp: Option<&[f64]>) -> Result<(BlockOp<f64>, BlockOp<f64>, BlockOp<f64>, BlockOp<f64>)> {
        let model = self.model;
        let g = &model.grid;
        let nn = g.nn();
        let brick = |h: [f64; 3]| -> [[f64; 3]; 8] { std::array::from_fn(|a| [if a & 1 == 1 { h[0] } else { 0.0 }, if a & 2 == 2 { h[1] } else { 0.0 }, if a & 4 == 4 { h[2] } else { 0.0 }]) };
        let transpose = |t: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; t.len()];
            for q in 0..t.len() / 192 {
                for r in 0..24 {
                    for c in 0..8 {
                        out[q * 192 + c * 24 + r] = t[q * 192 + r * 8 + c];
                    }
                }
            }
            out
        };
        match disp {
            None => {
                let key = |e: usize| if self.fluid[e] { Some(model.mat[e] as u32) } else { None };
                let mu = |m: u32| model.materials[m as usize - 1].viscosity;
                let (eidx, lap) = build_table(g, &self.classes, key, |h, m| stokes_hex(&brick(h), h).0.iter().map(|v| v * mu(m)).collect());
                let (_, div) = build_table(g, &self.classes, key, |h, _| stokes_hex(&brick(h), h).1);
                let (_, stab) = build_table(g, &self.classes, key, |h, m| stokes_hex(&brick(h), h).2.iter().map(|v| v / mu(m)).collect());
                let divt = transpose(&div);
                Ok((
                    BlockOp { nn, dr: 3, dc: 3, kron: true, eidx: eidx.clone(), escale: vec![], table: lap },
                    BlockOp { nn, dr: 3, dc: 1, kron: false, eidx: eidx.clone(), escale: vec![], table: div },
                    BlockOp { nn, dr: 1, dc: 3, kron: false, eidx: eidx.clone(), escale: vec![], table: divt },
                    BlockOp { nn, dr: 1, dc: 1, kron: false, eidx, escale: vec![], table: stab },
                ))
            }
            Some(d) => {
                // every cell has its own shape
                let mut eidx = vec![0u32; g.n_elems()];
                let (mut lap, mut div, mut stab) = (vec![], vec![], vec![]);
                let mut q = 0u32;
                for e in (0..g.n_elems()).filter(|e| self.fluid[*e]) {
                    let nodes = g.elem_nodes(e);
                    let x: [[f64; 3]; 8] = std::array::from_fn(|a| {
                        let p = g.node_pos(nodes[a]);
                        [p[0] + d[3 * nodes[a]], p[1] + d[3 * nodes[a] + 1], p[2] + d[3 * nodes[a] + 2]]
                    });
                    for a in 0..8usize {
                        let xi = [crate::element::sgn(a, 0), crate::element::sgn(a, 1), crate::element::sgn(a, 2)];
                        if hex_shape(&x, xi).2 <= 0.0 {
                            bail!("the channel has closed: a cell of the fluid is turned inside out");
                        }
                    }
                    let mu = model.material(e).unwrap().viscosity;
                    let (l, dv, s) = stokes_hex(&x, g.elem_size(e));
                    lap.extend(l.iter().map(|v| v * mu));
                    div.extend(dv);
                    stab.extend(s.iter().map(|v| v / mu));
                    q += 1;
                    eidx[e] = q;
                }
                let divt = transpose(&div);
                Ok((
                    BlockOp { nn, dr: 3, dc: 3, kron: true, eidx: eidx.clone(), escale: vec![], table: lap },
                    BlockOp { nn, dr: 3, dc: 1, kron: false, eidx: eidx.clone(), escale: vec![], table: div },
                    BlockOp { nn, dr: 1, dc: 3, kron: false, eidx: eidx.clone(), escale: vec![], table: divt },
                    BlockOp { nn, dr: 1, dc: 1, kron: false, eidx, escale: vec![], table: stab },
                ))
            }
        }
    }

    /// What the conditions `bcs` say about every node: which velocities and
    /// pressures are unknowns, the known values, the pull of the openings.
    fn conditions(&self, bcs: &[FlowBc], disp: Option<&[f64]>) -> Result<Conditions> {
        let model = self.model;
        let g = &model.grid;
        let n = g.n_nodes();
        let nn = g.nn();
        // which velocity components are unknowns, and the known values
        let mut vfree = vec![false; 3 * n];
        let mut pfree = self.active.clone();
        let (mut vk, mut pk) = (vec![0.0; 3 * n], vec![0.0; n]);
        let mut traction = vec![0.0; 3 * n];
        // open and sliding faces at the edge of the grid, per node and direction
        let (mut open, mut slide) = (vec![[false; 6]; n], vec![[false; 6]; n]);
        let outer_faces = |region: &Region, face: &str| -> Result<Vec<(usize, FaceDir)>> {
            let dir = FaceDir::parse(face)?;
            let bx = region.aabb();
            let out: Vec<(usize, FaceDir)> = (0..g.n_elems()).filter(|&e| self.fluid[e] && neighbour(g, e, dir).is_none() && bx.contains(face_center(g, e, dir), g.tol())).map(|e| (e, dir)).collect();
            if out.is_empty() {
                bail!("a flow condition finds no {face} face of the fluid at the edge of the grid in its region");
            }
            Ok(out)
        };
        let side = |d: FaceDir| 2 * d.axis + d.plus as usize;
        // the area of a face as a vector along its outward normal, on the moved grid
        let area_vector = |e: usize, dir: FaceDir| -> [f64; 3] {
            let nodes = g.elem_nodes(e);
            let at = |a: usize| -> [f64; 3] {
                let p = g.node_pos(nodes[a]);
                match disp {
                    Some(d) => [p[0] + d[3 * nodes[a]], p[1] + d[3 * nodes[a] + 1], p[2] + d[3 * nodes[a] + 2]],
                    None => p,
                }
            };
            // half the cross product of the diagonals; the four face nodes in the order of their two bits
            let l = dir.local_nodes();
            let (p0, p1, p2, p3) = (at(l[0]), at(l[1]), at(l[2]), at(l[3]));
            let (d1, d2) = ([p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]], [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]]);
            let c = [0.5 * (d1[1] * d2[2] - d1[2] * d2[1]), 0.5 * (d1[2] * d2[0] - d1[0] * d2[2]), 0.5 * (d1[0] * d2[1] - d1[1] * d2[0])];
            let out = if dir.plus { 1.0 } else { -1.0 };
            if c[dir.axis] * out < 0.0 { [-c[0], -c[1], -c[2]] } else { c }
        };
        let mut openings: Vec<Vec<(usize, FaceDir)>> = vec![];
        for bc in bcs {
            match bc {
                FlowBc::Pressure { region, face, value } => {
                    let faces = outer_faces(region, face)?;
                    for (e, dir) in &faces {
                        let nodes = g.elem_nodes(*e);
                        let area = area_vector(*e, *dir);
                        for a in dir.local_nodes() {
                            open[nodes[a]][side(*dir)] = true;
                            pfree[nodes[a]] = false;
                            pk[nodes[a]] = *value;
                            // the opening pushes on the fluid with -p n
                            for c in 0..3 {
                                traction[3 * nodes[a] + c] -= value * area[c] * 0.25;
                            }
                        }
                    }
                    openings.push(faces);
                }
                FlowBc::Slip { region, face } => {
                    for (e, dir) in outer_faces(region, face)? {
                        let nodes = g.elem_nodes(e);
                        for a in dir.local_nodes() {
                            slide[nodes[a]][side(dir)] = true;
                        }
                    }
                }
                FlowBc::Velocity { .. } => {}
            }
        }
        // a node of the fluid moves freely unless a wall holds it
        let mut touches_wall = vec![false; n];
        for e in (0..g.n_elems()).filter(|e| !self.fluid[*e]) {
            for nd in g.elem_nodes(e) {
                touches_wall[nd] = true;
            }
        }
        for i in (0..n).filter(|i| self.active[*i]) {
            let ijk = g.node_ijk(i);
            let mut held = [touches_wall[i]; 3];
            for c in 0..3 {
                for (plus, at_edge) in [(false, ijk[c] == 0), (true, ijk[c] + 1 == nn[c])] {
                    if !at_edge {
                        continue;
                    }
                    let s = 2 * c + plus as usize;
                    if open[i][s] {
                        continue;
                    }
                    if slide[i][s] {
                        held[c] = true;
                    } else {
                        // the edge of the grid is a wall
                        held = [true; 3];
                    }
                }
            }
            for c in 0..3 {
                vfree[3 * i + c] = !held[c];
            }
        }
        for bc in bcs {
            if let FlowBc::Velocity { region, value } = bc {
                let nodes = region.nodes(model, Some(&self.active))?;
                if nodes.is_empty() {
                    bail!("a velocity condition selects no node of the fluid");
                }
                for i in nodes {
                    for c in 0..3 {
                        vfree[3 * i + c] = false;
                        vk[3 * i + c] = value[c];
                    }
                }
            }
        }
        // nodes on a wall of any kind: where the velocity is held in all directions
        let on_wall: Vec<bool> = (0..n).map(|i| self.active[i] && (0..3).all(|c| !vfree[3 * i + c])).collect();
        let openings = openings.iter().map(|faces| faces.iter().flat_map(|(e, dir)| {
            let nodes = g.elem_nodes(*e);
            let area = area_vector(*e, *dir);
            dir.local_nodes().map(|a| (nodes[a], [0.25 * area[0], 0.25 * area[1], 0.25 * area[2]]))
        }).collect()).collect();
        Ok(Conditions { vfree, pfree, vk, pk, traction, openings, on_wall })
    }

    /// The flow under the conditions `bcs`, on the grid moved by `disp`
    /// (lattice vector, 3 per node) when given.
    pub fn solve(&self, bcs: &[FlowBc], disp: Option<&[f64]>) -> Result<FlowSolution> {
        let n = self.model.grid.n_nodes();
        let Conditions { vfree, mut pfree, vk, pk, traction, openings, .. } = self.conditions(bcs, disp)?;
        // a closed fluid has its pressure up to a constant: hold one node
        if openings.is_empty() {
            if let Some(i) = (0..n).find(|i| pfree[*i]) {
                pfree[i] = false;
            }
        }
        let (lap, div, divt, stab) = self.operators(disp)?;
        let (vmap, nv) = number_free(&vfree);
        let (pmap, np) = number_free(&pfree);
        if nv == 0 {
            bail!("every node of the fluid is held by a wall: refine the grid across the channel");
        }
        // momentum: lap v - div p = traction; continuity: div^T v + stab p = 0
        let avv = lap.assemble(&vmap, &vmap, nv, nv);
        let avp = div.assemble(&vmap, &pmap, nv, np).scaled(-1.0);
        let apv = divt.assemble(&pmap, &vmap, np, nv);
        let app = stab.assemble(&pmap, &pmap, np, np);
        let a = bmat(&[vec![Some(&avv), Some(&avp)], vec![Some(&apv), Some(&app)]], &[nv, np], &[nv, np]);
        let (lv, dp) = (lap.apply_vec(&vk), div.apply_vec(&pk));
        let (dv, sp) = (divt.apply_vec(&vk), stab.apply_vec(&pk));
        let mut rhs: Vec<f64> = (0..3 * n).filter(|d| vfree[*d]).map(|d| traction[d] - lv[d] + dp[d]).collect();
        rhs.extend((0..n).filter(|i| pfree[*i]).map(|i| -dv[i] - sp[i]));
        let x = Direct::lu_scaled(&a)?.solve(&rhs);
        let (mut v, mut p) = (vk, pk);
        let mut at = 0;
        for d in 0..3 * n {
            if vfree[d] {
                v[d] = x[at];
                at += 1;
            }
        }
        for i in 0..n {
            if pfree[i] {
                p[i] = x[at];
                at += 1;
            }
        }
        // what the momentum balance lacks at the held nodes is the force of the wall on the fluid
        let (lv, dp) = (lap.apply_vec(&v), div.apply_vec(&p));
        let force: Vec<f64> = (0..3 * n).map(|d| if self.active[d / 3] && !vfree[d] { -(lv[d] - dp[d] - traction[d]) } else { 0.0 }).collect();
        // flow out of each opening
        let rates = openings.iter().map(|quarters| quarters.iter().map(|(node, a)| v[3 * node] * a[0] + v[3 * node + 1] * a[1] + v[3 * node + 2] * a[2]).sum()).collect();
        Ok(FlowSolution { v, p, rates, force })
    }

    /// Sound in the gas of the model with its viscosity and heat conduction
    /// in full: the linearised Navier-Stokes equations at each frequency
    /// (Hz), for the velocity, the pressure and the temperature. Walls hold
    /// the gas still and at their own temperature, so that the viscous and
    /// thermal boundary layers form on them as they do, in any shape of
    /// cavity: where the layers fill a narrow gap, and where they are thin.
    ///
    /// The conditions are those of the flow: `Pressure` is the sound
    /// pressure at an opening, `Velocity` the motion of a wall (a piston),
    /// `Slip` a plane of symmetry. The grid must resolve the boundary
    /// layers where they matter.
    pub fn thermoviscous(&self, bcs: &[FlowBc], freqs: &[f64]) -> Result<Vec<GasSolution>> {
        use crate::element::{advect_brick, mass_brick, scalar_brick};
        let model = self.model;
        let g = &model.grid;
        let n = g.n_nodes();
        let nn = g.nn();
        let Conditions { vfree, pfree, vk, pk, traction, openings, on_wall } = self.conditions(bcs, None)?;
        // the walls keep their temperature
        let tfree: Vec<bool> = (0..n).map(|i| self.active[i] && !on_wall[i]).collect();
        let (vmap, nv) = number_free(&vfree);
        let (pmap, np) = number_free(&pfree);
        let (tmap, nt) = number_free(&tfree);
        for m in model.materials.iter().filter(|m| m.is_fluid()) {
            if !(m.thermal_conductivity > 0.0 && m.heat_capacity > 0.0 && m.heat_ratio > 1.0) {
                bail!("sound with viscosity and heat conduction needs the thermal conductivity, the heat capacity and the ratio of specific heats of {:?}", m.name);
            }
        }
        let key = |e: usize| if self.fluid[e] { Some(model.mat[e] as u32) } else { None };
        let unit = |i: usize| -> [[f64; 3]; 3] {
            let mut t = [[0.0; 3]; 3];
            t[i][i] = 1.0;
            t
        };
        let axis = |i: usize| -> [f64; 3] { std::array::from_fn(|k| if k == i { 1.0 } else { 0.0 }) };
        let zero = Complex64::new(0.0, 0.0);
        let complex = |v: &[f64]| -> Vec<Complex64> { v.iter().map(|x| Complex64::new(*x, 0.0)).collect() };
        let (vkc, pkc) = (complex(&vk), complex(&pk));
        let mut out = vec![];
        for fr in freqs {
            let w = 2.0 * std::f64::consts::PI * fr;
            if !(w > 0.0) {
                bail!("sound needs a positive frequency");
            }
            let iw = Complex64::new(0.0, w);
            // gas constants and the stabilisation: h^2 / 12 over mu + i w rho h^2 / 12, with the smallest edge of the cell
            let gas = |m: u32| {
                let mat = &model.materials[m as usize - 1];
                let (rho, c0, gamma) = (mat.density, mat.sound_speed.unwrap(), mat.heat_ratio);
                let p0 = rho * c0 * c0 / gamma;
                // the temperature of an ideal gas with these constants
                let t0 = p0 * gamma / (rho * mat.heat_capacity * (gamma - 1.0));
                (rho, mat.viscosity, p0, t0, mat.heat_capacity, mat.thermal_conductivity)
            };
            let tau = |h: f64, rho: f64, mu: f64| (h * h / 12.0) / (mu + iw * rho * h * h / 12.0);
            // momentum: (i w rho M + mu L) on each component and (mu / 3) grad div between them
            let (eidx, avv) = build_table(g, &self.classes, key, |h, m| {
                let (rho, mu, ..) = gas(m);
                let (mass, lap) = (mass_brick::<f64>(h), scalar_brick::<f64>(h, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]));
                let mut t = vec![zero; 576];
                for a in 0..8 {
                    for b in 0..8 {
                        for i in 0..3 {
                            t[(3 * a + i) * 24 + 3 * b + i] += iw * rho * mass[a * 8 + b] + mu * lap[a * 8 + b];
                        }
                    }
                }
                for i in 0..3 {
                    for j in 0..3 {
                        // int d_i N_a d_j N_b
                        let mut pick = [[0.0; 3]; 3];
                        pick[i][j] = 1.0;
                        let gd = scalar_brick::<f64>(h, &pick);
                        for a in 0..8 {
                            for b in 0..8 {
                                t[(3 * a + i) * 24 + 3 * b + j] += mu / 3.0 * gd[a * 8 + b];
                            }
                        }
                    }
                }
                t
            });
            let brick = |h: [f64; 3]| -> [[f64; 3]; 8] { std::array::from_fn(|a| [if a & 1 == 1 { h[0] } else { 0.0 }, if a & 2 == 2 { h[1] } else { 0.0 }, if a & 4 == 4 { h[2] } else { 0.0 }]) };
            let (_, avp) = build_table(g, &self.classes, key, |h, _| stokes_hex(&brick(h), h).1.iter().map(|v| Complex64::new(-v, 0.0)).collect());
            // continuity, tested with q: div v + i w (p / p0 - T / T0) + sum_i tau_i d_i q (d_i p + i w rho v_i)
            let (_, apv) = build_table(g, &self.classes, key, |h, m| {
                let (rho, mu, ..) = gas(m);
                let div = stokes_hex(&brick(h), h).1;
                let mut t = vec![zero; 192];
                for i in 0..3 {
                    // int d_i N_a N_b: the transpose of the advection along axis i
                    let adv = advect_brick::<f64>(h, axis(i));
                    for a in 0..8 {
                        for b in 0..8 {
                            t[a * 24 + 3 * b + i] += div[(3 * b + i) * 8 + a] + tau(h[0].min(h[1]).min(h[2]), rho, mu) * iw * rho * adv[b * 8 + a];
                        }
                    }
                }
                t
            });
            let (_, app) = build_table(g, &self.classes, key, |h, m| {
                let (rho, mu, p0, ..) = gas(m);
                let mass = mass_brick::<f64>(h);
                let mut t: Vec<Complex64> = mass.iter().map(|v| iw / p0 * *v).collect();
                for i in 0..3 {
                    for (x, y) in t.iter_mut().zip(scalar_brick::<f64>(h, &unit(i))) {
                        *x += tau(h[0].min(h[1]).min(h[2]), rho, mu) * y;
                    }
                }
                t
            });
            let (_, apt) = build_table(g, &self.classes, key, |h, m| mass_brick::<f64>(h).iter().map(|v| -iw / gas(m).3 * *v).collect());
            // heat: i w rho cp T - kappa lap T = i w p
            let (_, atp) = build_table(g, &self.classes, key, |h, _| mass_brick::<f64>(h).iter().map(|v| -iw * *v).collect());
            let (_, att) = build_table(g, &self.classes, key, |h, m| {
                let (rho, _, _, _, cp, kappa) = gas(m);
                let lap = scalar_brick::<f64>(h, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                mass_brick::<f64>(h).iter().zip(lap).map(|(mm, l)| iw * rho * cp * *mm + kappa * l).collect()
            });
            let op = |dr: usize, dc: usize, table: Vec<Complex64>| BlockOp { nn, dr, dc, kron: false, eidx: eidx.clone(), escale: vec![], table };
            let (ovv, ovp, opv, opp, opt, otp, ott) = (op(3, 3, avv), op(3, 1, avp), op(1, 3, apv), op(1, 1, app), op(1, 1, apt), op(1, 1, atp), op(1, 1, att));
            let a = bmat(
                &[
                    vec![Some(&ovv.assemble(&vmap, &vmap, nv, nv)), Some(&ovp.assemble(&vmap, &pmap, nv, np)), None],
                    vec![Some(&opv.assemble(&pmap, &vmap, np, nv)), Some(&opp.assemble(&pmap, &pmap, np, np)), Some(&opt.assemble(&pmap, &tmap, np, nt))],
                    vec![None, Some(&otp.assemble(&tmap, &pmap, nt, np)), Some(&ott.assemble(&tmap, &tmap, nt, nt))],
                ],
                &[nv, np, nt],
                &[nv, np, nt],
            );
            // what the known velocities and pressures put on the right
            let (kv_v, kv_p) = (ovv.apply_vec(&vkc), ovp.apply_vec(&pkc));
            let (kp_v, kp_p) = (opv.apply_vec(&vkc), opp.apply_vec(&pkc));
            let kt_p = otp.apply_vec(&pkc);
            let mut rhs: Vec<Complex64> = (0..3 * n).filter(|d| vfree[*d]).map(|d| Complex64::new(traction[d], 0.0) - kv_v[d] - kv_p[d]).collect();
            rhs.extend((0..n).filter(|i| pfree[*i]).map(|i| -kp_v[i] - kp_p[i]));
            rhs.extend((0..n).filter(|i| tfree[*i]).map(|i| -kt_p[i]));
            let x = Direct::lu_scaled(&a).map_err(|e| anyhow::anyhow!("frequency {fr} Hz: {e}"))?.solve(&rhs);
            let (mut v, mut p, mut t) = (vkc.clone(), pkc.clone(), vec![zero; n]);
            let mut at = 0;
            for d in 0..3 * n {
                if vfree[d] {
                    v[d] = x[at];
                    at += 1;
                }
            }
            for i in 0..n {
                if pfree[i] {
                    p[i] = x[at];
                    at += 1;
                }
            }
            for i in 0..n {
                if tfree[i] {
                    t[i] = x[at];
                    at += 1;
                }
            }
            let rates = openings.iter().map(|quarters| quarters.iter().map(|(node, a)| v[3 * node] * a[0] + v[3 * node + 1] * a[1] + v[3 * node + 2] * a[2]).sum()).collect();
            out.push(GasSolution { v, p, t, rates });
        }
        Ok(out)
    }

    /// Carry the displacement `u` of the structure (lattice vector) smoothly
    /// into the fluid: each component solves Laplace's equation over the
    /// fluid cells with the motion of the walls as its boundary values, and
    /// slides along the edge of the grid.
    pub fn mesh_displacement(&self, u: &[f64]) -> Result<Vec<f64>> {
        let model = self.model;
        let g = &model.grid;
        let n = g.n_nodes();
        let nn = g.nn();
        let brick = |h: [f64; 3]| -> [[f64; 3]; 8] { std::array::from_fn(|a| [if a & 1 == 1 { h[0] } else { 0.0 }, if a & 2 == 2 { h[1] } else { 0.0 }, if a & 4 == 4 { h[2] } else { 0.0 }]) };
        let (eidx, table) = build_table(g, &self.classes, |e| if self.fluid[e] { Some(0) } else { None }, |h, _| stokes_hex(&brick(h), h).0);
        let lap = BlockOp { nn, dr: 1, dc: 1, kron: false, eidx, escale: vec![], table };
        let mut wall = vec![false; n];
        for e in (0..g.n_elems()).filter(|e| !self.fluid[*e]) {
            for nd in g.elem_nodes(e) {
                wall[nd] = true;
            }
        }
        let mut d = vec![0.0; 3 * n];
        for i in (0..n).filter(|i| wall[*i]) {
            d[3 * i..3 * i + 3].copy_from_slice(&u[3 * i..3 * i + 3]);
        }
        for c in 0..3 {
            let free: Vec<bool> = (0..n).map(|i| self.active[i] && !wall[i] && g.node_ijk(i)[c] != 0 && g.node_ijk(i)[c] + 1 != nn[c]).collect();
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

    /// The flow and the structure together: the forces of the flow deform
    /// the structure (`mech`, with the extra load `f_mech`), and with
    /// `two_way` the deformed channel changes the flow, to and fro until the
    /// displacement settles. Returns the flow, the displacement and the
    /// number of rounds.
    pub fn with_structure(&self, mech: &crate::mech::Mech, bcs: &[FlowBc], f_mech: Option<&[f64]>, two_way: bool) -> Result<(FlowSolution, Vec<f64>, usize)> {
        let solver = mech.factorised()?;
        let n3 = mech.n_lattice();
        let load = |flow: &FlowSolution| -> Vec<f64> { (0..n3).map(|d| if mech.active[d / 3] { flow.force[d] } else { 0.0 } + f_mech.map_or(0.0, |f| f[d])).collect() };
        let mut flow = self.solve(bcs, None)?;
        let mut u = solver.solve(&load(&flow));
        if !two_way {
            return Ok((flow, u, 1));
        }
        let mut last: Option<Vec<f64>> = None;
        let mut relax = 1.0f64;
        for round in 2..=200 {
            flow = self.solve(bcs, Some(&self.mesh_displacement(&u)?))?;
            let un = solver.solve(&load(&flow));
            let r: Vec<f64> = (0..n3).map(|d| un[d] - u[d]).collect();
            let (rn, size) = (crate::sparse::norm(&r), crate::sparse::norm(&un));
            if rn <= 1e-9 * size.max(1e-300) {
                return Ok((flow, un, round));
            }
            // Aitken's relaxation
            if let Some(p) = &last {
                let dr: Vec<f64> = (0..n3).map(|d| r[d] - p[d]).collect();
                let den = crate::sparse::dot(&dr, &dr);
                if den > 0.0 {
                    relax = (-relax * crate::sparse::dot(p, &dr) / den).clamp(0.05, 1.0);
                }
            }
            for d in 0..n3 {
                u[d] += relax * r[d];
            }
            last = Some(r);
        }
        bail!("the flow and the structure did not settle together in 200 rounds")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::material::{Material, library};
    use crate::mech::{Fixed, Mech};
    use crate::model::{Body, CellSize, GridSpec, ModelSpec};
    use std::collections::BTreeMap;

    fn plane(axis: usize, v: f64) -> Region {
        let (mut min, mut max) = ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
        min[axis] = v;
        max[axis] = v;
        Region { min: Some(min), max: Some(max), material: None }
    }

    /// A slit along x between two walls `gap` apart in z, one cell thick in y.
    fn slit(length: f64, gap: f64, nx: usize, nz: usize, wall: f64) -> Model {
        let mut materials = BTreeMap::new();
        materials.insert("water".to_string(), library("water").unwrap());
        materials.insert("wall".to_string(), Material::isotropic("wall", 160e9, 0.0, 2320.0));
        let w = gap;
        let mut bodies = vec![Body { shape: Shape::Box { min: [0.0, 0.0, 0.0], max: [length, w, gap] }, material: "water".into() }];
        let mut top = gap;
        if wall > 0.0 {
            bodies.push(Body { shape: Shape::Box { min: [0.0, 0.0, gap], max: [length, w, gap + wall] }, material: "wall".into() });
            top += wall;
        }
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [length, w, top], cell: CellSize::PerAxis([length / nx as f64, w, gap / nz as f64]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap()
    }

    fn sides() -> Vec<FlowBc> {
        vec![FlowBc::Slip { region: Region::all(), face: "y-".into() }, FlowBc::Slip { region: Region::all(), face: "y+".into() }]
    }

    #[test]
    fn flow_between_two_plates() {
        // Poiseuille: a pressure drop dp over the length L drives h^3 w dp / (12 mu L) through a slit of height h
        let (length, gap, dp, mu) = (100e-6, 10e-6, 1000.0, 1.0e-3);
        let model = slit(length, gap, 10, 16, 0.0);
        let flow = Flow::new(&model).unwrap();
        let mut bcs = sides();
        bcs.push(FlowBc::Pressure { region: Region::all(), face: "x-".into(), value: dp });
        bcs.push(FlowBc::Pressure { region: Region::all(), face: "x+".into(), value: 0.0 });
        let s = flow.solve(&bcs, None).unwrap();
        let want = gap.powi(3) * gap * dp / (12.0 * mu * length);
        assert!((s.rates[1] - want).abs() < 5e-3 * want && (s.rates[0] + s.rates[1]).abs() < 1e-9 * want, "{:?} vs {want}", s.rates);
        // the profile is a parabola, h^2 dp / (8 mu L) in the middle, and the pressure falls evenly
        let g = &model.grid;
        let mid = g.node(5, 0, 8);
        assert!((s.v[3 * mid] - gap * gap * dp / (8.0 * mu * length)).abs() < 5e-3 * s.v[3 * mid], "{}", s.v[3 * mid]);
        assert!((s.p[mid] - 0.5 * dp).abs() < 1e-6 * dp && s.v[3 * mid + 2].abs() < 1e-9 * s.v[3 * mid]);
        // each wall is dragged along by half the pressure force, h w dp / 2, and pushed by the pressure, (dp / 2) L w
        let drag: f64 = (0..g.n_nodes()).filter(|i| g.node_ijk(*i)[2] == 0).map(|i| s.force[3 * i]).sum();
        let push: f64 = (0..g.n_nodes()).filter(|i| g.node_ijk(*i)[2] == 0).map(|i| s.force[3 * i + 2]).sum();
        assert!((drag - 0.5 * gap * gap * dp).abs() < 5e-3 * drag, "{drag} vs {}", 0.5 * gap * gap * dp);
        assert!((push + 0.5 * dp * length * gap).abs() < 5e-3 * push.abs(), "{push} vs {}", -0.5 * dp * length * gap);
    }

    #[test]
    fn flow_dragged_by_a_wall() {
        // Couette: the upper wall slides at U, no pressure drop: a straight profile, the drag mu U A / h on each wall
        let (length, gap, speed) = (40e-6, 10e-6, 1e-3);
        let model = slit(length, gap, 4, 8, 0.0);
        let flow = Flow::new(&model).unwrap();
        let mut bcs = sides();
        bcs.push(FlowBc::Pressure { region: Region::all(), face: "x-".into(), value: 0.0 });
        bcs.push(FlowBc::Pressure { region: Region::all(), face: "x+".into(), value: 0.0 });
        bcs.push(FlowBc::Velocity { region: plane(2, gap), value: [speed, 0.0, 0.0] });
        let s = flow.solve(&bcs, None).unwrap();
        let g = &model.grid;
        for k in 0..=8 {
            let v = s.v[3 * g.node(2, 0, k)];
            assert!((v - speed * k as f64 / 8.0).abs() < 1e-9 * speed, "{v} at {k}");
        }
        assert!((s.rates[1] - 0.5 * speed * gap * gap).abs() < 1e-9 * s.rates[1]);
    }

    #[test]
    fn a_duct_and_a_closed_box() {
        // a square duct carries 0.4217 of what two plates of the same gap and width would
        let (length, side, dp, mu) = (60e-6, 10e-6, 100.0, 1.0e-3);
        let mut materials = BTreeMap::new();
        materials.insert("water".to_string(), library("water").unwrap());
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [length, side, side], cell: CellSize::PerAxis([length / 6.0, side / 12.0, side / 12.0]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [length, side, side] }, material: "water".into() }], min_fill: 1e-3, temperature: None }).unwrap();
        let flow = Flow::new(&model).unwrap();
        let bcs = [FlowBc::Pressure { region: Region::all(), face: "x-".into(), value: dp }, FlowBc::Pressure { region: Region::all(), face: "x+".into(), value: 0.0 }];
        let s = flow.solve(&bcs, None).unwrap();
        let want = 0.4217 * side.powi(4) * dp / (12.0 * mu * length);
        assert!((s.rates[1] - want).abs() < 0.02 * want, "{} vs {want}", s.rates[1]);
        // a box closed on all sides with a lid that slides: the fluid under the lid goes with it and comes back
        // along the bottom, and as much crosses the middle of the box one way as the other
        let mut materials = BTreeMap::new();
        materials.insert("water".to_string(), library("water").unwrap());
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [side; 3], cell: CellSize::Uniform(side / 12.0), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [side; 3] }, material: "water".into() }], min_fill: 1e-3, temperature: None }).unwrap();
        let flow = Flow::new(&model).unwrap();
        // (the lid without its rim: a lid that moves in its corners too pushes fluid in at one side wall and
        // out at the other)
        let rim = 0.5 * side / 12.0;
        let lid = [FlowBc::Velocity { region: Region::boxed([rim, rim, side], [side - rim, side - rim, side]), value: [1e-3, 0.0, 0.0] }];
        let s = flow.solve(&lid, None).unwrap();
        let g = &model.grid;
        assert!(s.v[3 * g.node(6, 6, 6)] < -0.1e-3 && s.v[3 * g.node(6, 6, 11)] > 0.3e-3 && s.rates.is_empty(), "{} {}", s.v[3 * g.node(6, 6, 6)], s.v[3 * g.node(6, 6, 11)]);
        let h = side / 12.0;
        let (mut net, mut gross) = (0.0, 0.0);
        for j in 0..=12 {
            for k in 0..=12 {
                let weight = h * h * if j == 0 || j == 12 { 0.5 } else { 1.0 } * if k == 0 || k == 12 { 0.5 } else { 1.0 };
                net += weight * s.v[3 * g.node(6, j, k)];
                gross += weight * s.v[3 * g.node(6, j, k)].abs();
            }
        }
        assert!(net.abs() < 0.03 * gross, "{net} of {gross}");
    }

    #[test]
    fn a_channel_under_a_wall_on_a_spring() {
        // The upper wall of a slit is a stiff plate on a soft layer, guided so that it rises without tilting. The
        // pressure of the flow lifts it by its mean over the stiffness of the layer; the slit, a third wider,
        // carries (h / h0)^3 as much, and since its pressure still falls evenly the lift stays what it was.
        let (length, gap, dp, soft) = (100e-6, 10e-6, 4000.0, 3e3);
        let mut materials = BTreeMap::new();
        materials.insert("water".to_string(), library("water").unwrap());
        materials.insert("plate".to_string(), Material::isotropic("plate", 1e12, 0.0, 2320.0));
        materials.insert("soft".to_string(), Material::isotropic("soft", soft, 0.0, 1000.0));
        let (tp, ts) = (5e-6, 5e-6);
        let bodies = vec![
            Body { shape: Shape::Box { min: [0.0; 3], max: [length, gap, gap] }, material: "water".into() },
            Body { shape: Shape::Box { min: [0.0, 0.0, gap], max: [length, gap, gap + tp] }, material: "plate".into() },
            Body { shape: Shape::Box { min: [0.0, 0.0, gap + tp], max: [length, gap, gap + tp + ts] }, material: "soft".into() },
        ];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [length, gap, gap + tp + ts], cell: CellSize::PerAxis([length / 10.0, gap, gap / 8.0]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let flow = Flow::new(&model).unwrap();
        // (every node held in x and y: the plate can rise, not turn)
        let mech = Mech::new(&model, &[Fixed::clamp(plane(2, gap + tp + ts)), Fixed::along(Region::all(), "xy")], true).unwrap();
        let mut bcs = sides();
        bcs.push(FlowBc::Pressure { region: Region::all(), face: "x-".into(), value: dp });
        bcs.push(FlowBc::Pressure { region: Region::all(), face: "x+".into(), value: 0.0 });
        let g = &model.grid;
        let (inlet, outlet) = (3 * g.node(0, 0, 8) + 2, 3 * g.node(10, 0, 8) + 2);
        let lift = 0.5 * dp * ts / soft;
        // one way: the plate rises under the pressure of the straight slit
        let (rigid, u, rounds) = flow.with_structure(&mech, &bcs, None, false).unwrap();
        assert!(rounds == 1 && (u[inlet] - lift).abs() < 5e-3 * lift && (u[outlet] - lift).abs() < 5e-3 * lift, "{} {} vs {lift}", u[inlet], u[outlet]);
        // both ways: the same lift, a third of the gap, and the flow of the wider slit
        let (s, u, rounds) = flow.with_structure(&mech, &bcs, None, true).unwrap();
        assert!(rounds > 1 && lift > 0.3 * gap && (u[inlet] - lift).abs() < 1e-2 * lift, "{} vs {lift} after {rounds} rounds", u[inlet]);
        let want = rigid.rates[1] * (1.0 + lift / gap).powi(3);
        assert!((s.rates[1] - want).abs() < 1e-2 * want && s.rates[1] > 2.0 * rigid.rates[1], "{} vs {want}", s.rates[1]);
    }

    #[test]
    fn sound_in_a_slit_with_its_boundary_layers() {
        // A slit one micrometre high, closed at its far end, with a sound pressure at its mouth. The full
        // equations of a viscous, heat-conducting gas give the flow in and out of the mouth; the closed form is
        // the equivalent fluid of the slit, i tan(kc L) / Zc per pressure and area.
        use crate::material::Narrow;
        let (gap, width) = (1e-6, 1e-6);
        let slit = Material { narrow: Some(Narrow::Slit { height: gap }), ..library("air").unwrap() };
        let free_air = 1.0 / (1.204 * 1005.0);
        // (at 2 MHz the sound dies within a few micrometres of the mouth: a shorter slit in finer cells)
        for (fr, length, cells) in [(1e3, 200e-6, 40), (1e5, 200e-6, 40), (2e6, 40e-6, 80)] {
            let mut materials = BTreeMap::new();
            materials.insert("air".to_string(), library("air").unwrap());
            let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [length, width, gap], cell: CellSize::PerAxis([length / cells as f64, width, gap / 12.0]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [length, width, gap] }, material: "air".into() }], min_fill: 1e-3, temperature: None }).unwrap();
            let flow = Flow::new(&model).unwrap();
            let mut bcs = sides();
            bcs.push(FlowBc::Pressure { region: Region::all(), face: "x-".into(), value: 1.0 });
            let sol = &flow.thermoviscous(&bcs, &[fr]).unwrap()[0];
            let w = 2.0 * std::f64::consts::PI * fr;
            let (rho, bulk) = slit.acoustic_constants(w);
            let (zc, kc) = ((rho * bulk).sqrt(), w * (rho / bulk).sqrt());
            let want = Complex64::new(0.0, 1.0) * (kc * length).tan() / zc;
            // mean velocity into the slit per pascal
            let got = -sol.rates[0] / (width * gap);
            assert!((got - want).norm() < 2e-2 * want.norm(), "{got} vs {want} at {fr} Hz");
            let g = &model.grid;
            // half way up the slit the temperature follows the pressure as far as the walls let it:
            // T / p = (1 - 1 / cosh(k h / 2)) / (rho cp), k^2 = i w rho cp / kappa
            let near = g.node(1, 0, 6);
            let k = Complex64::new(0.0, w * 1.204 * 1005.0 / 0.0257).sqrt();
            let want = (1.0 - 1.0 / (k * (0.5 * gap)).cosh()) * free_air;
            let got = sol.t[near] / sol.p[near];
            assert!((got - want).norm() < 2e-2 * want.norm(), "temperature {got} vs {want} at {fr} Hz");
        }
    }
}
