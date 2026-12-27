//! Heat conduction and electric currents: the two scalar transport problems
//! of a thermal actuator. Steady and transient temperature with fixed
//! temperatures, heat fluxes, convection and radiation; conductivities that
//! depend on the temperature; melting and freezing with latent heat; steady
//! current flow between terminals with the Joule heat it dissipates, the
//! resistivity following the temperature.
//!
//! The temperature change of the solid is passed to the mechanics as a
//! thermal strain ([`crate::mech::Mech::load_vector`]).
//!
//! Radiation, temperature-dependent conductivities and latent heat make the
//! problem nonlinear. It is then solved by Newton's method with a line
//! search on the residual; in time, by backward Euler steps.

use crate::blockop::{BlockOp, SizeClasses, active_nodes, build_table, number_free, real_sizes};
use crate::element::{mass_brick, scalar_brick};
use crate::estat::Terminal;
use crate::linsolve::Direct;
use crate::material::{SIGMA_SB, T_REF};
use crate::model::{FaceDir, Model, Region, face_area, face_center, neighbour};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

#[path = "thermoelectric.rs"]
pub mod thermoelectric;

fn eye(k: f64) -> [[f64; 3]; 3] {
    [[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThermalBc {
    /// Fixed temperature (K, relative to the reference) on the nodes of a region.
    Temperature { region: Region, value: f64 },
    /// Heat flux (W/m^2) into the body through its free faces facing `face`.
    Flux { region: Region, face: String, flux: f64 },
    /// Convection `h (T - ambient)` (h in W/m^2/K) on free faces.
    Convection { region: Region, face: String, h: f64, ambient: f64 },
    /// Volumetric heat source (W/m^3) in the elements of a region.
    Source { region: Region, power_density: f64 },
    /// Radiation from free faces to surroundings at `ambient`:
    /// `emissivity sigma (T^4 - T_ambient^4)` with absolute temperatures.
    /// Without `emissivity` each face takes that of its material.
    Radiation {
        region: Region,
        face: String,
        #[serde(default)]
        emissivity: Option<f64>,
        ambient: f64,
    },
}

pub struct Thermal<'m> {
    pub model: &'m Model,
    /// Conductivity operator.
    pub k: BlockOp<f64>,
    /// Heat capacity operator (`rho c_p`), consistent.
    pub c: BlockOp<f64>,
    pub active: Vec<bool>,
    /// The absolute temperature (K) that the zero of the study's
    /// temperatures stands for: 293.15 K when the fields are temperature
    /// rises above the reference of the materials, 0 when they are kelvin.
    /// Radiation and the temperature coefficients of the conductivities
    /// need it.
    pub reference: f64,
    /// Latent heat of the materials that melt, at the nodes.
    latent: Vec<Latent>,
}

/// The latent heat of one melting material around one node.
struct Latent {
    node: usize,
    /// Latent heat (J) of the node's share of the material.
    heat: f64,
    /// Melting temperature (K, absolute) and half width of the melting range (K).
    tm: f64,
    half: f64,
}

impl Latent {
    /// Liquid fraction at the absolute temperature `t`: 0 below the melting
    /// range, 1 above it, rising linearly within.
    fn liquid(&self, t: f64) -> f64 {
        ((t - (self.tm - self.half)) / (2.0 * self.half)).clamp(0.0, 1.0)
    }

    fn slope(&self, t: f64) -> f64 {
        if (t - self.tm).abs() < self.half { 1.0 / (2.0 * self.half) } else { 0.0 }
    }
}

/// The discrete problem of a set of boundary conditions.
struct Setup {
    free: Vec<bool>,
    map: Vec<i32>,
    nfree: usize,
    prescribed: Vec<f64>,
    /// load vector (lattice)
    q: Vec<f64>,
    /// convection: added to the diagonal (lattice)
    hdiag: Vec<f64>,
    /// radiating face quarters: node, `emissivity sigma area / 4`, ambient (on the study's scale)
    radiation: Vec<(usize, f64, f64)>,
}

impl<'m> Thermal<'m> {
    /// The thermal problem on every element with a thermal conductivity.
    pub fn new(model: &'m Model) -> Result<Thermal<'m>> {
        let grid = &model.grid;
        let classes = SizeClasses::new(&real_sizes(grid));
        let key = |e: usize| match model.material(e) {
            Some(m) if m.thermal_conductivity > 0.0 => Some(model.mat[e] as u32),
            _ => None,
        };
        let (eidx, kt) = build_table(grid, &classes, key, |h, m| scalar_brick::<f64>(h, &eye(model.materials[m as usize - 1].thermal_conductivity)));
        if eidx.iter().all(|i| *i == 0) {
            bail!("no material of the model has a thermal conductivity");
        }
        let (_, ct) = build_table(grid, &classes, key, |h, m| {
            let mat = &model.materials[m as usize - 1];
            mass_brick::<f64>(h).iter().map(|v| v * mat.density * mat.heat_capacity).collect()
        });
        let escale: Vec<f64> = model.fill.iter().map(|f| *f as f64).collect();
        let nn = grid.nn();
        let k = BlockOp { nn, dr: 1, dc: 1, kron: false, eidx: eidx.clone(), escale: escale.clone(), table: kt };
        let c = BlockOp { nn, dr: 1, dc: 1, kron: false, eidx, escale, table: ct };
        let active = active_nodes(grid, &k.eidx);
        // latent heat: each element hands an eighth of its own to each of its nodes
        let mut latent: Vec<Latent> = vec![];
        let mut slot = std::collections::HashMap::new();
        for e in 0..grid.n_elems() {
            if k.eidx[e] == 0 {
                continue;
            }
            let m = model.material(e).unwrap();
            let Some([tm, heat, half]) = m.phase_change else { continue };
            if !(heat > 0.0) {
                continue;
            }
            if !(half > 0.0) {
                bail!("material {:?}: the melting range needs a half width above zero (a fraction of a kelvin for a pure substance)", m.name);
            }
            let share = m.density * heat * grid.elem_volume(e) * model.fill[e] as f64 / 8.0;
            for i in grid.elem_nodes(e) {
                let at = *slot.entry((i, model.mat[e])).or_insert_with(|| {
                    latent.push(Latent { node: i, heat: 0.0, tm, half });
                    latent.len() - 1
                });
                latent[at].heat += share;
            }
        }
        Ok(Thermal { model, k, c, active, reference: T_REF, latent })
    }

    /// Temperature of each element: the mean of its nodes.
    fn element_temperature(&self, field: &[f64]) -> Vec<f64> {
        let g = &self.model.grid;
        (0..g.n_elems()).map(|e| if self.k.eidx[e] == 0 { 0.0 } else { g.elem_nodes(e).iter().map(|n| field[*n]).sum::<f64>() / 8.0 }).collect()
    }

    /// Whether the conductivity of a material depends on the temperature.
    fn conductivity_varies(&self) -> bool {
        self.model.materials.iter().any(|m| m.thermal_conductivity > 0.0 && m.tc_thermal_conductivity != 0.0)
    }

    /// Whether a material of the model melts or freezes.
    pub fn melts(&self) -> bool {
        !self.latent.is_empty()
    }

    /// The conductivity operator at the temperatures of `field`: each
    /// element with `k (1 + a (T - 293.15 K))` at its mean temperature.
    fn conductivity_at(&self, field: &[f64]) -> BlockOp<f64> {
        let mut k = self.k.clone();
        let te = self.element_temperature(field);
        for e in 0..te.len() {
            if k.eidx[e] != 0 {
                let a = self.model.material(e).unwrap().tc_thermal_conductivity;
                k.escale[e] *= (1.0 + a * (te[e] + self.reference - T_REF)).max(1e-6);
            }
        }
        k
    }

    /// Liquid fraction (0 to 1) at each node of a material that melts, for
    /// the temperature field `field`; zero elsewhere.
    pub fn liquid_fraction(&self, field: &[f64]) -> Vec<f64> {
        let mut sum = vec![0.0; field.len()];
        let mut weight = vec![0.0; field.len()];
        for l in &self.latent {
            sum[l.node] += l.heat * l.liquid(field[l.node] + self.reference);
            weight[l.node] += l.heat;
        }
        (0..field.len()).map(|i| if weight[i] > 0.0 { sum[i] / weight[i] } else { 0.0 }).collect()
    }

    fn setup(&self, bcs: &[ThermalBc], source: Option<&[f64]>) -> Result<Setup> {
        let model = self.model;
        let g = &model.grid;
        let n = g.n_nodes();
        let mut free = self.active.clone();
        let mut prescribed = vec![0.0; n];
        let mut q = vec![0.0; n];
        let mut hdiag = vec![0.0; n];
        let mut radiation = vec![];
        let faces = |region: &Region, face: &str| -> Result<Vec<(usize, FaceDir)>> {
            let dir = FaceDir::parse(face)?;
            let bx = region.aabb();
            let out: Vec<(usize, FaceDir)> = (0..g.n_elems()).filter(|&e| self.k.eidx[e] != 0 && bx.contains(face_center(g, e, dir), g.tol()) && !neighbour(g, e, dir).is_some_and(|o| self.k.eidx[o] != 0)).map(|e| (e, dir)).collect();
            if out.is_empty() {
                bail!("a thermal boundary condition finds no free {face} face in its region");
            }
            Ok(out)
        };
        for bc in bcs {
            match bc {
                ThermalBc::Temperature { region, value } => {
                    let nodes = region.nodes(model, Some(&self.active))?;
                    if nodes.is_empty() {
                        bail!("a fixed temperature selects no node");
                    }
                    for i in nodes {
                        free[i] = false;
                        prescribed[i] = *value;
                    }
                }
                ThermalBc::Flux { region, face, flux } => {
                    for (e, dir) in faces(region, face)? {
                        let nodes = g.elem_nodes(e);
                        for a in dir.local_nodes() {
                            q[nodes[a]] += flux * face_area(g, e, dir) * 0.25;
                        }
                    }
                }
                ThermalBc::Convection { region, face, h, ambient } => {
                    for (e, dir) in faces(region, face)? {
                        let nodes = g.elem_nodes(e);
                        for a in dir.local_nodes() {
                            let w = h * face_area(g, e, dir) * 0.25;
                            hdiag[nodes[a]] += w;
                            q[nodes[a]] += w * ambient;
                        }
                    }
                }
                ThermalBc::Source { region, power_density } => {
                    for e in region.elements(model)? {
                        if self.k.eidx[e] == 0 {
                            continue;
                        }
                        let p = power_density * g.elem_volume(e) * model.fill[e] as f64 / 8.0;
                        for i in g.elem_nodes(e) {
                            q[i] += p;
                        }
                    }
                }
                ThermalBc::Radiation { region, face, emissivity, ambient } => {
                    for (e, dir) in faces(region, face)? {
                        let eps = emissivity.unwrap_or(model.material(e).unwrap().emissivity);
                        if !(eps > 0.0) {
                            bail!("a radiating face needs an emissivity: give one with the condition or to the material {:?}", model.material(e).unwrap().name);
                        }
                        let nodes = g.elem_nodes(e);
                        for a in dir.local_nodes() {
                            radiation.push((nodes[a], eps * SIGMA_SB * face_area(g, e, dir) * 0.25, *ambient));
                        }
                    }
                }
            }
        }
        if let Some(s) = source {
            for e in 0..g.n_elems() {
                if self.k.eidx[e] == 0 || s[e] == 0.0 {
                    continue;
                }
                let p = s[e] * g.elem_volume(e) * model.fill[e] as f64 / 8.0;
                for i in g.elem_nodes(e) {
                    q[i] += p;
                }
            }
        }
        let (map, nfree) = number_free(&free);
        Ok(Setup { free, map, nfree, prescribed, q, hdiag, radiation })
    }

    /// What is out of balance at each free node for the field `t`: the heat
    /// conducted away, carried off by convection and radiation and, in a
    /// time step of `dt` from the field `old`, stored as sensible and latent
    /// heat, less the heat supplied. Zero at the solution.
    fn residual(&self, s: &Setup, k: &BlockOp<f64>, t: &[f64], step: Option<(&[f64], f64)>) -> Vec<f64> {
        let mut r = self.full_residual(s,k,t,step);
        for (value,free) in r.iter_mut().zip(&s.free) {
            if !free { *value = 0.0; }
        }
        r
    }

    /// Includes the reactions at prescribed-temperature boundaries.
    fn full_residual(&self, s: &Setup, k: &BlockOp<f64>, t: &[f64], step: Option<(&[f64], f64)>) -> Vec<f64> {
        let n = t.len();
        let mut r = k.apply_vec(t);
        for i in 0..n {
            r[i] += s.hdiag[i] * t[i] - s.q[i];
        }
        for (i, w, ambient) in &s.radiation {
            let (ta, tb) = ((t[*i] + self.reference).max(0.0), ambient + self.reference);
            r[*i] += w * (ta.powi(4) - tb.powi(4));
        }
        if let Some((old, dt)) = step {
            let d: Vec<f64> = (0..n).map(|i| t[i] - old[i]).collect();
            let cd = self.c.apply_vec(&d);
            for i in 0..n {
                r[i] += cd[i] / dt;
            }
            for l in &self.latent {
                r[l.node] += l.heat * (l.liquid(t[l.node] + self.reference) - l.liquid(old[l.node] + self.reference)) / dt;
            }
        }
        r
    }

    /// Newton's method with a line search for the field that balances the
    /// heat (see [`Thermal::residual`]), from the field `start`. The slope
    /// takes the conductivities at the last temperatures, the radiation law
    /// and the melting range exactly.
    fn balance(&self, s: &Setup, start: Vec<f64>, step: Option<(&[f64], f64)>) -> Result<Vec<f64>> {
        let n = start.len();
        let varies = self.conductivity_varies();
        let melting = step.is_some() && self.melts();
        let assemble = |k: &BlockOp<f64>| {
            let a = k.assemble(&s.map, &s.map, s.nfree, s.nfree);
            match step {
                Some((_, dt)) => self.c.assemble(&s.map, &s.map, s.nfree, s.nfree).add_scaled(1.0 / dt, &a, 1.0),
                None => a,
            }
        };
        let fixed = if varies { None } else { Some(assemble(&self.k)) };
        let norm = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut t = start;
        let mut k = if varies { self.conductivity_at(&t) } else { self.k.clone() };
        let mut r = self.residual(s, &k, &t, step);
        // the scale of the heat flows: what the conduction alone moves at these temperatures
        let scale = {
            let abs: Vec<f64> = t.iter().map(|v| v.abs() + self.reference.abs() + 1.0).collect();
            norm(&k.apply_vec(&abs)).max(norm(&s.q)).max(1e-300)
        };
        for round in 0..200 {
            let mut diag = s.hdiag.clone();
            for (i, w, _) in &s.radiation {
                diag[*i] += 4.0 * w * (t[*i] + self.reference).max(0.0).powi(3);
            }
            if let (true, Some((_, dt))) = (melting, step) {
                for l in &self.latent {
                    diag[l.node] += l.heat * l.slope(t[l.node] + self.reference) / dt;
                }
            }
            let mut a = match &fixed {
                Some(a) => a.clone(),
                None => assemble(&k),
            };
            a.add_diagonal(&(0..n).filter(|i| s.free[*i]).map(|i| diag[i]).collect::<Vec<_>>());
            let rhs: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| -r[i]).collect();
            let x = Direct::cholesky(&a)?.solve(&rhs);
            let mut d = vec![0.0; n];
            let mut q = 0;
            for i in 0..n {
                if s.free[i] {
                    d[i] = x[q];
                    q += 1;
                }
            }
            // the longest step that brings the balance closer
            let r0 = norm(&r);
            let mut length = 1.0;
            let (mut tn, mut kn, mut rn);
            loop {
                tn = (0..n).map(|i| t[i] + length * d[i]).collect::<Vec<f64>>();
                kn = if varies { self.conductivity_at(&tn) } else { k.clone() };
                rn = self.residual(s, &kn, &tn, step);
                if norm(&rn) <= (1.0 - 1e-4 * length) * r0 || length < 1e-3 || r0 <= 1e-13 * scale {
                    break;
                }
                length *= 0.5;
            }
            let change = d.iter().fold(0.0f64, |m, v| m.max(v.abs())) * length;
            let size = tn.iter().fold(0.0f64, |m, v| m.max(v.abs())) + self.reference.abs() + 1e-30;
            (t, k, r) = (tn, kn, rn);
            if change <= 1e-11 * size || norm(&r) <= 1e-12 * scale {
                return Ok(t);
            }
            if round == 199 {
                bail!("the temperature did not settle in 200 rounds (last change {change:.3e} K, heat out of balance by {:.3e} of its scale){}", norm(&r) / scale, if step.is_some() { ": shorten the time step" } else { "" });
            }
        }
        Ok(t)
    }

    /// Steady temperature field (per node). `source` is an optional heat
    /// source per element (W/m^3), e.g. the Joule heat of [`Conduction`].
    pub fn solve_steady(&self, bcs: &[ThermalBc], source: Option<&[f64]>) -> Result<Vec<f64>> {
        self.solve_steady_from(bcs, source, None)
    }

    /// The same from a first guess `start` of the field (it matters only
    /// for the number of rounds of a nonlinear problem).
    pub fn solve_steady_from(&self, bcs: &[ThermalBc], source: Option<&[f64]>, start: Option<&[f64]>) -> Result<Vec<f64>> {
        let s = self.setup(bcs, source)?;
        if s.free.iter().zip(&self.active).all(|(f, a)| f == a) && s.hdiag.iter().all(|v| *v == 0.0) && s.radiation.is_empty() {
            bail!("a steady temperature needs a fixed temperature, convection or radiation somewhere");
        }
        let n = self.active.len();
        if s.radiation.is_empty() && !self.conductivity_varies() {
            let mut k = self.k.assemble(&s.map, &s.map, s.nfree, s.nfree);
            k.add_diagonal(&(0..n).filter(|i| s.free[*i]).map(|i| s.hdiag[i]).collect::<Vec<_>>());
            let kp = self.k.apply_vec(&s.prescribed);
            let rhs: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| s.q[i] - kp[i]).collect();
            let x = Direct::cholesky(&k)?.solve(&rhs);
            let mut t = s.prescribed.clone();
            let mut q = 0;
            for i in 0..n {
                if s.free[i] {
                    t[i] = x[q];
                    q += 1;
                }
            }
            return Ok(t);
        }
        // first guess: the surroundings where a face radiates, the reference elsewhere
        let guess = s.radiation.first().map_or(0.0, |r| r.2);
        let first: Vec<f64> = (0..n).map(|i| if !s.free[i] { s.prescribed[i] } else if !self.active[i] { 0.0 } else { start.map_or(guess, |t| t[i]) }).collect();
        self.balance(&s, first, None)
    }

    /// Steady temperature with heat carried by a flow: `velocity` is the
    /// velocity of the fluid at every node (lattice vector, 3 per node; zero
    /// in the solids, which only conduct). The flow adds
    /// `rho c v . grad T` in every cell that it crosses, at the mean
    /// velocity of the cell, with streamline upwinding (Brooks and Hughes)
    /// sized so that a strong flow does not make the temperature wiggle.
    pub fn solve_steady_in_flow(&self, bcs: &[ThermalBc], source: Option<&[f64]>, velocity: &[f64]) -> Result<Vec<f64>> {
        let s = self.setup(bcs, source)?;
        if !s.radiation.is_empty() || self.conductivity_varies() {
            bail!("heat carried by a flow goes with constant conductivities and without radiation");
        }
        let model = self.model;
        let g = &model.grid;
        let n = self.active.len();
        // one matrix per cell that the flow crosses
        let mut eidx = vec![0u32; g.n_elems()];
        let mut table = vec![];
        let mut q = 0u32;
        for e in 0..g.n_elems() {
            if self.k.eidx[e] == 0 {
                continue;
            }
            let nodes = g.elem_nodes(e);
            let v: [f64; 3] = std::array::from_fn(|c| nodes.iter().map(|i| velocity[3 * i + c]).sum::<f64>() / 8.0);
            let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if speed == 0.0 {
                continue;
            }
            let mat = model.material(e).unwrap();
            let (h, capacity) = (g.elem_size(e), mat.density * mat.heat_capacity);
            // length of the cell along the flow, and its Peclet number
            let along = speed / (v[0].abs() / h[0] + v[1].abs() / h[1] + v[2].abs() / h[2]);
            let peclet = capacity * speed * along / (2.0 * mat.thermal_conductivity);
            // the upwinding that makes a row of such cells exact along the flow: coth(Pe) - 1 / Pe
            let share = if peclet > 1e-4 { 1.0 / peclet.tanh() - 1.0 / peclet } else { peclet / 3.0 };
            let tau = share * along / (2.0 * speed);
            let advect = crate::element::advect_brick::<f64>(h, v);
            let vv = [[v[0] * v[0], v[0] * v[1], v[0] * v[2]], [v[1] * v[0], v[1] * v[1], v[1] * v[2]], [v[2] * v[0], v[2] * v[1], v[2] * v[2]]];
            let upwind = scalar_brick::<f64>(h, &vv);
            table.extend((0..64).map(|i| capacity * (advect[i] + tau * upwind[i])));
            q += 1;
            eidx[e] = q;
        }
        let mut a = self.k.assemble(&s.map, &s.map, s.nfree, s.nfree);
        a.add_diagonal(&(0..n).filter(|i| s.free[*i]).map(|i| s.hdiag[i]).collect::<Vec<_>>());
        let mut carried = self.k.apply_vec(&s.prescribed);
        if q > 0 {
            let flow = BlockOp { nn: g.nn(), dr: 1, dc: 1, kron: false, eidx, escale: self.k.escale.clone(), table };
            a = a.add_scaled(1.0, &flow.assemble(&s.map, &s.map, s.nfree, s.nfree), 1.0);
            for (x, y) in carried.iter_mut().zip(flow.apply_vec(&s.prescribed)) {
                *x += y;
            }
        }
        let rhs: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| s.q[i] - carried[i]).collect();
        let x = Direct::lu_scaled(&a)?.solve(&rhs);
        let mut t = s.prescribed.clone();
        let mut at = 0;
        for i in 0..n {
            if s.free[i] {
                t[i] = x[at];
                at += 1;
            }
        }
        Ok(t)
    }

    /// Transient temperature from the field `t0` with the implicit theta
    /// scheme (`theta = 1`: backward Euler, `0.5`: Crank-Nicolson) and a
    /// fixed step. `visit` receives each step index, time and field.
    ///
    /// With radiating faces, conductivities that depend on the temperature
    /// or a material that melts, every step is a backward Euler step
    /// whatever `theta` says, solved by Newton's method.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_transient(&self, bcs: &[ThermalBc], source: Option<&[f64]>, t0: &[f64], dt: f64, steps: usize, theta: f64, visit: &mut dyn FnMut(usize, f64, &[f64])) -> Result<()> {
        let s = self.setup(bcs, source)?;
        let n = self.active.len();
        if !s.radiation.is_empty() || self.conductivity_varies() || self.melts() {
            let mut old: Vec<f64> = (0..n).map(|i| if !s.free[i] { s.prescribed[i] } else { t0[i] }).collect();
            for step in 1..=steps {
                let new = self.balance(&s, old.clone(), Some((&old, dt))).map_err(|e| anyhow::anyhow!("time step {step}: {e}"))?;
                visit(step, step as f64 * dt, &new);
                old = new;
            }
            return Ok(());
        }
        let mut k = self.k.assemble(&s.map, &s.map, s.nfree, s.nfree);
        k.add_diagonal(&(0..n).filter(|i| s.free[*i]).map(|i| s.hdiag[i]).collect::<Vec<_>>());
        let c = self.c.assemble(&s.map, &s.map, s.nfree, s.nfree);
        let lhs = c.add_scaled(1.0 / dt, &k, theta);
        let rhs_m = c.add_scaled(1.0 / dt, &k, -(1.0 - theta));
        let fact = Direct::cholesky(&lhs)?;
        let kp = self.k.apply_vec(&s.prescribed);
        let load: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| s.q[i] - kp[i]).collect();
        let mut x: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| t0[i]).collect();
        let mut field = s.prescribed.clone();
        for step in 1..=steps {
            let mut b = rhs_m.matvec(&x);
            for i in 0..b.len() {
                b[i] += load[i];
            }
            x = fact.solve(&b);
            let mut q = 0;
            for i in 0..n {
                if s.free[i] {
                    field[i] = x[q];
                    q += 1;
                }
            }
            visit(step, step as f64 * dt, &field);
        }
        Ok(())
    }
}

/// Steady electric current flow between terminals.
pub struct Conduction<'m> {
    pub model: &'m Model,
    pub k: BlockOp<f64>,
    pub active: Vec<bool>,
    pub terminals: Vec<Terminal>,
    term: Vec<i32>,
}

#[derive(Clone, Debug)]
pub struct CurrentSolution {
    /// Potential (V) per node.
    pub v: Vec<f64>,
    /// Current (A) leaving each terminal into the conductor.
    pub currents: Vec<f64>,
    /// Joule heat (W/m^3) per element.
    pub heat: Vec<f64>,
    /// Total dissipated power (W).
    pub power: f64,
}

impl<'m> Conduction<'m> {
    /// Current flow in every element with an electrical conductivity.
    pub fn new(model: &'m Model, terminals: &[Terminal]) -> Result<Conduction<'m>> {
        let grid = &model.grid;
        let classes = SizeClasses::new(&real_sizes(grid));
        let key = |e: usize| match model.material(e) {
            Some(m) if m.conductivity > 0.0 => Some(model.mat[e] as u32),
            _ => None,
        };
        let (eidx, table) = build_table(grid, &classes, key, |h, m| scalar_brick::<f64>(h, &eye(model.materials[m as usize - 1].conductivity)));
        if eidx.iter().all(|i| *i == 0) {
            bail!("no material of the model has an electrical conductivity");
        }
        let k = BlockOp { nn: grid.nn(), dr: 1, dc: 1, kron: false, eidx, escale: model.fill.iter().map(|f| *f as f64).collect(), table };
        let active = active_nodes(grid, &k.eidx);
        let mut term = vec![-1i32; grid.n_nodes()];
        for (t, tm) in terminals.iter().enumerate() {
            if tm.floating {
                bail!("floating terminals carry no current: leave {:?} out", tm.name);
            }
            let nodes = tm.region.nodes(model, Some(&active))?;
            if nodes.is_empty() {
                bail!("terminal {:?} selects no node of a conductor", tm.name);
            }
            for i in nodes {
                term[i] = t as i32;
            }
        }
        if terminals.len() < 2 {
            bail!("current flow needs at least two terminals");
        }
        Ok(Conduction { model, k, active, terminals: terminals.to_vec(), term })
    }

    /// Whether the resistivity of a conductor depends on the temperature.
    pub fn follows_temperature(&self) -> bool {
        self.model.materials.iter().any(|m| m.conductivity > 0.0 && m.tc_resistivity != 0.0)
    }

    /// Current flow with every conductor at 293.15 K, where the
    /// conductivities are given.
    pub fn solve(&self) -> Result<CurrentSolution> {
        self.solve_at(None)
    }

    /// Current flow with the conductors at the temperatures of `rise` (K
    /// above 293.15 K, per node): the resistivity of each element is
    /// `1 + tc_resistivity * rise` times that of its material, at the mean
    /// temperature of the element.
    pub fn solve_at(&self, rise: Option<&[f64]>) -> Result<CurrentSolution> {
        let g = &self.model.grid;
        let mut op = self.k.clone();
        if let Some(t) = rise {
            for e in 0..g.n_elems() {
                if op.eidx[e] != 0 {
                    let te = g.elem_nodes(e).iter().map(|i| t[*i]).sum::<f64>() / 8.0;
                    op.escale[e] /= (1.0 + self.model.material(e).unwrap().tc_resistivity * te).max(1e-6);
                }
            }
        }
        self.solve_ops(&[op])
    }

    /// Current flow with a conductivity tensor per element (`xx, yy, zz,
    /// yz, xz, xy`, S/m) in place of the conductivities of the materials:
    /// piezoresistors under stress.
    pub fn solve_tensor(&self, sigma: &[[f64; 6]]) -> Result<CurrentSolution> {
        let g = &self.model.grid;
        let classes = SizeClasses::new(&real_sizes(g));
        let key = |e: usize| if self.k.eidx[e] != 0 { Some(0) } else { None };
        let pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];
        let ops: Vec<BlockOp<f64>> = pairs
            .iter()
            .enumerate()
            .filter(|(c, _)| sigma.iter().any(|t| t[*c] != 0.0))
            .map(|(c, &(i, j))| {
                let mut unit = [[0.0; 3]; 3];
                unit[i][j] = 1.0;
                unit[j][i] = 1.0;
                let (eidx, table) = build_table(g, &classes, key, |h, _| scalar_brick::<f64>(h, &unit));
                BlockOp { nn: g.nn(), dr: 1, dc: 1, kron: false, eidx, escale: (0..g.n_elems()).map(|e| self.model.fill[e] as f64 * sigma[e][c]).collect(), table }
            })
            .collect();
        self.solve_ops(&ops)
    }

    /// Solve with the conduction operator given as a sum of lattice
    /// operators.
    fn solve_ops(&self, ops: &[BlockOp<f64>]) -> Result<CurrentSolution> {
        let g = &self.model.grid;
        let n = g.n_nodes();
        let apply = |x: &[f64]| -> Vec<f64> {
            let mut y = vec![0.0; n];
            for op in ops {
                for (a, b) in y.iter_mut().zip(op.apply_vec(x)) {
                    *a += b;
                }
            }
            y
        };
        let free: Vec<bool> = (0..n).map(|i| self.active[i] && self.term[i] < 0).collect();
        let (map, nfree) = number_free(&free);
        let mut v = vec![0.0; n];
        for i in 0..n {
            if self.term[i] >= 0 {
                v[i] = self.terminals[self.term[i] as usize].voltage;
            }
        }
        if nfree > 0 {
            let kp = apply(&v);
            let rhs: Vec<f64> = (0..n).filter(|i| free[*i]).map(|i| -kp[i]).collect();
            let mut a = ops[0].assemble(&map, &map, nfree, nfree);
            for op in &ops[1..] {
                a = a.add_scaled(1.0, &op.assemble(&map, &map, nfree, nfree), 1.0);
            }
            let x = Direct::cholesky(&a)?.solve(&rhs);
            let mut q = 0;
            for i in 0..n {
                if free[i] {
                    v[i] = x[q];
                    q += 1;
                }
            }
        }
        let kv = apply(&v);
        let mut currents = vec![0.0; self.terminals.len()];
        for i in 0..n {
            if self.term[i] >= 0 {
                currents[self.term[i] as usize] += kv[i];
            }
        }
        // heat of each element: v_e^T K_e v_e / volume
        let mut heat = vec![0.0; g.n_elems()];
        let mut power = 0.0;
        for e in 0..g.n_elems() {
            if self.k.eidx[e] == 0 {
                continue;
            }
            let nodes = g.elem_nodes(e);
            let mut p = 0.0;
            for op in ops {
                let id = op.eidx[e];
                if id == 0 {
                    continue;
                }
                let ke = &op.table[(id as usize - 1) * 64..id as usize * 64];
                let mut pe = 0.0;
                for a in 0..8 {
                    for b in 0..8 {
                        pe += v[nodes[a]] * ke[a * 8 + b] * v[nodes[b]];
                    }
                }
                p += pe * if op.escale.is_empty() { 1.0 } else { op.escale[e] };
            }
            power += p;
            // per unit volume of material
            let fill = self.model.fill[e] as f64;
            heat[e] = p / (g.elem_volume(e) * fill.max(1e-300));
        }
        Ok(CurrentSolution { v, currents, heat, power })
    }
}

/// Steady current flow and temperature together. The Joule heat warms the
/// conductor; where a resistivity depends on the temperature the heat
/// changes with it, and the two fields are solved in turn until they agree.
///
/// A conductor between fixed voltages whose resistance falls as it warms
/// (a negative coefficient) can heat without bound: the iteration then
/// fails and says so.
pub fn joule_steady(cond: &Conduction, thermal: &Thermal, bcs: &[ThermalBc]) -> Result<(CurrentSolution, Vec<f64>)> {
    let mut cs = cond.solve()?;
    let mut t = thermal.solve_steady(bcs, Some(&cs.heat))?;
    if !cond.follows_temperature() {
        return Ok((cs, t));
    }
    let offset = thermal.reference - T_REF;
    let mut last = f64::INFINITY;
    let mut relax = 1.0;
    for _ in 0..500 {
        let rise: Vec<f64> = t.iter().map(|v| v + offset).collect();
        cs = cond.solve_at(Some(&rise))?;
        let new = thermal.solve_steady_from(bcs, Some(&cs.heat), Some(&t))?;
        let change = new.iter().zip(&t).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        let size = new.iter().fold(0.0f64, |m, v| m.max(v.abs())) + thermal.reference.abs() + 1e-30;
        if !change.is_finite() || size > 1e7 {
            break;
        }
        // an iteration that swings wider each round is taken in shorter steps
        if change > last {
            relax *= 0.5;
        }
        last = change;
        for i in 0..t.len() {
            t[i] += relax * (new[i] - t[i]);
        }
        if change <= 1e-10 * size {
            let rise: Vec<f64> = t.iter().map(|v| v + offset).collect();
            return Ok((cond.solve_at(Some(&rise))?, t));
        }
    }
    bail!("current and temperature did not settle together: with a resistance that falls as the conductor warms, a fixed voltage can heat it without bound (thermal runaway)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::material::Material;
    use crate::model::{Body, CellSize, GridSpec, ModelSpec};
    use std::collections::BTreeMap;

    const L: f64 = 100e-6;
    const W: f64 = 4e-6;

    fn bar(n: usize) -> Model {
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), Material::isotropic("m", 160e9, 0.22, 2320.0).with_thermal(30.0, 700.0, 2.6e-6).with_conductivity(5e4));
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [L, W, W], cell: CellSize::PerAxis([L / n as f64, W, W]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [L, W, W] }, material: "m".into() }], min_fill: 1e-3, temperature: None }).unwrap()
    }

    fn end(x: f64) -> Region {
        Region::boxed([x, -1.0, -1.0], [x, 1.0, 1.0])
    }

    #[test]
    fn joule_heated_bar() {
        // a bar with both ends at the reference temperature and a voltage
        // across it: R = L / (sigma A), T(x) = q x (L - x) / (2 k)
        let model = bar(40);
        let v = 2.0;
        let cond = Conduction::new(&model, &[Terminal { name: "a".into(), region: end(0.0), voltage: v, floating: false }, Terminal { name: "b".into(), region: end(L), voltage: 0.0, floating: false }]).unwrap();
        let cs = cond.solve().unwrap();
        let r = L / (5e4 * W * W);
        assert!((cs.currents[0] - v / r).abs() < 1e-9 * v / r, "{} vs {}", cs.currents[0], v / r);
        assert!((cs.currents[1] + v / r).abs() < 1e-9 * v / r);
        assert!((cs.power - v * v / r).abs() < 1e-9 * v * v / r);
        let q = 5e4 * (v / L) * (v / L);
        assert!(cs.heat.iter().all(|h| (h - q).abs() < 1e-9 * q));
        let th = Thermal::new(&model).unwrap();
        let bcs = [ThermalBc::Temperature { region: end(0.0), value: 0.0 }, ThermalBc::Temperature { region: end(L), value: 0.0 }];
        let t = th.solve_steady(&bcs, Some(&cs.heat)).unwrap();
        let g = &model.grid;
        for n in 0..g.n_nodes() {
            let x = g.node_pos(n)[0];
            let exact = q * x * (L - x) / (2.0 * 30.0);
            assert!((t[n] - exact).abs() < 1e-6 * q * L * L / 30.0, "{} vs {exact}", t[n]);
        }
    }

    #[test]
    fn flux_and_convection() {
        // flux in at x = 0, convection out at x = L: T(L) = ambient + q / h,
        // T(0) = T(L) + q L / k
        let model = bar(10);
        let th = Thermal::new(&model).unwrap();
        let (q, h, amb) = (1e6, 2e4, 5.0);
        let bcs = [ThermalBc::Flux { region: end(0.0), face: "x-".into(), flux: q }, ThermalBc::Convection { region: end(L), face: "x+".into(), h, ambient: amb }];
        let t = th.solve_steady(&bcs, None).unwrap();
        let g = &model.grid;
        let (t0, tl) = (t[g.node(0, 0, 0)], t[g.node(g.nn()[0] - 1, 0, 0)]);
        assert!((tl - (amb + q / h)).abs() < 1e-9 * tl);
        assert!((t0 - (tl + q * L / 30.0)).abs() < 1e-9 * t0);
    }

    #[test]
    fn transient_relaxes_with_the_thermal_time_constant() {
        // a sine half-wave between cold ends decays as exp(-pi^2 a t / L^2)
        let model = bar(40);
        let th = Thermal::new(&model).unwrap();
        let g = &model.grid;
        let t0: Vec<f64> = (0..g.n_nodes()).map(|n| (std::f64::consts::PI * g.node_pos(n)[0] / L).sin()).collect();
        let alpha = 30.0 / (2320.0 * 700.0);
        let tau = L * L / (std::f64::consts::PI.powi(2) * alpha);
        let bcs = [ThermalBc::Temperature { region: end(0.0), value: 0.0 }, ThermalBc::Temperature { region: end(L), value: 0.0 }];
        let mid = g.node(g.nn()[0] / 2, 0, 0);
        let mut last = 0.0;
        th.solve_transient(&bcs, None, &t0, tau / 200.0, 200, 0.5, &mut |_, _, f| last = f[mid]).unwrap();
        assert!((last - (-1.0f64).exp()).abs() < 2e-3, "{last}");
    }

    fn bar_of(n: usize, material: Material) -> Model {
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), material);
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [L, W, W], cell: CellSize::PerAxis([L / n as f64, W, W]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [L, W, W] }, material: "m".into() }], min_fill: 1e-3, temperature: None }).unwrap()
    }

    fn silicon() -> Material {
        Material::isotropic("m", 160e9, 0.22, 2320.0).with_thermal(30.0, 700.0, 2.6e-6).with_conductivity(5e4)
    }

    #[test]
    fn a_radiating_end_balances_the_flux() {
        // flux in at x = 0, radiation out at x = L to surroundings at Ta:
        // eps sigma (T^4 - Ta^4) = q at the end, and q L / k more at the start
        let model = bar(10);
        let th = Thermal::new(&model).unwrap();
        let (q, eps, ambient) = (1e4, 0.8, 0.0);
        let bcs = [ThermalBc::Flux { region: end(0.0), face: "x-".into(), flux: q }, ThermalBc::Radiation { region: end(L), face: "x+".into(), emissivity: Some(eps), ambient }];
        let t = th.solve_steady(&bcs, None).unwrap();
        let g = &model.grid;
        let (t0, tl) = (t[g.node(0, 0, 0)], t[g.node(g.nn()[0] - 1, 0, 0)]);
        let exact = (q / (eps * SIGMA_SB) + T_REF.powi(4)).powf(0.25) - T_REF;
        assert!((tl - exact).abs() < 1e-9 * (exact + T_REF), "{tl} vs {exact}");
        assert!((t0 - tl - q * L / 30.0).abs() < 1e-7 * q * L / 30.0, "{}", t0 - tl);
        // the emissivity of the material, and temperatures in kelvin
        let mut m = silicon();
        m.emissivity = eps;
        let model = bar_of(10, m);
        let mut th = Thermal::new(&model).unwrap();
        th.reference = 0.0;
        let bcs = [ThermalBc::Flux { region: end(0.0), face: "x-".into(), flux: q }, ThermalBc::Radiation { region: end(L), face: "x+".into(), emissivity: None, ambient: 300.0 }];
        let t = th.solve_steady(&bcs, None).unwrap();
        let exact = (q / (eps * SIGMA_SB) + 300f64.powi(4)).powf(0.25);
        let tl = t[model.grid.node(model.grid.nn()[0] - 1, 0, 0)];
        assert!((tl - exact).abs() < 1e-9 * exact, "{tl} vs {exact}");
    }

    #[test]
    fn a_small_body_cools_by_radiation() {
        // one cell that radiates from a face into surroundings at 0 K:
        // rho c V dT/dt = -eps sigma A T^4, T = T0 (1 + 3 eps sigma A T0^3 t / (rho c V))^(-1/3)
        let mut m = silicon();
        m.emissivity = 1.0;
        let h = 1e-6;
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), m);
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [h; 3], cell: CellSize::Uniform(h), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [h; 3] }, material: "m".into() }], min_fill: 1e-3, temperature: None }).unwrap();
        let mut th = Thermal::new(&model).unwrap();
        th.reference = 0.0;
        let t_start = 1500.0f64;
        let rate = 3.0 * SIGMA_SB * t_start.powi(3) / (2320.0 * 700.0 * h);
        let (time, steps) = (7.0 / rate, 2000);
        let bcs = [ThermalBc::Radiation { region: Region::boxed([h, -1.0, -1.0], [h, 1.0, 1.0]), face: "x+".into(), emissivity: None, ambient: 0.0 }];
        let mut last = 0.0;
        th.solve_transient(&bcs, None, &vec![t_start; model.grid.n_nodes()], time / steps as f64, steps, 1.0, &mut |_, _, f| last = f.iter().sum::<f64>() / f.len() as f64).unwrap();
        let exact = t_start * (1.0 + rate * time).powf(-1.0 / 3.0);
        assert!((last - exact).abs() < 2e-3 * exact, "{last} vs {exact}");
    }

    #[test]
    fn conductivity_that_follows_the_temperature() {
        // k = k0 (1 + a T) between two fixed temperatures: T + a T^2 / 2
        // (the Kirchhoff transform) is linear along the bar
        let mut m = silicon();
        m.tc_thermal_conductivity = 1e-3;
        let model = bar_of(20, m);
        let th = Thermal::new(&model).unwrap();
        let (hot, a) = (300.0, 1e-3);
        let bcs = [ThermalBc::Temperature { region: end(0.0), value: hot }, ThermalBc::Temperature { region: end(L), value: 0.0 }];
        let t = th.solve_steady(&bcs, None).unwrap();
        let g = &model.grid;
        let kirchhoff = hot + a * hot * hot / 2.0;
        for n in 0..g.n_nodes() {
            let x = g.node_pos(n)[0];
            let exact = ((1.0 + 2.0 * a * kirchhoff * (1.0 - x / L)).sqrt() - 1.0) / a;
            assert!((t[n] - exact).abs() < 1e-7 * hot, "{} vs {exact} at {x}", t[n]);
        }
        // the model built at a temperature takes the conductivity of that temperature
        let mut hot_model = ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [L, W, W], cell: CellSize::PerAxis([L / 4.0, W, W]), snap: true }, materials: BTreeMap::new(), bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [L, W, W] }, material: "m".into() }], min_fill: 1e-3, temperature: Some(T_REF + 100.0) };
        let mut m = silicon();
        m.tc_thermal_conductivity = 1e-3;
        m.tc_resistivity = 4e-3;
        hot_model.materials.insert("m".into(), m);
        let built = Model::build(&hot_model).unwrap();
        assert!((built.materials[0].thermal_conductivity - 33.0).abs() < 1e-12);
        assert!((built.materials[0].conductivity - 5e4 / 1.4).abs() < 1e-9);
    }

    fn erf(x: f64) -> f64 {
        // Simpson's rule on 2 / sqrt(pi) exp(-t^2)
        let n = 2000;
        let h = x / n as f64;
        let f = |t: f64| (-t * t).exp();
        let mut sum = f(0.0) + f(x);
        for i in 1..n {
            sum += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        2.0 / std::f64::consts::PI.sqrt() * sum * h / 3.0
    }

    #[test]
    fn a_melting_front_follows_the_stefan_solution() {
        // a solid at its melting point with one wall suddenly hotter by dT:
        // the front is at 2 lambda sqrt(alpha t), with
        // lambda exp(lambda^2) erf(lambda) = c dT / (latent sqrt(pi))
        let (dt_wall, latent, half) = (10.0, 14000.0, 0.05);
        let mut m = silicon();
        m.phase_change = Some([T_REF, latent, half]);
        let n = 100;
        let model = bar_of(n, m);
        let th = Thermal::new(&model).unwrap();
        let stefan = 700.0 * dt_wall / latent;
        let (mut lo, mut hi) = (0.0f64, 2.0f64);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if mid * (mid * mid).exp() * erf(mid) < stefan / std::f64::consts::PI.sqrt() { lo = mid } else { hi = mid }
        }
        let lambda = 0.5 * (lo + hi);
        let alpha = 30.0 / (2320.0 * 700.0);
        let reach = 0.4 * L;
        let time = (reach / (2.0 * lambda)).powi(2) / alpha;
        let steps = 400;
        let bcs = [ThermalBc::Temperature { region: end(0.0), value: dt_wall }];
        let g = &model.grid;
        let h = L / n as f64;
        // the solid starts just below its melting range
        let start = vec![-half; g.n_nodes()];
        let mut fronts = vec![];
        th.solve_transient(&bcs, None, &start, time / steps as f64, steps, 1.0, &mut |s, _, f| {
            if s % 100 == 0 {
                // molten length: half a cell at the wall, then a cell per node
                let liquid = th.liquid_fraction(f);
                fronts.push(0.5 * h + (1..=n).map(|i| liquid[g.node(i, 0, 0)]).sum::<f64>() * h);
            }
        }).unwrap();
        for (i, front) in fronts.iter().enumerate() {
            let exact = 2.0 * lambda * (alpha * time * (i + 1) as f64 / 4.0).sqrt();
            assert!((front - exact).abs() < 0.02 * exact, "front {front} vs {exact} at quarter {}", i + 1);
        }
        // the temperature in the melt at the end: dT (1 - erf(x / (2 sqrt(alpha t))) / erf(lambda))
        let mut field = vec![];
        th.solve_transient(&bcs, None, &start, time / steps as f64, steps, 1.0, &mut |s, _, f| if s == steps { field = f.to_vec() }).unwrap();
        let x = 0.2 * L;
        let exact = dt_wall * (1.0 - erf(x / (2.0 * (alpha * time).sqrt())) / erf(lambda));
        let got = field[g.node(n / 5, 0, 0)];
        assert!((got - exact).abs() < 0.02 * dt_wall, "{got} vs {exact}");
    }

    #[test]
    fn heat_carried_by_a_flow() {
        // a bar between a cold and a warm end, crossed by a flow along it: T = (exp(P x / L) - 1) / (exp(P) - 1),
        // P = rho c v L / k, exact at the nodes of an even grid at any strength of the flow
        let model = bar(20);
        let th = Thermal::new(&model).unwrap();
        let g = &model.grid;
        let bcs = [ThermalBc::Temperature { region: end(0.0), value: 0.0 }, ThermalBc::Temperature { region: end(L), value: 1.0 }];
        for peclet in [0.5f64, 5.0, 50.0] {
            let speed = peclet * 30.0 / (2320.0 * 700.0 * L);
            let velocity: Vec<f64> = (0..g.n_nodes()).flat_map(|_| [speed, 0.0, 0.0]).collect();
            let t = th.solve_steady_in_flow(&bcs, None, &velocity).unwrap();
            for n in 0..g.n_nodes() {
                let x = g.node_pos(n)[0];
                let exact = ((peclet * x / L).exp() - 1.0) / (peclet.exp() - 1.0);
                assert!((t[n] - exact).abs() < 1e-9, "{} vs {exact} at {x} with Peclet {peclet}", t[n]);
            }
            // against the flow the warmth reaches further
            let back: Vec<f64> = velocity.iter().map(|v| -v).collect();
            let tb = th.solve_steady_in_flow(&bcs, None, &back).unwrap();
            let mid = g.node(10, 0, 0);
            assert!(tb[mid] > 0.5 && t[mid] < 0.5 && (tb[mid] + t[mid] - 1.0).abs() < 1e-9);
        }
        // no flow: plain conduction
        let still = th.solve_steady_in_flow(&bcs, None, &vec![0.0; 3 * g.n_nodes()]).unwrap();
        assert!((still[g.node(10, 0, 0)] - 0.5).abs() < 1e-12);
        // a heater in a stream fast enough that no heat finds its way back to the inlet (the Peclet number of the
        // bar is 100): all its power leaves with the fluid, rho c v A dT
        let power = 1e9;
        let speed = 100.0 * 30.0 / (2320.0 * 700.0 * L);
        let velocity: Vec<f64> = (0..g.n_nodes()).flat_map(|_| [speed, 0.0, 0.0]).collect();
        let bcs = [ThermalBc::Temperature { region: end(0.0), value: 0.0 }, ThermalBc::Source { region: Region::boxed([0.3 * L, -1.0, -1.0], [0.5 * L, 1.0, 1.0]), power_density: power }];
        let t = th.solve_steady_in_flow(&bcs, None, &velocity).unwrap();
        let rise = power * 0.2 * L / (2320.0 * 700.0 * speed);
        assert!((t[g.node(g.nn()[0] - 1, 0, 0)] - rise).abs() < 1e-6 * rise, "{} vs {rise}", t[g.node(g.nn()[0] - 1, 0, 0)]);
    }

    #[test]
    fn a_resistance_that_rises_with_the_temperature() {
        // a bar between two cold ends and a voltage V, resistivity rho0 (1 + a T):
        // T + 1/a = cos(m (x - L/2)) / (a cos(m L / 2)), m = (2 / L) atan(V / (2 sqrt(rho0 k / a)))
        let a = 3.9e-3;
        let mut m = silicon();
        m.tc_resistivity = a;
        let model = bar_of(40, m);
        let v = 1.0;
        let cond = Conduction::new(&model, &[Terminal { name: "a".into(), region: end(0.0), voltage: v, floating: false }, Terminal { name: "b".into(), region: end(L), voltage: 0.0, floating: false }]).unwrap();
        let th = Thermal::new(&model).unwrap();
        let bcs = [ThermalBc::Temperature { region: end(0.0), value: 0.0 }, ThermalBc::Temperature { region: end(L), value: 0.0 }];
        let (cs, t) = joule_steady(&cond, &th, &bcs).unwrap();
        let (rho0, k) = (1.0 / 5e4, 30.0);
        let mm = 2.0 / L * (v / (2.0 * (rho0 * k / a).sqrt())).atan();
        let peak = (1.0 / (mm * L / 2.0).cos() - 1.0) / a;
        let got = t.iter().fold(0.0f64, |m, v| m.max(*v));
        assert!((got - peak).abs() < 1e-3 * peak, "{got} vs {peak}");
        let current = mm * (k / (rho0 * a)).sqrt() * W * W;
        assert!((cs.currents[0] - current).abs() < 1e-3 * current, "{} vs {current}", cs.currents[0]);
        // without the coefficient the bar is hotter and carries more current
        let cold = Conduction::new(&bar(40), &[Terminal { name: "a".into(), region: end(0.0), voltage: v, floating: false }, Terminal { name: "b".into(), region: end(L), voltage: 0.0, floating: false }]).unwrap().solve().unwrap();
        assert!(cold.currents[0] > 1.3 * cs.currents[0]);
        assert!((cs.power - v * cs.currents[0]).abs() < 1e-9 * cs.power);
    }
}
