//! Heat conduction and electric currents: the two scalar transport problems
//! of a thermal actuator. Steady and transient temperature with fixed
//! temperatures, heat fluxes and convection; steady current flow between
//! terminals with the Joule heat it dissipates.
//!
//! The temperature change of the solid is passed to the mechanics as a
//! thermal strain ([`crate::mech::Mech::load_vector`]).

use crate::blockop::{BlockOp, SizeClasses, active_nodes, build_table, number_free, real_sizes};
use crate::element::{mass_brick, scalar_brick};
use crate::estat::Terminal;
use crate::linsolve::Direct;
use crate::model::{FaceDir, Model, Region, face_area, face_center, neighbour};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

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
}

pub struct Thermal<'m> {
    pub model: &'m Model,
    /// Conductivity operator.
    pub k: BlockOp<f64>,
    /// Heat capacity operator (`rho c_p`), consistent.
    pub c: BlockOp<f64>,
    pub active: Vec<bool>,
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
        Ok(Thermal { model, k, c, active })
    }

    fn setup(&self, bcs: &[ThermalBc], source: Option<&[f64]>) -> Result<Setup> {
        let model = self.model;
        let g = &model.grid;
        let n = g.n_nodes();
        let mut free = self.active.clone();
        let mut prescribed = vec![0.0; n];
        let mut q = vec![0.0; n];
        let mut hdiag = vec![0.0; n];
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
        Ok(Setup { free, map, nfree, prescribed, q, hdiag })
    }

    /// Steady temperature field (per node). `source` is an optional heat
    /// source per element (W/m^3), e.g. the Joule heat of [`Conduction`].
    pub fn solve_steady(&self, bcs: &[ThermalBc], source: Option<&[f64]>) -> Result<Vec<f64>> {
        let s = self.setup(bcs, source)?;
        if s.free.iter().zip(&self.active).all(|(f, a)| f == a) && s.hdiag.iter().all(|v| *v == 0.0) {
            bail!("a steady temperature needs a fixed temperature or convection somewhere");
        }
        let n = self.active.len();
        let mut a = self.k.assemble(&s.map, &s.map, s.nfree, s.nfree);
        a.add_diagonal(&(0..n).filter(|i| s.free[*i]).map(|i| s.hdiag[i]).collect::<Vec<_>>());
        let kp = self.k.apply_vec(&s.prescribed);
        let rhs: Vec<f64> = (0..n).filter(|i| s.free[*i]).map(|i| s.q[i] - kp[i]).collect();
        let x = Direct::cholesky(&a)?.solve(&rhs);
        let mut t = s.prescribed.clone();
        let mut q = 0;
        for i in 0..n {
            if s.free[i] {
                t[i] = x[q];
                q += 1;
            }
        }
        Ok(t)
    }

    /// Transient temperature from the field `t0` with the implicit theta
    /// scheme (`theta = 1`: backward Euler, `0.5`: Crank-Nicolson) and a
    /// fixed step. `visit` receives each step index, time and field.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_transient(&self, bcs: &[ThermalBc], source: Option<&[f64]>, t0: &[f64], dt: f64, steps: usize, theta: f64, visit: &mut dyn FnMut(usize, f64, &[f64])) -> Result<()> {
        let s = self.setup(bcs, source)?;
        let n = self.active.len();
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

    pub fn solve(&self) -> Result<CurrentSolution> {
        let g = &self.model.grid;
        let n = g.n_nodes();
        let free: Vec<bool> = (0..n).map(|i| self.active[i] && self.term[i] < 0).collect();
        let (map, nfree) = number_free(&free);
        let mut v = vec![0.0; n];
        for i in 0..n {
            if self.term[i] >= 0 {
                v[i] = self.terminals[self.term[i] as usize].voltage;
            }
        }
        if nfree > 0 {
            let kp = self.k.apply_vec(&v);
            let rhs: Vec<f64> = (0..n).filter(|i| free[*i]).map(|i| -kp[i]).collect();
            let x = Direct::cholesky(&self.k.assemble(&map, &map, nfree, nfree))?.solve(&rhs);
            let mut q = 0;
            for i in 0..n {
                if free[i] {
                    v[i] = x[q];
                    q += 1;
                }
            }
        }
        let kv = self.k.apply_vec(&v);
        let mut currents = vec![0.0; self.terminals.len()];
        for i in 0..n {
            if self.term[i] >= 0 {
                currents[self.term[i] as usize] += kv[i];
            }
        }
        // heat of each element: v_e^T K_e v_e / volume
        let ms = self.k.msize();
        let mut heat = vec![0.0; g.n_elems()];
        let mut power = 0.0;
        for e in 0..g.n_elems() {
            let id = self.k.eidx[e];
            if id == 0 {
                continue;
            }
            let ke = &self.k.table[(id as usize - 1) * ms..id as usize * ms];
            let nodes = g.elem_nodes(e);
            let mut p = 0.0;
            for a in 0..8 {
                for b in 0..8 {
                    p += v[nodes[a]] * ke[a * 8 + b] * v[nodes[b]];
                }
            }
            let fill = self.model.fill[e] as f64;
            power += p * fill;
            // per unit volume of material
            heat[e] = p / g.elem_volume(e);
        }
        Ok(CurrentSolution { v, currents, heat, power })
    }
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
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [L, W, W], cell: CellSize::PerAxis([L / n as f64, W, W]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [L, W, W] }, material: "m".into() }], min_fill: 1e-3 }).unwrap()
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
}
