//! Electromechanics: a structure deformed by electrostatic forces whose
//! field depends on the deformation. Equilibrium under a bias voltage,
//! pull-in, the softening of the modes by the field and the equivalent
//! circuit of an electrostatic resonator.
//!
//! The mechanics is linear; the nonlinearity is the field in the deformed
//! gap, solved on a mesh that moves with the structure.

use crate::estat::{Estat, EstatSolution};
use crate::linsolve::Direct;
use crate::mech::{Mech, ModalResult};
use crate::model::Region;
use anyhow::{Result, bail};
use num_complex::Complex64;

pub struct Emech<'a, 'm> {
    pub mech: &'a Mech<'m>,
    pub estat: &'a Estat<'m>,
    fact: Direct<f64>,
}

#[derive(Clone, Debug)]
pub struct BiasResult {
    /// Displacement of the structure (lattice vector).
    pub u: Vec<f64>,
    pub field: EstatSolution,
    pub iterations: usize,
}

#[derive(Clone, Debug)]
pub struct PullIn {
    /// Factor on the terminal voltages at which the equilibrium is lost.
    pub scale: f64,
    /// Displacement of the control point at pull-in (m).
    pub displacement: f64,
    /// Equilibrium curve: (displacement of the control point, voltage factor).
    pub curve: Vec<(f64, f64)>,
    /// Lattice entry of the control point.
    pub control: usize,
    /// False when the voltage was still rising at the end of the travel.
    pub found: bool,
}

/// The Butterworth-Van Dyke equivalent circuit of one mode of an
/// electrostatic resonator seen from a terminal: `c0` in parallel with the
/// series branch `rm`, `lm`, `cm`.
#[derive(Clone, Copy, Debug)]
pub struct Motional {
    /// Static capacitance of the terminal (F).
    pub c0: f64,
    /// Electromechanical transduction factor (C per unit modal amplitude).
    pub eta: f64,
    pub rm: f64,
    pub lm: f64,
    pub cm: f64,
    /// Resonance frequency with the electrostatic softening (Hz).
    pub freq: f64,
}

/// The response of a biased structure to a small voltage on one terminal,
/// in the basis of its modes.
#[derive(Clone, Debug)]
pub struct SmallSignal {
    /// Admittance of the terminal at each frequency (S).
    pub admittance: Vec<Complex64>,
    /// Amplitude of each mode per volt, at each frequency.
    pub amplitudes: Vec<Vec<Complex64>>,
    /// Capacitance of the terminal at the bias state (F).
    pub c0: f64,
    /// Transduction factor of each mode (C per unit modal amplitude; also
    /// the modal force per volt).
    pub eta: Vec<f64>,
    /// Eigenfrequencies with the field in place (Hz).
    pub freqs: Vec<f64>,
}

impl<'a, 'm> Emech<'a, 'm> {
    pub fn new(mech: &'a Mech<'m>, estat: &'a Estat<'m>) -> Result<Emech<'a, 'm>> {
        if !mech.is_constrained() {
            bail!("electromechanics needs a structure constrained against rigid motion");
        }
        if mech.prescribed.iter().any(|v| *v != 0.0) {
            bail!("electromechanics does not support prescribed non-zero displacements");
        }
        let fact = Direct::spd_or_lu(&mech.assemble(&mech.k))?;
        Ok(Emech { mech, estat, fact })
    }

    /// `K^-1 f` on the lattice.
    fn mech_solve(&self, f: &[f64]) -> Vec<f64> {
        let rhs: Vec<f64> = (0..f.len()).filter(|d| self.mech.free[*d]).map(|d| f[d]).collect();
        let x = self.fact.solve(&rhs);
        let mut u = vec![0.0; f.len()];
        let mut q = 0;
        for d in 0..f.len() {
            if self.mech.free[d] {
                u[d] = x[q];
                q += 1;
            }
        }
        u
    }

    /// Field and electrostatic forces on the structure deformed by `u`, with
    /// the terminal voltages scaled by `scale`.
    pub fn field_and_forces(&self, u: &[f64], scale: f64) -> Result<(EstatSolution, Vec<f64>)> {
        let moved = u.iter().any(|v| *v != 0.0);
        let d = if moved { Some(self.estat.mesh_displacement(&self.mech.active, u)?) } else { None };
        let sol = self.estat.solve(scale, d.as_deref())?;
        let mut f = self.estat.forces(&sol.phi, d.as_deref());
        for (i, fi) in f.iter_mut().enumerate() {
            if !self.mech.active[i / 3] {
                *fi = 0.0;
            }
        }
        Ok((sol, f))
    }

    /// Equilibrium with the terminal voltages scaled by `scale` and the
    /// optional mechanical load `f_mech`, by a relaxed fixed-point iteration.
    /// Fails beyond pull-in (no equilibrium).
    pub fn solve_bias(&self, scale: f64, f_mech: Option<&[f64]>, tol: f64, max_iter: usize) -> Result<BiasResult> {
        let n = self.mech.n_lattice();
        let mut u = vec![0.0; n];
        let mut prev: Option<Vec<f64>> = None;
        let mut omega = 1.0f64;
        for it in 0..max_iter {
            let (sol, mut f) = self.field_and_forces(&u, scale).map_err(|e| anyhow::anyhow!("no equilibrium at this voltage (pulled in): {e}"))?;
            if let Some(fm) = f_mech {
                for d in 0..n {
                    f[d] += fm[d];
                }
            }
            let un = self.mech_solve(&f);
            let r: Vec<f64> = (0..n).map(|d| un[d] - u[d]).collect();
            let (rn, unn) = (crate::sparse::norm(&r), crate::sparse::norm(&un));
            if rn <= tol * unn.max(1e-300) {
                return Ok(BiasResult { u: un, field: sol, iterations: it + 1 });
            }
            // Aitken relaxation
            if let Some(p) = &prev {
                let dr: Vec<f64> = (0..n).map(|d| r[d] - p[d]).collect();
                let den = crate::sparse::dot(&dr, &dr);
                if den > 0.0 {
                    omega = (-omega * crate::sparse::dot(p, &dr) / den).clamp(0.05, 1.5);
                }
            }
            for d in 0..n {
                u[d] += omega * r[d];
            }
            prev = Some(r);
        }
        bail!("the bias iteration did not converge in {max_iter} iterations: the voltage is at or beyond pull-in")
    }

    /// Equilibrium with the terminal voltages scaled by `scale`, starting
    /// from the displacement `start`, for a structure that may rest on stops
    /// or on itself (`contact`). Beyond pull-in a structure without a stop
    /// has no equilibrium; one with a stop comes to rest on it, and stays
    /// there, as the voltage is lowered again, until the field no longer
    /// holds it: started from the state of the last voltage, this follows
    /// both branches of the hysteresis of a switch.
    ///
    /// The stop must leave some air between the electrodes (a bump, a
    /// dielectric layer): the field is solved on the mesh of the gap.
    pub fn solve_bias_from(&self, start: &[f64], scale: f64, f_mech: Option<&[f64]>, contact: &mut crate::nonlinear::Nonlinear, tol: f64, max_iter: usize) -> Result<(BiasResult, crate::nonlinear::StepInfo)> {
        let n = self.mech.n_lattice();
        let mut u = start.to_vec();
        let mut prev: Option<Vec<f64>> = None;
        let mut omega = 1.0f64;
        for it in 0..max_iter {
            let (sol, mut f) = self.field_and_forces(&u, scale).map_err(|e| anyhow::anyhow!("the gap closes at this voltage: give the stop a gap that leaves air between the electrodes ({e})"))?;
            if let Some(fm) = f_mech {
                for d in 0..n {
                    f[d] += fm[d];
                }
            }
            let mut un = u.clone();
            let info = contact.equilibrium(&mut un, &f, 1.0, None, 0.0)?;
            let r: Vec<f64> = (0..n).map(|d| un[d] - u[d]).collect();
            let (rn, unn) = (crate::sparse::norm(&r), crate::sparse::norm(&un));
            if rn <= tol * unn.max(1e-300) {
                return Ok((BiasResult { u: un, field: sol, iterations: it + 1 }, info));
            }
            // Aitken relaxation
            if let Some(p) = &prev {
                let dr: Vec<f64> = (0..n).map(|d| r[d] - p[d]).collect();
                let den = crate::sparse::dot(&dr, &dr);
                if den > 0.0 {
                    omega = (-omega * crate::sparse::dot(p, &dr) / den).clamp(0.05, 1.0);
                }
            }
            for d in 0..n {
                u[d] += omega * r[d];
            }
            prev = Some(r);
        }
        bail!("the bias iteration with contact did not converge in {max_iter} iterations")
    }

    /// Pull-in by displacement iteration: the displacement of a control point
    /// is stepped over `travel` (m) in `steps` steps and the voltage that
    /// holds each position is solved for; pull-in is the maximum of that
    /// curve. The control point is the node of `control` (the whole structure
    /// by default) that the field moves most.
    pub fn pull_in(&self, travel: f64, steps: usize, control: Option<&Region>, f_mech: Option<&[f64]>) -> Result<PullIn> {
        let n = self.mech.n_lattice();
        let u0 = match f_mech {
            Some(f) => self.mech_solve(f),
            None => vec![0.0; n],
        };
        let (_, f1) = self.field_and_forces(&u0, 1.0)?;
        let u1 = self.mech_solve(&f1);
        let allowed: Option<Vec<usize>> = match control {
            Some(r) => Some(r.nodes(self.mech.model, Some(&self.mech.active))?),
            None => None,
        };
        let cands: Vec<usize> = match &allowed {
            Some(nodes) => nodes.iter().flat_map(|n| [3 * n, 3 * n + 1, 3 * n + 2]).collect(),
            None => (0..n).collect(),
        };
        let c = cands.iter().copied().max_by(|a, b| u1[*a].abs().partial_cmp(&u1[*b].abs()).unwrap()).unwrap_or(0);
        if u1[c] == 0.0 {
            bail!("the electrostatic forces do not move the structure: check the terminals and voltages");
        }
        let sign = u1[c].signum();
        let mut curve = vec![(0.0, 0.0)];
        let mut u = u0.clone();
        let mut s2 = 0.0;
        for step in 1..=steps {
            let delta = sign * travel * step as f64 / steps as f64;
            let mut ok = false;
            let mut last = f64::INFINITY;
            for _ in 0..200 {
                let f1 = match self.field_and_forces(&u, 1.0) {
                    Ok((_, f)) => f,
                    Err(e) => {
                        log::debug!("pull-in search stopped at a displacement of {delta:e} m: {e}");
                        break;
                    }
                };
                let u1 = self.mech_solve(&f1);
                let new = (delta - u0[c]) / u1[c];
                for d in 0..n {
                    u[d] = u0[d] + new * u1[d];
                }
                let change = (new - s2).abs() / new.abs();
                s2 = new;
                // converged, or stalled at the accuracy of the linear solves
                if change <= 1e-8 || (change <= 1e-5 && change >= last) {
                    ok = true;
                    break;
                }
                last = change;
            }
            if !ok || s2 <= 0.0 {
                break;
            }
            curve.push((delta.abs(), s2.sqrt()));
        }
        // maximum of the curve, refined by a parabola through its neighbours
        let imax = (0..curve.len()).max_by(|a, b| curve[*a].1.partial_cmp(&curve[*b].1).unwrap()).unwrap();
        let found = imax > 0 && imax + 1 < curve.len();
        let (mut scale, mut disp) = (curve[imax].1, curve[imax].0);
        if found {
            let (x0, y0) = curve[imax - 1];
            let (x1, y1) = curve[imax];
            let (x2, y2) = curve[imax + 1];
            let den = (x0 - x1) * (x0 - x2) * (x1 - x2);
            let a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den;
            let b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den;
            let cc = (x1 * x2 * (x1 - x2) * y0 + x2 * x0 * (x2 - x0) * y1 + x0 * x1 * (x0 - x1) * y2) / den;
            if a < 0.0 {
                disp = -b / (2.0 * a);
                scale = cc - b * b / (4.0 * a);
            }
        }
        Ok(PullIn { scale, displacement: disp, curve, control: c, found })
    }

    /// Change of `omega^2` of each mode by the field at the bias state `u`
    /// (terminal voltages scaled by `scale`): minus the derivative of the
    /// electrostatic force along the mode, by central differences. Negative
    /// values soften the mode.
    pub fn softening(&self, u: &[f64], scale: f64, modes: &ModalResult) -> Result<Vec<f64>> {
        let n = self.mech.n_lattice();
        let h = self.mech.model.grid.min_cell();
        let mut out = vec![];
        for s in &modes.shapes {
            let top = s.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let a = 1e-3 * h / top;
            let up: Vec<f64> = (0..n).map(|d| u[d] + a * s[d]).collect();
            let dn: Vec<f64> = (0..n).map(|d| u[d] - a * s[d]).collect();
            let (_, fp) = self.field_and_forces(&up, scale)?;
            let (_, fm) = self.field_and_forces(&dn, scale)?;
            let df: f64 = (0..n).map(|d| s[d] * (fp[d] - fm[d])).sum::<f64>() / (2.0 * a);
            out.push(-df);
        }
        Ok(out)
    }

    /// The response to a small voltage on `terminal` on top of the bias
    /// state `u` (terminal voltages scaled by `scale`), at `freqs` (Hz),
    /// with the modes `modes` as the basis and the quality factor `q` for
    /// each. The field couples the modes (its stiffness is a full matrix
    /// between them) and each to the terminal:
    ///
    /// `(Lambda + S - w^2 + i w D) a = eta v`, `charge = C0 v + eta . a`,
    ///
    /// so the admittance is `i w (C0 + eta . a / v)`. `S` and `eta` are the
    /// derivatives of the modal electrostatic forces along the modes and
    /// against the voltage, by central differences on the moving mesh.
    pub fn small_signal(&self, u: &[f64], scale: f64, modes: &ModalResult, terminal: usize, freqs: &[f64], q: f64) -> Result<SmallSignal> {
        let n = self.mech.n_lattice();
        let nm = modes.shapes.len();
        if nm == 0 {
            bail!("the small-signal response needs modes");
        }
        if terminal >= self.estat.terminals.len() || self.estat.terminals[terminal].floating {
            bail!("the small-signal response is seen from a driven terminal");
        }
        let h = self.mech.model.grid.min_cell();
        let project = |f: &[f64]| -> Vec<f64> { modes.shapes.iter().map(|s| crate::sparse::dot(s, f)).collect() };
        // stiffness of the field between the modes
        let mut s = vec![0.0; nm * nm];
        for (j, shape) in modes.shapes.iter().enumerate() {
            let top = shape.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let a = 1e-3 * h / top;
            let up: Vec<f64> = (0..n).map(|d| u[d] + a * shape[d]).collect();
            let dn: Vec<f64> = (0..n).map(|d| u[d] - a * shape[d]).collect();
            let (fp, fm) = (project(&self.field_and_forces(&up, scale)?.1), project(&self.field_and_forces(&dn, scale)?.1));
            for i in 0..nm {
                s[i * nm + j] = -(fp[i] - fm[i]) / (2.0 * a);
            }
        }
        for i in 0..nm {
            for j in 0..i {
                let m = 0.5 * (s[i * nm + j] + s[j * nm + i]);
                s[i * nm + j] = m;
                s[j * nm + i] = m;
            }
        }
        // force of each mode per volt on the terminal (the forces are quadratic in the voltages: the difference is exact)
        let moved = u.iter().any(|v| *v != 0.0);
        let d = if moved { Some(self.estat.mesh_displacement(&self.mech.active, u)?) } else { None };
        let volts: Vec<f64> = self.estat.terminals.iter().map(|t| t.voltage * scale).collect();
        let forces_at = |dv: f64| -> Result<Vec<f64>> {
            let mut v = volts.clone();
            v[terminal] += dv;
            let sol = self.estat.solve_volts(&v, d.as_deref())?;
            let mut f = self.estat.forces(&sol.phi, d.as_deref());
            for (i, fi) in f.iter_mut().enumerate() {
                if !self.mech.active[i / 3] {
                    *fi = 0.0;
                }
            }
            Ok(project(&f))
        };
        let (fp, fm) = (forces_at(1.0)?, forces_at(-1.0)?);
        let eta: Vec<f64> = (0..nm).map(|i| 0.5 * (fp[i] - fm[i])).collect();
        let c0 = self.estat.capacitance(d.as_deref())?[terminal][terminal];
        // the modes with the field: eigenvalues of Lambda + S
        let stiff = |i: usize, j: usize| s[i * nm + j] + if i == j { modes.lambda[i] } else { 0.0 };
        let top = modes.lambda.iter().fold(1e-300f64, |m, l| m.max(l.abs()));
        let ev = faer::Mat::<f64>::from_fn(nm, nm, |i, j| stiff(i, j) / top).eigenvalues().map_err(|e| anyhow::anyhow!("the eigenvalues of the biased modes: {e:?}"))?;
        let mut biased: Vec<f64> = ev.iter().map(|e| (e.re * top).max(0.0).sqrt() / (2.0 * std::f64::consts::PI)).collect();
        biased.sort_by(|a, b| a.total_cmp(b));
        let (mut admittance, mut amplitudes) = (vec![], vec![]);
        for fr in freqs {
            let w = 2.0 * std::f64::consts::PI * fr;
            let mut a: Vec<Complex64> = (0..nm * nm).map(|k| {
                let (i, j) = (k / nm, k % nm);
                let mut v = Complex64::new(stiff(i, j), 0.0);
                if i == j {
                    v += Complex64::new(-w * w, w * stiff(i, i).max(0.0).sqrt() / q);
                }
                v
            }).collect();
            let mut b: Vec<Complex64> = eta.iter().map(|e| Complex64::new(*e, 0.0)).collect();
            if !crate::scalar::dense_solve(&mut a, nm, &mut b, 1) {
                bail!("the small-signal response is singular at {fr} Hz: give the modes a finite quality factor");
            }
            let motion: Complex64 = eta.iter().zip(&b).map(|(e, x)| x * *e).sum();
            admittance.push(Complex64::new(0.0, w) * (motion + c0));
            amplitudes.push(b);
        }
        Ok(SmallSignal { admittance, amplitudes, c0, eta, freqs: biased })
    }

    /// Equivalent circuit of mode `mode` seen from terminal `terminal` at
    /// the bias state `u` (terminal voltages scaled by `scale`), with quality
    /// factor `q`.
    pub fn motional(&self, u: &[f64], scale: f64, modes: &ModalResult, mode: usize, terminal: usize, q: f64) -> Result<Motional> {
        let n = self.mech.n_lattice();
        let s = &modes.shapes[mode];
        let h = self.mech.model.grid.min_cell();
        let top = s.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let a = 1e-3 * h / top;
        let cap = |uu: &[f64]| -> Result<f64> {
            let d = self.estat.mesh_displacement(&self.mech.active, uu)?;
            Ok(self.estat.capacitance(Some(&d))?[terminal][terminal])
        };
        let up: Vec<f64> = (0..n).map(|d| u[d] + a * s[d]).collect();
        let dn: Vec<f64> = (0..n).map(|d| u[d] - a * s[d]).collect();
        let dcdq = (cap(&up)? - cap(&dn)?) / (2.0 * a);
        let c0 = cap(u)?;
        let vbias = self.estat.terminals[terminal].voltage * scale;
        let eta = vbias * dcdq;
        let lam = modes.lambda[mode] + self.softening(u, scale, &ModalResult { freqs: vec![modes.freqs[mode]], lambda: vec![modes.lambda[mode]], shapes: vec![s.clone()], effective_mass: vec![modes.effective_mass[mode]], info: None })?[0];
        if eta == 0.0 || lam <= 0.0 {
            bail!("mode {mode} is not transduced by terminal {terminal} at this bias (or is unstable)");
        }
        // unit modal mass: m = 1, k = lambda
        Ok(Motional { c0, eta, lm: 1.0 / (eta * eta), cm: eta * eta / lam, rm: lam.sqrt() / (q * eta * eta), freq: lam.sqrt() / (2.0 * std::f64::consts::PI) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estat::Terminal;
    use crate::geometry::Shape;
    use crate::material::{EPS0, Material};
    use crate::mech::Fixed;
    use crate::model::{Body, CellSize, GridSpec, Model, ModelSpec};
    use std::collections::BTreeMap;

    const A: f64 = 10e-6;
    const T: f64 = 1e-6;
    const GAP: f64 = 2e-6;
    const LS: f64 = 2e-6;
    const ES: f64 = 1e6;

    /// A stiff plate hanging from a soft elastic layer (Poisson ratio 0)
    /// above a fixed plate: the textbook parallel-plate actuator on a spring.
    fn actuator() -> Model {
        let mut materials = BTreeMap::new();
        materials.insert("metal".to_string(), Material::isotropic("metal", 1e12, 0.0, 2700.0).with_conductivity(3.5e7));
        materials.insert("soft".to_string(), Material::isotropic("soft", ES, 0.0, 1000.0));
        let bodies = vec![
            Body { shape: Shape::Box { min: [0.0, 0.0, 0.0], max: [A, A, T] }, material: "metal".into() },
            Body { shape: Shape::Box { min: [0.0, 0.0, T + GAP], max: [A, A, 2.0 * T + GAP] }, material: "metal".into() },
            Body { shape: Shape::Box { min: [0.0, 0.0, 2.0 * T + GAP], max: [A, A, 2.0 * T + GAP + LS] }, material: "soft".into() },
        ];
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [A, A, 2.0 * T + GAP + LS], cell: CellSize::PerAxis([A / 2.0, A / 2.0, GAP / 8.0]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap()
    }

    fn setup(model: &Model) -> (Mech<'_>, Estat<'_>) {
        let fixed = [Fixed::clamp(Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, T])), Fixed::clamp(Region::boxed([-1.0, -1.0, 2.0 * T + GAP + LS], [1.0, 1.0, 1.0]))];
        let mech = Mech::new(model, &fixed, true).unwrap();
        let terminals = [
            Terminal { name: "bottom".into(), region: Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, T]), voltage: 0.0, floating: false },
            Terminal { name: "top".into(), region: Region::boxed([-1.0, -1.0, T + GAP], [1.0, 1.0, 2.0 * T + GAP]), voltage: 1.0, floating: false },
        ];
        let estat = Estat::new(model, &terminals, &Region::boxed([-1.0, -1.0, T], [1.0, 1.0, T + GAP])).unwrap();
        (mech, estat)
    }

    #[test]
    fn pull_in_of_a_parallel_plate_actuator() {
        let model = actuator();
        let (mech, estat) = setup(&model);
        let em = Emech::new(&mech, &estat).unwrap();
        let area = A * A;
        let k = ES * area / LS;
        let v_pi = (8.0 * k * GAP.powi(3) / (27.0 * EPS0 * area)).sqrt();
        let p = em.pull_in(0.6 * GAP, 24, None, None).unwrap();
        assert!(p.found, "curve {:?} control {} v_pi {v_pi}", p.curve, p.control);
        assert!((p.scale - v_pi).abs() < 2e-3 * v_pi, "pull-in {} V vs {v_pi} V", p.scale);
        assert!((p.displacement - GAP / 3.0).abs() < 0.02 * GAP, "travel {} vs {}", p.displacement, GAP / 3.0);
        // below pull-in the bias iteration finds the stable root of
        // k x = eps A V^2 / (2 (g - x)^2)
        let v = 0.8 * v_pi;
        let b = em.solve_bias(v, None, 1e-9, 200).unwrap();
        let mut x = 0.0;
        for _ in 0..200 {
            x = EPS0 * area * v * v / (2.0 * k * (GAP - x).powi(2));
        }
        let g = &model.grid;
        let plate = g.node(1, 1, g.z.iter().position(|z| (z - (T + GAP)).abs() < 1e-12).unwrap());
        assert!((-b.u[3 * plate + 2] - x).abs() < 1e-3 * x, "{} vs {x}", -b.u[3 * plate + 2]);
        // beyond pull-in there is no equilibrium
        assert!(em.solve_bias(1.05 * v_pi, None, 1e-9, 200).is_err());
    }

    #[test]
    fn field_softens_the_plate_mode() {
        let model = actuator();
        let (mech, estat) = setup(&model);
        let em = Emech::new(&mech, &estat).unwrap();
        let area = A * A;
        let k = ES * area / LS;
        let v_pi = (8.0 * k * GAP.powi(3) / (27.0 * EPS0 * area)).sqrt();
        let v = 0.6 * v_pi;
        let b = em.solve_bias(v, None, 1e-10, 200).unwrap();
        // the bounce mode: the one with the largest effective mass along z
        // (the plate also shears and rocks on the layer at lower frequencies)
        let all = mech.modal(6, None, None).unwrap();
        let i = (0..all.freqs.len()).max_by(|a, b| all.effective_mass[*a][2].partial_cmp(&all.effective_mass[*b][2]).unwrap()).unwrap();
        let modes = ModalResult { freqs: vec![all.freqs[i]], lambda: vec![all.lambda[i]], shapes: vec![all.shapes[i].clone()], effective_mass: vec![all.effective_mass[i]], info: None };
        let g = &model.grid;
        let plate = g.node(1, 1, g.z.iter().position(|z| (z - (T + GAP)).abs() < 1e-12).unwrap());
        let gd = GAP + b.u[3 * plate + 2];
        let phi_p = modes.shapes[0][3 * plate + 2];
        let exact = -EPS0 * area * v * v / gd.powi(3) * phi_p * phi_p;
        let dl = em.softening(&b.u, v, &modes).unwrap()[0];
        assert!((dl - exact).abs() < 1e-3 * exact.abs(), "{dl} vs {exact}");
        // transduction: eta = V dC/dx phi_p, with dC/dx = eps A / g^2
        let mo = em.motional(&b.u, v, &modes, 0, 1, 1000.0).unwrap();
        let eta = v * EPS0 * area / (gd * gd) * phi_p;
        assert!((mo.eta.abs() - eta.abs()).abs() < 1e-3 * eta.abs(), "{} vs {eta}", mo.eta);
        assert!((mo.c0 - EPS0 * area / gd).abs() < 1e-6 * mo.c0);
        // series resonance of the motional branch is the softened mode
        let fs = 1.0 / (2.0 * std::f64::consts::PI * (mo.lm * mo.cm).sqrt());
        assert!((fs - mo.freq).abs() < 1e-9 * fs);
        assert!(mo.freq < modes.freqs[0]);
        // With a stop 1.6 um under the plate (80 % of the gap) the plate comes to rest on it beyond pull-in, and
        // stays down as the voltage is lowered, until the field no longer holds it against the spring:
        // eps A V^2 / (2 g^2) = k x, at 46 % of the pull-in voltage.
        let travel = 0.8 * GAP;
        let stop = crate::nonlinear::Stop { region: Region::boxed([-1.0, -1.0, T + GAP], [1.0, 1.0, T + GAP]), face: "z-".into(), gap: travel };
        let mut nl = crate::nonlinear::Nonlinear::new(&mech, false, &[stop], &[]).unwrap();
        let left = GAP - travel;
        let release = (2.0 * k * travel * left * left / (EPS0 * area)).sqrt();
        assert!((release / v_pi - 0.4648).abs() < 1e-3);
        let mut state = vec![0.0; mech.n_lattice()];
        // up past pull-in, then down past release: (factor on the pull-in voltage, whether the plate is down)
        let history = [(0.5, false), (0.9, false), (1.1, true), (1.3, true), (1.0, true), (0.9, true), (0.6, true), (1.05 * release / v_pi, true), (0.95 * release / v_pi, false), (0.9, false)];
        for (factor, is_down) in history {
            let (bias, info) = em.solve_bias_from(&state, factor * v_pi, None, &mut nl, 1e-10, 500).unwrap();
            let x = -bias.u[3 * plate + 2];
            let volts = factor * v_pi;
            assert_eq!(info.touching > 0, is_down, "at {factor} of the pull-in voltage");
            if is_down {
                // on the stop: the wall carries what the spring does not
                let want = EPS0 * area * volts * volts / (2.0 * left * left) - k * travel;
                assert!((x - travel).abs() < 1e-6 * travel, "{x} vs {travel} at {volts}");
                assert!((info.contact_force - want).abs() < 2e-3 * want.abs().max(1e-3 * k * travel), "{} vs {want} at {volts}", info.contact_force);
                let cap = estat.capacitance(Some(&estat.mesh_displacement(&mech.active, &bias.u).unwrap())).unwrap()[1][1];
                assert!((cap - EPS0 * area / left).abs() < 1e-5 * cap);
            } else {
                // free: the equilibrium of the spring against the field
                assert!((k * x - EPS0 * area * volts * volts / (2.0 * (GAP - x).powi(2))).abs() < 1e-3 * k * x, "{x} at {volts}");
            }
            state = bias.u;
        }
        // the response to a small voltage on top of the bias, with all six modes as the basis: the plate on its
        // spring softened by the field, i w (C0 + eta^2 / (k - w^2 + i w sqrt(k) / Q))
        let q = 50.0;
        let lam = modes.lambda[0] + exact;
        let f0 = lam.sqrt() / (2.0 * std::f64::consts::PI);
        let freqs = [0.2 * f0, 0.98 * f0, f0, 1.03 * f0, 3.0 * f0];
        let ss = em.small_signal(&b.u, v, &all, 1, &freqs, q).unwrap();
        for (fr, y) in freqs.iter().zip(&ss.admittance) {
            let w = 2.0 * std::f64::consts::PI * fr;
            let want = Complex64::new(0.0, w) * (EPS0 * area / gd + eta * eta / Complex64::new(lam - w * w, w * lam.sqrt() / q));
            assert!((y - want).norm() < 5e-3 * want.norm(), "{y} vs {want} at {fr}");
        }
        assert!(ss.freqs.iter().any(|f| (f - f0).abs() < 1e-3 * f0), "{:?} vs {f0}", ss.freqs);
        // per volt the plate moves by eta / (k - w^2 + ...) times its shape
        let moved: Complex64 = ss.amplitudes[0].iter().zip(&all.shapes).map(|(a, s)| a * s[3 * plate + 2]).sum();
        let w = 2.0 * std::f64::consts::PI * freqs[0];
        assert!((moved.norm() - (eta * phi_p / (lam - w * w)).abs()).abs() < 5e-3 * moved.norm(), "{moved}");
    }
}
