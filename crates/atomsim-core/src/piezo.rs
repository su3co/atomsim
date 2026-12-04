//! Piezoelectricity: displacements coupled to the electric potential in the
//! piezoelectric materials (stress-charge form). Static actuation and
//! sensing, eigenfrequencies with short- or open-circuited electrodes
//! (resonance and anti-resonance) and the electrical admittance of a
//! resonator.
//!
//! The potential is solved in the materials that have a `piezo` matrix (a
//! zero matrix makes a plain dielectric part of the electrical problem).
//! Electrodes are terminals: node sets at one potential, driven or floating.

use crate::blockop::{BlockOp, active_nodes, build_table, number_free};
use crate::eigen::{EigOptions, lanczos};
use crate::element::piezo_brick;
use crate::estat::Terminal;
use crate::linsolve::Direct;
use crate::mech::{Damping, Mech};
use crate::sparse::{Csr, bmat};
use anyhow::{Result, bail};
use num_complex::Complex64;

pub struct Piezo<'a, 'm> {
    pub mech: &'a Mech<'m>,
    pub terminals: Vec<Terminal>,
    /// Coupling: force on the displacements per unit potential (3 x 1).
    pub kup: BlockOp<f64>,
    /// Its transpose (1 x 3).
    pub kpu: BlockOp<f64>,
    /// Dielectric stiffness (1 x 1), positive definite.
    pub kpp: BlockOp<f64>,
    /// Nodes that carry a potential.
    pub active: Vec<bool>,
    /// Terminal of each node (-1: none).
    pub term: Vec<i32>,
    /// The coupling and the dielectric stiffness times the loss tangents of
    /// their materials (when a material has one).
    losses: Option<(BlockOp<f64>, BlockOp<f64>, BlockOp<f64>)>,
}

#[derive(Clone, Debug)]
pub struct PiezoSolution {
    /// Displacements (lattice vector, 3 per node).
    pub u: Vec<f64>,
    /// Potential per node.
    pub phi: Vec<f64>,
    /// Potential of each terminal.
    pub volts: Vec<f64>,
    /// Charge on each terminal (C).
    pub charges: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct PiezoModes {
    pub freqs: Vec<f64>,
    pub lambda: Vec<f64>,
    /// Displacement shapes (lattice vectors), unit modal mass.
    pub shapes: Vec<Vec<f64>>,
    /// Potential of each mode per node.
    pub potentials: Vec<Vec<f64>>,
}

/// The numbering of the coupled unknowns for one electrical configuration.
struct Layout {
    nu: usize,
    /// potential unknowns: free nodes, then one per floating terminal
    np: usize,
    /// unknown of each potential node before merging (-1: driven or inactive)
    sep: Vec<i32>,
    nsep: usize,
    /// merged unknown (offset by `nu`) of each separate potential unknown
    merge: Vec<usize>,
}

impl<'a, 'm> Piezo<'a, 'm> {
    pub fn new(mech: &'a Mech<'m>, terminals: &[Terminal]) -> Result<Piezo<'a, 'm>> {
        let model = mech.model;
        let grid = &model.grid;
        let key = |e: usize| if mech.k.eidx[e] != 0 && model.material(e).unwrap().piezo.is_some() { Some(model.mat[e] as u32) } else { None };
        let brick = |h: [f64; 3], m: u32| {
            let mat = &model.materials[m as usize - 1];
            piezo_brick::<f64>(h, mat.stiffness.as_ref().unwrap(), mat.piezo.as_ref().unwrap(), &mat.eps_abs())
        };
        let (eidx, kup_t) = build_table(grid, &mech.classes, key, |h, m| brick(h, m).kup);
        if eidx.iter().all(|i| *i == 0) {
            bail!("the model has no piezoelectric material");
        }
        let (_, kpp_t) = build_table(grid, &mech.classes, key, |h, m| brick(h, m).kpp);
        // the same blocks times the loss tangents of each material: the imaginary parts of the permittivity and of the coupling
        let (_, kpp_loss_t) = build_table(grid, &mech.classes, key, |h, m| brick(h, m).kpp.iter().map(|v| v * model.materials[m as usize - 1].dielectric_loss).collect());
        let (_, kup_loss_t) = build_table(grid, &mech.classes, key, |h, m| brick(h, m).kup.iter().map(|v| v * model.materials[m as usize - 1].piezo_loss).collect());
        let (_, kpu_loss_t) = build_table(grid, &mech.classes, key, |h, m| {
            let k = brick(h, m).kup;
            let tan = model.materials[m as usize - 1].piezo_loss;
            let mut t = vec![0.0; 8 * 24];
            for r in 0..24 {
                for c in 0..8 {
                    t[c * 24 + r] = k[r * 8 + c] * tan;
                }
            }
            t
        });
        let (_, kpu_t) = build_table(grid, &mech.classes, key, |h, m| {
            let k = brick(h, m).kup;
            let mut t = vec![0.0; 8 * 24];
            for r in 0..24 {
                for c in 0..8 {
                    t[c * 24 + r] = k[r * 8 + c];
                }
            }
            t
        });
        let escale = mech.k.escale.clone();
        let nn = grid.nn();
        let kup = BlockOp { nn, dr: 3, dc: 1, kron: false, eidx: eidx.clone(), escale: escale.clone(), table: kup_t };
        let kpu = BlockOp { nn, dr: 1, dc: 3, kron: false, eidx: eidx.clone(), escale: escale.clone(), table: kpu_t };
        let lossy = model.materials.iter().any(|m| m.piezo.is_some() && (m.dielectric_loss != 0.0 || m.piezo_loss != 0.0));
        let kpp_loss = BlockOp { nn, dr: 1, dc: 1, kron: false, eidx: eidx.clone(), escale: escale.clone(), table: kpp_loss_t };
        let kup_loss = BlockOp { nn, dr: 3, dc: 1, kron: false, eidx: eidx.clone(), escale: escale.clone(), table: kup_loss_t };
        let kpu_loss = BlockOp { nn, dr: 1, dc: 3, kron: false, eidx: eidx.clone(), escale: escale.clone(), table: kpu_loss_t };
        let kpp = BlockOp { nn, dr: 1, dc: 1, kron: false, eidx, escale, table: kpp_t };
        let active = active_nodes(grid, &kpp.eidx);
        let mut term = vec![-1i32; grid.n_nodes()];
        for (t, tm) in terminals.iter().enumerate() {
            let nodes = tm.region.nodes(model, Some(&active))?;
            if nodes.is_empty() {
                bail!("terminal {:?} selects no node of the piezoelectric material", tm.name);
            }
            for n in nodes {
                term[n] = t as i32;
            }
        }
        Ok(Piezo { mech, terminals: terminals.to_vec(), kup, kpu, kpp, active, term, losses: lossy.then_some((kup_loss, kpu_loss, kpp_loss)) })
    }

    fn layout(&self, floating: &[bool]) -> Layout {
        let n = self.active.len();
        let free: Vec<bool> = (0..n).map(|i| self.active[i] && (self.term[i] < 0 || floating[self.term[i] as usize])).collect();
        let (sep, nsep) = number_free(&free);
        let nu = self.mech.nfree;
        // merged numbering: ordinary nodes first, then the floating terminals
        let fl: Vec<usize> = (0..floating.len()).filter(|t| floating[*t]).collect();
        let mut merge = vec![0usize; nsep];
        let mut next = 0;
        for i in 0..n {
            if sep[i] >= 0 && self.term[i] < 0 {
                merge[sep[i] as usize] = nu + next;
                next += 1;
            }
        }
        for i in 0..n {
            if sep[i] >= 0 && self.term[i] >= 0 {
                let rank = fl.iter().position(|t| *t == self.term[i] as usize).unwrap();
                merge[sep[i] as usize] = nu + next + rank;
            }
        }
        Layout { nu, np: next + fl.len(), sep, nsep, merge }
    }

    /// The coupled matrix `[Kuu Kup; Kpu -Kpp]` and the mass matrix on the
    /// merged unknowns. `kuu` replaces the stiffness (prestress, complex
    /// stiffness handled by the callers).
    fn matrices(&self, lay: &Layout) -> (Csr<f64>, Csr<f64>) {
        let mech = self.mech;
        let kuu = mech.assemble(&mech.k);
        let kup = self.kup.assemble(&mech.map, &lay.sep, lay.nu, lay.nsep);
        let kpu = self.kpu.assemble(&lay.sep, &mech.map, lay.nsep, lay.nu);
        let kpp = self.kpp.assemble(&lay.sep, &lay.sep, lay.nsep, lay.nsep).scaled(-1.0);
        let a = bmat(&[vec![Some(&kuu), Some(&kup)], vec![Some(&kpu), Some(&kpp)]], &[lay.nu, lay.nsep], &[lay.nu, lay.nsep]);
        let m = mech.assemble(&mech.m);
        let zero = Csr::<f64>::zeros(lay.nsep, lay.nsep);
        let b = bmat(&[vec![Some(&m), None], vec![None, Some(&zero)]], &[lay.nu, lay.nsep], &[lay.nu, lay.nsep]);
        let map: Vec<usize> = (0..lay.nu).chain(lay.merge.iter().copied()).collect();
        let nt = lay.nu + lay.np;
        (a.merged(&map, nt), b.merged(&map, nt))
    }

    /// Residual of the coupled equations for lattice fields `(u, phi)`:
    /// `(Kuu u + Kup phi, Kpu u - Kpp phi)`.
    fn residual(&self, u: &[f64], phi: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut ru = self.mech.k.apply_vec(u);
        let c = self.kup.apply_vec(phi);
        for i in 0..ru.len() {
            ru[i] += c[i];
        }
        let mut rp = self.kpu.apply_vec(u);
        let d = self.kpp.apply_vec(phi);
        for i in 0..rp.len() {
            rp[i] -= d[i];
        }
        (ru, rp)
    }

    fn gather(&self, lay: &Layout, ru: &[f64], rp: &[f64]) -> Vec<f64> {
        let mut b = vec![0.0; lay.nu + lay.np];
        let mut q = 0;
        for d in 0..ru.len() {
            if self.mech.free[d] {
                b[q] = ru[d];
                q += 1;
            }
        }
        for i in 0..rp.len() {
            if lay.sep[i] >= 0 {
                b[lay.merge[lay.sep[i] as usize]] += rp[i];
            }
        }
        b
    }

    fn scatter(&self, lay: &Layout, x: &[f64], u: &mut [f64], phi: &mut [f64]) {
        let mut q = 0;
        for d in 0..u.len() {
            if self.mech.free[d] {
                u[d] += x[q];
                q += 1;
            }
        }
        for i in 0..phi.len() {
            if lay.sep[i] >= 0 {
                phi[i] += x[lay.merge[lay.sep[i] as usize]];
            }
        }
    }

    /// Charges on the terminals for lattice fields `(u, phi)`.
    pub fn charges(&self, u: &[f64], phi: &[f64]) -> Vec<f64> {
        let (_, rp) = self.residual(u, phi);
        let mut q = vec![0.0; self.terminals.len()];
        for i in 0..rp.len() {
            if self.term[i] >= 0 {
                q[self.term[i] as usize] -= rp[i];
            }
        }
        q
    }

    fn floating(&self) -> Vec<bool> {
        self.terminals.iter().map(|t| t.floating).collect()
    }

    /// The charge on terminal `port` that the fields `(u, phi)` give through
    /// the blocks times the loss tangents (as `charges` does through the
    /// blocks themselves).
    fn loss_charge(&self, u: &[f64], phi: &[f64], port: usize) -> f64 {
        let Some((_, kpu_l, kpp_l)) = &self.losses else { return 0.0 };
        // residual of the potential equation through the primed blocks: Kpu' u - Kpp' phi
        let mut rp = kpu_l.apply_vec(u);
        let c = kpp_l.apply_vec(phi);
        let mut q = 0.0;
        for i in 0..rp.len() {
            rp[i] -= c[i];
            if self.term[i] == port as i32 {
                q -= rp[i];
            }
        }
        q
    }

    /// Static solution under the mechanical load `f` (lattice vector) with
    /// the terminals at their voltages (floating ones follow).
    pub fn solve_static(&self, f: &[f64]) -> Result<PiezoSolution> {
        let floating = self.floating();
        let lay = self.layout(&floating);
        let (a, _) = self.matrices(&lay);
        let n = self.active.len();
        let mut u = self.mech.prescribed.clone();
        let mut phi = vec![0.0; n];
        for i in 0..n {
            if self.term[i] >= 0 && !floating[self.term[i] as usize] {
                phi[i] = self.terminals[self.term[i] as usize].voltage;
            }
        }
        let (ru, rp) = self.residual(&u, &phi);
        let ru: Vec<f64> = (0..ru.len()).map(|d| f[d] - ru[d]).collect();
        let rp: Vec<f64> = rp.iter().map(|v| -v).collect();
        let x = Direct::lu_scaled(&a)?.solve(&self.gather(&lay, &ru, &rp));
        self.scatter(&lay, &x, &mut u, &mut phi);
        let charges = self.charges(&u, &phi);
        let volts = (0..self.terminals.len()).map(|t| (0..n).find(|i| self.term[*i] == t as i32).map_or(0.0, |i| phi[i])).collect();
        Ok(PiezoSolution { u, phi, volts, charges })
    }

    /// Eigenfrequencies with every driven terminal short-circuited (0 V) and
    /// the terminals flagged in `open` left open (floating). With all
    /// terminals shorted these are the resonances, with the driving terminal
    /// open the anti-resonances.
    pub fn modal(&self, nev: usize, open: &[bool], shift_hz: Option<f64>) -> Result<PiezoModes> {
        if open.len() != self.terminals.len() {
            bail!("one open/short flag per terminal is needed");
        }
        let lay = self.layout(open);
        let (a, b) = self.matrices(&lay);
        let sigma = match shift_hz {
            Some(f) => (2.0 * std::f64::consts::PI * f).powi(2),
            None if self.mech.is_constrained() => 0.0,
            None => {
                let (dk, dm) = (a.diagonal(), b.diagonal());
                let top = (0..lay.nu).map(|i| dk[i] / dm[i]).fold(0.0f64, f64::max);
                -1e-8 * top
            }
        };
        let shifted = if sigma == 0.0 { a.clone() } else { a.add_scaled(1.0, &b, -sigma) };
        let fact = Direct::lu_scaled(&shifted)?;
        let nt = lay.nu + lay.np;
        let r = lanczos(nt, sigma, &mut |v| fact.solve(v), &mut |x| b.matvec(x), &EigOptions { nev, ..Default::default() })?;
        let mut order: Vec<usize> = (0..r.values.len()).collect();
        order.sort_by(|p, q| r.values[*p].partial_cmp(&r.values[*q]).unwrap());
        let mut out = PiezoModes { freqs: vec![], lambda: vec![], shapes: vec![], potentials: vec![] };
        for i in order {
            let mut u = vec![0.0; self.mech.n_lattice()];
            let mut phi = vec![0.0; self.active.len()];
            self.scatter(&lay, &r.vectors[i], &mut u, &mut phi);
            out.freqs.push(r.values[i].max(0.0).sqrt() / (2.0 * std::f64::consts::PI));
            out.lambda.push(r.values[i]);
            out.shapes.push(u);
            out.potentials.push(phi);
        }
        Ok(out)
    }

    /// Admittance (S) seen at terminal `port` at each frequency (Hz): one
    /// volt on the port, the other driven terminals at 0 V, floating
    /// terminals floating. Losses: the material loss factors and `damping`.
    /// `visit` also receives the displacement amplitudes of each frequency.
    pub fn admittance(&self, port: usize, freqs: &[f64], damping: Damping, visit: &mut dyn FnMut(usize, &[Complex64])) -> Result<Vec<Complex64>> {
        let mech = self.mech;
        let floating = self.floating();
        if floating[port] {
            bail!("the port of an admittance must be a driven terminal");
        }
        let lay = self.layout(&floating);
        let (a, b) = self.matrices(&lay);
        let nt = lay.nu + lay.np;
        // imaginary part of the mechanical stiffness: loss factors
        let model = mech.model;
        let (_, eta_t) = build_table(&model.grid, &mech.classes, |e| if mech.k.eidx[e] != 0 { Some(model.mat[e] as u32) } else { None }, |h, mi| {
            let mat = &model.materials[mi as usize - 1];
            crate::element::elastic_brick::<f64>(h, mat.stiffness.as_ref().unwrap(), mech.incompatible).iter().map(|v| v * mat.loss_factor).collect()
        });
        let kloss = mech.assemble(&BlockOp { table: eta_t, ..mech.k.clone() });
        let kreal = mech.assemble(&mech.k);
        let pad = |m: &Csr<f64>| -> Csr<f64> {
            let zero = Csr::<f64>::zeros(lay.np, lay.np);
            bmat(&[vec![Some(m), None], vec![None, Some(&zero)]], &[lay.nu, lay.np], &[lay.nu, lay.np])
        };
        let (mut kloss, kreal) = (pad(&kloss), pad(&kreal));
        let n = self.active.len();
        let mut phi0 = vec![0.0; n];
        for i in 0..n {
            if self.term[i] == port as i32 {
                phi0[i] = 1.0;
            }
        }
        let u0 = vec![0.0; mech.n_lattice()];
        let (ru, rp) = self.residual(&u0, &phi0);
        let mut rhs: Vec<Complex64> = self.gather(&lay, &ru.iter().map(|v| -v).collect::<Vec<_>>(), &rp.iter().map(|v| -v).collect::<Vec<_>>()).iter().map(|v| Complex64::new(*v, 0.0)).collect();
        // Dielectric and piezoelectric loss: eps (1 - i tan_e) and e (1 - i tan_p). The coupled matrix
        // [Kuu Kup; Kpu -Kpp] gains the imaginary part [0 -Kup'; -Kpu' +Kpp'] (primes: times the tangents),
        // and so does the load of the volt on the port.
        if let Some((kup_l, kpu_l, kpp_l)) = &self.losses {
            let kup = kup_l.assemble(&mech.map, &lay.sep, lay.nu, lay.nsep).scaled(-1.0);
            let kpu = kpu_l.assemble(&lay.sep, &mech.map, lay.nsep, lay.nu).scaled(-1.0);
            let kpp = kpp_l.assemble(&lay.sep, &lay.sep, lay.nsep, lay.nsep);
            let zero = Csr::<f64>::zeros(lay.nu, lay.nu);
            let im = bmat(&[vec![Some(&zero), Some(&kup)], vec![Some(&kpu), Some(&kpp)]], &[lay.nu, lay.nsep], &[lay.nu, lay.nsep]);
            let map: Vec<usize> = (0..lay.nu).chain(lay.merge.iter().copied()).collect();
            kloss = kloss.add_scaled(1.0, &im.merged(&map, nt), 1.0);
            // imaginary part of the residual of (u0 = 0, phi0): (-Kup' phi0, +Kpp' phi0); the load is minus the residual
            let fu: Vec<f64> = kup_l.apply_vec(&phi0);
            let fp: Vec<f64> = kpp_l.apply_vec(&phi0).iter().map(|v| -v).collect();
            for (r, im) in rhs.iter_mut().zip(self.gather(&lay, &fu, &fp)) {
                r.im = im;
            }
        }
        let one = Complex64::new(1.0, 0.0);
        let mut y = vec![];
        for (i, fr) in freqs.iter().enumerate() {
            let w = 2.0 * std::f64::consts::PI * fr;
            // A + i (K_loss + w beta K) + (-w^2 + i w alpha) B
            let m = a.to_complex().add_scaled(one, &kloss.to_complex(), Complex64::new(0.0, 1.0)).add_scaled(one, &kreal.to_complex(), Complex64::new(0.0, w * damping.beta)).add_scaled(one, &b.to_complex(), Complex64::new(-w * w, w * damping.alpha));
            let x = Direct::lu_scaled(&m)?.solve(&rhs);
            debug_assert_eq!(x.len(), nt);
            let (xr, xi): (Vec<f64>, Vec<f64>) = x.iter().map(|v| (v.re, v.im)).unzip();
            let mut ur = u0.clone();
            let mut pr = phi0.clone();
            self.scatter(&lay, &xr, &mut ur, &mut pr);
            let mut ui = vec![0.0; ur.len()];
            let mut pi = vec![0.0; n];
            self.scatter(&lay, &xi, &mut ui, &mut pi);
            let mut q = Complex64::new(self.charges(&ur, &pr)[port], self.charges(&ui, &pi)[port]);
            if self.losses.is_some() {
                // the lossy part of the charge: minus i times the charge of the fields through the primed blocks
                let (lr, li) = (self.loss_charge(&ur, &pr, port), self.loss_charge(&ui, &pi, port));
                q += Complex64::new(li, -lr);
            }
            y.push(Complex64::new(0.0, w) * q);
            let uc: Vec<Complex64> = ur.iter().zip(&ui).map(|(a, b)| Complex64::new(*a, *b)).collect();
            visit(i, &uc);
        }
        Ok(y)
    }
}

impl Piezo<'_, '_> {
    /// Time stepping of the coupled equations from rest, driven by a
    /// voltage: terminal `port` follows `signal` (volts; `signal[n]` at the
    /// time `(n + 1) dt`), the other driven terminals stay at 0 V, floating
    /// terminals float. The displacements are stepped with the Newmark rule
    /// of the average acceleration (stable for every time step, no damping
    /// of its own); the potential has no inertia and follows the
    /// displacement and the drive at once. `damping` is the Rayleigh damping
    /// of the structure. The coupled matrix is factorised once. `visit`
    /// receives the step, the displacement (lattice vector) after it and
    /// the charge on the port (C).
    pub fn transient(&self, port: usize, signal: &[f64], dt: f64, damping: Damping, visit: &mut dyn FnMut(usize, &[f64], f64)) -> Result<()> {
        if !(dt > 0.0) {
            bail!("the time step of a transient run must be positive");
        }
        let mech = self.mech;
        let floating = self.floating();
        if floating[port] {
            bail!("the port of a transient run must be a driven terminal");
        }
        let lay = self.layout(&floating);
        let (a, b) = self.matrices(&lay);
        let nt = lay.nu + lay.np;
        // the structure's stiffness on the coupled unknowns, for the damping beta K
        let zero = Csr::<f64>::zeros(lay.np, lay.np);
        let kuu = mech.assemble(&mech.k);
        let k = bmat(&[vec![Some(&kuu), None], vec![None, Some(&zero)]], &[lay.nu, lay.np], &[lay.nu, lay.np]);
        let (a0, a1, a2) = (4.0 / (dt * dt), 2.0 / dt, 4.0 / dt);
        // A + (a0 + a1 alpha) B + a1 beta K
        let m = a.add_scaled(1.0, &b, a0 + a1 * damping.alpha).add_scaled(1.0, &k, a1 * damping.beta);
        let fact = Direct::lu_scaled(&m)?;
        // the load of one volt on the port
        let n = self.active.len();
        let mut phi0 = vec![0.0; n];
        for i in 0..n {
            if self.term[i] == port as i32 {
                phi0[i] = 1.0;
            }
        }
        let u0 = vec![0.0; mech.n_lattice()];
        let (ru, rp) = self.residual(&u0, &phi0);
        let volt = self.gather(&lay, &ru.iter().map(|v| -v).collect::<Vec<_>>(), &rp.iter().map(|v| -v).collect::<Vec<_>>());
        let (mut x, mut v, mut acc) = (vec![0.0; nt], vec![0.0; nt], vec![0.0; nt]);
        for (step, s) in signal.iter().enumerate() {
            // B (a0 x + a2 v + acc) + C (a1 x + v), with C = alpha B + beta K (B and K act on the displacements only)
            let wm: Vec<f64> = (0..nt).map(|i| a0 * x[i] + a2 * v[i] + acc[i] + damping.alpha * (a1 * x[i] + v[i])).collect();
            let mut rhs = b.matvec(&wm);
            if damping.beta != 0.0 {
                let wk: Vec<f64> = (0..nt).map(|i| damping.beta * (a1 * x[i] + v[i])).collect();
                for (r, y) in rhs.iter_mut().zip(k.matvec(&wk)) {
                    *r += y;
                }
            }
            for i in 0..nt {
                rhs[i] += s * volt[i];
            }
            let xn = fact.solve(&rhs);
            for i in 0..nt {
                let an = a0 * (xn[i] - x[i]) - a2 * v[i] - acc[i];
                v[i] += 0.5 * dt * (acc[i] + an);
                acc[i] = an;
            }
            x = xn;
            let mut u = u0.clone();
            let mut phi: Vec<f64> = phi0.iter().map(|p| p * s).collect();
            self.scatter(&lay, &x, &mut u, &mut phi);
            let q = self.charges(&u, &phi)[port];
            visit(step, &u, q);
        }
        Ok(())
    }
}

/// Effective electromechanical coupling `(fa^2 - fr^2) / fa^2` from a
/// resonance and its anti-resonance.
pub fn coupling_k2(fr: f64, fa: f64) -> f64 {
    (fa * fa - fr * fr) / (fa * fa)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::material::{EPS0, library};
    use crate::mech::Fixed;
    use crate::model::{Body, CellSize, GridSpec, Model, ModelSpec, Region};
    use std::collections::BTreeMap;

    const A: f64 = 4e-6;
    const T: f64 = 2e-6;

    /// A column of PZT-5H, electrodes on its z faces.
    fn column(nz: usize) -> Model {
        column_of(A, 2, nz)
    }

    fn column_of(a: f64, nxy: usize, nz: usize) -> Model {
        Model::build(&ModelSpec {
            grid: GridSpec::Auto { min: [0.0; 3], max: [a, a, T], cell: CellSize::PerAxis([a / nxy as f64, a / nxy as f64, T / nz as f64]), snap: true },
            materials: BTreeMap::new(),
            bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [a, a, T] }, material: "pzt5h".into() }],
            min_fill: 1e-3,
            temperature: None,
        })
        .unwrap()
    }

    fn electrodes(v: f64) -> Vec<Terminal> {
        vec![
            Terminal { name: "bottom".into(), region: Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]), voltage: 0.0, floating: false },
            Terminal { name: "top".into(), region: Region::boxed([-1.0, -1.0, T], [1.0, 1.0, T]), voltage: v, floating: false },
        ]
    }

    #[test]
    fn thickness_actuation_and_capacitance() {
        let model = column(4);
        let m = library("pzt5h").unwrap();
        let (c33, e33, eps33) = (m.stiffness.unwrap()[2][2], m.piezo.unwrap()[2][2], m.permittivity[2][2] * EPS0);
        // laterally clamped, bottom face held: one-dimensional thickness strain
        let fixed = [Fixed::along(Region::all(), "xy"), Fixed::along(Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]), "z")];
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let v = 5.0;
        let pz = Piezo::new(&mech, &electrodes(v)).unwrap();
        let s = pz.solve_static(&vec![0.0; mech.n_lattice()]).unwrap();
        // free top face: T3 = c33 S3 - e33 E3 = 0, E3 = -V / t
        let g = &model.grid;
        let top = g.node(1, 1, g.nn()[2] - 1);
        let uz = -e33 * v / c33;
        assert!((s.u[3 * top + 2] - uz).abs() < 1e-9 * uz.abs(), "{} vs {uz}", s.u[3 * top + 2]);
        let cap = (eps33 + e33 * e33 / c33) * A * A / T;
        assert!((s.charges[1] - cap * v).abs() < 1e-9 * cap * v, "{} vs {}", s.charges[1], cap * v);
        assert!((s.charges[0] + s.charges[1]).abs() < 1e-9 * cap * v);
    }

    #[test]
    fn direct_effect_generates_the_open_circuit_voltage() {
        // pressure on the free face with the top electrode floating:
        // D3 = 0 and T3 = -p give E3 = -e33 S3 / eps33, S3 = -p / c33^D
        let model = column(4);
        let m = library("pzt5h").unwrap();
        let (c33, e33, eps33) = (m.stiffness.unwrap()[2][2], m.piezo.unwrap()[2][2], m.permittivity[2][2] * EPS0);
        let fixed = [Fixed::along(Region::all(), "xy"), Fixed::along(Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]), "z")];
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let mut el = electrodes(0.0);
        el[1].floating = true;
        let pz = Piezo::new(&mech, &el).unwrap();
        let p = 1e5;
        let f = mech.load_vector(&[crate::mech::Load::Pressure { region: Region::boxed([-1.0, -1.0, T], [1.0, 1.0, T]), face: "z+".into(), pressure: p }], None).unwrap();
        let s = pz.solve_static(&f).unwrap();
        let c33d = c33 + e33 * e33 / eps33;
        let s3 = -p / c33d;
        let volt = e33 * s3 / eps33 * T;
        assert!((s.volts[1] - volt).abs() < 1e-9 * volt.abs(), "{} vs {volt}", s.volts[1]);
        assert!(s.charges[1].abs() < 1e-9 * (eps33 * A * A / T * volt.abs()));
    }

    #[test]
    fn thickness_mode_resonance_and_antiresonance() {
        // a slender column: the modes that vary across it lie far above the
        // thickness mode, which is then one-dimensional
        let nz = 48;
        let a = T / 8.0;
        let model = column_of(a, 1, nz);
        let m = library("pzt5h").unwrap();
        let (c33, e33, eps33, rho) = (m.stiffness.unwrap()[2][2], m.piezo.unwrap()[2][2], m.permittivity[2][2] * EPS0, m.density);
        // one-dimensional motion, both faces free
        let mech = Mech::new(&model, &[Fixed::along(Region::all(), "xy")], true).unwrap();
        let pz = Piezo::new(&mech, &electrodes(0.0)).unwrap();
        let c33d = c33 + e33 * e33 / eps33;
        let fa = (c33d / rho).sqrt() / (2.0 * T);
        let kt2 = e33 * e33 / (c33d * eps33);
        // resonance: tan(X) / X = 1 / kt^2 with X = pi fr / (2 fa)
        let mut x = 1.0f64;
        for _ in 0..100 {
            let g = x.tan() / x - 1.0 / kt2;
            let dg = 1.0 / (x * x.cos().powi(2)) - x.tan() / (x * x);
            x -= g / dg;
            x = x.clamp(0.1, 1.5707);
        }
        let fr = 2.0 * fa * x / std::f64::consts::PI;
        let short = pz.modal(3, &[false, false], None).unwrap();
        let open = pz.modal(3, &[false, true], None).unwrap();
        // mode 0 is the rigid translation along z
        assert!(short.freqs[0] < 1e-3 * fr);
        assert!((short.freqs[1] - fr).abs() < 2e-3 * fr, "resonance {} vs {fr}", short.freqs[1]);
        assert!((open.freqs[1] - fa).abs() < 2e-3 * fa, "anti-resonance {} vs {fa}", open.freqs[1]);
        let k2 = coupling_k2(short.freqs[1], open.freqs[1]);
        assert!((k2 - coupling_k2(fr, fa)).abs() < 5e-3);
        // admittance: capacitive far below resonance, very large at resonance
        let cap_free = (eps33 + e33 * e33 / c33) * a * a / T;
        let y = pz.admittance(1, &[1e-3 * fr, short.freqs[1], open.freqs[1]], Damping::default(), &mut |_, _| {}).unwrap();
        let w = 2.0 * std::f64::consts::PI * 1e-3 * fr;
        assert!((y[0].im - w * cap_free).abs() < 1e-3 * w * cap_free, "{} vs {}", y[0].im, w * cap_free);
        assert!(y[1].norm() > 1e3 * y[2].norm(), "|Y| at resonance {} and anti-resonance {}", y[1].norm(), y[2].norm());
    }

    /// The slender column of the thickness mode (both faces free) and the
    /// frequency of that mode with the electrodes shorted.
    fn slender() -> (Model, f64) {
        let model = column_of(T / 8.0, 1, 24);
        let mech = Mech::new(&model, &[Fixed::along(Region::all(), "xy"), Fixed::along(Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]), "z")], true).unwrap();
        let pz = Piezo::new(&mech, &electrodes(0.0)).unwrap();
        let f1 = pz.modal(1, &[false, false], None).unwrap().freqs[0];
        (model, f1)
    }

    #[test]
    fn a_voltage_step_settles_on_the_static_solution() {
        // critically damped: after ten periods of the mode the column stands where the static solution puts it
        let (model, f1) = slender();
        let fixed = [Fixed::along(Region::all(), "xy"), Fixed::along(Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]), "z")];
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let v = 5.0;
        let st = Piezo::new(&mech, &electrodes(v)).unwrap().solve_static(&vec![0.0; mech.n_lattice()]).unwrap();
        let pz = Piezo::new(&mech, &electrodes(0.0)).unwrap();
        let g = &model.grid;
        let top = g.node(0, 0, g.nn()[2] - 1);
        let w1 = 2.0 * std::f64::consts::PI * f1;
        let (dt, steps) = (1.0 / (40.0 * f1), 400);
        let (mut last, mut charge, mut largest) = (0.0, 0.0, 0.0f64);
        // (damping in proportion to the stiffness: it also stops the fastest modes of the grid, which a step
        // excites and which neither the rule nor a damping in proportion to the mass takes out)
        pz.transient(1, &vec![v; steps], dt, Damping { alpha: 0.0, beta: 2.0 / w1 }, &mut |_, u, q| {
            last = u[3 * top + 2];
            charge = q;
            largest = largest.max(u[3 * top + 2].abs());
        })
        .unwrap();
        let uz = st.u[3 * top + 2];
        assert!((last - uz).abs() < 1e-6 * uz.abs(), "{last} after the step against {uz}");
        assert!((charge - st.charges[1]).abs() < 1e-6 * st.charges[1].abs(), "charge {charge} against {}", st.charges[1]);
        // (critical damping: no overshoot to speak of)
        assert!(largest < 1.05 * uz.abs(), "{largest} against {uz}");
    }

    #[test]
    fn a_sine_voltage_reaches_the_amplitude_of_the_frequency_response() {
        // well below the resonance and at the resonance, with the same Rayleigh damping in both solvers
        let (model, f1) = slender();
        let fixed = [Fixed::along(Region::all(), "xy"), Fixed::along(Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]), "z")];
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let pz = Piezo::new(&mech, &electrodes(0.0)).unwrap();
        let g = &model.grid;
        let top = g.node(0, 0, g.nn()[2] - 1);
        let w1 = 2.0 * std::f64::consts::PI * f1;
        let damping = Damping { alpha: 0.2 * w1, beta: 0.0 };
        for (ratio, tol) in [(0.3, 0.01), (1.0, 0.02)] {
            let f = ratio * f1;
            let mut harmonic = 0.0;
            let y = pz.admittance(1, &[f], damping, &mut |_, u| harmonic = u[3 * top + 2].norm()).unwrap();
            // sixty periods of the mode let the start die out (the damping ratio is 0.1); eighty steps per period of the drive
            let per = 80usize;
            let periods = (60.0 * ratio).ceil() as usize + 4;
            let dt = 1.0 / (f * per as f64);
            let w = 2.0 * std::f64::consts::PI * f;
            let signal: Vec<f64> = (1..=per * periods).map(|k| (w * k as f64 * dt).sin()).collect();
            let (mut amplitude, mut current) = (0.0f64, 0.0f64);
            let mut before = 0.0;
            pz.transient(1, &signal, dt, damping, &mut |step, u, q| {
                if step >= per * (periods - 1) {
                    amplitude = amplitude.max(u[3 * top + 2].abs());
                    current = current.max(((q - before) / dt).abs());
                }
                before = q;
            })
            .unwrap();
            assert!((amplitude - harmonic).abs() < tol * harmonic, "f = {ratio} f1: amplitude {amplitude} in time against {harmonic}");
            // the current into the port is the admittance times the voltage
            assert!((current - y[0].norm()).abs() < 2.0 * tol * y[0].norm(), "f = {ratio} f1: current {current} against {}", y[0].norm());
        }
    }

    #[test]
    fn dielectric_and_piezoelectric_loss_in_the_admittance() {
        // A column in one-dimensional thickness strain, far below its resonance: a capacitor of
        // (eps + e^2 / c) A / t with eps (1 - i tan_e), e (1 - i tan_p) and c (1 + i eta).
        let (tan_e, tan_p, eta) = (0.02, 0.015, 0.01);
        let mut pzt = library("pzt5h").unwrap();
        pzt.dielectric_loss = tan_e;
        pzt.piezo_loss = tan_p;
        pzt.loss_factor = eta;
        let (c33, e33, eps33) = (pzt.stiffness.unwrap()[2][2], pzt.piezo.unwrap()[2][2], pzt.permittivity[2][2] * EPS0);
        let model = Model::build(&ModelSpec {
            grid: GridSpec::Auto { min: [0.0; 3], max: [A, A, T], cell: CellSize::PerAxis([A / 2.0, A / 2.0, T / 4.0]), snap: true },
            materials: BTreeMap::from([("lossy".to_string(), pzt)]),
            bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [A, A, T] }, material: "lossy".into() }],
            min_fill: 1e-3,
            temperature: None,
        })
        .unwrap();
        let fixed = [Fixed::along(Region::all(), "xy"), Fixed::along(Region::boxed([-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]), "z")];
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let pz = Piezo::new(&mech, &electrodes(0.0)).unwrap();
        let f = 1e3;
        let w = 2.0 * std::f64::consts::PI * f;
        let y = pz.admittance(1, &[f], Damping::default(), &mut |_, _| {}).unwrap()[0];
        let one = Complex64::new(1.0, 0.0);
        let i = Complex64::new(0.0, 1.0);
        let e = e33 * (one - i * tan_p);
        let cap = (eps33 * (one - i * tan_e) + e * e / (c33 * (one + i * eta))) * (A * A / T);
        let want = i * w * cap;
        assert!((y - want).norm() < 1e-9 * want.norm(), "{y} against {want}");
        assert!(y.re > 0.0, "a lossy capacitor takes power: {y}");
        // the loss angle: the dielectric one, and through the motion those of the coupling and of the stiffness, weighted by e^2 / (c eps)
        let k2 = e33 * e33 / (c33 * eps33);
        let expected = (tan_e + k2 * (2.0 * tan_p + eta)) / (1.0 + k2);
        assert!((y.re / y.im - expected).abs() < 2e-3 * expected, "loss angle {} against {expected}", y.re / y.im);
    }
}
