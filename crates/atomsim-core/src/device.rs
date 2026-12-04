//! Compute devices and the solvers that run on them.
//!
//! A [`Device`] holds vectors and lattice operators and provides a handful
//! of operations on them: apply an operator, dot products and vector
//! updates, the explicit time step. The CPU implements them with threads
//! ([`Cpu`]); the CUDA backend implements them with kernels on the GPU
//! (`atomsim-cuda`). The solvers below (conjugate gradients, the block
//! eigen-solver, explicit time stepping) are written once against the
//! trait, so that a run on the GPU executes the algorithm of the CPU
//! reference step for step.
//!
//! Device arithmetic is double precision wherever the device has it: the
//! stiffness matrix of a thin structure has a condition number of 1e8 and
//! more. A device without doubles ([`Device::double`]) holds single
//! precision numbers behind the same interface, and the solvers do what
//! that allows: see [`pcg`].

use crate::blockop::BlockOp;
use crate::eigen::sym_eig;
use crate::linsolve::IterInfo;
use crate::multigrid::{Cycle, Multigrid};
use anyhow::{Result, bail};
use rayon::prelude::*;

pub trait Device {
    /// A vector on the device.
    type V;
    /// A lattice operator on the device.
    type Op;
    /// Indices on the device (probe lists).
    type Idx;

    fn name(&self) -> String;
    /// The lattice (nodes per axis) the coming operators and vectors live
    /// on. The solvers say it before anything else; a device made of several
    /// ([`crate::split::Split`]) cuts the lattice between them.
    fn lattice(&self, _nn: [usize; 3]) -> Result<()> {
        Ok(())
    }
    fn zeros(&self, n: usize) -> Result<Self::V>;
    fn upload(&self, x: &[f64]) -> Result<Self::V>;
    /// Host values into a vector of the same length that exists already.
    fn write(&self, x: &[f64], v: &mut Self::V) -> Result<()> {
        *v = self.upload(x)?;
        Ok(())
    }
    fn download(&self, v: &Self::V) -> Result<Vec<f64>>;
    fn upload_indices(&self, idx: &[usize]) -> Result<Self::Idx>;
    fn operator(&self, op: &BlockOp<f64>) -> Result<Self::Op>;
    /// `y = A x`
    fn apply(&self, op: &Self::Op, x: &Self::V, y: &mut Self::V) -> Result<()>;
    fn dot(&self, a: &Self::V, b: &Self::V) -> Result<f64>;
    /// Several dot products at once, `pairs[i].0 . pairs[i].1`: one pass
    /// over the vectors on a CPU, one read-back from a GPU, one message to a
    /// worker (else one [`Device::dot`] per pair).
    fn dots(&self, pairs: &[(&Self::V, &Self::V)]) -> Result<Vec<f64>> {
        pairs.iter().map(|(a, b)| self.dot(a, b)).collect()
    }
    /// `y += alpha x`
    fn axpy(&self, alpha: f64, x: &Self::V, y: &mut Self::V) -> Result<()>;
    /// `y = x + beta y`
    fn xpby(&self, x: &Self::V, beta: f64, y: &mut Self::V) -> Result<()>;
    /// `out += sum coef[j] basis[j]`: a linear combination in one pass over
    /// the entries where the device has that, else one `axpy` per term.
    fn combine(&self, basis: &[&Self::V], coef: &[f64], out: &mut Self::V) -> Result<()> {
        if basis.len() != coef.len() {
            bail!("a combination of {} vectors with {} coefficients", basis.len(), coef.len());
        }
        for (b, c) in basis.iter().zip(coef) {
            if *c != 0.0 {
                self.axpy(*c, b, out)?;
            }
        }
        Ok(())
    }
    /// Several combinations of the same vectors, `outs[k] += sum coefs[k][j]
    /// basis[j]`: on a CPU the vectors are read once for all of them.
    fn combine_many(&self, basis: &[&Self::V], coefs: &[&[f64]], outs: &mut [&mut Self::V]) -> Result<()> {
        if coefs.len() != outs.len() {
            bail!("{} combinations into {} vectors", coefs.len(), outs.len());
        }
        for (c, o) in coefs.iter().zip(outs.iter_mut()) {
            self.combine(basis, c, o)?;
        }
        Ok(())
    }
    /// `y = a .* b` (entry-wise)
    fn mul(&self, a: &Self::V, b: &Self::V, y: &mut Self::V) -> Result<()>;
    /// `x *= d` (entry-wise): masks and diagonal scalings
    fn mul_assign(&self, d: &Self::V, x: &mut Self::V) -> Result<()>;
    fn copy(&self, x: &Self::V, y: &mut Self::V) -> Result<()>;
    fn scale(&self, alpha: f64, x: &mut Self::V) -> Result<()>;
    /// The explicit update `uold = cc .* u - cb .* uold - ca .* r`
    /// (`uold` receives the new displacement).
    fn leapfrog(&self, u: &Self::V, uold: &mut Self::V, r: &Self::V, ca: &Self::V, cb: &Self::V, cc: &Self::V) -> Result<()>;
    /// `out[offset + i] = x[idx[i]]`
    fn gather(&self, x: &Self::V, idx: &Self::Idx, n: usize, out: &mut Self::V, offset: usize) -> Result<()>;
    /// Whether the device has the explicit step fused with the operator
    /// ([`Device::step`]).
    fn has_step(&self) -> bool {
        false
    }
    /// The explicit step in one pass over the lattice: with `r = A u - amp
    /// pattern`, `uold = cc u - cb uold - ca r` (`uold` receives the new
    /// displacement). For a square operator, on a device that
    /// [`Device::has_step`].
    #[allow(clippy::too_many_arguments)]
    fn step(&self, _op: &Self::Op, _u: &Self::V, _uold: &mut Self::V, _ca: &Self::V, _cb: &Self::V, _cc: &Self::V, _pattern: &Self::V, _amp: f64) -> Result<()> {
        bail!("{} has no fused time step", self.name())
    }
    /// Wait for the device to finish (timing).
    fn sync(&self) -> Result<()> {
        Ok(())
    }
    /// Whether the device computes in double precision. One that does not
    /// (a GPU without doubles) holds single-precision numbers behind the
    /// same interface: explicit time stepping runs on it as it is, the
    /// conjugate gradients are refined in double precision on the CPU, and
    /// the block eigen-solver is refused.
    fn double(&self) -> bool {
        true
    }
}

/// The CPU: vectors are `Vec<f64>`, operators are applied with threads.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cpu;

const PAR: usize = 32768;

impl Device for Cpu {
    type V = Vec<f64>;
    type Op = BlockOp<f64>;
    type Idx = Vec<usize>;

    fn name(&self) -> String {
        format!("cpu ({} threads)", rayon::current_num_threads())
    }
    fn zeros(&self, n: usize) -> Result<Vec<f64>> {
        Ok(vec![0.0; n])
    }
    fn upload(&self, x: &[f64]) -> Result<Vec<f64>> {
        Ok(x.to_vec())
    }
    fn write(&self, x: &[f64], v: &mut Vec<f64>) -> Result<()> {
        v.copy_from_slice(x);
        Ok(())
    }
    fn download(&self, v: &Vec<f64>) -> Result<Vec<f64>> {
        Ok(v.clone())
    }
    fn upload_indices(&self, idx: &[usize]) -> Result<Vec<usize>> {
        Ok(idx.to_vec())
    }
    fn operator(&self, op: &BlockOp<f64>) -> Result<BlockOp<f64>> {
        Ok(op.clone())
    }
    fn apply(&self, op: &BlockOp<f64>, x: &Vec<f64>, y: &mut Vec<f64>) -> Result<()> {
        op.apply(x, y);
        Ok(())
    }
    fn dot(&self, a: &Vec<f64>, b: &Vec<f64>) -> Result<f64> {
        Ok(crate::sparse::dot(a, b))
    }
    fn dots(&self, pairs: &[(&Vec<f64>, &Vec<f64>)]) -> Result<Vec<f64>> {
        let Some(n) = pairs.first().map(|p| p.0.len()) else { return Ok(vec![]) };
        if pairs.iter().any(|(a, b)| a.len() != n || b.len() != n) {
            return pairs.iter().map(|(a, b)| self.dot(a, b)).collect();
        }
        Ok(crate::sparse::dots(&pairs.iter().map(|(a, b)| (a.as_slice(), b.as_slice())).collect::<Vec<_>>()))
    }
    fn axpy(&self, alpha: f64, x: &Vec<f64>, y: &mut Vec<f64>) -> Result<()> {
        crate::sparse::axpy(alpha, x, y);
        Ok(())
    }
    fn combine(&self, basis: &[&Vec<f64>], coef: &[f64], out: &mut Vec<f64>) -> Result<()> {
        self.combine_many(basis, &[coef], &mut [out])
    }
    /// (In blocks of entries that stay in the cache while every combination
    /// reads them; each has the bits of its terms added one after the other.)
    fn combine_many(&self, basis: &[&Vec<f64>], coefs: &[&[f64]], outs: &mut [&mut Vec<f64>]) -> Result<()> {
        const BLOCK: usize = 512;
        if coefs.len() != outs.len() || coefs.iter().any(|c| c.len() != basis.len()) {
            bail!("{} combinations of {} vectors into {} vectors, with coefficients that do not fit", coefs.len(), basis.len(), outs.len());
        }
        let Some(n) = outs.first().map(|o| o.len()) else { return Ok(()) };
        if outs.iter().any(|o| o.len() != n) || basis.iter().any(|b| b.len() != n) {
            bail!("a combination of vectors of different lengths");
        }
        // block q of every output, to be filled by one thread
        let mut rows: Vec<Vec<&mut [f64]>> = (0..n.div_ceil(BLOCK)).map(|_| Vec::with_capacity(outs.len())).collect();
        for o in outs.iter_mut() {
            for (row, piece) in rows.iter_mut().zip(o.chunks_mut(BLOCK)) {
                row.push(piece);
            }
        }
        let add = |(q, row): (usize, Vec<&mut [f64]>)| {
            let at = q * BLOCK;
            for (o, coef) in row.into_iter().zip(coefs) {
                for (b, c) in basis.iter().zip(coef.iter()) {
                    if *c != 0.0 {
                        for (v, x) in o.iter_mut().zip(&b[at..]) {
                            *v += c * x;
                        }
                    }
                }
            }
        };
        if n < PAR {
            rows.into_iter().enumerate().for_each(add);
        } else {
            rows.into_par_iter().enumerate().for_each(add);
        }
        Ok(())
    }
    fn xpby(&self, x: &Vec<f64>, beta: f64, y: &mut Vec<f64>) -> Result<()> {
        if x.len() < PAR {
            y.iter_mut().zip(x).for_each(|(yi, xi)| *yi = xi + beta * *yi);
        } else {
            y.par_iter_mut().zip(x.par_iter()).for_each(|(yi, xi)| *yi = xi + beta * *yi);
        }
        Ok(())
    }
    fn mul(&self, a: &Vec<f64>, b: &Vec<f64>, y: &mut Vec<f64>) -> Result<()> {
        if a.len() < PAR {
            y.iter_mut().zip(a.iter().zip(b)).for_each(|(yi, (ai, bi))| *yi = ai * bi);
        } else {
            y.par_iter_mut().zip(a.par_iter().zip(b.par_iter())).for_each(|(yi, (ai, bi))| *yi = ai * bi);
        }
        Ok(())
    }
    fn mul_assign(&self, d: &Vec<f64>, x: &mut Vec<f64>) -> Result<()> {
        if d.len() < PAR {
            x.iter_mut().zip(d).for_each(|(xi, di)| *xi *= di);
        } else {
            x.par_iter_mut().zip(d.par_iter()).for_each(|(xi, di)| *xi *= di);
        }
        Ok(())
    }
    fn copy(&self, x: &Vec<f64>, y: &mut Vec<f64>) -> Result<()> {
        y.copy_from_slice(x);
        Ok(())
    }
    fn scale(&self, alpha: f64, x: &mut Vec<f64>) -> Result<()> {
        x.iter_mut().for_each(|v| *v *= alpha);
        Ok(())
    }
    fn leapfrog(&self, u: &Vec<f64>, uold: &mut Vec<f64>, r: &Vec<f64>, ca: &Vec<f64>, cb: &Vec<f64>, cc: &Vec<f64>) -> Result<()> {
        let one = |i: usize, o: &mut f64| *o = cc[i] * u[i] - cb[i] * *o - ca[i] * r[i];
        if u.len() < PAR {
            uold.iter_mut().enumerate().for_each(|(i, o)| one(i, o));
        } else {
            uold.par_iter_mut().enumerate().for_each(|(i, o)| one(i, o));
        }
        Ok(())
    }
    fn gather(&self, x: &Vec<f64>, idx: &Vec<usize>, n: usize, out: &mut Vec<f64>, offset: usize) -> Result<()> {
        for i in 0..n {
            out[offset + i] = x[idx[i]];
        }
        Ok(())
    }
    fn has_step(&self) -> bool {
        true
    }
    /// (On the CPU the step is the operator and then the update, with the
    /// residual between them kept by the thread from step to step.)
    fn step(&self, op: &BlockOp<f64>, u: &Vec<f64>, uold: &mut Vec<f64>, ca: &Vec<f64>, cb: &Vec<f64>, cc: &Vec<f64>, pattern: &Vec<f64>, amp: f64) -> Result<()> {
        thread_local! {
            static RESIDUAL: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        RESIDUAL.with(|w| {
            let mut r = w.borrow_mut();
            r.resize(u.len(), 0.0);
            op.apply(u, &mut r);
            let r = &*r;
            let one = |i: usize, o: &mut f64| *o = cc[i] * u[i] - cb[i] * *o - ca[i] * (r[i] - amp * pattern[i]);
            if u.len() < PAR {
                uold.iter_mut().enumerate().for_each(|(i, o)| one(i, o));
            } else {
                uold.par_iter_mut().enumerate().for_each(|(i, o)| one(i, o));
            }
        });
        Ok(())
    }
}

/// Jacobi-preconditioned conjugate gradients on a device for `A x = b` on
/// the entries selected by `mask` (1: unknown, 0: fixed at zero). `dinv` is
/// the inverse diagonal of `A`. Returns the solution on the host. On a
/// device in single precision the solution is refined in double precision
/// on the CPU, to the same tolerance.
pub fn pcg<D: Device>(dev: &D, op: &BlockOp<f64>, b: &[f64], mask: &[f64], dinv: &[f64], tol: f64, maxit: usize) -> Result<(Vec<f64>, IterInfo)> {
    pcg_with(dev, op, b, mask, dinv, None, tol, maxit)
}

/// [`pcg`] with the multigrid cycle of `pre` as preconditioner (none: the
/// diagonal). `pre` must have been built for `op` on the unknowns of `mask`.
#[allow(clippy::too_many_arguments)]
pub fn pcg_with<D: Device>(dev: &D, op: &BlockOp<f64>, b: &[f64], mask: &[f64], dinv: &[f64], pre: Option<&Multigrid>, tol: f64, maxit: usize) -> Result<(Vec<f64>, IterInfo)> {
    match (dev.double(), pre) {
        (true, _) => pcg_on(dev, op, b, mask, dinv, pre, tol, maxit),
        (false, Some(mg)) => pcg_mixed(dev, op, b, mask, mg, tol, maxit),
        (false, None) => pcg_refined(dev, op, b, mask, dinv, pre, tol, maxit),
    }
}

/// Conjugate gradients in double precision on the host, preconditioned by
/// the multigrid cycle on a device in single precision.
///
/// A thin structure is beyond conjugate gradients in single precision,
/// whatever the preconditioner: the operator applied to a smooth vector is
/// the small difference of large numbers, and single precision leaves
/// nothing of it once the condition number passes 10^7. The cycle has no
/// such difficulty. Its smoothing acts on what changes from node to node,
/// which single precision holds; its coarse solve is in double precision on
/// the CPU as on any device. So the iteration (the operator, the residual,
/// the search directions) runs on the host in double precision, and the
/// device computes the cycle for each residual, given at unit size. What
/// rounding adds to a cycle differs from one to the next, which the
/// flexible form of the iteration allows for (the new direction is made
/// conjugate with the change of the residual, not with its size).
fn pcg_mixed<D: Device>(dev: &D, op: &BlockOp<f64>, b: &[f64], mask: &[f64], mg: &Multigrid, tol: f64, maxit: usize) -> Result<(Vec<f64>, IterInfo)> {
    let n = b.len();
    dev.lattice(op.nn)?;
    let a = dev.operator(op)?;
    let mut cycle = Cycle::new(mg, dev, vec![(&a, 1.0)])?;
    let (mut rd, mut zd) = (dev.zeros(n)?, dev.zeros(n)?);
    let norm = |v: &[f64]| crate::sparse::dot(v, v).sqrt();
    let mut r: Vec<f64> = b.iter().zip(mask).map(|(v, m)| v * m).collect();
    let bn = norm(&r).max(1e-300);
    let (mut x, mut p, mut ap) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut z_old, mut r_old): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
    let (mut res, mut it) = (1.0, 0usize);
    while it < maxit {
        res = norm(&r) / bn;
        if res <= tol {
            break;
        }
        // z = M^-1 r: the cycle of the residual at unit size
        let size = norm(&r);
        dev.write(&r.iter().map(|v| v / size).collect::<Vec<_>>(), &mut rd)?;
        cycle.apply(&rd, &mut zd)?;
        let z: Vec<f64> = dev.download(&zd)?.iter().zip(mask).map(|(v, m)| v * m * size).collect();
        let rz = crate::sparse::dot(&r, &z);
        if !(rz > 0.0) {
            bail!("the multigrid cycle on {} returned no descent direction", dev.name());
        }
        if z_old.is_empty() {
            p.copy_from_slice(&z);
        } else {
            let beta = (rz - crate::sparse::dot(&r_old, &z)) / crate::sparse::dot(&r_old, &z_old);
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
        }
        op.apply(&p, &mut ap);
        for i in 0..n {
            ap[i] *= mask[i];
        }
        let alpha = crate::sparse::dot(&r, &p) / crate::sparse::dot(&p, &ap);
        r_old.clone_from(&r);
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        z_old = z;
        it += 1;
    }
    Ok((x, IterInfo { iterations: it, residual: res, converged: res <= tol }))
}

/// What a solve in single precision is asked for: the digits it can give.
const SINGLE_TOL: f64 = 1e-4;
/// Iterations without progress after which a solve in single precision
/// stops. The residual of conjugate gradients stays level for hundreds of
/// iterations on a stiff system before it falls: the stretch is long.
const SINGLE_STALLED: usize = 3000;
/// How far above its estimate the rounding level of a residual may lie (the
/// estimate counts one entry of a row of the matrix, a row holds dozens).
const ROUNDING_SLACK: f64 = 16.0;

/// Conjugate gradients on a device in single precision, refined in double:
/// the device solves for corrections, each to the digits single precision
/// gives, and the residual of their sum is taken on the CPU in double
/// precision, until it meets the tolerance (iterative refinement).
///
/// The residual here is the true one, `b - K x` evaluated in double
/// precision, where the iteration in double precision counts its own
/// recurrence, which falls below the true residual on a stiff system. The
/// evaluation resolves no residual smaller than its own rounding, about
/// `eps |K| |x| / |b|`: a solve that has come down to that level has given
/// what double precision holds, and ends as converged.
///
/// What a cycle gains says whether single precision is enough. The first
/// cycle of a flexible structure may gain less than a factor of 2 where the
/// later ones gain 40: the load drives the soft modes, the solution is large
/// and the rounding with it, while the residual left over drives them
/// little. So one poor cycle is no verdict: two in a row are, or one whose
/// own iteration stalled.
#[allow(clippy::too_many_arguments)]
fn pcg_refined<D: Device>(dev: &D, op: &BlockOp<f64>, b: &[f64], mask: &[f64], dinv: &[f64], pre: Option<&Multigrid>, tol: f64, maxit: usize) -> Result<(Vec<f64>, IterInfo)> {
    let n = b.len();
    let norm = |v: &[f64]| crate::sparse::dot(v, v).sqrt();
    let bm: Vec<f64> = b.iter().zip(mask).map(|(v, m)| v * m).collect();
    let bn = norm(&bm).max(1e-300);
    // the rounding level of the residual of `x`, relative to the load (the largest diagonal entry for the size of K)
    let kmax = dinv.iter().zip(mask).filter(|(d, m)| **m != 0.0 && **d > 0.0).map(|(d, _)| 1.0 / d).fold(0.0f64, f64::max);
    let rounding = |x: &[f64]| f64::EPSILON * kmax * norm(x) / bn;
    let mut x = vec![0.0; n];
    let mut r = bm.clone();
    let (mut res, mut iterations, mut poor) = (1.0f64, 0usize, 0usize);
    while res > tol.max(rounding(&x)) && iterations < maxit {
        // the correction of a residual of unit size (single precision keeps its digits, whatever the size);
        // the residual the device counts is smaller than the true one: it is asked for a hundredth of what is left
        let size = norm(&r).max(1e-300);
        let unit: Vec<f64> = r.iter().map(|v| v / size).collect();
        let (d, info) = pcg_on(dev, op, &unit, mask, dinv, pre, SINGLE_TOL.max(0.01 * tol / res), maxit - iterations)?;
        iterations += info.iterations.max(1);
        let mut next = x.clone();
        for i in 0..n {
            next[i] += size * d[i];
        }
        let kx = op.apply_vec(&next);
        let rn: Vec<f64> = (0..n).map(|i| bm[i] - mask[i] * kx[i]).collect();
        let got = norm(&rn) / bn;
        if got >= res {
            break;
        }
        poor = if got >= 0.5 * res { poor + 1 } else { 0 };
        (x, r, res) = (next, rn, got);
        if poor >= 2 || (poor == 1 && !info.converged) {
            // single precision gives no more
            break;
        }
    }
    let converged = res <= tol.max(ROUNDING_SLACK * rounding(&x));
    Ok((x, IterInfo { iterations, residual: res, converged }))
}

#[allow(clippy::too_many_arguments)]
fn pcg_on<D: Device>(dev: &D, op: &BlockOp<f64>, b: &[f64], mask: &[f64], dinv: &[f64], pre: Option<&Multigrid>, tol: f64, maxit: usize) -> Result<(Vec<f64>, IterInfo)> {
    let n = b.len();
    dev.lattice(op.nn)?;
    let a = dev.operator(op)?;
    let mask_d = dev.upload(mask)?;
    let jacobi: Vec<f64> = dinv.iter().zip(mask).map(|(d, m)| d * m).collect();
    let pre_d = dev.upload(&jacobi)?;
    let mut cycle = match pre {
        Some(mg) => Some(Cycle::new(mg, dev, vec![(&a, 1.0)])?),
        None => None,
    };
    // z = M^-1 r
    let mut precondition = |r: &D::V, z: &mut D::V| -> Result<()> {
        match cycle.as_mut() {
            Some(c) => c.apply(r, z),
            None => dev.mul(&pre_d, r, z),
        }
    };
    let b_masked: Vec<f64> = b.iter().zip(mask).map(|(v, m)| v * m).collect();
    let mut r = dev.upload(&b_masked)?;
    let mut x = dev.zeros(n)?;
    let mut z = dev.zeros(n)?;
    precondition(&r, &mut z)?;
    let mut p = dev.zeros(n)?;
    dev.copy(&z, &mut p)?;
    let mut ap = dev.zeros(n)?;
    // (the two dot products that follow a step, the one of the next step and
    // the size of the residual, are read back from the device together)
    let first = dev.dots(&[(&r, &z), (&r, &r)])?;
    let (mut rz, mut rr) = (first[0], first[1]);
    let bn = rr.sqrt().max(1e-300);
    let mut res = 1.0;
    let mut it = 0;
    // (in single precision the residual of a stiff system stops falling where rounding takes over)
    let (mut best, mut since) = (f64::INFINITY, 0usize);
    while it < maxit {
        res = rr.sqrt() / bn;
        if res <= tol {
            break;
        }
        if res < 0.9 * best {
            (best, since) = (res, 0);
        } else {
            since += 1;
            if !dev.double() && since >= SINGLE_STALLED {
                break;
            }
        }
        dev.apply(&a, &p, &mut ap)?;
        dev.mul_assign(&mask_d, &mut ap)?;
        let alpha = rz / dev.dot(&p, &ap)?;
        dev.axpy(alpha, &p, &mut x)?;
        dev.axpy(-alpha, &ap, &mut r)?;
        precondition(&r, &mut z)?;
        let next = dev.dots(&[(&r, &z), (&r, &r)])?;
        dev.xpby(&z, next[0] / rz, &mut p)?;
        (rz, rr) = (next[0], next[1]);
        it += 1;
    }
    Ok((dev.download(&x)?, IterInfo { iterations: it, residual: res, converged: res <= tol }))
}

/// Result of [`lobpcg`].
#[derive(Clone, Debug)]
pub struct LobpcgResult {
    pub values: Vec<f64>,
    /// Unit modal mass.
    pub vectors: Vec<Vec<f64>>,
    pub iterations: usize,
    /// Largest relative residual `||K x - lambda M x|| / (lambda ||M x||)`
    /// of the wanted pairs.
    pub residual: f64,
    /// Every wanted pair met the tolerance, or the level below which
    /// rounding leaves nothing of its residual.
    pub converged: bool,
}

/// Iterations without progress of the residual after which [`lobpcg`] stops
/// with the diagonal as preconditioner, where a residual stays level for
/// hundreds of iterations before it falls.
const STALLED: usize = 400;
/// The same with the multigrid cycle, which converges in tens of iterations.
const STALLED_MULTIGRID: usize = 40;
/// A search direction of which less than this is left (as a share of its
/// squared length) once the others are taken out of it lay in their span.
const DEPENDENT: f64 = 1e-20;
/// Times a search direction is made orthogonal to the others. Its parts
/// along them are taken out together (one batch of dot products, one
/// combination), which leaves what rounding makes of a large part; the second
/// time takes that out. With one pass the modes of a slender beam with the
/// diagonal took half as many iterations again (four beams: 770 to 1549
/// against 779 to 989), and one run ended on a plateau, not converged.
const PASSES: usize = 2;
/// How far above its estimate the rounding level of an eigen-residual may
/// lie. Measured on a stub, a thin plate and a slender beam with a pair of
/// equal frequencies: the residuals come to rest at 4 to 20 times the
/// estimate.
const EIGEN_SLACK: f64 = 64.0;

/// Locally optimal block preconditioned conjugate gradients on a device:
/// the lowest `nev` eigenpairs of `K x = lambda M x` on the entries selected
/// by `mask`, using applications of the two operators only. `dinv` is the
/// preconditioner (inverse diagonal of `K`); `guess` holds at least `nev`
/// start vectors (a few more speed up the convergence).
#[allow(clippy::too_many_arguments)]
pub fn lobpcg<D: Device>(dev: &D, k: &BlockOp<f64>, m: &BlockOp<f64>, mask: &[f64], dinv: &[f64], guess: &[Vec<f64>], nev: usize, tol: f64, maxit: usize) -> Result<LobpcgResult> {
    lobpcg_with(dev, k, m, mask, dinv, None, guess, nev, tol, maxit)
}

/// [`lobpcg`] with a multigrid cycle as preconditioner: `pre` is the coarse
/// model of `K + shift M` on the unknowns of `mask` and that shift (zero
/// for a structure that is held; a small positive one makes the coarse
/// problem of a free structure definite).
#[allow(clippy::too_many_arguments)]
pub fn lobpcg_with<D: Device>(dev: &D, k: &BlockOp<f64>, m: &BlockOp<f64>, mask: &[f64], dinv: &[f64], pre: Option<(&Multigrid, f64)>, guess: &[Vec<f64>], nev: usize, tol: f64, maxit: usize) -> Result<LobpcgResult> {
    let n = mask.len();
    let nb = guess.len();
    if nb < nev || nb == 0 {
        bail!("lobpcg needs at least nev start vectors");
    }
    if !dev.double() {
        bail!("{} computes in single precision, which leaves the block eigen-solver three digits of a frequency: use the direct method (on the CPU), or a GPU with double precision", dev.name());
    }
    dev.lattice(k.nn)?;
    let (kd, md) = (dev.operator(k)?, dev.operator(m)?);
    let mask_d = dev.upload(mask)?;
    let pre_d = dev.upload(&dinv.iter().zip(mask).map(|(d, q)| d * q).collect::<Vec<_>>())?;
    let mut cycle = match pre {
        Some((mg, shift)) => Some(Cycle::new(mg, dev, if shift != 0.0 { vec![(&kd, 1.0), (&md, shift)] } else { vec![(&kd, 1.0)] })?),
        None => None,
    };
    let mul = |op: &D::Op, x: &D::V| -> Result<D::V> {
        let mut y = dev.zeros(n)?;
        dev.apply(op, x, &mut y)?;
        dev.mul_assign(&mask_d, &mut y)?;
        Ok(y)
    };
    let combine = |basis: &[&D::V], c: &[f64]| -> Result<D::V> {
        let mut x = dev.zeros(n)?;
        dev.combine(basis, c, &mut x)?;
        Ok(x)
    };
    // Rayleigh-Ritz on a basis: the lowest Ritz pairs and their coefficients,
    // after an M-orthonormalisation that drops dependent directions
    let rr = |s: &[&D::V], ks: &[&D::V], ms: &[&D::V], want: usize| -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let q = s.len();
        let mut gm = vec![0.0; q * q];
        let mut gk = vec![0.0; q * q];
        let mut pairs = Vec::with_capacity(q * (q + 1));
        for i in 0..q {
            for j in i..q {
                pairs.push((s[i], ms[j]));
                pairs.push((s[i], ks[j]));
            }
        }
        let got = dev.dots(&pairs)?;
        let mut at = 0;
        for i in 0..q {
            for j in i..q {
                let (a, b) = (got[at], got[at + 1]);
                at += 2;
                gm[i * q + j] = a;
                gm[j * q + i] = a;
                gk[i * q + j] = b;
                gk[j * q + i] = b;
            }
        }
        let d: Vec<f64> = (0..q).map(|i| if gm[i * q + i] > 0.0 { 1.0 / gm[i * q + i].sqrt() } else { 0.0 }).collect();
        let gs: Vec<f64> = (0..q * q).map(|p| gm[p] * d[p / q] * d[p % q]).collect();
        let (w, v) = sym_eig(&gs, q)?;
        let keep: Vec<usize> = (0..q).filter(|i| w[*i] > 1e-10 * w[q - 1].max(1e-300)).collect();
        let r = keep.len();
        if r == 0 {
            bail!("lobpcg: the search space collapsed");
        }
        let mut t = vec![0.0; q * r];
        for (c, &i) in keep.iter().enumerate() {
            let f = 1.0 / w[i].sqrt();
            for a in 0..q {
                t[a * r + c] = d[a] * v[a][i] * f;
            }
        }
        let mut gt = vec![0.0; q * r];
        for a in 0..q {
            for c in 0..r {
                gt[a * r + c] = (0..q).map(|b| gk[a * q + b] * t[b * r + c]).sum();
            }
        }
        let mut a = vec![0.0; r * r];
        for c in 0..r {
            for e in 0..r {
                a[c * r + e] = (0..q).map(|b| t[b * r + c] * gt[b * r + e]).sum();
            }
        }
        let (lam, y) = sym_eig(&a, r)?;
        let take = want.min(r);
        let coef = (0..take).map(|i| (0..q).map(|b| (0..r).map(|c| t[b * r + c] * y[c][i]).sum()).collect()).collect();
        Ok((lam[..take].to_vec(), coef))
    };
    fn refs<T>(v: &[T]) -> Vec<&T> {
        v.iter().collect()
    }

    let mut x: Vec<D::V> = vec![];
    for g in guess {
        x.push(dev.upload(&g.iter().zip(mask).map(|(a, b)| a * b).collect::<Vec<_>>())?);
    }
    let mut kx: Vec<D::V> = x.iter().map(|v| mul(&kd, v)).collect::<Result<_>>()?;
    let mut mx: Vec<D::V> = x.iter().map(|v| mul(&md, v)).collect::<Result<_>>()?;
    let (mut lam, coef) = rr(&refs(&x), &refs(&kx), &refs(&mx), nb)?;
    let all = |set: &[D::V], coef: &[Vec<f64>]| -> Result<Vec<D::V>> { coef.iter().map(|c| combine(&refs(set), c)).collect() };
    (x, kx, mx) = (all(&x, &coef)?, all(&kx, &coef)?, all(&mx, &coef)?);
    let (mut p, mut kp, mut mp): (Vec<D::V>, Vec<D::V>, Vec<D::V>) = (vec![], vec![], vec![]);
    let mut resid: f64;
    let mut it = 0;
    let (mut best, mut since) = (f64::INFINITY, 0usize);
    // the size of K (its largest diagonal entry): what rounding leaves of a residual is measured with it
    let kmax = dinv.iter().zip(mask).filter(|(d, q)| **q != 0.0 && **d > 0.0).map(|(d, _)| 1.0 / d).fold(0.0f64, f64::max);
    let converged;
    loop {
        // the residuals r = K x - lambda M x, with what measures them
        let mut rs: Vec<D::V> = vec![];
        for i in 0..x.len() {
            rs.push(combine(&[&kx[i], &mx[i]], &[1.0, -lam[i]])?);
        }
        let sizes = dev.dots(&(0..x.len()).flat_map(|i| [(&rs[i], &rs[i]), (&mx[i], &mx[i]), (&x[i], &x[i]), (&x[i], &mx[i])]).collect::<Vec<_>>())?;
        let mut res: Vec<(D::V, f64, f64, f64, bool)> = vec![];
        for (i, r) in rs.into_iter().enumerate() {
            let (rn, mn, xn) = (sizes[4 * i].sqrt(), sizes[4 * i + 1].sqrt().max(1e-300), sizes[4 * i + 2].sqrt());
            // A free structure moves as a rigid body without force: an
            // eigenvalue at zero, which comes out as whatever rounding
            // leaves of x^T K x.
            let rigid = lam[i].abs() * sizes[4 * i + 3] <= EIGEN_SLACK * f64::EPSILON * kmax * xn * xn;
            res.push((r, rn, mn, xn, rigid));
        }
        // (the residual of a rigid motion is measured against the lowest eigenvalue that is not one)
        let lowest = (0..x.len()).filter(|i| !res[*i].4).map(|i| lam[i].abs()).fold(f64::INFINITY, f64::min);
        let lowest = if lowest.is_finite() { lowest } else { lam.iter().fold(0.0f64, |m, v| m.max(v.abs())) };
        // the residuals that have a direction to give, then their preconditioned form
        let mut raw: Vec<D::V> = vec![];
        resid = 0.0;
        let mut all = true;
        for (i, (mut r, rn, mn, xn, rigid)) in res.into_iter().enumerate() {
            let scale = (if rigid { lowest } else { lam[i].abs() }).max(1e-300) * mn;
            let rel = rn / scale;
            // What rounding leaves of this residual: K x and lambda M x agree
            // to the digits of K x, which is as large as |K| |x|. On a thin
            // structure that is a million times the residual of a well
            // converged pair, and no iteration brings the residual below it.
            let rounding = EIGEN_SLACK * f64::EPSILON * kmax * xn / scale;
            if i < nev {
                resid = resid.max(rel);
                if rel > tol.max(rounding) {
                    all = false;
                }
            }
            // Every vector stays in the search until the wanted ones have all
            // converged: taking one out as it converges leaves the others to
            // an iteration that no longer contracts (their residuals then
            // wander above the tolerance for good). Only a residual at the
            // level of rounding is left out: it has no direction.
            if rel > rounding.max(1e-14) {
                if cycle.is_none() {
                    dev.mul_assign(&pre_d, &mut r)?;
                }
                raw.push(r);
            }
        }
        if let Some(c) = cycle.as_mut() {
            let mut z: Vec<D::V> = (0..raw.len()).map(|_| dev.zeros(n)).collect::<Result<_>>()?;
            c.apply_many(&refs(&raw), &mut z)?;
            raw = z;
        }
        // A tolerance below what rounding leaves of the residual is never
        // met: when the best residual has not improved for a long stretch,
        // the iteration has given what it can.
        if resid < 0.9 * best {
            best = resid;
            since = 0;
        } else {
            since += 1;
        }
        if all || it >= maxit || raw.is_empty() || since >= if cycle.is_some() { STALLED_MULTIGRID } else { STALLED } {
            converged = all;
            break;
        }
        it += 1;
        // The search space is spanned by the vectors, the new directions and
        // the directions of the step before, made orthonormal in the mass
        // one vector after the other, as vectors on the device. (Left to the
        // Gram matrices of the Rayleigh-Ritz step, the part of a direction
        // that is new would be the difference of large numbers: a good
        // preconditioner returns mostly the vectors themselves once the
        // pairs are close, the residuals then stopped falling a factor of a
        // hundred above their rounding and drifted up from there.)
        let (mut w, mut kw, mut mw): (Vec<D::V>, Vec<D::V>, Vec<D::V>) = (vec![], vec![], vec![]);
        for mut z in raw {
            // (its parts along the vectors and the earlier directions, which
            // are orthonormal, are taken out together, and what rounding left
            // of them a second time)
            let mut before = 0.0;
            for pass in 0..PASSES {
                let mut c = dev.dots(&std::iter::once(&z).chain(&mx).chain(&mw).map(|v| (v, &z)).collect::<Vec<_>>())?;
                let size = c.remove(0);
                if pass == 0 {
                    before = size;
                }
                c.iter_mut().for_each(|v| *v = -*v);
                let mut along = refs(&x);
                along.extend(refs(&w));
                dev.combine(&along, &c, &mut z)?;
            }
            let mut mz = mul(&md, &z)?;
            let left = dev.dots(&[(&z, &z), (&z, &mz)])?;
            // (nothing is left of a direction that lay in the span of the others)
            let norm = left[1];
            if !(left[0] > DEPENDENT * before) || !(norm > 0.0) {
                continue;
            }
            dev.scale(1.0 / norm.sqrt(), &mut z)?;
            dev.scale(1.0 / norm.sqrt(), &mut mz)?;
            kw.push(mul(&kd, &z)?);
            w.push(z);
            mw.push(mz);
        }
        let (mut q, mut kq, mut mq): (Vec<D::V>, Vec<D::V>, Vec<D::V>) = (vec![], vec![], vec![]);
        for ((mut v, mut kv), mut mv) in p.into_iter().zip(kp).zip(mp) {
            let mut before = 0.0;
            for pass in 0..PASSES {
                let mut c = dev.dots(&std::iter::once(&mv).chain(&mx).chain(&mw).chain(&mq).map(|other| (other, &v)).collect::<Vec<_>>())?;
                let size = c.remove(0);
                if pass == 0 {
                    before = size;
                }
                c.iter_mut().for_each(|t| *t = -*t);
                // (the products follow the direction in both passes: on a
                // slender structure a residual is the difference of products
                // a billion times its size, and a product that lacks what the
                // second pass took out of its vector stalls the iteration)
                for (t, sets) in [(&mut v, [&x, &w, &q]), (&mut kv, [&kx, &kw, &kq]), (&mut mv, [&mx, &mw, &mq])] {
                    let along: Vec<&D::V> = sets.iter().flat_map(|s| s.iter()).collect();
                    dev.combine(&along, &c, t)?;
                }
            }
            let mut norm = dev.dot(&v, &mv)?;
            if !(norm > DEPENDENT * before) {
                continue;
            }
            if norm < 1e-4 * before {
                // most of it went: its products, carried through the subtractions, have lost their digits
                kv = mul(&kd, &v)?;
                mv = mul(&md, &v)?;
                norm = dev.dot(&v, &mv)?;
                if !(norm > 0.0) {
                    continue;
                }
            }
            for t in [&mut v, &mut kv, &mut mv] {
                dev.scale(1.0 / norm.sqrt(), t)?;
            }
            q.push(v);
            kq.push(kv);
            mq.push(mv);
        }
        let (nx, nkx, nmx, np, nkp, nmp, l2);
        {
            let mut s = refs(&x);
            s.extend(refs(&w));
            s.extend(refs(&q));
            let mut ks = refs(&kx);
            ks.extend(refs(&kw));
            ks.extend(refs(&kq));
            let mut ms = refs(&mx);
            ms.extend(refs(&mw));
            ms.extend(refs(&mq));
            let (l, coef) = rr(&s, &ks, &ms, x.len())?;
            let nxb = x.len();
            let cp: Vec<Vec<f64>> = coef.iter().map(|c| c.iter().enumerate().map(|(i, v)| if i < nxb { 0.0 } else { *v }).collect()).collect();
            // (the new vectors and the new directions of a set: combinations of the same vectors, formed together)
            let both: Vec<&[f64]> = coef.iter().chain(&cp).map(|c| c.as_slice()).collect();
            let comb = |set: &[&D::V]| -> Result<(Vec<D::V>, Vec<D::V>)> {
                let mut out: Vec<D::V> = (0..both.len()).map(|_| dev.zeros(n)).collect::<Result<_>>()?;
                dev.combine_many(set, &both, &mut out.iter_mut().collect::<Vec<_>>())?;
                let dirs = out.split_off(coef.len());
                Ok((out, dirs))
            };
            (nx, np) = comb(&s)?;
            (nkx, nkp) = comb(&ks)?;
            (nmx, nmp) = comb(&ms)?;
            l2 = l;
        }
        (x, kx, mx, p, kp, mp, lam) = (nx, nkx, nmx, np, nkp, nmp, l2);
        // the products are carried by linear combination; recompute them now
        // and then so that rounding does not accumulate in them
        if it % 16 == 0 {
            kx = x.iter().map(|v| mul(&kd, v)).collect::<Result<_>>()?;
            mx = x.iter().map(|v| mul(&md, v)).collect::<Result<_>>()?;
            kp = p.iter().map(|v| mul(&kd, v)).collect::<Result<_>>()?;
            mp = p.iter().map(|v| mul(&md, v)).collect::<Result<_>>()?;
        }
    }
    let mut values = vec![];
    let mut vectors = vec![];
    for i in 0..nev.min(x.len()) {
        let (kxi, mxi) = (mul(&kd, &x[i])?, mul(&md, &x[i])?);
        let mm = dev.dot(&x[i], &mxi)?;
        values.push(dev.dot(&x[i], &kxi)? / mm);
        let mut v = dev.download(&x[i])?;
        let nrm = mm.max(0.0).sqrt();
        v.iter_mut().for_each(|c| *c /= nrm);
        vectors.push(v);
    }
    Ok(LobpcgResult { values, vectors, iterations: it, residual: resid, converged })
}

/// A load pattern with its time history.
#[derive(Clone, Debug)]
pub struct Source {
    /// Spatial pattern (lattice vector).
    pub pattern: Vec<f64>,
    /// Amplitude at each time step.
    pub signal: Vec<f64>,
}

/// An explicit time-domain run of `M u'' + C u' + K u = f(t)` with lumped
/// mass and mass-proportional damping.
#[derive(Clone, Debug)]
pub struct Explicit {
    pub k: BlockOp<f64>,
    /// Inverse lumped mass per lattice entry; 0 where the entry is fixed or
    /// inactive.
    pub minv: Vec<f64>,
    /// Damping rate `c / m` per lattice entry (1/s): absorbing layers,
    /// boundary impedances.
    pub damp: Vec<f64>,
    pub dt: f64,
    pub steps: usize,
    pub sources: Vec<Source>,
    /// Lattice entries recorded at every step.
    pub probes: Vec<usize>,
    /// Steps after which the whole field is saved.
    pub snapshots: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct ExplicitResult {
    /// One time series per probe.
    pub probes: Vec<Vec<f64>>,
    /// The saved fields.
    pub snapshots: Vec<Vec<f64>>,
    /// The field after the last step.
    pub last: Vec<f64>,
    /// Wall time of the time loop (s).
    pub seconds: f64,
    /// Lattice entries advanced per second.
    pub rate: f64,
}

/// Run an explicit simulation on a device from rest (central differences).
/// A device that has the step fused with the operator takes it (one pass
/// over the lattice per step instead of two).
pub fn explicit<D: Device>(dev: &D, run: &Explicit) -> Result<ExplicitResult> {
    explicit_with(dev, run, true)
}

/// [`explicit`], with the operator and the update as separate passes when
/// `fused` is false: the same arithmetic in another order of the terms.
pub fn explicit_with<D: Device>(dev: &D, run: &Explicit, fused: bool) -> Result<ExplicitResult> {
    let n = run.minv.len();
    let dt = run.dt;
    dev.lattice(run.k.nn)?;
    let a: Vec<f64> = run.damp.iter().map(|d| 0.5 * d * dt).collect();
    let ca = dev.upload(&(0..n).map(|i| dt * dt * run.minv[i] / (1.0 + a[i])).collect::<Vec<_>>())?;
    let cb = dev.upload(&(0..n).map(|i| if run.minv[i] != 0.0 { (1.0 - a[i]) / (1.0 + a[i]) } else { 0.0 }).collect::<Vec<_>>())?;
    let cc = dev.upload(&(0..n).map(|i| if run.minv[i] != 0.0 { 2.0 / (1.0 + a[i]) } else { 0.0 }).collect::<Vec<_>>())?;
    let k = dev.operator(&run.k)?;
    let patterns: Vec<D::V> = run.sources.iter().map(|s| dev.upload(&s.pattern)).collect::<Result<_>>()?;
    let mut u = dev.zeros(n)?;
    let mut uold = dev.zeros(n)?;
    let mut r = dev.zeros(n)?;
    let np = run.probes.len();
    let idx = dev.upload_indices(&run.probes)?;
    let mut rec = dev.zeros((np * run.steps).max(1))?;
    let mut snapshots = vec![];
    // (the fused step takes one load pattern)
    let fused = fused && dev.has_step() && run.k.dr == run.k.dc && run.sources.len() <= 1;
    let still = if fused && patterns.is_empty() { Some(dev.zeros(n)?) } else { None };
    dev.sync()?;
    let t0 = std::time::Instant::now();
    for step in 0..run.steps {
        if fused {
            let amp = run.sources.first().and_then(|s| s.signal.get(step).copied()).unwrap_or(0.0);
            dev.step(&k, &u, &mut uold, &ca, &cb, &cc, patterns.first().or(still.as_ref()).unwrap(), amp)?;
        } else {
            dev.apply(&k, &u, &mut r)?;
            for (s, p) in run.sources.iter().zip(&patterns) {
                let amp = s.signal.get(step).copied().unwrap_or(0.0);
                if amp != 0.0 {
                    dev.axpy(-amp, p, &mut r)?;
                }
            }
            dev.leapfrog(&u, &mut uold, &r, &ca, &cb, &cc)?;
        }
        std::mem::swap(&mut u, &mut uold);
        if np > 0 {
            dev.gather(&u, &idx, np, &mut rec, step * np)?;
        }
        if run.snapshots.contains(&(step + 1)) {
            snapshots.push(dev.download(&u)?);
        }
    }
    dev.sync()?;
    let seconds = t0.elapsed().as_secs_f64();
    let flat = dev.download(&rec)?;
    let probes = (0..np).map(|p| (0..run.steps).map(|s| flat[s * np + p]).collect()).collect();
    Ok(ExplicitResult { probes, snapshots, last: dev.download(&u)?, seconds, rate: (n * run.steps) as f64 / seconds.max(1e-12) })
}

/// Time signals for the sources of an explicit run.
pub mod signal {
    use std::f64::consts::PI;

    /// A tone burst of `cycles` periods of frequency `freq` under a Hann
    /// window, sampled at `dt`.
    pub fn tone_burst(freq: f64, cycles: f64, dt: f64, steps: usize) -> Vec<f64> {
        let len = cycles / freq;
        (0..steps)
            .map(|i| {
                let t = i as f64 * dt;
                if t > len { 0.0 } else { 0.5 * (1.0 - (2.0 * PI * t / len).cos()) * (2.0 * PI * freq * t).sin() }
            })
            .collect()
    }

    /// A Gaussian pulse centred at `t0` with standard deviation `sigma`.
    pub fn gaussian(t0: f64, sigma: f64, dt: f64, steps: usize) -> Vec<f64> {
        (0..steps).map(|i| (-0.5 * ((i as f64 * dt - t0) / sigma).powi(2)).exp()).collect()
    }

    /// A Ricker wavelet (second derivative of a Gaussian) of peak frequency
    /// `freq`, delayed by `1.5 / freq`.
    pub fn ricker(freq: f64, dt: f64, steps: usize) -> Vec<f64> {
        (0..steps)
            .map(|i| {
                let a = (PI * freq * (i as f64 * dt - 1.5 / freq)).powi(2);
                (1.0 - 2.0 * a) * (-a).exp()
            })
            .collect()
    }

    /// A sine switched on smoothly over `ramp` periods.
    pub fn sine(freq: f64, ramp: f64, dt: f64, steps: usize) -> Vec<f64> {
        (0..steps)
            .map(|i| {
                let t = i as f64 * dt;
                let env = if ramp > 0.0 && t * freq < ramp { 0.5 * (1.0 - (PI * t * freq / ramp).cos()) } else { 1.0 };
                env * (2.0 * PI * freq * t).sin()
            })
            .collect()
    }

    /// A step at time zero.
    pub fn step(steps: usize) -> Vec<f64> {
        vec![1.0; steps]
    }
}

/// The arithmetic of a GPU without double precision, on the CPU: vectors and
/// element matrices are `f32` and so is every product and sum, dot products
/// are summed as the kernels sum them (partial sums in `f32`). The tests of
/// the single-precision paths of the solvers run on it on every machine.
#[cfg(test)]
pub(crate) mod single {
    use super::*;

    pub struct Single;

    pub struct SingleOp {
        op: BlockOp<f64>,
        table: Vec<f32>,
    }

    impl Device for Single {
        type V = Vec<f32>;
        type Op = SingleOp;
        type Idx = Vec<usize>;

        fn name(&self) -> String {
            "cpu in single precision".into()
        }
        fn zeros(&self, n: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; n])
        }
        fn upload(&self, x: &[f64]) -> Result<Vec<f32>> {
            Ok(x.iter().map(|v| *v as f32).collect())
        }
        fn download(&self, v: &Vec<f32>) -> Result<Vec<f64>> {
            Ok(v.iter().map(|x| *x as f64).collect())
        }
        fn upload_indices(&self, idx: &[usize]) -> Result<Vec<usize>> {
            Ok(idx.to_vec())
        }
        fn operator(&self, op: &BlockOp<f64>) -> Result<SingleOp> {
            Ok(SingleOp { op: op.clone(), table: op.table.iter().map(|v| *v as f32).collect() })
        }
        /// [`BlockOp::apply`] in `f32`.
        fn apply(&self, a: &SingleOp, x: &Vec<f32>, y: &mut Vec<f32>) -> Result<()> {
            let op = &a.op;
            let (dr, dc) = (op.dr, op.dc);
            let [nx, ny, nz] = op.nn;
            let (ex, ey, ez) = (nx - 1, ny - 1, nz - 1);
            let ms = op.msize();
            for (n, yn) in y.chunks_mut(dr).enumerate() {
                let (i, j, k) = (n / (ny * nz), (n / nz) % ny, n % nz);
                yn.fill(0.0);
                for o in 0..8usize {
                    let (ox, oy, oz) = (o & 1, (o >> 1) & 1, (o >> 2) & 1);
                    if i + ox < 1 || j + oy < 1 || k + oz < 1 {
                        continue;
                    }
                    let (ei, ej, ek) = (i + ox - 1, j + oy - 1, k + oz - 1);
                    if ei >= ex || ej >= ey || ek >= ez {
                        continue;
                    }
                    let e = (ei * ey + ej) * ez + ek;
                    let id = op.eidx[e] as usize;
                    if id == 0 {
                        continue;
                    }
                    let s = if op.escale.is_empty() { 1.0 } else { op.escale[e] as f32 };
                    let ke = &a.table[(id - 1) * ms..id * ms];
                    let an = (1 - ox) | ((1 - oy) << 1) | ((1 - oz) << 2);
                    for b in 0..8usize {
                        let m = ((ei + (b & 1)) * ny + ej + ((b >> 1) & 1)) * nz + ek + ((b >> 2) & 1);
                        if op.kron {
                            let w = ke[an * 8 + b] * s;
                            for c in 0..dr {
                                yn[c] += w * x[m * dr + c];
                            }
                        } else {
                            for r in 0..dr {
                                let row = &ke[(an * dr + r) * 8 * dc + b * dc..][..dc];
                                let mut acc = 0.0f32;
                                for c in 0..dc {
                                    acc += row[c] * x[m * dc + c];
                                }
                                yn[r] += acc * s;
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        fn dot(&self, a: &Vec<f32>, b: &Vec<f32>) -> Result<f64> {
            Ok(a.chunks(256).zip(b.chunks(256)).map(|(p, q)| p.iter().zip(q).fold(0.0f32, |s, (u, v)| s + u * v) as f64).sum())
        }
        fn axpy(&self, alpha: f64, x: &Vec<f32>, y: &mut Vec<f32>) -> Result<()> {
            let alpha = alpha as f32;
            y.iter_mut().zip(x).for_each(|(yi, xi)| *yi += alpha * xi);
            Ok(())
        }
        fn xpby(&self, x: &Vec<f32>, beta: f64, y: &mut Vec<f32>) -> Result<()> {
            let beta = beta as f32;
            y.iter_mut().zip(x).for_each(|(yi, xi)| *yi = xi + beta * *yi);
            Ok(())
        }
        fn mul(&self, a: &Vec<f32>, b: &Vec<f32>, y: &mut Vec<f32>) -> Result<()> {
            y.iter_mut().zip(a.iter().zip(b)).for_each(|(yi, (ai, bi))| *yi = ai * bi);
            Ok(())
        }
        fn mul_assign(&self, d: &Vec<f32>, x: &mut Vec<f32>) -> Result<()> {
            x.iter_mut().zip(d).for_each(|(xi, di)| *xi *= di);
            Ok(())
        }
        fn copy(&self, x: &Vec<f32>, y: &mut Vec<f32>) -> Result<()> {
            y.copy_from_slice(x);
            Ok(())
        }
        fn scale(&self, alpha: f64, x: &mut Vec<f32>) -> Result<()> {
            let alpha = alpha as f32;
            x.iter_mut().for_each(|v| *v *= alpha);
            Ok(())
        }
        fn leapfrog(&self, u: &Vec<f32>, uold: &mut Vec<f32>, r: &Vec<f32>, ca: &Vec<f32>, cb: &Vec<f32>, cc: &Vec<f32>) -> Result<()> {
            for (i, o) in uold.iter_mut().enumerate() {
                *o = cc[i] * u[i] - cb[i] * *o - ca[i] * r[i];
            }
            Ok(())
        }
        fn gather(&self, x: &Vec<f32>, idx: &Vec<usize>, n: usize, out: &mut Vec<f32>, offset: usize) -> Result<()> {
            for i in 0..n {
                out[offset + i] = x[idx[i]];
            }
            Ok(())
        }
        fn double(&self) -> bool {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blockop::{SizeClasses, build_table, real_sizes};
    use crate::element::{mass_brick, scalar_brick};
    use crate::grid::Grid;

    /// A string of scalar elements: the 1-D wave equation.
    fn rod(n: usize) -> (Grid, BlockOp<f64>, BlockOp<f64>) {
        let grid = Grid::uniform([0.0; 3], [n as f64, 1.0, 1.0], [n, 1, 1]).unwrap();
        let classes = SizeClasses::new(&real_sizes(&grid));
        let (eidx, kt) = build_table(&grid, &classes, |_| Some(0), |h, _| scalar_brick::<f64>(h, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]));
        let (_, mt) = build_table(&grid, &classes, |_| Some(0), |h, _| mass_brick::<f64>(h));
        let k = BlockOp { nn: grid.nn(), dr: 1, dc: 1, kron: false, eidx: eidx.clone(), escale: vec![], table: kt };
        let m = BlockOp { nn: grid.nn(), dr: 1, dc: 1, kron: false, eidx, escale: vec![], table: mt };
        (grid, k, m)
    }

    #[test]
    fn combinations_have_the_bits_of_their_terms_one_by_one() {
        // on one thread and on several
        for n in [300usize, 70_001] {
            let v = |j: usize| -> Vec<f64> { (0..n).map(|i| ((i * (j + 3) * 2654435761) % 1009) as f64 / 1009.0 - 0.5).collect() };
            let basis: Vec<Vec<f64>> = (0..5).map(v).collect();
            let refs: Vec<&Vec<f64>> = basis.iter().collect();
            let coefs = [vec![0.3, -1.7, 0.0, 2.5, 1e-3], vec![0.0; 5], vec![1.0, 1.0, -1.0, 0.25, 7.0]];
            let mut outs: Vec<Vec<f64>> = (10..13).map(v).collect();
            let mut exact = outs.clone();
            for (o, c) in exact.iter_mut().zip(&coefs) {
                for (b, cj) in basis.iter().zip(c) {
                    Cpu.axpy(*cj, b, o).unwrap();
                }
            }
            Cpu.combine_many(&refs, &coefs.iter().map(|c| c.as_slice()).collect::<Vec<_>>(), &mut outs.iter_mut().collect::<Vec<_>>()).unwrap();
            assert_eq!(outs, exact);
            let mut one = v(10);
            Cpu.combine(&refs, &coefs[0], &mut one).unwrap();
            assert_eq!(one, exact[0]);
            // several dot products: each as it is alone
            let pairs: Vec<(&Vec<f64>, &Vec<f64>)> = (0..5).map(|j| (&basis[j], &outs[j % 3])).collect();
            for ((a, b), got) in pairs.iter().zip(Cpu.dots(&pairs).unwrap()) {
                assert_eq!(got.to_bits(), Cpu.dot(a, b).unwrap().to_bits());
            }
        }
        // coefficients that do not fit the vectors are refused
        assert!(Cpu.combine(&[&vec![1.0; 4]], &[1.0, 2.0], &mut vec![0.0; 4]).is_err());
        assert!(Cpu.combine(&[&vec![1.0; 4]], &[1.0], &mut vec![0.0; 5]).is_err());
    }

    #[test]
    fn device_pcg_solves_a_poisson_problem() {
        let (grid, k, _) = rod(60);
        let n = grid.n_nodes();
        // fixed at x = 0, unit flux at the far end: the solution is linear
        let mask: Vec<f64> = (0..n).map(|i| if grid.node_pos(i)[0] == 0.0 { 0.0 } else { 1.0 }).collect();
        let mut b = vec![0.0; n];
        for i in 0..n {
            if grid.node_pos(i)[0] == 60.0 {
                b[i] = 0.25;
            }
        }
        let dinv: Vec<f64> = k.diagonal().iter().map(|d| 1.0 / d).collect();
        let (x, info) = pcg(&Cpu, &k, &b, &mask, &dinv, 1e-12, 2000).unwrap();
        assert!(info.converged);
        for i in 0..n {
            assert!((x[i] - grid.node_pos(i)[0]).abs() < 1e-8, "{} at {}", x[i], grid.node_pos(i)[0]);
        }
    }

    #[test]
    fn single_precision_is_refined_to_the_tolerance() {
        // the same problem on a device without doubles: corrections in single precision, residuals in double
        let (grid, k, _) = rod(60);
        let n = grid.n_nodes();
        let mask: Vec<f64> = (0..n).map(|i| if grid.node_pos(i)[0] == 0.0 { 0.0 } else { 1.0 }).collect();
        let b: Vec<f64> = (0..n).map(|i| if grid.node_pos(i)[0] == 60.0 { 0.25 } else { 0.0 }).collect();
        let dinv: Vec<f64> = k.diagonal().iter().map(|d| 1.0 / d).collect();
        let (x, info) = pcg(&single::Single, &k, &b, &mask, &dinv, 1e-12, 5000).unwrap();
        assert!(info.converged && info.residual <= 1e-12, "{info:?}");
        for i in 0..n {
            assert!((x[i] - grid.node_pos(i)[0]).abs() < 1e-8, "{} at {}", x[i], grid.node_pos(i)[0]);
        }
    }

    #[test]
    fn device_lobpcg_finds_the_modes_of_a_rod() {
        // fixed-free rod of n elements, consistent mass:
        // lambda_j = (6 / h^2) (1 - cos t) / (2 + cos t), t = (2 j - 1) pi / (2 n)
        let nel = 40;
        let (grid, k, m) = rod(nel);
        let n = grid.n_nodes();
        let mask: Vec<f64> = (0..n).map(|i| if grid.node_pos(i)[0] == 0.0 { 0.0 } else { 1.0 }).collect();
        let dinv: Vec<f64> = k.diagonal().iter().map(|d| 1.0 / d).collect();
        let guess: Vec<Vec<f64>> = (0..5).map(|j| (0..n).map(|i| ((grid.node_pos(i)[0] * (j as f64 + 0.5) * 0.11).sin()) + 0.01 * ((i * (j + 3)) % 7) as f64).collect()).collect();
        let r = lobpcg(&Cpu, &k, &m, &mask, &dinv, &guess, 3, 1e-8, 3000).unwrap();
        assert!(r.converged, "residual {} after {}", r.residual, r.iterations);
        for j in 0..3 {
            let t = (2.0 * j as f64 + 1.0) * std::f64::consts::PI / (2.0 * nel as f64);
            let exact = 6.0 * (1.0 - t.cos()) / (2.0 + t.cos());
            assert!((r.values[j] - exact).abs() < 1e-8 * exact, "{} vs {exact}", r.values[j]);
        }
    }

    #[test]
    fn explicit_wave_travels_at_the_wave_speed() {
        // unit wave speed: a pulse injected at x = 0 arrives at x = 150 after t = 150
        let (grid, k, m) = rod(300);
        let n = grid.n_nodes();
        let lumped = m.apply_vec(&vec![1.0; n]);
        let minv: Vec<f64> = lumped.iter().map(|v| 1.0 / v).collect();
        let dt = 0.5;
        let steps = 500;
        let mut pattern = vec![0.0; n];
        for i in 0..n {
            if grid.node_pos(i)[0] == 0.0 {
                pattern[i] = 0.25;
            }
        }
        let probes: Vec<usize> = (0..n).filter(|i| grid.node_pos(*i)[0] == 150.0).take(1).collect();
        let run = Explicit { k, minv, damp: vec![0.0; n], dt, steps, sources: vec![Source { pattern, signal: signal::gaussian(40.0, 8.0, dt, steps) }], probes, snapshots: vec![steps] };
        let r = explicit(&Cpu, &run).unwrap();
        // the force pulse launches a velocity pulse: its peak passes the probe at t = 40 + 150
        let v: Vec<f64> = r.probes[0].windows(2).map(|w| (w[1] - w[0]) / dt).collect();
        let peak = (0..v.len()).max_by(|a, b| v[*a].partial_cmp(&v[*b]).unwrap()).unwrap();
        assert!(((peak as f64 + 1.0) * dt - 190.0).abs() < 3.0, "peak at t = {}", (peak as f64 + 1.0) * dt);
        // velocity amplitude: force / (2 x impedance)... half of the pulse goes nowhere at a free end: v = F / z = 1
        assert!((v[peak] - 1.0).abs() < 0.02, "peak velocity {}", v[peak]);
        assert_eq!(r.snapshots.len(), 1);
    }
}
