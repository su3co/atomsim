//! Eigen-solvers.
//!
//! * [`lanczos`]: the symmetric generalised problem `K x = lambda M x` by
//!   shift-invert Lanczos in the `M` inner product with full
//!   re-orthogonalisation: the eigenvalues closest to the shift, which is how
//!   the lowest modes of a structure are found. `M` may be singular (massless
//!   electric degrees of freedom).
//! * [`arnoldi`]: the complex non-Hermitian problem `A x = lambda B x`
//!   (damping, perfectly matched layers) near a shift, started from the
//!   undamped mode: faer's restarted Krylov-Schur iteration on the
//!   shift-invert operator.
//!
//! The dense eigen-decompositions and the sparse factorisations are faer's.
//! The Lanczos iteration is written here because it runs in the inner
//! product of a mass matrix that may be singular, which a solver for a
//! standard symmetric problem cannot take.
//!
//! The factorisation-free block solver of the GPU backends is
//! [`crate::device::lobpcg`].

use crate::linsolve::fixed_parallelism;
use anyhow::{Result, anyhow, bail};
use num_complex::Complex64 as C;

#[derive(Clone, Debug)]
pub struct EigOptions {
    /// Number of eigenpairs.
    pub nev: usize,
    /// Relative tolerance on the Ritz residual.
    pub tol: f64,
    /// Largest Krylov dimension (0: chosen from `nev`).
    pub max_dim: usize,
}

impl Default for EigOptions {
    fn default() -> Self {
        EigOptions { nev: 6, tol: 1e-10, max_dim: 0 }
    }
}

#[derive(Clone, Debug)]
pub struct EigResult {
    /// Eigenvalues `lambda`, closest to the shift first.
    pub values: Vec<f64>,
    /// Eigenvectors, normalised to unit modal mass (`x^T M x = 1`).
    pub vectors: Vec<Vec<f64>>,
    /// Krylov vectors used.
    pub dim: usize,
    pub converged: bool,
}

fn dotr(a: &[f64], b: &[f64]) -> f64 {
    crate::sparse::dot(a, b)
}

/// Eigen-decomposition of a real symmetric matrix (row-major, n x n):
/// eigenvalues ascending, eigenvectors as columns `v[i][j]` = component i of
/// vector j.
pub fn sym_eig(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    fixed_parallelism();
    let m = faer::Mat::<f64>::from_fn(n, n, |i, j| a[i * n + j]);
    let e = m.self_adjoint_eigen(faer::Side::Lower).map_err(|e| anyhow!("dense eigen-decomposition failed: {e:?}"))?;
    let s = e.S();
    let u = e.U();
    let vals: Vec<f64> = (0..n).map(|i| s[i]).collect();
    let vecs: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| u[(i, j)]).collect()).collect();
    Ok((vals, vecs))
}

/// Shift-invert Lanczos. `solve(b)` returns `(K - sigma M)^-1 b`, `mmul(x)`
/// returns `M x`; `n` is the size. Returns the `nev` eigenvalues closest to
/// `sigma`.
pub fn lanczos(n: usize, sigma: f64, solve: &mut dyn FnMut(&[f64]) -> Vec<f64>, mmul: &mut dyn FnMut(&[f64]) -> Vec<f64>, opts: &EigOptions) -> Result<EigResult> {
    let nev = opts.nev.min(n);
    if nev == 0 {
        bail!("no eigenpairs requested");
    }
    let max_dim = if opts.max_dim > 0 { opts.max_dim } else { (4 * nev + 40).max(80) }.min(n);
    // deterministic start vector, passed once through the operator so that it
    // has no component in the null space of M
    let mut seed = 0x9e3779b97f4a7c15u64;
    let start: Vec<f64> = (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    let mut w = solve(&mmul(&start));
    let mut mw = mmul(&w);
    let mut beta = dotr(&w, &mw).max(0.0).sqrt();
    if !(beta > 0.0) {
        bail!("the mass matrix annihilates the start vector: no eigenvalue problem to solve");
    }
    let mut v: Vec<Vec<f64>> = vec![];
    let mut mv: Vec<Vec<f64>> = vec![];
    let mut alphas: Vec<f64> = vec![];
    let mut betas: Vec<f64> = vec![];
    let mut result = None;
    for j in 0..max_dim {
        let inv = 1.0 / beta;
        v.push(w.iter().map(|x| x * inv).collect());
        mv.push(mw.iter().map(|x| x * inv).collect());
        w = solve(&mv[j]);
        let alpha = dotr(&w, &mv[j]);
        // full re-orthogonalisation in the M inner product, twice
        for _ in 0..2 {
            for i in 0..=j {
                let c = dotr(&w, &mv[i]);
                crate::sparse::axpy(-c, &v[i], &mut w);
            }
        }
        mw = mmul(&w);
        beta = dotr(&w, &mw).max(0.0).sqrt();
        alphas.push(alpha);
        let m = j + 1;
        let check = m >= nev && (m == max_dim || m % 4 == 0 || beta <= 1e-13 * alpha.abs());
        if check {
            let mut t = vec![0.0; m * m];
            for i in 0..m {
                t[i * m + i] = alphas[i];
                if i + 1 < m {
                    t[i * m + i + 1] = betas[i];
                    t[(i + 1) * m + i] = betas[i];
                }
            }
            let (theta, s) = sym_eig(&t, m)?;
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|a, b| theta[*b].abs().partial_cmp(&theta[*a].abs()).unwrap());
            let conv = order.iter().take(nev).all(|&i| (beta * s[m - 1][i]).abs() <= opts.tol * theta[i].abs());
            if conv || m == max_dim || beta <= 1e-13 * alpha.abs() {
                let mut values = vec![];
                let mut vectors = vec![];
                for &i in order.iter().take(nev) {
                    if theta[i] == 0.0 {
                        continue;
                    }
                    values.push(sigma + 1.0 / theta[i]);
                    let mut x = vec![0.0; n];
                    for (q, vq) in v.iter().enumerate() {
                        crate::sparse::axpy(s[q][i], vq, &mut x);
                    }
                    let mx = mmul(&x);
                    let nrm = dotr(&x, &mx).max(0.0).sqrt();
                    if nrm > 0.0 {
                        x.iter_mut().for_each(|c| *c /= nrm);
                    }
                    vectors.push(x);
                }
                // closest to the shift first, ascending for a shift below the spectrum
                let mut idx: Vec<usize> = (0..values.len()).collect();
                idx.sort_by(|a, b| (values[*a] - sigma).abs().partial_cmp(&(values[*b] - sigma).abs()).unwrap());
                result = Some(EigResult { values: idx.iter().map(|i| values[*i]).collect(), vectors: idx.iter().map(|i| vectors[*i].clone()).collect(), dim: m, converged: conv || beta <= 1e-13 * alpha.abs() });
                break;
            }
        }
        betas.push(beta);
        if !(beta > 0.0) {
            break;
        }
    }
    result.ok_or_else(|| anyhow!("the Lanczos iteration ended without a result"))
}

/// Complex eigenpairs near a shift.
#[derive(Clone, Debug)]
pub struct ComplexEig {
    pub values: Vec<C>,
    /// Unit 2-norm vectors.
    pub vectors: Vec<Vec<C>>,
}

/// The eigenvalues of `A x = lambda B x` closest to the shift `sigma`, by
/// faer's restarted Krylov-Schur iteration on the shift-invert operator:
/// `op(x)` returns `(A - sigma B)^-1 B x`, whose eigenvalues of largest
/// magnitude `theta` give `lambda = sigma + 1 / theta`. `start` is the first
/// Krylov vector (the undamped mode, for a damped one) and `dim` the largest
/// dimension of the Krylov space between restarts.
pub fn arnoldi(n: usize, sigma: C, op: &mut (dyn FnMut(&[C]) -> Vec<C> + Send), start: &[C], nev: usize, dim: usize) -> Result<ComplexEig> {
    use faer::matrix_free::eigen::{PartialEigenParams, partial_eigen, partial_eigen_scratch};
    fixed_parallelism();
    if !(crate::sparse::norm(start) > 0.0) {
        bail!("zero start vector");
    }
    let nev = nev.min(n);
    let mut apply = |x: &[C], y: &mut [C]| y.copy_from_slice(&op(x));
    let a = crate::linsolve::FnOp::new(n, &mut apply);
    let params = PartialEigenParams { max_dim: dim.min(n), ..Default::default() };
    let par = faer::Par::Seq;
    let mut mem = faer::dyn_stack::MemBuffer::new(partial_eigen_scratch(&a, nev, par, params));
    let mut vecs = faer::Mat::<C>::zeros(n, nev);
    let mut theta = vec![C::new(0.0, 0.0); nev];
    let info = partial_eigen(vecs.as_mut(), &mut theta, &a, faer::ColRef::from_slice(start), 1e-12, par, faer::dyn_stack::MemStack::new(&mut mem), params);
    if info.n_converged_eigen < nev {
        bail!("the eigen-solver found {} of {nev} eigenvalues near the shift", info.n_converged_eigen);
    }
    // closest to the shift first
    let mut order: Vec<usize> = (0..nev).filter(|i| theta[*i].norm() > 0.0).collect();
    order.sort_by(|a, b| theta[*b].norm().total_cmp(&theta[*a].norm()));
    let mut values = vec![];
    let mut vectors = vec![];
    for i in order {
        values.push(sigma + C::new(1.0, 0.0) / theta[i]);
        let mut x: Vec<C> = (0..n).map(|r| vecs[(r, i)]).collect();
        let nx = crate::sparse::norm(&x);
        x.iter_mut().for_each(|c| *c /= nx);
        vectors.push(x);
    }
    Ok(ComplexEig { values, vectors })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linsolve::Direct;
    use crate::sparse::Csr;

    fn lap1d(n: usize) -> Csr<f64> {
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for i in 0..n {
            r.push(i);
            c.push(i);
            v.push(2.0);
            if i > 0 {
                r.push(i);
                c.push(i - 1);
                v.push(-1.0);
            }
            if i + 1 < n {
                r.push(i);
                c.push(i + 1);
                v.push(-1.0);
            }
        }
        Csr::from_triplets(n, n, &r, &c, &v)
    }

    fn exact(n: usize, k: usize) -> f64 {
        2.0 - 2.0 * (std::f64::consts::PI * k as f64 / (n as f64 + 1.0)).cos()
    }

    #[test]
    fn lanczos_finds_the_lowest_modes() {
        let n = 400;
        let k = lap1d(n);
        let f = Direct::cholesky(&k).unwrap();
        let r = lanczos(n, 0.0, &mut |b| f.solve(b), &mut |x| x.to_vec(), &EigOptions { nev: 5, ..Default::default() }).unwrap();
        assert!(r.converged);
        for i in 0..5 {
            assert!((r.values[i] - exact(n, i + 1)).abs() < 1e-9 * exact(n, i + 1), "{} {}", r.values[i], exact(n, i + 1));
            let res: f64 = k.matvec(&r.vectors[i]).iter().zip(&r.vectors[i]).map(|(a, b)| (a - r.values[i] * b).powi(2)).sum::<f64>().sqrt();
            assert!(res < 1e-9);
        }
    }

    #[test]
    fn lanczos_with_a_shift_and_a_singular_mass() {
        // mass on the first half of the unknowns only
        let n = 200;
        let k = lap1d(n);
        let md: Vec<f64> = (0..n).map(|i| if i < n / 2 { 1.0 } else { 0.0 }).collect();
        let m = Csr::from_triplets(n, n, &(0..n).collect::<Vec<_>>(), &(0..n).collect::<Vec<_>>(), &md);
        let sigma = -0.01;
        let a = k.add_scaled(1.0, &m, -sigma);
        let f = Direct::lu(&a).unwrap();
        let r = lanczos(n, sigma, &mut |b| f.solve(b), &mut |x| m.matvec(x), &EigOptions { nev: 3, ..Default::default() }).unwrap();
        for i in 0..3 {
            let kx = k.matvec(&r.vectors[i]);
            let mx = m.matvec(&r.vectors[i]);
            let res: f64 = kx.iter().zip(&mx).map(|(a, b)| (a - r.values[i] * b).powi(2)).sum::<f64>().sqrt();
            assert!(res < 1e-8 * r.values[i].abs().max(1.0), "residual {res}");
            assert!(r.values[i] > 0.0);
        }
        assert!(r.values[0] < r.values[1] && r.values[1] < r.values[2]);
    }

    #[test]
    fn arnoldi_finds_a_damped_mode() {
        // (K + i c I) x = lambda x: eigenvalues are those of K shifted by i c
        let n = 120;
        let k = lap1d(n).to_complex();
        let cdamp = C::new(0.0, 0.05);
        let a = k.add_scaled(C::new(1.0, 0.0), &Csr::identity(n), cdamp);
        let target = exact(n, 2);
        let sigma = C::new(target * 1.01, 0.0);
        let f = Direct::lu(&a.add_scaled(C::new(1.0, 0.0), &Csr::identity(n), -sigma)).unwrap();
        let start: Vec<C> = (0..n).map(|i| C::new(((i * 7 % 13) as f64 - 6.0) * 0.1, 0.0)).collect();
        let r = arnoldi(n, sigma, &mut |x| f.solve(x), &start, 1, 30).unwrap();
        assert!((r.values[0] - (C::new(target, 0.0) + cdamp)).norm() < 1e-9);
    }
}
