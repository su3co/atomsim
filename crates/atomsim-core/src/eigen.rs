//! Eigen-solvers.
//!
//! * [`lanczos`]: the symmetric generalised problem `K x = lambda M x` by
//!   shift-invert Lanczos in the `M` inner product with full
//!   re-orthogonalisation: the eigenvalues closest to the shift, which is how
//!   the lowest modes of a structure are found. `M` may be singular (massless
//!   electric degrees of freedom).
//! * [`arnoldi`]: the complex non-Hermitian problem `A x = lambda B x`
//!   (damping, perfectly matched layers) by shift-invert Arnoldi near a
//!   shift, started from the undamped mode.
//! * [`lobpcg`]: the lowest modes with operator applications only (no
//!   factorisation): the solver of the GPU backends.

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

fn dotc(a: &[C], b: &[C]) -> C {
    crate::sparse::dot(a, b)
}

/// Shift-invert Arnoldi for `A x = lambda B x`: `op(x)` returns
/// `(A - sigma B)^-1 B x`. Runs `dim` steps from `start` and returns the
/// `nev` eigenvalues closest to `sigma`. No restart: meant for a few modes
/// next to a good shift (the undamped eigenvalue), where a Krylov space of a
/// few tens of vectors converges.
pub fn arnoldi(n: usize, sigma: C, op: &mut dyn FnMut(&[C]) -> Vec<C>, start: &[C], nev: usize, dim: usize) -> Result<ComplexEig> {
    fixed_parallelism();
    let m = dim.min(n).max(nev.min(n));
    let mut v: Vec<Vec<C>> = vec![];
    let mut h = vec![C::new(0.0, 0.0); (m + 1) * m];
    let nrm = crate::sparse::norm(start);
    if !(nrm > 0.0) {
        bail!("zero start vector");
    }
    v.push(start.iter().map(|x| x / nrm).collect());
    let mut used = m;
    for j in 0..m {
        let mut w = op(&v[j]);
        for _ in 0..2 {
            for i in 0..=j {
                let c = dotc(&v[i], &w);
                h[i * m + j] += c;
                crate::sparse::axpy(-c, &v[i], &mut w);
            }
        }
        let b = crate::sparse::norm(&w);
        h[(j + 1) * m + j] = C::new(b, 0.0);
        if b <= 1e-14 * h[j * m + j].norm().max(1e-300) {
            used = j + 1;
            break;
        }
        v.push(w.iter().map(|x| x / b).collect());
    }
    let k = used;
    let hm = faer::Mat::<C>::from_fn(k, k, |i, j| h[i * m + j]);
    let e = hm.eigen().map_err(|e| anyhow!("dense eigen-decomposition failed: {e:?}"))?;
    let (s, u) = (e.S(), e.U());
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|a, b| s[*b].norm().partial_cmp(&s[*a].norm()).unwrap());
    let mut values = vec![];
    let mut vectors = vec![];
    for &i in order.iter().take(nev) {
        if s[i].norm() == 0.0 {
            continue;
        }
        values.push(sigma + C::new(1.0, 0.0) / s[i]);
        let mut x = vec![C::new(0.0, 0.0); n];
        for q in 0..k {
            crate::sparse::axpy(u[(q, i)], &v[q], &mut x);
        }
        let nx = crate::sparse::norm(&x);
        x.iter_mut().for_each(|c| *c /= nx);
        vectors.push(x);
    }
    Ok(ComplexEig { values, vectors })
}

/// Result of [`lobpcg`].
#[derive(Clone, Debug)]
pub struct LobpcgResult {
    pub values: Vec<f64>,
    /// Unit modal mass.
    pub vectors: Vec<Vec<f64>>,
    pub iterations: usize,
    /// Largest relative residual `||K x - lambda M x|| / (lambda ||M x||)`.
    pub residual: f64,
    pub converged: bool,
}

/// Locally optimal block preconditioned conjugate gradients for the lowest
/// `nev` eigenpairs of `K x = lambda M x` with operator applications only.
/// `kmul`, `mmul` and `precond` map a vector to a vector; `guess` holds
/// `nev + extra` start vectors (the extra ones speed up convergence).
#[allow(clippy::too_many_arguments)]
pub fn lobpcg(
    n: usize,
    nev: usize,
    kmul: &mut dyn FnMut(&[f64]) -> Vec<f64>,
    mmul: &mut dyn FnMut(&[f64]) -> Vec<f64>,
    precond: &mut dyn FnMut(&[f64]) -> Vec<f64>,
    guess: Vec<Vec<f64>>,
    tol: f64,
    maxit: usize,
) -> Result<LobpcgResult> {
    let nb = guess.len();
    if nb < nev || nb == 0 {
        bail!("lobpcg needs at least nev start vectors");
    }
    // Rayleigh-Ritz on a basis S: returns the lowest nb Ritz pairs and the
    // coefficients, after an M-orthonormalisation of the basis by a Cholesky
    // of its Gram matrix (dropping dependent directions).
    fn rr(s: &[&Vec<f64>], ks: &[&Vec<f64>], ms: &[&Vec<f64>], nb: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let m = s.len();
        let mut gm = vec![0.0; m * m];
        let mut gk = vec![0.0; m * m];
        for i in 0..m {
            for j in i..m {
                let a = dotr(s[i], ms[j]);
                let b = dotr(s[i], ks[j]);
                gm[i * m + j] = a;
                gm[j * m + i] = a;
                gk[i * m + j] = b;
                gk[j * m + i] = b;
            }
        }
        // symmetric scaling, then eigen-decomposition of the Gram matrix to
        // discard directions that are (numerically) dependent
        let d: Vec<f64> = (0..m).map(|i| if gm[i * m + i] > 0.0 { 1.0 / gm[i * m + i].sqrt() } else { 0.0 }).collect();
        let mut gs = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                gs[i * m + j] = gm[i * m + j] * d[i] * d[j];
            }
        }
        let (w, q) = sym_eig(&gs, m)?;
        let keep: Vec<usize> = (0..m).filter(|i| w[*i] > 1e-10 * w[m - 1].max(1e-300)).collect();
        let r = keep.len();
        if r == 0 {
            bail!("lobpcg: the search space collapsed");
        }
        // T = D Q W^-1/2 (m x r): M-orthonormal combination
        let mut t = vec![0.0; m * r];
        for (c, &i) in keep.iter().enumerate() {
            let f = 1.0 / w[i].sqrt();
            for a in 0..m {
                t[a * r + c] = d[a] * q[a][i] * f;
            }
        }
        // A = T^T Gk T
        let mut gt = vec![0.0; m * r];
        for a in 0..m {
            for c in 0..r {
                gt[a * r + c] = (0..m).map(|b| gk[a * m + b] * t[b * r + c]).sum();
            }
        }
        let mut a = vec![0.0; r * r];
        for c in 0..r {
            for e in 0..r {
                a[c * r + e] = (0..m).map(|b| t[b * r + c] * gt[b * r + e]).sum();
            }
        }
        let (lam, y) = sym_eig(&a, r)?;
        let take = nb.min(r);
        let mut coef = vec![vec![0.0; m]; take];
        for (i, ci) in coef.iter_mut().enumerate() {
            for b in 0..m {
                ci[b] = (0..r).map(|c| t[b * r + c] * y[c][i]).sum();
            }
        }
        Ok((lam[..take].to_vec(), coef))
    }
    let combine = |basis: &[&Vec<f64>], c: &[f64]| -> Vec<f64> {
        let mut x = vec![0.0; n];
        for (b, cb) in basis.iter().zip(c) {
            if *cb != 0.0 {
                crate::sparse::axpy(*cb, b, &mut x);
            }
        }
        x
    };

    let mut x = guess;
    let mut kx: Vec<Vec<f64>> = x.iter().map(|v| kmul(v)).collect();
    let mut mx: Vec<Vec<f64>> = x.iter().map(|v| mmul(v)).collect();
    fn refs(v: &[Vec<f64>]) -> Vec<&Vec<f64>> {
        v.iter().collect()
    }
    let (mut lam, coef) = rr(&refs(&x), &refs(&kx), &refs(&mx), nb)?;
    let nx: Vec<Vec<f64>> = coef.iter().map(|c| combine(&refs(&x), c)).collect();
    let nkx: Vec<Vec<f64>> = coef.iter().map(|c| combine(&refs(&kx), c)).collect();
    let nmx: Vec<Vec<f64>> = coef.iter().map(|c| combine(&refs(&mx), c)).collect();
    (x, kx, mx) = (nx, nkx, nmx);
    let mut p: Vec<Vec<f64>> = vec![];
    let mut kp: Vec<Vec<f64>> = vec![];
    let mut mp: Vec<Vec<f64>> = vec![];
    let mut resid = f64::INFINITY;
    let mut it = 0;
    while it < maxit {
        // residuals and convergence of the wanted pairs
        let nbc = x.len();
        let mut w: Vec<Vec<f64>> = vec![];
        resid = 0.0;
        for i in 0..nbc {
            let r: Vec<f64> = (0..n).map(|q| kx[i][q] - lam[i] * mx[i][q]).collect();
            let rel = crate::sparse::norm(&r) / (lam[i].abs().max(1e-300) * crate::sparse::norm(&mx[i]).max(1e-300));
            if i < nev {
                resid = resid.max(rel);
            }
            if rel > tol {
                w.push(precond(&r));
            }
        }
        if resid <= tol {
            break;
        }
        it += 1;
        let kw: Vec<Vec<f64>> = w.iter().map(|v| kmul(v)).collect();
        let mw: Vec<Vec<f64>> = w.iter().map(|v| mmul(v)).collect();
        // basis [X, W, P]
        let mut s = refs(&x);
        s.extend(refs(&w));
        s.extend(refs(&p));
        let mut ks = refs(&kx);
        ks.extend(refs(&kw));
        ks.extend(refs(&kp));
        let mut ms = refs(&mx);
        ms.extend(refs(&mw));
        ms.extend(refs(&mp));
        let (l2, coef) = rr(&s, &ks, &ms, nbc)?;
        // new X, and P = the part of the update outside the old X
        let nxb = x.len();
        let mut nx = vec![];
        let mut nkx = vec![];
        let mut nmx = vec![];
        let mut np = vec![];
        let mut nkp = vec![];
        let mut nmp = vec![];
        for c in &coef {
            nx.push(combine(&s, c));
            nkx.push(combine(&ks, c));
            nmx.push(combine(&ms, c));
            let mut cp = c.clone();
            for v in cp.iter_mut().take(nxb) {
                *v = 0.0;
            }
            np.push(combine(&s, &cp));
            nkp.push(combine(&ks, &cp));
            nmp.push(combine(&ms, &cp));
        }
        (x, kx, mx, p, kp, mp, lam) = (nx, nkx, nmx, np, nkp, nmp, l2);
        // the products are carried by linear combination; recompute them now
        // and then so that rounding does not accumulate in them
        if it % 16 == 0 {
            kx = x.iter().map(|v| kmul(v)).collect();
            mx = x.iter().map(|v| mmul(v)).collect();
            kp = p.iter().map(|v| kmul(v)).collect();
            mp = p.iter().map(|v| mmul(v)).collect();
        }
    }
    // final Rayleigh quotients from fresh products
    kx = x.iter().map(|v| kmul(v)).collect();
    mx = x.iter().map(|v| mmul(v)).collect();
    for i in 0..x.len() {
        lam[i] = dotr(&x[i], &kx[i]) / dotr(&x[i], &mx[i]);
    }
    // unit modal mass
    let mut vectors = vec![];
    for i in 0..nev.min(x.len()) {
        let nrm = dotr(&x[i], &mx[i]).max(0.0).sqrt();
        vectors.push(x[i].iter().map(|v| v / nrm).collect());
    }
    Ok(LobpcgResult { values: lam[..nev.min(lam.len())].to_vec(), vectors, iterations: it, residual: resid, converged: resid <= tol })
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
    fn lobpcg_matches_lanczos() {
        let n = 200;
        let k = lap1d(n);
        let d = k.diagonal();
        let guess: Vec<Vec<f64>> = (0..6).map(|j| (0..n).map(|i| ((i * (j + 1)) as f64 * 0.37).sin() + 0.1 * j as f64).collect()).collect();
        let r = lobpcg(n, 3, &mut |x| k.matvec(x), &mut |x| x.to_vec(), &mut |r| r.iter().zip(&d).map(|(a, b)| a / b).collect(), guess, 1e-7, 2000).unwrap();
        assert!(r.converged, "residual {} after {}", r.residual, r.iterations);
        for i in 0..3 {
            assert!((r.values[i] - exact(n, i + 1)).abs() < 1e-8 * exact(n, i + 1), "mode {i}: {} vs {} (residual {} after {})", r.values[i], exact(n, i + 1), r.residual, r.iterations);
        }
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
