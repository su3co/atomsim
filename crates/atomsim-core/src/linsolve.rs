//! Linear solvers: sparse direct factorisations (faer's supernodal Cholesky
//! and LU, multithreaded) and conjugate gradients over an abstract operator.

use crate::scalar::Scalar;
use crate::sparse::{Csr, axpy, dot, norm};
use anyhow::{Result, anyhow};
use faer::linalg::solvers::Solve;
use faer::sparse::SparseColMat;

enum Fact<T: Scalar> {
    Lu(faer::sparse::linalg::solvers::Lu<usize, T>),
    Llt(faer::sparse::linalg::solvers::Llt<usize, T>),
}

/// A factorised sparse matrix.
pub struct Direct<T: Scalar> {
    fact: Fact<T>,
    n: usize,
    /// symmetric scaling applied before the factorisation (empty: none)
    scale: Vec<f64>,
}

/// Number of tasks faer splits its factorisations into: fixed, so that the
/// results have the same bits whatever the number of threads.
pub const FAER_TASKS: usize = 8;

pub(crate) fn fixed_parallelism() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| faer::set_global_parallelism(faer::Par::rayon(FAER_TASKS)));
}

fn to_faer<T: Scalar>(a: &Csr<T>) -> Result<SparseColMat<usize, T>> {
    fixed_parallelism();
    SparseColMat::try_new_from_triplets(a.nrows, a.ncols, &a.faer_triplets()).map_err(|e| anyhow!("sparse matrix: {e:?}"))
}

impl<T: Scalar> Direct<T> {
    /// LU with partial pivoting (any square non-singular matrix).
    pub fn lu(a: &Csr<T>) -> Result<Self> {
        let m = to_faer(a)?;
        let lu = m.sp_lu().map_err(|e| anyhow!("sparse LU failed (singular matrix: is the model fully constrained?): {e:?}"))?;
        Ok(Direct { fact: Fact::Lu(lu), n: a.nrows, scale: vec![] })
    }

    /// LU of the symmetrically equilibrated matrix `D a D`, `D = 1 / sqrt|a_ii|`:
    /// for coupled systems whose blocks differ by many orders of magnitude
    /// (displacements and electric potentials).
    pub fn lu_scaled(a: &Csr<T>) -> Result<Self> {
        let d: Vec<f64> = a
            .diagonal()
            .iter()
            .map(|v| {
                let m = v.nrm2().sqrt();
                if m > 0.0 { 1.0 / m.sqrt() } else { 1.0 }
            })
            .collect();
        let mut s = a.clone();
        s.scale_rows_cols(&d, &d);
        let mut f = Direct::lu(&s)?;
        f.scale = d;
        Ok(f)
    }

    /// Cholesky (Hermitian positive definite).
    pub fn cholesky(a: &Csr<T>) -> Result<Self> {
        let m = to_faer(a)?;
        let l = m.sp_cholesky(faer::Side::Lower).map_err(|e| anyhow!("sparse Cholesky failed (matrix not positive definite: is the model constrained against rigid motion?): {e:?}"))?;
        Ok(Direct { fact: Fact::Llt(l), n: a.nrows, scale: vec![] })
    }

    /// Cholesky when it succeeds, else LU.
    pub fn spd_or_lu(a: &Csr<T>) -> Result<Self> {
        Direct::cholesky(a).or_else(|_| Direct::lu(a))
    }

    pub fn solve_in_place(&self, b: &mut [T]) {
        assert_eq!(b.len(), self.n);
        if !self.scale.is_empty() {
            for (v, s) in b.iter_mut().zip(&self.scale) {
                *v = v.scale(*s);
            }
        }
        let v = faer::MatMut::from_column_major_slice_mut(b, self.n, 1);
        match &self.fact {
            Fact::Lu(f) => f.solve_in_place(v),
            Fact::Llt(f) => f.solve_in_place(v),
        }
        if !self.scale.is_empty() {
            for (v, s) in b.iter_mut().zip(&self.scale) {
                *v = v.scale(*s);
            }
        }
    }

    pub fn solve(&self, b: &[T]) -> Vec<T> {
        let mut x = b.to_vec();
        self.solve_in_place(&mut x);
        x
    }

    pub fn n(&self) -> usize {
        self.n
    }
}

/// Outcome of an iterative solve.
#[derive(Clone, Debug)]
pub struct IterInfo {
    pub iterations: usize,
    pub residual: f64,
    pub converged: bool,
}

/// Preconditioned conjugate gradients for a Hermitian positive definite
/// operator given by `apply` (`y = A x`) and the preconditioner `precond`
/// (`z = M^-1 r`). `x` holds the initial guess and receives the solution;
/// stops at `||r|| <= rtol ||b||`.
pub fn pcg<T: Scalar>(apply: &mut dyn FnMut(&[T], &mut [T]), precond: &mut dyn FnMut(&[T], &mut [T]), b: &[T], x: &mut [T], rtol: f64, maxit: usize) -> IterInfo {
    let n = b.len();
    let bn = norm(b).max(1e-300);
    let mut r = vec![T::zero(); n];
    apply(x, &mut r);
    for i in 0..n {
        r[i] = b[i] - r[i];
    }
    let mut z = vec![T::zero(); n];
    precond(&r, &mut z);
    let mut p = z.clone();
    let mut ap = vec![T::zero(); n];
    let mut rz = dot(&r, &z);
    for it in 0..maxit {
        let res = norm(&r) / bn;
        if res <= rtol {
            return IterInfo { iterations: it, residual: res, converged: true };
        }
        apply(&p, &mut ap);
        let alpha = rz / dot(&p, &ap);
        axpy(alpha, &p, x);
        axpy(-alpha, &ap, &mut r);
        precond(&r, &mut z);
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    let res = norm(&r) / bn;
    IterInfo { iterations: maxit, residual: res, converged: res <= rtol }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;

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

    #[test]
    fn direct_and_iterative_agree() {
        let n = 300;
        let a = lap1d(n);
        let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
        let x_lu = Direct::lu(&a).unwrap().solve(&b);
        let x_ch = Direct::cholesky(&a).unwrap().solve(&b);
        let x_sc = Direct::lu_scaled(&a).unwrap().solve(&b);
        let d = a.diagonal();
        let mut x = vec![0.0; n];
        let info = pcg(&mut |v, y| a.matvec_into(v, y), &mut |r, z| (0..n).for_each(|i| z[i] = r[i] / d[i]), &b, &mut x, 1e-12, 5000);
        assert!(info.converged, "{info:?}");
        for i in 0..n {
            assert!((x_ch[i] - x_lu[i]).abs() < 1e-8 * x_lu[i].abs().max(1.0));
            assert!((x_sc[i] - x_lu[i]).abs() < 1e-8 * x_lu[i].abs().max(1.0));
            assert!((x[i] - x_lu[i]).abs() < 1e-6 * x_lu[i].abs().max(1.0));
        }
    }

    #[test]
    fn complex_lu() {
        let n = 60;
        let a = lap1d(n).to_complex();
        let shift = Csr::<Complex64>::identity(n).scaled(Complex64::new(-0.3, 0.2));
        let ac = a.add_scaled(Complex64::new(1.0, 0.0), &shift, Complex64::new(1.0, 0.0));
        let b: Vec<Complex64> = (0..n).map(|k| Complex64::new(1.0, k as f64)).collect();
        let x = Direct::lu(&ac).unwrap().solve(&b);
        let r = ac.matvec(&x);
        for k in 0..n {
            assert!((r[k] - b[k]).norm() < 1e-9);
        }
    }
}
