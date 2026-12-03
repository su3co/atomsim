//! The entry type of element matrices, sparse matrices and solvers: `f64`,
//! or `Complex64` for damped, frequency-domain and perfectly-matched-layer
//! problems (a PML brick is a brick with complex edge lengths, so the element
//! routines are written once over this trait).

use num_complex::Complex64;
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

pub trait Scalar:
    Copy
    + Send
    + Sync
    + 'static
    + Debug
    + Default
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + faer::traits::ComplexField<Real = f64>
{
    const IS_COMPLEX: bool;
    fn fr(x: f64) -> Self;
    fn fc(z: Complex64) -> Self;
    fn rl(self) -> f64;
    fn ig(self) -> f64;
    fn cj(self) -> Self;
    /// |x|^2
    fn nrm2(self) -> f64;
    fn scale(self, a: f64) -> Self;
    fn to_c(self) -> Complex64 {
        Complex64::new(self.rl(), self.ig())
    }
    fn zero() -> Self {
        Self::fr(0.0)
    }
    fn one() -> Self {
        Self::fr(1.0)
    }
}

impl Scalar for f64 {
    const IS_COMPLEX: bool = false;
    #[inline]
    fn fr(x: f64) -> f64 {
        x
    }
    #[inline]
    fn fc(z: Complex64) -> f64 {
        z.re
    }
    #[inline]
    fn rl(self) -> f64 {
        self
    }
    #[inline]
    fn ig(self) -> f64 {
        0.0
    }
    #[inline]
    fn cj(self) -> f64 {
        self
    }
    #[inline]
    fn nrm2(self) -> f64 {
        self * self
    }
    #[inline]
    fn scale(self, a: f64) -> f64 {
        self * a
    }
}

impl Scalar for Complex64 {
    const IS_COMPLEX: bool = true;
    #[inline]
    fn fr(x: f64) -> Complex64 {
        Complex64::new(x, 0.0)
    }
    #[inline]
    fn fc(z: Complex64) -> Complex64 {
        z
    }
    #[inline]
    fn rl(self) -> f64 {
        self.re
    }
    #[inline]
    fn ig(self) -> f64 {
        self.im
    }
    #[inline]
    fn cj(self) -> Complex64 {
        self.conj()
    }
    #[inline]
    fn nrm2(self) -> f64 {
        self.norm_sqr()
    }
    #[inline]
    fn scale(self, a: f64) -> Complex64 {
        Complex64::new(self.re * a, self.im * a)
    }
}

/// Solve the dense system `a x = b` (n x n, row-major, several right-hand
/// sides as the columns of `b`, n x m row-major) by Gaussian elimination with
/// partial pivoting; `b` receives the solution. Used for the small element
/// condensations (9 x 9).
pub fn dense_solve<T: Scalar>(a: &mut [T], n: usize, b: &mut [T], m: usize) -> bool {
    for c in 0..n {
        let mut p = c;
        let mut best = a[c * n + c].nrm2();
        for r in c + 1..n {
            let v = a[r * n + c].nrm2();
            if v > best {
                best = v;
                p = r;
            }
        }
        if best == 0.0 {
            return false;
        }
        if p != c {
            for k in 0..n {
                a.swap(c * n + k, p * n + k);
            }
            for k in 0..m {
                b.swap(c * m + k, p * m + k);
            }
        }
        let inv = T::one() / a[c * n + c];
        for r in c + 1..n {
            let f = a[r * n + c] * inv;
            if f == T::zero() {
                continue;
            }
            for k in c..n {
                let v = a[c * n + k];
                a[r * n + k] -= f * v;
            }
            for k in 0..m {
                let v = b[c * m + k];
                b[r * m + k] -= f * v;
            }
        }
    }
    for c in (0..n).rev() {
        let inv = T::one() / a[c * n + c];
        for k in 0..m {
            let mut s = b[c * m + k];
            for j in c + 1..n {
                s -= a[c * n + j] * b[j * m + k];
            }
            b[c * m + k] = s * inv;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_solve_matches() {
        let a0 = [4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0];
        let x = [1.0, -2.0, 0.5];
        let mut b: Vec<f64> = (0..3).map(|i| (0..3).map(|j| a0[i * 3 + j] * x[j]).sum()).collect();
        let mut a = a0.to_vec();
        assert!(dense_solve(&mut a, 3, &mut b, 1));
        for i in 0..3 {
            assert!((b[i] - x[i]).abs() < 1e-12);
        }
    }
}
