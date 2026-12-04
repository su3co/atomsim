//! Linear solvers, all faer's: sparse direct factorisations (supernodal
//! Cholesky and LU) and preconditioned conjugate gradients over an operator
//! given as a function ([`FnOp`]).

use crate::scalar::Scalar;
use crate::sparse::Csr;
use anyhow::{Result, anyhow};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::SparseColMat;
use faer::sparse::linalg::{cholesky as faer_cholesky, lu as faer_lu};
use faer::{Conj, MatMut, Par, Side};

enum Fact<T: Scalar> {
    Lu { symbolic: faer_lu::SymbolicLu<usize>, numeric: faer_lu::NumericLu<usize, T> },
    Llt { symbolic: faer_cholesky::SymbolicCholesky<usize>, values: Vec<T> },
}

/// A factorised sparse matrix.
pub struct Direct<T: Scalar> {
    fact: Fact<T>,
    n: usize,
    /// symmetric scaling applied before the factorisation (empty: none)
    scale: Vec<f64>,
    work: Work,
}

/// What a factorisation costs, from the structure of the matrix alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Work {
    /// Multiplications of the factorisation.
    pub flops: f64,
    /// Size of the largest dense block (front) of the elimination.
    pub front: usize,
    /// Tasks the factorisation and the solves are split into.
    pub tasks: usize,
    /// Entries of the factor (what one solve reads twice).
    pub entries: usize,
}

/// Tasks of a factorisation with large dense blocks: fixed, so that the
/// results have the same bits whatever the number of threads.
pub const TASKS: usize = 8;
/// Size of the largest dense block from which a factorisation is split into
/// [`TASKS`]: below it the blocks are too small to share out and one thread
/// is faster. Measured with `examples/direct_bench.rs` (Cholesky, one thread
/// against eight tasks): a plate of 120 x 120 x 2 elements (largest block
/// 1899) in 1.0 s against 2.9 s, a block of 16^3 (2184) in 0.22 s against
/// 0.33 s, a block of 28^3 (6504) in 4.4 s against 2.9 s, a block of 36^3
/// (11 553) in 19.8 s against 8.5 s.
pub const SPLIT_FRONT: usize = 5000;

/// faer's own parallelism (the dense eigen-solver of a projected problem):
/// one thread, set once.
pub(crate) fn fixed_parallelism() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| faer::set_global_parallelism(Par::Seq));
}

fn to_faer<T: Scalar>(a: &Csr<T>) -> Result<SparseColMat<usize, T>> {
    fixed_parallelism();
    SparseColMat::try_new_from_triplets(a.nrows, a.ncols, &a.faer_triplets()).map_err(|e| anyhow!("sparse matrix: {e:?}"))
}

/// The cost of eliminating a matrix with the pattern of a symbolic Cholesky
/// factorisation: per supernode of `w` columns with `r` rows below them,
/// `w^3 / 3 + w^2 r + w r^2` multiplications in a block of size `w + r`.
fn work_of(symbolic: &faer_cholesky::SymbolicCholesky<usize>) -> (f64, usize) {
    match symbolic.raw() {
        faer_cholesky::SymbolicCholeskyRaw::Supernodal(s) => {
            let (begin, end, rows) = (s.supernode_begin(), s.supernode_end(), s.col_ptr_for_row_idx());
            let (mut flops, mut front) = (0.0f64, 0usize);
            for k in 0..s.n_supernodes() {
                let (w, r) = (end[k] - begin[k], rows[k + 1] - rows[k]);
                let (wf, rf) = (w as f64, r as f64);
                flops += wf * wf * wf / 3.0 + wf * wf * rf + wf * rf * rf;
                front = front.max(w + r);
            }
            (flops, front)
        }
        // column by column: faer found no dense blocks worth forming
        faer_cholesky::SymbolicCholeskyRaw::Simplicial(_) => (symbolic.len_val() as f64, 1),
    }
}

fn par_of(tasks: usize) -> Par {
    if tasks <= 1 { Par::Seq } else { Par::rayon(tasks) }
}

impl<T: Scalar> Direct<T> {
    /// LU with partial pivoting (any square non-singular matrix).
    pub fn lu(a: &Csr<T>) -> Result<Self> {
        Direct::lu_with(a, None)
    }

    /// [`Direct::lu`] split into `tasks` (none: by the size of the dense
    /// blocks, see [`SPLIT_FRONT`]).
    pub fn lu_with(a: &Csr<T>, tasks: Option<usize>) -> Result<Self> {
        let m = to_faer(a)?;
        let n = a.nrows;
        let fail = |e: &dyn std::fmt::Debug| anyhow!("sparse LU failed (singular matrix: is the model fully constrained?): {e:?}");
        // the dense blocks of the elimination, from the Cholesky analysis of the same pattern
        let (flops, front) = match tasks {
            Some(_) => (0.0, 0),
            None => work_of(&faer_cholesky::factorize_symbolic_cholesky(m.symbolic(), Side::Lower, Default::default(), Default::default()).map_err(|e| fail(&e))?),
        };
        let tasks = tasks.unwrap_or(if front >= SPLIT_FRONT { TASKS } else { 1 });
        let par = par_of(tasks);
        let symbolic = faer_lu::factorize_symbolic_lu(m.symbolic(), Default::default()).map_err(|e| fail(&e))?;
        let mut numeric = faer_lu::NumericLu::new();
        let mut mem = MemBuffer::try_new(symbolic.factorize_numeric_lu_scratch::<T>(par, Default::default())).map_err(|e| fail(&e))?;
        symbolic.factorize_numeric_lu(&mut numeric, m.as_ref(), par, MemStack::new(&mut mem), Default::default()).map_err(|e| fail(&e))?;
        Ok(Direct { fact: Fact::Lu { symbolic, numeric }, n, scale: vec![], work: Work { flops: 2.0 * flops, front, tasks, entries: 0 } })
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
        Direct::cholesky_with(a, None)
    }

    /// [`Direct::cholesky`] split into `tasks` (none: by the size of the
    /// dense blocks, see [`SPLIT_FRONT`]).
    pub fn cholesky_with(a: &Csr<T>, tasks: Option<usize>) -> Result<Self> {
        let m = to_faer(a)?;
        let n = a.nrows;
        let fail = |e: &dyn std::fmt::Debug| anyhow!("sparse Cholesky failed (matrix not positive definite: is the model constrained against rigid motion?): {e:?}");
        let symbolic = faer_cholesky::factorize_symbolic_cholesky(m.symbolic(), Side::Lower, Default::default(), Default::default()).map_err(|e| fail(&e))?;
        let (flops, front) = work_of(&symbolic);
        let tasks = tasks.unwrap_or(if front >= SPLIT_FRONT { TASKS } else { 1 });
        let par = par_of(tasks);
        let mut values = vec![T::default(); symbolic.len_val()];
        let mut mem = MemBuffer::try_new(symbolic.factorize_numeric_llt_scratch::<T>(par, Default::default())).map_err(|e| fail(&e))?;
        symbolic.factorize_numeric_llt::<T>(&mut values, m.as_ref(), Side::Lower, Default::default(), par, MemStack::new(&mut mem), Default::default()).map_err(|e| fail(&e))?;
        let entries = symbolic.len_val();
        Ok(Direct { fact: Fact::Llt { symbolic, values }, n, scale: vec![], work: Work { flops, front, tasks, entries } })
    }

    /// Cholesky when it succeeds, else LU.
    pub fn spd_or_lu(a: &Csr<T>) -> Result<Self> {
        Direct::cholesky(a).or_else(|_| Direct::lu(a))
    }

    /// What this factorisation cost (an LU reports twice the multiplications
    /// of the Cholesky factorisation of its pattern).
    pub fn work(&self) -> Work {
        self.work
    }

    pub fn solve_in_place(&self, b: &mut [T]) {
        assert_eq!(b.len(), self.n);
        if !self.scale.is_empty() {
            for (v, s) in b.iter_mut().zip(&self.scale) {
                *v = v.scale(*s);
            }
        }
        let par = par_of(self.work.tasks);
        let v = MatMut::from_column_major_slice_mut(b, self.n, 1);
        match &self.fact {
            Fact::Lu { symbolic, numeric } => {
                let mut mem = MemBuffer::new(symbolic.solve_in_place_scratch::<T>(1, par));
                faer_lu::LuRef::<'_, usize, T>::new_unchecked(symbolic, numeric).solve_in_place_with_conj(Conj::No, v, par, MemStack::new(&mut mem));
            }
            Fact::Llt { symbolic, values } => {
                let mut mem = MemBuffer::new(symbolic.solve_in_place_scratch::<T>(1, par));
                faer_cholesky::LltRef::<'_, usize, T>::new(symbolic, values).solve_in_place_with_conj(Conj::No, v, par, MemStack::new(&mut mem));
            }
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

/// A linear operator given by a function `y = A x`, as faer's matrix-free
/// solvers take one. The function is called for one vector at a time.
pub struct FnOp<'a, T: Scalar> {
    n: usize,
    f: std::sync::Mutex<&'a mut (dyn FnMut(&[T], &mut [T]) + Send)>,
}

impl<'a, T: Scalar> FnOp<'a, T> {
    pub fn new(n: usize, f: &'a mut (dyn FnMut(&[T], &mut [T]) + Send)) -> Self {
        FnOp { n, f: std::sync::Mutex::new(f) }
    }
    fn call(&self, mut out: faer::MatMut<'_, T>, rhs: faer::MatRef<'_, T>, conj: bool) {
        let mut f = self.f.lock().unwrap();
        let (mut x, mut y) = (vec![T::zero(); self.n], vec![T::zero(); self.n]);
        for j in 0..rhs.ncols() {
            for i in 0..self.n {
                x[i] = if conj { rhs[(i, j)].cj() } else { rhs[(i, j)] };
            }
            (*f)(&x, &mut y);
            for i in 0..self.n {
                out[(i, j)] = if conj { y[i].cj() } else { y[i] };
            }
        }
    }
}

impl<T: Scalar> std::fmt::Debug for FnOp<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FnOp({})", self.n)
    }
}

impl<T: Scalar> faer::matrix_free::LinOp<T> for FnOp<'_, T> {
    fn apply_scratch(&self, _rhs_ncols: usize, _par: faer::Par) -> faer::dyn_stack::StackReq {
        faer::dyn_stack::StackReq::EMPTY
    }
    fn nrows(&self) -> usize {
        self.n
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn apply(&self, out: faer::MatMut<'_, T>, rhs: faer::MatRef<'_, T>, _par: faer::Par, _stack: &mut faer::dyn_stack::MemStack) {
        self.call(out, rhs, false)
    }
    /// The conjugate operator: `conj(A) x = conj(A conj(x))`.
    fn conj_apply(&self, out: faer::MatMut<'_, T>, rhs: faer::MatRef<'_, T>, _par: faer::Par, _stack: &mut faer::dyn_stack::MemStack) {
        self.call(out, rhs, true)
    }
}

impl<T: Scalar> faer::matrix_free::Precond<T> for FnOp<'_, T> {}

/// Preconditioned conjugate gradients (faer's) for a Hermitian positive
/// definite operator given by `apply` (`y = A x`) and the preconditioner
/// `precond` (`z = M^-1 r`). `x` holds the initial guess and receives the
/// solution; stops at `||r|| <= rtol ||b||`.
pub fn pcg<T: Scalar>(apply: &mut (dyn FnMut(&[T], &mut [T]) + Send), precond: &mut (dyn FnMut(&[T], &mut [T]) + Send), b: &[T], x: &mut [T], rtol: f64, maxit: usize) -> IterInfo {
    use faer::matrix_free::conjugate_gradient::{CgError, CgParams, conjugate_gradient, conjugate_gradient_scratch};
    fixed_parallelism();
    let n = b.len();
    let (a, m) = (FnOp::new(n, apply), FnOp::new(n, precond));
    let par = faer::Par::Seq;
    let params = CgParams { rel_tolerance: rtol, abs_tolerance: 0.0, max_iters: maxit, ..Default::default() };
    let mut mem = faer::dyn_stack::MemBuffer::new(conjugate_gradient_scratch(&m, &a, 1, par));
    let rhs = faer::MatRef::from_column_major_slice(b, n, 1);
    let out = faer::MatMut::from_column_major_slice_mut(x, n, 1);
    let mut iterations = 0;
    let r = conjugate_gradient(out, &m, &a, rhs, params, |_| iterations += 1, par, faer::dyn_stack::MemStack::new(&mut mem));
    match r {
        Ok(info) => IterInfo { iterations: info.iter_count, residual: info.rel_residual, converged: true },
        Err(CgError::NoConvergence { rel_residual, .. }) => IterInfo { iterations: maxit, residual: rel_residual, converged: false },
        // an operator that is not positive definite: the iteration cannot go on
        Err(_) => IterInfo { iterations, residual: f64::INFINITY, converged: false },
    }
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
