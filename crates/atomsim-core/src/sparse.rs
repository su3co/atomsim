//! Compressed sparse row matrices and the vector helpers of the solvers.

use crate::scalar::Scalar;
use num_complex::Complex64;
use rayon::prelude::*;

/// Rows above which the matrix-vector product runs in parallel.
const PAR_ROWS: usize = 4096;

#[derive(Clone, Debug)]
pub struct Csr<T> {
    pub nrows: usize,
    pub ncols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<u32>,
    pub values: Vec<T>,
}

impl<T: Scalar> Csr<T> {
    pub fn zeros(nrows: usize, ncols: usize) -> Csr<T> {
        Csr { nrows, ncols, indptr: vec![0; nrows + 1], indices: vec![], values: vec![] }
    }

    pub fn identity(n: usize) -> Csr<T> {
        Csr { nrows: n, ncols: n, indptr: (0..=n).collect(), indices: (0..n as u32).collect(), values: vec![T::one(); n] }
    }

    /// Build from triplets; duplicates are summed.
    pub fn from_triplets(nrows: usize, ncols: usize, rows: &[usize], cols: &[usize], vals: &[T]) -> Csr<T> {
        let mut count = vec![0usize; nrows + 1];
        for &r in rows {
            count[r + 1] += 1;
        }
        for i in 0..nrows {
            count[i + 1] += count[i];
        }
        let mut next = count.clone();
        let mut idx = vec![0u32; rows.len()];
        let mut val = vec![T::zero(); rows.len()];
        for k in 0..rows.len() {
            let p = next[rows[k]];
            idx[p] = cols[k] as u32;
            val[p] = vals[k];
            next[rows[k]] += 1;
        }
        let mut indptr = vec![0usize; nrows + 1];
        let mut indices = Vec::with_capacity(rows.len());
        let mut values = Vec::with_capacity(rows.len());
        for r in 0..nrows {
            let mut row: Vec<(u32, T)> = (count[r]..count[r + 1]).map(|p| (idx[p], val[p])).collect();
            row.sort_by_key(|e| e.0);
            let mut last = u32::MAX;
            for (c, v) in row {
                if c == last {
                    let n = values.len();
                    values[n - 1] += v;
                } else {
                    indices.push(c);
                    values.push(v);
                    last = c;
                }
            }
            indptr[r + 1] = indices.len();
        }
        Csr { nrows, ncols, indptr, indices, values }
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn matvec(&self, x: &[T]) -> Vec<T> {
        let mut y = vec![T::zero(); self.nrows];
        self.matvec_into(x, &mut y);
        y
    }

    pub fn matvec_into(&self, x: &[T], y: &mut [T]) {
        assert_eq!(x.len(), self.ncols);
        assert_eq!(y.len(), self.nrows);
        let row = |r: usize| -> T {
            let mut s = T::zero();
            for p in self.indptr[r]..self.indptr[r + 1] {
                s += self.values[p] * x[self.indices[p] as usize];
            }
            s
        };
        if self.nrows < PAR_ROWS {
            for (r, yr) in y.iter_mut().enumerate() {
                *yr = row(r);
            }
        } else {
            y.par_iter_mut().enumerate().for_each(|(r, yr)| *yr = row(r));
        }
    }

    /// `alpha self + beta other` (patterns merged).
    pub fn add_scaled(&self, alpha: T, other: &Csr<T>, beta: T) -> Csr<T> {
        assert_eq!((self.nrows, self.ncols), (other.nrows, other.ncols));
        let rows: Vec<(Vec<u32>, Vec<T>)> = (0..self.nrows)
            .into_par_iter()
            .map(|r| {
                let (mut p, pe) = (self.indptr[r], self.indptr[r + 1]);
                let (mut q, qe) = (other.indptr[r], other.indptr[r + 1]);
                let mut idx = Vec::with_capacity(pe - p + qe - q);
                let mut val = Vec::with_capacity(pe - p + qe - q);
                while p < pe || q < qe {
                    let cp = if p < pe { self.indices[p] } else { u32::MAX };
                    let cq = if q < qe { other.indices[q] } else { u32::MAX };
                    if cp == cq {
                        idx.push(cp);
                        val.push(alpha * self.values[p] + beta * other.values[q]);
                        p += 1;
                        q += 1;
                    } else if cp < cq {
                        idx.push(cp);
                        val.push(alpha * self.values[p]);
                        p += 1;
                    } else {
                        idx.push(cq);
                        val.push(beta * other.values[q]);
                        q += 1;
                    }
                }
                (idx, val)
            })
            .collect();
        Csr::from_rows(self.nrows, self.ncols, rows)
    }

    /// Assemble from per-row (sorted column, value) lists.
    pub fn from_rows(nrows: usize, ncols: usize, rows: Vec<(Vec<u32>, Vec<T>)>) -> Csr<T> {
        let nnz: usize = rows.iter().map(|r| r.0.len()).sum();
        let mut indptr = Vec::with_capacity(nrows + 1);
        let mut indices = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        indptr.push(0);
        for (i, v) in rows {
            indices.extend_from_slice(&i);
            values.extend_from_slice(&v);
            indptr.push(indices.len());
        }
        Csr { nrows, ncols, indptr, indices, values }
    }

    pub fn scaled(&self, alpha: T) -> Csr<T> {
        Csr { nrows: self.nrows, ncols: self.ncols, indptr: self.indptr.clone(), indices: self.indices.clone(), values: self.values.iter().map(|v| *v * alpha).collect() }
    }

    pub fn transpose(&self) -> Csr<T> {
        let mut count = vec![0usize; self.ncols + 1];
        for &c in &self.indices {
            count[c as usize + 1] += 1;
        }
        for i in 0..self.ncols {
            count[i + 1] += count[i];
        }
        let indptr = count.clone();
        let mut next = count;
        let mut indices = vec![0u32; self.nnz()];
        let mut values = vec![T::zero(); self.nnz()];
        for r in 0..self.nrows {
            for p in self.indptr[r]..self.indptr[r + 1] {
                let c = self.indices[p] as usize;
                indices[next[c]] = r as u32;
                values[next[c]] = self.values[p];
                next[c] += 1;
            }
        }
        Csr { nrows: self.ncols, ncols: self.nrows, indptr, indices, values }
    }

    pub fn diagonal(&self) -> Vec<T> {
        let mut d = vec![T::zero(); self.nrows.min(self.ncols)];
        for (r, dr) in d.iter_mut().enumerate() {
            for p in self.indptr[r]..self.indptr[r + 1] {
                if self.indices[p] as usize == r {
                    *dr = self.values[p];
                }
            }
        }
        d
    }

    /// `D_r self D_c` with diagonal scalings.
    pub fn scale_rows_cols(&mut self, dr: &[f64], dc: &[f64]) {
        for r in 0..self.nrows {
            for p in self.indptr[r]..self.indptr[r + 1] {
                self.values[p] = self.values[p].scale(dr[r] * dc[self.indices[p] as usize]);
            }
        }
    }

    /// Merge rows and columns: entry `(i, j)` moves to `(map[i], map[j])`
    /// and entries that land together are summed (several nodes tied to one
    /// unknown, as on a floating electrode).
    pub fn merged(&self, map: &[usize], n: usize) -> Csr<T> {
        assert_eq!(self.nrows, self.ncols);
        let (mut r, mut c) = (Vec::with_capacity(self.nnz()), Vec::with_capacity(self.nnz()));
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                r.push(map[i]);
                c.push(map[self.indices[p] as usize]);
            }
        }
        Csr::from_triplets(n, n, &r, &c, &self.values)
    }

    /// Add `d` to the diagonal (every diagonal entry must be stored).
    pub fn add_diagonal(&mut self, d: &[T]) {
        for r in 0..self.nrows {
            if d[r] == T::zero() {
                continue;
            }
            let p = (self.indptr[r]..self.indptr[r + 1]).find(|p| self.indices[*p] as usize == r).expect("diagonal entry missing");
            self.values[p] += d[r];
        }
    }

    pub fn to_complex(&self) -> Csr<Complex64> {
        Csr { nrows: self.nrows, ncols: self.ncols, indptr: self.indptr.clone(), indices: self.indices.clone(), values: self.values.iter().map(|v| v.to_c()).collect() }
    }

    /// Triplets in faer's format.
    pub(crate) fn faer_triplets(&self) -> Vec<faer::sparse::Triplet<usize, usize, T>> {
        let mut t = Vec::with_capacity(self.nnz());
        for r in 0..self.nrows {
            for p in self.indptr[r]..self.indptr[r + 1] {
                t.push(faer::sparse::Triplet::new(r, self.indices[p] as usize, self.values[p]));
            }
        }
        t
    }
}

/// Stack blocks into one matrix: `blocks[i][j]` occupies block row `i` and
/// block column `j` (absent blocks are zero). `rows[i]` and `cols[j]` give the
/// block sizes.
pub fn bmat<T: Scalar>(blocks: &[Vec<Option<&Csr<T>>>], rows: &[usize], cols: &[usize]) -> Csr<T> {
    let col_off: Vec<usize> = cols.iter().scan(0, |s, c| {
        let o = *s;
        *s += c;
        Some(o)
    }).collect();
    let ncols: usize = cols.iter().sum();
    let nrows: usize = rows.iter().sum();
    let mut out: Vec<(Vec<u32>, Vec<T>)> = Vec::with_capacity(nrows);
    for (bi, brow) in blocks.iter().enumerate() {
        for r in 0..rows[bi] {
            let mut idx = vec![];
            let mut val = vec![];
            for (bj, b) in brow.iter().enumerate() {
                if let Some(m) = b {
                    debug_assert_eq!((m.nrows, m.ncols), (rows[bi], cols[bj]));
                    for p in m.indptr[r]..m.indptr[r + 1] {
                        idx.push(m.indices[p] + col_off[bj] as u32);
                        val.push(m.values[p]);
                    }
                }
            }
            out.push((idx, val));
        }
    }
    Csr::from_rows(nrows, ncols, out)
}

/// The entries [`dot`] and [`dots`] sum in one piece; the pieces are added in their order.
const CHUNK: usize = 8192;

/// `sum conj(a_i) b_i`
pub fn dot<T: Scalar>(a: &[T], b: &[T]) -> T {
    if a.len() < 4 * CHUNK {
        let mut s = T::zero();
        for i in 0..a.len() {
            s += a[i].cj() * b[i];
        }
        return s;
    }
    // fixed chunks added in order: the same bits for any thread count
    let parts: Vec<T> = a
        .par_chunks(CHUNK)
        .zip(b.par_chunks(CHUNK))
        .map(|(x, y)| {
            let mut s = T::zero();
            for i in 0..x.len() {
                s += x[i].cj() * y[i];
            }
            s
        })
        .collect();
    let mut s = T::zero();
    for p in parts {
        s += p;
    }
    s
}

/// Several dot products of real vectors of one length, `pairs[i].0 .
/// pairs[i].1`, each with the bits [`dot`] gives it. The vectors are read
/// once, in blocks that stay in the cache while every pair reads them: the
/// Gram matrix of a few dozen vectors costs one pass over them, not one per
/// entry.
pub fn dots(pairs: &[(&[f64], &[f64])]) -> Vec<f64> {
    const BLOCK: usize = 512;
    let np = pairs.len();
    let Some(n) = pairs.first().map(|p| p.0.len()) else { return vec![] };
    assert!(pairs.iter().all(|(a, b)| a.len() == n && b.len() == n), "dot products of vectors of different lengths");
    // the sums over the entries `from..to`, every pair in the order of its entries
    let run = |from: usize, to: usize, acc: &mut [f64]| {
        let mut at = from;
        while at < to {
            let end = (at + BLOCK).min(to);
            for ((a, b), s) in pairs.iter().zip(acc.iter_mut()) {
                let mut t = *s;
                for (x, y) in a[at..end].iter().zip(&b[at..end]) {
                    t += x * y;
                }
                *s = t;
            }
            at = end;
        }
    };
    if n < 4 * CHUNK {
        let mut acc = vec![0.0; np];
        run(0, n, &mut acc);
        return acc;
    }
    let mut parts = vec![0.0; n.div_ceil(CHUNK) * np];
    parts.par_chunks_mut(np).enumerate().for_each(|(c, acc)| run(c * CHUNK, ((c + 1) * CHUNK).min(n), acc));
    let mut total = vec![0.0; np];
    for row in parts.chunks(np) {
        for (t, v) in total.iter_mut().zip(row) {
            *t += v;
        }
    }
    total
}

pub fn norm<T: Scalar>(a: &[T]) -> f64 {
    dot(a, a).rl().max(0.0).sqrt()
}

/// y += alpha x
pub fn axpy<T: Scalar>(alpha: T, x: &[T], y: &mut [T]) {
    if x.len() < 32768 {
        for i in 0..x.len() {
            y[i] += alpha * x[i];
        }
    } else {
        y.par_iter_mut().zip(x.par_iter()).for_each(|(yi, xi)| *yi += alpha * *xi);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn several_dot_products_have_the_bits_of_each() {
        // shorter than one piece of the sum, one entry short of the pieces, and many pieces
        for n in [0usize, 7, 1000, 4 * CHUNK - 1, 100_003] {
            let v: Vec<Vec<f64>> = (0..5).map(|j| (0..n).map(|i| ((i * (j + 3) * 2654435761) % 1009) as f64 / 1009.0 - 0.5).collect()).collect();
            let pairs: Vec<(&[f64], &[f64])> = (0..5).flat_map(|i| (i..5).map(move |j| (i, j))).map(|(i, j)| (v[i].as_slice(), v[j].as_slice())).collect();
            let got = dots(&pairs);
            assert_eq!(got.len(), 15);
            for ((a, b), g) in pairs.iter().zip(&got) {
                assert_eq!(g.to_bits(), dot(a, b).to_bits(), "{n} entries");
            }
        }
        assert!(dots(&[]).is_empty());
    }

    #[test]
    fn triplets_add_transpose() {
        let a = Csr::from_triplets(3, 3, &[0, 0, 1, 2, 2, 0], &[0, 2, 1, 0, 2, 0], &[1.0, 2.0, 3.0, 4.0, 5.0, 1.0]);
        assert_eq!(a.nnz(), 5);
        assert_eq!(a.matvec(&[1.0, 1.0, 1.0]), vec![4.0, 3.0, 9.0]);
        let t = a.transpose();
        assert_eq!(t.matvec(&[1.0, 1.0, 1.0]), vec![6.0, 3.0, 7.0]);
        let s = a.add_scaled(1.0, &t, -1.0);
        assert_eq!(s.matvec(&[1.0, 2.0, 3.0]), vec![-6.0, 0.0, 2.0]);
        let b = bmat(&[vec![Some(&a), None], vec![Some(&t), Some(&a)]], &[3, 3], &[3, 3]);
        assert_eq!(b.matvec(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), vec![4.0, 3.0, 9.0, 10.0, 6.0, 16.0]);
    }
}
