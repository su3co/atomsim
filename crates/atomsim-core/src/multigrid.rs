//! Aggregation multigrid for the stiffness of the solid: the preconditioner
//! of the matrix-free solvers.
//!
//! Conjugate gradients preconditioned with the diagonal need a number of
//! iterations that grows with the size of the grid and, far more, with the
//! slenderness of the structure: a plate a hundred times wider than thick
//! takes tens of thousands. The diagonal only removes the error that
//! changes from node to node; the smooth error (bending, the motion of a
//! whole arm) is left to the iteration. Multigrid removes the smooth error
//! on a coarse model of the structure instead.
//!
//! The coarse model is made of aggregates: boxes of the grid, a few nodes
//! along each axis and about as long as they are wide and high, cut where
//! the solid is not connected inside the box (a plate over its electrode
//! makes two). Each aggregate moves as a rigid body, with three
//! translations and three rotations, fewer where its nodes lie on a line or
//! are held. These motions span the coarse space `P`; the coarse matrix
//! `P^T K P` is assembled element by element and factorised on the CPU
//! (sparse Cholesky).
//!
//! One cycle smooths on the device (a Chebyshev polynomial of the
//! diagonally scaled operator), corrects with the coarse solve, and smooths
//! again; it is symmetric and positive definite, so it preconditions
//! conjugate gradients and the block eigen-solver as the diagonal did. The
//! operator, the smoothing and the vector algebra run on the device; the
//! residual crosses to the host once per cycle for the coarse solve.

use crate::blockop::BlockOp;
use crate::device::Device;
use crate::eigen::sym_eig;
use crate::grid::Grid;
use crate::linsolve::Direct;
use crate::sparse::Csr;
use anyhow::{Result, bail};
use rayon::prelude::*;

const NONE: u32 = u32::MAX;
/// Entries of the coarse factor per unknown of the structure that the choice
/// of the aggregates aims to stay below, as [`factor_estimate`] counts them
/// (about twice what the factorisation then holds): every cycle reads the
/// factor twice on the CPU while the device does the rest.
const FACTOR_PER_UNKNOWN: f64 = 80.0;
/// Entries of the coarse factor (estimated) that are never exceeded while a
/// coarser choice exists: 16 GB.
const FACTOR_MOST: f64 = 2e9;
/// How many times longer than thick an aggregate may be.
const FLAT: f64 = 2.0;

/// One operator of the sum the preconditioner is built for.
#[derive(Clone, Copy)]
pub struct Term<'a> {
    pub op: &'a BlockOp<f64>,
    pub coef: f64,
    /// A stiffness: it vanishes on rigid motion (elements inside an
    /// aggregate then add nothing to the coarse matrix).
    pub stiffness: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Nodes of an aggregate along the axis of the largest cells (the other
    /// axes follow, so that an aggregate is about as long as wide). 0: the
    /// smallest that keeps the coarse problem cheap to factorise.
    pub nodes: usize,
    /// Degree of the Chebyshev smoother before and after the coarse
    /// correction. 0: no smoothing sweeps, the diagonal and the coarse
    /// correction added up.
    pub degree: usize,
    /// The smoother acts on the eigenvalues of the diagonally scaled
    /// operator from the largest down to the largest divided by this.
    pub range: f64,
}

impl Default for Options {
    fn default() -> Options {
        Options { nodes: 0, degree: 2, range: 8.0 }
    }
}

/// The coarse model and its factorisation.
pub struct Multigrid {
    axes: [Vec<f64>; 3],
    free: Vec<bool>,
    /// Aggregate of each node.
    agg: Vec<u32>,
    /// First coarse unknown of each aggregate.
    off: Vec<usize>,
    centre: Vec<[f64; 3]>,
    /// One over the radius of each aggregate (the scale of its rotations).
    rinv: Vec<f64>,
    /// Per aggregate: the 6 x m matrix that takes its rigid motions to an
    /// orthonormal basis.
    w: Vec<f64>,
    wptr: Vec<usize>,
    /// The nodes of each aggregate.
    members: Vec<u32>,
    mstart: Vec<usize>,
    coarse: Direct<f64>,
    /// Inverse diagonal of the operator on the unknowns, zero elsewhere.
    dinv: Vec<f64>,
    /// Bound on the largest eigenvalue of the diagonally scaled operator.
    pub lmax: f64,
    pub options: Options,
    /// Nodes of an aggregate along each axis.
    pub box_nodes: [usize; 3],
}

/// The rigid motions of a node at `r` from the centre of its aggregate (in
/// units of the aggregate's radius): rows are the components of the
/// displacement, columns three translations and three rotations.
#[inline]
fn rigid(r: [f64; 3]) -> [[f64; 6]; 3] {
    [[1.0, 0.0, 0.0, 0.0, r[2], -r[1]], [0.0, 1.0, 0.0, -r[2], 0.0, r[0]], [0.0, 0.0, 1.0, r[1], -r[0], 0.0]]
}

fn find(parent: &mut [u32], mut a: u32) -> u32 {
    while parent[a as usize] != a {
        let g = parent[parent[a as usize] as usize];
        parent[a as usize] = g;
        a = g;
    }
    a
}

/// Boxes of `per` nodes along each axis, cut into the connected parts of
/// the solid: the aggregate of each node (`NONE` for a node without
/// unknowns) and their number.
fn aggregate(nn: [usize; 3], solid: &dyn Fn(usize) -> bool, has: &[bool], per: [usize; 3]) -> (Vec<u32>, usize, [usize; 3]) {
    let [nx, ny, nz] = nn;
    let nb: [usize; 3] = std::array::from_fn(|a| ((nn[a] as f64 / per[a] as f64).round() as usize).max(1));
    let cell = |n: usize| -> usize {
        let (i, j, k) = (n / (ny * nz), (n / nz) % ny, n % nz);
        ((i * nb[0] / nx) * nb[1] + j * nb[1] / ny) * nb[2] + k * nb[2] / nz
    };
    let boxes: Vec<u32> = (0..nx * ny * nz).into_par_iter().map(|n| cell(n) as u32).collect();
    let mut parent: Vec<u32> = (0..(nx * ny * nz) as u32).collect();
    let (ey, ez) = (ny - 1, nz - 1);
    for e in 0..(nx - 1) * ey * ez {
        if !solid(e) {
            continue;
        }
        let (ei, ej, ek) = (e / (ey * ez), (e / ez) % ey, e % ez);
        let nodes: [usize; 8] = std::array::from_fn(|b| ((ei + (b & 1)) * ny + ej + ((b >> 1) & 1)) * nz + ek + ((b >> 2) & 1));
        for b in 1..8 {
            if !has[nodes[b]] {
                continue;
            }
            for c in 0..b {
                if has[nodes[c]] && boxes[nodes[c]] == boxes[nodes[b]] {
                    let (p, q) = (find(&mut parent, nodes[b] as u32), find(&mut parent, nodes[c] as u32));
                    if p != q {
                        parent[p.max(q) as usize] = p.min(q);
                    }
                    break;
                }
            }
        }
    }
    let mut agg = vec![NONE; nx * ny * nz];
    let mut count = 0usize;
    for n in 0..nx * ny * nz {
        if !has[n] {
            continue;
        }
        let root = find(&mut parent, n as u32) as usize;
        if agg[root] == NONE {
            agg[root] = count as u32;
            count += 1;
        }
        agg[n] = agg[root];
    }
    (agg, count, nb)
}

/// About how many entries the Cholesky factor of the coarse matrix has with
/// boxes of `per` nodes: six unknowns per box, the boxes with unknowns among
/// `s0 <= s1 <= s2` of them along the axes, eliminated as a grid of `s1 x s2`
/// columns of `s0` boxes by nested dissection. Within a factor of three of
/// what the factorisation holds for plates, beams and blocks, and above it.
fn factor_estimate(nn: [usize; 3], has: &[bool], per: [usize; 3]) -> f64 {
    let [nx, ny, nz] = nn;
    let nb: [usize; 3] = std::array::from_fn(|a| ((nn[a] as f64 / per[a] as f64).round() as usize).max(1));
    let mut seen = vec![false; nb[0] * nb[1] * nb[2]];
    for (n, h) in has.iter().enumerate() {
        if *h {
            let (i, j, k) = (n / (ny * nz), (n / nz) % ny, n % nz);
            seen[((i * nb[0] / nx) * nb[1] + j * nb[1] / ny) * nb[2] + k * nb[2] / nz] = true;
        }
    }
    let fill = seen.iter().filter(|s| **s).count() as f64 / seen.len() as f64;
    let mut s = nb;
    s.sort();
    let columns = (s[1] * s[2]) as f64;
    (6.0 * s[0] as f64).powi(2) * 4.0 * columns * columns.max(2.0).log2() * fill
}

/// The largest eigenvalue of an element matrix scaled by its own diagonal:
/// a bound for the assembled operator scaled by its diagonal.
fn scaled_bound(op: &BlockOp<f64>) -> Result<f64> {
    let ms = op.msize();
    let n = if op.kron { 8 } else { 8 * op.dr };
    let used: std::collections::BTreeSet<u32> = op.eidx.par_iter().filter(|i| **i != 0).copied().collect::<Vec<u32>>().into_iter().collect();
    let used: Vec<u32> = used.into_iter().collect();
    let bounds: Vec<Result<f64>> = used
        .par_iter()
        .map(|id| {
            let ke = &op.table[(*id as usize - 1) * ms..(*id as usize) * ms];
            let d: Vec<f64> = (0..n).map(|i| ke[i * n + i]).collect();
            if d.iter().any(|v| !(*v > 0.0)) {
                bail!("an element matrix has a diagonal entry that is not positive: the multigrid preconditioner is for stiffness and mass");
            }
            let s: Vec<f64> = (0..n * n).map(|p| ke[p] / (d[p / n] * d[p % n]).sqrt()).collect();
            let (w, _) = sym_eig(&s, n)?;
            Ok(w[n - 1])
        })
        .collect();
    let mut top = 0.0f64;
    for b in bounds {
        top = top.max(b?);
    }
    Ok(top)
}

impl Multigrid {
    /// The coarse model of `sum coef op` on the unknowns `free` (three per
    /// node of the grid).
    pub fn new(grid: &Grid, terms: &[Term], free: &[bool], options: Options) -> Result<Multigrid> {
        let nn = grid.nn();
        let [nx, ny, nz] = nn;
        let nodes = nx * ny * nz;
        if terms.is_empty() || terms.iter().any(|t| t.op.nn != nn || t.op.dr != 3 || t.op.dc != 3) {
            bail!("the multigrid preconditioner is for operators of the solid on the grid (three components per node)");
        }
        if free.len() != 3 * nodes {
            bail!("the unknowns do not match the grid");
        }
        let has: Vec<bool> = (0..nodes).map(|n| free[3 * n] || free[3 * n + 1] || free[3 * n + 2]).collect();
        if !has.iter().any(|h| *h) {
            bail!("the structure has no unknowns");
        }
        let solid = |e: usize| terms.iter().any(|t| t.op.eidx[e] != 0);
        // the size of the solid's cells along each axis: the mean over its elements
        let (ey, ez) = (ny - 1, nz - 1);
        let mut sum = [0.0f64; 3];
        let mut count = 0usize;
        for e in 0..(nx - 1) * ey * ez {
            if solid(e) {
                let h = grid.elem_size(e);
                for a in 0..3 {
                    sum[a] += h[a];
                }
                count += 1;
            }
        }
        if count == 0 {
            bail!("the operator has no elements");
        }
        let h: [f64; 3] = std::array::from_fn(|a| sum[a] / count as f64);
        let hmax = h[0].max(h[1]).max(h[2]);
        // Boxes of `base` nodes along the axis of the largest cells and as
        // many along the others as make them about as long as wide. Where
        // the grid ends first (a plate of three node layers), the box is
        // thinner than that, and the other sides come down to `flat` times
        // its thickness: a flat aggregate bends with little force, which
        // neither its rigid motion nor the smoother takes up (a plate with
        // cells five times wider than thick needs 95 iterations with boxes
        // of 2 x 2 columns and 18 with single columns).
        let per_of = |base: usize, flat: f64| -> [usize; 3] {
            let per: [usize; 3] = std::array::from_fn(|a| ((base as f64 * hmax / h[a]).round() as usize).clamp(1, nn[a]));
            let thin = (0..3).map(|a| per[a] as f64 * h[a]).fold(f64::INFINITY, f64::min);
            std::array::from_fn(|a| per[a].min(((flat * thin / h[a]).floor() as usize).max(1)))
        };
        // The smallest boxes whose coarse factor stays cheap next to the
        // structure; where none does (thin plates of flat cells, whose boxes
        // are single columns), the cheapest, as long as it fits in memory;
        // and flatter boxes only when not even that does.
        let unknowns = free.iter().filter(|f| **f).count() as f64;
        let bases = [2usize, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32];
        let mut per = per_of(options.nodes.max(1), FLAT);
        if options.nodes == 0 {
            let mut best: Option<([usize; 3], f64)> = None;
            'search: for flat in [FLAT, 2.0 * FLAT, 4.0 * FLAT, f64::INFINITY] {
                let mut cheapest: Option<([usize; 3], f64)> = None;
                for base in bases {
                    let p = per_of(base, flat);
                    let est = factor_estimate(nn, &has, p);
                    if est <= FACTOR_PER_UNKNOWN * unknowns {
                        best = Some((p, est));
                        break 'search;
                    }
                    if cheapest.is_none_or(|c| est < c.1) {
                        cheapest = Some((p, est));
                    }
                }
                let c = cheapest.unwrap();
                if best.is_none_or(|b| c.1 < b.1) {
                    best = Some(c);
                }
                if c.1 <= FACTOR_MOST {
                    break;
                }
            }
            per = best.unwrap().0;
        }
        let (agg, n_agg, _) = aggregate(nn, &solid, &has, per);
        // the nodes of each aggregate
        let mut mstart = vec![0usize; n_agg + 1];
        for a in &agg {
            if *a != NONE {
                mstart[*a as usize + 1] += 1;
            }
        }
        for i in 0..n_agg {
            mstart[i + 1] += mstart[i];
        }
        let mut next = mstart.clone();
        let mut members = vec![0u32; mstart[n_agg]];
        for (n, a) in agg.iter().enumerate() {
            if *a != NONE {
                members[next[*a as usize]] = n as u32;
                next[*a as usize] += 1;
            }
        }
        // an orthonormal basis of the rigid motions of each aggregate
        let bases: Vec<Result<([f64; 3], f64, Vec<f64>, usize)>> = (0..n_agg)
            .into_par_iter()
            .map(|a| {
                let mine = &members[mstart[a]..mstart[a + 1]];
                let mut c = [0.0f64; 3];
                for n in mine {
                    let x = grid.node_pos(*n as usize);
                    for d in 0..3 {
                        c[d] += x[d] / mine.len() as f64;
                    }
                }
                let mut r2 = 0.0;
                for n in mine {
                    let x = grid.node_pos(*n as usize);
                    r2 += (0..3).map(|d| (x[d] - c[d]).powi(2)).sum::<f64>() / mine.len() as f64;
                }
                let rinv = if r2 > 0.0 { 1.0 / r2.sqrt() } else { 1.0 };
                let mut g = [0.0f64; 36];
                for n in mine {
                    let x = grid.node_pos(*n as usize);
                    let b = rigid([(x[0] - c[0]) * rinv, (x[1] - c[1]) * rinv, (x[2] - c[2]) * rinv]);
                    for d in 0..3 {
                        if free[3 * *n as usize + d] {
                            for p in 0..6 {
                                for q in 0..6 {
                                    g[p * 6 + q] += b[d][p] * b[d][q];
                                }
                            }
                        }
                    }
                }
                let (val, vec) = sym_eig(&g, 6)?;
                let keep: Vec<usize> = (0..6).filter(|i| val[*i] > 1e-9 * val[5]).collect();
                let m = keep.len();
                let mut w = vec![0.0; 6 * m];
                for (q, i) in keep.iter().enumerate() {
                    let f = 1.0 / val[*i].sqrt();
                    for p in 0..6 {
                        w[p * m + q] = vec[p][*i] * f;
                    }
                }
                Ok((c, rinv, w, m))
            })
            .collect();
        let (mut centre, mut rinv, mut w, mut wptr, mut off) = (Vec::with_capacity(n_agg), Vec::with_capacity(n_agg), vec![], vec![0usize], vec![0usize]);
        for b in bases {
            let (c, r, wa, m) = b?;
            centre.push(c);
            rinv.push(r);
            w.extend_from_slice(&wa);
            wptr.push(w.len());
            off.push(off.last().unwrap() + m);
        }
        // the diagonal and the bound on the scaled spectrum
        let mut diag = vec![0.0; 3 * nodes];
        let mut lmax = 0.0f64;
        for t in terms {
            if t.coef < 0.0 {
                bail!("the multigrid preconditioner needs a positive sum of operators");
            }
            if t.coef == 0.0 {
                continue;
            }
            for (d, v) in diag.iter_mut().zip(t.op.diagonal()) {
                *d += t.coef * v;
            }
            lmax = lmax.max(scaled_bound(t.op)?);
        }
        let dinv: Vec<f64> = (0..3 * nodes).map(|d| if free[d] && diag[d] > 0.0 { 1.0 / diag[d] } else { 0.0 }).collect();
        let mut mg = Multigrid { axes: [grid.x.clone(), grid.y.clone(), grid.z.clone()], free: free.to_vec(), agg, off, centre, rinv, w, wptr, members, mstart, coarse: Direct::cholesky(&Csr::identity(1))?, dinv, lmax, options, box_nodes: per };
        let ac = mg.coarse_matrix(terms);
        mg.coarse = Direct::cholesky(&ac).map_err(|e| anyhow::anyhow!("the coarse problem of the multigrid preconditioner could not be factorised (is the structure held against rigid motion?): {e}"))?;
        Ok(mg)
    }

    #[inline]
    fn ijk(&self, n: usize) -> [usize; 3] {
        let (ny, nz) = (self.axes[1].len(), self.axes[2].len());
        [n / (ny * nz), (n / nz) % ny, n % nz]
    }

    /// The 3 x m block of the prolongation at a node of an aggregate.
    #[inline]
    fn rows(&self, n: usize) -> ([f64; 18], usize) {
        let a = self.agg[n] as usize;
        let [i, j, k] = self.ijk(n);
        let (c, ri) = (self.centre[a], self.rinv[a]);
        let b = rigid([(self.axes[0][i] - c[0]) * ri, (self.axes[1][j] - c[1]) * ri, (self.axes[2][k] - c[2]) * ri]);
        let m = self.off[a + 1] - self.off[a];
        let w = &self.w[self.wptr[a]..self.wptr[a + 1]];
        let mut out = [0.0; 18];
        for d in 0..3 {
            if !self.free[3 * n + d] {
                continue;
            }
            for q in 0..m {
                let mut s = 0.0;
                for p in 0..6 {
                    s += b[d][p] * w[p * m + q];
                }
                out[d * 6 + q] = s;
            }
        }
        (out, m)
    }

    /// `P^T (sum coef op) P`, row by row of the aggregates.
    fn coarse_matrix(&self, terms: &[Term]) -> Csr<f64> {
        let [nx, ny, nz] = [self.axes[0].len(), self.axes[1].len(), self.axes[2].len()];
        let (ex, ey, ez) = (nx - 1, ny - 1, nz - 1);
        let n_agg = self.n_aggregates();
        let full: Vec<bool> = (0..nx * ny * nz).map(|n| self.free[3 * n] && self.free[3 * n + 1] && self.free[3 * n + 2]).collect();
        let rows: Vec<Vec<(Vec<u32>, Vec<f64>)>> = (0..n_agg)
            .into_par_iter()
            .map(|ia| {
                let mi = self.off[ia + 1] - self.off[ia];
                let mut blocks: Vec<(u32, Vec<f64>)> = vec![];
                for n in &self.members[self.mstart[ia]..self.mstart[ia + 1]] {
                    let n = *n as usize;
                    let (qn, _) = self.rows(n);
                    let [i, j, k] = self.ijk(n);
                    // the rows of the node over its 27 neighbours
                    let mut acc = [[0.0f64; 9]; 27];
                    let mut used = [false; 27];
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
                        let node = |b: usize| ((ei + (b & 1)) * ny + ej + ((b >> 1) & 1)) * nz + ek + ((b >> 2) & 1);
                        let inside = (0..8).all(|b| self.agg[node(b)] == ia as u32 && full[node(b)]);
                        let a = (1 - ox) | ((1 - oy) << 1) | ((1 - oz) << 2);
                        for t in terms {
                            let id = t.op.eidx[e] as usize;
                            if id == 0 || t.coef == 0.0 || (inside && t.stiffness) {
                                continue;
                            }
                            let s = t.coef * if t.op.escale.is_empty() { 1.0 } else { t.op.escale[e] };
                            let ms = t.op.msize();
                            let ke = &t.op.table[(id - 1) * ms..id * ms];
                            for b in 0..8usize {
                                let nb = ((ox + (b & 1)) * 3 + oy + ((b >> 1) & 1)) * 3 + oz + ((b >> 2) & 1);
                                used[nb] = true;
                                if t.op.kron {
                                    let v = s * ke[a * 8 + b];
                                    acc[nb][0] += v;
                                    acc[nb][4] += v;
                                    acc[nb][8] += v;
                                } else {
                                    for r in 0..3 {
                                        for c in 0..3 {
                                            acc[nb][r * 3 + c] += s * ke[(a * 3 + r) * 24 + b * 3 + c];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for nb in 0..27usize {
                        if !used[nb] {
                            continue;
                        }
                        let m = ((i + nb / 9 - 1) * ny + (j + (nb / 3) % 3 - 1)) * nz + (k + nb % 3 - 1);
                        let ja = self.agg[m];
                        if ja == NONE {
                            continue;
                        }
                        let (qm, mj) = self.rows(m);
                        // t = K_nm Q_m
                        let mut t = [0.0f64; 18];
                        for r in 0..3 {
                            for q in 0..mj {
                                t[r * 6 + q] = acc[nb][r * 3] * qm[q] + acc[nb][r * 3 + 1] * qm[6 + q] + acc[nb][r * 3 + 2] * qm[12 + q];
                            }
                        }
                        let pos = match blocks.iter().position(|b| b.0 == ja) {
                            Some(p) => p,
                            None => {
                                blocks.push((ja, vec![0.0; mi * mj]));
                                blocks.len() - 1
                            }
                        };
                        let blk = &mut blocks[pos].1;
                        for p in 0..mi {
                            for q in 0..mj {
                                blk[p * mj + q] += qn[p] * t[q] + qn[6 + p] * t[6 + q] + qn[12 + p] * t[12 + q];
                            }
                        }
                    }
                }
                blocks.sort_by_key(|b| b.0);
                (0..mi)
                    .map(|p| {
                        let (mut idx, mut val) = (vec![], vec![]);
                        for (ja, blk) in &blocks {
                            let (o, mj) = (self.off[*ja as usize], self.off[*ja as usize + 1] - self.off[*ja as usize]);
                            for q in 0..mj {
                                idx.push((o + q) as u32);
                                val.push(blk[p * mj + q]);
                            }
                        }
                        (idx, val)
                    })
                    .collect()
            })
            .collect();
        let nc = self.n_coarse();
        Csr::from_rows(nc, nc, rows.into_iter().flatten().collect())
    }

    pub fn n_aggregates(&self) -> usize {
        self.off.len() - 1
    }

    /// Unknowns of the coarse problem.
    pub fn n_coarse(&self) -> usize {
        *self.off.last().unwrap()
    }

    /// The inverse diagonal of the operator on its unknowns (zero elsewhere).
    pub fn dinv(&self) -> &[f64] {
        &self.dinv
    }

    /// `P^T r`
    pub fn restrict(&self, r: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_coarse()];
        // (the coarse unknowns of an aggregate are contiguous: split the vector by aggregate)
        let mut parts: Vec<&mut [f64]> = Vec::with_capacity(self.n_aggregates());
        let mut rest: &mut [f64] = &mut out;
        for a in 0..self.n_aggregates() {
            let (head, tail) = rest.split_at_mut(self.off[a + 1] - self.off[a]);
            parts.push(head);
            rest = tail;
        }
        parts.into_par_iter().enumerate().for_each(|(a, part)| {
            for n in &self.members[self.mstart[a]..self.mstart[a + 1]] {
                let n = *n as usize;
                let (q, m) = self.rows(n);
                for p in 0..m {
                    part[p] += q[p] * r[3 * n] + q[6 + p] * r[3 * n + 1] + q[12 + p] * r[3 * n + 2];
                }
            }
        });
        out
    }

    /// `P x`
    pub fn prolong(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.free.len()];
        out.par_chunks_mut(3).enumerate().for_each(|(n, o)| {
            let a = self.agg[n];
            if a == NONE {
                return;
            }
            let (q, m) = self.rows(n);
            let xc = &x[self.off[a as usize]..self.off[a as usize] + m];
            for d in 0..3 {
                o[d] = (0..m).map(|p| q[d * 6 + p] * xc[p]).sum();
            }
        });
        out
    }

    /// The coarse correction of a residual: `P (P^T A P)^-1 P^T r`.
    pub fn correct(&self, r: &[f64]) -> Vec<f64> {
        let mut c = self.restrict(r);
        self.coarse.solve_in_place(&mut c);
        self.prolong(&c)
    }

    /// What the preconditioner is, for the report of a study.
    pub fn describe(&self) -> String {
        format!("multigrid ({} aggregates of {} x {} x {} nodes, {} coarse unknowns)", self.n_aggregates(), self.box_nodes[0], self.box_nodes[1], self.box_nodes[2], self.n_coarse())
    }

    /// What the factorisation of the coarse problem cost.
    pub fn coarse_work(&self) -> crate::linsolve::Work {
        self.coarse.work()
    }
}

/// The multigrid cycle on a device.
pub struct Cycle<'a, D: Device> {
    mg: &'a Multigrid,
    dev: &'a D,
    terms: Vec<(&'a D::Op, f64)>,
    dinv: D::V,
    d: D::V,
    t: D::V,
    w: D::V,
    s: D::V,
    tmp: D::V,
    /// The coarse correction on the device.
    e: D::V,
    /// Cycles applied.
    pub cycles: usize,
    /// Operator applications inside the cycles.
    pub applications: usize,
}

/// `y = sum coef A x`
fn apply_sum<D: Device>(dev: &D, terms: &[(&D::Op, f64)], x: &D::V, y: &mut D::V, tmp: &mut D::V) -> Result<()> {
    dev.apply(terms[0].0, x, y)?;
    if terms[0].1 != 1.0 {
        dev.scale(terms[0].1, y)?;
    }
    for (op, c) in &terms[1..] {
        dev.apply(op, x, tmp)?;
        dev.axpy(*c, tmp, y)?;
    }
    Ok(())
}

impl<'a, D: Device> Cycle<'a, D> {
    /// The cycle of `mg` for the operator `sum coef op` on the device (the
    /// same sum the coarse model was built for).
    pub fn new(mg: &'a Multigrid, dev: &'a D, terms: Vec<(&'a D::Op, f64)>) -> Result<Cycle<'a, D>> {
        let n = mg.free.len();
        Ok(Cycle { mg, dev, terms, dinv: dev.upload(&mg.dinv)?, d: dev.zeros(n)?, t: dev.zeros(n)?, w: dev.zeros(n)?, s: dev.zeros(n)?, tmp: dev.zeros(n)?, e: dev.zeros(n)?, cycles: 0, applications: 0 })
    }

    /// `z = M^-1 r`
    pub fn apply(&mut self, r: &D::V, z: &mut D::V) -> Result<()> {
        let dev = self.dev;
        let deg = self.mg.options.degree;
        self.cycles += 1;
        if deg == 0 {
            dev.mul(&self.dinv, r, z)?;
            dev.write(&self.mg.correct(&dev.download(r)?), &mut self.e)?;
            return dev.axpy(1.0, &self.e, z);
        }
        let (b, a) = (self.mg.lmax, self.mg.lmax / self.mg.options.range.max(1.0 + 1e-9));
        let (theta, delta) = (0.5 * (b + a), 0.5 * (b - a));
        // z = S r
        Self::smooth(dev, &self.terms, &self.dinv, theta, delta, deg, r, z, &mut self.d, &mut self.t, &mut self.tmp)?;
        // w = r - A z, corrected on the coarse model
        apply_sum(dev, &self.terms, z, &mut self.w, &mut self.tmp)?;
        dev.xpby(r, -1.0, &mut self.w)?;
        dev.write(&self.mg.correct(&dev.download(&self.w)?), &mut self.e)?;
        dev.axpy(1.0, &self.e, z)?;
        // z += S (r - A z)
        apply_sum(dev, &self.terms, z, &mut self.w, &mut self.tmp)?;
        dev.xpby(r, -1.0, &mut self.w)?;
        Self::smooth(dev, &self.terms, &self.dinv, theta, delta, deg, &self.w, &mut self.s, &mut self.d, &mut self.t, &mut self.tmp)?;
        dev.axpy(1.0, &self.s, z)?;
        self.applications += 2 * deg;
        Ok(())
    }

    /// `z = p(D^-1 A) D^-1 r`, the Chebyshev polynomial of degree `deg` for
    /// the eigenvalues between `theta - delta` and `theta + delta`.
    #[allow(clippy::too_many_arguments)]
    fn smooth(dev: &D, terms: &[(&D::Op, f64)], dinv: &D::V, theta: f64, delta: f64, deg: usize, r: &D::V, z: &mut D::V, d: &mut D::V, t: &mut D::V, tmp: &mut D::V) -> Result<()> {
        let sigma = theta / delta;
        let mut rho = 1.0 / sigma;
        dev.mul(dinv, r, d)?;
        dev.scale(1.0 / theta, d)?;
        dev.copy(d, z)?;
        for _ in 1..deg {
            let next = 1.0 / (2.0 * sigma - rho);
            apply_sum(dev, terms, z, t, tmp)?;
            dev.xpby(r, -1.0, t)?;
            dev.mul_assign(dinv, t)?;
            dev.scale(2.0 * next / delta, t)?;
            dev.xpby(t, next * rho, d)?;
            dev.axpy(1.0, d, z)?;
            rho = next;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Cpu;
    use crate::material::Material;
    use crate::mech::tests::{beam_model, face};
    use crate::mech::{Fixed, Mech};

    #[test]
    fn the_coarse_space_holds_rigid_motion() {
        // a free block: a translation and a rotation of the whole are reproduced by the aggregates
        let model = beam_model(8e-6, 6e-6, 4e-6, [8, 6, 4], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[], true).unwrap();
        let g = &model.grid;
        let n = g.n_nodes();
        // (held nowhere: the coarse matrix alone is singular, a little mass makes it definite)
        let terms = [Term { op: &mech.k, coef: 1.0, stiffness: true }, Term { op: &mech.m, coef: 1e12, stiffness: false }];
        let mg = Multigrid::new(g, &terms, &mech.free, Options { nodes: 3, ..Options::default() }).unwrap();
        assert!(mg.n_aggregates() > 1 && mg.n_coarse() == 6 * mg.n_aggregates(), "{}", mg.describe());
        let mut u = vec![0.0; 3 * n];
        for i in 0..n {
            let x = g.node_pos(i);
            // translation (1, 2, 3) e-9 and a rotation about (0.3, -0.2, 0.5)
            let w = [0.3e-3, -0.2e-3, 0.5e-3];
            u[3 * i] = 1e-9 + w[1] * x[2] - w[2] * x[1];
            u[3 * i + 1] = 2e-9 + w[2] * x[0] - w[0] * x[2];
            u[3 * i + 2] = 3e-9 + w[0] * x[1] - w[1] * x[0];
        }
        let back = mg.prolong(&mg.restrict(&u));
        let scale = u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for d in 0..3 * n {
            assert!((back[d] - u[d]).abs() < 1e-12 * scale, "entry {d}: {} vs {}", back[d], u[d]);
        }
        // and the stiffness of the coarse model does not see it: K P c = 0
        let ku = mech.k.apply_vec(&back);
        let kscale = mech.k.diagonal().iter().fold(0.0f64, |m, v| m.max(*v)) * scale;
        assert!(ku.iter().all(|v| v.abs() < 1e-9 * kscale));
    }

    #[test]
    fn the_coarse_matrix_is_the_projected_operator() {
        // P^T K P assembled element by element equals the operator applied to the columns of P
        let model = beam_model(10e-6, 4e-6, 2e-6, [10, 4, 2], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let terms = [Term { op: &mech.k, coef: 1.0, stiffness: true }];
        let mg = Multigrid::new(&model.grid, &terms, &mech.free, Options { nodes: 2, ..Options::default() }).unwrap();
        let ac = mg.coarse_matrix(&terms);
        let nc = mg.n_coarse();
        let scale = ac.diagonal().iter().fold(0.0f64, |m, v| m.max(*v));
        for j in (0..nc).step_by(7) {
            let mut e = vec![0.0; nc];
            e[j] = 1.0;
            let mut kp = mech.k.apply_vec(&mg.prolong(&e));
            for d in 0..kp.len() {
                if !mech.free[d] {
                    kp[d] = 0.0;
                }
            }
            let col = mg.restrict(&kp);
            let got = ac.matvec(&e);
            for i in 0..nc {
                assert!((col[i] - got[i]).abs() < 1e-9 * scale, "entry ({i}, {j}): {} vs {}", got[i], col[i]);
            }
        }
    }

    #[test]
    fn a_plate_over_its_electrode_makes_two_aggregates_in_a_box() {
        // two slabs with a gap between them inside one box of the grid: they must not move as one body
        let nn = [5usize, 5, 6];
        let (ey, ez) = (4usize, 5usize);
        let solid = |e: usize| {
            let k = e % ez;
            let _ = ey;
            k < 2 || k >= 3
        };
        let has = vec![true; 5 * 5 * 6];
        let (agg, count, nb) = aggregate(nn, &solid, &has, [5, 5, 6]);
        assert_eq!(nb, [1, 1, 1]);
        assert_eq!(count, 2);
        // nodes of the lower slab (k <= 2) and of the upper one (k >= 3)
        assert!((0..150).all(|n| (agg[n] == agg[0]) == (n % 6 <= 2)));
    }

    #[test]
    fn multigrid_cuts_the_iterations_of_a_thin_plate() {
        // a cantilever plate 150 times longer than thick
        let (l, w, t) = (300e-6, 100e-6, 2e-6);
        let model = beam_model(l, w, t, [60, 20, 2], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f = mech.load_vector(&[crate::mech::Load::Force { region: face(0, l), force: [0.0, 0.0, -1e-6] }], None).unwrap();
        let direct = mech.solve_static(&f, crate::mech::Solver::Direct).unwrap();
        let mask = mech.mask();
        let dinv: Vec<f64> = mech.k.diagonal().iter().map(|d| if *d > 0.0 { 1.0 / d } else { 0.0 }).collect();
        let (_, plain) = crate::device::pcg(&Cpu, &mech.k, &f, &mask, &dinv, 1e-11, 200_000).unwrap();
        let mg = Multigrid::new(&model.grid, &[Term { op: &mech.k, coef: 1.0, stiffness: true }], &mech.free, Options::default()).unwrap();
        let (x, info) = crate::device::pcg_with(&Cpu, &mech.k, &f, &mask, &dinv, Some(&mg), 1e-11, 2000).unwrap();
        assert!(info.converged && info.iterations < 80, "{info:?}");
        assert!(plain.converged && 50 * info.iterations < plain.iterations, "multigrid {} iterations, the diagonal {}", info.iterations, plain.iterations);
        // (the residual of a system this ill-conditioned bounds the error only loosely)
        let scale = direct.u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let off = direct.u.iter().zip(&x).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / scale;
        assert!(off < 1e-6, "the solution differs from the direct one by {off:.1e}");
    }
}
