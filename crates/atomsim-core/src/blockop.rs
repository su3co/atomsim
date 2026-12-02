//! The lattice operator: a sum of element matrices over the bricks of the
//! grid, applied matrix-free or assembled into a sparse matrix.
//!
//! Every physics of atomsim is such an operator: stiffness and mass of the
//! solid (3 x 3 blocks per node pair), the scalar operators of electrostatics,
//! heat, conduction and acoustics (1 x 1), and the couplings between them
//! (piezoelectric 3 x 1, fluid-structure 3 x 1). Elements that share a size
//! and a material share one matrix of a small table, so that an operator on a
//! million elements is two arrays of a million entries and a few kilobytes of
//! matrices. The GPU kernels apply exactly this structure
//! (`kernels/cuda/src/main.rs`); the CPU version here is their reference.
//!
//! Vectors live on the full node lattice, `dofs-per-node` entries per node,
//! inactive nodes included (their entries stay zero).

use crate::grid::Grid;
use crate::scalar::Scalar;
use crate::sparse::Csr;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct BlockOp<T> {
    /// Nodes per axis.
    pub nn: [usize; 3],
    /// Degrees of freedom per node of the result.
    pub dr: usize,
    /// Degrees of freedom per node of the argument.
    pub dc: usize,
    /// The table holds 8 x 8 matrices that act alike on each of the
    /// `dr = dc` components (mass, geometric stiffness).
    pub kron: bool,
    /// Per element: 0 where the operator has no element, else table index + 1.
    pub eidx: Vec<u32>,
    /// Per element scale (the fill fraction of a partly filled cell); empty: 1.
    pub escale: Vec<f64>,
    /// Element matrices, each `8 dr` x `8 dc` row-major (8 x 8 with `kron`).
    pub table: Vec<T>,
}

impl<T: Scalar> BlockOp<T> {
    /// Entries of one table matrix.
    #[inline]
    pub fn msize(&self) -> usize {
        if self.kron { 64 } else { 64 * self.dr * self.dc }
    }
    #[inline]
    pub fn n_nodes(&self) -> usize {
        self.nn[0] * self.nn[1] * self.nn[2]
    }
    #[inline]
    fn ne(&self) -> [usize; 3] {
        [self.nn[0] - 1, self.nn[1] - 1, self.nn[2] - 1]
    }
    #[inline]
    fn scale(&self, e: usize) -> f64 {
        if self.escale.is_empty() { 1.0 } else { self.escale[e] }
    }

    /// An operator without elements on the lattice of `grid`.
    pub fn empty(grid: &Grid, dr: usize, dc: usize, kron: bool) -> BlockOp<T> {
        BlockOp { nn: grid.nn(), dr, dc, kron, eidx: vec![0; grid.n_elems()], escale: vec![], table: vec![] }
    }

    /// `y = A x` on the lattice.
    pub fn apply(&self, x: &[T], y: &mut [T]) {
        let (dr, dc) = (self.dr, self.dc);
        let [nx, ny, nz] = self.nn;
        let [ex, ey, ez] = self.ne();
        assert_eq!(x.len(), nx * ny * nz * dc);
        assert_eq!(y.len(), nx * ny * nz * dr);
        let ms = self.msize();
        let one = |n: usize, yn: &mut [T]| {
            let (i, j, k) = (n / (ny * nz), (n / nz) % ny, n % nz);
            for v in yn.iter_mut() {
                *v = T::zero();
            }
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
                let id = self.eidx[e];
                if id == 0 {
                    continue;
                }
                let s = self.scale(e);
                let ke = &self.table[(id as usize - 1) * ms..(id as usize) * ms];
                let a = (1 - ox) | ((1 - oy) << 1) | ((1 - oz) << 2);
                for b in 0..8usize {
                    let m = ((ei + (b & 1)) * ny + ej + ((b >> 1) & 1)) * nz + ek + ((b >> 2) & 1);
                    if self.kron {
                        let w = ke[a * 8 + b].scale(s);
                        for c in 0..dr {
                            yn[c] += w * x[m * dr + c];
                        }
                    } else {
                        for r in 0..dr {
                            let row = &ke[(a * dr + r) * 8 * dc + b * dc..(a * dr + r) * 8 * dc + (b + 1) * dc];
                            let mut acc = T::zero();
                            for c in 0..dc {
                                acc += row[c] * x[m * dc + c];
                            }
                            yn[r] += acc.scale(s);
                        }
                    }
                }
            }
        };
        if nx * ny * nz < 2048 {
            y.chunks_mut(dr).enumerate().for_each(|(n, yn)| one(n, yn));
        } else {
            y.par_chunks_mut(dr).enumerate().for_each(|(n, yn)| one(n, yn));
        }
    }

    pub fn apply_vec(&self, x: &[T]) -> Vec<T> {
        let mut y = vec![T::zero(); self.n_nodes() * self.dr];
        self.apply(x, &mut y);
        y
    }

    /// The diagonal of a square operator (`dr = dc`), on the lattice.
    pub fn diagonal(&self) -> Vec<T> {
        assert_eq!(self.dr, self.dc);
        let d = self.dr;
        let [_, ny, nz] = self.nn;
        let [ex, ey, ez] = self.ne();
        let ms = self.msize();
        let mut out = vec![T::zero(); self.n_nodes() * d];
        out.par_chunks_mut(d).enumerate().for_each(|(n, dn)| {
            let (i, j, k) = (n / (ny * nz), (n / nz) % ny, n % nz);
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
                let id = self.eidx[e];
                if id == 0 {
                    continue;
                }
                let s = self.scale(e);
                let ke = &self.table[(id as usize - 1) * ms..(id as usize) * ms];
                let a = (1 - ox) | ((1 - oy) << 1) | ((1 - oz) << 2);
                for r in 0..d {
                    let v = if self.kron { ke[a * 8 + a] } else { ke[(a * d + r) * 8 * d + a * d + r] };
                    dn[r] += v.scale(s);
                }
            }
        });
        out
    }

    /// Assemble the rows and columns selected by the maps into a sparse
    /// matrix. `rowmap[n dr + r]` is the row of that lattice entry, or
    /// negative when it has none (inactive or constrained); `colmap`
    /// likewise. Both must number their entries in lattice order.
    pub fn assemble(&self, rowmap: &[i32], colmap: &[i32], nrows: usize, ncols: usize) -> Csr<T> {
        let (dr, dc) = (self.dr, self.dc);
        let [nx, ny, nz] = self.nn;
        let [ex, ey, ez] = self.ne();
        assert_eq!(rowmap.len(), nx * ny * nz * dr);
        assert_eq!(colmap.len(), nx * ny * nz * dc);
        let ms = self.msize();
        let rows: Vec<(Vec<u32>, Vec<T>)> = (0..nx * ny * nz)
            .into_par_iter()
            .flat_map_iter(|n| {
                let mut out: Vec<(Vec<u32>, Vec<T>)> = Vec::new();
                if (0..dr).all(|r| rowmap[n * dr + r] < 0) {
                    return out;
                }
                let (i, j, k) = (n / (ny * nz), (n / nz) % ny, n % nz);
                // dense rows over the 27 neighbours
                let mut acc = vec![T::zero(); 27 * dr * dc];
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
                    let id = self.eidx[e];
                    if id == 0 {
                        continue;
                    }
                    let s = self.scale(e);
                    let ke = &self.table[(id as usize - 1) * ms..(id as usize) * ms];
                    let a = (1 - ox) | ((1 - oy) << 1) | ((1 - oz) << 2);
                    for b in 0..8usize {
                        // neighbour offset of local node b relative to this node
                        let (di, dj, dk) = (ox + (b & 1), oy + ((b >> 1) & 1), oz + ((b >> 2) & 1));
                        let nb = (di * 3 + dj) * 3 + dk;
                        used[nb] = true;
                        if self.kron {
                            let w = ke[a * 8 + b].scale(s);
                            for c in 0..dr {
                                acc[(nb * dr + c) * dc + c] += w;
                            }
                        } else {
                            for r in 0..dr {
                                for c in 0..dc {
                                    acc[(nb * dr + r) * dc + c] += ke[(a * dr + r) * 8 * dc + b * dc + c].scale(s);
                                }
                            }
                        }
                    }
                }
                for r in 0..dr {
                    if rowmap[n * dr + r] < 0 {
                        continue;
                    }
                    let mut idx = Vec::with_capacity(27 * dc);
                    let mut val = Vec::with_capacity(27 * dc);
                    for nb in 0..27usize {
                        if !used[nb] {
                            continue;
                        }
                        let (di, dj, dk) = (nb / 9, (nb / 3) % 3, nb % 3);
                        let m = ((i + di - 1) * ny + (j + dj - 1)) * nz + (k + dk - 1);
                        for c in 0..dc {
                            let col = colmap[m * dc + c];
                            if col >= 0 {
                                idx.push(col as u32);
                                val.push(acc[(nb * dr + r) * dc + c]);
                            }
                        }
                    }
                    out.push((idx, val));
                }
                out
            })
            .collect();
        assert_eq!(rows.len(), nrows, "the row map does not number its entries consecutively");
        Csr::from_rows(nrows, ncols, rows)
    }
}

/// Classes of element sizes of a rectilinear grid: elements with the same
/// edge lengths (to nine digits) share a class, hence an element matrix.
#[derive(Clone, Debug)]
pub struct SizeClasses<T> {
    /// Class of each grid interval, per axis.
    pub axis_class: [Vec<u32>; 3],
    /// The distinct edge lengths, per axis.
    pub uniq: [Vec<T>; 3],
}

impl<T: Scalar> SizeClasses<T> {
    /// From the edge lengths of the grid intervals along each axis (complex
    /// lengths inside a perfectly matched layer).
    pub fn new(sizes: &[Vec<T>; 3]) -> SizeClasses<T> {
        let mut axis_class: [Vec<u32>; 3] = Default::default();
        let mut uniq: [Vec<T>; 3] = Default::default();
        for a in 0..3 {
            let scale = sizes[a].iter().map(|v| v.nrm2().sqrt()).fold(0.0f64, f64::max);
            for h in &sizes[a] {
                let found = uniq[a].iter().position(|u| (*u - *h).nrm2().sqrt() <= 1e-9 * scale);
                let c = match found {
                    Some(c) => c,
                    None => {
                        uniq[a].push(*h);
                        uniq[a].len() - 1
                    }
                };
                axis_class[a].push(c as u32);
            }
        }
        SizeClasses { axis_class, uniq }
    }
    #[inline]
    pub fn class(&self, i: usize, j: usize, k: usize) -> u32 {
        let (ny, nz) = (self.uniq[1].len() as u32, self.uniq[2].len() as u32);
        (self.axis_class[0][i] * ny + self.axis_class[1][j]) * nz + self.axis_class[2][k]
    }
    #[inline]
    pub fn size(&self, class: u32) -> [T; 3] {
        let (ny, nz) = (self.uniq[1].len() as u32, self.uniq[2].len() as u32);
        [self.uniq[0][(class / (ny * nz)) as usize], self.uniq[1][((class / nz) % ny) as usize], self.uniq[2][(class % nz) as usize]]
    }
}

/// Real edge lengths of the grid intervals.
pub fn real_sizes(grid: &Grid) -> [Vec<f64>; 3] {
    let d = |v: &[f64]| v.windows(2).map(|w| w[1] - w[0]).collect::<Vec<f64>>();
    [d(&grid.x), d(&grid.y), d(&grid.z)]
}

/// Build the element index and the matrix table of an operator: `key(e)`
/// names the matrix variant of element `e` (a material, or a material and a
/// face mask), `None` where the operator has no element; `make(size, key)`
/// computes the matrix of a size class and variant, once.
pub fn build_table<T: Scalar, S: Scalar>(
    grid: &Grid,
    classes: &SizeClasses<S>,
    key: impl Fn(usize) -> Option<u32> + Sync,
    mut make: impl FnMut([S; 3], u32) -> Vec<T>,
) -> (Vec<u32>, Vec<T>) {
    let [_, ey, ez] = grid.ne();
    let keys: Vec<Option<(u32, u32)>> = (0..grid.n_elems())
        .into_par_iter()
        .map(|e| {
            let (i, j, k) = (e / (ey * ez), (e / ez) % ey, e % ez);
            key(e).map(|m| (classes.class(i, j, k), m))
        })
        .collect();
    let mut index: HashMap<(u32, u32), u32> = HashMap::new();
    let mut table: Vec<T> = vec![];
    let mut eidx = vec![0u32; grid.n_elems()];
    for (e, k) in keys.iter().enumerate() {
        if let Some(k) = k {
            let id = match index.get(k) {
                Some(id) => *id,
                None => {
                    let m = make(classes.size(k.0), k.1);
                    table.extend_from_slice(&m);
                    let id = index.len() as u32 + 1;
                    index.insert(*k, id);
                    id
                }
            };
            eidx[e] = id;
        }
    }
    (eidx, table)
}

/// Number the free entries of a lattice field in lattice order:
/// `free[n d + c]` says whether the entry is an unknown. Returns the map
/// (negative for the others) and the number of unknowns.
pub fn number_free(free: &[bool]) -> (Vec<i32>, usize) {
    let mut n = 0i32;
    let map = free
        .iter()
        .map(|f| {
            if *f {
                n += 1;
                n - 1
            } else {
                -1
            }
        })
        .collect();
    (map, n as usize)
}

/// Nodes that touch at least one element of `eidx` (the active nodes of an
/// operator).
pub fn active_nodes(grid: &Grid, eidx: &[u32]) -> Vec<bool> {
    let mut act = vec![false; grid.n_nodes()];
    for (e, id) in eidx.iter().enumerate() {
        if *id != 0 {
            for n in grid.elem_nodes(e) {
                act[n] = true;
            }
        }
    }
    act
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::{elastic_brick, mass_brick, scalar_brick};
    use crate::material::isotropic_stiffness;

    fn test_op(grid: &Grid, kron: bool) -> BlockOp<f64> {
        let classes = SizeClasses::new(&real_sizes(grid));
        let c = isotropic_stiffness(3.0, 0.3);
        let (eidx, table) = build_table(grid, &classes, |e| if e % 5 == 3 { None } else { Some((e % 2) as u32) }, |h, m| {
            if kron {
                mass_brick::<f64>(h).iter().map(|v| v * (1.0 + m as f64)).collect()
            } else {
                elastic_brick::<f64>(h, &c, true).iter().map(|v| v * (1.0 + m as f64)).collect()
            }
        });
        BlockOp { nn: grid.nn(), dr: 3, dc: 3, kron, eidx, escale: (0..grid.n_elems()).map(|e| 0.5 + 0.1 * (e % 4) as f64).collect(), table }
    }

    #[test]
    fn assembled_matrix_matches_the_matrix_free_operator() {
        let grid = Grid::new(vec![0.0, 1.0, 2.5, 3.0, 4.2], vec![0.0, 0.7, 1.4, 2.1], vec![0.0, 1.0, 3.0]).unwrap();
        for kron in [false, true] {
            let op = test_op(&grid, kron);
            let n = grid.n_nodes() * 3;
            // constrain a few entries, leave inactive ones out
            let act = active_nodes(&grid, &op.eidx);
            let free: Vec<bool> = (0..n).map(|d| act[d / 3] && d % 7 != 2).collect();
            let (map, nf) = number_free(&free);
            let a = op.assemble(&map, &map, nf, nf);
            let x: Vec<f64> = (0..n).map(|d| if free[d] { ((d * 37 % 11) as f64 - 5.0) * 0.3 } else { 0.0 }).collect();
            let y = op.apply_vec(&x);
            let xf: Vec<f64> = (0..n).filter(|d| free[*d]).map(|d| x[d]).collect();
            let yf = a.matvec(&xf);
            let mut q = 0;
            for d in 0..n {
                if free[d] {
                    assert!((y[d] - yf[q]).abs() < 1e-12 * (1.0 + y[d].abs()), "kron {kron} entry {d}: {} vs {}", y[d], yf[q]);
                    q += 1;
                }
            }
            // symmetric operator: assembled matrix is symmetric
            let t = a.transpose();
            let dif = a.add_scaled(1.0, &t, -1.0);
            assert!(dif.values.iter().all(|v| v.abs() < 1e-12));
            // diagonal
            let d = op.diagonal();
            let da = a.diagonal();
            let mut q = 0;
            for i in 0..n {
                if free[i] {
                    assert!((d[i] - da[q]).abs() < 1e-12 * (1.0 + d[i].abs()));
                    q += 1;
                }
            }
        }
    }

    #[test]
    fn scalar_operator_annihilates_constants() {
        let grid = Grid::uniform([0.0; 3], [1.0, 2.0, 1.5], [4, 3, 5]).unwrap();
        let classes = SizeClasses::new(&real_sizes(&grid));
        assert_eq!(classes.uniq[0].len(), 1);
        let (eidx, table) = build_table(&grid, &classes, |_| Some(0), |h, _| scalar_brick::<f64>(h, &[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]));
        assert_eq!(table.len(), 64);
        let op = BlockOp { nn: grid.nn(), dr: 1, dc: 1, kron: false, eidx, escale: vec![], table };
        let y = op.apply_vec(&vec![1.0; grid.n_nodes()]);
        assert!(y.iter().all(|v| v.abs() < 1e-12));
        // energy of phi = y: 2 * volume
        let phi: Vec<f64> = (0..grid.n_nodes()).map(|n| grid.node_pos(n)[1]).collect();
        let e: f64 = op.apply_vec(&phi).iter().zip(&phi).map(|(a, b)| a * b).sum();
        assert!((e - 2.0 * 3.0).abs() < 1e-10);
    }
}
