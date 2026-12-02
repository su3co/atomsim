//! The rectilinear grid: node coordinates per axis. Elements are the bricks
//! between consecutive grid lines. Nodes and elements are numbered x-major:
//! node `(i, j, k)` is `(i ny + j) nz + k`.
//!
//! Local nodes of an element are numbered by the bits of `a`: bit 0 is the
//! +x side, bit 1 the +y side, bit 2 the +z side.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Grid {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
}

impl Grid {
    pub fn new(x: Vec<f64>, y: Vec<f64>, z: Vec<f64>) -> Result<Grid> {
        for (name, v) in [("x", &x), ("y", &y), ("z", &z)] {
            if v.len() < 2 {
                bail!("grid axis {name} needs at least two grid lines");
            }
            if v.windows(2).any(|w| !(w[1] > w[0])) {
                bail!("grid axis {name} must be strictly increasing");
            }
        }
        Ok(Grid { x, y, z })
    }

    /// A uniform grid of `n` elements per axis between `min` and `max`.
    pub fn uniform(min: [f64; 3], max: [f64; 3], n: [usize; 3]) -> Result<Grid> {
        let line = |a: usize| -> Vec<f64> { (0..=n[a]).map(|i| min[a] + (max[a] - min[a]) * i as f64 / n[a] as f64).collect() };
        Grid::new(line(0), line(1), line(2))
    }

    /// Grid lines between `min` and `max` with cells no larger than `cell`,
    /// passing through every coordinate in `snap` (shape faces, layer
    /// interfaces). Snap lines closer than a twentieth of a cell are merged.
    pub fn auto(min: [f64; 3], max: [f64; 3], cell: [f64; 3], snap: &[Vec<f64>; 3]) -> Result<Grid> {
        let mut lines: [Vec<f64>; 3] = Default::default();
        for a in 0..3 {
            if !(max[a] > min[a]) || !(cell[a] > 0.0) {
                bail!("the grid needs max > min and a positive cell size on every axis");
            }
            let tol = 0.05 * cell[a];
            let mut pts = vec![min[a], max[a]];
            pts.extend(snap[a].iter().copied().filter(|p| *p > min[a] + tol && *p < max[a] - tol));
            pts.sort_by(|p, q| p.partial_cmp(q).unwrap());
            let mut keep: Vec<f64> = vec![];
            for p in pts {
                match keep.last() {
                    Some(l) if p - l < tol => {}
                    _ => keep.push(p),
                }
            }
            // the upper bound always survives the merge
            *keep.last_mut().unwrap() = max[a];
            let mut out = vec![keep[0]];
            for w in keep.windows(2) {
                let n = ((w[1] - w[0]) / cell[a] - 1e-9).ceil().max(1.0) as usize;
                for i in 1..=n {
                    out.push(if i == n { w[1] } else { w[0] + (w[1] - w[0]) * i as f64 / n as f64 });
                }
            }
            lines[a] = out;
        }
        let [x, y, z] = lines;
        Grid::new(x, y, z)
    }

    /// Nodes per axis.
    #[inline]
    pub fn nn(&self) -> [usize; 3] {
        [self.x.len(), self.y.len(), self.z.len()]
    }
    /// Elements per axis.
    #[inline]
    pub fn ne(&self) -> [usize; 3] {
        [self.x.len() - 1, self.y.len() - 1, self.z.len() - 1]
    }
    #[inline]
    pub fn n_nodes(&self) -> usize {
        self.x.len() * self.y.len() * self.z.len()
    }
    #[inline]
    pub fn n_elems(&self) -> usize {
        (self.x.len() - 1) * (self.y.len() - 1) * (self.z.len() - 1)
    }
    #[inline]
    pub fn node(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.y.len() + j) * self.z.len() + k
    }
    #[inline]
    pub fn elem(&self, i: usize, j: usize, k: usize) -> usize {
        (i * (self.y.len() - 1) + j) * (self.z.len() - 1) + k
    }
    #[inline]
    pub fn node_ijk(&self, n: usize) -> [usize; 3] {
        let (ny, nz) = (self.y.len(), self.z.len());
        [n / (ny * nz), (n / nz) % ny, n % nz]
    }
    #[inline]
    pub fn elem_ijk(&self, e: usize) -> [usize; 3] {
        let (ny, nz) = (self.y.len() - 1, self.z.len() - 1);
        [e / (ny * nz), (e / nz) % ny, e % nz]
    }
    #[inline]
    pub fn node_pos(&self, n: usize) -> [f64; 3] {
        let [i, j, k] = self.node_ijk(n);
        [self.x[i], self.y[j], self.z[k]]
    }
    /// The eight nodes of element `e` in local order.
    #[inline]
    pub fn elem_nodes(&self, e: usize) -> [usize; 8] {
        let [i, j, k] = self.elem_ijk(e);
        let mut n = [0usize; 8];
        for (a, na) in n.iter_mut().enumerate() {
            *na = self.node(i + (a & 1), j + ((a >> 1) & 1), k + ((a >> 2) & 1));
        }
        n
    }
    #[inline]
    pub fn elem_size(&self, e: usize) -> [f64; 3] {
        let [i, j, k] = self.elem_ijk(e);
        [self.x[i + 1] - self.x[i], self.y[j + 1] - self.y[j], self.z[k + 1] - self.z[k]]
    }
    #[inline]
    pub fn elem_center(&self, e: usize) -> [f64; 3] {
        let [i, j, k] = self.elem_ijk(e);
        [0.5 * (self.x[i + 1] + self.x[i]), 0.5 * (self.y[j + 1] + self.y[j]), 0.5 * (self.z[k + 1] + self.z[k])]
    }
    #[inline]
    pub fn elem_volume(&self, e: usize) -> f64 {
        let h = self.elem_size(e);
        h[0] * h[1] * h[2]
    }
    pub fn min(&self) -> [f64; 3] {
        [self.x[0], self.y[0], self.z[0]]
    }
    pub fn max(&self) -> [f64; 3] {
        [*self.x.last().unwrap(), *self.y.last().unwrap(), *self.z.last().unwrap()]
    }
    /// Smallest cell edge of the grid.
    pub fn min_cell(&self) -> f64 {
        let m = |v: &[f64]| v.windows(2).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min);
        m(&self.x).min(m(&self.y)).min(m(&self.z))
    }
    /// A length far below the smallest cell: the tolerance of selections.
    pub fn tol(&self) -> f64 {
        1e-6 * self.min_cell()
    }
    pub fn axis(&self, a: usize) -> &[f64] {
        match a {
            0 => &self.x,
            1 => &self.y,
            _ => &self.z,
        }
    }
}

/// An axis-aligned box, used to select nodes, elements and faces.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Aabb {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Aabb {
    pub fn contains(&self, p: [f64; 3], tol: f64) -> bool {
        (0..3).all(|a| p[a] >= self.min[a] - tol && p[a] <= self.max[a] + tol)
    }
    pub fn everything() -> Aabb {
        Aabb { min: [f64::NEG_INFINITY; 3], max: [f64::INFINITY; 3] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexing_round_trips() {
        let g = Grid::uniform([0.0; 3], [1.0, 2.0, 3.0], [2, 3, 4]).unwrap();
        assert_eq!(g.nn(), [3, 4, 5]);
        assert_eq!(g.n_elems(), 24);
        for n in 0..g.n_nodes() {
            let [i, j, k] = g.node_ijk(n);
            assert_eq!(g.node(i, j, k), n);
        }
        for e in 0..g.n_elems() {
            let [i, j, k] = g.elem_ijk(e);
            assert_eq!(g.elem(i, j, k), e);
            let nodes = g.elem_nodes(e);
            assert_eq!(nodes[0], g.node(i, j, k));
            assert_eq!(nodes[7], g.node(i + 1, j + 1, k + 1));
        }
    }

    #[test]
    fn auto_grid_snaps() {
        let snap = [vec![0.31], vec![], vec![0.5, 0.501]];
        let g = Grid::auto([0.0; 3], [1.0; 3], [0.1, 0.25, 0.2], &snap).unwrap();
        assert!(g.x.iter().any(|v| (v - 0.31).abs() < 1e-12));
        assert_eq!(g.y.len(), 5);
        assert!(g.z.iter().any(|v| (v - 0.5).abs() < 1e-12));
        assert!(g.z.windows(2).all(|w| w[1] - w[0] > 0.01));
        assert!(g.x.windows(2).all(|w| w[1] - w[0] <= 0.1 + 1e-12));
    }
}
