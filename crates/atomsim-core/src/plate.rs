//! Plates: thin layered plates, membranes and flat shells on a rectangular
//! grid of the plane. A diaphragm two hundred times wider than thick, a
//! stack of films with their residual stresses, a bimorph that curls: the
//! mid-surface carries what a solid mesh needs many cells through the
//! thickness for.
//!
//! Each node has six unknowns: the in-plane displacements `u`, `v`, the
//! deflection `w`, its slopes `w_x`, `w_y` and its twist `w_xy`. The
//! deflection is bicubic (the conforming rectangle of Bogner, Fox and
//! Schmit), the in-plane displacements bilinear. The layers enter through
//! the stiffness matrices of lamination theory: `A` (stretching), `D`
//! (bending) and `B` (their coupling in a stack that is not symmetric),
//! with the force and moment resultants of residual stress and of a
//! temperature rise. The membrane forces of a first solve stiffen (tension)
//! or soften (compression) the plate in the modes and decide its buckling.

use crate::linsolve::Direct;
use crate::material::{Material, library};
use crate::sparse::Csr;
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One layer of the stack, from the bottom up.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Layer {
    pub material: String,
    pub thickness: f64,
    /// Where the layer is present: rectangles `[[x0, y0], [x1, y1]]`. Empty:
    /// everywhere. Layers above rest on what is there.
    #[serde(default)]
    pub regions: Vec<[[f64; 2]; 2]>,
}

/// Unknowns held on the nodes of a rectangle of the plane: letters of `uvw`
/// and `abc` (the slopes `w_x`, `w_y` and the twist `w_xy`). A clamped edge
/// is `"uvwabc"`; an edge along y that is simply supported `"wb"`, one
/// along x `"wa"`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlateSupport {
    pub region: [[f64; 2]; 2],
    pub dofs: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PlateLoad {
    /// Pressure (Pa) on the cells of a rectangle (everywhere without one),
    /// pushing towards +z.
    Pressure {
        #[serde(default)]
        region: Option<[[f64; 2]; 2]>,
        pressure: f64,
    },
    /// A force (N) on the node nearest to a point: in-plane and normal.
    Force { at: [f64; 2], force: [f64; 3] },
    /// A force per length (N/m) on the nodes of an edge (a line of the grid).
    Edge { region: [[f64; 2]; 2], force: [f64; 3] },
    /// A temperature rise (K) of the whole stack.
    Thermal { delta_t: f64 },
    /// The residual stresses of the layers.
    ResidualStress,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlateSpec {
    /// Grid lines along x and y (m).
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub layers: Vec<Layer>,
    /// Rectangles cut out of the plate (holes, the space around a shape).
    #[serde(default)]
    pub holes: Vec<[[f64; 2]; 2]>,
    #[serde(default)]
    pub supports: Vec<PlateSupport>,
    #[serde(default)]
    pub materials: BTreeMap<String, Material>,
}

/// Stiffnesses and resultants of a stack about the reference plane.
#[derive(Clone, Debug, Default, PartialEq)]
struct Stack {
    a: [[f64; 3]; 3],
    b: [[f64; 3]; 3],
    d: [[f64; 3]; 3],
    /// Mass per area.
    mass: f64,
    /// Force and moment resultants per kelvin.
    nt: [f64; 3],
    mt: [f64; 3],
    /// Force and moment resultants of the residual stresses.
    n0: [f64; 3],
    m0: [f64; 3],
    thickness: f64,
}

fn inside(r: &[[f64; 2]; 2], p: [f64; 2], tol: f64) -> bool {
    p[0] >= r[0][0].min(r[1][0]) - tol && p[0] <= r[0][0].max(r[1][0]) + tol && p[1] >= r[0][1].min(r[1][1]) - tol && p[1] <= r[0][1].max(r[1][1]) + tol
}

/// The four cubics of Hermite on an interval of length `l` at `s` in 0..1
/// (value and slope at each end), with their first and second derivatives.
fn hermite(s: f64, l: f64) -> ([f64; 4], [f64; 4], [f64; 4]) {
    (
        [1.0 - 3.0 * s * s + 2.0 * s * s * s, l * (s - 2.0 * s * s + s * s * s), 3.0 * s * s - 2.0 * s * s * s, l * (s * s * s - s * s)],
        [(-6.0 * s + 6.0 * s * s) / l, 1.0 - 4.0 * s + 3.0 * s * s, (6.0 * s - 6.0 * s * s) / l, 3.0 * s * s - 2.0 * s],
        [(-6.0 + 12.0 * s) / (l * l), (-4.0 + 6.0 * s) / l, (6.0 - 12.0 * s) / (l * l), (6.0 * s - 2.0) / l],
    )
}

/// Gauss points and weights on 0..1.
const GAUSS4: [(f64, f64); 4] = [(0.069_431_844_202_973_71, 0.173_927_422_568_726_93), (0.330_009_478_207_571_87, 0.326_072_577_431_273_07), (0.669_990_521_792_428_1, 0.326_072_577_431_273_07), (0.930_568_155_797_026_3, 0.173_927_422_568_726_93)];

/// The matrices of one rectangle `a` x `b` with a stack: stiffness and mass
/// (24 x 24, node order (0,0), (1,0), (0,1), (1,1), six unknowns each).
struct Rect {
    k: Vec<f64>,
    m: Vec<f64>,
    /// `int B^T` for unit force and moment resultants: the load of an
    /// eigen-stress (24 x 6: three forces, three moments).
    load: Vec<f64>,
    /// Pressure load.
    pressure: [f64; 24],
    /// Strain and curvature at the centre per unknown (6 x 24).
    centre: Vec<f64>,
    /// `int w_i w_j` over the area for the slopes: geometric stiffness per unit `Nx`, `Ny`, `Nxy` (3 x 24 x 24).
    geometric: Vec<f64>,
}

fn rect(a: f64, b: f64, st: &Stack) -> Rect {
    let mut k = vec![0.0; 576];
    let mut m = vec![0.0; 576];
    let mut load = vec![0.0; 24 * 6];
    let mut pressure = [0.0; 24];
    let mut geometric = vec![0.0; 3 * 576];
    // rows of the generalised strain (e_x, e_y, g_xy, k_x, k_y, k_xy) per unknown at a point
    let strain = |sx: f64, sy: f64| -> ([[f64; 24]; 6], [f64; 24], [[f64; 24]; 2], [[f64; 24]; 2]) {
        let (hx, dhx, ddhx) = hermite(sx, a);
        let (hy, dhy, ddhy) = hermite(sy, b);
        let mut e = [[0.0; 24]; 6];
        let mut w = [0.0; 24];
        let mut slope = [[0.0; 24]; 2];
        let mut inplane = [[0.0; 24]; 2];
        for node in 0..4 {
            let (i, j) = (node % 2, node / 2);
            // bilinear in-plane functions and their gradients
            let (nx, ny) = (if i == 0 { 1.0 - sx } else { sx }, if j == 0 { 1.0 - sy } else { sy });
            let (dnx, dny) = (if i == 0 { -1.0 / a } else { 1.0 / a }, if j == 0 { -1.0 / b } else { 1.0 / b });
            let q = 6 * node;
            e[0][q] = dnx * ny;
            e[1][q + 1] = nx * dny;
            e[2][q] = nx * dny;
            e[2][q + 1] = dnx * ny;
            inplane[0][q] = nx * ny;
            inplane[1][q + 1] = nx * ny;
            // deflection: value, x-slope, y-slope, twist
            for (c, (px, py)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                let (fx, fy) = (2 * i + px, 2 * j + py);
                w[q + 2 + c] = hx[fx] * hy[fy];
                slope[0][q + 2 + c] = dhx[fx] * hy[fy];
                slope[1][q + 2 + c] = hx[fx] * dhy[fy];
                // curvatures: -w_xx, -w_yy, -2 w_xy
                e[3][q + 2 + c] = -ddhx[fx] * hy[fy];
                e[4][q + 2 + c] = -hx[fx] * ddhy[fy];
                e[5][q + 2 + c] = -2.0 * dhx[fx] * dhy[fy];
            }
        }
        (e, w, slope, inplane)
    };
    for (sx, wx) in GAUSS4 {
        for (sy, wy) in GAUSS4 {
            let weight = wx * wy * a * b;
            let (e, w, slope, inplane) = strain(sx, sy);
            // generalised stress per unknown: [A B; B D] e
            let mut s = [[0.0; 24]; 6];
            for q in 0..24 {
                for r in 0..3 {
                    for c in 0..3 {
                        s[r][q] += st.a[r][c] * e[c][q] + st.b[r][c] * e[3 + c][q];
                        s[3 + r][q] += st.b[r][c] * e[c][q] + st.d[r][c] * e[3 + c][q];
                    }
                }
            }
            for p in 0..24 {
                for q in 0..24 {
                    let mut v = 0.0;
                    for r in 0..6 {
                        v += e[r][p] * s[r][q];
                    }
                    k[p * 24 + q] += weight * v;
                    m[p * 24 + q] += weight * st.mass * (w[p] * w[q] + inplane[0][p] * inplane[0][q] + inplane[1][p] * inplane[1][q]);
                    geometric[p * 24 + q] += weight * slope[0][p] * slope[0][q];
                    geometric[576 + p * 24 + q] += weight * slope[1][p] * slope[1][q];
                    geometric[1152 + p * 24 + q] += weight * (slope[0][p] * slope[1][q] + slope[1][p] * slope[0][q]);
                }
                for r in 0..6 {
                    load[p * 6 + r] += weight * e[r][p];
                }
                pressure[p] += weight * w[p];
            }
        }
    }
    let (e, _, _, _) = strain(0.5, 0.5);
    let centre = (0..6 * 24).map(|q| e[q / 24][q % 24]).collect();
    Rect { k, m, load, pressure, centre, geometric }
}

/// A plate ready to solve.
pub struct Plate {
    pub spec: PlateSpec,
    /// Cells per axis.
    ne: [usize; 2],
    /// Stack of each cell (index into `stacks`), or none.
    cell: Vec<Option<usize>>,
    stacks: Vec<Stack>,
    /// Element matrices by (stack, size class).
    rects: Vec<Rect>,
    rect_of: Vec<usize>,
    map: Vec<i32>,
    n: usize,
    k: Csr<f64>,
    m: Csr<f64>,
}

pub struct PlateStatic {
    /// Six unknowns per node (`u, v, w, w_x, w_y, w_xy`), nodes in x-major order.
    pub u: Vec<f64>,
    /// Force resultants per cell (`Nx, Ny, Nxy`, N/m) and moments (`Mx, My, Mxy`, N).
    pub forces: Vec<[f64; 3]>,
    pub moments: Vec<[f64; 3]>,
}

impl Plate {
    pub fn new(spec: &PlateSpec) -> Result<Plate> {
        let (nx, ny) = (spec.x.len(), spec.y.len());
        if nx < 2 || ny < 2 || spec.x.windows(2).any(|w| w[1] <= w[0]) || spec.y.windows(2).any(|w| w[1] <= w[0]) {
            bail!("a plate needs rising grid lines along x and y, two or more each");
        }
        if spec.layers.is_empty() || spec.layers.iter().any(|l| !(l.thickness > 0.0)) {
            bail!("a plate needs layers with a thickness");
        }
        let ne = [nx - 1, ny - 1];
        let tol = 1e-9 * (spec.x[nx - 1] - spec.x[0]).max(spec.y[ny - 1] - spec.y[0]);
        let materials: Vec<Material> = spec
            .layers
            .iter()
            .map(|l| match spec.materials.get(&l.material) {
                Some(m) => Ok(m.clone()),
                None => library(&l.material).ok_or_else(|| anyhow!("unknown material {:?}", l.material)),
            })
            .collect::<Result<_>>()?;
        // plane-stress stiffness of each layer (xx, yy, xy), with z as the direction of no stress
        let reduced: Vec<[[f64; 3]; 3]> = materials
            .iter()
            .map(|m| {
                let c = m.stiffness.as_ref().ok_or_else(|| anyhow!("material {:?} is not a solid", m.name))?;
                let idx = [0, 1, 5];
                Ok(std::array::from_fn(|i| std::array::from_fn(|j| c[idx[i]][idx[j]] - c[idx[i]][2] * c[2][idx[j]] / c[2][2])))
            })
            .collect::<Result<_>>()?;
        // the reference plane: the neutral plane of the full stack
        let full: f64 = spec.layers.iter().map(|l| l.thickness).sum();
        let neutral = {
            let (mut top, mut stiff, mut z) = (0.0, 0.0, 0.0);
            for (l, q) in spec.layers.iter().zip(&reduced) {
                top += q[0][0] * l.thickness * (z + 0.5 * l.thickness);
                stiff += q[0][0] * l.thickness;
                z += l.thickness;
            }
            top / stiff
        };
        // the stack of each cell: the layers present at its centre
        let mut stacks: Vec<(Vec<usize>, Stack)> = vec![];
        let mut cell = vec![None; ne[0] * ne[1]];
        for i in 0..ne[0] {
            for j in 0..ne[1] {
                let c = [0.5 * (spec.x[i] + spec.x[i + 1]), 0.5 * (spec.y[j] + spec.y[j + 1])];
                if spec.holes.iter().any(|h| inside(h, c, 0.0)) {
                    continue;
                }
                let present: Vec<usize> = (0..spec.layers.len()).filter(|l| spec.layers[*l].regions.is_empty() || spec.layers[*l].regions.iter().any(|r| inside(r, c, 0.0))).collect();
                if present.is_empty() {
                    continue;
                }
                let at = match stacks.iter().position(|(p, _)| *p == present) {
                    Some(at) => at,
                    None => {
                        let mut st = Stack::default();
                        let mut z = -neutral;
                        for &l in &present {
                            let (t, q, mat) = (spec.layers[l].thickness, &reduced[l], &materials[l]);
                            let (z0, z1) = (z, z + t);
                            let alpha = [mat.expansion[0], mat.expansion[1], 0.0];
                            let s0 = [mat.residual_stress[0], mat.residual_stress[1], mat.residual_stress[5]];
                            for r in 0..3 {
                                for cc in 0..3 {
                                    st.a[r][cc] += q[r][cc] * t;
                                    st.b[r][cc] += q[r][cc] * (z1 * z1 - z0 * z0) / 2.0;
                                    st.d[r][cc] += q[r][cc] * (z1.powi(3) - z0.powi(3)) / 3.0;
                                    st.nt[r] += q[r][cc] * alpha[cc] * t;
                                    st.mt[r] += q[r][cc] * alpha[cc] * (z1 * z1 - z0 * z0) / 2.0;
                                }
                                st.n0[r] += s0[r] * t;
                                st.m0[r] += s0[r] * (z1 * z1 - z0 * z0) / 2.0;
                            }
                            st.mass += mat.density * t;
                            st.thickness += t;
                            z = z1;
                        }
                        stacks.push((present, st));
                        stacks.len() - 1
                    }
                };
                cell[i * ne[1] + j] = Some(at);
            }
        }
        if cell.iter().all(|c| c.is_none()) {
            bail!("the plate is empty: the holes take all of it");
        }
        let _ = full;
        // element matrices by stack and size
        let mut rects = vec![];
        let mut key: Vec<(usize, u64, u64)> = vec![];
        let mut rect_of = vec![usize::MAX; ne[0] * ne[1]];
        for i in 0..ne[0] {
            for j in 0..ne[1] {
                if let Some(st) = cell[i * ne[1] + j] {
                    let (a, b) = (spec.x[i + 1] - spec.x[i], spec.y[j + 1] - spec.y[j]);
                    let kk = (st, (a / tol.max(1e-300)).round() as u64, (b / tol.max(1e-300)).round() as u64);
                    rect_of[i * ne[1] + j] = match key.iter().position(|q| *q == kk) {
                        Some(at) => at,
                        None => {
                            key.push(kk);
                            rects.push(rect(a, b, &stacks[st].1));
                            rects.len() - 1
                        }
                    };
                }
            }
        }
        // unknowns: the nodes of present cells, less the supports
        let mut free = vec![false; 6 * nx * ny];
        for i in 0..ne[0] {
            for j in 0..ne[1] {
                if cell[i * ne[1] + j].is_some() {
                    for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        for d in 0..6 {
                            free[6 * ((i + di) * ny + j + dj) + d] = true;
                        }
                    }
                }
            }
        }
        for s in &spec.supports {
            let mut any = false;
            for i in 0..nx {
                for j in 0..ny {
                    if inside(&s.region, [spec.x[i], spec.y[j]], tol) && free[6 * (i * ny + j)..6 * (i * ny + j) + 6].iter().any(|f| *f) || inside(&s.region, [spec.x[i], spec.y[j]], tol) && s.dofs.is_empty() {
                        for c in s.dofs.chars() {
                            let d = "uvwabc".find(c).ok_or_else(|| anyhow!("unknowns of a plate are named by letters of uvwabc, not {c:?}"))?;
                            free[6 * (i * ny + j) + d] = false;
                        }
                        any = true;
                    }
                }
            }
            if !any {
                bail!("a support of the plate selects no node");
            }
        }
        let mut n = 0i32;
        let map: Vec<i32> = free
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
        let n = n as usize;
        if n == 0 {
            bail!("every unknown of the plate is held");
        }
        let mut plate = Plate { spec: spec.clone(), ne, cell, stacks: stacks.into_iter().map(|(_, s)| s).collect(), rects, rect_of, map, n, k: Csr::zeros(0, 0), m: Csr::zeros(0, 0) };
        plate.k = plate.assemble(&|r| &r.k[..], &|_| 1.0);
        plate.m = plate.assemble(&|r| &r.m[..], &|_| 1.0);
        Ok(plate)
    }

    /// The 24 unknowns of a cell (lattice indices).
    fn dofs(&self, i: usize, j: usize) -> [usize; 24] {
        let ny = self.spec.y.len();
        let nodes = [i * ny + j, (i + 1) * ny + j, i * ny + j + 1, (i + 1) * ny + j + 1];
        std::array::from_fn(|q| 6 * nodes[q / 6] + q % 6)
    }

    fn assemble(&self, pick: &dyn Fn(&Rect) -> &[f64], scale: &dyn Fn(usize) -> f64) -> Csr<f64> {
        let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
        for i in 0..self.ne[0] {
            for j in 0..self.ne[1] {
                let e = i * self.ne[1] + j;
                if self.cell[e].is_none() {
                    continue;
                }
                let mat = pick(&self.rects[self.rect_of[e]]);
                let (dofs, s) = (self.dofs(i, j), scale(e));
                if s == 0.0 {
                    continue;
                }
                for p in 0..24 {
                    if self.map[dofs[p]] < 0 {
                        continue;
                    }
                    for q in 0..24 {
                        if self.map[dofs[q]] >= 0 && mat[p * 24 + q] != 0.0 {
                            rows.push(self.map[dofs[p]] as usize);
                            cols.push(self.map[dofs[q]] as usize);
                            vals.push(s * mat[p * 24 + q]);
                        }
                    }
                }
            }
        }
        Csr::from_triplets(self.n, self.n, &rows, &cols, &vals)
    }

    pub fn unknowns(&self) -> usize {
        self.n
    }

    /// Mass of the plate (kg).
    pub fn mass(&self) -> f64 {
        let mut total = 0.0;
        for i in 0..self.ne[0] {
            for j in 0..self.ne[1] {
                if let Some(s) = self.cell[i * self.ne[1] + j] {
                    total += self.stacks[s].mass * (self.spec.x[i + 1] - self.spec.x[i]) * (self.spec.y[j + 1] - self.spec.y[j]);
                }
            }
        }
        total
    }

    /// Forces on every unknown from a list of loads; also the temperature
    /// rise and whether the residual stresses are among them.
    pub fn load_vector(&self, loads: &[PlateLoad]) -> Result<(Vec<f64>, f64, bool)> {
        let (nx, ny) = (self.spec.x.len(), self.spec.y.len());
        let mut f = vec![0.0; 6 * nx * ny];
        let (mut rise, mut residual) = (0.0, false);
        let tol = 1e-9 * (self.spec.x[nx - 1] - self.spec.x[0]).max(self.spec.y[ny - 1] - self.spec.y[0]);
        for load in loads {
            match load {
                PlateLoad::Pressure { region, pressure } => {
                    let mut any = false;
                    for i in 0..self.ne[0] {
                        for j in 0..self.ne[1] {
                            let e = i * self.ne[1] + j;
                            let c = [0.5 * (self.spec.x[i] + self.spec.x[i + 1]), 0.5 * (self.spec.y[j] + self.spec.y[j + 1])];
                            if self.cell[e].is_none() || region.as_ref().is_some_and(|r| !inside(r, c, 0.0)) {
                                continue;
                            }
                            any = true;
                            let dofs = self.dofs(i, j);
                            for p in 0..24 {
                                f[dofs[p]] += pressure * self.rects[self.rect_of[e]].pressure[p];
                            }
                        }
                    }
                    if !any {
                        bail!("a pressure on the plate finds no cell in its region");
                    }
                }
                PlateLoad::Force { at, force } => {
                    let mut best = (f64::INFINITY, 0);
                    for i in 0..nx {
                        for j in 0..ny {
                            let d = (self.spec.x[i] - at[0]).powi(2) + (self.spec.y[j] - at[1]).powi(2);
                            if d < best.0 && self.map[6 * (i * ny + j) + 2] >= 0 {
                                best = (d, i * ny + j);
                            }
                        }
                    }
                    for c in 0..3 {
                        f[6 * best.1 + c] += force[c];
                    }
                }
                PlateLoad::Edge { region, force } => {
                    // each node of the edge takes the length of edge around it
                    let mut any = false;
                    for i in 0..nx {
                        for j in 0..ny {
                            if !inside(region, [self.spec.x[i], self.spec.y[j]], tol) {
                                continue;
                            }
                            let along_x = (region[0][1] - region[1][1]).abs() <= tol;
                            let lines = if along_x { &self.spec.x } else { &self.spec.y };
                            let k = if along_x { i } else { j };
                            let within = |q: usize| inside(region, if along_x { [lines[q], self.spec.y[j]] } else { [self.spec.x[i], lines[q]] }, tol);
                            let mut share = 0.0;
                            if k > 0 && within(k - 1) {
                                share += 0.5 * (lines[k] - lines[k - 1]);
                            }
                            if k + 1 < lines.len() && within(k + 1) {
                                share += 0.5 * (lines[k + 1] - lines[k]);
                            }
                            for c in 0..3 {
                                f[6 * (i * ny + j) + c] += force[c] * share;
                            }
                            any = true;
                        }
                    }
                    if !any {
                        bail!("an edge load on the plate selects no node");
                    }
                }
                PlateLoad::Thermal { delta_t } => rise += delta_t,
                PlateLoad::ResidualStress => residual = true,
            }
        }
        if rise != 0.0 || residual {
            for i in 0..self.ne[0] {
                for j in 0..self.ne[1] {
                    let e = i * self.ne[1] + j;
                    let Some(s) = self.cell[e] else { continue };
                    let st = &self.stacks[s];
                    // a stress that is there without strain loads the plate with minus its resultants; the
                    // stress that a free expansion would relieve, with plus
                    let res: [f64; 6] = std::array::from_fn(|r| {
                        let (t, zero) = if r < 3 { (st.nt[r], st.n0[r]) } else { (st.mt[r - 3], st.m0[r - 3]) };
                        t * rise - if residual { zero } else { 0.0 }
                    });
                    let dofs = self.dofs(i, j);
                    let load = &self.rects[self.rect_of[e]].load;
                    for p in 0..24 {
                        for r in 0..6 {
                            f[dofs[p]] += load[p * 6 + r] * res[r];
                        }
                    }
                }
            }
        }
        Ok((f, rise, residual))
    }

    fn gather(&self, f: &[f64]) -> Vec<f64> {
        (0..f.len()).filter(|d| self.map[*d] >= 0).map(|d| f[d]).collect()
    }

    fn scatter(&self, x: &[f64]) -> Vec<f64> {
        self.map.iter().map(|m| if *m >= 0 { x[*m as usize] } else { 0.0 }).collect()
    }

    pub fn solve_static(&self, loads: &[PlateLoad]) -> Result<PlateStatic> {
        self.solve_increment(loads, &self.k)
    }

    /// Displacement and resultants due to additional loads about an in-plane preload.
    pub fn static_about(&self, loads: &[PlateLoad], preload: &[PlateLoad]) -> Result<PlateStatic> {
        if preload.is_empty() {
            return self.solve_static(loads);
        }
        let pre = self.solve_static(preload)?;
        let stiffness = self.k.add_scaled(1.0, &self.geometric(&pre.forces), 1.0);
        self.solve_increment(loads, &stiffness)
    }

    fn solve_increment(&self, loads: &[PlateLoad], stiffness: &Csr<f64>) -> Result<PlateStatic> {
        let (f, rise, residual) = self.load_vector(loads)?;
        let x = Direct::spd_or_lu(stiffness).map_err(|e| anyhow!("failed to factor the supported plate stiffness ({e})"))?.solve(&self.gather(&f));
        let u = self.scatter(&x);
        let (forces, moments) = self.resultants(&u, rise, residual);
        Ok(PlateStatic { u, forces, moments })
    }

    /// Force and moment resultants at the centre of each cell.
    fn resultants(&self, u: &[f64], rise: f64, residual: bool) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
        let n = self.ne[0] * self.ne[1];
        let (mut forces, mut moments) = (vec![[0.0; 3]; n], vec![[0.0; 3]; n]);
        for i in 0..self.ne[0] {
            for j in 0..self.ne[1] {
                let e = i * self.ne[1] + j;
                let Some(s) = self.cell[e] else { continue };
                let st = &self.stacks[s];
                let dofs = self.dofs(i, j);
                let centre = &self.rects[self.rect_of[e]].centre;
                let strain: [f64; 6] = std::array::from_fn(|r| (0..24).map(|q| centre[r * 24 + q] * u[dofs[q]]).sum());
                for r in 0..3 {
                    for c in 0..3 {
                        forces[e][r] += st.a[r][c] * strain[c] + st.b[r][c] * strain[3 + c];
                        moments[e][r] += st.b[r][c] * strain[c] + st.d[r][c] * strain[3 + c];
                    }
                    forces[e][r] += -st.nt[r] * rise + if residual { st.n0[r] } else { 0.0 };
                    moments[e][r] += -st.mt[r] * rise + if residual { st.m0[r] } else { 0.0 };
                }
            }
        }
        (forces, moments)
    }

    /// The stiffness that the membrane forces `forces` (per cell) give the
    /// deflection: positive for tension.
    fn geometric(&self, forces: &[[f64; 3]]) -> Csr<f64> {
        let mut out = Csr::zeros(self.n, self.n);
        for c in 0..3 {
            let part = self.assemble(&|r| &r.geometric[c * 576..(c + 1) * 576], &|e| forces[e][c]);
            out = out.add_scaled(1.0, &part, 1.0);
        }
        out
    }

    /// Eigenfrequencies (Hz) and shapes (all unknowns, unit modal mass);
    /// with `forces`, under those membrane forces.
    pub fn modal(&self, nev: usize, forces: Option<&[[f64; 3]]>) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let k = match forces {
            Some(f) => self.k.add_scaled(1.0, &self.geometric(f), 1.0),
            None => self.k.clone(),
        };
        let (dk, dm) = (k.diagonal(), self.m.diagonal());
        let top = dk.iter().zip(&dm).filter(|(_, b)| **b > 0.0).map(|(a, b)| a / b).fold(0.0f64, f64::max);
        let sigma = -1e-8 * top;
        let fact = Direct::spd_or_lu(&k.add_scaled(1.0, &self.m, -sigma))?;
        let m = &self.m;
        let r = crate::eigen::lanczos(self.n, sigma, &mut |b| fact.solve(b), &mut |x| m.matvec(x), &crate::eigen::EigOptions { nev: nev.min(self.n), ..Default::default() })?;
        let mut order: Vec<usize> = (0..r.values.len()).collect();
        order.sort_by(|a, b| r.values[*a].total_cmp(&r.values[*b]));
        Ok((order.iter().map(|i| r.values[*i].max(0.0).sqrt() / (2.0 * std::f64::consts::PI)).collect(), order.iter().map(|i| self.scatter(&r.vectors[*i])).collect()))
    }

    /// Buckling under the membrane forces `forces`: the factors on them at
    /// which the plate gives way, the smallest first, with the shapes.
    pub fn buckling(&self, nev: usize, forces: &[[f64; 3]]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let b = self.geometric(forces).scaled(-1.0);
        let fact = Direct::spd_or_lu(&self.k)?;
        let m = (2 * nev + 4).min(self.n);
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut x: Vec<Vec<f64>> = (0..m)
            .map(|_| {
                (0..self.n)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                    })
                    .collect()
            })
            .collect();
        let mut values = vec![0.0; m];
        for sweep in 0..300 {
            let y: Vec<Vec<f64>> = x.iter().map(|v| fact.solve(&b.matvec(v))).collect();
            let ky: Vec<Vec<f64>> = y.iter().map(|v| self.k.matvec(v)).collect();
            let by: Vec<Vec<f64>> = y.iter().map(|v| b.matvec(v)).collect();
            let small = |a: &[Vec<f64>]| -> Vec<f64> { (0..m * m).map(|q| crate::sparse::dot(&y[q / m], &a[q % m])).collect() };
            let (mu, vecs) = crate::frame::symmetric_pencil(&small(&by), &small(&ky), m)?;
            x = (0..m).map(|c| (0..self.n).map(|i| (0..m).map(|j| vecs[j * m + c] * y[j][i]).sum()).collect()).collect();
            let moved = mu.iter().zip(&values).take(nev).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            values = mu;
            if sweep > 2 && moved <= 1e-11 * values[0].abs().max(1e-300) {
                break;
            }
        }
        let (mut out, mut shapes) = (vec![], vec![]);
        for (c, mu) in values.iter().enumerate().take(nev) {
            if *mu <= 1e-12 * values[0].abs() {
                break;
            }
            out.push(1.0 / mu);
            shapes.push(self.scatter(&x[c]));
        }
        if out.is_empty() {
            bail!("the loads put no part of the plate into compression: nothing buckles");
        }
        Ok((out, shapes))
    }

    /// Bending stiffness `D11` and total thickness of the stack of the
    /// first cell: for reference.
    pub fn stack_summary(&self) -> (f64, f64, f64) {
        let s = &self.stacks[0];
        (s.d[0][0], s.thickness, s.mass)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const PI: f64 = std::f64::consts::PI;

    fn lines(l: f64, n: usize) -> Vec<f64> {
        (0..=n).map(|i| l * i as f64 / n as f64).collect()
    }

    fn square(a: f64, n: usize, t: f64, nu: f64, edges: &str) -> PlateSpec {
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), Material::isotropic("m", 160e9, nu, 2320.0));
        let supports = match edges {
            "clamped" => vec![[[0.0, 0.0], [0.0, a]], [[a, 0.0], [a, a]], [[0.0, 0.0], [a, 0.0]], [[0.0, a], [a, a]]].into_iter().map(|r| PlateSupport { region: r, dofs: "uvwabc".into() }).collect(),
            // simply supported: the deflection and its slope along the edge
            _ => vec![
                PlateSupport { region: [[0.0, 0.0], [0.0, a]], dofs: "uvwb".into() },
                PlateSupport { region: [[a, 0.0], [a, a]], dofs: "uvwb".into() },
                PlateSupport { region: [[0.0, 0.0], [a, 0.0]], dofs: "uvwa".into() },
                PlateSupport { region: [[0.0, a], [a, a]], dofs: "uvwa".into() },
            ],
        };
        PlateSpec { x: lines(a, n), y: lines(a, n), layers: vec![Layer { material: "m".into(), thickness: t, regions: vec![] }], holes: vec![], supports, materials }
    }

    #[test]
    fn a_square_plate_under_pressure() {
        let (a, t, nu, n) = (200e-6, 2e-6, 0.3, 8);
        let d = 160e9 * t * t * t / (12.0 * (1.0 - nu * nu));
        let q = 1e3;
        let centre = 6 * ((n / 2) * (n + 1) + n / 2) + 2;
        // simply supported: 0.0040624 q a^4 / D; clamped: 0.0012653 q a^4 / D (Timoshenko and Woinowsky-Krieger)
        for (edges, coefficient) in [("supported", 0.004_062_35), ("clamped", 0.001_265_3)] {
            let plate = Plate::new(&square(a, n, t, nu, edges)).unwrap();
            let r = plate.solve_static(&[PlateLoad::Pressure { region: None, pressure: q }]).unwrap();
            let want = coefficient * q * a.powi(4) / d;
            assert!((r.u[centre] - want).abs() < 1e-3 * want, "{edges}: {} vs {want}", r.u[centre]);
            // the moment at the centre of the supported plate is 0.0479 q a^2; the four cells around the centre
            // report theirs half a cell away from it, a few percent lower
            if edges == "supported" {
                let e = (n / 2) * n + n / 2;
                let mid = 0.25 * (r.moments[e][0] + r.moments[e - 1][0] + r.moments[e - n][0] + r.moments[e - n - 1][0]);
                assert!(mid < 0.0479 * q * a * a && mid > 0.95 * 0.0479 * q * a * a, "{mid} vs {}", 0.0479 * q * a * a);
            }
            assert!((plate.stack_summary().0 - d).abs() < 1e-9 * d && (plate.mass() - 2320.0 * t * a * a).abs() < 1e-9 * plate.mass());
        }
    }

    #[test]
    fn modes_of_a_plate_and_of_a_membrane() {
        // simply supported: f = pi / 2 sqrt(D / m) (i^2 + j^2) / a^2; with a tension T in the plane the square of
        // each rises by T (i^2 + j^2) pi^2 / (a^2 m) / (2 pi)^2: plate and membrane in one formula
        let (a, t, nu) = (200e-6, 1e-6, 0.25);
        let plate = Plate::new(&square(a, 8, t, nu, "supported")).unwrap();
        let (d, _, mass) = plate.stack_summary();
        let (freqs, _) = plate.modal(3, None).unwrap();
        let base = PI / 2.0 * (d / mass).sqrt() / (a * a);
        for (f, k) in freqs.iter().zip([2.0, 5.0, 5.0]) {
            assert!((f - k * base).abs() < 2e-4 * k * base, "{f} vs {}", k * base);
        }
        // a residual tension of 100 MPa: the membrane takes over
        let mut spec = square(a, 8, t, nu, "supported");
        spec.materials.get_mut("m").unwrap().residual_stress = [100e6, 100e6, 0.0, 0.0, 0.0, 0.0];
        let plate = Plate::new(&spec).unwrap();
        let pre = plate.solve_static(&[PlateLoad::ResidualStress]).unwrap();
        let tension = 100e6 * t;
        assert!(pre.forces.iter().all(|n| (n[0] - tension).abs() < 1e-6 * tension && (n[1] - tension).abs() < 1e-6 * tension && n[2].abs() < 1e-6 * tension), "{:?}", pre.forces[0]);
        let (tight, _) = plate.modal(1, Some(&pre.forces)).unwrap();
        let want = ((2.0 * base).powi(2) + 2.0 * tension / (4.0 * a * a * mass)).sqrt();
        assert!((tight[0] - want).abs() < 2e-4 * want, "{} vs {want}", tight[0]);
        // (the membrane alone would ring at sqrt(T / m) / (a sqrt(2)): nine tenths of this)
        assert!((tension / mass).sqrt() / (a * 2f64.sqrt()) > 0.9 * want);
    }

    #[test]
    fn static_pressure_on_a_tensioned_strip() {
        let (length, t, nu, sigma, p) = (100e-6, 1e-6, 0.25, 20e6, 10.0);
        let n = 16;
        let mut spec = square(length, n, t, nu, "clamped");
        // Cylindrical bending: suppress transverse slope and twist at the free sides.
        for edge in &mut spec.supports {
            if edge.region[0][1] == edge.region[1][1] { edge.dofs = "uvbc".into(); }
        }
        spec.materials.get_mut("m").unwrap().residual_stress = [sigma, 0., 0., 0., 0., 0.];
        let plate = Plate::new(&spec).unwrap();
        let result = plate.static_about(&[PlateLoad::Pressure { region: None, pressure: p }], &[PlateLoad::ResidualStress]).unwrap();
        let half = length / 2.0;
        let tension = sigma * t;
        let wave = (tension / plate.stack_summary().0).sqrt();
        let centre = p / tension * (half.powi(2)/2.0 - half/wave * (wave*half/2.0).tanh());
        assert!((result.u[6*((n/2)*(n+1)+n/2)+2]/centre - 1.0).abs() < 0.002);
    }

    #[test]
    fn a_plate_buckles() {
        // simply supported, pushed along x on two edges: N = 4 pi^2 D / a^2
        let (a, t, nu, n) = (200e-6, 2e-6, 0.3, 8);
        let mut spec = square(a, n, t, nu, "supported");
        // in the plane the plate is only held against drifting: x at one edge, y at one edge
        spec.supports = vec![
            PlateSupport { region: [[0.0, 0.0], [0.0, a]], dofs: "uwb".into() },
            PlateSupport { region: [[a, 0.0], [a, a]], dofs: "wb".into() },
            PlateSupport { region: [[0.0, 0.0], [a, 0.0]], dofs: "vwa".into() },
            PlateSupport { region: [[0.0, a], [a, a]], dofs: "wa".into() },
        ];
        let plate = Plate::new(&spec).unwrap();
        let push = plate.solve_static(&[PlateLoad::Edge { region: [[a, 0.0], [a, a]], force: [-1.0, 0.0, 0.0] }]).unwrap();
        assert!(push.forces.iter().all(|f| (f[0] + 1.0).abs() < 1e-9 && f[1].abs() < 1e-9), "{:?}", push.forces[3]);
        let (factors, _) = plate.buckling(1, &push.forces).unwrap();
        let d = plate.stack_summary().0;
        let want = 4.0 * PI * PI * d / (a * a);
        assert!((factors[0] - want).abs() < 1e-3 * want, "{} vs {want}", factors[0]);
    }

    #[test]
    fn a_bimorph_curls() {
        // two layers with different expansion, free: Timoshenko's bimetal curvature, the same along x and y
        // (Poisson's ratio 0 in both, so that the strip formula holds for the plate)
        let (a, n) = (100e-6, 6);
        let (t1, t2, e1, e2, a1, a2, rise) = (1e-6, 0.5e-6, 160e9, 70e9, 2.6e-6, 23e-6, 50.0);
        let mut materials = BTreeMap::new();
        let mut lower = Material::isotropic("lower", e1, 0.0, 2320.0);
        lower.expansion = [a1; 3];
        let mut upper = Material::isotropic("upper", e2, 0.0, 2700.0);
        upper.expansion = [a2; 3];
        materials.insert("lower".to_string(), lower);
        materials.insert("upper".to_string(), upper);
        let layers = vec![Layer { material: "lower".into(), thickness: t1, regions: vec![] }, Layer { material: "upper".into(), thickness: t2, regions: vec![] }];
        // held at the centre node only
        let c = a / 2.0;
        let spec = PlateSpec { x: lines(a, n), y: lines(a, n), layers, holes: vec![], supports: vec![PlateSupport { region: [[c, c], [c, c]], dofs: "uvwabc".into() }], materials };
        let plate = Plate::new(&spec).unwrap();
        let r = plate.solve_static(&[PlateLoad::Thermal { delta_t: rise }]).unwrap();
        let (m, nn, h) = (t1 / t2, e1 / e2, t1 + t2);
        let curvature = 6.0 * (a2 - a1) * rise * (1.0 + m).powi(2) / (h * (3.0 * (1.0 + m).powi(2) + (1.0 + m * nn) * (m * m + 1.0 / (m * nn))));
        // the upper layer grows more: the edges go down, w = -k (x^2 + y^2) / 2 from the centre
        let corner = r.u[2];
        let want = -curvature * (c * c + c * c) / 2.0;
        assert!((corner - want).abs() < 1e-6 * want.abs(), "{corner} vs {want}");
        // free to curl, no force is left in the plane and no moment
        assert!(r.forces.iter().all(|f| f[0].abs() < 1e-6 * e1 * t1 * a1 * rise) && r.moments.iter().all(|m| m[0].abs() < 1e-6 * e1 * t1 * t1 * a1 * rise));
    }

    #[test]
    fn a_plate_with_a_hole_and_a_patch() {
        // under a force at its centre a plate with a hole gives more; with a second layer on part of it, less
        let (a, t, n) = (200e-6, 2e-6, 12);
        let load = [PlateLoad::Force { at: [a / 2.0, a / 2.0], force: [0.0, 0.0, 1e-6] }];
        let centre = 6 * ((n / 2) * (n + 1) + n / 2) + 2;
        let full = Plate::new(&square(a, n, t, 0.3, "clamped")).unwrap().solve_static(&load).unwrap().u[centre];
        // (the textbook value for a clamped square plate: 0.0056 P a^2 / D)
        let d = 160e9 * t * t * t / (12.0 * (1.0 - 0.09));
        assert!((full - 0.0056 * 1e-6 * a * a / d).abs() < 0.02 * full, "{full} vs {}", 0.0056 * 1e-6 * a * a / d);
        let mut holed = square(a, n, t, 0.3, "clamped");
        holed.holes = vec![[[a / 4.0, a / 4.0], [5.0 * a / 12.0, 5.0 * a / 12.0]]];
        let plate = Plate::new(&holed).unwrap();
        assert!(plate.mass() < 2320.0 * t * a * a * 0.98);
        assert!(plate.solve_static(&load).unwrap().u[centre] > 1.01 * full);
        let mut patched = square(a, n, t, 0.3, "clamped");
        patched.layers.push(Layer { material: "m".into(), thickness: t, regions: vec![[[a / 3.0, a / 3.0], [2.0 * a / 3.0, 2.0 * a / 3.0]]] });
        assert!(Plate::new(&patched).unwrap().solve_static(&load).unwrap().u[centre] < 0.8 * full);
    }
}
