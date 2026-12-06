//! Shapes and their voxelisation: the fraction of every grid cell that a
//! shape covers.
//!
//! MEMS are made of patterned layers, so the shapes are those of a layout
//! with a layer stack: boxes, polygons extruded along an axis, cylinders
//! (and rings) and spheres. Boxes and polygons are rasterised exactly
//! (polygon clipping against each cell); curved shapes to a part in ten
//! thousand of a cell. A part of any shape comes as the closed surface of
//! triangles that CAD programs export (an STL file): what the surface
//! encloses is filled, by lines through the cells along z.

use crate::grid::Grid;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", try_from = "ShapeIn")]
pub enum Shape {
    Box {
        min: [f64; 3],
        max: [f64; 3],
    },
    /// A polygon extruded along `axis` between `span[0]` and `span[1]`. The
    /// polygon lies in the plane of the two other axes, in cyclic order
    /// (x-y for `z`, y-z for `x`, z-x for `y`).
    Prism {
        polygon: Vec<[f64; 2]>,
        span: [f64; 2],
        axis: String,
    },
    /// A cylinder (a ring with `inner_radius`) along `axis`.
    Cylinder {
        center: [f64; 2],
        radius: f64,
        span: [f64; 2],
        #[serde(default)]
        inner_radius: f64,
        axis: String,
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
    },
    /// A closed surface of triangles (the corners of triangle `t` are
    /// `vertices[triangles[t][0..3]]`): the solid is what it encloses.
    Mesh {
        vertices: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
    },
}

/// An axis as a file may give it: a name (`"z"`) or an index (2).
#[derive(Deserialize)]
#[serde(untagged)]
enum AxisIn {
    Name(String),
    Index(usize),
}

impl AxisIn {
    fn index(axis: &Option<AxisIn>) -> Result<usize, String> {
        match axis {
            None => Ok(2),
            Some(AxisIn::Index(i)) if *i < 3 => Ok(*i),
            Some(AxisIn::Index(i)) => Err(format!("axis {i}: an axis is 0, 1 or 2 (or x, y, z)")),
            Some(AxisIn::Name(n)) => match n.to_ascii_lowercase().as_str() {
                "x" => Ok(0),
                "y" => Ok(1),
                "z" => Ok(2),
                other => Err(format!("axis {other:?}: an axis is x, y or z (or 0, 1, 2)")),
            },
        }
    }
}

/// A shape as a file gives it. Besides the forms above it takes the shapes
/// of a lightsim simulation, so that one description of a structure serves
/// both simulators: `poly_slab` (`vertices` in the natural order of the two
/// other axes, `slab_min`, `slab_max`, `axis` as an index) and a `cylinder`
/// with a three-dimensional `center` and a `length`.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ShapeIn {
    Box {
        min: [f64; 3],
        max: [f64; 3],
    },
    Prism {
        polygon: Vec<[f64; 2]>,
        span: [f64; 2],
        #[serde(default)]
        axis: Option<AxisIn>,
    },
    PolySlab {
        vertices: Vec<[f64; 2]>,
        #[serde(default)]
        axis: Option<AxisIn>,
        slab_min: f64,
        slab_max: f64,
    },
    Cylinder {
        center: Vec<f64>,
        radius: f64,
        #[serde(default)]
        span: Option<[f64; 2]>,
        #[serde(default)]
        length: Option<f64>,
        #[serde(default)]
        inner_radius: f64,
        #[serde(default)]
        axis: Option<AxisIn>,
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
    },
    Mesh {
        vertices: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
    },
    /// An STL file (binary or text), read where the study runs: its
    /// coordinates times `scale`, then moved by `translate`.
    Stl {
        path: String,
        #[serde(default = "unit")]
        scale: f64,
        #[serde(default)]
        translate: [f64; 3],
    },
}

fn unit() -> f64 {
    1.0
}

/// The triangles of an STL file, binary or text: three vertices each.
pub fn read_stl(path: &str) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
    let mut vertices: Vec<[f64; 3]> = vec![];
    // a binary file: 80 bytes of header, the number of triangles, 50 bytes per triangle
    let count = if bytes.len() >= 84 { u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize } else { usize::MAX };
    if count != usize::MAX && bytes.len() == 84 + 50 * count {
        for t in 0..count {
            let at = 84 + 50 * t + 12;
            for v in 0..3 {
                let c = |d: usize| f32::from_le_bytes(bytes[at + 12 * v + 4 * d..at + 12 * v + 4 * d + 4].try_into().unwrap()) as f64;
                vertices.push([c(0), c(1), c(2)]);
            }
        }
    } else {
        let text = String::from_utf8_lossy(&bytes);
        let mut words = text.split_whitespace();
        while let Some(w) = words.next() {
            if w == "vertex" {
                let mut v = [0.0; 3];
                for c in v.iter_mut() {
                    *c = words.next().and_then(|t| t.parse::<f64>().ok()).ok_or_else(|| format!("{path}: a vertex without three coordinates"))?;
                }
                vertices.push(v);
            }
        }
    }
    if vertices.is_empty() || vertices.len() % 3 != 0 {
        return Err(format!("{path} is not an STL file with triangles"));
    }
    let triangles = (0..vertices.len() as u32 / 3).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect();
    Ok((vertices, triangles))
}

impl TryFrom<ShapeIn> for Shape {
    type Error = String;
    fn try_from(s: ShapeIn) -> Result<Shape, String> {
        let name = |a: usize| ["x", "y", "z"][a].to_string();
        Ok(match s {
            ShapeIn::Box { min, max } => Shape::Box { min, max },
            ShapeIn::Sphere { center, radius } => Shape::Sphere { center, radius },
            ShapeIn::Mesh { vertices, triangles } => {
                if triangles.is_empty() || triangles.iter().flatten().any(|i| *i as usize >= vertices.len()) {
                    return Err("a mesh needs triangles, each of three of its vertices".into());
                }
                Shape::Mesh { vertices, triangles }
            }
            ShapeIn::Stl { path, scale, translate } => {
                let (mut vertices, triangles) = read_stl(&path)?;
                for v in vertices.iter_mut() {
                    for d in 0..3 {
                        v[d] = v[d] * scale + translate[d];
                    }
                }
                Shape::Mesh { vertices, triangles }
            }
            ShapeIn::Prism { polygon, span, axis } => Shape::Prism { polygon, span, axis: name(AxisIn::index(&axis)?) },
            ShapeIn::PolySlab { vertices, axis, slab_min, slab_max } => {
                let a = AxisIn::index(&axis)?;
                // natural order of the other two axes; the cyclic order used here differs for y: (x, z) against (z, x)
                let polygon = if a == 1 { vertices.iter().map(|v| [v[1], v[0]]).collect() } else { vertices };
                Shape::Prism { polygon, span: [slab_min, slab_max], axis: name(a) }
            }
            ShapeIn::Cylinder { center, radius, span, length, inner_radius, axis } => {
                let a = AxisIn::index(&axis)?;
                match (center.len(), span, length) {
                    (2, Some(span), None) => Shape::Cylinder { center: [center[0], center[1]], radius, span, inner_radius, axis: name(a) },
                    (3, None, Some(length)) => Shape::Cylinder { center: [center[(a + 1) % 3], center[(a + 2) % 3]], radius, span: [center[a] - length / 2.0, center[a] + length / 2.0], inner_radius, axis: name(a) },
                    _ => return Err("a cylinder takes a center of two coordinates with a span, or a center of three with a length".into()),
                }
            }
        })
    }
}

fn axis_index(axis: &str) -> usize {
    match axis {
        "x" | "X" => 0,
        "y" | "Y" => 1,
        _ => 2,
    }
}

/// Area of a polygon clipped to the rectangle `[x0, x1] x [y0, y1]`
/// (Sutherland-Hodgman; exact for simple polygons, convex or not).
pub fn clipped_area(poly: &[[f64; 2]], x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    let mut p: Vec<[f64; 2]> = poly.to_vec();
    // (coordinate index, bound, keep the side below the bound?)
    for (c, bound, below) in [(0usize, x0, false), (0, x1, true), (1, y0, false), (1, y1, true)] {
        if p.is_empty() {
            return 0.0;
        }
        let inside = |q: &[f64; 2]| if below { q[c] <= bound } else { q[c] >= bound };
        let mut out = Vec::with_capacity(p.len() + 4);
        for i in 0..p.len() {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            let (ia, ib) = (inside(&a), inside(&b));
            if ia {
                out.push(a);
            }
            if ia != ib {
                let t = (bound - a[c]) / (b[c] - a[c]);
                let mut q = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                q[c] = bound;
                out.push(q);
            }
        }
        p = out;
    }
    let mut s = 0.0;
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s.abs()
}

fn circle_polygon(center: [f64; 2], radius: f64) -> Vec<[f64; 2]> {
    // an equal-area polygon: vertices slightly outside the circle
    const N: usize = 720;
    let th = 2.0 * std::f64::consts::PI / N as f64;
    let r = radius * (th / th.sin()).sqrt();
    (0..N).map(|i| [center[0] + r * (th * i as f64).cos(), center[1] + r * (th * i as f64).sin()]).collect()
}

/// Index range of the grid intervals of `lines` that overlap `[lo, hi]`.
fn overlap_range(lines: &[f64], lo: f64, hi: f64) -> (usize, usize) {
    let n = lines.len() - 1;
    let first = lines.partition_point(|v| *v <= lo).saturating_sub(1).min(n);
    let last = lines.partition_point(|v| *v < hi).min(n);
    (first, last.max(first))
}

fn overlap_fraction(a0: f64, a1: f64, lo: f64, hi: f64) -> f64 {
    ((a1.min(hi) - a0.max(lo)) / (a1 - a0)).clamp(0.0, 1.0)
}

impl Shape {
    /// Bounding box.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        match self {
            Shape::Box { min, max } => (*min, *max),
            Shape::Prism { polygon, span, axis } => {
                let a = axis_index(axis);
                let (u, v) = ((a + 1) % 3, (a + 2) % 3);
                let mut lo = [0.0; 3];
                let mut hi = [0.0; 3];
                lo[a] = span[0].min(span[1]);
                hi[a] = span[0].max(span[1]);
                lo[u] = polygon.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
                hi[u] = polygon.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
                lo[v] = polygon.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
                hi[v] = polygon.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
                (lo, hi)
            }
            Shape::Cylinder { center, radius, span, axis, .. } => {
                let a = axis_index(axis);
                let (u, v) = ((a + 1) % 3, (a + 2) % 3);
                let mut lo = [0.0; 3];
                let mut hi = [0.0; 3];
                lo[a] = span[0].min(span[1]);
                hi[a] = span[0].max(span[1]);
                lo[u] = center[0] - radius;
                hi[u] = center[0] + radius;
                lo[v] = center[1] - radius;
                hi[v] = center[1] + radius;
                (lo, hi)
            }
            Shape::Sphere { center, radius } => ([center[0] - radius, center[1] - radius, center[2] - radius], [center[0] + radius, center[1] + radius, center[2] + radius]),
            Shape::Mesh { vertices, triangles } => {
                let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for v in triangles.iter().flatten().map(|i| vertices[*i as usize]) {
                    for d in 0..3 {
                        lo[d] = lo[d].min(v[d]);
                        hi[d] = hi[d].max(v[d]);
                    }
                }
                (lo, hi)
            }
        }
    }

    /// The volume a closed surface of triangles encloses (from the surface
    /// itself, by the divergence theorem): what [`Shape::coverage`] should
    /// fill.
    pub fn mesh_volume(vertices: &[[f64; 3]], triangles: &[[u32; 3]]) -> f64 {
        let mut six = 0.0;
        for t in triangles {
            let [a, b, c] = [vertices[t[0] as usize], vertices[t[1] as usize], vertices[t[2] as usize]];
            six += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
        }
        (six / 6.0).abs()
    }

    /// Coordinates the grid should pass through, per axis: the flat faces of
    /// the shape (and the vertices of axis-parallel polygon edges).
    pub fn snap_lines(&self) -> [Vec<f64>; 3] {
        let mut s: [Vec<f64>; 3] = Default::default();
        match self {
            Shape::Box { min, max } => {
                for a in 0..3 {
                    s[a].extend([min[a], max[a]]);
                }
            }
            Shape::Prism { polygon, span, axis } => {
                let a = axis_index(axis);
                let (u, v) = ((a + 1) % 3, (a + 2) % 3);
                s[a].extend([span[0], span[1]]);
                let n = polygon.len();
                for i in 0..n {
                    let (p, q) = (polygon[i], polygon[(i + 1) % n]);
                    // an edge parallel to an axis is a flat face
                    if (p[0] - q[0]).abs() <= 1e-12 * (p[1] - q[1]).abs().max(1e-300) {
                        s[u].push(p[0]);
                    }
                    if (p[1] - q[1]).abs() <= 1e-12 * (p[0] - q[0]).abs().max(1e-300) {
                        s[v].push(p[1]);
                    }
                }
            }
            Shape::Cylinder { span, axis, .. } => {
                s[axis_index(axis)].extend([span[0], span[1]]);
            }
            Shape::Sphere { .. } => {}
            // (the box around the part: its flat top and bottom, if it has them)
            Shape::Mesh { .. } => {
                let (lo, hi) = self.bounds();
                for a in 0..3 {
                    s[a].extend([lo[a], hi[a]]);
                }
            }
        }
        s
    }

    /// Visit every element the shape touches with the fraction of its volume
    /// inside the shape.
    pub fn coverage(&self, grid: &Grid, mut visit: impl FnMut(usize, f64)) {
        let (lo, hi) = self.bounds();
        let r: Vec<(usize, usize)> = (0..3).map(|a| overlap_range(grid.axis(a), lo[a], hi[a])).collect();
        match self {
            Shape::Box { .. } => {
                for i in r[0].0..r[0].1 {
                    let fx = overlap_fraction(grid.x[i], grid.x[i + 1], lo[0], hi[0]);
                    for j in r[1].0..r[1].1 {
                        let fy = overlap_fraction(grid.y[j], grid.y[j + 1], lo[1], hi[1]);
                        for k in r[2].0..r[2].1 {
                            let f = fx * fy * overlap_fraction(grid.z[k], grid.z[k + 1], lo[2], hi[2]);
                            if f > 0.0 {
                                visit(grid.elem(i, j, k), f);
                            }
                        }
                    }
                }
            }
            Shape::Prism { polygon, axis, .. } => self.extruded(grid, &r, axis_index(axis), lo, hi, &mut visit, &[(polygon.as_slice(), 1.0)]),
            Shape::Cylinder { center, radius, inner_radius, axis, .. } => {
                let outer = circle_polygon(*center, *radius);
                if *inner_radius > 0.0 {
                    let inner = circle_polygon(*center, *inner_radius);
                    self.extruded(grid, &r, axis_index(axis), lo, hi, &mut visit, &[(outer.as_slice(), 1.0), (inner.as_slice(), -1.0)]);
                } else {
                    self.extruded(grid, &r, axis_index(axis), lo, hi, &mut visit, &[(outer.as_slice(), 1.0)]);
                }
            }
            Shape::Mesh { vertices, triangles } => Shape::meshed(grid, &r, vertices, triangles, &mut visit),
            Shape::Sphere { center, radius } => {
                const S: usize = 6;
                for i in r[0].0..r[0].1 {
                    for j in r[1].0..r[1].1 {
                        for k in r[2].0..r[2].1 {
                            let (c0, c1) = ([grid.x[i], grid.y[j], grid.z[k]], [grid.x[i + 1], grid.y[j + 1], grid.z[k + 1]]);
                            let mut inside = 0;
                            for a in 0..8usize {
                                let p = [if a & 1 == 1 { c1[0] } else { c0[0] }, if a & 2 == 2 { c1[1] } else { c0[1] }, if a & 4 == 4 { c1[2] } else { c0[2] }];
                                if (0..3).map(|d| (p[d] - center[d]).powi(2)).sum::<f64>() <= radius * radius {
                                    inside += 1;
                                }
                            }
                            // nearest point of the cell to the centre
                            let near: f64 = (0..3).map(|d| (center[d].clamp(c0[d], c1[d]) - center[d]).powi(2)).sum();
                            let f = if inside == 8 {
                                1.0
                            } else if near > radius * radius {
                                0.0
                            } else {
                                let mut cnt = 0;
                                for a in 0..S {
                                    for b in 0..S {
                                        for c in 0..S {
                                            let p = [c0[0] + (c1[0] - c0[0]) * (a as f64 + 0.5) / S as f64, c0[1] + (c1[1] - c0[1]) * (b as f64 + 0.5) / S as f64, c0[2] + (c1[2] - c0[2]) * (c as f64 + 0.5) / S as f64];
                                            if (0..3).map(|d| (p[d] - center[d]).powi(2)).sum::<f64>() <= radius * radius {
                                                cnt += 1;
                                            }
                                        }
                                    }
                                }
                                cnt as f64 / (S * S * S) as f64
                            };
                            if f > 0.0 {
                                visit(grid.elem(i, j, k), f);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Coverage of a closed surface of triangles. Lines along z, `S x S` to
    /// a cell, cross the surface where they enter and leave the solid: the
    /// length of a line inside the solid is exact, and a cell is filled by
    /// the mean over its lines. A line through an edge that two triangles
    /// share counts one crossing: a triangle owns the side of its outline
    /// towards smaller coordinates and not the other.
    fn meshed(grid: &Grid, r: &[(usize, usize)], vertices: &[[f64; 3]], triangles: &[[u32; 3]], visit: &mut impl FnMut(usize, f64)) {
        const S: usize = 4;
        let (ni, nj, nk) = (r[0].1 - r[0].0, r[1].1 - r[1].0, r[2].1 - r[2].0);
        if ni == 0 || nj == 0 || nk == 0 {
            return;
        }
        let samples = |lines: &[f64], first: usize, n: usize| -> Vec<f64> { (0..n * S).map(|q| lines[first + q / S] + (lines[first + q / S + 1] - lines[first + q / S]) * ((q % S) as f64 + 0.5) / S as f64).collect() };
        let (xs, ys) = (samples(&grid.x, r[0].0, ni), samples(&grid.y, r[1].0, nj));
        // the triangles that reach each row of cells along y
        let mut rows: Vec<Vec<u32>> = vec![vec![]; nj];
        for (t, tri) in triangles.iter().enumerate() {
            let y = [vertices[tri[0] as usize][1], vertices[tri[1] as usize][1], vertices[tri[2] as usize][1]];
            let (a, b) = overlap_range(&grid.y, y[0].min(y[1]).min(y[2]), y[0].max(y[1]).max(y[2]));
            for row in rows.iter_mut().take(b.min(r[1].1).saturating_sub(r[1].0)).skip(a.max(r[1].0) - r[1].0) {
                row.push(t as u32);
            }
        }
        let zl = &grid.z[r[2].0..=r[2].1];
        let mut hits: Vec<Vec<f64>> = vec![vec![]; ni * S * S];
        let mut fill = vec![0.0f64; ni * nk];
        for (j, row) in rows.iter().enumerate() {
            hits.iter_mut().for_each(|h| h.clear());
            for t in row {
                let tri = triangles[*t as usize];
                let p = [vertices[tri[0] as usize], vertices[tri[1] as usize], vertices[tri[2] as usize]];
                for sy in 0..S {
                    let y = ys[j * S + sy];
                    // where the line of constant y crosses the outline of the triangle: twice, or not at all
                    let mut ends: Vec<(f64, f64)> = Vec::with_capacity(2);
                    for e in 0..3 {
                        // an edge is taken from its end of smaller y: the two triangles that
                        // share it, which run it in opposite directions, find the same crossing
                        // to the last bit, and a line through it goes to exactly one of them
                        let (a, b) = if p[e][1] <= p[(e + 1) % 3][1] { (p[e], p[(e + 1) % 3]) } else { (p[(e + 1) % 3], p[e]) };
                        if (a[1] <= y) != (b[1] <= y) {
                            let u = (y - a[1]) / (b[1] - a[1]);
                            ends.push((a[0] + u * (b[0] - a[0]), a[2] + u * (b[2] - a[2])));
                        }
                    }
                    if ends.len() != 2 {
                        continue;
                    }
                    if ends[0].0 > ends[1].0 {
                        ends.swap(0, 1);
                    }
                    let ((xa, za), (xb, zb)) = (ends[0], ends[1]);
                    for q in xs.partition_point(|x| *x < xa)..xs.partition_point(|x| *x < xb) {
                        hits[q * S + sy].push(za + (xs[q] - xa) / (xb - xa) * (zb - za));
                    }
                }
            }
            fill.iter_mut().for_each(|f| *f = 0.0);
            for (h, line) in hits.iter_mut().enumerate() {
                if line.len() < 2 {
                    continue;
                }
                line.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let i = h / (S * S);
                // inside between the first and the second crossing, the third and the fourth, ...
                for pair in line.chunks_exact(2) {
                    let (k0, k1) = overlap_range(zl, pair[0], pair[1]);
                    for k in k0..k1 {
                        fill[i * nk + k] += ((zl[k + 1].min(pair[1]) - zl[k].max(pair[0])) / (zl[k + 1] - zl[k])).max(0.0) / (S * S) as f64;
                    }
                }
            }
            for i in 0..ni {
                for k in 0..nk {
                    let f = fill[i * nk + k].min(1.0);
                    if f > 1e-12 {
                        visit(grid.elem(r[0].0 + i, r[1].0 + j, r[2].0 + k), f);
                    }
                }
            }
        }
    }

    /// Coverage of extruded outlines: signed polygons in the plane normal to
    /// `a`, times the overlap along `a`.
    #[allow(clippy::too_many_arguments)]
    fn extruded(&self, grid: &Grid, r: &[(usize, usize)], a: usize, lo: [f64; 3], hi: [f64; 3], visit: &mut impl FnMut(usize, f64), polys: &[(&[[f64; 2]], f64)]) {
        let (u, v) = ((a + 1) % 3, (a + 2) % 3);
        let (lu, lv, la) = (grid.axis(u), grid.axis(v), grid.axis(a));
        for iu in r[u].0..r[u].1 {
            for iv in r[v].0..r[v].1 {
                let cell = (lu[iu + 1] - lu[iu]) * (lv[iv + 1] - lv[iv]);
                let mut area = 0.0;
                for (p, sign) in polys {
                    area += sign * clipped_area(p, lu[iu], lu[iu + 1], lv[iv], lv[iv + 1]);
                }
                let fa = (area / cell).clamp(0.0, 1.0);
                if fa <= 1e-12 {
                    continue;
                }
                for ia in r[a].0..r[a].1 {
                    let f = fa * overlap_fraction(la[ia], la[ia + 1], lo[a], hi[a]);
                    if f > 0.0 {
                        let mut ijk = [0usize; 3];
                        ijk[a] = ia;
                        ijk[u] = iu;
                        ijk[v] = iv;
                        visit(grid.elem(ijk[0], ijk[1], ijk[2]), f);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(shape: &Shape, grid: &Grid) -> f64 {
        let mut v = 0.0;
        shape.coverage(grid, |e, f| v += f * grid.elem_volume(e));
        v
    }

    #[test]
    fn volumes_of_the_shapes() {
        let grid = Grid::uniform([-1.0; 3], [1.0; 3], [23, 19, 17]).unwrap();
        let b = Shape::Box { min: [-0.31, -0.5, 0.0], max: [0.47, 0.5, 0.63] };
        assert!((volume(&b, &grid) - 0.78 * 1.0 * 0.63).abs() < 1e-12);
        // an L-shaped (concave) polygon
        let l = Shape::Prism { polygon: vec![[0.0, 0.0], [0.6, 0.0], [0.6, 0.2], [0.2, 0.2], [0.2, 0.7], [0.0, 0.7]], span: [-0.5, 0.25], axis: "z".into() };
        assert!((volume(&l, &grid) - (0.6 * 0.2 + 0.2 * 0.5) * 0.75).abs() < 1e-12);
        // the same outline extruded along x
        let lx = Shape::Prism { polygon: vec![[0.0, 0.0], [0.6, 0.0], [0.6, 0.2], [0.2, 0.2], [0.2, 0.7], [0.0, 0.7]], span: [-0.5, 0.25], axis: "x".into() };
        assert!((volume(&lx, &grid) - (0.6 * 0.2 + 0.2 * 0.5) * 0.75).abs() < 1e-12);
        let c = Shape::Cylinder { center: [0.1, -0.2], radius: 0.6, span: [-0.3, 0.3], inner_radius: 0.0, axis: "z".into() };
        let exact = std::f64::consts::PI * 0.36 * 0.6;
        assert!((volume(&c, &grid) - exact).abs() < 1e-6 * exact);
        let ring = Shape::Cylinder { center: [0.1, -0.2], radius: 0.6, span: [-0.3, 0.3], inner_radius: 0.4, axis: "y".into() };
        let exact = std::f64::consts::PI * (0.36 - 0.16) * 0.6;
        assert!((volume(&ring, &grid) - exact).abs() < 1e-6 * exact);
        // the shapes of a lightsim simulation are read as the same bodies
        let read = |text: &str| serde_json::from_str::<Shape>(text);
        let slab = read(r#"{"type": "poly_slab", "vertices": [[0, 0], [0.6, 0], [0.6, 0.2], [0.2, 0.2], [0.2, 0.7], [0, 0.7]], "axis": 0, "slab_min": -0.5, "slab_max": 0.25}"#).unwrap();
        assert_eq!(slab, lx);
        // for an extrusion along y lightsim lists (x, z); here the polygon is (z, x)
        let along_y = read(r#"{"type": "poly_slab", "vertices": [[0, 0], [0.5, 0], [0.5, 0.2]], "axis": 1, "slab_min": 0, "slab_max": 1}"#).unwrap();
        assert_eq!(along_y, Shape::Prism { polygon: vec![[0.0, 0.0], [0.0, 0.5], [0.2, 0.5]], span: [0.0, 1.0], axis: "y".into() });
        let default_axis = read(r#"{"type": "poly_slab", "vertices": [[0, 0], [1, 0], [0, 1]], "slab_min": 0, "slab_max": 0.22}"#).unwrap();
        assert!(matches!(default_axis, Shape::Prism { ref axis, .. } if axis == "z"));
        let cyl = read(r#"{"type": "cylinder", "center": [0.1, -0.2, 0.0], "radius": 0.6, "length": 0.6, "axis": 2}"#).unwrap();
        assert_eq!(cyl, c);
        let cyl_y = read(r#"{"type": "cylinder", "center": [-0.2, 0.0, 0.1], "radius": 0.6, "length": 0.6, "axis": 1}"#).unwrap();
        assert_eq!(cyl_y, Shape::Cylinder { center: [0.1, -0.2], radius: 0.6, span: [-0.3, 0.3], inner_radius: 0.0, axis: "y".into() });
        assert_eq!(read(r#"{"type": "cylinder", "center": [0.1, -0.2], "radius": 0.6, "span": [-0.3, 0.3], "inner_radius": 0.4, "axis": "y"}"#).unwrap(), ring);
        assert!(read(r#"{"type": "cylinder", "center": [0.1, -0.2], "radius": 0.6, "length": 1}"#).unwrap_err().to_string().contains("a center of three with a length"));
        assert!(read(r#"{"type": "prism", "polygon": [[0, 0], [1, 0], [0, 1]], "span": [0, 1], "axis": "w"}"#).unwrap_err().to_string().contains("an axis is x, y or z"));
        // what is written is read back
        assert_eq!(read(&serde_json::to_string(&ring).unwrap()).unwrap(), ring);
        let s = Shape::Sphere { center: [0.0, 0.1, -0.1], radius: 0.7 };
        let exact = 4.0 / 3.0 * std::f64::consts::PI * 0.343;
        assert!((volume(&s, &grid) - exact).abs() < 5e-3 * exact);
    }

    /// A closed surface around a body of revolution of radius `r(z)`, with flat ends.
    fn lathe(radius: impl Fn(f64) -> f64, z: [f64; 2], rings: usize, around: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut v = vec![];
        for a in 0..=rings {
            let h = z[0] + (z[1] - z[0]) * a as f64 / rings as f64;
            for b in 0..around {
                let t = 2.0 * std::f64::consts::PI * b as f64 / around as f64;
                v.push([radius(h) * t.cos(), radius(h) * t.sin(), h]);
            }
        }
        let (bottom, top) = (v.len() as u32, v.len() as u32 + 1);
        v.push([0.0, 0.0, z[0]]);
        v.push([0.0, 0.0, z[1]]);
        let mut t = vec![];
        let n = around as u32;
        for a in 0..rings as u32 {
            for b in 0..n {
                let (p, q) = (a * n + b, a * n + (b + 1) % n);
                t.push([p, q, q + n]);
                t.push([p, q + n, p + n]);
            }
        }
        for b in 0..n {
            t.push([bottom, (b + 1) % n, b]);
            t.push([top, rings as u32 * n + b, rings as u32 * n + (b + 1) % n]);
        }
        (v, t)
    }

    #[test]
    fn a_closed_surface_of_triangles_is_filled() {
        let grid = Grid::uniform([-1.0; 3], [1.0; 3], [23, 19, 17]).unwrap();
        // a box as twelve triangles, its faces on no grid line: the volume is exact along z and sampled across
        let (lo, hi) = ([-0.31, -0.5, 0.02], [0.47, 0.5, 0.63]);
        let corners: Vec<[f64; 3]> = (0..8).map(|c| [if c & 1 == 0 { lo[0] } else { hi[0] }, if c & 2 == 0 { lo[1] } else { hi[1] }, if c & 4 == 0 { lo[2] } else { hi[2] }]).collect();
        let faces: Vec<[u32; 3]> = vec![[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]];
        let mesh = Shape::Mesh { vertices: corners.clone(), triangles: faces.clone() };
        let exact = 0.78 * 1.0 * 0.61;
        assert!((Shape::mesh_volume(&corners, &faces) - exact).abs() < 1e-12);
        assert!((volume(&mesh, &grid) - exact).abs() < 0.02 * exact, "{} against {exact}", volume(&mesh, &grid));
        // on a grid through its faces it fills the cells of the box, each wholly
        let fitted = Grid::new(vec![-1.0, -0.31, 0.0, 0.2, 0.47, 1.0], vec![-1.0, -0.5, 0.1, 0.5, 1.0], vec![-1.0, 0.02, 0.3, 0.63, 1.0]).unwrap();
        let mut cells = vec![];
        mesh.coverage(&fitted, |e, f| cells.push((e, f)));
        let mut boxed = vec![];
        Shape::Box { min: lo, max: hi }.coverage(&fitted, |e, f| boxed.push((e, f)));
        cells.sort_by_key(|c| c.0);
        boxed.sort_by_key(|c| c.0);
        assert_eq!(cells.len(), 3 * 2 * 2);
        assert!(cells.iter().zip(&boxed).all(|(a, b)| a.0 == b.0 && (a.1 - 1.0).abs() < 1e-12 && (b.1 - 1.0).abs() < 1e-12));
        assert_eq!(mesh.snap_lines()[2], vec![0.02, 0.63]);
        // a cone, a barrel and a ring cut from a block by another surface (a hole): the volume the surface encloses
        for (name, radius) in [("cone", Box::new(|z: f64| 0.7 * (0.6 - z) / 1.2) as Box<dyn Fn(f64) -> f64>), ("barrel", Box::new(|z: f64| 0.5 + 0.2 * (1.0 - (z / 0.6).powi(2))))] {
            let (v, t) = lathe(radius, [-0.6, 0.6], 24, 96);
            let exact = Shape::mesh_volume(&v, &t);
            let got = volume(&Shape::Mesh { vertices: v, triangles: t }, &grid);
            assert!((got - exact).abs() < 5e-3 * exact, "{name}: {got} against {exact}");
        }
        // two surfaces in one mesh, one inside the other: a shell (the inner one is a hole)
        let (mut v, mut t) = lathe(|_| 0.8, [-0.5, 0.5], 4, 96);
        let (vi, ti) = lathe(|_| 0.4, [-0.3, 0.3], 4, 96);
        let shift = v.len() as u32;
        v.extend(vi.iter());
        t.extend(ti.iter().map(|q| [q[0] + shift, q[1] + shift, q[2] + shift]));
        let exact = Shape::mesh_volume(&v[..shift as usize], &t[..t.len() - ti.len()]) - Shape::mesh_volume(&vi, &ti);
        let got = volume(&Shape::Mesh { vertices: v, triangles: t }, &grid);
        assert!((got - exact).abs() < 5e-3 * exact, "shell: {got} against {exact}");
    }

    #[test]
    fn a_line_through_an_edge_is_filled_once_whatever_the_last_bit_of_a_corner() {
        // a disc of 96 sides on a grid whose sample lines run along its diagonals, through
        // its edges at 45 degrees (C libraries round some sines and cosines differently)
        let n = 16;
        let grid = Grid::uniform([-1.0, -1.0, 0.0], [1.0, 1.0, 0.5], [n, n, 2]).unwrap();
        let (v, t) = lathe(|_| 0.9, [0.1, 0.4], 1, 96);
        let fill = |v: &[[f64; 3]]| {
            let mut f = vec![0.0; grid.n_elems()];
            Shape::Mesh { vertices: v.to_vec(), triangles: t.clone() }.coverage(&grid, |e, c| f[e] += c);
            f
        };
        let f = fill(&v);
        let total: f64 = f.iter().enumerate().map(|(e, c)| c * grid.elem_volume(e)).sum();
        // the same after a quarter turn, (x, y) to (-y, x)
        for e in 0..grid.n_elems() {
            let [i, j, k] = grid.elem_ijk(e);
            assert!((f[e] - f[grid.elem(n - 1 - j, i, k)]).abs() < 1e-9, "cell {i} {j} {k}: {} against {}", f[e], f[grid.elem(n - 1 - j, i, k)]);
        }
        // and the same volume when the corners move by the last bit, up, down, or one way and the other
        for (name, step) in [("up", Box::new(|_: usize, x: f64| x.next_up()) as Box<dyn Fn(usize, f64) -> f64>), ("down", Box::new(|_, x: f64| x.next_down())), ("mixed", Box::new(|i, x: f64| if i % 3 == 0 { x.next_up() } else if i % 3 == 1 { x.next_down() } else { x }))] {
            let moved: Vec<[f64; 3]> = v.iter().enumerate().map(|(i, p)| [step(i, p[0]), step(i + 1, p[1]), p[2]]).collect();
            let got: f64 = fill(&moved).iter().enumerate().map(|(e, c)| c * grid.elem_volume(e)).sum();
            assert!((got - total).abs() < 1e-12 * total, "{name}: {got} against {total}");
        }
    }

    #[test]
    fn stl_files_are_read() {
        // a tetrahedron as a text file and as a binary one
        let corners = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        let faces = [[0usize, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        let dir = std::env::temp_dir().join(format!("atomsim-stl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut text = String::from("solid part\n");
        let mut binary = vec![0u8; 80];
        binary.extend(4u32.to_le_bytes());
        for f in faces {
            text.push_str(" facet normal 0 0 0\n  outer loop\n");
            binary.extend([0u8; 12]);
            for c in f {
                text.push_str(&format!("   vertex {} {} {}\n", corners[c][0], corners[c][1], corners[c][2]));
                for d in 0..3 {
                    binary.extend(corners[c][d].to_le_bytes());
                }
            }
            text.push_str("  endloop\n endfacet\n");
            binary.extend([0u8; 2]);
        }
        text.push_str("endsolid part\n");
        let (a, b) = (dir.join("part.stl"), dir.join("part-binary.stl"));
        std::fs::write(&a, text).unwrap();
        std::fs::write(&b, binary).unwrap();
        for path in [&a, &b] {
            // in millimetres in the file, in metres in the model, moved by a micrometre
            let shape: Shape = serde_json::from_str(&format!(r#"{{"type": "stl", "path": {:?}, "scale": 1e-3, "translate": [1e-6, 0, 0]}}"#, path.to_str().unwrap())).unwrap();
            let Shape::Mesh { vertices, triangles } = &shape else { panic!("an STL file is a mesh") };
            assert_eq!(triangles.len(), 4);
            assert!((Shape::mesh_volume(vertices, triangles) - 1e-9).abs() < 1e-15);
            let (lo, hi) = shape.bounds();
            assert!((lo[0] - 1e-6).abs() < 1e-12 && (hi[0] - 1.001e-3).abs() < 1e-9 && (hi[2] - 3e-3).abs() < 1e-9);
            // written as a mesh, it is read back as it is
            assert_eq!(serde_json::from_str::<Shape>(&serde_json::to_string(&shape).unwrap()).unwrap(), shape);
        }
        std::fs::remove_dir_all(&dir).unwrap();
        let err = serde_json::from_str::<Shape>(r#"{"type": "stl", "path": "/nonexistent/part.stl"}"#).unwrap_err().to_string();
        assert!(err.contains("reading /nonexistent/part.stl"), "{err}");
        assert!(serde_json::from_str::<Shape>(r#"{"type": "mesh", "vertices": [[0,0,0],[1,0,0],[0,1,0]], "triangles": [[0,1,3]]}"#).is_err());
    }

    #[test]
    fn snap_lines_of_a_manhattan_polygon() {
        let l = Shape::Prism { polygon: vec![[0.0, 0.0], [0.6, 0.0], [0.6, 0.2], [0.2, 0.2], [0.2, 0.7], [0.0, 0.7]], span: [-0.5, 0.25], axis: "z".into() };
        let s = l.snap_lines();
        for v in [0.0, 0.6, 0.2] {
            assert!(s[0].iter().any(|x| (x - v).abs() < 1e-12));
        }
        for v in [0.0, 0.2, 0.7] {
            assert!(s[1].iter().any(|x| (x - v).abs() < 1e-12));
        }
        assert_eq!(s[2], vec![-0.5, 0.25]);
    }
}
