//! Shapes and their voxelisation: the fraction of every grid cell that a
//! shape covers.
//!
//! MEMS are made of patterned layers, so the shapes are those of a layout
//! with a layer stack: boxes, polygons extruded along an axis, cylinders
//! (and rings) and spheres. Boxes and polygons are rasterised exactly
//! (polygon clipping against each cell); curved shapes to a part in ten
//! thousand of a cell.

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
}

impl TryFrom<ShapeIn> for Shape {
    type Error = String;
    fn try_from(s: ShapeIn) -> Result<Shape, String> {
        let name = |a: usize| ["x", "y", "z"][a].to_string();
        Ok(match s {
            ShapeIn::Box { min, max } => Shape::Box { min, max },
            ShapeIn::Sphere { center, radius } => Shape::Sphere { center, radius },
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
        }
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
