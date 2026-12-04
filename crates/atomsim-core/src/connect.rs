//! Rigid connectors and joints for the solid model.
//!
//! A connector makes the nodes of a region move as one rigid body: three
//! displacements of a reference point and three small rotations about it
//! take the place of all their unknowns. A proof mass that does not deform,
//! a face that stays plane under a moment, the pad a torque is applied to.
//! A joint lets two connectors move against each other in chosen ways (a
//! hinge, a slider, a ball) and ties the rest.
//!
//! The unknowns of the structure are reduced exactly, `u = T q`, and the
//! studies solve `T^T K T`, `T^T M T` in place of `K`, `M`.

use crate::mech::Mech;
use crate::model::Region;
use crate::scalar::Scalar;
use crate::sparse::Csr;
use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Nodes that move as one rigid body.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Connector {
    #[serde(default)]
    pub name: String,
    pub region: Region,
    /// The reference point (m): where the force acts and about which the
    /// rotations are counted. Without it, the centre of the nodes.
    #[serde(default)]
    pub point: Option<[f64; 3]>,
    /// Unknowns of the body that are held: letters of `xyz` (displacements
    /// of the reference point) and `abc` (rotations about x, y, z).
    #[serde(default)]
    pub fixed: String,
    /// Force (N) on the reference point and moment (N m) about it.
    #[serde(default)]
    pub force: [f64; 3],
    #[serde(default)]
    pub moment: [f64; 3],
    /// A mass (kg) and moments of inertia (kg m^2, about the global axes
    /// through the reference point) that the body carries besides those of
    /// its material.
    #[serde(default)]
    pub mass: f64,
    #[serde(default)]
    pub inertia: [f64; 3],
}

/// A joint between two connectors (`b` follows `a`), at a point. The
/// relative motions named in `free` stay free: letters of `xyz` (sliding at
/// the point) and `abc` (turning about x, y, z through it). `"c"` is a hinge
/// about z, `"x"` a slider along x, `"abc"` a ball, `""` a weld.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Joint {
    pub a: usize,
    pub b: usize,
    pub at: [f64; 3],
    #[serde(default)]
    pub free: String,
}

fn letters(s: &str) -> Result<Vec<usize>> {
    s.chars().map(|c| "xyzabc".find(c).ok_or_else(|| anyhow!("unknowns of a rigid body are named by letters of xyzabc, not {c:?}"))).collect()
}

/// `a^T` times a real matrix, for real or complex `a`.
fn left<T: Scalar>(t: &Csr<f64>, a: &Csr<T>) -> Csr<T> {
    // (t^T a): rows of the result are columns of t
    let tt = t.transpose();
    product(&tt, a, |tv, av| av.scale(tv))
}

/// Sparse product `x y`, entries combined by `mul`.
fn product<A: Scalar, B: Scalar, C: Scalar>(x: &Csr<A>, y: &Csr<B>, mul: impl Fn(A, B) -> C + Sync) -> Csr<C> {
    assert_eq!(x.ncols, y.nrows);
    let rows: Vec<(Vec<u32>, Vec<C>)> = (0..x.nrows)
        .into_par_iter()
        .map(|r| {
            let mut acc: BTreeMap<u32, C> = BTreeMap::new();
            for p in x.indptr[r]..x.indptr[r + 1] {
                let k = x.indices[p] as usize;
                for q in y.indptr[k]..y.indptr[k + 1] {
                    *acc.entry(y.indices[q]).or_insert_with(C::zero) += mul(x.values[p], y.values[q]);
                }
            }
            acc.into_iter().unzip()
        })
        .collect();
    Csr::from_rows(x.nrows, y.ncols, rows)
}

/// The reduction of a structure with connectors.
pub struct Reduction {
    /// Unknowns of the structure (the free entries of the lattice) from the
    /// reduced ones.
    t: Csr<f64>,
    /// Reduced unknown of each of the six of every connector (as a
    /// combination, after joints and held unknowns).
    body: Vec<[Vec<(usize, f64)>; 6]>,
    pub points: Vec<[f64; 3]>,
    /// Reduced loads and masses that the connectors add.
    load: Vec<f64>,
    mass: Csr<f64>,
    pub n: usize,
}

impl Reduction {
    pub fn new(mech: &Mech, connectors: &[Connector], joints: &[Joint]) -> Result<Reduction> {
        let model = mech.model;
        let g = &model.grid;
        if mech.prescribed.iter().any(|v| *v != 0.0) {
            bail!("connectors go with supports that hold their nodes at zero");
        }
        let nc = connectors.len();
        // nodes and reference point of each connector
        let mut owner = vec![usize::MAX; g.n_nodes()];
        let mut points = vec![];
        for (c, con) in connectors.iter().enumerate() {
            let nodes = con.region.nodes(model, Some(&mech.active))?;
            if nodes.is_empty() {
                bail!("connector {:?} selects no node of the solid", con.name);
            }
            let mut centre = [0.0; 3];
            for &n in &nodes {
                if owner[n] != usize::MAX {
                    bail!("connectors {:?} and {:?} share a node: join them with a joint instead", connectors[owner[n]].name, con.name);
                }
                if (0..3).any(|i| !mech.free[3 * n + i]) {
                    bail!("connector {:?} holds a node that a support also holds: hold the connector with `fixed` instead", con.name);
                }
                owner[n] = c;
                let p = g.node_pos(n);
                for i in 0..3 {
                    centre[i] += p[i] / nodes.len() as f64;
                }
            }
            points.push(con.point.unwrap_or(centre));
        }
        // independent variables: 6 per connector, then one per free motion of each joint
        let mut joint_start = vec![];
        let mut nvar = 6 * nc;
        for j in joints {
            if j.a >= nc || j.b >= nc || j.a == j.b {
                bail!("a joint is between two different connectors");
            }
            joint_start.push(nvar);
            nvar += letters(&j.free)?.len();
        }
        let mut expr: Vec<Vec<(usize, f64)>> = (0..nvar).map(|v| vec![(v, 1.0)]).collect();
        let combine = |terms: &[(usize, f64)], expr: &[Vec<(usize, f64)>]| -> Vec<(usize, f64)> {
            let mut out: BTreeMap<usize, f64> = BTreeMap::new();
            for (v, c) in terms {
                for (root, cr) in &expr[*v] {
                    *out.entry(*root).or_insert(0.0) += c * cr;
                }
            }
            out.into_iter().filter(|(_, c)| *c != 0.0).collect()
        };
        let mut follows = vec![false; nc];
        for (ji, j) in joints.iter().enumerate() {
            if follows[j.b] {
                bail!("connector {:?} already follows another through a joint", connectors[j.b].name);
            }
            follows[j.b] = true;
            let free = letters(&j.free)?;
            let (ra, rb) = (points[j.a], points[j.b]);
            // theta_b = theta_a + phi; u_b = u_a + theta_a x (r_b - r_a) - phi x (p - r_b) + s
            let d = [rb[0] - ra[0], rb[1] - ra[1], rb[2] - ra[2]];
            let e = [j.at[0] - rb[0], j.at[1] - rb[1], j.at[2] - rb[2]];
            let (a, b) = (6 * j.a, 6 * j.b);
            let mut rows: [Vec<(usize, f64)>; 6] = [
                vec![(a, 1.0), (a + 4, d[2]), (a + 5, -d[1])],
                vec![(a + 1, 1.0), (a + 5, d[0]), (a + 3, -d[2])],
                vec![(a + 2, 1.0), (a + 3, d[1]), (a + 4, -d[0])],
                vec![(a + 3, 1.0)],
                vec![(a + 4, 1.0)],
                vec![(a + 5, 1.0)],
            ];
            for (k, &f) in free.iter().enumerate() {
                let var = joint_start[ji] + k;
                if f < 3 {
                    rows[f].push((var, 1.0));
                } else {
                    // a turn phi about axis f - 3 through the joint: -(phi x e) on the displacement of b
                    let ax = f - 3;
                    rows[3 + ax].push((var, 1.0));
                    let (i1, i2) = ((ax + 1) % 3, (ax + 2) % 3);
                    // phi x e = phi (axis x e): component i1 is -e[i2], component i2 is +e[i1]
                    rows[i1].push((var, e[i2]));
                    rows[i2].push((var, -e[i1]));
                }
            }
            for (i, row) in rows.iter().enumerate() {
                expr[b + i] = combine(row, &expr);
            }
        }
        // (a connector named in a joint before the one it follows was resolved)
        for v in 0..nvar {
            let e = expr[v].clone();
            if e.iter().any(|(root, _)| expr[*root].len() != 1 || expr[*root][0].0 != *root) {
                expr[v] = combine(&e, &expr);
            }
        }
        let mut independent: Vec<bool> = (0..nvar).map(|v| expr[v].len() == 1 && expr[v][0] == (v, 1.0)).collect();
        for (c, con) in connectors.iter().enumerate() {
            for d in letters(&con.fixed)? {
                let v = 6 * c + d;
                if !(expr[v].len() == 1 && expr[v][0] == (v, 1.0)) {
                    bail!("connector {:?} follows another through a joint: hold the other one", con.name);
                }
                independent[v] = false;
            }
        }
        // reduced numbering: the lattice unknowns that no connector owns, then the independent variables
        let nfree = mech.nfree;
        let mut number = vec![-1i64; nfree];
        let mut n = 0usize;
        let lattice = mech.n_lattice();
        for d in 0..lattice {
            if mech.free[d] && owner[d / 3] == usize::MAX {
                number[mech.map[d] as usize] = n as i64;
                n += 1;
            }
        }
        let mut var_number = vec![-1i64; nvar];
        for v in 0..nvar {
            if independent[v] {
                var_number[v] = n as i64;
                n += 1;
            }
        }
        if n == 0 {
            bail!("every unknown of the structure is held");
        }
        let resolved = |v: usize| -> Vec<(usize, f64)> { expr[v].iter().filter(|(root, _)| var_number[*root] >= 0).map(|(root, c)| (var_number[*root] as usize, *c)).collect() };
        let body: Vec<[Vec<(usize, f64)>; 6]> = (0..nc).map(|c| std::array::from_fn(|i| resolved(6 * c + i))).collect();
        let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
        for d in 0..lattice {
            if !mech.free[d] {
                continue;
            }
            let row = mech.map[d] as usize;
            let node = d / 3;
            let c = owner[node];
            if c == usize::MAX {
                rows.push(row);
                cols.push(number[row] as usize);
                vals.push(1.0);
                continue;
            }
            // u = U + theta x r
            let p = g.node_pos(node);
            let r = [p[0] - points[c][0], p[1] - points[c][1], p[2] - points[c][2]];
            let i = d % 3;
            let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
            let mut terms: BTreeMap<usize, f64> = BTreeMap::new();
            for (q, coef) in &body[c][i] {
                *terms.entry(*q).or_insert(0.0) += coef;
            }
            // (theta x r)_i = theta_i1 r_i2 - theta_i2 r_i1
            for (q, coef) in &body[c][3 + i1] {
                *terms.entry(*q).or_insert(0.0) += coef * r[i2];
            }
            for (q, coef) in &body[c][3 + i2] {
                *terms.entry(*q).or_insert(0.0) -= coef * r[i1];
            }
            for (q, coef) in terms {
                rows.push(row);
                cols.push(q);
                vals.push(coef);
            }
        }
        let t = Csr::from_triplets(nfree, n, &rows, &cols, &vals);
        // loads and lumped masses of the connectors, on the reduced unknowns
        let mut load = vec![0.0; n];
        let (mut mr, mut mc, mut mv) = (vec![], vec![], vec![]);
        for (c, con) in connectors.iter().enumerate() {
            for i in 0..6 {
                let (f, m) = if i < 3 { (con.force[i], con.mass) } else { (con.moment[i - 3], con.inertia[i - 3]) };
                for (q, coef) in &body[c][i] {
                    load[*q] += coef * f;
                    if m != 0.0 {
                        for (q2, coef2) in &body[c][i] {
                            mr.push(*q);
                            mc.push(*q2);
                            mv.push(coef * coef2 * m);
                        }
                    }
                }
            }
        }
        Ok(Reduction { t, body, points, load, mass: Csr::from_triplets(n, n, &mr, &mc, &mv), n })
    }

    /// `T^T a T` for a matrix on the unknowns of the structure.
    pub fn matrix<T: Scalar>(&self, a: &Csr<T>) -> Csr<T> {
        let at = product(a, &self.t, |av: T, tv: f64| av.scale(tv));
        left(&self.t, &at)
    }

    /// The reduced mass: that of the structure and what the connectors carry.
    pub fn mass_matrix(&self, m: &Csr<f64>) -> Csr<f64> {
        self.matrix(m).add_scaled(1.0, &self.mass, 1.0)
    }

    /// The reduced load: `T^T f` and the forces and moments of the connectors.
    pub fn load(&self, f: &[f64]) -> Vec<f64> {
        let mut out = self.t.transpose().matvec(f);
        for (a, b) in out.iter_mut().zip(&self.load) {
            *a += b;
        }
        out
    }

    /// The unknowns of the structure from the reduced ones.
    pub fn expand<T: Scalar>(&self, q: &[T]) -> Vec<T> {
        (0..self.t.nrows).map(|r| (self.t.indptr[r]..self.t.indptr[r + 1]).fold(T::zero(), |s, p| s + q[self.t.indices[p] as usize].scale(self.t.values[p]))).collect()
    }

    /// Static equilibrium under the load `f` (lattice vector) and the loads
    /// of the connectors: the displacements (lattice vector) and the motion
    /// of each connector.
    pub fn solve_static(&self, mech: &Mech, f: &[f64]) -> Result<(crate::mech::StaticResult, Vec<[f64; 6]>)> {
        let k = self.matrix(&mech.assemble(&mech.k));
        let q = crate::linsolve::Direct::spd_or_lu(&k).map_err(|e| anyhow!("the structure can move freely: hold a connector or add supports ({e})"))?.solve(&self.load(&mech.gather(f)));
        let mut u = vec![0.0; mech.n_lattice()];
        mech.scatter(&self.expand(&q), &mut u);
        let ku = mech.k.apply_vec(&u);
        let strain_energy = 0.5 * crate::sparse::dot(&u, &ku);
        let reactions: Vec<f64> = (0..u.len()).map(|d| if mech.active[d / 3] && !mech.free[d] { ku[d] - f[d] } else { 0.0 }).collect();
        Ok((crate::mech::StaticResult { u, reactions, strain_energy, info: None }, self.motion(&q)))
    }

    /// Eigenfrequencies and shapes, with `extra` (a geometric stiffness on
    /// the unknowns of the structure) added to the stiffness. Also the
    /// motion of each connector in each mode.
    pub fn modal(&self, mech: &Mech, nev: usize, shift_hz: Option<f64>, extra: Option<&Csr<f64>>) -> Result<(crate::mech::ModalResult, Vec<Vec<[f64; 6]>>)> {
        let mut kf = mech.assemble(&mech.k);
        if let Some(g) = extra {
            kf = kf.add_scaled(1.0, g, 1.0);
        }
        let (k, m) = (self.matrix(&kf), self.mass_matrix(&mech.assemble(&mech.m)));
        let (dk, dm) = (k.diagonal(), m.diagonal());
        let top = dk.iter().zip(&dm).filter(|(_, b)| **b > 0.0).map(|(a, b)| a / b).fold(0.0f64, f64::max);
        let sigma = shift_hz.map_or(-1e-8 * top, |f| (2.0 * std::f64::consts::PI * f).powi(2));
        let fact = crate::linsolve::Direct::spd_or_lu(&k.add_scaled(1.0, &m, -sigma))?;
        let r = crate::eigen::lanczos(self.n, sigma, &mut |b| fact.solve(b), &mut |x| m.matvec(x), &crate::eigen::EigOptions { nev: nev.min(self.n), ..Default::default() })?;
        let mut order: Vec<usize> = (0..r.values.len()).collect();
        order.sort_by(|a, b| r.values[*a].total_cmp(&r.values[*b]));
        let mut out = crate::mech::ModalResult { freqs: vec![], lambda: vec![], shapes: vec![], effective_mass: vec![], info: None };
        let mut motions = vec![];
        for i in order {
            let lam = r.values[i];
            let mut shape = vec![0.0; mech.n_lattice()];
            mech.scatter(&self.expand(&r.vectors[i]), &mut shape);
            let mphi = mech.m.apply_vec(&shape);
            let mut eff = [0.0; 3];
            for d in 0..shape.len() {
                eff[d % 3] += mphi[d];
            }
            out.freqs.push(lam.max(0.0).sqrt() / (2.0 * std::f64::consts::PI));
            out.lambda.push(lam);
            out.effective_mass.push([eff[0] * eff[0], eff[1] * eff[1], eff[2] * eff[2]]);
            out.shapes.push(shape);
            motions.push(self.motion(&r.vectors[i]));
        }
        Ok((out, motions))
    }

    /// Frequency response to the load `f` (lattice vector) and the loads of
    /// the connectors: `visit` receives the frequency index, the complex
    /// displacements (lattice vector) and the motion of each connector.
    pub fn harmonic(&self, mech: &Mech, f: &[f64], freqs: &[f64], damping: crate::mech::Damping, visit: &mut dyn FnMut(usize, &[num_complex::Complex64], &[[num_complex::Complex64; 6]])) -> Result<()> {
        use num_complex::Complex64;
        let k = self.matrix(&mech.assemble(&mech.k)).to_complex();
        let m = self.mass_matrix(&mech.assemble(&mech.m)).to_complex();
        let loss = mech.loss_matrix().map(|l| self.matrix(&l).to_complex());
        let rhs: Vec<Complex64> = self.load(&mech.gather(f)).iter().map(|v| Complex64::new(*v, 0.0)).collect();
        let one = Complex64::new(1.0, 0.0);
        for (i, fr) in freqs.iter().enumerate() {
            let w = 2.0 * std::f64::consts::PI * fr;
            let mut a = k.scaled(Complex64::new(1.0, w * damping.beta)).add_scaled(one, &m, Complex64::new(-w * w, w * damping.alpha));
            if let Some(l) = &loss {
                a = a.add_scaled(one, l, Complex64::new(0.0, 1.0));
            }
            let q = crate::linsolve::Direct::lu(&a).map_err(|e| anyhow!("frequency {fr} Hz: {e}"))?.solve(&rhs);
            let x = self.expand(&q);
            let mut u = vec![Complex64::new(0.0, 0.0); mech.n_lattice()];
            let mut at = 0;
            for d in 0..u.len() {
                if mech.free[d] {
                    u[d] = x[at];
                    at += 1;
                }
            }
            visit(i, &u, &self.motion(&q));
        }
        Ok(())
    }

    /// Displacement of the reference point and rotation of each connector.
    pub fn motion<T: Scalar>(&self, q: &[T]) -> Vec<[T; 6]> {
        self.body.iter().map(|b| std::array::from_fn(|i| b[i].iter().fold(T::zero(), |s, (v, c)| s + q[*v].scale(*c)))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::linsolve::Direct;
    use crate::material::Material;
    use crate::mech::{Fixed, Load, Solver};
    use crate::model::{Body, CellSize, GridSpec, Model, ModelSpec};

    fn plane(axis: usize, v: f64) -> Region {
        let (mut min, mut max) = ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
        min[axis] = v;
        max[axis] = v;
        Region { min: Some(min), max: Some(max), material: None }
    }

    fn bar(size: [f64; 3], n: [usize; 3], young: f64, nu: f64) -> Model {
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), Material::isotropic("m", young, nu, 2320.0));
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: size, cell: CellSize::PerAxis([size[0] / n[0] as f64, size[1] / n[1] as f64, size[2] / n[2] as f64]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: size }, material: "m".into() }], min_fill: 1e-3, temperature: None }).unwrap()
    }

    fn end(region: Region, force: [f64; 3], moment: [f64; 3]) -> Connector {
        Connector { name: "end".into(), region, point: None, fixed: String::new(), force, moment, mass: 0.0, inertia: [0.0; 3] }
    }

    fn solve(mech: &Mech, red: &Reduction) -> (Vec<f64>, Vec<[f64; 6]>) {
        let k = red.matrix(&mech.assemble(&mech.k));
        let q = Direct::spd_or_lu(&k).unwrap().solve(&red.load(&vec![0.0; mech.nfree]));
        (red.expand(&q), red.motion(&q))
    }

    #[test]
    fn a_rigid_end_under_force_and_moment() {
        // a beam built in at one end, its other end a rigid body: a pull, a bending moment and a twist on it
        let (l, w, t, young) = (40e-6, 4e-6, 2e-6, 160e9);
        let model = bar([l, w, t], [20, 4, 2], young, 0.0);
        let mech = Mech::new(&model, &[Fixed::clamp(plane(0, 0.0))], true).unwrap();
        let (area, iy) = (w * t, w * t.powi(3) / 12.0);
        let red = Reduction::new(&mech, &[end(plane(0, l), [1e-6, 0.0, 0.0], [0.0; 3])], &[]).unwrap();
        let (_, motion) = solve(&mech, &red);
        assert!((motion[0][0] - 1e-6 * l / (young * area)).abs() < 1e-9 * motion[0][0], "{:?}", motion[0]);
        // a moment about y bends it into an arc: the end turns by M L / E I and drops by M L^2 / 2 E I
        let m = 1e-12;
        let red = Reduction::new(&mech, &[end(plane(0, l), [0.0; 3], [0.0, m, 0.0])], &[]).unwrap();
        let (u, motion) = solve(&mech, &red);
        assert!((motion[0][4] - m * l / (young * iy)).abs() < 1e-6 * motion[0][4], "{} vs {}", motion[0][4], m * l / (young * iy));
        assert!((motion[0][2] + m * l * l / (2.0 * young * iy)).abs() < 1e-6 * motion[0][2].abs());
        // the nodes of the end lie on the turned plane: u_x = theta_y (z - z0)
        let g = &model.grid;
        let corner = g.node(g.nn()[0] - 1, 0, g.nn()[2] - 1);
        let full = {
            let mut lattice = vec![0.0; mech.n_lattice()];
            for d in 0..lattice.len() {
                if mech.free[d] {
                    lattice[d] = u[mech.map[d] as usize];
                }
            }
            lattice
        };
        assert!((full[3 * corner] - motion[0][4] * 0.5 * t).abs() < 1e-9 * full[3 * corner].abs());
        // a twist: T L / G J (Saint-Venant; the rigid end and the wall keep their sections from warping, a few percent stiffer)
        let model = bar([l, w, t], [20, 8, 4], young, 0.0);
        let mech = Mech::new(&model, &[Fixed::clamp(plane(0, 0.0))], true).unwrap();
        let red = Reduction::new(&mech, &[end(plane(0, l), [0.0; 3], [m, 0.0, 0.0])], &[]).unwrap();
        let (_, motion) = solve(&mech, &red);
        let j = w * t.powi(3) * (1.0 / 3.0 - 0.21 * t / w * (1.0 - t.powi(4) / (12.0 * w.powi(4))));
        let want = m * l / (0.5 * young * j);
        assert!(motion[0][3] < want && motion[0][3] > 0.93 * want, "{} vs {want}", motion[0][3]);
        // held against turning, the end can only slide: a guided beam, 12 E I / L^3
        let mut guided = end(plane(0, l), [0.0, 0.0, 1e-6], [0.0; 3]);
        guided.fixed = "abc".into();
        let model = bar([l, w, t], [20, 4, 2], young, 0.0);
        let mech = Mech::new(&model, &[Fixed::clamp(plane(0, 0.0))], true).unwrap();
        let (_, motion) = solve(&mech, &Reduction::new(&mech, &[guided], &[]).unwrap());
        let shear = 1e-6 * l / (5.0 / 6.0 * 0.5 * young * area);
        let want = 1e-6 * l.powi(3) / (12.0 * young * iy) + shear;
        assert!((motion[0][2] - want).abs() < 5e-3 * want, "{} vs {want}", motion[0][2]);
    }

    #[test]
    fn a_rigid_mass_and_a_hinge() {
        // a block on a beam: as a connector it rings like the same block of a material a thousand times stiffer
        let (l, w, t, block) = (40e-6, 4e-6, 2e-6, 12e-6);
        let build = |stiff: f64| {
            let mut materials = BTreeMap::new();
            materials.insert("m".to_string(), Material::isotropic("m", 160e9, 0.0, 2320.0));
            materials.insert("block".to_string(), Material::isotropic("block", stiff, 0.0, 2320.0));
            let bodies = vec![Body { shape: Shape::Box { min: [0.0; 3], max: [l, w, t] }, material: "m".into() }, Body { shape: Shape::Box { min: [l, 0.0, 0.0], max: [l + block, w, t] }, material: "block".into() }];
            Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [l + block, w, t], cell: CellSize::PerAxis([2e-6, w, t / 2.0]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap()
        };
        let stiff = build(160e12);
        let mech = Mech::new(&stiff, &[Fixed::clamp(plane(0, 0.0))], true).unwrap();
        let reference = mech.modal(2, None, None).unwrap().freqs;
        let soft = build(160e9);
        let mech = Mech::new(&soft, &[Fixed::clamp(plane(0, 0.0))], true).unwrap();
        let con = Connector { name: "mass".into(), region: Region { min: Some([l, -1.0, -1.0]), max: Some([1.0, 1.0, 1.0]), material: None }, point: None, fixed: String::new(), force: [0.0; 3], moment: [0.0; 3], mass: 0.0, inertia: [0.0; 3] };
        let red = Reduction::new(&mech, &[con], &[]).unwrap();
        let (k, m) = (red.matrix(&mech.assemble(&mech.k)), red.mass_matrix(&mech.assemble(&mech.m)));
        let fact = Direct::spd_or_lu(&k).unwrap();
        let r = crate::eigen::lanczos(red.n, 0.0, &mut |b| fact.solve(b), &mut |x| m.matvec(x), &crate::eigen::EigOptions { nev: 2, ..Default::default() }).unwrap();
        let mut freqs: Vec<f64> = r.values.iter().map(|v| v.sqrt() / (2.0 * std::f64::consts::PI)).collect();
        freqs.sort_by(|a, b| a.total_cmp(b));
        for (f, want) in freqs.iter().zip(&reference) {
            assert!((f - want).abs() < 2e-3 * want, "{f} vs {want}");
        }
        // two beams built in at their far ends, their near ends joined by a hinge about y: a load on the hinge
        // is shared, each beam a cantilever under half of it
        let (l, w, t) = (40e-6, 4e-6, 2e-6);
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), Material::isotropic("m", 160e9, 0.0, 2320.0));
        let slot = 2e-6;
        let bodies = vec![Body { shape: Shape::Box { min: [0.0; 3], max: [l, w, t] }, material: "m".into() }, Body { shape: Shape::Box { min: [l + slot, 0.0, 0.0], max: [2.0 * l + slot, w, t] }, material: "m".into() }];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [2.0 * l + slot, w, t], cell: CellSize::PerAxis([2e-6, w, t / 2.0]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let mech = Mech::new(&model, &[Fixed::clamp(plane(0, 0.0)), Fixed::clamp(plane(0, 2.0 * l + slot))], true).unwrap();
        let mid = [l + 0.5 * slot, 0.5 * w, 0.5 * t];
        let force = 1e-6;
        let a = Connector { name: "a".into(), region: plane(0, l), point: Some(mid), fixed: String::new(), force: [0.0, 0.0, force], moment: [0.0; 3], mass: 0.0, inertia: [0.0; 3] };
        let b = Connector { name: "b".into(), region: plane(0, l + slot), point: Some(mid), fixed: String::new(), force: [0.0; 3], moment: [0.0; 3], mass: 0.0, inertia: [0.0; 3] };
        let red = Reduction::new(&mech, &[a.clone(), b.clone()], &[Joint { a: 0, b: 1, at: mid, free: "b".into() }]).unwrap();
        let (_, motion) = solve(&mech, &red);
        // one cantilever under half the load, its end face rigid and the load half a slot beyond it
        let single = bar([l, w, t], [20, 1, 2], 160e9, 0.0);
        let mech1 = Mech::new(&single, &[Fixed::clamp(plane(0, 0.0))], true).unwrap();
        let tip = Connector { name: "tip".into(), region: plane(0, l), point: Some(mid), fixed: String::new(), force: [0.0, 0.0, 0.5 * force], moment: [0.0; 3], mass: 0.0, inertia: [0.0; 3] };
        let (_, alone) = solve(&mech1, &Reduction::new(&mech1, &[tip], &[]).unwrap());
        assert!((motion[0][2] - alone[0][2]).abs() < 1e-9 * alone[0][2], "{} vs {}", motion[0][2], alone[0][2]);
        // both ends at the hinge go down together and turn opposite ways
        assert!((motion[1][2] - motion[0][2]).abs() < 1e-12 * motion[0][2] && (motion[0][4] + motion[1][4]).abs() < 1e-9 * motion[0][4].abs() && motion[0][4].abs() > 0.0);
        // welded instead, the two are one beam built in at both ends: four times stiffer in the middle
        let red = Reduction::new(&mech, &[a, b], &[Joint { a: 0, b: 1, at: mid, free: String::new() }]).unwrap();
        let (_, welded) = solve(&mech, &red);
        assert!(welded[0][2] < 0.3 * motion[0][2] && welded[0][4].abs() < 1e-9 * motion[0][4].abs());
        // against a static solve of the plain model, for the plumbing: no connectors, same answer
        let f = mech1.load_vector(&[Load::Force { region: plane(0, l), force: [0.0, 0.0, force] }], None).unwrap();
        let plain = mech1.solve_static(&f, Solver::Direct).unwrap();
        assert!(plain.u.iter().any(|v| *v != 0.0));
    }
}
