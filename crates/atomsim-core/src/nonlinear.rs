//! Nonlinear statics of the solid: large deflection, materials that yield,
//! creep, relax or stretch like rubber, and contact.
//!
//! The element is the brick of the linear studies taken to finite
//! displacements: the Green-Lagrange strain of the total Lagrangian
//! description, with the nine incompatible modes kept as an enhanced
//! displacement gradient (Simo and Armero) and solved for inside each
//! element. At small displacements with a linear material it is the linear
//! element, entry for entry. Each Gauss point carries its own state (plastic
//! strain, back stress, the stresses of the viscoelastic branches), so a
//! section that yields through part of its thickness is resolved by the
//! points across it.
//!
//! Equilibrium is found by Newton's method with a line search on the
//! residual; contact by penalties that are corrected until nothing
//! penetrates (the augmented Lagrangian).

use crate::blockop::BlockOp;
use crate::element::{gauss_points, shape};
use crate::linsolve::Direct;
use crate::material::Material;
pub use crate::material::{Creep, Hyperelastic, Plasticity};
use crate::mech::Mech;
use crate::model::{FaceDir, Region, face_center, neighbour};
use crate::scalar::dense_solve;
use crate::sparse::Csr;
use anyhow::{Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// How a material answers a strain at a point.
#[derive(Clone, Debug)]
pub enum Law {
    /// `S = C (E - strains without stress)`.
    Elastic,
    /// An isotropic solid that yields at the von Mises stress
    /// `yield_stress` and hardens linearly: `isotropic` widens the yield
    /// surface, `kinematic` moves it (Pa per unit plastic strain).
    Plastic { bulk: f64, shear: f64, yield_stress: f64, isotropic: f64, kinematic: f64 },
    /// A rubber-like solid: the energy
    /// `c10 (I1 - 3) + c01 (I2 - 3) + c20 (I1 - 3)^2 + c30 (I1 - 3)^3 + bulk (J - 1)^2 / 2`
    /// of the volume-preserving invariants (neo-Hooke, Mooney-Rivlin, Yeoh).
    Hyper { c10: f64, c01: f64, c20: f64, c30: f64, bulk: f64 },
    /// A solid that relaxes: branches `(share, time)` of its stiffness decay.
    Visco { branches: Vec<[f64; 2]> },
}

/// What a Gauss point remembers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointState {
    /// Strain taken on without stress: plastic, creep (Voigt, engineering shears).
    pub inelastic: [f64; 6],
    /// Accumulated plastic strain.
    pub plastic: f64,
    /// Back stress of kinematic hardening.
    pub back: [f64; 6],
    /// Viscoelasticity: the unrelaxed stress of the last step and the stress
    /// of each branch.
    pub instant: [f64; 6],
    pub branches: Vec<[f64; 6]>,
    /// The stress of the last evaluation (second Piola-Kirchhoff).
    pub stress: [f64; 6],
}

const UNIT: [f64; 6] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];

fn times(c: &[[f64; 6]; 6], e: &[f64; 6]) -> [f64; 6] {
    let mut s = [0.0; 6];
    for i in 0..6 {
        for j in 0..6 {
            s[i] += c[i][j] * e[j];
        }
    }
    s
}

/// Second Piola-Kirchhoff stress of the rubber-like energy for the
/// Green-Lagrange strain `e`.
fn hyper_stress(c10: f64, c01: f64, c20: f64, c30: f64, bulk: f64, e: &[f64; 6]) -> [f64; 6] {
    // right Cauchy-Green tensor C = 2 E + 1
    let c = [[2.0 * e[0] + 1.0, e[5], e[4]], [e[5], 2.0 * e[1] + 1.0, e[3]], [e[4], e[3], 2.0 * e[2] + 1.0]];
    let det = c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1]) - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0]) + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0]);
    let j = det.max(1e-300).sqrt();
    let inv = |a: usize, b: usize| {
        let (p, q, r, s) = ((a + 1) % 3, (a + 2) % 3, (b + 1) % 3, (b + 2) % 3);
        (c[p][r] * c[q][s] - c[p][s] * c[q][r]) / det
    };
    let i1 = c[0][0] + c[1][1] + c[2][2];
    let mut cc = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            cc += c[a][b] * c[a][b];
        }
    }
    let i2 = 0.5 * (i1 * i1 - cc);
    let (j23, j43) = (j.powf(-2.0 / 3.0), j.powf(-4.0 / 3.0));
    let x = j23 * i1 - 3.0;
    let w1 = c10 + 2.0 * c20 * x + 3.0 * c30 * x * x;
    let mut s = [0.0; 6];
    for (v, (a, b)) in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)].into_iter().enumerate() {
        let d = if a == b { 1.0 } else { 0.0 };
        let ci = inv(a, b);
        s[v] = 2.0 * w1 * j23 * (d - i1 / 3.0 * ci) + 2.0 * c01 * j43 * (i1 * d - c[a][b] - 2.0 * i2 / 3.0 * ci) + bulk * (j - 1.0) * j * ci;
    }
    s
}

/// The answer of a material point: the stress for the strain `e`
/// (Green-Lagrange, Voigt with engineering shears), its slope against the
/// strain, and the state after a step of `dt` from `old`. `c` is the
/// stiffness, `free` a strain taken on without stress (thermal), `first`
/// a stress that is there before any strain (residual).
pub fn respond(law: &Law, c: &[[f64; 6]; 6], e: &[f64; 6], free: &[f64; 6], first: &[f64; 6], old: &PointState, dt: f64) -> ([f64; 6], [[f64; 6]; 6], PointState) {
    let mut new = old.clone();
    let elastic: [f64; 6] = std::array::from_fn(|i| e[i] - free[i] - old.inelastic[i]);
    let (s, d) = match law {
        Law::Elastic => {
            let t = times(c, &elastic);
            (std::array::from_fn(|i| t[i] + first[i]), *c)
        }
        Law::Plastic { bulk, shear, yield_stress, isotropic, kinematic } => {
            let t = times(c, &elastic);
            let trial: [f64; 6] = std::array::from_fn(|i| t[i] + first[i]);
            let mean = (trial[0] + trial[1] + trial[2]) / 3.0;
            let xi: [f64; 6] = std::array::from_fn(|i| trial[i] - mean * UNIT[i] - old.back[i]);
            let norm = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2] + 2.0 * (xi[3] * xi[3] + xi[4] * xi[4] + xi[5] * xi[5])).sqrt();
            let radius = (2.0f64 / 3.0).sqrt() * (yield_stress + isotropic * old.plastic);
            let over = norm - radius;
            // (a point that sits on the yield surface, as after a plastic step, starts the next step elastically:
            // with the plastic slope an unloading would overshoot into yield the other way)
            if over <= 1e-9 * radius {
                (trial, *c)
            } else {
                // back to the yield surface along its normal (radial return)
                let dg = over / (2.0 * shear + 2.0 / 3.0 * (isotropic + kinematic));
                let n: [f64; 6] = std::array::from_fn(|i| xi[i] / norm);
                let s: [f64; 6] = std::array::from_fn(|i| trial[i] - 2.0 * shear * dg * n[i]);
                for i in 0..6 {
                    new.inelastic[i] += dg * n[i] * if i < 3 { 1.0 } else { 2.0 };
                    new.back[i] += 2.0 / 3.0 * kinematic * dg * n[i];
                }
                new.plastic += (2.0f64 / 3.0).sqrt() * dg;
                let theta = 1.0 - 2.0 * shear * dg / norm;
                let bar = 1.0 / (1.0 + (isotropic + kinematic) / (3.0 * shear)) - (1.0 - theta);
                let mut d = [[0.0; 6]; 6];
                for i in 0..6 {
                    for j in 0..6 {
                        let dev = if i < 3 && j < 3 { if i == j { 2.0 / 3.0 } else { -1.0 / 3.0 } } else if i == j { 0.5 } else { 0.0 };
                        d[i][j] = bulk * UNIT[i] * UNIT[j] + 2.0 * shear * theta * dev - 2.0 * shear * bar * n[i] * n[j];
                    }
                }
                (s, d)
            }
        }
        Law::Hyper { c10, c01, c20, c30, bulk } => {
            let s = hyper_stress(*c10, *c01, *c20, *c30, *bulk, e);
            // the slope by central differences of the stress
            let mut d = [[0.0; 6]; 6];
            let step = 1e-6;
            for k in 0..6 {
                let (mut up, mut down) = (*e, *e);
                up[k] += step;
                down[k] -= step;
                let (a, b) = (hyper_stress(*c10, *c01, *c20, *c30, *bulk, &up), hyper_stress(*c10, *c01, *c20, *c30, *bulk, &down));
                for i in 0..6 {
                    d[i][k] = (a[i] - b[i]) / (2.0 * step);
                }
            }
            // (differences leave the slope symmetric to eight digits; the tangent wants it exactly so)
            for i in 0..6 {
                for k in 0..i {
                    let m = 0.5 * (d[i][k] + d[k][i]);
                    d[i][k] = m;
                    d[k][i] = m;
                }
            }
            (s, d)
        }
        Law::Visco { branches } => {
            let instant = times(c, &elastic);
            if new.branches.len() != branches.len() {
                new.branches = vec![[0.0; 6]; branches.len()];
            }
            let mut left = 1.0;
            let mut slope = 0.0;
            let mut s = [0.0; 6];
            for (b, [share, time]) in branches.iter().enumerate() {
                left -= share;
                // the branch decays over the step and takes its share of the new instant stress
                let x = dt / time;
                let (decay, gain) = if x > 1e-12 { ((-x).exp(), share * (1.0 - (-x).exp()) / x) } else { (1.0, *share) };
                let before = old.branches.get(b).copied().unwrap_or([0.0; 6]);
                for i in 0..6 {
                    new.branches[b][i] = decay * before[i] + gain * (instant[i] - old.instant[i]);
                    s[i] += new.branches[b][i];
                }
                slope += gain;
            }
            for i in 0..6 {
                s[i] += left * instant[i] + first[i];
            }
            new.instant = instant;
            let mut d = *c;
            for row in d.iter_mut() {
                for v in row.iter_mut() {
                    *v *= left + slope;
                }
            }
            (s, d)
        }
    };
    new.stress = s;
    (s, d, new)
}

/// The law of a material, from its properties.
pub fn law_of(m: &Material) -> Result<Law> {
    let Some(c) = &m.stiffness else { bail!("material {:?} is not a solid", m.name) };
    if let Some(h) = &m.hyperelastic {
        if !(h.bulk > 0.0) || !(h.c10 + h.c01 > 0.0) {
            bail!("material {:?}: a rubber-like solid needs a positive bulk modulus and c10 + c01 > 0", m.name);
        }
        return Ok(Law::Hyper { c10: h.c10, c01: h.c01, c20: h.c20, c30: h.c30, bulk: h.bulk });
    }
    if let Some(p) = &m.plasticity {
        // isotropic elasticity: c44 = (c11 - c12) / 2
        let (shear, lame) = (c[3][3], c[0][1]);
        if (c[0][0] - c[0][1] - 2.0 * c[3][3]).abs() > 1e-6 * c[0][0] || (c[1][1] - c[0][0]).abs() > 1e-6 * c[0][0] || (c[4][4] - c[3][3]).abs() > 1e-6 * c[0][0] {
            bail!("material {:?}: plasticity goes with isotropic elasticity", m.name);
        }
        if !(p.yield_stress > 0.0) || p.hardening < 0.0 || p.kinematic < 0.0 {
            bail!("material {:?}: plasticity needs a positive yield stress and hardening moduli of zero or more", m.name);
        }
        return Ok(Law::Plastic { bulk: lame + 2.0 / 3.0 * shear, shear, yield_stress: p.yield_stress, isotropic: p.hardening, kinematic: p.kinematic });
    }
    if !m.viscoelastic.is_empty() {
        let total: f64 = m.viscoelastic.iter().map(|b| b[0]).sum();
        if m.viscoelastic.iter().any(|b| !(b[0] > 0.0 && b[1] > 0.0)) || total >= 1.0 {
            bail!("material {:?}: the viscoelastic branches need positive shares that sum to less than 1, and positive times", m.name);
        }
        return Ok(Law::Visco { branches: m.viscoelastic.clone() });
    }
    Ok(Law::Elastic)
}

/// What one element needs for an evaluation.
pub struct ElementInput<'a> {
    pub h: [f64; 3],
    pub law: &'a Law,
    pub c: &'a [[f64; 6]; 6],
    /// Strain without stress (thermal) and stress without strain (residual).
    pub free: [f64; 6],
    pub first: [f64; 6],
    /// Finite displacements (Green-Lagrange strain) or the small-strain element.
    pub large: bool,
    /// The incompatible modes.
    pub enhanced: bool,
    pub dt: f64,
}

/// Internal forces (24), tangent stiffness (24 x 24, when asked for) and
/// the states of the eight Gauss points for the nodal displacements `ue`.
/// `alpha` holds the amplitudes of the nine incompatible modes: the value
/// of the last evaluation is the first guess, the solved one comes back.
pub fn element(inp: &ElementInput, ue: &[f64; 24], alpha: &mut [f64; 9], old: &[PointState; 8], tangent: bool) -> ([f64; 24], Option<Vec<f64>>, [PointState; 8]) {
    let h = inp.h;
    let detj = h[0] * h[1] * h[2] * 0.125;
    let gp = gauss_points();
    let nm = if inp.enhanced { 3 } else { 0 };
    // gradients of the eight shape functions and of the three modes at each point
    let mut grads = [[[0.0; 3]; 11]; 8];
    for q in 0..8 {
        let (_, g) = shape(h, gp[q]);
        grads[q][..8].copy_from_slice(&g);
        for m in 0..3 {
            grads[q][8 + m][m] = -4.0 * gp[q][m] / h[m];
        }
    }
    // deformation gradient and strain at a point
    let kinematics = |q: usize, alpha: &[f64; 9]| -> ([[f64; 3]; 3], [f64; 6]) {
        let mut hh = [[0.0; 3]; 3];
        for k in 0..8 + nm {
            for i in 0..3 {
                let v = if k < 8 { ue[3 * k + i] } else { alpha[3 * (k - 8) + i] };
                if v != 0.0 {
                    for j in 0..3 {
                        hh[i][j] += v * grads[q][k][j];
                    }
                }
            }
        }
        let mut e = [hh[0][0], hh[1][1], hh[2][2], hh[1][2] + hh[2][1], hh[0][2] + hh[2][0], hh[0][1] + hh[1][0]];
        let mut f = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        if inp.large {
            for i in 0..3 {
                for j in 0..3 {
                    f[i][j] += hh[i][j];
                }
            }
            for (v, (a, b)) in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)].into_iter().enumerate() {
                let quad = hh[0][a] * hh[0][b] + hh[1][a] * hh[1][b] + hh[2][a] * hh[2][b];
                e[v] += if a == b { 0.5 * quad } else { quad };
            }
        }
        (f, e)
    };
    // variation of the strain with the displacement along i of a "node" with gradient g
    let column = |f: &[[f64; 3]; 3], g: &[f64; 3], i: usize| -> [f64; 6] { [f[i][0] * g[0], f[i][1] * g[1], f[i][2] * g[2], f[i][1] * g[2] + f[i][2] * g[1], f[i][0] * g[2] + f[i][2] * g[0], f[i][0] * g[1] + f[i][1] * g[0]] };
    // residual and stiffness over the "nodes" lo..hi (8..11: the modes alone)
    let integrate = |alpha: &[f64; 9], lo: usize, hi: usize, stiffness: bool| -> (Vec<f64>, Vec<f64>, [PointState; 8]) {
        let n = 3 * (hi - lo);
        let mut r = vec![0.0; n];
        let mut k = vec![0.0; if stiffness { n * n } else { 0 }];
        let mut states: [PointState; 8] = Default::default();
        for q in 0..8 {
            let (f, e) = kinematics(q, alpha);
            let (s, d, state) = respond(inp.law, inp.c, &e, &inp.free, &inp.first, &old[q], inp.dt);
            states[q] = state;
            let mut b = vec![[0.0; 6]; n];
            for kk in lo..hi {
                for i in 0..3 {
                    b[3 * (kk - lo) + i] = column(&f, &grads[q][kk], i);
                }
            }
            for (p, bp) in b.iter().enumerate() {
                r[p] += detj * (bp[0] * s[0] + bp[1] * s[1] + bp[2] * s[2] + bp[3] * s[3] + bp[4] * s[4] + bp[5] * s[5]);
            }
            if stiffness {
                let db: Vec<[f64; 6]> = b.iter().map(|bp| times(&d, bp)).collect();
                for p in 0..n {
                    for t in 0..n {
                        let mut v = 0.0;
                        for c in 0..6 {
                            v += b[p][c] * db[t][c];
                        }
                        k[p * n + t] += detj * v;
                    }
                }
                if inp.large {
                    // the stress acting through the rotation of the element: g_k . S g_l on equal directions
                    let st = [[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]];
                    for ka in lo..hi {
                        let ga = &grads[q][ka];
                        let sg = [st[0][0] * ga[0] + st[0][1] * ga[1] + st[0][2] * ga[2], st[1][0] * ga[0] + st[1][1] * ga[1] + st[1][2] * ga[2], st[2][0] * ga[0] + st[2][1] * ga[1] + st[2][2] * ga[2]];
                        for kb in lo..hi {
                            let gb = &grads[q][kb];
                            let v = detj * (sg[0] * gb[0] + sg[1] * gb[1] + sg[2] * gb[2]);
                            for i in 0..3 {
                                k[(3 * (ka - lo) + i) * n + 3 * (kb - lo) + i] += v;
                            }
                        }
                    }
                }
            }
        }
        (r, k, states)
    };
    if nm > 0 {
        // the modes are in balance on their own: nine equations inside the element
        let size = ue.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for _ in 0..25 {
            let (r, mut k, _) = integrate(alpha, 8, 11, true);
            let mut step: Vec<f64> = r.iter().map(|v| -v).collect();
            if !dense_solve(&mut k, 9, &mut step, 1) {
                break;
            }
            let mut moved = 0.0f64;
            for i in 0..9 {
                alpha[i] += step[i];
                moved = moved.max(step[i].abs());
            }
            if moved <= 1e-13 * (size + alpha.iter().fold(0.0f64, |m, v| m.max(v.abs()))) + 1e-300 {
                break;
            }
        }
    }
    let (r, k, states) = integrate(alpha, 0, 8 + nm, tangent);
    let mut force = [0.0; 24];
    force.copy_from_slice(&r[..24]);
    if !tangent {
        return (force, None, states);
    }
    let n = 24 + 3 * nm;
    let mut kc = vec![0.0; 576];
    for p in 0..24 {
        kc[p * 24..(p + 1) * 24].copy_from_slice(&k[p * n..p * n + 24]);
    }
    if nm > 0 {
        // K = Kuu - Kua Kaa^-1 Kau
        let mut kaa = vec![0.0; 81];
        let mut x = vec![0.0; 9 * 24];
        for a in 0..9 {
            for b in 0..9 {
                kaa[a * 9 + b] = k[(24 + a) * n + 24 + b];
            }
            for t in 0..24 {
                x[a * 24 + t] = k[(24 + a) * n + t];
            }
        }
        if dense_solve(&mut kaa, 9, &mut x, 24) {
            for p in 0..24 {
                for t in 0..24 {
                    let mut v = 0.0;
                    for a in 0..9 {
                        v += k[p * n + 24 + a] * x[a * 24 + t];
                    }
                    kc[p * 24 + t] -= v;
                }
            }
        }
    }
    (force, Some(kc), states)
}

/// A rigid wall parallel to faces of the structure, `gap` beyond them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stop {
    /// The faces of the structure whose centres lie in this region.
    pub region: Region,
    /// Which faces (`z-`: the underside meets a wall below it).
    pub face: String,
    /// Distance from the faces to the wall (m).
    pub gap: f64,
}

/// Faces of the structure that look at each other across a gap along one
/// axis and may close it: the two sides of a slot, a beam above a pad.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Contact {
    /// Both faces lie in this region.
    #[serde(default)]
    pub region: Region,
    /// The axis across the gap (`"x"`, `"y"`, `"z"`).
    pub axis: String,
    /// A layer on the faces (roughness, a stop bump) that keeps them this
    /// far apart when they touch (m).
    #[serde(default)]
    pub offset: f64,
}

/// One pair that may touch: the distance `gap + u[upper] - u[lower]` stays
/// at zero or above (a missing side is a wall).
#[derive(Clone, Debug)]
struct Pair {
    lower: Option<usize>,
    upper: Option<usize>,
    gap: f64,
    /// Penalty stiffness (N/m).
    stiffness: f64,
}

/// What is out of balance at every entry: the internal forces less the
/// load, with each touching pair pushed apart by its force.
fn out_of_balance(pairs: &[Pair], f_int: &[f64], f_ext: &[f64], forces: &[f64]) -> Vec<f64> {
    let mut r: Vec<f64> = f_int.iter().zip(f_ext).map(|(a, b)| a - b).collect();
    for (p, force) in pairs.iter().zip(forces) {
        if let Some(d) = p.lower {
            r[d] += force;
        }
        if let Some(d) = p.upper {
            r[d] -= force;
        }
    }
    r
}

/// What a step of the nonlinear solve reports.
#[derive(Clone, Debug, Default)]
pub struct StepInfo {
    pub iterations: usize,
    /// Residual force over the scale of the forces at the end.
    pub residual: f64,
    /// Pairs in contact, their total force (N) and what still penetrates (m).
    pub touching: usize,
    pub contact_force: f64,
    pub penetration: f64,
}

/// The nonlinear problem of a structure.
pub struct Nonlinear<'a, 'm> {
    pub mech: &'a Mech<'m>,
    /// Finite displacements.
    pub large: bool,
    /// Include the residual stresses of the materials.
    pub residual_stress: bool,
    laws: Vec<Law>,
    /// The solid elements, the amplitudes of their modes and the states of their points.
    elems: Vec<usize>,
    alpha: Vec<[f64; 9]>,
    state: Vec<[PointState; 8]>,
    trial: Vec<[PointState; 8]>,
    /// The states before the last step.
    before: Vec<[PointState; 8]>,
    pairs: Vec<Pair>,
    /// Contact forces carried over from the last correction of the penalties.
    held: Vec<f64>,
    /// Whether every element answers linearly (then the lattice operator serves).
    linear: bool,
    pub tol: f64,
    pub max_iter: usize,
}

impl<'a, 'm> Nonlinear<'a, 'm> {
    pub fn new(mech: &'a Mech<'m>, large: bool, stops: &[Stop], contacts: &[Contact]) -> Result<Nonlinear<'a, 'm>> {
        let model = mech.model;
        let g = &model.grid;
        let laws: Vec<Law> = model.materials.iter().map(|m| if m.is_solid() { law_of(m) } else { Ok(Law::Elastic) }).collect::<Result<_>>()?;
        let elems: Vec<usize> = (0..g.n_elems()).filter(|e| mech.k.eidx[*e] != 0).collect();
        // (a material that creeps has a state even while its law is the elastic one)
        let linear = !large && elems.iter().all(|e| matches!(laws[model.mat[*e] as usize - 1], Law::Elastic) && model.material(*e).unwrap().creep.is_none());
        // penalty: a thousand times the stiffness that a node has by itself
        let diag = mech.k.diagonal();
        let mut pairs = vec![];
        for s in stops {
            let dir = FaceDir::parse(&s.face)?;
            if !(s.gap >= 0.0) {
                bail!("the gap of a stop must be zero or more");
            }
            let bx = s.region.aabb();
            let mut seen = std::collections::BTreeSet::new();
            for e in (0..g.n_elems()).filter(|&e| mech.k.eidx[e] != 0 && bx.contains(face_center(g, e, dir), g.tol()) && !neighbour(g, e, dir).is_some_and(|o| mech.k.eidx[o] != 0)) {
                let nodes = g.elem_nodes(e);
                for a in dir.local_nodes() {
                    seen.insert(nodes[a]);
                }
            }
            if seen.is_empty() {
                bail!("a stop finds no free {} face of the structure in its region", s.face);
            }
            for n in seen {
                let d = 3 * n + dir.axis;
                // the wall lies beyond the face: above a face that looks up, below one that looks down
                pairs.push(if dir.plus { Pair { lower: Some(d), upper: None, gap: s.gap, stiffness: 1e3 * diag[d] } } else { Pair { lower: None, upper: Some(d), gap: s.gap, stiffness: 1e3 * diag[d] } });
            }
        }
        for c in contacts {
            let axis = ["x", "y", "z"].iter().position(|a| *a == c.axis).ok_or_else(|| anyhow::anyhow!("a contact lies across x, y or z, not {:?}", c.axis))?;
            let bx = c.region.aabb();
            let nn = g.nn();
            let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
            let node_at = |along: usize, p: usize, q: usize| {
                let mut ijk = [0; 3];
                ijk[axis] = along;
                ijk[ua] = p;
                ijk[va] = q;
                g.node(ijk[0], ijk[1], ijk[2])
            };
            // whether a solid element holds the edge from a node to the next along the axis
            let bridged = |along: usize, p: usize, q: usize| {
                let ne = g.ne();
                for dp in 0..2usize {
                    for dq in 0..2usize {
                        if p + dp < 1 || q + dq < 1 || p + dp - 1 >= ne[ua] || q + dq - 1 >= ne[va] {
                            continue;
                        }
                        let mut ijk = [0; 3];
                        ijk[axis] = along;
                        ijk[ua] = p + dp - 1;
                        ijk[va] = q + dq - 1;
                        if mech.k.eidx[g.elem(ijk[0], ijk[1], ijk[2])] != 0 {
                            return true;
                        }
                    }
                }
                false
            };
            let before = pairs.len();
            for p in 0..nn[ua] {
                for q in 0..nn[va] {
                    let mut below: Option<usize> = None;
                    for along in 0..nn[axis] {
                        let node = node_at(along, p, q);
                        if !mech.active[node] {
                            continue;
                        }
                        if let Some(b) = below {
                            // a gap: no solid joins the two nodes
                            if !(b..along).any(|s| bridged(s, p, q)) {
                                let (lo, hi) = (node_at(b, p, q), node);
                                if bx.contains(g.node_pos(lo), g.tol()) && bx.contains(g.node_pos(hi), g.tol()) {
                                    let (dl, dh) = (3 * lo + axis, 3 * hi + axis);
                                    let gap = g.node_pos(hi)[axis] - g.node_pos(lo)[axis] - c.offset;
                                    if gap < 0.0 {
                                        bail!("the offset of a contact is larger than the gap between its faces");
                                    }
                                    pairs.push(Pair { lower: Some(dl), upper: Some(dh), gap, stiffness: 1e3 * diag[dl].max(diag[dh]) });
                                }
                            }
                        }
                        below = Some(along);
                    }
                }
            }
            if pairs.len() == before {
                bail!("a contact finds no faces that look at each other along {} in its region", c.axis);
            }
        }
        let n = elems.len();
        let held = vec![0.0; pairs.len()];
        Ok(Nonlinear { mech, large, residual_stress: false, laws, alpha: vec![[0.0; 9]; n], state: vec![Default::default(); n], trial: vec![Default::default(); n], before: vec![Default::default(); n], elems, pairs, held, linear, tol: 1e-8, max_iter: 60 })
    }

    /// Number of pairs that may touch.
    pub fn n_pairs(&self) -> usize {
        self.pairs.len()
    }

    /// Internal forces of the displacement `u` (lattice vector) and, when
    /// asked for, the tangent stiffness as a lattice operator. `delta_t` is
    /// the temperature rise of each element, `dt` the time step.
    fn internal(&mut self, u: &[f64], delta_t: Option<&[f64]>, dt: f64, tangent: bool) -> (Vec<f64>, Option<BlockOp<f64>>) {
        let mech = self.mech;
        let model = mech.model;
        let g = &model.grid;
        if self.linear && delta_t.is_none() && !self.residual_stress {
            return (mech.k.apply_vec(u), if tangent { Some(mech.k.clone()) } else { None });
        }
        let (large, residual, laws) = (self.large, self.residual_stress, &self.laws);
        let results: Vec<([f64; 24], Option<Vec<f64>>, [PointState; 8], [f64; 9])> = self
            .elems
            .par_iter()
            .zip(self.alpha.par_iter())
            .zip(self.state.par_iter())
            .map(|((&e, alpha), old)| {
                let mat = model.material(e).unwrap();
                let c = mat.stiffness.as_ref().unwrap();
                let rise = delta_t.map_or(0.0, |d| d[e]);
                let inp = ElementInput {
                    h: g.elem_size(e),
                    law: &laws[model.mat[e] as usize - 1],
                    c,
                    free: [mat.expansion[0] * rise, mat.expansion[1] * rise, mat.expansion[2] * rise, 0.0, 0.0, 0.0],
                    first: if residual { mat.residual_stress } else { [0.0; 6] },
                    large,
                    enhanced: mech.incompatible,
                    dt,
                };
                let mut a = *alpha;
                let (f, k, states) = element(&inp, &mech.elem_u(e, u), &mut a, old, tangent);
                (f, k, states, a)
            })
            .collect();
        let mut f = vec![0.0; u.len()];
        let mut table = Vec::with_capacity(if tangent { results.len() * 576 } else { 0 });
        let mut eidx = vec![0u32; g.n_elems()];
        for (q, ((fe, ke, states, a), &e)) in results.into_iter().zip(&self.elems).enumerate() {
            let fill = model.fill[e] as f64;
            for (l, n) in g.elem_nodes(e).into_iter().enumerate() {
                for i in 0..3 {
                    f[3 * n + i] += fill * fe[3 * l + i];
                }
            }
            if let Some(ke) = ke {
                table.extend_from_slice(&ke);
                eidx[e] = q as u32 + 1;
            }
            self.trial[q] = states;
            self.alpha[q] = a;
        }
        let op = if tangent { Some(BlockOp { nn: g.nn(), dr: 3, dc: 3, kron: false, eidx, escale: mech.k.escale.clone(), table }) } else { None };
        (f, op)
    }

    /// Force of each pair that touches at the displacement `u`.
    fn contact_forces(&self, u: &[f64]) -> Vec<f64> {
        self.pairs
            .iter()
            .zip(&self.held)
            .map(|(p, held)| {
                let distance = p.gap + p.upper.map_or(0.0, |d| u[d]) - p.lower.map_or(0.0, |d| u[d]);
                (held - p.stiffness * distance).max(0.0)
            })
            .collect()
    }

    /// Equilibrium under the load `f_ext` (lattice vector) with the
    /// prescribed displacements of the constraints times `factor`, starting
    /// from `u`, which receives the result. The states of the material are
    /// those of the last call; this one moves them on by `dt`.
    pub fn equilibrium(&mut self, u: &mut [f64], f_ext: &[f64], factor: f64, delta_t: Option<&[f64]>, dt: f64) -> Result<StepInfo> {
        let mech = self.mech;
        let n = u.len();
        let norm_free = |r: &[f64]| (0..n).filter(|d| mech.free[*d]).map(|d| r[d] * r[d]).sum::<f64>().sqrt();
        // supports that move: the rest of the structure follows them first along the tangent of where it is
        let moved: Vec<f64> = (0..n).map(|d| if mech.free[d] { 0.0 } else { factor * mech.prescribed[d] - u[d] }).collect();
        if moved.iter().any(|v| *v != 0.0) && mech.nfree > 0 {
            let (f_int, op) = self.internal(u, delta_t, dt, true);
            let op = op.unwrap();
            let carried = op.apply_vec(&moved);
            let r = out_of_balance(&self.pairs, &f_int, f_ext, &self.contact_forces(u));
            let rhs: Vec<f64> = (0..n).filter(|d| mech.free[*d]).map(|d| -r[d] - carried[d]).collect();
            if let Ok(fact) = Direct::spd_or_lu(&mech.assemble(&op)) {
                let x = fact.solve(&rhs);
                let mut q = 0;
                for d in 0..n {
                    if mech.free[d] {
                        if x[q].is_finite() {
                            u[d] += x[q];
                        }
                        q += 1;
                    }
                }
            }
        }
        for d in 0..n {
            if !mech.free[d] {
                u[d] = factor * mech.prescribed[d];
            }
        }
        let mut info = StepInfo::default();
        // corrections of the penalties until nothing penetrates
        for correction in 0..if self.pairs.is_empty() { 1 } else { 30 } {
            let mut scale = 0.0f64;
            let (mut last, mut stalled) = (f64::INFINITY, 0);
            for it in 0..self.max_iter {
                let (f_int, op) = self.internal(u, delta_t, dt, true);
                let forces = self.contact_forces(u);
                let r = out_of_balance(&self.pairs, &f_int, f_ext, &forces);
                // the scale of the forces: the load, the reactions and the forces of contact
                let reactions = (0..n).filter(|d| mech.active[d / 3] && !mech.free[*d]).map(|d| r[d] * r[d]).sum::<f64>().sqrt();
                scale = scale.max(norm_free(f_ext)).max(reactions).max(forces.iter().map(|v| v * v).sum::<f64>().sqrt());
                let r0 = norm_free(&r);
                info.iterations += 1;
                info.residual = r0 / scale.max(1e-300);
                if r0 <= self.tol * scale || (scale == 0.0 && r0 == 0.0) {
                    break;
                }
                // Three iterations without gain at a small residual: the balance is as close as the arithmetic
                // allows (stiffnesses many orders apart leave it short of the tolerance).
                stalled = if r0 > 0.5 * last { stalled + 1 } else { 0 };
                last = r0;
                if stalled >= 3 && r0 <= 1e-5 * scale {
                    break;
                }
                if it + 1 == self.max_iter {
                    bail!("no equilibrium after {} iterations (forces out of balance by {:.2e} of their scale): take smaller load steps", self.max_iter, info.residual);
                }
                let mut k = mech.assemble(op.as_ref().unwrap());
                let active: Vec<&Pair> = self.pairs.iter().zip(&forces).filter(|(_, f)| **f > 0.0).map(|(p, _)| p).collect();
                if !active.is_empty() {
                    let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
                    for p in active {
                        let ends = [p.lower.map(|d| (mech.map[d], 1.0)), p.upper.map(|d| (mech.map[d], -1.0))];
                        for a in ends.iter().flatten() {
                            for b in ends.iter().flatten() {
                                if a.0 >= 0 && b.0 >= 0 {
                                    rows.push(a.0 as usize);
                                    cols.push(b.0 as usize);
                                    vals.push(p.stiffness * a.1 * b.1);
                                }
                            }
                        }
                    }
                    k = k.add_scaled(1.0, &Csr::from_triplets(mech.nfree, mech.nfree, &rows, &cols, &vals), 1.0);
                }
                let rhs: Vec<f64> = (0..n).filter(|d| mech.free[*d]).map(|d| -r[d]).collect();
                let x = Direct::spd_or_lu(&k)?.solve(&rhs);
                let mut step = vec![0.0; n];
                let mut q = 0;
                for d in 0..n {
                    if mech.free[d] {
                        step[d] = x[q];
                        q += 1;
                    }
                }
                // How far along the step: to where the forces out of balance do no more work on it. (Their norm
                // is a poor guide for a thin structure that turns: a good step first stretches it.)
                let work = |r: &[f64]| (0..n).filter(|d| mech.free[*d]).map(|d| r[d] * step[d]).sum::<f64>();
                let w0 = work(&r);
                // the zero of the work lies between `near` (where it still has the sign of the start) and `far`
                let (mut near, mut w_near) = (0.0, w0);
                let mut far: Option<(f64, f64)> = None;
                let mut length = 1.0;
                for search in 0..10 {
                    let trial: Vec<f64> = (0..n).map(|d| u[d] + length * step[d]).collect();
                    let (f_trial, _) = self.internal(&trial, delta_t, dt, false);
                    let rt = out_of_balance(&self.pairs, &f_trial, f_ext, &self.contact_forces(&trial));
                    let w = work(&rt);
                    let sound = rt.iter().all(|v| v.is_finite());
                    if sound && (w0 >= 0.0 || w.abs() <= 0.5 * w0.abs() || (w * w0 > 0.0 && far.is_none()) || search == 9) {
                        u.copy_from_slice(&trial);
                        break;
                    }
                    if search == 9 {
                        bail!("the step of the solver leaves the range of the material (a cell turned inside out): take smaller load steps");
                    }
                    if !sound {
                        far = Some((length, -w0));
                    } else if w * w0 > 0.0 {
                        (near, w_near) = (length, w);
                    } else {
                        far = Some((length, w));
                    }
                    let (end, w_end) = far.unwrap();
                    length = near + (end - near) * (w_near / (w_near - w_end)).clamp(0.1, 0.9);
                }
            }
            if self.pairs.is_empty() {
                break;
            }
            // what still penetrates: carry the forces over and push again
            let forces = self.contact_forces(u);
            let mut deepest = 0.0f64;
            let mut size = 0.0f64;
            for (p, force) in self.pairs.iter().zip(&forces) {
                let distance = p.gap + p.upper.map_or(0.0, |d| u[d]) - p.lower.map_or(0.0, |d| u[d]);
                if *force > 0.0 {
                    deepest = deepest.max(-distance);
                }
                size = size.max(p.gap);
            }
            let reach = u.iter().fold(size, |m, v| m.max(v.abs()));
            info.touching = forces.iter().filter(|f| **f > 0.0).count();
            info.contact_force = forces.iter().sum();
            info.penetration = deepest.max(0.0);
            let settled = self.held.iter().zip(&forces).all(|(a, b)| (a - b).abs() <= 1e-6 * forces.iter().fold(1e-300f64, |m, v| m.max(*v)));
            self.held = forces;
            if deepest <= 1e-9 * reach.max(1e-300) || settled {
                break;
            }
            if correction == 29 {
                bail!("the contact did not settle: {:.2e} m still penetrate", deepest);
            }
        }
        // the step is taken: the material remembers
        if !self.linear {
            self.internal(u, delta_t, dt, false);
            self.before.clone_from(&self.state);
            self.state.clone_from(&self.trial);
        }
        Ok(info)
    }

    /// Let the creep of a time `dt` at the present stresses pass into the
    /// states (forward Euler). Returns the largest increment of creep strain
    /// over the elastic strain of its point, a measure of how well the step
    /// resolves the creep.
    pub fn creep(&mut self, dt: f64, temperature: f64) -> f64 {
        let model = self.mech.model;
        let mut worst = 0.0f64;
        // (the step that follows starts from these states)
        for (q, &e) in self.elems.iter().enumerate() {
            let mat = model.material(e).unwrap();
            let Some(creep) = &mat.creep else { continue };
            let shear = mat.stiffness.as_ref().unwrap()[3][3];
            let thermal = if creep.activation != 0.0 { (-creep.activation / temperature).exp() } else { 1.0 };
            for p in self.state[q].iter_mut() {
                let s = p.stress;
                let mean = (s[0] + s[1] + s[2]) / 3.0;
                let dev: [f64; 6] = std::array::from_fn(|i| s[i] - mean * UNIT[i]);
                let mises = (1.5 * (dev[0] * dev[0] + dev[1] * dev[1] + dev[2] * dev[2] + 2.0 * (dev[3] * dev[3] + dev[4] * dev[4] + dev[5] * dev[5]))).sqrt();
                if mises == 0.0 {
                    continue;
                }
                // rate of the equivalent creep strain, shared out along the deviator
                let rate = creep.coefficient * mises.powf(creep.exponent) * thermal;
                for i in 0..6 {
                    p.inelastic[i] += dt * rate * 1.5 * dev[i] / mises * if i < 3 { 1.0 } else { 2.0 };
                }
                worst = worst.max(dt * rate / (mises / (3.0 * shear)));
            }
        }
        worst
    }

    /// How fast the creep runs against the elastic strain it relieves, at
    /// the present stresses (1/s): a time step should be a small fraction
    /// of the inverse.
    pub fn creep_pace(&self, temperature: f64) -> f64 {
        let model = self.mech.model;
        let mut pace = 0.0f64;
        for (q, &e) in self.elems.iter().enumerate() {
            let mat = model.material(e).unwrap();
            let Some(creep) = &mat.creep else { continue };
            let shear = mat.stiffness.as_ref().unwrap()[3][3];
            let thermal = if creep.activation != 0.0 { (-creep.activation / temperature).exp() } else { 1.0 };
            for p in &self.state[q] {
                let s = p.stress;
                let mean = (s[0] + s[1] + s[2]) / 3.0;
                let mises = (1.5 * ((s[0] - mean).powi(2) + (s[1] - mean).powi(2) + (s[2] - mean).powi(2) + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]))).sqrt();
                if mises > 0.0 {
                    pace = pace.max(creep.coefficient * mises.powf(creep.exponent) * thermal / (mises / (3.0 * shear)));
                }
            }
        }
        pace
    }

    /// Whether a material of the structure creeps.
    pub fn creeps(&self) -> bool {
        self.elems.iter().any(|e| self.mech.model.material(*e).unwrap().creep.is_some())
    }

    /// The tangent stiffness at the displacement `u`, on the unknowns.
    pub fn tangent(&mut self, u: &[f64], delta_t: Option<&[f64]>) -> Csr<f64> {
        let (_, op) = self.internal(u, delta_t, 0.0, true);
        self.mech.assemble(op.as_ref().unwrap())
    }

    /// Reactions at the constrained entries for the displacement `u` and
    /// the load `f_ext` (lattice vector).
    ///
    /// Call it for the displacement of the last equilibrium, with its time
    /// step: the material is asked again for the step it has just taken, so
    /// the states it remembers are those of the step before.
    pub fn reactions(&mut self, u: &[f64], f_ext: &[f64], delta_t: Option<&[f64]>, dt: f64) -> Vec<f64> {
        let mech = self.mech;
        let f_int = if self.linear && delta_t.is_none() && !self.residual_stress {
            mech.k.apply_vec(u)
        } else {
            // the forces of the step just taken: from the states before it
            let now = std::mem::replace(&mut self.state, self.before.clone());
            let (f, _) = self.internal(u, delta_t, dt, false);
            self.state = now;
            f
        };
        (0..u.len()).map(|d| if mech.active[d / 3] && !mech.free[d] { f_int[d] - f_ext[d] } else { 0.0 }).collect()
    }

    /// Mean over the Gauss points of each element: the stress (second
    /// Piola-Kirchhoff: the true stress in the turned axes of the material
    /// while strains are small) and the accumulated plastic strain.
    pub fn element_fields(&self) -> (Vec<[f64; 6]>, Vec<f64>) {
        let ne = self.mech.model.grid.n_elems();
        let (mut stress, mut plastic) = (vec![[0.0; 6]; ne], vec![0.0; ne]);
        for (q, &e) in self.elems.iter().enumerate() {
            for p in &self.state[q] {
                for i in 0..6 {
                    stress[e][i] += p.stress[i] / 8.0;
                }
                plastic[e] += p.plastic / 8.0;
            }
        }
        (stress, plastic)
    }

    /// Force on each node from the pairs in contact (lattice vector).
    pub fn contact_field(&self, u: &[f64]) -> Vec<f64> {
        let mut f = vec![0.0; u.len()];
        for (p, force) in self.pairs.iter().zip(self.contact_forces(u)) {
            if let Some(d) = p.lower {
                f[d] -= force;
            }
            if let Some(d) = p.upper {
                f[d] += force;
            }
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::elastic_brick;
    use crate::geometry::Shape;
    use crate::material::library;
    use crate::mech::{Fixed, Load};
    use crate::model::{Body, CellSize, GridSpec, Model, ModelSpec};
    use std::collections::BTreeMap;

    fn bar(size: [f64; 3], n: [usize; 3], m: Material) -> Model {
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), m);
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: size, cell: CellSize::PerAxis([size[0] / n[0] as f64, size[1] / n[1] as f64, size[2] / n[2] as f64]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: size }, material: "m".into() }], min_fill: 1e-3, temperature: None }).unwrap()
    }

    fn plane(axis: usize, v: f64) -> Region {
        let (mut min, mut max) = ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
        min[axis] = v;
        max[axis] = v;
        Region { min: Some(min), max: Some(max), material: None }
    }

    /// Supports that leave a bar along x free to strain: x held at x = 0, y at y = 0, z at z = 0.
    fn sliding() -> Vec<Fixed> {
        vec![Fixed::along(plane(0, 0.0), "x"), Fixed::along(plane(1, 0.0), "y"), Fixed::along(plane(2, 0.0), "z")]
    }

    fn held(axis: usize, at: f64, value: f64) -> Fixed {
        let mut v = [0.0; 3];
        v[axis] = value;
        Fixed { region: plane(axis, at), dofs: ["x", "y", "z"][axis].into(), value: v }
    }

    fn noise(n: usize, size: f64) -> Vec<f64> {
        let mut seed = 0x2545f4914f6cdd1du64;
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * size
            })
            .collect()
    }

    #[test]
    fn the_element_at_rest_is_the_linear_one() {
        let c = library("silicon").unwrap().stiffness.unwrap();
        let h = [2e-6, 3e-6, 0.5e-6];
        for enhanced in [true, false] {
            let linear = elastic_brick::<f64>(h, &c, enhanced);
            let top = linear.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for large in [false, true] {
                let inp = ElementInput { h, law: &Law::Elastic, c: &c, free: [0.0; 6], first: [0.0; 6], large, enhanced, dt: 0.0 };
                let (f, k, _) = element(&inp, &[0.0; 24], &mut [0.0; 9], &Default::default(), true);
                let k = k.unwrap();
                assert!(f.iter().all(|v| *v == 0.0));
                for (a, b) in k.iter().zip(&linear) {
                    assert!((a - b).abs() < 1e-9 * top, "{a} vs {b}");
                }
            }
            // small strains: the forces are the linear ones, whatever the displacement
            let u: [f64; 24] = noise(24, 1e-9).try_into().unwrap();
            let inp = ElementInput { h, law: &Law::Elastic, c: &c, free: [0.0; 6], first: [0.0; 6], large: false, enhanced, dt: 0.0 };
            let (f, _, _) = element(&inp, &u, &mut [0.0; 9], &Default::default(), false);
            for a in 0..24 {
                let want: f64 = (0..24).map(|b| linear[a * 24 + b] * u[b]).sum();
                assert!((f[a] - want).abs() < 1e-9 * top * 1e-9, "{} vs {want}", f[a]);
            }
        }
    }

    #[test]
    fn the_tangent_is_the_slope_of_the_forces() {
        let iso = Material::isotropic("m", 100e9, 0.3, 2000.0);
        let c = iso.stiffness.unwrap();
        let h = [1e-6, 1.5e-6, 0.7e-6];
        let laws = [
            ("elastic", Law::Elastic, 0.05),
            ("rubber", Law::Hyper { c10: 3e5, c01: 1e5, c20: 2e4, c30: 0.0, bulk: 5e7 }, 0.2),
            ("plastic", Law::Plastic { bulk: 100e9 / (3.0 * 0.4), shear: 100e9 / 2.6, yield_stress: 2e8, isotropic: 5e9, kinematic: 3e9 }, 0.05),
            ("relaxing", Law::Visco { branches: vec![[0.3, 1e-3], [0.2, 1e-2]] }, 0.05),
        ];
        for (name, law, size) in &laws {
            for large in [true, false] {
                let inp = ElementInput { h, law, c: &c, free: [1e-3, 1e-3, 1e-3, 0.0, 0.0, 0.0], first: [1e6, 0.0, -2e6, 0.0, 3e5, 0.0], large, enhanced: true, dt: 2e-3 };
                let u: [f64; 24] = noise(24, size * 1e-6).try_into().unwrap();
                let old: [PointState; 8] = Default::default();
                let mut alpha = [0.0; 9];
                let (_, k, _) = element(&inp, &u, &mut alpha, &old, true);
                let k = k.unwrap();
                let top = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let step = 1e-12;
                for b in 0..24 {
                    let (mut up, mut down) = (u, u);
                    up[b] += step;
                    down[b] -= step;
                    let (fu, _, _) = element(&inp, &up, &mut alpha.clone(), &old, false);
                    let (fd, _, _) = element(&inp, &down, &mut alpha.clone(), &old, false);
                    for a in 0..24 {
                        let slope = (fu[a] - fd[a]) / (2.0 * step);
                        assert!((slope - k[a * 24 + b]).abs() < 2e-5 * top, "{name}, large {large}: {slope} vs {} at ({a}, {b})", k[a * 24 + b]);
                    }
                }
            }
        }
    }

    #[test]
    fn a_bar_stretched_to_twice_its_length() {
        // Green-Lagrange strain and a linear law (Poisson's ratio 0): the force per original area is E s (s^2 - 1) / 2
        let (l, a, young) = (10e-6, 2e-6, 100e9);
        let model = bar([l, a, a], [4, 1, 1], Material::isotropic("m", young, 0.0, 2000.0));
        let mut fixed = sliding();
        fixed.push(held(0, l, l));
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let mut nl = Nonlinear::new(&mech, true, &[], &[]).unwrap();
        let mut u = vec![0.0; mech.n_lattice()];
        let zero = vec![0.0; mech.n_lattice()];
        for step in 1..=10 {
            let factor = step as f64 / 10.0;
            nl.equilibrium(&mut u, &zero, factor, None, 0.0).unwrap();
            let stretch = 1.0 + factor;
            let pull: f64 = nl.reactions(&u, &zero, None, 0.0).iter().enumerate().filter(|(d, _)| d % 3 == 0 && model.grid.node_pos(d / 3)[0] > 0.5 * l).map(|(_, r)| r).sum();
            let want = young * stretch * (stretch * stretch - 1.0) / 2.0 * a * a;
            assert!((pull - want).abs() < 1e-9 * want, "{pull} vs {want} at {stretch}");
        }
    }

    /// Tip of the elastica: a cantilever of unit length and stiffness under the end load `load`, by shooting.
    fn elastica(load: f64) -> (f64, f64) {
        let run = |curve0: f64| -> (f64, f64, f64) {
            let n = 4000;
            let ds = 1.0 / n as f64;
            let (mut th, mut dth, mut x, mut z) = (0.0f64, curve0, 0.0, 0.0);
            for _ in 0..n {
                // theta'' = -load cos(theta), midpoint rule
                let mid = th + 0.5 * ds * dth;
                let dmid = dth - 0.5 * ds * load * th.cos();
                x += ds * mid.cos();
                z += ds * mid.sin();
                th += ds * dmid;
                dth -= ds * load * mid.cos();
            }
            (dth, x, z)
        };
        // the curvature at the wall for which the tip carries no moment
        let (mut lo, mut hi) = (0.0, load);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if run(mid).0 < 0.0 { lo = mid } else { hi = mid }
        }
        let (_, x, z) = run(0.5 * (lo + hi));
        (x, z)
    }

    #[test]
    fn a_cantilever_bent_far() {
        // the elastica: an end load of 2 E I / L^2 takes the tip up by 0.49 L and back by 0.16 L
        let (l, t, young) = (100e-6, 2e-6, 160e9);
        let model = bar([l, t, t], [40, 1, 2], Material::isotropic("m", young, 0.0, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(plane(0, 0.0))], true).unwrap();
        let stiffness = young * t.powi(4) / 12.0;
        let g = &model.grid;
        let tip = g.node(g.nn()[0] - 1, 0, 1);
        let mut nl = Nonlinear::new(&mech, true, &[], &[]).unwrap();
        let mut u = vec![0.0; mech.n_lattice()];
        for (step, load) in [0.5, 1.0, 2.0].into_iter().enumerate() {
            let f = mech.load_vector(&[Load::Force { region: plane(0, l), force: [0.0, 0.0, load * stiffness / (l * l)] }], None).unwrap();
            let info = nl.equilibrium(&mut u, &f, 1.0, None, 0.0).unwrap();
            let (x, z) = elastica(load);
            let (up, back) = (u[3 * tip + 2] / l, -u[3 * tip] / l);
            assert!((up - z).abs() < 5e-3 * z, "step {step}: {up} vs {z} after {} iterations", info.iterations);
            assert!((back - (1.0 - x)).abs() < 1e-2 * (1.0 - x), "{back} vs {}", 1.0 - x);
        }
        // the textbook values of the largest load
        let (x, z) = elastica(2.0);
        assert!((z - 0.49346).abs() < 2e-4 && (1.0 - x - 0.16064).abs() < 2e-4, "{z} {}", 1.0 - x);
        // without the large-deflection terms the tip only goes up, by F L^3 / 3 E I
        let mut small = Nonlinear::new(&mech, false, &[], &[]).unwrap();
        let mut v = vec![0.0; mech.n_lattice()];
        let f = mech.load_vector(&[Load::Force { region: plane(0, l), force: [0.0, 0.0, 2.0 * stiffness / (l * l)] }], None).unwrap();
        small.equilibrium(&mut v, &f, 1.0, None, 0.0).unwrap();
        assert!((v[3 * tip + 2] / l - 2.0 / 3.0).abs() < 5e-3 && v[3 * tip].abs() < 1e-3 * l);
    }

    #[test]
    fn yield_hardening_and_unloading() {
        // a bar pulled past its yield stress: beyond it the slope is E H / (E + H); released, it keeps the plastic strain
        let (l, a, young, yield_stress, hardening) = (10e-6, 2e-6, 70e9, 200e6, 7e9);
        let mut m = Material::isotropic("m", young, 0.3, 2700.0);
        m.plasticity = Some(Plasticity { yield_stress, hardening, kinematic: 0.0 });
        let model = bar([l, a, a], [4, 1, 1], m);
        let mech = Mech::new(&model, &sliding(), true).unwrap();
        let mut nl = Nonlinear::new(&mech, false, &[], &[]).unwrap();
        let g = &model.grid;
        let end = 3 * g.node(g.nn()[0] - 1, 0, 0);
        let mut u = vec![0.0; mech.n_lattice()];
        let pull = |stress: f64| mech.load_vector(&[Load::Pressure { region: Region::all(), face: "x+".into(), pressure: -stress }], None).unwrap();
        for stress in [100e6, 200e6, 250e6, 300e6] {
            nl.equilibrium(&mut u, &pull(stress), 1.0, None, 0.0).unwrap();
            let plastic = ((stress - yield_stress) / hardening).max(0.0);
            let want = stress / young + plastic;
            assert!((u[end] / l - want).abs() < 1e-9 * want, "{} vs {want} at {stress}", u[end] / l);
        }
        let (_, plastic) = nl.element_fields();
        assert!((plastic[0] - 100e6 / hardening).abs() < 1e-9 * plastic[0]);
        nl.equilibrium(&mut u, &pull(0.0), 1.0, None, 0.0).unwrap();
        assert!((u[end] / l - 100e6 / hardening).abs() < 1e-9 * u[end] / l);
        // pushed the other way it yields at the stress it was hardened to (isotropic hardening)
        nl.equilibrium(&mut u, &pull(-320e6), 1.0, None, 0.0).unwrap();
        let want = -320e6 / young + 100e6 / hardening - 20e6 / hardening;
        assert!((u[end] / l - want).abs() < 1e-9 * want.abs(), "{} vs {want}", u[end] / l);
    }

    #[test]
    fn a_beam_bent_past_yield() {
        // pure bending without hardening: M / My = (3 - (ky / k)^2) / 2 beyond the curvature ky = 2 sy / (E t)
        let (l, w, t, young, yield_stress) = (8e-6, 1e-6, 4e-6, 100e9, 250e6);
        let mut m = Material::isotropic("m", young, 0.0, 2700.0);
        m.plasticity = Some(Plasticity { yield_stress, hardening: 0.0, kinematic: 0.0 });
        let nz = 8;
        let model = bar([l, w, t], [2, 1, nz], m);
        let g = &model.grid;
        let curvature_at_yield = 2.0 * yield_stress / (young * t);
        let moment_at_yield = yield_stress * w * t * t / 6.0;
        for ratio in [0.8, 1.5, 3.0] {
            let turn = ratio * curvature_at_yield * l;
            // plane sections: the end face turns about its middle line
            let mut fixed = vec![Fixed::along(plane(0, 0.0), "x"), Fixed::along(plane(1, 0.0), "y"), Fixed::along(Region::boxed([0.0, -1.0, 0.5 * t], [0.0, 1.0, 0.5 * t]), "z")];
            for k in 0..=nz {
                let z = g.z[k];
                fixed.push(Fixed { region: Region::boxed([l, -1.0, z], [l, 1.0, z]), dofs: "x".into(), value: [-turn * (z - 0.5 * t), 0.0, 0.0] });
            }
            let mech = Mech::new(&model, &fixed, true).unwrap();
            let mut nl = Nonlinear::new(&mech, false, &[], &[]).unwrap();
            let mut u = vec![0.0; mech.n_lattice()];
            let zero = vec![0.0; mech.n_lattice()];
            for step in 1..=6 {
                nl.equilibrium(&mut u, &zero, step as f64 / 6.0, None, 0.0).unwrap();
            }
            let r = nl.reactions(&u, &zero, None, 0.0);
            let moment: f64 = (0..g.n_nodes()).filter(|n| (g.node_pos(*n)[0] - l).abs() < 1e-12).map(|n| -r[3 * n] * (g.node_pos(n)[2] - 0.5 * t)).sum();
            let want = moment_at_yield * if ratio <= 1.0 { ratio } else { 0.5 * (3.0 - 1.0 / (ratio * ratio)) };
            assert!((moment - want).abs() < 1e-2 * want, "{moment} vs {want} at {ratio} times the yield curvature");
        }
    }

    #[test]
    fn rubber_in_tension() {
        // Mooney-Rivlin, nearly incompressible: the force per original area at the stretch s is 2 (s - 1 / s^2)(c10 + c01 / s)
        let (l, a, c10, c01) = (4e-6, 2e-6, 3e5, 1e5);
        let mut m = Material::isotropic("m", 2.4e6, 0.499, 1000.0);
        m.hyperelastic = Some(Hyperelastic { c10, c01, c20: 0.0, c30: 0.0, bulk: 4e9 });
        let model = bar([l, a, a], [2, 1, 1], m);
        let mut fixed = sliding();
        fixed.push(held(0, l, l));
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let mut nl = Nonlinear::new(&mech, true, &[], &[]).unwrap();
        let mut u = vec![0.0; mech.n_lattice()];
        let zero = vec![0.0; mech.n_lattice()];
        for step in 1..=10 {
            let factor = step as f64 / 10.0;
            nl.equilibrium(&mut u, &zero, factor, None, 0.0).unwrap();
            let s = 1.0 + factor;
            let pull: f64 = nl.reactions(&u, &zero, None, 0.0).iter().enumerate().filter(|(d, _)| d % 3 == 0 && model.grid.node_pos(d / 3)[0] > 0.5 * l).map(|(_, r)| r).sum();
            let want = 2.0 * (s - 1.0 / (s * s)) * (c10 + c01 / s) * a * a;
            assert!((pull - want).abs() < 2e-3 * want, "{pull} vs {want} at {s}");
        }
        // the sides have come in to keep the volume: 1 / sqrt(2) at twice the length
        let g = &model.grid;
        let side = 1.0 + u[3 * g.node(0, 1, 0) + 1] / a;
        assert!((side - 0.5f64.sqrt()).abs() < 1e-3, "{side}");
    }

    #[test]
    fn a_bar_meets_a_stop_and_two_bars_meet() {
        // pulled towards a wall a gap away: free until it touches, then held there, the wall taking the rest
        let (l, a, young, gap) = (10e-6, 2e-6, 100e9, 2e-9);
        let model = bar([a, a, l], [1, 1, 5], Material::isotropic("m", young, 0.0, 2000.0));
        let mech = Mech::new(&model, &[Fixed::clamp(plane(2, 0.0))], true).unwrap();
        let stop = Stop { region: plane(2, l), face: "z+".into(), gap };
        let mut nl = Nonlinear::new(&mech, false, &[stop], &[]).unwrap();
        assert_eq!(nl.n_pairs(), 4);
        let g = &model.grid;
        let top = 3 * g.node(0, 0, g.nn()[2] - 1) + 2;
        let stiffness = young * a * a / l;
        let mut u = vec![0.0; mech.n_lattice()];
        for force in [0.5 * stiffness * gap, 3.0 * stiffness * gap] {
            let f = mech.load_vector(&[Load::Pressure { region: Region::all(), face: "z+".into(), pressure: -force / (a * a) }], None).unwrap();
            let info = nl.equilibrium(&mut u, &f, 1.0, None, 0.0).unwrap();
            if force < stiffness * gap {
                assert!((u[top] - 0.5 * gap).abs() < 1e-9 * gap && info.touching == 0);
            } else {
                assert!((u[top] - gap).abs() < 1e-8 * gap, "{} vs {gap}", u[top]);
                assert!((info.contact_force - 2.0 * stiffness * gap).abs() < 1e-7 * info.contact_force && info.touching == 4, "{info:?}");
            }
        }
        // two bars end to end with a gap between them, each held at its far end and warmed: they grow, meet,
        // and from there press on each other with E A (2 a dT L - gap) / 2 L
        let (alpha, slot) = (1e-5, 2.0e-6);
        let mut m = Material::isotropic("m", young, 0.0, 2000.0);
        m.expansion = [alpha; 3];
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), m);
        let bodies = vec![Body { shape: Shape::Box { min: [0.0; 3], max: [a, a, l] }, material: "m".into() }, Body { shape: Shape::Box { min: [0.0, 0.0, l + slot], max: [a, a, 2.0 * l + slot] }, material: "m".into() }];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [a, a, 2.0 * l + slot], cell: CellSize::PerAxis([a, a, 2e-6]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let mech = Mech::new(&model, &[Fixed::clamp(plane(2, 0.0)), Fixed::clamp(plane(2, 2.0 * l + slot)), Fixed::along(Region::all(), "xy")], true).unwrap();
        let mut nl = Nonlinear::new(&mech, false, &[], &[Contact { region: Region::all(), axis: "z".into(), offset: 0.0 }]).unwrap();
        assert_eq!(nl.n_pairs(), 4);
        let zero = vec![0.0; mech.n_lattice()];
        let mut u = vec![0.0; mech.n_lattice()];
        for rise in [5000.0, 20000.0] {
            let dt = vec![rise; model.grid.n_elems()];
            let info = nl.equilibrium(&mut u, &zero, 1.0, Some(&dt), 0.0).unwrap();
            let grown = 2.0 * alpha * rise * l;
            if grown < slot {
                assert!(info.touching == 0 && info.contact_force == 0.0);
            } else {
                let want = young * a * a * (grown - slot) / (2.0 * l);
                assert!((info.contact_force - want).abs() < 1e-6 * want, "{} vs {want}", info.contact_force);
                assert!(info.penetration < 1e-9 * slot);
            }
        }
    }

    #[test]
    fn relaxation_and_creep() {
        // a bar stretched over the first step and held: the branch of its stiffness that relaxes lets go as exp(-t / tau)
        let (l, a, young, share, tau) = (10e-6, 2e-6, 3e9, 0.6, 2e-3);
        let mut m = Material::isotropic("m", young, 0.0, 1200.0);
        m.viscoelastic = vec![[share, tau]];
        let model = bar([l, a, a], [2, 1, 1], m.clone());
        let mut fixed = sliding();
        fixed.push(held(0, l, 1e-3 * l));
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let mut nl = Nonlinear::new(&mech, false, &[], &[]).unwrap();
        let mut u = vec![0.0; mech.n_lattice()];
        let zero = vec![0.0; mech.n_lattice()];
        let dt = tau / 20.0;
        for step in 1..=60 {
            nl.equilibrium(&mut u, &zero, 1.0, None, dt).unwrap();
            let pull: f64 = nl.reactions(&u, &zero, None, dt).iter().enumerate().filter(|(d, _)| d % 3 == 0 && model.grid.node_pos(d / 3)[0] > 0.5 * l).map(|(_, r)| r).sum();
            // (the stretch arrives as a ramp over the first step)
            let ramp = share * (1.0 - (-dt / tau).exp()) / (dt / tau);
            let want = young * 1e-3 * a * a * (1.0 - share + ramp * (-(step - 1) as f64 * dt / tau).exp());
            let (stress, _) = nl.element_fields();
            assert!((stress[0][0] * a * a - want).abs() < 1e-9 * want, "{} vs {want} at step {step}", stress[0][0] * a * a);
            assert!((pull - want).abs() < 1e-9 * want, "reaction {pull} vs {want} at step {step}");
        }
        // the same bar under a steady pull: it creeps from 1 / E to 1 / ((1 - share) E) with the time tau / (1 - share)
        let model = bar([l, a, a], [2, 1, 1], m);
        let mech = Mech::new(&model, &sliding(), true).unwrap();
        let mut nl = Nonlinear::new(&mech, false, &[], &[]).unwrap();
        let g = &model.grid;
        let end = 3 * g.node(g.nn()[0] - 1, 0, 0);
        let stress = 1e6;
        let f = mech.load_vector(&[Load::Pressure { region: Region::all(), face: "x+".into(), pressure: -stress }], None).unwrap();
        let mut u = vec![0.0; mech.n_lattice()];
        let dt = tau / 200.0;
        for step in 1..=2000 {
            nl.equilibrium(&mut u, &f, 1.0, None, dt).unwrap();
            if step % 500 == 0 {
                let t = step as f64 * dt;
                let want = stress / ((1.0 - share) * young) * (1.0 - share * (-t * (1.0 - share) / tau).exp());
                assert!((u[end] / l - want).abs() < 2e-3 * want, "{} vs {want} at {t}", u[end] / l);
            }
        }
    }

    #[test]
    fn norton_creep() {
        // a steady stress: the creep strain grows as A s^n t; a held strain: the stress relaxes as
        // (s0^(1 - n) + (n - 1) E A t)^(1 / (1 - n))
        let (l, a, young, coefficient, exponent) = (10e-6, 2e-6, 70e9, 1e-40, 4.0);
        let mut m = Material::isotropic("m", young, 0.3, 2700.0);
        m.creep = Some(Creep { coefficient, exponent, activation: 0.0 });
        let model = bar([l, a, a], [2, 1, 1], m);
        let g = &model.grid;
        let end = 3 * g.node(g.nn()[0] - 1, 0, 0);
        let mech = Mech::new(&model, &sliding(), true).unwrap();
        let mut nl = Nonlinear::new(&mech, false, &[], &[]).unwrap();
        assert!(nl.creeps());
        let stress = 100e6f64;
        let f = mech.load_vector(&[Load::Pressure { region: Region::all(), face: "x+".into(), pressure: -stress }], None).unwrap();
        let mut u = vec![0.0; mech.n_lattice()];
        let rate = coefficient * stress.powf(exponent);
        let dt = 1e-4 / rate / 50.0;
        nl.equilibrium(&mut u, &f, 1.0, None, dt).unwrap();
        for _ in 0..50 {
            nl.creep(dt, 293.15);
            nl.equilibrium(&mut u, &f, 1.0, None, dt).unwrap();
        }
        let want = stress / young + 1e-4;
        assert!((u[end] / l - want).abs() < 1e-9 * want, "{} vs {want}", u[end] / l);
        // it thins sideways by half of the creep strain (creep keeps the volume) and Poisson's ratio of the elastic one
        let side = u[3 * g.node(0, 1, 0) + 1] / a;
        assert!((side + 0.3 * stress / young + 0.5e-4).abs() < 1e-9 * side.abs(), "{side}");
        // relaxation at a held stretch
        let strain = stress / young;
        let mut fixed = sliding();
        fixed.push(held(0, l, strain * l));
        // (keep the sides from moving, so that the stress stays uniaxial in strain: the closed form is for Poisson's ratio 0)
        let mut m = Material::isotropic("m", young, 0.0, 2700.0);
        m.creep = Some(Creep { coefficient, exponent, activation: 0.0 });
        let model = bar([l, a, a], [2, 1, 1], m);
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let mut nl = Nonlinear::new(&mech, false, &[], &[]).unwrap();
        let mut u = vec![0.0; mech.n_lattice()];
        let zero = vec![0.0; mech.n_lattice()];
        let time = 3.0 / (young * coefficient * stress.powf(exponent - 1.0));
        let steps = 3000;
        let dt = time / steps as f64;
        nl.equilibrium(&mut u, &zero, 1.0, None, dt).unwrap();
        let mut largest = 0.0f64;
        for _ in 0..steps {
            largest = largest.max(nl.creep(dt, 293.15));
            nl.equilibrium(&mut u, &zero, 1.0, None, dt).unwrap();
        }
        let (s, _) = nl.element_fields();
        let want = (stress.powf(1.0 - exponent) + (exponent - 1.0) * young * coefficient * time).powf(1.0 / (1.0 - exponent));
        assert!((s[0][0] - want).abs() < 3e-3 * want, "{} vs {want}", s[0][0]);
        assert!(largest < 0.01, "{largest}");
    }

    #[test]
    fn modes_of_a_stretched_beam() {
        // a clamped beam pulled at one end: the modes about that state, from the tangent stiffness, are those of
        // the linear study with the stress of the pull as a prestress
        let (l, w, t) = (100e-6, 4e-6, 2e-6);
        let model = bar([l, w, t], [40, 1, 2], Material::isotropic("m", 160e9, 0.0, 2320.0));
        let mut fixed = vec![Fixed::clamp(plane(0, 0.0))];
        fixed.push(Fixed { region: plane(0, l), dofs: "xyz".into(), value: [2e-4 * l, 0.0, 0.0] });
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let mut nl = Nonlinear::new(&mech, true, &[], &[]).unwrap();
        let zero = vec![0.0; mech.n_lattice()];
        let mut u = vec![0.0; mech.n_lattice()];
        nl.equilibrium(&mut u, &zero, 1.0, None, 0.0).unwrap();
        let about = mech.modal_of(nl.tangent(&u, None), 2, None, true).unwrap();
        let linear = mech.solve_static(&zero, crate::mech::Solver::Direct).unwrap();
        let prestressed = mech.modal(2, None, Some(&mech.stress(&linear.u, None, false))).unwrap();
        let plain = mech.modal(2, None, None).unwrap();
        for i in 0..2 {
            assert!((about.freqs[i] - prestressed.freqs[i]).abs() < 1e-3 * about.freqs[i], "{} vs {}", about.freqs[i], prestressed.freqs[i]);
        }
        assert!(about.freqs[0] > 1.05 * plain.freqs[0]);
    }
}
