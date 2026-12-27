//! Frames: structures of beams between nodes, with rigid links, joints,
//! springs and lumped masses. The suspension of a comb drive, a folded
//! flexure, a proof mass on its tethers: a few beams carry what a solid mesh
//! of the same device needs thousands of cells for.
//!
//! Each node has six unknowns (three displacements, three small rotations).
//! A beam is the Timoshenko element (bending in two planes with shear,
//! torsion, tension), with the consistent mass of the Euler-Bernoulli beam
//! and the geometric stiffness of its axial force. A rigid link carries a
//! node along with another as one body; a tie makes chosen unknowns of two
//! nodes equal and leaves the rest free (a hinge, a slider); a release frees
//! an end of a beam from its node (a pin).
//!
//! Studies: static, modes (also under the axial forces of a load),
//! buckling, frequency response.

use crate::linsolve::Direct;
use crate::material::{Material, library};
use crate::sparse::Csr;
use anyhow::{Result, anyhow, bail};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The cross-section of a beam. Its local axes: x along the beam, z towards
/// `up` (the global z axis unless given), y across.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum Section {
    /// `width` along the local y axis, `thickness` along the local z axis.
    Rectangle { width: f64, thickness: f64 },
    Circle { radius: f64 },
    /// Area, second moments about the local y and z axes, torsion constant.
    General { area: f64, iy: f64, iz: f64, j: f64 },
}

impl Section {
    /// Area, `Iy` (bending towards z), `Iz` (bending towards y), torsion
    /// constant, shear factor.
    pub fn properties(&self) -> (f64, f64, f64, f64, f64) {
        match self {
            Section::Rectangle { width, thickness } => {
                let (a, b) = if width >= thickness { (*width, *thickness) } else { (*thickness, *width) };
                // Saint-Venant's torsion of a rectangle a x b, a >= b
                let j = a * b.powi(3) * (1.0 / 3.0 - 0.21 * b / a * (1.0 - b.powi(4) / (12.0 * a.powi(4))));
                (width * thickness, width * thickness.powi(3) / 12.0, thickness * width.powi(3) / 12.0, j, 5.0 / 6.0)
            }
            Section::Circle { radius } => {
                let i = std::f64::consts::PI * radius.powi(4) / 4.0;
                (std::f64::consts::PI * radius * radius, i, i, 2.0 * i, 0.9)
            }
            Section::General { area, iy, iz, j } => (*area, *iy, *iz, *j, 5.0 / 6.0),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Beam {
    pub nodes: [usize; 2],
    pub material: String,
    pub section: Section,
    /// Direction towards which the local z axis of the section points.
    #[serde(default)]
    pub up: Option<[f64; 3]>,
    /// Unknowns of each end that the beam does not pass to its node, in the
    /// local axes of the beam: letters of `xyz` (displacements) and `abc`
    /// (rotations about x, y, z). `"bc"` is a pin.
    #[serde(default)]
    pub release: [String; 2],
}

/// A lumped mass on a node, with moments of inertia about the global axes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PointMass {
    pub node: usize,
    pub mass: f64,
    #[serde(default)]
    pub inertia: [f64; 3],
}

/// A spring between a node and the ground, or between two nodes: stiffness
/// of the three displacements (N/m) and three rotations (N m/rad), in the
/// global axes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spring {
    pub node: usize,
    #[serde(default)]
    pub to: Option<usize>,
    pub stiffness: [f64; 6],
}

/// A rigid link: `slave` moves with `master` as one rigid body.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Link {
    pub master: usize,
    pub slave: usize,
}

/// A joint between two nodes at the same place: the unknowns named in
/// `dofs` (global axes, letters of `xyzabc`) are equal, the others free.
/// `"xyzab"` is a hinge about z, `"yzabc"` a slider along x.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tie {
    pub nodes: [usize; 2],
    pub dofs: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Support {
    pub node: usize,
    /// Letters of `xyzabc`: the unknowns that are held.
    pub dofs: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FrameLoad {
    /// Force (N) and moment (N m) on a node.
    Force {
        node: usize,
        #[serde(default)]
        force: [f64; 3],
        #[serde(default)]
        moment: [f64; 3],
    },
    /// A load per length (N/m, global axes) along a beam.
    Line { beam: usize, load: [f64; 3] },
    /// Every mass accelerated (m/s^2): gravity, an inertial load.
    Acceleration { accel: [f64; 3] },
    /// A temperature rise of all beams (K): they lengthen by their expansion.
    Thermal { delta_t: f64 },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FrameSpec {
    pub nodes: Vec<[f64; 3]>,
    pub beams: Vec<Beam>,
    #[serde(default)]
    pub masses: Vec<PointMass>,
    #[serde(default)]
    pub springs: Vec<Spring>,
    #[serde(default)]
    pub links: Vec<Link>,
    #[serde(default)]
    pub ties: Vec<Tie>,
    #[serde(default)]
    pub supports: Vec<Support>,
    /// Materials by name; names missing here are taken from the library.
    #[serde(default)]
    pub materials: BTreeMap<String, Material>,
    /// Shear deformation of the beams (Timoshenko); without it they are
    /// Euler-Bernoulli beams.
    #[serde(default = "yes")]
    pub shear: bool,
}

fn yes() -> bool {
    true
}

fn letters(s: &str) -> Result<Vec<usize>> {
    s.chars().map(|c| "xyzabc".find(c).ok_or_else(|| anyhow!("unknowns of a node are named by letters of xyzabc, not {c:?}"))).collect()
}

/// Young's modulus along a direction and a shear modulus for torsion about
/// it, from the stiffness matrix.
fn moduli(m: &Material, dir: [f64; 3]) -> Result<(f64, f64)> {
    let c = m.stiffness.as_ref().ok_or_else(|| anyhow!("material {:?} is not a solid", m.name))?;
    // compliance by inverting the 6 x 6 stiffness
    let mut a: Vec<f64> = c.iter().flatten().copied().collect();
    let mut s = vec![0.0; 36];
    for i in 0..6 {
        s[i * 6 + i] = 1.0;
    }
    if !crate::scalar::dense_solve(&mut a, 6, &mut s, 6) {
        bail!("material {:?}: the stiffness matrix is singular", m.name);
    }
    // 1 / E = n n : S : n n, with the Voigt strain of a unit stress along n
    let n = dir;
    let v = [n[0] * n[0], n[1] * n[1], n[2] * n[2], n[1] * n[2], n[0] * n[2], n[0] * n[1]];
    let w = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let mut inv_e = 0.0;
    for i in 0..6 {
        for j in 0..6 {
            // (tensor shear strains: half the engineering ones of the compliance)
            inv_e += v[i] * w[i] * s[i * 6 + j] * v[j] * if i < 3 { 1.0 } else { 0.5 };
        }
    }
    // shear modulus: the mean of the three shear stiffnesses (exact for an isotropic solid)
    let g = (c[3][3] + c[4][4] + c[5][5]) / 3.0;
    Ok((1.0 / inv_e, g))
}

/// The matrices of one beam in the global axes.
struct BeamMatrices {
    dofs: [usize; 12],
    k: [[f64; 12]; 12],
    m: [[f64; 12]; 12],
    /// Geometric stiffness per unit of tension.
    kg: [[f64; 12]; 12],
    /// Local axes as the rows of a rotation.
    r: [[f64; 3]; 3],
    length: f64,
    /// `E A`, expansion along the beam.
    ea: f64,
    alpha: f64,
    /// Stiffness in the local axes, for the end forces.
    k_local: [[f64; 12]; 12],
    /// Section modulus terms for the largest stress: area, `Iy / c_z`, `Iz / c_y`.
    area: f64,
    moduli: [f64; 2],
}

fn rotate(local: &[[f64; 12]; 12], r: &[[f64; 3]; 3]) -> [[f64; 12]; 12] {
    // T^T K T with T = four copies of r
    let mut t = [[0.0; 12]; 12];
    for b in 0..4 {
        for i in 0..3 {
            for j in 0..3 {
                t[3 * b + i][3 * b + j] = r[i][j];
            }
        }
    }
    let mut kt = [[0.0; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            for l in 0..12 {
                kt[i][j] += local[i][l] * t[l][j];
            }
        }
    }
    let mut out = [[0.0; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            for l in 0..12 {
                out[i][j] += t[l][i] * kt[l][j];
            }
        }
    }
    out
}

fn beam_matrices(spec: &FrameSpec, beam: &Beam) -> Result<BeamMatrices> {
    let (a, b) = (beam.nodes[0], beam.nodes[1]);
    if a >= spec.nodes.len() || b >= spec.nodes.len() || a == b {
        bail!("a beam joins two different nodes of the frame");
    }
    let (xa, xb) = (spec.nodes[a], spec.nodes[b]);
    let d = [xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]];
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if !(l > 0.0) {
        bail!("a beam has no length: nodes {a} and {b} are at the same place");
    }
    let ex = [d[0] / l, d[1] / l, d[2] / l];
    let cross = |p: [f64; 3], q: [f64; 3]| [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
    let up = beam.up.unwrap_or(if ex[2].abs() > 0.999 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] });
    let ey = cross(up, ex);
    let ny = (ey[0] * ey[0] + ey[1] * ey[1] + ey[2] * ey[2]).sqrt();
    if !(ny > 1e-9) {
        bail!("the `up` direction of a beam lies along the beam");
    }
    let ey = [ey[0] / ny, ey[1] / ny, ey[2] / ny];
    let ez = cross(ex, ey);
    let r = [ex, ey, ez];
    let mat = match spec.materials.get(&beam.material) {
        Some(m) => m.clone(),
        None => library(&beam.material).ok_or_else(|| anyhow!("unknown material {:?}", beam.material))?,
    };
    let (e, g) = moduli(&mat, ex)?;
    let rho = mat.density;
    // expansion along the beam
    let alpha = mat.expansion[0] * ex[0] * ex[0] + mat.expansion[1] * ex[1] * ex[1] + mat.expansion[2] * ex[2] * ex[2];
    let (area, iy, iz, j, kappa) = beam.section.properties();
    if !(area > 0.0 && iy > 0.0 && iz > 0.0 && j > 0.0) {
        bail!("a beam section needs a positive area, second moments and torsion constant");
    }
    let mut k = [[0.0; 12]; 12];
    let mut m = [[0.0; 12]; 12];
    let mut kg = [[0.0; 12]; 12];
    // tension and torsion: unknowns (0, 6) and (3, 9)
    for (p, stiff, inertia) in [(0, e * area / l, rho * area * l), (3, g * j / l, rho * (iy + iz) * l)] {
        for (i, q) in [(p, p), (p + 6, p + 6)] {
            k[i][q] += stiff;
            m[i][q] += inertia / 3.0;
        }
        k[p][p + 6] -= stiff;
        k[p + 6][p] -= stiff;
        m[p][p + 6] += inertia / 6.0;
        m[p + 6][p] += inertia / 6.0;
    }
    // bending towards y (rotation about z: unknowns 1, 5, 7, 11) and towards z (rotation about y: 2, 4, 8, 10),
    // where a positive rotation about y turns the beam down: the sign s on the terms that mix the two
    for (idx, inertia_area, s) in [([1usize, 5, 7, 11], iz, 1.0), ([2, 4, 8, 10], iy, -1.0)] {
        let phi = if spec.shear { 12.0 * e * inertia_area / (kappa * g * area * l * l) } else { 0.0 };
        let c = e * inertia_area / ((1.0 + phi) * l.powi(3));
        let kb = [[12.0, 6.0 * l * s, -12.0, 6.0 * l * s], [6.0 * l * s, (4.0 + phi) * l * l, -6.0 * l * s, (2.0 - phi) * l * l], [-12.0, -6.0 * l * s, 12.0, -6.0 * l * s], [6.0 * l * s, (2.0 - phi) * l * l, -6.0 * l * s, (4.0 + phi) * l * l]];
        let mb = [[156.0, 22.0 * l * s, 54.0, -13.0 * l * s], [22.0 * l * s, 4.0 * l * l, 13.0 * l * s, -3.0 * l * l], [54.0, 13.0 * l * s, 156.0, -22.0 * l * s], [-13.0 * l * s, -3.0 * l * l, -22.0 * l * s, 4.0 * l * l]];
        let gb = [[36.0, 3.0 * l * s, -36.0, 3.0 * l * s], [3.0 * l * s, 4.0 * l * l, -3.0 * l * s, -l * l], [-36.0, -3.0 * l * s, 36.0, -3.0 * l * s], [3.0 * l * s, -l * l, -3.0 * l * s, 4.0 * l * l]];
        for p in 0..4 {
            for q in 0..4 {
                k[idx[p]][idx[q]] += c * kb[p][q];
                m[idx[p]][idx[q]] += rho * area * l / 420.0 * mb[p][q];
                kg[idx[p]][idx[q]] += gb[p][q] / (30.0 * l);
            }
        }
    }
    // an end that the beam does not pass on: its unknown is solved inside the beam
    for (end, rel) in beam.release.iter().enumerate() {
        for d in letters(rel)? {
            let p = 6 * end + d;
            let pivot = k[p][p];
            if pivot == 0.0 {
                continue;
            }
            let row = k[p];
            for i in 0..12 {
                let f = k[i][p] / pivot;
                for q in 0..12 {
                    k[i][q] -= f * row[q];
                }
            }
            for i in 0..12 {
                k[p][i] = 0.0;
                k[i][p] = 0.0;
                m[p][i] = 0.0;
                m[i][p] = 0.0;
                kg[p][i] = 0.0;
                kg[i][p] = 0.0;
            }
        }
    }
    let dofs: [usize; 12] = std::array::from_fn(|i| if i < 6 { 6 * a + i } else { 6 * b + i - 6 });
    // the farthest fibres of the section along its two axes
    let (cy, cz) = match &beam.section {
        Section::Rectangle { width, thickness } => (0.5 * width, 0.5 * thickness),
        Section::Circle { radius } => (*radius, *radius),
        Section::General { area, iy, iz, .. } => ((iz / area).sqrt() * 3f64.sqrt(), (iy / area).sqrt() * 3f64.sqrt()),
    };
    Ok(BeamMatrices { dofs, k: rotate(&k, &r), m: rotate(&m, &r), kg: rotate(&kg, &r), r, length: l, ea: e * area, alpha, k_local: k, area, moduli: [iy / cz, iz / cy] })
}

/// A frame ready to solve: its matrices on the independent unknowns.
pub struct Frame {
    pub spec: FrameSpec,
    beams: Vec<BeamMatrices>,
    /// Each unknown of each node as a combination of independent ones.
    expr: Vec<Vec<(usize, f64)>>,
    /// Number of each independent unknown, or -1 (held, or dependent).
    map: Vec<i32>,
    n: usize,
    k: Csr<f64>,
    m: Csr<f64>,
}

/// The result of a static solve.
pub struct FrameStatic {
    /// Displacements and rotations per node (6 each).
    pub u: Vec<f64>,
    /// Forces of the supports on the nodes.
    pub reactions: Vec<f64>,
    /// End forces of each beam in its local axes (12 each).
    pub end_forces: Vec<[f64; 12]>,
    /// Tension of each beam (N).
    pub tension: Vec<f64>,
    /// Largest normal stress of each beam (Pa): tension and bending at its ends.
    pub stress: Vec<f64>,
}

impl Frame {
    pub fn new(spec: &FrameSpec) -> Result<Frame> {
        let nn = spec.nodes.len();
        if nn == 0 || spec.beams.is_empty() && spec.springs.is_empty() {
            bail!("a frame needs nodes and beams");
        }
        let beams: Vec<BeamMatrices> = spec.beams.iter().map(|b| beam_matrices(spec, b)).collect::<Result<_>>()?;
        // dependencies: rigid links and ties
        let mut expr: Vec<Vec<(usize, f64)>> = (0..6 * nn).map(|d| vec![(d, 1.0)]).collect();
        let combine = |terms: &[(usize, f64)], expr: &[Vec<(usize, f64)>]| -> Vec<(usize, f64)> {
            let mut out: BTreeMap<usize, f64> = BTreeMap::new();
            for (d, c) in terms {
                for (root, cr) in &expr[*d] {
                    *out.entry(*root).or_insert(0.0) += c * cr;
                }
            }
            out.into_iter().filter(|(_, c)| *c != 0.0).collect()
        };
        for link in &spec.links {
            let (m, s) = (link.master, link.slave);
            if m >= nn || s >= nn || m == s {
                bail!("a rigid link joins two different nodes of the frame");
            }
            if expr[6 * s].len() != 1 || expr[6 * s][0].0 != 6 * s {
                bail!("node {s} already follows another node: a node has one master");
            }
            let r = [spec.nodes[s][0] - spec.nodes[m][0], spec.nodes[s][1] - spec.nodes[m][1], spec.nodes[s][2] - spec.nodes[m][2]];
            // u_s = u_m + theta_m x r, theta_s = theta_m
            let rows: [Vec<(usize, f64)>; 6] = [
                vec![(6 * m, 1.0), (6 * m + 4, r[2]), (6 * m + 5, -r[1])],
                vec![(6 * m + 1, 1.0), (6 * m + 5, r[0]), (6 * m + 3, -r[2])],
                vec![(6 * m + 2, 1.0), (6 * m + 3, r[1]), (6 * m + 4, -r[0])],
                vec![(6 * m + 3, 1.0)],
                vec![(6 * m + 4, 1.0)],
                vec![(6 * m + 5, 1.0)],
            ];
            for (i, row) in rows.iter().enumerate() {
                expr[6 * s + i] = combine(row, &expr);
            }
        }
        for tie in &spec.ties {
            let (a, b) = (tie.nodes[0], tie.nodes[1]);
            if a >= nn || b >= nn || a == b {
                bail!("a tie joins two different nodes of the frame");
            }
            for d in letters(&tie.dofs)? {
                if expr[6 * b + d].len() != 1 || expr[6 * b + d][0].0 != 6 * b + d {
                    bail!("node {b} already follows another node in one of the tied unknowns");
                }
                expr[6 * b + d] = combine(&[(6 * a + d, 1.0)], &expr);
            }
        }
        // (a master named after its slave was used: resolve once more)
        for d in 0..6 * nn {
            let e = expr[d].clone();
            if e.iter().any(|(root, _)| expr[*root].len() != 1 || expr[*root][0].0 != *root) {
                expr[d] = combine(&e, &expr);
            }
        }
        let mut independent: Vec<bool> = (0..6 * nn).map(|d| expr[d].len() == 1 && expr[d][0] == (d, 1.0)).collect();
        for s in &spec.supports {
            if s.node >= nn {
                bail!("a support names node {}, beyond the {nn} of the frame", s.node);
            }
            for d in letters(&s.dofs)? {
                let dof = 6 * s.node + d;
                if !independent[dof] && !(expr[dof].len() == 1 && expr[dof][0].1 == 1.0) {
                    bail!("node {} follows another node: support its master instead", s.node);
                }
                independent[expr[dof][0].0] = false;
            }
        }
        // assemble on the roots, then drop the roots that nothing holds or loads (rotations of pinned nodes)
        let assemble = |pick: &dyn Fn(&BeamMatrices) -> &[[f64; 12]; 12], scale: &dyn Fn(usize) -> f64, extra: bool, map: &[i32], n: usize| -> Csr<f64> {
            let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
            let mut put = |p: usize, q: usize, v: f64| {
                if v == 0.0 {
                    return;
                }
                for (i, ci) in &expr[p] {
                    for (j, cj) in &expr[q] {
                        if map[*i] >= 0 && map[*j] >= 0 {
                            rows.push(map[*i] as usize);
                            cols.push(map[*j] as usize);
                            vals.push(ci * cj * v);
                        }
                    }
                }
            };
            for (b, bm) in beams.iter().enumerate() {
                let mat = pick(bm);
                let s = scale(b);
                for p in 0..12 {
                    for q in 0..12 {
                        put(bm.dofs[p], bm.dofs[q], s * mat[p][q]);
                    }
                }
            }
            if extra {
                for sp in &spec.springs {
                    for d in 0..6 {
                        let k = sp.stiffness[d];
                        put(6 * sp.node + d, 6 * sp.node + d, k);
                        if let Some(o) = sp.to {
                            put(6 * o + d, 6 * o + d, k);
                            put(6 * sp.node + d, 6 * o + d, -k);
                            put(6 * o + d, 6 * sp.node + d, -k);
                        }
                    }
                }
            }
            Csr::from_triplets(n, n, &rows, &cols, &vals)
        };
        let number = |free: &[bool]| -> (Vec<i32>, usize) {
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
        };
        let (map0, n0) = number(&independent);
        let k0 = assemble(&|b| &b.k, &|_| 1.0, true, &map0, n0);
        let diag = k0.diagonal();
        // Translational and rotational diagonals have different units. A small,
        // positive rotational stiffness still carries a physical bending mode.
        for d in 0..6 * nn {
            if map0[d] >= 0 && diag[map0[d] as usize] == 0.0 {
                independent[d] = false;
            }
        }
        let (map, n) = number(&independent);
        if n == 0 {
            bail!("every unknown of the frame is held");
        }
        let k = assemble(&|b| &b.k, &|_| 1.0, true, &map, n);
        // mass: the beams and the lumped masses
        let mut m = assemble(&|b| &b.m, &|_| 1.0, false, &map, n);
        if !spec.masses.is_empty() {
            let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
            for pm in &spec.masses {
                if pm.node >= nn {
                    bail!("a mass names node {}, beyond the {nn} of the frame", pm.node);
                }
                for d in 0..6 {
                    let v = if d < 3 { pm.mass } else { pm.inertia[d - 3] };
                    for (i, ci) in &expr[6 * pm.node + d] {
                        for (j, cj) in &expr[6 * pm.node + d] {
                            if map[*i] >= 0 && map[*j] >= 0 && v != 0.0 {
                                rows.push(map[*i] as usize);
                                cols.push(map[*j] as usize);
                                vals.push(ci * cj * v);
                            }
                        }
                    }
                }
            }
            m = m.add_scaled(1.0, &Csr::from_triplets(n, n, &rows, &cols, &vals), 1.0);
        }
        Ok(Frame { spec: spec.clone(), beams, expr, map, n, k, m })
    }

    /// Number of independent unknowns.
    pub fn unknowns(&self) -> usize {
        self.n
    }

    /// Carry forces on all unknowns over to the independent ones.
    fn gather(&self, f: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n];
        for (d, v) in f.iter().enumerate() {
            if *v != 0.0 {
                for (root, c) in &self.expr[d] {
                    if self.map[*root] >= 0 {
                        out[self.map[*root] as usize] += c * v;
                    }
                }
            }
        }
        out
    }

    /// All unknowns from the independent ones.
    fn scatter(&self, x: &[f64]) -> Vec<f64> {
        (0..self.expr.len()).map(|d| self.expr[d].iter().map(|(root, c)| if self.map[*root] >= 0 { c * x[self.map[*root] as usize] } else { 0.0 }).sum()).collect()
    }

    /// Forces on every unknown from a list of loads, and the temperature rise among them.
    pub fn load_vector(&self, loads: &[FrameLoad]) -> Result<(Vec<f64>, f64)> {
        let nn = self.spec.nodes.len();
        let mut f = vec![0.0; 6 * nn];
        let mut rise = 0.0;
        for load in loads {
            match load {
                FrameLoad::Force { node, force, moment } => {
                    if *node >= nn {
                        bail!("a load names node {node}, beyond the {nn} of the frame");
                    }
                    for i in 0..3 {
                        f[6 * node + i] += force[i];
                        f[6 * node + 3 + i] += moment[i];
                    }
                }
                FrameLoad::Line { beam, load } => {
                    let bm = self.beams.get(*beam).ok_or_else(|| anyhow!("a line load names beam {beam}, beyond the {} of the frame", self.beams.len()))?;
                    let l = bm.length;
                    // in the local axes: half the load on each end, and the fixed-end moments w L^2 / 12
                    let w: [f64; 3] = std::array::from_fn(|i| bm.r[i][0] * load[0] + bm.r[i][1] * load[1] + bm.r[i][2] * load[2]);
                    let mut local = [0.0; 12];
                    for i in 0..3 {
                        local[i] = 0.5 * w[i] * l;
                        local[6 + i] = 0.5 * w[i] * l;
                    }
                    local[5] = w[1] * l * l / 12.0;
                    local[11] = -w[1] * l * l / 12.0;
                    local[4] = -w[2] * l * l / 12.0;
                    local[10] = w[2] * l * l / 12.0;
                    for b in 0..4 {
                        for i in 0..3 {
                            f[bm.dofs[3 * b + i]] += bm.r[0][i] * local[3 * b] + bm.r[1][i] * local[3 * b + 1] + bm.r[2][i] * local[3 * b + 2];
                        }
                    }
                }
                FrameLoad::Acceleration { accel } => {
                    // every mass pushed back: M times a rigid acceleration
                    let field: Vec<f64> = (0..6 * nn).map(|d| if d % 6 < 3 { accel[d % 6] } else { 0.0 }).collect();
                    for bm in &self.beams {
                        for p in 0..12 {
                            for q in 0..12 {
                                f[bm.dofs[p]] += bm.m[p][q] * field[bm.dofs[q]];
                            }
                        }
                    }
                    for pm in &self.spec.masses {
                        for i in 0..3 {
                            f[6 * pm.node + i] += pm.mass * accel[i];
                        }
                    }
                }
                FrameLoad::Thermal { delta_t } => rise += delta_t,
            }
        }
        if rise != 0.0 {
            // a beam that may not lengthen pushes on its ends
            for bm in &self.beams {
                let push = bm.ea * bm.alpha * rise;
                for i in 0..3 {
                    f[bm.dofs[i]] -= push * bm.r[0][i];
                    f[bm.dofs[6 + i]] += push * bm.r[0][i];
                }
            }
        }
        Ok((f, rise))
    }

    pub fn solve_static(&self, loads: &[FrameLoad]) -> Result<FrameStatic> {
        let (f, rise) = self.load_vector(loads)?;
        let x = Direct::spd_or_lu(&self.k).map_err(|e| anyhow!("the frame can move freely: add supports ({e})"))?.solve(&self.gather(&f));
        let u = self.scatter(&x);
        Ok(self.recover(u, &f, rise))
    }

    fn recover(&self, u: Vec<f64>, f: &[f64], rise: f64) -> FrameStatic {
        let nn = self.spec.nodes.len();
        let mut internal = vec![0.0; 6 * nn];
        let (mut end_forces, mut tension, mut stress) = (vec![], vec![], vec![]);
        for bm in &self.beams {
            let ue: [f64; 12] = std::array::from_fn(|p| u[bm.dofs[p]]);
            for p in 0..12 {
                internal[bm.dofs[p]] += (0..12).map(|q| bm.k[p][q] * ue[q]).sum::<f64>();
            }
            // local displacements and end forces
            let mut ul = [0.0; 12];
            for b in 0..4 {
                for i in 0..3 {
                    ul[3 * b + i] = bm.r[i][0] * ue[3 * b] + bm.r[i][1] * ue[3 * b + 1] + bm.r[i][2] * ue[3 * b + 2];
                }
            }
            let mut fe: [f64; 12] = std::array::from_fn(|p| (0..12).map(|q| bm.k_local[p][q] * ul[q]).sum());
            let heat = bm.ea * bm.alpha * rise;
            fe[0] += heat;
            fe[6] -= heat;
            let n = fe[6];
            let bend = |end: usize| (fe[6 * end + 4] / bm.moduli[0]).abs() + (fe[6 * end + 5] / bm.moduli[1]).abs();
            stress.push((n / bm.area).abs() + bend(0).max(bend(1)));
            tension.push(n);
            end_forces.push(fe);
        }
        for sp in &self.spec.springs {
            for d in 0..6 {
                let stretch = u[6 * sp.node + d] - sp.to.map_or(0.0, |o| u[6 * o + d]);
                internal[6 * sp.node + d] += sp.stiffness[d] * stretch;
                if let Some(o) = sp.to {
                    internal[6 * o + d] -= sp.stiffness[d] * stretch;
                }
            }
        }
        // what the supports add: the internal forces less the loads, on the held unknowns
        let reactions: Vec<f64> = (0..6 * nn).map(|d| if self.expr[d].len() == 1 && self.expr[d][0].0 == d && self.map[d] < 0 { internal[d] - f[d] } else { 0.0 }).collect();
        FrameStatic { u, reactions, end_forces, tension, stress }
    }

    /// The geometric stiffness of the tensions `tension` (one per beam).
    fn geometric(&self, tension: &[f64]) -> Csr<f64> {
        let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
        for (bm, n) in self.beams.iter().zip(tension) {
            for p in 0..12 {
                for q in 0..12 {
                    let v = n * bm.kg[p][q];
                    if v == 0.0 {
                        continue;
                    }
                    for (i, ci) in &self.expr[bm.dofs[p]] {
                        for (j, cj) in &self.expr[bm.dofs[q]] {
                            if self.map[*i] >= 0 && self.map[*j] >= 0 {
                                rows.push(self.map[*i] as usize);
                                cols.push(self.map[*j] as usize);
                                vals.push(ci * cj * v);
                            }
                        }
                    }
                }
            }
        }
        Csr::from_triplets(self.n, self.n, &rows, &cols, &vals)
    }

    /// Eigenfrequencies (Hz) and shapes (all unknowns, unit modal mass);
    /// with `tension`, under the axial forces of a load.
    pub fn modal(&self, nev: usize, tension: Option<&[f64]>) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let k = match tension {
            Some(t) => self.k.add_scaled(1.0, &self.geometric(t), 1.0),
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

    /// Buckling: the factors on the loads at which the frame gives way, the
    /// smallest first, with the shapes. `tension` is the axial force of each
    /// beam under the loads.
    pub fn buckling(&self, nev: usize, tension: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        // K x = factor (-Kg) x: subspace iteration on K^-1 (-Kg), whose largest eigenvalues are 1 / factor
        let b = self.geometric(tension).scaled(-1.0);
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
        for sweep in 0..200 {
            let y: Vec<Vec<f64>> = x.iter().map(|v| fact.solve(&b.matvec(v))).collect();
            // Rayleigh-Ritz: B c = mu K c on the span of y
            let ky: Vec<Vec<f64>> = y.iter().map(|v| self.k.matvec(v)).collect();
            let by: Vec<Vec<f64>> = y.iter().map(|v| b.matvec(v)).collect();
            let small = |a: &[Vec<f64>]| -> Vec<f64> { (0..m * m).map(|q| crate::sparse::dot(&y[q / m], &a[q % m])).collect() };
            let (kr, br) = (small(&ky), small(&by));
            let (mu, vecs) = symmetric_pencil(&br, &kr, m)?;
            x = (0..m).map(|c| (0..self.n).map(|i| (0..m).map(|j| vecs[j * m + c] * y[j][i]).sum()).collect()).collect();
            let moved = mu.iter().zip(&values).take(nev).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            values = mu;
            if sweep > 2 && moved <= 1e-11 * values[0].abs().max(1e-300) {
                break;
            }
        }
        let mut out = vec![];
        let mut shapes = vec![];
        for (c, mu) in values.iter().enumerate().take(nev) {
            if *mu <= 1e-12 * values[0].abs() {
                break;
            }
            out.push(1.0 / mu);
            shapes.push(self.scatter(&x[c]));
        }
        if out.is_empty() {
            bail!("the loads put no beam into compression: nothing buckles");
        }
        Ok((out, shapes))
    }

    /// Frequency response: displacements of all unknowns (complex) at each
    /// frequency (Hz), with the damping `alpha M + beta K`.
    pub fn harmonic(&self, f: &[f64], freqs: &[f64], alpha: f64, beta: f64) -> Result<Vec<Vec<Complex64>>> {
        let rhs: Vec<Complex64> = self.gather(f).iter().map(|v| Complex64::new(*v, 0.0)).collect();
        let (kc, mc) = (self.k.to_complex(), self.m.to_complex());
        freqs
            .iter()
            .map(|fr| {
                let w = 2.0 * std::f64::consts::PI * fr;
                let a = kc.scaled(Complex64::new(1.0, w * beta)).add_scaled(Complex64::new(1.0, 0.0), &mc, Complex64::new(-w * w, w * alpha));
                let x = Direct::lu(&a).map_err(|e| anyhow!("frequency {fr} Hz: {e}"))?.solve(&rhs);
                Ok((0..self.expr.len()).map(|d| self.expr[d].iter().map(|(root, c)| if self.map[*root] >= 0 { x[self.map[*root] as usize] * *c } else { Complex64::new(0.0, 0.0) }).sum()).collect())
            })
            .collect()
    }

    /// Total mass of the frame (kg).
    pub fn mass(&self) -> f64 {
        // the beams: rho A L from their mass matrices (a rigid motion along x)
        let beams: f64 = self.beams.iter().map(|bm| (0..12).step_by(3).flat_map(|p| (0..12).step_by(3).map(move |q| (p, q))).filter(|(p, q)| p % 6 == 0 && q % 6 == 0).map(|(p, q)| bm.m[p][q]).sum::<f64>()).sum();
        beams + self.spec.masses.iter().map(|m| m.mass).sum::<f64>()
    }
}

/// Eigenvalues (largest first) and vectors (columns, row-major `n x n`) of
/// the small symmetric problem `a x = mu b x`, `b` positive definite, by
/// Cholesky's reduction and Jacobi's rotations.
pub fn symmetric_pencil(a: &[f64], b: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    // b = l l^T
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = b[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(s > 0.0) {
                    bail!("the reduced stiffness is not positive definite");
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    // c = l^-1 a l^-T
    let forward = |rhs: &mut [f64]| {
        for i in 0..n {
            for k in 0..i {
                rhs[i] -= l[i * n + k] * rhs[k];
            }
            rhs[i] /= l[i * n + i];
        }
    };
    let mut c = vec![0.0; n * n];
    for j in 0..n {
        let mut col: Vec<f64> = (0..n).map(|i| a[i * n + j]).collect();
        forward(&mut col);
        for i in 0..n {
            c[i * n + j] = col[i];
        }
    }
    for i in 0..n {
        let mut row: Vec<f64> = (0..n).map(|j| c[i * n + j]).collect();
        forward(&mut row);
        for j in 0..n {
            c[i * n + j] = row[j];
        }
    }
    let (values, vectors) = jacobi(&mut c, n);
    // back: x = l^-T v
    let mut x = vec![0.0; n * n];
    for col in 0..n {
        let mut v: Vec<f64> = (0..n).map(|i| vectors[i * n + col]).collect();
        for i in (0..n).rev() {
            for k in i + 1..n {
                v[i] -= l[k * n + i] * v[k];
            }
            v[i] /= l[i * n + i];
        }
        for i in 0..n {
            x[i * n + col] = v[i];
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|p, q| values[*q].total_cmp(&values[*p]));
    Ok((order.iter().map(|i| values[*i]).collect(), (0..n * n).map(|q| x[(q / n) * n + order[q % n]]).collect()))
}

/// Eigenvalues and vectors (columns) of a small symmetric matrix by Jacobi's
/// rotations. The matrix is destroyed.
pub fn jacobi(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |j| *j != i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j] * a[i * n + j]).sum();
        let diag: f64 = (0..n).map(|i| a[i * n + i] * a[i * n + i]).sum();
        if off <= 1e-28 * diag.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p * n + q] == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * a[p * n + q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

#[cfg(test)]
mod tests {
    use super::*;

    const E: f64 = 160e9;
    const RHO: f64 = 2320.0;

    fn poly() -> BTreeMap<String, Material> {
        let mut m = BTreeMap::new();
        let mut mat = Material::isotropic("p", E, 0.22, RHO);
        mat.expansion = [2.6e-6; 3];
        m.insert("p".to_string(), mat);
        m
    }

    /// A straight beam along x in `n` elements.
    fn straight(l: f64, n: usize, w: f64, t: f64) -> FrameSpec {
        FrameSpec {
            nodes: (0..=n).map(|i| [l * i as f64 / n as f64, 0.0, 0.0]).collect(),
            beams: (0..n).map(|i| Beam { nodes: [i, i + 1], material: "p".into(), section: Section::Rectangle { width: w, thickness: t }, up: None, release: Default::default() }).collect(),
            materials: poly(),
            shear: true,
            ..Default::default()
        }
    }

    #[test]
    fn a_submicron_flexure_retains_its_free_rotations() {
        let (l, w, t) = (25e-6, 0.3e-6, 5e-6);
        let mut spec = straight(l, 6, w, t);
        spec.shear = false;
        // The much shorter return beam has a large axial diagonal in N/m.
        // Its presence must not constrain rotations of the long member in N m/rad.
        spec.nodes.push([l, 0.2e-6, 0.0]);
        let mut end = spec.beams[0].clone();
        end.nodes = [6, 7];
        spec.beams.push(end);
        spec.supports = vec![Support { node: 0, dofs: "xyzabc".into() }];
        let u = Frame::new(&spec).unwrap().solve_static(&[FrameLoad::Force {
            node: 6, force: [0.0, 1e-9, 0.0], moment: [0.0; 3],
        }]).unwrap().u;
        let exact = 4e-9*l.powi(3)/(E*t*w.powi(3));
        assert!((u[6*6+1]/exact - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_cantilever_in_every_direction() {
        let (l, w, t) = (100e-6, 4e-6, 2e-6);
        let mut spec = straight(l, 1, w, t);
        spec.supports = vec![Support { node: 0, dofs: "xyzabc".into() }];
        let frame = Frame::new(&spec).unwrap();
        let g = E / (2.0 * 1.22);
        let (area, iy, iz) = (w * t, w * t.powi(3) / 12.0, t * w.powi(3) / 12.0);
        let j = w * t.powi(3) * (1.0 / 3.0 - 0.21 * t / w * (1.0 - t.powi(4) / (12.0 * w.powi(4))));
        let f = 1e-6;
        // one element gives the exact tip of a Timoshenko beam: F L^3 / 3 E I + F L / (kappa G A)
        let r = frame.solve_static(&[FrameLoad::Force { node: 1, force: [0.0, 0.0, f], moment: [0.0; 3] }]).unwrap();
        let want = f * l.powi(3) / (3.0 * E * iy) + f * l / (5.0 / 6.0 * g * area);
        assert!((r.u[6 + 2] - want).abs() < 1e-12 * want, "{} vs {want}", r.u[8]);
        // the tip turns down about y by F L^2 / 2 E I
        assert!((r.u[6 + 4] + f * l * l / (2.0 * E * iy)).abs() < 1e-12 * r.u[10].abs());
        // the wall holds -F and the moment F L, and the root is the most stressed: 6 F L / (w t^2)
        assert!((r.reactions[2] + f).abs() < 1e-12 * f && (r.reactions[4] - f * l).abs() < 1e-12 * f * l);
        assert!((r.stress[0] - 6.0 * f * l / (w * t * t)).abs() < 1e-9 * r.stress[0]);
        let r = frame.solve_static(&[FrameLoad::Force { node: 1, force: [0.0, f, 0.0], moment: [0.0; 3] }]).unwrap();
        let want = f * l.powi(3) / (3.0 * E * iz) + f * l / (5.0 / 6.0 * g * area);
        assert!((r.u[6 + 1] - want).abs() < 1e-12 * want && (r.u[6 + 5] - f * l * l / (2.0 * E * iz)).abs() < 1e-12 * r.u[11].abs());
        let r = frame.solve_static(&[FrameLoad::Force { node: 1, force: [f, 0.0, 0.0], moment: [1e-12, 0.0, 0.0] }]).unwrap();
        assert!((r.u[6] - f * l / (E * area)).abs() < 1e-12 * r.u[6] && (r.u[6 + 3] - 1e-12 * l / (g * j)).abs() < 1e-12 * r.u[9]);
        assert!((r.tension[0] - f).abs() < 1e-12 * f);
        // a load along the beam's length: w L^4 / 8 E I (and shear), with eight elements
        let mut spec = straight(l, 8, w, t);
        spec.supports = vec![Support { node: 0, dofs: "xyzabc".into() }];
        let frame = Frame::new(&spec).unwrap();
        let q = 1e-2;
        let loads: Vec<FrameLoad> = (0..8).map(|b| FrameLoad::Line { beam: b, load: [0.0, 0.0, q] }).collect();
        let r = frame.solve_static(&loads).unwrap();
        let want = q * l.powi(4) / (8.0 * E * iy) + q * l * l / (2.0 * 5.0 / 6.0 * g * area);
        assert!((r.u[6 * 8 + 2] - want).abs() < 1e-9 * want, "{} vs {want}", r.u[50]);
        // the same beam turned to lie along z bends as before
        let mut tilted = straight(l, 1, w, t);
        tilted.nodes = vec![[0.0; 3], [0.0, 0.0, l]];
        tilted.supports = vec![Support { node: 0, dofs: "xyzabc".into() }];
        let r = Frame::new(&tilted).unwrap().solve_static(&[FrameLoad::Force { node: 1, force: [f, 0.0, 0.0], moment: [0.0; 3] }]).unwrap();
        // (its local z axis is the global y: a load along x bends it the stiff way)
        let want = f * l.powi(3) / (3.0 * E * iz) + f * l / (5.0 / 6.0 * g * area);
        assert!((r.u[6] - want).abs() < 1e-12 * want, "{} vs {want}", r.u[6]);
        assert!((frame.mass() - RHO * area * l).abs() < 1e-12 * frame.mass());
    }

    #[test]
    fn modes_tension_and_buckling() {
        // a beam on two pins: f_n = n^2 pi / (2 L^2) sqrt(E I / rho A); under the tension N the square of each
        // rises by 1 + N L^2 / (n^2 pi^2 E I); pushed with pi^2 E I / L^2 it buckles
        let (l, w, t) = (200e-6, 4e-6, 2e-6);
        let mut spec = straight(l, 16, w, t);
        spec.shear = false;
        spec.supports = vec![Support { node: 0, dofs: "xyza".into() }, Support { node: 16, dofs: "yz".into() }];
        // (keep it in the plane: bending towards z only)
        for n in 1..16 {
            spec.supports.push(Support { node: n, dofs: "yac".into() });
        }
        spec.supports.push(Support { node: 0, dofs: "c".into() });
        spec.supports.push(Support { node: 16, dofs: "ac".into() });
        let frame = Frame::new(&spec).unwrap();
        let (area, iy) = (w * t, w * t.powi(3) / 12.0);
        let (freqs, _) = frame.modal(3, None).unwrap();
        let base = std::f64::consts::PI / (2.0 * l * l) * (E * iy / (RHO * area)).sqrt();
        // (the lowest modes here are bending 1 and 2; the third is bending 3, far below the first stretch)
        for (n, f) in freqs.iter().enumerate() {
            let want = ((n + 1) * (n + 1)) as f64 * base;
            assert!((f - want).abs() < 2e-4 * want, "{f} vs {want}");
        }
        let euler = std::f64::consts::PI.powi(2) * E * iy / (l * l);
        let pull = frame.solve_static(&[FrameLoad::Force { node: 16, force: [2.0 * euler, 0.0, 0.0], moment: [0.0; 3] }]).unwrap();
        assert!(pull.tension.iter().all(|n| (n - 2.0 * euler).abs() < 1e-9 * euler));
        let (tight, _) = frame.modal(1, Some(&pull.tension)).unwrap();
        assert!((tight[0] - base * 3f64.sqrt()).abs() < 2e-4 * tight[0], "{} vs {}", tight[0], base * 3f64.sqrt());
        let push = frame.solve_static(&[FrameLoad::Force { node: 16, force: [-1.0, 0.0, 0.0], moment: [0.0; 3] }]).unwrap();
        let (factors, shapes) = frame.buckling(2, &push.tension).unwrap();
        assert!((factors[0] - euler).abs() < 1e-4 * euler && (factors[1] - 4.0 * euler).abs() < 2e-3 * euler, "{factors:?} vs {euler}");
        // the first shape is half a sine
        let mid = shapes[0][6 * 8 + 2];
        assert!((shapes[0][6 * 4 + 2] / mid - (std::f64::consts::PI / 4.0).sin()).abs() < 1e-3);
        // a beam built in at both ends and warmed buckles at a dT of 4 pi^2 I / (alpha A L^2)
        let mut spec = straight(l, 16, w, t);
        spec.shear = false;
        spec.supports = vec![Support { node: 0, dofs: "xyzabc".into() }, Support { node: 16, dofs: "xyzabc".into() }];
        let frame = Frame::new(&spec).unwrap();
        let warm = frame.solve_static(&[FrameLoad::Thermal { delta_t: 1.0 }]).unwrap();
        assert!((warm.tension[3] + E * area * 2.6e-6).abs() < 1e-9 * E * area * 2.6e-6);
        let (factors, _) = frame.buckling(1, &warm.tension).unwrap();
        let want = 4.0 * std::f64::consts::PI.powi(2) * iy / (2.6e-6 * area * l * l);
        assert!((factors[0] - want).abs() < 1e-3 * want, "{} vs {want}", factors[0]);
    }

    #[test]
    fn a_folded_suspension_a_pin_and_a_rigid_arm() {
        // a shuttle between two beams built in at their far ends: each is guided at the shuttle, 12 E I / L^3
        let (l, w, t) = (200e-6, 2e-6, 4e-6);
        let beam = |a: usize, b: usize| Beam { nodes: [a, b], material: "p".into(), section: Section::Rectangle { width: w, thickness: t }, up: None, release: Default::default() };
        let mut spec = FrameSpec { nodes: vec![[-l, 0.0, 0.0], [0.0, -5e-6, 0.0], [0.0, 0.0, 0.0], [0.0, 5e-6, 0.0], [l, 0.0, 0.0]], beams: vec![beam(0, 1), beam(3, 4)], materials: poly(), shear: false, ..Default::default() };
        // the beams run along x from the two anchors to the ends of the shuttle, which the links make rigid
        spec.nodes[1] = [0.0, 0.0, 0.0];
        spec.nodes[3] = [0.0, 0.0, 0.0];
        spec.nodes[2] = [0.0, 10e-6, 0.0];
        spec.links = vec![Link { master: 2, slave: 1 }, Link { master: 2, slave: 3 }];
        spec.supports = vec![Support { node: 0, dofs: "xyzabc".into() }, Support { node: 4, dofs: "xyzabc".into() }];
        spec.masses = vec![PointMass { node: 2, mass: 1e-9, inertia: [0.0; 3] }];
        let frame = Frame::new(&spec).unwrap();
        let f = 1e-6;
        let r = frame.solve_static(&[FrameLoad::Force { node: 2, force: [0.0, f, 0.0], moment: [0.0; 3] }]).unwrap();
        let iz = t * w.powi(3) / 12.0;
        let stiffness = 24.0 * E * iz / l.powi(3);
        assert!((f / r.u[6 * 2 + 1] - stiffness).abs() < 1e-9 * stiffness, "{} vs {stiffness}", f / r.u[13]);
        // the shuttle on that spring: sqrt(k / (m + 26/35 of the beams)) / 2 pi
        let (freqs, _) = frame.modal(1, None).unwrap();
        let moving = 1e-9 + 2.0 * 13.0 / 35.0 * RHO * w * t * l;
        let want = (stiffness / moving).sqrt() / (2.0 * std::f64::consts::PI);
        assert!((freqs[0] - want).abs() < 2e-3 * want, "{} vs {want}", freqs[0]);
        // two cantilevers pinned together at their tips, loaded at the pin: each carries half
        let (l, w, t) = (100e-6, 4e-6, 2e-6);
        let mut spec = straight(2.0 * l, 2, w, t);
        spec.shear = false;
        spec.beams[0].release = ["".into(), "b".into()];
        spec.beams[1].release = ["b".into(), "".into()];
        spec.supports = vec![Support { node: 0, dofs: "xyzabc".into() }, Support { node: 2, dofs: "xyzabc".into() }];
        let frame = Frame::new(&spec).unwrap();
        let r = frame.solve_static(&[FrameLoad::Force { node: 1, force: [0.0, 0.0, f], moment: [0.0; 3] }]).unwrap();
        let iy = w * t.powi(3) / 12.0;
        let want = 0.5 * f * l.powi(3) / (3.0 * E * iy);
        assert!((r.u[6 + 2] - want).abs() < 1e-9 * want, "{} vs {want}", r.u[8]);
        // the same with a hinge between two nodes at the middle
        let mut spec = straight(2.0 * l, 2, w, t);
        spec.shear = false;
        spec.nodes.push(spec.nodes[1]);
        spec.beams[1].nodes = [3, 2];
        spec.ties = vec![Tie { nodes: [1, 3], dofs: "xyzac".into() }];
        spec.supports = vec![Support { node: 0, dofs: "xyzabc".into() }, Support { node: 2, dofs: "xyzabc".into() }];
        let r = Frame::new(&spec).unwrap().solve_static(&[FrameLoad::Force { node: 1, force: [0.0, 0.0, f], moment: [0.0; 3] }]).unwrap();
        assert!((r.u[6 + 2] - want).abs() < 1e-9 * want && (r.u[6 * 3 + 2] - want).abs() < 1e-9 * want);
        // (the two halves turn opposite ways at the hinge)
        assert!((r.u[6 + 4] + r.u[6 * 3 + 4]).abs() < 1e-9 * r.u[10].abs() && r.u[10].abs() > 0.0);
        // a cantilever with a rigid arm of length a beyond its tip, loaded at the end of the arm
        let arm = 30e-6;
        let mut spec = straight(l, 1, w, t);
        spec.shear = false;
        spec.nodes.push([l + arm, 0.0, 0.0]);
        spec.links = vec![Link { master: 1, slave: 2 }];
        spec.supports = vec![Support { node: 0, dofs: "xyzabc".into() }];
        let r = Frame::new(&spec).unwrap().solve_static(&[FrameLoad::Force { node: 2, force: [0.0, 0.0, f], moment: [0.0; 3] }]).unwrap();
        let ei = E * iy;
        let want = f * l.powi(3) / (3.0 * ei) + f * arm * l * l / (2.0 * ei) + arm * (f * l * l / (2.0 * ei) + f * arm * l / ei);
        assert!((r.u[6 * 2 + 2] - want).abs() < 1e-9 * want, "{} vs {want}", r.u[14]);
    }

    #[test]
    fn response_at_resonance_and_small_matrices() {
        // a cantilever driven at its first frequency with damping beta K: the tip swings Q = 1 / (w beta) times the
        // static deflection of that mode
        let (l, w, t) = (100e-6, 4e-6, 2e-6);
        let mut spec = straight(l, 8, w, t);
        spec.supports = vec![Support { node: 0, dofs: "xyzabc".into() }];
        let frame = Frame::new(&spec).unwrap();
        let (freqs, shapes) = frame.modal(1, None).unwrap();
        let omega = 2.0 * std::f64::consts::PI * freqs[0];
        let q = 200.0;
        let (f, _) = frame.load_vector(&[FrameLoad::Force { node: 8, force: [0.0, 0.0, 1e-9], moment: [0.0; 3] }]).unwrap();
        let u = frame.harmonic(&f, &[freqs[0]], 0.0, 1.0 / (q * omega)).unwrap();
        // modal: phi (phi . f) Q / w^2
        let tip = shapes[0][6 * 8 + 2];
        let want = tip * tip * 1e-9 * q / (omega * omega);
        assert!((u[0][6 * 8 + 2].norm() - want).abs() < 2e-2 * want, "{} vs {want}", u[0][50].norm());
        // Jacobi against a matrix with known eigenvalues
        let mut a = vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0];
        let (mut values, _) = jacobi(&mut a, 3);
        values.sort_by(|p, q| p.total_cmp(q));
        for (v, want) in values.iter().zip([2.0 - 2f64.sqrt(), 2.0, 2.0 + 2f64.sqrt()]) {
            assert!((v - want).abs() < 1e-12);
        }
    }
}
