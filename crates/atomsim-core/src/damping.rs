//! Damping of resonators: the quality factor of a mode from thermoelastic
//! dissipation, from the gas around it (the film squeezed under a plate,
//! with or without perforations, and the film sheared by a plate that slides
//! over a wall), and from the radiation of elastic waves into the support (a
//! perfectly matched layer).
//!
//! They are computed separately and combine as `1/Q = sum 1/Q_i`.

use crate::blockop::{BlockOp, SizeClasses, build_table, number_free};
use crate::eigen::arnoldi;
use crate::element::{elastic_brick, mass_brick};
use crate::linsolve::Direct;
use crate::mech::Mech;
use crate::model::{FaceDir, Region, face_center, neighbour};
use crate::sparse::Csr;
use crate::thermal::Thermal;
use anyhow::{Result, bail};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// Quality factor of thermoelastic damping of the mode `shape` (unit modal
/// mass, lattice vector) with eigenvalue `lambda = omega^2`, at the ambient
/// temperature `t0` (K).
///
/// The strain of the mode drives a temperature field through the thermal
/// expansion; the heat it conducts dissipates energy. The coupling is weak
/// in solids, so the temperature is computed from the isothermal mode
/// (first-order perturbation): `(i omega C + K) theta = -i omega T0 s` with
/// `s = int N beta : strain`, and `Q = omega^3 T0 / (theta^H K theta)`.
pub fn thermoelastic_q(mech: &Mech, thermal: &Thermal, shape: &[f64], lambda: f64, t0: f64) -> Result<f64> {
    if !(lambda > 0.0) {
        bail!("thermoelastic damping needs a mode with a positive frequency");
    }
    let w = lambda.sqrt();
    let model = mech.model;
    let g = &model.grid;
    let n = g.n_nodes();
    let strain = mech.strain(shape);
    let mut s = vec![0.0; n];
    for e in 0..g.n_elems() {
        if mech.k.eidx[e] == 0 || thermal.k.eidx[e] == 0 {
            continue;
        }
        let beta = model.material(e).unwrap().thermal_stress();
        let bs: f64 = (0..6).map(|i| beta[i] * strain[e][i]).sum();
        let v = bs * g.elem_volume(e) * model.fill[e] as f64 / 8.0;
        for nd in g.elem_nodes(e) {
            s[nd] += v;
        }
    }
    if s.iter().all(|v| *v == 0.0) {
        bail!("no thermoelastic coupling: the materials need a thermal expansion, conductivity and heat capacity");
    }
    let (map, nfree) = number_free(&thermal.active);
    let k = thermal.k.assemble(&map, &map, nfree, nfree);
    let c = thermal.c.assemble(&map, &map, nfree, nfree);
    let a = k.to_complex().add_scaled(Complex64::new(1.0, 0.0), &c.to_complex(), Complex64::new(0.0, w));
    let rhs: Vec<Complex64> = (0..n).filter(|i| thermal.active[*i]).map(|i| Complex64::new(0.0, -w * t0 * s[i])).collect();
    let theta = Direct::lu(&a)?.solve(&rhs);
    let (tr, ti): (Vec<f64>, Vec<f64>) = theta.iter().map(|v| (v.re, v.im)).unzip();
    let diss = crate::sparse::dot(&tr, &k.matvec(&tr)) + crate::sparse::dot(&ti, &k.matvec(&ti));
    Ok(w.powi(3) * t0 / diss)
}

/// Quality factor of thermoelastic damping of a thin beam vibrating in
/// flexure (Lifshitz and Roukes 2000): thickness `b` in the direction of
/// bending, angular frequency `omega`.
pub fn lifshitz_roukes_q(young: f64, alpha: f64, t0: f64, density: f64, cp: f64, kappa: f64, b: f64, omega: f64) -> f64 {
    let xi = b * (omega * density * cp / (2.0 * kappa)).sqrt();
    let delta = young * alpha * alpha * t0 / (density * cp);
    1.0 / (delta * (6.0 / (xi * xi) - 6.0 / xi.powi(3) * (xi.sinh() + xi.sin()) / (xi.cosh() + xi.cos())))
}

fn default_pressure() -> f64 {
    101_325.0
}
fn default_viscosity() -> f64 {
    1.81e-5
}
fn default_mfp() -> f64 {
    68e-9
}

/// The gas film between a face of the structure and a fixed wall.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SqueezeFilm {
    /// Footprint of the film: the faces of the structure whose centres lie
    /// in this region.
    pub region: Region,
    /// Which faces of the structure see the film (`z-`: the underside).
    pub face: String,
    /// Film thickness (m).
    pub gap: f64,
    /// Ambient pressure (Pa).
    #[serde(default = "default_pressure")]
    pub pressure: f64,
    /// Viscosity of the gas (Pa s).
    #[serde(default = "default_viscosity")]
    pub viscosity: f64,
    /// Mean free path of the gas at one atmosphere (m): the viscosity is
    /// reduced for rarefaction (Veijola's effective viscosity).
    #[serde(default = "default_mfp")]
    pub mean_free_path: f64,
    /// Holes through the plate, too small or too many to put in the mesh:
    /// the film then also leaks through them, everywhere.
    #[serde(default)]
    pub perforation: Option<Perforation>,
}

/// A plate perforated by round holes on a square lattice, as a property of
/// the film under it (Bao, Yang, Sun and Fang 2003): each hole drains the
/// cell around it, through the film to the hole and through the hole.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Perforation {
    /// Distance between neighbouring holes (m).
    pub pitch: f64,
    /// Radius of a hole (m).
    pub radius: f64,
    /// Length of a hole: the thickness of the plate (m).
    pub thickness: f64,
}

impl Perforation {
    /// What the film leaks through the holes per unit area and pressure
    /// (m/Pa/s), for the gap `gap` and the viscosities of the film and of
    /// the gas in a hole.
    pub fn leak(&self, gap: f64, mu_film: f64, mu_hole: f64) -> Result<f64> {
        // the cell of a hole as a circle of the same area
        let cell = self.pitch / std::f64::consts::PI.sqrt();
        let beta = self.radius / cell;
        if !(beta > 0.0 && beta < 1.0) || !(self.thickness >= 0.0) {
            bail!("a perforation needs holes smaller than their pitch and a plate thickness");
        }
        let shape = 4.0 * beta * beta - beta.powi(4) - 4.0 * beta.ln() - 3.0;
        // the hole with the gas that moves at its two ends
        let length = self.thickness + 3.0 * std::f64::consts::PI * self.radius / 8.0;
        let resistance = 3.0 * mu_film * cell * cell * shape / (2.0 * gap.powi(3)) + 8.0 * mu_hole * length / (beta * beta * self.radius * self.radius);
        Ok(1.0 / resistance)
    }
}

/// The gas sheared by a face of the structure that slides along itself:
/// over a fixed wall `gap` away (Couette and Stokes flow between them), or
/// in the open.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlideFilm {
    /// The faces of the structure whose centres lie in this region.
    pub region: Region,
    /// Which faces (`z-`: the underside).
    pub face: String,
    /// Distance to the wall (m); without it the face moves in open gas.
    #[serde(default)]
    pub gap: Option<f64>,
    /// Ambient pressure (Pa).
    #[serde(default = "default_pressure")]
    pub pressure: f64,
    /// Viscosity of the gas (Pa s).
    #[serde(default = "default_viscosity")]
    pub viscosity: f64,
    /// Density of the gas at one atmosphere (kg/m^3).
    #[serde(default = "default_gas_density")]
    pub density: f64,
    /// Mean free path of the gas at one atmosphere (m): the gas slips along
    /// the walls by this length.
    #[serde(default = "default_mfp")]
    pub mean_free_path: f64,
}

fn default_gas_density() -> f64 {
    1.204
}

impl SlideFilm {
    /// Shear stress on the moving face per unit of its velocity (Pa s/m,
    /// complex: the real part damps, the imaginary part is the gas carried
    /// along) at the angular frequency `omega`.
    pub fn drag(&self, omega: f64) -> Complex64 {
        let scale = self.pressure / 101_325.0;
        let slip = self.mean_free_path / scale;
        // the gas moves with the face down to the depth 1 / |q|
        let q = Complex64::new(0.0, omega * self.density * scale / self.viscosity).sqrt();
        match self.gap {
            Some(g) => {
                // exp(-2 q g): the wave reflected by the wall
                let e = (-2.0 * q * g).exp();
                let (cosh, sinh) = (1.0 + e, 1.0 - e);
                self.viscosity * q * (cosh + slip * q * sinh) / ((1.0 + slip * slip * q * q) * sinh + 2.0 * slip * q * cosh)
            }
            None => self.viscosity * q / (1.0 + slip * q),
        }
    }
}

/// Slide-film damping of the mode `shape` (unit modal mass) at the angular
/// frequency `omega`: the drag of the gas on the faces of `film`, from
/// their motion along themselves.
pub fn slide_film(mech: &Mech, film: &SlideFilm, shape: &[f64], omega: f64) -> Result<FilmResult> {
    let model = mech.model;
    let g = &model.grid;
    let dir = FaceDir::parse(&film.face)?;
    let (ua, va) = ((dir.axis + 1) % 3, (dir.axis + 2) % 3);
    let bx = film.region.aabb();
    let material = film.region.material.as_ref().map(|name| model.material_id(name).ok_or_else(|| anyhow::anyhow!("unknown film material {name}"))).transpose()?;
    let faces: Vec<usize> = (0..g.n_elems()).filter(|&e| mech.k.eidx[e] != 0 && material.is_none_or(|id| model.mat[e] == id) && bx.contains(face_center(g, e, dir), g.tol()) && !neighbour(g, e, dir).is_some_and(|o| mech.k.eidx[o] != 0)).collect();
    if faces.is_empty() {
        bail!("the slide film finds no free {} face of the structure in its region", film.face);
    }
    if film.gap.is_some_and(|v| !(v > 0.0)) {
        bail!("the gap of a slide film must be positive");
    }
    // int |u_t|^2 over the faces, with the motion bilinear on each
    let mut swept = 0.0;
    for &e in &faces {
        let h = g.elem_size(e);
        let nodes = g.elem_nodes(e);
        let loc = dir.local_nodes();
        for &la in loc.iter() {
            for &lb in loc.iter() {
                let s = |l: usize, ax: usize| if (l >> ax) & 1 == 1 { 1.0 } else { -1.0 };
                let m = h[ua] * h[va] * (1.0 + s(la, ua) * s(lb, ua) / 3.0) * (1.0 + s(la, va) * s(lb, va) / 3.0) / 16.0;
                swept += m * (shape[3 * nodes[la] + ua] * shape[3 * nodes[lb] + ua] + shape[3 * nodes[la] + va] * shape[3 * nodes[lb] + va]);
            }
        }
    }
    let drag = film.drag(omega);
    let c = drag.re * swept;
    // the force on the mode is -(i omega c + k) q: the gas carried along is a negative stiffness (a mass)
    Ok(FilmResult { c, k: -omega * drag.im * swept, q: omega / c, viscosity: film.viscosity })
}

#[derive(Clone, Copy, Debug)]
pub struct FilmResult {
    /// Modal damping coefficient: the film force on the mode is
    /// `-(i omega c + k) q`.
    pub c: f64,
    /// Modal stiffness of the compressed gas.
    pub k: f64,
    /// `omega / c` for a mode of unit modal mass.
    pub q: f64,
    /// Effective viscosity used (Pa s).
    pub viscosity: f64,
}

/// Squeeze-film damping of the mode `shape` (unit modal mass) at the
/// angular frequency `omega`: the linearised compressible Reynolds equation
/// on the film, open (ambient pressure) along its whole boundary, holes
/// included.
pub fn squeeze_film(mech: &Mech, film: &SqueezeFilm, shape: &[f64], omega: f64) -> Result<FilmResult> {
    let model = mech.model;
    let g = &model.grid;
    let dir = FaceDir::parse(&film.face)?;
    let (ua, va) = ((dir.axis + 1) % 3, (dir.axis + 2) % 3);
    let bx = film.region.aabb();
    let material = film.region.material.as_ref().map(|name| model.material_id(name).ok_or_else(|| anyhow::anyhow!("unknown film material {name}"))).transpose()?;
    // film faces: free faces of the solid in the footprint
    let faces: Vec<usize> = (0..g.n_elems()).filter(|&e| mech.k.eidx[e] != 0 && material.is_none_or(|id| model.mat[e] == id) && bx.contains(face_center(g, e, dir), g.tol()) && !neighbour(g, e, dir).is_some_and(|o| mech.k.eidx[o] != 0)).collect();
    if faces.is_empty() {
        bail!("the squeeze film finds no free {} face of the structure in its region", film.face);
    }
    // film nodes and how many film faces each touches
    let n = g.n_nodes();
    let mut touch = vec![0u8; n];
    let mut expect = vec![0u8; n];
    let nn = g.nn();
    for &e in &faces {
        let nodes = g.elem_nodes(e);
        for a in dir.local_nodes() {
            touch[nodes[a]] += 1;
        }
    }
    // an interior film node is shared by four film faces (two on a grid edge
    // of the footprint that coincides with the grid boundary still counts as
    // an open edge)
    for i in 0..n {
        if touch[i] > 0 {
            let ijk = g.node_ijk(i);
            let inside = |a: usize| ijk[a] > 0 && ijk[a] + 1 < nn[a];
            expect[i] = if inside(ua) && inside(va) { 4 } else { 5 };
        }
    }
    let free: Vec<bool> = (0..n).map(|i| touch[i] > 0 && touch[i] == expect[i]).collect();
    let (map, nfree) = number_free(&free);
    if nfree == 0 {
        bail!("the squeeze film has no interior node: refine the mesh under the plate");
    }
    // Veijola's effective viscosity
    let kn = film.mean_free_path * (101_325.0 / film.pressure) / film.gap;
    let mu = film.viscosity / (1.0 + 9.638 * kn.powf(1.159));
    let d = film.gap.powi(3) / (12.0 * mu);
    let comp = film.gap / film.pressure;
    // through the holes of a perforated plate (the gas slips in a hole too: Poiseuille flow gains 1 + 4 Kn)
    let leak = match &film.perforation {
        Some(p) => p.leak(film.gap, mu, film.viscosity / (1.0 + 4.0 * film.mean_free_path * (101_325.0 / film.pressure) / p.radius))?,
        None => 0.0,
    };
    // assemble the bilinear quadrilaterals of the faces
    let (mut rows, mut cols, mut kv, mut mv) = (vec![], vec![], vec![], vec![]);
    // displacement of the plate into the film direction: opening of the gap
    // is motion against the outward normal of the face
    let sign = if dir.plus { -1.0 } else { 1.0 };
    let mut mw = vec![0.0; nfree];
    for &e in &faces {
        let h = g.elem_size(e);
        let (a, b) = (h[ua], h[va]);
        let nodes = g.elem_nodes(e);
        let loc = dir.local_nodes();
        for &la in loc.iter() {
            let ia = nodes[la];
            for &lb in loc.iter() {
                let ib = nodes[lb];
                // signs of the two in-plane coordinates of each face node
                let s = |l: usize, ax: usize| if (l >> ax) & 1 == 1 { 1.0 } else { -1.0 };
                let (su, sv) = (s(la, ua) * s(lb, ua), s(la, va) * s(lb, va));
                // rectangle a x b: int grad N_p . grad N_q and int N_p N_q
                let kpq = (b / a) * su * (1.0 + sv / 3.0) / 4.0 + (a / b) * sv * (1.0 + su / 3.0) / 4.0;
                let mpq = a * b * (1.0 + su / 3.0) * (1.0 + sv / 3.0) / 16.0;
                let w = sign * shape[3 * ib + dir.axis];
                if map[ia] >= 0 {
                    mw[map[ia] as usize] += mpq * w;
                    if map[ib] >= 0 {
                        rows.push(map[ia] as usize);
                        cols.push(map[ib] as usize);
                        kv.push(kpq);
                        mv.push(mpq);
                    }
                }
            }
        }
    }
    let k = Csr::from_triplets(nfree, nfree, &rows, &cols, &kv);
    let m = Csr::from_triplets(nfree, nfree, &rows, &cols, &mv);
    // (D K + (leak + i omega h / P) M) p = -i omega M w
    let a = k.to_complex().scaled(Complex64::new(d, 0.0)).add_scaled(Complex64::new(1.0, 0.0), &m.to_complex(), Complex64::new(leak, omega * comp));
    let rhs: Vec<Complex64> = mw.iter().map(|v| Complex64::new(0.0, -omega * v)).collect();
    let p = Direct::lu(&a)?.solve(&rhs);
    // modal force of the film: w^T M p
    let f: Complex64 = p.iter().zip(&mw).map(|(pp, w)| pp * w).sum();
    let c = -f.im / omega;
    Ok(FilmResult { c, k: -f.re, q: omega / c, viscosity: mu })
}

/// Damping coefficient and stiffness of the squeezed film under a rigid
/// rectangular plate `l` x `w` moving normal to the film with unit
/// amplitude, from the sine series of the linearised Reynolds equation.
pub fn rigid_plate_film(l: f64, w: f64, gap: f64, mu: f64, pressure: f64, omega: f64) -> (f64, f64) {
    perforated_plate_film(l, w, gap, mu, pressure, omega, 0.0)
}

/// The same for a perforated plate whose holes leak `leak` per unit area
/// and pressure ([`Perforation::leak`]).
pub fn perforated_plate_film(l: f64, w: f64, gap: f64, mu: f64, pressure: f64, omega: f64, leak: f64) -> (f64, f64) {
    let d = gap.powi(3) / (12.0 * mu);
    let pi = std::f64::consts::PI;
    let mut f = Complex64::new(0.0, 0.0);
    for m in (1..400).step_by(2) {
        for n in (1..400).step_by(2) {
            let (mf, nf) = (m as f64, n as f64);
            let den = Complex64::new(d * pi * pi * (mf * mf / (l * l) + nf * nf / (w * w)) + leak, omega * gap / pressure);
            let a = Complex64::new(0.0, -omega * 16.0 / (pi * pi * mf * nf)) / den;
            f += a * (4.0 * l * w / (pi * pi * mf * nf));
        }
    }
    (-f.im / omega, -f.re)
}

/// Absorbing layers at the outer faces of the grid: within `thickness` of a
/// face the coordinate normal to it is stretched into the complex plane, so
/// that outgoing waves decay without reflection.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pml {
    /// Layer thickness (m) at the low and high face of each axis (0: none).
    pub thickness: [[f64; 2]; 3],
    /// Strength: the stretch is `1 - i strength (d / thickness)^2` at depth `d`.
    pub strength: f64,
}

/// The edge lengths of the grid with the layers `pml` in place: complex
/// within a layer, the stretch `1 - i strength (d / thickness)^2` at depth
/// `d`. Also says whether any interval lies in a layer.
pub fn stretched_sizes(g: &crate::grid::Grid, pml: Option<&Pml>) -> ([Vec<Complex64>; 3], bool) {
    let mut sizes: [Vec<Complex64>; 3] = Default::default();
    let (lo, hi) = (g.min(), g.max());
    let mut any = false;
    for a in 0..3 {
        let lines = g.axis(a);
        for w in lines.windows(2) {
            let c = 0.5 * (w[0] + w[1]);
            let mut s = Complex64::new(1.0, 0.0);
            if let Some(pml) = pml {
                let t = pml.thickness[a];
                if t[0] > 0.0 && c < lo[a] + t[0] {
                    s = Complex64::new(1.0, -pml.strength * ((lo[a] + t[0] - c) / t[0]).powi(2));
                    any = true;
                }
                if t[1] > 0.0 && c > hi[a] - t[1] {
                    s = Complex64::new(1.0, -pml.strength * ((c - (hi[a] - t[1])) / t[1]).powi(2));
                    any = true;
                }
            }
            sizes[a].push(s * (w[1] - w[0]));
        }
    }
    (sizes, any)
}

#[derive(Clone, Debug)]
pub struct LeakyMode {
    /// Complex angular frequency (time dependence `exp(i omega t)`).
    pub omega: Complex64,
    pub freq: f64,
    /// `Re(omega) / (2 Im(omega))`
    pub q: f64,
    /// Complex shape (lattice vector).
    pub shape: Vec<Complex64>,
}

/// The damped mode closest to the undamped mode `shape` (lattice vector)
/// with eigenvalue `lambda` when the grid is terminated by the layers
/// `pml`: its complex frequency gives the quality factor of anchor loss.
pub fn anchor_loss(mech: &Mech, pml: &Pml, shape: &[f64], lambda: f64) -> Result<LeakyMode> {
    let model = mech.model;
    let g = &model.grid;
    let (sizes, any) = stretched_sizes(g, Some(pml));
    if !any {
        bail!("anchor loss needs an absorbing layer on at least one face");
    }
    let classes = SizeClasses::new(&sizes);
    let solid = |e: usize| if mech.k.eidx[e] != 0 { Some(model.mat[e] as u32) } else { None };
    let (eidx, kt) = build_table(g, &classes, solid, |h, m| elastic_brick::<Complex64>(h, model.materials[m as usize - 1].stiffness.as_ref().unwrap(), mech.incompatible));
    let (_, mt) = build_table(g, &classes, solid, |h, m| mass_brick::<Complex64>(h).iter().map(|v| v * model.materials[m as usize - 1].density).collect());
    let kop = BlockOp { nn: g.nn(), dr: 3, dc: 3, kron: false, eidx: eidx.clone(), escale: mech.k.escale.clone(), table: kt };
    let mop = BlockOp { nn: g.nn(), dr: 3, dc: 3, kron: true, eidx, escale: mech.k.escale.clone(), table: mt };
    let k = kop.assemble(&mech.map, &mech.map, mech.nfree, mech.nfree);
    let m = mop.assemble(&mech.map, &mech.map, mech.nfree, mech.nfree);
    // shift slightly off the real axis so that the factorised matrix is regular
    let sigma = Complex64::new(lambda, 1e-3 * lambda);
    let fact = Direct::lu(&k.add_scaled(Complex64::new(1.0, 0.0), &m, -sigma))?;
    let start: Vec<Complex64> = (0..shape.len()).filter(|d| mech.free[*d]).map(|d| Complex64::new(shape[d], 0.0)).collect();
    let r = arnoldi(mech.nfree, sigma, &mut |x| fact.solve(&m.matvec(x)), &start, 1, 40)?;
    let lam = r.values[0];
    let omega = lam.sqrt();
    let omega = if omega.re < 0.0 { -omega } else { omega };
    let mut full = vec![Complex64::new(0.0, 0.0); shape.len()];
    let mut q = 0;
    for d in 0..shape.len() {
        if mech.free[d] {
            full[d] = r.vectors[0][q];
            q += 1;
        }
    }
    Ok(LeakyMode { omega, freq: omega.re / (2.0 * std::f64::consts::PI), q: omega.re / (2.0 * omega.im), shape: full })
}

/// Frequency response of a structure whose grid ends in the absorbing
/// layers `pml`: elastic waves that reach a layer leave, as into a support
/// without end. `f` is the load (lattice vector), `visit` receives the
/// frequency index and the complex displacements. The loss factors of the
/// materials and the Rayleigh damping apply as in [`Mech::harmonic`].
pub fn harmonic_with_layers(mech: &Mech, pml: &Pml, f: &[f64], freqs: &[f64], damping: crate::mech::Damping, visit: &mut dyn FnMut(usize, &[Complex64])) -> Result<()> {
    let model = mech.model;
    let g = &model.grid;
    if mech.prescribed.iter().any(|v| *v != 0.0) {
        bail!("the frequency response with absorbing layers takes zero prescribed displacements");
    }
    let (sizes, any) = stretched_sizes(g, Some(pml));
    if !any {
        bail!("the absorbing layers have no thickness on any face");
    }
    let classes = SizeClasses::new(&sizes);
    let solid = |e: usize| if mech.k.eidx[e] != 0 { Some(model.mat[e] as u32) } else { None };
    let (eidx, kt) = build_table(g, &classes, solid, |h, m| {
        let mat = &model.materials[m as usize - 1];
        let loss = Complex64::new(1.0, mat.loss_factor);
        elastic_brick::<Complex64>(h, mat.stiffness.as_ref().unwrap(), mech.incompatible).iter().map(|v| v * loss).collect()
    });
    let (_, mt) = build_table(g, &classes, solid, |h, m| mass_brick::<Complex64>(h).iter().map(|v| v * model.materials[m as usize - 1].density).collect());
    let kop = BlockOp { nn: g.nn(), dr: 3, dc: 3, kron: false, eidx: eidx.clone(), escale: mech.k.escale.clone(), table: kt };
    let mop = BlockOp { nn: g.nn(), dr: 3, dc: 3, kron: true, eidx, escale: mech.k.escale.clone(), table: mt };
    let k = kop.assemble(&mech.map, &mech.map, mech.nfree, mech.nfree);
    let m = mop.assemble(&mech.map, &mech.map, mech.nfree, mech.nfree);
    let rhs: Vec<Complex64> = (0..f.len()).filter(|d| mech.free[*d]).map(|d| Complex64::new(f[d], 0.0)).collect();
    for (i, fr) in freqs.iter().enumerate() {
        let w = 2.0 * std::f64::consts::PI * fr;
        let a = k.scaled(Complex64::new(1.0, w * damping.beta)).add_scaled(Complex64::new(1.0, 0.0), &m, Complex64::new(-w * w, w * damping.alpha));
        let x = Direct::lu(&a).map_err(|e| anyhow::anyhow!("frequency {fr} Hz: {e}"))?.solve(&rhs);
        let mut u = vec![Complex64::new(0.0, 0.0); f.len()];
        let mut q = 0;
        for d in 0..f.len() {
            if mech.free[d] {
                u[d] = x[q];
                q += 1;
            }
        }
        visit(i, &u);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::material::Material;
    use crate::mech::Fixed;
    use crate::model::{Body, CellSize, GridSpec, Model, ModelSpec};
    use std::collections::BTreeMap;

    fn face(axis: usize, v: f64) -> Region {
        let mut min = [f64::NEG_INFINITY; 3];
        let mut max = [f64::INFINITY; 3];
        min[axis] = v;
        max[axis] = v;
        Region { min: Some(min), max: Some(max), material: None }
    }

    #[test]
    fn thermoelastic_damping_of_a_beam() {
        // a silicon-like cantilever vibrating in flexure against Lifshitz and Roukes
        let (l, w, t) = (100e-6, 4e-6, 4e-6);
        let (e, rho, alpha, kappa, cp, t0) = (160e9, 2330.0, 2.6e-6, 90.0, 700.0, 300.0);
        let mat = Material::isotropic("m", e, 0.0, rho).with_thermal(kappa, cp, alpha);
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), mat);
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [l, w, t], cell: CellSize::PerAxis([l / 50.0, w, t / 12.0]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [l, w, t] }, material: "m".into() }], min_fill: 1e-3, temperature: None }).unwrap();
        // motion in the x-z plane only
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0)), Fixed::along(Region::all(), "y")], true).unwrap();
        let modes = mech.modal(1, None, None).unwrap();
        let th = Thermal::new(&model).unwrap();
        let q = thermoelastic_q(&mech, &th, &modes.shapes[0], modes.lambda[0], t0).unwrap();
        let exact = lifshitz_roukes_q(e, alpha, t0, rho, cp, kappa, t, modes.lambda[0].sqrt());
        assert!((q - exact).abs() < 0.03 * exact, "Q {q} vs {exact}");
    }

    #[test]
    fn squeeze_film_under_a_rigid_plate() {
        let (l, w, t, gap) = (200e-6, 100e-6, 2e-6, 2e-6);
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), Material::isotropic("m", 160e9, 0.22, 2320.0));
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [l, w, t], cell: CellSize::PerAxis([l / 48.0, w / 24.0, t]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [l, w, t] }, material: "m".into() }], min_fill: 1e-3, temperature: None }).unwrap();
        let mech = Mech::new(&model, &[], true).unwrap();
        // rigid translation along z with unit amplitude
        let mut shape = vec![0.0; mech.n_lattice()];
        for n in 0..model.grid.n_nodes() {
            shape[3 * n + 2] = 1.0;
        }
        let film = SqueezeFilm { region: face(2, 0.0), face: "z-".into(), gap, pressure: 101_325.0, viscosity: 1.81e-5, mean_free_path: 0.0, perforation: None };
        for fr in [1e3, 1e5, 2e6] {
            let omega = 2.0 * std::f64::consts::PI * fr;
            let r = squeeze_film(&mech, &film, &shape, omega).unwrap();
            let (c, k) = rigid_plate_film(l, w, gap, 1.81e-5, 101_325.0, omega);
            assert!((r.c - c).abs() < 0.02 * c, "{fr} Hz: c {} vs {c}", r.c);
            assert!((r.k - k).abs() < 0.02 * k.abs().max(1e-3 * omega * c), "{fr} Hz: k {} vs {k}", r.k);
        }
        // Veijola et al., Equivalent-circuit model of the squeezed gas film in a silicon
        // accelerometer (1995), doi:10.1016/0924-4247(95)00995-7. Blech, On Isothermal
        // Squeeze Films (1983), doi:10.1115/1.3254692, rectangular plate series.
        for pressure in [100.0, 1000.0, 10000.0, 100000.0] {
            let rarefied = SqueezeFilm { pressure, mean_free_path: 68e-9, ..film.clone() };
            let omega = std::f64::consts::TAU * 1000.0;
            let kn = 68e-9 * 101325.0 / (pressure * gap);
            let (reference, _) = rigid_plate_film(l, w, gap, 1.81e-5 / (1.0 + 9.638 * kn.powf(1.159)), pressure, omega);
            let computed = squeeze_film(&mech, &rarefied, &shape, omega).unwrap().c;
            assert!((computed/reference - 1.0).abs() < 0.02, "{pressure} Pa: {computed} vs {reference}");
        }
        // rarefaction lowers the damping
        let thin = SqueezeFilm { mean_free_path: 68e-9, ..film.clone() };
        let (a, b) = (squeeze_film(&mech, &film, &shape, 6.28e3).unwrap(), squeeze_film(&mech, &thin, &shape, 6.28e3).unwrap());
        assert!(b.c < a.c && b.viscosity < 1.81e-5);
        // a perforated plate: holes of 2 um radius every 10 um through the 2 um of the plate
        let holes = Perforation { pitch: 10e-6, radius: 2e-6, thickness: t };
        let leak = holes.leak(gap, 1.81e-5, 1.81e-5).unwrap();
        let perforated = SqueezeFilm { perforation: Some(holes.clone()), ..film.clone() };
        let omega = 2.0 * std::f64::consts::PI * 1e3;
        let r = squeeze_film(&mech, &perforated, &shape, omega).unwrap();
        let (c, _) = perforated_plate_film(l, w, gap, 1.81e-5, 101_325.0, omega, leak);
        assert!((r.c - c).abs() < 0.02 * c, "perforated: c {} vs {c}", r.c);
        // far from the edges every hole drains its own cell (Skvor's formula and the resistance of the hole):
        // the plate is 20 x 10 cells, so the edges still take a part
        let cell = 10e-6 / std::f64::consts::PI.sqrt();
        let beta: f64 = 2e-6 / cell;
        let each = 3.0 * 1.81e-5 * cell * cell * (4.0 * beta * beta - beta.powi(4) - 4.0 * beta.ln() - 3.0) / (2.0 * gap.powi(3)) + 8.0 * 1.81e-5 * (t + 3.0 * std::f64::consts::PI * 2e-6 / 8.0) / (beta * beta * 4e-12);
        assert!((1.0 / leak - each).abs() < 1e-12 * each && r.c < each * l * w && r.c > 0.6 * each * l * w, "{} vs {}", r.c, each * l * w);
        assert!(r.c < 0.1 * a.c, "the holes take most of the damping away: {} vs {}", r.c, a.c);
        // a long strip: (12 mu l^2 / h^3)(a - 2 l tanh(a / 2l)) per length, with the attenuation length l^2 = h^3 / (12 mu leak)
        let la = (gap.powi(3) / (12.0 * 1.81e-5 * leak)).sqrt();
        let (strip, _) = perforated_plate_film(1.0, w, gap, 1.81e-5, 101_325.0, 1e-3, leak);
        let want = 12.0 * 1.81e-5 * la * la / gap.powi(3) * (w - 2.0 * la * (w / (2.0 * la)).tanh());
        assert!((strip - want).abs() < 2e-3 * want, "{strip} vs {want}");
    }

    #[test]
    fn a_swelling_inclusion_radiates_into_the_layers() {
        // A ball that swells and shrinks in an elastic space (one eighth of it, between three planes of symmetry
        // and three absorbing layers) sends out a spherical wave. Outside the ball of radius a the displacement
        // is -B (1 + i k r) exp(-i k r) / r^2 with B = S (exp(i k a) - (1 + i k a) sin(k a) / (k a)),
        // S = 3 K strain a / (rho w^2): the static Eshelby field at low frequency.
        let h = 1e-6;
        let (cells, radius) = (18usize, 5.0 * h);
        let side = cells as f64 * h;
        let (young, nu, rho, alpha) = (160e9f64, 0.22f64, 2320.0f64, 1e-5);
        let mut core = Material::isotropic("core", young, nu, rho);
        core.expansion = [alpha; 3];
        let mut materials = BTreeMap::new();
        materials.insert("medium".to_string(), Material::isotropic("medium", young, nu, rho));
        materials.insert("core".to_string(), core);
        let bodies = vec![Body { shape: Shape::Box { min: [0.0; 3], max: [side; 3] }, material: "medium".into() }, Body { shape: Shape::Sphere { center: [0.0; 3], radius }, material: "core".into() }];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [side; 3], cell: CellSize::Uniform(h), snap: false }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let mech = Mech::new(&model, &[Fixed::along(face(0, 0.0), "x"), Fixed::along(face(1, 0.0), "y"), Fixed::along(face(2, 0.0), "z")], true).unwrap();
        let f = mech.load_vector(&[crate::mech::Load::Thermal { delta_t: 1.0 }], None).unwrap();
        // the ball as the grid has it: cells that it fills by more than half
        let g = &model.grid;
        let volume: f64 = (0..g.n_elems()).filter(|e| model.material(*e).is_some_and(|m| m.name == "core")).map(|e| g.elem_volume(e)).sum();
        let a = (6.0 * volume / std::f64::consts::PI).powf(1.0 / 3.0);
        assert!((a - radius).abs() < 0.05 * radius, "{a}");
        let (lame, shear) = (young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), young / (2.0 * (1.0 + nu)));
        let speed = ((lame + 2.0 * shear) / rho).sqrt();
        // one wavelength of the pressure wave is 2 pi a: 31 cells
        let fr = speed / (2.0 * std::f64::consts::PI * a);
        let w = 2.0 * std::f64::consts::PI * fr;
        let k = w / speed;
        let t = 8.0 * h;
        let pml = Pml { thickness: [[0.0, t], [0.0, t], [0.0, t]], strength: 6.0 };
        let mut u = vec![];
        harmonic_with_layers(&mech, &pml, &f, &[fr], crate::mech::Damping::default(), &mut |_, x| u = x.to_vec()).unwrap();
        let s = (3.0 * lame + 2.0 * shear) * alpha * a / (rho * w * w);
        let i = Complex64::new(0.0, 1.0);
        let b = s * ((i * k * a).exp() - (1.0 + i * k * a) * (k * a).sin() / (k * a));
        let exact = |r: f64| -b * (1.0 + i * k * r) * (-i * k * r).exp() / (r * r);
        // along an axis and along the diagonal of a face, between the ball and the layers
        for (ix, iy) in [(8, 0), (9, 0), (6, 6)] {
            let node = g.node(ix, iy, 0);
            let r = ((ix * ix + iy * iy) as f64).sqrt() * h;
            let radial = (u[3 * node] * ix as f64 + u[3 * node + 1] * iy as f64) * h / r;
            assert!((radial - exact(r)).norm() < 0.05 * exact(r).norm(), "{radial} vs {} at {r}", exact(r));
        }
        // without the layers the wave comes back from the faces of the block: a different field
        let mut closed = vec![];
        mech.harmonic(&f, &[fr], crate::mech::Damping::default(), &mut |_, x| closed = x.to_vec()).unwrap();
        let node = g.node(8, 0, 0);
        assert!((closed[3 * node] - exact(8.0 * h)).norm() > 0.3 * exact(8.0 * h).norm());
    }

    #[test]
    fn slide_film_between_couette_and_stokes() {
        // a plate that slides along x over a wall 2 um away
        let (l, w, t, gap) = (100e-6, 50e-6, 2e-6, 2e-6);
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), Material::isotropic("m", 160e9, 0.22, 2320.0));
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [l, w, t], cell: CellSize::PerAxis([l / 8.0, w / 4.0, t]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: [l, w, t] }, material: "m".into() }], min_fill: 1e-3, temperature: None }).unwrap();
        let mech = Mech::new(&model, &[], true).unwrap();
        let mut shape = vec![0.0; mech.n_lattice()];
        for n in 0..model.grid.n_nodes() {
            shape[3 * n] = 1.0;
        }
        let (mu, rho) = (1.81e-5, 1.204);
        let film = SlideFilm { region: face(2, 0.0), face: "z-".into(), gap: Some(gap), pressure: 101_325.0, viscosity: mu, density: rho, mean_free_path: 0.0 };
        // slow: Couette flow, mu A / g, and a third of the gas in the gap carried along
        let omega = 2.0 * std::f64::consts::PI * 1e3;
        let r = slide_film(&mech, &film, &shape, omega).unwrap();
        assert!((r.c - mu * l * w / gap).abs() < 1e-6 * r.c, "{} vs {}", r.c, mu * l * w / gap);
        assert!((-r.k / (omega * omega) - rho * gap * l * w / 3.0).abs() < 1e-4 * rho * gap * l * w, "{}", -r.k / (omega * omega));
        // fast: the gas only follows within the depth sqrt(2 mu / (rho w)) (Stokes), mu A / depth
        let omega = 2.0 * std::f64::consts::PI * 1e8;
        let depth = (2.0 * mu / (rho * omega)).sqrt();
        let r = slide_film(&mech, &film, &shape, omega).unwrap();
        assert!(depth < 0.2 * gap && (r.c - mu * l * w / depth).abs() < 1e-3 * r.c, "{} vs {}", r.c, mu * l * w / depth);
        let open = slide_film(&mech, &SlideFilm { gap: None, ..film.clone() }, &shape, omega).unwrap();
        assert!((open.c - r.c).abs() < 1e-3 * r.c);
        // a rarefied gas slips on both walls: mu A / (g + 2 mean free path)
        let slipping = SlideFilm { mean_free_path: 68e-9, pressure: 1013.25, ..film.clone() };
        let r = slide_film(&mech, &slipping, &shape, 2.0 * std::f64::consts::PI * 1e3).unwrap();
        let want = mu * l * w / (gap + 2.0 * 6.8e-6);
        assert!((r.c - want).abs() < 1e-6 * want, "{} vs {want}", r.c);
        // motion across the film is not sliding
        let mut up = vec![0.0; mech.n_lattice()];
        for n in 0..model.grid.n_nodes() {
            up[3 * n + 2] = 1.0;
        }
        assert!(slide_film(&mech, &film, &up, omega).unwrap().c == 0.0);
    }

    #[test]
    fn rod_radiating_into_a_matched_layer() {
        // a rod (impedance z1) joined to a softer rod (z2) that ends in an
        // absorbing layer: Q of longitudinal mode n is n pi / ln(1 / R),
        // R = (z1 - z2) / (z1 + z2)
        let (l1, l2, w) = (100e-6, 300e-6, 2e-6);
        let (e1, r1, e2, r2) = (160e9, 2330.0, 4e9, 1200.0);
        let mut materials = BTreeMap::new();
        materials.insert("a".to_string(), Material::isotropic("a", e1, 0.0, r1));
        materials.insert("b".to_string(), Material::isotropic("b", e2, 0.0, r2));
        let bodies = vec![Body { shape: Shape::Box { min: [0.0; 3], max: [l1, w, w] }, material: "a".into() }, Body { shape: Shape::Box { min: [l1, 0.0, 0.0], max: [l1 + l2, w, w] }, material: "b".into() }];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [l1 + l2, w, w], cell: CellSize::PerAxis([1e-6, w, w]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        // longitudinal motion only
        let mech = Mech::new(&model, &[Fixed::along(Region::all(), "yz")], true).unwrap();
        let (z1, z2) = ((e1 * r1).sqrt(), (e2 * r2).sqrt());
        let refl = (z1 - z2) / (z1 + z2);
        let q_exact = std::f64::consts::PI / (1.0 / refl).ln();
        let f_exact = (e1 / r1).sqrt() / (2.0 * l1);
        // start from the half-wave shape of the first rod
        let g = &model.grid;
        let mut shape = vec![0.0; mech.n_lattice()];
        for n in 0..g.n_nodes() {
            let x = g.node_pos(n)[0];
            if x <= l1 {
                shape[3 * n] = (std::f64::consts::PI * x / l1).cos();
            }
        }
        let lam = (2.0 * std::f64::consts::PI * f_exact).powi(2);
        let pml = Pml { thickness: [[0.0, 150e-6], [0.0, 0.0], [0.0, 0.0]], strength: 6.0 };
        let mode = anchor_loss(&mech, &pml, &shape, lam).unwrap();
        assert!((mode.freq - f_exact).abs() < 0.01 * f_exact, "f {} vs {f_exact}", mode.freq);
        assert!((mode.q - q_exact).abs() < 0.03 * q_exact, "Q {} vs {q_exact}", mode.q);
    }
}
