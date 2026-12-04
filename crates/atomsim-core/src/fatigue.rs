//! How long a structure lasts: fatigue life under a load that repeats
//! (stress-life curves, mean stress, Miner's rule) and the probability that
//! a brittle material breaks (Weibull's statistics of the weakest link).
//!
//! Both work on the stresses of a linear static solve, taken at the Gauss
//! points of the elements, so that the peak at the surface of a bent beam is
//! seen by the points next to it.

use crate::element::von_mises;
use crate::material::Material;
use crate::mech::Mech;
use crate::nonlinear::{ElementInput, Law, element};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// The stress-life curve of a material: the stress amplitude `s` that it
/// survives for `n` cycles is `coefficient (2 n)^exponent` (Basquin).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fatigue {
    /// Fatigue strength coefficient (Pa).
    pub coefficient: f64,
    /// Fatigue strength exponent (negative, about -0.05 to -0.12).
    pub exponent: f64,
    /// Ultimate strength (Pa): a mean stress costs amplitude in proportion
    /// (Goodman). Without it the coefficient takes its place (Morrow).
    #[serde(default)]
    pub ultimate: Option<f64>,
    /// Endurance limit (Pa): below this amplitude the life has no end.
    #[serde(default)]
    pub limit: Option<f64>,
}

impl Fatigue {
    /// The fully reversed amplitude that does the damage of the amplitude
    /// `amplitude` on top of the mean stress `mean`.
    pub fn reversed(&self, amplitude: f64, mean: f64) -> f64 {
        let strength = self.ultimate.unwrap_or(self.coefficient);
        if mean >= strength {
            return f64::INFINITY;
        }
        // (a compressive mean is given no credit)
        amplitude / (1.0 - mean.max(0.0) / strength)
    }

    /// Cycles to failure at the fully reversed amplitude `s`.
    pub fn life(&self, s: f64) -> f64 {
        if s <= 0.0 || self.limit.is_some_and(|l| s <= l) {
            return f64::INFINITY;
        }
        0.5 * (s / self.coefficient).powf(1.0 / self.exponent)
    }

    /// The fully reversed amplitude survived for `cycles`.
    pub fn strength(&self, cycles: f64) -> f64 {
        self.coefficient * (2.0 * cycles).powf(self.exponent)
    }
}

/// The scatter of the strength of a brittle material: a volume `volume`
/// under the uniform tension `s` breaks with the probability
/// `1 - exp(-(volume / reference) (s / scale)^modulus)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Weibull {
    /// Weibull modulus: 5 to 20 for silicon and polysilicon, by process.
    pub modulus: f64,
    /// Characteristic strength (Pa) of the reference volume.
    pub scale: f64,
    /// Reference volume (m^3).
    pub reference: f64,
}

/// A block of the load history: `cycles` cycles at `factor` times the load.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Block {
    pub factor: f64,
    pub cycles: f64,
}

/// Stresses at the eight Gauss points of every solid element for the
/// displacement `u` (the linear element with its incompatible modes).
pub fn point_stresses(mech: &Mech, u: &[f64]) -> Vec<[[f64; 6]; 8]> {
    point_stresses_with(mech, u, 0.0, false)
}

/// The same with a temperature rise `rise` (K) and, with `residual`, the
/// residual stresses of the materials.
pub fn point_stresses_with(mech: &Mech, u: &[f64], rise: f64, residual: bool) -> Vec<[[f64; 6]; 8]> {
    use rayon::prelude::*;
    let model = mech.model;
    let g = &model.grid;
    (0..g.n_elems())
        .into_par_iter()
        .map(|e| {
            if mech.k.eidx[e] == 0 {
                return [[0.0; 6]; 8];
            }
            let mat = model.material(e).unwrap();
            let free = [mat.expansion[0] * rise, mat.expansion[1] * rise, mat.expansion[2] * rise, 0.0, 0.0, 0.0];
            let inp = ElementInput { h: g.elem_size(e), law: &Law::Elastic, c: mat.stiffness.as_ref().unwrap(), free, first: if residual { mat.residual_stress } else { [0.0; 6] }, large: false, enhanced: mech.incompatible, dt: 0.0 };
            let (_, _, states) = element(&inp, &mech.elem_u(e, u), &mut [0.0; 9], &Default::default(), false);
            std::array::from_fn(|q| states[q].stress)
        })
        .collect()
}

/// Largest principal stress of a Voigt stress.
pub fn largest_principal(s: &[f64; 6]) -> f64 {
    // eigenvalues of a symmetric 3 x 3 matrix in closed form
    let mean = (s[0] + s[1] + s[2]) / 3.0;
    let d = [s[0] - mean, s[1] - mean, s[2] - mean];
    let j2 = 0.5 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + s[3] * s[3] + s[4] * s[4] + s[5] * s[5];
    if j2 <= 0.0 {
        return mean;
    }
    let j3 = d[0] * (d[1] * d[2] - s[3] * s[3]) - s[5] * (s[5] * d[2] - s[3] * s[4]) + s[4] * (s[5] * s[3] - d[1] * s[4]);
    let r = (j2 / 3.0).sqrt();
    let angle = (j3 / (2.0 * r * r * r)).clamp(-1.0, 1.0).acos() / 3.0;
    mean + 2.0 * r * angle.cos()
}

/// What a fatigue assessment returns, per element (the worst of its points).
#[derive(Clone, Debug)]
pub struct Lives {
    /// Cycles to failure under the load cycling between its full value and
    /// `ratio` times it (or blocks of the history to failure, with blocks).
    pub life: Vec<f64>,
    /// Damage of one cycle (or of one pass through the blocks): `1 / life`.
    pub damage: Vec<f64>,
    /// Fully reversed amplitude that does the same damage (Pa).
    pub amplitude: Vec<f64>,
    /// The amplitude survived for `target` cycles over the amplitude there
    /// is: above 1 the element outlasts the target.
    pub safety: Vec<f64>,
}

/// Fatigue of the structure whose load gives the Gauss-point stresses
/// `cycling` at its peak and `ratio` times them at its trough, on top of the
/// steady stresses `steady` (residual, thermal). The amplitude of a point is
/// the von Mises stress of its amplitude tensor; its mean stress is the sum
/// of the mean normal stresses (Sines). With `blocks`, the damage of each
/// block adds up (Miner).
pub fn lives(mech: &Mech, cycling: &[[[f64; 6]; 8]], steady: Option<&[[[f64; 6]; 8]]>, ratio: f64, blocks: &[Block], target: f64) -> Result<Lives> {
    let model = mech.model;
    let ne = cycling.len();
    let mut out = Lives { life: vec![f64::INFINITY; ne], damage: vec![0.0; ne], amplitude: vec![0.0; ne], safety: vec![f64::INFINITY; ne] };
    let mut any = false;
    for e in 0..ne {
        if mech.k.eidx[e] == 0 {
            continue;
        }
        let Some(curve) = &model.material(e).unwrap().fatigue else { continue };
        if !(curve.coefficient > 0.0 && curve.exponent < 0.0) {
            bail!("material {:?}: a stress-life curve needs a positive coefficient and a negative exponent", model.material(e).unwrap().name);
        }
        any = true;
        for q in 0..8 {
            let s = &cycling[e][q];
            let amp: [f64; 6] = std::array::from_fn(|i| 0.5 * (1.0 - ratio) * s[i]);
            let amplitude = von_mises(&amp);
            let mean_of = |factor: f64| 0.5 * (1.0 + ratio) * factor * (s[0] + s[1] + s[2]) + steady.map_or(0.0, |st| st[e][q][0] + st[e][q][1] + st[e][q][2]);
            let (damage, reversed) = if blocks.is_empty() {
                let r = curve.reversed(amplitude, mean_of(1.0));
                (1.0 / curve.life(r), r)
            } else {
                let mut d = 0.0;
                let mut worst = 0.0f64;
                for b in blocks {
                    let r = curve.reversed(amplitude * b.factor.abs(), mean_of(b.factor));
                    d += b.cycles / curve.life(r);
                    worst = worst.max(r);
                }
                (d, worst)
            };
            if damage > out.damage[e] || out.amplitude[e] == 0.0 {
                out.damage[e] = out.damage[e].max(damage);
                out.amplitude[e] = out.amplitude[e].max(reversed);
            }
        }
        out.life[e] = if out.damage[e] > 0.0 { 1.0 / out.damage[e] } else { f64::INFINITY };
        out.safety[e] = if out.amplitude[e] > 0.0 { curve.strength(target) / out.amplitude[e] } else { f64::INFINITY };
    }
    if !any {
        bail!("no solid of the model has a stress-life curve (the material property `fatigue`)");
    }
    Ok(out)
}

/// Probability that the structure breaks under the Gauss-point stresses
/// `stress` (Weibull's weakest link over the volume, on the largest
/// principal stress where it is tensile), and the stress volume integral
/// `sum (s / scale)^modulus dV / reference` that it comes from.
pub fn failure_probability(mech: &Mech, stress: &[[[f64; 6]; 8]]) -> Result<(f64, f64)> {
    let model = mech.model;
    let g = &model.grid;
    let mut risk = 0.0;
    let mut any = false;
    for e in 0..stress.len() {
        if mech.k.eidx[e] == 0 {
            continue;
        }
        let Some(w) = &model.material(e).unwrap().weibull else { continue };
        if !(w.modulus > 0.0 && w.scale > 0.0 && w.reference > 0.0) {
            bail!("material {:?}: Weibull's statistics need a positive modulus, scale and reference volume", model.material(e).unwrap().name);
        }
        any = true;
        let dv = g.elem_volume(e) * model.fill[e] as f64 / 8.0;
        for q in 0..8 {
            let s = largest_principal(&stress[e][q]);
            if s > 0.0 {
                risk += (s / w.scale).powf(w.modulus) * dv / w.reference;
            }
        }
    }
    if !any {
        bail!("no solid of the model has Weibull's strength statistics (the material property `weibull`)");
    }
    Ok((1.0 - (-risk).exp(), risk))
}

/// Whether a material has what an assessment needs.
pub fn has_curves(materials: &[Material]) -> (bool, bool) {
    (materials.iter().any(|m| m.fatigue.is_some()), materials.iter().any(|m| m.weibull.is_some()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::mech::{Fixed, Load, Solver};
    use crate::model::{Body, CellSize, GridSpec, Model, ModelSpec, Region};
    use std::collections::BTreeMap;

    fn plane(axis: usize, v: f64) -> Region {
        let (mut min, mut max) = ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
        min[axis] = v;
        max[axis] = v;
        Region { min: Some(min), max: Some(max), material: None }
    }

    fn bar(size: [f64; 3], n: [usize; 3], m: Material) -> Model {
        let mut materials = BTreeMap::new();
        materials.insert("m".to_string(), m);
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: size, cell: CellSize::PerAxis([size[0] / n[0] as f64, size[1] / n[1] as f64, size[2] / n[2] as f64]), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: size }, material: "m".into() }], min_fill: 1e-3, temperature: None }).unwrap()
    }

    #[test]
    fn principal_stresses() {
        assert!((largest_principal(&[3.0, -1.0, 2.0, 0.0, 0.0, 0.0]) - 3.0).abs() < 1e-12);
        // pure shear: the principal stresses are +- the shear
        assert!((largest_principal(&[0.0, 0.0, 0.0, 0.0, 0.0, 5.0]) - 5.0).abs() < 1e-12);
        assert!((largest_principal(&[-2.0, -2.0, -2.0, 0.0, 0.0, 0.0]) + 2.0).abs() < 1e-12);
        // a general state against its characteristic polynomial
        let s = [4.0, 1.0, -2.0, 0.5, -1.5, 2.0];
        let p = largest_principal(&s);
        let det = (s[0] - p) * ((s[1] - p) * (s[2] - p) - s[3] * s[3]) - s[5] * (s[5] * (s[2] - p) - s[3] * s[4]) + s[4] * (s[5] * s[3] - (s[1] - p) * s[4]);
        assert!(det.abs() < 1e-9 && p > 4.0);
    }

    #[test]
    fn life_of_a_bar_and_miners_rule() {
        // a bar under a stress that cycles: Basquin's curve, Goodman's mean stress, and blocks that add up
        let (l, a) = (10e-6, 2e-6);
        let curve = Fatigue { coefficient: 900e6, exponent: -0.1, ultimate: Some(600e6), limit: None };
        let mut m = Material::isotropic("m", 70e9, 0.3, 2700.0);
        m.fatigue = Some(curve.clone());
        let model = bar([l, a, a], [4, 1, 1], m);
        let mech = Mech::new(&model, &[Fixed::along(plane(0, 0.0), "x"), Fixed::along(plane(1, 0.0), "y"), Fixed::along(plane(2, 0.0), "z")], true).unwrap();
        let stress = 200e6;
        let f = mech.load_vector(&[Load::Pressure { region: Region::all(), face: "x+".into(), pressure: -stress }], None).unwrap();
        let u = mech.solve_static(&f, Solver::Direct).unwrap().u;
        let points = point_stresses(&mech, &u);
        assert!((points[0][3][0] - stress).abs() < 1e-6 * stress);
        // fully reversed: N = (s / s')^(1 / b) / 2
        let r = lives(&mech, &points, None, -1.0, &[], 1e6).unwrap();
        let want = 0.5 * (stress / 900e6f64).powf(-10.0);
        assert!((r.life[0] - want).abs() < 1e-6 * want, "{} vs {want}", r.life[0]);
        assert!((r.safety[0] - 900e6 * (2e6f64).powf(-0.1) / stress).abs() < 1e-6);
        // from zero to the peak: half the amplitude on a mean of half the peak
        let r0 = lives(&mech, &points, None, 0.0, &[], 1e6).unwrap();
        let reversed = 100e6 / (1.0 - 100e6 / 600e6);
        let want0 = 0.5 * (reversed / 900e6f64).powf(-10.0);
        assert!((r0.life[0] - want0).abs() < 1e-6 * want0 && r0.life[0] > r.life[0]);
        // a steady tension shortens it
        let steady: Vec<[[f64; 6]; 8]> = points.iter().map(|e| e.map(|p| p.map(|v| 0.5 * v))).collect();
        assert!(lives(&mech, &points, Some(&steady), -1.0, &[], 1e6).unwrap().life[0] < r.life[0]);
        // blocks: 1000 cycles at the full load and 100 at 1.5 times it, over and over
        let blocks = [Block { factor: 1.0, cycles: 1000.0 }, Block { factor: 1.5, cycles: 100.0 }];
        let rb = lives(&mech, &points, None, -1.0, &blocks, 1e6).unwrap();
        let damage = 1000.0 / want + 100.0 / (0.5 * (300e6 / 900e6f64).powf(-10.0));
        assert!((rb.life[0] - 1.0 / damage).abs() < 1e-6 / damage);
        // under the endurance limit nothing happens
        let mut patient = Material::isotropic("m", 70e9, 0.3, 2700.0);
        patient.fatigue = Some(Fatigue { limit: Some(250e6), ..curve });
        let model = bar([l, a, a], [4, 1, 1], patient);
        let mech = Mech::new(&model, &[Fixed::along(plane(0, 0.0), "x"), Fixed::along(plane(1, 0.0), "y"), Fixed::along(plane(2, 0.0), "z")], true).unwrap();
        assert!(lives(&mech, &points, None, -1.0, &[], 1e6).unwrap().life[0].is_infinite());
    }

    #[test]
    fn weakest_link() {
        // uniform tension: 1 - exp(-(V / V0) (s / s0)^m); pure bending risks 1 / (2 (m + 1)) of that volume
        let (l, w, t) = (20e-6, 2e-6, 4e-6);
        let stats = Weibull { modulus: 10.0, scale: 3e9, reference: 1e-15 };
        let mut m = Material::isotropic("m", 160e9, 0.0, 2320.0);
        m.weibull = Some(stats.clone());
        let model = bar([l, w, t], [4, 1, 16], m);
        let sliding = [Fixed::along(plane(0, 0.0), "x"), Fixed::along(plane(1, 0.0), "y"), Fixed::along(Region::boxed([0.0, -1.0, 0.5 * t], [0.0, 1.0, 0.5 * t]), "z")];
        let mech = Mech::new(&model, &sliding, true).unwrap();
        let stress = 2.5e9;
        let f = mech.load_vector(&[Load::Pressure { region: Region::all(), face: "x+".into(), pressure: -stress }], None).unwrap();
        let u = mech.solve_static(&f, Solver::Direct).unwrap().u;
        let (p, risk) = failure_probability(&mech, &point_stresses(&mech, &u)).unwrap();
        let volume = l * w * t;
        let want = volume / 1e-15 * (stress / 3e9f64).powf(10.0);
        assert!((risk - want).abs() < 1e-6 * want && (p - (1.0 - (-want).exp())).abs() < 1e-9, "{risk} vs {want}");
        // pure bending: the end face turns about its middle line
        let g = &model.grid;
        let peak = 2.5e9;
        let turn = 2.0 * peak / (160e9 * t) * l;
        let mut fixed = sliding.to_vec();
        for k in 0..g.nn()[2] {
            let z = g.z[k];
            fixed.push(Fixed { region: Region::boxed([l, -1.0, z], [l, 1.0, z]), dofs: "x".into(), value: [-turn * (z - 0.5 * t), 0.0, 0.0] });
        }
        let mech = Mech::new(&model, &fixed, true).unwrap();
        let u = mech.solve_static(&vec![0.0; mech.n_lattice()], Solver::Direct).unwrap().u;
        let (_, risk) = failure_probability(&mech, &point_stresses(&mech, &u)).unwrap();
        let want = volume / 1e-15 * (peak / 3e9f64).powf(10.0) / (2.0 * 11.0);
        assert!((risk - want).abs() < 2e-2 * want, "{risk} vs {want}");
    }
}
