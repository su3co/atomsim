//! Losses on the mass-normalized elastic modes, and their local temperature
//! dependence. Geometry expands about the origin, keeping the mass of each
//! cell constant. A stack can specify its package's common dilation.
use crate::damping::{Pml, SlideFilm, SqueezeFilm, anchor_loss, slide_film, squeeze_film, thermoelastic_q};
use crate::material::T_REF;
use crate::mech::{Fixed, Mech, ModalResult};
use crate::model::{Model, Region};
use crate::sparse::dot;
use crate::thermal::Thermal;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Environment {
    pub temperature: f64,
    pub pressure: f64,
    #[serde(default)]
    pub pressures: Vec<f64>,
    #[serde(default)]
    pub expansion: Option<f64>,
    #[serde(default)]
    pub film: Vec<SqueezeFilm>,
    #[serde(default)]
    pub slide: Vec<SlideFilm>,
    #[serde(default)]
    pub thermoelastic: bool,
    #[serde(default)]
    pub pml: Option<Pml>,
}

pub fn dilation(model: &Model, prescribed: Option<f64>) -> Result<f64> {
    if let Some(a) = prescribed {
        ensure!(a.is_finite(), "invalid package expansion");
        return Ok(a);
    }
    let mut solids = model.materials.iter().filter(|m| m.stiffness.is_some()).flat_map(|m| m.expansion);
    let alpha = solids.next().unwrap_or(0.0);
    ensure!(solids.all(|a| (a - alpha).abs() < 1e-14), "specify the common package expansion for a stack with different expansion coefficients");
    Ok(alpha)
}

pub fn scaled_region(region: &Region, s: f64) -> Region {
    Region { min: region.min.map(|v| v.map(|x| x * s)), max: region.max.map(|v| v.map(|x| x * s)), material: region.material.clone() }
}

pub fn supports(fixed: &[Fixed], s: f64) -> Vec<Fixed> {
    fixed.iter().map(|f| Fixed { region: scaled_region(&f.region, s), ..f.clone() }).collect()
}

pub fn expansion_scale(temperature:f64,alpha:f64)->Result<f64> {
    let s = 1.0 + alpha * (temperature - T_REF);
    ensure!(temperature > 0.0 && s > 0.0, "temperature and expanded dimensions must be positive");
    Ok(s)
}

pub fn at_temperature(base: &Model, temperature: f64, alpha: f64) -> Result<(Model, f64)> {
    let s=expansion_scale(temperature,alpha)?;
    let mut model = base.clone();
    for axis in [&mut model.grid.x, &mut model.grid.y, &mut model.grid.z] {
        axis.iter_mut().for_each(|x| *x *= s);
    }
    for mat in &mut model.materials {
        *mat = mat.at_temperature(temperature);
        mat.density /= s.powi(3);
        mat.check()?;
    }
    Ok((model, s))
}

// A translating proof mass can be many orders of magnitude stiffer than
// its suspension. Remove the local rigid translation before evaluating
// u^T K_e u, including the fill fraction of a cut cell.
fn modal_stiffness(mech: &Mech, shape: &[f64]) -> (f64, f64) {
    let k = &mech.k;
    let mut stiffness = 0.0;
    let mut lossy = 0.0;
    for (e, &index) in k.eidx.iter().enumerate() {
        if index == 0 { continue; }
        let mut u = mech.elem_u(e, shape);
        let origin = [u[0], u[1], u[2]];
        for (i, v) in u.iter_mut().enumerate() { *v -= origin[i % 3]; }
        let start = (index as usize - 1) * k.msize();
        let matrix = &k.table[start..start+k.msize()];
        let energy: f64 = matrix.chunks_exact(24).zip(&u).map(|(row, v)| v*dot(row, &u)).sum();
        let term = energy * mech.model.fill[e] as f64;
        stiffness += term;
        lossy += term * mech.model.material(e).unwrap().loss_factor;
    }
    (stiffness, lossy)
}

// Inverse Q from each loss, in the order material, thermoelastic, anchor,
// squeeze and slide. All projections use exactly the circuit's mode shapes.
fn losses(mech: &Mech, modes: &ModalResult, env: &Environment, temperature: f64, scale: f64,
          frequencies: &[f64], pressures: &[f64]) -> Result<Vec<Vec<[f64; 5]>>> {
    let thermal = if env.thermoelastic { Some(Thermal::new(mech.model)?) } else { None };
    let pml = env.pml.as_ref().map(|p| Pml { thickness: p.thickness.map(|v| v.map(|x| x * scale)), ..p.clone() });
    let mut result = Vec::new();
    for (i, shape) in modes.shapes.iter().enumerate() {
        let w = frequencies[i];
        let mut inv = [0.0; 5];
        inv[0] = modal_stiffness(mech, shape).1 / (w * w);
        if let Some(th) = &thermal {
            inv[1] = 1.0 / thermoelastic_q(mech, th, shape, w*w, temperature)?;
        }
        if let Some(p) = &pml {
            inv[2] = 1.0 / anchor_loss(mech, p, shape, w*w)?.q;
        }
        let mut row = Vec::new();
        for &pressure in pressures {
            let mut v = inv;
            for film in &env.film {
                let mut f = film.clone();
                f.region = scaled_region(&f.region, scale);
                f.pressure = pressure;
                f.gap *= scale;
                if let Some(h) = &mut f.perforation {
                    h.pitch *= scale;
                    h.radius *= scale;
                    h.thickness *= scale;
                }
                // Constant user-specified viscosity; kinetic mean free path
                // varies as mu sqrt(T) / p. Input gas data refer to 293.15 K.
                f.mean_free_path *= (temperature / T_REF).sqrt();
                v[3] += squeeze_film(mech, &f, shape, w)?.c / w;
            }
            for film in &env.slide {
                let mut f = film.clone();
                f.region = scaled_region(&f.region, scale);
                f.pressure = pressure;
                f.gap = f.gap.map(|g| g * scale);
                f.mean_free_path *= (temperature / T_REF).sqrt();
                f.density *= T_REF / temperature;
                v[4] += slide_film(mech, &f, shape, w)?.c / w;
            }
            ensure!(v.iter().all(|x| x.is_finite() && *x >= 0.0), "invalid loss for mode {i} at {pressure} Pa");
            row.push(v);
        }
        result.push(row);
    }
    Ok(result)
}

pub fn budget(base: &Model, fixed: &[Fixed], mech: &Mech, modes: &ModalResult, env: &Environment, alpha: f64, scale: f64) -> Result<Value> {
    let mut pressures = env.pressures.clone();
    pressures.push(env.pressure);
    ensure!(pressures.iter().all(|p| p.is_finite() && *p > 0.0), "package pressures must be positive");
    pressures.sort_by(f64::total_cmp);
    pressures.dedup();
    let nominal = pressures.iter().position(|p| *p == env.pressure).unwrap();
    let w: Vec<_> = modes.lambda.iter().map(|v| v.sqrt()).collect();
    ensure!(w.iter().all(|v| v.is_finite() && *v > 0.0), "ROM loss budget requires modes with positive stiffness");
    let loss = losses(mech, modes, env, env.temperature, scale, &w, &pressures)?;
    // First-order eigenvalue perturbation, for the same mode on the two
    // meshes. Fixed mass makes d(lambda)/dT = phi^T dK/dT phi.
    let delta = 0.1_f64.min(0.1 * env.temperature);
    let perturb = |t| -> Result<_> {
        let (model, s) = at_temperature(base, t, alpha)?;
        let other = Mech::new(&model, &supports(fixed, s), mech.incompatible)?;
        let omega: Vec<_> = modes.shapes.iter().map(|u| modal_stiffness(&other, u).0.sqrt()).collect();
        let loss = losses(&other, modes, env, t, s, &omega, &pressures)?;
        Ok((omega, loss))
    };
    let (lo, cold) = perturb(env.temperature - delta)?;
    let (hi, hot) = perturb(env.temperature + delta)?;
    let q = |inv: f64| if inv > 0.0 { Some(1.0 / inv) } else { None };
    let mut rows = Vec::new();
    for i in 0..w.len() {
        let nominal_loss = loss[i][nominal];
        let rates: Vec<f64> = loss[i].iter().map(|v| w[i] * v.iter().sum::<f64>()).collect();
        let tc: Vec<f64> = (0..pressures.len()).map(|j| {
            let deriv = (hi[i] * hot[i][j].iter().sum::<f64>() - lo[i] * cold[i][j].iter().sum::<f64>()) / (2.0 * delta);
            if rates[j] > 0.0 { deriv / rates[j] } else { 0.0 }
        }).collect();
        rows.push(json!({"q_material": q(nominal_loss[0]), "q_thermoelastic": q(nominal_loss[1]), "q_anchor": q(nominal_loss[2]),
            "q_squeeze": q(nominal_loss[3]), "q_slide": q(nominal_loss[4]), "q": q(nominal_loss.iter().sum()),
            "tcf": (hi[i]-lo[i]) / (2.0*delta*w[i]), "damping": rates, "tc_damping": tc}));
    }
    Ok(json!({"temperature": env.temperature, "pressure": env.pressure, "pressures": pressures, "expansion": alpha/scale, "modes": rows}))
}
