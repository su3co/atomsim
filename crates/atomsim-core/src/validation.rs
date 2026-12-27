//! Validation cases: small problems with closed-form answers, run through
//! the same study interface as user models (`atomsim validate`). The cases
//! that iterate or step in time run on the given device, so the command also
//! checks a GPU against theory. `docs/validation.md` lists them with their
//! sources.

use crate::damping::{lifshitz_roukes_q, rigid_plate_film};
use crate::device::Device;
use crate::material::{EPS0, library};
use crate::run::{Output, run_json};
use anyhow::Result;

#[derive(Clone, Debug)]
pub struct Check {
    pub name: &'static str,
    pub value: f64,
    pub reference: f64,
    /// Accepted relative deviation.
    pub tolerance: f64,
    pub unit: &'static str,
    /// Wall time of the case (s).
    pub seconds: f64,
}

impl Check {
    pub fn error(&self) -> f64 {
        (self.value - self.reference).abs() / self.reference.abs()
    }
    pub fn passed(&self) -> bool {
        self.error() <= self.tolerance
    }
}

fn f(out: &Output, key: &str) -> f64 {
    out.meta[key].as_f64().unwrap_or(f64::NAN)
}
fn fi(out: &Output, key: &str, i: usize) -> f64 {
    out.meta[key][i].as_f64().unwrap_or(f64::NAN)
}

const PI: f64 = std::f64::consts::PI;

/// Names of the cases.
pub fn names() -> Vec<&'static str> {
    vec!["cantilever-static", "cantilever-modes", "cantilever-cg", "cantilever-block-modes", "ring-down", "prestress", "pull-in", "piezo-thickness", "joule-bar", "thermoelectric-leg", "tube-modes", "thermoelastic", "rom-losses", "planar-pickup", "acceleration-pickup", "squeeze-film", "piezo-loss", "rotating-frame", "heat-radiation", "melting-front", "self-heating", "absorbing-layer", "sound-in-flow", "narrow-slit", "porous-layer", "sound-in-time", "far-field", "ray-in-a-gradient", "room-echo", "slide-film", "perforated-film", "electrostriction", "ferroelectric-loop", "piezoresistor", "doped-bridge", "bias-response", "inclusion-radiates", "large-deflection", "yield-and-unload", "rubber-stretch", "contact-stop", "relaxation", "creep-relaxation", "switch-hysteresis", "fatigue-life", "weakest-link", "frame-suspension", "column-buckling", "plate-pressure", "tensioned-diaphragm", "membrane-modes", "bimorph", "rigid-end", "pendulum", "channel-flow", "compliant-channel", "heat-in-a-stream", "thermoviscous-slit", "thin-plate-multigrid", "poroelastic-layer", "harmonic-shell", "film-absorptance", "limb-radiance", "magnetostatic", "magnetic-core", "fluxgate-readout", "amr-bridge", "magnetic-head", "magnetic-pickups"]
}

/// Run one case (see [`names`]).
pub fn run_case<D: Device>(name: &str, dev: &D, is_gpu: bool) -> Result<Vec<Check>> {
    let t0 = std::time::Instant::now();
    let mut checks = case(name, dev, is_gpu)?;
    let dt = t0.elapsed().as_secs_f64();
    for c in checks.iter_mut() {
        c.seconds = dt;
    }
    Ok(checks)
}

fn case<D: Device>(name: &str, dev: &D, is_gpu: bool) -> Result<Vec<Check>> {
    let chk = |name: &'static str, value: f64, reference: f64, tolerance: f64, unit: &'static str| Check { name, value, reference, tolerance, unit, seconds: 0.0 };
    // a polysilicon cantilever 200 x 10 x 2 um, Poisson ratio 0
    let (l, w, t, e, rho): (f64, f64, f64, f64, f64) = (200e-6, 10e-6, 2e-6, 160e9, 2320.0);
    let beam = format!(
        r#"{{"grid": {{"min": [0,0,0], "max": [{l}, {w}, {t}], "cell": [2.5e-6, 5e-6, 1e-6]}},
            "materials": {{"poly0": {{"density": {rho}, "stiffness": [[{e},0,0,0,0,0],[0,{e},0,0,0,0],[0,0,{e},0,0,0],[0,0,0,{g},0,0],[0,0,0,0,{g},0],[0,0,0,0,0,{g}]],
                                      "thermal_conductivity": 34.0, "heat_capacity": 678.0, "expansion": [2.6e-6, 2.6e-6, 2.6e-6]}}}},
            "bodies": [{{"type": "box", "min": [0,0,0], "max": [{l}, {w}, {t}], "material": "poly0"}}]}}"#,
        g = e / 2.0
    );
    let clamp = r#"[{"region": {"min": [0,-1,-1], "max": [0,1,1]}}]"#;
    let tip = format!(r#"{{"min": [{l},-1,-1], "max": [{l},1,1]}}"#);
    let inertia = w * t.powi(3) / 12.0;
    let eb = |bl: f64| bl * bl / (2.0 * PI * l * l) * (e * inertia / (rho * w * t)).sqrt();
    Ok(match name {
        "cantilever-static" => {
            let force = 1e-7;
            let out = run_json(&format!(r#"{{"model": {beam}, "study": {{"type": "static", "method": "direct", "fixed": {clamp}, "loads": [{{"type": "force", "region": {tip}, "force": [0,0,{force}]}}]}}}}"#), dev, is_gpu)?;
            let exact = force * l.powi(3) / (3.0 * e * inertia) + force * l / (5.0 / 6.0 * (e / 2.0) * w * t);
            vec![chk("cantilever tip deflection (Timoshenko)", f(&out, "max_displacement"), exact, 0.01, "m")]
        }
        "cantilever-modes" => {
            let out = run_json(&format!(r#"{{"model": {beam}, "study": {{"type": "modal", "method": "direct", "n_modes": 4, "fixed": {clamp}}}}}"#), dev, is_gpu)?;
            let fr: Vec<f64> = serde_json::from_value(out.meta["frequencies"].clone())?;
            let near = |x: f64| fr.iter().copied().min_by(|a, b| (a - x).abs().partial_cmp(&(b - x).abs()).unwrap()).unwrap();
            vec![chk("cantilever mode 1 (Euler-Bernoulli)", fr[0], eb(1.875104), 0.01, "Hz"), chk("cantilever mode 2", near(eb(4.694091)), eb(4.694091), 0.015, "Hz"), chk("cantilever mode 3", near(eb(7.854757)), eb(7.854757), 0.03, "Hz")]
        }
        "cantilever-cg" => {
            // a stubbier beam so that the matrix-free iteration is short
            let stub = beam.replace(&format!("{l}"), "5e-05");
            let load = r#"[{"type": "force", "region": {"min": [5e-05,-1,-1], "max": [5e-05,1,1]}, "force": [0,0,1e-7]}]"#;
            let a = run_json(&format!(r#"{{"model": {stub}, "study": {{"type": "static", "method": "direct", "fixed": {clamp}, "loads": {load}}}}}"#), dev, is_gpu)?;
            let b = run_json(&format!(r#"{{"model": {stub}, "study": {{"type": "static", "method": "iterative", "tol": 1e-10, "fixed": {clamp}, "loads": {load}}}}}"#), dev, is_gpu)?;
            vec![chk("conjugate gradients on the device against the direct solver", f(&b, "max_displacement"), f(&a, "max_displacement"), 1e-6, "m")]
        }
        // (the block eigen-solver needs double precision: a device without it has no such case)
        "cantilever-block-modes" if !dev.double() => vec![],
        "cantilever-block-modes" => {
            let stub = beam.replace(&format!("{l}"), "5e-05");
            let a = run_json(&format!(r#"{{"model": {stub}, "study": {{"type": "modal", "method": "direct", "n_modes": 3, "fixed": {clamp}}}}}"#), dev, is_gpu)?;
            let b = run_json(&format!(r#"{{"model": {stub}, "study": {{"type": "modal", "method": "iterative", "tol": 1e-7, "n_modes": 3, "fixed": {clamp}}}}}"#), dev, is_gpu)?;
            vec![chk("block eigen-solver on the device, mode 1", fi(&b, "frequencies", 0), fi(&a, "frequencies", 0), 1e-5, "Hz"), chk("block eigen-solver on the device, mode 3", fi(&b, "frequencies", 2), fi(&a, "frequencies", 2), 1e-5, "Hz")]
        }
        "ring-down" => {
            // explicit time stepping: a step load makes the beam ring at its first mode
            let stub = beam.replace(&format!("{l}"), "2e-05").replace("\"cell\": [2.5e-6, 5e-6, 1e-6]", "\"cell\": [2e-6, 5e-6, 1e-6]");
            let fixed = clamp;
            let modes = run_json(&format!(r#"{{"model": {stub}, "study": {{"type": "modal", "method": "direct", "n_modes": 1, "fixed": {fixed}}}}}"#), dev, is_gpu)?;
            let f1 = fi(&modes, "frequencies", 0);
            let out = run_json(
                &format!(r#"{{"model": {stub}, "study": {{"type": "transient", "fixed": {fixed}, "duration": {dur}, "signal": {{"type": "step"}},
                     "loads": [{{"type": "force", "region": {{"min": [2e-05,-1,-1], "max": [2e-05,1,1]}}, "force": [0,0,1e-7]}}],
                     "probes": [{{"name": "tip", "region": {{"min": [2e-05,-1,-1], "max": [2e-05,1,1]}}}}]}}}}"#, dur = 4.0 / f1),
                dev,
                is_gpu,
            )?;
            let s: Vec<f64> = out.arrays["probe_tip"].data.iter().skip(2).step_by(3).copied().collect();
            let dt = f(&out, "dt");
            let mean = s.iter().sum::<f64>() / s.len() as f64;
            let cross: Vec<f64> = (1..s.len()).filter(|i| s[i - 1] < mean && s[*i] >= mean).map(|i| i as f64 * dt).collect();
            let period = (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64;
            vec![chk("explicit ring-down frequency against the eigenfrequency", 1.0 / period, f1, 0.02, "Hz")]
        }
        "prestress" => {
            // doubly clamped beam under residual tension: Rayleigh estimate with the clamped mode shape
            let sigma = 30e6;
            let spec = beam.replace("\"expansion\": [2.6e-6, 2.6e-6, 2.6e-6]", &format!("\"expansion\": [2.6e-6, 2.6e-6, 2.6e-6], \"residual_stress\": [{sigma},0,0,0,0,0]"));
            let both = format!(r#"[{{"region": {{"min": [0,-1,-1], "max": [0,1,1]}}}}, {{"region": {tip}}}]"#);
            let a = run_json(&format!(r#"{{"model": {spec}, "study": {{"type": "modal", "method": "direct", "n_modes": 1, "fixed": {both}}}}}"#), dev, is_gpu)?;
            let b = run_json(&format!(r#"{{"model": {spec}, "study": {{"type": "modal", "method": "direct", "n_modes": 1, "fixed": {both}, "prestress": [{{"type": "residual_stress"}}]}}}}"#), dev, is_gpu)?;
            let f0 = eb(4.730041);
            // f = f0 sqrt(1 + 0.2949 sigma A L^2 / (12 E I)) (clamped-clamped, first mode)
            let f1 = f0 * (1.0 + 0.2949 * sigma * w * t * l * l / (12.0 * e * inertia)).sqrt();
            vec![chk("clamped-clamped beam, first mode", fi(&a, "frequencies", 0), f0, 0.01, "Hz"), chk("the same beam under 30 MPa of tension", fi(&b, "frequencies", 0), f1, 0.015, "Hz")]
        }
        "pull-in" => {
            // a plate on a spring (an elastic layer with Poisson ratio 0) over a fixed electrode
            let (a, tp, gap, ls, es): (f64, f64, f64, f64, f64) = (10e-6, 1e-6, 2e-6, 2e-6, 1e6);
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{a},{a},{top}], "cell": [5e-6, 5e-6, 0.25e-6]}},
                        "materials": {{"metal0": {{"density": 2700, "conductor": true, "stiffness": [[1e12,0,0,0,0,0],[0,1e12,0,0,0,0],[0,0,1e12,0,0,0],[0,0,0,5e11,0,0],[0,0,0,0,5e11,0],[0,0,0,0,0,5e11]]}},
                                       "soft0": {{"density": 1000, "stiffness": [[{es},0,0,0,0,0],[0,{es},0,0,0,0],[0,0,{es},0,0,0],[0,0,0,{gs},0,0],[0,0,0,0,{gs},0],[0,0,0,0,0,{gs}]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{a},{a},{tp}], "material": "metal0"}},
                                   {{"type": "box", "min": [0,0,{z1}], "max": [{a},{a},{z2}], "material": "metal0"}},
                                   {{"type": "box", "min": [0,0,{z2}], "max": [{a},{a},{top}], "material": "soft0"}}]}},
                        "study": {{"type": "pull_in", "travel": {travel}, "steps": 24,
                                   "fixed": [{{"region": {{"min": [-1,-1,0], "max": [1,1,{tp}]}}}}, {{"region": {{"min": [-1,-1,{top}], "max": [1,1,1]}}}}],
                                   "terminals": [{{"name": "bottom", "region": {{"min": [-1,-1,0], "max": [1,1,{tp}]}}, "voltage": 0}},
                                                 {{"name": "top", "region": {{"min": [-1,-1,{z1}], "max": [1,1,{z2}]}}, "voltage": 1}}],
                                   "domain": {{"min": [-1,-1,{tp}], "max": [1,1,{z1}]}}}}}}"#,
                    top = 2.0 * tp + gap + ls,
                    z1 = tp + gap,
                    z2 = 2.0 * tp + gap,
                    gs = es / 2.0,
                    travel = 0.6 * gap
                ),
                dev,
                is_gpu,
            )?;
            let k = es * a * a / ls;
            vec![chk("pull-in voltage of a plate on a spring", f(&out, "voltage_factor"), (8.0 * k * gap.powi(3) / (27.0 * EPS0 * a * a)).sqrt(), 0.005, "V"), chk("travel at pull-in (one third of the gap)", f(&out, "displacement"), gap / 3.0, 0.05, "m")]
        }
        "piezo-thickness" => {
            let m = library("pzt5h").unwrap();
            let (c33, e33, eps33, rho) = (m.stiffness.unwrap()[2][2], m.piezo.unwrap()[2][2], m.permittivity[2][2] * EPS0, m.density);
            let tt = 2e-6;
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [0.25e-6, 0.25e-6, {tt}], "cell": [0.25e-6, 0.25e-6, {h}]}},
                                    "bodies": [{{"type": "box", "min": [0,0,0], "max": [0.25e-6, 0.25e-6, {tt}], "material": "pzt5h"}}]}},
                        "study": {{"type": "piezo", "analysis": "modal", "n_modes": 3, "port": 1, "fixed": [{{"dofs": "xy"}}],
                                   "terminals": [{{"name": "bottom", "region": {{"min": [-1,-1,0], "max": [1,1,0]}}}}, {{"name": "top", "region": {{"min": [-1,-1,{tt}], "max": [1,1,{tt}]}}}}]}}}}"#,
                    h = tt / 48.0
                ),
                dev,
                is_gpu,
            )?;
            let c33d = c33 + e33 * e33 / eps33;
            let fa = (c33d / rho).sqrt() / (2.0 * tt);
            let kt2 = e33 * e33 / (c33d * eps33);
            let mut x = 1.0f64;
            for _ in 0..100 {
                let g = x.tan() / x - 1.0 / kt2;
                let dg = 1.0 / (x * x.cos().powi(2)) - x.tan() / (x * x);
                x = (x - g / dg).clamp(0.1, 1.5707);
            }
            vec![chk("thickness-mode resonance of PZT-5H", fi(&out, "resonances", 1), 2.0 * fa * x / PI, 0.003, "Hz"), chk("thickness-mode anti-resonance", fi(&out, "antiresonances", 1), fa, 0.003, "Hz")]
        }
        "joule-bar" => {
            let (lb, wb, sig, kap, v) = (100e-6, 4e-6, 5e4, 30.0, 2.0);
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{lb},{wb},{wb}], "cell": [2.5e-6, {wb}, {wb}]}},
                                    "materials": {{"res": {{"density": 2320, "conductivity": {sig}, "thermal_conductivity": {kap}, "heat_capacity": 700,
                                                           "stiffness": [[1.6e11,0,0,0,0,0],[0,1.6e11,0,0,0,0],[0,0,1.6e11,0,0,0],[0,0,0,8e10,0,0],[0,0,0,0,8e10,0],[0,0,0,0,0,8e10]]}}}},
                                    "bodies": [{{"type": "box", "min": [0,0,0], "max": [{lb},{wb},{wb}], "material": "res"}}]}},
                        "study": {{"type": "joule",
                                   "terminals": [{{"name": "a", "region": {{"min": [0,-1,-1], "max": [0,1,1]}}, "voltage": {v}}}, {{"name": "b", "region": {{"min": [{lb},-1,-1], "max": [{lb},1,1]}}, "voltage": 0}}],
                                   "bcs": [{{"type": "temperature", "region": {{"min": [0,-1,-1], "max": [0,1,1]}}, "value": 0}}, {{"type": "temperature", "region": {{"min": [{lb},-1,-1], "max": [{lb},1,1]}}, "value": 0}}]}}}}"#
                ),
                dev,
                is_gpu,
            )?;
            vec![chk("resistance of a bar", f(&out, "resistance"), lb / (sig * wb * wb), 1e-8, "ohm"), chk("peak temperature of a Joule-heated bar", f(&out, "max_temperature"), sig * (v / lb) * (v / lb) * lb * lb / (8.0 * kap), 1e-3, "K")]
        }
        "tube-modes" => {
            let lt = 1e-3;
            let out = run_json(
                &format!(r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [2e-6,2e-6,{lt}], "cell": [2e-6, 2e-6, 12.5e-6]}}, "bodies": [{{"type": "box", "min": [0,0,0], "max": [2e-6,2e-6,{lt}], "material": "air"}}]}},
                             "study": {{"type": "acoustic", "analysis": "modal", "n_modes": 3}}}}"#),
                dev,
                is_gpu,
            )?;
            vec![chk("first resonance of a closed tube", fi(&out, "frequencies", 1), 343.2 / (2.0 * lt), 0.002, "Hz"), chk("second resonance of a closed tube", fi(&out, "frequencies", 2), 343.2 / lt, 0.005, "Hz")]
        }
        "thermoelectric-leg" => {
            // No-load optimum, Qcold = S Tc I - I²R/2 - K dT = 0.
            // Goupil et al. (2011), doi:10.3390/e13081481.
            use serde_json::json;
            let (s,sigma,k,tc) = (150e-6,5e4,3.,300.);
            let delta = s*s*sigma/k*tc*tc/2.;
            let mut mat = crate::Material::default();
            mat.conductivity=sigma; mat.thermal_conductivity=k; mat.seebeck=[s,0.];
            let spec = json!({"model":{"grid":{"min":[0,0,0],"max":[l,w,t],"cell":[l/24.,w,t]},
                "materials":{"leg":mat},"bodies":[{"type":"box","min":[0,0,0],"max":[l,w,t],"material":"leg"}]},
                "study":{"type":"thermoelectric","terminals":[{"name":"cold","region":{"max":[0,1,1]},"voltage":s*(tc+delta)},
                    {"name":"hot","region":{"min":[l,-1,-1]}}],
                    "bcs":[{"type":"temperature","region":{"min":[l,-1,-1]},"value":tc+delta}]}});
            let out = run_json(&spec.to_string(),dev,is_gpu)?;
            let rejected = -out.arrays["heat_reaction"].data.iter().sum::<f64>();
            vec![chk("thermoelectric leg: largest temperature drop without a heat load",tc+delta-out.arrays["temperature"].data[0],delta,0.002,"K"),
                 chk("heat it rejects at the hot end",rejected,f(&out,"power"),1e-8,"W")]
        }
        "thermoelastic" => {
            let (lb, tb, kap, cp, alpha, t0) = (100e-6, 4e-6, 90.0, 700.0, 2.6e-6, 300.0);
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{lb},{tb},{tb}], "cell": [2e-6, {tb}, {h}]}},
                                    "materials": {{"si0": {{"density": 2330, "thermal_conductivity": {kap}, "heat_capacity": {cp}, "expansion": [{alpha},{alpha},{alpha}],
                                                           "stiffness": [[1.6e11,0,0,0,0,0],[0,1.6e11,0,0,0,0],[0,0,1.6e11,0,0,0],[0,0,0,8e10,0,0],[0,0,0,0,8e10,0],[0,0,0,0,0,8e10]]}}}},
                                    "bodies": [{{"type": "box", "min": [0,0,0], "max": [{lb},{tb},{tb}], "material": "si0"}}]}},
                        "study": {{"type": "modal", "method": "direct", "n_modes": 1, "thermoelastic": true, "temperature": {t0},
                                   "fixed": [{{"region": {{"min": [0,-1,-1], "max": [0,1,1]}}}}, {{"dofs": "y"}}]}}}}"#,
                    h = tb / 12.0
                ),
                dev,
                is_gpu,
            )?;
            let w1 = 2.0 * PI * fi(&out, "frequencies", 0);
            vec![chk("thermoelastic Q of a flexural beam (Lifshitz-Roukes)", fi(&out, "q_thermoelastic", 0), lifshitz_roukes_q(160e9, alpha, t0, 2330.0, cp, kap, tb, w1), 0.03, "")]
        }
        "acceleration-pickup" => {
            // With electrodes on the ends of a uniform rod, projection on
            // sin(pi*x/2L) gives tip motion -16*rho*L^2/(pi^3 E) per acceleration.
            use serde_json::json;
            let mat = crate::Material::isotropic("rod", e, 0.0, rho);
            let spec = json!({"model":{"grid":{"min":[0,0,0],"max":[l,w,t],"cell":[l/32.,w,t]},
                "materials":{"rod":mat},"bodies":[{"type":"box","min":[0,0,0],"max":[l,w,t],"material":"rod"}]},
                "study":{"type":"rom","n_modes":1,"fixed":[{"dofs":"yz"},{"region":{"max":[0,1,1]}}],
                    "terminals":[{"name":"base","region":{"max":[0,1,1]}},{"name":"tip","region":{"min":[l,-1,-1]}}]}});
            let out = run_json(&spec.to_string(), dev, is_gpu)?;
            vec![chk("a rod under acceleration along its axis: capacitance of its end per unit of acceleration",out.meta["acceleration_capacitance"][0][0][0].as_f64().unwrap(),
                     16.*EPS0*w*t*rho/(PI.powi(3)*e),0.01,"F/(m/s^2)")]
        }
        "planar-pickup" => {
            // Tip translations of a rectangular cantilever in the two bending
            // directions. The first beam mode has tip-referred mass rho A L/4.
            use serde_json::json;
            let (length, a, b) = (160e-6_f64, 8e-6_f64, 6e-6_f64);
            let mat = crate::Material::isotropic("beam", e, 0.0, rho);
            let spec = json!({"model":{"grid":{"min":[0,0,0],"max":[a,b,length],"cell":[a/2.0,b/2.0,length/32.0]},
                "materials":{"beam":mat},"bodies":[{"type":"box","min":[0,0,0],"max":[a,b,length],"material":"beam"}]},
                "study":{"type":"rom","n_modes":2,"fixed":[{"region":{"max":[1,1,0]}}],
                    "terminals":[{"name":"base","region":{"max":[1,1,0]}},{"name":"tip","region":{"min":[-1,-1,length]}}],
                    "planar":{"min":[-1,-1,length]}}});
            let out = run_json(&spec.to_string(), dev, is_gpu)?;
            let p = &out.meta["planar"];
            let k0 = 0.25*1.875104_f64.powi(4)*e*a*b/(12.0*length.powi(3));
            vec![chk("pickup at the tip of a cantilever: stiffness along x", p["stiffness"][0][0].as_f64().unwrap(), k0*a*a, 0.02, "N/m"),
                 chk("stiffness along y", p["stiffness"][1][1].as_f64().unwrap(), k0*b*b, 0.02, "N/m"),
                 chk("mass of the mode there", p["mass"][0][0].as_f64().unwrap(), rho*a*b*length/4.0, 0.02, "kg")]
        }
        "rom-losses" => {
            use serde_json::json;
            let mut stiff = crate::Material::isotropic("plate", 1e12, 0.0, 2700.0);
            let mut soft = crate::Material::isotropic("spring", 1e4, 0.0, 1000.0);
            for mat in [&mut stiff, &mut soft] {
                mat.loss_factor = 1e-3;
                mat.tc_stiffness = [-60e-6, 0.0];
                mat.expansion = [2.6e-6; 3];
            }
            let (length, width, gap) = (200e-6, 100e-6, 2e-6);
            let pressures = [100.0, 1000.0, 10000.0, 100000.0];
            let spec = json!({"model":{"grid":{"min":[0,0,-2e-6],"max":[length,width,4e-6],"cell":[length/32.0,width/16.0,1e-6]},
                "materials":{"plate":stiff,"spring":soft},"bodies":[
                    {"type":"box","min":[0,0,0],"max":[length,width,2e-6],"material":"plate"},
                    {"type":"box","min":[0,0,2e-6],"max":[length,width,4e-6],"material":"spring"}]},
                "study":{"type":"rom","n_modes":1,"fixed":[{"dofs":"xy"},{"region":{"min":[-1,-1,4e-6],"max":[1,1,1]}}],
                    "terminals":[{"name":"plate","region":{"material":"plate"}},{"name":"wall","region":{"max":[1,1,-2e-6]}}],
                    "environment":{"temperature":293.15,"pressure":1000.0,"pressures":pressures,
                        "film":[{"gap":gap,"region":{"material":"plate"},"face":"z-"}]}}});
            let out = run_json(&spec.to_string(), dev, is_gpu)?;
            let mode = &out.meta["loss_budget"]["modes"][0];
            let w = fi(&out, "lambda", 0).sqrt();
            let phi = out.arrays["modes"].data[3*2+2]; // first node of the plate, above the two gap cells
            let mut checks = vec![chk("losses of a reduced model: Q of the material loss", mode["q_material"].as_f64().unwrap(), 1000.0, 0.001, ""),
                chk("its temperature coefficient of frequency", mode["tcf"].as_f64().unwrap()*1e6, (-60.0+2.6)/2.0, 0.005, "ppm/K")];
            // Veijola et al. (1995), doi:10.1016/0924-4247(95)00995-7.
            // Blech (1983), On Isothermal Squeeze Films, doi:10.1115/1.3254692.
            for (j, p) in pressures.into_iter().enumerate() {
                let kn: f64 = 68e-9 * 101325.0 / (p * gap);
                let (c, _) = rigid_plate_film(length, width, gap, 1.81e-5/(1.0+9.638*kn.powf(1.159)), p, w);
                let gas = mode["damping"][j].as_f64().unwrap() - w/mode["q_material"].as_f64().unwrap();
                checks.push(chk(["damping of its gas film at 100 Pa", "at 1 kPa", "at 10 kPa", "at 100 kPa"][j], gas/(phi*phi), c, 0.025, "N s/m"));
            }
            checks
        }
        "squeeze-film" => {
            // a stiff plate hanging from a soft layer bounces on the gas film
            // under it: Q = omega m / c with the damping of a rigid plate
            let (lp, wp, tp, ls, gap) = (200e-6, 100e-6, 2e-6, 2e-6, 2e-6);
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{lp},{wp},{top}], "cell": [{hx}, {hy}, 1e-6]}},
                        "materials": {{"plate0": {{"density": 2700, "stiffness": [[1e12,0,0,0,0,0],[0,1e12,0,0,0,0],[0,0,1e12,0,0,0],[0,0,0,5e11,0,0],[0,0,0,0,5e11,0],[0,0,0,0,0,5e11]]}},
                                       "soft0": {{"density": 1000, "stiffness": [[1e4,0,0,0,0,0],[0,1e4,0,0,0,0],[0,0,1e4,0,0,0],[0,0,0,5e3,0,0],[0,0,0,0,5e3,0],[0,0,0,0,0,5e3]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{lp},{wp},{tp}], "material": "plate0"}},
                                   {{"type": "box", "min": [0,0,{tp}], "max": [{lp},{wp},{top}], "material": "soft0"}}]}},
                        "study": {{"type": "modal", "method": "direct", "n_modes": 1, "fixed": [{{"dofs": "xy"}}, {{"region": {{"min": [-1,-1,{top}], "max": [1,1,1]}}}}],
                                   "film": {{"region": {{"min": [-1,-1,0], "max": [1,1,0]}}, "face": "z-", "gap": {gap}, "mean_free_path": 0}}}}}}"#,
                    top = tp + ls,
                    hx = lp / 48.0,
                    hy = wp / 24.0
                ),
                dev,
                is_gpu,
            )?;
            let w1 = 2.0 * PI * fi(&out, "frequencies", 0);
            let (c, _) = rigid_plate_film(lp, wp, gap, 1.81e-5, 101_325.0, w1);
            // displacement of the plate in the mode of unit modal mass
            let phi = out.arrays["modes"].data[2];
            vec![chk("squeeze-film Q of a plate on a spring (Reynolds series)", fi(&out, "q_film", 0), w1 / (c * phi * phi), 0.03, "")]
        }
        "piezo-loss" => {
            // a column of PZT-5H in thickness strain, far below its resonance: a lossy capacitor
            let (tan_e, tan_p, eta, tt, a, freq) = (0.02, 0.015, 0.01, 2e-6, 0.5e-6, 1e3);
            let m = library("pzt5h").unwrap();
            let mut lossy = serde_json::to_value(&m)?;
            lossy["dielectric_loss"] = tan_e.into();
            lossy["piezo_loss"] = tan_p.into();
            lossy["loss_factor"] = eta.into();
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{a},{a},{tt}], "cell": [{a}, {a}, {h}]}}, "materials": {{"lossy": {lossy}}},
                                    "bodies": [{{"type": "box", "min": [0,0,0], "max": [{a},{a},{tt}], "material": "lossy"}}]}},
                        "study": {{"type": "piezo", "analysis": "admittance", "freqs": [{freq}], "port": 1, "fixed": [{{"dofs": "xy"}}, {{"region": {{"min": [-1,-1,0], "max": [1,1,0]}}, "dofs": "z"}}],
                                   "terminals": [{{"name": "bottom", "region": {{"min": [-1,-1,0], "max": [1,1,0]}}}}, {{"name": "top", "region": {{"min": [-1,-1,{tt}], "max": [1,1,{tt}]}}}}]}}}}"#,
                    h = tt / 4.0
                ),
                dev,
                is_gpu,
            )?;
            let y = &out.arrays["admittance"].data;
            let (c33, e33, eps33) = (m.stiffness.unwrap()[2][2], m.piezo.unwrap()[2][2], m.permittivity[2][2] * EPS0);
            let k2 = e33 * e33 / (c33 * eps33);
            // to first order in the tangents; the complex closed form is in the unit test, to nine digits
            vec![
                chk("capacitance of a clamped piezoelectric column", y[1] / (2.0 * PI * freq), (eps33 + e33 * e33 / c33) * a * a / tt, 1e-3, "F"),
                chk("its loss tangent with dielectric, coupling and mechanical loss", y[0] / y[1], (tan_e + k2 * (2.0 * tan_p + eta)) / (1.0 + k2), 2e-3, ""),
            ]
        }
        "rotating-frame" => {
            // a square bar clamped at one end, turning about its axis at 5 % of its bending frequency
            let stub = beam.replace(&format!("{l}"), "4e-05").replace(&format!("{w}"), &format!("{t}")).replace("\"cell\": [2.5e-6, 5e-6, 1e-6]", "\"cell\": [2e-6, 1e-6, 1e-6]");
            let still = run_json(&format!(r#"{{"model": {stub}, "study": {{"type": "modal", "method": "direct", "n_modes": 2, "fixed": {clamp}}}}}"#), dev, is_gpu)?;
            let f0 = fi(&still, "frequencies", 0);
            let turn = 0.05 * f0;
            let out = run_json(&format!(r#"{{"model": {stub}, "study": {{"type": "modal", "method": "direct", "n_modes": 2, "fixed": {clamp}, "rotation": [{}, 0, 0]}}}}"#, 2.0 * PI * turn), dev, is_gpu)?;
            vec![chk("backward whirl of a bar turning about its axis", fi(&out, "rotating_frequencies", 0), f0 - turn, 2e-4, "Hz"), chk("forward whirl", fi(&out, "rotating_frequencies", 1), f0 + turn, 2e-4, "Hz")]
        }
        "heat-radiation" | "melting-front" | "self-heating" => {
            let (lb, wb, kap, cp, rho_b, sig) = (100e-6, 4e-6, 30.0, 700.0, 2320.0, 5e4);
            let bar = |n: usize, more: &str| {
                format!(
                    r#"{{"grid": {{"min": [0,0,0], "max": [{lb},{wb},{wb}], "cell": [{h}, {wb}, {wb}]}},
                        "materials": {{"m0": {{"density": {rho_b}, "conductivity": {sig}, "thermal_conductivity": {kap}, "heat_capacity": {cp}{more},
                                              "stiffness": [[1.6e11,0,0,0,0,0],[0,1.6e11,0,0,0,0],[0,0,1.6e11,0,0,0],[0,0,0,8e10,0,0],[0,0,0,0,8e10,0],[0,0,0,0,0,8e10]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{lb},{wb},{wb}], "material": "m0"}}]}}"#,
                    h = lb / n as f64
                )
            };
            let (x0, x1) = (r#"{"min": [0,-1,-1], "max": [0,1,1]}"#.to_string(), format!(r#"{{"min": [{lb},-1,-1], "max": [{lb},1,1]}}"#));
            match name {
                "heat-radiation" => {
                    // a flux into one end leaves the other by radiation into surroundings at 300 K (temperatures in kelvin)
                    let (q, eps, amb) = (1e4f64, 0.8f64, 300.0f64);
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "thermal", "reference": 0, "bcs": [{{"type": "flux", "region": {x0}, "face": "x-", "flux": {q}}},
                                {{"type": "radiation", "region": {x1}, "face": "x+", "ambient": {amb}}}]}}}}"#,
                            m = bar(10, &format!(r#", "emissivity": {eps}"#))
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let end: f64 = (q / (eps * crate::material::SIGMA_SB) + amb.powi(4)).powf(0.25);
                    vec![chk("temperature of an end that radiates a heat flux away", f(&out, "max_temperature"), end + q * lb / kap, 1e-6, "K")]
                }
                "melting-front" => {
                    // a solid at its melting point, one wall suddenly 10 K hotter (Stefan's problem)
                    let (wall, latent, half, n, steps) = (10.0, 14000.0, 0.05, 100usize, 400usize);
                    let erf = |x: f64| {
                        let m = 2000;
                        let h = x / m as f64;
                        2.0 / PI.sqrt() * h / 3.0 * (0..=m).map(|i| (-(i as f64 * h).powi(2)).exp() * if i == 0 || i == m { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 }).sum::<f64>()
                    };
                    let (mut lo, mut hi) = (0.0f64, 2.0f64);
                    for _ in 0..80 {
                        let mid = 0.5 * (lo + hi);
                        if mid * (mid * mid).exp() * erf(mid) < cp * wall / latent / PI.sqrt() { lo = mid } else { hi = mid }
                    }
                    let lambda = 0.5 * (lo + hi);
                    let alpha = kap / (rho_b * cp);
                    let time = (0.4 * lb / (2.0 * lambda)).powi(2) / alpha;
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "thermal", "dt": {dt}, "steps": {steps}, "initial": {start}, "bcs": [{{"type": "temperature", "region": {x0}, "value": {wall}}}]}}}}"#,
                            m = bar(n, &format!(r#", "phase_change": [{}, {latent}, {half}]"#, crate::material::T_REF)),
                            dt = time / steps as f64,
                            start = -half
                        ),
                        dev,
                        is_gpu,
                    )?;
                    // molten length: half a cell at the wall and a cell for every node behind it (four nodes to a section)
                    let molten = (out.arrays["liquid_fraction"].data.iter().sum::<f64>() / 4.0 - 0.5) * lb / n as f64;
                    vec![chk("position of a melting front (Stefan)", molten, 2.0 * lambda * (alpha * time).sqrt(), 0.02, "m")]
                }
                _ => {
                    // a bar between cold ends and 1 V whose resistance rises by 0.39 % per kelvin
                    let (v, a) = (1.0f64, 3.9e-3f64);
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "joule",
                                "terminals": [{{"name": "a", "region": {x0}, "voltage": {v}}}, {{"name": "b", "region": {x1}, "voltage": 0}}],
                                "bcs": [{{"type": "temperature", "region": {x0}, "value": 0}}, {{"type": "temperature", "region": {x1}, "value": 0}}]}}}}"#,
                            m = bar(40, &format!(r#", "tc_resistivity": {a}"#))
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let mm = 2.0 / lb * (v / (2.0 * (kap / (sig * a)).sqrt())).atan();
                    vec![
                        chk("peak temperature of a resistor that heats itself", f(&out, "max_temperature"), (1.0 / (mm * lb / 2.0).cos() - 1.0) / a, 1e-3, "K"),
                        chk("its current", fi(&out, "currents", 0).abs(), mm * (kap * sig / a).sqrt() * wb * wb, 1e-3, "A"),
                    ]
                }
            }
        }
        "absorbing-layer" | "sound-in-flow" | "narrow-slit" | "porous-layer" | "sound-in-time" => {
            // a tube of air along z, one cell across
            let air = library("air").unwrap();
            let (rho, c) = (air.density, air.sound_speed.unwrap());
            let tube = |parts: &[(&str, f64)], cell: f64, materials: &str| {
                let mut z = 0.0;
                let bodies: Vec<String> = parts
                    .iter()
                    .map(|(m, len)| {
                        z += len;
                        format!(r#"{{"type": "box", "min": [0,0,{}], "max": [2e-6,2e-6,{z}], "material": "{m}"}}"#, z - len)
                    })
                    .collect();
                format!(r#"{{"grid": {{"min": [0,0,0], "max": [2e-6,2e-6,{z}], "cell": [2e-6, 2e-6, {cell}]}}, "materials": {{{materials}}}, "bodies": [{}]}}"#, bodies.join(", "))
            };
            let plane = |z: f64| format!(r#"{{"min": [-1,-1,{z}], "max": [1,1,{z}]}}"#);
            let v = 1e-3;
            // the pressure at the piston (complex) for a wall velocity v; `more` adds fields to the study
            let piston = |model: &str, fr: f64, more: &str| -> Result<num_complex::Complex64> {
                let w = 2.0 * PI * fr;
                let out = run_json(
                    &format!(
                        r#"{{"model": {model}, "study": {{"type": "acoustic", "analysis": "harmonic", "freqs": [{fr}], "bcs": [{{"type": "acceleration", "region": {r}, "face": "z-", "accel": {a}}}],
                            "probes": [{{"name": "piston", "region": {r}}}]{more}}}}}"#,
                        r = plane(0.0),
                        a = w * v
                    ),
                    dev,
                    is_gpu,
                )?;
                let d = &out.arrays["probe_piston"].data;
                // (the acceleration is i w v: the pressure in phase with the velocity is i times the one computed)
                Ok(num_complex::Complex64::new(d[0], d[1]) * num_complex::Complex64::new(0.0, 1.0))
            };
            let i = num_complex::Complex64::new(0.0, 1.0);
            match name {
                "absorbing-layer" => {
                    let (lt, fr) = (1e-3, 1e6);
                    let lambda = c / fr;
                    let p = piston(&tube(&[("air", lt)], lt / 250.0, ""), fr, &format!(r#", "pml": {{"thickness": [[0,0],[0,0],[0,{lambda}]], "strength": 6}}"#))?;
                    vec![chk("a piston into a tube closed by an absorbing layer: pressure", p.re, rho * c * v, 2e-3, "Pa"), chk("standing-wave ratio left by the layer", 1.0 + (p.im / p.re).abs(), 1.0, 2e-3, "")]
                }
                "sound-in-flow" => {
                    // a tone held at the inlet, a flow at Mach 0.3 along the tube: the phase at the outlet
                    let (lt, fr, mach) = (1e-3, 400e3, 0.3);
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "acoustic", "analysis": "harmonic", "freqs": [{fr}], "flow": [0, 0, {u}],
                                "bcs": [{{"type": "pressure", "region": {a}, "value": 1}}, {{"type": "radiation", "region": {b}, "face": "z+"}}], "probes": [{{"name": "out", "region": {b}}}]}}}}"#,
                            m = tube(&[("air", lt)], lt / 200.0, ""),
                            u = mach * c,
                            a = plane(0.0),
                            b = plane(lt)
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let d = &out.arrays["probe_out"].data;
                    let turns = 2.0 * PI * fr / c * lt / (1.0 + mach);
                    // the phase lag at the outlet, unwrapped to the turn the closed form names
                    let lag = (-d[1]).atan2(d[0]).rem_euclid(2.0 * PI) + 2.0 * PI * (turns / (2.0 * PI)).floor();
                    vec![chk("phase of a tone carried by a flow at Mach 0.3", lag, turns, 2e-3, "rad"), chk("its amplitude at the outlet", d[0].hypot(d[1]), 1.0, 2e-3, "")]
                }
                "narrow-slit" => {
                    // a slit one micrometre high and 200 long, closed at its end
                    let (ls, hs, fr) = (200e-6, 1e-6, 1e5);
                    let mut gap = serde_json::to_value(&air)?;
                    gap["narrow"] = serde_json::json!({"shape": "slit", "height": hs});
                    let p = piston(&tube(&[("gap", ls)], ls / 200.0, &format!(r#""gap": {gap}"#)), fr, "")?;
                    let w = 2.0 * PI * fr;
                    let (mu, kap, cp, gamma) = (air.viscosity, air.thermal_conductivity, air.heat_capacity, air.heat_ratio);
                    let share = |k2: num_complex::Complex64| {
                        let z = k2.sqrt() * (0.5 * hs);
                        1.0 - z.tanh() / z
                    };
                    let rho_c = rho / share(i * w * rho / mu);
                    let bulk = rho * c * c / (gamma - (gamma - 1.0) * share(i * w * rho * cp / kap));
                    let z = -i * (rho_c * bulk).sqrt() / (w * (rho_c / bulk).sqrt() * ls).tan() * v;
                    vec![chk("a slit with its boundary layers: pressure in phase with the piston", p.re, z.re, 3e-3, "Pa"), chk("and a quarter period behind it", p.im, z.im, 3e-3, "Pa")]
                }
                "porous-layer" => {
                    // 300 um of air, then 200 um of an absorber on the rigid end
                    let (la, d, fr) = (300e-6, 200e-6, 200e3);
                    let (phi, sigma, tort, lv, lt) = (0.95, 5e4, 1.2, 20e-6, 40e-6);
                    let mut foam = serde_json::to_value(&air)?;
                    foam["porous"] = serde_json::json!({"porosity": phi, "resistivity": sigma, "tortuosity": tort, "viscous_length": lv, "thermal_length": lt});
                    let p = piston(&tube(&[("air", la), ("foam", d)], 2.5e-6, &format!(r#""foam": {foam}"#)), fr, "")?;
                    let w = 2.0 * PI * fr;
                    let (mu, gamma) = (air.viscosity, air.heat_ratio);
                    let th = rho * air.heat_capacity / air.thermal_conductivity;
                    // Johnson, Champoux and Allard
                    let rho_c = tort * rho / phi * (1.0 + sigma * phi / (rho * tort) / (i * w) * (1.0 + i * (4.0 * tort * tort * mu * rho * w / (sigma * sigma * lv * lv * phi * phi))).sqrt());
                    let bulk = rho * c * c / phi / (gamma - (gamma - 1.0) / (1.0 + 8.0 / (i * w * lt * lt * th) * (1.0 + i * (w * th * lt * lt / 16.0)).sqrt()));
                    let zs = -i * (rho_c * bulk).sqrt() / (w * (rho_c / bulk).sqrt() * d).tan();
                    let (z0, t) = (rho * c, (w / c * la).tan());
                    let z = z0 * (zs + i * z0 * t) / (z0 + i * zs * t) * v;
                    vec![chk("a porous layer on a wall: pressure in phase with the piston", p.re, z.re, 5e-3, "Pa"), chk("and a quarter period behind it", p.im, z.im, 5e-3, "Pa")]
                }
                _ => {
                    // a piston starts a tone into a tube with a radiating end: the travelling wave rho c v
                    let (lt, fr, steps) = (1e-3, 500e3, 1200usize);
                    let w = 2.0 * PI * fr;
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "acoustic", "analysis": "transient", "dt": {dt}, "steps": {steps}, "signal": {{"type": "sine", "freq": {fr}, "ramp": 2}},
                                "bcs": [{{"type": "acceleration", "region": {a}, "face": "z-", "accel": {acc}}}, {{"type": "radiation", "region": {b}, "face": "z+"}}], "probes": [{{"name": "mid", "region": {mid}}}]}}}}"#,
                            m = tube(&[("air", lt)], lt / 80.0, ""),
                            dt = 1.0 / (100.0 * fr),
                            a = plane(0.0),
                            b = plane(lt),
                            mid = plane(0.5 * lt),
                            acc = w * v
                        ),
                        dev,
                        is_gpu,
                    )?;
                    // the swing over the last period (a piston brought in gently still ends with a small steady drift,
                    // which the open end answers with a steady pressure)
                    let tail = &out.arrays["probe_mid"].data[steps - 100..];
                    let swing = 0.5 * (tail.iter().fold(f64::NEG_INFINITY, |m, p| m.max(*p)) - tail.iter().fold(f64::INFINITY, |m, p| m.min(*p)));
                    vec![chk("a tone in time, travelling down a tube", swing, rho * c * v, 5e-3, "Pa")]
                }
            }
        }
        "far-field" => {
            // one cell breathes in a box of air closed by absorbing layers; the pressure 40 cells away, outside the grid
            let (h, n, accel) = (20e-6, 21usize, 1.0);
            let (side, c0, rho0) = (n as f64 * h, 343.2, 1.204);
            let mid = 0.5 * side;
            let fr = c0 / (16.0 * h);
            let hole = format!(r#"{{"min": [{a},{a},{a}], "max": [{b},{b},{b}]}}"#, a = mid - h, b = mid + h);
            let bcs: Vec<String> = ["x-", "x+", "y-", "y+", "z-", "z+"].iter().map(|f| format!(r#"{{"type": "acceleration", "region": {hole}, "face": "{f}", "accel": {accel}}}"#)).collect();
            let far = [mid + 40.0 * h, mid, mid];
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{side},{side},{side}], "cell": {h}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{side},{side},{side}], "material": "air"}}, {{"type": "box", "min": [{a},{a},{a}], "max": [{b},{b},{b}], "material": "void"}}]}},
                        "study": {{"type": "acoustic", "analysis": "harmonic", "freqs": [{fr}], "bcs": [{bcs}], "pml": {{"thickness": [[{t},{t}],[{t},{t}],[{t},{t}]], "strength": 6}},
                                   "far_field": {{"surface": {{"min": [{s0},{s0},{s0}], "max": [{s1},{s1},{s1}]}}, "points": [{far:?}]}}}}}}"#,
                    a = mid - 0.5 * h,
                    b = mid + 0.5 * h,
                    bcs = bcs.join(", "),
                    t = 5.0 * h,
                    s0 = mid - 2.6 * h,
                    s1 = mid + 2.6 * h
                ),
                dev,
                is_gpu,
            )?;
            let d = &out.arrays["far_pressure"].data;
            // a pulsating sphere of the cell's volume: rho Q / (4 pi r sqrt(1 + (k a)^2))
            let (k, a, r) = (2.0 * PI * fr / c0, h * (3.0 / (4.0 * PI)).powf(1.0 / 3.0), 40.0 * h);
            vec![chk("far field of a small source, outside the grid", d[0].hypot(d[1]), rho0 * accel * 6.0 * h * h / (4.0 * PI * r * (1.0 + (k * a).powi(2)).sqrt()), 0.03, "Pa")]
        }
        "ray-in-a-gradient" => {
            // the speed of sound rises by 2 % per metre of height: a ray started 0.3 rad above the horizontal is a circle
            let (g, angle, z0, c0) = (0.02f64, 0.3f64, 5.005f64, 343.2f64);
            let c_start = c0 * (1.0 + g * z0);
            let range = 2.0 * c_start * angle.tan() / (c0 * g);
            let time = ((1.0 + angle.sin()) / (1.0 - angle.sin())).ln() / (c0 * g);
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{lx},1,12], "cell": [{cx}, 1, 3]}}, "bodies": [{{"type": "box", "min": [0,0,0], "max": [{lx},1,12], "material": "air"}}]}},
                        "study": {{"type": "rays", "max_time": {tmax}, "speed_gradient": [0, 0, {g}], "paths": true, "sources": [{{"origin": [0, 0.5, {z0}], "directions": [[{dx}, 0, {dz}]]}}]}}}}"#,
                    lx = 1.2 * range,
                    cx = 0.3 * range,
                    tmax = 1.5 * time,
                    dx = angle.cos(),
                    dz = angle.sin()
                ),
                dev,
                is_gpu,
            )?;
            let (pts, times) = (&out.arrays["path_points"].data, &out.arrays["path_times"].data);
            // where the ray comes back down through its starting height
            let back = (1..times.len()).find(|q| pts[3 * q + 2] <= z0 && pts[3 * q - 1] > z0 && pts[3 * q] > 0.1 * range).unwrap_or(1);
            let frac = (pts[3 * back - 1] - z0) / (pts[3 * back - 1] - pts[3 * back + 2]);
            vec![
                chk("range of a ray bent by a speed gradient", pts[3 * back - 3] + frac * (pts[3 * back] - pts[3 * back - 3]), range, 2e-3, "m"),
                chk("its travel time", times[back - 1] + frac * (times[back] - times[back - 1]), time, 2e-3, "s"),
            ]
        }
        "room-echo" => {
            // a source and a receiver above a floor that takes 30 % of the power: direct sound and echo
            let out = run_json(
                r#"{"model": {"grid": {"min": [0,0,0], "max": [40,40,21], "cell": [40, 40, 1]},
                               "bodies": [{"type": "box", "min": [0,0,0], "max": [40,40,21], "material": "air"}, {"type": "box", "min": [0,0,0], "max": [40,40,1], "material": "sio2"}]},
                    "study": {"type": "rays", "max_time": 0.2, "absorption": 0.3, "sources": [{"origin": [15, 20, 4], "count": 200000}], "receivers": [{"center": [25, 20, 6], "radius": 0.5}]}}"#,
                dev,
                is_gpu,
            )?;
            let (direct, echo) = (104f64.sqrt(), 164f64.sqrt());
            let latest = out.arrays["arrival_time"].data.iter().fold(0.0f64, |m, t| m.max(*t));
            vec![
                chk("sound intensity of a source and its echo from a floor", fi(&out, "intensity", 0), (1.0 / (direct * direct) + 0.7 / (echo * echo)) / (4.0 * PI), 0.05, "W/m^2"),
                chk("arrival time of the echo", latest, echo / 343.2, 1e-3, "s"),
            ]
        }
        "slide-film" | "perforated-film" => {
            // a stiff plate under a soft layer that is fixed on top: the plate slides, or bounces, on the gas below it
            let (lp, wp, tp, ls, gap) = (200e-6, 100e-6, 2e-6, 2e-6, 2e-6);
            let sliding = name == "slide-film";
            let study = if sliding {
                format!(r#""fixed": [{{"dofs": "yz"}}, {{"region": {{"min": [-1,-1,{top}], "max": [1,1,1]}}}}], "slide": [{{"region": {{"min": [-1,-1,0], "max": [1,1,0]}}, "face": "z-", "gap": {gap}, "pressure": 10132.5}}]"#, top = tp + ls)
            } else {
                format!(
                    r#""fixed": [{{"dofs": "xy"}}, {{"region": {{"min": [-1,-1,{top}], "max": [1,1,1]}}}}],
                       "film": {{"region": {{"min": [-1,-1,0], "max": [1,1,0]}}, "face": "z-", "gap": {gap}, "mean_free_path": 0, "perforation": {{"pitch": 1e-5, "radius": 2e-6, "thickness": {tp}}}}}"#,
                    top = tp + ls
                )
            };
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{lp},{wp},{top}], "cell": [{hx}, {hy}, 1e-6]}},
                        "materials": {{"plate0": {{"density": 2700, "stiffness": [[1e12,0,0,0,0,0],[0,1e12,0,0,0,0],[0,0,1e12,0,0,0],[0,0,0,5e11,0,0],[0,0,0,0,5e11,0],[0,0,0,0,0,5e11]]}},
                                       "soft0": {{"density": 1000, "stiffness": [[1e4,0,0,0,0,0],[0,1e4,0,0,0,0],[0,0,1e4,0,0,0],[0,0,0,5e3,0,0],[0,0,0,0,5e3,0],[0,0,0,0,0,5e3]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{lp},{wp},{tp}], "material": "plate0"}},
                                   {{"type": "box", "min": [0,0,{tp}], "max": [{lp},{wp},{top}], "material": "soft0"}}]}},
                        "study": {{"type": "modal", "method": "direct", "n_modes": 1, {study}}}}}"#,
                    top = tp + ls,
                    hx = lp / 48.0,
                    hy = wp / 24.0
                ),
                dev,
                is_gpu,
            )?;
            let w1 = 2.0 * PI * fi(&out, "frequencies", 0);
            let mu = 1.81e-5;
            if sliding {
                // the gas at a tenth of an atmosphere: it slips on both walls by ten times 68 nm, and follows the
                // plate through the whole gap (Stokes: mu q coth(q g) with slip)
                let (slip, rho) = (68e-8, 0.1204);
                let q = num_complex::Complex64::new(0.0, w1 * rho / mu).sqrt();
                let (ch, sh) = ((q * gap).cosh(), (q * gap).sinh());
                let drag = (mu * q * (ch + slip * q * sh) / ((1.0 + slip * slip * q * q) * sh + 2.0 * slip * q * ch)).re;
                // displacement of the plate along x in the mode of unit modal mass
                let phi = out.arrays["modes"].data[0];
                vec![chk("slide-film Q of a plate on a spring (Stokes flow with slip)", fi(&out, "q_slide", 0), w1 / (drag * lp * wp * phi * phi), 2e-3, ""), chk("its drag against plain Couette flow with slip", drag, mu / (gap + 2.0 * slip), 2e-3, "Pa s/m")]
            } else {
                // each hole drains the cell around it (Bao and others 2003): the leak of the film
                let cell = 1e-5 / PI.sqrt();
                let beta: f64 = 2e-6 / cell;
                let leak = 1.0 / (3.0 * mu * cell * cell * (4.0 * beta * beta - beta.powi(4) - 4.0 * beta.ln() - 3.0) / (2.0 * gap.powi(3)) + 8.0 * mu * (tp + 3.0 * PI * 2e-6 / 8.0) / (beta * beta * 4e-12));
                let (c, _) = crate::damping::perforated_plate_film(lp, wp, gap, mu, 101_325.0, w1, leak);
                let phi = out.arrays["modes"].data[2];
                vec![chk("squeeze-film Q of a perforated plate (Reynolds series with leaking holes)", fi(&out, "q_film", 0), w1 / (c * phi * phi), 0.03, "")]
            }
        }
        "electrostriction" => {
            // a slab between two electrodes, free to strain: M11 E^2 along the field, M12 E^2 across
            let (a, tt, volts, m11, m12) = (10e-6, 2e-6, 100.0f64, 2e-18, -0.6e-18);
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{a},{a},{tt}], "cell": [{h}, {h}, {hz}]}},
                        "materials": {{"relaxor": {{"density": 7800, "permittivity": [[2000,0,0],[0,2000,0],[0,0,2000]], "electrostriction": [{m11}, {m12}],
                                        "stiffness": [[1.2e11,6e10,6e10,0,0,0],[6e10,1.2e11,6e10,0,0,0],[6e10,6e10,1.2e11,0,0,0],[0,0,0,3e10,0,0],[0,0,0,0,3e10,0],[0,0,0,0,0,3e10]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{a},{a},{tt}], "material": "relaxor"}}]}},
                        "study": {{"type": "electrostriction",
                            "terminals": [{{"name": "bottom", "region": {{"min": [-1,-1,0], "max": [1,1,0]}}}}, {{"name": "top", "region": {{"min": [-1,-1,{tt}], "max": [1,1,{tt}]}}, "voltage": {volts}}}],
                            "fixed": [{{"region": {{"min": [-1,-1,0], "max": [1,1,0]}}, "dofs": "z"}}, {{"region": {{"min": [0,-1,-1], "max": [0,1,1]}}, "dofs": "x"}}, {{"region": {{"min": [-1,0,-1], "max": [1,0,1]}}, "dofs": "y"}}]}}}}"#,
                    h = a / 4.0,
                    hz = tt / 2.0
                ),
                dev,
                is_gpu,
            )?;
            let u = &out.arrays["displacement"];
            // the far top corner: last node of the lattice
            let n = u.data.len();
            let field = volts / tt;
            vec![chk("electrostriction: thickening of a slab", u.data[n - 1], m11 * field * field * tt, 1e-9, "m"), chk("its sideways contraction", u.data[n - 3], m12 * field * field * a, 1e-9, "m"), chk("it stays free of stress", 1.0 + f(&out, "max_von_mises") / 1e6, 1.0, 1e-6, "")]
        }
        "ferroelectric-loop" => {
            // a slab of a ferroelectric taken to five coercive fields, back and forth
            let (a, tt, ps, pr, ec, er, q11) = (10e-6, 1e-6, 0.3f64, 0.2f64, 1e7f64, 500.0, 0.09);
            let em = 5.0 * ec;
            let per = 200usize;
            // up, down, up: the last 4 * per steps are one closed loop
            let scales: Vec<f64> = (1..=per).map(|i| i as f64 / per as f64).chain((1..=2 * per).map(|i| 1.0 - i as f64 / per as f64)).chain((1..=2 * per).map(|i| -1.0 + i as f64 / per as f64)).collect();
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{a},{a},{tt}], "cell": [{h}, {h}, {hz}]}},
                        "materials": {{"pzt0": {{"density": 7500, "permittivity": [[{er},0,0],[0,{er},0],[0,0,{er}]], "ferroelectric": {{"saturation": {ps}, "remanent": {pr}, "coercive": {ec}, "strain": [{q11}, -0.04]}},
                                        "stiffness": [[1.2e11,6e10,6e10,0,0,0],[6e10,1.2e11,6e10,0,0,0],[6e10,6e10,1.2e11,0,0,0],[0,0,0,3e10,0,0],[0,0,0,0,3e10,0],[0,0,0,0,0,3e10]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{a},{a},{tt}], "material": "pzt0"}}]}},
                        "study": {{"type": "ferroelectric", "scales": {scales:?},
                            "terminals": [{{"name": "bottom", "region": {{"min": [-1,-1,0], "max": [1,1,0]}}}}, {{"name": "top", "region": {{"min": [-1,-1,{tt}], "max": [1,1,{tt}]}}, "voltage": {volts}}}],
                            "fixed": [{{"region": {{"min": [-1,-1,0], "max": [1,1,0]}}, "dofs": "z"}}, {{"region": {{"min": [0,-1,-1], "max": [0,1,1]}}, "dofs": "x"}}, {{"region": {{"min": [-1,0,-1], "max": [1,0,1]}}, "dofs": "y"}}],
                            "probes": [{{"name": "top", "region": {{"min": [-1,-1,{tt}], "max": [1,1,{tt}]}}}}]}}}}"#,
                    h = a / 2.0,
                    hz = tt / 2.0,
                    volts = em * tt
                ),
                dev,
                is_gpu,
            )?;
            // (a positive top electrode makes a field down the axis: the polarization is negative on the way up)
            let charge: Vec<f64> = out.arrays["charges"].data.iter().step_by(2).copied().collect();
            let pol = &out.arrays["mean_polarization"].data;
            let area = a * a;
            // the first return to zero volts: the remanent polarization
            let at_zero = 2 * per - 1;
            // further down, where the polarization changes sign
            let cross = (at_zero..3 * per).find(|i| pol[*i] >= 0.0).unwrap();
            let frac = pol[cross - 1] / (pol[cross - 1] - pol[cross]);
            let coercive = -(scales[cross - 1] + frac * (scales[cross] - scales[cross - 1])) * em;
            // energy lost in the closed loop: the area of charge against voltage
            let first = per - 1;
            let mut loss = 0.0;
            for i in first + 1..scales.len() {
                loss += 0.5 * (scales[i] + scales[i - 1]) * em * tt * (charge[i] - charge[i - 1]);
            }
            let width = ec / ((1.0 + pr / ps) / (1.0 - pr / ps)).ln();
            let p_top = ps * ((em - ec) / (2.0 * width)).tanh();
            // the loop between -Em and Em: two branches and two flat ends 2 Ec long
            let branch = |e: f64| 2.0 * width * ps * ((e + ec) / (2.0 * width)).cosh().ln();
            let area_loop = 2.0 * (p_top * 2.0 * ec + branch(em - 2.0 * ec) - branch(-em));
            let lift = out.arrays["probe_top"].data[3 * (scales.len() - 1) + 2];
            vec![
                chk("ferroelectric loop: remanent polarization", pol[at_zero].abs(), pr, 1e-6, "C/m^2"),
                chk("charge left on the electrode at zero volts", charge[at_zero].abs(), pr * area, 1e-6, "C"),
                chk("coercive field", coercive, ec, 2e-3, "V/m"),
                chk("energy lost in one loop", loss.abs(), area_loop * area * tt, 5e-3, "J"),
                chk("strain of the polarization at the top of the loop", lift, q11 * p_top * p_top * tt, 1e-6, "m"),
            ]
        }
        "doped-bridge" => {
            // J. Richter, Piezoresistivity in Microsystems (2008), experimentally
            // measured silicon at 30 C, https://orbit.dtu.dk/en/publications/piezoresistivity-in-microsystems/
            let factor = crate::material::p_silicon_factor(1.5e17,303.15)?;
            vec![chk("doped bridge: silicon shear coefficient at 30 C, 1.5e17 acceptors/cm^3",
                     factor*138.1e-11,118e-11,0.10,"1/Pa")]
        }
        "piezoresistor" => {
            // a p-type silicon resistor along <110>, pulled along its length and pressed from the side with 100 MPa
            let (lb, wb) = (40e-6, 4e-6);
            let run_one = |face: &str, pressure: f64| -> Result<f64> {
                let out = run_json(
                    &format!(
                        r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{lb},{wb},{wb}], "cell": [{h}, {wb}, {wb}]}}, "bodies": [{{"type": "box", "min": [0,0,0], "max": [{lb},{wb},{wb}], "material": "p_si_110"}}]}},
                            "study": {{"type": "piezoresistive", "loads": [{{"type": "pressure", "region": {{}}, "face": "{face}", "pressure": {pressure}}}],
                                "fixed": [{{"region": {{"min": [0,-1,-1], "max": [0,1,1]}}, "dofs": "x"}}, {{"region": {{"min": [-1,0,-1], "max": [1,0,1]}}, "dofs": "y"}}, {{"region": {{"min": [-1,-1,0], "max": [1,1,0]}}, "dofs": "z"}}],
                                "terminals": [{{"name": "a", "region": {{"min": [0,-1,-1], "max": [0,1,1]}}, "voltage": 1}}, {{"name": "b", "region": {{"min": [{lb},-1,-1], "max": [{lb},1,1]}}, "voltage": 0}}]}}}}"#,
                        h = lb / 10.0
                    ),
                    dev,
                    is_gpu,
                )?;
                Ok(f(&out, "resistance_change"))
            };
            // Smith's coefficients turned to <110>
            let (p11, p12, p44) = (6.6e-11, -1.1e-11, 138.1e-11);
            vec![
                chk("piezoresistor along <110> under 100 MPa of tension", run_one("x+", -1e8)?, 0.5 * (p11 + p12 + p44) * 1e8, 1e-6, ""),
                chk("the same pressed from the side", run_one("y+", 1e8)?, -0.5 * (p11 + p12 - p44) * 1e8, 1e-6, ""),
            ]
        }
        "bias-response" | "inclusion-radiates" => {
            if name == "inclusion-radiates" {
                // a ball that swells in an elastic space, one eighth of it between symmetry planes and absorbing layers
                let (h, cells, young, nu, rho, alpha) = (1e-6, 18usize, 160e9f64, 0.22f64, 2320.0f64, 1e-5);
                let (side, radius) = (cells as f64 * h, 5.0 * h);
                let (lame, shear) = (young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), young / (2.0 * (1.0 + nu)));
                let speed = ((lame + 2.0 * shear) / rho).sqrt();
                // the ball as the grid has it: the cells whose centre lies in it
                let inside = (0..cells.pow(3)).filter(|q| {
                    let c = [(q / (cells * cells)) as f64 + 0.5, ((q / cells) % cells) as f64 + 0.5, (q % cells) as f64 + 0.5];
                    c[0] * c[0] + c[1] * c[1] + c[2] * c[2] < 25.0
                });
                let a = (6.0 * inside.count() as f64 * h * h * h / PI).powf(1.0 / 3.0);
                let fr = speed / (2.0 * PI * a);
                let stiff = |extra: &str| {
                    format!(
                        r#"{{"density": {rho}{extra}, "stiffness": [[{c11},{c12},{c12},0,0,0],[{c12},{c11},{c12},0,0,0],[{c12},{c12},{c11},0,0,0],[0,0,0,{shear},0,0],[0,0,0,0,{shear},0],[0,0,0,0,0,{shear}]]}}"#,
                        c11 = lame + 2.0 * shear,
                        c12 = lame
                    )
                };
                let r = 8.0 * h;
                let out = run_json(
                    &format!(
                        r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{side},{side},{side}], "cell": {h}, "snap": false}}, "materials": {{"medium": {m}, "core": {c}}},
                            "bodies": [{{"type": "box", "min": [0,0,0], "max": [{side},{side},{side}], "material": "medium"}}, {{"type": "sphere", "center": [0,0,0], "radius": {radius}, "material": "core"}}]}},
                            "study": {{"type": "harmonic", "freqs": [{fr}], "loads": [{{"type": "thermal", "delta_t": 1}}], "pml": {{"thickness": [[0,{t}],[0,{t}],[0,{t}]], "strength": 6}},
                                "fixed": [{{"region": {{"min": [0,-1,-1], "max": [0,1,1]}}, "dofs": "x"}}, {{"region": {{"min": [-1,0,-1], "max": [1,0,1]}}, "dofs": "y"}}, {{"region": {{"min": [-1,-1,0], "max": [1,1,0]}}, "dofs": "z"}}],
                                "probes": [{{"name": "out", "region": {{"min": [{r},0,0], "max": [{r},0,0]}}}}]}}}}"#,
                        m = stiff(""),
                        c = stiff(&format!(r#", "expansion": [{alpha},{alpha},{alpha}]"#)),
                        t = 8.0 * h
                    ),
                    dev,
                    is_gpu,
                )?;
                let d = &out.arrays["probe_out"].data;
                let (w, i) = (2.0 * PI * fr, num_complex::Complex64::new(0.0, 1.0));
                let k = w / speed;
                let s = (3.0 * lame + 2.0 * shear) * alpha * a / (rho * w * w);
                let b = s * ((i * k * a).exp() - (1.0 + i * k * a) * (k * a).sin() / (k * a));
                let exact = -b * (1.0 + i * k * r) * (-i * k * r).exp() / (r * r);
                return Ok(vec![chk("wave of a swelling inclusion into absorbing layers, three-dimensional: in phase", d[0], exact.re, 0.05, "m"), chk("and a quarter period behind", d[1], exact.im, 0.05, "m")]);
            }
            // the plate on a spring of the pull-in case, at 60 % of its pull-in voltage, with a small voltage on top
            let (a, tp, gap, ls, es): (f64, f64, f64, f64, f64) = (10e-6, 1e-6, 2e-6, 2e-6, 1e6);
            let k = es * a * a / ls;
            let v = 0.6 * (8.0 * k * gap.powi(3) / (27.0 * EPS0 * a * a)).sqrt();
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{a},{a},{top}], "cell": [5e-6, 5e-6, 0.25e-6]}},
                        "materials": {{"metal0": {{"density": 2700, "conductor": true, "stiffness": [[1e12,0,0,0,0,0],[0,1e12,0,0,0,0],[0,0,1e12,0,0,0],[0,0,0,5e11,0,0],[0,0,0,0,5e11,0],[0,0,0,0,0,5e11]]}},
                                       "soft0": {{"density": 1000, "stiffness": [[{es},0,0,0,0,0],[0,{es},0,0,0,0],[0,0,{es},0,0,0],[0,0,0,{gs},0,0],[0,0,0,0,{gs},0],[0,0,0,0,0,{gs}]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{a},{a},{tp}], "material": "metal0"}},
                                   {{"type": "box", "min": [0,0,{z1}], "max": [{a},{a},{z2}], "material": "metal0"}},
                                   {{"type": "box", "min": [0,0,{z2}], "max": [{a},{a},{top}], "material": "soft0"}}]}},
                        "study": {{"type": "bias_response", "scale": {v}, "terminal": 1, "freqs": [10], "n_modes": 6,
                                   "fixed": [{{"region": {{"min": [-1,-1,0], "max": [1,1,{tp}]}}}}, {{"region": {{"min": [-1,-1,{top}], "max": [1,1,1]}}}}],
                                   "terminals": [{{"name": "bottom", "region": {{"min": [-1,-1,0], "max": [1,1,{tp}]}}, "voltage": 0}},
                                                 {{"name": "top", "region": {{"min": [-1,-1,{z1}], "max": [1,1,{z2}]}}, "voltage": 1}}],
                                   "domain": {{"min": [-1,-1,{tp}], "max": [1,1,{z1}]}}}}}}"#,
                    top = 2.0 * tp + gap + ls,
                    z1 = tp + gap,
                    z2 = 2.0 * tp + gap,
                    gs = es / 2.0
                ),
                dev,
                is_gpu,
            )?;
            // the gap at the bias: k (g0 - g) = eps A V^2 / (2 g^2)
            let ea = EPS0 * a * a;
            let mut g = gap;
            for _ in 0..60 {
                g -= (k * (gap - g) - ea * v * v / (2.0 * g * g)) / (-k + ea * v * v / g.powi(3));
            }
            // far below the resonance the device is the capacitance dQ/dV of the charge-voltage curve
            let slow = ea / g + (ea * v / (g * g)).powi(2) / (k - ea * v * v / g.powi(3));
            vec![chk("small-signal capacitance of a biased plate on a spring", out.arrays["admittance"].data[1] / (2.0 * PI * 10.0), slow, 3e-3, "F"), chk("its capacitance with the plate held", f(&out, "capacitance"), ea / g, 1e-3, "F")]
        }
        "large-deflection" | "yield-and-unload" | "rubber-stretch" | "contact-stop" | "relaxation" | "creep-relaxation" => {
            // a bar along x; supports that leave it free to strain (x held at x = 0, y at y = 0, z at z = 0)
            let bar = |size: [f64; 3], cell: [f64; 3], material: &str| format!(r#"{{"grid": {{"min": [0,0,0], "max": {size:?}, "cell": {cell:?}}}, "materials": {{"m0": {material}}}, "bodies": [{{"type": "box", "min": [0,0,0], "max": {size:?}, "material": "m0"}}]}}"#);
            let iso = |young: f64, nu: f64, more: &str| {
                let (lame, shear) = (young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), young / (2.0 * (1.0 + nu)));
                format!(
                    r#"{{"density": 2000{more}, "stiffness": [[{c11},{lame},{lame},0,0,0],[{lame},{c11},{lame},0,0,0],[{lame},{lame},{c11},0,0,0],[0,0,0,{shear},0,0],[0,0,0,0,{shear},0],[0,0,0,0,0,{shear}]]}}"#,
                    c11 = lame + 2.0 * shear
                )
            };
            let sliding = r#"{"region": {"min": [0,-1,-1], "max": [0,1,1]}, "dofs": "x"}, {"region": {"min": [-1,0,-1], "max": [1,0,1]}, "dofs": "y"}, {"region": {"min": [-1,-1,0], "max": [1,1,0]}, "dofs": "z"}"#;
            let at = |x: f64| format!(r#"{{"min": [{x},-1,-1], "max": [{x},1,1]}}"#);
            match name {
                "large-deflection" => {
                    // the elastica: a cantilever under the end load 2 E I / L^2 (Mattiasson 1981: 0.49346 L up, 0.16064 L back)
                    let (l, t, young) = (100e-6f64, 2e-6f64, 160e9f64);
                    let force = 2.0 * young * t.powi(4) / 12.0 / (l * l);
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "nonlinear", "large": true, "steps": 4, "fixed": [{{"region": {root}}}],
                                "loads": [{{"type": "force", "region": {tip}, "force": [0, 0, {force}]}}], "probes": [{{"name": "tip", "region": {tip}}}]}}}}"#,
                            m = bar([l, t, t], [l / 40.0, t, t / 2.0], &iso(young, 0.0, "")),
                            root = at(0.0),
                            tip = at(l)
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let p = &out.arrays["probe_tip"].data;
                    vec![chk("large deflection: tip of a cantilever, up", p[11] / l, 0.49346, 5e-3, ""), chk("and back towards its root", -p[9] / l, 0.16064, 1e-2, "")]
                }
                "yield-and-unload" => {
                    // pulled to 300 MPa past a yield stress of 200 MPa, hardening with 7 GPa, then let go
                    let (l, a, young, sy, hard) = (10e-6, 2e-6, 70e9, 200e6, 7e9);
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "nonlinear", "factors": [0.5, 1, 0], "fixed": [{sliding}],
                                "loads": [{{"type": "pressure", "region": {{}}, "face": "x+", "pressure": -3e8}}], "probes": [{{"name": "end", "region": {end}}}]}}}}"#,
                            m = bar([l, a, a], [l / 4.0, a, a], &iso(young, 0.3, &format!(r#", "plasticity": {{"yield_stress": {sy}, "hardening": {hard}}}"#))),
                            end = at(l)
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let p = &out.arrays["probe_end"].data;
                    vec![chk("plasticity: strain of a bar at 300 MPa, past its yield", p[3] / l, 3e8 / young + 1e8 / hard, 1e-8, ""), chk("the strain it keeps when let go", p[6] / l, 1e8 / hard, 1e-8, "")]
                }
                "rubber-stretch" => {
                    // Mooney-Rivlin, almost incompressible, stretched to twice its length
                    let (l, a, c10, c01) = (4e-6, 2e-6, 3e5, 1e5);
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "nonlinear", "large": true, "steps": 10, "fixed": [{sliding}, {{"region": {end}, "dofs": "x", "value": [{l}, 0, 0]}}]}}}}"#,
                            m = bar([l, a, a], [l / 2.0, a, a], &iso(2.4e6, 0.499, &format!(r#", "hyperelastic": {{"c10": {c10}, "c01": {c01}, "bulk": 4e9}}"#))),
                            end = at(l)
                        ),
                        dev,
                        is_gpu,
                    )?;
                    // the force of the fourth support (the end that is pulled), at the last step
                    let r = &out.arrays["reactions"].data;
                    vec![chk("rubber (Mooney-Rivlin) stretched to twice its length: force", r[r.len() - 3], 2.0 * (2.0 - 0.25) * (c10 + c01 / 2.0) * a * a, 2e-3, "N")]
                }
                "contact-stop" => {
                    // pulled with three times the force that takes it to a wall 2 nm away
                    let (l, a, young, gap) = (10e-6, 2e-6, 100e9, 2e-9);
                    let force = 3.0 * young * a * a / l * gap;
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "nonlinear", "fixed": [{{"region": {root}}}], "stops": [{{"region": {end}, "face": "x+", "gap": {gap}}}],
                                "loads": [{{"type": "pressure", "region": {{}}, "face": "x+", "pressure": {p}}}], "probes": [{{"name": "end", "region": {end}}}]}}}}"#,
                            m = bar([l, a, a], [l / 5.0, a, a], &iso(young, 0.0, "")),
                            root = at(0.0),
                            end = at(l),
                            p = -force / (a * a)
                        ),
                        dev,
                        is_gpu,
                    )?;
                    vec![chk("contact: a bar held by a wall, the force on the wall", out.arrays["contact_force"].data[0], 2.0 / 3.0 * force, 1e-6, "N"), chk("where it stops", out.arrays["probe_end"].data[0], gap, 1e-7, "m")]
                }
                "relaxation" => {
                    // 60 % of the stiffness relaxes with 2 ms: a held stretch in time, and a slow tone at w tau = 1
                    let (l, a, young, share, tau) = (10e-6f64, 2e-6f64, 3e9f64, 0.6f64, 2e-3f64);
                    let m = bar([l, a, a], [l / 2.0, a, a], &iso(young, 0.0, &format!(r#", "viscoelastic": [[{share}, {tau}]]"#)));
                    let steps = 60usize;
                    let dt = tau / 20.0;
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "nonlinear", "factors": {f:?}, "dt": {dt}, "fixed": [{sliding}, {{"region": {end}, "dofs": "x", "value": [{d}, 0, 0]}}]}}}}"#,
                            f = vec![1.0; steps],
                            end = at(l),
                            d = 1e-3 * l
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let r = &out.arrays["reactions"].data;
                    // (the stretch arrives as a ramp over the first step)
                    let ramp = share * (1.0 - (-dt / tau).exp()) / (dt / tau);
                    let held = young * 1e-3 * a * a * (1.0 - share + ramp * (-(steps as f64 - 1.0) * dt / tau).exp());
                    let tone = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "harmonic", "freqs": [{fr}], "fixed": [{sliding}],
                                "loads": [{{"type": "pressure", "region": {{}}, "face": "x+", "pressure": -1e6}}], "probes": [{{"name": "end", "region": {end}}}]}}}}"#,
                            fr = 1.0 / (2.0 * PI * tau),
                            end = at(l)
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let d = &tone.arrays["probe_end"].data;
                    // E (1 - share / (1 + i)) = E (0.7 + 0.3 i): the bar lags by atan(3/7)
                    vec![chk("viscoelastic relaxation of a held stretch after 3 time constants", r[r.len() - 3], held, 1e-8, "N"), chk("loss tangent of the same material at w tau = 1", -d[1] / d[0], 0.3 / 0.7, 1e-6, "")]
                }
                _ => {
                    // Norton creep with exponent 4 relaxes a held stretch: (s0^-3 + 3 E A t)^(-1/3)
                    let (l, a, young, coefficient, s0) = (10e-6, 2e-6, 70e9, 1e-40, 100e6f64);
                    let time = 3.0 / (young * coefficient * s0.powi(3));
                    let steps = 30usize;
                    let out = run_json(
                        &format!(
                            r#"{{"model": {m}, "study": {{"type": "nonlinear", "factors": {f:?}, "dt": {dt}, "fixed": [{sliding}, {{"region": {end}, "dofs": "x", "value": [{d}, 0, 0]}}]}}}}"#,
                            m = bar([l, a, a], [l / 2.0, a, a], &iso(young, 0.0, &format!(r#", "creep": {{"coefficient": {coefficient}, "exponent": 4}}"#))),
                            f = vec![1.0; steps + 1],
                            dt = time / steps as f64,
                            end = at(l),
                            d = s0 / young * l
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let r = &out.arrays["reactions"].data;
                    vec![chk("creep (Norton, exponent 4): stress of a held stretch", r[r.len() - 3] / (a * a), (s0.powi(-3) + 3.0 * young * coefficient * time).powf(-1.0 / 3.0), 1e-2, "Pa")]
                }
            }
        }
        "switch-hysteresis" => {
            // the plate of the pull-in case with a stop at 80 % of the gap: up past pull-in and down past release
            let (a, tp, gap, ls, es): (f64, f64, f64, f64, f64) = (10e-6, 1e-6, 2e-6, 2e-6, 1e6);
            let k = es * a * a / ls;
            let ea = EPS0 * a * a;
            let v_pi = (8.0 * k * gap.powi(3) / (27.0 * ea)).sqrt();
            let (travel, left) = (0.8 * gap, 0.2 * gap);
            let release = (2.0 * k * travel * left * left / ea).sqrt();
            let factors = [0.9, 1.1, 0.9, 1.05 * release / v_pi, 0.95 * release / v_pi];
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{a},{a},{top}], "cell": [5e-6, 5e-6, 0.25e-6]}},
                        "materials": {{"metal0": {{"density": 2700, "conductor": true, "stiffness": [[1e12,0,0,0,0,0],[0,1e12,0,0,0,0],[0,0,1e12,0,0,0],[0,0,0,5e11,0,0],[0,0,0,0,5e11,0],[0,0,0,0,0,5e11]]}},
                                       "soft0": {{"density": 1000, "stiffness": [[{es},0,0,0,0,0],[0,{es},0,0,0,0],[0,0,{es},0,0,0],[0,0,0,{gs},0,0],[0,0,0,0,{gs},0],[0,0,0,0,0,{gs}]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{a},{a},{tp}], "material": "metal0"}},
                                   {{"type": "box", "min": [0,0,{z1}], "max": [{a},{a},{z2}], "material": "metal0"}},
                                   {{"type": "box", "min": [0,0,{z2}], "max": [{a},{a},{top}], "material": "soft0"}}]}},
                        "study": {{"type": "bias", "scales": {scales:?},
                                   "stops": [{{"region": {{"min": [-1,-1,{z1}], "max": [1,1,{z1}]}}, "face": "z-", "gap": {travel}}}],
                                   "fixed": [{{"region": {{"min": [-1,-1,0], "max": [1,1,{tp}]}}}}, {{"region": {{"min": [-1,-1,{top}], "max": [1,1,1]}}}}],
                                   "terminals": [{{"name": "bottom", "region": {{"min": [-1,-1,0], "max": [1,1,{tp}]}}, "voltage": 0}},
                                                 {{"name": "top", "region": {{"min": [-1,-1,{z1}], "max": [1,1,{z2}]}}, "voltage": 1}}],
                                   "domain": {{"min": [-1,-1,{tp}], "max": [1,1,{z1}]}}}}}}"#,
                    top = 2.0 * tp + gap + ls,
                    z1 = tp + gap,
                    z2 = 2.0 * tp + gap,
                    gs = es / 2.0,
                    scales = factors.iter().map(|f| f * v_pi).collect::<Vec<_>>()
                ),
                dev,
                is_gpu,
            )?;
            let rows = out.meta["bias"].as_array().unwrap();
            let down: Vec<bool> = rows.iter().map(|r| r["touching"].as_u64().unwrap_or(0) > 0).collect();
            // open at 90 % on the way up; down beyond pull-in and still down at 90 %; down just above release, open just below
            let as_expected = down == [false, true, true, true, false];
            let v = 0.9 * v_pi;
            vec![
                chk("a switch through pull-in and release: the plate is down where it should be", if as_expected { 1.0 } else { 0.0 }, 1.0, 1e-12, ""),
                chk("force on the stop at 90 % of the pull-in voltage, coming down", rows[2]["contact_force"].as_f64().unwrap(), ea * v * v / (2.0 * left * left) - k * travel, 2e-3, "N"),
                chk("capacitance of the closed switch", rows[2]["capacitance"][1][1].as_f64().unwrap(), ea / left, 1e-5, "F"),
            ]
        }
        "fatigue-life" | "weakest-link" => {
            let (l, a) = (10e-6, 2e-6);
            let sliding = r#"{"region": {"min": [0,-1,-1], "max": [0,1,1]}, "dofs": "x"}, {"region": {"min": [-1,0,-1], "max": [1,0,1]}, "dofs": "y"}, {"region": {"min": [-1,-1,0], "max": [1,1,0]}, "dofs": "z"}"#;
            let model = |more: &str| {
                format!(
                    r#"{{"grid": {{"min": [0,0,0], "max": [{l},{a},{a}], "cell": [{h},{a},{a}]}},
                        "materials": {{"m0": {{"density": 2700{more}, "stiffness": [[7e10,0,0,0,0,0],[0,7e10,0,0,0,0],[0,0,7e10,0,0,0],[0,0,0,3.5e10,0,0],[0,0,0,0,3.5e10,0],[0,0,0,0,0,3.5e10]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{l},{a},{a}], "material": "m0"}}]}}"#,
                    h = l / 4.0
                )
            };
            if name == "fatigue-life" {
                // a bar whose stress cycles between 0 and 200 MPa: Basquin's curve with Goodman's mean stress
                let (coefficient, exponent, ultimate, peak) = (900e6f64, -0.1f64, 600e6f64, 200e6f64);
                let out = run_json(
                    &format!(
                        r#"{{"model": {m}, "study": {{"type": "fatigue", "ratio": 0, "fixed": [{sliding}], "loads": [{{"type": "pressure", "region": {{}}, "face": "x+", "pressure": {p}}}],
                            "blocks": [{{"factor": 1, "cycles": 1000}}, {{"factor": 1.5, "cycles": 100}}]}}}}"#,
                        m = model(&format!(r#", "fatigue": {{"coefficient": {coefficient}, "exponent": {exponent}, "ultimate": {ultimate}}}"#)),
                        p = -peak
                    ),
                    dev,
                    is_gpu,
                )?;
                // damage of one pass through the blocks (Miner): each block at half its peak on a mean of half its peak
                let life = |top: f64| 0.5 * (0.5 * top / (1.0 - 0.5 * top / ultimate) / coefficient).powf(1.0 / exponent);
                vec![chk("fatigue: passes through a history of two blocks until a bar fails", f(&out, "min_life"), 1.0 / (1000.0 / life(peak) + 100.0 / life(1.5 * peak)), 1e-6, "")]
            } else {
                // a brittle bar in tension: the weakest link of its volume
                let (modulus, scale, reference, stress) = (10.0f64, 3e9f64, 1e-15f64, 2.5e9f64);
                let out = run_json(
                    &format!(
                        r#"{{"model": {m}, "study": {{"type": "fatigue", "fixed": [{sliding}], "loads": [{{"type": "pressure", "region": {{}}, "face": "x+", "pressure": {p}}}]}}}}"#,
                        m = model(&format!(r#", "weibull": {{"modulus": {modulus}, "scale": {scale}, "reference": {reference}}}"#)),
                        p = -stress
                    ),
                    dev,
                    is_gpu,
                )?;
                vec![chk("probability that a brittle bar breaks (Weibull)", f(&out, "failure_probability"), 1.0 - (-(l * a * a / reference) * (stress / scale).powf(modulus)).exp(), 1e-8, "")]
            }
        }
        "frame-suspension" | "column-buckling" => {
            let (young, rho, length) = (160e9f64, 2320.0f64, 200e-6f64);
            let material = format!(
                r#""materials": {{"p": {{"density": {rho}, "expansion": [2.6e-6, 2.6e-6, 2.6e-6], "stiffness": [[{e},0,0,0,0,0],[0,{e},0,0,0,0],[0,0,{e},0,0,0],[0,0,0,{g},0,0],[0,0,0,0,{g},0],[0,0,0,0,0,{g}]]}}}}"#,
                e = young,
                g = young / 2.0
            );
            if name == "frame-suspension" {
                // a shuttle of 1 ug between two beams built in at their far ends: two guided beams, 24 E I / L^3
                let (w, t, mass) = (2e-6f64, 4e-6f64, 1e-9f64);
                let frame = format!(
                    r#""nodes": [[{a},0,0], [0,0,0], [0,1e-5,0], [0,0,0], [{length},0,0]], {material}, "shear": false,
                        "beams": [{{"nodes": [0,1], "material": "p", "section": {{"shape": "rectangle", "width": {w}, "thickness": {t}}}}},
                                  {{"nodes": [3,4], "material": "p", "section": {{"shape": "rectangle", "width": {w}, "thickness": {t}}}}}],
                        "links": [{{"master": 2, "slave": 1}}, {{"master": 2, "slave": 3}}], "masses": [{{"node": 2, "mass": {mass}}}],
                        "supports": [{{"node": 0, "dofs": "xyzabc"}}, {{"node": 4, "dofs": "xyzabc"}}]"#,
                    a = -length
                );
                let s = run_json(&format!(r#"{{"study": {{"type": "frame", "analysis": "static", {frame}, "loads": [{{"type": "force", "node": 2, "force": [0, 1e-6, 0]}}]}}}}"#), dev, is_gpu)?;
                let m = run_json(&format!(r#"{{"study": {{"type": "frame", "analysis": "modal", "n_modes": 1, {frame}}}}}"#), dev, is_gpu)?;
                let stiffness = 24.0 * young * (t * w.powi(3) / 12.0) / length.powi(3);
                // the shuttle with 13/35 of each beam (the consistent mass of one element per beam gives this exactly)
                let moving = mass + 2.0 * 13.0 / 35.0 * rho * w * t * length;
                vec![
                    chk("frame: stiffness of a shuttle on two guided beams", 1e-6 / s.arrays["displacement"].data[6 * 2 + 1], stiffness, 1e-9, "N/m"),
                    chk("its frequency", fi(&m, "frequencies", 0), (stiffness / moving).sqrt() / (2.0 * PI), 2e-3, "Hz"),
                ]
            } else {
                // a column of 16 beams on two pins, pushed; and built in at both ends, warmed
                let (w, t) = (4e-6f64, 2e-6f64);
                let nodes: Vec<String> = (0..=16).map(|i| format!("[{},0,0]", length * i as f64 / 16.0)).collect();
                let beams: Vec<String> = (0..16).map(|i| format!(r#"{{"nodes": [{i},{}], "material": "p", "section": {{"shape": "rectangle", "width": {w}, "thickness": {t}}}}}"#, i + 1)).collect();
                let column = format!(r#""nodes": [{}], "beams": [{}], {material}, "shear": false"#, nodes.join(","), beams.join(","));
                let pinned = run_json(
                    &format!(r#"{{"study": {{"type": "frame", "analysis": "buckling", "n_modes": 1, {column}, "supports": [{{"node": 0, "dofs": "xyza"}}, {{"node": 16, "dofs": "yz"}}],
                        "loads": [{{"type": "force", "node": 16, "force": [-1, 0, 0]}}]}}}}"#),
                    dev,
                    is_gpu,
                )?;
                let warmed = run_json(
                    &format!(r#"{{"study": {{"type": "frame", "analysis": "buckling", "n_modes": 1, {column}, "supports": [{{"node": 0, "dofs": "xyzabc"}}, {{"node": 16, "dofs": "xyzabc"}}],
                        "loads": [{{"type": "thermal", "delta_t": 1}}]}}}}"#),
                    dev,
                    is_gpu,
                )?;
                let inertia = w * t.powi(3) / 12.0;
                vec![
                    chk("frame: buckling load of a column on two pins (Euler)", fi(&pinned, "factors", 0), PI * PI * young * inertia / (length * length), 1e-4, "N"),
                    chk("temperature rise that buckles a beam built in at both ends", fi(&warmed, "factors", 0), 4.0 * PI * PI * inertia / (2.6e-6 * w * t * length * length), 1e-3, "K"),
                ]
            }
        }
        "plate-pressure" | "tensioned-diaphragm" | "membrane-modes" | "bimorph" => {
            let a = 200e-6f64;
            let lines = |n: usize, l: f64| (0..=n).map(|i| format!("{}", l * i as f64 / n as f64)).collect::<Vec<_>>().join(",");
            let iso = |name: &str, young: f64, nu: f64, rho: f64, more: &str| {
                let (lame, shear) = (young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), young / (2.0 * (1.0 + nu)));
                format!(
                    r#""{name}": {{"density": {rho}{more}, "stiffness": [[{c11},{lame},{lame},0,0,0],[{lame},{c11},{lame},0,0,0],[{lame},{lame},{c11},0,0,0],[0,0,0,{shear},0,0],[0,0,0,0,{shear},0],[0,0,0,0,0,{shear}]]}}"#,
                    c11 = lame + 2.0 * shear
                )
            };
            let edges = |x: &str, y: &str| {
                format!(
                    r#"[{{"region": [[0,0],[0,{a}]], "dofs": "{x}"}}, {{"region": [[{a},0],[{a},{a}]], "dofs": "{x}"}}, {{"region": [[0,0],[{a},0]], "dofs": "{y}"}}, {{"region": [[0,{a}],[{a},{a}]], "dofs": "{y}"}}]"#
                )
            };
            match name {
                "plate-pressure" => {
                    // a square plate under pressure, its edges built in or simply supported (Timoshenko and Woinowsky-Krieger)
                    let (t, nu, young, q) = (2e-6f64, 0.3f64, 160e9f64, 1e3f64);
                    let d = young * t.powi(3) / (12.0 * (1.0 - nu * nu));
                    let solve = |supports: &str| -> Result<f64> {
                        let out = run_json(
                            &format!(
                                r#"{{"study": {{"type": "plate", "analysis": "static", "x": [{g}], "y": [{g}], "layers": [{{"material": "m", "thickness": {t}}}], "materials": {{{m}}},
                                    "supports": {supports}, "loads": [{{"type": "pressure", "pressure": {q}}}]}}}}"#,
                                g = lines(8, a),
                                m = iso("m", young, nu, 2320.0, "")
                            ),
                            dev,
                            is_gpu,
                        )?;
                        Ok(f(&out, "max_deflection"))
                    };
                    vec![
                        chk("plate: deflection of a clamped square under pressure", solve(&edges("uvwabc", "uvwabc"))?, 0.001_265_3 * q * a.powi(4) / d, 1e-3, "m"),
                        chk("the same simply supported", solve(&edges("uvwb", "uvwa"))?, 0.004_062_35 * q * a.powi(4) / d, 1e-3, "m"),
                    ]
                }
                "tensioned-diaphragm" => {
                    // Navier sine series for D laplacian^2(w) - N laplacian(w) = p on a supported square.
                    let (t, nu, young, stress, p) = (2e-6_f64, 0.23, 160e9, 75e6, 100.0);
                    let d = young * t.powi(3) / (12.0 * (1.0 - nu * nu));
                    let mut centre = 0.0;
                    for m in (1..100).step_by(2) {
                        for n in (1..100).step_by(2) {
                            let wave2 = (PI / a).powi(2) * (m*m + n*n) as f64;
                            let sign = if (m+n) % 4 == 2 { 1.0 } else { -1.0 };
                            centre += sign * 16.0 * p / (PI.powi(2) * (m*n) as f64 * wave2 * (d*wave2 + stress*t));
                        }
                    }
                    let out = run_json(&format!(
                        r#"{{"study":{{"type":"plate","analysis":"static","x":[{g}],"y":[{g}],"layers":[{{"material":"film","thickness":{t}}}],
                        "materials":{{{mat}}},"supports":{supports},"prestress":[{{"type":"residual_stress"}}],"loads":[{{"type":"pressure","pressure":{p}}}]}}}}"#,
                        g = lines(12, a), mat = iso("film", young, nu, 2320.0, &format!(r#", "residual_stress":[{stress},{stress},0,0,0,0]"#)),
                        supports = edges("uvwb", "uvwa")), dev, is_gpu)?;
                    vec![chk("tensioned diaphragm: pressure deflection at centre", f(&out, "max_deflection"), centre, 0.002, "m")]
                }
                "membrane-modes" => {
                    // a film of 0.2 um under 100 MPa of tension, simply supported: plate and membrane in one formula
                    let (t, nu, young, rho, stress) = (0.2e-6f64, 0.23f64, 250e9f64, 3100.0f64, 100e6f64);
                    let out = run_json(
                        &format!(
                            r#"{{"study": {{"type": "plate", "analysis": "modal", "n_modes": 1, "x": [{g}], "y": [{g}], "layers": [{{"material": "film", "thickness": {t}}}], "materials": {{{m}}},
                                "supports": {s}, "prestress": [{{"type": "residual_stress"}}]}}}}"#,
                            g = lines(8, a),
                            m = iso("film", young, nu, rho, &format!(r#", "residual_stress": [{stress},{stress},0,0,0,0]"#)),
                            s = edges("uvwb", "uvwa")
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let d = young * t.powi(3) / (12.0 * (1.0 - nu * nu));
                    let bending = PI * (d / (rho * t)).sqrt() / (a * a);
                    let membrane = (2.0 * stress / (4.0 * a * a * rho)).sqrt();
                    vec![chk("plate: first mode of a stretched film (plate and membrane)", fi(&out, "frequencies", 0), (bending * bending + membrane * membrane).sqrt(), 3e-4, "Hz"), chk("how much of it is the membrane", membrane / fi(&out, "frequencies", 0), membrane / (bending * bending + membrane * membrane).sqrt(), 3e-4, "")]
                }
                _ => {
                    // aluminium on silicon, warmed by 50 K, free: Timoshenko's bimetal
                    let (side, t1, t2, e1, e2, a1, a2, rise) = (100e-6f64, 1e-6f64, 0.5e-6f64, 160e9f64, 70e9f64, 2.6e-6f64, 23e-6f64, 50.0f64);
                    let c = side / 2.0;
                    let out = run_json(
                        &format!(
                            r#"{{"study": {{"type": "plate", "analysis": "static", "x": [{g}], "y": [{g}], "layers": [{{"material": "lower", "thickness": {t1}}}, {{"material": "upper", "thickness": {t2}}}],
                                "materials": {{{m1}, {m2}}}, "supports": [{{"region": [[{c},{c}],[{c},{c}]], "dofs": "uvwabc"}}], "loads": [{{"type": "thermal", "delta_t": {rise}}}]}}}}"#,
                            g = lines(6, side),
                            m1 = iso("lower", e1, 0.0, 2320.0, &format!(r#", "expansion": [{a1},{a1},{a1}]"#)),
                            m2 = iso("upper", e2, 0.0, 2700.0, &format!(r#", "expansion": [{a2},{a2},{a2}]"#))
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let (m, n, h) = (t1 / t2, e1 / e2, t1 + t2);
                    let curvature = 6.0 * (a2 - a1) * rise * (1.0 + m).powi(2) / (h * (3.0 * (1.0 + m).powi(2) + (1.0 + m * n) * (m * m + 1.0 / (m * n))));
                    vec![chk("plate: curl of a bimorph (Timoshenko), corner against centre", -out.arrays["deflection"].data[0], curvature * side * side / 4.0, 1e-6, "m")]
                }
            }
        }
        "rigid-end" | "pendulum" => {
            if name == "pendulum" {
                // a rod hinged at one end, let go from the horizontal: after 4 sqrt(I / m g d) K(sin 45 degrees) it is back
                let (m, l, g) = (2e-9f64, 100e-6f64, 9.81f64);
                let (mut a, mut b) = (1.0f64, 0.5f64.sqrt());
                for _ in 0..40 {
                    (a, b) = (0.5 * (a + b), (a * b).sqrt());
                }
                let period = 4.0 * (m * l * l / 3.0 / (m * g * 0.5 * l)).sqrt() * PI / (2.0 * a);
                let inertia = m * l * l / 12.0;
                let out = run_json(
                    &format!(
                        r#"{{"study": {{"type": "multibody", "dt": {dt}, "steps": 2000, "every": 500, "gravity": [0, 0, {gz}],
                            "bodies": [{{"name": "rod", "mass": {m}, "inertia": [{ix}, {inertia}, {inertia}], "position": [{c}, 0, 0]}}],
                            "joints": [{{"type": "hinge", "b": 0, "at": [0, 0, 0], "axis": [0, 1, 0]}}]}}}}"#,
                        dt = period / 2000.0,
                        gz = -g,
                        ix = 1e-6 * inertia,
                        c = 0.5 * l
                    ),
                    dev,
                    is_gpu,
                )?;
                let x = &out.arrays["position"].data;
                // five records: the start, the bottom, the far side, the bottom, the start again
                return Ok(vec![
                    chk("rigid bodies: a pendulum swung from the horizontal, at the far side after half its period", -x[3 * 2] / (0.5 * l), 1.0, 1e-6, ""),
                    chk("and at the bottom after a quarter", -x[3 + 2] / (0.5 * l), 1.0, 1e-6, ""),
                    chk("its energy at the end against the start", 1.0 + (out.arrays["energy"].data[8] + out.arrays["energy"].data[9]) / (m * g * 0.5 * l), 1.0, 1e-7, ""),
                ]);
            }
            // a beam built in at one end, its other end a rigid body with a moment on it: an arc
            let (lb, wb, tb, young, moment) = (40e-6f64, 4e-6f64, 2e-6f64, 160e9f64, 1e-12f64);
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{lb},{wb},{tb}], "cell": [2e-6, 1e-6, 1e-6]}},
                        "materials": {{"m0": {{"density": 2320, "stiffness": [[{young},0,0,0,0,0],[0,{young},0,0,0,0],[0,0,{young},0,0,0],[0,0,0,{g},0,0],[0,0,0,0,{g},0],[0,0,0,0,0,{g}]]}}}},
                        "bodies": [{{"type": "box", "min": [0,0,0], "max": [{lb},{wb},{tb}], "material": "m0"}}]}},
                        "study": {{"type": "static", "fixed": [{{"region": {{"min": [0,-1,-1], "max": [0,1,1]}}}}],
                            "connectors": [{{"name": "end", "region": {{"min": [{lb},-1,-1], "max": [{lb},1,1]}}, "moment": [0, {moment}, 0]}}]}}}}"#,
                    g = young / 2.0
                ),
                dev,
                is_gpu,
            )?;
            let inertia = wb * tb.powi(3) / 12.0;
            let motion = &out.arrays["connector_motion"].data;
            vec![chk("rigid connector: turn of a beam's end under a moment", motion[4], moment * lb / (young * inertia), 1e-6, "rad"), chk("its drop", -motion[2], moment * lb * lb / (2.0 * young * inertia), 1e-6, "m")]
        }
        "channel-flow" | "compliant-channel" | "heat-in-a-stream" | "thermoviscous-slit" => {
            let sides = r#"{"type": "slip", "region": {}, "face": "y-"}, {"type": "slip", "region": {}, "face": "y+"}"#;
            match name {
                "channel-flow" => {
                    // water between two plates 10 um apart, driven by 1 kPa over 100 um (Poiseuille)
                    let (length, gap, dp, mu) = (100e-6f64, 10e-6f64, 1000.0f64, 1.0e-3f64);
                    let out = run_json(
                        &format!(
                            r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{length},{gap},{gap}], "cell": [{hx}, {gap}, {hz}]}}, "bodies": [{{"type": "box", "min": [0,0,0], "max": [{length},{gap},{gap}], "material": "water"}}]}},
                                "study": {{"type": "flow", "bcs": [{sides}, {{"type": "pressure", "region": {{}}, "face": "x-", "value": {dp}}}, {{"type": "pressure", "region": {{}}, "face": "x+", "value": 0}}]}}}}"#,
                            hx = length / 10.0,
                            hz = gap / 16.0
                        ),
                        dev,
                        is_gpu,
                    )?;
                    vec![chk("flow between two plates (Poiseuille)", fi(&out, "flow_rates", 1), gap.powi(4) * dp / (12.0 * mu * length), 5e-3, "m^3/s"), chk("its largest velocity", f(&out, "max_velocity"), gap * gap * dp / (8.0 * mu * length), 5e-3, "m/s")]
                }
                "compliant-channel" => {
                    // the upper wall is a stiff plate on a soft layer, guided: the flow lifts it and the wider slit carries (h / h0)^3 as much
                    let (length, gap, dp, soft, tp, ts) = (100e-6f64, 10e-6f64, 4000.0f64, 3e3f64, 5e-6f64, 5e-6f64);
                    let run_one = |two_way: bool| -> Result<(f64, f64)> {
                        let out = run_json(
                            &format!(
                                r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{length},{gap},{top}], "cell": [{hx}, {gap}, {hz}]}},
                                    "materials": {{"plate0": {{"density": 2320, "stiffness": [[1e12,0,0,0,0,0],[0,1e12,0,0,0,0],[0,0,1e12,0,0,0],[0,0,0,5e11,0,0],[0,0,0,0,5e11,0],[0,0,0,0,0,5e11]]}},
                                                   "soft0": {{"density": 1000, "stiffness": [[{soft},0,0,0,0,0],[0,{soft},0,0,0,0],[0,0,{soft},0,0,0],[0,0,0,{gs},0,0],[0,0,0,0,{gs},0],[0,0,0,0,0,{gs}]]}}}},
                                    "bodies": [{{"type": "box", "min": [0,0,0], "max": [{length},{gap},{gap}], "material": "water"}},
                                               {{"type": "box", "min": [0,0,{gap}], "max": [{length},{gap},{z1}], "material": "plate0"}},
                                               {{"type": "box", "min": [0,0,{z1}], "max": [{length},{gap},{top}], "material": "soft0"}}]}},
                                    "study": {{"type": "flow", "two_way": {two_way}, "fixed": [{{"region": {{"min": [-1,-1,{top}], "max": [1,1,1]}}}}, {{"dofs": "xy"}}],
                                        "bcs": [{sides}, {{"type": "pressure", "region": {{}}, "face": "x-", "value": {dp}}}, {{"type": "pressure", "region": {{}}, "face": "x+", "value": 0}}]}}}}"#,
                                top = gap + tp + ts,
                                z1 = gap + tp,
                                gs = soft / 2.0,
                                hx = length / 10.0,
                                hz = gap / 8.0
                            ),
                            dev,
                            is_gpu,
                        )?;
                        Ok((fi(&out, "flow_rates", 1), f(&out, "max_displacement")))
                    };
                    let (rigid, lift) = run_one(false)?;
                    let (open, _) = run_one(true)?;
                    let want = 0.5 * dp * ts / soft;
                    vec![chk("flow and structure: lift of a channel wall on a soft layer", lift, want, 5e-3, "m"), chk("flow through the channel it widens, against the closed one", open / rigid, (1.0 + want / gap).powi(3), 1e-2, "")]
                }
                "heat-in-a-stream" => {
                    // a bar between a cold and a warm end that moves through the grid: Peclet number 5
                    let (lb, wb, kap, cp, rho_b, peclet) = (100e-6f64, 4e-6f64, 30.0f64, 700.0f64, 2320.0f64, 5.0f64);
                    let speed = peclet * kap / (rho_b * cp * lb);
                    let out = run_json(
                        &format!(
                            r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{lb},{wb},{wb}], "cell": [{h}, {wb}, {wb}]}},
                                "materials": {{"m0": {{"density": {rho_b}, "thermal_conductivity": {kap}, "heat_capacity": {cp},
                                                      "stiffness": [[1.6e11,0,0,0,0,0],[0,1.6e11,0,0,0,0],[0,0,1.6e11,0,0,0],[0,0,0,8e10,0,0],[0,0,0,0,8e10,0],[0,0,0,0,0,8e10]]}}}},
                                "bodies": [{{"type": "box", "min": [0,0,0], "max": [{lb},{wb},{wb}], "material": "m0"}}]}},
                                "study": {{"type": "thermal", "velocity": [{speed}, 0, 0], "bcs": [{{"type": "temperature", "region": {{"min": [0,-1,-1], "max": [0,1,1]}}, "value": 0}},
                                    {{"type": "temperature", "region": {{"min": [{lb},-1,-1], "max": [{lb},1,1]}}, "value": 1}}]}}}}"#,
                            h = lb / 20.0
                        ),
                        dev,
                        is_gpu,
                    )?;
                    // the node in the middle: (exp(P / 2) - 1) / (exp(P) - 1)
                    let mid = out.arrays["temperature"].data[10 * 4];
                    vec![chk("heat carried by a flow: temperature half way along a stream (Peclet 5)", mid, ((0.5 * peclet).exp() - 1.0) / (peclet.exp() - 1.0), 1e-8, "K")]
                }
                _ => {
                    // sound in a slit 1 um high and 200 long, closed at its end: the full gas equations against the equivalent fluid
                    let (length, gap, fr) = (200e-6f64, 1e-6f64, 1e5f64);
                    let out = run_json(
                        &format!(
                            r#"{{"model": {{"grid": {{"min": [0,0,0], "max": [{length},{gap},{gap}], "cell": [{hx}, {gap}, {hz}]}}, "bodies": [{{"type": "box", "min": [0,0,0], "max": [{length},{gap},{gap}], "material": "air"}}]}},
                                "study": {{"type": "thermoviscous", "freqs": [{fr}], "bcs": [{sides}, {{"type": "pressure", "region": {{}}, "face": "x-", "value": 1}}]}}}}"#,
                            hx = length / 40.0,
                            hz = gap / 12.0
                        ),
                        dev,
                        is_gpu,
                    )?;
                    let mut slit = library("air").unwrap();
                    slit.narrow = Some(crate::material::Narrow::Slit { height: gap });
                    let w = 2.0 * PI * fr;
                    let (rho, bulk) = slit.acoustic_constants(w);
                    let want = num_complex::Complex64::new(0.0, 1.0) * (w * (rho / bulk).sqrt() * length).tan() / (rho * bulk).sqrt();
                    let d = &out.arrays["rates"].data;
                    vec![
                        chk("sound in a slit by the full gas equations: flow in phase with the pressure", -d[0] / (gap * gap), want.re, 2e-2, "m/s/Pa"),
                        chk("and a quarter period ahead of it", -d[1] / (gap * gap), want.im, 2e-2, "m/s/Pa"),
                    ]
                }
            }
        }
        "thin-plate-multigrid" => {
            // a cantilever plate 150 times longer than thick on the device: the conjugate gradients and the
            // block eigen-solver with the multigrid preconditioner, against the direct solvers
            let plate = format!(
                r#"{{"grid": {{"min": [0,0,0], "max": [3e-4, 1e-4, 2e-6], "cell": [5e-6, 5e-6, 1e-6]}},
                    "materials": {{"poly0": {{"density": {rho}, "stiffness": [[{e},0,0,0,0,0],[0,{e},0,0,0,0],[0,0,{e},0,0,0],[0,0,0,{g},0,0],[0,0,0,0,{g},0],[0,0,0,0,0,{g}]]}}}},
                    "bodies": [{{"type": "box", "min": [0,0,0], "max": [3e-4, 1e-4, 2e-6], "material": "poly0"}}]}}"#,
                g = e / 2.0
            );
            let load = r#"[{"type": "force", "region": {"min": [3e-4,-1,-1], "max": [3e-4,1,1]}, "force": [0,0,1e-7]}]"#;
            let a = run_json(&format!(r#"{{"model": {plate}, "study": {{"type": "static", "method": "direct", "fixed": {clamp}, "loads": {load}}}}}"#), dev, is_gpu)?;
            let b = run_json(&format!(r#"{{"model": {plate}, "study": {{"type": "static", "method": "iterative", "tol": 1e-11, "max_iter": 200, "fixed": {clamp}, "loads": {load}}}}}"#), dev, is_gpu)?;
            let mut checks = vec![chk("thin plate: conjugate gradients with multigrid", f(&b, "max_displacement"), f(&a, "max_displacement"), 1e-6, "m")];
            // (the block eigen-solver needs double precision; the conjugate gradients take a device without it
            // for the cycle and keep the residual in double precision on the host)
            if dev.double() {
                let c = run_json(&format!(r#"{{"model": {plate}, "study": {{"type": "modal", "method": "direct", "n_modes": 3, "fixed": {clamp}}}}}"#), dev, is_gpu)?;
                let d = run_json(&format!(r#"{{"model": {plate}, "study": {{"type": "modal", "method": "iterative", "tol": 1e-7, "max_iter": 200, "n_modes": 3, "fixed": {clamp}}}}}"#), dev, is_gpu)?;
                checks.push(chk("thin plate: block eigen-solver with multigrid, mode 1", fi(&d, "frequencies", 0), fi(&c, "frequencies", 0), 1e-6, "Hz"));
                checks.push(chk("thin plate: block eigen-solver with multigrid, mode 3", fi(&d, "frequencies", 2), fi(&c, "frequencies", 2), 1e-6, "Hz"));
            }
            checks
        }
        "poroelastic-layer" => {
            // 5 cm of air, then 5 cm of a soft foam on the rigid end of a tube, driven by a piston: the frame of
            // the foam moves (Biot's model), against the plane-wave solution with its two compression waves
            let air = library("air").unwrap();
            let (la, l, h, fr) = (0.05, 0.05, 0.5e-3, 400.0);
            let frame = serde_json::json!({"young": 143e3, "poisson": 0.3, "density": 31.0, "loss_factor": 0.055});
            let mut foam = serde_json::to_value(&air)?;
            foam["porous"] = serde_json::json!({"porosity": 0.97, "resistivity": 87e3, "tortuosity": 2.52, "viscous_length": 37e-6, "thermal_length": 119e-6, "frame": frame});
            let plane = |z: f64| format!(r#"{{"min": [-1,-1,{z}], "max": [1,1,{z}]}}"#);
            let out = run_json(
                &format!(
                    r#"{{"model": {{"grid": {{"min": [0,0,{a}], "max": [{h},{h},{l}], "cell": {h}}}, "materials": {{"foam": {foam}}},
                                    "bodies": [{{"type": "box", "min": [0,0,{a}], "max": [{h},{h},0], "material": "air"}}, {{"type": "box", "min": [0,0,0], "max": [{h},{h},{l}], "material": "foam"}}]}},
                        "study": {{"type": "acoustic", "analysis": "harmonic", "freqs": [{fr}], "fields": [0],
                                   "fixed": [{{"region": {wall}}}, {{"dofs": "xy"}}],
                                   "bcs": [{{"type": "acceleration", "region": {piston}, "face": "z-", "accel": 1}}],
                                   "probes": [{{"name": "wall", "region": {wall}}}, {{"name": "surface", "region": {surface}}}]}}}}"#,
                    a = -la,
                    wall = plane(l),
                    piston = plane(-la),
                    surface = plane(0.0)
                ),
                dev,
                is_gpu,
            )?;
            let material: crate::material::Material = serde_json::from_value(foam)?;
            let exact = crate::acoustic::biot_layer(&air, &material, la, l, 2.0 * PI * fr);
            let (wall, surface) = (&out.arrays["probe_wall"].data, &out.arrays["probe_surface"].data);
            // the frame at the surface of the foam, along the tube (complex nodal field: node 0 of the plane z = 0)
            let u = &out.arrays["displacement_0"];
            let k = (la / h).round() as usize;
            let at = ((k * 3) + 2) * 2;
            vec![
                chk("a foam with a moving frame: pressure at the wall", wall[0].hypot(wall[1]), exact[1].norm(), 5e-3, "Pa"),
                chk("its phase", wall[1].atan2(wall[0]), exact[1].arg(), 5e-3, "rad"),
                chk("pressure at the surface of the foam", surface[0].hypot(surface[1]), exact[0].norm(), 5e-3, "Pa"),
                chk("displacement of the frame at the surface", u.data[at].hypot(u.data[at + 1]), exact[2].norm(), 5e-3, "m"),
            ]
        }
        "magnetic-pickups" => crate::magnetics::pickup::checks()?,
        "magnetic-head" => crate::magnetics::head::checks(),
        "amr-bridge" => crate::magnetics::amr::checks()?,
        "fluxgate-readout" => {
            let voltage:Vec<_>=(0..128).map(|i|0.4*(2.*2.*PI*i as f64/128.+0.31).cos()).collect();
            let second=crate::magnetics::fluxgate::spectrum(&voltage)[2];
            vec![chk("synchronous pickup: second harmonic amplitude",second.norm(),0.4,1e-10,"V"),
                 chk("synchronous pickup: second harmonic phase",second.arg(),0.31,1e-10,"rad")]
        }
        "magnetic-core" => crate::magnetics::checks::core_checks()?,
        "magnetostatic" => crate::magnetics::checks::checks()?,
        "harmonic-shell" => {
            let mut ring = vec![];
            for i in 0..9 { for j in [-1.,0.,1.] { ring.push([0.01+j*5e-5,i as f64*3e-4/8.]); }}
            let [f,g,_] = crate::revolution::harmonic(&ring,&[],2,70e9,0.2,2200.)?;
            let ring_hz = (70e9_f64/2200.*1e-8/12.*36./5.).sqrt()/(2.*PI*0.01_f64.powi(2));
            // Wei et al., Sensors 19 (2019) 1690, eqs. 31–32 and Table 1.
            // Scale their thin-shell result to t/R=.002 using f proportional to t.
            let mut shell = vec![];
            for i in 0..=120 {
                let theta = i as f64*PI/240.;
                for r in [0.00999,0.01,0.01001] { shell.push([r*theta.sin(),r*theta.cos()]); }
            }
            let [freq,gain,_] = crate::revolution::harmonic(&shell,&[],2,76.7e9,0.17,2200.)?;
            vec![chk("thin ring: in-plane bending frequency",f,ring_hz,0.002,"Hz"),
                 chk("thin ring: standing-wave precession",g,-0.4,0.002,"rad/rad"),
                 chk("hemisphere: thin-shell frequency",freq,9197.*20./700.,0.025,"Hz"),
                 chk("hemisphere: standing-wave precession",gain,-0.2770,0.005,"rad/rad")]
        }
        "film-absorptance" => {
            use crate::film_optics::{Index,absorptance};
            let index = Index::new(2.,0.25);
            let phase = (Index::I*index*(2.*PI*0.2)).exp();
            let r01 = (1.-index)/(1.+index);
            let denom = 1.-r01*r01*phase*phase;
            let r = r01*(1.-phase*phase)/denom;
            let t = (1.-r01*r01)*phase/denom;
            vec![chk("single film: absorbed fraction",absorptance(1e-6,&[(index,0.2e-6)],&[0.,0.],1.,false)?,
                     1.-r.norm_sqr()-t.norm_sqr(),1e-10,""),
                 chk("resistive sheet: matched free-standing absorber",absorptance(1e-6,&[],&[2.],1.,false)?,0.5,1e-10,"")]
        }
        "limb-radiance" => {
            // A nadir cone with L linear in impact parameter. Integrating
            // sin(theta) over solid angle gives the reference without ray tracing.
            let half: f64 = 0.3;
            let radiance = crate::rays::limb_radiance(1.,1.,0.,half,&[-1.,1.],&[0.,2.])?;
            let mean = (half-half.sin()*half.cos())/(1.-half.cos());
            vec![chk("circular field: mean radiance of a linear impact-parameter profile",radiance,mean,0.002,"W/(m² sr)")]
        }
        other => anyhow::bail!("unknown validation case {other:?}; the cases are: {}", names().join(", ")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Cpu;

    #[test]
    fn every_case_passes_on_the_cpu() {
        for n in names() {
            for c in run_case(n, &Cpu, false).unwrap_or_else(|e| panic!("{n}: {e:#}")) {
                assert!(c.passed(), "{n}: {} = {} against {} (error {:.2e}, tolerance {:.0e})", c.name, c.value, c.reference, c.error(), c.tolerance);
            }
        }
    }

    #[test]
    fn every_case_passes_in_single_precision() {
        // what a GPU without doubles (Metal) computes, on the CPU: every case but the block eigen-solver, which needs doubles
        let mut checks = 0;
        for n in names() {
            for c in run_case(n, &crate::device::single::Single, true).unwrap_or_else(|e| panic!("{n}: {e:#}")) {
                assert!(c.passed(), "{n}: {} = {} against {} (error {:.2e}, tolerance {:.0e})", c.name, c.value, c.reference, c.error(), c.tolerance);
                checks += 1;
            }
        }
        assert_eq!(checks, 166);
    }
}
