//! Materials: elastic, piezoelectric, dielectric, thermal, electrical and
//! acoustic properties in SI units, a small library of the materials of
//! micro-machining, and rotation of the tensors to the device axes.
//!
//! The library values are typical room-temperature numbers from the
//! literature (see `docs/modules/materials.md` for the sources). Thin-film
//! properties depend on the process: measure or fit them for a real device.

use anyhow::{Result, bail};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// Vacuum permittivity (F/m).
pub const EPS0: f64 = 8.854_187_812_8e-12;
/// The temperature (K) at which the properties of a material are given.
pub const T_REF: f64 = 293.15;
/// Stefan-Boltzmann constant (W/m^2/K^4).
pub const SIGMA_SB: f64 = 5.670_374_419e-8;

fn one() -> f64 {
    1.0
}
fn eye3() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Material {
    #[serde(default)]
    pub name: String,
    /// Mass density (kg/m^3).
    #[serde(default)]
    pub density: f64,
    /// Voigt stiffness (Pa); absent for fluids.
    #[serde(default)]
    pub stiffness: Option<[[f64; 6]; 6]>,
    /// Magnetic constitutive law in SI units.
    #[serde(default)]
    pub magnetic: Option<crate::magnetics::Magnetic>,
    /// Relative permittivity tensor.
    #[serde(default = "eye3")]
    pub permittivity: [[f64; 3]; 3],
    /// Piezoelectric stress coefficients e (C/m^2), 3 x 6.
    #[serde(default)]
    pub piezo: Option<[[f64; 6]; 3]>,
    /// A perfect conductor in electrostatics (an equipotential body).
    #[serde(default)]
    pub conductor: bool,
    /// Electrical conductivity (S/m) for current flow and Joule heating.
    #[serde(default)]
    pub conductivity: f64,
    /// Thermal conductivity (W/m/K).
    #[serde(default)]
    pub thermal_conductivity: f64,
    /// Specific heat capacity at constant pressure (J/kg/K).
    #[serde(default)]
    pub heat_capacity: f64,
    /// Thermal expansion (1/K) along x, y, z.
    #[serde(default)]
    pub expansion: [f64; 3],
    /// Structural loss factor: the stiffness is multiplied by `1 + i eta`.
    #[serde(default)]
    pub loss_factor: f64,
    /// Residual (intrinsic) stress of the layer (Pa), Voigt order.
    #[serde(default)]
    pub residual_stress: [f64; 6],
    /// Speed of sound (m/s): a fluid of the acoustic domain.
    #[serde(default)]
    pub sound_speed: Option<f64>,
    /// Dynamic viscosity (Pa s).
    #[serde(default)]
    pub viscosity: f64,
    /// Dielectric loss tangent: the permittivity is multiplied by `1 - i tan`.
    #[serde(default)]
    pub dielectric_loss: f64,
    /// Piezoelectric loss tangent: the coupling coefficients are multiplied
    /// by `1 - i tan`.
    #[serde(default)]
    pub piezo_loss: f64,
    /// Temperature coefficients of the stiffness, first and second order
    /// (1/K, 1/K^2): `c (1 + a dT + b dT^2)` with `dT` from 293.15 K.
    #[serde(default)]
    pub tc_stiffness: [f64; 2],
    /// Temperature coefficient of the electrical resistivity (1/K):
    /// `rho (1 + a dT)`.
    #[serde(default)]
    pub tc_resistivity: f64,
    /// Absolute Seebeck coefficient (V/K) at 293.15 K and slope (V/K²).
    #[serde(default)]
    pub seebeck: [f64; 2],
    /// Temperature coefficient of the thermal conductivity (1/K).
    #[serde(default)]
    pub tc_thermal_conductivity: f64,
    /// Emissivity of its surfaces (thermal radiation).
    #[serde(default)]
    pub emissivity: f64,
    /// Melting: the temperature (K, absolute), the latent heat (J/kg) and
    /// the half width of the range over which it is taken up (K).
    #[serde(default)]
    pub phase_change: Option<[f64; 3]>,
    /// Ratio of the specific heats of a gas (1.4 for air). At 1, or without
    /// a thermal conductivity, sound in a confined fluid has no thermal loss.
    #[serde(default = "one")]
    pub heat_ratio: f64,
    /// A fluid confined in a narrow gap or duct: the viscous and thermal
    /// boundary layers at the walls fill a good part of the section.
    #[serde(default)]
    pub narrow: Option<Narrow>,
    /// A porous absorber with a rigid frame, saturated by this fluid.
    #[serde(default)]
    pub porous: Option<Porous>,
    /// Electrostriction (m^2/V^2): a field `E` strains the material by
    /// `M11 E^2` along itself and `M12 E^2` across.
    #[serde(default)]
    pub electrostriction: Option<[f64; 2]>,
    /// A ferroelectric: its polarization follows a hysteresis loop.
    #[serde(default)]
    pub ferroelectric: Option<Ferroelectric>,
    /// Piezoresistive coefficients (1/Pa), 6 x 6: the relative change of
    /// the resistivity tensor (`xx, yy, zz, yz, xz, xy`) per stress.
    #[serde(default)]
    pub piezoresistive: Option<[[f64; 6]; 6]>,
    /// Yield and hardening (the nonlinear study).
    #[serde(default)]
    pub plasticity: Option<Plasticity>,
    /// A rubber-like solid (the nonlinear study with large deflection).
    #[serde(default)]
    pub hyperelastic: Option<Hyperelastic>,
    /// Relaxation: pairs `(share, time)`. Each branch holds that share of
    /// the stiffness, which is the unrelaxed one, and lets go of it with
    /// that time constant (s); what is left in the end is one less the sum
    /// of the shares.
    #[serde(default)]
    pub viscoelastic: Vec<[f64; 2]>,
    /// Creep (the nonlinear study in time).
    #[serde(default)]
    pub creep: Option<Creep>,
    /// Stress-life curve (the fatigue study).
    #[serde(default)]
    pub fatigue: Option<crate::fatigue::Fatigue>,
    /// Scatter of the strength of a brittle material (the fatigue study).
    #[serde(default)]
    pub weibull: Option<crate::fatigue::Weibull>,
    /// Scale of the permittivity entries (kept at 1; reserved).
    #[serde(default = "one", skip_serializing)]
    pub(crate) _unit: f64,
}

/// The section of a narrow gap or duct filled with a fluid. Sound in it is
/// that of a fluid with a complex density and compressibility (the
/// low-reduced-frequency solution): exact for a uniform section narrower
/// than the wavelength, at any ratio of boundary layer to width.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum Narrow {
    /// Between two parallel walls `height` apart.
    Slit { height: f64 },
    /// A duct of circular section.
    Circular { radius: f64 },
}

/// The frame of a porous material that moves with the sound in its pores
/// (Biot's model): the solid skeleton as it is without the fluid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    /// Young's modulus of the frame in vacuum (Pa).
    pub young: f64,
    #[serde(default)]
    pub poisson: f64,
    /// Mass of the frame per volume of the porous material (kg/m^3).
    pub density: f64,
    /// Structural loss factor of the frame.
    #[serde(default)]
    pub loss_factor: f64,
}

/// A porous material: the fluid in the pores of a frame. The frame is rigid
/// and at rest, unless it is given (`frame`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Porous {
    /// Open porosity (0 to 1).
    #[serde(default = "one")]
    pub porosity: f64,
    /// Static air-flow resistivity (Pa s/m^2).
    pub resistivity: f64,
    /// Tortuosity (1 or more).
    #[serde(default = "one")]
    pub tortuosity: f64,
    /// Viscous characteristic length (m). With it the model is that of
    /// Johnson, Champoux and Allard; without it the empirical one of Delany
    /// and Bazley in Miki's form, which takes the resistivity alone.
    #[serde(default)]
    pub viscous_length: Option<f64>,
    /// Thermal characteristic length (m); the viscous one when absent.
    #[serde(default)]
    pub thermal_length: Option<f64>,
    /// The elastic frame. With it the frame moves in the response of the
    /// fluid with the structure: the sound in the pores drags and squeezes
    /// it, and it carries a wave of its own (Biot's model).
    #[serde(default)]
    pub frame: Option<Frame>,
}

/// Plastic behaviour of a material (isotropic elasticity, von Mises yield).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plasticity {
    /// Yield stress in simple tension (Pa).
    pub yield_stress: f64,
    /// Isotropic hardening modulus (Pa): the yield stress grows by this per
    /// unit of plastic strain.
    #[serde(default)]
    pub hardening: f64,
    /// Kinematic hardening modulus (Pa): the yield surface moves with the
    /// plastic strain (the Bauschinger effect).
    #[serde(default)]
    pub kinematic: f64,
}

/// A rubber-like material (see [`crate::nonlinear::Law::Hyper`]). The small-strain shear
/// modulus is `2 (c10 + c01)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hyperelastic {
    pub c10: f64,
    #[serde(default)]
    pub c01: f64,
    #[serde(default)]
    pub c20: f64,
    #[serde(default)]
    pub c30: f64,
    /// Bulk modulus (Pa).
    pub bulk: f64,
}

/// Creep by Norton's law: the rate of the creep strain is
/// `coefficient * stress^exponent * exp(-activation / T)` in simple tension,
/// along the deviator of the stress.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Creep {
    /// 1/s per Pa^exponent.
    pub coefficient: f64,
    pub exponent: f64,
    /// Activation energy over the gas constant (K); 0: no dependence on the
    /// temperature.
    #[serde(default)]
    pub activation: f64,
}

fn z_axis() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

/// The hysteresis of a ferroelectric along one axis. The saturated loop is
/// the pair of branches `Ps tanh((E -/+ Ec) / 2 d)`, with `d` set so that
/// the polarization at zero field is the remanent one; between the branches
/// the polarization stays where it is, and the linear permittivity of the
/// material carries the reversible part.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ferroelectric {
    /// Saturation polarization (C/m^2).
    pub saturation: f64,
    /// Remanent polarization (C/m^2): what is left at zero field.
    pub remanent: f64,
    /// Coercive field (V/m): where the polarization changes sign.
    pub coercive: f64,
    /// The axis along which the polarization switches.
    #[serde(default = "z_axis")]
    pub axis: [f64; 3],
    /// Strain from the polarization (m^4/C^2): `Q11 P^2` along the axis and
    /// `Q12 P^2` across it. The butterfly loop of an actuator.
    #[serde(default)]
    pub strain: Option<[f64; 2]>,
}

impl Ferroelectric {
    fn width(&self) -> f64 {
        let r = self.remanent / self.saturation;
        self.coercive / ((1.0 + r) / (1.0 - r)).ln()
    }

    /// The branch of the saturated loop that a rising field follows, and its
    /// slope.
    pub fn rising(&self, e: f64) -> (f64, f64) {
        let d = self.width();
        let t = ((e - self.coercive) / (2.0 * d)).tanh();
        (self.saturation * t, self.saturation * (1.0 - t * t) / (2.0 * d))
    }

    /// The branch that a falling field follows, and its slope.
    pub fn falling(&self, e: f64) -> (f64, f64) {
        let d = self.width();
        let t = ((e + self.coercive) / (2.0 * d)).tanh();
        (self.saturation * t, self.saturation * (1.0 - t * t) / (2.0 * d))
    }

    /// The polarization at the field `e` of a material that had the
    /// polarization `before`, and its slope against the field.
    pub fn polarization(&self, before: f64, e: f64) -> (f64, f64) {
        let (low, dlow) = self.rising(e);
        let (high, dhigh) = self.falling(e);
        if before < low {
            (low, dlow)
        } else if before > high {
            (high, dhigh)
        } else {
            (before, 0.0)
        }
    }

    /// Unit vector of the axis.
    pub fn direction(&self) -> [f64; 3] {
        let n = (self.axis[0] * self.axis[0] + self.axis[1] * self.axis[1] + self.axis[2] * self.axis[2]).sqrt();
        [self.axis[0] / n, self.axis[1] / n, self.axis[2] / n]
    }
}

/// Piezoresistive matrix of a cubic crystal with its axes along x, y, z:
/// `pi11` (resistivity along a stress), `pi12` (across it), `pi44` (shear).
pub fn piezoresistive_cubic(pi11: f64, pi12: f64, pi44: f64) -> [[f64; 6]; 6] {
    let mut p = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            p[i][j] = if i == j { pi11 } else { pi12 };
        }
        p[i + 3][i + 3] = pi44;
    }
    p
}

/// A piezoresistive matrix in axes turned by `r`. (Its shear columns hold
/// twice the tensor components, which are what turns.)
pub fn rotate_piezoresistive(p: &[[f64; 6]; 6], r: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let mut t = *p;
    for row in t.iter_mut() {
        for v in row[3..].iter_mut() {
            *v *= 0.5;
        }
    }
    let mut out = rotate_stiffness(&t, r);
    for row in out.iter_mut() {
        for v in row[3..].iter_mut() {
            *v *= 2.0;
        }
    }
    out
}

/// `I1(z) / I0(z)` of the modified Bessel functions, for a complex argument
/// in the right half plane.
fn bessel_ratio(z: Complex64) -> Complex64 {
    let size = z.norm();
    if size > 400.0 {
        let u = 1.0 / z;
        return 1.0 - u * 0.5 - u * u * 0.125 - u * u * u * 0.125;
    }
    // continued fraction 1 / (2/z + 1 / (4/z + 1 / (6/z + ...)))
    let terms = 40 + (2.0 * size) as usize;
    let mut r = Complex64::new(0.0, 0.0);
    for n in (1..=terms).rev() {
        r = 1.0 / (2.0 * n as f64 / z + r);
    }
    r
}

impl Default for Material {
    fn default() -> Self {
        Material {
            name: String::new(),
            density: 0.0,
            stiffness: None,
            magnetic: None,
            permittivity: eye3(),
            piezo: None,
            conductor: false,
            conductivity: 0.0,
            thermal_conductivity: 0.0,
            heat_capacity: 0.0,
            expansion: [0.0; 3],
            loss_factor: 0.0,
            residual_stress: [0.0; 6],
            sound_speed: None,
            viscosity: 0.0,
            dielectric_loss: 0.0,
            piezo_loss: 0.0,
            tc_stiffness: [0.0; 2],
            tc_resistivity: 0.0,
            seebeck: [0.0; 2],
            tc_thermal_conductivity: 0.0,
            emissivity: 0.0,
            phase_change: None,
            heat_ratio: 1.0,
            narrow: None,
            porous: None,
            electrostriction: None,
            ferroelectric: None,
            piezoresistive: None,
            plasticity: None,
            hyperelastic: None,
            viscoelastic: vec![],
            creep: None,
            fatigue: None,
            weibull: None,
            _unit: 1.0,
        }
    }
}

impl Material {
    /// Seebeck, Peltier and Thomson coefficients at absolute temperature t.
    pub fn thermopower(&self, t: f64) -> [f64; 3] {
        let s = self.seebeck[0] + self.seebeck[1]*(t-T_REF);
        [s, t*s, t*self.seebeck[1]]
    }

    pub fn is_solid(&self) -> bool {
        self.stiffness.is_some()
    }
    pub fn is_fluid(&self) -> bool {
        self.stiffness.is_none() && self.sound_speed.is_some()
    }

    /// Whether sound in this fluid has a complex density or compressibility
    /// that depends on the frequency (a narrow gap, a porous absorber).
    pub fn is_lossy_fluid(&self) -> bool {
        self.narrow.is_some() || self.porous.is_some()
    }

    /// The frame of a porous absorber, when it moves.
    pub fn frame(&self) -> Option<&Frame> {
        self.porous.as_ref().and_then(|p| p.frame.as_ref())
    }

    /// Biot's model of a porous absorber with an elastic frame at the
    /// angular frequency `w` (time dependence `exp(i w t)`), in the form
    /// with the displacement of the frame and the pressure in the pores as
    /// unknowns: the effective density of the frame, and the factor of the
    /// coupling `int gamma grad p . u` between the two. With `phi` the
    /// porosity, `rho_eq` the density of the equivalent fluid
    /// ([`Material::acoustic_constants`]) and `rho_1` the density of the
    /// frame: `rho_22 = phi^2 rho_eq`, `rho_12 = phi rho_0 - rho_22`,
    /// `rho_11 = rho_1 - rho_12`; the density is `rho_11 - rho_12^2 /
    /// rho_22` and the factor `phi rho_12 / rho_22 - (1 - phi)` (the grains
    /// of the frame taken as incompressible next to the frame itself).
    pub fn biot(&self, w: f64) -> Option<(Complex64, Complex64)> {
        let p = self.porous.as_ref()?;
        let frame = p.frame.as_ref()?;
        let phi = p.porosity;
        let r22 = self.acoustic_constants(w).0 * (phi * phi);
        let r12 = Complex64::new(phi * self.density, 0.0) - r22;
        let r11 = Complex64::new(frame.density, 0.0) - r12;
        Some((r11 - r12 * r12 / r22, r12 / r22 * phi - (1.0 - phi)))
    }

    /// Density and bulk modulus of the fluid for sound at the angular
    /// frequency `w` (time dependence `exp(i w t)`): `rho` and `rho c^2` of
    /// the free fluid, or the complex pair of the equivalent fluid of a
    /// narrow gap or a porous absorber.
    pub fn acoustic_constants(&self, w: f64) -> (Complex64, Complex64) {
        let rho0 = self.density;
        let c0 = self.sound_speed.unwrap_or(0.0);
        let bulk0 = rho0 * c0 * c0;
        let free = (Complex64::new(rho0, 0.0), Complex64::new(bulk0, 0.0));
        if !(w > 0.0) {
            return free;
        }
        let i = Complex64::new(0.0, 1.0);
        let (mu, gamma) = (self.viscosity, self.heat_ratio.max(1.0));
        // rho cp / kappa: the inverse thermal diffusivity
        let thermal = if gamma > 1.0 && self.thermal_conductivity > 0.0 && self.heat_capacity > 0.0 { Some(rho0 * self.heat_capacity / self.thermal_conductivity) } else { None };
        if let Some(narrow) = &self.narrow {
            // the share of the section outside the boundary layer of a diffusing quantity with k^2 = i w / diffusivity
            let share = |k2: Complex64| -> Complex64 {
                let k = k2.sqrt();
                match narrow {
                    Narrow::Slit { height } => {
                        let z = k * (0.5 * height);
                        let e = (-2.0 * z).exp();
                        1.0 - (1.0 - e) / (1.0 + e) / z
                    }
                    Narrow::Circular { radius } => {
                        let z = k * *radius;
                        1.0 - 2.0 * bessel_ratio(z) / z
                    }
                }
            };
            let rho = if mu > 0.0 { free.0 / share(i * w * rho0 / mu) } else { free.0 };
            let bulk = match thermal {
                Some(t) => bulk0 / (gamma - (gamma - 1.0) * share(i * w * t)),
                None => free.1,
            };
            return (rho, bulk);
        }
        if let Some(p) = &self.porous {
            let (phi, sigma, tort) = (p.porosity, p.resistivity, p.tortuosity);
            let Some(lv) = p.viscous_length else {
                // Delany and Bazley in Miki's form
                let x = 1e3 * w / (2.0 * std::f64::consts::PI) / sigma;
                let (a, b) = (x.powf(-0.632), x.powf(-0.618));
                let zc = rho0 * c0 * Complex64::new(1.0 + 5.50 * a, -8.43 * a);
                let kc = w / c0 * Complex64::new(1.0 + 7.81 * b, -11.41 * b);
                return (zc * kc / w, zc * w / kc);
            };
            let lt = p.thermal_length.unwrap_or(lv);
            let rho = tort * rho0 / phi * (1.0 + sigma * phi / (rho0 * tort) / (i * w) * (1.0 + i * (4.0 * tort * tort * mu * rho0 * w / (sigma * sigma * lv * lv * phi * phi))).sqrt());
            let bulk = match thermal {
                Some(t) => bulk0 / phi / (gamma - (gamma - 1.0) / (1.0 + 8.0 / (i * w * lt * lt * t) * (1.0 + i * (w * t * lt * lt / 16.0)).sqrt())),
                None => Complex64::new(bulk0 / phi, 0.0),
            };
            return (rho, bulk);
        }
        free
    }
    /// Absolute permittivity tensor (F/m).
    pub fn eps_abs(&self) -> [[f64; 3]; 3] {
        let mut e = self.permittivity;
        for r in e.iter_mut() {
            for v in r.iter_mut() {
                *v *= EPS0;
            }
        }
        e
    }
    /// Thermal stress coefficients `beta = c alpha` (Pa/K), Voigt order.
    pub fn thermal_stress(&self) -> [f64; 6] {
        let mut b = [0.0; 6];
        if let Some(c) = &self.stiffness {
            for r in 0..6 {
                for k in 0..3 {
                    b[r] += c[r][k] * self.expansion[k];
                }
            }
        }
        b
    }
    /// An isotropic solid.
    pub fn isotropic(name: &str, young: f64, poisson: f64, density: f64) -> Material {
        Material { name: name.into(), density, stiffness: Some(isotropic_stiffness(young, poisson)), ..Default::default() }
    }
    /// An acoustic fluid.
    pub fn fluid(name: &str, density: f64, sound_speed: f64, viscosity: f64) -> Material {
        Material { name: name.into(), density, sound_speed: Some(sound_speed), viscosity, ..Default::default() }
    }
    pub fn with_thermal(mut self, conductivity: f64, heat_capacity: f64, expansion: f64) -> Material {
        self.thermal_conductivity = conductivity;
        self.heat_capacity = heat_capacity;
        self.expansion = [expansion; 3];
        self
    }
    pub fn with_permittivity(mut self, eps_r: f64) -> Material {
        self.permittivity = [[eps_r, 0.0, 0.0], [0.0, eps_r, 0.0], [0.0, 0.0, eps_r]];
        self
    }
    pub fn with_conductivity(mut self, sigma: f64) -> Material {
        self.conductivity = sigma;
        self.conductor = true;
        self
    }
    /// Rotate every tensor of the material by the rotation matrix `r` (the
    /// columns of `r` are the crystal axes in device coordinates).
    pub fn rotated(&self, r: &[[f64; 3]; 3]) -> Material {
        let mut m = self.clone();
        if let Some(c) = &self.stiffness {
            m.stiffness = Some(rotate_stiffness(c, r));
        }
        if let Some(e) = &self.piezo {
            m.piezo = Some(rotate_piezo(e, r));
        }
        m.permittivity = rotate_rank2(&self.permittivity, r);
        let a = [[self.expansion[0], 0.0, 0.0], [0.0, self.expansion[1], 0.0], [0.0, 0.0, self.expansion[2]]];
        let ar = rotate_rank2(&a, r);
        m.expansion = [ar[0][0], ar[1][1], ar[2][2]];
        m.residual_stress = self.residual_stress;
        if let Some(p) = &self.piezoresistive {
            m.piezoresistive = Some(rotate_piezoresistive(p, r));
        }
        if let Some(f) = &mut m.ferroelectric {
            let a = f.axis;
            f.axis = [r[0][0] * a[0] + r[0][1] * a[1] + r[0][2] * a[2], r[1][0] * a[0] + r[1][1] * a[1] + r[1][2] * a[2], r[2][0] * a[0] + r[2][1] * a[1] + r[2][2] * a[2]];
        }
        m
    }

    /// The conductivity tensor (`xx, yy, zz, yz, xz, xy`, S/m) under the
    /// stress `s` (Voigt): the resistivity `rho (1 + Pi s)`, inverted.
    pub fn conductivity_under(&self, s: &[f64; 6]) -> [f64; 6] {
        let c = self.conductivity;
        let Some(pi) = &self.piezoresistive else { return [c, c, c, 0.0, 0.0, 0.0] };
        let mut d = [0.0; 6];
        for i in 0..6 {
            for j in 0..6 {
                d[i] += pi[i][j] * s[j];
            }
        }
        // relative resistivity: 1 + d, a symmetric 3 x 3 matrix
        let m = [[1.0 + d[0], d[5], d[4]], [d[5], 1.0 + d[1], d[3]], [d[4], d[3], 1.0 + d[2]]];
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let inv = |i: usize, j: usize| {
            let (a, b, cc, dd) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
            (m[a][cc] * m[b][dd] - m[a][dd] * m[b][cc]) / det
        };
        [c * inv(0, 0), c * inv(1, 1), c * inv(2, 2), c * inv(1, 2), c * inv(0, 2), c * inv(0, 1)]
    }
    /// The material at the temperature `t` (K): its stiffness, electrical
    /// conductivity and thermal conductivity with their temperature
    /// coefficients, from the values given at 293.15 K.
    pub fn at_temperature(&self, t: f64) -> Material {
        let dt = t - T_REF;
        let mut m = self.clone();
        if let Some(c) = m.stiffness.as_mut() {
            let f = 1.0 + self.tc_stiffness[0] * dt + self.tc_stiffness[1] * dt * dt;
            for row in c.iter_mut() {
                for v in row.iter_mut() {
                    *v *= f;
                }
            }
        }
        m.conductivity = self.conductivity / (1.0 + self.tc_resistivity * dt);
        m.thermal_conductivity = self.thermal_conductivity * (1.0 + self.tc_thermal_conductivity * dt);
        m
    }
    /// Whether the electrical or the thermal conductivity depends on the temperature.
    pub fn conducts_by_temperature(&self) -> bool {
        self.tc_resistivity != 0.0 || self.tc_thermal_conductivity != 0.0
    }
    /// Validate the entries.
    pub fn check(&self) -> Result<()> {
        if self.density < 0.0 {
            bail!("material {}: negative density", self.name);
        }
        if let Some(c) = &self.stiffness {
            for i in 0..6 {
                if !(c[i][i] > 0.0) {
                    bail!("material {}: the stiffness matrix needs a positive diagonal", self.name);
                }
                for j in 0..6 {
                    if (c[i][j] - c[j][i]).abs() > 1e-9 * c[i][i].abs().max(c[j][j].abs()) {
                        bail!("material {}: the stiffness matrix is not symmetric", self.name);
                    }
                }
            }
            if self.density <= 0.0 {
                bail!("material {}: a solid needs a positive density", self.name);
            }
        }
        if let Some(c) = self.sound_speed {
            if !(c > 0.0) || !(self.density > 0.0) {
                bail!("material {}: a fluid needs a positive density and speed of sound", self.name);
            }
        }
        if self.is_lossy_fluid() && !self.is_fluid() {
            bail!("material {}: a narrow gap or a porous absorber is a fluid (a speed of sound, no stiffness)", self.name);
        }
        if self.narrow.is_some() && self.porous.is_some() {
            bail!("material {}: either a narrow gap or a porous absorber", self.name);
        }
        match &self.narrow {
            Some(Narrow::Slit { height: v }) | Some(Narrow::Circular { radius: v }) if !(*v > 0.0) => bail!("material {}: the narrow section needs a positive size", self.name),
            _ => {}
        }
        if let Some(p) = &self.porous {
            if !(p.resistivity > 0.0) || !(p.porosity > 0.0 && p.porosity <= 1.0) || !(p.tortuosity >= 1.0) {
                bail!("material {}: a porous absorber needs a positive flow resistivity, a porosity in (0, 1] and a tortuosity of 1 or more", self.name);
            }
            if let Some(f) = &p.frame {
                if !(f.young > 0.0) || !(f.density > 0.0) || !(f.poisson > -1.0 && f.poisson < 0.5) || f.loss_factor < 0.0 {
                    bail!("material {}: the frame of a porous absorber needs a positive Young's modulus and density, a Poisson ratio below 0.5 and a loss factor of 0 or more", self.name);
                }
            }
        }
        if let Some(f) = &self.ferroelectric {
            if !(f.saturation > 0.0 && f.remanent > 0.0 && f.remanent < f.saturation && f.coercive > 0.0) || f.axis.iter().all(|v| *v == 0.0) {
                bail!("material {}: a ferroelectric needs a coercive field, a remanent polarization below its saturation and an axis", self.name);
            }
        }
        Ok(())
    }
}

/// Voigt stiffness of an isotropic solid.
pub fn isotropic_stiffness(young: f64, poisson: f64) -> [[f64; 6]; 6] {
    let lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let mu = young / (2.0 * (1.0 + poisson));
    let mut c = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = lam;
        }
        c[i][i] = lam + 2.0 * mu;
        c[i + 3][i + 3] = mu;
    }
    c
}

/// Voigt stiffness of a cubic crystal in its own axes.
pub fn cubic_stiffness(c11: f64, c12: f64, c44: f64) -> [[f64; 6]; 6] {
    let mut c = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = c12;
        }
        c[i][i] = c11;
        c[i + 3][i + 3] = c44;
    }
    c
}

/// Voigt stiffness of a hexagonal (6mm, transversely isotropic about z) crystal.
pub fn hexagonal_stiffness(c11: f64, c12: f64, c13: f64, c33: f64, c44: f64) -> [[f64; 6]; 6] {
    let mut c = [[0.0; 6]; 6];
    c[0][0] = c11;
    c[1][1] = c11;
    c[2][2] = c33;
    c[0][1] = c12;
    c[1][0] = c12;
    c[0][2] = c13;
    c[2][0] = c13;
    c[1][2] = c13;
    c[2][1] = c13;
    c[3][3] = c44;
    c[4][4] = c44;
    c[5][5] = 0.5 * (c11 - c12);
    c
}

/// Piezoelectric e-matrix (3 x 6) of a 6mm crystal poled along z.
pub fn hexagonal_piezo(e31: f64, e33: f64, e15: f64) -> [[f64; 6]; 3] {
    let mut e = [[0.0; 6]; 3];
    e[2][0] = e31;
    e[2][1] = e31;
    e[2][2] = e33;
    e[1][3] = e15;
    e[0][4] = e15;
    e
}

const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

fn voigt_index(i: usize, j: usize) -> usize {
    match (i, j) {
        (0, 0) => 0,
        (1, 1) => 1,
        (2, 2) => 2,
        (1, 2) | (2, 1) => 3,
        (0, 2) | (2, 0) => 4,
        _ => 5,
    }
}

/// Rotation matrix about the z axis by `deg` degrees (counter-clockwise).
pub fn rot_z(deg: f64) -> [[f64; 3]; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}
/// Rotation matrix about the x axis by `deg` degrees.
pub fn rot_x(deg: f64) -> [[f64; 3]; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}
/// Rotation matrix about the y axis by `deg` degrees.
pub fn rot_y(deg: f64) -> [[f64; 3]; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}
pub fn matmul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

/// `r t r^T` for a rank-2 tensor.
pub fn rotate_rank2(t: &[[f64; 3]; 3], r: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for p in 0..3 {
                for q in 0..3 {
                    s += r[i][p] * r[j][q] * t[p][q];
                }
            }
            m[i][j] = s;
        }
    }
    m
}

/// Rotate a Voigt stiffness matrix: `c'_ijkl = r_ip r_jq r_kr r_ls c_pqrs`.
pub fn rotate_stiffness(c: &[[f64; 6]; 6], r: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let mut out = [[0.0; 6]; 6];
    for (a, &(i, j)) in VOIGT.iter().enumerate() {
        for (b, &(k, l)) in VOIGT.iter().enumerate() {
            let mut s = 0.0;
            for p in 0..3 {
                for q in 0..3 {
                    let rr = r[i][p] * r[j][q];
                    if rr == 0.0 {
                        continue;
                    }
                    for u in 0..3 {
                        for v in 0..3 {
                            s += rr * r[k][u] * r[l][v] * c[voigt_index(p, q)][voigt_index(u, v)];
                        }
                    }
                }
            }
            out[a][b] = s;
        }
    }
    out
}

/// Rotate a piezoelectric e-matrix: `e'_ijk = r_ip r_jq r_kr e_pqr`.
pub fn rotate_piezo(e: &[[f64; 6]; 3], r: &[[f64; 3]; 3]) -> [[f64; 6]; 3] {
    let mut out = [[0.0; 6]; 3];
    for i in 0..3 {
        for (b, &(j, k)) in VOIGT.iter().enumerate() {
            let mut s = 0.0;
            for p in 0..3 {
                for q in 0..3 {
                    for u in 0..3 {
                        s += r[i][p] * r[j][q] * r[k][u] * e[p][voigt_index(q, u)];
                    }
                }
            }
            out[i][b] = s;
        }
    }
    out
}

/// Young's modulus along the unit direction `d` of a Voigt stiffness matrix.
pub fn young_along(c: &[[f64; 6]; 6], d: [f64; 3]) -> f64 {
    // compliance s = c^-1, then 1 / E = s_ijkl d_i d_j d_k d_l
    let mut a: Vec<f64> = c.iter().flatten().copied().collect();
    let mut inv = vec![0.0; 36];
    for i in 0..6 {
        inv[i * 6 + i] = 1.0;
    }
    crate::scalar::dense_solve(&mut a, 6, &mut inv, 6);
    // strain Voigt vector of direction d (engineering shear: factor 2 on the stress side)
    let v = [d[0] * d[0], d[1] * d[1], d[2] * d[2], d[1] * d[2], d[0] * d[2], d[0] * d[1]];
    let mut s = 0.0;
    for i in 0..6 {
        for j in 0..6 {
            s += v[i] * inv[i * 6 + j] * v[j];
        }
    }
    1.0 / s
}

/// Modified Richter factor for the p-type silicon shear piezocoefficient.
pub fn p_silicon_factor(acceptors_cm3: f64, temperature: f64) -> Result<f64> {
    if !(acceptors_cm3.is_finite() && acceptors_cm3 >= 0.0 && temperature.is_finite() && temperature > 0.0) {
        bail!("give a nonnegative acceptor density in cm^-3 and a positive temperature in K");
    }
    let t = temperature / 300.0;
    Ok(t.powf(-0.95) / (1.0 + (acceptors_cm3/4.9e19).powf(0.39)*t.powf(-1.35)
                            + (acceptors_cm3/2.6e20).powf(0.94)*t.powf(-4.55)))
}

/// The built-in materials, by name.
pub fn library(name: &str) -> Option<Material> {
    let iso = Material::isotropic;
    Some(match name {
        // single-crystal silicon, cubic, crystal axes along x, y, z (Hopcroft, Nix and Kenny 2010)
        "silicon" | "si" | "si_100" => Material { name: "silicon".into(), density: 2329.0, stiffness: Some(cubic_stiffness(165.6e9, 63.9e9, 79.5e9)), ..Default::default() }.with_thermal(130.0, 700.0, 2.6e-6).with_permittivity(11.7),
        // the same crystal on a (100) wafer with x along <110>
        "si_110" => library("silicon")?.rotated(&rot_z(45.0)).named("si_110"),
        // piezoresistors: lightly doped silicon after Smith (1954), 7.8 and 11.7 ohm cm
        "p_silicon" => Material { conductivity: 1.0 / 7.8e-2, piezoresistive: Some(piezoresistive_cubic(6.6e-11, -1.1e-11, 138.1e-11)), ..library("silicon")? }.named("p_silicon"),
        "n_silicon" => Material { conductivity: 1.0 / 11.7e-2, piezoresistive: Some(piezoresistive_cubic(-102.2e-11, 53.4e-11, -13.6e-11)), ..library("silicon")? }.named("n_silicon"),
        "p_si_110" => library("p_silicon")?.rotated(&rot_z(45.0)).named("p_si_110"),
        "n_si_110" => library("n_silicon")?.rotated(&rot_z(45.0)).named("n_si_110"),
        "si_iso" => iso("si_iso", 170e9, 0.28, 2329.0).with_thermal(130.0, 700.0, 2.6e-6).with_permittivity(11.7),
        "polysilicon" | "poly" => iso("polysilicon", 160e9, 0.22, 2320.0).with_thermal(34.0, 678.0, 2.6e-6).with_permittivity(11.7),
        "sio2" | "oxide" => iso("sio2", 70e9, 0.17, 2200.0).with_thermal(1.4, 730.0, 0.5e-6).with_permittivity(3.9),
        "si3n4" | "nitride" => iso("si3n4", 250e9, 0.23, 3100.0).with_thermal(20.0, 700.0, 2.3e-6).with_permittivity(7.5),
        "aluminum" | "aluminium" | "al" => iso("aluminum", 70e9, 0.35, 2700.0).with_thermal(237.0, 904.0, 23.1e-6).with_conductivity(3.77e7),
        "gold" | "au" => iso("gold", 79e9, 0.44, 19300.0).with_thermal(317.0, 129.0, 14.2e-6).with_conductivity(4.52e7),
        "copper" | "cu" => iso("copper", 120e9, 0.34, 8960.0).with_thermal(400.0, 385.0, 16.5e-6).with_conductivity(5.96e7),
        "nickel" | "ni" => iso("nickel", 200e9, 0.31, 8900.0).with_thermal(90.7, 445.0, 13.4e-6).with_conductivity(1.43e7),
        "tungsten" | "w" => iso("tungsten", 411e9, 0.28, 19300.0).with_thermal(173.0, 132.0, 4.5e-6).with_conductivity(1.79e7),
        "molybdenum" | "mo" => iso("molybdenum", 329e9, 0.31, 10220.0).with_thermal(138.0, 251.0, 4.8e-6).with_conductivity(1.87e7),
        "platinum" | "pt" => iso("platinum", 168e9, 0.38, 21450.0).with_thermal(71.6, 133.0, 8.8e-6).with_conductivity(9.43e6),
        "su8" => iso("su8", 4.02e9, 0.22, 1200.0).with_thermal(0.2, 1500.0, 52e-6).with_permittivity(3.2),
        "pdms" => iso("pdms", 750e3, 0.49, 970.0).with_thermal(0.16, 1460.0, 310e-6).with_permittivity(2.75),
        // aluminium nitride, c axis along z (Tsubouchi and Mikoshiba 1985)
        "aln" => Material {
            name: "aln".into(),
            density: 3260.0,
            stiffness: Some(hexagonal_stiffness(345e9, 125e9, 120e9, 395e9, 118e9)),
            piezo: Some(hexagonal_piezo(-0.58, 1.55, -0.48)),
            permittivity: [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 9.5]],
            ..Default::default()
        }
        .with_thermal(285.0, 740.0, 4.5e-6),
        // lead zirconate titanate PZT-5H, poled along z (Berlincourt)
        "pzt5h" | "pzt-5h" => Material {
            name: "pzt5h".into(),
            density: 7500.0,
            stiffness: Some(hexagonal_stiffness(127.205e9, 80.2122e9, 84.6702e9, 117.436e9, 22.9885e9)),
            piezo: Some(hexagonal_piezo(-6.62281, 23.2403, 17.0345)),
            permittivity: [[1704.4, 0.0, 0.0], [0.0, 1704.4, 0.0], [0.0, 0.0, 1433.6]],
            ..Default::default()
        }
        .with_thermal(1.2, 420.0, 3.0e-6),
        // zinc oxide, c axis along z
        "zno" => Material {
            name: "zno".into(),
            density: 5680.0,
            stiffness: Some(hexagonal_stiffness(209.7e9, 121.1e9, 105.1e9, 210.9e9, 42.47e9)),
            piezo: Some(hexagonal_piezo(-0.573, 1.32, -0.48)),
            permittivity: [[8.55, 0.0, 0.0], [0.0, 8.55, 0.0], [0.0, 0.0, 10.2]],
            ..Default::default()
        }
        .with_thermal(50.0, 500.0, 4.0e-6),
        "air" => Material { thermal_conductivity: 0.0257, heat_capacity: 1005.0, heat_ratio: 1.4, ..Material::fluid("air", 1.204, 343.2, 1.81e-5) },
        "water" => Material { thermal_conductivity: 0.6, heat_capacity: 4182.0, permittivity: [[80.0, 0.0, 0.0], [0.0, 80.0, 0.0], [0.0, 0.0, 80.0]], ..Material::fluid("water", 998.0, 1481.0, 1.0e-3) },
        "vacuum" => Material { name: "vacuum".into(), ..Default::default() },
        _ => return None,
    })
}

/// Names of the built-in materials.
pub fn library_names() -> Vec<&'static str> {
    vec!["silicon", "si_110", "si_iso", "p_silicon", "n_silicon", "p_si_110", "n_si_110", "polysilicon", "sio2", "si3n4", "aluminum", "gold", "copper", "nickel", "tungsten", "molybdenum", "platinum", "su8", "pdms", "aln", "pzt5h", "zno", "air", "water", "vacuum"]
}

impl Material {
    fn named(mut self, name: &str) -> Material {
        self.name = name.into();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silicon_moduli_along_crystal_directions() {
        let si = library("silicon").unwrap();
        let c = si.stiffness.unwrap();
        // Hopcroft et al.: E<100> = 130 GPa, E<110> = 169 GPa, E<111> = 188 GPa
        assert!((young_along(&c, [1.0, 0.0, 0.0]) / 1e9 - 130.0).abs() < 1.0);
        let s2 = 0.5f64.sqrt();
        assert!((young_along(&c, [s2, s2, 0.0]) / 1e9 - 169.0).abs() < 1.0);
        let s3 = (1.0f64 / 3.0).sqrt();
        assert!((young_along(&c, [s3, s3, s3]) / 1e9 - 188.0).abs() < 1.0);
        // rotated crystal: x of the device is <110>
        let c110 = library("si_110").unwrap().stiffness.unwrap();
        assert!((young_along(&c110, [1.0, 0.0, 0.0]) / 1e9 - 169.0).abs() < 1.0);
        assert!((young_along(&c110, [0.0, 0.0, 1.0]) / 1e9 - 130.0).abs() < 1.0);
    }

    #[test]
    fn piezocoefficient_dilute_limit() {
        assert_eq!(p_silicon_factor(0.,300.).unwrap(),1.);
        assert!(p_silicon_factor(1e18,350.).unwrap() < p_silicon_factor(1e18,300.).unwrap());
        assert!(p_silicon_factor(-1.,300.).is_err());
    }

    #[test]
    fn isotropic_tensors_do_not_rotate() {
        let c = isotropic_stiffness(70e9, 0.33);
        let r = matmul3(&rot_z(31.0), &rot_x(17.0));
        let cr = rotate_stiffness(&c, &r);
        for i in 0..6 {
            for j in 0..6 {
                assert!((c[i][j] - cr[i][j]).abs() < 1e-3);
            }
        }
        assert!((young_along(&c, [0.6, 0.0, 0.8]) - 70e9).abs() < 1.0);
    }

    #[test]
    fn hexagonal_piezo_is_invariant_about_its_axis() {
        let aln = library("aln").unwrap();
        let r = aln.rotated(&rot_z(40.0));
        let (e, er) = (aln.piezo.unwrap(), r.piezo.unwrap());
        for i in 0..3 {
            for j in 0..6 {
                assert!((e[i][j] - er[i][j]).abs() < 1e-12);
            }
        }
        // flipping the c axis flips the sign of e
        let f = aln.rotated(&rot_x(180.0)).piezo.unwrap();
        assert!((f[2][2] + e[2][2]).abs() < 1e-12 && (f[2][0] + e[2][0]).abs() < 1e-12);
    }

    #[test]
    fn confined_fluids_between_their_limits() {
        let air = library("air").unwrap();
        let (rho0, c0, mu) = (air.density, air.sound_speed.unwrap(), air.viscosity);
        let p0 = rho0 * c0 * c0 / 1.4;
        // a slit far narrower than its boundary layers: Poiseuille flow, 12 mu / h^2 of resistance and 6/5 of the mass; isothermal
        let h = 1e-6;
        let slit = Material { narrow: Some(Narrow::Slit { height: h }), ..air.clone() };
        let w = 2.0 * std::f64::consts::PI * 1e3;
        let (rho, bulk) = slit.acoustic_constants(w);
        assert!((rho.re - 1.2 * rho0).abs() < 1e-3 * rho0 && (-rho.im * w - 12.0 * mu / (h * h)).abs() < 1e-6 * 12.0 * mu / (h * h), "{rho}");
        assert!((bulk - p0).norm() < 1e-4 * p0, "{bulk}");
        // a duct: 8 mu / a^2 and 4/3
        let duct = Material { narrow: Some(Narrow::Circular { radius: h }), ..air.clone() };
        let (rho, bulk) = duct.acoustic_constants(w);
        assert!((rho.re - 4.0 / 3.0 * rho0).abs() < 1e-3 * rho0 && (-rho.im * w - 8.0 * mu / (h * h)).abs() < 1e-6 * 8.0 * mu / (h * h), "{rho}");
        assert!((bulk - p0).norm() < 1e-4 * p0);
        // far wider than the boundary layers: the free fluid, with the losses of two walls (slit) or of the perimeter (duct)
        for (m, perimeter_over_area) in [(Material { narrow: Some(Narrow::Slit { height: 1e-2 }), ..air.clone() }, 2.0 / 1e-2), (Material { narrow: Some(Narrow::Circular { radius: 1e-2 }), ..air.clone() }, 2.0 / 1e-2)] {
            let w = 2.0 * std::f64::consts::PI * 2e4;
            let (rho, bulk) = m.acoustic_constants(w);
            let dv = (2.0 * mu / (rho0 * w)).sqrt();
            let dt = (2.0 * air.thermal_conductivity / (rho0 * air.heat_capacity * w)).sqrt();
            // rho = rho0 (1 + (1 - i) dv P / (2 A)), 1/K = (1 + (gamma - 1)(1 - i) dt P / (2 A)) / (gamma p0)
            let want = rho0 * (1.0 + Complex64::new(1.0, -1.0) * dv * perimeter_over_area / 2.0);
            assert!((rho - want).norm() < 2e-4 * rho0, "{rho} against {want}");
            let want = (1.0 + 0.4 * Complex64::new(1.0, -1.0) * dt * perimeter_over_area / 2.0) / (rho0 * c0 * c0);
            assert!((1.0 / bulk - want).norm() < 2e-4 * want.norm(), "{} against {want}", 1.0 / bulk);
        }
        // a porous absorber: Darcy's law and isothermal at low frequency, the tortuous fluid at high frequency
        let foam = Material { porous: Some(Porous { porosity: 0.95, resistivity: 2e4, tortuosity: 1.3, viscous_length: Some(100e-6), thermal_length: Some(200e-6), frame: None }), ..air.clone() };
        let (rho, bulk) = foam.acoustic_constants(2.0 * std::f64::consts::PI * 0.1);
        assert!((-rho.im * 2.0 * std::f64::consts::PI * 0.1 - 2e4).abs() < 1e-3 * 2e4 && (bulk.re - p0 / 0.95).abs() < 1e-3 * p0, "{rho} {bulk}");
        let (rho, bulk) = foam.acoustic_constants(2.0 * std::f64::consts::PI * 1e9);
        assert!((rho.re - 1.3 * rho0 / 0.95).abs() < 2e-2 * rho0 && (bulk.re - 1.4 * p0 / 0.95).abs() < 2e-2 * p0, "{rho} {bulk}");
        // Miki's fit: the characteristic impedance at f / sigma = 0.1 m^3/kg, from his table of coefficients
        let wool = Material { porous: Some(Porous { porosity: 1.0, resistivity: 1e4, tortuosity: 1.0, viscous_length: None, thermal_length: None, frame: None }), ..air.clone() };
        let w = 2.0 * std::f64::consts::PI * 1e3;
        let (rho, bulk) = wool.acoustic_constants(w);
        let zc = (rho * bulk).sqrt() / (rho0 * c0);
        assert!((zc.re - (1.0 + 0.070 * 0.1f64.powf(-0.632))).abs() < 2e-3 && (zc.im + 0.107 * 0.1f64.powf(-0.632)).abs() < 2e-3, "{zc}");
        assert!((bessel_ratio(Complex64::new(1e-3, 0.0)).re - 5e-4).abs() < 1e-9 && (bessel_ratio(Complex64::new(500.0, 0.0)).re - (1.0 - 1.0 / 1000.0)).abs() < 1e-5);
    }

    #[test]
    fn piezoresistors_along_110() {
        // p-type silicon along <110>: (pi11 + pi12 + pi44) / 2 along the current and (pi11 + pi12 - pi44) / 2 across
        let p = library("p_si_110").unwrap().piezoresistive.unwrap();
        assert!((p[0][0] - 71.8e-11).abs() < 1e-14 && (p[0][1] + 66.3e-11).abs() < 1e-14 && (p[0][2] + 1.1e-11).abs() < 1e-20, "{:?}", p[0]);
        assert!((p[5][5] - (6.6e-11 + 1.1e-11)).abs() < 1e-20 && (p[3][3] - 138.1e-11).abs() < 1e-20);
        // 100 MPa along the resistor: 7.18 % more resistance, inverted exactly
        let m = library("p_si_110").unwrap();
        let k = m.conductivity_under(&[1e8, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((m.conductivity / k[0] - 1.0718).abs() < 1e-12 && k[3] == 0.0);
        // a shear stress in the plane turns the field out of the direction of the current
        let k = library("p_silicon").unwrap().conductivity_under(&[0.0, 0.0, 0.0, 0.0, 0.0, 1e8]);
        assert!((k[5] / k[0] + 0.1381).abs() < 1e-12, "{k:?}");
    }

    #[test]
    fn ferroelectric_loop() {
        let f = Ferroelectric { saturation: 0.3, remanent: 0.2, coercive: 1e6, axis: [0.0, 0.0, 2.0], strain: None };
        // the falling branch leaves the remanent polarization at zero field, and crosses zero at the coercive field
        assert!((f.falling(0.0).0 - 0.2).abs() < 1e-15 && f.falling(-1e6).0.abs() < 1e-15 && (f.rising(0.0).0 + 0.2).abs() < 1e-15);
        // from the remanent state a field with the polarization changes nothing; one against it runs down the
        // falling branch, through zero at the coercive field
        assert_eq!(f.polarization(0.2, 0.5e6), (0.2, 0.0));
        assert!(f.polarization(0.2, -1e6).0.abs() < 1e-15 && f.polarization(0.2, -3e6).0 < -0.15 && f.polarization(0.2, -0.5e6).1 > 0.0);
        assert!((f.polarization(0.0, 1e9).0 - 0.3).abs() < 1e-12 && f.direction() == [0.0, 0.0, 1.0]);
    }

    #[test]
    fn library_is_consistent() {
        for n in library_names() {
            let m = library(n).unwrap_or_else(|| panic!("{n} missing"));
            m.check().unwrap();
        }
    }
}
