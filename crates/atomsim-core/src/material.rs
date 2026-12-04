//! Materials: elastic, piezoelectric, dielectric, thermal, electrical and
//! acoustic properties in SI units, a small library of the materials of
//! micro-machining, and rotation of the tensors to the device axes.
//!
//! The library values are typical room-temperature numbers from the
//! literature (see `docs/modules/materials.md` for the sources). Thin-film
//! properties depend on the process: measure or fit them for a real device.

use anyhow::{Result, bail};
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
    /// Temperature coefficient of the thermal conductivity (1/K).
    #[serde(default)]
    pub tc_thermal_conductivity: f64,
    /// Emissivity of its surfaces (thermal radiation).
    #[serde(default)]
    pub emissivity: f64,
    /// Melting: the temperature (K, on the scale of the thermal study), the
    /// latent heat (J/kg) and the half width of the range over which it is
    /// taken up (K).
    #[serde(default)]
    pub phase_change: Option<[f64; 3]>,
    /// Scale of the permittivity entries (kept at 1; reserved).
    #[serde(default = "one", skip_serializing)]
    pub(crate) _unit: f64,
}

impl Default for Material {
    fn default() -> Self {
        Material {
            name: String::new(),
            density: 0.0,
            stiffness: None,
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
            tc_thermal_conductivity: 0.0,
            emissivity: 0.0,
            phase_change: None,
            _unit: 1.0,
        }
    }
}

impl Material {
    pub fn is_solid(&self) -> bool {
        self.stiffness.is_some()
    }
    pub fn is_fluid(&self) -> bool {
        self.stiffness.is_none() && self.sound_speed.is_some()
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
        m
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

/// The built-in materials, by name.
pub fn library(name: &str) -> Option<Material> {
    let iso = Material::isotropic;
    Some(match name {
        // single-crystal silicon, cubic, crystal axes along x, y, z (Hopcroft, Nix and Kenny 2010)
        "silicon" | "si" | "si_100" => Material { name: "silicon".into(), density: 2329.0, stiffness: Some(cubic_stiffness(165.6e9, 63.9e9, 79.5e9)), ..Default::default() }.with_thermal(130.0, 700.0, 2.6e-6).with_permittivity(11.7),
        // the same crystal on a (100) wafer with x along <110>
        "si_110" => library("silicon")?.rotated(&rot_z(45.0)).named("si_110"),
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
        "air" => Material { thermal_conductivity: 0.0257, heat_capacity: 1005.0, ..Material::fluid("air", 1.204, 343.2, 1.81e-5) },
        "water" => Material { thermal_conductivity: 0.6, heat_capacity: 4182.0, permittivity: [[80.0, 0.0, 0.0], [0.0, 80.0, 0.0], [0.0, 0.0, 80.0]], ..Material::fluid("water", 998.0, 1481.0, 1.0e-3) },
        "vacuum" => Material { name: "vacuum".into(), ..Default::default() },
        _ => return None,
    })
}

/// Names of the built-in materials.
pub fn library_names() -> Vec<&'static str> {
    vec!["silicon", "si_110", "si_iso", "polysilicon", "sio2", "si3n4", "aluminum", "gold", "copper", "nickel", "tungsten", "molybdenum", "platinum", "su8", "pdms", "aln", "pzt5h", "zno", "air", "water", "vacuum"]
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
    fn library_is_consistent() {
        for n in library_names() {
            let m = library(n).unwrap_or_else(|| panic!("{n} missing"));
            m.check().unwrap();
        }
    }
}
