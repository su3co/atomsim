# Materials

`am.materials.library(name)` returns a material of the library;
`am.materials.library("polysilicon", residual_stress=50e6)` returns it with
properties changed, and `am.Material(name, ...)` defines one from scratch
(isotropic from `young` and `poisson`, or anisotropic from a 6 x 6
`stiffness`). `atomsim materials NAME` prints every property.

The values are typical room-temperature numbers. Thin films depend on how
they are deposited: measure, or fit to a test structure, for a real process.

## Library

Stiffness in GPa (Voigt, crystal axes along the grid axes unless noted),
permittivity relative (in-plane, along z), thermal conductivity in W/m/K,
heat capacity in J/kg/K, expansion in 1e-6/K, conductivity in S/m.

| Name | Kind | Density (kg/m^3) | Stiffness | Permittivity | k | cp | Expansion | Conductivity |
|---|---|---|---|---|---|---|---|---|
| `silicon` | solid | 2329 | c11 165.6, c12 63.9, c13 63.9, c33 165.6, c44 79.5 | 11.7, 11.7 | 130 | 700 | 2.6 | 0 |
| `si_110` | solid | 2329 | c11 194.2, c12 35.25, c13 63.9, c33 165.6, c44 79.5 | 11.7, 11.7 | 130 | 700 | 2.6 | 0 |
| `p_silicon`, `n_silicon` | solid, piezoresistive | 2329 | as `silicon` | 11.7, 11.7 | 130 | 700 | 2.6 | 12.8, 8.55 |
| `p_si_110`, `n_si_110` | solid, piezoresistive | 2329 | as `si_110` | 11.7, 11.7 | 130 | 700 | 2.6 | 12.8, 8.55 |
| `si_iso` | solid | 2329 | c11 217.3, c12 84.52, c13 84.52, c33 217.3, c44 66.41 | 11.7, 11.7 | 130 | 700 | 2.6 | 0 |
| `polysilicon` | solid | 2320 | c11 182.7, c12 51.52, c13 51.52, c33 182.7, c44 65.57 | 11.7, 11.7 | 34 | 678 | 2.6 | 0 |
| `sio2` | solid | 2200 | c11 75.24, c12 15.41, c13 15.41, c33 75.24, c44 29.91 | 3.9, 3.9 | 1.4 | 730 | 0.5 | 0 |
| `si3n4` | solid | 3100 | c11 289.8, c12 86.57, c13 86.57, c33 289.8, c44 101.6 | 7.5, 7.5 | 20 | 700 | 2.3 | 0 |
| `aluminum` | solid | 2700 | c11 112.3, c12 60.49, c13 60.49, c33 112.3, c44 25.93 | 1, 1 | 237 | 904 | 23.1 | 3.77e+07 |
| `gold` | solid | 19300 | c11 256, c12 201.2, c13 201.2, c33 256, c44 27.43 | 1, 1 | 317 | 129 | 14.2 | 4.52e+07 |
| `copper` | solid | 8960 | c11 184.7, c12 95.15, c13 95.15, c33 184.7, c44 44.78 | 1, 1 | 400 | 385 | 16.5 | 5.96e+07 |
| `nickel` | solid | 8900 | c11 277.2, c12 124.5, c13 124.5, c33 277.2, c44 76.34 | 1, 1 | 90.7 | 445 | 13.4 | 1.43e+07 |
| `tungsten` | solid | 19300 | c11 525.4, c12 204.3, c13 204.3, c33 525.4, c44 160.5 | 1, 1 | 173 | 132 | 4.5 | 1.79e+07 |
| `molybdenum` | solid | 10220 | c11 456, c12 204.9, c13 204.9, c33 456, c44 125.6 | 1, 1 | 138 | 251 | 4.8 | 1.87e+07 |
| `platinum` | solid | 21450 | c11 314.5, c12 192.8, c13 192.8, c33 314.5, c44 60.87 | 1, 1 | 71.6 | 133 | 8.8 | 9.43e+06 |
| `su8` | solid | 1200 | c11 4.59, c12 1.294, c13 1.294, c33 4.59, c44 1.648 | 3.2, 3.2 | 0.2 | 1500 | 52 | 0 |
| `pdms` | solid | 970 | c11 0.01284, c12 0.01233, c13 0.01233, c33 0.01284, c44 0.0002517 | 2.75, 2.75 | 0.16 | 1460 | 310 | 0 |
| `aln` | piezoelectric | 3260 | c11 345, c12 125, c13 120, c33 395, c44 118 | 8, 9.5 | 285 | 740 | 4.5 | 0 |
| `pzt5h` | piezoelectric | 7500 | c11 127.2, c12 80.21, c13 84.67, c33 117.4, c44 22.99 | 1704.4, 1433.6 | 1.2 | 420 | 3 | 0 |
| `zno` | piezoelectric | 5680 | c11 209.7, c12 121.1, c13 105.1, c33 210.9, c44 42.47 | 8.55, 10.2 | 50 | 500 | 4 | 0 |
| `air` | fluid | 1.204 |  | 1, 1 | 0.0257 | 1005 | 0 | 0 |
| `water` | fluid | 998 |  | 80, 80 | 0.6 | 4182 | 0 | 0 |
| `vacuum` | none | 0 |  | 1, 1 | 0 | 0 | 0 | 0 |

`si_110` is `silicon` rotated by 45 degrees about z: the device x axis
along <110>, as on a (100) wafer with its flat along x.
`am.materials.rotate_z(material, degrees)` rotates any stiffness.

Piezoelectric matrices (C/m^2, poled along z):

| Name | e31 | e33 | e15 |
|---|---|---|---|
| `aln` | -0.58 | 1.55 | -0.48 |
| `pzt5h` | -6.62281 | 23.2403 | 17.0345 |
| `zno` | -0.573 | 1.32 | -0.48 |

Piezoresistive coefficients (1e-11 / Pa, crystal axes; lightly doped
silicon at room temperature, 7.8 ohm cm p-type and 11.7 ohm cm n-type):

| Name | pi11 | pi12 | pi44 | along <110> | across <110> |
|---|---|---|---|---|---|
| `p_silicon` | 6.6 | -1.1 | 138.1 | 71.8 | -66.3 |
| `n_silicon` | -102.2 | 53.4 | -13.6 | -31.2 | -17.6 |

`p_si_110` and `n_si_110` are the same crystals turned by 45 degrees about
z, with the matrix turned too: a resistor along x lies along <110>. The
coefficients fall with doping and temperature; set your own with
`piezoresistive=` (the 6 x 6 matrix).

## Sources

- Silicon: M. A. Hopcroft, W. D. Nix and T. W. Kenny, J. Microelectromech. Syst. 19, 229 (2010).
- Piezoresistance of silicon: C. S. Smith, Phys. Rev. 94, 42 (1954).
- Aluminium nitride: K. Tsubouchi and N. Mikoshiba, IEEE Trans. Sonics Ultrason. 32, 634 (1985).
- PZT-5H: the constants of D. Berlincourt, as tabulated by piezoelectric ceramic manufacturers.
- Zinc oxide: commonly tabulated bulk constants.
- Metals, oxides and polymers: handbook values at room temperature.

## Material properties

| Property | Unit | Used by |
|---|---|---|
| `density` | kg/m^3 | dynamics, heat, acoustics |
| `stiffness` | Pa, 6 x 6 Voigt | mechanics |
| `permittivity` | relative, 3 x 3 | electrostatics, piezoelectricity |
| `piezo` | C/m^2, 3 x 6 | piezoelectricity |
| `conductor` | flag | electrostatics: an equipotential body |
| `conductivity` | S/m | currents, Joule heat |
| `thermal_conductivity`, `heat_capacity` | W/m/K, J/kg/K | heat, thermoelastic damping |
| `expansion` | 1/K, three values | thermal strain |
| `loss_factor` | | frequency-domain analyses: the stiffness is `c (1 + i eta)` |
| `dielectric_loss`, `piezo_loss` | | piezoelectric frequency response: loss tangents of the permittivity and of the coupling |
| `tc_stiffness` | 1/K and 1/K^2 | stiffness at the temperature of the model: `c (1 + a dT + b dT^2)` |
| `tc_resistivity` | 1/K | resistivity `rho (1 + a dT)`: the model's temperature, and Joule heating solved with the temperature |
| `tc_thermal_conductivity` | 1/K | thermal conductivity `k (1 + a dT)`: the model's temperature, and nonlinear conduction |
| `emissivity` | | radiating faces |
| `phase_change` | K, J/kg, K | melting temperature, latent heat and half width of the melting range |
| `residual_stress` | Pa, six Voigt values | prestress |
| `sound_speed`, `viscosity` | m/s, Pa s | acoustics |
| `heat_ratio` | | ratio of the specific heats of a gas (1.4 for air): thermal loss of sound in narrow gaps and pores |
| `narrow` | `{"shape": "slit", "height"}` or `{"shape": "circular", "radius"}` | a fluid confined in a gap or duct: sound with its viscous and thermal boundary layers |
| `porous` | `{"porosity", "resistivity", "tortuosity", "viscous_length", "thermal_length", "frame"}` | a porous absorber saturated by this fluid; its frame is rigid and at rest, or elastic with `frame`: `{"young", "poisson", "density", "loss_factor"}` (Pa; kg of frame per m^3 of absorber) |
| `electrostriction` | m^2/V^2, two values | strain `M11 E^2` along a field and `M12 E^2` across it |
| `ferroelectric` | `{"saturation", "remanent", "coercive", "axis", "strain"}` | hysteresis of the polarization (C/m^2, V/m) along an axis, and its strain `Q11 P^2`, `Q12 P^2` (m^4/C^2) |
| `piezoresistive` | 1/Pa, 6 x 6 | relative change of the resistivity tensor per stress |
| `plasticity` | `{"yield_stress", "hardening", "kinematic"}` (Pa) | yield by von Mises with linear hardening, on isotropic elasticity (the nonlinear study) |
| `hyperelastic` | `{"c10", "c01", "c20", "c30", "bulk"}` (Pa) | a rubber-like solid (the nonlinear study with large deflection) |
| `viscoelastic` | pairs of share and time (s) | branches of the stiffness that relax (the nonlinear study in time, the frequency response) |
| `creep` | `{"coefficient", "exponent", "activation"}` | Norton's law, 1/s per Pa^exponent, with an activation energy over the gas constant in K |
| `fatigue` | `{"coefficient", "exponent", "ultimate", "limit"}` | stress-life curve (Basquin) with the ultimate strength for the mean stress and an endurance limit |
| `weibull` | `{"modulus", "scale", "reference"}` | scatter of the strength of a brittle material: characteristic strength (Pa) of a reference volume (m^3) |

`dT` is the temperature above 293.15 K. The library gives no temperature
coefficients: they depend on doping, orientation and film, so they are set
per model, `am.materials.library("silicon", tc_stiffness=[-60e-6, 0.0])`.
A material defined with `am.Material(name, ...)` takes every property of
this table as a keyword.

For a thermoelectric study, `seebeck=[S0, slope]` gives the Seebeck coefficient in V/K at 293.15 K and its local temperature derivative in V/K². Their defaults are zero. [Transport convention](thermopile.md).
