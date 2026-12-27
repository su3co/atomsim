# Thermoelectric transport and the infrared horizon

## Junctions and heat balance

`am.thermoelectric` solves the electric potential and absolute temperature together on the brick mesh. Use `seebeck=[S₀, s]` on a material for thermopower S(T) = S₀ + s(T − 293.15 K). S₀ is in V/K and s is in V/K². A floating terminal enforces one potential across the electrode and zero net terminal current. An open circuit obeys ΔV = −∫S dT along a leg.

The constitutive equations are J = −σ(∇V + S∇T) and q = −κ∇T + TSJ. Heat balance is ρc ∂T/∂t + ∇·q = −J·∇V. The Kelvin relations give Peltier coefficient Π = TS and Thomson coefficient τ = T dS/dT. The divergence of the transported heat generates heat at material interfaces and a bulk Thomson source −τ J·∇T. The solver integrates work and fluxes at the same quadrature points as conduction. Backward Euler accounts for stored energy. The iteration uses a relative nodal heat residual of 10⁻¹⁰ plus matrix-vector roundoff. Material coefficients describe isotropic bulk transport with ideal contacts. [Goupil et al. (2011), *Thermodynamics of Thermoelectric Phenomena and Applications*](https://doi.org/10.3390/e13081481).

| Check | Solver | Reference |
|---|---:|---:|
| Open-circuit type T, 0 to 60 °C | 2.466 mV | 2.466 mV from the integral, 2.468 mV tabulated |
| Constant-property maximum cooling | 16.875 K | Z T𝒸²/2 = 16.875 K |
| Heat rejected by the cooler | 10.6945312495 µW | 10.6945312500 µW electrical input |
| Thomson heat in the driven gradient | −3.33128449 µW | −3.33128480 µW |
| Insulated transient stored heat / electrical work | 0.999999999924 | 1 |

The type T comparison uses a local linear Seebeck difference from the 0, 20 and 40 °C reference voltages and holds out the 60 °C entry. The chosen coefficient reference represents the open-circuit pair. Junction heat under load needs absolute leg coefficients. In the cooling check the cold end is adiabatic, the hot end is clamped and the bias gives the optimum current S T𝒸/R. A separate polarity-reversal test isolates Peltier heat at a junction from even-in-current dissipation. [Burns et al. (1993), NIST Monograph 175, type T table](https://doi.org/10.6028/NIST.MONO.175).

## Detector and package

Run `python examples/thermopile_horizon.py --device cpu --plot horizon.svg` with electronsim installed. The example solves a polysilicon/aluminum pair at open circuit and an isothermal pair under bias. Ninety pairs in series supply the emf and the measured two-terminal resistance of the model. An independent concentric-ring membrane calculation distributes absorbed power, heat capacity and transfer to the frame. The legs conduct in parallel with the oxide and nitride membrane. Both faces radiate with small-signal conductance 4εσT³ per area and exchange heat through nitrogen. A temperature-jump approximation uses k/(g + 4λ), λ = 68 nm × 101325 Pa/p. This interpolation uses full accommodation and a 200 µm clearance on each face. Surface emissivity and absorptance are both assumed to be 0.8.

An ideal high-impedance buffer in electronsim measures the Johnson voltage of the series legs. Thermal fluctuations of each dissipative membrane mode add independently. NEP is the quadrature sum of the two voltage densities divided by DC responsivity. D* = √A/NEP takes area in cm². Time to 63.2% comes from the distributed step response.

| Package pressure | Responsivity, V/W | Time, ms | NEP, nW/√Hz | D*, cm√Hz/W |
|---:|---:|---:|---:|---:|
| Vacuum limit | 24.646 | 11.791 | 1.635 | 6.505 × 10⁷ |
| 10 Pa | 23.455 | 11.276 | 1.718 | 6.191 × 10⁷ |
| 1 kPa | 14.724 | 7.457 | 2.736 | 3.888 × 10⁷ |
| 101.325 kPa | 13.941 | 7.108 | 2.889 | 3.681 × 10⁷ |

The 298.15 K frame fixes the small-signal resistance at 98.35 kΩ and the Johnson density at 40.24 nV/√Hz across this pressure sweep.

### Published circular detector

Liang et al. report 90 pairs with a 140 µm hot-junction diameter, a 1.2 mm effective span, 0.8 µm polysilicon and an approximately 2 µm membrane. The model takes a 0.6 mm circular radius, radial strips of 4 µm width, 0.5 µm aluminum and 1.6/0.4 µm oxide/nitride. Strip width, aluminum thickness, gas spacing, film properties and absorption are assumptions. The cold frame is isothermal. The paper reports nitrogen packaging and a chopper-derived response time. The calculation compares its 63.2% time against that reported response time. Process-dependent contact resistance, strip routing, window absorption and the chopper/readout response all affect the comparison. [Liang et al. (2021), *Design and Fabrication of a Low-Cost Thermopile Infrared Detector*, Table 2](https://doi.org/10.3390/mi12091134). Polysilicon and aluminum thermopower, resistivity and thermal conductivity in this example use Table 1 of Bao et al. (2019). [*Study on a High Performance MEMS Infrared Thermopile Detector*](https://doi.org/10.3390/mi10120877).

| At room temperature | Model | Published | Difference |
|---|---:|---:|---:|
| Responsivity | 13.94 V/W | 34.2 V/W | −59% |
| Response time | 7.11 ms | 26.9 ms | −74% |
| Specific detectivity | 3.68 × 10⁷ Jones | 1.02 × 10⁸ Jones | −64% |
| Resistance | 98.35 kΩ | 199.3 kΩ | −51% |

## Horizon crossing

Planck's law integrated over 14–16.25 µm gives 4.53228 W/(m² sr) for an assumed 220 K limb brightness. The space background is 3 K. The fixed-temperature band is a scene approximation. Measured Earth spectra show brightness temperatures around 205–220 K in the CO₂ trough, with structure around the Q branch. The top-hat spectral response, 25 mm clear aperture, two-degree square angular field and 65% transmission are optical inputs. [Collard (2021), NOAA Infrared Sounder Workshop, slide 4](https://www.nesdis.noaa.gov/s3/2022-03/AndrewCollard_20211206-noaa-virtual-infrared-sounder-workshop.pdf).

A straight limb fills the field during the sweep. The 1 kPa detector reaches 25.94 µV at full illumination. At 1 ksample/s the model includes Nyquist-limited Johnson noise and thermal fluctuations advanced with their modal decay. The first upward half-amplitude crossing estimates the geometric limb. Repeated realizations show the early bias of a first-crossing estimator on slow, noisy ramps.

| Sweep speed | Noiseless error | Mean error, 64 records | Sample SD |
|---:|---:|---:|---:|
| 2°/s | +0.0147° | −0.1026° | 0.0353° |
| 10°/s | +0.0735° | +0.0027° | 0.0413° |
| 30°/s | +0.2198° | +0.1842° | 0.0463° |

![Thermopile output through the limb at three scan speeds, with a sampled crossing at ten degrees per second](../img/thermopile_horizon.svg)

## Vacuum linear-array pixel

`python examples/measured_thermopile_strip.py --device cpu` reproduces the 75 µm-pitch array in Fig. 4 of Foote, Jones and Caillat. Its two ends support a 1500 × 71 µm membrane. Each end has eleven telluride lines, 3 × 1 µm in cross-section and approximately 250 µm long (scaled from the photograph). The two banks provide eleven series thermocouples. The process deposited 130 nm of low-stress nitride below the lines, 500 nm of plasma nitride above them and a roughly 4 nm Pt absorber on the back. Separate process monitors gave 160–200 Ω/square for the Pt and about 27 µΩ m for the processed tellurides. The Peltier null measurement gave a pair thermopower of 300 µV/K. [Foote, Jones and Caillat, 2000, *Micromachined thermoelectric sensors and arrays and process for producing*, Fig. 4, Eqs. 1–3 and Table 1](https://patents.google.com/patent/US6046398A/en).

For one end let `K = ΣkA`, H be the two-face radiative conductance per membrane area, w the membrane width, l the leg length and b the central span. With `m = √(Hw/K)`, the two fins and central area draw `G = 2Km coth(ml) + Hwb` from an isothermal hot junction. Uniform irradiance heats an effective length `b + 2 tanh(ml/2)/m`. The calculation includes the 71/75 fill factor for power incident on one pixel pitch. The substrate is held at 300 K. The reduced model treats the central interconnect region as isothermal and neglects conduction through the thin metallization. For axial transport it uses Foote's telluride estimate `k = LT/ρ` and measured in-plane nitride conductivities of 3.0 and 2.1 W/(m K) for comparable low-stress LPCVD and plasma films. The second value is a PECVD proxy for the detector's ECR film. [Braun et al., 2021, Table II, Zink and Hellman and Stojanović et al.](https://doi.org/10.1103/PhysRevMaterials.5.035604).

A dielectric transfer matrix and a sheet-current boundary with 180 Ω/square determine absorption under normal incidence from the nitride side (assumed illumination direction). Radiative cooling integrates both polarizations and both faces over the hemispheres and weights by the 300 K Planck derivative. Optical input uses the incident 1000 K Planck spectrum. The 437 nm sputtered nitride ellipsometry is a proxy for the deposited stack. Beyond its 1.54–14.29 µm band the calculation continues with the bare resistive sheet. The example includes a subsampled CC0 table from refractiveindex.info. [Kischkat et al., 2012, *Mid-infrared optical properties of thin films*](https://doi.org/10.1364/AO.51.006789). [Numerical data and terms](https://github.com/polyanskiy/refractiveindex.info-database/blob/master/database/data/main/Si3N4/nk/Kischkat.yml).

| Quantity | Measured or reported | Computed | Deviation |
|---|---:|---:|---:|
| Junction heating, DC | 2230 V/W | 2283 V/W | +2.37% |
| Blackbody irradiation, DC | 1100 V/W | 1014 V/W | −7.79% |
| Johnson-limited specific detectivity | 1.4 × 10⁹ Jones | 1.32 × 10⁹ Jones | −5.60% |

Detectivity uses the measured 40 kΩ pixel resistance in an electronsim noise analysis. The paper derived its comparison value from its measured optical slope and resistance. Removing only the dielectric optical response gives 892 V/W. Turning off radiative cooling gives 3320 V/W for electrical heating. Foote's 99 ms shutter decay is a separate measurement. The steady heat balance here does not determine heat capacity.
