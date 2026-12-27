# Diaphragm pressure readouts

Run `python examples/pressure_readout.py --device cpu` with the circuits extra. A 400 × 400 × 2 µm clamped diaphragm carries four 4 × 2 × 0.12 µm p-type resistors centered 3 µm from the middle of each edge. Current flows along the same ⟨110⟩ axis in all four implants. The piezoresistive study solves the displacement, stress and current distribution between eight contacts. The arm resistances feed `am.circuits.pressure_bridge_netlist`, a 1 V bridge with radial and tangential arms on opposite diagonals and a gain-ten three-op-amp instrumentation amplifier.

## Bridge and resolution

At 300 K the small-signal output is **443.16 mV/V/bar**, versus **440.70** from the thin-plate stress integrated over the four footprints. The comparison uses a clamped Kirchhoff polynomial expansion with exact polynomial load, stiffness and footprint integrals. A point gauge at the edge would instead read 470.17. The independent edge formula uses σₙ = 0.308 p(a/t)², σₜ = νσₙ and the implant centroid depth. A full bridge with all arms active measures π₄₄(σₙ−σₜ)/2 per supply volt. At 2.5 kPa the finite-strain bridge output is 0.569% above the low-pressure tangent, using the same implants on a symmetry quarter.

`am.materials.p_silicon_factor(N,T)` gives the modified Richter shear-coefficient factor, with acceptor density in cm⁻³ and absolute temperature in K. For the pressure sweep the example applies this factor to the low-doping fractional resistance changes. It assumes a uniform implant at 10¹⁸ cm⁻³, common TCR of 1000 ppm/K, an initial 0.1% error in one arm and 20 ppm/K of differential TCR.

| Temperature | Amplified zero-pressure output | Bridge scale |
|---|---:|---:|
| 273 K | 1.150 mV | 472.11 mV/V/bar |
| 300 K | 2.499 mV | 443.16 mV/V/bar |
| 323 K | 3.647 mV | 420.80 mV/V/bar |

At the bridge input, the four arms contribute 10.51 nV/√Hz Johnson density and the amplifier resistors add 6.31 nV/√Hz. The op-amps have ideal input noise. Four uncorrelated Hooge sources give voltage PSD V²α/(4Ncarriers f), with α = 4 × 10⁻⁶ and carrier count equal to implant volume times concentration. The 1 Hz flicker density is 1.021 µV/√Hz and the integrated 10–1000 Hz resolution is 0.502 Pa rms. Geometry and process-specific correlations can change this budget. The exponent and fitting constants are given in Appendix A, Eq. A17 and Table A1 of *Piezoresistive Cantilever Microprobe with Integrated Actuator for Contact Resonance Imaging* (2025). [Modified Richter fit](https://doi.org/10.3390/s25020332). The carrier-count noise model and the selected range of α come from Zhang et al., Eqs. 9–10. [Pressure sensor measurements](https://doi.org/10.3390/mi9030104).

## Capacitive touch

The other diaphragm has a 0.25 µm air gap and a 0.10 µm insulating layer with relative permittivity 3.9. Nonlinear equilibrium enforces contact on the bottom surface. Quadrature integrates ε₀ dA/(g−w+tᵢ/εᵣ) on the deformed face. A 10 mV carrier and 2 pF feedback capacitor convert the resulting capacitance to voltage.

| Pressure | Center travel | Capacitance | Output amplitude |
|---:|---:|---:|---:|
| 0 Pa | 0 | 5.140 pF | 25.70 mV |
| 1 kPa | 0.250 µm | 9.484 pF | 47.42 mV |
| 2.5 kPa | 0.250 µm | 13.614 pF | 68.07 mV |

## Published array

Zhang et al. (2018) report 900 and 650 µm diaphragms, 20 µm thickness, 1 µm implants, 150 × 10 µm strips and 10¹⁸ cm⁻³ boron. These dimensions enter the same finite-area plate calculation. The predicted sensitivities exceed the measured values at 20 °C. Straight equivalent implant paths and homogeneous silicon omit the serpentine geometry, insulating and protective layers, offset from the rim and contact leads. The measured bridge used constant-current excitation. The figures below are normalized by excitation voltage. [Design, Fabrication, and Implementation of an Array-Type MEMS Piezoresistive Intelligent Pressure Sensor System](https://doi.org/10.3390/mi9030104).

| Diaphragm | Predicted mV/V/bar | Measured mV/V/bar | Difference |
|---|---:|---:|---:|
| 900 µm | 17.586 | 4.8 | +266% |
| 650 µm | 8.302 | 1.9 | +337% |

## Absolute pressure on a deposited nitride diaphragm

Ni et al. measured a bridge slope of 49 mV/MPa at 3.3 V on a 60 × 360 µm diaphragm. Their Table 1, Fig. 2 and fabrication steps (c)–(e) give enough information to resolve the stack and gauge footprints. This provides a second device comparison alongside the bulk silicon diaphragm above. [Ni et al., 2013, *Monolithic Composite “Pressure + Acceleration + Temperature + Infrared” Sensor*](https://doi.org/10.3390/s130101085).

Run `python examples/measured_pressure_bridge.py --device cpu` with the circuits extra. Each clamped plate cell carries 1.2 µm base nitride and a 0.2 µm nitride cap. Cells on the meanders also carry 0.6 µm boron-doped polysilicon and its 0.4 µm thermal oxide. The reported modulus and Poisson ratio are 224 GPa and 0.23 for nitride and 160 GPa and 0.23 for poly. For oxide the model uses a tensile-test modulus of 64.6 GPa and Poisson ratio 0.17. [Chu et al., 2009, *Mechanical characterization of thermal SiO₂ micro-beams through tensile testing*](https://doi.org/10.1088/0960-1317/19/9/095020). [MIT thermal oxide property references](https://www.mit.edu/~6.777/matprops/sio2.htm).

`Plate.static(loads, prestress=[am.ResidualStress()])` first solves the residual-stress equilibrium and then solves for the incremental displacement under pressure with the resulting geometric stiffness. The incremental membrane forces and bending moments give the longitudinal and transverse stress at the gauge midplane through the laminate constitutive matrix. Each 2 kΩ arm contributes its local sheet resistance times πₗσₗ + πₜσₜ, integrated over the four 16 × 4 µm rails and three turns. The calculation includes the unstressed part outside the clamp. The resulting four resistances drive an electronsim bridge.

| Bridge slope at 3.3 V | Measured | Computed | Deviation |
|---|---:|---:|---:|
| Small-signal prediction with the deposited film tension | 49 mV/MPa | 48.05 mV/MPa | −1.93% |
| Sensitivity check with only the nitride tension removed | — | 57.18 mV/MPa | — |

The model assigns the reported 100 MPa deposition stress to both nitride layers. Oxide and polysilicon carry zero initial stress as their stresses are unreported. Gauge positions across the narrow span follow Fig. 2 and the stress-integration limits. Their coordinates along the long span are estimated. The model omits local release-hole plugs and contact metal. Refining the maximum cell size from 4 to 2 µm changes the slope from 48.03 to 48.01 mV/MPa.

### Inputs and their effect on the Ni comparison

The last column gives one change at a time from 48.053 mV/MPa. The ranges on assumed layout and stress describe sensitivity cases. The paper gives no wafer distributions for them. Run `python scripts/sensor_assumptions.py` to reproduce the four device tables.

| Input | Origin | Result over the stated range (mV/MPa) |
|---|---|---|
| Span, layer order and thicknesses, nitride and polysilicon moduli and Poisson ratios, 3.3 V, sheet and arm resistances, rail dimensions | Ni, Table 1 and process section | Fixed |
| Base nitride stress 100 MPa | Ni | Releasing both nitride stresses gives 57.18 |
| Cap nitride, same stress as base | Estimate | 0 to 200 MPa gives 49.14 to 47.01 |
| Oxide stiffness and Poisson ratio | Comparable thermal oxide, Chu and MIT references above | Fixed |
| Oxide stress zero | Estimate, tested against the cited oxide data | −300 to −350 MPa gives 48.24 to 48.27 |
| Polysilicon stress zero | Estimate | −100 to +100 MPa gives 48.20 to 47.91 |
| Meander layout and long-axis positions | Estimated from Fig. 2. The table reports 16 µm for the turning part without the turn coordinates | Shifting all gauges −24 or +24 µm gives 46.92 or 46.97. Changing the connecting lengths from 4 to 3 or 5 µm gives 46.82 or 49.14 |
| Longitudinal and transverse piezocoefficients | Ni quotes another film in Table 1, ref. 19 | Varying longitudinal π from 1.25 to 1.87 × 10⁻¹⁰/Pa gives 38.11 to 57.99. Varying transverse π from −0.35 to −0.53 × 10⁻¹⁰/Pa gives 48.45 to 47.65 |

## Compensated one-bar absolute bridge

`python examples/design_pressure_bridge.py --device cpu` uses a 400 µm square, 12 µm thick silicon diaphragm over an evacuated reference cavity. A finite-strain quarter plate gives the stress in each implanted footprint at nine pressures up to 100 kPa. Equal ⟨110⟩ implants at 10¹⁸ cm⁻³, a common 1000 ppm/K resistance coefficient and one arm with 0.1% imbalance and additional 20 ppm/K are design assumptions. The circuit includes the 3.3 V bridge and gain-ten instrumentation amplifier.

A temperature pin drives behavioral voltage sources implementing (Vout−offset(T))/span(T). Quadratic voltage coefficients are calibrated at zero and one bar at −40, 42.5 and 125 °C. The 17-temperature verification sweep includes separate between-trim temperatures, nine pressures and thermometer errors of −1, 0 and +1 °C. The predicted maximum is **287.53 Pa (0.288% FS)** against the stated ±1% FS accuracy target. This is static accuracy with ideal trim electronics, vacuum reference and uniform die temperature. Long-term stress relaxation, reference leakage, the voltage reference and amplifier drift are outside that budget.
