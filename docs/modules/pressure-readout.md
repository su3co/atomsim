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
