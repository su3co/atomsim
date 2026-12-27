# Differential comb accelerometer

Run `python examples/accelerometer_readout.py --device cpu` for the polygon layout, the three-mode reduction and a carrier transient. Four guided springs suspend a 300 µm square rotor. Four fingers each present 60 × 20 µm to two opposite fixed banks across 3 µm gaps. Two fixed stop polygons allow 1.2 µm lateral travel. The extruded electrostatic section includes in-plane fringe fields. The suspension has material loss 0.001, four pairs of squeeze films at 1 kPa and slide loss over the substrate.

The released electronsim 0.1.2 runs the continuous carrier, charge amplifier, multiplier and low-pass transient. The two banks receive opposite 0.25 V peak carriers at 100 kHz. The moving electrode feeds a virtual ground with 0.2 pF feedback and a 10 GΩ bleed. Synchronous multiplication by twice the unit carrier recovers the signed peak change. The low-pass corner is 1.25 kHz.

| Quantity | Circuit or structure | Independent check |
|---|---:|---:|
| Sensitivity at 25 °C | 5.0293 µV/g | 5.0293 µV/g from modal charge and inertia |
| One-g transient, after demodulation | 5.0263 µV | 5.0293 µV |
| Sense resonance | 24.844 kHz | 25.112 kHz from four guided beams |
| Thermal noise | 2.7192 µg/√Hz | 2.7192 µg/√Hz from fluctuation–dissipation |
| Feedback-resistor noise | 2881 µg/√Hz | two noise sidebands, ideal voltage amplifier |
| Readout bandwidth | 1256 Hz | mechanical and electrical poles |
| Transverse response, y and z | 3.4e−9 and 4.6e−12 g/g | numerical residual for symmetric electrodes |

For each stable mode, the signed static capacitance derivative for acceleration is −(∂C/∂q)Γ/ω². Summing yields `rom.acceleration_capacitance[terminal][terminal][axis]` in F/(m/s²). The differential output multiplies this sum by carrier amplitude divided by feedback capacitance. Brownian acceleration density for a mass-normalized mode is √(4kBTω/Q)/|Γ|. The beam check uses 4Etw³/L³ and includes the integral of squared guided-end displacement (13/35 of beam mass).

For the wide-range estimate the exact parallel faces give ΔC ∝ x/(1−x²/d²). At ±8 g its departure from tangent scale is 0.000111% of full scale. A single bank exerts 9.44 nN at 2 V at rest. Its ideal voltage fold occurs at d/3 and 142.7 V. Static stop contact starts at 3033 g. At 4000 g the rotor remains at 1.2 µm and the stop carries the excess inertial load. This unilateral rigid-stop calculation omits impact dynamics and contact compliance. Between 0 and 50 °C the zero-g signal changes from −32.359 to −32.363 µV and scale from 5.0221 to 5.0366 µV/g. The small offset includes layout and mesh asymmetry. Package stress and amplifier drift require process data.

## Silicon-on-glass device

The separate calculation uses Li et al.'s Table 2 dimensions, two guided beams, an unperforated rectangular mass plus rotor fingers, and the two reciprocal gaps in Eqs. 5–9. The published drawing specifies two springs. Effective spring end restraint, mass cutouts and exact electrical overlap are approximations. The electrical carrier bench above has its own geometry.

| Quantity | Geometry calculation | Measured | Relative difference |
|---|---:|---:|---:|
| Resonance | 2785 Hz | 2050 Hz | +35.9% |
| Differential capacitance scale | 12.01 fF/g | 5.4 fF/g | +122% |

J. Li et al. (2024), *A Micromachined Silicon-on-Glass Accelerometer with an Optimized Comb Finger Gap Arrangement*, Tables 2 and 4. [Article](https://doi.org/10.3390/mi15091173).
