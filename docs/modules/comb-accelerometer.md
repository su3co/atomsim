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

## Perforated SOI array

Matsui et al. measured a 10 × 10 array at 20 °C using a 20 Hz shaker and a switched-capacitor readout. The paper also identifies a peak near 60 kHz in the zero-g noise spectrum. Its separate design estimates are 51.9 kHz and 1.05 fF/g. The example compares against the experiment. [Matsui et al. (2015), *A sub-micron-gap SOI capacitive accelerometer array utilizing size effect*, Table 2 and Figs. 6–9](https://engineering.purdue.edu/oxidemems/conferences/transducers2015/PDFs/Papers/556_5028.pdf).

| Quantity | Measured | Computed with etched gaps and reported spring width | Difference |
|---|---:|---:|---:|
| Axial resonance | ≈60 kHz | 48.10 kHz | −19.84% |
| Differential capacitance slope, complete array | 0.99 fF/g | 0.7932 fF/g | −19.88% |

The layout approximation has a 71 × 20 µm backbone, six columns of seven 10.2 × 0.8 µm release slots, and two rows of sixteen 25 × 1.8 µm moving fingers. Four U-shaped springs carry the rotor. Each has two 25 µm legs, a 1.4 µm return and a 5 µm SOI device layer. The backbone, slots and return dimensions are estimates from the figures. The 2016 design paper confirms a 0.3 µm spring width and 25 µm beam length. The frame includes the inertia of each beam. It assumes single-crystal silicon beams along ⟨110⟩ with Young’s modulus 169 GPa and density 2329 kg/m³. [Tsuchiya et al. (2016), Table 1](https://doi.org/10.1299/jsmemecj.2016.J2210106), [Hopcroft, Nix and Kenny (2010), *What is the Young’s Modulus of Silicon?*](https://doi.org/10.1109/JMEMS.2009.2039697), [Ioffe Institute, silicon at 300 K](https://www.ioffe.ru/SVA/NSM/Semicond/Si/basic.html).

The array slope is the static displacement per g times the differential gradient. For sidewall length ℓ, electrode height h and N moving fingers in each bank, the gradient is 100 × 2ε₀ℓh [N⟨1/d₁²⟩ − (N−1)⟨1/d₂²⟩]. Angle brackets average over the height. The example samples the gaps in Fig. 7b at nine equally spaced depths and integrates a linear gap between adjacent samples. The widths come from the mean of two adjacent periods using the 1 µm scale bar. Finite finger ends, fringing above and below the layer, and variability among the hundred units are omitted.

| One change from the model above | Frequency (kHz) | Slope (fF/g) |
|---|---:|---:|
| Replace etched gaps with 0.5 and 1.2 µm mask values | 48.10 | 1.278 |
| Replace the rectangular spring section with its SEM outline | 27.70 | 2.388 |
| Fill the rotor release slots | 45.15 | 0.900 |

The spring comparison integrates area and bending inertia across the apparent widths of two legs in Fig. 3b of the process report. The image does not identify the die used in the shaker test. The etched gaps explain the decrease from the mask slope. Resolving the spring taper or filling the slots reduces the predicted resonance, increasing the frequency discrepancy. Substituting the measured 60 kHz peak into the single-mode displacement g/(2πf)² gives 0.5078 fF/g with these gaps. That conditional check shows that a change in spring stiffness alone cannot reproduce both observations in this sidewall model. The frequency gate remains open. [Matsui and Tsuchiya (2016), *SOI capacitive accelerometer using 10×10 arrayed sensors of 80 µm×80 µm*, Fig. 3b](https://nsn.kyoto-u.ac.jp/system/reports/readfile/F-15-KT-0094_2_2016-04-25_15_20_33.pdf).

One operating-condition check adds an air film at an assumed 101.3 kPa and 20 °C. A depth-resolved linear isothermal Reynolds calculation uses the etched near and far gaps, 18.1 µPa·s viscosity and an open top. At the reported peak, the in-phase gas stiffness of one rotor is 0.0205 N/m with the bottom vented and 0.401 N/m with its bottom sealed. The rigid-rotor estimate for raising 48.10 kHz to 60 kHz requires another 1.489 N/m. Neither vent condition supplies the difference. This calculation omits slip and flow past the finger ends. The chamber pressure and the actual bottom vent impedance are unknown. [Bao and Yang (2007), *Squeeze film air damping in MEMS*](https://doi.org/10.1016/j.sna.2007.01.008).

### Inputs and their effect on the Matsui comparison

| Input | Origin | One change and its effect (kHz, fF/g) |
|---|---|---|
| Array size, finger count, thickness, finger length and width, nominal gaps | Matsui, device table and drawing | Mask gaps give (48.10, 1.278) |
| 25 µm spring legs and 0.3 µm nominal width | Companion design paper, Tsuchiya | Width ± one process-image pixel gives (42.37, 1.022) and (54.06, 0.628) |
| Near and far sidewall profiles | Estimated at nine depths in Matsui Fig. 7b | Both outlines ± one pixel give (48.10, 0.877) and (48.10, 0.720) |
| Spring sidewall profile | Estimated from a different process cross-section | Replacing nominal width gives (27.70, 2.388) |
| Backbone and release slots | Estimated from the plan view | Backbone width 19 to 21 µm gives (48.78, 0.771) to (47.44, 0.815). Slot area scaled by 0.8 or 1.2 gives (47.46, 0.815) or (48.76, 0.772) |
| U-turn spacing | Estimated, 1.4 µm | 1.2 to 1.6 µm gives (48.35, 0.785) to (47.85, 0.802) |
| Density, longitudinal modulus | Ioffe and Hopcroft above, with ⟨110⟩ beam direction assumed | In-plane frequency scales as √E, capacitance slope as 1/E. Poisson ratio and torsional constant decouple by symmetry |
| Ambient pressure, viscosity, end venting | Room air estimate in the separate gas check | Open and sealed bottom give 0.0205 and 0.401 N/m against 1.489 N/m needed |

## Designing a 16 g vibration accelerometer

Run `python examples/design_accelerometer.py --device cpu` with SciPy and the circuits extra. The targets are below 50 µg/√Hz, a contiguous DC bandwidth of at least 1 kHz, and ±16 g. A four-beam frame carries a 700 µm square rotor with 48 differential fingers, 95 µm overlap and a 25 µm silicon layer. The design rules are at least 3 µm released beam width and 2 µm clearance. SciPy solves for the longest spring whose 16 g travel occupies 12% of the 3.5 µm gap, giving 570.49 µm. The predicted in-plane resonance is 3080.53 Hz. The force-to-travel check uses four guided beams, k=4Et(w/L)³, including distributed beam inertia.

Opposite 1 V carriers drive the two banks at 50 kHz. Electronsim solves the finite-gain charge amplifier with 2 pF feedback and a 1 GΩ bleed. A one-pole amplifier model uses 11 MHz gain bandwidth. The input-referred budget includes both mixed sidebands, the feedback resistor's simulated thermal noise, and typical 5.1 nV/√Hz and 0.8 fA/√Hz amplifier noise. Extrapolation of white noise to the carrier is an assumption. The summing node carries 20 pF: the amplifier's own input capacitance from the same data sheet (10 pF differential and 7 pF common-mode) and an assumed 3 pF of pad and trace. With 10 pF in total, which is less than the amplifier alone presents, the noise would be 21.4 µg/√Hz. Gas losses use a long-strip squeeze-film estimate with effective viscosity at 1 Pa, plus assumed intrinsic Q=150. A getter study achieved 0.13 Pa. [TI, *OPAx140*, electrical characteristics](https://www.ti.com/lit/ds/symlink/opa140.pdf). [Demirhan Aydin, Akar and Akin (2024), *Wafer Level Vacuum Packaging of MEMS-Based Uncooled Infrared Sensors*](https://pubmed.ncbi.nlm.nih.gov/39203586/).

| Predicted quantity | Nominal | 5th–95th percentile |
|---|---:|---:|
| Carrier sensitivity | 2.160 mV/g | 1.893–2.445 |
| Total noise | 37.90 µg/√Hz | 33.50–43.22 |
| Brownian / electronics noise | 0.86 / 37.89 µg/√Hz | 0.83–0.88 / 33.49–43.21 |
| First −3 dB point with a fourth-order 1.1 kHz Butterworth filter | 1179 Hz | 1170–1191 |
| Acceleration at the assumed rigid stop | 80.0 g | 70.9–89.4 |
| Departure from tangent at 16 g | 1.46% FS | 1.16–1.93% FS |

All 128 seeded draws meet the three requirements, the process rules and a 2 V carrier headroom limit. Each draw perturbs top beam width, gap and sidewall angle with independent standard deviations of 0.12 µm, 0.10 µm and 0.12°. The integration uses the resulting trapezoidal spring and reciprocal gap over the depth. These are assumed process distributions. The scalar guided sense axis has no drive/sense frequency split or gyro quadrature. Amplifier voltage noise limits resolution. The contiguous bandwidth figure excludes the mechanical peak outside the passband. Stress survival at a stop and parasitic cross-axis modes require a less constrained model.
