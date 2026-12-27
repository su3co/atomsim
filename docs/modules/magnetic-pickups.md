# Search coil and resonant magnetic pickup

## Inductive rod

Run `python examples/search_coil.py --device cpu`. Kang et al. describe a 200 × 6.35 mm annealed Ni-alloy rod, permeability up to 400,000, five 2,400-turn sections, 150 mm winding length, 8.5/12 mm inner/outer diameters and 0.127 mm copper. The model uses the upper permeability, 60 winding packs and the mean turn radius. Volume-integrated B/(μ₀Happlied), effective area and inductance converge as follows. Padding is the number of additional air cells on each side before the graded exterior. [Kang et al. (2024), §§3.1–3.3 and Tables 2–3, CC BY-NC 4.0](https://doi.org/10.5140/JASS.2024.41.3.139).

| Rod grid | Padding | Mean apparent permeability | m²-turn | H |
|---|---:|---:|---:|---:|
| 4 × 4 × 51 | 0 | 302.65 | 128.92 | 11.555 |
| 8 × 8 × 81 | 4 | 287.12 | 126.74 | 11.382 |
| 12 × 12 × 129 | 6 | 283.91 | 126.18 | 11.342 |

Wire geometry gives 525.9 Ω versus 534 Ω measured. The 96 mH in Table 2 is attributed here to the air winding by inference. With the 23.7 kHz air resonance it gives 469.8 pF. Reusing this capacitance gives 2.180 kHz for the rod versus 2.6 kHz measured (−16.2%). Both measured resonances appear in §5.1 beside Fig. 7(a). Another discrepancy appears in Table 4. At 10 Hz, 126.18 m²-turn divided by the air winding's nominal 0.99 m²-turn gives a voltage ratio around 128, compared with the published 661. The paper gives 159 at 100 Hz. A constant permeability cannot reproduce this frequency variation. The rod diameter in §3.2 gives 31.7 mm². The discussion of Fig. 7 interchanges the rod and stacked-core areas relative to their stated dimensions. This model uses the dimensions.

Fig. 4 shows a parallel damping resistor ahead of a gain block, and §3.3 gives its value as 2.4 kΩ. The amplifier has 70 dB gain and a low-pass filter. The authors also tested an oppositely wound 3 Ω feedback coil at the end of the rod. They selected passive damping because the feedback method can cause a secondary resonance and needs an additional harness. Fig. 4 and the text give neither a part number nor an amplifier input-current noise spectrum. We therefore use an explicitly assumed OPA211, with 2 nV/√Hz and 3.2 pA/√Hz at 10 Hz and 1.1 nV/√Hz and 1.7 pA/√Hz at 1 kHz. The example uses the latter pair from 100 Hz up. The transfer and uncorrelated input noises are evaluated at the same preamplifier input node, so the common subsequent gain cancels in field units. [Kang et al., §§3.3–5.2 and Figs. 4, 6–9](https://www.janss.kr/archive/view_article?pid=jass-41-3-139). [TI OPA211 data sheet](https://www.ti.com/lit/ds/symlink/opa211.pdf).

| Frequency | Calculated pT/√Hz | Measured rod NEMI, pT/√Hz |
|---:|---:|---:|
| 10 Hz | 0.66905 | 0.20 |
| 100 Hz | 0.28568 | 0.014 ± 0.019 |
| 500 Hz | 0.28219 | 0.013 ± 0.013 |
| 1 kHz | 0.28208 | 0.014 ± 0.014 |
| 10 kHz | 0.28206 | 0.015 ± 0.015 |
| 20 kHz | 0.28210 | 0.019 |

Table 6 and Fig. 9 give input field amplitude spectral density. The four spreads describe measurements within ±50 Hz of each listed frequency. The 1 kHz result is **20.1 times the central value**. Using measured winding resistance or half the capacitance changes less than 0.001 pT/√Hz. Removing the damping resistor gives 0.1529. Suppressing both amplifier noise sources while keeping the physical resistor gives 0.2335. Removing both resistor and amplifier noise leaves winding Johnson noise of 0.00368. The passive-load thermal contribution with the computed inductance and area already exceeds the measurement. The preamplifier's unknown current noise alone cannot account for the discrepancy. The instrument's absolute transfer calibration, effective winding area and frequency-dependent permeability remain unresolved. [Kang et al., Table 6](https://doi.org/10.5140/JASS.2024.41.3.139).


## Two search coils with flux feedback

Run `python examples/measured_search_coils.py --device cpu`. The main winding sees the applied field and the secondary field. Its flat voltage amplifier drives an opposing secondary through a resistor. The field calculation supplies the two effective areas and the self and mutual inductances. The AC study includes thermal noise of both winding circuits and the load, and input voltage and current noise. An independent solution of the four circuit equations agrees with the study for complex gain and noise from 30 Hz to 30 kHz in a synthetic test.

With $s=j2\pi f$, define $Z_i=R_i+sL_i$, $q=sM/Z_2$, $Z=Z_1-q sM$, $Y=1/R_{load}+sC$, and $P=1+ZY$. For effective area-turns $A_1,A_2$ and flat gain $G$, the output per tesla is $G s(A_1-qA_2)/(P+Gq)$. Independent input-noise powers give the equivalent field density squared

$$
S_B = \frac{4 k_B T (R_1+|q|^2 R_2) + |Z|^2(4 k_B T/R_{load}+i_n^2) + |P|^2 e_n^2}{|s(A_1-q A_2)|^2}.
$$

| Input | Solar Orbiter single-band LF Y/Z | MAGIC2 laboratory head |
|---|---|---|
| Core length, shaft and end diameter | 100, 5, 16 mm, Jannet Table 2 | 120, 4, 14 mm, Coillot Table 2 |
| Material, low-frequency relative permeability | 3C95, §4.2. Assumed same initial permeability as the laboratory material | 3C95, 2301 from measured susceptibility fit, Table 1 and Fig. 6 |
| Core-end profile | Assumed 2 mm discs at the ends of the stated length, Fig. 5a omits thickness | Same approximation for Fig. 7’s flared ends |
| Winding length, layers, turns | 79 mm, 16 × (831 main + 9 return), Table 2 | 100 mm, 4 layers and 2350 turns, Table 2 |
| Wire and insulation | 80 µm copper, 95 µm insulated, 45 µm Kapton, 3.401 Ω/m, Table 2 | 120 µm copper, 25 µm insulation, Table 2. Assumed 145 µm radial pitch. Copper 1.7 × 10⁻⁸ Ω m at 300 K, §5.2 |
| Capacitance | Eq. 8 with effective dielectric constant 3.4, §4.2 | 150 pF, §5.2 calculation |
| Secondary | 29 turns, §4.1. The nine return turns belong to each primary layer | 24 turns, Table 2 |
| Secondary placement, series R | Assumed outer single layer over main winding span, 15 kΩ feedback resistor, §4.3 | Same placement assumption, 10 kΩ, Table 2 |
| Gain, post-filter | 50 dB first stage, 30 dB assumed flat in the comparison band, §4.3 | 50.7 dB, Table 2 |
| Input voltage and current noise | Unreported. Set to zero for a resistor-noise floor | 3.3 nV/√Hz and 20 fA/√Hz, Table 2, taken as white. §3 gives the current noise as an upper bound. The measured input noise in Fig. 5 is not white: it falls from about 6 nV/√Hz at 1.5 kHz to 3 nV/√Hz above 10 kHz |
| Termination, temperature, numerical approximation | Assumed high input impedance (10²⁰ Ω) and 300 K for room-temperature calibration, ideal drive, negligible secondary copper compared with series resistor. 32 representative primary turns | Same input and drive assumptions, 300 K, 25 representative primary turns |

The shaft and each end piece share a fitted interface. Each representative turn has 24 segments and carries an integer number of physical turns. Changing from four to six radial subdivisions per shaft radius changes flight L from 11.123 to 11.097 H and laboratory L from 0.29779 to 0.29713 H. With four subdivisions, doubling end thickness gives 11.561 H and 0.30800 H respectively. The flight winding links 60.60 m²-turn, giving an effective permeability of 229.6 when normalized by shaft area and turns. Removing only the flight end collectors on the same grid gives a wound-area ratio of 1.5012, against the factor 1.5 from the authors’ design calculation in §4.2. Their quoted factor has only two significant digits. Neither paper supplies an independent measurement of absolute apparent permeability. [Jannet et al. (2021), §§4–5, Tables 2–3 and Figs. 5, 9–10](https://doi.org/10.1029/2020JA028543). [Coillot et al. (2015), §§4–5, Tables 1–2 and Figs. 6–7, 10](https://doi.org/10.5194/jsss-4-229-2015).

| Quantity | Source | Measured or reference | Model | Difference |
|---|---|---:|---:|---:|
| Solar Orbiter primary turns | Jannet et al., Table 3 | 13554 | 13440 | -0.8% |
| Winding outer diameter (mm) | Table 3 | 9.9 | 9.48 | -4.2% |
| Winding R (Ω) | Table 3 | 1107 | 1033.4 | -6.6% |
| Winding L (H) | Table 3 | 10.95 | 11.097 | +1.3% |
| Winding C (pF) | Table 3 | 48 | 52.388 | +9.1% |
| Unloaded LC frequency (Hz) | Derived from Table 3 measured L and C | 6942 | 6601 | -4.9% |
| Solar Orbiter winding-apparent permeability | Jannet et al., §4, no absolute value reported | — | 229.6 | — |
| Solar Orbiter principal resonance (kHz) | §4.2 text estimate; direct unloaded sweep absent | near 1 | 6.60 unloaded | approximately 6.6× |
| Solar Orbiter apparent-permeability increase from end collectors | Jannet et al., §4.2, calculation | 1.5 | 1.5012 | +0.08% |
| Solar Orbiter first-stage gain in the flat band (dBV/nT) | Jannet et al., §4.3, stated design value | -27 | -28.31 | -1.31 dB |
| Solar Orbiter gain at 100 Hz (dBV/nT) | Jannet et al., Fig. 9 blue | -7.4 | -8.792 | -1.39 dB |
| Solar Orbiter gain at 500 Hz (dBV/nT) | Jannet et al., Fig. 9 blue | 2.1 | 0.222 | -1.88 dB |
| Solar Orbiter gain at 1000 Hz (dBV/nT) | Jannet et al., Fig. 9 blue | 2.9 | 1.288 | -1.61 dB |
| Solar Orbiter gain at 2000 Hz (dBV/nT) | Jannet et al., Fig. 9 blue | 3.1 | 1.601 | -1.50 dB |
| Solar Orbiter thermal floor at 500 Hz (fT/√Hz) | Fig. 10 blue, measured total | 23 | 21.738 | -5.5% |
| Solar Orbiter thermal floor at 1000 Hz (fT/√Hz) | Fig. 10 blue, measured total | 14 | 10.875 | -22.3% |
| Solar Orbiter thermal floor at 2000 Hz (fT/√Hz) | Fig. 10 blue, measured total | 9.5 | 5.449 | -42.6% |
| Solar Orbiter thermal floor at the stated 2 kHz optimum (fT/√Hz) | Jannet et al., §5, measured total | 8 | 5.449 | −31.9% |
| MAGIC2 R (Ω) | Coillot et al., §5.2 estimate | 48 | 50.825 | +5.9% |
| MAGIC2 L (H) | §5.2 estimate | 0.306 | 0.29713 | -2.9% |
| MAGIC2 unloaded LC frequency (kHz) | From §5.2 estimated L and C; no measured sweep | 23.49 | 23.84 | +1.5% |
| MAGIC2 M (mH) | §5.2 estimate | 3 | 2.9952 | -0.2% |
| MAGIC2 apparent permeability | §5.2 estimate | 420 | 376.11 | -10.4% |
| MAGIC2 total at 1500 Hz (fT/√Hz) | Coillot et al., Fig. 10, without sensor electrostatic shield | 39 | 32.607 | -16.4% |
| MAGIC2 total at 5000 Hz (fT/√Hz) | Coillot et al., Fig. 10, without sensor electrostatic shield | 12.1 | 9.438 | -22.0% |
| MAGIC2 total at 10000 Hz (fT/√Hz) | Coillot et al., Fig. 10, without sensor electrostatic shield | 7.2 | 4.162 | -42.2% |
| MAGIC2 total at 20000 Hz (fT/√Hz) | Coillot et al., Fig. 10, without sensor electrostatic shield | 4.8 | 1.153 | -76.0% |
| MAGIC2 total at 30000 Hz (fT/√Hz) | Coillot et al., Fig. 10, without sensor electrostatic shield | 4.2 | 1.202 | -71.4% |

Gain differences are in dB. Noise readings use the median blue trace in a narrow logarithmic frequency bin. Allow about 0.5 dB on gain and 0.1 decade on noise for trace width and scatter. Jannet et al. also describe a minimum of 8 fT/√Hz near 2 kHz, which is also the instrument's requirement. Their Table 3 values are averages over ten antennas. The same table gives the authors' own expected values: 13,500 turns, 11.15 H, 1124 Ω, 52 pF and 9.5 mm. Its measured L and C imply 6.94 kHz, while the text describes the principal resonance as near 1 kHz. An unloaded frequency sweep is unavailable. The predicted MAGIC2 unloaded frequency is 23.84 kHz, versus 23.49 kHz derived from the paper’s estimated L and C.

In the flat band the gain is the feedback resistance times the ratio of primary area-turns to mutual inductance, which depends only on where the 29 secondary turns sit. The paper's Eq. 3 writes it as $R_{fb}\,l/(\mu_0 N_2 \lambda)$ with an unstated correction λ for the winding length. With λ = 1 and the 100 mm core it gives −27.71 dBV/nT at the first stage. The model gives −28.31, the text states −27, and Fig. 9 less the 30 dB second stage reads −26.9. The measured gain is therefore 1.4 to 1.9 dB above the model at the four frequencies and 0.8 dB above the paper's formula in the flat band. A second stage about 1.5 dB above its nominal 30 dB would account for all four. A secondary coupled more weakly than the assumed full-length layer would raise the flat band only and leave the 100 Hz point 1.3 dB low. The paper fixes neither.

Substituting the measured flight primary RLC at fixed coupling coefficient changes the 2 kHz gain from 1.601 to 1.656 dBV/nT (+0.055 dB). Doubling the primary series resistance raises its winding-noise floor from 5.45 to 7.70 fT/√Hz. The source does not give the JFET pair’s noise or the second-stage filter poles. For MAGIC2, doubling the winding’s AC resistance raises the 20 kHz prediction from 1.15 to 1.33 fT/√Hz. Substituting the authors’ own lumped estimates gives 1.00 fT/√Hz. The measured spectrum stays above all three predictions near the minimum.

The paper's own noise model can be evaluated from its Eqs. 24–32 and lumped values. With a real permeability it gives 29.14, 8.41, 3.67, 0.87 and 1.02 fT/√Hz at the five frequencies. The package with the same values gives 29.14, 8.42, 3.70, 1.00 and 1.13. The two agree to 1% up to 10 kHz. They differ near the minimum mainly in the amplifier's input current noise: Eq. 30 uses the closed-loop impedance of Eq. 31, which divides the contribution by the loop gain, while the circuit equations pass it through the coil impedance like any other series voltage. The model curve plotted in the paper's Fig. 10 reads about 30.7, 9.4, 4.4, 1.8 and 1.5 fT/√Hz, above its printed equations near the minimum.

The measurement lies above every one of these models from 10 kHz upward. The authors state it themselves: computed below 2 fT/√Hz against about 4 measured at 20 and 30 kHz, with the core's magnetic loss too weak to explain it and an increase of the winding's AC resistance suspected (§5.2 and §6). The comparison above 10 kHz is therefore an open discrepancy of the published device and not a test of this model.

Below 10 kHz the prediction is the amplifier's voltage noise, 31.4 of the 32.6 fT/√Hz at 1.5 kHz. With the input noise read from the paper's Fig. 5 (about 5.9, 4.3 and 3.45 nV/√Hz at 1.5, 5 and 10 kHz) the geometric model gives 56.8, 12.1 and 4.33 fT/√Hz and the paper's lumped values 50.8, 10.8 and 3.85, against 39, 12.1 and 7.2 measured. At 5 kHz that agrees within 11%. At 1.5 kHz the measured field noise is below what the amplifier noise of Fig. 5 allows with the stated area-turns, so the two published curves are not mutually consistent there.

## Resonant beam

Run `python examples/resonant_magnetometer.py --device cpu`. The `lorentz` block in `am.rom` accepts an oriented current path, field direction, **peak** sinusoidal current, Q, temperature and three pickup terminal indices. The solver integrates φᵢ·(dℓ × B̂) over each mass-normalized mode and sums the complex capacitance responses. Independent one-sided thermal force powers are 4kBTωᵢ/Q. For input field noise, the reference carrier force uses Ipeak/√2. Capacitance per tesla uses the peak amplitudes. The voltage comparison uses one modulation sideband in RMS volts per peak tesla.

Thompson and Horsley's Eq. 2 multiplies the quoted current by cos(ωt), which motivates the peak-current reading. They give 1,120 µm central beam length, 870 µm effective current length, 300 µm end guides, 6.8 µg structure mass, 32 capacitors per side, 400 µm overlap, 10 and 29 µm gaps, 48.8 measured Q and 17.2 pF inferred parasitic. The 10 µm silicon thickness is an assumption. Four equivalent straight guides replace the folded suspensions, with a 378 µm effective length for the series compliance. A representative plate field is repeated 32 times. [Thompson and Horsley (2009), Table I and §§III.A–D](https://warwick.ac.uk/fac/sci/eng/research/grouplist/sensorsanddevices/mbl/database/ieeesensors09/PDFs/Papers/227_6028.pdf).

| Observable | Folded-guide approximation | Paper |
|---|---:|---:|
| In-plane resonance | 8,883 Hz | 8,468 Hz measured (+4.90%) |
| Capacitance per side | 226.3 fF | 150 fF nominal (+50.8%) |
| Sideband at 1.3 mA | 15.27 mV/T | 9.68 mV/T measured (+57.7%) |
| Sideband at 2.6 mA | 50.90 mV/T | 31.4 mV/T measured (+62.1%) |
| Brownian field at 2.6 mA | 223.0 nT/√Hz | 155 nT/√Hz authors' calculation |
| Measured electrical field noise | — | 3.18 and 1.01 µT/√Hz at low and high current |

Treating the quoted current as RMS would recover 157.7 nT/√Hz. The source estimate uses the same Q, mass, current and length. It provides a convention check. At high current the modeled differential capacitance slope is 200.7 fF/T. Using the nominal capacitance and both finger gaps gives dCdiff/dx = 2Cside(1/g₁−1/g₂). With QIpeakℓ/k and the source's k = 19.5 N/m, this yields 111.3 fF/T and 28.34 mV/T (−9.7%). The corresponding low-current estimate is 8.50 mV/T (−12.2%). This points to the representative capacitor and mechanical compliance as a significant part of the overprediction.

The AC experiment drove the flexure at 8,459 Hz. With the vibrometer run's 8,468 Hz and Q of 48.8 that drive gives a 0.996 amplitude factor. The AC experiment's own fit gave a natural frequency of 8,478 Hz, which gives 0.979. The same drive on the model's 8,883 Hz mode gives only 10.96 mV/T at high current. Straight 300 µm guides give 12.62 kHz and 25.26 mV/T on resonance. The high-bias model assumes the mover changes from −5 to −10 V relative to a +2.5 V pickup. Reading the high mover bias as +10 V gives a 7.5 V difference and 30.54 mV/T. That ambiguity, parasitics and folded-guide geometry prevent unique attribution of the measured voltage difference.
