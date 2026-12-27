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
