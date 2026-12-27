# A vibratory gyroscope from its mask to angular rate

`python examples/gyroscope_readout.py --device cpu` solves the silicon
mass on four L springs, repeats the reduction with a fabrication error,
then runs the readout. Add `--plot gyro.svg` for the turn-on and Allan
curves. The carrier circuit uses electronsim. For the long noise record
install the [revision with transient noise](resonator-losses.md#noise-seen-by-the-circuit).

![Demodulated rate during oscillator startup and the overlapping Allan deviation](../img/gyroscope_allan.svg)

The 300 µm mass is 25 µm thick, with 2 µm side gaps. Each side facing an
electrode has a squeeze film, and the underside shears gas over a wall
4 µm away. The package pressure is 1 kPa. Material loss tangent 0.001 and
a scalar stiffness slope −60 ppm/K are assumed. Thermoelastic loss comes
from the modal strain field. The model terminates at fixed anchors.

## Cross coupling and rate

The imperfect mask narrows one 3 µm spring by 0.3 µm and opens the positive
sense gap by 15 nm. Its two in-plane frequencies separate by 1694.6 Hz and
the sense capacitances differ by 0.239 fF. The fairly large mask error
makes the distinction between structural and electrical cross coupling
measurable.

Give `am.rom` a `planar` pickup region on the mass. The two columns of H
hold the average x and y displacements there for the first two mass-normalized
modes Φ. The full fields ΦH⁻¹ give unit translations at the pickup. Projecting
the assembled stiffness and mass operators onto those fields gives K and M
in N/m and kg. The zero-rate force proportional to drive displacement is
`(Kyx − ω² Myx) x`, including the bias softening of the retained modes.
The Coriolis force per unit rate is `2iω Gyx x`. Their ratio gives the
quadrature-equivalent rate. This projection needs two independent translations.

| Quantity at 25 °C | Circuit | Independent reference |
|---|---:|---:|
| Perfect scale factor, V/(rad/s) | 9.7448e−6 | 9.7448e−6 |
| Perfect Brownian rate density, rad/s/√Hz | 0.0012427 | 0.0012427 |
| Imperfect quadrature, rad/s | −2354.13 | −2354.25 |
| Imperfect in-phase offset, °/s | 56.86 | |
| Structural cross stiffness, N/m | | 3.77765 |

With the drive regulated to peak displacement X the ideal sense response is
`2 g ω X / (ωs² − ω² + iω bs)` times the modal-coordinate conversion and
the differential charge-amplifier gain. For unit modal mass the single-sided
demodulated Brownian rate density is `sqrt(8 kB T bs)/(2 |g| |vdrive|)`,
where vdrive is the modal velocity amplitude. For the imperfect mask the
frozen-carrier noise budget gives 1.407 and 0.679 °/s/√Hz from the modal
resistors and charge amplifiers. The rate density includes both sidebands.

## Drive, detection and tuning

The drive loop feeds back velocity to sustain oscillation. An integral
controller and proportional feedback on the squared displacement and
velocity regulate the swing to 0.1 µm. The feedback pickup is ideal.
A short electrical burst starts the loop. Two charge amplifiers use
0.2 pF feedback capacitors and 10 GΩ discharge resistors. Analog multipliers
mix their differential output with displacement and velocity references,
then two 100 Hz low-pass filters deliver rate and quadrature. The nonlinear
time run sweeps five applied rates from −100 to +100 °/s and reports the
largest interior deviation from the line joining the endpoints. It is 0.444 ppm of full scale. At 1 rad/s the perfect device indicates 1.0007 rad/s with a swing 1.0003 times its set point.

The steady carrier calculations solve the zero phase error and amplitude
conditions of the drive servo. Biasing both sense electrodes changes the
electrostatic curvature. The perfect device closes its split at an additional
25.234 V across the sense gaps. The carrier gain rises by a factor of 380.5,
including the change of sense polarization. The mechanical demodulated
bandwidth falls from 1834 to 19.51 Hz. Bandwidth here is the first upper
−3 dB crossing of the in-phase, two-sideband response at constant swing.
The unmatched response peaks near its frequency split. Including the 100 Hz output filter gives 101.4 Hz before tuning and 18.83 Hz at match.

| Temperature | Scale, V/(rad/s) | Offset with fixed phase, °/s | Offset with tracked phase, °/s |
|---|---:|---:|---:|
| 0 °C | 7.0893e−6 | 34.11 | 56.55 |
| 25 °C | 7.0944e−6 | 56.86 | 56.86 |
| 50 °C | 7.0995e−6 | 79.24 | 57.14 |

The fixed demodulator keeps the phase calibrated at 25 °C. The tracked
case uses ideal knowledge of the complex sensitivity at each temperature.
Thermal mismatch of the package and electrical gain drift would require
their own parameters.

## Noise in time

The 512 s, 128 sample/s record uses an equivalent baseband circuit. Its
independent white sources carry the modal and amplifier noise translated
from the carrier. A matched pair of biased junctions models the output
amplifier's shot and flicker current noise. The assumed flicker coefficient
is 1e−15 with exponent 1, and the noise transimpedance is 2 kΩ. The circuit
includes the output low-pass pole. This approximation covers slow zero-rate
noise and omits drive-loop phase noise and package drift.

`am.inertial.allan_deviation` integrates uniformly sampled rates, then
takes the RMS difference between adjacent cluster averages divided by √2,
at all overlapping positions. The white interval has slope −1/2. Its
coefficient in °/√h is 60 σ(τ)√τ for rates in °/s and τ in seconds. Divide
a flat interval by √(2 ln 2/π) to infer flicker bias instability. The
example reports a coefficient only when the record contains the relevant
slope. The imperfect device gives 68.78 °/√h and 3412 °/h in this record. Pure white simulated data gave slope −0.5053 against −0.5 and passed
the sampling-error test at every averaging time. The optional test compares
each point with allantools. [IEEE Std 952-2020, Annex C](https://doi.org/10.1109/IEEESTD.2021.9353434).

## Silicon-on-glass device comparison

The Alper, Temiz and Akin (2008) device is built as a two-mode circuit from
the measured 4065 Hz drive frequency and the reported near-match separation
of about 200 Hz at 30 V. The input Q values are 9611 and 7284 at 5 mtorr.
Single-set capacitances are 1.2 and 9.1 pF, and measured gaps are 5.3 and
5.6 µm for drive and sense. We use pF as stated in the text on page 1424.
The measured stiffness at bias is converted to zero-bias stiffness before
applying polarization in the netlist. The model assumes unit angular gain,
50 µm drive-comb overlap, and 25% of the 4.6 × 4.2 mm footprint moving in
the 100 µm layer. The 10 µm drive swing is the paper's design example.
We use the paper's illustrative 1 MΩ and 100 fF preamp and unity downstream
gain. No output measurement sets a model parameter.
[Alper, Temiz and Akin, *A Compact Angular Rate Sensor System Using a Fully Decoupled Silicon-on-Glass MEMS Gyroscope*, Table II and section IV](https://doi.org/10.1109/JMEMS.2008.2007274).

| Quantity | Circuit | Published |
|---|---:|---:|
| Raw RMS sensitivity, µV/(°/s) | 238.69 | 224 |
| Output scale, mV/(°/s) | 0.338 | 22.2 |
| Angle random walk, °/√h | 0.0323 | <0.115 |
| Bias instability, °/h | 1.15 | 14.3 |

The raw sensitivity is 6.56% high. The post-demodulation scale is 98.5% low
with the assumed unity gain. The calculated ARW is below the published upper
bound. The instability is 92% low. The paper does not specify flicker
parameters for its gain stages, and the model omits phase wander, stress
drift and package temperature fluctuations.

## Whole-angle fused-silica gyroscope

Woo et al. measured a wineglass mode pair at 10.454 and 10.464 kHz and a standing-wave angle of about 0.27 rad per radian of turntable rotation. The sixteen-electrode birdbath device gives a scale factor in physical angle units, allowing a comparison independent of a downstream amplifier gain. The rate-table test used less than 1 mTorr at room temperature. [Woo, Cho, Boyd and Najafi, 2014, *Whole-angle-mode micromachined fused-silica birdbath resonator gyroscope*, Figs. 3, 5–7](https://engineering.purdue.edu/oxidemems/conferences/mems2014/PDFs/Papers/006_0714.pdf).

Run `python examples/measured_birdbath_gyroscope.py --device cpu` with the circuits extra. The companion fabrication report gives a 2.5 mm rim radius, 0.5 mm anchor radius and 1.55 mm depth. Its finite-element model assumes a wall of 70 µm at the rim, decreasing by 0.038 µm per µm of depth; the report does not say whether its unit, measured at 10.465 and 10.479 kHz, is the one Woo measured. The example uses that law along a semi-elliptical meridian clamped at the anchor. With the same radii, depth, rim thickness and taper the report's own model gives 12.6 kHz and an angular gain of 0.25 (its Table I), so the 10.77 kHz below comes from this example's meridian and clamp, which the report does not give. Room-temperature fused silica has modulus 72 GPa, Poisson ratio 0.16 and density 2200 kg/m³. [Cho et al., 2013, *A high-Q birdbath resonator gyroscope*, Table I](https://engineering.purdue.edu/oxidemems/conferences/transducers2013/PDFs/Papers/465_0115.pdf). [Heraeus, *Fused Quartz and Fused Silica for Optical Applications*, mechanical property measurements](https://web.archive.org/web/20240903051319/https://www.heraeus-conamic.com/media/Media/Documents/Products_and_Solutions/OPT/EN/Data_and_Properties_Optics_fused_silica_EN.pdf).

The elastic calculation uses biquadratic solids in the meridional section. The radial, tangential and axial displacements vary around the rim as U cos(2φ), V sin(2φ) and W cos(2φ). Projecting the Coriolis acceleration onto the orthogonal mode gives the standing-wave scale factor |∫ρUV dV| / ∫ρ(U² + V² + W²) dV. The readout integrates each electrode's changing gap over its angular span and recovers half the phase of the second spatial harmonic. The sixteen sectors are evenly spaced, have a measured mean gap of 13.2 µm and an estimated 17° active arc from Fig. 3. The common charge gain cancels in the angle measurement.

| Quantity | Measured | Computed | Deviation |
|---|---:|---:|---:|
| Centre frequency of the pair | 10.459 kHz | 10.769 kHz | +2.96% |
| Standing-wave angle per body angle | ≈0.27 rad/rad | 0.2558 rad/rad | −5.26% |

The host study `am.harmonic_shell` assembles consistent mass and elastic energy of quadratic solids for a specified circumferential harmonic. Its signed gain is (2/n)∫ρUV / ∫ρ(U²+V²+W²). A negative gain means the pattern lags the rotating body. The study returns the lowest pair of the harmonic. For a ring whose section is square, or wider along the radius than along the axis, that pair bends out of the plane and its gain is zero; check the gain, or the section, before using the pair as a gyroscope mode. The turntable table uses its magnitude. At a free wall the first variation of the eigenvalue is the surface integral of the boundary displacement times (ε:C:ε − ω²ρ|u|²) for unit modal mass. A fractional thickness error e cos(2nφ) shifts the two standing waves oppositely. The model gives an 8.22 Hz split for an assumed e = 0.001. Woo measured 10 Hz. This assumed error is a sensitivity calculation and the measured split does not determine its amplitude.

Sixteen parallel-plate sector pickups supply jωVbias ΔC to separate charge amplifiers in electronsim. At 10° body rotation the highest in-phase sector signal is 12.88 µV. The calculation samples a prescribed rim oscillation. It omits the sustaining drive and the evolution of the free pattern under split and damping.

| Input | Origin | One change and its effect |
|---|---|---|
| Sixteen electrodes, 13.2 µm average gap, pair frequencies and turntable gain | Woo, MEMS 2014 | Gap sets signal amplitude. Common gain cancels in angle |
| 2.5 and 0.5 mm radii, 1.55 mm depth, rim thickness 70 µm | Cho, companion unit | Geometry inputs |
| Wall taper 0.038 | Estimate from Cho's model for a different unit | 0.030 to 0.040 gives 11.700 to 10.591 kHz and gain 0.2509 to 0.2572. A uniform wall gives 17.685 kHz |
| Semi-elliptical profile, rigid clamp | Estimates | Depth proportional to sin(θ) raised to 0.85 or 1.15 gives 10.934 or 10.558 kHz. Extending the clamp by two meridian stations changes 10.76864 to 10.76907 kHz |
| Silica elastic modulus, density, Poisson ratio | Heraeus material reference above | Room-temperature isotropic solid |
| 17° active arc | Estimate from Fig. 3 | 14° to 20° gives 10.66 to 15.07 µV. Recovered angle stays at 2.558° |
| 1 V bias, 1 nm rim amplitude, 70 µm effective pickup height | Readout assumptions | Taking 0.5–2 V or 0.5–2 nm produces 6.44–25.76 µV. Heights of 35–105 µm give 6.44–19.32 µV |
| 0.2 pF and 1 GΩ feedback, amplifier gain 10⁶ | Circuit assumptions | 0.1–0.4 pF gives 25.34–6.47 µV. A 0.5–2 GΩ bleed gives 12.67–12.93 µV. Gain 10⁴–10⁶ gives 12.8776–12.8789 µV. All these common changes preserve the recovered 2.558° angle |
| Fourth-harmonic wall error | Assumed, zero to 0.1% | Split increases from zero to 8.22 Hz to first order. Axisymmetric meridian refinement from 24 to 48 elements gives 10.815 to 10.751 kHz |

For an independent test the thin free ring gives the Bryan lag magnitude 2/(n²+1) (G. H. Bryan, 1890, *On the beats in the vibrations of a revolving cylinder or bell*, Proc. Cambridge Philos. Soc. 7, 101). The thin hemisphere uses a published shell-theory frequency and signed precession factor. The reference scales linearly with thickness in the thin limit. At the publication's full 0.7 mm thickness a free shell with the same radii gives 8.185 kHz versus the paper's shell-theory value of 9.197 kHz (−11.0%). The theory suppresses membrane strain. A three-dimensional solid model of the same free hemisphere in an independent finite-element code (quadratic tetrahedra) gives 8.210, 8.198 and 8.183 kHz on three successively finer meshes, so at this wall thickness the difference belongs to the thin-shell formula. The paper also reports 9.195 kHz from its own finite-element model, which has a stem and fillets; that figure is not reproduced here. Reducing only the wall to 20 µm gives 259.74 Hz versus 262.77 Hz from the thin-wall scaling. [Wei et al. (2019), *The Synthesis Model of Flat-Electrode Hemispherical Resonator Gyro*, Eqs. 31–32 and Table 1](https://doi.org/10.3390/s19071690).

The inextensional ring test uses radial and tangential amplitudes in the ratio 1 to −1/n. [Ma et al. (2021), *Effects of Structural Dimension Variation on the Vibration of MEMS Ring-Based Gyroscopes*, Eq. 2](https://doi.org/10.3390/mi12121483).

## Spacecraft gyro performance budget

`python examples/spacecraft_gyro_budget.py --device cpu` compares nominal specifications of a packaged STIM210 with the four project requirements. Its 0.15 °/√h random walk exceeds the 0.1 target by 50%. The specified bias instability is 0.3 °/h against 10, bandwidth 262 Hz against 50 and full scale ±400 °/s against ±300. A white rate record with the stated random walk gives 0.1524 °/√h using the package's overlapping Allan estimator. These are vendor specifications and an estimator check. No fabrication yield follows from them. [Sensonor (2019), *STIM210*, TS1545 rev. 19, performance table](https://satcatalog.s3.amazonaws.com/components/328/SatCatalog_-_Sensonor_AS_-_STIM210_-_Datasheet.pdf).
