# Four thermopiles looking at the Earth's limb

Run `python examples/four_detector_horizon.py --device cpu` with the circuits extra. One static head estimates angular displacement in its viewing plane. The spacecraft MAI-SES uses four thermopiles to view Earth, space and the limb. Two orthogonal heads give its body-frame nadir vector. The channel offsets, optics and calibration below describe the example. [Maryland Aerospace, *MAI-SES Static Earth Sensor Product Specification*](https://web.archive.org/web/20231203014742/https://www.cubesatshop.com/wp-content/uploads/2016/06/MAI-SES-Specifications-20150928.pdf).

## Radiance at the detector

| Input | Value and origin |
|---|---|
| Atmosphere | Graph readings from the 1962 standard, 60° N arctic summer and cold arctic winter profiles, integrated over 14.0–16.3 µm. These are computed reference atmospheres. [Jalink, Davis and Dodgen (1972), NASA TN D-6616, Fig. 5](https://ntrs.nasa.gov/api/citations/19720009937/downloads/19720009937.pdf#page=13) |
| Window | Transmission sampled from the published 14.0–16.5 µm coated germanium bandpass curve. The calculation uses 14.0–16.25 µm within the atmospheric band. The first sample, 51% at 14.0 µm, lies on the rising edge, where the chart can also be read as 42%; that reading lowers the band efficiency from 7.98% to 7.95% and changes no angle result by more than 0.0001°. [Jenoptik, *Featured Optic Products*, p. 91](https://www.netetrade.com/media/jenoptik/files/3b83f5fd-7c83-4c53-a317-24d60451d0b4.pdf#page=96) |
| Lens and detector | Uncoated ZnSe, 25.4 mm nominal focal length, 12.7 mm diameter and 90% clear aperture. With the 1.2 mm active detector diameter, the full circular field is 2 atan(0.6/25.4) = 2.706°. The entrance pupil is 11.43 mm. [Edmund Optics, drawing 39-524](https://www.edmundoptics.com/ViewDocument/prnt_39524.pdf) |
| Absorber | The model membrane has 0.4 µm nitride over 1.6 µm oxide in vacuum. Independent local cubic fits to the 300 K complex permittivities in Table 1 supply the film indices. These measured films serve as proxies for the deposited detector films. [Cataldo and Wollack (2020), *Far-Infrared Dielectric Functions*, NASA/TM-20205007162](https://ntrs.nasa.gov/citations/20205007162) |
| Thermal and electrical response | The radial 90-pair detector at 1 kPa supplies 14.724 V/W with gray absorptance 0.8. Dividing by 0.8 gives the response per absorbed watt. The thermal boundary retains its broadband emissivity. [Detector equations and measurements](thermopile.md) |

The NASA dielectric report identifies a joint university and government manuscript and specifies government-purpose reproduction rights. The example contains independently fitted coefficients derived from reported measurements. Maximum absolute fit residuals for the real and imaginary permittivity are 0.008 and 0.030 for nitride, 0.010 and 0.006 for oxide. The fits are local to this band. The package material library requires no additional optical table.

The package computes absorptance from the complex indices at each wavelength. It gives 0.163, 0.165 and 0.208 at 14, 15 and 16.25 µm. A 220 K Planck shape apportions the published band-integrated radiance over wavelength. With the measured window and first-pass lens Fresnel transmission (assumed index 2.4), 7.98% of the reference band reaches the membrane as absorbed power. Lens dispersion, absorption, aberrations, filter-angle shift and stray light are omitted.

For a ray at angle θ from nadir, tangent height is (R+h)sinθ−R, with spherical radius R = 6371 km and observer altitude h. The Rust cone integral averages the tabulated radiance with uniform solid-angle weights. A ray pointing away sees dark space. For tangent heights below the lowest sample the Earth reference holds its deep-atmosphere radiance. Channel power is this average times the pupil area, field solid angle and spectral efficiency. The detector calculation treats it as uniformly distributed heat across the membrane.

## Attitude and detector noise

For each orbit altitude the nominal mounting cant places a 35 km tangent at field centre. Earth and space reference channels point −7° and +7° from that direction. The two limb channels point −0.35° and +0.35°. In each case the true angular displacement is +0.25°. A lookup computed with the standard atmosphere inverts the normalized signal [(V₁ + V₂)/2 − Vspace]/[VEarth − Vspace]. The same calibration serves both seasonal profiles at that altitude. At 600 km in the standard atmosphere the four voltages are 1.3940, 0, 0.8277 and 0.3814 µV.

Each channel adds independent voltage noise. A one-second mean integrates the one-sided Johnson spectrum over 0.5 Hz equivalent bandwidth. Each thermal mode contributes its equilibrium variance times 2(x − 1 + exp(−x))/x² with x equal to averaging time times modal decay rate. The resulting noise is 28.48 nV rms per channel. Each row uses 2048 seeded samples. Bias is the noiseless retrieval error and SD and RMS include all four noisy channels.

| Altitude | Atmosphere | Bias (°) | SD (°) | RMS error (°) |
|---:|---|---:|---:|---:|
| 400 km | Standard | 0 | 0.0455 | 0.0455 |
| | Arctic summer | −0.0575 | 0.0345 | 0.0685 |
| | Cold arctic winter | +0.0842 | 0.0572 | 0.0998 |
| 600 km | Standard | 0 | 0.0453 | 0.0454 |
| | Arctic summer | −0.0457 | 0.0345 | 0.0586 |
| | Cold arctic winter | +0.0673 | 0.0570 | 0.0865 |
| 800 km | Standard | 0 | 0.0453 | 0.0454 |
| | Arctic summer | −0.0390 | 0.0345 | 0.0533 |
| | Cold arctic winter | +0.0574 | 0.0570 | 0.0793 |

Keeping both the mount and lookup fixed at 600 km isolates altitude error. With +0.25° true tilt and the standard atmosphere, a 590 km orbit reads 0.1935° low and a 610 km orbit reads 0.1915° high. At 400 and 800 km the signal falls outside that calibration. The seasonal table treats three heads set up for their respective orbits.

The commercial CubeSense Earth infrared camera has published accuracy of 1°. This model predicts **0.045–0.100° one-axis RMS** with known altitude, an altitude-specific mounting cant, matched detectors and three smooth atmospheres. The commercial accuracy covers a different instrument and error definition. Cloud and weather variability, Earth oblateness, instrument alignment, thermal drift, radiometric mismatch, dynamic lag and readout amplifier noise would enter an instrument-level accuracy budget. [NASA, *State-of-the-Art Small Spacecraft Technology*, Table 5-8](https://www.nasa.gov/smallsat-institute/sst-soa/guidance-navigation-and-control/).
