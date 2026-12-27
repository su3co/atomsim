# Three-axis satellite head

`python examples/satellite_magnetometer.py --device cpu` designs a flipped AMR head for ±60 µT per axis, less than 1 nT/√Hz at 1 Hz, less than 1° axis error and 150 mW input. Each equivalent arm uses four of the Part D strip groups in a two-series, two-parallel connection. This preserves the bridge resistance and quadruples the conducting volume. Each axis samples the projected longitudinal and transverse fields in both magnetization states. The digital readout uses their half-difference. The field solver carries cross-field nonlinearity into the calibration.

| Design prediction | Result |
|---|---|
| All eight combinations of ±60 µT, tested at −40, +20 and +85 °C | ADC codes 15550–49950 of 0–65535 |
| Largest imposed mounting departure from orthogonality | 0.431° |
| Sensitivity shift at 30 µT with 60 µT longitudinal cross-field after flipping | +83.2 ppm |
| Input noise density across axes, cold / room / hot | 0.559–0.560 / 0.617 / 0.685 nT/√Hz |
| Scale range, cold / room / hot | 21.37–21.68 / 20.68–20.87 / 19.94–19.99 mV/µT |
| Zero-field offsets at −40 °C → +85 °C | x +1.76 → +2.26, y −1.32 → −1.695, z +0.40 → +1.025 mV |
| Cold input power | 146.0 mW at assumed 90% conversion efficiency |

A TI ADS8866 per axis uses a 5 V reference and a 2.5 V midpoint. The published 93 dB SNR gives a total per-conversion RMS noise estimate, including quantization. The noise budget converts this to a one-sided white density at a conservative 400 independent output samples/s. The room-temperature code width is about 3.7 nT. The calculation includes the bridge Johnson and Hooge terms and assumes 3 nV/√Hz input-referred amplifier noise. Transition noise, magnetic domain noise, radiation effects and temperature qualification require hardware characterization. [TI ADS8866 specifications](https://www.ti.com/product/ADS8866).

The nominal gains are 1800, 1806 and 1790. Assumed net gain coefficients are −600, −650 and −550 ppm/K, residual offset drifts are +4, −3 and +5 µV/K, and arm TCR is +2500 ppm/K. Power allocations are 51.90 mW for the cold bridges, 38.4 mW for twelve 2 Ω reset straps at ±1 A for 2 µs twice per pair, 24 mW for the analogue front ends, 2.1 mW for three converters and 15 mW for control and reference. Supply margin to the target is 4.0 mW. Strap settling and amplifier recovery are assumptions.

## Calibration and orbital estimates

The example uses SciPy least squares on 200 known field vectors over a 50 µT sphere. The 12 fitted values are three scales (V/µT), six direction angles (degrees, cyclic coordinates per axis) and three offsets (V). At 20 °C they are (0.02079803, 0.02086757, 0.02068255), (+0.24998, −0.12001, −0.32036, +0.17989, +0.21002, +0.13997), and (+0.00200117, −0.00149924, +0.00069960). A spherical magnitude-only fit would lose absolute orientation. This fit uses the known vectors.

Five hundred independent test directions span 24.77–49.54 µT at 400 km, from the 2025 degree-one IGRF-14 coefficients and inverse-cube radial scaling. This is a dipolar latitude range. Local anomalies and higher harmonics require the full model. At 20 °C the deterministic calibrated vector error is 1.91 nT RMS and maximum direction error is 0.00601°. Using that same calibration at −40 and +85 °C gives 0.191° and 0.221° maxima. Calibrating at each temperature gives 1.84 and 1.96 nT RMS and maxima of 0.00537° and 0.00610°. Noise density is budgeted separately. At the weakest field 0.685 nT per axis adds approximately 0.00224° transverse RMS in a 1 Hz bandwidth. [IGRF-14 coefficients, World Data Center for Geomagnetism, Kyoto](https://wdc.kugi.kyoto-u.ac.jp/igrf/coef/igrf14coeffs.html).

A 5 cm square, 100-turn torquer at 0.8 A has 0.20 A m² moment. Part A gives 318.4 nT at 0.5 m on axis. Keeping the continuously driven field below the quietest axis's 0.559 nT RMS in a 1 Hz bandwidth takes 4.15 m centre-to-centre spacing. This estimate covers the stated air winding and excludes spacecraft remanence.

The NewSpace Systems NMRM-Bn25o485 head first flew on CINEMA. Its manufacturer's specification gives ±60 µT range, less than 1° orthogonality error, less than 8 nT resolution and less than 750 mW. Its 1 Hz noise entry reads “<16 nT rms/Hz”, using the manufacturer's units. The example imposes 0.431° through its input assembly angles. Its calculated code width is about 3.7 nT at room temperature. The 146.0 mW cold estimate sums selected component budgets, whereas the manufacturer specifies a whole-unit limit. The two power figures cover different hardware. The flight unit's acceptance temperatures are −25 to +70 °C. The design calculations extend from −40 to +85 °C. [NewSpace Systems, NMRM-Bn25o485 data sheet, version 10a](https://satcatalog.s3.amazonaws.com/components/116/SatCatalog_-_NewSpace_Systems_-_NMRM-Bn25o485_-_Datasheet.pdf).
