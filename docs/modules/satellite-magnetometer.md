# Three-axis satellite head

`python examples/satellite_magnetometer.py --device cpu` designs a flipped AMR head for ±60 µT per axis, less than 1 nT/√Hz at 1 Hz, less than 1° axis error and 150 mW input. Each equivalent arm uses four of the Part D strip groups in a two-series, two-parallel connection. This preserves the bridge resistance and quadruples the conducting volume. Each axis samples the projected longitudinal and transverse fields in both magnetization states. The digital readout uses their half-difference. The field solver carries cross-field nonlinearity into the calibration.

| Design prediction | Result |
|---|---|
| All eight combinations of ±60 µT, tested at −40, +20 and +85 °C | ADC codes 15680–49821 of 0–65535 |
| Largest physical departure from orthogonality | 0.431° |
| Sensitivity shift at 30 µT with 60 µT longitudinal cross-field after flipping | +83.2 ppm |
| Input noise density across axes, cold / room / hot | 0.640 / 0.692 / 0.755 nT/√Hz |
| Scale range, cold / room / hot | 21.20–21.52 / 20.53–20.71 / 19.79–19.84 mV/µT |
| Zero-field offsets at −40 °C → +85 °C | x +1.76 → +2.26, y −1.32 → −1.695, z +0.40 → +1.025 mV |
| Cold input power | 145.6 mW at assumed 90% conversion efficiency |

A TI ADS8866 per axis uses a 5 V reference and a 2.5 V midpoint. Typical 93 dB SNR gives a total per-conversion RMS noise estimate, including quantization. The noise budget converts this to a one-sided white density at a conservative 400 independent output samples/s. The room-temperature code width is about 3.7 nT. The calculation includes the bridge Johnson and Hooge terms and assumes 3 nV/√Hz input-referred amplifier noise. Transition noise, magnetic domain noise, radiation effects and temperature qualification require hardware characterization. [TI ADS8866 specifications](https://www.ti.com/product/ADS8866).

The nominal gains are 1800, 1806 and 1790. Assumed net gain coefficients are −600, −650 and −550 ppm/K, residual offset drifts are +4, −3 and +5 µV/K, and arm TCR is +2500 ppm/K. Power allocations are 51.51 mW for the cold bridges, 38.4 mW for twelve 2 Ω reset straps at ±1 A for 2 µs twice per pair, 24 mW for the analogue front ends, 2.1 mW for three converters and 15 mW for control and reference. Supply margin to the target is 4.4 mW. Strap settling and amplifier recovery are assumptions.

## Calibration and orbital estimates

The example uses SciPy least squares on 200 known field vectors over a 50 µT sphere. The 12 fitted values are three scales (V/µT), six direction angles (degrees, cyclic coordinates per axis) and three offsets (V). At 20 °C they are (0.02064121, 0.02071005, 0.02052651), (+0.24983, −0.11981, −0.31999, +0.18009, +0.21004, +0.14037), and (+0.00200343, −0.00149822, +0.00070177). A spherical magnitude-only fit would lose absolute orientation. This fit uses the known vectors.

Five hundred independent test directions span 24.77–49.54 µT at 400 km, from the 2025 degree-one IGRF-14 coefficients and inverse-cube radial scaling. This is a dipolar latitude range. Local anomalies and higher harmonics require the full model. At 20 °C the deterministic calibrated vector error is 1.92 nT RMS and maximum direction error is 0.00628°. Using that same calibration at −40 and +85 °C gives 0.193° and 0.223° maxima. Calibrating at each temperature gives 1.86 and 2.04 nT RMS and maxima of 0.00598° and 0.00604°. Noise density is budgeted separately. At the weakest field 0.755 nT per axis adds approximately 0.00247° transverse RMS in a 1 Hz bandwidth. [IGRF-14 coefficients, World Data Center for Geomagnetism, Kyoto](https://wdc.kugi.kyoto-u.ac.jp/igrf/coef/igrf14coeffs.html).

A 5 cm square, 100-turn torquer at 0.8 A has 0.20 A m² moment. Part A gives 318.4 nT at 0.5 m on axis. Keeping the continuously driven field below the quietest axis's 0.640 nT RMS in a 1 Hz bandwidth takes 3.97 m centre-to-centre spacing. This estimate covers the stated air winding and excludes spacecraft remanence.

The NewSpace Systems NMRM-Bn25o485 head first flew on CINEMA. Its manufacturer's specification gives ±60 µT range, less than 1° orthogonality error, less than 8 nT resolution and less than 750 mW. Its 1 Hz noise entry reads “<16 nT rms/Hz”, using the manufacturer's units. The simulated head gives 0.431° mounting error, about 3.7 nT per code at room temperature, and a 145.6 mW cold component budget. The flight unit's acceptance temperatures are −25 to +70 °C. The design calculations extend from −40 to +85 °C. [NewSpace Systems, NMRM-Bn25o485 data sheet, version 1.06](https://satcatalog.s3.amazonaws.com/components/116/SatCatalog_-_NewSpace_Systems_-_NMRM-Bn25o485_-_Datasheet.pdf).
