# Permalloy bridge

Run `python examples/amr_bridge.py --device cpu --netlist bridge.cir` for the sensitivity, both strap fields, noise and a two-state instrumentation-amplifier transient. The study type is `amr`. Coordinates are strip length x, width y and normal z. Applied fields are in tesla. The energy density divided by μ₀Ms is Hk sin²θ/2 − Hx cosθ − Hy sinθ. The single-domain solver follows the occupied minimum through a sweep and changes branches at the spinodal. Hk includes the intrinsic film field and Ms(Ny−Nx), using the volume-averaged rectangular brick demagnetizing tensor. The model assumes the magnetization stays in-plane. The four arms follow R₀ + ΔR cos²(θ ∓ 45°). Validation checks the angular switching astroid and the small-signal slope ΔR/(Rmid Hk). [Stoner and Wohlfarth (1948)](https://doi.org/10.1098/rsta.1948.0007).

## Comparison with the KMZ 1020 A

Hauser et al. describe a 470 × 770 µm meander footprint with 20 µm strips and 10 µm spacing. The mean resistance is 1.70 kΩ, the film magnetoresistance ratio is 1.52%, and the bridge slope is 3.31 (mV/V)/(kA/m). The source gives no film thickness for this device. About 50 nm was optimal in a separate process study with 3.93% magnetoresistance. The source calls 600 A/m the *total* anisotropy field. Using it directly as `total_field` gives 25.33 (mV/V)/(kA/m) in the uniform-current, single-domain bridge. It predicts complete transverse alignment and zero bridge signal beyond 600 A/m. [Hauser et al., Figs. 5 and 7 and Eq. 11](https://gifna.unizar.es/wikisensors/images/f/f9/Hauser.pdf).

A separate design trial assumes 600 A/m **intrinsic** anisotropy and adds the calculated shape contribution. At 20, 35 and 50 nm it gives 5.670, 3.801 and 2.904 (mV/V)/(kA/m), spanning +71.3% to −12.3% relative to the measured slope. At 50 nm, varying Ms from 0.75 to 0.86 MA/m gives 3.074 to 2.723. Shortening the 770 µm strip to 470 µm gives 2.952. Each row below uses 5 V excitation. The Fig. 7 caption gives no supply. The 5 V follows from the 30 mV tangent at 1.81 kA/m and the 3.31 (mV/V)/(kA/m) slope. Measured values are approximate readings from Fig. 7(a), accurate to about 1 mV.

| Applied kA/m | Measured set / reset, mV | 50 nm design set / reset, mV | Printed total-field model set / reset, mV |
|---:|---:|---:|---:|
| −1.81 | −27.1 / 20.9 | −24.7 / 24.7 | 0 / 0 |
| −1.50 | −24.3 / 19.5 | −20.9 / 20.9 | 0 / 0 |
| −1.00 | −17.0 / 14.9 | −14.3 / 14.3 | 0 / 0 |
| −0.50 | −8.3 / 8.0 | −7.2 / 7.2 | −35 / 35 |
| 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| +0.50 | 8.2 / −9.2 | 7.2 / −7.2 | 35 / −35 |
| +1.00 | 15.1 / −17.9 | 14.3 / −14.3 | 0 / 0 |
| +1.50 | 19.8 / −25.0 | 20.9 / −20.9 | 0 / 0 |
| +1.81 | 21.2 / −26.3 | 24.7 / −24.7 | 0 / 0 |

At +1.81 kA/m the measured set branch reaches 21 mV against a 30 mV tangent extrapolation. Eq. 11 puts the effective curvature scale around 2.6 kA/m, or 2.45 to 2.69 for a reading error of 1 mV. The 50 nm design has Hk = 5.234 kA/m. Offsetting errors in curvature and arm transduction give the closer zero-field slope. Single-domain rotation and uniform barber-pole current also omit the measured set/reset asymmetry, tapered ends and multidomain flipping at about 400 A/m.

## Predicted bridge performance

With 5 V supply and a 293.15 K bridge, the 1% range is ±927 µT. A longitudinal field of −50 or +50 µT changes sensitivity by +0.766% or −0.754%. At 1 Hz the Johnson and excess noise are 0.454 and 0.598 nT/√Hz. The calculation assumes independent arm fluctuations, 16 strips per arm, a carrier density of 17 × 10²⁸ m⁻³ and Hooge coefficient 0.016 transferred from a measured planar Hall bridge. Flicker amplitude scales as the square root of coefficient divided by carrier count and frequency. This is a design noise estimate. [Persson et al. (2011), *Low-frequency noise in planar Hall effect bridge sensors*](https://doi.org/10.1016/j.sna.2011.09.014).

The example supplies its own strap layout 10 µm above the strip. Thirteen longitudinal-field active runs give 10.13 mT/A along x, and a single transverse-field run gives 15.81 mT/A along y. The package integrates each complete path, including its return, over the film. The SPICE deck switches the solved set and reset arm values following ±0.974 A pulses. A 0.1% mismatch gives 124.94 mV of amplified offset. Synchronous averaging recovers 25.00 µT for 25 µT applied at gain 100. The circuit assumes settled magnetic states and idealized amplifier gain.
