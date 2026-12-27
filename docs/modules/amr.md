# Permalloy bridge

Run `python examples/amr_bridge.py --device cpu --netlist bridge.cir` for the sensitivity, both strap fields, noise and a two-state instrumentation-amplifier transient. The study type is `amr`. Coordinates are strip length x, width y and normal z. Applied fields are in tesla. The energy density divided by μ₀Ms is Hk sin²θ/2 − Hx cosθ − Hy sinθ. The single-domain solver follows the occupied minimum through a sweep and changes branches at the spinodal. Hk includes the intrinsic film field and Ms(Ny−Nx), using the volume-averaged rectangular brick demagnetizing tensor. The model assumes the magnetization stays in-plane. The four arms follow R₀ + ΔR cos²(θ ∓ 45°). Validation checks the angular switching astroid and the small-signal slope ΔR/(Rmid Hk). [Stoner and Wohlfarth (1948)](https://doi.org/10.1098/rsta.1948.0007).

## Comparison with the KMZ 1020 A

Hauser and co-workers give 20 µm strip width, 30 µm pitch, 470 × 770 µm arm footprint, nominal 1.70 kΩ arms, 1.52% film magnetoresistance, H₀ = 600 A/m and measured full-bridge sensitivity 3.31 (mV/V)/(kA/m). Using 770 µm straight strips and the 50 nm thickness discussed in their process study gives **2.882 (mV/V)/(kA/m), 12.9% below the measurement**. Their meander has tapered ends. The model replaces it with rectangular strips, represents the bars by a uniform current angle, and uses film data for the full arm. Their reported 400 A/m experimental flipping field concerns a multidomain film. A coherent-rotation calculation overestimates the field required to reset it. [Hauser et al., *Magnetoresistive Sensors*, Figs. 5 and 7](https://gifna.unizar.es/wikisensors/images/f/f9/Hauser.pdf).

| Assumed input | Change tried | Computed sensitivity in (mV/V)/(kA/m) |
|---|---|---:|
| Strip thickness, 50 nm | 20 and 35 nm | 5.627 and 3.773 |
| Saturation magnetization, 0.80 MA/m | 0.75 and 0.86 MA/m | 3.051 and 2.703 |
| Straight strip length, 770 µm | 470 µm | 2.930 |

## Predicted bridge performance

With 5 V supply and a 293.15 K bridge, the 1% range is ±927 µT. A longitudinal field of −50 or +50 µT changes sensitivity by +0.766% or −0.754%. At 1 Hz the Johnson and excess noise are 0.459 and 0.852 nT/√Hz. The calculation assumes independent arm fluctuations, 16 strips per arm, a carrier density of 8.5 × 10²⁸ m⁻³ and Hooge coefficient 0.016 transferred from a measured planar Hall bridge. Flicker amplitude scales as the square root of coefficient divided by carrier count and frequency. This is a design noise estimate. [Persson et al. (2011), *Low-frequency noise in planar Hall effect bridge sensors*](https://doi.org/10.1016/j.sna.2011.09.014).

The example supplies its own strap layout 10 µm above the strip. Thirteen longitudinal-field active runs give 10.13 mT/A along x, and a single transverse-field run gives 15.81 mT/A along y. The package integrates each complete path, including its return, over the film. The SPICE deck switches the solved set and reset arm values following ±0.974 A pulses. A 0.1% mismatch gives 124.94 mV of amplified offset. Synchronous averaging recovers 25.00 µT for 25 µT applied at gain 100. The circuit assumes settled magnetic states and idealized amplifier gain.
