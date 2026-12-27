# Validation

Checks use closed forms, independent numerical solutions and published measurements. `atomsim validate`
runs the cases below through the same study interface as user models and
prints this table; `atomsim validate --device cuda:0` runs the cases that
iterate or step in time on a GPU ([GPU backend](guide/gpu.md) lists what has
been run on which GPU).

![CPU checks grouped by relative deviation and the five checks with the largest deviations](img/validation.svg)

## The validation suite

Output of `atomsim validate` on the CPU:

| Check | atomsim | Reference | Deviation |
|---|---|---|---|
| Cantilever tip deflection (Timoshenko beam) | 2.500102e-7 m | 2.500150e-7 m | 0.002 % |
| Cantilever mode 1 (Euler-Bernoulli) | 67 073.2 Hz | 67 075.9 Hz | 0.004 % |
| Cantilever mode 2 | 420 348 Hz | 420 357 Hz | 0.002 % |
| Cantilever mode 3 | 1 177 171 Hz | 1 177 012 Hz | 0.013 % |
| Conjugate gradients on the device against the direct solver | 3.909091e-9 m | 3.909091e-9 m | 0.000 % |
| Block eigen-solver on the device, mode 1 | 1 072 544 Hz | 1 072 544 Hz | 0.000 % |
| Block eigen-solver on the device, mode 3 | 6 723 405 Hz | 6 723 405 Hz | 0.000 % |
| Explicit ring-down frequency against the eigenfrequency | 6.6447 MHz | 6.6770 MHz | 0.484 % |
| Clamped-clamped beam, first mode | 426 829 Hz | 426 821 Hz | 0.002 % |
| The same beam under 30 MPa of tension | 530 729 Hz | 531 891 Hz | 0.218 % |
| Pull-in voltage of a plate on a spring | 365.869 V | 365.863 V | 0.002 % |
| Travel at pull-in (one third of the gap) | 667.1 nm | 666.7 nm | 0.063 % |
| Thickness-mode resonance of PZT-5H | 1.014885 GHz | 1.014745 GHz | 0.014 % |
| Thickness-mode anti-resonance | 1.154859 GHz | 1.154653 GHz | 0.018 % |
| Resistance of a bar | 125.0000 ohm | 125.0000 ohm | 0.000 % |
| Peak temperature of a Joule-heated bar | 833.333 K | 833.333 K | 0.000 % |
| Thermoelectric leg: largest temperature drop without a heat load | 16.87500 K | 16.87500 K | 0.000 % |
| Heat it rejects at the hot end | 10.69453 uW | 10.69453 uW | 0.000 % |
| First resonance of a closed tube | 171 611 Hz | 171 600 Hz | 0.006 % |
| Second resonance of a closed tube | 343 288 Hz | 343 200 Hz | 0.026 % |
| Thermoelastic Q of a flexural beam (Lifshitz-Roukes) | 53 114 | 52 080 | 1.98 % |
| Losses of a reduced model: Q of the material loss | 1 000.000 | 1 000.000 | 0.000 % |
| Its temperature coefficient of frequency | -28.70000 ppm/K | -28.70000 ppm/K | 0.000 % |
| Damping of its gas film at 100 Pa | 0.3712232 uN s/m | 0.3723978 uN s/m | 0.315 % |
| At 1 kPa | 4.081230 uN s/m | 4.093039 uN s/m | 0.289 % |
| At 10 kPa | 41.14676 uN s/m | 41.26515 uN s/m | 0.287 % |
| At 100 kPa | 234.5045 uN s/m | 235.4023 uN s/m | 0.381 % |
| Pickup at the tip of a cantilever: stiffness along x | 30.87691 N/m | 30.90590 N/m | 0.094 % |
| Stiffness along y | 17.37631 N/m | 17.38457 N/m | 0.048 % |
| Mass of the mode there | 4.462080 ng | 4.454400 ng | 0.172 % |
| A rod under acceleration along its axis: capacitance of its end per unit of acceleration | 1.325004e-30 F s^2/m | 1.325004e-30 F s^2/m | 0.000 % |
| Squeeze-film Q of a plate on a spring (Reynolds series) | 0.40780 | 0.40713 | 0.165 % |
| Capacitance of a clamped piezoelectric column | 2.161211 fF | 2.161570 fF | 0.017 % |
| Its loss tangent with dielectric, coupling and mechanical loss | 0.0253218 | 0.0253193 | 0.010 % |
| Backward whirl of a bar turning about its axis | 1 591 306 Hz | 1 591 228 Hz | 0.005 % |
| Forward whirl | 1 758 643 Hz | 1 758 725 Hz | 0.005 % |
| Temperature of an end that radiates a heat flux away | 691.4542 K | 691.4542 K | 0.000 % |
| Position of a melting front (Stefan) | 40.080 um | 40.000 um | 0.201 % |
| Peak temperature of a resistor that heats itself | 159.0218 K | 159.0218 K | 0.000 % |
| Its current | 5.684262 mA | 5.683290 mA | 0.017 % |
| A piston into a tube closed by an absorbing layer: pressure | 0.4132904 Pa | 0.4132128 Pa | 0.019 % |
| Standing-wave ratio left by the layer | 1.000027 | 1.000000 | 0.003 % |
| Phase of a tone carried by a flow at Mach 0.3 | 5.632982 rad | 5.633123 rad | 0.002 % |
| Its amplitude at the outlet | 0.9999462 | 1.0000000 | 0.005 % |
| A slit with its boundary layers: pressure in phase with the piston | 4.194351 Pa | 4.194584 Pa | 0.006 % |
| And a quarter period behind it | -4.173949 Pa | -4.173713 Pa | 0.006 % |
| A porous layer on a wall: pressure in phase with the piston | 35.66089 mPa | 35.66229 mPa | 0.004 % |
| And a quarter period behind it | 140.5662 mPa | 140.5701 mPa | 0.003 % |
| A tone in time, travelling down a tube | 0.4132909 Pa | 0.4132128 Pa | 0.019 % |
| Far field of a small source, outside the grid | 284.61 nPa | 279.27 nPa | 1.91 % |
| Range of a ray bent by a speed gradient | 34.02963 m | 34.03008 m | 0.001 % |
| Its travel time | 88.75303 ms | 88.75407 ms | 0.001 % |
| Sound intensity of a source and its echo from a floor | 1.108992 mW/m^2 | 1.104828 mW/m^2 | 0.377 % |
| Arrival time of the echo | 37.31388 ms | 37.31424 ms | 0.001 % |
| Slide-film Q of a plate on a spring (Stokes flow with slip) | 724.8472 | 724.8472 | 0.000 % |
| Its drag against plain Couette flow with slip | 5.387076 Pa s/m | 5.386905 Pa s/m | 0.003 % |
| Squeeze-film Q of a perforated plate (Reynolds series with leaking holes) | 4.868238 | 4.851237 | 0.350 % |
| Electrostriction: thickening of a slab | 10.00000 nm | 10.00000 nm | 0.000 % |
| Its sideways contraction | -15.00000 nm | -15.00000 nm | 0.000 % |
| Ferroelectric loop: remanent polarization | 0.2000000 C/m^2 | 0.2000000 C/m^2 | 0.000 % |
| Charge left on the electrode at zero volts | 20.00000 pC | 20.00000 pC | 0.000 % |
| Coercive field | 10.00000 MV/m | 10.00000 MV/m | 0.000 % |
| Energy lost in one loop | 1.196166 nJ | 1.196166 nJ | 0.000 % |
| Strain of the polarization at the top of the loop | 8.048325 nm | 8.048325 nm | 0.000 % |
| Piezoresistor along <110> under 100 MPa of tension | 7.180000 % | 7.180000 % | 0.000 % |
| The same pressed from the side | 6.630000 % | 6.630000 % | 0.000 % |
| Shear piezoresistive coefficient of p-Si at 303.15 K, 1.5 × 10¹⁷ acceptors/cm³ | 1.238568 /GPa | 1.180000 /GPa | 4.963 % |
| Small-signal capacitance of a biased plate on a spring | 0.5400339 fF | 0.5407047 fF | 0.124 % |
| Its capacitance with the plate held | 0.4711740 fF | 0.4711740 fF | 0.000 % |
| Wave of a swelling inclusion into absorbing layers, three-dimensional: in phase | 15.09377 pm | 15.23579 pm | 0.932 % |
| And a quarter period behind | -9.678611 pm | -9.718899 pm | 0.415 % |
| Large deflection: tip of a cantilever, up | 0.4935515 L | 0.4934600 L | 0.019 % |
| And back towards its root | 0.1607082 L | 0.1606400 L | 0.042 % |
| Plasticity: strain of a bar at 300 MPa, past its yield | 1.857143 % | 1.857143 % | 0.000 % |
| The strain it keeps when let go | 1.428571 % | 1.428571 % | 0.000 % |
| Rubber (Mooney-Rivlin) stretched to twice its length: force | 4.899238 uN | 4.900000 uN | 0.016 % |
| Contact: a bar held by a wall, the force on the wall | 160.0000 uN | 160.0000 uN | 0.000 % |
| Where it stops | 2.000000 nm | 2.000000 nm | 0.000 % |
| Viscoelastic relaxation of a held stretch after 3 time constants | 5.167580 uN | 5.167580 uN | 0.000 % |
| Loss tangent of the same material at w tau = 1 | 0.4285714 | 0.4285714 | 0.000 % |
| Creep (Norton, exponent 4): stress of a held stretch | 46.25963 MPa | 46.41589 MPa | 0.337 % |
| Force on the stop of a switch at 90 % of the pull-in voltage, coming down | 220.0000 uN | 220.0000 uN | 0.000 % |
| Capacitance of the closed switch | 2.213547 fF | 2.213547 fF | 0.000 % |
| Fatigue: passes through a history of two blocks until a bar fails | 16 054.56 | 16 054.56 | 0.000 % |
| Probability that a brittle bar breaks (Weibull) | 0.006439401 | 0.006439401 | 0.000 % |
| Frame: stiffness of a shuttle on two guided beams | 1.280000 N/m | 1.280000 N/m | 0.000 % |
| Its frequency | 5 686.266 Hz | 5 686.266 Hz | 0.000 % |
| Frame: buckling load of a column on two pins (Euler) | 105.2760 uN | 105.2758 uN | 0.000 % |
| Temperature rise that buckles a beam built in at both ends | 126.5375 K | 126.5334 K | 0.003 % |
| Plate: deflection of a clamped square under pressure | 17.27024 nm | 17.27135 nm | 0.006 % |
| The same simply supported | 55.45347 nm | 55.45108 nm | 0.004 % |
| Centre deflection of a tensioned diaphragm under pressure | 1.509858 nm | 1.509855 nm | 0.000 % |
| Plate: first mode of a stretched film (plate and membrane) | 636 377.8 Hz | 636 377.7 Hz | 0.000 % |
| Plate: curl of a bimorph (Timoshenko), corner against centre | 1.817661 um | 1.817661 um | 0.000 % |
| Rigid connector: turn of a beam's end under a moment | 93.75000 urad | 93.75000 urad | 0.000 % |
| Its drop | 1.875000 nm | 1.875000 nm | 0.000 % |
| Rigid bodies: a pendulum swung from the horizontal, at the far side after half its period | 1.000000 | 1.000000 | 0.000 % |
| And at the bottom after a quarter | 1.000000 | 1.000000 | 0.000 % |
| Its energy at the end against the start | 1.000000 | 1.000000 | 0.000 % |
| Flow between two plates (Poiseuille) | 8.300781 pl/s | 8.333333 pl/s | 0.391 % |
| Its largest velocity | 0.1250000 m/s | 0.1250000 m/s | 0.000 % |
| Flow and structure: lift of a channel wall on a soft layer | 3.333337 um | 3.333333 um | 0.000 % |
| Flow through the channel it widens, against the closed one | 2.370372 | 2.370370 | 0.000 % |
| Heat carried by a flow: temperature half way along a stream (Peclet 5) | 0.07585818 K | 0.07585818 K | 0.000 % |
| Sound in a slit by the full gas equations: flow in phase with the pressure | 119.4471 um/s/Pa | 119.7959 um/s/Pa | 0.291 % |
| And a quarter period ahead of it | 117.2497 um/s/Pa | 119.1998 um/s/Pa | 1.636 % |
| Thin plate: conjugate gradients with multigrid | 84.38024 nm | 84.38023 nm | 0.000 % |
| Thin plate: block eigen-solver with multigrid, mode 1 | 29 811.74 Hz | 29 811.74 Hz | 0.000 % |
| Thin plate: block eigen-solver with multigrid, mode 3 | 210 147.8 Hz | 210 147.8 Hz | 0.000 % |
| A foam with a moving frame: pressure at the wall | 225.6499 mPa | 225.6570 mPa | 0.003 % |
| Its phase | -3.115437 rad | -3.115439 rad | 0.000 % |
| Pressure at the surface of the foam | 191.7672 mPa | 191.7639 mPa | 0.002 % |
| Displacement of the frame at the surface | 78.81341 nm | 78.81350 nm | 0.000 % |
| Free ring, n=2 bending frequency | 695.378 Hz | 695.398 Hz | 0.003 % |
| Free ring, signed angular gain | −0.399990 | −0.400000 | 0.002 % |
| Thin hemisphere, frequency | 259.740 Hz | 262.771 Hz | 1.154 % |
| Thin hemisphere, signed angular gain | −0.276990 | −0.277000 | 0.004 % |
| Absorption of a single lossy film | 0.425261 | 0.425261 | 0.000 % |
| Free-standing matched resistive sheet | 0.500000 | 0.500000 | 0.000 % |
| Circular field, linear impact-parameter profile | 0.396343 W/(m² sr) | 0.395821 W/(m² sr) | 0.132 % |
| sphere mu=10: mean internal H | 2.521361e-1 A/m | 2.500000e-1 A/m | 0.854 % |
| sphere mu=10: dipole moment | 9.511440e0 A m² | 9.424778e0 A m² | 0.920 % |
| sphere mu=1000: mean internal H | 3.035301e-3 A/m | 2.994012e-3 A/m | 1.379 % |
| sphere mu=1000: dipole moment | 1.270972e1 A m² | 1.252875e1 A m² | 1.444 % |
| sphere mu=100000: mean internal H | 3.041986e-5 A/m | 2.999940e-5 A/m | 1.402 % |
| sphere mu=100000: dipole moment | 1.275033e1 A m² | 1.256599e1 A m² | 1.467 % |
| prolate: axial factor | 1.708243e-1  | 1.735640e-1  | 1.579 % |
| prolate: transverse factor | 4.101673e-1  | 4.132180e-1  | 0.738 % |
| oblate: axial factor | 5.242705e-1  | 5.272003e-1  | 0.556 % |
| oblate: transverse factor | 2.334204e-1  | 2.363999e-1  | 1.260 % |
| rod 10: magnetometric factor | 1.987275e-2  | 2.013000e-2  | 1.278 % |
| rod 50: magnetometric factor | 1.663547e-3  | 1.695123e-3  | 1.863 % |
| cube: polarizability per volume | 3.607784e0  | 3.644305e0  | 1.002 % |
| turn: axial field | 3.578220e-1 A/m | 3.577709e-1 A/m | 0.014 % |
| Helmholtz pair: drop at 0.2 radius | 1.739267e-3  | 1.763498e-3  | 1.374 % |
| finite solenoid: centre field | 2.263215e1 A/m | 2.262742e1 A/m | 0.021 % |
| close-wound solenoid: Nagaoka inductance | 2.167947e-1 H | 2.174228e-1 H | 0.289 % |
| coaxial turns: mutual inductance | 4.936457e-7 H | 4.940785e-7 H | 0.088 % |
| rectangular toroid: air inductance | 3.862786e-2 H | 3.904752e-2 H | 1.075 % |
| closed ring mu=10: added inductance | 4.689606e-3 H | 4.670958e-3 H | 0.399 % |
| closed ring mu=1000: added inductance | 5.178777e-1 H | 5.184763e-1 H | 0.115 % |
| closed ring mu=100000: added inductance | 5.182660e1 H | 5.189901e1 H | 0.140 % |
| gapped ring mu=10: added inductance | 4.299176e-3 H | 4.296159e-3 H | 0.070 % |
| gapped ring mu=1000: added inductance | 8.550202e-2 H | 8.491346e-2 H | 0.693 % |
| gapped ring mu=100000: added inductance | 1.037246e-1 H | 1.024539e-1 H | 1.240 % |
| square frame: added inductance | 4.047492e-5 H | 3.976660e-5 H | 1.781 % |
| coaxial magnets: attractive force | 4.626016e-10 N | 4.629630e-10 N | 0.078 % |
| permanent magnet: uniform-field torque | 1.256637e-6 N m | 1.256637e-6 N m | 0.000 % |
| saturating sphere: low-field moment | 9.798141e-2 A m² | 9.666439e-2 A m² | 1.362 % |
| saturating sphere: saturation moment | 4.192666e3 A m² | 4.188790e3 A m² | 0.093 % |
| core: anhysteretic Langevin limit | 4.706877e5 A/m | 4.706877e5 A/m | 0.000 % |
| core: repeated minor loop closure | 1.000000e0  | 1.000000e0  | 0.000 % |
| core: inverse loop at peak field | 3.000000e0 A/m | 3.000000e0 A/m | 0.000 % |
| core: folded loop energy | 1.773117e1 J/m³ | 1.773140e1 J/m³ | 0.001 % |
| core: stable loop energy | 4.594895e1 J/m³ | 4.594911e1 J/m³ | 0.000 % |
| tape: skin depth | 3.183099e-5 m | 3.183099e-5 m | 0.000 % |
| tape: classical eddy loss | 2.193245e3 W/m³ | 2.193191e3 W/m³ | 0.003 % |
| ring: internal H for circulating magnetization | 1.000000e0 A/m | 1.000000e0 A/m | 0.000 % |
| synchronous pickup: second harmonic amplitude | 4.000000e-1 V | 4.000000e-1 V | 0.000 % |
| synchronous pickup: second harmonic phase | 3.100000e-1 rad | 3.100000e-1 rad | 0.000 % |
| AMR strip: switching astroid | 5.245000e-1 H/Hk | 5.240165e-1 H/Hk | 0.092 % |
| AMR bridge: zero-field slope | 4.264417e-6 m/A | 4.264417e-6 m/A | 0.000 % |
| head ADC: offset-binary code | 1.536000e3 count | 1.536000e3 count | 0.000 % |
| head ADC: bin centre | -4.995117e-1 V | -4.995117e-1 V | 0.000 % |
| search coil: Faraday sensitivity | 1.256637e2 V/T | 1.256637e2 V/T | 0.000 % |
| search coil: coupled feedback in-phase voltage | 1.929412 V/T | 1.929412 V/T | 0.000 % |
| Lorentz force: linear displacement mode | 5.000000e-1 m | 5.000000e-1 m | 0.000 % |

170 of 170 checks pass their tolerance (three are not listed: that the
electrostrictive slab stays free of stress, that the switch is down at the
voltages where it should be and nowhere else, and the share of the membrane
in the mode of the stretched film).

## What each case shows

- **Cantilever** (200 x 10 x 2 um, two elements through the thickness): the
  brick with incompatible modes reproduces beam bending. With one element
  through the thickness the deflection is still within 1 %; the plain
  trilinear brick gives less than 80 % of it (unit test
  `cantilever_tip_deflection`).
- **Device solvers**: the matrix-free conjugate gradients and the block
  eigen-solver give the results of the sparse direct solvers.
- **Ring-down**: a step load makes a beam ring at its first eigenfrequency in
  the explicit solver, within the 0.5 % that the time step allows.
- **Prestress**: a clamped beam under residual tension follows the
  stress-stiffening formula; under compression beyond the Euler load its
  eigenvalue turns negative (unit test `tension_stiffens_a_pinned_beam`).
- **Pull-in**: a rigid plate on a linear spring over an electrode loses its
  equilibrium at `sqrt(8 k g^3 / (27 eps A))` and a third of the gap. The
  field softens the plate mode by `eps A V^2 / g^3` and the transduction
  factor is `V eps A / g^2` (unit test `field_softens_the_plate_mode`, both
  within 0.1 %).
- **Piezoelectric thickness mode**: resonance from `tan(X) / X = 1 / kt^2`,
  anti-resonance at `v / 2t` with the stiffened velocity. Static actuation
  and sensing are exact (unit tests in `piezo.rs`).
- **Joule-heated bar**: resistance `L / (sigma A)` and the parabolic
  temperature profile with peak `q L^2 / (8 k)`.
- **Closed tube**: acoustic resonances at `n c / 2L`.
- **Thermoelastic damping**: the quality factor of a flexural mode against
  Lifshitz and Roukes (2000), with 12 elements through the thickness.
- **Squeeze film**: the damping of a plate on a spring against the sine
  series of the linearised Reynolds equation.
- **Piezoelectric losses**: a clamped column far below its resonance is a
  capacitor of `(eps + e^2 / c) A / t`; with `eps (1 - i tan_e)`,
  `e (1 - i tan_p)` and `c (1 + i eta)` its loss tangent is
  `(tan_e + k^2 (2 tan_p + eta)) / (1 + k^2)`, `k^2 = e^2 / (c eps)`. The
  complex admittance agrees with the closed form to nine digits (unit test).
- **Rotating frame**: the two first bending modes of a square bar that turns
  about its own axis become `f0 - W / 2 pi` and `f0 + W / 2 pi`: Coriolis
  coupling with unit gain and centrifugal softening together.
- **Radiation**: a flux `q` into one end of a bar leaves the other at
  `(q / (eps sigma) + Ta^4)^(1/4)`.
- **Melting front**: a solid at its melting point with one wall suddenly
  hotter melts to the depth `2 lambda sqrt(alpha t)`, where
  `lambda exp(lambda^2) erf(lambda) = c dT / (L sqrt(pi))` (Stefan's
  problem; the Stefan number is 0.5 here).
- **Self-heating**: a bar between cold ends and a voltage `V`, with the
  resistivity `rho0 (1 + a T)`: the temperature is
  `(cos(m (x - L/2)) / cos(m L / 2) - 1) / a` with
  `m = (2 / L) atan(V / (2 sqrt(rho0 k / a)))`.
- **Absorbing layer**: a piston drives a tube that ends in a layer one
  wavelength thick. The pressure at the piston is `rho c v`, that of a wave
  that never comes back.
- **Sound in a flow**: a tone held at the inlet of a tube with a flow at
  Mach 0.3 has the wavenumber `k / (1 + M)`.
- **Narrow slit**: a slit 1 um high and 200 um long, closed at its end, seen
  from a piston: `-i Zc cot(kc L)` with the complex density
  `rho / (1 - tanh(z) / z)`, `z = (h / 2) sqrt(i w rho / mu)`, and the
  matching compressibility. At 100 kHz the pressure in phase with the
  piston (loss) equals the part a quarter period behind (spring).
- **Porous layer**: 300 um of air and 200 um of an absorber
  (Johnson-Champoux-Allard) on a rigid wall: the impedance of the layer,
  `-i Zc cot(kc d)`, carried through the air to the piston.
- **Thin plate on the device**: a cantilever plate 300 um long, 100 um wide
  and 2 um thick, without a factorisation of its stiffness: the conjugate
  gradients and the block eigen-solver with the multigrid cycle as
  preconditioner, against the direct solvers. With the diagonal as
  preconditioner the first takes thousands of iterations on such a plate
  and the second does not find the modes.
- **Poroelastic layer**: 5 cm of air and 5 cm of a soft foam whose frame
  moves (Biot's model), on a rigid wall, driven by a piston at 400 Hz, near
  the quarter-wave resonance of the frame. The foam carries two compression
  waves, one mostly in the air of its pores and one mostly in its frame;
  with the wave and its reflection in the air that is six amplitudes, fixed
  by the piston, the continuity of the pressure and of the flux at the
  surface, the free frame there, and the wall. The pressures at the surface
  and at the wall and the motion of the frame follow from them.
- **Sound in time**: a piston starts a tone into a tube with a radiating
  end; after the start has left, the swing is `rho c v`.
- **Far field**: one cell of a box of air breathes; the box ends in absorbing
  layers. The Helmholtz-Kirchhoff integral over a surface five cells wide
  gives the pressure 40 cells away, outside the grid: that of a pulsating
  sphere of the same volume, `rho Q / (4 pi r sqrt(1 + (k a)^2))`. In front
  of a baffle the same source radiates twice the pressure (unit test).
- **Ray in a gradient**: where the speed of sound rises by 2 % per metre, a
  ray started 0.3 rad above the horizontal is a circle: it returns to its
  height after `2 c tan(a) / (c0 g)` and
  `ln((1 + sin a) / (1 - sin a)) / (c0 g)`.
- **Room echo**: 200 000 rays from a source; a receiver hears the direct
  sound and the echo from a floor that takes 30 % of the power:
  `(1 / r1^2 + 0.7 / r2^2) / 4 pi` per watt, and the echo at `r2 / c`.
- **Slide film**: the plate of the squeeze-film case slides on the gas under
  it, at a tenth of an atmosphere: `Q = w m / c` with the drag of Stokes flow
  between two walls that the gas slips on,
  `mu q (cosh + s q sinh) / ((1 + s^2 q^2) sinh + 2 s q cosh)` of `q g`,
  `q = sqrt(i w rho / mu)`; at this frequency it is Couette's
  `mu / (g + 2 s)` within 0.003 %.
- **Perforated plate**: the same plate bounces, with holes of 2 um radius
  every 10 um: the sine series of the Reynolds equation with the leak of the
  holes, each draining its cell (Bao, Yang, Sun and Fang 2003). The holes
  lower the damping twelve times.
- **Electrostriction**: a free slab in the field `V / t` strains by
  `M11 E^2` along it and `M12 E^2` across.
- **Ferroelectric loop**: a slab taken to five coercive fields and back and
  forth. At zero volts the remanent polarization is left, as charge on the
  electrodes; the polarization changes sign at the coercive field; the area
  of the loop of charge against voltage is the energy lost; and the strain
  `Q11 P^2` thickens the slab at the top of the loop.
- **Piezoresistor**: p-type silicon along <110> with Smith's coefficients:
  `(pi11 + pi12 + pi44) / 2` along the current, `(pi11 + pi12 - pi44) / 2`
  across it.
- **Small signal at a bias**: the plate of the pull-in case at 60 % of its
  pull-in voltage. Far below resonance its admittance is that of the slope
  of the charge-voltage curve, `C + (dC/dx V)^2 / (k - eps A V^2 / g^3)`.
  Unit test: the admittance through and beyond the resonance within 0.5 %.
- **Large deflection**: the elastica. A cantilever under the end load
  `2 E I / L^2` (Mattiasson 1981: 0.49346 and 0.16064 of its length; the unit
  test integrates the elastica itself and finds the same).
- **Plasticity**: a bar pulled to 300 MPa past a yield stress of 200 MPa
  with a hardening modulus `H`: the strain `s / E + (s - sy) / H`, and
  `(s - sy) / H` left when it is let go. Unit tests: yield the other way at
  the hardened stress; a beam bent past yield carries
  `My (3 - (ky / k)^2) / 2`, within 1 % with eight elements through its
  thickness.
- **Rubber**: Mooney-Rivlin at twice the length, almost incompressible:
  `2 (s - 1 / s^2)(c10 + c01 / s)` per original area.
- **Contact**: a bar pulled with three times the force that takes it to a
  wall: it stops at the wall, which carries two thirds. Unit test: two bars
  that grow warm, meet, and press on each other with
  `E A (2 a dT L - gap) / 2 L`.
- **Relaxation**: a material of which 60 % of the stiffness relaxes in 2 ms.
  A held stretch lets go as `exp(-t / tau)`; a slow tone at `w tau = 1`
  lags by `atan(3/7)`.
- **Creep**: Norton's law with exponent 4 relaxes a held stretch to
  `(s0^-3 + 3 E A t)^(-1/3)`.
- **Switch**: the plate of the pull-in case with a stop at 80 % of its gap,
  taken to 110 % of its pull-in voltage and back down. It is free at 90 % on
  the way up and down on the stop at 90 % on the way back, where the stop
  carries `eps A V^2 / 2 g^2 - k x`; it lets go at
  `sqrt(2 k x g^2 / eps A)`, 46 % of the pull-in voltage.
- **Fatigue**: a bar whose stress cycles between nothing and its peak, in a
  history of 1000 cycles at 200 MPa and 100 at 300 MPa: Basquin's curve with
  Goodman's mean stress, and Miner's sum of the damage.
- **Weakest link**: a brittle bar in tension breaks with
  `1 - exp(-(V / V0)(s / s0)^m)`; in pure bending only `1 / (2 (m + 1))` of
  its volume is at risk (unit test, with 16 elements through the thickness).
- **Frame**: a shuttle between two beams built in at their far ends is on two
  guided beams, `24 E I / L^3`; a column on two pins buckles at
  `pi^2 E I / L^2`, and one built in at both ends at the temperature rise
  `4 pi^2 I / (alpha A L^2)`. Unit tests: a cantilever in every direction to
  twelve digits, modes under tension, a pin, a hinge, a rigid arm.
- **Plate**: a square plate under pressure deflects by `0.0012653 q a^4 / D`
  with its edges built in and `0.0040624 q a^4 / D` simply supported; a
  stretched film rings at `sqrt(f_plate^2 + f_membrane^2)`; a bimorph curls
  with Timoshenko's curvature. Unit tests: buckling at `4 pi^2 D / a^2`, a
  point load, holes and patches.
- **Rigid connector**: the end face of a beam as one rigid body with a
  moment on it: the beam bends into an arc, its end turns by `M L / E I` and
  drops by `M L^2 / 2 E I`. Unit tests: a pull, a twist, a guided end; a
  rigid block against the same block of a material a thousand times
  stiffer; a hinge and a weld between two beams.
- **Pendulum**: a rod hinged at one end and let go from the horizontal. The
  period of so large a swing is `4 sqrt(I / m g d) K(sin 45 degrees)`, with
  the complete elliptic integral. Unit tests: the spin of a free symmetric
  body goes round its axis at `w3 (I3 - I1) / I1` while the angular momentum
  stays; a mass on a rail with a spring and a damper; a crank, a rod and a
  piston, whose position is `r cos t + sqrt(l^2 - r^2 sin^2 t)` at every
  angle.
- **Channel flow**: water between two plates under a pressure drop:
  `h^3 w dp / (12 mu L)`, with the parabola's peak `h^2 dp / (8 mu L)` to six
  digits. Unit tests: the drag `h w dp / 2` and the push of the pressure on
  each wall; a wall that slides (Couette, exact); a square duct at 0.4217 of
  the two plates; a closed box with a sliding lid, through whose middle as
  much goes one way as the other.
- **Compliant channel**: the upper wall of a slit is a stiff plate on a soft
  layer. The mean pressure lifts it by a third of the gap; the flow through
  the widened slit is `(h / h0)^3` of that through the closed one.
- **Heat in a stream**: a bar between a cold and a warm end that moves
  through the grid: `(exp(P x / L) - 1) / (exp(P) - 1)`, exact at the nodes
  at Peclet numbers of 0.5, 5 and 50 (unit test).
- **Thermoviscous slit**: sound at 100 kHz in a slit 1 um high and 200 um
  long, closed at its end. The velocity through its mouth by the linearised
  Navier-Stokes equations against `i tan(kc L) / Zc` of the equivalent fluid
  of the slit. Unit test: the same at 1 kHz and 2 MHz, and the temperature
  half way up the slit, `(1 - 1 / cosh(k h / 2)) p / (rho cp)`.
- **Radiating inclusion**: a ball that swells and shrinks in an elastic
  space, one eighth of it between three symmetry planes and three absorbing
  layers. Outside the ball the displacement is
  `-B (1 + i k r) exp(-i k r) / r^2`,
  `B = S (exp(i k a) - (1 + i k a) sin(k a) / (k a))`,
  `S = 3 K strain a / (rho w^2)`: the static field of Eshelby's inclusion at
  low frequency, a spherical pressure wave at this one (`k a = 1`). Without
  the layers the wave returns from the faces of the block and the field is
  another.

The coupled search-coil check sets angular frequency to 1 rad/s and solves the two winding equations with a finite load and capacitance. The output phasor is $(2+10j)/(3+3.5j)$ V/T. Its in-phase component is checked to relative tolerance $10^{-9}$. Unit tests also check quadrature, resistor noise and independent amplifier noise sources.

## Further checks in the unit tests

`cargo test -p atomsim-core` runs 164 unit tests and one integration test. They also cover the following cases.

| Subject | Check |
|---|---|
| Magnetics | Fitted-interface volume, the free-space cube self-field and reciprocity, field-driven jump continuation and the RMS Lorentz-force noise reference. Separate Python tests cover stable and folded direct/inverse histories, winding transients and the first angular harmonic of a continuous ring. |
| Element | six rigid-body modes without force; exact energy of constant strain; exact energy of pure bending with the incompatible modes; the nonlinear element at rest is the linear one to nine digits; its tangent is the slope of its forces for every material law, at finite strain |
| Materials | Young's modulus of silicon along <100>, <110>, <111>: 130, 169, 188 GPa; invariance of isotropic and hexagonal tensors under rotation |
| Geometry | exact volumes of boxes and (concave) prisms; cylinders, rings and spheres within 1e-6 and 5e-3; a cone, a barrel and a hollow shell given as surfaces of triangles within 5e-3 of the volume they enclose; a line through an edge that two triangles share filled once, whatever the last bit of a corner; STL files, text and binary |
| Lattice operator | the assembled matrix equals the matrix-free operator, entry for entry; the node loop of the GPU kernels, compiled for the host, equals it to 13 digits |
| Multigrid | the aggregates reproduce rigid motion and the coarse matrix is the projected operator; a plate over its electrode makes two aggregates in one box; boxes of equal length on a graded grid, and a flat part cut along its length; a thin plate in tens of iterations where the diagonal takes thousands; the modes of thin and of free structures with the block eigen-solver, and those of a slender beam with the diagonal; a thin beam on a device in single precision |
| Several devices | the operator, the conjugate gradients, the block eigen-solver and an explicit run on three slabs equal those on one device; a worker in another process returns the bits of its device, for a static solution, the modes and an explicit run, and two workers share a grid |
| Vector algebra | dot products taken together have the bits of each taken alone, and combinations formed in one pass the bits of their terms added one by one, on the CPU and on slabs |
| Uniaxial tension, free thermal expansion | exact displacement, stress and reaction |
| Frequency response | amplification `1 / eta` at resonance; modal superposition agrees with the direct solution |
| Electrostatics | parallel-plate capacitance and force; a dielectric slab in series; a floating plate at the divider potential; the moving mesh of a closing gap |
| Heat | flux and convection in series; decay of a temperature profile with the thermal time constant; a body cooling by radiation alone, `T0 (1 + 3 eps sigma A T0^3 t / (rho c V))^(-1/3)`; Kirchhoff's transform for a conductivity that follows the temperature |
| Acoustics | a piston into a matched tube radiates `rho c v`; a plate on a spring loaded by a fluid column, displacement and pressure within 0.2 % of the analytic values; a closed tube started in its first mode swings with the period `2 L / c`; the far-field integral returns the solution at a node inside the grid; a baffled source |
| Confined fluids | slit and duct between Poiseuille flow with isothermal gas and the free fluid with wall losses; the absorber between Darcy's law and the tortuous fluid; Miki's fit in its two published forms |
| Rays | Snell's law and the transmitted power between air and water; total reflection beyond 13.4 degrees |
| Anchor loss | a rod radiating into a softer rod that ends in an absorbing layer: `Q = pi / ln(1/R)` within 3 % |
| Planar pickup | Stiffness in both bending directions and tip-referred mass against the first cantilever mode |
| Reduced-model losses | Material Q and thermal frequency slope of a plate on a spring, with damping against the rectangular plate solution from 100 Pa to 100 kPa |
| Films | a perforated plate far from its edges against the drainage of one cell; a long perforated strip against `(12 mu l^2 / h^3)(a - 2 l tanh(a / 2l))`; the gas carried along by a sliding plate, a third of the film; Stokes's depth at high frequency |
| Materials | piezoresistive matrix turned to <110>: 71.8 and -66.3 for p-type silicon; the ferroelectric branches at zero and coercive field |

## Sources

- S. Timoshenko and S. Woinowsky-Krieger, *Theory of Plates and Shells* (clamped plate coefficients).
- R. Lifshitz and M. L. Roukes, "Thermoelastic damping in micro- and nanomechanical systems", Phys. Rev. B 61, 5600 (2000).
- M. A. Hopcroft, W. D. Nix and T. W. Kenny, "What is the Young's modulus of silicon?", J. Microelectromech. Syst. 19, 229 (2010).
- P. M. Osterberg and S. D. Senturia, "M-TEST: a test chip for MEMS material property measurement using electrostatically actuated test structures", J. Microelectromech. Syst. 6, 107 (1997).
- T. Veijola et al., "Equivalent-circuit model of the squeezed gas film in a silicon accelerometer", Sens. Actuators A 48, 239 (1995).

The `acceleration-pickup` case projects an axially accelerated rod onto its first sine mode. Its end-to-end capacitance changes by 16 εAρ/(π³E) per m/s².

The `doped-bridge` case uses the measured p-silicon shear coefficient at 30 °C and 1.5 × 10¹⁷ acceptors/cm³. The fit exceeds the measured 118 × 10⁻¹¹ Pa⁻¹ by 4.96%, above the reported 1.8% uncertainty and within the 10% model tolerance. [J. Richter (2008), *Piezoresistivity in Microsystems*, abstract and Table 3.3](https://backend.orbit.dtu.dk/ws/portalfiles/portal/4982303/jacob_richter.pdf).

The `thermoelectric-leg` case checks the optimum adiabatic Peltier drop and balances terminal electrical power against the heat rejected at the hot bath. [Equations and test conditions](modules/thermopile.md).


The harmonic shell checks use a free ring with ω² = E I n²(n²−1)²/[ρ A R⁴(n²+1)], the classical in-plane bending frequencies of a thin ring (Hoppe, 1871; Love, *A Treatise on the Mathematical Theory of Elasticity*), and a hemisphere with t/R = 0.002. The [shell study](modules/vibratory-gyroscope.md) gives the independent thin-shell source, gain convention and finite-thickness discrepancy. The optical checks use the single-slab Fresnel solution and a sheet with resistance equal to half the vacuum impedance.

The `limb-radiance` case integrates a profile linear in impact parameter over a nadir cone of half-angle 0.3 rad. Solid-angle integration of the sine gives the independent analytic mean. The same cone quadrature samples the published atmospheric profiles in the [four-detector Earth sensor](modules/earth-horizon.md).

The [magnetostatic checks](modules/magnetostatics.md) compare the field and moment of smooth ellipsoids, the volume demagnetizing factors of finite cylinders, and the induced moment of a cube against published references. Winding checks include closed high-permeability circuits, a finite gap against finer three-dimensional meshes, a close-wound solenoid and an air toroid. The magnetostatics page also reports the mid-slice rod factors and their grid dependence against one- and two-dimensional references. The M270-35A measured loop is a separate comparison in the wound-ring example. Two additional checks compare stable and folded hysteresis loop energies against a separate effective-field integration, each with a 0.5% tolerance. [Constitutive law and circuit checks](modules/magnetic-cores.md).
