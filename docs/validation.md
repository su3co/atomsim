# Validation

Every capability is checked against a closed-form result. `atomsim validate`
runs the cases below through the same study interface as user models and
prints this table; `atomsim validate --device cuda:0` runs the cases that
iterate or step in time on a GPU, and gives the same 20 values on an NVIDIA
RTX PRO 6000 ([GPU backend](guide/gpu.md)).

![Deviation of every check from its closed-form value](img/validation.svg)

## The validation suite

Output of `atomsim validate` (CPU, version 0.1.0):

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
| First resonance of a closed tube | 171 611 Hz | 171 600 Hz | 0.006 % |
| Second resonance of a closed tube | 343 288 Hz | 343 200 Hz | 0.026 % |
| Thermoelastic Q of a flexural beam (Lifshitz-Roukes) | 53 114 | 52 080 | 1.98 % |
| Squeeze-film Q of a plate on a spring (Reynolds series) | 0.40780 | 0.40713 | 0.165 % |

20 of 20 checks pass their tolerance.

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

## Further checks in the unit tests

`cargo test -p atomsim-core` runs 61 tests. Beyond the cases above they cover:

| Subject | Check |
|---|---|
| Element | six rigid-body modes without force; exact energy of constant strain; exact energy of pure bending with the incompatible modes |
| Materials | Young's modulus of silicon along <100>, <110>, <111>: 130, 169, 188 GPa; invariance of isotropic and hexagonal tensors under rotation |
| Geometry | exact volumes of boxes and (concave) prisms; cylinders, rings and spheres within 1e-6 and 5e-3 |
| Lattice operator | the assembled matrix equals the matrix-free operator, entry for entry; the node loop of the GPU kernels, compiled for the host, equals it to 13 digits |
| Uniaxial tension, free thermal expansion | exact displacement, stress and reaction |
| Frequency response | amplification `1 / eta` at resonance; modal superposition agrees with the direct solution |
| Electrostatics | parallel-plate capacitance and force; a dielectric slab in series; a floating plate at the divider potential; the moving mesh of a closing gap |
| Heat | flux and convection in series; decay of a temperature profile with the thermal time constant |
| Acoustics | a piston into a matched tube radiates `rho c v`; a plate on a spring loaded by a fluid column, displacement and pressure within 0.2 % of the analytic values |
| Anchor loss | a rod radiating into a softer rod that ends in an absorbing layer: `Q = pi / ln(1/R)` within 3 % |

## Sources

- S. Timoshenko and S. Woinowsky-Krieger, *Theory of Plates and Shells* (clamped plate coefficients).
- R. Lifshitz and M. L. Roukes, "Thermoelastic damping in micro- and nanomechanical systems", Phys. Rev. B 61, 5600 (2000).
- M. A. Hopcroft, W. D. Nix and T. W. Kenny, "What is the Young's modulus of silicon?", J. Microelectromech. Syst. 19, 229 (2010).
- P. M. Osterberg and S. D. Senturia, "M-TEST: a test chip for MEMS material property measurement using electrostatically actuated test structures", J. Microelectromech. Syst. 6, 107 (1997).
- T. Veijola et al., "Equivalent-circuit model of the squeezed gas film in a silicon accelerometer", Sens. Actuators A 48, 239 (1995).
