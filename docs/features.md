# Features against a commercial multiphysics package

The reference point for MEMS simulation is COMSOL Multiphysics with its
Structural Mechanics, MEMS, Acoustics, AC/DC and Heat Transfer modules. This
page lists what those modules offer for MEMS work and where atomsim 0.1.0
stands: **yes** (implemented and validated), **partly**, or **no**. It is a
map of the gaps as much as of the coverage.

## Approach

| | COMSOL Multiphysics | atomsim 0.1.0 |
|---|---|---|
| Geometry | CAD, any shape | layers and extruded shapes on a rectilinear grid |
| Mesh | unstructured tetrahedra and more, any order | bricks of the grid, first order with incompatible modes |
| Curved boundaries | conforming | partly filled bricks |
| Solvers | sparse direct, multigrid, on CPUs | sparse direct on CPUs; matrix-free on CPUs and GPUs |
| Interface | graphical, Java, MATLAB | Python, JSON, command line |
| Source | closed | Rust, MIT licence |

## Structural mechanics

| Capability | atomsim |
|---|---|
| Linear elasticity, isotropic and anisotropic | yes |
| Static, eigenfrequency, frequency domain | yes |
| Time domain, explicit | yes |
| Time domain, implicit | yes: Newmark (average acceleration) with Rayleigh damping, direct solver on the CPU; linear, mechanical loads |
| Prestressed eigenfrequency, stress stiffening, linear buckling | yes |
| Thermal expansion, residual stress | yes |
| Rayleigh damping, loss factors, modal damping | yes |
| Geometric nonlinearity (large deflection) | no |
| Contact | no (the closing of an air gap is detected, not continued) |
| Plasticity, hyperelasticity, viscoelasticity, creep | no |
| Shell, plate, beam and membrane elements | no (solid elements that do not lock in bending) |
| Rigid connectors, joints, multibody dynamics | no |
| Fatigue, fracture | no |

## MEMS

| Capability | atomsim |
|---|---|
| Electrostatics, capacitance matrix, floating potentials | yes |
| Electromechanics with a moving mesh | yes |
| Pull-in voltage | yes |
| Biased eigenfrequencies (spring softening) | yes, by perturbation of each mode |
| Small-signal frequency response at a bias | partly: through the equivalent circuit |
| Piezoelectricity: static, eigenfrequency, frequency domain | yes |
| Piezoelectric losses (dielectric and coupling loss) | partly: mechanical loss only |
| Piezoresistivity | no |
| Thermoelastic damping | yes, as a perturbation of each mode |
| Squeeze-film damping | yes: linearised Reynolds equation, rarefaction |
| Slide-film damping, perforation models | no (holes are resolved in the film instead) |
| Anchor loss with perfectly matched layers | partly: implemented, checked in one dimension only |
| Joule heating and thermal expansion | yes |
| Temperature-dependent material properties | no |
| Lumped ports and circuits | equivalent circuits and reduced-order models exported to SPICE |
| Optics of a structure that moves | through lightsim: its shapes are read as bodies, and a deformed structure is written as an index grid |
| Rotating frame: Coriolis coupling of modes (gyroscopes) | yes, in the reduced-order model; no centrifugal softening |
| Electrostriction, ferroelectric hysteresis | no |
| Fluid-structure interaction with flow | no |

## Acoustics

| Capability | atomsim |
|---|---|
| Pressure acoustics, frequency domain | yes |
| Eigenmodes of cavities | yes |
| Acoustic-structure interaction, frequency domain | yes |
| Radiation and impedance boundaries | yes, plane-wave |
| Perfectly matched layers for acoustics | no |
| Time-domain acoustics | no (the explicit solver is mechanical only) |
| Thermoviscous acoustics | no |
| Far-field evaluation | no |
| Poroelastic waves, aeroacoustics, ray acoustics | no |

## Heat transfer and electric currents

| Capability | atomsim |
|---|---|
| Conduction, steady and transient | yes |
| Convection and flux boundaries, volumetric sources | yes |
| Stationary electric currents, resistance | yes |
| Radiation, phase change, flow | no |

## Performance

| Capability | atomsim |
|---|---|
| GPU acceleration | conjugate gradients, the block eigen-solver and explicit time stepping on NVIDIA GPUs (CUDA), verified against the CPU; 900 million node updates per second in explicit runs |
| Multigrid preconditioning | no (Jacobi) |
| Several GPUs, several machines | no |
| Reduced-order models | equivalent circuits of single modes; modal models with every terminal, the capacitance to second order, rotation and acceleration, written as SPICE subcircuits |

## Roadmap

In the order planned:

1. Fuse the vector operations of the GPU solvers; implicit and coupled
   studies on the GPU.
2. Geometric multigrid, so that static and modal studies of thin structures
   converge on a GPU in tens of iterations.
3. Piezoelectric and acoustic terms in the explicit solver: surface and bulk
   acoustic wave devices and ultrasonic transducers in the time domain.
4. Geometric nonlinearity and contact: membranes at large deflection,
   switches after pull-in.
5. A portable GPU backend (Vulkan and Metal).
6. Cut-cell integration of curved boundaries.
7. Co-simulation with electronsim in time (today a structure reaches a circuit as a reduced-order model, and lightsim through shared shapes and index grids).
8. Piezoresistivity, temperature-dependent properties, shell elements.
