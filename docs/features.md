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
| Geometric nonlinearity (large deflection) | yes: total Lagrangian with enhanced strains, Newton's method in load steps; modes about the deformed state |
| Contact | yes without friction: rigid stops, and faces of the structure across a gap along a grid axis; with the field, a switch through pull-in, onto its stop and back to release |
| Plasticity, hyperelasticity, viscoelasticity, creep | yes: von Mises with isotropic and kinematic hardening; neo-Hooke, Mooney-Rivlin, Yeoh; relaxing branches in time and frequency; Norton's law |
| Shell, plate, beam and membrane elements | yes as models of their own: frames of Timoshenko beams with links, joints and lumped masses; thin layered plates, membranes and flat shells (bicubic, with prestress and buckling). Not joined to the solid grid; no curved shells |
| Rigid connectors, joints, multibody dynamics | yes: regions of the solid as rigid bodies with joints between them (static, modes, frequency response); rigid links and joints in frames; rigid bodies with joints and springs in time, at any rotation. Flexible bodies only in small motion |
| Fatigue, fracture | yes: stress-life with mean stress and Miner's rule; Weibull's failure probability; the energy release rate of a crack |

## MEMS

| Capability | atomsim |
|---|---|
| Electrostatics, capacitance matrix, floating potentials | yes |
| Electromechanics with a moving mesh | yes |
| Pull-in voltage | yes |
| Biased eigenfrequencies (spring softening) | yes, by perturbation of each mode |
| Small-signal frequency response at a bias | yes: linearised about the bias in the basis of the modes, with the field's stiffness between them; also as an equivalent circuit |
| Piezoelectricity: static, eigenfrequency, frequency domain | yes |
| Piezoelectricity: time domain, driven by a voltage | yes: Newmark, direct solver on the CPU; linear |
| Piezoelectric losses (dielectric and coupling loss) | yes: loss tangents of the permittivity, the coupling and the stiffness in the frequency domain |
| Piezoresistivity | yes: the resistivity tensor under stress, bridge outputs; doped silicon in the library |
| Thermoelastic damping | yes, as a perturbation of each mode |
| Squeeze-film damping | yes: linearised Reynolds equation, rarefaction |
| Slide-film damping, perforation models | yes: Couette and Stokes flow with slip; perforated plates as a leaking film, or holes resolved in the film |
| Anchor loss with perfectly matched layers | yes: in the modal study and in the frequency response; checked in one and in three dimensions |
| Joule heating and thermal expansion | yes |
| Temperature-dependent material properties | yes: temperature coefficients of stiffness, resistivity and thermal conductivity; a model at a temperature; conduction and Joule heating solved with the temperature |
| Lumped ports and circuits | equivalent circuits and reduced-order models exported to SPICE |
| Optics of a structure that moves | through lightsim: its shapes are read as bodies, and a deformed structure is written as an index grid |
| Rotating frame: Coriolis coupling of modes (gyroscopes) | yes: in the reduced-order model, and as frequencies in the turning frame with centrifugal softening in the modal study |
| Electrostriction, ferroelectric hysteresis | yes: strain quadratic in the field; polarization loops with their charge, energy loss and butterfly strain |
| Fluid-structure interaction with flow | yes for slow flow (Stokes): velocity and pressure in the channels, their forces on the structure, and the deformed channel back into the flow until both agree |

## Acoustics

| Capability | atomsim |
|---|---|
| Pressure acoustics, frequency domain | yes |
| Eigenmodes of cavities | yes |
| Acoustic-structure interaction, frequency domain | yes |
| Radiation and impedance boundaries | yes, plane-wave |
| Perfectly matched layers for acoustics | yes, also around a radiating structure |
| Time-domain acoustics | yes: Newmark, direct solver on the CPU; the fluid alone |
| Thermoviscous acoustics | yes: the linearised Navier-Stokes equations for velocity, pressure and temperature in the frequency domain; and gaps and ducts as equivalent fluids (the low-reduced-frequency solution) |
| Far-field evaluation | yes: Helmholtz-Kirchhoff integral, in open space or in front of a baffle |
| Porous absorbers | yes: with a rigid frame (Johnson-Champoux-Allard; Delany-Bazley-Miki), or an elastic one that moves with the sound in its pores (Biot) |
| Sound in a flow | yes: the convected wave equation with a uniform mean flow |
| Ray acoustics | yes: refraction, reflection with absorption, a speed gradient, receivers |

## Heat transfer and electric currents

| Capability | atomsim |
|---|---|
| Conduction, steady and transient | yes |
| Convection and flux boundaries, volumetric sources | yes |
| Stationary electric currents, resistance | yes |
| Radiation, phase change | yes: radiating faces; melting and freezing with latent heat; Newton's method |
| Heat carried by a flow | yes: by the computed flow, in the fluid and the solids around it, or by a material that moves through the grid; steady state |

## Performance

| Capability | atomsim |
|---|---|
| GPU acceleration | conjugate gradients, the block eigen-solver and explicit time stepping on NVIDIA GPUs (CUDA), on AMD, NVIDIA and Intel GPUs (Vulkan) and on Apple GPUs (Metal, single precision with refinement in double), verified against the CPU on each; 900 million node updates per second in explicit runs on an RTX PRO 6000, 200 million on an integrated Radeon and on an M4 Pro |
| Sparse direct solver | faer's supernodal Cholesky and LU; on one thread, or split into eight tasks when the elimination has a dense block of 5000 unknowns or more (a solid block of a hundred thousand unknowns), which the solver reads from the structure of the matrix |
| Multigrid preconditioning | no (Jacobi) |
| Several GPUs, several machines | no |
| Reduced-order models | equivalent circuits of single modes; modal models with every terminal, the capacitance to second order, rotation and acceleration, written as SPICE subcircuits |

`cargo run --release -p atomsim-core --example direct_bench` factorises the
stiffness matrix of six structures on one thread and in eight tasks (seconds,
best of three, on a workstation of 128 threads):

| Structure (elements) | Unknowns | Largest dense block | One thread | Eight tasks | The solver takes |
|---|---|---|---|---|---|
| Beam, 200 x 4 x 4 | 15 000 | 195 | 0.044 | 0.152 | one thread |
| Plate, 60 x 60 x 2 | 32 940 | 873 | 0.20 | 0.58 | one thread |
| Plate, 120 x 120 x 2 | 130 680 | 1 899 | 1.03 | 2.92 | one thread |
| Block, 16 x 16 x 16 | 13 872 | 2 184 | 0.22 | 0.33 | one thread |
| Block, 28 x 28 x 28 | 70 644 | 6 504 | 4.39 | 2.88 | eight tasks |
| Block, 36 x 36 x 36 | 147 852 | 11 553 | 19.8 | 8.45 | eight tasks |

The thin structures of MEMS have small dense blocks, which eight tasks only
slow down; the number of tasks is fixed, so a result has the same bits on
any number of threads.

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
