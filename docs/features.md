# Capabilities

What atomsim computes, area by area. Every entry is implemented, runs
through the Python functions, the JSON study format and the command line,
and has a closed-form check in the [validation suite](validation.md) or in
the unit tests. The [studies guide](guide/studies.md) shows each in use.

## Models

| | |
|---|---|
| Shapes | boxes, extruded polygons, cylinders and rings, spheres; parts of any shape as closed surfaces of triangles (STL files from CAD); layouts with a layer stack, gdsfactory components, the structures of a lightsim simulation |
| Grid | one rectilinear grid for every physics, with a cell size per axis or grid lines of your own, and grid lines on the flat faces of the bodies; cells that a curved or oblique surface cuts are partly filled |
| Element | eight-node bricks with incompatible modes: one element through the thickness of a beam or a membrane bends as beam theory says |
| Materials | isotropic and fully anisotropic elasticity (single-crystal silicon in any orientation), piezoelectric, dielectric, thermal, electric and acoustic properties, temperature coefficients, a library of MEMS materials |
| Structures without a grid | frames of Timoshenko beams with rigid links, joints and lumped masses; thin layered plates, membranes and flat shells (bicubic, with prestress and buckling); rigid bodies with joints and springs |

## Magnetic fields

| Capability | Quantities |
|---|---|
| [Open-space magnetostatics](modules/magnetostatics.md) | Interface-fitted cores, graded exterior air, total H, B and M, tensor permeability, saturation, permanent magnets, wire paths, winding linkage and biased inductance matrices, force and torque |
| [Wound cores](modules/magnetic-cores.md) | Branch-continuous field- or flux-driven hysteresis with resolved jumps, a measured electrical-steel major loop, tape loss, sector and voxel reductions, multiport circuit and transient |
| [Fluxgate](modules/fluxgate.md) | Pickup trace and spectrum, readout, compensation, measured winding ports and a three-axis power, mass and noise trade |
| [Permalloy bridge](modules/amr.md) | Single-domain rotation, strap fields, switching, noise and bridge readout |
| [Satellite head](modules/satellite-magnetometer.md) | Three AMR axes, ADC and orbital direction error |
| [Inductive and resonant pickups](modules/magnetic-pickups.md) | Search-coil transfer and noise with a coupled flux-feedback winding, modal Lorentz force, differential capacitance and Brownian field |

## Structural mechanics

| | |
|---|---|
| [Thermoelectric transport and thermopiles](modules/thermopile.md) | Coupled Seebeck, Peltier and Thomson transport, steady and transient heat balance, detector noise and infrared horizon crossing |
| [Deposited pressure diaphragm](modules/pressure-readout.md) | Tension-stiffened laminate with patterned gauges and an absolute-pressure bridge compared with measured sensitivity |
| Design examples | 16 g vibration accelerometer with process tolerances, one-bar absolute bridge with three-temperature trim, packaged gyro noise budget |
| [Four-detector Earth sensor](modules/earth-horizon.md) | Spherical limb profiles over circular fields, coated Ge window and film absorption, calibrated attitude and detector noise |
| [Vacuum strip thermopile](modules/thermopile.md) | Coupled thermoelectric strip with spectral film absorption and two radiating faces |
| [Whole-angle gyroscope](modules/vibratory-gyroscope.md) | Harmonic solid-of-revolution modes, pair splitting, angular gain and sixteen charge amplifiers |
| [Perforated SOI accelerometer](modules/comb-accelerometer.md) | U-shaped suspension, perforated proof mass and differential capacitance from etched electrode profiles |
| [Pressure readouts](modules/pressure-readout.md) | Four-implant bridge, dopant and temperature scaling, pressure resolution, finite-strain diaphragm contact and capacitive readout |
| [Differential accelerometer](modules/comb-accelerometer.md) | Polygon combs, three-axis capacitance sensitivity, modulated readout and thermal noise |
| [Vibratory gyroscope](modules/vibratory-gyroscope.md) | Planar pickup matrix, regulated drive, rate and quadrature, noise budget, temperature drift, mode matching and overlapping Allan deviation |
| [Reduced-model losses](modules/resonator-losses.md) | Per-mode loss budget, pressure and temperature sweeps, thermal motion in circuit noise spectra and transients |
| Linear elasticity | static, eigenfrequency and frequency-domain studies of isotropic and anisotropic solids |
| Time domain | explicit (central differences, on the device); implicit (Newmark with Rayleigh damping) at any time step |
| Prestress | residual stress, temperature and loads; stress stiffening, prestressed eigenfrequencies, linear buckling |
| Damping | Rayleigh damping, material loss factors, modal quality factors |
| Large deflection | total Lagrangian with enhanced strains, Newton's method in load steps; modes about the deformed state |
| Material nonlinearity | plasticity (von Mises, isotropic and kinematic hardening); rubber (neo-Hooke, Mooney-Rivlin, Yeoh); viscoelasticity (relaxing branches, in time and in frequency); creep (Norton's law) |
| Contact | rigid stops, and faces of the structure that meet across a gap along a grid axis, without friction; with the electric field, a switch through pull-in, onto its stop and back to release |
| Rigid bodies | regions of the solid as rigid bodies with joints between them (static, modes, frequency response); rigid bodies with joints and springs in time, at any rotation |
| Beams, plates, shells | as models of their own: frames of beams with links and joints (static, modes, buckling, frequency response); layered plates, membranes and flat shells (static, modes, buckling) |
| Fatigue and fracture | stress-life curves with mean stress and Miner's rule; Weibull's failure probability of a brittle part; the energy release rate of a crack |

## MEMS

| | |
|---|---|
| Electrostatics | capacitance matrices, floating electrodes, Maxwell-stress forces |
| Electromechanics | a moving mesh in the gap, bias points, the pull-in voltage, spring softening of each mode |
| Small-signal response | the frequency response of a biased device, linearised about the bias in the basis of the modes with the field's stiffness between them; also as an equivalent circuit |
| Piezoelectricity | static, eigenfrequency (resonance and anti-resonance, coupling), frequency domain with the loss tangents of permittivity, coupling and stiffness, and time domain driven by a voltage |
| Piezoresistivity | the resistivity tensor under stress, bridge outputs; doped silicon in the library |
| Electrostriction and ferroelectrics | strain quadratic in the field; polarization loops with their charge, energy loss and butterfly strain |
| Thermoelastic damping | as a perturbation of each mode |
| Gas films | squeeze-film damping (linearised Reynolds equation, rarefaction), perforated plates as a leaking film or with their holes resolved, slide-film damping (Couette and Stokes flow with slip) |
| Anchor loss | perfectly matched layers in the modal study and in the frequency response |
| Thermal actuation | Joule heating, conduction and thermal expansion as one chain; properties that follow the temperature |
| Rotation | Coriolis coupling of the modes of a gyroscope in the reduced-order model; frequencies in a turning frame with centrifugal softening |
| Fluid and structure | slow viscous flow in the channels of a device, its forces on the structure, and the deformed channel back into the flow until both agree |
| Circuits | equivalent circuits of single modes; reduced-order models with every terminal, the capacitance to second order, rotation and acceleration, written as SPICE subcircuits for [electronsim](guide/circuits.md) |
| Light | the shapes of a [lightsim](guide/light.md) simulation as bodies, and a deformed structure back as an index grid |

## Acoustics

| | |
|---|---|
| Pressure acoustics | frequency domain, cavity eigenmodes, time domain (Newmark) |
| Structure and fluid | the coupled frequency response: the structure loads the fluid with its acceleration, the fluid loads the structure with its pressure |
| Boundaries | plane-wave radiation, impedance walls, vibrating walls, perfectly matched layers, also around a radiating structure |
| Far field | the Helmholtz-Kirchhoff integral, in open space or in front of a baffle |
| Thermoviscous acoustics | the linearised Navier-Stokes equations for velocity, pressure and temperature; gaps and ducts as equivalent fluids (the low-reduced-frequency solution) |
| Porous absorbers | with a rigid frame (Johnson-Champoux-Allard; Delany-Bazley-Miki), or an elastic one that moves with the sound in its pores (Biot) |
| Sound in a flow | the convected wave equation with a uniform mean flow |
| Rays | refraction, reflection with absorption, a speed gradient, receivers |

## Heat, electric currents and flow

| | |
|---|---|
| Conduction | steady and transient, with convection and flux boundaries and volumetric sources |
| Radiation and phase change | radiating faces; melting and freezing with latent heat; Newton's method |
| Electric currents | stationary currents, resistance, Joule heat; a resistivity that follows the temperature |
| Flow | slow viscous flow (Stokes) with pressure, velocity and slip conditions, wall forces, flow rates |
| Heat carried by a flow | by the computed flow, in the fluid and the solids around it, or by a material that moves through the grid |

## Solvers and devices

| | |
|---|---|
| Sparse direct | faer's supernodal Cholesky and LU on the CPU: on one thread, or split into eight tasks when the elimination has a dense block of 5000 unknowns or more, which the solver reads from the structure of the matrix |
| Matrix-free | conjugate gradients, the block eigen-solver and explicit time stepping, written once against a small device interface and run on CPUs and GPUs |
| Multigrid | the matrix-free solvers are preconditioned with an aggregation multigrid cycle: tens of iterations whatever the size and the slenderness of the structure, for thin and for free structures |
| GPUs | NVIDIA (CUDA), AMD, NVIDIA and Intel (Vulkan), Apple (Metal); double precision wherever the GPU has it, and on Apple's the cycle in single precision with the residual in double on the host |
| Several GPUs | `device="cuda:0+cuda:1"` cuts the grid into slabs, one per device; every matrix-free solver runs on all of them |
| Several machines | a device of another machine joins the same way (`HOST:cuda:0`, through ssh); `run_many` shares out the studies of a sweep among machines |

The [GPU page](guide/gpu.md) has what runs where, the measured rates and
what has been run on which GPU.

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

## Interfaces

| | |
|---|---|
| Python | `import atomsim as am`: models, studies and results as NumPy arrays |
| Files | a study as JSON (`atomsim run study.json`), results as `.npy` arrays and VTK |
| Command line | `atomsim run`, `validate`, `bench`, `info`, `materials`, `worker` |
| Source | Rust, MIT licence; the linear algebra is [faer](https://crates.io/crates/faer)'s |
