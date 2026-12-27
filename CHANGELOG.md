# Changelog

## Unreleased

- Fixed the frame solver for sub-micron beams. A stiffness threshold discarded bending rotations when a beam was finely divided or shared a frame with very short members. It made 0.3 µm flexures four to several hundred times too stiff.
- Reduced circuit models now project material, thermoelastic, anchor and gas-film losses onto each mode. Package pressure and temperature set damping, Brownian noise, resonance and electrode dilation.
- Added gyroscope drive regulation, quadrature detection, frequency tuning and overlapping Allan deviation. Planar pickups project full stiffness and mass onto the measured axes.
- Added a solid-of-revolution study for harmonic modes, signed angular gain and first-order frequency splitting. A fused-silica birdbath example compares resonance and turntable scale with measurements and reads sixteen charge amplifiers. A separate example compares a packaged gyro with a spacecraft rate budget.
- Added differential accelerometer readout and frame acceleration pickup. A perforated array example compares resonance and sensitivity with measurements and varies the etched gaps, spring sections and release slots. A ±16 g design sizes the springs and reports noise, bandwidth and yield over fabrication variations.
- Added prestressed diaphragm statics, four-arm piezoresistive bridges, doping and temperature dependence, and touch-mode capacitive readout. Examples compare a deposited nitride bridge with measurement and exercise temperature compensation in a one-bar absolute pressure circuit.
- Added thermoelectric transport with floating electrodes and a pressure-dependent thermopile detector. Coherent optics for absorbing films and resistive sheets set the two-face radiation and incident heating in a vacuum strip compared with electrical and infrared measurements.
- Added a sampled horizon crossing and a four-detector static Earth sensor with a coated germanium window, spectral film absorption and published atmospheric profiles. The example reports one-axis attitude error across altitude, season and detector noise.
- Added open-space magnetostatics for magnetic bodies and windings: an interface-fitted scalar-potential solver with graded exterior air, saturation, permanent magnets, inductance, force and torque.
- Added field- and flux-driven core hysteresis that follows the continuous branch through reversals and records jumps for loss integration, a comparison with a measured electrical-steel loop, classical lamination loss, annular and grid-based winding models, and multiwinding magnetic circuits.
- Added coupled-winding flux feedback and a search-coil noise spectrum and Lorentz-force pickup on the mechanical reduced model, with comparisons against published devices.
- Added a three-axis AMR head with a digitized readout and a satellite design example with thermal calibration and torquer disturbance.
- Added a permalloy bridge with strip rotation, flipping and offset straps, noise and an instrumentation-amplifier circuit.
- Added a ring-core fluxgate example with a tuned pickup, closed-loop circuit and comparisons with a six-wrap amorphous sensor and the winding measurements of a laminated ring. A three-axis example selects the core and windings against power, range, mass and electronics-noise requirements.
- CPU validation includes ring and hemispherical modes, film and sheet absorption, a spherical viewing cone and a measured silicon shear piezocoefficient. The validation figures group all checks by deviation from reference.

## 0.1.2

- The Windows wheel carries the Vulkan backend (AMD, NVIDIA and Intel GPUs),
  as the Linux wheels do. It was CPU only.
- CI runs the Vulkan kernels: the Linux test runners have Mesa's software
  Vulkan driver, and the smoke test runs a wave and a static study on it and
  compares them with the CPU (`SMOKE_SOFTWARE_GPU=1` includes software
  devices, which it otherwise leaves out).
- The command ends quietly when the program reading its output stops early
  (`atomsim --help | head`), instead of with a panic and a Python traceback.

## 0.1.1

- Heat: radiating faces (`am.Radiation`), thermal conductivities that follow
  the temperature and materials that melt and freeze with latent heat
  (`phase_change`), solved by Newton's method; `reference` sets the absolute
  temperature of a study's zero. Boundary conditions have constructors
  (`am.FixedTemperature`, `am.HeatFlux`, `am.Convection`, `am.HeatSource`).
- Temperature coefficients of stiffness, resistivity and thermal
  conductivity; `am.Model(..., temperature=T)` builds a model at a
  temperature; `joule` solves current and temperature together when the
  resistivity follows the temperature.
- Piezoelectric frequency response with the loss tangents of the
  permittivity (`dielectric_loss`) and of the coupling (`piezo_loss`).
- `am.modal(..., rotation=[wx, wy, wz])`: the frequencies in a turning
  frame, with Coriolis coupling and centrifugal softening.
- Acoustics: absorbing layers (`pml=am.Pml(...)`), also around a radiating
  structure; the pressure outside the grid (`far_field=am.FarField(...)`,
  in open space or in front of a baffle); sound in time
  (`am.acoustic_transient`); fluids in narrow gaps and ducts with their
  viscous and thermal boundary layers (`narrow`) and porous absorbers
  (`porous`); a uniform mean flow (`flow`); and rays through large spaces
  (`am.ray_acoustics`). Acoustic conditions have constructors
  (`am.SoundRadiation`, `am.Impedance`, `am.FixedPressure`,
  `am.WallAcceleration`).
- MEMS: the response of a biased device to a small voltage
  (`am.bias_response`); piezoresistors (`am.piezoresistive`, doped silicon
  in the library); electrostriction (`am.electrostriction`) and
  ferroelectric hysteresis (`am.ferroelectric`); slide-film damping
  (`am.SlideFilm`) and perforated plates (`am.Perforation`) in the modal
  study; absorbing layers in the frequency response (`am.harmonic(...,
  pml=...)`), checked in three dimensions.
- Nonlinear statics (`am.nonlinear`): large deflection; plasticity (von
  Mises, isotropic and kinematic hardening); rubber-like solids (neo-Hooke,
  Mooney-Rivlin, Yeoh); relaxation and creep in time; contact with rigid
  stops (`am.Stop`) and between faces across a gap (`am.Contact`); the modes
  about a deformed state. `am.bias` with stops follows a switch through
  pull-in, onto its stop and back to its release. Materials that relax also
  do so in the frequency response.
- Fatigue and fracture: `am.fatigue` (stress-life curves with mean stress,
  Miner's rule, Weibull's failure probability of a brittle structure) and
  `am.fracture.energy_release_rate` for a crack.
- Structures without a grid: `am.Frame` (Timoshenko beams with rigid links,
  joints, springs and lumped masses: static, modes, buckling, frequency
  response) and `am.Plate` (thin layered plates, membranes and flat shells:
  static, modes under prestress, buckling).
- Rigid bodies: `am.Connector` makes a region of the solid one rigid body
  (a proof mass, a face that stays plane, the pad a torque acts on) and
  `am.Joint` joins two of them (hinge, slider, ball, weld), in the static,
  modal and frequency-response studies; `am.Multibody` steps rigid bodies
  with joints, springs and gravity in time, at any rotation.
- Flow: `am.flow` solves slow viscous flow in the channels of a model
  (`am.Opening`, `am.WallVelocity`, `am.SlipWall`), its forces on the
  structure, the structure's deformation back into the flow (`two_way`), and
  the heat it carries (`heat`); `am.thermal(..., velocity=...)` for a
  material that moves through the grid.
- `am.thermoviscous`: sound in a gas with viscosity and heat conduction in
  full (the linearised Navier-Stokes equations).
- Piezoelectric devices in time: `piezo_transient` steps the coupled
  equations under a voltage waveform on a terminal (Newmark, any time step)
  and returns the motion, the fields and the charge. `piezo_harmonic` returns
  the motion per volt at each frequency (probes and whole fields) with the
  admittance; `piezo_admittance` takes `probes` and `fields` too.
- Examples: a piezoelectric loudspeaker for the ear (`mems_speaker.py`: the
  flaps, the sound pressure level in the closed ear canal, a tone burst in
  time), a scanning micromirror (`micromirror.py`: torsion, air damping,
  pull-in, a resonant scan in time), a grating light valve
  (`grating_light_valve.py`: the ribbons here, their diffraction orders in
  lightsim's FDTD, the light against the voltage), and the gyroscope run in
  time (drive start-up, then the chip turns). Three of them write an
  animated image of the motion (`--animate`).
- The matrix-free solvers are preconditioned with multigrid: aggregates of
  nodes that move as rigid bodies make a coarse model of the structure,
  which is factorised, and a cycle smooths on the device around its
  solution. Conjugate gradients then take tens of iterations whatever the
  size and the slenderness of the structure (a plate 75 times wider than
  thick: 34 against 14 815 with the diagonal), and the block eigen-solver
  finds the modes of thin and of free structures, which it did not with
  the diagonal. `preconditioner="jacobi"` gives the diagonal back. The
  block eigen-solver makes its search directions orthonormal on the device
  and ends at the tolerance or where rounding leaves nothing of a residual.
  It asks its device for the dot products of a step together and for its
  combinations of vectors in one pass: a CPU reads the vectors once for all
  of them, a GPU answers a batch in one read-back, a worker in one message.
- Parts of any shape: `am.Mesh.from_stl("part.stl", scale=1e-3)` (or
  `am.Mesh(vertices, triangles)`, `{"type": "stl", ...}` in a study file)
  fills what a closed surface of triangles encloses, with partly filled
  cells where the surface cuts them.
- Porous absorbers with an elastic frame (Biot's model): a `frame` in
  `porous` makes the skeleton of a foam part of the structure, with its
  wave, its resonance and its coupling to the sound in the pores.
- `method="auto"` takes the iteration with the multigrid cycle for a static
  study of 300 000 nodes or more on a CPU too (0.1.0 factorised whatever the
  size).
- On a GPU in single precision (Apple's) the conjugate gradients with the
  multigrid cycle solve thin structures too: the GPU computes the cycle, the
  host keeps the residual and the search directions in double precision.
  0.1.0 ended such a solve with an error that named the direct solver.
- Several devices as one: `device="cuda:0+cuda:1"` cuts the grid into
  slabs, one per device, and every solver of the device (conjugate
  gradients, the block eigen-solver, explicit time stepping) runs on all of
  them; `2*cuda:0+cuda:1` gives the first twice the share. A device may be
  on another machine: `device="cuda:0+HOST:cuda:0"` starts `atomsim worker`
  on `HOST` through ssh.
- Explicit studies step with the kernel that fuses the operator and the
  update (one pass over the grid per step), which only the benchmark used
  in 0.1.0: 8 to 10 % faster on a GPU.
- `examples/accelerometer.py --fine`: the layout on three grids up to
  900 000 nodes, solved without a factorisation.
- The command refuses an option it does not have, an option without its
  value and a word too many (exit status 2, nothing runs). 0.1.0 passed over
  them: a misspelt `--device` ran the study on the default device.
  `atomsim --help` prints the usage.
- A device string (`vulkan:0`, `metal:0`) names the same GPU for as long as
  the program runs: the driver is asked for its devices once. 0.1.0 asked at
  every call. On an NVIDIA GB10 (arm64 Linux, driver 580) the Vulkan driver
  stops reporting the GPU after about a dozen such requests in one process,
  and `vulkan:0` then named the next device, the software one: the results
  stayed right and the runs became slow. `cuda:0` and `device="auto"`, which
  takes CUDA on that machine, were not affected.

## 0.1.0

The first release: static, modal, frequency-response and transient
mechanics, electrostatics and pull-in, piezoelectricity, heat, acoustics and
damping, reduced-order models as circuits; the CPU, NVIDIA GPUs through CUDA,
AMD, Intel and NVIDIA GPUs through Vulkan, Apple GPUs through Metal; the
Python package with the `atomsim` command.
