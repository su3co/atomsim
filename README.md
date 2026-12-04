# atomsim

**Rust-native simulation engine for MEMS, with a Python API: structural
mechanics, electrostatics, piezoelectricity, heat, acoustics and damping on
one structured grid, on CPUs and GPUs.**

atomsim is to mechanics what [lightsim](https://developer.su3labs.com/lightsim/)
is to light. A device is a stack of patterned layers on a rectilinear grid;
every physics is a sum of brick-element matrices over that grid, applied
matrix-free on a GPU (NVIDIA through CUDA; AMD, NVIDIA and Intel through
Vulkan; Apple through Metal) or assembled and factorised on a CPU. No mesher
and no external solver are involved.

![The first three flexural modes of a polysilicon cantilever](https://developer.su3labs.com/atomsim/docs/_assets/img/cantilever_modes.png)

## Status

What is in atomsim is validated against closed-form results: `atomsim
validate` runs 102 checks, all within tolerance, 85 of them within 0.02 %
([validation](https://developer.su3labs.com/atomsim/docs/validation/)). The
GPU backends agree with the CPU: their tests and the same checks pass on an
NVIDIA RTX PRO 6000 (CUDA and Vulkan, one card and two as one device), an
AMD Radeon 8065S (Vulkan) and an Apple M4 Pro (Metal) with this version, as
they did on an NVIDIA GB10 (CUDA and Vulkan) with 0.1.0. An explicit run
advances 900 million nodes per second on the RTX card, eight times the rate
of 128 CPU threads, 1.7 billion on two of them, and 200 million on the
integrated Radeon and on the M4 Pro. The static solution and the modes of a large
model are found without a factorisation of its stiffness, in tens of
iterations whatever its slenderness: a plate 500 times wider than thick,
with 1.45 million unknowns, takes 32, and an accelerometer on a grid of
900 000 nodes is solved in 2 to 3 seconds on a GPU and 4 to 6 on a CPU,
where its factorisation takes 11 minutes and 29 GB
([GPU backend](https://developer.su3labs.com/atomsim/docs/gpu/)). The
[capabilities page](https://developer.su3labs.com/atomsim/docs/features/)
lists what atomsim computes, area by area.

## Features

- **Solid mechanics:** static, eigenfrequency, frequency-domain and
  time-domain analyses (explicit and implicit) of anisotropic solids
  (single-crystal silicon in any orientation); prestress from residual
  stress, temperature or loads, with stress stiffening and buckling; large
  deflection, plasticity, rubber, viscoelasticity, creep and contact;
  fatigue and fracture.
- **Elements that bend:** eight-node bricks with incompatible modes, so one
  element through the thickness of a beam or membrane gives the bending
  stiffness of beam theory, without shear locking. Frames of beams, layered
  plates and membranes, and rigid bodies with joints are models of their
  own.
- **Electrostatics and electromechanics:** capacitance matrices, floating
  electrodes, Maxwell-stress forces, a moving mesh in the air gap, bias
  points, pull-in voltage, electrostatic spring softening, the response of a
  biased device to a small voltage, a switch through pull-in onto its stop
  and back, the equivalent circuit (Rm, Lm, Cm, C0) of a resonator, and
  reduced-order models of whole devices (several modes, every electrode,
  rotation and acceleration of the chip) written as SPICE subcircuits.
- **Piezoelectricity and its relatives:** actuation and sensing, resonance
  and anti-resonance, effective coupling, admittance curves with the
  material's loss tangents, time-domain drive, and a Butterworth-Van Dyke
  fit written as a SPICE subcircuit; piezoresistors, electrostriction and
  ferroelectric hysteresis.
- **Heat, currents and flow:** steady and transient conduction, convection,
  radiation, melting, Joule heating and thermal expansion (the chain of a
  thermal actuator); slow viscous flow in the channels of a device, its
  forces on the structure, and the heat it carries.
- **Acoustics:** cavity modes, the frequency response and the response in
  time, radiation and impedance walls, absorbing layers, the far field, the
  coupled response of a structure and the fluid it touches; the viscous and
  thermal losses of sound in narrow gaps (as equivalent fluids, or by the
  linearised Navier-Stokes equations); porous absorbers with a rigid or an
  elastic frame; sound in a flow; rays.
- **Damping:** thermoelastic dissipation, squeeze-film and slide-film
  damping (with rarefaction and perforations), anchor loss through perfectly
  matched layers, material loss factors.
- **Solvers:** sparse direct factorisations (faer) on the CPU; conjugate
  gradients, a block eigen-solver and explicit time stepping written once
  for CPUs and GPUs, preconditioned with multigrid.
- **GPUs:** kernels for CUDA and, through wgpu, for Vulkan and Metal; double
  precision wherever the GPU has it. Several GPUs share one grid
  (`device="cuda:0+cuda:1"`), also across machines (`"cuda:0+lab-b:cuda:0"`,
  through ssh), and `run_many` shares out the studies of a sweep.
- **Models:** boxes, extruded polygons, cylinders and spheres; layouts with
  a layer stack or a gdsfactory component; parts of any shape as STL files.

## Install

```bash
pip install atomsim
```

Wheels for Linux (x86-64 and arm64), macOS (Apple silicon and Intel) and
Windows (x86-64), for Python 3.10 and newer. The Linux wheels carry the CUDA
and Vulkan backends and the macOS wheels the Metal backend; the drivers are
opened at run time, so the same wheel runs on a machine without a GPU. The
Windows wheel runs on the CPU. The package also installs the `atomsim`
command (`atomsim info`, `atomsim run STUDY.json`, `atomsim validate`).

```bash
python -c "import atomsim as am; print(am.__version__, am.devices())"
atomsim validate            # the closed-form checks, on the CPU; --device cuda:0, vulkan:0 or metal:0 for a GPU
```

From source (Rust 1.99.1; for NVIDIA GPUs the CUDA 13 toolkit): see
[installing](https://developer.su3labs.com/atomsim/docs/install/).

## Example

The modes of a polysilicon cantilever, with the quality factor of the air
film under it:

```python
import atomsim as am

model = am.Model(cell=[2.5e-6, 5e-6, 1e-6])
model.add(am.Box([0, 0, 0], [200e-6, 10e-6, 2e-6]), "polysilicon")

res = am.modal(model, fixed=[am.Fixed(am.where(x=0))], n_modes=4,
               film=am.SqueezeFilm(am.where(z=0), "z-", gap=2e-6))
print(res.frequencies.round())     # Hz
print(round(res.q_film[0], 1))     # squeeze-film quality factor of the first mode
```

```text
[  67216.  335093.  421218. 1179651.]
14.6
```

`device="cuda:0"` (or `"vulkan:0"`, `"metal:0"`) runs the iterative and
time-domain solvers on a GPU, `"cuda:0+cuda:1"` on two. The
[quick start](https://developer.su3labs.com/atomsim/docs/quickstart/) continues from here.

## Links

- [Quick start](https://developer.su3labs.com/atomsim/docs/quickstart/) and [studies](https://developer.su3labs.com/atomsim/docs/studies/)
- [Examples](https://developer.su3labs.com/atomsim/docs/examples/): resonator, pressure sensor, comb drive,
  thin-film bulk acoustic resonator, thermal actuator, pull-in, RF switch,
  accelerometer, gyroscope (with its circuit model and read-out, and its
  motion in time), a piezoelectric loudspeaker for the ear (flaps, sound
  pressure in the ear canal, a tone burst in time), a scanning micromirror,
  a grating light valve (ribbons here, the diffracted light in lightsim's
  FDTD), a MEMS optical phase shifter (mechanics here, drive in electronsim,
  light in lightsim), elastic pulse, and a resonator carried into a filter
  circuit
- [Validation](https://developer.su3labs.com/atomsim/docs/validation/)
- [Capabilities](https://developer.su3labs.com/atomsim/docs/features/), area by area
- [electronsim](https://developer.su3labs.com/electronsim/), the circuit
  simulator that takes atomsim's equivalent circuits

MIT licence.
