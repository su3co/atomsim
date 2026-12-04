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

Version 0.1.0 is the first release. What is in it is validated against
closed-form results: `atomsim validate` runs 20 checks, all within tolerance,
most within 0.02 % ([validation](https://developer.su3labs.com/atomsim/docs/validation/)). The GPU backends
agree with the CPU on an NVIDIA RTX PRO 6000 and a GB10 (CUDA), an AMD
Radeon 8065S (Vulkan) and an Apple M4 Pro (Metal): their tests and the same
checks pass there. An explicit run advances 900 million nodes per second on
the RTX card, eight times the rate of 128 CPU threads, and 200 million on
the integrated Radeon and on the M4 Pro
([GPU backend](https://developer.su3labs.com/atomsim/docs/gpu/)). The
[feature table](https://developer.su3labs.com/atomsim/docs/features/) says what is covered against the modules of
a commercial multiphysics package, and what is not yet.

## Features

- **Solid mechanics:** static, eigenfrequency, frequency-domain and explicit
  time-domain analyses of anisotropic solids (single-crystal silicon in any
  orientation); prestress from residual stress, temperature or loads, with
  stress stiffening and buckling.
- **Elements that bend:** eight-node bricks with incompatible modes, so one
  element through the thickness of a beam or membrane gives the bending
  stiffness of beam theory, without shear locking.
- **Electrostatics and electromechanics:** capacitance matrices, floating
  electrodes, Maxwell-stress forces, a moving mesh in the air gap, bias
  points, pull-in voltage, electrostatic spring softening, the equivalent
  circuit (Rm, Lm, Cm, C0) of a resonator, and reduced-order models of whole
  devices (several modes, every electrode, rotation and acceleration of the
  chip) written as SPICE subcircuits.
- **Piezoelectricity:** actuation and sensing, resonance and anti-resonance,
  effective coupling, admittance curves, and a Butterworth-Van Dyke fit
  written as a SPICE subcircuit.
- **Heat and currents:** steady and transient conduction, convection, Joule
  heating, thermal expansion: the chain of a thermal actuator.
- **Acoustics:** cavity modes, radiation and impedance walls, and the coupled
  response of a structure and the fluid it touches.
- **Damping:** thermoelastic dissipation, squeeze-film damping (compressible
  Reynolds equation with rarefaction), anchor loss through perfectly matched
  layers, material loss factors.
- **GPU:** the lattice operator, conjugate gradients, the block eigen-solver
  and explicit time stepping as kernels for CUDA and, through wgpu, for
  Vulkan and Metal; double precision wherever the GPU has it.
- **Layouts:** models from polygons on layers with a layer stack, or from a
  gdsfactory component.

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
time-domain solvers on a GPU. The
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
- [Features against a commercial multiphysics package](https://developer.su3labs.com/atomsim/docs/features/)
- [electronsim](https://developer.su3labs.com/electronsim/), the circuit
  simulator that takes atomsim's equivalent circuits

MIT licence.
