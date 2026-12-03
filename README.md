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

![The first three flexural modes of a polysilicon cantilever](docs/img/cantilever_modes.png)

## Status

Version 0.1.0 is a private preview. What is in it is validated against
closed-form results: `atomsim validate` runs 20 checks, all within tolerance,
most within 0.02 % ([validation](docs/validation.md)). The GPU backends
agree with the CPU on an NVIDIA RTX PRO 6000 and a GB10 (CUDA), an AMD
Radeon 8060S (Vulkan) and an Apple M4 Pro (Metal): their tests and the same
checks pass there. An explicit run advances 900 million nodes per second on
the RTX card, eight times the rate of 128 CPU threads, and 200 million on
the integrated Radeon and on the M4 Pro
([GPU backend](docs/guide/gpu.md)). The
[feature table](docs/features.md) says what is covered against the modules of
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

atomsim is not on PyPI yet. Build it from source (Rust 1.99.1; for NVIDIA
GPUs, CUDA 13):

```bash
pip install maturin
maturin develop --release                           # CPU
maturin develop --release --features cuda,vulkan    # Linux: NVIDIA through CUDA; AMD, NVIDIA, Intel through Vulkan
maturin develop --release --features metal          # macOS: Apple GPUs
cargo build --release -p atomsim-cli                # the `atomsim` command (same --features)
```

It builds and passes its tests and its validation suite on Linux (x86_64 and
aarch64), macOS (Apple silicon and Intel) and Windows (x86_64): the `wheels`
workflow builds a wheel for each (the Linux ones with the CUDA and Vulkan
backends, the macOS ones with the Metal backend; the drivers are loaded at
run time), installs it in a clean environment with Python 3.10 and 3.14 and
runs the tests there on the CPU, and on the runner's Metal device on macOS.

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
[quick start](docs/guide/quickstart.md) continues from here.

## Links

- [Quick start](docs/guide/quickstart.md) and [studies](docs/guide/studies.md)
- [Examples](docs/guide/examples.md): resonator, pressure sensor, comb drive,
  thin-film bulk acoustic resonator, thermal actuator, pull-in, RF switch,
  accelerometer, gyroscope (with its circuit model and read-out), a MEMS
  optical phase shifter (mechanics here, drive in electronsim, light in
  lightsim), elastic pulse, and a resonator carried into a filter circuit
- [Validation](docs/validation.md)
- [Features against a commercial multiphysics package](docs/features.md)
- [electronsim](https://developer.su3labs.com/electronsim/), the circuit
  simulator that takes atomsim's equivalent circuits

MIT licence.
