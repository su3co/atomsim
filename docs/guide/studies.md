# Studies

Every study is a function of the Python package and a `type` of the
[JSON specification](../reference/json-spec.md). All take a model and
`device`, and return a `Result`. With `device="spec"` a function runs nothing
and returns the study as the file the command line runs
(`am.modal(..., device="spec").save("study.json")`), for a queue, another
machine or a program that runs atomsim for you.

## Magnetics

`am.magnetostatic` takes magnetic material laws, an applied field and winding paths on a rectilinear grid. For example, a cube with relative permeability 100 can be excited by a current loop.

```python
model = am.Model(cell=0.001)
model.add(am.Box([-0.001]*3, [0.001]*3), am.Material("core", magnetic={"permeability": 100}))
coil = dict(paths=[am.magnetics.circle([0, 0, 0], 0.003)], turns=8, wire_radius=0.0001, current=0.1)
field = am.magnetostatic(model, applied=[0, 0, 1], windings=[coil], device="cpu")
```

Field and flux histories are available through `am.magnetic_history`, `am.wound_core` and `am.wound_ring`. The sensor studies are `am.fluxgate`, `am.amr`, `am.magnetic_head` and `am.search_coil`. A mechanical ROM can include Lorentz drive and a capacitive pickup. Each study also accepts a JSON specification through the CLI. [Field studies](../modules/magnetostatics.md), [winding circuits](../modules/magnetic-cores.md), [sensor examples](examples.md).

## Solid mechanics

### Static

```python
res = am.static(model, fixed, loads)
```

Loads: `am.Force(region, [fx, fy, fz])` (a total force spread over the nodes
of a region), `am.Pressure(region, "z+", p)` (on the free faces that face a
direction), `am.Acceleration([ax, ay, az])` (gravity, inertial loads),
`am.Thermal(delta_t)` (a uniform temperature change) and
`am.ResidualStress()` (the residual stresses of the materials). Constraints:
`am.Fixed(region, dofs="xyz", value=(0, 0, 0))`; `dofs="z"` on a plane is a
sliding support or a symmetry plane.

Results: `displacement`, `stress`, `von_mises`, `reactions`, `reaction` (the
total), `strain_energy`, `max_displacement`, `max_von_mises`.

`method` chooses the linear algebra: `"direct"` factorises the stiffness on
the CPU, `"iterative"` solves by conjugate gradients on the device without
assembling it, and `"auto"` (the default) takes the first for a small model
and the second on a GPU or from 300 000 nodes on. The iteration is
preconditioned with a multigrid cycle and takes tens of steps whatever the
size and the slenderness of the structure; the result then has
`iterations`, `residual` and `preconditioner` (what it was, with the time
of its set-up and of the iteration). `preconditioner="jacobi"` gives the
plain diagonal. The modal study takes the same two arguments: its iterative
method is a block eigen-solver with the same cycle
([GPU backend](gpu.md#multigrid)).

Several studies at once, on this machine and on others:

```python
specs = [am.static(plate(t), fixed, loads, device="spec") for t in thicknesses]
results = am.run_many(specs, hosts=["local", "lab-a", "lab-b"])
```

### Modal

```python
res = am.modal(model, fixed, n_modes=6, prestress=[am.ResidualStress()])
```

Eigenfrequencies and mode shapes of unit modal mass, with the effective mass
of each mode along x, y and z. Without constraints the six rigid-body modes
come first. `shift_hz` searches around a frequency instead of from zero.

`prestress` is a list of static loads; their stress field stiffens or softens
the modes through the geometric stiffness. A negative `lambda` in the result
is a buckled state.

Three loss mechanisms add quality factors to the result (`q_thermoelastic`,
`q_film`, `q_anchor`, and the total `q`):

- `thermoelastic=True, temperature=300`: the heat conducted between the
  compressed and the stretched side of a vibrating structure.
- `film=am.SqueezeFilm(region, "z-", gap)`: the gas film between the faces of
  the structure and a wall, from the compressible Reynolds equation, with the
  effective viscosity of a rarefied gas. The film is open along its whole
  boundary, holes included. Its stiffness is `film_stiffness`. Holes too
  small or too many for the mesh go in as a property of the film,
  `perforation=am.Perforation(pitch, radius, thickness)`: each hole drains
  the cell around it, through the film and through the hole (Bao and others,
  2003), and the film leaks everywhere at that rate.
- `slide=[am.SlideFilm(region, "z-", gap)]`: the gas sheared by faces that
  move along themselves, a comb finger or a plate that slides over the
  substrate (`q_slide`). Between the face and a wall the flow is Couette's
  at low frequency, `mu A / g`, and Stokes's when the gas no longer follows
  through the whole gap; a rarefied gas slips on both walls by its mean free
  path. Without `gap` the face moves in open gas.
- `pml={"thickness": [[lo, hi], [lo, hi], [lo, hi]], "strength": 6}`:
  absorbing layers at the outer faces of the grid; the complex frequency of
  the mode with the layers in place gives the anchor loss.

`rotation=[wx, wy, wz]` (rad/s) adds `rotating_frequencies`: the
frequencies seen from a frame that turns at that rate, as a gyroscope's
resonator does. The Coriolis force couples the modes and splits a degenerate
pair (a ring, a disc, a square bar about its axis) by the turning rate times
the pair's angular gain; the centrifugal force softens every mode that moves
away from the axis. The modes of the study are the basis, so ask for all
that take part.

### Harmonic

```python
res = am.harmonic(model, fixed, loads, freqs, probes={"tip": region})
```

The complex response at each frequency. Solved directly with the loss
factors of the materials and Rayleigh damping (`alpha`, `beta`), or, with
`n_modes` and `q`, by modal superposition. `fields=[i, ...]` returns the whole
displacement field at the chosen frequency indices.

`pml=am.Pml(x=(0, t), ...)` ends the grid in absorbing layers, as in the
modal study: elastic waves that reach a layer leave, so the response is that
of a structure on a support without end. The layers are checked in one
dimension (the quality factor of a rod that radiates into a softer one) and
in three (the spherical wave of an inclusion that swells in an elastic
space, within 1 % of its closed form).

### Transient

```python
res = am.transient(model, fixed, loads, {"type": "tone_burst", "freq": 20e6, "cycles": 5},
                   duration=50e-9, probes={"a": region}, snapshots=[200, 400])
```

Explicit time stepping (central differences, lumped mass) for elastic waves,
impacts and ring-down. The time step is `cfl` times the stable one. Signals:
`step`, `sine`, `tone_burst`, `gaussian`, `ricker`, `samples`. `absorbing`
damps outgoing waves in layers at the outer faces. The result reports the
node updates per second of the run.

A slow motion of a small structure does not have to pay for the fastest wave
of its mesh: `method="implicit"` steps with the Newmark rule (average
acceleration, consistent mass, one factorisation on the CPU), which is stable
for any time step `dt` and adds no damping of its own. `alpha` and `beta`
give Rayleigh damping, `C = alpha M + beta K`:

```python
# the step response of a beam whose first mode is at f1, forty steps per period
res = am.transient(model, fixed, loads, {"type": "step"}, method="implicit", dt=1 / (40 * f1), steps=400,
                   alpha=2 * 0.05 * 2 * 3.14159 * f1, probes={"tip": tip})
```

The rule lengthens a period by `(omega dt)^2 / 12`: 0.2 % at forty steps per
period.

### Rigid connectors and joints

```python
mass = am.Connector(am.where(material="proof"), name="mass")                    # a proof mass that does not deform
pad = am.Connector(am.where(x=length), fixed="abc", force=[0, 0, 1e-6])         # a face that stays plane and upright
r = am.static(model, fixed, connectors=[pad])
print(r.connector_motion)                                                       # six numbers per body
```

A connector makes the nodes of a region one rigid body: three displacements
of a reference point (the centre of the nodes unless given) and three small
rotations about it take the place of all their unknowns. `fixed` holds some
of the six (`x y z`, and `a b c` for the rotations), `force` and `moment`
act on the reference point, `mass` and `inertia` add to those of the
material. A moment on the end of a beam bends it into an arc, `M L / E I`,
to six digits (validation).

`am.Joint(a, b, at, free)` joins two connectors at a point: the relative
motions named in `free` stay free and the rest are tied. `"c"` is a hinge
about z, `"x"` a slider along x, `"abc"` a ball, `""` a weld.

The static, modal and frequency-response studies take `connectors` and
`joints`; they are then solved directly on the CPU, on the reduced
unknowns `u = T q`, exactly.

### Nonlinear statics

```python
r = am.nonlinear(model, fixed, loads, large=True, steps=8, probes={"tip": tip})
r = am.nonlinear(model, fixed, loads, factors=[0.5, 1.0, 0.0, -1.0], probes={"end": end})    # load, unload, reverse
r = am.nonlinear(model, fixed, loads, stops=[am.Stop(under, "z-", 1e-6)], contacts=[am.Contact("z")])
r = am.nonlinear(model, fixed, loads, factors=[1.0] * 50, dt=1e-3)                            # relaxation, creep
```

One study for what the linear ones leave out. The loads and the prescribed
displacements of the supports arrive in `steps` equal parts, or follow
`factors`, with an equilibrium at each; the result has the motion of the
probes at each step (`probe_<name>`), the force that each support carries
(`reactions`, one row per step and support), the contact force, and the
last displacement, stress and plastic strain. `n_modes` adds the modes
about the last state, from its tangent stiffness.

- **Large deflection** (`large=True`). The element of the linear studies
  taken to finite displacements: the Green-Lagrange strain, with the nine
  incompatible modes kept as an enhanced displacement gradient and solved
  for inside each element. A membrane or a clamped beam stiffens as it
  deflects; a cantilever under the end load `2 E I / L^2` goes up by 0.4935
  of its length and back by 0.1607 (validation, the elastica). At small
  displacements the element is the linear one, entry for entry.
- **Plasticity**: `plasticity={"yield_stress", "hardening", "kinematic"}` on
  an isotropic material. Yield by von Mises, linear hardening that widens
  the yield surface (`hardening`) or moves it (`kinematic`, the Bauschinger
  effect), integrated by radial return at every Gauss point: a section that
  yields through part of its thickness is resolved by the points across it.
- **Rubber-like solids** (with `large`):
  `hyperelastic={"c10", "c01", "c20", "c30", "bulk"}`, the energy
  `c10 (I1 - 3) + c01 (I2 - 3) + c20 (I1 - 3)^2 + c30 (I1 - 3)^3 +
  bulk (J - 1)^2 / 2` of the volume-preserving invariants: neo-Hooke,
  Mooney-Rivlin, Yeoh. The shear modulus at small strain is
  `2 (c10 + c01)`.
- **Relaxation**: `viscoelastic=[[share, time], ...]`. Each branch holds
  that share of the stiffness (which is the unrelaxed one) and lets go of it
  with its time constant; `dt` is the time of each step. The frequency
  response uses the same data: the stiffness is multiplied by
  `1 - sum share / (1 + i w time)`.
- **Creep**: `creep={"coefficient", "exponent", "activation"}`, Norton's
  law, the rate `A s^n exp(-Q / T)` in simple tension along the deviator of
  the stress (`T` is the model's temperature). Each step of `dt` is taken in
  parts that keep the creep under a hundredth of the elastic strain it
  relieves.
- **Contact**: `am.Stop(region, face, gap)` is a rigid wall parallel to
  faces of the structure, `gap` beyond them; `am.Contact(axis)` lets faces
  of the structure that look at each other across a gap along a grid axis
  meet (the two sides of a slot, a beam over a pad), with an `offset` for a
  bump or roughness. Without friction, for faces that do not slide far along
  each other. Penalties hold the faces apart and are corrected until
  nothing penetrates.

Equilibrium is found by Newton's method with a line search along each step,
to where the forces out of balance do no more work on it. If a step fails,
take more of them.

### Fatigue and fracture

```python
r = am.fatigue(model, fixed, loads, steady=[am.ResidualStress()], ratio=0.0, target=1e9)
g = am.fracture.energy_release_rate(build, length=40e-6, step=2e-6, width=2e-6)
```

`fatigue` solves the structure under the load that repeats and reads the
stresses at the Gauss points of its elements. A material with a stress-life
curve, `fatigue={"coefficient", "exponent", "ultimate", "limit"}` (Basquin:
the amplitude survived for `n` cycles is `coefficient (2 n)^exponent`), gives
the cycles to failure of each element (`life`, `min_life`), the damage per
cycle and the `safety` factor on the stress for the life `target`. The load
swings between its peak and `ratio` times it, on top of the `steady` loads;
a mean stress costs amplitude in proportion to the ultimate strength
(Goodman; Morrow without one). For a stress in several directions the
amplitude is the von Mises stress of the amplitude tensor and the mean the
sum of the mean normal stresses. `blocks=[{"factor", "cycles"}, ...]` is a
history whose damage adds up (Miner's rule).

A brittle material, `weibull={"modulus", "scale", "reference"}`, gives the
probability that the structure breaks under the peak load
(`failure_probability`): the weakest link over its volume,
`1 - exp(-sum (s / scale)^modulus dV / reference)` on the largest principal
stress where it pulls.

A crack on the grid is a slit one cell wide. `am.fracture.energy_release_rate`
solves the structure with the slit at two lengths and returns the strain
energy gained per new crack area, `G`; `am.fracture.stress_intensity(G, E)`
is `sqrt(E' G)`. A double cantilever agrees with beam theory corrected for
the give of the arms at their root within 5 % (a test).

## Frames and plates

Structures of long beams and of thin films do not need a solid mesh. Both
of these have their own small models, solved on the CPU at once, apart from
the grid of the other studies.

### Frames

```python
frame = am.Frame("polysilicon")
anchor, tip = frame.node(0, 0), frame.node(200e-6, 0)
nodes = frame.line(anchor, tip, 8, width=2e-6, thickness=4e-6)      # a beam in eight elements
frame.fix(anchor)
r = frame.static([am.NodeForce(tip, force=[0, 1e-6, 0])])
f = frame.modal(4).frequencies
b = frame.buckling([am.Thermal(1.0)]).factors                         # the temperature rise that buckles it
```

A node has six unknowns, `x y z` and the small rotations `a b c`. A beam is
the Timoshenko element (bending in two planes with shear, torsion, tension)
with a rectangular, circular or general section; its modulus is that of its
material along its axis. `link(master, slave)` carries a node along with
another as one rigid body (a proof mass, a truss); `tie(a, b, dofs)` makes
the named unknowns of two nodes equal and leaves the rest free (`"xyzab"` is
a hinge about z, `"yzabc"` a slider along x); `release` on a beam frees an
end from its node (a pin); `mass` and `spring` add lumped masses and
springs. Loads: `am.NodeForce`, `am.LineLoad`, `am.Acceleration`,
`am.Thermal`.

`static` returns the displacements, the reactions, and for each beam its end
forces, tension and largest stress; `modal` the frequencies, with
`prestress` under the axial forces of a load; `buckling` the factors on the
loads at which the frame gives way; `harmonic` the complex response.

### Plates

```python
plate = am.Plate.rectangle(400e-6, 400e-6, 16, 16)
plate.layer("si3n4", 0.2e-6).layer("aluminum", 0.1e-6, regions=[((100e-6, 100e-6), (300e-6, 300e-6))])
plate.clamp_edges()
r = plate.static([am.Plate.pressure(100.0)])
f = plate.modal(4, prestress=[am.ResidualStress()]).frequencies
```

A thin plate of layers on a rectangular grid of the x-y plane: a diaphragm, a
membrane under tension, a stack that curls. The deflection is bicubic (the
conforming rectangle of Bogner, Fox and Schmit: a node carries the
deflection `w`, its slopes `a` and `b` and its twist `c`), the in-plane
displacements `u v` bilinear. The layers enter through lamination theory:
the stiffnesses of stretching and bending and their coupling in a stack
that is not symmetric, with the resultants of residual stress and of a
temperature rise. Layers can cover parts of the plate, and rectangles can be
cut out.

`static` returns the deflection and the force and moment resultants per
cell. `modal` with `prestress` first solves those loads and lets their
membrane forces stiffen or soften the plate: with the residual stress of a
stretched film the result is plate and membrane together,
`f^2 = f_plate^2 + f_membrane^2` for a simply supported rectangle
(validation). `buckling` gives the factors on the loads at which the plate
gives way. Supports: `clamp_edges()`, `support_edges()`, or `fix(region,
dofs)` on any line or point of the grid.

A plate is flat and thin: no curved shells, and no shear through the
thickness. A frame or a plate is its own model: it does not join the solid
grid of the other studies.

### Rigid bodies in time

```python
system = am.Multibody(gravity=[0, 0, -9.81])
rod = system.body(mass=2e-9, inertia=[1e-24, 1.7e-18, 1.7e-18], position=[50e-6, 0, 0])
system.hinge(None, rod, at=[0, 0, 0], axis=[0, 1, 0])           # None is the ground
r = system.run(dt=1e-5, steps=2000)
```

Masses joined by hinges, sliders, balls and welds, with springs, dampers,
gravity and steady forces, at any rotation: a mirror on its gimbal, a
latch, a ratchet arm. Each body has a position and an orientation (a unit
quaternion); the joints are constraints between body-fixed points and
directions, kept by forces solved for at every evaluation. Time is stepped
by the fourth-order Runge-Kutta rule, and after every step positions and
velocities are brought back onto the constraints. Joints that say the same
thing twice, as the hinges of a mechanism in a plane do, are shared out
rather than refused. The result has the position, orientation, velocity
and angular velocity of each body in time, the energy and the angular
momentum. A rod let go from the horizontal is back after
`4 sqrt(I / m g d) K(sin 45 degrees)` to six digits, with its energy kept
to seven (validation).

The bodies are rigid. A flexible structure in small motion is a frame, or
the solid model with connectors.

## Electrostatics and electromechanics

```python
terminals = [am.Terminal("ground", region_a, 0.0), am.Terminal("plate", region_b, 1.0)]
es = am.electrostatics(model, terminals)              # capacitance matrix, field, forces
pi = am.pull_in(model, fixed, terminals, travel=1.2e-6)
b = am.bias(model, fixed, terminals, scales=[5, 10, 15], n_modes=2, motional=(0, 1), q=1000)
```

A terminal is the set of nodes of a region held at one potential, driven or
floating. The field is solved in the dielectrics and in empty space;
`domain` limits the region. Materials flagged as conductors must be covered
by terminals.

`pull_in` treats the terminal voltages as a pattern and finds the factor on
them at which the equilibrium is lost. It steps the displacement of a control
point and solves for the voltage that holds each position, so it follows the
equilibrium curve through its maximum; the air mesh moves with the structure.

![Equilibrium curve of a cantilever over a ground plane](../img/pull_in.svg)

`bias` solves the equilibrium at given factors and reports the displacement,
the capacitance matrix, the modes softened by the field and, with
`motional=(mode, terminal)`, the equivalent circuit of a mode
([circuits](circuits.md)).

With `stops` or `contacts` (as in the nonlinear study) the structure may
come to rest, and each factor starts from the state of the one before. A
list of factors that rises and falls then follows a switch through its
whole hysteresis: free up to pull-in, down on its stop beyond, still down as
the voltage falls, and released where the field no longer holds it against
its spring. The rows have `touching` and `contact_force`, and the
capacitance of the closed switch. The stop must leave air between the
electrodes (a bump, a dielectric layer): the field is solved on the mesh of
the gap.

### Small-signal response at a bias

```python
r = am.bias_response(model, fixed, terminals, freqs, "plate", scale=12.0, n_modes=6, q=500,
                     probes={"tip": region})
```

The terminals are held at their voltages times `scale`, the structure takes
its equilibrium, and the equations are linearised about it in the basis of
the modes. The field is a stiffness between the modes (a full matrix: it
softens and couples them) and a force on each per volt of the terminal;
both come from central differences of the field solution on the moving
mesh. The result is the `admittance` of the terminal against frequency,
the motion of each probe per volt (`probe_<name>`, complex), the
`capacitance` at the bias, the `transduction` factor of each mode and the
`frequencies` with the field in place. Far below the first resonance the
admittance is that of the slope `dQ/dV` of the charge-voltage curve
(validation: within 0.13 % for a plate on a spring at 60 % of pull-in). The
modes must hold the motion: take more of them if the response changes.

### Reduced-order model

```python
rom = am.rom(model, fixed, terminals, n_modes=2)
```

`rom` reduces a device to what a circuit simulator needs, for any voltages on
its terminals. With modal coordinates `q` of unit modal mass it returns:

| Result | Meaning |
|---|---|
| `frequencies`, `meta["lambda"]` | the modes without field: `lambda = omega^2` |
| `coriolis[i][j]` | the vector `g = integral rho (phi_i x phi_j) dV`: a rotation rate `W` of the chip puts the force `2 W . g dq_j/dt` on mode `i`. For the two modes of a gyroscope its length is the angular gain. |
| `acceleration_capacitance[k][l][axis]` | Static derivative of terminal capacitance with respect to frame acceleration, F/(m/s²), for the retained stable modes |
| `participation[i]` | `integral rho phi_i dV` along x, y, z: an acceleration `a` of the chip puts the force `-a . participation` on mode `i` |
| `capacitance` | the capacitance matrix of the terminals, undeformed |
| `dcapacitance[i]`, `d2capacitance[i]` | its first and second derivatives along mode `i` |

The derivatives are central differences of the field solution with the air
mesh moved along the mode (by `step` of the smallest cell, 0.02 by default).
The first derivative is the transduction (force per volt squared, motional
current per velocity), the second the softening of the mode by the field.
`am.circuits.rom_netlist(rom)` writes the model as a SPICE subcircuit
([circuits](circuits.md#a-whole-device-the-reduced-order-model)).

## Piezoelectricity

```python
st = am.piezo_static(model, terminals, fixed, loads)
pm = am.piezo_modal(model, terminals, fixed, n_modes=4, port=1)
y = am.piezo_admittance(model, terminals, freqs, fixed, port=1).admittance
hr = am.piezo_harmonic(model, terminals, freqs, fixed, port=1, beta=beta, probes={"tip": region}, fields=[0])
tr = am.piezo_transient(model, terminals, {"type": "tone_burst", "freq": 2e3, "cycles": 4}, dt, steps=800, volts=10.0,
                        fixed=fixed, port=1, beta=beta, probes={"tip": region}, snapshots=[200, 400])
```

The potential is solved in the materials that have a piezoelectric matrix.
`piezo_modal` returns the resonances (terminals shorted), the anti-resonances
(terminal `port` open) and the effective coupling of each pair.
`am.circuits.bvd_fit(freqs, y)` extracts the equivalent circuit.

`piezo_harmonic` is the actuator's view of the admittance study: one volt on
terminal `port` at each frequency, and the motion it makes. `probes` returns
the displacement amplitude of regions per volt (`probe_<name>`, complex, one
row per frequency), `fields` the whole displacement field at the chosen
frequency indices (`displacement_<i>`); the admittance comes with them.
`alpha` and `beta` are the Rayleigh damping of the structure, on top of the
loss factors of the materials.

Three loss tangents of a material enter the frequency-domain studies:
`loss_factor` (the stiffness is `c (1 + i eta)`), `dielectric_loss` (the
permittivity is `eps (1 - i tan)`) and `piezo_loss` (the coupling is
`e (1 - i tan)`). The real part of the admittance is the power they take.
A clamped column far below its resonance has the loss tangent
`(tan_e + k^2 (2 tan_p + eta)) / (1 + k^2)` with `k^2 = e^2 / (c eps)`: a
validation case.

`piezo_transient` steps the coupled equations in time under a voltage on
`port`: `volts` times a signal of the transient study (`step`, `sine`,
`tone_burst`, `gaussian`, `ricker`, or `samples` for any waveform). The
displacements follow the Newmark rule, as in the implicit transient study
(any time step, no damping of its own); the potential has no inertia and
follows at once; the other driven terminals stay at 0 V. The result holds
`time`, `voltage`, `charge` (on the port; its slope is the current), the
displacement of each probe, the fields after the steps in `snapshots` and the
last field. A step response settles on the static solution and a tone on the
amplitude of `piezo_harmonic` (both are tests). With a step, damp in
proportion to the stiffness (`beta`): the fastest modes of the mesh are
excited too, and the rule leaves them ringing otherwise. The
[loudspeaker example](examples.md#mems-loudspeaker) uses both studies.

![Admittance of a thin-film resonator and of its equivalent circuit](../img/fbar_admittance.svg)

## Electrostriction and ferroelectrics

```python
relaxor = am.Material("relaxor", density=7800, young=90e9, poisson=0.3, permittivity=2000,
                      electrostriction=[2e-18, -0.6e-18])
r = am.electrostriction(model, fixed, terminals)

pzt = am.Material("pzt", density=7500, young=90e9, poisson=0.3, permittivity=500,
                  ferroelectric={"saturation": 0.3, "remanent": 0.2, "coercive": 1e7, "strain": [0.09, -0.04]})
loop = am.ferroelectric(model, terminals, scales, fixed=fixed, probes={"top": region})
```

`electrostriction` solves the field of the terminals and then the static
deformation under the strain that the field leaves in the dielectric:
`M11 E^2` along the field and `M12 E^2` across it. The strain goes with the
square of the voltage.

`ferroelectric` takes the terminals through a voltage history, `scales[step]`
times their voltages. The polarization of a ferroelectric lies along its
`axis` (z unless given) and follows a hysteresis loop: the two branches
`Ps tanh((E -/+ Ec) / 2d)`, with `d` set by the remanent polarization, and
between them the polarization stays where it is while the linear
permittivity carries the reversible part. The field equation is nonlinear in
the potential and is solved at each step by Newton's method. The result has
the charge on each terminal at each step (the loop of charge against
voltage, whose area is the energy lost per cycle), the mean polarization
and the last polarization field. With `fixed` and the coefficients
`strain=[Q11, Q12]`, the strain `Q P^2` of the polarization loads the
structure at each step: the displacement of the probes is the butterfly
loop of an actuator.

## Piezoresistors

```python
r = am.piezoresistive(model, fixed, loads, terminals, probes={"sense": region})
print(r.resistance_change)
```

The structure is solved under its loads; then the current between the
terminals, with the resistivity tensor that the stress leaves in each cell
of a piezoresistive conductor, `rho (1 + Pi : stress)`, inverted exactly.
The library has lightly doped silicon after Smith (1954): `"p_silicon"` and
`"n_silicon"` with the crystal axes along the grid, `"p_si_110"` and
`"n_si_110"` turned by 45 degrees, the usual orientation of resistors on a
(100) wafer. A probe returns the potential with and without the load: the
output of a bridge is the difference of two probes. The resistance changes
through the resistivity alone; the change of shape of the resistor, some
percent of it in silicon, is left out.

## Heat and currents

```python
bcs = [am.FixedTemperature(anchor, 0.0), am.HeatFlux(spot, "z+", 2e5), am.Convection(top, "z+", h=50.0),
       am.Radiation(top, "z+", ambient=0.0), am.HeatSource(heater, 1e12)]
t = am.thermal(model, bcs)                             # steady; dt= and steps= for transient
res = am.joule(model, terminals, bcs, fixed)           # current, heat, temperature, expansion
```

The conditions: a fixed temperature on the nodes of a region, a heat flux
(W/m^2) into free faces, convection `h (T - ambient)`, radiation
`emissivity sigma (T^4 - T_ambient^4)` to the surroundings (the emissivity
of the face's material unless one is given), and a heat source in a volume
(W/m^3). `joule` returns the potential, the currents, the resistance, the
dissipated power, the temperature and, when constraints are given, the
displacement and stress of the thermal expansion.

Temperatures are rises above 293.15 K, the temperature at which material
properties are given. `reference=0` makes them kelvin: `reference` is the
absolute temperature that the study's zero stands for, which radiation and
temperature coefficients need.

What depends on the temperature:

- Radiation, a thermal conductivity with a coefficient
  (`tc_thermal_conductivity`, `k (1 + a dT)`) and a material that melts make
  the heat problem nonlinear. It is then solved by Newton's method with a
  line search, in time by backward Euler steps.
- A material with `phase_change=[T_melt, latent_heat, half_width]` takes up
  its latent heat as it crosses the melting range (the liquid fraction rises
  linearly over `T_melt -/+ half_width`). A transient result then has the
  `liquid_fraction` at each node. The front of a melting half-space follows
  Stefan's solution within 0.2 % (validation).
- A resistivity with a coefficient (`tc_resistivity`, `rho (1 + a dT)`)
  makes `joule` solve current and temperature together: a resistor that
  heats itself carries less current than its cold resistance says. With a
  negative coefficient and a fixed voltage the heating can run away; the
  study then stops and says so.
- `am.Model(..., temperature=T)` builds the whole model at a temperature:
  stiffness (`tc_stiffness`, first and second order), resistivity and
  thermal conductivity take their values at `T`. The frequency of a silicon
  resonator against temperature is one modal study per temperature.

![A thermal actuator: temperature on the deformed shape](../img/thermal_actuator.png)

## Flow

```python
bcs = [am.Opening(am.where(x=0.0), "x-", 2000.0), am.Opening(am.where(x=length), "x+", 0.0)]
r = am.flow(model, bcs)                                              # velocity, pressure, flow rates, wall forces
r = am.flow(model, bcs, fixed=fixed, two_way=True)                   # with the structure it deforms
r = am.flow(model, bcs, heat=[am.FixedTemperature(inlet, 0.0), am.HeatFlux(heater, "z-", 1e4)])
```

Slow viscous flow through the fluid of the model, where inertia does not
count (Stokes flow, the regime of microchannels: a Reynolds number far
below one). Velocity and pressure live on the nodes of the fluid cells, both
trilinear, the pressure stabilised by a term in its gradient scaled with
the smallest edge of each cell. Walls are wherever the fluid meets anything
else, or the edge of the grid. Conditions: `am.Opening(region, face,
pressure)`, `am.WallVelocity(region, velocity)` (a wall that slides, a
given inflow) and `am.SlipWall(region, face)` (a plane of symmetry).

The result has the `velocity` and `pressure`, the volume flow out of each
opening (`flow_rates`), and the `force` of the fluid on every wall node,
which the momentum balance yields without a stress integral; `wall_force`
is its sum over the structure.

With `fixed`, the structure is solved under those forces. With `two_way`
the fluid mesh then follows the deformed structure and the flow is solved
again, to and fro until the displacement settles: a slit whose wall the
pressure lifts by a third of its height carries `(h / h0)^3` as much, within
1 % (validation).

With `heat`, the temperature is solved with the heat that the flow carries,
in the fluid and in the solids around it (conduction there), with
streamline upwinding sized so that the temperature along the stream is
exact at the nodes at any strength of flow. A material that moves bodily
through the grid is `am.thermal(..., velocity=[vx, vy, vz])`.

## Acoustics

```python
m = am.acoustic_modal(model, n_modes=6)
res = am.acoustic_harmonic(model, freqs, bcs, structure=True, fixed=fixed, loads=loads,
                           probes={"mic": region})
```

The fluid is the part of the model made of fluids (`"air"`, `"water"`).
Conditions: `am.SoundRadiation(region, face)` (a wall that plane waves leave
through), `am.Impedance(region, face, z)`, `am.FixedPressure(region, 0.0)`
(0 for an open end) and `am.WallAcceleration(region, face, accel)` (a
vibrating wall). With `structure=True` the solid of the model and the fluid
are solved together: the structure accelerates the fluid at their interface
and the pressure loads the structure.

### Open space

```python
res = am.acoustic_harmonic(model, freqs, bcs, pml=am.Pml(x=(t, t), y=(t, t), z=(0, t)),
                           far_field=am.FarField(box, points, baffle=("z", 0.0)))
```

`pml` closes the grid with absorbing layers: within the given thickness of
a face the coordinate is stretched into the complex plane, and a wave that
enters decays without reflection. A layer of half a wavelength and eight
cells leaves a standing-wave ratio of 1.0000 in a tube (validation). The
layers also serve the coupled study: a transducer radiating into a half
space.

`far_field` gives the pressure at points outside the grid, `far_pressure`
(complex, one row per frequency): the Helmholtz-Kirchhoff integral of the
solution over the faces of a box, which must lie in the fluid around every
source and body. With `baffle=("z", 0.0)` the box rests on a rigid plane
there and the plane is taken as an infinite baffle. A directivity pattern
is the far pressure on a circle of points.

### Sound in time

```python
res = am.acoustic_transient(model, {"type": "sine", "freq": f, "ramp": 2}, dt, steps=1200,
                            bcs=bcs, probes={"mic": region}, snapshots=[400, 800])
```

The pressure in time from rest: the accelerating walls follow the signal
(any signal of the transient study), radiating and impedance walls take
sound out. Newmark's rule, as in the implicit transient study: any time
step, no damping of its own. Bring a tone in over a few periods (`ramp`):
an abrupt start leaves the shortest waves of the grid ringing.

### Narrow gaps and absorbers

Sound in a gap comparable to its boundary layers, the back volume of a
microphone, a vent, the slit under a plate, loses to viscosity and to the
heat conducted into the walls. A fluid with a `narrow` section has the
complex density and compressibility of that section (the
low-reduced-frequency solution, exact for a uniform section narrower than
the wavelength):

```python
gap = am.materials.library("air").copy(name="gap", narrow={"shape": "slit", "height": 2e-6})
duct = am.materials.library("air").copy(name="duct", narrow={"shape": "circular", "radius": 5e-6})
```

Between the limits it reproduces: at low frequency Poiseuille flow (a
resistance of `12 mu / h^2` per length in a slit, `8 mu / a^2` in a duct)
with the gas compressed at constant temperature; at high frequency the free
fluid with the boundary-layer losses of the walls. The gas needs its
`viscosity`, `thermal_conductivity`, `heat_capacity` and `heat_ratio` (1.4
for air, in the library).

A porous absorber with a rigid frame is a fluid with `porous`:

```python
foam = am.materials.library("air").copy(name="foam", porous={"porosity": 0.95, "resistivity": 5e4, "tortuosity": 1.2,
                                                              "viscous_length": 20e-6, "thermal_length": 40e-6})
wool = am.materials.library("air").copy(name="wool", porous={"resistivity": 1e4})
```

With the characteristic lengths it is the model of Johnson, Champoux and
Allard; with the flow resistivity alone, the empirical one of Delany and
Bazley in Miki's form. Both studies of such fluids are frequency-domain.

The frame of a soft foam does not stay at rest: the sound in its pores
drags and squeezes it, and it carries a wave of its own. With `frame` the
absorber follows Biot's model:

```python
foam = am.materials.library("air").copy(name="foam", porous={
    "porosity": 0.97, "resistivity": 87e3, "tortuosity": 2.52, "viscous_length": 37e-6, "thermal_length": 119e-6,
    "frame": {"young": 143e3, "poisson": 0.3, "density": 31.0, "loss_factor": 0.055}})
r = am.acoustic_harmonic(model, freqs, [piston], fixed=[am.Fixed(wall)], probes={"wall": wall}, fields=[0])
```

`young`, `poisson` and `loss_factor` are those of the frame without the
fluid, `density` is the mass of the frame per volume of the foam. The frame
is then part of the structure: the study solves for its displacement and
for the pressure in the pores together (`displacement_<i>` holds the frame's
motion), `fixed` holds it where it is glued, and it joins the solids it
touches. Towards the open fluid nothing has to be said: the pressure is
continuous and the surface of the frame free. The fluid in the pores keeps
the complex density and compressibility of the rigid frame; the frame has
the density `rho_11 - rho_12^2 / rho_22` of Biot's theory and feels the
pressure gradient through the factor `phi rho_12 / rho_22 - (1 - phi)`
(the grains taken as incompressible next to the frame). A frame too stiff
and heavy to move gives the rigid absorber back. A soft one does not: 5 cm
of the foam of this example on a wall, behind 5 cm of air, has the
quarter-wave resonance of its frame near 400 Hz, and the pressure at the
wall is 0.74 times that behind a rigid frame at 200 Hz, 1.6 times at 400 Hz
and 3.6 times at 500 Hz.

### Viscosity and heat conduction in full

```python
r = am.thermoviscous(model, freqs, [am.Opening(mouth, "x-", 1.0)], probes={"end": region}, fields=[0])
```

Where a cavity is not a gap of even section, the equations of a viscous,
heat-conducting gas are solved as they stand: the linearised Navier-Stokes
equations for velocity, pressure and temperature at each frequency. Walls
hold the gas still and at their own temperature, so the viscous and thermal
boundary layers form on them as they do, whatever the shape. Conditions are
those of the flow study (the sound pressure at an opening, the velocity of
a piston, planes of symmetry); the result has the volume velocity through
each opening (`rates`, complex) and the fields. The grid has to resolve the
boundary layers, `sqrt(2 mu / (rho w))` thick, where they matter. In a slit
the result agrees with the equivalent fluid of the slit within 2 % from
1 kHz to 2 MHz, admittance and temperature (validation and unit test).

### Sound in a flow

`flow=[ux, uy, uz]` is a uniform mean flow of the fluid, slower than sound:
the convected wave equation. Waves travel at `c + u` downstream and `c - u`
upstream, and a radiating face lets them out at that speed.

### Rays

```python
res = am.ray_acoustics(room, [am.RaySource([15, 20, 4], count=100_000)], max_time=0.2,
                       receivers=[am.Receiver([25, 20, 6], 0.5)], absorption=0.3)
```

For spaces many wavelengths across, sound is followed as rays through the
fluids of the model. A ray is refracted at a face between two fluids
(Snell's law, with the transmitted share of the power), reflected by
everything that is not a fluid and beyond the critical angle (each
reflection takes the fraction `absorption`), and bent by `speed_gradient`,
the fraction per metre by which the speed of sound rises along x, y and z
(the ray equations, fourth-order Runge-Kutta). The result has each ray's
end, time, power and number of reflections, the arrivals at the receivers
(`arrival_time`, `arrival_power`: an echogram) and the `intensity` there
per watt of the source; `paths=True` returns the paths.

## Thermoelectric studies

`am.thermoelectric(model, terminals, bcs, dt=None, steps=1, initial=293.15)` uses absolute temperatures. A floating electrode in this study has zero total current. Fields include temperature, potential, Joule and Thomson heat densities, Peltier heat flux and nodal heat reactions. A time step adds terminal voltage and current histories. [Transport equations and conventions](../modules/thermopile.md).
