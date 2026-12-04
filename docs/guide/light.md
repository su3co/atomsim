# Structures and light

A structure that moves changes the light that passes through it or beside
it: a suspended waveguide, a tunable gap, a membrane. atomsim and
[lightsim](https://github.com/su3co/lightsim) meet in two files-and-arrays
steps, one in each direction. Neither package needs the other installed.

## From a lightsim simulation to a model

The structures of a lightsim simulation (its JSON file, or the list under
`structures`) are bodies here. The shapes are the same in both simulators
(`box`, `sphere`, `cylinder`, and the extruded polygon that lightsim calls
`poly_slab`), and both paint later structures over earlier ones. What
differs is the material: an optical medium has no stiffness, so a map says
which material each medium is, and media that are left out (a cladding, the
air) are not meshed.

```python
import atomsim as am

um = 1e-6
structures = [
    {"name": "clad", "medium": "air", "shape": {"type": "box", "min": [-1 * um, -1 * um, -1 * um], "max": [21 * um, 1 * um, 1 * um]}},
    {"name": "wire", "medium": "si", "shape": {"type": "poly_slab", "slab_min": 0.0, "slab_max": 0.22 * um,
                                               "vertices": [[0, -0.225 * um], [20 * um, -0.225 * um], [20 * um, 0.225 * um], [0, 0.225 * um]]}},
]
model = am.Model.from_lightsim({"structures": structures}, {"si": "silicon"}, cell=[0.5 * um, 0.075 * um, 0.11 * um])
ends = [am.Fixed(am.where(x=0)), am.Fixed(am.where(x=20 * um))]
modes = am.modal(model, ends, n_modes=2, device="cpu")
print([f"{f / 1e6:.2f}" for f in modes.frequencies])
```

```text
['4.26', '8.69']
```

The wire of the optical simulation, released over 20 um and clamped at both
ends, vibrates at 4.26 MHz out of the plane and at 8.69 MHz in it.
`am.Model.from_lightsim("sims/through.json", ...)` reads the file itself;
`model.add_structures(structures, materials)` adds to a model that already
has bodies (an electrode, an anchor).

## From a result to an index grid

`am.optics.index_grid(result, index, spacing, displacement=...)` samples the
refractive index of the model on a regular grid: `index` maps material names
to indices, and with `displacement` (a nodal field of the result, or `True`
for its `displacement`) every sample takes the material that the
displacement carried there. lightsim takes the samples as a structure:

```python
import numpy as np

res = am.static(model, ends, [am.Pressure(am.where(material="silicon"), "y-", 2e5)], device="cpu")
g = am.optics.index_grid(res, {"silicon": 3.4777}, 10e-9, displacement=True,
                         min=[10 * um, -0.6 * um, 0.11 * um], max=[10 * um, 0.6 * um, 0.11 * um])
across = np.linspace(-0.6, 0.6, g["n"].shape[1])           # um, across the wire at mid-length
inside = across[g["n"][0, :, 0] > 2]
print(f"the wire spans {inside[0]:.2f} to {inside[-1]:.2f} um")

# in lightsim: sim.add_structure(ls.IndexGrid(g["min"], g["max"], n=g["n"]), medium)
```

```text
the wire spans -0.14 to 0.30 um
```

The pressure on the side of the wire moves it by 83 nm at mid-length, and
the samples show it there. A cell that a body fills in part contributes in
proportion (the permittivities are averaged by volume). The
[phase shifter](examples.md#mems-phase-shifter-structure-drive-and-light)
example uses both directions and checks the index-grid route against a mode
solved on the exact outline.

Where the motion of a structure is one number, the optical run can simply be
built for each value of it. The
[grating light valve](examples.md#grating-light-valve-structure-and-light)
example works that way: atomsim gives the deflection of a ribbon against
the voltage, lightsim runs one period of the grating in its
finite-difference time-domain solver for each deflection and splits the
reflected field into diffraction orders, and the two together give the
light against the voltage.
