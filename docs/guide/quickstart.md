# Quick start

A model is a set of bodies on a grid; a study is a function that takes the
model and returns arrays. This page builds a cantilever, finds its modes,
loads it and sweeps it through its first resonance.

## A model

```python
import atomsim as am

model = am.Model(cell=[2.5e-6, 5e-6, 1e-6])            # largest cell size per axis (m)
model.add(am.Box([0, 0, 0], [200e-6, 10e-6, 2e-6]), "polysilicon")
```

Lengths are in metres, everything else in SI units. `"polysilicon"` is a
material of the [library](../modules/materials.md); `am.Material(...)` defines
another. The grid covers the bounding box of the bodies, with grid lines on
their flat faces. Later bodies paint over earlier ones, and the material
`"void"` carves, so a layout is a list of shapes in the order of fabrication:
`am.Box`, `am.Prism` (an extruded polygon), `am.Cylinder` (or ring) and
`am.Sphere`.

A part of any shape comes as the closed surface of triangles that CAD
programs export:

```python
part = am.Mesh.from_stl("housing.stl", scale=1e-3)     # a file in millimetres
model.add(part, "silicon")
```

What the surface encloses is filled (`part.volume` is that volume, from the
surface itself); a surface inside another is a hole. `am.Mesh(vertices,
triangles)` takes the triangles directly. Cells that the surface cuts are
partly filled, as under the curved shapes above: lines along z, sixteen to a
cell, cross the surface where they enter and leave the solid.

## Modes

```python
clamp = [am.Fixed(am.where(x=0))]                      # hold every node of the plane x = 0
res = am.modal(model, fixed=clamp, n_modes=4,
               film=am.SqueezeFilm(am.where(z=0), "z-", gap=2e-6))
print(res.frequencies.round())
print(round(res.q_film[0], 1))
```

```text
[  67216.  335093.  421218. 1179651.]
14.6
```

`am.where(x=0)` is a region: every node whose coordinates match. Regions
select the nodes of constraints, loads, electrodes and probes;
`am.where(z=(0, 2e-6), material="gold")` is the gold between two heights.

The result holds scalars and small tables in `res.meta` and fields in
`res.arrays`; every entry is also an attribute. `res.modes` has the shape
(modes, nx, ny, nz, 3): the displacement of every node of the grid, normalised
to unit modal mass. The film argument adds the quality factor of the air
squeezed under the beam (the second frequency, 335 kHz, is the in-plane mode).

## A load

```python
tip = am.where(x=200e-6)
load = am.static(model, clamp, [am.Force(tip, [0, 0, -1e-7])])
print(load.max_displacement, load.max_von_mises, load.solver)
print(load.at("displacement", [200e-6, 5e-6, 1e-6]))
```

```text
2.4920410876053946e-07 1443429.9836825982 sparse direct
[-8.53494343e-21  3.95642159e-18 -2.49197041e-07]
```

Beam theory gives `F L^3 / (3 E I) = 2.50e-7` m for this beam. `res.stress`
holds the six stress components at the centre of every element and
`res.von_mises` the equivalent stress.

## A frequency sweep

```python
import numpy as np

freqs = np.linspace(60e3, 75e3, 7)
h = am.harmonic(model, clamp, [am.Force(tip, [0, 0, 1e-9])], freqs,
                n_modes=4, q=500, probes={"tip": tip})
print(np.abs(h.probe_tip[:, 2]))
```

```text
[1.19748558e-08 1.79328946e-08 3.73488122e-08 2.78247271e-07
 2.85332869e-08 1.47321226e-08 9.80108860e-09]
```

`probes` names regions; `h.probe_tip` is the mean complex displacement of the
region at each frequency, here by superposition of four modes with a quality
factor of 500. Without `n_modes` the response is solved directly with the
loss factors of the materials.

## Files and pictures

```python
res.save("cantilever")                 # meta.json and one .npy file per array
res.to_vtk("cantilever.vtk")           # every field on the grid, for ParaView
am.plot.deformed(res, mode=0, component="z")
```

![The first three flexural modes](../img/cantilever_modes.png)

## Devices

Every study takes `device`: `"cpu"`, a GPU (`"cuda:0"`, `"vulkan:0"`,
`"metal:0"`: `atomsim.devices()` lists them), or `"auto"` (the default).
`"auto"` uses a GPU only when the model is large enough to gain from it.
Several devices share one grid (`"cuda:0+cuda:1"`), also across machines
(`"cuda:0+lab-b:cuda:0"`); see [GPU backend](gpu.md). The command line runs
the same studies from JSON:
`atomsim run study.json` ([reference](../reference/json-spec.md)).

Next: the [studies](studies.md), one by one, and the
[examples](examples.md).
