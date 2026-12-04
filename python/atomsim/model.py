"""Models: shapes filled with materials on a rectilinear grid."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from .materials import Material, library


class Box(dict):
    """An axis-aligned box between two corners."""

    def __init__(self, min, max):
        super().__init__(type="box", min=[float(v) for v in min], max=[float(v) for v in max])

    def bounds(self):
        return self["min"], self["max"]


class Prism(dict):
    """A polygon extruded along an axis between `span[0]` and `span[1]`. The
    polygon lies in the plane of the two other axes in cyclic order (x-y for
    axis z, y-z for x, z-x for y)."""

    def __init__(self, polygon, span, axis="z"):
        super().__init__(type="prism", polygon=[[float(p[0]), float(p[1])] for p in polygon], span=[float(span[0]), float(span[1])], axis=axis)

    def bounds(self):
        return _extruded_bounds([p[0] for p in self["polygon"]], [p[1] for p in self["polygon"]], self["span"], self["axis"])


class Cylinder(dict):
    """A cylinder (a ring with `inner_radius`) along an axis."""

    def __init__(self, center, radius, span, inner_radius=0.0, axis="z"):
        super().__init__(type="cylinder", center=[float(center[0]), float(center[1])], radius=float(radius), span=[float(span[0]), float(span[1])], inner_radius=float(inner_radius), axis=axis)

    def bounds(self):
        c, r = self["center"], self["radius"]
        return _extruded_bounds([c[0] - r, c[0] + r], [c[1] - r, c[1] + r], self["span"], self["axis"])


class Sphere(dict):
    def __init__(self, center, radius):
        super().__init__(type="sphere", center=[float(v) for v in center], radius=float(radius))

    def bounds(self):
        c, r = self["center"], self["radius"]
        return [v - r for v in c], [v + r for v in c]


class Mesh(dict):
    """A closed surface of triangles: the solid is what it encloses (a part
    as CAD programs export it). `vertices` are points, `triangles` triples
    of their indices. A surface inside another is a hole."""

    def __init__(self, vertices, triangles):
        import numpy as np

        v = np.asarray(vertices, dtype=float).reshape(-1, 3)
        t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        if len(t) == 0 or t.min() < 0 or t.max() >= len(v):
            raise ValueError("a mesh needs triangles, each of three of its vertices")
        super().__init__(type="mesh", vertices=v.tolist(), triangles=t.tolist())

    @classmethod
    def from_stl(cls, path, scale=1.0, translate=(0.0, 0.0, 0.0)):
        """The surface of an STL file (binary or text): its coordinates
        times `scale` (1e-3 for a file in millimetres), then moved by
        `translate`."""
        import numpy as np

        data = Path(path).read_bytes()
        count = int.from_bytes(data[80:84], "little") if len(data) >= 84 else -1
        if count >= 0 and len(data) == 84 + 50 * count:
            rows = np.frombuffer(data, dtype=np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]), offset=84, count=count)
            v = rows["v"].reshape(-1, 3).astype(float)
        else:
            words = data.decode("utf-8", "replace").split()
            v = np.array([[float(words[i + 1]), float(words[i + 2]), float(words[i + 3])] for i, w in enumerate(words) if w == "vertex"])
        if len(v) == 0 or len(v) % 3:
            raise ValueError(f"{path} is not an STL file with triangles")
        v = v * float(scale) + np.asarray(translate, dtype=float)
        return cls(v, np.arange(len(v)).reshape(-1, 3))

    @property
    def volume(self):
        """The volume the surface encloses."""
        import numpy as np

        v, t = np.asarray(self["vertices"]), np.asarray(self["triangles"])
        return abs(float(np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum()) / 6.0)

    def bounds(self):
        import numpy as np

        v = np.asarray(self["vertices"])[np.unique(np.asarray(self["triangles"]))]
        return v.min(axis=0).tolist(), v.max(axis=0).tolist()


def _extruded_bounds(us, vs, span, axis):
    a = "xyz".index(axis)
    u, v = (a + 1) % 3, (a + 2) % 3
    lo, hi = [0.0] * 3, [0.0] * 3
    lo[a], hi[a] = min(span), max(span)
    lo[u], hi[u] = min(us), max(us)
    lo[v], hi[v] = min(vs), max(vs)
    return lo, hi


class _LightsimShape(dict):
    """A shape in lightsim's words (`poly_slab`, a `cylinder` with a length),
    passed to the solver as it is."""

    def bounds(self):
        t = self["type"]
        if t == "box":
            return list(self["min"]), list(self["max"])
        if t == "sphere":
            return [c - self["radius"] for c in self["center"]], [c + self["radius"] for c in self["center"]]
        a = int(self.get("axis", 2))
        u, v = [i for i in range(3) if i != a]          # the natural order of the other two axes
        lo, hi = [0.0] * 3, [0.0] * 3
        if t == "poly_slab":
            pts = self["vertices"]
            lo[a], hi[a] = min(self["slab_min"], self["slab_max"]), max(self["slab_min"], self["slab_max"])
            lo[u], hi[u] = min(p[0] for p in pts), max(p[0] for p in pts)
            lo[v], hi[v] = min(p[1] for p in pts), max(p[1] for p in pts)
        elif t == "cylinder":
            c, r = self["center"], self["radius"]
            lo[a], hi[a] = c[a] - self["length"] / 2, c[a] + self["length"] / 2
            for i in (u, v):
                lo[i], hi[i] = c[i] - r, c[i] + r
        else:
            raise ValueError(f"shape type {t!r} is not one both simulators share")
        return lo, hi


class Region(dict):
    """A set of nodes, elements or faces: everything inside a box (the whole
    model when no bound is given), optionally of one material."""

    def __init__(self, min=None, max=None, material=None):
        super().__init__()
        if min is not None:
            self["min"] = [float(v) for v in min]
        if max is not None:
            self["max"] = [float(v) for v in max]
        if material is not None:
            self["material"] = material


_BIG = 1.0e30


def where(x=None, y=None, z=None, material=None):
    """The region where each given coordinate equals a value or lies in a
    (low, high) range: `where(x=0)` is the plane x = 0, `where(z=(0, 2e-6),
    material="gold")` the gold between two heights."""
    lo, hi = [-_BIG] * 3, [_BIG] * 3
    for a, v in enumerate((x, y, z)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            lo[a] = hi[a] = float(v)
        else:
            lo[a], hi[a] = float(v[0]), float(v[1])
    return Region(lo, hi, material)


class Model:
    """Bodies on a grid.

    `cell` is the largest cell size (a number or one per axis). The grid
    covers `min` to `max`, by default the bounding box of the bodies widened
    by `padding` (a number or one per axis; the space around the bodies is
    where an electrostatic field or a fluid lives). Grid lines are placed on
    the flat faces of the bodies (`snap`).

    `temperature` (K) evaluates the materials at that temperature instead of
    293.15 K: stiffness, resistivity and thermal conductivity change by
    their temperature coefficients (`tc_stiffness`, `tc_resistivity`,
    `tc_thermal_conductivity`).
    """

    def __init__(self, cell, min=None, max=None, padding=0.0, snap=True, min_fill=1e-3, temperature=None):
        self.cell = [float(cell)] * 3 if isinstance(cell, (int, float)) else [float(v) for v in cell]
        self.min, self.max = min, max
        self.padding = [float(padding)] * 3 if isinstance(padding, (int, float)) else [float(v) for v in padding]
        self.snap = snap
        self.min_fill = min_fill
        self.temperature = temperature
        self.bodies = []
        self.materials = {}
        self.lines = None

    def add(self, shape, material):
        """Fill a shape with a material: a library name, a `Material`, or
        "void" to carve. Later bodies paint over earlier ones."""
        if isinstance(material, Material):
            self.materials[material.name] = material
            material = material.name
        body = dict(shape)
        body["material"] = material
        self.bodies.append((shape, body))
        return self

    def define(self, material):
        """Register a material under its name without using it yet."""
        self.materials[material.name] = material
        return self

    def set_grid(self, x, y, z):
        """Use explicit grid lines instead of the automatic grid."""
        self.lines = {"x": [float(v) for v in x], "y": [float(v) for v in y], "z": [float(v) for v in z]}
        return self

    def material(self, name):
        """The material a body refers to."""
        return self.materials.get(name) or library(name)

    def bounds(self):
        lo, hi = [math.inf] * 3, [-math.inf] * 3
        for shape, body in self.bodies:
            if body["material"] == "void":
                continue
            a, b = shape.bounds()
            lo = [min(p, q) for p, q in zip(lo, a)]
            hi = [max(p, q) for p, q in zip(hi, b)]
        if not all(math.isfinite(v) for v in lo + hi):
            raise ValueError("the model has no body")
        return lo, hi

    def spec(self):
        """The model as the solver reads it."""
        if self.lines is not None:
            grid = self.lines
        else:
            lo, hi = self.bounds()
            lo = self.min if self.min is not None else [v - p for v, p in zip(lo, self.padding)]
            hi = self.max if self.max is not None else [v + p for v, p in zip(hi, self.padding)]
            grid = {"min": [float(v) for v in lo], "max": [float(v) for v in hi], "cell": self.cell, "snap": self.snap}
        return {"grid": grid, "materials": {k: dict(v) for k, v in self.materials.items()}, "bodies": [b for _, b in self.bodies], "min_fill": self.min_fill, "temperature": self.temperature}

    def add_structures(self, structures, materials):
        """Add the structures of a lightsim simulation: `structures` is its
        list (each entry with a `shape` and a `medium`, as in a lightsim JSON
        file), `materials` maps a medium's name to the material here (a
        library name or a `Material`); media that are not in the map, or map
        to `None`, are left out (a cladding that carries no load). The shapes
        are read as they are: both simulators share them, and both paint
        later bodies over earlier ones."""
        for st in structures:
            material = materials.get(st.get("medium"))
            if material is None:
                continue
            if st["shape"].get("type") == "index_grid":
                raise ValueError(f"structure {st.get('name')!r} is an index grid, which has no outline to mesh")
            self.add(_LightsimShape(st["shape"]), material)
        return self

    @classmethod
    def from_lightsim(cls, simulation, materials, cell, **kwargs):
        """A model from a lightsim simulation: its JSON file (a path), the
        parsed file, or a list of structures. See `add_structures`."""
        if isinstance(simulation, (str, os.PathLike)):
            with open(simulation) as f:
                simulation = json.load(f)
        structures = simulation["structures"] if isinstance(simulation, dict) else simulation
        return cls(cell, **kwargs).add_structures(structures, materials)

    @classmethod
    def from_layout(cls, polygons, stack, cell, **kwargs):
        """A layered model from layout polygons.

        `polygons` maps a layer name to a list of polygons (each a list of
        (x, y) points in metres); `stack` is a list of (layer, material, z0,
        z1) in the order of fabrication. A material "void" etches.
        """
        model = cls(cell, **kwargs)
        for layer, material, z0, z1 in stack:
            for poly in polygons.get(layer, []):
                model.add(Prism(poly, (z0, z1)), material)
        return model

    @classmethod
    def from_gdsfactory(cls, component, stack, cell, **kwargs):
        """A layered model from a gdsfactory component: `stack` is a list of
        ((layer, datatype), material, z0, z1) with heights in metres.
        Needs gdsfactory (`pip install atomsim[gds]`)."""
        polys = {}
        for layer, plist in component.get_polygons_points(by="tuple").items():
            polys[tuple(layer)] = [[(float(x) * 1e-6, float(y) * 1e-6) for x, y in p] for p in plist]
        return cls.from_layout(polys, [(tuple(l), m, z0, z1) for l, m, z0, z1 in stack], cell, **kwargs)
