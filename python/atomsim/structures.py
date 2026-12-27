"""Structures without a grid: frames of beams, and thin layered plates.

A suspension of long beams, a diaphragm two hundred times wider than thick:
their mid-lines and mid-surfaces carry what a solid mesh needs many cells
for. Both solve on the CPU in a fraction of a second.

    frame = am.Frame("polysilicon")
    a, b = frame.node(0, 0), frame.node(200e-6, 0)
    frame.beam(a, b, width=2e-6, thickness=4e-6)
    frame.fix(a)
    r = frame.static([am.NodeForce(b, force=[0, 1e-6, 0])])

    plate = am.Plate.rectangle(400e-6, 400e-6, 16, 16)
    plate.layer("si3n4", 0.5e-6)
    plate.clamp_edges()
    r = plate.static([plate.pressure(100.0)])
"""

from __future__ import annotations

import json

import numpy as np

from . import _core
from .materials import Material
from .result import Result


def NodeForce(node, force=(0.0, 0.0, 0.0), moment=(0.0, 0.0, 0.0)):
    """Load of a frame: a force (N) and a moment (N m) on a node."""
    return {"type": "force", "node": int(node), "force": [float(v) for v in force], "moment": [float(v) for v in moment]}


def LineLoad(beam, load):
    """Load of a frame: a force per length (N/m, global axes) along a beam."""
    return {"type": "line", "beam": int(beam), "load": [float(v) for v in load]}


def _run(study):
    meta, arrays = _core.run(json.dumps({"study": study}), "cpu")
    return Result(json.loads(meta), dict(arrays), study)


class Frame:
    """Beams between nodes, with rigid links, joints, springs and lumped
    masses. Each node has six unknowns, named `x y z` (displacements) and
    `a b c` (small rotations about x, y, z)."""

    def __init__(self, material="polysilicon", shear=True):
        self.material = material.name if isinstance(material, Material) else material
        self.materials = {material.name: material} if isinstance(material, Material) else {}
        self.shear = shear
        self.nodes, self.beams, self.masses, self.springs, self.links, self.ties, self.supports = [], [], [], [], [], [], []

    def define(self, material):
        """Register a material under its name."""
        self.materials[material.name] = material
        return self

    def node(self, x, y, z=0.0):
        """Add a node; returns its number."""
        self.nodes.append([float(x), float(y), float(z)])
        return len(self.nodes) - 1

    def beam(self, a, b, width=None, thickness=None, radius=None, section=None, material=None, up=None, release=("", "")):
        """A beam from node `a` to node `b`; returns its number.

        The section is a rectangle (`width` across, `thickness` towards
        `up`, the global z axis unless given), a circle (`radius`) or
        `section={"area", "iy", "iz", "j"}`. `release` frees unknowns of the
        two ends from their nodes, in the axes of the beam: `("", "bc")`
        pins the far end."""
        if section is not None:
            sec = {"shape": "general", **section}
        elif radius is not None:
            sec = {"shape": "circle", "radius": float(radius)}
        else:
            sec = {"shape": "rectangle", "width": float(width), "thickness": float(thickness)}
        if isinstance(material, Material):
            self.materials[material.name] = material
            material = material.name
        self.beams.append({"nodes": [int(a), int(b)], "material": material or self.material, "section": sec, "up": None if up is None else [float(v) for v in up], "release": list(release)})
        return len(self.beams) - 1

    def line(self, a, b, parts, **beam):
        """A beam from `a` to `b` in `parts` equal elements (a mode needs
        several along each beam). Returns the nodes along it, ends included."""
        pa, pb = np.asarray(self.nodes[a]), np.asarray(self.nodes[b])
        along = [a] + [self.node(*(pa + (pb - pa) * i / parts)) for i in range(1, parts)] + [b]
        for p, q in zip(along[:-1], along[1:]):
            self.beam(p, q, **beam)
        return along

    def mass(self, node, mass, inertia=(0.0, 0.0, 0.0)):
        """A lumped mass (kg) on a node, with moments of inertia about the
        global axes (kg m^2)."""
        self.masses.append({"node": int(node), "mass": float(mass), "inertia": [float(v) for v in inertia]})
        return self

    def spring(self, node, stiffness, to=None):
        """A spring from a node to the ground, or to node `to`: six
        stiffnesses (three in N/m, three in N m/rad) along the global axes."""
        self.springs.append({"node": int(node), "to": None if to is None else int(to), "stiffness": [float(v) for v in stiffness]})
        return self

    def link(self, master, slave):
        """A rigid link: `slave` moves with `master` as one rigid body."""
        self.links.append({"master": int(master), "slave": int(slave)})
        return self

    def tie(self, a, b, dofs):
        """A joint between two nodes at the same place: the unknowns in
        `dofs` are equal, the others free. `"xyzab"` is a hinge about z,
        `"yzabc"` a slider along x."""
        self.ties.append({"nodes": [int(a), int(b)], "dofs": dofs})
        return self

    def fix(self, node, dofs="xyzabc"):
        """Hold unknowns of a node (all six: an anchor)."""
        self.supports.append({"node": int(node), "dofs": dofs})
        return self

    def spec(self, analysis, **more):
        return {"type": "frame", "analysis": analysis, "nodes": self.nodes, "beams": self.beams, "masses": self.masses, "springs": self.springs, "links": self.links, "ties": self.ties,
                "supports": self.supports, "materials": {k: dict(v) for k, v in self.materials.items()}, "shear": self.shear, **more}

    def static(self, loads):
        """Displacements and rotations of the nodes (`displacement`, six
        each), `reactions`, and for each beam its end forces in its own axes
        (`end_forces`), its `tension` and its largest normal `stress`.
        Loads: `NodeForce`, `LineLoad`, `am.Acceleration`, `am.Thermal`."""
        return _run(self.spec("static", loads=list(loads)))

    def modal(self, n_modes=6, prestress=()):
        """Frequencies and shapes; with `prestress`, under the axial forces
        of those loads (tension stiffens, compression softens)."""
        return _run(self.spec("modal", n_modes=n_modes, prestress=list(prestress)))

    def buckling(self, loads, n_modes=1):
        """The factors on the loads at which the frame buckles (`factors`,
        the smallest first), with the shapes."""
        return _run(self.spec("buckling", loads=list(loads), n_modes=n_modes))

    def harmonic(self, loads, freqs, alpha=0.0, beta=0.0):
        """Complex response of every node at `freqs` (Hz), with the damping
        `alpha M + beta K` (`displacement`: frequencies x nodes x 6)."""
        return _run(self.spec("harmonic", loads=list(loads), freqs=[float(f) for f in freqs], damping={"alpha": alpha, "beta": beta}))


def _rect(region):
    (x0, y0), (x1, y1) = region
    return [[float(x0), float(y0)], [float(x1), float(y1)]]


class Plate:
    """A thin plate of layers on a rectangular grid of the x-y plane: a
    diaphragm, a membrane under tension, a stack that curls.

    Each node has six unknowns: `u v` in the plane, the deflection `w`, its
    slopes `a` (along x) and `b` (along y) and its twist `c`."""

    def __init__(self, x, y):
        self.x, self.y = [float(v) for v in x], [float(v) for v in y]
        self.layers, self.holes, self.supports, self.materials = [], [], [], {}

    @classmethod
    def rectangle(cls, width, height, nx, ny):
        """A plate `width` by `height` from the origin, in `nx` by `ny` cells."""
        return cls(np.linspace(0.0, width, nx + 1), np.linspace(0.0, height, ny + 1))

    def layer(self, material, thickness, regions=()):
        """Add a layer on top of the stack: a library name or a `Material`.
        `regions` (rectangles `((x0, y0), (x1, y1))`) limit it to parts of
        the plate: an electrode, a stiffener."""
        if isinstance(material, Material):
            self.materials[material.name] = material
            material = material.name
        self.layers.append({"material": material, "thickness": float(thickness), "regions": [_rect(r) for r in regions]})
        return self

    def hole(self, x0, y0, x1, y1):
        """Cut a rectangle out of the plate."""
        self.holes.append([[float(x0), float(y0)], [float(x1), float(y1)]])
        return self

    def fix(self, region, dofs="uvwabc"):
        """Hold unknowns on the nodes of a rectangle `((x0, y0), (x1, y1))`
        (a line, a point)."""
        self.supports.append({"region": _rect(region), "dofs": dofs})
        return self

    def _edges(self):
        x0, x1, y0, y1 = self.x[0], self.x[-1], self.y[0], self.y[-1]
        return [(((x0, y0), (x0, y1)), "b"), (((x1, y0), (x1, y1)), "b"), (((x0, y0), (x1, y0)), "a"), (((x0, y1), (x1, y1)), "a")]

    def clamp_edges(self):
        """Build the four outer edges in: nothing moves or turns there."""
        for region, _ in self._edges():
            self.fix(region)
        return self

    def support_edges(self, in_plane=True):
        """Support the four outer edges simply: no deflection, free to turn.
        With `in_plane` the edges are also held in the plane, so that a
        residual stress stays in the plate."""
        for region, along in self._edges():
            self.fix(region, ("uv" if in_plane else "") + "w" + along)
        return self

    @staticmethod
    def pressure(pressure, region=None):
        """Load: a pressure (Pa) towards +z, on a rectangle or everywhere."""
        return {"type": "pressure", "pressure": float(pressure), "region": None if region is None else _rect(region)}

    @staticmethod
    def force(at, force):
        """Load: a force (N, three components) on the node nearest to `at`."""
        return {"type": "force", "at": [float(v) for v in at], "force": [float(v) for v in force]}

    @staticmethod
    def edge_load(region, force):
        """Load: a force per length (N/m) on the nodes of a line of the grid."""
        return {"type": "edge", "region": _rect(region), "force": [float(v) for v in force]}

    def spec(self, analysis, **more):
        return {"type": "plate", "analysis": analysis, "x": self.x, "y": self.y, "layers": self.layers, "holes": self.holes, "supports": self.supports,
                "materials": {k: dict(v) for k, v in self.materials.items()}, **more}

    def static(self, loads, prestress=()):
        """The `deflection` (nx by ny), all unknowns (`displacement`), and
        per cell the force resultants `forces` (N/m) and `moments` (N).
        Loads: `pressure`, `force`, `edge_load`, `am.Thermal`,
        `am.ResidualStress`. With `prestress`, the results are the increment
        about the membrane forces established by those preload conditions."""
        return _run(self.spec("static", loads=list(loads), prestress=list(prestress)))

    def modal(self, n_modes=6, prestress=()):
        """Frequencies and deflection shapes; with `prestress`, under the
        membrane forces of those loads: `[am.ResidualStress()]` makes a
        stretched film ring as a membrane."""
        return _run(self.spec("modal", n_modes=n_modes, prestress=list(prestress)))

    def buckling(self, loads, n_modes=1):
        """The factors on the loads at which the plate buckles."""
        return _run(self.spec("buckling", loads=list(loads), n_modes=n_modes))


class Multibody:
    """Rigid bodies in time: masses joined by hinges, sliders, balls and
    welds, with springs, dampers, gravity and forces, at any rotation.

        system = am.Multibody(gravity=[0, 0, -9.81])
        rod = system.body(mass=2e-9, inertia=[1e-24, 1.7e-18, 1.7e-18], position=[50e-6, 0, 0])
        system.hinge(None, rod, at=[0, 0, 0], axis=[0, 1, 0])        # None: the ground
        r = system.run(dt=1e-5, steps=2000)
        print(r.position[:, rod])
    """

    def __init__(self, gravity=(0.0, 0.0, 0.0)):
        self.gravity = [float(v) for v in gravity]
        self.bodies, self.joints, self.springs, self.forces = [], [], [], []

    def body(self, mass, inertia, position, rotation=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.0), name=""):
        """Add a body; returns its number. `inertia`: the three principal
        moments about the body's own axes; `rotation`: a rotation vector
        (axis times angle) that turns those axes from the global ones."""
        self.bodies.append({"name": name, "mass": float(mass), "inertia": [float(v) for v in inertia], "position": [float(v) for v in position], "rotation": [float(v) for v in rotation],
                            "velocity": [float(v) for v in velocity], "angular_velocity": [float(v) for v in angular_velocity]})
        return len(self.bodies) - 1

    def _joint(self, kind, a, b, at, axis=None):
        j = {"type": kind, "a": a, "b": int(b), "at": [float(v) for v in at]}
        if axis is not None:
            j["axis"] = [float(v) for v in axis]
        self.joints.append(j)
        return self

    def hinge(self, a, b, at, axis):
        """Body `b` turns against `a` (None: the ground) about an axis through `at`."""
        return self._joint("hinge", a, b, at, axis)

    def ball(self, a, b, at):
        """Body `b` turns freely against `a` about the point `at`."""
        return self._joint("ball", a, b, at)

    def slider(self, a, b, at, axis):
        """Body `b` slides along an axis of `a` without turning."""
        return self._joint("slider", a, b, at, axis)

    def weld(self, a, b, at):
        """Bodies `a` and `b` move as one."""
        return self._joint("weld", a, b, at)

    def spring(self, a, b, at_a, at_b, stiffness, damping=0.0, length=None):
        """A spring and damper between a point of `a` (None: the ground) and
        a point of `b`; `length` is its length without force (that at the
        start when absent)."""
        self.springs.append({"a": a, "b": int(b), "at_a": [float(v) for v in at_a], "at_b": [float(v) for v in at_b], "stiffness": float(stiffness), "damping": float(damping), "length": length})
        return self

    def force(self, body, force=(0.0, 0.0, 0.0), torque=(0.0, 0.0, 0.0), at=None):
        """A steady force on a point of a body (its centre of mass when
        absent) and a steady torque, in the global axes."""
        self.forces.append({"body": int(body), "force": [float(v) for v in force], "torque": [float(v) for v in torque], "at": None if at is None else [float(v) for v in at]})
        return self

    def run(self, dt, steps, every=1):
        """Step the system (fourth-order Runge-Kutta, the joints kept
        exactly). Returns `time`, `position` and `velocity` (times x bodies
        x 3), `orientation` (unit quaternions w, x, y, z),
        `angular_velocity`, `energy` (kinetic, potential) and
        `angular_momentum`, recorded every `every` steps."""
        return _run({"type": "multibody", "bodies": self.bodies, "joints": self.joints, "springs": self.springs, "forces": self.forces, "gravity": self.gravity, "dt": dt, "steps": steps, "every": every})


def harmonic_shell(mesh, *, young, poisson, density, harmonic=2, fixed=(), thickness_error=0., device="cpu"):
    """Lowest elastic pair of a solid of revolution for harmonic n >= 2.

    mesh[station, through_wall, (radius,z)] is in metres, with 2e+1
    stations and three equally spaced points across each wall section.
    'fixed' contains flattened node indices. The pair frequencies in Hz
    include a first-order fractional thickness error e*cos(2*n*azimuth).
    Angular gain is signed standing-wave angle per body angle. The pair
    returned is the lowest of the harmonic: for a ring of square section,
    or wider along the radius than along the axis, it bends out of the
    plane and has no gain.
    """
    mesh = np.asarray(mesh, dtype=float)
    if device not in ("cpu", "auto") or mesh.ndim!=3 or mesh.shape[1:]!=(3,2):
        raise ValueError("the host shell study needs a (stations, 3, 2) meridian mesh")
    if not np.allclose(mesh[:,1],(mesh[:,0]+mesh[:,2])/2,rtol=1e-12,atol=1e-16):
        raise ValueError("the thickness coordinate must be affine")
    if not np.isfinite(thickness_error) or abs(thickness_error)>=1:
        raise ValueError("expected a small fractional thickness error")
    f,g,df = _core.harmonic_shell(mesh.reshape(-1,2),fixed,harmonic,young,poisson,density)
    return dict(frequency=f, frequencies=np.array([f+df*thickness_error,f-df*thickness_error]),
                angular_gain=g)
