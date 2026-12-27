"""Materials: the built-in library and user-defined materials.

Properties are in SI units. The library values are typical room-temperature
numbers; thin-film properties depend on the process.
"""

from __future__ import annotations

import json
import math

from . import _core

EPS0 = 8.8541878128e-12


def p_silicon_factor(acceptors_cm3, temperature):
    """Shear piezocoefficient relative to dilute p-Si at 300 K (modified Richter fit)."""
    return _core.p_silicon_factor(acceptors_cm3, temperature)


class Material(dict):
    """A material as the solver reads it (a dict of its properties)."""

    def __init__(self, name, density=0.0, young=None, poisson=0.0, stiffness=None, permittivity=1.0, piezo=None,
                 conductor=False, conductivity=0.0, thermal_conductivity=0.0, heat_capacity=0.0, expansion=0.0,
                 loss_factor=0.0, residual_stress=None, sound_speed=None, viscosity=0.0, **more):
        """`young` and `poisson` define an isotropic solid; `stiffness` is the
        6 x 6 Voigt matrix (Pa, order xx yy zz yz xz xy) of an anisotropic one.
        `permittivity` is relative (a number or a 3 x 3 matrix), `piezo` the
        3 x 6 e-matrix (C/m^2), `expansion` in 1/K (a number or three),
        `residual_stress` six Voigt components (Pa) or a number (equi-biaxial
        in the x-y plane). A `sound_speed` without stiffness makes a fluid.

        Further properties by keyword (see the materials page of the guide):
        `dielectric_loss` and `piezo_loss` (loss tangents), `tc_stiffness`
        (first and second temperature coefficient, 1/K and 1/K^2),
        `tc_resistivity` and `tc_thermal_conductivity` (1/K), `emissivity`,
        `phase_change` (melting temperature in K, latent heat in J/kg, half
        width of the melting range in K)."""
        super().__init__()
        dict.update(self, json.loads(_core.library_material("vacuum")))
        for k, v in more.items():
            if k not in self:
                raise TypeError(f"materials have no property {k!r}")
            self[k] = v
        self["name"] = name
        self["density"] = float(density)
        if stiffness is None and young is not None:
            stiffness = isotropic_stiffness(young, poisson)
        self["stiffness"] = None if stiffness is None else [[float(v) for v in row] for row in stiffness]
        if isinstance(permittivity, (int, float)):
            permittivity = [[float(permittivity) if i == j else 0.0 for j in range(3)] for i in range(3)]
        self["permittivity"] = [[float(v) for v in row] for row in permittivity]
        self["piezo"] = None if piezo is None else [[float(v) for v in row] for row in piezo]
        self["conductor"] = bool(conductor)
        self["conductivity"] = float(conductivity)
        self["thermal_conductivity"] = float(thermal_conductivity)
        self["heat_capacity"] = float(heat_capacity)
        self["expansion"] = [float(expansion)] * 3 if isinstance(expansion, (int, float)) else [float(v) for v in expansion]
        self["loss_factor"] = float(loss_factor)
        if residual_stress is None:
            residual_stress = [0.0] * 6
        elif isinstance(residual_stress, (int, float)):
            residual_stress = [float(residual_stress), float(residual_stress), 0.0, 0.0, 0.0, 0.0]
        self["residual_stress"] = [float(v) for v in residual_stress]
        self["sound_speed"] = None if sound_speed is None else float(sound_speed)
        self["viscosity"] = float(viscosity)

    @property
    def name(self):
        return self["name"]

    def copy(self, name=None, **changes):
        """A copy with some properties changed."""
        m = Material.__new__(Material)
        dict.__init__(m, json.loads(json.dumps(self)))
        if name is not None:
            m["name"] = name
        for k, v in changes.items():
            if k not in m:
                raise KeyError(f"materials have no property {k!r}")
            if k == "residual_stress" and isinstance(v, (int, float)):
                v = [float(v), float(v), 0.0, 0.0, 0.0, 0.0]
            if k == "expansion" and isinstance(v, (int, float)):
                v = [float(v)] * 3
            if k == "permittivity" and isinstance(v, (int, float)):
                v = [[float(v) if i == j else 0.0 for j in range(3)] for i in range(3)]
            m[k] = v
        return m


def isotropic_stiffness(young, poisson):
    """Voigt stiffness matrix of an isotropic solid."""
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))
    c = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            c[i][j] = lam
        c[i][i] = lam + 2 * mu
        c[i + 3][i + 3] = mu
    return c


def library(name, **changes):
    """A material of the built-in library, optionally with properties changed
    (`library("polysilicon", residual_stress=50e6)`)."""
    d = json.loads(_core.library_material(name))
    m = Material.__new__(Material)
    dict.__init__(m, d)
    return m.copy(**changes) if changes else m


def names():
    """Names of the library materials."""
    return list(_core.library_names())


def rotate_z(material, degrees, name=None):
    """A copy of a material with its crystal axes rotated about z (the
    stiffness; for single-crystal silicon on a (100) wafer, 45 degrees puts x
    along <110>, which the library also offers as "si_110")."""
    c = material["stiffness"]
    if c is None:
        raise ValueError("the material has no stiffness to rotate")
    t = math.radians(degrees)
    r = [[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]]
    voigt = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    index = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3, (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}
    out = [[0.0] * 6 for _ in range(6)]
    for a, (i, j) in enumerate(voigt):
        for b, (k, l) in enumerate(voigt):
            s = 0.0
            for p in range(3):
                for q in range(3):
                    rr = r[i][p] * r[j][q]
                    if rr == 0.0:
                        continue
                    for u in range(3):
                        for v in range(3):
                            s += rr * r[k][u] * r[l][v] * c[index[(p, q)]][index[(u, v)]]
            out[a][b] = s
    return material.copy(name=name or material["name"], stiffness=out)
