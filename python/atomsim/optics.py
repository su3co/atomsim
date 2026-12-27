"""From a structure to the light that sees it.

A structure that moves changes the light that passes through or beside it:
a suspended waveguide, a tunable gap, a membrane mirror. `index_grid` writes
a model, at rest or displaced by a result of a study, as samples of the
refractive index on a regular grid, the form in which lightsim takes a
structure computed elsewhere (`lightsim.IndexGrid`).
"""

from __future__ import annotations

import numpy as np


def _locate(lines, p):
    """Index of the cell of `lines` that holds each coordinate of `p`
    (clipped to the grid) and the position inside it, from 0 to 1."""
    i = np.clip(np.searchsorted(lines, p, side="right") - 1, 0, len(lines) - 2)
    return i, np.clip((p - lines[i]) / (lines[i + 1] - lines[i]), 0.0, 1.0)


def _sample_nodal(field, x, y, z, px, py, pz):
    """Trilinear interpolation of a nodal field (nx, ny, nz, 3) at points."""
    (i, a), (j, b), (k, c) = _locate(x, px), _locate(y, py), _locate(z, pz)
    out = 0.0
    for di, wa in ((0, 1 - a), (1, a)):
        for dj, wb in ((0, 1 - b), (1, b)):
            for dk, wc in ((0, 1 - c), (1, c)):
                out = out + (wa * wb * wc)[..., None] * field[i + di, j + dj, k + dk]
    return out


def index_grid(result, index, spacing, background=1.0, displacement=None, min=None, max=None):
    """Refractive index of a model on a regular grid.

    `result` is the result of any study of the model (it carries the grid
    and the material of every cell). `index` maps material names to
    refractive indices; a material that is not named, and empty space, has
    the index `background`. `spacing` is the distance between samples (one
    number or one per axis); `min` and `max` bound the sampled box (by
    default the whole grid).

    With `displacement` (a nodal field of the result, as
    `result.arrays["displacement"]`, or `True` for that field) the structure
    is sampled where it has moved to: the material at a point is the one
    that the displacement carried there (to first order: the material at
    the point minus the displacement at the point).

    A cell that a body fills in part contributes in proportion (the
    permittivities are averaged by volume). Returns a dict with `min`, `max`
    and `n`, an array of shape (nx, ny, nz), which lightsim takes as
    `lightsim.IndexGrid(g["min"], g["max"], n=g["n"])`.
    """
    x, y, z = result.x, result.y, result.z
    lo = np.array([x[0], y[0], z[0]] if min is None else min, dtype=float)
    hi = np.array([x[-1], y[-1], z[-1]] if max is None else max, dtype=float)
    step = np.full(3, spacing, dtype=float) if np.ndim(spacing) == 0 else np.asarray(spacing, dtype=float)
    counts = [int(np.maximum(2, np.round((hi[a] - lo[a]) / step[a]) + 1)) if hi[a] > lo[a] else 1 for a in range(3)]
    axes = [np.linspace(lo[a], hi[a], counts[a]) for a in range(3)]
    px, py, pz = np.meshgrid(*axes, indexing="ij")
    if displacement is not None:
        u = result.arrays["displacement"] if displacement is True else np.asarray(displacement)
        if u.shape != (len(x), len(y), len(z), 3):
            raise ValueError(f"the displacement has the shape {u.shape}; a nodal field of this result has {(len(x), len(y), len(z), 3)}")
        d = _sample_nodal(u, x, y, z, px, py, pz)
        px, py, pz = px - d[..., 0], py - d[..., 1], pz - d[..., 2]
    names = list(result.meta["materials"])
    eps_of = np.full(len(names) + 1, float(background) ** 2)
    for name, n in index.items():
        if name not in names:
            raise ValueError(f"the model has no material {name!r}; it has {names}")
        eps_of[names.index(name) + 1] = float(n) ** 2
    material = result.arrays["material"].astype(int)
    fill = result.arrays["fill"]
    (i, _), (j, _), (k, _) = _locate(x, px), _locate(y, py), _locate(z, pz)
    inside = (px >= x[0]) & (px <= x[-1]) & (py >= y[0]) & (py <= y[-1]) & (pz >= z[0]) & (pz <= z[-1])
    f = np.where(inside, fill[i, j, k], 0.0)
    eps = f * eps_of[material[i, j, k]] + (1.0 - f) * float(background) ** 2
    return {"min": lo.tolist(), "max": hi.tolist(), "n": np.sqrt(eps)}


def film_absorptance(wavelength, layers=(), sheet_admittances=None, cosine=1., polarization="s"):
    """Absorbed power fraction in a coherent stack in air. Use metres for
    wavelength and thickness. Each layer is (index n+ik, thickness), with a
    scalar index or a spectrum on the wavelength grid. At each interface the
    optional sheet admittance is the vacuum impedance divided by ohms/square.
    The first layer faces the source. The incidence cosine is positive.
    """
    from . import _core
    wave = np.asarray(wavelength, dtype=float)
    if polarization not in ("s", "p"):
        raise ValueError("polarization must be s or p")
    indices, thicknesses = [], []
    for index, thickness in layers:
        nk = np.broadcast_to(np.asarray(index, complex), wave.shape).ravel()
        indices.append(np.column_stack((nk.real, nk.imag)))
        thicknesses.append(thickness)
    sheets = np.zeros(len(indices)+1) if sheet_admittances is None else sheet_admittances
    return np.asarray(_core.film_absorptance(wave.ravel(), indices, thicknesses, sheets,
                                             cosine, polarization=="p")).reshape(wave.shape)


def limb_radiance(radius, altitude, cant, half_angle, heights, radiance):
    """Mean radiance of a tangent-height profile over uniform circular cones.
    Angles from nadir and cone half-angle in radians. Radius, spacecraft
    altitude and sample heights share one length unit. Outward rays see space.
    """
    from . import _core
    angles = np.asarray(cant, dtype=float)
    return np.asarray(_core.limb_radiance(radius, altitude, angles.ravel(), half_angle,
                                         heights, radiance)).reshape(angles.shape)
