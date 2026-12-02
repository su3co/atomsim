"""Plots of results (needs matplotlib: `pip install atomsim[plot]`)."""

from __future__ import annotations

import numpy as np


def _plt():
    import matplotlib.pyplot as plt

    return plt


def deformed(result, field=None, component=None, scale=None, mode=None, ax=None, elev=22, azim=-60, cmap="viridis", unit=1e-6, zoom=1.0):
    """The solid drawn with its displacement (exaggerated by `scale`, chosen
    automatically when absent), coloured by the displacement magnitude or by
    one of its components. `mode` selects a mode shape of a modal result;
    `zoom` enlarges the drawing inside its axes."""
    plt = _plt()
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    u = result.arrays["modes"][mode] if mode is not None else result.arrays[field or "displacement"]
    u = np.real(u)
    x = result.nodes
    solid = result.solid
    size = max(np.ptp(result.x), np.ptp(result.y), np.ptp(result.z))
    top = np.abs(u).max() or 1.0
    scale = scale if scale is not None else 0.12 * size / top
    p = (x + scale * u) / unit
    val = np.linalg.norm(u, axis=-1) if component is None else u[..., "xyz".index(component)]
    faces, colors = [], []
    ne = solid.shape
    # outer faces of the solid: a face is drawn when the neighbour across it is empty
    for axis in range(3):
        for side in (0, 1):
            shifted = np.zeros_like(solid)
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if side:
                src[axis], dst[axis] = slice(1, None), slice(0, -1)
            else:
                src[axis], dst[axis] = slice(0, -1), slice(1, None)
            shifted[tuple(dst)] = solid[tuple(src)]
            for i, j, k in np.argwhere(solid & ~shifted):
                c = [i, j, k]
                c[axis] += side
                a, b = [d for d in range(3) if d != axis]
                quad = []
                for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    n = list(c)
                    n[a] += da
                    n[b] += db
                    quad.append(tuple(n))
                faces.append([p[q] for q in quad])
                colors.append(np.mean([val[q] for q in quad]))
    del ne
    if ax is None:
        ax = plt.figure(figsize=(6.4, 4.4)).add_subplot(projection="3d")
    colors = np.asarray(colors)
    lim = np.abs(colors).max() or 1.0
    norm = plt.Normalize(-lim if component else 0.0, lim)
    coll = Poly3DCollection(faces, facecolors=plt.get_cmap("coolwarm" if component else cmap)(norm(colors)), edgecolors=(0, 0, 0, 0.15), linewidths=0.2)
    ax.add_collection3d(coll)
    pts = np.asarray(faces).reshape(-1, 3)
    for setter, d in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
        setter(pts[:, d].min(), pts[:, d].max())
    ax.set_box_aspect(np.maximum(np.ptp(pts, axis=0), 0.02 * np.ptp(pts, axis=0).max()), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x (um)" if unit == 1e-6 else "x")
    ax.set_ylabel("y (um)" if unit == 1e-6 else "y")
    ax.set_zlabel("z (um)" if unit == 1e-6 else "z")
    return ax


def section(result, field, axis="y", position=None, component=None, ax=None, cmap="viridis", unit=1e-6):
    """A field on the plane normal to `axis` nearest `position` (the middle
    of the model by default)."""
    plt = _plt()
    a = np.real(result.arrays[field]) if not np.iscomplexobj(result.arrays[field]) else np.abs(result.arrays[field])
    coords = (result.x, result.y, result.z)
    nodal = a.shape[:3] == tuple(len(c) for c in coords)
    lines = coords if nodal else tuple(0.5 * (c[1:] + c[:-1]) for c in coords)
    d = "xyz".index(axis)
    pos = position if position is not None else 0.5 * (coords[d][0] + coords[d][-1])
    i = int(np.argmin(np.abs(lines[d] - pos)))
    sl = [slice(None)] * 3
    sl[d] = i
    v = a[tuple(sl)]
    if v.ndim == 3:
        v = np.linalg.norm(v, axis=-1) if component is None else v[..., "xyz".index(component)]
    u, w = [q for q in range(3) if q != d]
    if ax is None:
        ax = plt.figure(figsize=(6.0, 3.2)).add_subplot()
    m = ax.pcolormesh(lines[u] / unit, lines[w] / unit, v.T, shading="nearest" if nodal else "auto", cmap=cmap)
    ax.set_xlabel("xyz"[u] + " (um)")
    ax.set_ylabel("xyz"[w] + " (um)")
    plt.colorbar(m, ax=ax, label=field if component is None else f"{field} {component}")
    return ax
