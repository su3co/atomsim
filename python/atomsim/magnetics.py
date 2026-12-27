"""Winding geometries for the open-space magnetostatic study. Dimensions in metres."""
import numpy as np


def _frame(normal):
    n = np.array(normal, dtype=float)
    if n.shape != (3,) or not np.isfinite(n).all() or np.linalg.norm(n) == 0:
        raise ValueError("a winding normal must be a nonzero three-vector")
    n /= np.linalg.norm(n)
    u = np.eye(3)[np.argmin(np.abs(n))]
    u -= n * np.dot(n, u)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n


def circle(center, radius, normal=(0, 0, 1), segments=64):
    """A closed, oriented polygon approximating a circular turn."""
    if radius <= 0 or segments < 3:
        raise ValueError("circle needs positive radius and at least three segments")
    u, v, _ = _frame(normal)
    theta = 2 * np.pi * np.arange(segments) / segments
    points = np.asarray(center) + radius * (np.outer(np.cos(theta), u) + np.outer(np.sin(theta), v))
    return np.vstack([points, points[0]]).tolist()


def rectangle(center, side_u, side_v):
    """A rectangular turn given two perpendicular, full side vectors."""
    u, v = np.asarray(side_u), np.asarray(side_v)
    if np.linalg.norm(u)*np.linalg.norm(v) == 0 or abs(u @ v) > 1e-10*np.linalg.norm(u)*np.linalg.norm(v):
        raise ValueError("rectangle needs nonzero perpendicular sides")
    return [(np.asarray(center)+(a*u+b*v)/2).tolist() for a,b in
            [(-1,-1),(1,-1),(1,1),(-1,1),(-1,-1)]]


def solenoid(center, radius, length, turns, normal=(0, 0, 1), segments=64):
    """Paths of equally spaced turns at the midpoints of the axial pitches."""
    if length <= 0 or turns < 1:
        raise ValueError("positive solenoid length and turn count required")
    _, _, n = _frame(normal)
    return [circle(np.asarray(center) + length*((i+0.5)/turns-0.5)*n, radius, n, segments)
            for i in range(turns)]


def toroid(center, inner_radius, outer_radius, height, turns, normal=(0, 0, 1)):
    """Poloidal turns on a torus of rectangular cross section."""
    if not (0 < inner_radius < outer_radius and height > 0 and turns >= 1):
        raise ValueError("invalid toroid dimensions or turns")
    u, v, n = _frame(normal)
    paths = []
    for phi in 2*np.pi*np.arange(turns)/turns:
        radial = np.cos(phi)*u + np.sin(phi)*v
        mid = np.asarray(center) + (inner_radius+outer_radius)/2*radial
        paths.append(rectangle(mid, height*n, (outer_radius-inner_radius)*radial))
    return paths


def expanded_winding(winding, temperature, expansion):
    """Dilate conductor coordinates and radius from 293.15 K about the origin."""
    from . import _core
    scale = _core.expansion_scale(temperature, expansion)
    return dict(winding, paths=[(np.asarray(p)*scale).tolist() for p in winding["paths"]],
                wire_radius=winding["wire_radius"]*scale)
