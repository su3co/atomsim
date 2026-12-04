"""Cracks: the energy they release as they grow, and the stress intensity.

A crack on the grid is a slit one cell wide (a body of "void"). Its tip is
not sharp, but the energy that the structure gives up when the slit grows
by a length is that of a crack: the compliance method.
"""

from __future__ import annotations

import math

from .studies import static


def energy_release_rate(build, length, step, width, device="auto"):
    """Energy release rate `G` (J/m^2) of a crack of `length` under fixed
    loads: the strain energy gained when it grows by `step`, per new area.

    `build(a)` returns `(model, fixed, loads)` for the crack length `a`;
    `width` is the length of the crack front. Take `step` as one or two
    cells along the crack, so that both lengths fall on grid lines."""
    before = static(*build(length), device=device).strain_energy
    after = static(*build(length + step), device=device).strain_energy
    return (after - before) / (step * width)


def stress_intensity(g, young, poisson=0.0, plane_strain=True):
    """Stress intensity factor `K = sqrt(E' G)` (Pa sqrt(m)) of an energy
    release rate, with `E' = E / (1 - nu^2)` in plane strain."""
    modulus = young / (1 - poisson**2) if plane_strain else young
    return math.sqrt(modulus * g)
