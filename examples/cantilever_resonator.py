"""Modes and quality factors of a polysilicon cantilever.

A 200 x 10 x 2 um cantilever 2 um above the substrate: its flexural modes
against Euler-Bernoulli beam theory, the thermoelastic quality factor against
Lifshitz and Roukes, and the squeeze-film damping of the air under it.

    python examples/cantilever_resonator.py --device cpu
"""

import math

import atomsim as am
from _common import device, table

L, W, T, GAP = 200e-6, 10e-6, 2e-6, 2e-6


def run(device="auto"):
    # Poisson's ratio 0 makes the beam the one-dimensional beam of the theory
    poly = am.materials.library("polysilicon", stiffness=am.materials.isotropic_stiffness(160e9, 0.0))
    model = am.Model(cell=[2.5e-6, 5e-6, 0.25e-6])
    model.add(am.Box([0, 0, 0], [L, W, T]), poly)
    res = am.modal(
        model, fixed=[am.Fixed(am.where(x=0))], n_modes=4, thermoelastic=True, temperature=300.0,
        film=am.SqueezeFilm(am.where(z=0), "z-", GAP), device=device,
    )
    e, rho = 160e9, poly["density"]
    eb = lambda bl: bl**2 / (2 * math.pi * L**2) * math.sqrt(e * T**2 / (12 * rho))
    f = res.frequencies
    near = lambda x: min(f, key=lambda v: abs(v - x))  # the list also holds in-plane and torsional modes
    # Lifshitz-Roukes thermoelastic Q of the first mode
    kappa, cp, alpha = poly["thermal_conductivity"], poly["heat_capacity"], poly["expansion"][0]
    xi = T * math.sqrt(2 * math.pi * f[0] * rho * cp / (2 * kappa))
    delta = e * alpha**2 * 300.0 / (rho * cp)
    q_lr = 1 / (delta * (6 / xi**2 - 6 / xi**3 * (math.sinh(xi) + math.sin(xi)) / (math.cosh(xi) + math.cos(xi))))
    return res, [
        ("mode 1 (out of plane)", f[0], eb(1.875104), "Hz"),
        ("mode 2 (out of plane)", near(eb(4.694091)), eb(4.694091), "Hz"),
        ("thermoelastic Q, mode 1", res.q_thermoelastic[0], q_lr, ""),
        ("squeeze-film Q, mode 1 (2 um of air)", res.q_film[0], None, ""),
        ("total Q, mode 1", res.q[0], None, ""),
    ]


if __name__ == "__main__":
    res, rows = run(device())
    table("polysilicon cantilever 200 x 10 x 2 um", rows)
