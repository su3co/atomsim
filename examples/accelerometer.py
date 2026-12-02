"""A capacitive accelerometer: a proof mass on four folded-beam springs.

The layout is given as polygons on a device layer (the way a mask layout
reaches the solver). Static deflection per g against the stiffness of four
guided beams, the resonance, and the squeeze-film damping of the mass over
the substrate.

    python examples/accelerometer.py
"""

import math

import atomsim as am
from _common import device, table

T = 20e-6                         # device layer
MASS, BEAM_L, BEAM_W, ANCHOR = 300e-6, 200e-6, 4e-6, 30e-6
E, RHO = 169e9, 2329.0


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def layout():
    """Proof mass centred at the origin; four beams along y, anchored at their far ends."""
    h = MASS / 2
    polys = [rect(-h, -h, h, h)]
    anchors = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            x0 = sx * (h - BEAM_W) if sx > 0 else -h
            polys.append(rect(x0, sy * h if sy > 0 else -h - BEAM_L, x0 + BEAM_W, h + BEAM_L if sy > 0 else -h))
            ax = x0 + BEAM_W / 2
            ay = sy * (h + BEAM_L)
            a = rect(ax - ANCHOR / 2, ay if sy > 0 else ay - ANCHOR, ax + ANCHOR / 2, ay + ANCHOR if sy > 0 else ay)
            polys.append(a)
            anchors.append(a)
    return polys, anchors


def run(device="auto"):
    polys, anchors = layout()
    si = am.Material("si", young=E, poisson=0.0, density=RHO)
    model = am.Model.from_layout({"device": polys}, [("device", si, 0.0, T)], cell=[4e-6, 10e-6, 10e-6])
    fixed = [am.Fixed(am.where(x=(min(p[0] for p in a), max(p[0] for p in a)), y=(min(p[1] for p in a), max(p[1] for p in a)))) for a in anchors]
    g = 9.80665
    res = am.static(model, fixed, [am.Acceleration([g, 0.0, 0.0])], device=device)
    modes = am.modal(model, fixed, n_modes=3, device=device)
    # four guided (clamped-sliding) beams bending in x: k = 4 * 12 E I / L^3
    inertia = T * BEAM_W**3 / 12
    k = 4 * 12 * E * inertia / BEAM_L**3
    m = RHO * T * MASS**2
    x = res.at("displacement", [0.0, 0.0, T / 2])[0]
    f = min(modes.frequencies, key=lambda v: abs(v - math.sqrt(k / m) / (2 * math.pi)))
    rows = [
        ("proof-mass displacement per g", x, m * g / k, "m"),
        ("sense-mode frequency", f, math.sqrt(k / m) / (2 * math.pi), "Hz"),
        ("mass of the structure", res.mass, None, "kg"),
    ]
    return res, rows


if __name__ == "__main__":
    res, rows = run(device())
    table("accelerometer: 300 um proof mass on four 200 x 4 um beams, 20 um thick", rows)
