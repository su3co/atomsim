"""Pull-in of an electrostatically actuated cantilever.

A polysilicon cantilever over a ground electrode. The pull-in voltage from
the coupled field-structure solution, against the closed-form estimate of
Osterberg and Senturia (M-TEST), and the tip deflection below pull-in.

    python examples/pull_in_beam.py
"""

import math

import atomsim as am
from _common import device, table

EPS0 = 8.8541878128e-12
L, W, T, GAP = 150e-6, 20e-6, 2e-6, 2e-6
E, NU = 160e9, 0.22


def setup():
    air = 10e-6
    model = am.Model(cell=[5e-6, 5e-6, 1e-6], min=[0, -air, -GAP - 1e-6], max=[L + air, W + air, T + 4e-6])
    model.add(am.Box([0, -air, -GAP - 1e-6], [L + air, W + air, -GAP]), "aluminum")      # ground plane
    beam = am.Material("beam", young=E, poisson=NU, density=2320, permittivity=11.7)
    model.add(am.Box([0, 0, 0], [L, W, T]), beam)
    # a fine grid across the gap, where the field is
    import numpy as np
    model.set_grid(np.linspace(0, L + air, 33), np.linspace(-air, W + air, 9),
                   [-GAP - 1e-6, -GAP, -0.8 * GAP, -0.6 * GAP, -0.4 * GAP, -0.2 * GAP, 0.0, T / 2, T, T + 2e-6, T + 4e-6])
    fixed = [am.Fixed(am.where(z=(-GAP - 1e-6, -GAP))), am.Fixed(am.where(x=0, material="beam"))]
    terminals = [am.Terminal("ground", am.where(z=(-GAP - 1e-6, -GAP)), 0.0), am.Terminal("beam", am.where(material="beam"), 1.0)]
    return model, fixed, terminals


def run(device="auto"):
    model, fixed, terminals = setup()
    p = am.pull_in(model, fixed, terminals, travel=0.7 * GAP, steps=28, control=am.where(x=L, material="beam"), device=device)
    # M-TEST closed form for cantilevers (Osterberg and Senturia 1997); the
    # beam is ten times wider than it is thick: plate modulus
    e_eff = E / (1 - NU**2)
    v_mtest = math.sqrt(0.28 * e_eff * T**3 * GAP**3 / (EPS0 * L**4 * (1 + 0.42 * GAP / W)))
    v = p.voltage_factor
    b = am.bias(model, fixed, terminals, [0.5 * v], device=device)
    rows = [
        ("pull-in voltage (M-TEST estimate as reference)", v, v_mtest, "V"),
        ("tip travel at pull-in / gap", p.displacement / GAP, None, ""),
        ("tip deflection at half the pull-in voltage", b.bias[0]["max_displacement"], None, "m"),
        ("capacitance at half the pull-in voltage", b.bias[0]["capacitance"][1][1], None, "F"),
    ]
    return p, rows


if __name__ == "__main__":
    p, rows = run(device())
    table("polysilicon cantilever 150 x 20 x 2 um over a 2 um gap", rows)
    print("  equilibrium curve (tip displacement um, volts):")
    print("   ", "  ".join(f"({d * 1e6:.2f}, {v:.2f})" for d, v in p.curve[::4]))
