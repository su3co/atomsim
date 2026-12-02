"""Capacitance and force of a comb drive.

Five moving fingers between six fixed ones. The capacitance is computed at
two overlaps; its slope gives the drive force `F = V^2 / 2 dC/dx`, compared
with the parallel-plate estimate `dC/dx = 2 n eps t / g` (the field solution
adds the fringing fields at the top and bottom of the fingers).

    python examples/comb_drive.py
"""

import atomsim as am
from _common import device, table

EPS0 = 8.8541878128e-12
N, WF, G, T, LF = 5, 2e-6, 2e-6, 10e-6, 30e-6   # moving fingers, finger width, gap, thickness, finger length
PITCH = 2 * (WF + G)


def comb(overlap):
    """Fixed comb at x < 0 with fingers pointing +x, moving comb facing it."""
    air = 6e-6
    width = N * PITCH + WF
    model = am.Model(cell=[2e-6, 1e-6, 2e-6], min=[-LF - 6e-6 - air, -air, -air], max=[LF + 6e-6 + air - overlap, width + air, T + air])
    model.add(am.Box([-LF - 6e-6, 0, 0], [-LF, width, T]), "polysilicon")                      # fixed spine
    for i in range(N + 1):
        y = i * PITCH
        model.add(am.Box([-LF, y, 0], [0, y + WF, T]), "polysilicon")                         # fixed fingers
    x0 = -overlap
    spine = am.Material("moving", young=160e9, poisson=0.22, density=2320, permittivity=11.7)
    model.add(am.Box([x0 + LF, 0, 0], [x0 + LF + 6e-6, width, T]), spine)                      # moving spine
    for i in range(N):
        y = i * PITCH + WF + G
        model.add(am.Box([x0, y, 0], [x0 + LF, y + WF, T]), spine)                            # moving fingers
    return model


def run(device="auto"):
    caps = []
    for overlap in (14e-6, 18e-6):
        r = am.electrostatics(comb(overlap), [am.Terminal("stator", am.where(material="polysilicon"), 0.0), am.Terminal("rotor", am.where(material="moving"), 1.0)], device=device)
        caps.append(r.capacitance[1][1])
    dcdx = (caps[1] - caps[0]) / 4e-6
    plate = 2 * N * EPS0 * T / G
    v = 50.0
    return None, [
        ("capacitance at 14 um overlap", caps[0], None, "F"),
        ("capacitance at 18 um overlap", caps[1], None, "F"),
        ("dC/dx (parallel-plate estimate as reference)", dcdx, plate, "F/m"),
        ("drive force at 50 V", 0.5 * v * v * dcdx, 0.5 * v * v * plate, "N"),
    ]


if __name__ == "__main__":
    _, rows = run(device())
    table("comb drive: 5 moving fingers, 2 um gaps, 10 um thick", rows)
