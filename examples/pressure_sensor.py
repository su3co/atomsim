"""A square silicon diaphragm under pressure: the plate of a pressure sensor.

Centre deflection and edge stress against the theory of clamped thin plates
(Timoshenko), then the capacitance of the diaphragm over a fixed electrode as
the pressure deflects it.

    python examples/pressure_sensor.py
"""

import numpy as np

import atomsim as am
from _common import device, table

A, T, GAP = 400e-6, 8e-6, 2e-6
E, NU = 170e9, 0.28


def run(device="auto", p=20e3):
    model = am.Model(cell=[5e-6, 5e-6, 2e-6])
    model.add(am.Box([0, 0, 0], [A, A, T]), "si_iso")
    edges = [am.Fixed(am.where(x=0)), am.Fixed(am.where(x=A)), am.Fixed(am.where(y=0)), am.Fixed(am.where(y=A))]
    res = am.static(model, edges, [am.Pressure(am.where(z=T), "z+", p)], device=device)
    d = E * T**3 / (12 * (1 - NU**2))
    w0 = -res.at("displacement", [A / 2, A / 2, T / 2])[2]
    # bending stress next to the middle of an edge: the stress of the top
    # layer of elements there, extrapolated linearly to the surface
    c = res.centers
    j = c.shape[1] // 2
    zc = c[0, j, -1, 2]
    surface = abs(res.stress[0, j, -1, 0]) * (T / 2) / (zc - T / 2)
    rows = [
        ("centre deflection", w0, 0.00126 * p * A**4 / d, "m"),
        (f"surface stress {c[0, j, -1, 0] * 1e6:.1f} um from the edge centre", surface, None, "Pa"),
        ("plate theory at the edge itself (0.308 p a^2 / t^2)", 0.308 * p * A**2 / T**2, None, "Pa"),
    ]
    return res, rows


def capacitance_curve(device="auto"):
    """Capacitance of the deflected diaphragm over an electrode 2 um below it."""
    out = []
    for p in (0.0, 10e3, 20e3, 40e3):
        model = am.Model(cell=[20e-6, 20e-6, 4e-6], min=[0, 0, -GAP - 1e-6], max=[A, A, T])
        model.add(am.Box([0, 0, -GAP - 1e-6], [A, A, -GAP]), "aluminum")
        model.add(am.Box([0, 0, 0], [A, A, T]), "si_iso")
        model.set_grid(np.linspace(0, A, 21), np.linspace(0, A, 21), [-GAP - 1e-6, -GAP, -GAP * 0.75, -GAP * 0.5, -GAP * 0.25, 0.0, T / 2, T])
        edges = [am.Fixed(am.where(z=(-GAP - 1e-6, -GAP))), am.Fixed(am.where(x=0, z=(0, T))), am.Fixed(am.where(x=A, z=(0, T))), am.Fixed(am.where(y=0, z=(0, T))), am.Fixed(am.where(y=A, z=(0, T)))]
        terminals = [am.Terminal("electrode", am.where(z=(-GAP - 1e-6, -GAP)), 0.0), am.Terminal("diaphragm", am.where(z=(0, T)), 1e-3)]
        loads = [am.Pressure(am.where(z=T), "z+", p)] if p else []
        r = am.bias(model, edges, terminals, [1.0], domain=am.where(z=(-GAP, 0)), loads=loads, device=device)
        out.append((p, r.bias[0]["capacitance"][1][1]))
    return out


if __name__ == "__main__":
    dev = device()
    res, rows = run(dev)
    table("silicon diaphragm 400 x 400 x 8 um under 20 kPa", rows)
    print("capacitance over a 2 um gap:")
    for p, c in capacitance_curve(dev):
        print(f"  {p / 1e3:5.0f} kPa   {c * 1e15:8.2f} fF")
