"""An aluminium-nitride thin-film bulk acoustic resonator (FBAR).

A 1 um AlN film between molybdenum electrodes, vibrating in its thickness
mode (a laterally clamped column: the one-dimensional resonator). Resonance,
anti-resonance and coupling, the admittance curve, and the Butterworth-Van
Dyke circuit fitted to it (a SPICE subcircuit for electronsim).

    python examples/fbar.py
"""

import math

import numpy as np

import atomsim as am
from _common import device, table

T_ALN, T_MO, A = 1.0e-6, 0.1e-6, 0.2e-6
EPS0 = 8.8541878128e-12


def stack(electrodes=True, q=1500.0):
    aln = am.materials.library("aln", loss_factor=1.0 / q)
    mo = am.materials.library("molybdenum", loss_factor=1.0 / q)
    model = am.Model(cell=[A, A, 0.0125e-6])
    z0 = T_MO if electrodes else 0.0
    if electrodes:
        model.add(am.Box([0, 0, 0], [A, A, T_MO]), mo)
        model.add(am.Box([0, 0, z0 + T_ALN], [A, A, z0 + T_ALN + T_MO]), mo)
    model.add(am.Box([0, 0, z0], [A, A, z0 + T_ALN]), aln)
    terminals = [am.Terminal("bottom", am.where(z=z0), 0.0), am.Terminal("top", am.where(z=z0 + T_ALN), 1.0)]
    return model, terminals


def run(device="auto"):
    lateral = [am.Fixed(dofs="xy")]
    # bare film against the one-dimensional theory
    model, terminals = stack(electrodes=False)
    bare = am.piezo_modal(model, terminals, fixed=lateral, n_modes=3, port=1, device=device)
    aln = am.materials.library("aln")
    c33, e33, eps = aln["stiffness"][2][2], aln["piezo"][2][2], aln["permittivity"][2][2] * EPS0
    c33d = c33 + e33**2 / eps
    fa = math.sqrt(c33d / aln["density"]) / (2 * T_ALN)
    kt2 = e33**2 / (c33d * eps)
    # resonance: tan(X) / X = 1 / kt^2 with X = pi fr / (2 fa), by bisection
    lo, hi = 1e-6, math.pi / 2 - 1e-12
    for _ in range(200):
        x = 0.5 * (lo + hi)
        lo, hi = (x, hi) if math.tan(x) / x < 1 / kt2 else (lo, x)
    fr = 2 * fa * x / math.pi
    # with electrodes: the mass of the molybdenum lowers both frequencies
    model, terminals = stack(electrodes=True)
    loaded = am.piezo_modal(model, terminals, fixed=lateral, n_modes=3, port=1, device=device)
    fs, fp = loaded.resonances[1], loaded.antiresonances[1]
    # the whole band, with the resonance and the anti-resonance resolved
    q = 1500.0
    freqs = np.unique(np.concatenate([np.linspace(0.97 * fs, 1.03 * fp, 121), np.linspace(fs * (1 - 4 / q), fs * (1 + 4 / q), 161), np.linspace(fp * (1 - 4 / q), fp * (1 + 4 / q), 161)]))
    y = am.piezo_admittance(model, terminals, freqs, fixed=lateral, port=1, device=device).admittance
    fit = am.circuits.bvd_fit(freqs, y)
    # scale the column to a 100 x 100 um resonator
    area = (100e-6) ** 2 / A**2
    rows = [
        ("bare film resonance", bare.resonances[1], fr, "Hz"),
        ("bare film anti-resonance", bare.antiresonances[1], fa, "Hz"),
        ("bare film coupling k2_eff", bare.k2_eff[1], (fa**2 - fr**2) / fa**2, ""),
        ("with 100 nm Mo electrodes: series resonance", fs, None, "Hz"),
        ("with electrodes: parallel resonance", fp, None, "Hz"),
        ("with electrodes: k2_eff", loaded.k2_eff[1], None, ""),
        ("Q from the admittance (material Q 1500)", fit["q"], 1500.0, ""),
        ("C0 of a 100 x 100 um resonator", fit["c0"] * area, None, "F"),
        ("Rm of a 100 x 100 um resonator", fit["rm"] / area, None, "ohm"),
    ]
    netlist = am.circuits.bvd_netlist("fbar", fit["rm"] / area, fit["lm"] / area, fit["cm"] * area, fit["c0"] * area)
    return (freqs, y, fit, netlist), rows


if __name__ == "__main__":
    (freqs, y, fit, netlist), rows = run(device())
    table("AlN FBAR, 1 um film", rows)
    print(netlist)
