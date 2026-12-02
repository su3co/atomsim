"""Equivalent circuits of resonators, for circuit simulation.

A mode of a resonator seen from an electrode is a series R-L-C branch in
parallel with the static capacitance (Butterworth-Van Dyke). `atomsim.bias`
computes the branch of an electrostatic resonator; `bvd_fit` extracts it
from the admittance of a piezoelectric one. The netlists are plain SPICE
and run in electronsim (or any SPICE).
"""

from __future__ import annotations

import math

import numpy as np


def bvd_netlist(name, rm, lm, cm, c0, nodes=("p", "n")):
    """SPICE subcircuit of a Butterworth-Van Dyke resonator."""
    a, b = nodes
    return "\n".join([
        f".subckt {name} {a} {b}",
        f"C0 {a} {b} {c0:.9e}",
        f"Rm {a} x1 {rm:.9e}",
        f"Lm x1 x2 {lm:.9e}",
        f"Cm x2 {b} {cm:.9e}",
        f".ends {name}",
    ])


def bvd_from_bias(row, name="resonator"):
    """Subcircuit from one entry of `Result.bias` computed with `motional=`."""
    m = row["motional"]
    return bvd_netlist(name, m["rm"], m["lm"], m["cm"], m["c0"])


def bvd_fit(freqs, admittance):
    """Butterworth-Van Dyke parameters of the strongest resonance in an
    admittance curve: series resonance at the peak of the conductance,
    parallel resonance at the peak of the resistance, quality factor from
    the 3 dB width of the conductance peak."""
    f = np.asarray(freqs, dtype=float)
    y = np.asarray(admittance)
    g = y.real
    i = int(np.argmax(g))
    fs = _vertex(f, g, i)
    r = (1.0 / y).real
    k = int(np.argmax(r))
    fp = _vertex(f, r, k)
    rm = 1.0 / g[i]
    half = g[i] / 2

    def crossing(step):
        """Frequency where the conductance falls to half its peak, by
        linear interpolation between the samples around the crossing."""
        k = i
        while 0 <= k + step < len(f) and g[k + step] > half:
            k += step
        if not 0 <= k + step < len(f):
            return float(f[k])
        return float(f[k] + (f[k + step] - f[k]) * (g[k] - half) / (g[k] - g[k + step]))

    q = fs / max(crossing(1) - crossing(-1), 1e-300)
    ws = 2 * math.pi * fs
    lm = q * rm / ws
    cm = 1.0 / (ws * ws * lm)
    c0 = cm / ((fp / fs) ** 2 - 1.0) if fp > fs else float("nan")
    return {"fs": fs, "fp": fp, "q": q, "rm": rm, "lm": lm, "cm": cm, "c0": c0, "k2_eff": (fp * fp - fs * fs) / (fp * fp) if fp > fs else float("nan")}


def _vertex(x, y, i):
    """Abscissa of the parabola through the three points around a maximum."""
    if i == 0 or i == len(x) - 1:
        return float(x[i])
    x0, x1, x2 = x[i - 1], x[i], x[i + 1]
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
    return float(-b / (2 * a)) if a != 0 else float(x1)


def bvd_admittance(freqs, rm, lm, cm, c0):
    """Admittance of the equivalent circuit (to compare with a simulation)."""
    w = 2 * math.pi * np.asarray(freqs, dtype=float)
    return 1j * w * c0 + 1.0 / (rm + 1j * w * lm + 1.0 / (1j * w * cm))


def shunt_s21(capacitance, freqs, z0=50.0, series_r=0.0, series_l=0.0):
    """Transmission S21 of a line of impedance `z0` with a capacitor to
    ground across it (an RF MEMS capacitive switch), optionally with the
    series resistance and inductance of the bridge: `S21 = 2 / (2 + Y z0)`."""
    w = 2 * math.pi * np.asarray(freqs, dtype=float)
    z = series_r + 1j * w * series_l + 1.0 / (1j * w * capacitance)
    return 2.0 / (2.0 + z0 / z)
