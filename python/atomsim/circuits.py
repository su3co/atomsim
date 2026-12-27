"""Equivalent circuits of resonators and sensors, for circuit simulation.

A mode of a resonator seen from an electrode is a series R-L-C branch in
parallel with the static capacitance (Butterworth-Van Dyke). `atomsim.bias`
computes the branch of an electrostatic resonator; `bvd_fit` extracts it
from the admittance of a piezoelectric one. `rom_netlist` writes a whole
reduced-order model (`atomsim.rom`): several modes, every electrode, the
rotation and the acceleration of the frame. The netlists are SPICE; the
reduced-order model uses formula sources (`B` elements with `Q = ...`),
which electronsim reads.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np


def charge_amplifier(name, sense, output, capacitance, resistance=1e9, open_loop_gain=1e6):
    """Inverting voltage amplifier with parallel feedback C and bleed R."""
    return (f"E{name} {output} 0 0 {sense} {open_loop_gain}\n"
            f"C{name} {output} {sense} {capacitance}\nR{name} {output} {sense} {resistance}")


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


def _terms(pairs):
    """`a*x + b*y` from (coefficient, factor) pairs, without the zero terms."""
    out = [f"{c:.12e}*{f}" if f else f"{c:.12e}" for c, f in pairs if c != 0.0]
    return " + ".join(out) if out else "0"


def _meta(rom):
    """The scalars and tables of a result: a `Result`, its `meta`, or the
    path of a `meta.json` (or of the folder that holds it)."""
    if isinstance(rom, (str, os.PathLike)):
        path = Path(rom)
        rom = json.loads((path / "meta.json" if path.is_dir() else path).read_text())
    m = rom if isinstance(rom, dict) else rom.meta
    missing = [k for k in ("lambda", "terminals", "capacitance", "dcapacitance", "d2capacitance", "coriolis", "participation") if k not in m]
    if missing:
        raise ValueError(f"this is not the result of a `rom` study: it has no {', '.join(missing)}")
    return m


def _pressure_curve(pressures, values):
    """Linear interpolation in log pressure, constant outside the knots."""
    result = f"{values[0]:.12e}"
    for a, b, x, y in zip(pressures, pressures[1:], values, values[1:]):
        if x != y:
            slope = (y - x) / math.log(b / a)
            result += f"+({slope:.12e})*ln(min({b:.12e},max({a:.12e},pressure))/{a:.12e})"
    return result


def rom_netlist(rom, name="mems", q=None, modes=None, rate=True, acceleration=False, drop=1e-9):
    """SPICE subcircuit of a reduced-order model: the result of
    `atomsim.rom`, or the `meta.json` that `atomsim run` wrote for a study of
    type `rom` (its path, its folder, or its content).

    Pins: one per terminal, in the order of the study; then `wx wy wz`, the
    rotation rate of the frame (1 V is 1 rad/s) when `rate`; then `ax ay az`,
    its acceleration (1 V is 1 m/s^2) when `acceleration`. Unused rate and
    acceleration pins are grounded by the user.

    Each mode is a loop whose current is the modal velocity and whose
    voltages are modal forces (unit modal mass: 1 H, a capacitor `1/lambda`,
    a resistor `omega/Q`). Its force is that of the field,
    `1/2 sum V_k V_l dC_kl/dq`, of the rotation, `2 W . g dq/dt` from the
    other modes, and of the acceleration. Each terminal carries the charge
    `sum_l C_kl(q) V_l`, with the capacitance matrix to second order in the
    modal coordinates: the motional currents, the electrostatic softening and
    the drive at twice the frequency of an unbiased electrode follow from it.
    The model is nonlinear in the voltages, so the bias is applied in the
    circuit, not here.

    With a loss budget, `pressure` (Pa) and `tdev` (K) on the instance
    change the losses, frequencies and gaps. `tbath` is the simulator's
    global noise temperature in K (300.15 for the default .temp 27).
    Its ratio to tdev sets the modal resistor noise for both noise analyses.
    Without a budget the default Q is 1000.

    `q` is the quality factor of every mode, or one per mode: the default of
    the subcircuit parameter `q<mode>` (an instance may set it, as in
    `X1 ... mems q0=5000`). `modes` keeps some modes (indices); the default
    is all. Couplings smaller than `drop` times the largest of their kind are
    left out.
    """
    m = _meta(rom)
    lam = list(m["lambda"])
    keep = list(range(len(lam))) if modes is None else [int(i) for i in modes]
    env = m.get("loss_budget")
    physical = q is None and env is not None
    if q is None:
        q = [env["modes"][i]["q"] for i in keep] if physical else 1000.0
    qs = [float(q)] * len(keep) if np.isscalar(q) else [float(x) if x is not None else math.inf for x in q]
    if len(qs) != len(keep):
        raise ValueError(f"{len(keep)} modes are kept and {len(qs)} quality factors given")
    if any(not (x > 0 and (physical or math.isfinite(x))) for x in qs):
        raise ValueError("quality factors must be positive and finite")
    if any(lam[i] <= 0 for i in keep):
        raise ValueError("a kept mode has no restoring stiffness (zero or negative lambda): constrain the structure or leave the mode out")
    terms = [str(t).lower() for t in m["terminals"]]
    nt = len(terms)
    c0 = np.asarray(m["capacitance"], float)
    c1 = np.asarray(m["dcapacitance"], float)
    c2 = np.asarray(m["d2capacitance"], float)
    g = np.asarray(m["coriolis"], float)
    part = np.asarray(m["participation"], float)
    freqs = np.asarray(m["frequencies"], float)
    pins = [f"t_{t}" for t in terms]
    extra = (["wx", "wy", "wz"] if rate else []) + (["ax", "ay", "az"] if acceleration else [])
    big1 = max((abs(c1[i]).max() for i in keep), default=0.0)
    big2 = max((abs(c2[i]).max() for i in keep), default=0.0)
    bigg = max((abs(g[i][j]).max() for i in keep for j in keep), default=0.0)
    params = [f"q{i}={0 if physical else qs[n]:g}" for n, i in enumerate(keep)]
    if env:
        params += [f"pressure={env['pressure']:.12g}", f"tdev={env['temperature']:.12g}", "tbath=300.15"]
    out = [f"* reduced-order model written by atomsim: {len(keep)} modes, terminals {', '.join(terms)}",
           f"* modal coordinates of unit modal mass; mode k: velocity i(V{{k}}q), displacement v(d{{k}})/lambda",
           f".subckt {name} {' '.join(pins + extra)} {' '.join(params)}"]
    for p in extra:
        out.append(f"R{p} {p} 0 1g")
    disp = {i: f"(v(d{i})*{1.0 / lam[i]:.12e})" for i in keep}
    if env:
        out += [f".param dtmems={{tdev-{env['temperature']:.12g}}}", f".param dilation={{1+({env['expansion']:.12e})*dtmems}}"]
        for i in keep:
            mode = env["modes"][i]
            out += [f".param w{i}={{{math.sqrt(lam[i]):.12e}*(1+({mode['tcf']:.12e})*dtmems)}}",
                    f".param k{i}={{w{i}*w{i}}}"]
            disp[i] = f"(v(d{i})/k{i})"
            if physical and max(mode["damping"]) > 0:
                damping = _pressure_curve(env["pressures"], np.log(mode["damping"]))
                tc = _pressure_curve(env["pressures"], mode["tc_damping"])
                fallback = f"exp(({damping})+({tc})*dtmems)"
            else:
                fallback = "0"
            out.append(f".param damp{i}={{if(q{i}>0,w{i}/max(1e-300,q{i}),{fallback})}}")
    for n, i in enumerate(keep):
        w = math.sqrt(lam[i])
        force = []
        for k in range(nt):
            for l in range(k, nt):
                half = 0.5 if k == l else 1.0
                vv = f"v({pins[k]})*v({pins[l]})"
                if abs(c1[i][k][l]) > drop * big1:
                    force.append((half * c1[i][k][l], vv))
                if abs(c2[i][k][l]) > drop * big2:
                    force.append((half * c2[i][k][l], f"{disp[i]}*{vv}" + ("/dilation" if env else "")))
        if rate:
            for j in keep:
                if j != i and abs(g[i][j]).max() > drop * bigg:
                    w3 = _terms([(2.0 * g[i][j][a], f"v({'wx wy wz'.split()[a]})") for a in range(3)])
                    force.append((1.0, f"({w3})*i(V{j}q)"))
        if acceleration:
            force.extend((-part[i][a], f"v({'ax ay az'.split()[a]})") for a in range(3))
        if env:
            # The resistor and the controlled force together give damping b.
            # Only the resistor fluctuates, at 4 k T_bath R = 4 k T_dev b.
            force.append((1.0, f"damp{i}*(tdev/tbath-1)*i(V{i}q)"))
        out += [f"* mode {i}: {freqs[i]:.6g} Hz, Q {qs[n]:g}",
                f"B{i}f f{i} 0 V = {_terms(force)}",
                f"V{i}q f{i} a{i} 0",
                f"L{i} a{i} b{i} 1"]
        if env:
            out += [f".if (damp{i}>0)", f"R{i} b{i} d{i} {{damp{i}*tdev/tbath}}", ".else",
                    f"V{i}lossless b{i} d{i} 0", ".endif", f"C{i} d{i} 0 {{1/k{i}}}"]
        else:
            out += [f"R{i} b{i} d{i} {{{w:.12e}/q{i}}}", f"C{i} d{i} 0 {1.0 / lam[i]:.12e}"]
    for k in range(nt):
        charge = []
        for l in range(nt):
            coef = [(c0[k][l], "dilation" if env else "")]
            for i in keep:
                if abs(c1[i][k][l]) > drop * big1:
                    coef.append((c1[i][k][l], disp[i]))
                if abs(c2[i][k][l]) > drop * big2:
                    coef.append((0.5 * c2[i][k][l], f"{disp[i]}*{disp[i]}" + ("/dilation" if env else "")))
            charge.append(f"({_terms(coef)})*v({pins[l]})")
        out.append(f"B{terms[k]}c {pins[k]} 0 Q = {' + '.join(charge)}")
    out.append(f".ends {name}")
    return "\n".join(out) + "\n"


def pressure_bridge_netlist(resistances, supply=1., gain=10., temperature=300.):
    """A four-active-arm bridge and a three-op-amp instrumentation amplifier.

    Arms run from supply to left, left to ground, supply to right and right
    to ground. The output is gain times the right-minus-left differential.
    Temperature is in K and each arm resistance is in ohms.
    """
    r = np.asarray(resistances,dtype=float)
    if r.shape!=(4,) or not np.all(np.isfinite(r)) or np.min(r)<=0:
        raise ValueError("give four positive finite bridge resistances")
    if not np.all(np.isfinite([gain,supply,temperature])) or gain<=1 or temperature<=0:
        raise ValueError("give a finite supply, gain above one and positive temperature")
    return f"""* Piezoresistive pressure bridge
.temp {temperature-273.15:.12g}
Vexc exc 0 {supply:.12g} ac 1
Ra exc left {r[0]:.14g}
Rb left 0 {r[1]:.14g}
Rc exc right {r[2]:.14g}
Rd right 0 {r[3]:.14g}
Ea oa 0 left na 1e8
Eb ob 0 right nb 1e8
Rfa oa na 10k
Rfb ob nb 10k
Rg na nb {20000/(gain-1):.14g}
R1 oa minus 10k
R2 out minus 10k
R3 ob plus 10k
R4 plus 0 10k
Ed out 0 plus minus 1e8
"""
