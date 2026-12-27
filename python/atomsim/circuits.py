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


def magnetic_netlist(result, law, name="wound_core", *, branch_time=1e-9):
    """Field-derived ring as a multiport with paired pins p0 n0 ... and hx hy hz (A/m).

    Supply a linear {permeability} or scalar Jiles–Atherton law. Capacitors
    integrate irreversible magnetization and differentiate each flux linkage.
    """
    if "core_rom" in result:
        rom = result.core_rom
    else:
        if "permeability" not in law:
            raise ValueError("a hysteretic circuit requires a wound-ring reduction")
        # Incremental flux about a fixed bias. The constant bias linkage
        # disappears when differentiated at the port.
        nw = len(result.incremental_inductance)
        rom = dict(coupling=np.empty((0,nw)), air_inductance=result.incremental_inductance,
                   volumes=[], turn_areas=result.incremental_area)
    coupling = np.asarray(rom["coupling"])
    n, nw = coupling.shape
    pins = [pin for j in range(nw) for pin in (f"p{j}", f"n{j}")]
    lines = [f"* annular magnetic core, {n} sectors", f".subckt {name} {' '.join(pins)} hx hy hz"]
    for axis in "xyz":
        lines.append(f"Rh{axis} h{axis} 0 1e12")

    def weighted(weights, terms):
        return " + ".join(f"({w:.16e})*{v}" for w,v in zip(weights,terms) if w) or "0"

    field = [f"v(h{k})" for k in "xyz"]
    amps = [f"i(Vw{j})" for j in range(nw)]
    m = [f"v(m{i})" for i in range(n)]
    linear = "permeability" in law
    ms = 1. if linear else law["ms"]
    unstable = not linear and law["alpha"]*ms >= 3*law["a"]
    if unstable:
        if not (np.isfinite(branch_time) and branch_time > 0):
            raise ValueError("branch_time must be positive and finite")
        # Precondition transverse pole modes. The circulating mode has
        # eigenvalue one and keeps the specified relaxation time.
        mobility = np.linalg.inv(np.eye(n)+ms*np.asarray(rom["demag"])/(3*law["a"]))
    for i in range(n):
        h = weighted(rom["tangents"][i],field) + " + " + weighted(coupling[i],amps)
        demag = weighted(ms*np.array(rom["demag"][i]),m)
        if linear:
            lines.append(f"Bm{i} m{i} 0 V = ({law['permeability']-1:.16e})*(({h})-({demag}))")
            continue
        a, alpha, k, c = [law[key] for key in ("a","alpha","k","c")]
        # On a folded characteristic, the small positive time constant
        # selects the attracting solution continuous with the capacitor state.
        # Reducing branch_time tests the quasistatic limit for this drive.
        if unstable:
            d = ms*np.asarray(rom["demag"][i])
            demag = weighted(d, [f"({mj}-{m[i]})" for mj in m])+f"+({d.sum():.16e})*{m[i]}"
            error = f"(({h})-({demag})+({alpha*ms:.16e})*v(m{i}))/{a:.16e}-v(x{i})"
            speed = weighted(mobility[i], [f"v(err{j})" for j in range(n)])
            lines.extend([f"Berr{i} err{i} 0 V = {error}", f"Bu{i} u{i} 0 V = {speed}",
                          f"Gu{i} 0 x{i} u{i} 0 1", f"Ce{i} x{i} 0 {branch_time:.16e}"])
            rate = f"(v(u{i})/{branch_time:.16e})"
        else:
            lines.extend([f"Be{i} e{i} 0 V = (({h})-({demag})+({alpha*ms:.16e})*v(m{i}))/{a:.16e}",
                          f"Ve{i} e{i} x{i} 0", f"Ce{i} x{i} 0 1"])
            rate = f"i(Ve{i})"
        lines.extend([
            f"Ba{i} a{i} 0 V = if(abs(v(x{i}))<0.01,v(x{i})*(1/3-v(x{i})^2/45),1/tanh(v(x{i}))-1/v(x{i}))",
            f"Bi{i} 0 r{i} I = if((v(a{i})-v(r{i}))*{rate}>0,(v(a{i})-v(r{i}))*abs({rate})*{a/k:.16e},0)",
            f"Cr{i} r{i} 0 1", f"Rr{i} r{i} 0 1e15",
            f"Bm{i} m{i} 0 V = {c:.16e}*v(a{i})+{1-c:.16e}*v(r{i})"])
    mu0 = 4e-7*np.pi
    for j in range(nw):
        core = weighted(mu0*ms*np.asarray(rom["volumes"])*coupling[:,j],m)
        air = weighted(rom["air_inductance"][j],amps)
        bias = weighted(mu0*np.asarray(rom["turn_areas"][j]),field)
        lines.extend([f"Vw{j} p{j} w{j} 0", f"Hw{j} w{j} n{j} Vf{j} 1",
                      f"Bf{j} f{j} 0 V = ({air})+({core})+({bias})",
                      f"Vf{j} f{j} cf{j} 0", f"Cf{j} cf{j} 0 1"])
    return "\n".join(lines+[f".ends {name}", ""])


def fluxgate_pickup_noise(resistance, inductance, frequency, slope):
    """Return winding and OPA211 white noise at baseband, in T/sqrt(Hz).

    The phase detector folds the two carrier sidebands into baseband. The pickup
    slope is in peak V/T. The carrier is the second harmonic of the drive.
    """
    if not (resistance >= 0 and inductance >= 0 and frequency > 0 and slope > 0):
        raise ValueError("provide nonnegative R and L and positive frequency and slope")
    impedance = abs(resistance + 4j*np.pi*frequency*inductance)
    winding = np.sqrt(2*4*1.380649e-23*293.15*resistance)/slope
    amplifier = np.sqrt(2)*np.hypot(1.1e-9, 1.7e-12*impedance)/slope
    return winding, amplifier


def fluxgate_readout(result, law, frequency, peak, phase, resistance, coil_constant, slope, *, samples_per_period=1024, tuned_only=False, device="cpu"):
    """A driven three-winding fluxgate, tuned pickup, phase detector and field null.

    Winding order is drive, pickup, feedback. The external field points along x.
    Noise contributions cover the winding and OPA211. Intrinsic core noise is unknown.
    Set tuned_only to measure the tuned voltage slope without the feedback sweep.
    """
    import electronsim as es
    if device != "cpu":
        raise ValueError("the readout runs on the host")
    if frequency <= 0 or samples_per_period < 16:
        raise ValueError("provide positive drive frequency and at least 16 steps per period")
    circuit_step=1/(frequency*samples_per_period)
    mu0=4e-7*np.pi
    omega=4*np.pi*frequency
    l=np.asarray(result.core_rom["air_inductance"])
    cap=1/(omega**2*l[1,1])
    feedback_r=100.
    rail=2.5
    gain=20.
    # The feedback winding is current-driven with a sense resistor:
    # the amplifier regulates Icomp = Vcontrol/Rsense.
    scale=feedback_r/coil_constant
    target_pole=2*np.pi*20
    ki=target_pole*abs(scale)/(gain*slope)
    head=magnetic_netlist(result,law)
    def deck(field, tuned=False, closed=False, field_step=0.):
        # 45 MHz unity gain bandwidth gives a 2.25 MHz closed-loop pole.
        comp=(f"Bnull ctl 0 V = {rail}*tanh(v(integ)/{rail})\n"
              f"Rcomp ctl sense {feedback_r}\nVsense sense 0 0\nFcomp fb 0 Vsense 1\n") if closed else "Rcomp fb 0 1e7\n"
        drive_time=2/frequency
        external=(f"pwl(0 0 {drive_time:.12e} 0 {(drive_time+1e-7):.12e} {field_step/mu0:.12e})"
                  if field_step else f"{field/mu0:.12e}")
        return head + f"""
.options method=gear itl4=80
Vref drive 0 sin(0 1 {frequency})
Gdrive 0 d drive 0 {peak}
Rdrive d 0 1e5
Vext hx 0 {external}
Xhead d 0 p 0 fb 0 hx 0 0 wound_core
Rw p pickup {resistance}
Rinput pickup 0 1e9
Cinput pickup 0 {10e-12+(cap if tuned else 0):.15e}
Epre gain 0 pickup 0 {gain}
Rgain gain amp 1k
Cgain amp 0 {gain/(2*np.pi*45e6*1e3):.15e}
Bdetect mix 0 V = 2*v(amp)*cos({omega:.15e}*time+({phase:.15e}))
Rlp mix lpf 1k
Clp lpf 0 {1/(2*np.pi*160*1e3):.15e}
Gint 0 integ lpf 0 {ki*np.sign(scale):.15e}
Cint integ 0 1
Rint integ 0 1e10
""" + comp
    def simulate(net, duration):
        tr=es.Circuit(net).tran(circuit_step,duration,uic=True)
        if tr.time[-1] < duration*(1-1e-8):
            raise RuntimeError("fluxgate circuit stopped before the requested time")
        return tr
    def tuned_phasor(b):
        tr=simulate(deck(b,tuned=True),12/frequency)
        t=(11+np.arange(256)/256)/frequency
        v=np.interp(t,tr.time,tr["v(pickup)"])
        return 2*np.mean(v*np.exp(-1j*omega*t))
    delta=1e-6
    tuned_complex=(tuned_phasor(delta)-tuned_phasor(-delta))/(2*delta)
    tuned=abs(tuned_complex)
    if tuned_only:
        return dict(capacitance=cap,tuned_slope=tuned)
    zero=tuned_phasor(0.)
    tuned_levels=np.array([1.,5.,10.,25.,50.,125.])*1e-6
    tuned_errors=[float(np.real((tuned_phasor(b)-zero)/(b*tuned_complex))-1) for b in tuned_levels]
    # Use the ordinary coefficient of determination for the same field span
    # as the published measurement, with an intercept and uniform field steps.
    fit_fields=np.linspace(-125e-6,125e-6,11)
    fit_values=np.real(np.array([tuned_phasor(b) for b in fit_fields])*np.exp(-1j*np.angle(tuned_complex)))
    fit=np.polyfit(fit_fields,fit_values,1)
    tuned_r2=1-np.sum((fit_values-np.polyval(fit,fit_fields))**2)/np.sum((fit_values-fit_values.mean())**2)
    # Measure the actual feedback step and static transfer at three levels.
    # Cycle averages reject residual carrier in the reported dc control voltage.
    def closed_step(b):
        duration=0.065
        tr=simulate(deck(0.,closed=True,field_step=b),duration)
        t=np.arange(0,duration,1/(frequency*128))
        u=np.interp(t,tr.time,tr["v(ctl)"])
        avg=np.convolve(u,np.ones(128)/128,mode="valid")
        return t[127:]-63.5/(frequency*128),avg
    t,u=closed_step(5e-6)
    u5=np.mean(u[-512:])
    levels=np.array([-60.,-30.,30.,60.])*1e-6
    outputs=np.array([np.mean(closed_step(b)[1][-512:]) for b in levels])
    measured_scale=(outputs[-1]-outputs[0])/(levels[-1]-levels[0])
    linearity=np.max(abs(outputs-measured_scale*levels))/(abs(measured_scale)*levels[-1])
    # FFT of the differentiated closed-loop step, normalized to its dc value.
    begin=np.searchsorted(t,2/frequency-0.5/frequency)
    dv=np.diff(u[begin:])
    spectrum=abs(np.fft.rfft(dv,n=65536))
    freq=np.fft.rfftfreq(65536,1/(frequency*128))
    limit=np.flatnonzero(spectrum < spectrum[0]/np.sqrt(2))
    bandwidth=np.interp(spectrum[0]/np.sqrt(2),spectrum[limit[0]-1:limit[0]+1][::-1],
                        freq[limit[0]-1:limit[0]+1][::-1]) if len(limit) else float("nan")
    # Two sidebands of white noise fold into the unit-gain cosine detector.
    winding,amp=fluxgate_pickup_noise(resistance,l[1,1],frequency,slope)
    tuned_amp=np.sqrt(2)*np.hypot(1.1e-9/tuned,1.7e-12*abs(resistance+1j*omega*l[1,1])/slope)
    return dict(capacitance=cap,tuned_slope=tuned,tuned_errors=tuned_errors,tuned_levels=tuned_levels,
                tuned_r2=tuned_r2,tuned_noise=None,tuned_electronics_noise=np.hypot(winding,tuned_amp),scale=measured_scale,range=rail/abs(scale),
                bandwidth=bandwidth,linearity=linearity,step_5ut=u5,amp_noise=amp,winding_noise=winding,
                noise_1hz=None,noise_white=None,electronics_noise=np.hypot(amp,winding),
                netlist=deck(0.,closed=True,field_step=5e-6)+f".tran {circuit_step:.13g} 65m uic\n.end\n")


def amr_netlist(arms, supply, gain=100., frequency=1000., temperature=300.):
    """Four bridge arms switched between solved set and reset states, with synchronous readout.

    The two rows give the four resistances in ohms after the respective strap pulses.
    Read v(out) for the amplified right-minus-left voltage and v(demod) after reversal.
    """
    states = np.asarray(arms, dtype=float)
    if states.shape != (2, 4) or np.any(states <= 0) or not np.isfinite(states).all():
        raise ValueError("provide two four-arm resistance states in ohms")
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("flip frequency must be positive")
    deck = pressure_bridge_netlist(states[0], supply, gain, temperature)
    port = (("exc","left"), ("left","0"), ("exc","right"), ("right","0"))
    period = 1 / frequency
    lines = ["* Switched permalloy bridge and synchronous detector",
             f"Vflip flip 0 pulse(0 1 {period/2} {period*1e-5} {period*1e-5} {period/2-period*1e-5} {period})"]
    for i, (a,b) in enumerate(port):
        lines.append(f"Barm{i} {a} {b} I = v({a},{b})/({states[0,i]:.14g}+({states[1,i]-states[0,i]:.14g})*v(flip))")
    lines.extend(line for line in deck.splitlines() if not line.startswith(("*","Ra ","Rb ","Rc ","Rd ")))
    lines.append("Bdemod demod 0 V = (2*v(flip)-1)*v(out)")
    return "\n".join(lines) + "\n"
