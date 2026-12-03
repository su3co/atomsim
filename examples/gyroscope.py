"""A vibratory rate gyroscope: from the structure to its circuit model.

A silicon proof mass hangs on four L-shaped springs, so that it can move
along x (the drive mode) and along y (the sense mode). Electrodes face its
four sides across 2 um gaps. When the chip turns about z at the rate W, the
Coriolis force `2 W g dq/dt` carries the driven motion into the sense mode.

The study `atomsim.rom` reduces the structure to what a circuit needs: the
two modes, their Coriolis coupling `g` (the angular gain), and the
capacitance matrix of the electrodes with its derivatives along each mode.
`atomsim.circuits.rom_netlist` writes it as a SPICE subcircuit, and
electronsim (if installed) drives it, reads the sense electrodes with two
charge amplifiers and gives the scale factor and the noise.

    python examples/gyroscope.py [--netlist gyroscope.cir]
"""

import math

import numpy as np

import atomsim as am
from _common import table

EPS0 = 8.8541878128e-12
KB = 1.380649e-23
um = 1e-6
A, T, G = 300 * um, 25 * um, 2 * um            # side of the proof mass, device layer, electrode gap
LB, WX, WY = 120 * um, 3 * um, 3.06 * um       # spring length; width of the beams that bend in x, in y
LE, WE, AN = 240 * um, 30 * um, 30 * um        # electrode length and width; anchor side
Q = 1000.0                                     # quality factor of both modes (the package pressure sets it)
VB, CF = 10.0, 0.2e-12                         # bias of the proof mass (V); feedback capacitor of a charge amplifier (F)
DRIVE = 0.05                                   # drive amplitude on each drive electrode (V)
TERMINALS = ("mass", "anchor", "dp", "dn", "sp", "sn")


def lines(marks, cell):
    """Grid lines through every mark, with cells no larger than `cell`."""
    merged = []
    for v in sorted(marks):
        if not merged or v - merged[-1] > 1e-9:
            merged.append(v)
    out = [merged[0]]
    for a, b in zip(merged, merged[1:]):
        n = max(1, math.ceil((b - a) / cell - 1e-9))
        out.extend(a + (b - a) * (k + 1) / n for k in range(n))
    return out


def gyroscope(cell=8 * um, cell_z=6.25 * um):
    """The structure. Each conductor has its own material name, so that a
    region can name it: the moving part is `silicon`, the others `anchor`,
    `dp`, `dn` (drive electrodes at +x and -x), `sp`, `sn` (sense electrodes
    at +y and -y)."""
    h = A / 2
    si = am.materials.library("silicon")
    model = am.Model(cell=cell)
    model.add(am.Box([-h, -h, 0], [h, h, T]), si)
    xs, ys = [-h, h], [-h, h]
    for sx in (-1, 1):
        for sy in (-1, 1):
            # from a corner of the mass: a beam along y (it bends in x), then a
            # beam along x back over the mass (it bends in y), to an anchor
            x0, x1 = sorted((sx * (h - WX), sx * h))
            y0, y1 = sorted((sy * h, sy * (h + LB)))
            model.add(am.Box([x0, y0, 0], [x1, y1, T]), si)
            xb0, xb1 = sorted((sx * h, sx * (h - LB)))
            yb0, yb1 = sorted((sy * (h + LB), sy * (h + LB + WY)))
            model.add(am.Box([xb0, yb0, 0], [xb1, yb1, T]), si)
            xa0, xa1 = sorted((sx * (h - LB), sx * (h - LB - AN)))
            ya0, ya1 = sorted((sy * (h + LB + WY), sy * (h + LB + WY - AN)))
            model.add(am.Box([xa0, ya0, 0], [xa1, ya1, T]), si.copy(name="anchor"))
            xs += [x0, x1, xb0, xb1, xa0, xa1]
            ys += [y0, y1, yb0, yb1, ya0, ya1]
    for name, axis, s in (("dp", 0, 1), ("dn", 0, -1), ("sp", 1, 1), ("sn", 1, -1)):
        lo, hi = [-LE / 2, -LE / 2, 0], [LE / 2, LE / 2, T]
        lo[axis], hi[axis] = sorted((s * (h + G), s * (h + G + WE)))
        model.add(am.Box(lo, hi), si.copy(name=name))
        # two cells across the gap
        (xs if axis == 0 else ys).extend([lo[axis], hi[axis], s * (h + G / 2)])
        (ys if axis == 0 else xs).extend([-LE / 2, LE / 2])
    pad = 15 * um
    xs += [min(xs) - pad, max(xs) + pad]
    ys += [min(ys) - pad, max(ys) + pad]
    model.set_grid(lines(xs, cell), lines(ys, cell), lines([-10 * um, 0, T, T + 10 * um], cell_z))
    return model


def reduce(model, device="auto"):
    fixed = [am.Fixed(am.where(material=n)) for n in TERMINALS[1:]]
    terminals = [am.Terminal("mass", am.where(material="silicon"))] + [am.Terminal(n, am.where(material=n)) for n in TERMINALS[1:]]
    return am.rom(model, fixed, terminals, n_modes=2, device=device)


def bench(sub, rate=0.0, bias=VB, drive=DRIVE):
    """The subcircuit with its bias, a differential drive on the drive
    electrodes and a charge amplifier on each sense electrode."""
    return sub + f"""
Vb tm 0 dc {bias}
Vd dp 0 dc 0 ac {drive} sin(0 {drive} {{fdrive}})
Ed dn 0 dp 0 -1
Ep op 0 0 sp 1e6
Cp op sp {CF}
Rp op sp 1g
En on 0 0 sn 1e6
Cn on sn {CF}
Rn on sn 1g
Eo out 0 op on 1
Vw wz 0 dc {rate}
X1 tm tm dp dn sp sn 0 0 wz gyro
"""


def circuit(rom, rows):
    """Scale factor and noise of the read-out, with electronsim."""
    try:
        import electronsim as es
    except ImportError:
        print("electronsim is not installed: the circuit part is skipped")
        return None
    sub = am.circuits.rom_netlist(rom, name="gyro", q=[Q, Q], modes=[0, 1])
    lam = np.asarray(rom.meta["lambda"])
    part = np.asarray(rom.participation)
    g = abs(np.asarray(rom.coriolis)[0][1][2])
    c1 = np.asarray(rom.dcapacitance)
    c2 = np.asarray(rom.d2capacitance)
    i_m, i_dp, i_sp = 0, 2, 4
    f0 = rom.frequencies[0]
    # the drive resonance under bias, from the circuit
    net = bench(sub).replace("{fdrive}", f"{f0:.6f}")
    freqs = es.Circuit(net).ac("lin", 2001, 0.985 * f0, 1.005 * f0)
    k = int(np.argmax(abs(freqs["i(x1.v0q)"])))
    fd = float(freqs.frequency[k])
    wd = 2 * math.pi * fd
    # the same from the model's numbers: the bias softens each mode by 1/2 sum V V d2C/dq2
    soft = [lam[m] - 0.5 * VB * VB * c2[m][i_m][i_m] for m in (0, 1)]
    rows.append(("drive resonance at 10 V bias (circuit; softened mode as reference)", fd, math.sqrt(soft[0]) / (2 * math.pi), "Hz"))
    velocity = abs(freqs["i(x1.v0q)"][k])
    force = 2 * abs(c1[0][i_dp][i_m]) * VB * DRIVE
    rows.append(("drive velocity amplitude (circuit; force Q / omega as reference)", velocity, force * Q / math.sqrt(lam[0]), "sqrt(kg) m/s"))
    rows.append(("drive displacement amplitude", velocity / wd * abs(part[0][0]) / part[0][0] ** 2, None, "m"))
    # scale factor: the differential output at 1 rad/s
    one = es.Circuit(bench(sub, rate=1.0).replace("{fdrive}", f"{fd:.6f}")).ac("lin", 1, fd, fd)
    zero = es.Circuit(bench(sub, rate=0.0).replace("{fdrive}", f"{fd:.6f}")).ac("lin", 1, fd, fd)
    sf = abs(one["v(out)"][0] - zero["v(out)"][0])
    sense = abs(complex(soft[1] - wd * wd, wd * math.sqrt(lam[1]) / Q))
    ref = 2 * (VB * abs(c1[1][i_sp][i_m]) / CF) * 2 * g * velocity / sense
    rows.append(("scale factor (circuit; Coriolis force through the sense mode as reference)", sf, ref, "V s/rad"))
    rows.append(("scale factor", sf * math.pi / 180 * 1e6, None, "uV per deg/s"))
    # Noise. The resistor of a mode's loop is its Brownian force, so the
    # noise analysis of the circuit holds the mechanical noise with that of
    # the read-out. A voltage density S at the carrier is the rate density
    # sqrt(2 S) / scale factor after synchronous demodulation.
    noise = es.Circuit(bench(sub).replace("{fdrive}", f"{fd:.6f}")).noise("v(out)", "vd", "lin", 1, fd, fd)
    deg = 180 / math.pi
    mech = math.sqrt(2 * float(noise["onoise(x1.r1:thermal)"][0])) / sf
    brown = math.sqrt(2) * math.sqrt(4 * KB * 300.15 * math.sqrt(lam[1]) / Q) / (2 * g * velocity)
    rows.append(("Brownian rate noise (circuit; force noise over Coriolis force as reference)", mech * deg, brown * deg, "deg/s/rtHz"))
    rows.append(("rate noise with the 1 gigaohm feedback resistors of the amplifiers", math.sqrt(2 * float(noise["onoise"][0])) / sf * deg, None, "deg/s/rtHz"))
    return {"netlist": sub, "fd": fd, "scale_factor": sf, "response": freqs, "noise": noise}


def run(device="auto", netlist=None):
    model = gyroscope()
    rom = reduce(model, device)
    f = rom.frequencies
    part = np.asarray(rom.participation)
    mass = part[0][0] ** 2
    c0 = np.asarray(rom.capacitance)
    c1 = np.asarray(rom.dcapacitance)
    c2 = np.asarray(rom.d2capacitance)
    g = np.asarray(rom.coriolis)[0][1]
    plate = EPS0 * LE * T / G
    rows = [
        ("drive mode (along x)", f[0], None, "Hz"),
        ("sense mode (along y)", f[1], None, "Hz"),
        ("moving mass of the drive mode (mass of the plate as reference)", mass, 2330.0 * A * A * T, "kg"),
        ("angular gain (two translations of one mass as reference)", abs(g[2]), 1.0, ""),
        ("drive electrode capacitance (parallel plates as reference)", -c0[2][0], plate, "F"),
        ("its slope dC/dx (parallel plates as reference)", abs(c1[0][2][0]) * math.sqrt(mass), plate / G, "F/m"),
        ("its curvature d2C/dx2 (parallel plates as reference)", abs(c2[0][2][0]) * mass, 2 * plate / G**2, "F/m2"),
    ]
    out = circuit(rom, rows)
    if netlist and out:
        with open(netlist, "w") as fh:
            fh.write(out["netlist"])
    return (rom, out), rows


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="cpu, cuda:N or auto")
    ap.add_argument("--netlist", help="write the SPICE subcircuit of the reduced-order model to this file")
    a = ap.parse_args()
    _, rows = run(a.device, a.netlist)
    table("gyroscope: 300 um proof mass on four L-shaped springs, 2 um gaps, 25 um thick", rows)
