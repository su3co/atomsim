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
charge amplifiers and gives the scale factor and the noise. The same circuit
is then run in time: the drive is switched on, the proof mass builds up its
swing, the chip starts to turn, and the sense motion appears.

    python examples/gyroscope.py [--netlist gyroscope.cir] [--animate gyroscope.gif]
"""

import math

import numpy as np

import atomsim as am
from _common import palette, table

EPS0 = 8.8541878128e-12
KB = 1.380649e-23
um = 1e-6
A, T, G = 300 * um, 25 * um, 2 * um            # side of the proof mass, device layer, electrode gap
LB, WX, WY = 120 * um, 3 * um, 3.06 * um       # spring length; width of the beams that bend in x, in y
LE, WE, AN = 240 * um, 30 * um, 30 * um        # electrode length and width; anchor side
Q = 1000.0                                     # quality factor of both modes (the package pressure sets it)
VB, CF = 10.0, 0.2e-12                         # bias of the proof mass (V); feedback capacitor of a charge amplifier (F)
DRIVE = 0.05                                   # drive amplitude on each drive electrode (V)
TURN = (math.radians(100.0), 45e-3, 90e-3)     # in time: the rate the chip takes up (rad/s), when it starts to turn, the end of the run (s)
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


def gyroscope(cell=8 * um, cell_z=6.25 * um, *, spring_error=0.0, gap_error=0.0, silicon=None):
    """The structure. Each conductor has its own material name, so that a
    region can name it: the moving part is `silicon`, the others `anchor`,
    `dp`, `dn` (drive electrodes at +x and -x), `sp`, `sn` (sense electrodes
    at +y and -y)."""
    h = A / 2
    si = am.materials.library("silicon") if silicon is None else silicon
    model = am.Model(cell=cell)
    model.add(am.Box([-h, -h, 0], [h, h, T]), si)
    xs, ys = [-h, h], [-h, h]
    for sx in (-1, 1):
        for sy in (-1, 1):
            # from a corner of the mass: a beam along y (it bends in x), then a
            # beam along x back over the mass (it bends in y), to an anchor
            width = WX + (spring_error if (sx, sy) == (1, 1) else 0.0)
            x0, x1 = sorted((sx * (h - width), sx * h))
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
        gap = G + (gap_error if name == "sp" else 0.0)
        lo[axis], hi[axis] = sorted((s * (h + gap), s * (h + gap + WE)))
        model.add(am.Box(lo, hi), si.copy(name=name))
        # two cells across the gap
        (xs if axis == 0 else ys).extend([lo[axis], hi[axis], s * (h + gap / 2)])
        (ys if axis == 0 else xs).extend([-LE / 2, LE / 2])
    pad = 15 * um
    xs += [min(xs) - pad, max(xs) + pad]
    ys += [min(ys) - pad, max(ys) + pad]
    model.set_grid(lines(xs, cell), lines(ys, cell), lines([-10 * um, 0, T, T + 10 * um], cell_z))
    return model


def reduce(model, device="auto", **environment):
    fixed = [am.Fixed(am.where(material=n)) for n in TERMINALS[1:]]
    terminals = [am.Terminal("mass", am.where(material="silicon"))] + [am.Terminal(n, am.where(material=n)) for n in TERMINALS[1:]]
    return am.rom(model, fixed, terminals, n_modes=2, device=device, **environment)


def bench(sub, rate=0.0, bias=VB, drive=DRIVE, turn=None):
    """The subcircuit with its bias, a differential drive on the drive
    electrodes and a charge amplifier on each sense electrode. The chip
    turns at `rate`; with `turn = (rate, time)` it stands still until that
    time and then takes up the rate within a fifth of a millisecond."""
    turning = f"dc {rate}" if turn is None else f"pwl(0 0 {turn[1]} 0 {turn[1] + 0.2e-3} {turn[0]})"
    return sub + f"""
Vb tm 0 dc {bias}
Vd dp 0 dc 0 ac {drive} sin(0 {drive} {{fdrive}})
Ed dn 0 dp 0 -1
{am.circuits.charge_amplifier("p", "sp", "op", CF)}
{am.circuits.charge_amplifier("n", "sn", "on", CF)}
Eo out 0 op on 1
Vw wz 0 {turning}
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
    drive_displacement = velocity / wd * abs(part[0][0]) / part[0][0] ** 2
    rows.append(("drive displacement amplitude", drive_displacement, None, "m"))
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
    return {"netlist": sub, "fd": fd, "scale_factor": sf, "response": freqs, "noise": noise, "drive_displacement": drive_displacement}


def amplitude(t, x, f, t0, t1):
    """Amplitude of the part of `x` at the frequency `f` between `t0` and `t1`."""
    m = (t >= t0) & (t <= t1)
    return 2 * abs(np.trapezoid(x[m] * np.exp(-2j * math.pi * f * t[m]), t[m])) / (t[m][-1] - t[m][0])


def motion(rom, out, rows, per=200):
    """The circuit in time, with electronsim: the drive is switched on at
    t = 0, and the chip, at rest until then, starts to turn at `TURN[1]`.
    Returns the time, the displacement of the proof mass along x (drive) and
    along y (sense), and the differential output of the amplifiers.

    The time step is a two-hundredth of a period. The trapezoidal rule
    lengthens a period by `(omega dt)^2 / 12`, and a resonance of quality
    factor 1000 is a thousandth of its frequency wide: forty steps a period,
    ample for most circuits, would put the drive two widths off its
    resonance."""
    import electronsim as es

    rate, t_turn, t_end = TURN
    fd = out["fd"]
    net = bench(out["netlist"], turn=(rate, t_turn)).replace("{fdrive}", f"{fd:.6f}")
    tr = es.Circuit(net).tran(1 / (per * fd), t_end, tmax=1 / (per * fd))
    lam = np.asarray(rom.meta["lambda"])
    part = np.asarray(rom.participation)
    # modal coordinate: the voltage of the mode's capacitor over lambda; a mode that moves the mass as a whole displaces it by q / sqrt(mass)
    x = tr["v(x1.d0)"] / lam[0] / part[0][0]
    y = tr["v(x1.d1)"] / lam[1] / part[1][1]
    t = tr.time
    tau = 2 * Q / (2 * math.pi * fd)
    window = 20 / fd
    steady = out["drive_displacement"]
    rows.append((f"in time: drive swing {t_turn * 1e3:g} ms after switch-on / its steady value (1 - exp(-t / tau), tau = 2 Q / omega, as reference)",
                 amplitude(t, x, fd, t_turn - window, t_turn) / steady, 1 - math.exp(-(t_turn - window / 2) / tau), ""))
    rows.append((f"in time: output once the chip turns at {math.degrees(rate):g} deg/s (scale factor times rate as reference)",
                 amplitude(t, tr["v(out)"], fd, t_end - 5e-3, t_end), out["scale_factor"] * rate, "V"))
    rows.append(("in time: sense swing at the end of the run", amplitude(t, y, fd, t_end - 5e-3, t_end), None, "m"))
    return {"time": t, "x": x, "y": y, "out": tr["v(out)"], "fd": fd}


def animate(rom, mo, path, frames=90, dark=False):
    """The proof mass on its springs from above, as an animated image: half
    of the frames before the chip turns and half at the end of the run,
    twelve frames to a period of the drive. The drive motion is drawn so
    that its swing is a tenth of the mass, the sense motion with its own,
    larger factor (it is ten thousand times smaller); both factors are in
    the title."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import ListedColormap

    c, rc = palette(dark)
    plt.rcParams.update(rc)
    shapes = rom.arrays["modes"]
    iz = shapes.shape[3] // 2
    xn, yn = np.meshgrid(np.asarray(rom.x), np.asarray(rom.y), indexing="ij")
    material = rom.arrays["material"][:, :, iz - 1]
    part = np.asarray(rom.participation)
    # shapes of unit displacement of the mass: mode / (its value on the mass)
    sx, sy = shapes[0, :, :, iz, :2] * part[0][0], shapes[1, :, :, iz, :2] * part[1][1]
    t, x, y, fd = mo["time"], mo["x"], mo["y"], mo["fd"]
    t_turn, t_end = TURN[1], TURN[2]
    fx = 0.1 * A / abs(x).max()
    fy = 0.04 * A / max(amplitude(t, y, fd, t_end - 5e-3, t_end), 1e-30)
    half = frames // 2
    times = np.concatenate([t_turn - (half - np.arange(half)) / (12 * fd), t_end - (frames - half - np.arange(frames - half)) / (12 * fd)])
    xs, ys = np.interp(times, t, x), np.interp(times, t, y)
    # the moving silicon in one colour, the anchors and the electrodes in another
    colours = np.where(material == 1, 1.0, np.where(material > 1, 0.0, np.nan))
    two = ListedColormap([c["ink2"], c["accent"]])
    fig, ax = plt.subplots(figsize=(4.6, 4.9), dpi=100)

    def draw(k):
        ax.clear()
        gx = xn + fx * xs[k] * sx[..., 0] + fy * ys[k] * sy[..., 0]
        gy = yn + fx * xs[k] * sx[..., 1] + fy * ys[k] * sy[..., 1]
        ax.pcolormesh(gx * 1e6, gy * 1e6, colours, cmap=two, vmin=0.0, vmax=1.0, shading="flat")
        lo = max(0, k - 11)
        ax.plot(fx * xs[lo:k + 1] * 1e6, fy * ys[lo:k + 1] * 1e6, color=c["accent2"], lw=1.4)
        ax.set_aspect("equal")
        ax.set_axis_off()
        state = "at rest" if k < half else f"turning at {math.degrees(TURN[0]):g} deg/s"
        ax.set_title(f"chip {state}, t = {times[k] * 1e3:.2f} ms\ndrive x {fx:.0f}, sense x {fy:.1e}", fontsize=9)

    anim = FuncAnimation(fig, draw, frames=frames, interval=70)
    anim.save(path, writer=PillowWriter(fps=14))
    plt.close(fig)
    return path


def run(device="auto", netlist=None, in_time=False):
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
    if in_time and out:
        out["motion"] = motion(rom, out, rows)
    return (rom, out), rows


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="cpu, cuda:N or auto")
    ap.add_argument("--netlist", help="write the SPICE subcircuit of the reduced-order model to this file")
    ap.add_argument("--animate", help="write the motion of the proof mass, before and after the chip turns, to this animated image (.gif)")
    ap.add_argument("--dark", action="store_true", help="draw the animated image for a dark page")
    a = ap.parse_args()
    (rom, out), rows = run(a.device, a.netlist, in_time=True)
    table("gyroscope: 300 um proof mass on four L-shaped springs, 2 um gaps, 25 um thick", rows)
    if a.animate and out and "motion" in out:
        print("wrote", animate(rom, out["motion"], a.animate, dark=a.dark))
