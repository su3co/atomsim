"""A scanning micromirror: a plate on two torsion bars over two electrodes.

A 400 um silicon plate, 10 um thick, hangs on two thin bars along its
middle line and turns about them. Under each half lies an electrode, 12 um
below. A voltage on one electrode pulls its half down and tilts the plate;
a laser beam reflected by the plate turns by twice the tilt. Such mirrors
steer the beams of projectors and lidars: tilted quasi-statically up to the
angle where the electrode pulls the plate in, or swung at their torsional
resonance, where a small voltage makes a large angle.

The script goes through both uses:

* the torsional mode against the theory of the twisted bar, and its quality
  factor from the gas squeezed under the plate, in open air and in a
  package at a hundredth of an atmosphere;
* the voltage at which the plate is pulled onto the electrode, against the
  torque of parallel plates;
* the tilt at voltages below that;
* the resonant scan of the packaged mirror in time (the implicit transient
  study): an alternating voltage on a bias builds up the swing, cycle by
  cycle.

    python examples/micromirror.py [--animate micromirror.gif]
"""

import math

import numpy as np

import atomsim as am
from _common import palette, table

EPS0 = 8.8541878128e-12
um = 1e-6
A, T = 400 * um, 10 * um                 # side and thickness of the plate
LB, WB = 150 * um, 3 * um                # length and width of each torsion bar (as thick as the plate)
GAP = 12 * um                            # plate to electrodes
E1, E2 = 10 * um, A / 2                  # an electrode reaches from E1 to E2 from the axis
AN = 20 * um                             # anchors
VOLTS = (20.0, 30.0, 40.0, 50.0)         # static tilt at these voltages on one electrode
BIAS, DRIVE = 20.0, 5.0                  # the resonant scan: bias and alternating amplitude on one electrode (V)
PACKAGE = 1.0e3                          # gas pressure in the package of the resonant scanner (Pa)
WAVELENGTH = 633e-9


def mirror(cell=40 * um):
    """The plate (`si_iso`) on its bars, the anchors, the two electrodes."""
    si = am.materials.library("si_iso")
    h = A / 2
    model = am.Model(cell=cell)
    model.add(am.Box([-h, -h, 0], [h, h, T]), si)
    for s in (-1, 1):
        y0, y1 = sorted((s * h, s * (h + LB)))
        model.add(am.Box([-WB / 2, y0, 0], [WB / 2, y1, T]), si)
        ya0, ya1 = sorted((s * (h + LB), s * (h + LB + AN)))
        model.add(am.Box([-AN / 2, ya0, 0], [AN / 2, ya1, T]), si.copy(name="anchor"))
    for name, s in (("right", 1), ("left", -1)):
        x0, x1 = sorted((s * E1, s * E2))
        model.add(am.Box([x0, -h, -GAP - 2 * um], [x1, h, -GAP]), am.materials.library("aluminum").copy(name=name))
    # four cells across a bar and ten along it, six through the thickness: a twisted bar needs its cross-section resolved
    half = list(np.linspace(E1, h, round((h - E1) / cell) + 1))
    xs = sorted(set([-h - 20 * um] + [-v for v in half] + [-AN / 2] + list(np.linspace(-WB / 2, WB / 2, 5)) + [AN / 2] + half + [h + 20 * um]))
    bar = list(np.linspace(h, h + LB, 11))
    ys = sorted(set([-(h + LB + AN)] + [-v for v in bar] + list(np.linspace(-h, h, round(A / cell) + 1)) + bar + [h + LB + AN]))
    zs = [-GAP - 2 * um] + list(np.linspace(-GAP, 0, 5)) + list(np.linspace(0, T, 7))[1:] + [T + 10 * um]
    model.set_grid(xs, ys, zs)
    fixed = [am.Fixed(am.where(material=n)) for n in ("anchor", "right", "left")]
    return model, fixed, si


def bar_theory(si):
    """Torsional stiffness of the two bars (Saint-Venant's rectangle) and
    the frequency of the plate turning on them."""
    shear = np.asarray(si["stiffness"])[3][3]
    beta = 1 / 3 - 0.21 * (WB / T) * (1 - WB**4 / (12 * T**4))
    stiffness = 2 * shear * beta * T * WB**3 / LB
    inertia = si["density"] * A * A * T * (A * A + T * T) / 12
    return stiffness, math.sqrt(stiffness / inertia) / (2 * math.pi)


def plate_torque(theta):
    """Torque per volt squared of parallel plates at the tilt `theta`: the
    pressure `eps0 V^2 / 2 g^2` with the local gap, over the electrode."""
    f = lambda x: GAP / (GAP - x * theta) + math.log(GAP - x * theta)
    return EPS0 * A / (2 * theta * theta) * (f(E2) - f(E1))


def plate_theory(stiffness):
    """Pull-in voltage and tilt of the parallel-plate picture, and the tilt
    at a voltage below it (the smaller root of the balance of torques)."""
    thetas = np.linspace(1e-6, 0.999 * GAP / E2, 20000)
    v2 = np.array([stiffness * th / plate_torque(th) for th in thetas])
    i = int(np.argmax(v2))

    def tilt(volts):
        return float(np.interp(volts * volts, v2[: i + 1], thetas[: i + 1]))

    return math.sqrt(v2[i]), thetas[i], tilt


def angle(res, field):
    """Tilt of the plate (rad) from a displacement field: the slope of its
    top surface across the axis, on the line y = 0."""
    x, y = np.asarray(res.x), np.asarray(res.y)
    iy = int(np.argmin(abs(y)))
    on = (abs(x) <= A / 2 + 1e-9) & (abs(x) >= E1 - 1e-9)
    iz = int(np.argmin(abs(np.asarray(res.z) - T)))
    return float(np.polyfit(x[on], field[on, iy, iz, 2], 1)[0])


def run(device="auto"):
    model, fixed, si = mirror()
    stiffness, f_ref = bar_theory(si)
    # the modes, with the air under the plate
    under = am.where(x=(-A / 2, A / 2), y=(-A / 2, A / 2), z=0.0)
    mod = am.modal(model, fixed, n_modes=2, film=am.SqueezeFilm(under, "z-", GAP), device=device)
    f0, q_air = mod.frequencies[0], mod.q_film[0]
    q = am.modal(model, fixed, n_modes=1, film=am.SqueezeFilm(under, "z-", GAP, pressure=PACKAGE), device=device).q_film[0]
    rows = [
        ("torsional mode (twisted bars as reference)", f0, f_ref, "Hz"),
        ("next mode (the plate moving up and down)", mod.frequencies[1], None, "Hz"),
        ("quality factor of the torsional mode in open air (the film under the plate)", q_air, None, ""),
        (f"the same in a package at {PACKAGE / 1e3:g} kPa", q, None, ""),
    ]
    # pulled onto an electrode
    terminals = [am.Terminal("mirror", am.where(material="si_iso")), am.Terminal("anchor", am.where(material="anchor")),
                 am.Terminal("right", am.where(material="right"), 1.0), am.Terminal("left", am.where(material="left"))]
    edge = am.where(x=A / 2, y=0.0, z=0.0)
    p = am.pull_in(model, fixed, terminals, travel=0.6 * GAP, steps=24, control=edge, device=device)
    v_ref, th_ref, tilt_ref = plate_theory(stiffness)
    rows += [
        ("pull-in voltage (parallel plates on the twisted bars as reference)", p.voltage_factor, v_ref, "V"),
        ("travel of the edge at pull-in / gap (the same reference)", abs(p.displacement) / GAP, th_ref * E2 / GAP, ""),
    ]
    # tilt below pull-in
    b = am.bias(model, fixed, terminals, VOLTS, device=device)
    tilts = []
    for volts, row in zip(VOLTS, b.bias):
        if row["pulled_in"]:
            break
        # the largest displacement is that of the edge over the electrode
        tilts.append((volts, row["max_displacement"] / (A / 2)))
    for volts, th in tilts:
        rows.append((f"tilt at {volts:g} V (parallel plates as reference)", math.degrees(th), math.degrees(tilt_ref(volts)), "deg"))
    rows.append((f"the beam turns by twice the tilt: at {tilts[-1][0]:g} V", 2 * math.degrees(tilts[-1][1]), None, "deg"))
    # the resonant scan in time: the part of the electrostatic pressure at the drive frequency, eps0 V_bias v / g^2, on the half over the electrode
    pressure = EPS0 * BIAS * DRIVE / GAP**2
    over = am.where(x=(E1, E2), y=(-A / 2, A / 2), z=0.0)
    load = [am.Pressure(over, "z-", pressure)]
    st = am.static(model, fixed, load, device=device)
    static_tilt = abs(angle(st, st.arrays["displacement"]))
    torque = pressure * A * (E2 * E2 - E1 * E1) / 2
    rows.append(("tilt per torque of the plate, static (twisted bars as reference)", static_tilt / torque, 1 / stiffness, "rad/Nm"))
    periods, per = math.ceil(1.6 * q), 40
    dt = 1 / (per * f0)
    steps = periods * per
    keep = range(per, steps + 1, per // 8)
    tr = am.transient(model, fixed, load, {"type": "sine", "freq": f0}, method="implicit", dt=dt, steps=steps, alpha=2 * math.pi * f0 / q,
                      probes={"edge": edge}, snapshots=keep, device=device)
    swing = np.asarray(tr.arrays["probe_edge"])[:, 2] / (A / 2)
    last = abs(swing[-per:]).max()
    # a resonance driven from rest: Q times the static tilt, approached as 1 - exp(-pi n / Q) after n periods
    expected = q * static_tilt * (1 - math.exp(-math.pi * (periods - 0.5) / q))
    rows += [
        (f"resonant scan in the package, {BIAS:g} V bias and {DRIVE:g} V alternating: swing after {periods} periods (Q times the static tilt as reference)", math.degrees(last), math.degrees(expected), "deg"),
        ("the beam then sweeps", 4 * math.degrees(last), None, "deg"),
        (f"spots the sweep resolves at {WAVELENGTH * 1e9:.0f} nm (sweep times aperture over wavelength)", 4 * last * A / WAVELENGTH, None, ""),
    ]
    frames = np.array([angle(tr, tr.arrays[f"displacement_{s}"]) for s in keep])
    out = {"f0": f0, "q": q, "q_air": q_air, "pull_in": p, "tilts": tilts, "time": np.asarray(tr.time), "swing": swing, "frame_times": np.array(list(keep)) * dt, "frames": frames}
    return out, rows


def animate(out, path, exaggeration=None, last_periods=6, dark=False):
    """The mirror from the side with a laser beam on it, as an animated
    image: the first periods of the scan and the last ones. The tilt is
    drawn `exaggeration` times larger (by default so that the full swing is
    drawn as 8 degrees), the beam with it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    col, rc = palette(dark)
    plt.rcParams.update(rc)
    t, th = out["frame_times"], out["frames"]
    n = 8 * last_periods
    pick = np.concatenate([np.arange(n), np.arange(len(th) - n, len(th))])
    scale = exaggeration or math.radians(8.0) / abs(th).max()
    h = A / 2 * 1e6
    fig, (ax, side) = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=100, gridspec_kw={"width_ratios": [1.25, 1.0]})
    side.plot(out["time"] * 1e3, np.degrees(out["swing"]), color=col["accent"], lw=0.8)
    side.set_xlabel("time (ms)")
    side.set_ylabel("tilt of the plate (deg)")
    marker = side.axvline(0.0, color=col["accent2"], lw=1.0)

    def draw(i):
        k = pick[i]
        a = th[k] * scale
        ax.clear()
        c, s = math.cos(a), math.sin(a)
        ax.plot([-h * c, h * c], [-h * s, h * s], color=col["ink"], lw=5, solid_capstyle="butt")
        for x0, x1 in ((E1 * 1e6, E2 * 1e6), (-E2 * 1e6, -E1 * 1e6)):
            ax.plot([x0, x1], [-3.2 * GAP * 1e6] * 2, color=col["ink2"], lw=4, solid_capstyle="butt")
        # a beam coming down at 20 degrees from the normal of the plate at rest, reflected about the tilted normal onto a screen
        inc = math.radians(20.0)
        ax.plot([0, -420 * math.tan(inc)], [0, 420], color=col["accent2"], lw=1.2)
        ax.plot([0, 400 * math.tan(inc + 2 * a)], [0, 400], color=col["accent2"], lw=1.2)
        ax.plot([0, 330], [400, 400], color=col["ink2"], lw=1.0)
        ax.plot([400 * math.tan(inc + 2 * a)], [400], "o", color=col["accent2"], ms=4)
        ax.set_xlim(-260, 340)
        ax.set_ylim(-70, 430)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"tilt {math.degrees(th[k]):+.2f} deg, drawn x {scale:.0f}", fontsize=9)
        marker.set_xdata([t[k] * 1e3, t[k] * 1e3])

    fig.tight_layout()
    anim = FuncAnimation(fig, draw, frames=len(pick), interval=70)
    anim.save(path, writer=PillowWriter(fps=14))
    plt.close(fig)
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="cpu, cuda:N or auto")
    ap.add_argument("--animate", help="write the scanning mirror with its beam to this animated image (.gif)")
    ap.add_argument("--dark", action="store_true", help="draw the animated image for a dark page")
    a = ap.parse_args()
    out, rows = run(a.device)
    table("micromirror: a 400 um plate on two 150 x 3 um torsion bars, electrodes 12 um below", rows)
    if a.animate:
        print("wrote", animate(out, a.animate, dark=a.dark))
