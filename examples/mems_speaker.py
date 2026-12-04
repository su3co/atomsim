"""A piezoelectric MEMS loudspeaker for the ear: its flaps, their sound, and how they move.

Two flaps of silicon carry a film of PZT and close an opening of 2 x 1.5 mm:
each is clamped along one edge, and the two meet across a narrow slit. A
voltage across the film stretches it; the silicon under it does not stretch,
so the flap bends (a unimorph), and the air the two flaps displace is the
sound. In an earbud that air is the small volume of the closed ear canal,
where a few cubic micrometres per volt are enough.

The script goes from the layers to the sound:

* a narrow test strip of the same layers against the theory of the unimorph
  (deflection per volt) and of the layered beam (resonance);
* one flap: deflection per volt, resonance, the air it displaces, its
  capacitance, and its response over the audio band (`piezo_harmonic`);
* the closed ear canal as a cavity of air with a vibrating patch
  (`acoustic_harmonic`), against the formula of a closed tube;
* the sound pressure level at the eardrum against frequency;
* the flaps in time (`piezo_transient`): a burst of a 2 kHz tone on the
  film, the motion it makes and the pressure that follows.

    python examples/mems_speaker.py [--animate speaker.gif]
"""

import math

import numpy as np

import atomsim as am
from _common import palette, table

um, mm = 1e-6, 1e-3
L, W = 1.0 * mm, 1.5 * mm                # one flap: from its clamped edge to the slit, and along the slit
TS, TP = 8 * um, 2 * um                  # silicon, PZT film
AN = 100 * um                            # the clamped part of the silicon
W_STRIP = 100 * um                       # the test strip
CELL = 50 * um
Q_FLAP = 10.0                            # quality factor of the flaps' first mode in air (assumed: the slit and the radiated sound set it)
VOLTS = 10.0                             # amplitude of the drive
EAR = (10 * mm, 9.5 * mm, 13 * mm)       # the closed ear canal as a box of air: 1.24 cm3, 13 mm from the speaker to the eardrum
P_REF = 20e-6                            # 0 dB SPL
BURST = (2000.0, 4.0)                    # the tone burst: frequency (Hz) and cycles


def flap(width, half=False):
    """A flap of the given width: silicon clamped over `AN`, PZT on the free
    part, the bottom of the film at ground and the voltage on its top. With
    `half` only the half up to the mirror plane y = width / 2 is modelled."""
    si = am.materials.library("silicon")
    pzt = am.materials.library("pzt5h")
    y1 = width / 2 if half else width
    model = am.Model(cell=CELL)
    model.add(am.Box([-AN, 0, 0], [L, y1, TS]), si)
    model.add(am.Box([0, 0, TS], [L, y1, TS + TP]), pzt)
    xs = [-AN, -AN / 2] + list(np.linspace(0, L, round(L / CELL) + 1))
    ys = list(np.linspace(0, y1, max(2, round(y1 / CELL)) + 1))
    model.set_grid(xs, ys, [0.0, TS / 2, TS, TS + TP])
    fixed = [am.Fixed(am.where(x=(-AN, 0.0)))]
    if half:
        fixed.append(am.Fixed(am.where(y=y1), dofs="y"))
    terminals = [am.Terminal("bottom", am.where(z=TS, material="pzt5h"), 0.0), am.Terminal("top", am.where(z=TS + TP), 0.0)]
    return model, fixed, terminals, (si, pzt)


def theory(si, pzt):
    """Tip deflection per volt of the unimorph (the bilayer formula, the
    film strained by `d31 V / t`) and first resonance of the layered beam."""
    sp, ss = np.linalg.inv(np.asarray(pzt["stiffness"])), np.linalg.inv(np.asarray(si["stiffness"]))
    d31 = (np.asarray(pzt["piezo"]) @ sp)[2, 0]
    e_p, e_s = 1 / sp[0, 0], 1 / ss[0, 0]
    m, n, h = TP / TS, e_p / e_s, TP + TS
    curvature = 6 * (d31 / TP) * (1 + m) ** 2 / (h * (3 * (1 + m) ** 2 + (1 + m * n) * (m * m + 1 / (m * n))))
    layers = [(e_s, TS, TS / 2, si["density"]), (e_p, TP, TS + TP / 2, pzt["density"])]
    axis = sum(e * t * z for e, t, z, _ in layers) / sum(e * t for e, t, _, _ in layers)
    stiffness = sum(e * (t**3 / 12 + t * (z - axis) ** 2) for e, t, z, _ in layers)
    f1 = 1.875104**2 / (2 * math.pi * L * L) * math.sqrt(stiffness / sum(r * t for _, t, _, r in layers))
    return curvature * L * L / 2, f1


def displaced(res, w):
    """Air displaced by the two flaps (m3) from the deflection `w` of the top
    nodes of the half flap: its integral over the half, times four."""
    x, y = np.asarray(res.x), np.asarray(res.y)
    free = x >= 0
    return 4 * np.trapezoid(np.trapezoid(w[free], y, axis=1), x[free])


def ear(freqs, device="cpu"):
    """Pressure at the eardrum per cubic metre of air displaced by the
    speaker, at each frequency: the closed canal as a box of air with rigid
    walls, the speaker a patch of its near wall that moves as one."""
    ax, ay, lz = EAR
    model = am.Model(cell=1 * mm)
    model.add(am.Box([0, 0, 0], [ax, ay, lz]), "air")
    x0, y0 = ax / 2 - L, ay / 2 - W / 2
    # cells of 0.5 mm over the speaker, wider ones beside it (the sound varies along the canal, hardly across it), 1 mm along the canal
    xs = [0.0, x0 / 2] + list(np.linspace(x0, x0 + 2 * L, 5)) + [ax - x0 / 2, ax]
    ys = [0.0, y0 / 2] + list(np.linspace(y0, y0 + W, 4)) + [ay - y0 / 2, ay]
    model.set_grid(xs, ys, np.linspace(0, lz, 14))
    patch = am.where(x=(x0, x0 + 2 * L), y=(y0, y0 + W), z=0.0)
    res = am.acoustic_harmonic(model, freqs, [{"type": "acceleration", "region": patch, "face": "z-", "accel": 1.0}], probes={"drum": am.where(z=lz)}, device=device)
    p = np.asarray(res.arrays["probe_drum"]).reshape(len(freqs), -1)[:, 0]
    # an acceleration of 1 m/s2 is a displacement of 1 / w^2 over the patch
    return p * (2 * math.pi * np.asarray(freqs)) ** 2 / (2 * L * W), model


def tube(freqs):
    """The same for a tube closed at the eardrum and driven over its whole
    near end: `rho c^2 / V` times `k l / sin(k l)`."""
    air = am.materials.library("air")
    ax, ay, lz = EAR
    kl = 2 * math.pi * np.asarray(freqs) / air["sound_speed"] * lz
    return air["density"] * air["sound_speed"] ** 2 / (ax * ay * lz) * kl / np.sin(kl)


def spl(pressure):
    return 20 * np.log10(np.abs(pressure) / math.sqrt(2) / P_REF)


def run(device="auto"):
    # the test strip against theory
    model, fixed, terminals, (si, pzt) = flap(W_STRIP)
    tip_ref, f1_ref = theory(si, pzt)
    one_volt = [terminals[0], am.Terminal("top", am.where(z=TS + TP), 1.0)]
    st = am.piezo_static(model, one_volt, fixed, device=device)
    strip_tip = st.arrays["displacement"][-1, :, -1, 2].mean()
    strip_f1 = am.piezo_modal(model, terminals, fixed, n_modes=1, port=1, device=device).resonances[0]
    rows = [
        ("test strip: tip deflection per volt (unimorph formula as reference)", strip_tip, tip_ref, "m/V"),
        ("test strip: first resonance (layered beam as reference)", strip_f1, f1_ref, "Hz"),
    ]
    # one flap of the speaker (its half, by symmetry)
    model, fixed, terminals, _ = flap(W, half=True)
    one_volt = [terminals[0], am.Terminal("top", am.where(z=TS + TP), 1.0)]
    st = am.piezo_static(model, one_volt, fixed, device=device)
    w = st.arrays["displacement"][:, :, -1, 2]
    volume = displaced(st, w)
    f1 = am.piezo_modal(model, terminals, fixed, n_modes=1, port=1, device=device).resonances[0]
    rows += [
        ("flap: deflection per volt at the middle of its free edge", w[-1, -1], None, "m/V"),
        ("flap: deflection per volt at a free corner", w[-1, 0], None, "m/V"),
        ("flap: first resonance", f1, None, "Hz"),
        ("air displaced per volt by the two flaps", volume, None, "m3/V"),
    ]
    # the response over the audio band: damping in proportion to the stiffness, Q_FLAP at the first mode
    beta = 1 / (Q_FLAP * 2 * math.pi * f1)
    freqs = np.unique(np.concatenate([np.geomspace(100, 12000, 25), [1000.0, BURST[0], 5000.0, 8000.0], f1 * np.array([0.9, 0.96, 1.0, 1.04, 1.1])]))
    freqs = freqs[freqs <= 12000]
    hr = am.piezo_harmonic(model, terminals, freqs, fixed, port=1, beta=beta, fields=range(len(freqs)), device=device)
    dv = np.array([displaced(hr, hr.arrays[f"displacement_{i}"][:, :, -1, 2]) for i in range(len(freqs))])
    at = lambda f: int(np.argmin(abs(freqs - f)))
    # the film as a capacitor: four half flaps in parallel
    y = 4 * np.asarray(hr.admittance)
    cap = y[0].imag / (2 * math.pi * freqs[0])
    rows += [
        ("capacitance of the speaker", cap, None, "F"),
        (f"current at 1 kHz and {VOLTS:g} V", abs(y[at(1000.0)]) * VOLTS, None, "A"),
    ]
    # the ear canal
    gain, cavity = ear(freqs, device)
    ref = tube(freqs)
    air = am.materials.library("air")
    canal = am.acoustic_modal(cavity, n_modes=2, device=device).frequencies[1]
    rows += [
        ("ear canal: pressure at the eardrum per mm3 displaced, 1 kHz (closed tube as reference)", abs(gain[at(1000.0)]) * 1e-9, ref[at(1000.0)] * 1e-9, "Pa"),
        ("the same at 8 kHz", abs(gain[at(8000.0)]) * 1e-9, ref[at(8000.0)] * 1e-9, "Pa"),
        ("ear canal: its own first resonance (half a wavelength as reference)", canal, air["sound_speed"] / (2 * EAR[2]), "Hz"),
    ]
    # the sound at the eardrum
    pressure = gain * dv * VOLTS
    level = spl(pressure)
    closed = spl(air["density"] * air["sound_speed"] ** 2 / np.prod(EAR) * dv[at(1000.0)] * VOLTS)
    rows += [
        (f"sound pressure level at the eardrum, 1 kHz, {VOLTS:g} V (closed volume, rho c2 dV / V, as reference)", level[at(1000.0)], closed, "dB"),
        ("the same at 100 Hz", level[0], None, "dB"),
        ("the same at 5 kHz", level[at(5000.0)], None, "dB"),
        ("the same at the resonance of the flaps", level[at(f1)], None, "dB"),
    ]
    # in time: a tone burst on the film
    fb, cycles = BURST
    dt = 1 / (32 * f1)
    steps = int((cycles / fb + 6 / f1) / dt)
    tip = am.where(x=L, y=W / 2, z=TS + TP)
    tr = am.piezo_transient(model, terminals, {"type": "tone_burst", "freq": fb, "cycles": cycles}, dt, steps=steps, volts=VOLTS, fixed=fixed, port=1, beta=beta,
                            probes={"tip": tip}, snapshots=range(1, steps + 1), device=device)
    w_t = np.array([tr.arrays[f"displacement_{s}"][:, :, -1, 2] for s in range(1, steps + 1)])
    dv_t = np.array([displaced(tr, f) for f in w_t])
    # at the tone's frequency the canal is still one volume to within its tube factor
    p_t = dv_t * abs(gain[at(fb)])
    tip_t = tr.arrays["probe_tip"][:, 2]
    harmonic_tip = abs(hr.arrays[f"displacement_{at(fb)}"][-1, -1, -1, 2]) * VOLTS
    rows += [
        (f"burst of {cycles:g} cycles at {fb / 1e3:g} kHz, {VOLTS:g} V: largest deflection of the free edge (steady tone as reference)", abs(tip_t).max(), harmonic_tip, "m"),
        ("its largest pressure at the eardrum (steady tone as reference)", abs(p_t).max(), abs(pressure[at(fb)]), "Pa"),
        ("charge moved on and off the film in the burst, peak", 4 * abs(tr.charge).max(), None, "C"),
    ]
    out = {"freqs": freqs, "level": level, "f1": f1, "dv": dv, "time": tr.time, "voltage": tr.voltage, "tip": tip_t, "pressure": p_t, "frames": w_t, "x": np.asarray(tr.x), "y": np.asarray(tr.y)}
    return out, rows


def animate(out, path, exaggeration=8.0, every=12, dark=False):
    """The two flaps through the burst as an animated image: the deflection
    drawn `exaggeration` times larger, with the voltage and the pressure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    c, rc = palette(dark)
    plt.rcParams.update(rc)
    x, y, frames, t = out["x"], out["y"], out["frames"], out["time"]
    free = x >= 0
    xf = x[free]
    # the half flap mirrored to the whole flap, and the second flap facing it across the slit
    yy = np.concatenate([y, W - y[-2::-1]])
    gx, gy = np.meshgrid(xf, yy, indexing="ij")
    whole = lambda w: np.concatenate([w[free], w[free][:, -2::-1]], axis=1)
    peak = np.abs(frames).max()
    fig = plt.figure(figsize=(7.2, 3.4), dpi=80)
    ax = fig.add_axes([0.0, 0.0, 0.56, 1.0], projection="3d")
    side = fig.add_axes([0.66, 0.18, 0.31, 0.68])
    side.plot(t * 1e3, out["voltage"], color=c["ink2"], lw=1.0, label="voltage (V)")
    side.plot(t * 1e3, out["pressure"], color=c["accent"], lw=1.4, label="pressure at the eardrum (Pa)")
    side.set_xlabel("time (ms)")
    side.set_ylim(-1.15 * VOLTS, 1.75 * VOLTS)
    side.legend(loc="upper right", fontsize=7, frameon=False)
    marker = side.axvline(0.0, color=c["accent2"], lw=1.0)
    scale = exaggeration

    def draw(k):
        ax.clear()
        w = whole(frames[k]) * scale
        for sign, shift in ((1, 0.0), (-1, 2 * L + 10 * um)):
            ax.plot_surface((shift + sign * gx) * 1e3, gy * 1e3, w * 1e3, cmap="viridis", vmin=-peak * scale * 1e3, vmax=peak * scale * 1e3, linewidth=0, antialiased=False, rstride=2, cstride=3)
        ax.set_xlim(0, 2 * L * 1e3)
        ax.set_ylim(0, W * 1e3)
        ax.set_zlim(-1.2 * peak * scale * 1e3, 1.2 * peak * scale * 1e3)
        ax.set_box_aspect((2 * L, W, 0.7 * L))
        ax.set_axis_off()
        ax.set_facecolor(c["paper"])
        ax.view_init(elev=24, azim=-58)
        ax.set_title(f"deflection x {exaggeration:g}: free edges at {frames[k][-1, -1] * 1e6:+.1f} um", fontsize=9, y=0.92)
        marker.set_xdata([t[k] * 1e3, t[k] * 1e3])

    anim = FuncAnimation(fig, draw, frames=range(0, len(frames), every), interval=60)
    anim.save(path, writer=PillowWriter(fps=16))
    plt.close(fig)
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="cpu, cuda:N or auto")
    ap.add_argument("--animate", help="write the motion of the flaps through the burst to this animated image (.gif)")
    ap.add_argument("--dark", action="store_true", help="draw the animated image for a dark page")
    a = ap.parse_args()
    out, rows = run(a.device)
    table("MEMS speaker: two 1 x 1.5 mm flaps, 2 um of PZT on 8 um of silicon, in a closed ear canal of 1.24 cm3", rows)
    if a.animate:
        print("wrote", animate(out, a.animate, dark=a.dark))
