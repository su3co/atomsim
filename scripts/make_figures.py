#!/usr/bin/env python3
"""Draw the figures of the documentation from the examples, once per theme.

    python scripts/make_figures.py

Writes `docs/img/<name>.svg|png` (light page) and `<name>_dark` (dark page).
Every curve is computed here by running the example it belongs to.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
OUT = ROOT / "docs" / "img"

THEMES = {
    "light": dict(paper="#ffffff", ink="#16191f", ink2="#3d424d", grid="#dfe2e7", accent="#0e6a8a", accent2="#b4531f"),
    "dark": dict(paper="#0c0e12", ink="#eceef2", ink2="#a9afbb", grid="#232831", accent="#58c4e6", accent2="#ffa06b"),
}


def style(t):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False, "font.size": 11, "figure.facecolor": t["paper"], "axes.facecolor": t["paper"], "savefig.facecolor": t["paper"],
        "axes.edgecolor": t["ink2"], "axes.labelcolor": t["ink"], "xtick.color": t["ink"], "ytick.color": t["ink"], "text.color": t["ink"],
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.8, "legend.frameon": False, "svg.fonttype": "path",
    })


def save(fig, name, theme, ext="svg"):
    path = OUT / f"{name}{'_dark' if theme == 'dark' else ''}.{ext}"
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    if ext == "png":
        # three-dimensional axes leave wide empty margins: crop to the drawing
        from PIL import Image, ImageChops

        im = Image.open(path).convert("RGB")
        box = ImageChops.difference(im, Image.new("RGB", im.size, im.getpixel((0, 0)))).getbbox()
        if box:
            pad = 24
            im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height))).save(path)


def compute():
    import atomsim as am
    import cantilever_resonator
    import fbar
    import pull_in_beam
    import thermal_actuator
    import ultrasound_pulse

    data = {}
    data["modes"], _ = cantilever_resonator.run("cpu")
    data["pull"], _ = pull_in_beam.run("cpu")
    (f, y, fit, _), _ = fbar.run("cpu")
    area = (100e-6) ** 2 / fbar.A**2
    data["fbar"] = (f, y * area, am.circuits.bvd_admittance(f, fit["rm"] / area, fit["lm"] / area, fit["cm"] * area, fit["c0"] * area))
    data["actuator"], _ = thermal_actuator.run("cpu")
    data["wave"], _ = ultrasound_pulse.run("cpu")
    data["validation"] = am.validate("cpu", verbose=False)
    return data


def draw(data, theme):
    import atomsim as am

    t = THEMES[theme]
    style(t)

    # mode shapes of the cantilever
    res = data["modes"]
    f = res.frequencies
    out_of_plane = [i for i in range(len(f)) if np.abs(res.modes[i][..., 2]).max() > np.abs(res.modes[i][..., 1]).max()][:3]
    fig = plt.figure(figsize=(9.6, 2.5))
    for k, i in enumerate(out_of_plane):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        am.plot.deformed(res, mode=i, ax=ax, component="z", elev=18, azim=-62, zoom=1.08)
        ax.set_title(f"{f[i] / 1e3:.1f} kHz", fontsize=11)
        ax.set_axis_off()
        ax.set_facecolor(t["paper"])
    fig.subplots_adjust(wspace=-0.1, left=0, right=1, top=0.95, bottom=0)
    save(fig, "cantilever_modes", theme, "png")

    # pull-in curve
    p = data["pull"]
    d, v = np.array(p.curve).T
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    stable = d <= p.displacement
    ax.plot(d[stable] * 1e6, v[stable], color=t["accent"], label="stable")
    ax.plot(d[~stable] * 1e6, v[~stable], color=t["accent"], ls="--", label="unstable")
    ax.plot([p.displacement * 1e6], [p.voltage_factor], "o", color=t["accent2"], label=f"pull-in, {p.voltage_factor:.1f} V")
    ax.set_xlabel(r"tip displacement ($\mu$m)")
    ax.set_ylabel("voltage (V)")
    ax.legend(loc="lower right")
    save(fig, "pull_in", theme)

    # admittance of the FBAR
    fr, y, yb = data["fbar"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.semilogy(fr / 1e9, np.abs(y), color=t["accent"], label="field solution")
    ax.semilogy(fr / 1e9, np.abs(yb), color=t["accent2"], ls="--", label="equivalent circuit")
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel(r"$|Y|$ (S)")
    ax.legend()
    save(fig, "fbar_admittance", theme)

    # thermal actuator: top view of the deformed shape, coloured by temperature
    from matplotlib.collections import PolyCollection

    res = data["actuator"]
    k = res.temperature.shape[2] - 1
    scale = 8.0
    xy = (res.nodes[:, :, k, :2] + scale * res.displacement[:, :, k, :2]) * 1e6
    temp = res.temperature[:, :, k]
    solid = res.solid[:, :, -1]
    quads, vals = [], []
    for i, j in np.argwhere(solid):
        quads.append([xy[i, j], xy[i + 1, j], xy[i + 1, j + 1], xy[i, j + 1]])
        vals.append(temp[i:i + 2, j:j + 2].mean())
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    coll = PolyCollection(quads, array=np.array(vals), cmap="inferno", edgecolors="face", linewidths=0.2)
    ax.add_collection(coll)
    ax.set_xlim(-25, 215)
    ax.set_ylim(-12, 50)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel(r"$x$ ($\mu$m)")
    ax.set_ylabel(r"$y$ ($\mu$m), displacement $\times 8$")
    fig.colorbar(coll, ax=ax, label="temperature rise (K)", shrink=0.9, pad=0.02)
    save(fig, "thermal_actuator", theme, "png")

    # elastic pulse at the two probes
    res = data["wave"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    scale = np.abs(res.probe_b[:, 0]).max()
    ax.plot(res.time * 1e9, res.probe_a[:, 0] / scale, color=t["accent"], label=r"60 $\mu$m")
    ax.plot(res.time * 1e9, res.probe_b[:, 0] / scale, color=t["accent2"], label=r"180 $\mu$m")
    ax.set_xlabel("time (ns)")
    ax.set_ylabel("displacement (normalised)")
    ax.legend()
    save(fig, "elastic_pulse", theme)

    draw_validation(data["validation"], theme)


def draw_validation(rows, theme):
    """Count all CPU checks in right-inclusive error intervals."""
    t = THEMES[theme]
    style(t)
    percent = 100 * np.array([row["error"] for row in rows])
    limits = [.001, .02, .1, 1., 5.]
    counts = np.bincount(np.searchsorted(limits, percent, side="left"), minlength=6)
    labels = ["≤ 0.001%", "0.001–0.02%", "0.02–0.1%", "0.1–1%", "1–5%", "> 5%"]
    passed = sum(row["passed"] for row in rows)
    short_labels = {
        "doped bridge: silicon shear coefficient at 30 C, 1.5e17 acceptors/cm^3": "Doped silicon · shear coefficient",
        "thermoelastic Q of a flexural beam (Lifshitz-Roukes)": "Flexural beam · thermoelastic Q",
        "far field of a small source, outside the grid": "Small acoustic source · far field",
        "and a quarter period ahead of it": "Thermoviscous slit · quadrature flow",
        "hemisphere: thin-shell frequency": "Thin hemisphere · resonance",
    }
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.formatter.use_mathtext": False,
                         "svg.fonttype": "none", "svg.hashsalt": "validation"}):
        fig, (ax, table) = plt.subplots(2, 1, figsize=(6.8, 5.05),
                                        gridspec_kw={"height_ratios": [1.6, 1]})
        bars = ax.barh(labels, counts, color=t["accent"], height=.58)
        ax.bar_label(bars, padding=5, color=t["ink"])
        ax.set_xlim(0, max(counts)*1.15)
        ax.set_axisbelow(True)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="both", length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Number of checks")
        ax.set_title(f"Deviation from reference   ·   {passed}/{len(rows)} within tolerance",
                     loc="left", pad=13, fontsize=13)
        table.set_axis_off()
        table.set_title("Checks with the largest deviations", loc="left", fontsize=12)
        for line, row in enumerate(sorted(rows, key=lambda r: r["error"], reverse=True)[:5]):
            y = .84 - .18*line
            table.text(0, y, short_labels.get(row["name"], row["name"]), fontsize=10)
            table.text(1, y, f"{100*row['error']:.3f}%", ha="right", fontsize=10)
        fig.tight_layout(h_pad=1.5)
        path = OUT / ("validation_dark.svg" if theme == "dark" else "validation.svg")
        fig.savefig(path, metadata={"Date": None, "Description":
                    "Counts by relative deviation. Each interval includes its upper bound."})
        # The SVG backend inserts trailing spaces into multi-line paths.
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        plt.close(fig)


def compute_gyroscope():
    """The gyroscope example, and the output of its read-out at 1 rad/s over
    the drive frequency (needs electronsim)."""
    import electronsim as es
    import gyroscope

    (rom, out), _ = gyroscope.run("cpu")
    f = np.linspace(24.2e3, 26.6e3, 1201)
    resp = []
    for rate in (0.0, 1.0):
        net = gyroscope.bench(out["netlist"], rate=rate).replace("{fdrive}", f"{out['fd']:.6f}")
        resp.append(es.Circuit(net).ac("lin", len(f), f[0], f[-1])["v(out)"])
    bodies = [(shape["min"], shape["max"], body["material"]) for shape, body in gyroscope.gyroscope().bodies]
    return {"bodies": bodies, "f": f, "per_rate": np.abs(resp[1] - resp[0]), "fd": out["fd"], "sf": out["scale_factor"]}


def draw_gyroscope(d, theme):
    t = THEMES[theme]
    style(t)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.6), gridspec_kw={"width_ratios": [0.72, 1.4]})
    colour = {"silicon": t["accent"], "anchor": t["ink2"], "dp": t["accent2"], "dn": t["accent2"], "sp": t["ink"], "sn": t["ink"]}
    for lo, hi, mat in d["bodies"]:
        ax.add_patch(plt.Rectangle((lo[0] * 1e6, lo[1] * 1e6), (hi[0] - lo[0]) * 1e6, (hi[1] - lo[1]) * 1e6, facecolor=colour[mat], edgecolor="none", alpha=0.9 if mat == "silicon" else 0.75))
    ax.set_xlim(-200, 200)
    ax.set_ylim(-290, 290)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    for x, y, label in ((0, 0, "proof mass"), (167, 0, "drive"), (-167, 0, "drive"), (0, 167, "sense"), (0, -167, "sense")):
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5, rotation=90 if abs(x) > 100 else 0, color=t["paper"])
    for y in (232, -232):
        ax.text(0, y, "anchors", ha="center", va="center", fontsize=8.5, color=t["ink"])
    ax.text(-140, 205, "springs", ha="left", va="center", fontsize=8.5, color=t["ink"])
    bx.semilogy(d["f"] / 1e3, d["per_rate"] * 1e6, color=t["accent"])
    bx.axvline(d["fd"] / 1e3, color=t["accent2"], linewidth=1.0, linestyle="--")
    bx.annotate(f"driven here:\n{d['sf'] * 1e6:.1f} uV per rad/s", (d["fd"] / 1e3, d["sf"] * 1e6), xytext=(24.95, d["sf"] * 1e6 * 0.45), fontsize=9, arrowprops={"arrowstyle": "-", "color": t["ink2"], "linewidth": 0.8})
    bx.text(26.28, d["sf"] * 1e6 * 0.4, "sense\nmode", ha="center", fontsize=9, color=t["ink2"])
    bx.set_xlabel("drive frequency (kHz)")
    bx.set_ylabel("read-out per rotation rate (uV per rad/s)")
    bx.set_xlim(d["f"][0] / 1e3, d["f"][-1] / 1e3)
    fig.tight_layout()
    save(fig, "gyroscope", theme)
    plt.close(fig)


def draw_phase_shifter(out, theme):
    """The phase shifter: the beam's deflection at each voltage, the phase of
    the light against the voltage, and the step to 3 V in time."""
    import photonic_phase_shifter as ps

    t = THEMES[theme]
    style(t)
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(12.6, 3.9))
    volts = sorted(out["profiles"])
    for k, v in enumerate(volts):
        x, u = out["profiles"][v]
        ax.plot(x * 1e6, u * 1e9, color=t["accent"], alpha=0.35 + 0.65 * (k + 1) / len(volts))
        ax.text(ps.L * 0.5e6, u.max() * 1e9 + 2, f"{v:g} V", ha="center", va="bottom", fontsize=8.5, color=t["ink2"])
    ax.set_xlim(0, ps.L * 1e6)
    ax.set_xlabel("position along the beam (um)")
    ax.set_ylabel("deflection away from the waveguide (nm)")
    if "phases" in out:
        bx.plot(volts, [out["phases"][v] for v in volts], "o-", color=t["accent"], markersize=4)
        bx.set_xlabel("voltage on the electrode (V)")
        bx.set_ylabel("phase shift of the light (rad)")
    if "step" in out:
        st = out["step"]
        cx.plot(st["time"] * 1e6, abs(st["u_mid"]) * 1e9, color=t["accent"], linewidth=1.2)
        cx.axhline(out["profiles"][3.0][1].max() * 1e9, color=t["accent2"], linewidth=1.0, linestyle="--")
        cx.text(0.15, out["profiles"][3.0][1].max() * 1e9 * 1.04, "field\nsolution", ha="left", va="bottom", fontsize=8.5, color=t["accent2"])
        cx.set_xlim(0, 12)
        cx.set_xlabel("time (us)")
        cx.set_ylabel("deflection at mid-span after a step to 3 V (nm)")
    fig.tight_layout()
    save(fig, "phase_shifter", theme)
    plt.close(fig)


def draw_speaker(out, theme):
    """The speaker: the sound pressure level at the eardrum against the
    frequency, and the burst in time (voltage, free edge, pressure)."""
    import mems_speaker as sp

    t = THEMES[theme]
    style(t)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.9))
    ax.semilogx(out["freqs"], out["level"], color=t["accent"])
    ax.axvline(out["f1"], color=t["accent2"], linewidth=1.0, linestyle="--")
    ax.text(out["f1"] * 0.93, out["level"].min() + 2, "resonance\nof the flaps", ha="right", va="bottom", fontsize=9, color=t["accent2"])
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel(f"sound pressure level at the eardrum, {sp.VOLTS:g} V (dB)")
    ax.set_xlim(out["freqs"][0], out["freqs"][-1])
    ms = out["time"] * 1e3
    bx.plot(ms, out["voltage"], color=t["ink2"], linewidth=1.0, label="voltage on the film (V)")
    bx.plot(ms, out["tip"] * 1e6 / 5, color=t["accent2"], linewidth=1.2, label="free edge (5 um)")
    bx.plot(ms, out["pressure"], color=t["accent"], label="pressure at the eardrum (Pa)")
    bx.set_xlabel("time (ms)")
    bx.set_xlim(ms[0], ms[-1])
    bx.set_ylim(-1.2 * sp.VOLTS, 1.9 * sp.VOLTS)
    bx.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    save(fig, "speaker", theme)
    plt.close(fig)


def compute_light_valve():
    """The grating light valve example, and the field of its two states
    (lightsim): the ribbons at rest and every second one a quarter
    wavelength down."""
    import warnings

    import grating_light_valve as glv

    out, _ = glv.run("cpu")
    fields = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in (0, max(glv.DEFLECTIONS)):
            sim, _ = glv.cell(k * glv.DX, record=True)
            fields.append(np.abs(np.asarray(sim.run(device="cpu").field("field", "Ez"))[0, :, :, 0]))
    return out, fields


def draw_light_valve(d, theme):
    """The light valve: the field above the ribbons in its two states, and
    the light in the orders against the voltage."""
    import grating_light_valve as glv

    out, fields = d
    t = THEMES[theme]
    style(t)
    fig = plt.figure(figsize=(11.6, 4.3))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.5, wspace=0.22)
    peak = max(f.max() for f in fields)
    for row, (field, label) in enumerate(zip(fields, ("ribbons at rest: a mirror", "every second ribbon a quarter wavelength down: the first orders"))):
        ax = fig.add_subplot(grid[row, 0])
        nx, ny = field.shape
        ax.imshow(field, origin="upper", cmap="magma", vmin=0, vmax=peak, aspect="auto", extent=(0, ny * glv.DX * 1e6, nx * glv.DX * 1e6, 0))
        ax.grid(False)
        ax.set_title(label, fontsize=9.5)
        ax.set_ylabel("towards the\nribbons (um)", fontsize=9)
        if row == 1:
            ax.set_xlabel("across the ribbons (um): amplitude of the light above and under them")
    bx = fig.add_subplot(grid[:, 1])
    bx.plot(out["volts"], out["zero"], color=t["ink2"], label="mirror reflection")
    bx.plot(out["volts"], out["first"], color=t["accent"], label="the two first orders")
    bx.plot(out["pull_in"].voltage_factor, 0.0, "v", color=t["accent2"], markersize=7, clip_on=False)
    bx.annotate("pull-in", (out["pull_in"].voltage_factor, 0.0), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=t["accent2"])
    bx.set_xlim(0, max(out["volts"][-1], out["pull_in"].voltage_factor) * 1.03)
    bx.set_ylim(0, 1)
    bx.set_xlabel("voltage on every second ribbon (V)")
    bx.set_ylabel("share of the light")
    bx.legend(loc="center left", fontsize=9)
    save(fig, "light_valve", theme)
    plt.close(fig)


def animated(name, make):
    """An animated image for each theme: `make(path, dark)` writes it."""
    for theme in THEMES:
        path = OUT / f"{name}{'_dark' if theme == 'dark' else ''}.gif"
        make(path, theme == "dark")
        # (the examples set matplotlib's colours for their own drawings)
        matplotlib.rcdefaults()
        matplotlib.use("Agg")


FIGURES = ["validation", "gyroscope", "phase_shifter", "speaker", "gyroscope_motion", "micromirror", "light_valve"]

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=FIGURES, help="draw this figure alone")
    only = ap.parse_args().only
    OUT.mkdir(parents=True, exist_ok=True)
    if only is None:
        data = compute()
        for theme in THEMES:
            draw(data, theme)
    if only == "validation":
        import atomsim as am

        rows = am.validate(device="cpu", verbose=False)
        for theme in THEMES:
            draw_validation(rows, theme)
        print(f"{len(rows)} checks, {sum(r['error'] <= .0002 for r in rows)} within 0.02%")
    if only in (None, "gyroscope"):
        gyro = compute_gyroscope()
        for theme in THEMES:
            draw_gyroscope(gyro, theme)
    if only in (None, "phase_shifter"):
        import photonic_phase_shifter

        shifter, _ = photonic_phase_shifter.run("cpu")
        for theme in THEMES:
            draw_phase_shifter(shifter, theme)
    if only in (None, "speaker"):
        import mems_speaker

        speaker, _ = mems_speaker.run("cpu")
        for theme in THEMES:
            draw_speaker(speaker, theme)
        animated("speaker", lambda path, dark: mems_speaker.animate(speaker, path, dark=dark))
    if only in (None, "gyroscope_motion"):
        import gyroscope

        (rom, turning), _ = gyroscope.run("cpu", in_time=True)
        animated("gyroscope_motion", lambda path, dark: gyroscope.animate(rom, turning["motion"], path, dark=dark))
    if only in (None, "micromirror"):
        import micromirror

        scan, _ = micromirror.run("cpu")
        animated("micromirror", lambda path, dark: micromirror.animate(scan, path, dark=dark))
    if only in (None, "light_valve"):
        valve = compute_light_valve()
        for theme in THEMES:
            draw_light_valve(valve, theme)
    print("wrote", sorted(p.name for p in OUT.iterdir()))
