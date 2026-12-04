"""A grating light valve: ribbons that a voltage pulls down, and the light they diffract.

A row of reflecting ribbons, each 3.5 um wide and 60 um long, hangs 0.64 um
above a substrate. At rest the ribbons lie in one plane and reflect a laser
beam like a mirror. A voltage between every second ribbon and the substrate
pulls those ribbons down; when they are a quarter of a wavelength lower, the
light reflected by them is half a wave behind that of their neighbours, the
mirror reflection cancels, and the light leaves in the first diffraction
orders instead. Projectors and maskless lithography tools switch light this
way, in under a microsecond.

Two simulators take part:

* atomsim (here): the ribbon's resonance, which sets the switching time,
  the voltage that pulls it onto the substrate, and its deflection at every
  voltage below (the equilibrium curve of the pull-in study);
* lightsim (if installed): one period of the grating, two ribbons over the
  substrate, in a finite-difference time-domain run for each deflection.
  The reflected field is split into its diffraction orders. Scalar theory
  gives the first orders; the light through the slits and under the ribbons
  is what it leaves out.

Together they give what the device does: the light in each order against
the voltage.

    python examples/grating_light_valve.py
"""

import math

import numpy as np

import atomsim as am
from _common import table

EPS0 = 8.8541878128e-12
nm, um = 1e-9, 1e-6
WAVELENGTH = 532 * nm
DX = WAVELENGTH / 20                    # optical grid: a quarter wavelength is five cells
N_R, N_S = 131, 19                      # ribbon and slit, in optical cells
W_R, SLIT = N_R * DX, N_S * DX          # 3.48 um, 0.51 um
PERIOD = 2 * (W_R + SLIT)               # two ribbons: one that stays, one that moves
T_R, GAP = 6 * DX, 24 * DX              # ribbon thickness (160 nm); ribbon to substrate at rest (638 nm): 1.5 wavelengths from the faces to the substrate
LR = 60 * um                            # ribbon length
DEFLECTIONS = range(6)                  # in optical cells: 0 to a quarter wavelength
VOLTS = (2.0, 3.0, 3.5, 4.0)


def ribbon():
    """One ribbon of silicon nitride (`ribbon`), clamped at both ends, over
    the conducting substrate. Its reflecting coat, a few tens of nanometres
    of aluminium, is left out of the mechanics; the ribbon carries no
    residual stress here (in a product the tension of the nitride stiffens
    it)."""
    nitride = am.materials.library("si3n4").copy(name="ribbon", conductor=True)
    side = 1.0 * um
    model = am.Model(cell=2 * um)
    model.add(am.Box([0, -side, -0.2 * um], [LR, W_R + side, 0.0]), am.materials.library("aluminum").copy(name="substrate"))
    model.add(am.Box([0, 0, GAP], [LR, W_R, GAP + T_R]), nitride)
    model.set_grid(np.linspace(0, LR, 31), [-side, -side / 2] + list(np.linspace(0, W_R, 5)) + [W_R + side / 2, W_R + side],
                   [-0.2 * um] + list(np.linspace(0, GAP, 5)) + [GAP + T_R / 2, GAP + T_R, GAP + T_R + 0.3 * um, GAP + T_R + 0.6 * um])
    fixed = [am.Fixed(am.where(material="substrate")), am.Fixed(am.where(x=0, material="ribbon")), am.Fixed(am.where(x=LR, material="ribbon"))]
    terminals = [am.Terminal("substrate", am.where(material="substrate"), 1.0), am.Terminal("ribbon", am.where(material="ribbon"), 0.0)]
    return model, fixed, terminals, nitride


def cell(deflection, grating=True, record=False):
    """One period of the grating for lightsim, in two dimensions: x is the
    way of the light (it comes from x = 0), y runs across the ribbons. The
    ribbons and the substrate reflect perfectly; the electric field is along
    the ribbons. `deflection` lowers the second ribbon."""
    import lightsim as ls

    face = 70 * DX
    f0 = ls.C0 / WAVELENGTH
    sim = ls.Simulation(min=[0, 0], max=[face + T_R + GAP + 12 * DX, PERIOD], mesh=ls.UniformMesh(DX), run_time=600e-15, shutoff=1e-5)
    sim.set_boundaries(x=ls.PML(), y=ls.PERIODIC)
    if grating:
        y0, y1 = SLIT / 2, SLIT / 2 + W_R + SLIT
        sim.add_structure(ls.Box([face, y0], [face + T_R, y0 + W_R]), ls.PEC)
        sim.add_structure(ls.Box([face + deflection, y1], [face + deflection + T_R, y1 + W_R]), ls.PEC)
        sim.add_structure(ls.Box([face + T_R + GAP, -1], [1, 1]), ls.PEC)
    sim.add_source(ls.PlaneWave(0, 30 * DX, "+", "Ez", ls.GaussianPulse(f0, 0.1 * f0), name="laser"))
    for name, x in (("back", 15 * DX), ("through", 55 * DX)):
        sim.add_monitor(ls.DFTMonitor(name, [x, 0], [x, PERIOD], [f0], ("Ey", "Ez", "Hy", "Hz")))
    if record:
        sim.add_monitor(ls.DFTMonitor("field", [32 * DX, 0], [face + T_R + GAP, PERIOD], [f0], ("Ez",)))
    return sim, f0


def orders(device="cpu"):
    """Share of the light in the reflected orders 0, +1 and -1 at each
    deflection of `DEFLECTIONS`, and the total reflected."""
    import warnings

    from lightsim import gratings as gr

    empty, f0 = cell(0.0, grating=False)
    with warnings.catch_warnings():
        # (light trapped under the ribbons leaks out slowly: the runs end on their time, the orders have settled to the third digit)
        warnings.simplefilter("ignore")
        incident = gr.incident_power(empty.run(device=device), "through", 0, 1, n_medium=1.0, sim=empty)
        out = []
        for k in DEFLECTIONS:
            sim, _ = cell(k * DX)
            o = gr.diffraction_orders(sim.run(device=device), "back", 0, 1, [f0], n_medium=1.0, sim=sim, incident_power=incident, direction="-")
            out.append((float(o.efficiency(0)[0]), float(o.efficiency(1)[0]), float(o.efficiency(-1)[0]), float(np.nansum(o.fraction))))
    return np.array(out)


def scalar_first_order(deflection):
    """Share of the light in one first order by scalar theory: two sets of
    ribbons with the phase step `4 pi d / wavelength` between them, each
    ribbon `W_R` wide in a period (the slits add nothing to the odd orders)."""
    return (2 / math.pi) ** 2 * math.sin(math.pi * W_R / PERIOD) ** 2 * math.sin(2 * math.pi * deflection / WAVELENGTH) ** 2


def run(device="auto", optical_device="cpu"):
    model, fixed, terminals, nitride = ribbon()
    c11, c12 = nitride["stiffness"][0][0], nitride["stiffness"][0][1]
    young, nu = (c11 - c12) * (c11 + 2 * c12) / (c11 + c12), c12 / (c11 + c12)
    # the ribbon as a structure
    f1 = am.modal(model, fixed, n_modes=1, device=device).frequencies[0]
    # a wide, thin ribbon bends as a plate strip: Young's modulus over 1 - nu^2
    f_ref = 22.3733 / (2 * math.pi * LR**2) * math.sqrt(young / (1 - nu**2) * T_R**2 / (12 * nitride["density"]))
    p = am.pull_in(model, fixed, terminals, travel=0.7 * GAP, steps=30, control=am.where(x=LR / 2, material="ribbon"), device=device)
    v_ref = math.sqrt(11.7 * young / (1 - nu**2) * T_R**3 * GAP**3 / (EPS0 * LR**4 * (1 + 0.42 * GAP / W_R)))
    d, v = np.abs(np.array(p.curve)).T
    stable = slice(0, int(np.argmax(v)) + 1)
    deflection = lambda volts: float(np.interp(volts, v[stable], d[stable]))
    voltage = lambda defl: float(np.interp(defl, d[stable], v[stable]))
    quarter = WAVELENGTH / 4
    rows = [
        ("ribbon: first resonance (clamped plate strip as reference)", f1, f_ref, "Hz"),
        ("time of one period of it: the scale of the switching time", 1 / f1, None, "s"),
        ("voltage that pulls the ribbon onto the substrate (closed-form estimate as reference)", p.voltage_factor, v_ref, "V"),
        ("travel of the middle of the ribbon at that voltage / gap", abs(p.displacement) / GAP, None, ""),
        ("voltage for a quarter wavelength of deflection", voltage(quarter), None, "V"),
        ("that deflection / gap", quarter / GAP, None, ""),
    ]
    for volts in VOLTS:
        rows.append((f"deflection of the middle at {volts:g} V", deflection(volts), None, "m"))
    out = {"curve": (d[stable], v[stable]), "pull_in": p, "f1": f1}
    try:
        eff = orders(optical_device)
    except ImportError:
        print("lightsim is not installed: the optical part is skipped")
        return out, rows
    defl = np.array([k * DX for k in DEFLECTIONS])
    rows += [
        ("light in the mirror reflection, ribbons at rest", eff[0, 0], None, ""),
        ("the same with every second ribbon a quarter wavelength down", eff[-1, 0], None, ""),
        ("contrast of the mirror reflection", eff[0, 0] / eff[-1, 0], None, ""),
        ("light in one first order at a quarter wavelength (scalar theory as reference)", eff[-1, 1], scalar_first_order(defl[-1]), ""),
        ("the same at a tenth of a wavelength", eff[2, 1], scalar_first_order(defl[2]), ""),
        ("light in the two first orders together at a quarter wavelength", eff[-1, 1] + eff[-1, 2], None, ""),
        ("all reflected light, summed over the orders, at a quarter wavelength (nothing is absorbed: 1 as reference)", eff[-1, 3], 1.0, ""),
    ]
    # the two together: the light against the voltage (between the computed deflections: the polynomial through them)
    through = lambda values: (lambda volts: float(np.polyval(np.polyfit(defl / DX, values, len(defl) - 1), deflection(volts) / DX)))
    first, zero = through(eff[:, 1] + eff[:, 2]), through(eff[:, 0])
    for volts in VOLTS:
        rows.append((f"light in the two first orders at {volts:g} V", first(volts), None, ""))
    volts = np.linspace(0, voltage(quarter), 60)
    out.update(deflections=defl, orders=eff, volts=volts, zero=np.array([zero(x) for x in volts]), first=np.array([first(x) for x in volts]))
    return out, rows


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="atomsim's device: cpu, cuda:N or auto")
    ap.add_argument("--optical-device", default="cpu", help="lightsim's device for the optical runs: cpu, cuda:N, vulkan:N, metal:N or auto")
    a = ap.parse_args()
    _, rows = run(a.device, a.optical_device)
    table("grating light valve: 3.5 um ribbons of 160 nm nitride, 60 um long, 0.64 um above the substrate, light of 532 nm", rows)
