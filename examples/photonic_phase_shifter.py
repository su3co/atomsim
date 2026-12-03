"""A MEMS optical phase shifter: the structure, its drive and the light.

A silicon waveguide carries light at 1550 nm. Beside it, 100 nm away, hangs
a narrower silicon beam, 50 um long and clamped at both ends. An electrode
on the far side of the beam pulls it away from the waveguide. The light
feels the beam through its evanescent field, so the gap sets the effective
index of the guided mode, and moving the beam shifts the phase of the light:
a phase shifter that draws no current when it holds.

Three simulators take part:

* atomsim (here): the deflection of the beam against the voltage and the
  voltage at which it snaps onto the electrode, the in-plane resonance, and
  the reduced-order model of the beam as a circuit;
* lightsim (if installed): the effective index of the guided mode against
  the gap, with its finite-element mode solver; with the deflection along
  the beam, that gives the phase shift at each voltage;
* electronsim (if installed): the circuit model on its driver, a voltage
  step through the driver's output resistance: how the beam, and with it
  the phase, settles.

    python examples/photonic_phase_shifter.py
"""

import math

import numpy as np

import atomsim as am
from _common import table

EPS0 = 8.8541878128e-12
nm, um = 1e-9, 1e-6
WAVELENGTH = 1.55 * um
T = 220 * nm                                    # device layer
W_BUS, W_BEAM, W_EL = 450 * nm, 300 * nm, 500 * nm
G0, G_EL = 100 * nm, 400 * nm                   # waveguide to beam, beam to electrode
L = 50 * um
AN = 1 * um                                     # length of each clamped end
Q_AIR = 10.0                                    # quality factor of the in-plane mode in air (assumed)
VOLTS = (1.0, 2.0, 3.0, 4.0, 4.5)
N_SI = 3.4777


def structure(nx=50):
    """The waveguide (`bus`), the beam (`silicon`) with its two clamped ends
    and the electrode, in air; the grid is fine across the two gaps."""
    si = am.materials.library("silicon")
    y_bus = (-W_BUS / 2, W_BUS / 2)
    y_beam = (W_BUS / 2 + G0, W_BUS / 2 + G0 + W_BEAM)
    y_el = (y_beam[1] + G_EL, y_beam[1] + G_EL + W_EL)
    model = am.Model(cell=1 * um)
    model.add(am.Box([-AN, y_bus[0], 0], [L + AN, y_bus[1], T]), si.copy(name="bus"))
    model.add(am.Box([-AN, y_beam[0], 0], [L + AN, y_beam[1], T]), si)
    model.add(am.Box([0, y_el[0], 0], [L, y_el[1], T]), si.copy(name="electrode"))
    pad_y, pad_z = 500 * nm, 440 * nm
    xs = [-AN, 0.0] + list(np.linspace(0, L, nx + 1)[1:]) + [L + AN]
    ys = ([y_bus[0] - pad_y, y_bus[0]] + list(np.linspace(*y_bus, 4)[1:]) + [y_bus[1] + G0 / 2, y_beam[0]] + list(np.linspace(*y_beam, 4)[1:])
          + list(np.linspace(y_beam[1], y_el[0], 5)[1:]) + list(np.linspace(*y_el, 3)[1:]) + [y_el[1] + pad_y])
    model.set_grid(xs, ys, [-pad_z, -pad_z / 2, 0.0, T / 2, T, T + pad_z / 2, T + pad_z])
    fixed = [am.Fixed(am.where(material="bus")), am.Fixed(am.where(material="electrode")),
             am.Fixed(am.where(x=(-AN, 0.0), material="silicon")), am.Fixed(am.where(x=(L, L + AN), material="silicon"))]
    # the beam and the waveguide at ground, the voltage on the electrode
    terminals = [am.Terminal("beam", am.where(material="silicon")), am.Terminal("bus", am.where(material="bus")),
                 am.Terminal("electrode", am.where(material="electrode"), 1.0)]
    return model, fixed, terminals, (y_beam[0] + y_beam[1]) / 2


def deflection(model, fixed, terminals, y_mid, volts, device):
    """Deflection of the beam's centre line (away from the waveguide) at one
    voltage: positions along the beam and displacement (m)."""
    b = am.bias(model, fixed, terminals, [volts], device=device)
    if b.bias[0]["pulled_in"]:
        raise RuntimeError(f"the beam is pulled onto the electrode at {volts} V")
    iy, iz = int(np.argmin(abs(b.y - y_mid))), int(np.argmin(abs(b.z - T / 2)))
    return b.x, b.arrays["displacement"][:, iy, iz, 1]


def index_against_gap(gaps):
    """Effective index of the guided mode of the waveguide with the beam at
    each gap: lightsim's finite-element mode solver on the cross-section."""
    from lightsim import fem

    out = []
    for gap in gaps:
        g = fem.Geometry()
        g.add(fem.Rectangle(-2.0 * um, -1.2 * um, 2.4 * um, 1.2 * um), "air", "air", mesh_order=5)
        g.add(fem.Rectangle(-W_BUS / 2, -T / 2, W_BUS / 2, T / 2), "bus", "Si", size=25 * nm, mesh_order=1)
        g.add(fem.Rectangle(W_BUS / 2 + gap, -T / 2, W_BUS / 2 + gap + W_BEAM, T / 2), "beam", "Si", size=25 * nm, mesh_order=1)
        modes = fem.solve_modes(g.mesh(default_size=150 * nm), WAVELENGTH, num_modes=2, index={"Si": N_SI, "air": 1.0})
        out.append(max(m.neff.real for m in modes))      # the mode of the wide guide
    return np.array(out)


def index_through_a_grid(model, fixed, terminals, y_mid, volts, device):
    """The second way from the structure to the light: the cross-section at
    mid-span, where the voltage has moved the beam to, as samples of the
    refractive index (`atomsim.optics.index_grid`), solved by lightsim's
    mode solver on its own grid. Returns the deflection at mid-span and the
    effective index of the guided mode."""
    import lightsim as ls

    b = am.bias(model, fixed, terminals, [max(volts, 1e-3)], device=device)
    iy, iz, ix = int(np.argmin(abs(b.y - y_mid))), int(np.argmin(abs(b.z - T / 2))), int(np.argmin(abs(b.x - L / 2)))
    lo, hi = [L / 2, -0.7 * um, -0.4 * um], [L / 2, 1.3 * um, 0.62 * um]
    g = am.optics.index_grid(b, {"silicon": N_SI, "bus": N_SI}, 10 * nm, displacement=True, min=lo, max=hi)
    sim = ls.Simulation(min=[0, lo[1], lo[2]], max=[0.2 * um, hi[1], hi[2]], mesh=ls.UniformMesh(20 * nm), run_time=1e-15)
    sim.add_structure(ls.IndexGrid([-1, lo[1], lo[2]], [1, hi[1], hi[2]], n=g["n"][0], axes=(1, 2)), ls.Medium("silicon", eps=N_SI**2))
    modes = ls.solve_modes(sim, 0, 0.1 * um, [0.1 * um, lo[1], lo[2]], [0.1 * um, hi[1], hi[2]], ls.C0 / WAVELENGTH, num_modes=1)
    return b.arrays["displacement"][ix, iy, iz, 1], modes[0].neff.real


def phase_shift(x, u, gaps, neff):
    """Phase picked up along the beam, relative to the beam at rest: the
    index at the local gap `G0 + u(x)`, integrated."""
    dn = np.interp(G0 + u, gaps, neff) - np.interp(G0, gaps, neff)
    return 2 * math.pi / WAVELENGTH * float(np.sum(0.5 * (dn[1:] + dn[:-1]) * np.diff(x)))


def step_response(rom, mode, shape_mid, volts, rows):
    """The circuit model on its driver in electronsim: a step of the
    electrode voltage through the driver's output resistance."""
    try:
        import electronsim as es
    except ImportError:
        print("electronsim is not installed: the step response is skipped")
        return None
    sub = am.circuits.rom_netlist(rom, name="shifter", q=[Q_AIR], modes=[mode], rate=False)
    lam = rom.meta["lambda"][mode]
    f0 = rom.frequencies[mode]
    net = sub + f"""
Vdrv drv 0 pulse(0 {volts} 1u 20n 20n 1 2)
Rdrv drv el 100k
Cpad el 0 100f
X1 0 0 el shifter
"""
    tr = es.Circuit(net).tran(1 / (200 * f0), 12e-6, tmax=1 / (200 * f0))
    # the modal coordinate is the voltage of the mode's capacitor times 1 / lambda
    u_mid = tr[f"v(x1.d{mode})"] / lam * shape_mid
    final = float(u_mid[tr.time > 11e-6].mean())
    after = tr.time > 1e-6
    outside = np.nonzero(after & (abs(u_mid - final) > 0.05 * abs(final)))[0]
    settled = float(tr.time[outside[-1] + 1] - 1e-6) if len(outside) else 0.0
    rows.append((f"overshoot of the step (a resonance of quality factor {Q_AIR:g} as reference)", 100 * (float(u_mid.max()) - final) / final, 100 * math.exp(-math.pi / math.sqrt(4 * Q_AIR**2 - 1)), "%"))
    rows.append(("time to stay within 5 % of the final deflection", settled * 1e6, None, "us"))
    return {"time": tr.time, "u_mid": u_mid, "final": final, "netlist": sub}


def run(device="auto"):
    model, fixed, terminals, y_mid = structure()
    si = am.materials.library("silicon")
    e_x = 1.0 / np.linalg.inv(np.asarray(si["stiffness"]))[0, 0]          # Young's modulus along the beam
    rom = am.rom(model, fixed, terminals, n_modes=2, device=device)
    iy, iz, ix = int(np.argmin(abs(rom.y - y_mid))), int(np.argmin(abs(rom.z - T / 2))), int(np.argmin(abs(rom.x - L / 2)))
    shapes = rom.arrays["modes"]
    # the mode that moves the beam towards the electrode (the other one moves it out of the plane)
    mode = int(np.argmax([abs(shapes[k, ix, iy, iz, 1]) for k in range(len(rom.frequencies))]))
    f_formula = 22.3733 / (2 * math.pi * L**2) * math.sqrt(e_x * W_BEAM**2 / (12 * si["density"]))
    rows = [("in-plane resonance of the beam (clamped-clamped beam formula as reference)", rom.frequencies[mode], f_formula, "Hz")]
    p = am.pull_in(model, fixed, terminals, travel=0.6 * G_EL, steps=24, control=am.where(x=L / 2, material="silicon"), device=device)
    rows.append(("voltage at which the beam snaps onto the electrode", p.voltage_factor, None, "V"))
    rows.append(("travel at that voltage / gap to the electrode", p.displacement / G_EL, None, ""))
    profiles = {v: deflection(model, fixed, terminals, y_mid, v, device) for v in VOLTS}
    for v in VOLTS:
        rows.append((f"deflection at mid-span at {v:g} V", profiles[v][1].max() * 1e9, None, "nm"))
    # the circuit model holds the field to second order in the deflection: its static deflection against the full solution
    lam = rom.meta["lambda"][mode]
    shape_mid = shapes[mode, ix, iy, iz, 1]
    # only the electrode carries a voltage: the field energy is 1/2 C_ee V^2 and the modal force its derivative
    c1e, c2e = np.asarray(rom.dcapacitance)[mode][2][2], np.asarray(rom.d2capacitance)[mode][2][2]
    for v in (2.0, 4.0):
        q = 0.5 * v * v * c1e / (lam - 0.5 * v * v * c2e)
        rows.append((f"deflection at {v:g} V from the circuit model (the full solution as reference)", abs(q * shape_mid) * 1e9, profiles[v][1].max() * 1e9, "nm"))
    out = {"rom": rom, "profiles": profiles, "mode": mode}
    try:
        gaps = np.array([100, 115, 130, 150, 170, 200, 240]) * nm
        neff = index_against_gap(gaps)
    except ImportError:
        print("lightsim is not installed: the optical part is skipped")
        gaps = neff = None
    if neff is not None:
        rows.append(("effective index of the guided mode, beam at rest (100 nm)", neff[0], None, ""))
        rows.append(("its change when the beam is 100 nm further away", neff[5] - neff[0], None, ""))
        phases = {v: phase_shift(*profiles[v], gaps, neff) for v in VOLTS}
        for v in VOLTS:
            rows.append((f"phase shift at {v:g} V", phases[v], None, "rad"))
        rows.append((f"beams of this length in a row for a shift of pi at {VOLTS[-1]:g} V", math.pi / abs(phases[VOLTS[-1]]), None, ""))
        out.update(gaps=gaps, neff=neff, phases=phases)
        # the same change of the index at mid-span, with the deformed structure handed over as an index grid
        (_, n_rest), (shift, n_moved) = (index_through_a_grid(model, fixed, terminals, y_mid, v, device) for v in (0.0, 4.0))
        by_gap = float(np.interp(G0 + shift, gaps, neff) - neff[0])
        rows.append(("change of the index at mid-span at 4 V, through an index grid of the deformed section (the mode at that gap as reference)", n_moved - n_rest, by_gap, ""))
        out["grid_route"] = (n_rest, n_moved)
    step = step_response(rom, mode, shape_mid, 3.0, rows)
    if step:
        rows.append(("deflection after the step to 3 V (the full solution as reference)", abs(step["final"]) * 1e9, profiles[3.0][1].max() * 1e9, "nm"))
        out["step"] = step
    return out, rows


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="cpu, cuda:N or auto")
    _, rows = run(ap.parse_args().device)
    table("MEMS phase shifter: a 50 um beam 100 nm from a silicon waveguide, electrode 400 nm behind it", rows)
