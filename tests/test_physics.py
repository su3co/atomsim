"""Physics added after 0.1.0, each against a closed form, through the Python interface."""

import math
import sys

import numpy as np
import pytest

import atomsim as am

SIGMA = 5.670374419e-8
T_REF = 293.15
um = 1e-6


def bar(material, n=40, length=100 * um, side=4 * um, **model):
    m = am.Model(cell=[length / n, side, side], **model)
    m.add(am.Box([0, 0, 0], [length, side, side]), material)
    return m


def test_materials_take_the_new_properties():
    m = am.Material("m", density=1000.0, young=1e9, emissivity=0.5, tc_resistivity=1e-3)
    assert m["emissivity"] == 0.5 and m["tc_resistivity"] == 1e-3 and m["phase_change"] is None
    assert am.materials.library("silicon").copy(dielectric_loss=0.01)["dielectric_loss"] == 0.01
    with pytest.raises(TypeError):
        am.Material("m", colour="red")


def test_radiation_balances_a_heat_flux():
    si = am.materials.library("silicon").copy(name="hot", emissivity=0.8)
    length, q = 100 * um, 1e4
    bcs = [am.HeatFlux(am.where(x=0.0), "x-", q), am.Radiation(am.where(x=length), "x+", ambient=300.0)]
    r = am.thermal(bar(si, n=10), bcs, reference=0.0, device="cpu")
    end = r.arrays["temperature"][-1].mean()
    exact = (q / (0.8 * SIGMA) + 300.0**4) ** 0.25
    assert abs(end - exact) < 1e-8 * exact
    # the same as a rise above 293.15 K
    bcs[1] = am.Radiation(am.where(x=length), "x+", ambient=300.0 - T_REF)
    rise = am.thermal(bar(si, n=10), bcs, device="cpu").arrays["temperature"][-1].mean()
    assert abs(rise + T_REF - exact) < 1e-8 * exact


def test_conductivity_and_resistivity_follow_the_temperature():
    # Kirchhoff's transform: T + a T^2 / 2 is linear along a bar between two temperatures
    a, hot, length = 1e-3, 300.0, 100 * um
    si = am.materials.library("silicon").copy(name="k", tc_thermal_conductivity=a)
    r = am.thermal(bar(si, n=20), [am.FixedTemperature(am.where(x=0.0), hot), am.FixedTemperature(am.where(x=length), 0.0)], device="cpu")
    mid = r.arrays["temperature"][10].mean()
    kirchhoff = (hot + a * hot**2 / 2) / 2
    assert abs(mid - (math.sqrt(1 + 2 * a * kirchhoff) - 1) / a) < 1e-7 * hot
    # a self-heated resistor whose resistance rises with the temperature
    alpha, volts, sigma0 = 3.9e-3, 1.0, 5e4
    si = am.materials.library("silicon").copy(name="r", conductivity=sigma0, tc_resistivity=alpha)
    k = si["thermal_conductivity"]
    ends = [am.where(x=0.0), am.where(x=length)]
    j = am.joule(bar(si), [am.Terminal("a", ends[0], volts), am.Terminal("b", ends[1], 0.0)], [am.FixedTemperature(e) for e in ends], device="cpu")
    m = 2 / length * math.atan(volts / (2 * math.sqrt(k / (sigma0 * alpha))))
    peak = (1 / math.cos(m * length / 2) - 1) / alpha
    assert abs(j.max_temperature - peak) < 1e-3 * peak
    current = m * math.sqrt(k * sigma0 / alpha) * (4 * um) ** 2
    assert abs(abs(j.currents[0]) - current) < 1e-3 * current


def test_melting_front():
    # one wall of a solid at its melting point is suddenly 10 K hotter: the front is at 2 lambda sqrt(alpha t)
    latent, wall, half, length, n = 14000.0, 10.0, 0.05, 100 * um, 100
    si = am.materials.library("silicon")
    k, c, rho = si["thermal_conductivity"], si["heat_capacity"], si["density"]
    melting = si.copy(name="melting", phase_change=[T_REF, latent, half])
    stefan = c * wall / latent
    lo, hi = 0.0, 2.0
    for _ in range(80):
        lam = 0.5 * (lo + hi)
        lo, hi = (lam, hi) if lam * math.exp(lam**2) * math.erf(lam) < stefan / math.sqrt(math.pi) else (lo, lam)
    alpha = k / (rho * c)
    time = (0.4 * length / (2 * lam)) ** 2 / alpha
    r = am.thermal(bar(melting, n=n), [am.FixedTemperature(am.where(x=0.0), wall)], dt=time / 400, steps=400, initial=-half, device="cpu")
    liquid = r.arrays["liquid_fraction"][:, 0, 0]
    front = (0.5 + liquid[1:].sum()) * length / n
    assert abs(front - 0.4 * length) < 0.02 * 0.4 * length


def test_materials_at_a_temperature():
    # silicon's stiffness falls by about 60 ppm/K: a resonator at 393 K is 0.3 % lower
    tc = -60e-6
    si = am.materials.library("si_iso").copy(name="tc", tc_stiffness=[tc, 0.0])
    fixed = [am.Fixed(am.where(x=0.0))]
    f_cold = am.modal(bar(si, n=20), fixed, n_modes=1, device="cpu").frequencies[0]
    f_hot = am.modal(bar(si, n=20, temperature=T_REF + 100.0), fixed, n_modes=1, device="cpu").frequencies[0]
    assert abs(f_hot / f_cold - math.sqrt(1 + tc * 100.0)) < 1e-9


def test_rotating_frame():
    # the two first bending modes of a square bar turning about its axis: f0 -/+ the turning rate
    si = am.materials.library("si_iso")
    r = am.modal(bar(si, n=20, length=40 * um, side=2 * um), [am.Fixed(am.where(x=0.0))], n_modes=2, device="cpu")
    f0 = r.frequencies[0]
    turn = 0.05 * f0
    spun = am.modal(bar(si, n=20, length=40 * um, side=2 * um), [am.Fixed(am.where(x=0.0))], n_modes=2, rotation=[2 * math.pi * turn, 0, 0], device="cpu")
    f = spun.rotating_frequencies
    assert abs(f[0] - (f0 - turn)) < 1e-4 * f0 and abs(f[1] - (f0 + turn)) < 1e-4 * f0


def test_piezoelectric_losses():
    # a column in thickness strain far below its resonance is a capacitor of (eps + e^2 / c) A / t
    # with eps (1 - i tan_e), e (1 - i tan_p) and c (1 + i eta)
    t, a = 2e-6, 0.5e-6
    tan_e, tan_p, eta = 0.02, 0.015, 0.01
    pzt = am.materials.library("pzt5h").copy(name="lossy", dielectric_loss=tan_e, piezo_loss=tan_p, loss_factor=eta)
    model = am.Model(cell=[a / 2, a / 2, t / 4])
    model.add(am.Box([0, 0, 0], [a, a, t]), pzt)
    terminals = [am.Terminal("bottom", am.where(z=0.0), 0.0), am.Terminal("top", am.where(z=t), 0.0)]
    fixed = [am.Fixed(None, dofs="xy"), am.Fixed(am.where(z=0.0), dofs="z")]
    f = 1e3
    y = am.piezo_admittance(model, terminals, [f], fixed, port=1, device="cpu").admittance[0]
    c33, e33, eps33 = pzt["stiffness"][2][2], pzt["piezo"][2][2], pzt["permittivity"][2][2] * am.materials.EPS0
    e = e33 * (1 - 1j * tan_p)
    want = 2j * math.pi * f * (eps33 * (1 - 1j * tan_e) + e * e / (c33 * (1 + 1j * eta))) * a * a / t
    assert abs(y - want) < 1e-8 * abs(want) and y.real > 0


RHO, C = 1.204, 343.2


def tube(length, cells, parts=None):
    side = 2 * um
    m = am.Model(cell=[side, side, length / cells])
    z = 0.0
    for material, span in parts or [("air", length)]:
        m.add(am.Box([0, 0, z], [side, side, z + span]), material)
        z += span
    return m


def test_absorbing_layer_and_flow():
    length, f, v = 1e-3, 1e6, 1e-3
    wavelength = C / f
    piston = am.WallAcceleration(am.where(z=0.0), "z-", 2 * math.pi * f * v)
    r = am.acoustic_harmonic(tube(length, 250), [f], [piston], probes={"in": am.where(z=0.0)}, pml=am.Pml(z=(0.0, wavelength)), device="cpu")
    # a travelling wave: rho c v in phase with the velocity (the acceleration is a quarter period ahead of it)
    p = r.arrays["probe_in"][0] * 1j
    assert abs(p - RHO * C * v) < 2e-3 * RHO * C * v
    # a tone held at the inlet and carried by a flow at Mach 0.3
    f, mach = 400e3, 0.3
    bcs = [am.FixedPressure(am.where(z=0.0), 1.0), am.SoundRadiation(am.where(z=length), "z+")]
    r = am.acoustic_harmonic(tube(length, 200), [f], bcs, probes={"out": am.where(z=length)}, flow=[0, 0, mach * C], device="cpu")
    want = np.exp(-2j * math.pi * f / C * length / (1 + mach))
    assert abs(r.arrays["probe_out"][0] - want) < 1e-2


def test_narrow_gap_and_porous_layer():
    air = am.materials.library("air")
    assert air["heat_ratio"] == 1.4
    # a slit one micrometre high: all boundary layer at 1 kHz, the air in it is compressed at constant temperature
    length, f, v = 200 * um, 1e3, 1e-3
    gap = air.copy(name="gap", narrow={"shape": "slit", "height": 1 * um})
    w = 2 * math.pi * f
    piston = am.WallAcceleration(am.where(z=0.0), "z-", w * v)
    r = am.acoustic_harmonic(tube(length, 200, [(gap, length)]), [f], [piston], probes={"in": am.where(z=0.0)}, device="cpu")
    p = r.arrays["probe_in"][0] * 1j
    stiffness = RHO * C**2 / 1.4 / (w * length) * v          # the isothermal air spring, a quarter period behind the velocity
    assert abs(-p.imag - stiffness) < 0.02 * stiffness
    # and its viscous resistance: 12 mu / h^2 per length, a third of it seen from a closed end
    resistance = 12 * air["viscosity"] / (1 * um) ** 2 * length / 3 * v
    assert abs(p.real - resistance) < 0.02 * resistance
    # an absorber on the wall takes power
    foam = air.copy(name="foam", porous={"porosity": 0.95, "resistivity": 5e4, "tortuosity": 1.2, "viscous_length": 20 * um, "thermal_length": 40 * um})
    f = 200e3
    piston = am.WallAcceleration(am.where(z=0.0), "z-", 2 * math.pi * f * v)
    lined = am.acoustic_harmonic(tube(500 * um, 200, [("air", 300 * um), (foam, 200 * um)]), [f], [piston], probes={"in": am.where(z=0.0)}, device="cpu")
    bare = am.acoustic_harmonic(tube(500 * um, 200), [f], [piston], probes={"in": am.where(z=0.0)}, device="cpu")
    assert (lined.arrays["probe_in"][0] * 1j).real > 0.05 * abs(lined.arrays["probe_in"][0]) and abs((bare.arrays["probe_in"][0] * 1j).real) < 1e-9 * abs(bare.arrays["probe_in"][0])
    with pytest.raises(Exception, match="no real modes"):
        am.acoustic_modal(tube(length, 20, [(gap, length)]), device="cpu")


def test_sound_in_time():
    length, f, v = 1e-3, 500e3, 1e-3
    bcs = [am.WallAcceleration(am.where(z=0.0), "z-", 2 * math.pi * f * v), am.SoundRadiation(am.where(z=length), "z+")]
    r = am.acoustic_transient(tube(length, 80), {"type": "sine", "freq": f, "ramp": 2}, dt=1 / (100 * f), steps=1200, bcs=bcs, probes={"mid": am.where(z=length / 2)}, snapshots=[600], device="cpu")
    tail = r.arrays["probe_mid"][-100:]
    assert abs(0.5 * (tail.max() - tail.min()) - RHO * C * v) < 5e-3 * RHO * C * v
    assert r.arrays["pressure_600"].shape == r.arrays["pressure"].shape and not np.iscomplexobj(r.arrays["pressure"]) and len(r.time) == 1200


def test_far_field_of_a_small_source():
    h, n = 20 * um, 21
    side = n * h
    c = side / 2
    model = am.Model(cell=h, min=[0, 0, 0], max=[side] * 3)
    model.add(am.Box([0, 0, 0], [side] * 3), "air")
    model.add(am.Box([c - h / 2] * 3, [c + h / 2] * 3), "void")
    f = C / (16 * h)
    hole = am.Region([c - h] * 3, [c + h] * 3)
    bcs = [am.WallAcceleration(hole, face, 1.0) for face in ("x-", "x+", "y-", "y+", "z-", "z+")]
    points = [[c + 40 * h, c, c], [c, c - 25 * h, c + 30 * h]]
    far = am.FarField(am.Region([c - 2.6 * h] * 3, [c + 2.6 * h] * 3), points)
    r = am.acoustic_harmonic(model, [f], bcs, pml=am.Pml(x=(5 * h, 5 * h), y=(5 * h, 5 * h), z=(5 * h, 5 * h)), far_field=far, device="cpu")
    k, a = 2 * math.pi * f / C, h * (3 / (4 * math.pi)) ** (1 / 3)
    for x, p in zip(points, r.arrays["far_pressure"][0]):
        dist = math.dist(x, [c, c, c])
        want = RHO * 6 * h * h * np.exp(-1j * k * (dist - a)) / (4 * math.pi * dist * (1 + 1j * k * a))
        assert abs(p - want) < 0.03 * abs(want)


def test_ray_acoustics():
    # a source and a receiver above a floor that takes 30 % of the power: direct sound and one echo
    room = am.Model(cell=[40, 40, 1], min=[0, 0, 0], max=[40, 40, 21])
    room.add(am.Box([0, 0, 0], [40, 40, 21]), "air")
    room.add(am.Box([0, 0, 0], [40, 40, 1]), "sio2")
    r = am.ray_acoustics(room, [am.RaySource([15, 20, 4], count=100_000)], max_time=0.2, receivers=[am.Receiver([25, 20, 6], 0.5)], absorption=0.3, device="cpu")
    direct, echo = math.sqrt(104), math.sqrt(164)
    want = (1 / direct**2 + 0.7 / echo**2) / (4 * math.pi)
    assert abs(r.intensity[0] - want) < 0.06 * want
    times = np.sort(r.arrays["arrival_time"])
    assert abs(times[0] - direct / C) < 1e-4 and abs(times[-1] - echo / C) < 1e-4
    # a ray in air whose speed rises with height comes back down; without the gradient it leaves through the top
    sky = am.Model(cell=[400, 1, 20], min=[0, 0, 0], max=[400, 1, 20])
    sky.add(am.Box([0, 0, 0], [400, 1, 20]), "air")
    up = [[math.cos(0.3), 0, math.sin(0.3)]]
    bent = am.ray_acoustics(sky, [am.RaySource([0, 0.5, 5], directions=up)], max_time=0.4, speed_gradient=[0, 0, 0.02], paths=True, device="cpu")
    z = bent.arrays["path_points"][:, 2]
    assert abs(z.max() - ((1 + 0.02 * 5) / math.cos(0.3) - 1) / 0.02) < 0.01 and bent.arrays["ray_end"][0, 2] < 1e-9
    straight = am.ray_acoustics(sky, [am.RaySource([0, 0.5, 5], directions=up)], max_time=0.4, device="cpu")
    assert abs(straight.arrays["ray_end"][0, 2] - 20) < 1e-9


def plate_on_a_spring(cell_z=0.25 * um):
    """A stiff plate under a soft layer fixed on top, over a fixed electrode."""
    a, tp, gap, ls, es = 10 * um, 1 * um, 2 * um, 2 * um, 1e6
    metal = am.Material("metal0", density=2700.0, young=1e12, poisson=0.0, conductor=True)
    soft = am.Material("soft0", density=1000.0, young=es, poisson=0.0)
    m = am.Model(cell=[a / 2, a / 2, cell_z])
    m.add(am.Box([0, 0, 0], [a, a, tp]), metal)
    m.add(am.Box([0, 0, tp + gap], [a, a, 2 * tp + gap]), metal)
    m.add(am.Box([0, 0, 2 * tp + gap], [a, a, 2 * tp + gap + ls]), soft)
    bottom, top = am.Region([-1, -1, 0], [1, 1, tp]), am.Region([-1, -1, tp + gap], [1, 1, 2 * tp + gap])
    fixed = [am.Fixed(bottom), am.Fixed(am.where(z=2 * tp + gap + ls))]
    terminals = [am.Terminal("bottom", bottom, 0.0), am.Terminal("top", top, 1.0)]
    return m, fixed, terminals, am.Region([-1, -1, tp], [1, 1, tp + gap]), (a, gap, es * a * a / ls)


def test_small_signal_response_at_a_bias():
    model, fixed, terminals, domain, (a, gap, k) = plate_on_a_spring()
    ea = am.materials.EPS0 * a * a
    v = 0.6 * math.sqrt(8 * k * gap**3 / (27 * ea))
    r = am.bias_response(model, fixed, terminals, [10.0], "top", scale=v, domain=domain, probes={"plate": terminals[1]["region"]}, device="cpu")
    g = gap
    for _ in range(60):
        g -= (k * (gap - g) - ea * v * v / (2 * g * g)) / (-k + ea * v * v / g**3)
    slow = ea / g + (ea * v / g**2) ** 2 / (k - ea * v * v / g**3)
    y = r.admittance[0]
    assert np.iscomplexobj(r.admittance) and abs(y.imag / (2 * math.pi * 10.0) - slow) < 3e-3 * slow
    # per volt the plate moves by dx/dV of the equilibrium curve (six modes hold 99 % of the static motion)
    dx = (ea * v / g**2) / (k - ea * v * v / g**3)
    assert abs(abs(r.arrays["probe_plate"][0, 2]) - dx) < 2e-2 * dx
    assert min(r.frequencies) < min(r.frequencies_unbiased)


def test_slide_film_and_perforated_plate():
    a, tp, ls, gap = 100 * um, 2 * um, 2 * um, 2 * um
    plate = am.Material("plate0", density=2700.0, young=1e12, poisson=0.0)
    soft = am.Material("soft0", density=1000.0, young=1e4, poisson=0.0)
    m = am.Model(cell=[a / 20, a / 20, 1 * um])
    m.add(am.Box([0, 0, 0], [a, a, tp]), plate)
    m.add(am.Box([0, 0, tp], [a, a, tp + ls]), soft)
    top, under = am.where(z=tp + ls), am.where(z=0.0)
    # the plate slides along x on the gas under it: Couette flow, mu A / g
    slide = am.SlideFilm(under, "z-", gap, mean_free_path=0.0)
    r = am.modal(m, [am.Fixed(None, dofs="yz"), am.Fixed(top)], n_modes=1, slide=[slide], device="cpu")
    w = 2 * math.pi * r.frequencies[0]
    phi = r.arrays["modes"][0, 0, 0, 0, 0]
    assert abs(r.q_slide[0] - w / (1.81e-5 * a * a / gap * phi**2)) < 5e-3 * r.q_slide[0]
    # the plate bounces: holes take most of the squeeze-film damping away
    solid = am.modal(m, [am.Fixed(None, dofs="xy"), am.Fixed(top)], n_modes=1, film=am.SqueezeFilm(under, "z-", gap), device="cpu")
    holes = am.SqueezeFilm(under, "z-", gap, perforation=am.Perforation(pitch=10 * um, radius=2 * um, thickness=tp))
    holed = am.modal(m, [am.Fixed(None, dofs="xy"), am.Fixed(top)], n_modes=1, film=holes, device="cpu")
    assert holed.q_film[0] > 5 * solid.q_film[0]


def slab(material, a=10 * um, t=2 * um, volts=1.0):
    m = am.Model(cell=[a / 2, a / 2, t / 2])
    m.add(am.Box([0, 0, 0], [a, a, t]), material)
    terminals = [am.Terminal("bottom", am.where(z=0.0), 0.0), am.Terminal("top", am.where(z=t), volts)]
    fixed = [am.Fixed(am.where(z=0.0), dofs="z"), am.Fixed(am.where(x=0.0), dofs="x"), am.Fixed(am.where(y=0.0), dofs="y")]
    return m, terminals, fixed


def test_electrostriction():
    m11, m12, t, volts = 2e-18, -0.6e-18, 2 * um, 100.0
    relaxor = am.Material("relaxor", density=7800.0, young=9e10, poisson=0.3, permittivity=2000.0, electrostriction=[m11, m12])
    model, terminals, fixed = slab(relaxor, t=t, volts=volts)
    r = am.electrostriction(model, fixed, terminals, device="cpu")
    u = r.arrays["displacement"]
    assert abs(u[-1, -1, -1, 2] - m11 * (volts / t) ** 2 * t) < 1e-9 * abs(u[-1, -1, -1, 2])
    assert abs(u[-1, -1, -1, 0] - m12 * (volts / t) ** 2 * 10 * um) < 1e-9 * abs(u[-1, -1, -1, 0])
    assert r.max_von_mises < 1e-3


def test_ferroelectric_loop():
    ps, pr, ec, t, a = 0.3, 0.2, 1e7, 1 * um, 10 * um
    pzt = am.Material("pzt0", density=7500.0, young=9e10, poisson=0.3, permittivity=500.0,
                      ferroelectric={"saturation": ps, "remanent": pr, "coercive": ec, "strain": [0.09, -0.04]})
    model, terminals, fixed = slab(pzt, a=a, t=t, volts=5 * ec * t)
    per = 100
    scales = np.concatenate([np.linspace(0, 1, per + 1)[1:], np.linspace(1, -1, 2 * per + 1)[1:], np.linspace(-1, 1, 2 * per + 1)[1:]])
    r = am.ferroelectric(model, terminals, scales, fixed=fixed, probes={"top": am.where(z=t)}, device="cpu")
    p = r.mean_polarization
    assert abs(abs(p[2 * per - 1]) - pr) < 1e-6 * pr                       # back at zero volts: the remanent polarization
    assert abs(abs(r.charges[2 * per - 1, 0]) - pr * a * a) < 1e-6 * pr * a * a
    assert abs(abs(p[per - 1]) - ps * math.tanh(4 * ec / (2 * ec / math.log(5)))) < 1e-9
    # the butterfly: the slab is as thick at both ends of the loop, and thinnest where the polarization turns over
    lift = r.arrays["probe_top"][:, 2]
    assert abs(lift[per - 1] - lift[3 * per - 1]) < 1e-9 * lift[per - 1] and lift[per:3 * per].min() < 1e-3 * lift[per - 1]
    # the area of the loop is the energy lost: 4 Ps Ec per volume, less the tails beyond five coercive fields
    volts = scales * 5 * ec * t
    q = r.charges[:, 0]
    loss = abs(np.sum(0.5 * (volts[per:] + volts[per - 1:-1]) * np.diff(q[per - 1:])))
    assert 0.9 * 4 * ps * ec * a * a * t < loss < 4 * ps * ec * a * a * t


def test_piezoresistor():
    length, side = 40 * um, 4 * um
    m = am.Model(cell=[length / 10, side, side])
    m.add(am.Box([0, 0, 0], [length, side, side]), "p_si_110")
    fixed = [am.Fixed(am.where(x=0.0), dofs="x"), am.Fixed(am.where(y=0.0), dofs="y"), am.Fixed(am.where(z=0.0), dofs="z")]
    terminals = [am.Terminal("a", am.where(x=0.0), 1.0), am.Terminal("b", am.where(x=length), 0.0)]
    pull = am.piezoresistive(m, fixed, [am.Pressure(am.Region(), "x+", -1e8)], terminals, probes={"mid": am.where(x=length / 2)}, device="cpu")
    assert abs(pull.resistance_change - 71.8e-11 * 1e8) < 1e-6 * 0.0718
    side_load = am.piezoresistive(m, fixed, [am.Pressure(am.Region(), "y+", 1e8)], terminals, device="cpu")
    assert abs(side_load.resistance_change - 66.3e-11 * 1e8) < 1e-6 * 0.0663
    assert abs(pull.resistance_unloaded - 7.8e-2 * length / side**2) < 1e-9 * pull.resistance_unloaded
    assert abs(pull.arrays["probe_mid"][0] - 0.5) < 1e-9


def test_elastic_waves_leave_through_absorbing_layers():
    # a ball that swells in an elastic space: at low frequency the static field of an inclusion,
    # (1 + nu) / (3 (1 - nu)) strain a^3 / r^2, whatever the size of the block around it
    h, cells, alpha, nu = 1 * um, 14, 1e-5, 0.22
    side = cells * h
    medium = am.Material("medium", density=2320.0, young=160e9, poisson=nu)
    core = am.Material("core", density=2320.0, young=160e9, poisson=nu, expansion=alpha)
    m = am.Model(cell=h, min=[0, 0, 0], max=[side] * 3, snap=False)
    m.add(am.Box([0, 0, 0], [side] * 3), medium)
    m.add(am.Sphere([0, 0, 0], 5 * h), core)
    fixed = [am.Fixed(am.where(x=0.0), dofs="x"), am.Fixed(am.where(y=0.0), dofs="y"), am.Fixed(am.where(z=0.0), dofs="z")]
    speed = math.sqrt(160e9 * (1 - nu) / ((1 + nu) * (1 - 2 * nu)) / 2320.0)
    f = 0.02 * speed / (2 * math.pi * 5 * h)
    r = am.harmonic(m, fixed, [am.Thermal(1.0)], [f], probes={"out": am.Region([8 * h, 0, 0], [8 * h, 0, 0])}, pml=am.Pml(x=(0, 5 * h), y=(0, 5 * h), z=(0, 5 * h), strength=60.0), device="cpu")
    volume = (r.arrays["material"] == 2).sum() * h**3
    want = (1 + nu) / (3 * (1 - nu)) * alpha * (6 * volume / math.pi) / (8 * h) ** 2
    assert abs(r.arrays["probe_out"][0, 0].real - want) < 0.08 * want


def test_large_deflection():
    # the elastica: a cantilever under the end load 2 E I / L^2 goes up by 0.4935 L and back by 0.1606 L
    length, t, young = 100 * um, 2 * um, 160e9
    m = am.Model(cell=[length / 40, t, t / 2])
    m.add(am.Box([0, 0, 0], [length, t, t]), am.Material("m0", density=2320.0, young=young, poisson=0.0))
    force = 2 * young * t**4 / 12 / length**2
    tip = am.where(x=length)
    r = am.nonlinear(m, [am.Fixed(am.where(x=0.0))], [am.Force(tip, [0, 0, force])], large=True, steps=4, probes={"tip": tip}, n_modes=1, device="cpu")
    up, back = r.arrays["probe_tip"][-1, 2] / length, -r.arrays["probe_tip"][-1, 0] / length
    assert abs(up - 0.49346) < 5e-3 * 0.49346 and abs(back - 0.16064) < 1e-2 * 0.16064
    assert r.arrays["probe_tip"].shape == (4, 3) and len(r.frequencies) == 1
    # the small-displacement study says 2/3 L up and nothing back
    small = am.nonlinear(m, [am.Fixed(am.where(x=0.0))], [am.Force(tip, [0, 0, force])], probes={"tip": tip}, device="cpu")
    assert abs(small.arrays["probe_tip"][-1, 2] / length - 2 / 3) < 5e-3 and abs(small.arrays["probe_tip"][-1, 0]) < 1e-3 * length


def strained_bar(material, length=10 * um, side=2 * um, pulled=None):
    m = am.Model(cell=[length / 4, side, side])
    m.add(am.Box([0, 0, 0], [length, side, side]), material)
    fixed = [am.Fixed(am.where(x=0.0), dofs="x"), am.Fixed(am.where(y=0.0), dofs="y"), am.Fixed(am.where(z=0.0), dofs="z")]
    if pulled is not None:
        fixed.append(am.Fixed(am.where(x=length), dofs="x", value=(pulled, 0.0, 0.0)))
    return m, fixed


def test_plasticity_and_rubber():
    length, young, sy, hard = 10 * um, 70e9, 200e6, 7e9
    metal = am.Material("al", density=2700.0, young=young, poisson=0.3, plasticity={"yield_stress": sy, "hardening": hard})
    m, fixed = strained_bar(metal)
    r = am.nonlinear(m, fixed, [am.Pressure(am.Region(), "x+", -3e8)], factors=[0.5, 1.0, 0.0], probes={"end": am.where(x=length)}, device="cpu")
    strain = r.arrays["probe_end"][:, 0] / length
    assert abs(strain[0] - 1.5e8 / young) < 1e-9 * strain[0] and abs(strain[1] - (3e8 / young + 1e8 / hard)) < 1e-8 * strain[1]
    assert abs(strain[2] - 1e8 / hard) < 1e-8 * strain[2] and abs(r.max_plastic_strain - 1e8 / hard) < 1e-8 * r.max_plastic_strain
    # Mooney-Rivlin rubber pulled to twice its length
    c10, c01, side = 3e5, 1e5, 2 * um
    rubber = am.Material("pdms0", density=970.0, young=2.4e6, poisson=0.499, hyperelastic={"c10": c10, "c01": c01, "bulk": 4e9})
    m, fixed = strained_bar(rubber, pulled=length)
    r = am.nonlinear(m, fixed, large=True, steps=10, device="cpu")
    force = r.reactions[-1, 3, 0]                      # the support that pulls
    assert abs(force - 2 * (2 - 0.25) * (c10 + c01 / 2) * side**2) < 2e-3 * force


def test_contact_and_a_switch():
    length, side, young, gap = 10 * um, 2 * um, 100e9, 2e-9
    m = am.Model(cell=[length / 5, side, side])
    m.add(am.Box([0, 0, 0], [length, side, side]), am.Material("m0", density=2000.0, young=young, poisson=0.0))
    stiffness = young * side**2 / length
    end = am.where(x=length)
    r = am.nonlinear(m, [am.Fixed(am.where(x=0.0))], [am.Pressure(am.Region(), "x+", -3 * stiffness * gap / side**2)], stops=[am.Stop(end, "x+", gap)], probes={"end": end}, device="cpu")
    assert abs(r.arrays["probe_end"][0, 0] - gap) < 1e-7 * gap and abs(r.contact_force[0] - 2 * stiffness * gap) < 1e-6 * r.contact_force[0]
    # the plate on a spring with a stop at 80 % of its gap: down beyond pull-in, held down to 46 % of the pull-in voltage
    model, fixed, terminals, domain, (a, g0, k) = plate_on_a_spring()
    ea = am.materials.EPS0 * a * a
    v_pi = math.sqrt(8 * k * g0**3 / (27 * ea))
    travel, left = 0.8 * g0, 0.2 * g0
    release = math.sqrt(2 * k * travel * left**2 / ea)
    stop = am.Stop(am.where(z=3 * um), "z-", travel)
    volts = [0.9 * v_pi, 1.1 * v_pi, 0.9 * v_pi, 1.05 * release, 0.95 * release]
    rows = am.bias(model, fixed, terminals, volts, domain=domain, stops=[stop], device="cpu").bias
    assert [row["touching"] > 0 for row in rows] == [False, True, True, True, False]
    assert abs(rows[2]["capacitance"][1][1] - ea / left) < 1e-5 * ea / left
    assert abs(rows[2]["contact_force"] - (ea * volts[2] ** 2 / (2 * left**2) - k * travel)) < 2e-3 * rows[2]["contact_force"]


def test_relaxation_and_creep():
    length, side, young, share, tau = 10 * um, 2 * um, 3e9, 0.6, 2e-3
    polymer = am.Material("su8x", density=1200.0, young=young, poisson=0.0, viscoelastic=[[share, tau]])
    m, fixed = strained_bar(polymer, pulled=1e-3 * length)
    dt, steps = tau / 20, 60
    r = am.nonlinear(m, fixed, factors=[1.0] * steps, dt=dt, device="cpu")
    ramp = share * (1 - math.exp(-dt / tau)) / (dt / tau)
    want = young * 1e-3 * side**2 * (1 - share + ramp * math.exp(-(steps - 1) * dt / tau))
    assert abs(r.reactions[-1, 3, 0] - want) < 1e-8 * want
    # in the frequency domain the same material lags: E (1 - share / (1 + i w tau))
    m, fixed = strained_bar(polymer)
    h = am.harmonic(m, fixed, [am.Pressure(am.Region(), "x+", -1e6)], [1 / (2 * math.pi * tau)], probes={"end": am.where(x=length)}, device="cpu")
    u = h.arrays["probe_end"][0, 0]
    assert abs(-u.imag / u.real - 0.3 / 0.7) < 1e-6
    # Norton creep relaxes a held stretch
    coefficient, s0 = 1e-40, 100e6
    metal = am.Material("au0", density=19300.0, young=70e9, poisson=0.0, creep={"coefficient": coefficient, "exponent": 4})
    m, fixed = strained_bar(metal, pulled=s0 / 70e9 * length)
    time = 3 / (70e9 * coefficient * s0**3)
    r = am.nonlinear(m, fixed, factors=[1.0] * 31, dt=time / 30, device="cpu")
    want = (s0**-3 + 3 * 70e9 * coefficient * time) ** (-1 / 3)
    assert abs(r.reactions[-1, 3, 0] / side**2 - want) < 1e-2 * want
    with pytest.raises(Exception, match="dt"):
        am.nonlinear(m, fixed, device="cpu")


def test_fatigue_and_strength():
    length, side, stress = 10 * um, 2 * um, 200e6
    metal = am.Material("al", density=2700.0, young=70e9, poisson=0.3, fatigue={"coefficient": 900e6, "exponent": -0.1, "ultimate": 600e6})
    m, fixed = strained_bar(metal)
    pull = [am.Pressure(am.Region(), "x+", -stress)]
    r = am.fatigue(m, fixed, pull, device="cpu")
    want = 0.5 * (stress / 900e6) ** -10
    assert abs(r.min_life - want) < 1e-6 * want and abs(r.arrays["life"].min() - want) < 1e-6 * want
    # from zero to the peak: half the amplitude on a mean of half the peak (Goodman)
    r0 = am.fatigue(m, fixed, pull, ratio=0.0, device="cpu")
    assert abs(r0.min_life - 0.5 * (100e6 / (1 - 100e6 / 600e6) / 900e6) ** -10) < 1e-6 * r0.min_life
    # blocks add up
    blocks = [{"factor": 1.0, "cycles": 1000}, {"factor": 1.5, "cycles": 100}]
    rb = am.fatigue(m, fixed, pull, blocks=blocks, device="cpu")
    assert abs(1 / rb.min_life - (1000 / want + 100 / (0.5 * (300e6 / 900e6) ** -10))) < 1e-6 / rb.min_life
    # a brittle bar: the weakest link of its volume
    silicon = am.Material("si0", density=2329.0, young=160e9, poisson=0.0, weibull={"modulus": 10.0, "scale": 3e9, "reference": 1e-15})
    m, fixed = strained_bar(silicon)
    p = am.fatigue(m, fixed, [am.Pressure(am.Region(), "x+", -2.5e9)], device="cpu").failure_probability
    assert abs(p - (1 - math.exp(-length * side**2 / 1e-15 * (2.5 / 3) ** 10))) < 1e-9


def test_energy_release_rate_of_a_crack():
    # a double cantilever: two arms of height h prised apart at the mouth of a crack of length a.
    # G = P^2 (a + 0.64 h)^2 / (b E I): beam theory with the give of the arms at their root (Kanninen 1973)
    h, b, young, cell = 4 * um, 2 * um, 160e9, 1 * um
    total, force = 80 * um, 1e-6

    def build(a):
        m = am.Model(cell=[cell, b, cell])
        m.add(am.Box([0, 0, 0], [total, b, 2 * h + cell]), am.Material("m0", density=2329.0, young=young, poisson=0.0))
        m.add(am.Box([0, 0, h], [a, b, h + cell]), "void")
        mouth = lambda z0, z1: am.Region([0, -1, z0], [0, 1, z1])
        loads = [am.Force(mouth(h + cell, 2 * h + cell), [0, 0, force]), am.Force(mouth(0, h), [0, 0, -force])]
        return m, [am.Fixed(am.where(x=total))], loads

    a = 40 * um
    g = am.fracture.energy_release_rate(build, a, 2 * cell, b, device="cpu")
    inertia = b * h**3 / 12
    want = force**2 * (a + cell + 0.64 * h) ** 2 / (b * young * inertia)       # (the mean length of the two)
    assert abs(g - want) < 0.05 * want
    assert abs(am.fracture.stress_intensity(g, young) - math.sqrt(young * g)) < 1e-12


def test_frame_of_beams():
    # a shuttle between two beams built in at their far ends: each is guided at the shuttle, 12 E I / L^3
    length, w, t, young = 200 * um, 2 * um, 4 * um, 160e9
    poly = am.Material("p", density=2320.0, young=young, poisson=0.22, expansion=2.6e-6)
    frame = am.Frame(poly, shear=False)
    left, right, shuttle = frame.node(-length, 0), frame.node(length, 0), frame.node(0, 10 * um)
    ends = [frame.node(0, 0), frame.node(0, 0)]
    frame.line(left, ends[0], 4, width=w, thickness=t)
    frame.line(ends[1], right, 4, width=w, thickness=t)
    for end in ends:
        frame.link(shuttle, end)
    frame.fix(left).fix(right)
    frame.mass(shuttle, 1e-9)
    r = frame.static([am.NodeForce(shuttle, force=[0, 1e-6, 0])])
    stiffness = 24 * young * (t * w**3 / 12) / length**3
    assert abs(1e-6 / r.displacement[shuttle, 1] - stiffness) < 1e-9 * stiffness
    f = frame.modal(1).frequencies[0]
    moving = 1e-9 + 2 * 13 / 35 * 2320 * w * t * length
    assert abs(f - math.sqrt(stiffness / moving) / (2 * math.pi)) < 2e-3 * f
    # an acceleration of 1 g along y: the shuttle sags by its weight over the stiffness (and the beams by theirs)
    g = frame.static([am.Acceleration([0, 9.81, 0])])
    assert abs(g.displacement[shuttle, 1] - 9.81 * (1e-9 + 2320 * w * t * length) / stiffness) < 1e-3 * g.displacement[shuttle, 1]
    # at resonance with damping beta K the shuttle swings Q times its static deflection
    q = 100.0
    h = frame.harmonic([am.NodeForce(shuttle, force=[0, 1e-6, 0])], [f], beta=1 / (q * 2 * math.pi * f))
    assert np.iscomplexobj(h.displacement) and abs(abs(h.displacement[0, shuttle, 1]) - q * 1e-6 / stiffness) < 2e-2 * q * 1e-6 / stiffness
    # a column on two pins buckles at pi^2 E I / L^2; built in at both ends and warmed, at 4 pi^2 I / (alpha A L^2)
    column = am.Frame(poly, shear=False)
    nodes = column.line(column.node(0, 0), column.node(length, 0), 16, width=4 * um, thickness=2 * um)
    column.fix(nodes[0], "xyza").fix(nodes[-1], "yz")
    inertia = 4 * um * (2 * um) ** 3 / 12
    b = column.buckling([am.NodeForce(nodes[-1], force=[-1, 0, 0])], n_modes=1)
    assert abs(b.factors[0] - math.pi**2 * young * inertia / length**2) < 1e-4 * b.factors[0]
    column = am.Frame(poly, shear=False)
    nodes = column.line(column.node(0, 0), column.node(length, 0), 16, width=4 * um, thickness=2 * um)
    column.fix(nodes[0]).fix(nodes[-1])
    b = column.buckling([am.Thermal(1.0)])
    assert abs(b.factors[0] - 4 * math.pi**2 * inertia / (2.6e-6 * 8 * um**2 * length**2)) < 1e-3 * b.factors[0]


def test_plates_and_membranes():
    a, t, nu, young = 200 * um, 2 * um, 0.3, 160e9
    material = am.Material("m", density=2320.0, young=young, poisson=nu)
    d = young * t**3 / (12 * (1 - nu**2))
    clamped = am.Plate.rectangle(a, a, 8, 8).layer(material, t).clamp_edges()
    r = clamped.static([am.Plate.pressure(1e3)])
    assert abs(r.max_deflection - 0.0012653 * 1e3 * a**4 / d) < 1e-3 * r.max_deflection
    assert r.deflection.shape == (9, 9) and abs(r.bending_stiffness - d) < 1e-9 * d
    supported = am.Plate.rectangle(a, a, 8, 8).layer(material, t).support_edges()
    r = supported.static([am.Plate.pressure(1e3)])
    assert abs(r.max_deflection - 0.00406235 * 1e3 * a**4 / d) < 1e-3 * r.max_deflection
    f = supported.modal(3).frequencies
    base = math.pi / 2 * math.sqrt(d / (2320 * t)) / a**2
    assert np.allclose(f, [2 * base, 5 * base, 5 * base], rtol=3e-4)
    # a film under 100 MPa of tension rings higher: plate and membrane together
    film = am.Material("film", density=3100.0, young=250e9, poisson=0.23, residual_stress=100e6)
    thin = 0.2 * um
    membrane = am.Plate.rectangle(a, a, 8, 8).layer(film, thin).support_edges()
    f = membrane.modal(1, prestress=[am.ResidualStress()]).frequencies[0]
    stiff = 250e9 * thin**3 / (12 * (1 - 0.23**2))
    want = math.sqrt((math.pi * math.sqrt(stiff / (3100 * thin)) / a**2) ** 2 + 2 * 100e6 / (4 * a * a * 3100))
    assert abs(f - want) < 3e-4 * want
    # a simply supported plate pushed along x on two edges buckles at 4 pi^2 D / a^2
    free = am.Plate.rectangle(a, a, 8, 8).layer(material, t)
    free.fix(((0, 0), (0, a)), "uwb").fix(((a, 0), (a, a)), "wb").fix(((0, 0), (a, 0)), "vwa").fix(((0, a), (a, a)), "wa")
    b = free.buckling([am.Plate.edge_load(((a, 0), (a, a)), [-1, 0, 0])])
    assert abs(b.factors[0] - 4 * math.pi**2 * d / a**2) < 1e-3 * b.factors[0]
    # two layers that expand differently curl: Timoshenko's bimetal
    t1, t2, e1, e2, a1, a2, rise = 1 * um, 0.5 * um, 160e9, 70e9, 2.6e-6, 23e-6, 50.0
    lower = am.Material("lower", density=2320.0, young=e1, poisson=0.0, expansion=a1)
    upper = am.Material("upper", density=2700.0, young=e2, poisson=0.0, expansion=a2)
    side = 100 * um
    bimorph = am.Plate.rectangle(side, side, 6, 6).layer(lower, t1).layer(upper, t2)
    bimorph.fix(((side / 2, side / 2), (side / 2, side / 2)))
    r = bimorph.static([am.Thermal(rise)])
    m, n, h = t1 / t2, e1 / e2, t1 + t2
    curvature = 6 * (a2 - a1) * rise * (1 + m) ** 2 / (h * (3 * (1 + m) ** 2 + (1 + m * n) * (m * m + 1 / (m * n))))
    assert abs(r.deflection[0, 0] + curvature * side**2 / 4) < 1e-6 * curvature * side**2


def test_rigid_connectors_and_joints():
    # the end face of a beam as a rigid body: a moment bends the beam into an arc, M L / E I
    length, w, t, young = 40 * um, 4 * um, 2 * um, 160e9
    m = am.Model(cell=[length / 20, w / 4, t / 2])
    m.add(am.Box([0, 0, 0], [length, w, t]), am.Material("m0", density=2320.0, young=young, poisson=0.0))
    fixed = [am.Fixed(am.where(x=0.0))]
    moment = 1e-12
    r = am.static(m, fixed, connectors=[am.Connector(am.where(x=length), name="end", moment=[0, moment, 0])], device="cpu")
    inertia = w * t**3 / 12
    assert abs(r.connector_motion[0, 4] - moment * length / (young * inertia)) < 1e-6 * r.connector_motion[0, 4]
    assert r.connectors == ["end"] and abs(r.connector_motion[0, 2] + moment * length**2 / (2 * young * inertia)) < 1e-6 * abs(r.connector_motion[0, 2])
    # held against turning, the end slides: a guided beam (with its shear)
    guided = am.Connector(am.where(x=length), fixed="abc", force=[0, 0, 1e-6])
    r = am.static(m, fixed, connectors=[guided], device="cpu")
    want = 1e-6 * length**3 / (12 * young * inertia) + 1e-6 * length / (5 / 6 * young / 2 * w * t)
    assert abs(r.connector_motion[0, 2] - want) < 5e-3 * want
    # a mass on the end lowers the frequency: sqrt(k / (m + 13/35 of the beam)) for the guided end
    mass = 1e-10
    heavy = am.Connector(am.where(x=length), fixed="abc", mass=mass)
    f = am.modal(m, fixed, n_modes=1, connectors=[heavy], device="cpu").frequencies[0]
    stiffness = 1e-6 / want
    estimate = math.sqrt(stiffness / (mass + 13 / 35 * 2320 * w * t * length)) / (2 * math.pi)
    assert abs(f - estimate) < 0.02 * estimate
    # and the response at that frequency with damping beta K: Q times the static motion
    q = 50.0
    h = am.harmonic(m, fixed, [], [f], beta=1 / (q * 2 * math.pi * f), connectors=[am.Connector(am.where(x=length), fixed="abc", mass=mass, force=[0, 0, 1e-6])], device="cpu")
    assert abs(abs(h.connector_motion[0, 0, 2]) - q * want) < 0.03 * q * want


def test_rigid_bodies_in_time():
    # a rod hinged at one end and let go from the horizontal: the period 4 sqrt(I / m g d) K(sin 45 degrees)
    mass, length, g = 2e-9, 100 * um, 9.81
    inertia = mass * length**2 / 12
    system = am.Multibody(gravity=[0, 0, -g])
    rod = system.body(mass, [1e-6 * inertia, inertia, inertia], [length / 2, 0, 0], name="rod")
    system.hinge(None, rod, at=[0, 0, 0], axis=[0, 1, 0])
    a, b = 1.0, math.sqrt(0.5)
    for _ in range(40):
        a, b = (a + b) / 2, math.sqrt(a * b)
    period = 4 * math.sqrt(mass * length**2 / 3 / (mass * g * length / 2)) * math.pi / (2 * a)
    r = system.run(dt=period / 2000, steps=2000, every=500)
    x = r.position[:, rod]
    assert r.bodies == ["rod"] and x.shape == (5, 3)
    assert abs(x[-1, 0] - length / 2) < 1e-6 * length and abs(x[2, 0] + length / 2) < 1e-6 * length      # back, and at the far side half way
    assert abs(x[1, 2] + length / 2) < 1e-6 * length                                                      # at the bottom a quarter of the way
    assert np.ptp(r.energy.sum(axis=1)) < 1e-8 * mass * g * length and r.violation < 1e-10 * length


def channel(length, gap, nx, nz, fluid="water"):
    m = am.Model(cell=[length / nx, gap, gap / nz])
    m.add(am.Box([0, 0, 0], [length, gap, gap]), fluid)
    sides = [am.SlipWall(am.Region(), "y-"), am.SlipWall(am.Region(), "y+")]
    return m, sides


def test_flow_in_a_channel_and_on_a_structure():
    length, gap, dp, mu = 100 * um, 10 * um, 1000.0, 1.0e-3
    m, sides = channel(length, gap, 10, 16)
    ends = [am.Opening(am.Region(), "x-", dp), am.Opening(am.Region(), "x+", 0.0)]
    r = am.flow(m, sides + ends, device="cpu")
    want = gap**4 * dp / (12 * mu * length)
    assert abs(r.flow_rates[1] - want) < 5e-3 * want and abs(r.flow_rates[0] + r.flow_rates[1]) < 1e-9 * want
    assert abs(r.max_velocity - gap**2 * dp / (8 * mu * length)) < 5e-3 * r.max_velocity
    assert r.velocity.shape == r.pressure.shape + (3,)
    # a wall that slides drags the fluid along: a straight profile
    lid = am.WallVelocity(am.where(z=gap), [1e-3, 0, 0])
    r = am.flow(m, sides + [am.Opening(am.Region(), "x-"), am.Opening(am.Region(), "x+"), lid], device="cpu")
    assert abs(r.velocity[5, 0, 8, 0] - 0.5e-3) < 1e-9 and abs(r.flow_rates[1] - 0.5e-3 * gap * gap) < 1e-9 * r.flow_rates[1]
    # the upper wall a stiff plate on a soft layer: the flow lifts it, and the wider slit carries more
    soft, tp, ts = 3e3, 5 * um, 5 * um
    m = am.Model(cell=[length / 10, gap, gap / 8])
    m.add(am.Box([0, 0, 0], [length, gap, gap]), "water")
    m.add(am.Box([0, 0, gap], [length, gap, gap + tp]), am.Material("plate0", density=2320.0, young=1e12, poisson=0.0))
    m.add(am.Box([0, 0, gap + tp], [length, gap, gap + tp + ts]), am.Material("soft0", density=1000.0, young=soft, poisson=0.0))
    fixed = [am.Fixed(am.where(z=gap + tp + ts)), am.Fixed(None, dofs="xy")]
    ends = [am.Opening(am.Region(), "x-", 4000.0), am.Opening(am.Region(), "x+", 0.0)]
    one = am.flow(m, sides + ends, fixed=fixed, device="cpu")
    both = am.flow(m, sides + ends, fixed=fixed, two_way=True, device="cpu")
    lift = 0.5 * 4000.0 * ts / soft
    assert abs(one.max_displacement - lift) < 5e-3 * lift and one.rounds == 1 and both.rounds > 1
    assert abs(both.flow_rates[1] / one.flow_rates[1] - (1 + lift / gap) ** 3) < 1e-2 * (1 + lift / gap) ** 3
    # the fluid pushes the plate up with the mean pressure over its area
    assert abs(one.wall_force[2] - 0.5 * 4000.0 * length * gap) < 5e-3 * one.wall_force[2]


def test_heat_carried_along():
    # a bar that moves through the grid between a cold and a warm end: T = (exp(P x / L) - 1) / (exp(P) - 1)
    si = am.materials.library("silicon")
    length, peclet = 100 * um, 5.0
    speed = peclet * si["thermal_conductivity"] / (si["density"] * si["heat_capacity"] * length)
    bcs = [am.FixedTemperature(am.where(x=0.0), 0.0), am.FixedTemperature(am.where(x=length), 1.0)]
    r = am.thermal(bar(si, n=20), bcs, velocity=[speed, 0, 0], device="cpu")
    x = r.x / length
    assert np.allclose(r.temperature[:, 0, 0], (np.exp(peclet * x) - 1) / (math.exp(peclet) - 1), atol=1e-9)
    # water through a channel with a warm patch of wall, fast enough that no heat finds its way back to the
    # cold inlet (a Peclet number of 70 over the way from the inlet to the patch)
    length, gap = 200 * um, 10 * um
    m, sides = channel(length, gap, 20, 8)
    ends = [am.Opening(am.Region(), "x-", 5000.0), am.Opening(am.Region(), "x+", 0.0)]
    heat = [am.FixedTemperature(am.where(x=0.0), 0.0), am.HeatFlux(am.Region([50 * um, -1, 0], [100 * um, 1, 0]), "z-", 1e4)]
    r = am.flow(m, sides + ends, heat=heat, device="cpu")
    out = r.temperature[-1, 0, :]
    # all the power of the patch leaves with the stream: rho c Q dT (the profile at the outlet weighted by the velocity)
    carried = 998 * 4182 * np.trapezoid(r.velocity[-1, 0, :, 0] * out, r.z) * gap
    assert abs(carried - 1e4 * 50 * um * gap) < 0.03 * carried and out.max() > out.min() > 0


def test_sound_with_viscosity_and_heat_conduction():
    # a slit one micrometre high, closed at its end: the full gas equations against the equivalent fluid of the slit
    length, gap, f = 200 * um, 1 * um, 1e5
    m, sides = channel(length, gap, 40, 12, fluid="air")
    r = am.thermoviscous(m, [f], sides + [am.Opening(am.Region(), "x-", 1.0)], probes={"end": am.where(x=length)}, fields=[0], device="cpu")
    air = am.materials.library("air")
    w, rho0, c0, mu = 2 * math.pi * f, air["density"], air["sound_speed"], air["viscosity"]
    share = lambda k2: 1 - np.tanh(np.sqrt(k2) * gap / 2) / (np.sqrt(k2) * gap / 2)
    rho = rho0 / share(1j * w * rho0 / mu)
    bulk = rho0 * c0**2 / (1.4 - 0.4 * share(1j * w * rho0 * air["heat_capacity"] / air["thermal_conductivity"]))
    want = 1j * np.tan(w * np.sqrt(rho / bulk) * length) / np.sqrt(rho * bulk)
    got = -r.rates[0, 0] / gap**2
    assert abs(got - want) < 2e-2 * abs(want)
    # the pressure at the closed end: 1 / cos(kc L)
    assert abs(r.arrays["probe_end"][0] - 1 / np.cos(w * np.sqrt(rho / bulk) * length)) < 2e-2
    assert np.iscomplexobj(r.arrays["temperature_0"]) and abs(r.arrays["temperature_0"][20, 0, 0]) < 1e-12


def test_multigrid_solves_a_thin_plate_in_tens_of_iterations():
    # a cantilever plate 150 times longer than thick, without a factorisation of its stiffness
    length, width, t = 300 * um, 100 * um, 2 * um
    m = am.Model(cell=[5 * um, 5 * um, 1 * um])
    m.add(am.Box([0, 0, 0], [length, width, t]), am.Material("m0", density=2320.0, young=160e9, poisson=0.22))
    fixed, loads = [am.Fixed(am.where(x=0.0))], [am.Force(am.where(x=length), [0, 0, 1e-7])]
    direct = am.static(m, fixed, loads, method="direct", device="cpu")
    mg = am.static(m, fixed, loads, method="iterative", tol=1e-11, device="cpu")
    assert mg.solver == "conjugate gradients" and mg.preconditioner.startswith("multigrid") and mg.iterations < 60
    assert abs(mg.max_displacement - direct.max_displacement) < 1e-6 * direct.max_displacement
    plain = am.static(m, fixed, loads, method="iterative", preconditioner="jacobi", tol=1e-11, device="cpu")
    assert plain.preconditioner.startswith("the diagonal") and plain.iterations > 50 * mg.iterations
    assert abs(plain.max_displacement - direct.max_displacement) < 1e-6 * direct.max_displacement
    # a large model takes the iteration by itself, on the CPU too: 300 000 nodes, a wide beam against beam theory
    big = am.Model(cell=[5 * um, 5 * um, 2 * um])
    big.add(am.Box([0, 0, 0], [2000 * um, 1250 * um, 4 * um]), am.Material("m1", density=2320.0, young=160e9, poisson=0.0))
    load = 1e-6
    r = am.static(big, fixed, [am.Force(am.where(x=2000 * um), [0, 0, load])], device="cpu")
    assert r.solver == "conjugate gradients" and r.preconditioner.startswith("multigrid") and r.iterations < 60
    inertia = 1250 * um * (4 * um) ** 3 / 12
    assert abs(r.max_displacement - load * (2000 * um) ** 3 / (3 * 160e9 * inertia)) < 0.01 * r.max_displacement
    # its modes, with the block eigen-solver
    modes = am.modal(m, fixed, n_modes=3, method="direct", device="cpu")
    block = am.modal(m, fixed, n_modes=3, method="iterative", tol=1e-7, device="cpu")
    assert block.converged and block.iterations < 60 and block.preconditioner.startswith("multigrid")
    assert np.allclose(block.frequencies, modes.frequencies, rtol=1e-6)


def test_a_foam_whose_frame_moves():
    # air, then a soft foam on the rigid end of a tube: with a frame the foam follows Biot's model
    air = am.materials.library("air")
    pores = {"porosity": 0.97, "resistivity": 87e3, "tortuosity": 2.52, "viscous_length": 37 * um, "thermal_length": 119 * um}
    h, front, thick = 0.5e-3, 0.05, 0.05

    def layer(frame=None):
        foam = air.copy(name="foam", porous={**pores, "frame": frame})
        m = am.Model(cell=h)
        m.add(am.Box([0, 0, -front], [h, h, 0]), "air")
        m.add(am.Box([0, 0, 0], [h, h, thick]), foam)
        return m

    piston = am.WallAcceleration(am.where(z=-front), "z-", 1.0)
    held = [am.Fixed(am.where(z=thick)), am.Fixed(None, dofs="xy")]
    freqs, probes = [200.0, 400.0, 800.0], {"wall": am.where(z=thick)}
    soft = am.acoustic_harmonic(layer({"young": 143e3, "poisson": 0.3, "density": 31.0, "loss_factor": 0.055}), freqs, [piston], fixed=held, probes=probes, fields=[1], device="cpu")
    rest = am.acoustic_harmonic(layer(), freqs, [piston], probes=probes, device="cpu")
    # a frame too stiff and too heavy to move is a frame at rest
    stiff = am.acoustic_harmonic(layer({"young": 1e13, "poisson": 0.3, "density": 1e7}), freqs, [piston], fixed=held, probes=probes, device="cpu")
    assert np.allclose(stiff.probe_wall, rest.probe_wall, rtol=1e-5)
    # the soft frame has its quarter-wave resonance near 400 Hz (a wave at 79 m/s through 5 cm): it changes the pressure behind it
    change = np.abs(soft.probe_wall - rest.probe_wall) / np.abs(rest.probe_wall)
    assert change[1] > 0.05 and change[1] > change[0]
    # the frame moves most at its free surface and not at the wall
    u = np.abs(soft.arrays["displacement_1"][0, 0, :, 2])
    surface = int(round(front / h))
    assert u[:surface].max() == 0.0 and u[-1] == 0.0 and u[surface] > 0.9 * u.max() > 0.0
    with pytest.raises(Exception, match="Young"):
        am.acoustic_harmonic(layer({"young": -1.0, "density": 31.0}), freqs, [piston], fixed=held, device="cpu")


def test_a_part_given_as_a_surface_of_triangles(tmp_path):
    # a disc on a post, turned on a lathe and written as an STL file in micrometres
    def lathe(profile, around=96):
        zs = [z for z, _ in profile]
        v = [[r * math.cos(2 * math.pi * b / around), r * math.sin(2 * math.pi * b / around), z] for z, r in profile for b in range(around)]
        bottom, top = len(v), len(v) + 1
        v += [[0, 0, zs[0]], [0, 0, zs[-1]]]
        t = []
        for a in range(len(profile) - 1):
            for b in range(around):
                p, q = a * around + b, a * around + (b + 1) % around
                t += [[p, q, q + around], [p, q + around, p + around]]
        last = (len(profile) - 1) * around
        t += [[bottom, (b + 1) % around, b] for b in range(around)] + [[top, last + b, last + (b + 1) % around] for b in range(around)]
        return np.array(v, dtype=float), np.array(t)

    v, t = lathe([(0.0, 3.0), (4.0, 3.0), (4.0, 10.0), (6.0, 10.0)])
    path = tmp_path / "part.stl"
    with open(path, "w") as f:
        f.write("solid part\n")
        for tri in t:
            f.write("facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {v[i][0]} {v[i][1]} {v[i][2]}\n" for i in tri) + "endloop\nendfacet\n")
        f.write("endsolid part\n")
    part = am.Mesh.from_stl(path, scale=um)
    exact = (math.pi * 3.0**2 * 4.0 + math.pi * 10.0**2 * 2.0) * um**3
    assert abs(part.volume - exact) < 2e-3 * exact                      # (a polygon of 96 sides for each circle)
    assert np.allclose(part.bounds(), ([-10 * um, -10 * um, 0], [10 * um, 10 * um, 6 * um]), atol=1e-12)
    silicon = am.materials.library("silicon")
    m = am.Model(cell=0.5 * um)
    m.add(part, silicon)
    r = am.modal(m, [am.Fixed(am.where(z=0.0))], n_modes=3, device="cpu")
    assert abs(r.mass - silicon["density"] * part.volume) < 5e-3 * r.mass
    # the same part from the shapes of the library
    ref = am.Model(cell=0.5 * um)
    ref.add(am.Cylinder([0, 0], 3 * um, [0, 4 * um]), silicon)
    ref.add(am.Cylinder([0, 0], 10 * um, [4 * um, 6 * um]), silicon)
    want = am.modal(ref, [am.Fixed(am.where(z=0.0))], n_modes=3, device="cpu")
    assert np.allclose(r.frequencies, want.frequencies, rtol=0.02), (r.frequencies, want.frequencies)
    # the two rocking modes of the disc on its post have one frequency
    assert abs(r.frequencies[0] - r.frequencies[1]) < 1e-3 * r.frequencies[0]
    with pytest.raises(ValueError):
        am.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 3]])


def test_studies_are_shared_out_among_machines(tmp_path, monkeypatch):
    import shutil
    import stat
    from pathlib import Path

    def beam(thickness):
        m = am.Model(cell=[5 * um, 5 * um, thickness / 2])
        m.add(am.Box([0, 0, 0], [100 * um, 10 * um, thickness]), "polysilicon")
        return am.modal(m, [am.Fixed(am.where(x=0.0))], n_modes=2, device="spec")

    thicknesses = [1 * um, 2 * um, 3 * um, 4 * um]
    specs = [beam(t) for t in thicknesses]
    here = [s.run("cpu") for s in specs]
    # two studies at a time on this machine
    both = am.run_many(specs, hosts=["local", "local"], device="cpu")
    assert all(np.allclose(a.frequencies, b.frequencies, rtol=1e-12) for a, b in zip(here, both))
    # a cantilever's first frequency grows with its thickness
    f = [r.frequencies[0] for r in both]
    assert np.allclose(np.array(f) / f[0], [1, 2, 3, 4], rtol=0.02)
    if sys.platform == "win32":
        return                                                   # (the stand-in below is a shell script)
    # and on "another machine": a stand-in for ssh that runs the command here
    fake = tmp_path / "ssh"
    fake.write_text("#!/bin/sh\nshift\nexec sh -c \"$*\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("ATOMSIM_SSH", str(fake))
    # (the command of the package beside this Python, also when its environment is not activated)
    worker = shutil.which("atomsim") or str(Path(sys.executable).with_name("atomsim"))
    monkeypatch.setenv("ATOMSIM_WORKER", worker)
    away = am.run_many(specs, hosts=["lab-a", "local", "lab-b"], device="cpu")
    for a, b in zip(here, away):
        assert np.allclose(a.frequencies, b.frequencies, rtol=1e-12) and a.arrays["modes"].shape == b.arrays["modes"].shape
        assert np.allclose(a.arrays["modes"], b.arrays["modes"])
    # a machine without atomsim says so
    monkeypatch.setenv("ATOMSIM_WORKER", "/nonexistent/atomsim")
    with pytest.raises(RuntimeError, match="lab-a"):
        am.run_many(specs[:1], hosts=["lab-a"], device="cpu")
    with pytest.raises(ValueError):
        am.run_many([{"model": {}}], hosts=["local"])


@pytest.mark.parametrize("filters", [True, False])
def test_results_from_another_machine_stay_inside_their_folder(tmp_path, monkeypatch, filters):
    # with tarfile's filters, and as on a Python without them (3.10 before 3.10.12)
    import io
    import tarfile

    from atomsim.studies import _unpack_results

    if not filters and hasattr(tarfile, "data_filter"):
        monkeypatch.delattr(tarfile, "data_filter")

    def unpack(folder, *members):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name, kind, data in members:
                info = tarfile.TarInfo(name)
                info.type = kind
                if kind == tarfile.SYMTYPE:
                    info.linkname = data
                    tar.addfile(info)
                elif kind == tarfile.DIRTYPE:
                    info.mode = 0o755
                    tar.addfile(info)
                else:
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
        folder.mkdir()
        with tarfile.open(fileobj=io.BytesIO(buf.getvalue())) as tar:
            _unpack_results(tar, str(folder))

    # what `tar -C out -cf - .` sends back
    unpack(tmp_path / "good", ("./", tarfile.DIRTYPE, None), ("./meta.json", tarfile.REGTYPE, b"{}"), ("./modes.npy", tarfile.REGTYPE, b"\x93NUMPY"))
    assert (tmp_path / "good" / "meta.json").read_bytes() == b"{}" and (tmp_path / "good" / "modes.npy").read_bytes() == b"\x93NUMPY"
    # a name out of the folder and a link out of it are refused
    with pytest.raises((RuntimeError, tarfile.TarError)):
        unpack(tmp_path / "up", ("../escaped.json", tarfile.REGTYPE, b"{}"))
    assert not (tmp_path / "escaped.json").exists()
    with pytest.raises((RuntimeError, tarfile.TarError)):
        unpack(tmp_path / "link", ("./meta.json", tarfile.SYMTYPE, str(tmp_path / "good" / "meta.json")))
    assert not (tmp_path / "link" / "meta.json").exists()
