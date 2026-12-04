"""Physics added after 0.1.0, each against a closed form, through the Python interface."""

import math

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
