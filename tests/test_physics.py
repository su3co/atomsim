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
