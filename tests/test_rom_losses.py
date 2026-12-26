"""The circuit resistor's one-sided thermal noise and the silicon frequency drift."""
import sys
from pathlib import Path

import numpy as np
import pytest

import atomsim as am

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from resonator_noise import KB, bench, resonator, spectrum


def test_temperature_of_extensional_mode_and_electrodes():
    # Hopcroft, Nix & Kenny (2010), What is the Young's modulus of silicon?
    # doi:10.1109/JMEMS.2009.2039697; independent measurement: Jaakkola et al.
    # (2014), Determination of doping and temperature dependent elastic constants
    # of degenerately doped silicon from MEMS resonators, Table II, B0.6 LE 0°,
    # [110], boron 0.6e19/cm3, doi:10.1109/TUFFC.2014.3007.
    r = resonator(device="cpu")
    hot = resonator(device="cpu", temperature=299.15)
    m = r.loss_budget["modes"][0]
    assert abs(m["tcf"]*1e6 - (-27.8)) < 1.0
    assert (hot.frequencies[0]/r.frequencies[0]-1) == pytest.approx(m["tcf"], rel=2e-4)
    assert hot.capacitance[0][0]/r.capacitance[0][0]-1 == pytest.approx(r.loss_budget["expansion"], rel=1e-5)
    assert m["q_material"] == pytest.approx(50.0, rel=1e-7)


def test_noise_at_a_different_package_temperature():
    # Hauer et al. (2013), A general procedure for thermomechanical calibration
    # of nano/micro-mechanical resonators, https://arxiv.org/abs/1305.0557.
    pytest.importorskip("electronsim")
    r = resonator(device="cpu")
    err, area = spectrum(r, 318.15)
    assert err < 0.01 and abs(area-1) < 0.02


def test_noise_in_time():
    es = pytest.importorskip("electronsim")
    if not hasattr(es.Circuit, "transient_noise"):
        pytest.skip("needs electronsim with transient_noise")
    r = resonator(device="cpu")
    temp = 325.0
    freq = r.frequencies[0]*(1+r.loss_budget["modes"][0]["tcf"]*(temp-298.15))
    dt = 1/(64*freq)
    rec = bench(r, tdev=temp, q0=4).transient_noise(dt, 64000*dt, seed=17, source="x1.r0:thermal")
    ratio = np.var(rec["v(x1.d0)"][6400:])/((2*np.pi*freq)**2*KB*temp)
    assert abs(ratio-1) < 0.12  # finite correlated record of 900 cycles after settling


def test_pressure_parameter_and_q_override():
    pytest.importorskip("electronsim")
    slide = am.SlideFilm(am.where(z=0), "z-", 2e-6)
    r = resonator(device="cpu", slide=[slide], pressure=1000, pressures=[100, 10000])
    mode = r.loss_budget["modes"][0]
    omega = np.sqrt(r.meta["lambda"][0])
    assert mode["q_slide"] > 0
    assert 1/mode["q"] == pytest.approx(1/mode["q_slide"]+1/mode["q_material"])
    for pressure, expected in zip(r.loss_budget["pressures"], mode["damping"]):
        ckt = bench(r, pressure=pressure)
        f = r.frequencies[0]
        psd = ckt.noise("v(x1.d0)", "va", "lin", 1, f, f)["onoise"][0]
        assert psd == pytest.approx(4*KB*298.15*omega**2/expected, rel=0.001, abs=0)
    sub = am.circuits.rom_netlist(r, q=[17])
    assert "q0=17" in sub and "damp0" in sub


def test_multiple_losses_share_the_same_eigenvector():
    r = resonator(device="cpu", thermoelastic=True, pressure=1000, pressures=[],
                  film=am.SqueezeFilm(am.where(x=235e-6, material="si_110"), "x+", 2e-6),
                  slide=am.SlideFilm(am.where(z=0, material="si_110"), "z-", 2e-6))
    mode = r.loss_budget["modes"][0]
    parts = [mode[k] for k in ("q_material", "q_thermoelastic", "q_squeeze", "q_slide")]
    assert all(0 < q < np.inf for q in parts)
    assert mode["q_anchor"] is None
    assert 1/mode["q"] == pytest.approx(sum(1/q for q in parts), rel=1e-12)
