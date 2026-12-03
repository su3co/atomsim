"""The examples as tests: every quantity with a reference must match it."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

import atomsim as am

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

# example -> accepted relative deviation from its references
EXAMPLES = {
    "cantilever_resonator": 0.05,
    "pressure_sensor": 0.01,
    "comb_drive": 0.35,        # reference is the parallel-plate estimate, without fringing fields
    "fbar": 0.01,
    "thermal_actuator": 0.05,  # reference neglects the link and the current spreading
    "pull_in_beam": 0.10,      # reference is a closed-form estimate
    "accelerometer": 0.06,     # reference neglects the compliance of the beam roots
    "ultrasound_pulse": 0.02,  # numerical dispersion at 16 cells per wavelength
    "rf_switch": 0.15,         # references are a closed-form estimate and the parallel-plate capacitance
}


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_example(name):
    _, rows = importlib.import_module(name).run("cpu")
    checked = 0
    for quantity, value, ref, _unit in rows:
        assert np.isfinite(value), quantity
        if ref is not None:
            checked += 1
            assert abs(value - ref) <= EXAMPLES[name] * abs(ref), f"{quantity}: {value} against {ref}"
    assert checked > 0


def test_phase_shifter_structure_drive_and_light():
    """The MEMS phase shifter: the beam against beam theory, its circuit model
    against the full solution, and (with electronsim and lightsim installed)
    the step response and the phase shift."""
    out, rows = importlib.import_module("photonic_phase_shifter").run("cpu")
    tolerance = {
        "in-plane resonance": 0.02,
        "deflection at 2 V from the circuit model": 0.02,
        "deflection at 4 V from the circuit model": 0.06,     # the model holds the field to second order
        "overshoot of the step": 0.02,
        "deflection after the step to 3 V": 0.02,
        "change of the index at mid-span at 4 V": 0.15,       # a 20 nm grid against finite elements
    }
    by, checked = {}, 0
    for quantity, value, ref, _unit in rows:
        assert np.isfinite(value), quantity
        by[quantity] = value
        if ref is not None:
            tol = next(t for key, t in tolerance.items() if quantity.startswith(key))
            assert abs(value - ref) <= tol * abs(ref), f"{quantity}: {value} against {ref}"
            checked += 1
    assert checked >= (5 if "step" in out else 3)
    # the beam snaps in near 5 V, past a third of the gap (the field is not that of parallel plates)
    assert 4.6 < by["voltage at which the beam snaps onto the electrode"] < 5.4
    assert 0.33 < by["travel at that voltage / gap to the electrode"] < 0.6
    # the deflection grows faster than the square of the voltage (the field softens the beam)
    assert by["deflection at mid-span at 4 V"] > 4.2 * by["deflection at mid-span at 2 V"]
    if "phases" in out:
        # pulling the beam away lowers the index: the phase falls, by about a radian at 4 V
        assert -1.3 < out["phases"][4.0] < -0.7 and out["phases"][2.0] < 0 and abs(out["phases"][4.0]) > 3 * abs(out["phases"][2.0])
        assert 2.2 < out["neff"][0] < 2.3 and np.all(np.diff(out["neff"]) < 0)


def test_resonator_into_a_circuit():
    """atomsim's equivalent circuit simulated by electronsim."""
    pytest.importorskip("electronsim")
    _, rows = importlib.import_module("resonator_circuit").run("cpu")
    for quantity, value, ref, _unit in rows:
        if ref is not None:
            assert abs(value - ref) <= 1e-3 * abs(ref), f"{quantity}: {value} against {ref}"
    loss, bandwidth = rows[2][1], rows[3][1]
    assert 0 < loss < 1.0 and 5e7 < bandwidth < 4e8


def test_gyroscope_and_its_circuit_model():
    """The reduced-order model of the gyroscope against closed forms, and its
    SPICE subcircuit (run by electronsim, if installed) against the model."""
    (rom, out), rows = importlib.import_module("gyroscope").run("cpu")
    tolerance = {
        "moving mass": 0.02,
        "angular gain": 0.01,
        "drive electrode capacitance": 0.35,    # the reference has no fringing field
        "its slope": 0.20,
        "its curvature": 0.15,
        "drive resonance at 10 V bias": 2e-4,
        "drive velocity amplitude": 2e-3,
        "scale factor (circuit": 2e-3,
        "Brownian rate noise": 5e-3,
    }
    checked = 0
    for quantity, value, ref, _unit in rows:
        assert np.isfinite(value), quantity
        if ref is None:
            continue
        tol = next(t for key, t in tolerance.items() if quantity.startswith(key))
        assert abs(value - ref) <= tol * abs(ref), f"{quantity}: {value} against {ref}"
        checked += 1
    # the two modes are the two in-plane translations, a few per cent apart
    f = rom.frequencies
    assert 2.4e4 < f[0] < 2.6e4 and 1.02 < f[1] / f[0] < 1.07
    assert checked >= (9 if out else 5)
    if out:
        assert "B0f" in out["netlist"] and ".subckt gyro t_mass t_anchor t_dp t_dn t_sp t_sn wx wy wz q0=1000 q1=1000" in out["netlist"]


def test_validation_suite():
    rows = am.validate("cpu", verbose=False)
    assert len(rows) >= 20
    assert all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]


def test_result_files(tmp_path):
    model = am.Model(cell=2e-6)
    model.add(am.Box([0, 0, 0], [20e-6, 4e-6, 4e-6]), "si_iso")
    res = am.static(model, [am.Fixed(am.where(x=0))], [am.Force(am.where(x=20e-6), [0, 0, -1e-6])], device="cpu")
    assert res.displacement.shape == (11, 3, 3, 3)
    assert res.stress.shape == (10, 2, 2, 6)
    assert res.at("displacement", [20e-6, 2e-6, 2e-6])[2] < 0
    folder = res.save(tmp_path / "out")
    assert np.load(folder / "displacement.npy").shape == (11, 3, 3, 3)
    vtk = res.to_vtk(tmp_path / "out.vtk")
    assert Path(vtk).stat().st_size > 1000


def test_materials():
    si = am.materials.library("silicon")
    assert si["stiffness"][0][0] == pytest.approx(165.6e9)
    rot = am.materials.rotate_z(si, 45.0)
    lib = am.materials.library("si_110")
    assert np.allclose(rot["stiffness"], lib["stiffness"], rtol=1e-9, atol=1.0)
    custom = am.Material("glass", density=2500, young=70e9, poisson=0.2, permittivity=4.6)
    model = am.Model(cell=1e-6).add(am.Box([0, 0, 0], [4e-6, 2e-6, 2e-6]), custom)
    res = am.modal(model, [am.Fixed(am.where(x=0))], n_modes=2, device="cpu")
    assert res.frequencies[0] > 0
    with pytest.raises(RuntimeError, match="unknown material"):
        am.modal(am.Model(cell=1e-6).add(am.Box([0, 0, 0], [1e-6, 1e-6, 1e-6]), "unobtainium"), device="cpu")
