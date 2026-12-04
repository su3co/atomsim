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
    "mems_speaker": 0.05,      # beam theory for a strip ten times wider than thick; a burst against a steady tone
    "micromirror": 0.07,       # Saint-Venant's bar and parallel plates without fringing fields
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


def test_accelerometer_on_finer_grids_without_a_factorisation():
    """The iterative solver with its multigrid cycle on the layout of the
    accelerometer: tens of iterations on both grids, and one answer."""
    rows = importlib.import_module("accelerometer").refine("cpu", cells=((4e-6, 10e-6, 10e-6), (2e-6, 5e-6, 5e-6)))
    assert [r[0] for r in rows] == [19866, 126990]
    assert all(r[1] < 60 for r in rows), rows
    assert abs(rows[1][3] - rows[0][3]) < 0.01 * rows[0][3]
    direct = importlib.import_module("accelerometer").run("cpu")[1][0][1]
    assert abs(rows[0][3] - direct) < 1e-6 * direct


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


def test_gyroscope_in_time():
    """The gyroscope's circuit model stepped in time by electronsim: the
    drive builds up as a resonance of its quality factor does, and the output
    after the chip starts to turn is the scale factor times the rate."""
    pytest.importorskip("electronsim")
    gyro = importlib.import_module("gyroscope")
    (rom, out), rows = gyro.run("cpu", in_time=True)
    checked = 0
    for quantity, value, ref, _unit in rows:
        if quantity.startswith("in time") and ref is not None:
            assert abs(value - ref) <= 0.03 * abs(ref), f"{quantity}: {value} against {ref}"
            checked += 1
    assert checked == 2
    mo = out["motion"]
    t, x, y = mo["time"], mo["x"], mo["y"]
    before = (t > gyro.TURN[1] - 2e-3) & (t < gyro.TURN[1])
    after = t > gyro.TURN[2] - 2e-3
    # at rest the mass moves along the drive axis only; turning, it also moves across it, ten thousand times less
    assert abs(y[before]).max() < 1e-3 * abs(y[after]).max()
    assert 1e-5 < abs(y[after]).max() / abs(x[after]).max() < 1e-3


def test_speaker_motion_and_sound():
    """What the speaker example holds beyond its references: the flaps bend
    towards the film's side, the response is flat below the resonance, and
    the burst leaves the flaps ringing at their own frequency."""
    out, rows = importlib.import_module("mems_speaker").run("cpu")
    by = {q: v for q, v, _, _ in rows}
    level = out["level"]
    freqs = out["freqs"]
    low = level[freqs < 0.3 * out["f1"]]
    assert low.max() - low.min() < 1.5                      # dB: flat where the flaps follow the voltage
    assert level.max() > low.mean() + 15                    # the resonance stands out (quality factor 10 and the canal)
    assert 100 < by["sound pressure level at the eardrum, 1 kHz, 10 V (closed volume, rho c2 dV / V, as reference)"] < 115
    # after the burst the free edge rings at the first mode
    speaker = importlib.import_module("mems_speaker")
    t, tip = out["time"], out["tip"]
    ring = t > speaker.BURST[1] / speaker.BURST[0] + 1 / out["f1"]
    zero = np.nonzero(np.diff(np.sign(tip[ring])))[0]
    assert len(zero) >= 4
    period = 2 * np.mean(np.diff(t[ring][zero]))
    assert abs(1 / period - out["f1"]) < 0.05 * out["f1"], (1 / period, out["f1"])


def test_grating_light_valve_structure_and_light():
    """The ribbon against beam theory and the pull-in estimate; with lightsim
    installed, the diffraction orders against scalar theory, and the light
    against the voltage."""
    out, rows = importlib.import_module("grating_light_valve").run("cpu")
    tolerance = {
        "ribbon: first resonance": 0.03,
        "voltage that pulls the ribbon": 0.10,           # a closed-form estimate
        "light in one first order": 0.04,                # scalar theory leaves out the slits and the space under the ribbons
        "the same at a tenth": 0.04,
        "all reflected light": 0.02,
    }
    by, checked = {}, 0
    for quantity, value, ref, _unit in rows:
        assert np.isfinite(value), quantity
        by[quantity] = value
        if ref is not None:
            tol = next(t for key, t in tolerance.items() if quantity.startswith(key))
            assert abs(value - ref) <= tol * abs(ref), f"{quantity}: {value} against {ref}"
            checked += 1
    assert checked >= (5 if "orders" in out else 2)
    # a quarter wavelength lies below the pull-in travel, so the valve works on the stable part of the curve
    assert by["that deflection / gap"] < by["travel of the middle of the ribbon at that voltage / gap"]
    assert by["voltage for a quarter wavelength of deflection"] < by["voltage that pulls the ribbon onto the substrate (closed-form estimate as reference)"]
    if "orders" in out:
        eff = out["orders"]
        # the first orders grow with the deflection and the mirror reflection falls; the two first orders are equal (the cell is symmetric)
        assert np.all(np.diff(eff[:, 1]) > 0) and eff[-1, 0] < 0.05 < 0.8 < eff[0, 0]
        assert np.allclose(eff[:, 1], eff[:, 2], atol=2e-3)
        assert by["light in the two first orders at 4 V"] > 10 * by["light in the two first orders at 2 V"]


def test_piezoelectric_response_and_time_stepping():
    """`piezo_harmonic` and `piezo_transient` on a column of PZT in its
    thickness mode: the motion per volt far below the resonance is the static
    one, a step of the voltage settles on it, and a tone reaches the
    amplitude of the frequency response."""
    t = 2e-6
    model = am.Model(cell=t / 8)
    model.add(am.Box([0, 0, 0], [t / 4, t / 4, t]), "pzt5h")
    terminals = [am.Terminal("bottom", am.where(z=0.0), 0.0), am.Terminal("top", am.where(z=t), 0.0)]
    fixed = [am.Fixed(None, dofs="xy"), am.Fixed(am.where(z=0.0), dofs="z")]
    top = am.where(z=t)
    f1 = am.piezo_modal(model, terminals, fixed, n_modes=1, port=1, device="cpu").resonances[0]
    static = am.piezo_static(model, [terminals[0], am.Terminal("top", top, 1.0)], fixed, device="cpu").arrays["displacement"][..., -1, 2].mean()
    w1 = 2 * np.pi * f1
    hr = am.piezo_harmonic(model, terminals, [0.01 * f1, 0.5 * f1], fixed, port=1, beta=0.2 / w1, probes={"top": top}, fields=[1], device="cpu")
    per_volt = hr.arrays["probe_top"][:, 2]
    assert np.iscomplexobj(per_volt) and abs(abs(per_volt[0]) - abs(static)) < 1e-3 * abs(static)
    assert hr.arrays["displacement_1"].shape == hr.arrays["material"].shape[:0] + tuple(n + 1 for n in hr.arrays["material"].shape) + (3,)
    assert abs(hr.arrays["displacement_1"][..., -1, 2].mean() - per_volt[1]) < 1e-9 * abs(per_volt[1])
    # a step of 5 V, damped in proportion to the stiffness
    step = am.piezo_transient(model, terminals, {"type": "step"}, dt=1 / (40 * f1), steps=400, volts=5.0, fixed=fixed, port=1, beta=2 / w1, probes={"top": top}, device="cpu")
    assert abs(step.arrays["probe_top"][-1, 2] - 5 * static) < 1e-5 * abs(5 * static)
    assert np.all(step.voltage == 5.0) and step.charge[-1] > 0 and len(step.time) == 400
    # a tone at half the resonance: forty periods, then the amplitude of the frequency response
    per = 80
    tone = am.piezo_transient(model, terminals, {"type": "sine", "freq": 0.5 * f1}, dt=1 / (per * 0.5 * f1), steps=40 * per, fixed=fixed, port=1, beta=0.2 / w1, probes={"top": top},
                              snapshots=[40 * per], device="cpu")
    assert abs(abs(tone.arrays["probe_top"][-per:, 2]).max() - abs(per_volt[1])) < 0.01 * abs(per_volt[1])
    assert f"displacement_{40 * per}" in tone.arrays
    with pytest.raises(Exception, match="signal"):
        am.run(model, {"type": "piezo", "analysis": "transient", "terminals": terminals, "fixed": fixed, "port": 1, "dt": 1e-9, "steps": 4}, "cpu")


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
