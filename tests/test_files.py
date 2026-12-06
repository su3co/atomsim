"""Studies as files: what the command-line program and other tools exchange
with the Python package."""

import json
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import atomsim as am

ROOT = Path(__file__).resolve().parents[1]


def beam():
    model = am.Model(cell=[10e-6, 5e-6, 1e-6], padding=[0, 0, 2e-6])
    model.add(am.Box([0, 0, 0], [100e-6, 10e-6, 2e-6]), "polysilicon")
    return model


def cli():
    for p in (ROOT / "target/release/atomsim", ROOT / "target/debug/atomsim"):
        if p.is_file():
            return str(p)
    return shutil.which("atomsim")


def test_a_study_is_written_instead_of_run(tmp_path):
    fixed = [am.Fixed(am.where(x=0))]
    spec = am.modal(beam(), fixed, n_modes=3, device="spec")
    assert isinstance(spec, am.Spec) and spec["study"]["type"] == "modal"
    path = spec.save(tmp_path / "beam.json")
    again = json.loads(Path(path).read_text())
    assert again["study"]["n_modes"] == 3 and again["model"]["bodies"][0]["type"] == "box"
    # the file runs to the same result as the call
    direct = am.modal(beam(), fixed, n_modes=3, device="cpu")
    np.testing.assert_allclose(spec.run("cpu").frequencies, direct.frequencies, rtol=1e-12)
    np.testing.assert_allclose(am.Spec(again).run("cpu").frequencies, direct.frequencies, rtol=1e-12)


def test_a_result_is_read_back(tmp_path):
    res = am.modal(beam(), [am.Fixed(am.where(x=0))], n_modes=2, device="cpu")
    back = am.Result.load(res.save(tmp_path / "run"))
    np.testing.assert_array_equal(back.frequencies, res.frequencies)
    np.testing.assert_array_equal(back.arrays["modes"], res.arrays["modes"])


@pytest.mark.skipif(cli() is None, reason="the atomsim program is not built")
def test_the_program_runs_the_file_the_package_wrote(tmp_path):
    fixed = [am.Fixed(am.where(x=0))]
    study = am.modal(beam(), fixed, n_modes=3, device="spec").save(tmp_path / "beam.json")
    out = tmp_path / "out"
    subprocess.run([cli(), "run", str(study), "--device", "cpu", "--out", str(out)], check=True, capture_output=True)
    res = am.Result.load(out, study)
    direct = am.modal(beam(), fixed, n_modes=3, device="cpu")
    np.testing.assert_allclose(res.frequencies, direct.frequencies, rtol=1e-9)
    assert res.arrays["modes"].shape == direct.arrays["modes"].shape


def test_a_circuit_model_from_a_saved_result(tmp_path):
    um = 1e-6
    model = am.Model(cell=[5 * um, 5 * um, 1 * um], padding=[0, 0, 0])
    model.add(am.Box([0, 0, 0], [60 * um, 10 * um, 2 * um]), "polysilicon")
    plate = am.materials.library("polysilicon").copy(name="plate")
    model.add(am.Box([0, 0, -3 * um], [60 * um, 10 * um, -2 * um]), plate)
    terminals = [am.Terminal("beam", am.where(material="polysilicon")), am.Terminal("plate", am.where(material="plate"))]
    fixed = [am.Fixed(am.where(x=0, material="polysilicon")), am.Fixed(am.where(material="plate"))]
    rom = am.rom(model, fixed, terminals, n_modes=1, device="cpu")
    folder = rom.save(tmp_path / "rom")
    direct = am.circuits.rom_netlist(rom, name="beam")
    assert am.circuits.rom_netlist(folder, name="beam") == direct
    assert am.circuits.rom_netlist(folder / "meta.json", name="beam") == direct
    assert am.circuits.rom_netlist(rom.meta, name="beam") == direct
    assert ".subckt beam t_beam t_plate" in direct
    with pytest.raises(ValueError, match="not the result of a `rom` study"):
        am.circuits.rom_netlist({"frequencies": [1.0]})


def test_implicit_time_stepping_of_a_step_load():
    # the beam under a step force at its end: it swings about the static deflection at its first mode
    fixed = [am.Fixed(am.where(x=0))]
    load = [am.Force(am.where(x=100e-6), [0, 0, 1e-9])]
    f1 = am.modal(beam(), fixed, n_modes=1, device="cpu").frequencies[0]
    static = am.static(beam(), fixed, load, device="cpu")
    tip = am.where(x=100e-6)
    dt = 1 / (40 * f1)
    res = am.transient(beam(), fixed, load, {"type": "step"}, method="implicit", dt=dt, steps=240, probes={"tip": tip}, device="cpu")
    assert res.meta["method"] == "implicit" and dt > 50 * res.meta["stable_dt"]
    u = res.arrays["probe_tip"][:, 2]
    u_static = static.max_displacement
    assert abs(u.mean() / u_static - 1) < 0.05
    up = [i for i in range(1, len(u)) if u[i - 1] < u_static <= u[i]]
    period = (up[-1] - up[0]) / (len(up) - 1) * dt
    assert abs(1 / period / f1 - 1) < 0.02
    # a quarter of critical damping at the first mode: the tip settles on the static deflection
    damped = am.transient(beam(), fixed, load, {"type": "step"}, method="implicit", dt=dt, steps=240, alpha=2 * 0.25 * 2 * np.pi * f1, probes={"tip": tip}, device="cpu")
    assert abs(damped.arrays["probe_tip"][-1, 2] / u_static - 1) < 0.01
    with pytest.raises(RuntimeError, match="needs its time step"):
        am.transient(beam(), fixed, load, {"type": "step"}, method="implicit", steps=10, device="cpu")


def test_the_shapes_of_a_lightsim_simulation_are_meshed_as_they_are():
    um = 1e-6
    # as in a lightsim JSON file: a strip (an extruded polygon), a post, a cladding box
    structures = [
        {"name": "clad", "medium": "sio2", "shape": {"type": "box", "min": [-2 * um, -2 * um, -1 * um], "max": [2 * um, 2 * um, 1 * um]}},
        {"name": "strip", "medium": "si", "shape": {"type": "poly_slab", "vertices": [[-2 * um, -0.25 * um], [2 * um, -0.25 * um], [2 * um, 0.25 * um], [-2 * um, 0.25 * um]], "slab_min": 0.0, "slab_max": 0.22 * um}},
        {"name": "post", "medium": "si", "shape": {"type": "cylinder", "center": [0.0, 1.0 * um, 0.11 * um], "radius": 0.3 * um, "length": 0.22 * um, "axis": 2}},
    ]
    model = am.Model.from_lightsim({"structures": structures}, {"si": "silicon"}, cell=[0.25 * um, 0.05 * um, 0.11 * um])
    native = am.Model(cell=[0.25 * um, 0.05 * um, 0.11 * um])
    native.add(am.Prism([[-2 * um, -0.25 * um], [2 * um, -0.25 * um], [2 * um, 0.25 * um], [-2 * um, 0.25 * um]], (0.0, 0.22 * um)), "silicon")
    native.add(am.Cylinder([0.0, 1.0 * um], 0.3 * um, (0.0, 0.22 * um)), "silicon")
    fixed = [am.Fixed(am.where(x=-2 * um))]
    a = am.modal(model, fixed, n_modes=2, device="cpu")
    b = am.modal(native, fixed, n_modes=2, device="cpu")
    np.testing.assert_allclose(a.frequencies, b.frequencies, rtol=1e-12)
    assert abs(a.meta["mass"] / b.meta["mass"] - 1) < 1e-12
    with pytest.raises(ValueError, match="index grid"):
        am.Model.from_lightsim([{"name": "g", "medium": "si", "shape": {"type": "index_grid"}}], {"si": "silicon"}, cell=um)


def test_a_structure_as_an_index_grid_at_rest_and_displaced():
    um = 1e-6
    model = am.Model(cell=[1 * um, 0.1 * um, 0.1 * um], padding=[0, 0.4 * um, 0.4 * um])
    model.add(am.Box([0, 0, 0], [20 * um, 0.4 * um, 0.2 * um]), "silicon")
    fixed = [am.Fixed(am.where(x=0, material="silicon"))]
    res = am.static(model, fixed, [am.Force(am.where(x=20 * um, material="silicon"), [0, 8e-9, 0])], device="cpu")
    box = dict(min=[10 * um, -0.4 * um, 0.1 * um], max=[10 * um, 0.8 * um, 0.1 * um])     # a line across the beam at mid-length
    rest = am.optics.index_grid(res, {"silicon": 3.48}, 0.01 * um, **box)
    assert rest["n"].shape == (1, 121, 1)
    n = rest["n"][0, :, 0]
    ys = np.linspace(-0.4 * um, 0.8 * um, 121)
    assert np.allclose(n[(ys > 0.02 * um) & (ys < 0.38 * um)], 3.48) and np.allclose(n[(ys < -0.02 * um) | (ys > 0.42 * um)], 1.0)
    # under the load the beam is found where the displacement carried it
    moved = am.optics.index_grid(res, {"silicon": 3.48}, 0.01 * um, displacement=True, **box)["n"][0, :, 0]
    centre = lambda v: float(np.sum(ys * (v - 1.0)) / np.sum(v - 1.0))          # noqa: E731
    iy, iz, ix = int(np.argmin(abs(res.y - 0.2 * um))), int(np.argmin(abs(res.z - 0.1 * um))), int(np.argmin(abs(res.x - 10 * um)))
    shift = res.arrays["displacement"][ix, iy, iz, 1]
    assert shift > 0.02 * um
    assert abs((centre(moved) - centre(n)) / shift - 1) < 0.1
    with pytest.raises(ValueError, match="no material"):
        am.optics.index_grid(res, {"gold": 0.5}, 0.1 * um)


@pytest.mark.skipif(not hasattr(signal, "SIGPIPE"), reason="no SIGPIPE on this platform")
def test_the_command_stops_quietly_when_its_reader_does():
    """`atomsim --help | head` used to end with a Rust panic and a Python
    traceback: Python ignores SIGPIPE, so the write into the closed pipe
    failed instead of ending the program. The reader here is gone before the
    command writes anything."""
    p = subprocess.Popen([sys.executable, "-m", "atomsim", "--help"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p.stdout.close()
    err = p.stderr.read().decode(errors="replace")
    p.wait(timeout=120)
    assert "Traceback" not in err and "panicked" not in err, err
    assert p.returncode in (0, -signal.SIGPIPE), (p.returncode, err)
