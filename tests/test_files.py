"""Studies as files: what the command-line program and other tools exchange
with the Python package."""

import json
import shutil
import subprocess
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
