"""Smoke test of an installed atomsim wheel: import, devices, a small study
of each main kind on the CPU, and on every Vulkan or Metal device the wheel
lists a wave run and a static solution that must agree with the CPU.

    python smoke_test.py
"""

import numpy as np

import atomsim as am

print(f"atomsim {am.__version__}; devices: {am.devices()}")
um = 1e-6
# a polysilicon cantilever: first bending mode against the beam formula
model = am.Model(cell=[5 * um, 5 * um, 0.5 * um])
model.add(am.Box([0, 0, 0], [200 * um, 10 * um, 2 * um]), "polysilicon")
fixed = [am.Fixed(am.where(x=0))]
modes = am.modal(model, fixed, n_modes=2, device="cpu")
si = am.materials.library("polysilicon")
e_modulus = 1.0 / np.linalg.inv(np.asarray(si["stiffness"]))[0, 0]
f_beam = 1.8751**2 / (2 * np.pi) * 2 * um / (200 * um) ** 2 * np.sqrt(e_modulus / (12 * si["density"]))
assert abs(modes.frequencies[0] / f_beam - 1) < 0.03, (modes.frequencies[0], f_beam)
# static deflection under a tip force, against the beam formula
static = am.static(model, fixed, [am.Force(am.where(x=200 * um), [0, 0, 1e-9])], device="cpu")
inertia = 10 * um * (2 * um) ** 3 / 12
tip = 1e-9 * (200 * um) ** 3 / (3 * e_modulus * inertia)
assert abs(static.max_displacement / tip - 1) < 0.03, (static.max_displacement, tip)
# a study written as a file runs to the same result
spec = am.modal(model, fixed, n_modes=2, device="spec")
assert np.allclose(spec.run("cpu").frequencies, modes.frequencies, rtol=1e-12)
# the portable GPU backend: a tone burst travelling along the beam and the static deflection, on each device listed
load = [am.Force(am.where(x=200 * um), [0, 0, 1e-9])]
burst = {"type": "tone_burst", "freq": 20e6, "cycles": 3}
wave = am.transient(model, fixed, load, burst, steps=300, probes={"tip": am.where(x=200 * um)}, device="cpu")
# (a software Vulkan device, Mesa's llvmpipe, is slow and left out, unless SMOKE_SOFTWARE_GPU=1 asks for it:
# CI runners have no GPU, and there it is what runs the GPU kernels)
software = __import__("os").environ.get("SMOKE_SOFTWARE_GPU") == "1"
for name in am.devices()[1:]:
    dev = name.split()[0]
    if not dev.startswith(("vulkan:", "metal:")) or ("llvmpipe" in name and not software):
        continue
    on = am.transient(model, fixed, load, burst, steps=300, probes={"tip": am.where(x=200 * um)}, device=dev)
    a, b = wave.arrays["probe_tip"], on.arrays["probe_tip"]
    err = abs(a - b).max() / abs(a).max()
    # (the static solution by iteration needs double precision on a beam this thin; with "auto" a
    # device in single precision leaves it to the direct solver)
    how = "auto" if "single precision" in name else "iterative"
    still = am.static(model, fixed, load, method=how, tol=1e-9, device=dev)
    off = abs(still.max_displacement / static.max_displacement - 1)
    print(f"  {name}: wave run differs from the CPU by {err:.1e}, static deflection ({how}) by {off:.1e}")
    assert err < 1e-3 and off < 1e-6, (name, err, off)
# the command the package installs: as `python -m atomsim` and as the console script beside the interpreter
import subprocess  # noqa: E402
import sys  # noqa: E402
import sysconfig  # noqa: E402
from pathlib import Path  # noqa: E402

want = f"atomsim {am.__version__}"
out = subprocess.run([sys.executable, "-m", "atomsim", "--version"], capture_output=True, text=True, check=True).stdout.strip()
assert out == want, out
script = Path(sysconfig.get_path("scripts")) / ("atomsim" + (".exe" if sys.platform == "win32" else ""))
assert script.is_file(), f"no console script {script}"
out = subprocess.run([str(script), "--version"], capture_output=True, text=True, check=True).stdout.strip()
assert out == want, out
print(f"command: {script} says {out!r}")
print("smoke test passed")
