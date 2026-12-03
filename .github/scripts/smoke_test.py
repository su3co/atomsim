"""Smoke test of an installed atomsim wheel: import, devices, a small study
of each main kind on the CPU.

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
print("smoke test passed")
