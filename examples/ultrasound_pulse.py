"""An elastic pulse through a silicon block, in the time domain.

A short force pulse on one face of a block of single-crystal silicon sends a
longitudinal wave along <100>; probes on the axis time its arrival. The
speed is compared with `sqrt(c11 / rho)`. This is the explicit solver: the
same run on a GPU advances hundreds of millions of nodes per second.

    python examples/ultrasound_pulse.py --device cuda:0
"""

import math

import numpy as np

import atomsim as am
from _common import device, table

LX, LY, H = 240e-6, 60e-6, 2e-6


def run(device="auto", h=H):
    model = am.Model(cell=h)
    model.add(am.Box([0, 0, 0], [LX, LY, LY]), "silicon")
    si = am.materials.library("silicon")
    c_long = math.sqrt(si["stiffness"][0][0] / si["density"])
    f0 = c_long / (16 * h)                       # sixteen cells per wavelength
    # plane wave along x: the side faces slide (no lateral motion at them)
    fixed = [am.Fixed(am.where(y=0), "y"), am.Fixed(am.where(y=LY), "y"), am.Fixed(am.where(z=0), "z"), am.Fixed(am.where(z=LY), "z")]
    probes = {"a": am.where(x=60e-6, y=(20e-6, 40e-6), z=(20e-6, 40e-6)), "b": am.where(x=180e-6, y=(20e-6, 40e-6), z=(20e-6, 40e-6))}
    res = am.transient(model, fixed, [am.Pressure(am.where(x=0), "x-", 1e6)], {"type": "ricker", "freq": f0}, duration=1.2 * LX / c_long, probes=probes, device=device)
    t = res.time
    # arrival: the peak of the pulse at each probe
    ta = t[np.argmax(np.abs(np.gradient(res.probe_a[:, 0])))]
    tb = t[np.argmax(np.abs(np.gradient(res.probe_b[:, 0])))]
    speed = 120e-6 / (tb - ta)
    rows = [
        ("longitudinal wave speed along <100>", speed, c_long, "m/s"),
        ("time steps", res.steps, None, ""),
        ("degrees of freedom", 3 * res.displacement[..., 0].size, None, ""),
        ("node updates per second", res.entries_per_second / 3, None, "1/s"),
    ]
    return res, rows


if __name__ == "__main__":
    dev = device()
    res, rows = run(dev)
    table(f"silicon block 240 x 60 x 60 um, 2 um cells, on {res.device}", rows)
