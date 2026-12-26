"""Thermomechanical noise of a silicon resonator, from the structure through SPICE."""
import numpy as np

import atomsim as am
from _common import device, table

KB = 1.380649e-23


def resonator(device="cpu", temperature=298.15, **environment):
    # A symmetry sector of a length-extensional beam with its axis along [110].
    si = am.materials.library("si_110", tc_stiffness=[-60e-6, 0], loss_factor=0.02)
    length, width, thick, gap = 235e-6, 15e-6, 7.5e-6, 2e-6
    model = am.Model(cell=[10e-6, 3e-6, 2.5e-6])
    model.add(am.Box([0, 0, 0], [length, width, thick]), si)
    model.add(am.Box([length+gap, 0, 0], [length+2*gap, width, thick]), si.copy(name="electrode"))
    fixed = [am.Fixed(am.where(x=0), "x"), am.Fixed(am.where(y=0), "y"), am.Fixed(am.where(z=0), "z"),
             am.Fixed(am.where(material="electrode"))]
    terminals = [am.Terminal("beam", am.where(material=si.name)), am.Terminal("electrode", am.where(material="electrode"))]
    return am.rom(model, fixed, terminals, n_modes=1, device=device, temperature=temperature, **environment)


def bench(rom, **params):
    import electronsim as es
    sub = am.circuits.rom_netlist(rom, rate=False, acceleration=True)
    values = " ".join(f"{k}={v:.12g}" for k, v in params.items())
    return es.Circuit(sub + f"\nVa a 0 ac 1\nX1 0 0 a 0 0 mems {values}\n")


def spectrum(rom, temp):
    env = rom.loss_budget
    mode = env["modes"][0]
    dt = temp - env["temperature"]
    omega = 2*np.pi*rom.frequencies[0]*(1+mode["tcf"]*dt)
    damping = mode["damping"][0]*np.exp(mode["tc_damping"][0]*dt)
    freq = omega/(2*np.pi)
    ckt = bench(rom, tdev=temp)
    res = ckt.noise("v(x1.d0)", "va", "dec", 1200, freq*0.001, freq*100)
    f = res.frequency
    # At the beam tip, displacement = phi_tip * capacitor voltage / stiffness.
    tip = np.max(abs(rom.arrays["modes"][0, :, :, :, 0]))
    measured = res["onoise(x1.r0:thermal)"]*(tip/omega**2)**2
    theory = tip**2*4*KB*temp*damping / ((omega**2-(2*np.pi*f)**2)**2 + (2*np.pi*f*damping)**2)
    variance = KB*temp*tip**2/omega**2
    return np.max(abs(measured/theory-1)), np.trapezoid(measured, f)/variance


def run(device="cpu"):
    rom = resonator(device)
    err, area = spectrum(rom, 318.15)
    return rom, [("maximum relative spectral error", err, None, ""),
                 ("integrated tip variance / equipartition", area, 1, ""),
                 ("temperature coefficient at 25 C (B0.6, LE 0 degrees)", rom.loss_budget["modes"][0]["tcf"]*1e6, -27.8, "ppm/K")]


if __name__ == "__main__":
    _, rows = run(device())
    table("Silicon length-extensional resonator", rows)
