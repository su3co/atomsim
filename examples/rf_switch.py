"""An RF MEMS capacitive shunt switch.

A gold bridge, clamped at both ends, over the signal line of a transmission
line that carries a thin nitride layer. A voltage on the line pulls the
bridge down onto the nitride: the capacitance to ground jumps and shorts the
RF signal. The script finds the pull-in voltage, the up-state capacitance
from the field solution, and the insertion loss and isolation at 30 GHz from
the capacitance ratio.

    python examples/rf_switch.py
"""

import math

import numpy as np

import atomsim as am
from _common import device, table

EPS0 = 8.8541878128e-12
L, W, T = 300e-6, 80e-6, 1e-6           # bridge
GAP, T_NIT, T_LINE = 3e-6, 0.2e-6, 0.5e-6


def setup():
    air = 20e-6
    z_top = T_NIT + GAP                 # underside of the bridge; z = 0 is the top of the line
    model = am.Model(cell=1e-6)
    model.add(am.Box([0, -air, -T_LINE], [L, W + air, 0.0]), "gold")                      # signal line
    model.add(am.Box([0, -air, 0.0], [L, W + air, T_NIT]), "si3n4")                       # dielectric
    bridge = am.materials.library("gold").copy(name="bridge")
    model.add(am.Box([0, 0, z_top], [L, W, z_top + T]), bridge)
    model.set_grid(
        np.linspace(0, L, 31),
        np.concatenate([[-air, -air / 2], np.linspace(0, W, 5), [W + air / 2, W + air]]),
        np.concatenate([[-T_LINE, 0.0, T_NIT], T_NIT + GAP * np.arange(1, 6) / 5, [z_top + T / 2, z_top + T, z_top + T + 2e-6, z_top + T + 4e-6]]),
    )
    line = am.where(z=(-T_LINE, 0.0))
    fixed = [am.Fixed(line), am.Fixed(am.where(z=(0.0, T_NIT))), am.Fixed(am.where(x=0, material="bridge")), am.Fixed(am.where(x=L, material="bridge"))]
    terminals = [am.Terminal("line", line, 1.0), am.Terminal("bridge", am.where(material="bridge"), 0.0)]
    return model, fixed, terminals


def run(device="auto"):
    model, fixed, terminals = setup()
    es = am.electrostatics(model, terminals, device=device)
    c_up = es.capacitance[1][1]
    p = am.pull_in(model, fixed, terminals, travel=0.75 * GAP, steps=30, control=am.where(x=L / 2, material="bridge"), device=device)
    # closed-form estimate for a clamped-clamped beam (Osterberg and Senturia), plate modulus
    gold = am.materials.library("gold")
    c11, c12 = gold["stiffness"][0][0], gold["stiffness"][0][1]
    young = (c11 - c12) * (c11 + 2 * c12) / (c11 + c12)
    nu = c12 / (c11 + c12)
    g_eff = GAP + T_NIT / 7.5
    v_est = math.sqrt(11.7 * young / (1 - nu**2) * T**3 * g_eff**3 / (EPS0 * L**4 * (1 + 0.42 * g_eff / W)))
    # down state: the bridge lies on the nitride over the line
    c_down = 7.5 * EPS0 * L * W / T_NIT
    f = 30e9
    s_up, s_down = (am.circuits.shunt_s21(c, [f])[0] for c in (c_up, c_down))
    rows = [
        ("pull-in voltage (closed-form estimate as reference)", p.voltage_factor, v_est, "V"),
        ("centre travel at pull-in / gap", p.displacement / GAP, None, ""),
        ("up-state capacitance (parallel plates as reference)", c_up, EPS0 * L * W / g_eff, "F"),
        ("down-state capacitance (bridge on the nitride)", c_down, None, "F"),
        ("capacitance ratio", c_down / c_up, None, ""),
        ("insertion loss at 30 GHz, up", -20 * math.log10(abs(s_up)), None, "dB"),
        ("isolation at 30 GHz, down", -20 * math.log10(abs(s_down)), None, "dB"),
    ]
    return p, rows


if __name__ == "__main__":
    p, rows = run(device())
    table("RF MEMS capacitive switch: 300 x 80 x 1 um gold bridge, 3 um gap", rows)
