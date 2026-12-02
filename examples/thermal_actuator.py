"""An electro-thermal actuator (hot arm / cold arm).

Two polysilicon arms joined at the tip and anchored at their pads: a thin
hot arm and a wide cold arm with a thin flexure. A voltage across the pads
drives a current through both; the thin arm heats and expands more, which
bends the tip towards the cold arm. Current flow, Joule heat, temperature
and thermal expansion are solved in sequence.

    python examples/thermal_actuator.py
"""

import atomsim as am
from _common import device, table

LEN, T = 200e-6, 2e-6          # arm length, layer thickness
HOT, COLD, FLEX, GAP = 2e-6, 14e-6, 2e-6, 2e-6
L_FLEX, PAD = 40e-6, 20e-6


def model():
    poly = am.materials.library("polysilicon", conductivity=5e4)
    m = am.Model(cell=[4e-6, 1e-6, 2e-6])
    y_cold = HOT + GAP
    # pads (anchored), arms and the link at the tip
    m.add(am.Box([-PAD, -6e-6, 0], [0, HOT, T]), poly)                                # hot pad
    m.add(am.Box([-PAD, y_cold, 0], [0, y_cold + COLD + 6e-6, T]), poly)              # cold pad
    m.add(am.Box([0, 0, 0], [LEN, HOT, T]), poly)                                     # hot arm
    m.add(am.Box([0, y_cold, 0], [L_FLEX, y_cold + FLEX, T]), poly)                   # flexure
    m.add(am.Box([L_FLEX, y_cold, 0], [LEN, y_cold + COLD, T]), poly)                 # cold arm
    m.add(am.Box([LEN - 4e-6, 0, 0], [LEN, y_cold + COLD, T]), poly)                  # link
    return m


def run(device="auto", volts=3.0):
    m = model()
    y_cold = HOT + GAP
    hot_pad = am.where(x=(-PAD, -PAD / 2), y=(-6e-6, HOT))
    cold_pad = am.where(x=(-PAD, -PAD / 2), y=(y_cold, y_cold + COLD + 6e-6))
    terminals = [am.Terminal("hot", hot_pad, volts), am.Terminal("cold", cold_pad, 0.0)]
    # the pads sit on the substrate: they stay at ambient temperature and do
    # not move. The arms lose heat to the substrate through the 2 um of air
    # under them: a film coefficient k_air / gap on their undersides.
    bcs = [
        {"type": "temperature", "region": am.where(x=(-PAD, 0)), "value": 0.0},
        {"type": "convection", "region": am.where(x=(0, LEN), z=0), "face": "z-", "h": 0.0257 / 2e-6, "ambient": 0.0},
    ]
    res = am.joule(m, terminals, bcs, fixed=[am.Fixed(am.where(x=(-PAD, 0)))], device=device)
    tip = res.at("displacement", [LEN, HOT / 2, T / 2])
    # resistance of the two arms in series (the link and the pads neglected)
    sigma = 5e4
    r_est = (LEN / HOT + L_FLEX / FLEX + (LEN - L_FLEX) / COLD) / (sigma * T)
    rows = [
        ("resistance (series estimate as reference)", res.resistance, r_est, "ohm"),
        ("current", max(abs(c) for c in res.currents), None, "A"),
        ("power", res.power, None, "W"),
        ("peak temperature rise", res.max_temperature, None, "K"),
        ("tip deflection towards the cold arm", tip[1], None, "m"),
        ("peak von Mises stress", res.max_von_mises, None, "Pa"),
    ]
    return res, rows


if __name__ == "__main__":
    res, rows = run(device())
    table("polysilicon thermal actuator at 3 V", rows)
