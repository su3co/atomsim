"""From a field solution to a circuit: a resonator in a ladder filter.

The thin-film resonator of `fbar.py` is solved in atomsim; its equivalent
circuit goes into electronsim as a SPICE subcircuit. First the circuit alone
is checked against the field solution (series and parallel resonance), then
three resonators form a ladder filter stage and its passband is swept.

    python examples/resonator_circuit.py        (needs electronsim)
"""

import numpy as np

import atomsim as am
import fbar
from _common import device, table


def run(device="auto"):
    import electronsim as es

    (freqs, y, fit, _), _ = fbar.run(device)
    area = (100e-6) ** 2 / fbar.A**2
    series = am.circuits.bvd_netlist("res_s", fit["rm"] / area, fit["lm"] / area, fit["cm"] * area, fit["c0"] * area)
    # the shunt resonator is mass-loaded to sit lower: its parallel resonance
    # at the series resonance of the series resonators
    shift = (fit["fs"] / fit["fp"]) ** 2
    shunt = am.circuits.bvd_netlist("res_p", fit["rm"] / area, fit["lm"] / area / shift, fit["cm"] * area, fit["c0"] * area)

    # 1. one resonator driven by a current source: its impedance
    one = es.Circuit(series + "\nI1 0 a ac 1\nX1 a 0 res_s\nRb a 0 1g\n")
    ac = one.ac("lin", 2001, freqs[0], freqs[-1])
    z = np.abs(ac["v(a)"])
    fs_ckt, fp_ckt = ac.frequency[np.argmin(z)], ac.frequency[np.argmax(z)]

    # 2. a ladder stage between 50 ohm terminations
    ladder = es.Circuit(
        series + "\n" + shunt + """
Vin in 0 ac 2
Rs in a 50
X1 a b res_s
X2 b 0 res_p
X3 b c res_s
Rl c 0 50
Rb1 a 0 1g
Rb2 b 0 1g
"""
    )
    sweep = ladder.ac("lin", 1201, 0.93 * fit["fs"], 1.07 * fit["fp"])
    s21 = np.abs(sweep["v(c)"])                      # 2 V source into matched loads: |v(c)| is |S21|
    loss = -20 * np.log10(s21.max())
    passband = sweep.frequency[s21 > s21.max() / np.sqrt(2)]
    rows = [
        ("series resonance: circuit (field solution as reference)", fs_ckt, fit["fs"], "Hz"),
        ("parallel resonance: circuit (field solution as reference)", fp_ckt, fit["fp"], "Hz"),
        ("ladder stage: insertion loss at the peak", loss, None, "dB"),
        ("ladder stage: 3 dB bandwidth", passband[-1] - passband[0], None, "Hz"),
        ("ladder stage: centre of the passband", 0.5 * (passband[0] + passband[-1]), None, "Hz"),
    ]
    return (sweep.frequency, s21), rows


if __name__ == "__main__":
    _, rows = run(device())
    table("AlN resonators in a ladder filter stage (atomsim -> electronsim)", rows)
