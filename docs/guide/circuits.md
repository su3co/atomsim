# Circuits and RF

A MEMS device ends in a circuit: a resonator sits in an oscillator, a switch
on a transmission line, a sensor in front of an amplifier. atomsim hands the
device to a circuit simulator as an equivalent circuit.

## Equivalent circuit of a resonator

One mode of a resonator, seen from one electrode, is a series R-L-C branch in
parallel with the static capacitance (Butterworth-Van Dyke).

For an electrostatic resonator, `am.bias(..., motional=(mode, terminal), q=Q)`
computes the branch at a bias voltage from the field solution: the
transduction factor is the bias times the change of capacitance along the
mode, and with a mode of unit modal mass
`Lm = 1 / eta^2`, `Cm = eta^2 / omega^2`, `Rm = omega / (Q eta^2)`, where
`omega` includes the softening by the field.

For a piezoelectric resonator, `am.circuits.bvd_fit(freqs, admittance)` fits
the branch to the admittance curve of `am.piezo_admittance`.

```python
fit = am.circuits.bvd_fit(freqs, y)
print(am.circuits.bvd_netlist("fbar", fit["rm"], fit["lm"], fit["cm"], fit["c0"]))
```

```text
.subckt fbar p n
C0 p n 8.441195506e-13
Rm p x1 5.231126044e-01
Lm x1 x2 3.581001454e-08
Cm x2 n 5.798556840e-14
.ends fbar
```

The subcircuit is plain SPICE.
[electronsim](https://developer.su3labs.com/electronsim/) reads it. The
example `resonator_circuit.py` runs the whole chain: the field solution, the
fit, and a circuit simulation of three such resonators as one stage of a
ladder filter, whose passband is 178 MHz wide at 3.5 GHz with 0.13 dB of
insertion loss. The circuit's series and parallel resonances are those of the
field solution to four digits.

## A whole device: the reduced-order model

`am.circuits.rom_netlist(rom, name, q=..., modes=...)` writes the result of
`am.rom` ([studies](studies.md#reduced-order-model)) as one subcircuit: every
kept mode, every terminal, and the rotation and acceleration of the chip.
`rom` is the result, or the `meta.json` that `atomsim run` wrote for a study
of type `rom` (its path or its folder), so the circuit model can be written
long after the field simulation, or on another machine.

| Pin | Meaning |
|---|---|
| `t_<name>` | one per terminal, in the order of the study |
| `wx wy wz` | rotation rate of the chip: 1 V is 1 rad/s (with `rate=True`, the default) |
| `ax ay az` | acceleration of the chip: 1 V is 1 m/s^2 (with `acceleration=True`) |

The quality factor of each mode is a parameter of the subcircuit, `q0`,
`q1`, ... (named by the mode's index), with the values given to
`rom_netlist` as defaults: `X1 ... gyro q0=5000 q1=5000` changes them for one
instance, for example for another package pressure.

Inside, each mode is a loop whose current is the modal velocity and whose
voltages are modal forces: 1 H (unit modal mass), a capacitor `1 / lambda`
(the stiffness) and a resistor `omega / Q` (the damping, whose thermal noise
is the Brownian force). A formula source drives the loop with

```text
force_i = 1/2 sum_kl V_k V_l (dC_kl/dq_i + q_i d2C_kl/dq_i^2)
        + 2 sum_j (W . g_ij) dq_j/dt  -  a . participation_i
```

and each terminal carries the charge `Q_k = sum_l C_kl(q) V_l`, with the
capacitance matrix to second order in the modal coordinates. The model is
therefore nonlinear in the voltages: the bias is applied in the circuit, and
the motional currents, the softening of a mode by its bias, the force at
twice the frequency of an unbiased electrode and the Coriolis coupling all
follow from the same two formulas. It holds for motions that are small
against the gaps (the capacitance is a quadratic in `q`, so it does not
reach pull-in) and for the modes that were kept.

The subcircuit uses formula sources (`B` elements, with `Q = ...` for the
charges), which [electronsim](https://developer.su3labs.com/electronsim/)
reads. A bench for a gyroscope with terminals `mass, anchor, dp, dn, sp, sn`:

```text
Vb tm 0 dc 10                    ; bias of the proof mass
Vd dp 0 ac 0.05                  ; drive, with the opposite phase on the other electrode
Ed dn 0 dp 0 -1
Ep op 0 0 sp 1e6                 ; a charge amplifier on a sense electrode
Cp op sp 0.2p
Rp op sp 1g
Vw wz 0 dc 1                     ; the chip turns at 1 rad/s about z
X1 tm tm dp dn sp sn 0 0 wz gyro
```

The example `gyroscope.py` builds such a device, checks the model against
closed forms and runs this bench ([examples](examples.md#gyroscope)).

## RF structures

The electromagnetic side of an RF MEMS device (the line a switch sits on, the
antenna a resonator filters) is [lightsim](https://developer.su3labs.com/lightsim/)'s
field: it solves Maxwell's equations on the same kind of layered layout.
atomsim supplies what moves: the pull-in voltage and the up- and down-state
capacitance of a switch, the equivalent circuit of a resonator. For a switch
that is small against the wavelength the lumped model is already useful:
`am.circuits.shunt_s21(capacitance, freqs, z0=50)` gives the transmission of
a line with the switch across it, and the example `rf_switch.py` reports
0.56 dB of insertion loss and 31.5 dB of isolation at 30 GHz that way.
The two solvers also share a description of the layout: the structures
of a lightsim simulation are read as a model, and a deformed structure
goes back as an index grid ([structures and light](light.md)).

## A circuit at package pressure and temperature

A ROM with a loss budget supplies its modal quality factors to
`rom_netlist`. Set `pressure` and `tdev` on the SPICE instance to sweep
pressure in pascals and temperature in kelvin. The modal loop contributes
thermal force noise in the noise spectrum and in a seeded noise transient.
[Loss projection, noise equations and supported electronsim versions](../modules/resonator-losses.md).
