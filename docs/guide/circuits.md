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
[electronsim](https://developer.su3labs.com/electronsim/) reads it: its
example `crystal_oscillator.py` sweeps exactly this resonator and finds the
series resonance at 3.4925 GHz and the parallel one at 3.6105 GHz, the values
of the field solution.

## RF structures

The electromagnetic side of an RF MEMS device (the line a switch sits on, the
antenna a resonator filters) is [lightsim](https://developer.su3labs.com/lightsim/)'s
field: it solves Maxwell's equations on the same kind of layered layout.
atomsim supplies what moves: the up- and down-state geometry and capacitance
of a switch from `pull_in` and `bias`, the equivalent circuit of a resonator.
A shared layout description for the two solvers is planned
([features](../features.md)); today the link is the capacitance values and
the equivalent circuit.
