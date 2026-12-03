# Examples

Ten scripts in `examples/`. Each prints its results next to a closed-form
value where there is one; the test suite runs all of them. The numbers below
are the output of the scripts on a CPU.

## Cantilever resonator

`cantilever_resonator.py`: modes and quality factors of a 200 x 10 x 2 um
polysilicon cantilever 2 um above the substrate.

| Quantity | atomsim | Reference |
|---|---|---|
| Mode 1 | 67 073 Hz | 67 076 Hz (Euler-Bernoulli) |
| Mode 2 | 420 330 Hz | 420 360 Hz |
| Thermoelastic Q, mode 1 | 6.47e5 | 6.22e5 (Lifshitz-Roukes), 8 elements through the thickness |
| Squeeze-film Q, mode 1 | 14.6 | |

In air, the film under the beam decides the quality factor.

## Pressure sensor

`pressure_sensor.py`: a clamped 400 x 400 x 8 um silicon diaphragm under
20 kPa, and its capacitance over an electrode 2 um below.

| Quantity | atomsim | Reference |
|---|---|---|
| Centre deflection | 82.6 nm | 82.0 nm (thin-plate theory) |
| Surface stress 2.5 um from the edge centre | 14.7 MPa | 15.4 MPa at the edge itself |
| Capacitance at 0, 10, 20, 40 kPa | 708.3, 712.8, 717.3, 726.8 fF | 708.3 fF at rest (parallel plates) |

## Comb drive

`comb_drive.py`: five moving fingers between six fixed ones, 2 um gaps, 10 um
thick. The capacitance at two overlaps gives the drive force.

| Quantity | atomsim | Parallel-plate estimate |
|---|---|---|
| dC/dx | 0.559 fF/um | 0.443 fF/um |
| Force at 50 V | 0.70 uN | 0.55 uN |

The field solution is 26 % above the estimate: the fringing fields above and
below the fingers, which the estimate leaves out.

## Thin-film bulk acoustic resonator

`fbar.py`: 1 um of aluminium nitride between 100 nm molybdenum electrodes,
in its thickness mode.

| Quantity | atomsim | Reference |
|---|---|---|
| Bare film resonance | 5.5395 GHz | 5.5391 GHz (one-dimensional theory) |
| Bare film anti-resonance | 5.6996 GHz | 5.6993 GHz |
| Bare film coupling | 5.542 % | 5.541 % |
| With electrodes: series, parallel resonance | 3.4927, 3.6106 GHz | |
| With electrodes: coupling | 6.43 % | |
| Q from the admittance | 1502 | 1500 (the material loss) |

The script ends with the equivalent circuit of a 100 x 100 um resonator
([circuits](circuits.md)).

## Thermal actuator

`thermal_actuator.py`: a hot arm and a cold arm of polysilicon joined at the
tip, 3 V across the pads, heat lost to the substrate through 2 um of air.

| Quantity | atomsim | Reference |
|---|---|---|
| Resistance | 1353 ohm | 1314 ohm (the arms in series) |
| Power | 6.65 mW | |
| Peak temperature rise | 530 K | |
| Tip deflection | 5.47 um | |

![Temperature on the deformed actuator](../img/thermal_actuator.png)

## Pull-in of a cantilever

`pull_in_beam.py`: a 150 x 20 x 2 um cantilever over a ground plane, 2 um
gap.

| Quantity | atomsim | Reference |
|---|---|---|
| Pull-in voltage | 23.6 V | 25.4 V (closed-form estimate of Osterberg and Senturia) |
| Tip travel at pull-in | 0.46 of the gap | |

The closed form is itself an approximation fitted to simulations; the two
differ by 7 %. The exact one-dimensional case (a plate on a spring) is in
the [validation record](../validation.md) at 0.002 %.

## RF MEMS capacitive switch

`rf_switch.py`: a 300 x 80 x 1 um gold bridge, clamped at both ends, 3 um
above a signal line that carries 0.2 um of nitride.

| Quantity | atomsim | Reference |
|---|---|---|
| Pull-in voltage | 20.3 V | 20.9 V (closed-form estimate for a clamped-clamped beam) |
| Centre travel at pull-in | 0.42 of the gap | |
| Up-state capacitance | 78.8 fF | 70.2 fF (parallel plates, no fringing) |
| Down-state capacitance | 7.97 pF | bridge on the nitride: `eps A / t` |
| Insertion loss at 30 GHz, up | 0.56 dB | |
| Isolation at 30 GHz, down | 31.5 dB | |

The RF figures come from the capacitances on a 50 ohm line
(`am.circuits.shunt_s21`). The down state is the bridge lying flat on the
dielectric: contact is not simulated.

## Accelerometer

`accelerometer.py`: a 300 um proof mass on four 200 x 4 um beams, 20 um
thick, given as layout polygons.

| Quantity | atomsim | Reference |
|---|---|---|
| Displacement per g | 0.396 nm | 0.380 nm (four guided beams) |
| Sense-mode frequency | 25 116 Hz | 25 564 Hz |

The model is 4 % softer than the formula, which takes the ends of the beams
as rigidly held.

## Gyroscope

`gyroscope.py`: a vibratory rate gyroscope. A 300 um silicon proof mass,
25 um thick, hangs on four L-shaped springs (120 x 3 um beams), so that it
moves along x (the drive mode) and along y (the sense mode, made 4.7 %
higher by 2 % wider beams). Electrodes face its four sides across 2 um gaps.
`am.rom` reduces it to two modes; the mesh has 8 um cells.

| Quantity | atomsim | Reference |
|---|---|---|
| Drive mode, sense mode | 24 905 Hz, 26 075 Hz | |
| Moving mass | 5.30 ng | 5.24 ng (the plate alone) |
| Angular gain | 0.995 | 1 (two translations of one rigid mass) |
| Capacitance of a drive electrode | 34.6 fF | 26.6 fF (parallel plates, no fringing field) |
| Its slope dC/dx | 15.1 nF/m | 13.3 nF/m (parallel plates) |
| Its curvature d2C/dx2 | 0.0146 F/m2 | 0.0133 F/m2 (parallel plates) |

The angular gain is below one because the springs move too and the mass
turns slightly. The capacitance values lie above the parallel-plate ones by
the fringing fields. With 5 um cells the frequencies change by 0.4 % and the
capacitance values by 2.5 %.

The model then goes to
[electronsim](https://developer.su3labs.com/electronsim/) as a subcircuit
(if it is installed): 10 V on the proof mass, 50 mV of drive on each drive
electrode, a charge amplifier with 0.2 pF on each sense electrode, quality
factors of 1000.

| Quantity | Circuit in electronsim | From the model's numbers |
|---|---|---|
| Drive resonance at 10 V bias | 24 764 Hz | 24 764 Hz (the mode softened by the field) |
| Drive amplitude | 0.117 um | |
| Scale factor | 22.86 uV per rad/s (0.399 uV per deg/s) | 22.87 uV per rad/s |
| Brownian rate noise | 0.0508 deg/s/rtHz | 0.0508 deg/s/rtHz (force noise over Coriolis force) |
| Rate noise with the 1 gigaohm feedback resistors | 0.66 deg/s/rtHz | |

![The gyroscope from above, and the output of its read-out per rotation rate over the drive frequency](../img/gyroscope.svg)

The circuit reproduces the model to 0.05 %. The last row is a result about
the read-out, not the structure: with 0.2 pF and 1 gigaohm in the feedback of
each amplifier, the resistors' noise is thirteen times the Brownian noise of
the sense mode. `python examples/gyroscope.py --netlist gyroscope.cir`
writes the subcircuit.

## MEMS phase shifter: structure, drive and light

`photonic_phase_shifter.py`: three simulators on one device. A silicon
waveguide (450 x 220 nm, in air) carries light at 1550 nm. A narrower beam
(300 nm wide, 50 um long, clamped at both ends) hangs 100 nm beside it, and
an electrode 400 nm behind the beam pulls it away from the waveguide. The gap
sets the effective index of the guided mode, so the voltage sets the phase
of the light.

atomsim gives the mechanics and the field:

| Quantity | atomsim | Reference |
|---|---|---|
| In-plane resonance of the beam | 927.0 kHz | 921.6 kHz (clamped-clamped beam) |
| Voltage at which the beam snaps onto the electrode | 5.01 V, at 45 % of the gap | |
| Deflection at mid-span at 1, 2, 3, 4, 4.5 V | 3.5, 14.5, 34.8, 70.1, 99.4 nm | |
| The same from the reduced-order model, at 2 V and at 4 V | 14.62 nm, 67.4 nm | 14.48 nm, 70.1 nm (the full solution) |

The beam travels further before it snaps in than the third of the gap of
two parallel plates, because it bends and because most of the field of so
thin a layer is a fringing field. The reduced-order model (`am.rom`, one
mode) holds the field to second order in the deflection: it is within 1 %
at 2 V and 4 % low at 4 V.

[lightsim](https://github.com/su3co/lightsim) (if it is installed) solves
the guided mode of the cross-section for a set of gaps with its
finite-element mode solver, and the deflection along the beam turns the
index into a phase:

| Quantity | Value |
|---|---|
| Effective index of the guided mode, beam at rest | 2.2424 |
| Its change with the beam 100 nm further away | -0.0091 |
| Phase shift at 1, 2, 3, 4, 4.5 V | -0.07, -0.30, -0.62, -0.99, -1.19 rad |

One beam gives 1.19 rad at 4.5 V, so a shift of pi takes three such beams
in a row (2.6 by the numbers), or a longer one.

The structure can also be handed to lightsim as it stands after the
deflection: `am.optics.index_grid` samples the cross-section at mid-span
where the voltage has moved the beam to, and lightsim's mode solver on its
own grid takes the samples as an `IndexGrid`. At 4 V the index changes by
-0.0076 that way, against -0.0080 from the finite-element mode at that gap
(the grid is 20 nm, so its absolute index is 1.5 % high; the change agrees
to 5 %).

[electronsim](https://developer.su3labs.com/electronsim/) (if it is
installed) runs the reduced-order model as a subcircuit on its driver: a
step of the electrode voltage to 3 V through 100 kilohm, with a quality
factor of 10 assumed for the beam in air.

| Quantity | Circuit in electronsim | Reference |
|---|---|---|
| Overshoot of the step | 85.3 % | 85.4 % (a resonance of quality factor 10) |
| Deflection after the step | 34.67 nm | 34.83 nm (the full solution at 3 V) |
| Time to stay within 5 % | 9.8 us | |

![The deflection of the beam at each voltage, the phase of the light against the voltage, and the step to 3 V in time](../img/phase_shifter.svg)

The beam rings for ten microseconds: in air it is the mechanics, not the
driver (whose time constant with the pad is 10 ns), that sets how fast the
phase can be switched.

## Elastic pulse

`ultrasound_pulse.py`: a pulse through 240 um of single-crystal silicon along
<100>, explicit time stepping, sixteen cells per wavelength.

| Quantity | atomsim | Reference |
|---|---|---|
| Longitudinal wave speed | 8314 m/s | 8432 m/s |
| Throughput on 128 CPU threads | 33 million node updates per second | |

![The pulse at two probes](../img/elastic_pulse.svg)

## From a field solution to a circuit

`resonator_circuit.py` (needs electronsim): the equivalent circuit of the
thin-film resonator above goes into
[electronsim](https://developer.su3labs.com/electronsim/) as a SPICE
subcircuit. Three resonators between 50 ohm terminations form one stage of a
ladder filter.

| Quantity | Circuit in electronsim | Field solution in atomsim |
|---|---|---|
| Series resonance | 3.4927 GHz | 3.4927 GHz |
| Parallel resonance | 3.6107 GHz | 3.6106 GHz |
| Ladder stage: insertion loss | 0.13 dB | |
| Ladder stage: 3 dB bandwidth | 178 MHz around 3.500 GHz | |
