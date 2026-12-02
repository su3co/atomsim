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
