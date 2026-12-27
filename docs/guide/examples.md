# Examples

Thirty-eight runnable scripts in `examples/`. Each prints its results next to a
closed-form value where there is one; the test suite exercises the solver interfaces. The
numbers below are the output of the scripts on a CPU.

Four of them are whole devices, followed from the structure to what the
device is for, and three of those move on this page: a
[loudspeaker for the ear](#mems-loudspeaker), a
[gyroscope](#gyroscope), a [scanning mirror](#scanning-micromirror), and a
[grating light valve](#grating-light-valve-structure-and-light) whose light
is simulated by lightsim.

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

`accelerometer.py --fine` solves the same layout on three grids without a
factorisation of the stiffness, by conjugate gradients with the multigrid
preconditioner (the whole study, seconds):

| Nodes | Iterations | Displacement per g | Radeon 8065S | M4 Pro (mixed precision) | CPU, 64 threads |
|---|---|---|---|---|---|
| 19 866 | 36 | 0.3956 nm | 0.1 | 0.2 | 0.3 |
| 126 990 | 35 | 0.3982 nm | 0.4 | 0.5 | 0.8 |
| 897 615 | 44 | 0.4002 nm | 2.1 | 2.7 | 3.9 |

The beams are 4 um wide and 200 um long, one to four cells across. With
the diagonal as preconditioner the first two grids take 2038 and 4413
iterations (6.7 s and 24.7 s on the CPU). The sparse direct solver takes
3.6 s and 1.6 GB on the second grid, and 657 s and 28.8 GB on the third,
for the same displacement (0.4002 nm). (On the M4 Pro, in single precision,
the three grids take 52, 39 and 46 iterations.)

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

The same circuit then runs in time (electronsim's transient analysis): the
drive is switched on, the proof mass builds up its swing, and after 45 ms
the chip starts to turn at 100 degrees per second.

| Quantity | In time | Reference |
|---|---|---|
| Drive swing 45 ms after switch-on, over its steady value | 0.961 | 0.969 (`1 - exp(-t / tau)`, `tau = 2 Q / omega` = 12.9 ms) |
| Output once the chip turns at 100 deg/s | 39.4 uV | 39.9 uV (scale factor times rate) |
| Sense swing | 26 pm | |

![The proof mass on its springs, before and after the chip turns: its centre goes back and forth, then around an ellipse](../img/gyroscope_motion.gif)

The drawing shows the drive motion 261 times larger than it is and the
sense motion 460 000 times larger: the mass swings by 0.117 um along the
drive axis and by 26 pm across it. A start-up of tens of milliseconds is
what a quality factor of 1000 costs. The run needs two hundred time steps a
period: the trapezoidal rule lengthens a period by `(omega dt)^2 / 12`, and
at forty steps a period that is two widths of this resonance, which leaves
a quarter of the swing. `python examples/gyroscope.py --animate
gyroscope.gif` writes the animated image.

## MEMS loudspeaker

`mems_speaker.py`: a piezoelectric loudspeaker for an earbud. Two flaps of
8 um silicon with 2 um of PZT on top close an opening of 2 x 1.5 mm; each is
clamped along one edge and the two meet across a slit. A voltage across the
film bends them, and the air they displace is the sound: in the closed ear
canal, a cavity of 1.24 cm3, that is a pressure.

| Quantity | atomsim | Reference |
|---|---|---|
| Test strip of the same layers: tip deflection | 4.60 um/V | 4.48 um/V (unimorph formula) |
| Test strip: first resonance | 8955 Hz | 8792 Hz (layered beam) |
| Flap: deflection of the free edge, middle and corners | 4.97 and 6.11 um/V | |
| Flap: first resonance | 9169 Hz | |
| Air displaced by the two flaps | 5.33e-3 mm3/V | |
| Capacitance of the film; current at 1 kHz and 10 V | 32.1 nF; 2.0 mA | |
| Ear canal: pressure at the eardrum per mm3 displaced, 1 kHz | 115.9 Pa | 115.9 Pa (closed tube) |
| The same at 8 kHz | 231.4 Pa | 231.4 Pa |
| Ear canal: its first resonance | 13 232 Hz | 13 200 Hz (half a wavelength) |
| Sound pressure level at the eardrum, 1 kHz, 10 V | 106.9 dB | 106.8 dB (closed volume, `rho c^2 dV / V`) |
| At 100 Hz; at 5 kHz; at the resonance of the flaps | 106.7; 112.0; 135.6 dB | |

A wide flap curls across its width as well as along its length (its free
corners move a quarter more than the middle of its edge), which no beam
formula holds; the narrow test strip is there for the comparison with theory.
Three studies make the table. `am.piezo_static` and `am.piezo_modal` give
the deflection and the resonance. `am.piezo_harmonic` gives the motion per
volt at each frequency, with a damping that makes the first mode's quality
factor 10 (an assumption: the slit and the radiated sound set it). The ear
canal is `am.acoustic_harmonic`: a box of air with rigid walls and a patch
of its near wall that moves as the flaps do. The level is flat up to a few
kilohertz, where the flaps follow the voltage and the canal is one volume,
and rises to the resonance of the flaps at 9.2 kHz. The air of the canal
pushes back on the flaps with a stiffness of about a newton per metre
against their own hundreds: that load is left out.

![Sound pressure level at the eardrum against the frequency, and a tone burst in time: voltage, free edge and pressure](../img/speaker.svg)

In time, `am.piezo_transient` puts a burst of four cycles of a 2 kHz tone,
10 V, on the film:

| Quantity | In time | Steady tone |
|---|---|---|
| Largest deflection of the free edge | 50.2 um | 52.0 um |
| Largest pressure at the eardrum | 6.46 Pa | 6.69 Pa |
| Charge moved on and off the film, peak | 0.31 uC | |

![The two flaps through the burst, their deflection drawn eight times larger, with the voltage and the pressure](../img/speaker.gif)

The burst rises and falls under a smooth window, so its peak stays 3.5 %
under that of a steady tone; after it the flaps ring at their own 9.2 kHz
(the test suite times that ringing). `python examples/mems_speaker.py
--animate speaker.gif` writes the animated image.

## Scanning micromirror

`micromirror.py`: a 400 um silicon plate, 10 um thick, on two torsion bars
(150 x 3 um) over two electrodes 12 um below. A voltage on one electrode
tilts the plate, and a reflected laser beam turns by twice the tilt.

| Quantity | atomsim | Reference |
|---|---|---|
| Torsional mode | 5904 Hz | 5739 Hz (Saint-Venant's twisted bars) |
| Next mode (the plate up and down) | 13 804 Hz | |
| Quality factor of the torsional mode, open air | 4.0 | |
| The same in a package at 1 kPa | 23.7 | |
| Pull-in voltage | 56.7 V | 57.1 V (parallel plates on the twisted bars) |
| Travel of the edge at pull-in, over the gap | 0.440 | 0.440 |
| Tilt at 20, 30, 40, 50 V | 0.092, 0.217, 0.420, 0.774 deg | 0.090, 0.213, 0.412, 0.754 deg |
| Tilt per torque, static | 1.46e7 rad/Nm | 1.55e7 rad/Nm (twisted bars) |

The bars are meshed with four cells across and six through their thickness;
the plate turns 3 % faster than the bar formula says, and is 5.5 % stiffer
in the static tilt, which is that mesh. The field solution pulls a little
harder than parallel plates do (the fringing fields at the plate's edges),
so the tilt at a given voltage is above the reference and the pull-in
voltage just below it.

The film of gas under the plate decides how the mirror can be used
(`am.SqueezeFilm` in the modal study). In open air the torsional mode has a
quality factor of 4: the plate follows a voltage without ringing, the mirror
of a beam-steering device. Packaged at a hundredth of an atmosphere it
reaches 24, and a small alternating voltage at the resonance swings it far:

| Resonant scan in the package: 20 V bias, 5 V alternating | In time | Reference |
|---|---|---|
| Swing after 38 periods | 0.959 deg | 0.966 deg (Q times the static tilt) |
| The beam sweeps | 3.83 deg | |
| Spots the sweep resolves at 633 nm | 42 | |

![The mirror from the side with a laser beam on it, and its tilt building up in time](../img/micromirror.gif)

The scan is the implicit transient study with the part of the electrostatic
pressure at the drive frequency, `eps0 V_bias v / g^2`, on the half of the
plate over the electrode, and the damping of the film as a Rayleigh term.
`python examples/micromirror.py --animate micromirror.gif` writes the
animated image.

## Grating light valve: structure and light

`grating_light_valve.py`: reflecting ribbons of silicon nitride, 3.5 um
wide, 160 nm thick and 60 um long, 0.64 um above a substrate. At rest they
form a mirror. A voltage between every second ribbon and the substrate pulls
those down; a quarter of a wavelength lower, their light is half a wave
behind their neighbours', the mirror reflection cancels, and the light
leaves in the first diffraction orders. atomsim solves the ribbon, lightsim
(if installed) the light: one period of the grating in a finite-difference
time-domain run for each deflection, at 532 nm.

| Quantity | atomsim | Reference |
|---|---|---|
| First resonance of a ribbon | 415 kHz | 421 kHz (clamped plate strip) |
| One period of it: the scale of the switching time | 2.4 us | |
| Voltage that pulls the ribbon onto the substrate | 4.90 V | 5.14 V (closed-form estimate) |
| Travel of its middle at that voltage, over the gap | 0.41 | |
| Voltage for a quarter wavelength (133 nm, 0.21 of the gap) | 4.30 V | |
| Deflection at 2, 3, 3.5, 4 V | 22, 53, 75, 107 nm | |

| Quantity | lightsim | Reference |
|---|---|---|
| Light in the mirror reflection, ribbons at rest | 0.899 | |
| The same, every second ribbon a quarter wavelength down | 0.017 | |
| Contrast of the mirror reflection | 53 | |
| Light in one first order at a quarter wavelength | 0.382 | 0.389 (scalar theory) |
| The same at a tenth of a wavelength | 0.131 | 0.135 |
| All reflected light, summed over the orders | 1.011 | 1 (nothing absorbs) |

| Together: light in the two first orders | |
|---|---|
| at 2, 3, 3.5, 4 V | 0.05, 0.26, 0.48, 0.70 |
| at 4.30 V (a quarter wavelength) | 0.76 |

![The amplitude of the light above and under the ribbons in the two states, and the share of the light in the orders against the voltage](../img/light_valve.svg)

Scalar theory treats the ribbons as two sets of mirrors with a phase step
between them and gives the first orders to 2 to 3 %. What it leaves out is
in the field: a tenth of the light at rest is not in the mirror reflection,
because the slits between the ribbons send light under them, where it
stands between ribbon and substrate before it comes back (the bright cells
under the ribbons in the figure). The quarter wavelength lies at 0.21 of
the gap, below the 0.41 at which the ribbon is pulled in, so the valve
works on the stable part of its curve, and the light follows the voltage
steeply: from a twentieth at 2 V to three quarters at 4.3 V. The ribbon here
carries no residual stress; in a product the tension of the nitride
stiffens it and raises these voltages.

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

## Thermal motion of a resonator

`python examples/resonator_noise.py --device cpu` compares the tip displacement
noise with the damped-oscillator spectrum. Integration gives 0.99999 times
the equipartition mean square. The same reduction gives the silicon beam's
frequency drift. [Model, assumptions and references](../modules/resonator-losses.md).

## Gyroscope readout and drift

`python examples/gyroscope_readout.py --device cpu --plot gyro.svg` applies a
spring-width error in the mask and measures the indicated rate with a
self-oscillating drive, charge amplifiers and synchronous detectors.
[Geometry, closed-form checks and comparison with a silicon-on-glass device](../modules/vibratory-gyroscope.md).

The [comb accelerometer](../modules/comb-accelerometer.md) runs with `python examples/accelerometer_readout.py --device cpu` and the released circuits extra.

Run `python examples/pressure_readout.py --device cpu` for the [diaphragm bridge and touch-mode capacitance](../modules/pressure-readout.md).

Run `python examples/thermopile_horizon.py --device cpu --plot horizon.svg` for the [radial thermopile and noisy horizon crossing](../modules/thermopile.md).

Run `python examples/measured_pressure_bridge.py --device cpu` to compare the [deposited nitride bridge](../modules/pressure-readout.md) with its measured pressure slope and isolate the effect of tensile stress.

Run `python examples/measured_thermopile_strip.py --device cpu` for the [vacuum strip thermopile](../modules/thermopile.md), with separate electrical and optical responsivity measurements.

Run `python examples/measured_birdbath_gyroscope.py --device cpu` with the circuits extra for the [whole-angle gyroscope](../modules/vibratory-gyroscope.md) resonance and turntable scale factor.

Run `python examples/measured_accelerometer_array.py --device cpu` for the [perforated SOI array](../modules/comb-accelerometer.md), including separate changes to the etched gaps, beam section and rotor slots.

Run `python scripts/sensor_assumptions.py` for the one-at-a-time geometry, material and readout sweeps of all four published devices.

`design_accelerometer.py` sizes a frame and checks the carrier electronics and fabrication spread for ±16 g. `design_pressure_bridge.py` exercises a one-bar temperature-compensated bridge. `spacecraft_gyro_budget.py` checks packaged gyro specifications and white rate statistics. Use `--device cpu` for each.

Run `python examples/four_detector_horizon.py --device cpu` for the [four-detector Earth sensor](../modules/earth-horizon.md), including the seasonal bias and one-second noise at three altitudes.

[Magnetic convergence](../../examples/magnetic_convergence.py) refines a high-permeability sphere and rods of two aspect ratios and doubles the exterior extent. Pass `--rods` for the finer cylinder and exterior grids used against Chen et al., or `--rings` for refinement of the finite-gap winding inductance at three permeabilities.

[Wound ring](../../examples/wound_ring.py) compares the folded nanocrystalline fit and a stable cobalt-ferrite fit, compares M270-35A with a measured DC loop, refines the field sampling, estimates tape loss and exports a transformer subcircuit.

[Fluxgate](../../examples/fluxgate.py) saves field-dependent waveforms and spectra and writes the compensated magnetometer circuit.

[AMR bridge](../../examples/amr_bridge.py) compares the KMZ 1020 A with the strip calculation and writes a switched instrumentation-amplifier netlist.

[Satellite magnetometer](../../examples/satellite_magnetometer.py) calibrates three digitized AMR axes over temperature and computes the separation required from a continuously driven torquer.

[Search coil](../../examples/search_coil.py) compares a rod's predicted resonance and noise spectrum with a measured instrument. [Resonant magnetometer](../../examples/resonant_magnetometer.py) uses the mechanical reduced model to estimate capacitive response and Brownian field noise.

[Measured ring windings](../../examples/measured_ring_windings.py) compares a fluxgate’s measured small-signal port inductances and copper resistances with its winding geometry.

[Measured search coils](../../examples/measured_search_coils.py) compares coupled windings and preamplifiers with the Solar Orbiter gain and noise curves and with the MAGIC2 laboratory noise spectrum.

[Three-axis fluxgate design](../../examples/design_fluxgate.py) sweeps ring size, excitation, sensing and feedback turns under spacecraft power, mass, range and electronics-noise requirements.
