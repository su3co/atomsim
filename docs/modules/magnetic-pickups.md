# Search coil and resonant magnetic pickup

## Inductive rod

Run `python examples/search_coil.py --device cpu`. Kang et al. give a 200 × 6.35 mm annealed Ni-alloy rod, upper permeability of 400,000, five 2,400-turn sections, 150 mm coil length, 8.5/12 mm inner/outer diameters and 0.127 mm copper. The model uses the upper permeability, a 4 × 4 × 51 brick grid and 60 winding packs at the mean radius. The finite rod gives a volume-mean apparent permeability of 269 and an effective winding area of 115.2 m²-turn. The actual wire geometry gives 526 Ω versus the measured 534 Ω. The biased winding matrix gives 10.38 H with the rod. The air-coil inductance of 96 mH and its measured 23.7 kHz resonance independently give 470 pF. Reusing this capacitance with the rod predicts an unloaded resonance of 2.28 kHz versus 2.60 kHz measured (−12.3%). [Kang et al. (2024), Tables 2, 3 and 6](https://doi.org/10.5140/JASS.2024.41.3.139).

The voltage amplifier sees a 2.4 kΩ damping resistor in parallel with the self-capacitance. The study uses the full complex RLC transfer, winding and load Johnson noise and uncorrelated input voltage and current noise. Its output is the complex input voltage per tesla and field noise. The frequency-independent 1.1 nV/√Hz and 1.7 pA/√Hz are representative OPA211 values. Low-frequency excess amplifier noise and the core's complex permeability are outside this budget. [TI OPA211 data sheet](https://www.ti.com/lit/ds/symlink/opa211.pdf).

| Frequency | Predicted pT/√Hz | Measured pT/√Hz |
|---:|---:|---:|
| 10 Hz | 0.5722 | 0.20 |
| 100 Hz | 0.2869 | 0.014 |
| 500 Hz | 0.2827 | 0.013 |
| 1 kHz | 0.2826 | 0.014 |
| 10 kHz | 0.2826 | 0.015 |
| 20 kHz | 0.2826 | 0.019 |

At 1 kHz the design estimate is **20.2 times the reported noise**. Substituting measured resistance or halving capacitance changes less than 0.001 pT/√Hz. Removing the damping resistor reduces the prediction to 0.153 pT/√Hz. The rod's frequency-dependent response and the actual preamplifier input current noise remain material uncertainties. No parameter was fitted to the noise data.

## Resonant beam

Run `python examples/resonant_magnetometer.py --device cpu`. An optional `lorentz` block in `am.rom` gives the oriented current path, unit field direction, AC current amplitude, Q, temperature and the moving, positive and negative pickup terminal indices. The package evaluates ∫φᵢ·(dℓ × B̂) for each mass-normalized mode, splitting the path at cell faces and integrating the trilinear interpolant with two Gauss points per interval. It sums the complex modal responses with the existing differential capacitance derivatives. The one-sided Brownian limit follows by summing independent modal force noise powers 4kBTωᵢ/Q at the readout. Results are evaluated at each retained mode's frequency. One validation integrates a linearly varying test mode exactly.

Thompson and Horsley report 1120 µm central beam length, 870 µm effective current length including the return flexures, 300 µm end guides, 6 µm beam width, 6.8 µg moving mass, 32 capacitors per side, 400 µm overlap and 10 µm gaps. Their measured Q of 48.8 and inferred 17.2 pF parasitic are inputs. The approximation uses a 10 µm Si shuttle with the reported mass and four equivalent straight guides. Two 300 µm guided springs in series have the bending compliance of a 378 µm guide. The field solution for one plate pair is repeated 32 times, without the real array's inter-pair shielding. The 2.6 mA number is interpreted as peak current. The high-bias calculation uses a 12.5 V electrode difference assuming the doubled mover bias retains its original negative polarity. Output is one low-frequency modulation sideband, in RMS volts per peak tesla. [Thompson and Horsley (2009), Table I and sections III.A–D](https://warwick.ac.uk/fac/sci/eng/research/grouplist/sensorsanddevices/mbl/database/ieeesensors09/PDFs/Papers/227_6028.pdf).

| Quantity | Equivalent folded guides | Source |
|---|---:|---:|
| In-plane resonance | 8883 Hz | 8468 Hz measured (+4.90%) |
| Capacitance per side | 226 fF | 150 fF nominal (+50.8%) |
| Sideband voltage at 1.3 mA | 15.27 mV/T | 9.68 mV/T measured (+57.7%) |
| Sideband voltage at 2.6 mA | 50.90 mV/T | 31.4 mV/T measured (+62.1%) |
| Brownian field at 2.6 mA | 157.7 nT/√Hz | authors' estimate 155 nT/√Hz (+1.75%) |

Using 300 µm straight guides changes resonance to 12.62 kHz, the high-current output to 25.26 mV/T and Brownian field to 187.8 nT/√Hz. The sideband comparison also depends on the amplitude convention, carrier detuning, bias, buffer gain and capacitive feedthrough. The source reports a measured electrical noise floor as well as its calculated Brownian limit.
