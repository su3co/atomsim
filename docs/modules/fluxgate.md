# Ring-core fluxgate

`python examples/fluxgate.py --device cpu --netlist head.cir --output pickup.npz` runs the field model and the readout. The NPZ contains the last drive period for each field and the corresponding peak-voltage complex spectrum (last index real, imaginary). The SPICE file is a closed-loop magnetometer with a 5 µT field step. It runs with electronsim and its second-order Gear integrator.

Tangential saturation reverses each half-cycle. An x-directed external field shifts the time of the reversals differently around the ring. The transverse pickup flux is computed by reciprocity from the sector magnetization and the winding field. Differentiating flux produces the pickup voltage. `am.fluxgate` steps the three-winding core and resolves the field-dependent second harmonic with a complex Fourier coefficient. Its `fields` are in tesla, while the external field pins of the dynamic subcircuit are in A/m.

## Published comparison

The 2015 device has a Metglas 2714A ribbon wound around a PEEK former and a tuned pickup. Its laboratory lock-in and its microprocessor readout have different noise levels. The sensitivity comparison uses the lock-in and interprets the reported volts as RMS. The authors give the excitation voltage in RMS but do not explicitly state the output-amplitude convention. [Tanrıseven et al. (2015), *Highly Sensitive Reliable Fluxgate Magnetometer Implementation*, §III.A and Figs. 2–4](https://www.researchgate.net/publication/283725155_Highly_Sensitive_Reliable_Fluxgate_Magnetometer_Implementation).

| Quantity | Measurement | Package | Difference |
|---|---:|---:|---:|
| Tuned second harmonic slope | 241 V/T | 356.4 V/T RMS | +47.9% |
| Input noise at 1 Hz, laboratory lock-in | 463 pT/√Hz | 7.41 pT/√Hz, tuned budget | −98.4% |
| Output linearity | R² = 0.99998 over ±125 µT | −22.3% endpoint deviation at +125 µT from the local slope | Different measures of linearity |

Peak-voltage slopes are 189.6 V/T open and 504.0 V/T tuned. The worst-driven sector reaches 97.2% of Ms. The open and tuned sweeps both remain within 1% through 10 µT and exceed it at 25 µT. The tuning capacitor is chosen from the air inductance before running the circuit. Revising drive amplitude, core pinning and pickup dimensions changes the predicted slope as shown below. The noise proxy comes from another measurement with a different drive mode. The model excludes drive noise, environmental pickup and tape-stress variation. It does not reproduce the reported noise floor.

| Input | Provenance | Value or effect of variation |
|---|---|---|
| Former, ribbon, drive wire and winding | Device paper | 15/19.6 mm inner/outer diameter × 4.5 mm former, six 15 µm × 3.175 mm layers, 126 turns of 300 µm wire |
| Pickup and head | Device paper | 575 turns of 200 µm wire, 35.2 × 35.2 × 16.3 mm overall |
| Drive | Device paper, interpreted | 1.086 kHz sine, 31 mA assumed peak; interpreting it as RMS raises the open slope to 258 V/T peak |
| Pickup envelope | Estimate within published exterior | 15 mm axial span, 26 × 8 mm mean turn. Spans of 12–18 mm give 199–179 V/T; widths of 22–32 mm give 194–185 V/T peak. Heights of 6–12 mm give 203–169 V/T peak |
| Winding representation | Discretization | Five packs of 115 pickup turns, 12 angular core sectors. The separate turns' copper length sets the 21.46 Ω resistance at room temperature |
| Ms and magnetic scale | Device paper | Bs ≈ 0.57 T, relative permeability about 10⁵. Ms = Bs/μ₀ and a = Ms/(3 × 10⁵) use the low-field anhysteretic slope |
| Irreversible law | Estimate, with independent coercivity reference | k = 8 A/m, c = 0.2, α = 0. Changing k to 4–12 A/m gives 211–115 V/T; changing c to 0.05–0.4 gives 186–196 V/T. Raising α to 2 × 10⁻⁶ gives 192 V/T. These parameters are not a measured Jiles–Atherton fit of this core. [Materials 12 (2019), Table 1, commercial 2714A properties](https://www.mdpi.com/1996-1944/12/18/2908) |
| Laboratory electronics | Design assumptions | First-order amplifier gain 20, 45 MHz gain-bandwidth, 10 pF input, 160 Hz demodulator filter. The untuned compensation loop uses a 100 Ω sense resistor and a ±2.5 V current command. Rail and sense resistance set the range directly |
| Compensation winding and former | Added design inputs | 100 turns around a 34 × 16 mm mean turn, 22 mm winding length. Dilation of this winding at an assumed 47 ppm/K gives a local scale coefficient of +41.38 ppm/K with the core fixed |
| Amplifier noise | Part data, typical near carrier | 1.1 nV/√Hz and 1.7 pA/√Hz. Winding impedance converts current noise to voltage. The gain-bandwidth and input capacitance enter the circuit. [Texas Instruments, OPA211 data sheet](https://www.ti.com/lit/ds/symlink/opa211.pdf) |
| Core-noise proxy | Independent measurement, separate excitation technique | 5 pT/√Hz at 1 Hz, 2 pT/√Hz used for the white term. These are upper levels reported at 1 and 10 Hz for slit 2714A in a biased orthogonal sensor. They are input assumptions when transferred to a ring. [Sasada, evaluation of amorphous ribbons](https://www.magnetics.jp/kouenkai/2018/doc/program/14aD-11.pdf) |
| Thermal offset drift | Independent measurement, separate device | 0.17 nT/K transferred from a bias-flipped orthogonal sensor. [Coroli (2016), temperature experiment](https://dspace.cvut.cz/bitstream/handle/10467/65316/F3-BP-2016-Coroli-Iurie-Excitation_unit_for_orthogonal_fluxgate_with_dc_bias_flipping.pdf) |

## Feedback, offset and noise

The ratio of pickup response per feedback ampere to response per external tesla gives **3.642 mT/A** from the winding fields. The field step through the untuned electronsim circuit gives **0.02735 V/µT**. Its 2.5 V output limit predicts ±91.0 µT of nulling authority. The ±30 and ±60 µT circuit sweep gives **0.188% full-scale deviation**. Differentiating the cycle-averaged 5 µT step and transforming it gives a **23.0 Hz** first −3 dB crossing. These are predictions of the added readout. The file contains a transconductance drive, pickup resistance and preamplifier, cosine detector at 2f, low pass, integrator, supply-limited feedback stage and feedback sense resistor.

The untuned input-referred white terms are 4.40 pT/√Hz winding Johnson noise and 8.27 pT/√Hz amplifier noise. With the transferred core term they give 10.61 pT/√Hz at 1 Hz and 9.57 pT/√Hz in the white region. The calculation folds two white sidebands into the cosine detector. In a centered head, opposite halves cancel a 0.5% drive amplitude imbalance to numerical precision. Shifting the drive winding 0.10 mm in y and applying that imbalance gives **−22.5 nT** of offset. The core remembers a 0.5 mT shock during the first cycle; after further saturating cycles its equivalent offset is below 0.001 nT. Real magnetic domains that survive saturation are outside the uniaxial model.


## Circuit time resolution

The headline circuit values use electronsim revision `dd9ad99` and a maximum step of 1/1,024 excitation periods. Released electronsim 0.1.2 runs the same deck. At successively finer integration steps its tuned sensitivity is 280.52, 331.41 and 343.31 V/T RMS (128, 512 and 1,024 steps). The development revision gives 358.70, 356.44 and 356.39 V/T RMS. At 1,024 steps the release gives 22.79 Hz bandwidth, 0.194% nonlinearity and 7.46 pT/√Hz tuned noise. The solver and step-size spread is smaller than the disagreement with the instrument. Set `samples_per_period` on `am.circuits.fluxgate_readout` to repeat the refinement.
