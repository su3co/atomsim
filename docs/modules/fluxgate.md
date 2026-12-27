# Ring-core fluxgate

`python examples/fluxgate.py --device cpu --netlist head.cir --output pickup.npz` writes last-cycle pickup waveforms and complex peak-voltage spectra, along with an electronsim circuit for a 5 µT feedback step. The drive reverses tangential magnetization each half-cycle. An applied field shifts the reversals around the ring. Winding reciprocity gives the linked flux, its derivative gives pickup voltage, and the complex second harmonic gives the reported slope. External fields are in tesla in the example and A/m at the subcircuit pins.

## Published sensor

Tanrıseven et al. describe a PEEK former of 15/19.6 mm inner/outer diameter and 4.5 mm height, six layers of 15 µm × 3.175 mm 2714A ribbon, a 126-turn drive of 300 µm wire and a 575-turn pickup of 200 µm wire. The complete head is 35.2 × 35.2 × 16.3 mm. The pickup is tuned by a parallel capacitor. The authors give neither the mean pickup turn and winding span nor the capacitance. They report 505 mV RMS at 1.086 kHz in the laboratory test and 31 mA without an amplitude convention in the abstract. The SR830 displays RMS, so the peak complex Fourier amplitude is divided by √2 for the voltage comparison. [Tanrıseven et al. (2015), §II.A and Figs. 2–4, the authors' uploaded text](https://www.researchgate.net/publication/283725155_Highly_Sensitive_Reliable_Fluxgate_Magnetometer_Implementation), published as [*A low cost and simple fluxgate magnetometer implementation*, SMACD 2015](https://doi.org/10.1109/SMACD.2015.7301685). [SR830 manual, signal inputs and displays](https://www.thinksrs.com/downloads/pdfs/manuals/SR830m.pdf).

| Observable | Published | Model |
|---|---:|---:|
| Local tuned slope | 241 V/T | 909.3 V/T RMS at 64 sectors, 909.0 at 128 (+277%) |
| Straight-line fit over ±125 µT | R² = 0.99998 | R² = 0.98224 for 11 uniformly spaced fields at 12 sectors |
| Tuned positive endpoint relative to the small-field slope | — | −42.1% at 125 µT |

The calculation starts with a 31 mA **peak** current, 15 mm pickup span and 26 × 8 mm mean turn. The 12-sector open slope is 813.2 V/T peak (575.0 RMS), with all sectors reaching at least 97.2% of Ms. The 12-sector tuned slope is 1,305 V/T peak (922.7 RMS). The capacitor is 935.5 nF, selected from the air pickup inductance at twice the drive frequency. The zero-field winding resistance is 21.46 Ω. The open and tuned outputs both deviate less than 1% through 10 µT and exceed 1% by 25 µT.

## Angular resolution and ring demagnetization

Sectorwise constant magnetization concentrates angular charge on flat end faces. With that representation the open slope increased from 113.6 to 636.5 V/T peak from 8 to 64 sectors. The present model interpolates between angular material states. Their differences distribute the charge along the intervening arcs. For an x-directed applied field, the tangent projection m varies sinusoidally. The local first-harmonic factor is mᵀDm/(mᵀm), where D is the computed pole matrix. The empirical thin-ring relation 1.83 A/d² gives **0.001349** for ribbon cross-section A = 0.090 × 3.175 mm² and mean diameter d = 19.69 mm. This empirical relation, a line through measured ring-core factors, compares the local tangential response around the ring. The coefficient could not be read in the primary paper. Eq. 10 of the secondary source supplies the coefficient used here. [Primdahl et al. (2002)](https://doi.org/10.1088/0957-0233/13/8/312). [De Graef and Beleggia (2006), cosine model](https://www.sciencedirect.com/science/article/pii/S0304885306001600). [Yağlıdere and Güneş (2017), *Calculation of Fluxgate Sensor Parameters*, Eqs. 10 and 12](https://www.eleco.org.tr/openconf_2017/modules/request.php?a=Accept+as+Lecture&action=view.php&file=1%2F95.pdf&id=95&module=oc_proceedings).

| Angular sectors | First-harmonic D | Open slope, V/T peak |
|---:|---:|---:|
| 8 | 0.0011559 | 810.21 |
| 12 | 0.0012128 | 813.19 |
| 16 | 0.0012345 | 813.32 |
| 24 | 0.0012507 | 813.01 |
| 32 | 0.0012565 | 812.74 |
| 48 | 0.0012608 | 812.53 |
| 64 | 0.0012624 | 812.40 |
| 96 | 0.0012635 | 812.35 |
| 128 | 0.0012639 | 812.33 |

At 128 sectors the factor is 6.3% below the empirical value. From 64 to 128 sectors the open slope changes 0.008% and the tuned slope 0.034%. Raising the 64-sector time resolution from 256 to 512 points per cycle changes the open slope from 812.40 to 812.46 V/T peak and the tuned slope from 909.55 to 909.30 V/T RMS. The example always runs this angular study. Use `--sectors` to change the resolution of the geometry trials and feedback circuit.

## Drive, pickup and material assumptions

| Trial at 12 sectors | Open slope, V/T peak |
|---|---:|
| 12 / 18 mm pickup span | 852 / 767 |
| 22 / 32 mm pickup width | 833 / 794 |
| 6 / 12 mm pickup height | 871 / 724 |
| 25 pickup packs instead of five | 809 |
| 31 mA RMS instead of peak | 840 |
| 505 mV RMS at the winding terminals, 0.461 Ω calculated copper | 982 |
| Pinning k = 4 / 12 A/m | 811 / 629 |
| Reversible fraction c = 0.05 / 0.4 | 805 / 821 |
| Molecular field coefficient α = 2 × 10⁻⁶ | 812 |
| Interpret the stated DC permeability as the initial virgin slope | 891 |

The voltage-driven trial draws 1.005 A RMS. The published voltage and current therefore cannot both describe this model's ideal source and copper winding alone. Driver impedance, current waveform and the point at which voltage was measured matter. The reference gives Bs around 0.57 T and DC relative permeability around 10⁵. We use Ms = Bs/μ₀ and a = Ms/(3 × 10⁵) for the anhysteretic slope, with assumed k = 8 A/m, c = 0.2 and α = 0. The 8 A/m coercivity used to motivate the pinning trial is a secondary table attributed to the manufacturer. The alloy bulletin supplies no coercivity. These parameters have no measured loop fit for this specimen. Angular refinement, the RMS convention and the tested pickup dimensions leave a substantial sensitivity miss. Its unique cause is unresolved. [2714A material comparison, Table 1](https://www.mdpi.com/1996-1944/12/18/2908).

## Added feedback readout and noise

The example's compensation winding has 100 turns around a 34 × 16 mm mean turn over 22 mm length. Its field constant is 3.650 mT/A. The untuned circuit uses gain 20, 45 MHz gain-bandwidth, 10 pF input, a 160 Hz detector filter, 100 Ω sense resistance and ±2.5 V output. It gives 0.02728 V/µT, ±91.25 µT nulling authority, 22.76 Hz bandwidth and 0.196% full-scale deviation across ±60 µT. Expanding the former at an assumed 47 ppm/K gives a modeled +41.6 ppm/K scale coefficient. Coroli's orthogonal wire sensor gave 0.17 nT/K on the first uncorrected run and below 0.015 nT/°C after gain correction from −17 to +54 °C. Ring offset drift remains unmeasured. A centered 0.5% drive imbalance and the residual after a 0.5 mT first-cycle shock each give less than 0.001 nT of equivalent offset. Adding 0.10 mm drive miscentring to the imbalance gives −15.55 nT. [Coroli (2016), temperature experiment](https://dspace.cvut.cz/bitstream/handle/10467/65316/F3-BP-2016-Coroli-Iurie-Excitation_unit_for_orthogonal_fluxgate_with_dc_bias_flipping.pdf).

The laboratory measurement was 0.463 nT/√Hz at 1 Hz. With the instrument's own electronics as the lock-in amplifier the paper gives 1.18 nT/√Hz and no frequency. Neither isolates the core. The 5 and 2 pT/√Hz figures previously transferred from a biased orthogonal 2714A sensor use a different excitation mode. Total input field noise for this parallel ring remains **unpredicted**. For the added design alone, the two-sideband electronics calculation gives 1.025 pT/√Hz from copper and 1.928 pT/√Hz from the assumed OPA211, 2.184 in quadrature, or 1.590 for the tuned electronics. These values exclude core, drive and environmental noise. [Sasada, orthogonal ribbon measurements](https://www.magnetics.jp/kouenkai/2018/doc/program/14aD-11.pdf). [TI OPA211 data sheet](https://www.ti.com/lit/ds/symlink/opa211.pdf).

## Independent check of the drive and pickup windings

Run `python examples/measured_ring_windings.py --device cpu`. Yağlıdere and Güneş measured the small-signal ports of a laminated permalloy ring (sensor 1). They inferred its permeability from the drive inductance. The pickup inductance provides an independent comparison. [*Calculation of Fluxgate Sensor Parameters* (2017), Tables 1–3 and Eqs. 3–8](https://www.eleco.org.tr/openconf_2017/modules/request.php?a=Accept+as+Lecture&action=view.php&file=1%2F95.pdf&id=95&module=oc_proceedings).

| Model input | Value | Location |
|---|---|---|
| Ring OD, ID, magnetic height | 12.17, 8.81, 1.20 mm | Table 1, four 0.30 mm laminations, §2 |
| Drive former OD, ID, height | 13.65, 7.70, 2.80 mm | Table 1 |
| Drive turns, wire, resistance per metre | 102, 0.20 mm, 0.5383 Ω/m | Tables 1–2 |
| Pickup former length, width, height | 15.10, 20.00, 5.00 mm | Table 1 |
| Pickup turns, wire, resistance per metre | 36, 0.40 mm, 0.1689 Ω/m | Tables 1–2 |
| Leads, relative permeability | 0.200 m per winding, 19,610 | Eqs. 3–4, Table 2 (100 Hz drive measurement) |
| Placement and constitutive model | Centered, uniformly spaced turns on the former, linear solid annulus | Fig. 2 and Eqs. 3–4 for the wire centerline. Uniform pitch and zero interlaminar spacing assumed in the absence of a winding-placement record. |

| Quantity | Measured, Table 3 | Package | Difference |
|---|---:|---:|---:|
| Drive resistance (Ω) | 0.82 | 0.786 | −4.2% |
| Pickup resistance (Ω) | 0.27 | 0.348 | +28.7% |
| Air pickup inductance (µH) | 9.1 (unit inferred) | 8.80 | −3.3% |
| Assembled pickup inductance (µH) | 18.00 | 14.58 (tangential), 16.46 (3-D) | −19.0%, −8.6% |
| Drive inductance (mH), consistency check | 15.82 (Table 2) | 15.69 | −0.84% |

Table 3 labels the air row mH. Eq. 7 with the reported geometry and nonuniformity factor yields µH, also consistent with the assembled winding. Using the printed winding resistance per metre and Eq. 4 gives 0.348 Ω, while the paper prints 0.26 Ω as its calculation. Removing the leads still gives 0.314 Ω. Increasing the annular reduction from 64 to 128 sectors changes assembled inductance by 0.001 µH. Allowing all three magnetization components in the field solver gives 16.57 and 16.46 µH at 20 and 32 cells across. The paper gives small-signal permeability and winding data but no excitation history, major loop or measured second-harmonic transfer for this head.

For the PCB ring of Tipek et al., the untuned and tuned sensitivities are separately measured, and the tuning capacitor and excitation current are specified. The paper does not give the dynamic magnetic law of the embedded core or a dimensioned pickup cross-section. Transferring that tuning capacitor to the six-wrap sensor would not identify its unknown impedance or the cause of the sensitivity gap. [Tipek et al. (2005), §§II–III](https://doi.org/10.1109/JSEN.2005.859239).
