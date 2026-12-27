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

A second comparison isolates the excitation field of the Tipek PCB ring. For an annulus, Ampère’s law fixes the circumferentially averaged H at each radius. Weighting by magnetic volume gives $H/I=N/[\pi(r_i+r_o)]$. The numerical winding coupling from `am.wound_ring` gives 1497.93 A/m/A for both integration contours, versus the paper’s 1450 A/m/A (+3.3%). The analytic and numerical volume means coincide to the printed precision. The slight difference from the source survives changes of via clearance. A local winding field and a volume average need not coincide. The authors describe a sensitivity plateau starting near 1.8 A peak-to-peak under pulse drive. The corresponding peak volume-mean drive field is 1.348 kA/m, or 1.305 kA/m using their quoted conversion. These values translate the observed plateau current; an independent saturation prediction would require the embedded material law. [Tipek et al. (2005), §§II and IV.A and Fig. 5](https://doi.org/10.1109/JSEN.2005.859239).

| PCB excitation input | Value | Basis |
|---|---|---|
| Winding and core | 40 linked turns, 7/10 mm inner/outer diameter, two 22 µm permalloy layers | §II. The mean applies separately to each layer |
| Current for field conversion | 1 A | §II |
| Quadrature geometry | Two contours with 0.3 and 0.8 mm clearance, numerical wire radius 10 µm | Assumed for integration. Both contours enclose the ring and give the same mean |

## Three-axis small-satellite design

`python examples/design_fluxgate.py --device cpu` sizes three independent, orthogonal single-axis heads. The requirement per axis is ±60 µT and no more than 5 pT/√Hz at 1 Hz. The three heads and their electronics together have a 350 mW bus budget at simultaneous full field and a 65 g mass budget. The boom is outside this allocation. This is a design requirement, not a specification of a flown instrument.

| Design input | Value and basis |
|---|---|
| Material | 2714A, saturation induction 0.57 T, density 7.59 g/cm³, resistivity 1.42 µΩ m. Metglas technical bulletin, p. 1 |
| Ribbon and drive frequency | Six wraps of 15 µm × 3.175 mm, operated at 1.086 kHz, adopted from Tanrıseven et al., §II |
| Magnetic law | Ms = Bs/μ₀. The DC permeability of about 10⁵ that Tanrıseven et al. report for this ribbon (§II.A) sets the assumed anhysteretic slope. The maker's bulletin gives a maximum DC permeability of 1,000,000 annealed and above 80,000 as cast. Assumed c = 0.2, α = 0 and k = 8 A/m bracketed by 4 and 12 A/m because the dynamic loop for the design core is unavailable |
| Core and windings swept | Inner radii 6, 8, 10 mm. Drive 96 or 144 turns, 18 or 36 mA peak sine. Pickup 350 or 600 turns. Compensation 60 or 120 turns. All are design choices |
| Winding construction | Assumed copper diameters 150, 120 and 180 µm in drive, pickup and compensation windings. Rectangular pickup and compensation turns are distributed across 1.4 and 2.0 inner radii. Assumed insulated pitches 140 and 210 µm set the number of layers and their mean perimeter. Copper density 8960 kg/m³ and resistivity 1.724 × 10⁻⁸ Ω m assumed at room temperature |
| Detection | Untuned pickup and cosine demodulator at twice the drive frequency. One OPA211 per axis, 1.1 nV/√Hz and 1.7 pA/√Hz at 1 kHz, assumed flat over the two sidebands; 3.6 mA typical supply current. TI electrical characteristics §§6.6–6.7 |
| Feedback | 100 Ω sense resistor at 293.15 K, ±2.5 V rails with 0.25 V headroom. Assumed 25 nV/√Hz combined driver-control and converter noise at 1 Hz across the sense resistor. Independent channels, negligible inter-axis coupling and ideal phase reference assumed |
| Bus and mass | Assumed 70% efficient switching excitation, linear compensation driver and 60 mW shared allowance for driver quiescent power, conversion and logic. Assumed 30 g for formers, mounting, PCB, harness and enclosure. Add wire and magnetic material from actual dimensions |

The package simulates each ring under ±100 nT to get its complex second-harmonic slope. Applying ±10 µA separately to the compensation winding gives B/I from the ratio of the projected responses. The design requires at least 96% of saturation in every sector. Range includes the feedback winding’s copper drop. Bus power includes drive copper, the settled ∮I dλ hysteresis loss, a classical thin-sheet eddy-current estimate from the calculated induction waveform, and supply current for compensation on all three axes. The sheet estimate uses the dominant μ₀M contribution to B. The electronics budget refers the two demodulated sidebands, winding and sense-resistor Johnson noise, and the assumed control noise to one axis. [Metglas 2714A technical bulletin](https://metglas.com/wp-content/uploads/2016/12/2714A-Technical-Bulletin.pdf). [Texas Instruments OPA211 data sheet](https://www.ti.com/lit/ds/symlink/opa211.pdf).

| Inner radius (mm) | Drive / pickup / feedback turns | Peak mA | Electronics pT/√Hz | Three-axis mW at full field | Three-axis g | Range ±µT |
|---:|---|---:|---:|---:|---:|---:|
| 6 | 96 / 350 / 60 | 36 | 7.81 | 225.1 | 37.23 | 92.3 |
| 8 | 96 / 350 / 60 | 18 | 16.69 | 245.3 | 38.35 | 76.4 |
| 8 | 96 / 350 / 60 | 36 | 4.86 | 247.1 | 38.35 | 76.6 |
| 8 | 144 / 600 / 120 | 36 | 3.47 | 186.4 | 45.27 | 143.8 |
| 10 | 96 / 350 / 60 | 36 | 3.63 | 270.2 | 39.51 | 64.9 |
| 10 | 144 / 350 / 60 | 36 | 3.16 | 271.3 | 39.75 | 65.0 |

The sweep has 48 combinations, with 17 passing on the nominal 12-sector, 256-sample grid. Candidates are ranked by total mass, then full-field power. The lightest nominal candidate gives 6.14 pT/√Hz with k = 12 A/m on the refined grid. Two other lighter candidates also miss at a pinning corner. The first that passes at all three k values has a **10 mm inner radius, 144 drive turns at 36 mA peak, 350 pickup turns and 60 feedback turns**. On 24 sectors and 512 samples per period its nominal noise is 3.147 pT/√Hz, with 3.368 and 3.237 pT/√Hz at the pinning endpoints. The predicted feedback constant is 2.963 mT/A. The 65.0 µT rail limit allows 5.0 µT beyond the requirement per polarity. Drive terminal voltage peaks at 1.54 V. The three-axis estimates are 119.4 mW at zero field, 271.3 mW at simultaneous full field and 39.75 g.

The transient closed-loop circuit gives 0.03323 V/µT, 22.75 Hz bandwidth and 0.759% full-scale nonlinearity across ±60 µT with electronsim revision a806afe. Released electronsim 0.1.2 also runs the design, yielding 22.82 Hz and 0.757% with the same sensitivity to the displayed precision. Its winding and preamplifier give 3.058 pT/√Hz. The control branch contributes 0.742 pT/√Hz. Only the modeled electronics meet the noise requirement. At nominal pinning an independent additional contribution may be at most 3.885 pT/√Hz in quadrature. Calibrate the second-harmonic slope of a wound and annealed production core at the chosen drive, then measure the shielded closed-loop field spectrum around 1 Hz alongside an independently measured electronics floor. That measurement also tests excess drive and demodulator noise and inter-axis pickup in the assembled head.
