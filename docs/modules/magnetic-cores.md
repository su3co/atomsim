# Wound cores in time

The host core integrates local, scalar Jiles–Atherton states under either H(t) in A/m or B(t) in T. `am.magnetic_history(law, samples, flux_driven=False, device="cpu")` starts at zero magnetization. The five parameters are saturation `ms` in A/m, Langevin scale `a` in A/m, pinning scale `k` in A/m, reversible fraction `c` and molecular field coefficient `alpha`.

With He = H + αM, the anhysteretic magnetization is Ms[coth(He/a) − a/He]. The update integrates dMirr/d|He| = (Man − Mirr)/k only when the irreversible movement follows the drive. M = c Man + (1−c)Mirr. Piecewise-linear interpolation of Man can be integrated exactly over a step in He. Starting from the last state, the integrator marches in the direction of the prescribed change. It solves for the first effective field that reaches the requested H or B. On a fold the ascending source stays at its running maximum, or the descending source at its running minimum, until the next attracting branch reaches it. Localizing the turning point within the step resolves the jump. Periodic excitation trains a repeatable minor loop. The classical law has no general return-point memory rule for nested loops.

By default the arrays have one entry per prescribed sample. Set `resolve_jumps=True` to obtain `path_H` and `path_B` including the intermediate states and fixed-source jumps. `path_indices[i]` is the index of requested sample i in those arrays. Use the resolved path for loop areas and crossings. A straight line drawn between two field samples straddling a discontinuity puts the crossing somewhere in that sampling interval.

## Material comparisons

Run `python examples/wound_ring.py --device cpu` for the following results. Zhang, Zhang and Li determined the model's parameters from their static limit loop and magnetization curve. Their Table 1 gives αMs/(3a) = 1.40. The classical equations then have a fold. A separate midpoint integration of the irreversible magnetization in effective field gives 4.97798 A/m coercivity, 0.807929 T remanence and 17.73140 J/m³ area for a 20.5 A/m peak. The package gives 4.97791 A/m, 0.807927 T and 17.73117 J/m³ at 500 samples/cycle and 4.97796 A/m, 0.807929 T and 17.73138 J/m³ at 20,000. The same test exercises a stable fit and independently imposed flux cycles. [Zhang, Zhang and Li (2023), *Measurement and Simulation of Magnetic Properties of Nanocrystalline Alloys under High-Frequency Pulse Excitation*, Table 1 and Figs. 2 and 7](https://doi.org/10.3390/ma16072850).

| Zhang reference | Coercive field (A/m) | Remanence (T) | Positive tip (T) | Loss (J/m³/cycle) |
|---|---:|---:|---:|---:|
| Fig. 7, measured / simulated static loop, peak 16 A/m | ≈1.6 / 1.7 | ≈0.72 | ≈1.09 | — |
| Classical Table 1 fit at 16 A/m | 4.975 | 0.805 | 0.903 | 17.085 |
| Fig. 2, measured outer loop at 1 kHz, peak ≈20.5 A/m | ≈2.5 | ≈0.79 | ≈1.1 | 10.2 ± 0.4 |
| Classical Table 1 fit at 20.5 A/m | 4.978 | 0.808 | 0.935 | 17.731 |

We read the 5.1 A/m in §2.1 as the full separation of the two Fig. 2 intercepts. At 16 A/m the classical coercivity is 3.1 times the measured static value and the tip is 17% low. A Langevin estimate at He ≈ 34 A/m gives Man ≈ 0.85 Ms even before irreversible lag. The static discrepancy persists in the converged calculation. Varying the peak from 18 to 23 A/m gives a coercivity from 4.977 to 4.978 A/m. The published commercial field/circuit simulation does not provide enough information to identify the cause.

Pop and Caltun give fitted parameters and the loop of a cobalt ferrite sintered at 1050 °C. Table I lists a coercive field of 18,480 A/m and a remanence of 174,100 A/m beside the fitted coefficients. The paper does not say whether those two are measured or taken from the fitted curve. Agreement with them therefore checks this integrator against the authors' procedure and may not be a comparison with a measurement. The model gives 18,402 A/m and 172,103 A/m, 0.42% and 1.15% below. Fig. 1 normalizes both axes and has no field scale. The 0.76 MA/m peak field used here is our reading of the figure: the two coercive intercepts are about 36 pixels apart across a half-span of 732 pixels, good to roughly 10%. The plotted tip is about 0.90 Ms. The calculation gives 0.9585 Ms, 6.5% above it. The loop area read from the figure is about 35 kJ/m³ per cycle, also good to roughly 10%, against 37.9 kJ/m³ calculated. [Pop and Caltun (2011), *Jiles–Atherton Magnetic Hysteresis Parameters Identification*, Fig. 1 and Tables I–II](https://przyrbwn.icm.edu.pl/APP/PDF/120/a120z3p22.pdf).

## DC major loop of M270-35A steel

The Remagraph measurement and its fitted material law appear together in Rupnik, Alić and Miljavec (2022). The measured loop is the solid trace of Fig. 14. Its horizontal axis is H in A/m and its vertical axis is B in T. The comparison tests transfer of the authors' fit to the package. [*Harmonization and Validation of Jiles–Atherton Static Hysteresis Models*, §7, Table 12 and Fig. 14](https://doi.org/10.3390/en15186760).

| Input | Value | Source |
|---|---:|---|
| Saturation magnetization | 1.23 MA/m | Table 12, M270-35A |
| Langevin field scale | 21.16 A/m | Table 12 |
| Pinning field | 29.60 A/m | Table 12 |
| Mean-field coupling | 0.0000571 | Table 12 |
| Reversible fraction | 0.00001 | Table 12 |
| Peak applied field | 662.8 A/m | Mean magnitude of the two Fig. 14 tips (660.6 and 664.9 A/m) |
| Drive and sampling | Four symmetric sine cycles, 2,000 intervals per cycle | Assumed numerical path for this rate-independent DC law |

| Quantity | Measured, Fig. 14 | Predicted | Relative difference |
|---|---:|---:|---:|
| Coercive field, mean absolute B = 0 intercept (A/m) | 27.32 | 26.87 | −1.6% |
| Remanence, mean absolute H = 0 intercept (T) | 1.176 | 1.099 | −6.6% |
| Tip induction (T) | 1.490 | 1.500 | +0.65% |
| Loop integral ∮H dB (J/m³ per cycle) | 176.0 | 177.4 | +0.81% |

The measured values come from the centerline of the solid vector path, calibrated against the printed ticks. Linear interpolation locates the intercepts. Trapezoids in path order, including the short closing segment at the positive tip, give the area. Half the line width corresponds to about 3 A/m or 0.008 T. Treat the area as a figure reading accurate to about 10%. The paper's Table 13 reports its **calculated** loss, 177 J/m³, which the package reproduces (177.4). The authors note that their fitted loop for this steel departs from the measurement mainly at the knee, which lies next to the remanence. Substituting either measured field tip for the mean changes the predicted area by less than 0.02 J/m³. Refining from 1,000 to 4,000 intervals changes it by less than 0.001 J/m³. Neither accounts for the remanence difference.

## Tape and winding reduction

`am.tape_loss` takes thickness in m, resistivity in Ω m, relative incremental permeability, drive frequency in Hz and peak sinusoidal B in T. It returns δ = √[ρ/(π f μ)] and classical mean loss π² f² d² Bpk²/(6ρ). It assumes uniform B through the thickness. The example's assumed 20 µm tape has δ = 101, 31.8 and 10.1 µm at 1, 10 and 100 kHz. At 100 kHz that uniform-field loss estimate lies outside its thin-sheet regime.

`am.wound_core(model, windings, direction, drive=..., device="cpu")` projects the brick-to-brick open-space demagnetizing tensor and each winding's Biot–Savart field onto a common easy axis. Every magnetic cell carries an independent irreversible state. This separate dense transient reduction accepts up to 2,400 magnetic cells. The general static field solver uses the scalable fitted mesh. The optional drive sets either a terminal voltage with a series resistance or a prescribed current on each winding. Leaving the drive out returns the field-derived coefficients.

`am.wound_ring(ring, windings, drive=..., device="cpu")` uses an annulus in the xy plane centered at the origin with rectangular cross section. Inputs are inner and outer radius, height and the number of equal angular sectors. Each sector has one tangential material state. Tangential magnetization is interpolated linearly between sector centres. Its angular derivative distributes charge along each intervening arc. The Coulomb interaction averages the triangular angular-separation density, integrates both axial coordinates analytically and uses Gauss quadrature across the two radial coordinates. Winding fields and applied fields are projected onto the same angular basis. Equal circulating states have zero angular derivative and zero demagnetizing field. Axial, transverse and through-thickness domain structures lie outside this reduction. Resolve the angular pitch of a sparse drive winding by refining the sectors.

With F the unit-current field at each material point and D the pole matrix, H = FI + Hext − DM. Reciprocal linkage is Lair I + μ₀ Fᵀ diag(V) M plus the external flux through each turn. A uniformly driven circulating mode uses the same scalar first-crossing update. For a folded fit with coupled sectors, positive effective-field relaxation starts at the last accepted state and advances the irreversible coordinates until the static residual vanishes. The transient solves these equations simultaneously with λ(t) − λ(t−Δt) = Δt (v−Ri) for voltage-driven windings. A drive supplies increasing `time` in s, `signals` [time, winding], `resistance` (one number for voltage drive or null for current drive), a `law` (Jiles–Atherton parameters or a linear permeability) and optional `external` [time, xyz] in A/m. Voltage-driven currents initially equal zero. Output voltages use a backward difference. Reduce the time step to resolve rapid reversals.

`am.circuits.magnetic_netlist(result, law)` writes an electronsim subcircuit with pairs of winding pins followed by Hx, Hy and Hz input pins (one volt represents 1 A/m). Voltage-source current probes and capacitors differentiate effective field and flux linkage. One capacitor integrates the irreversible state at each material point. For a folded fit a second state follows the effective-field residual with a positive relaxation time, `branch_time` in seconds (default 10⁻⁹). It keeps a sector on its attracting branch until that branch ends. The voltage error is multiplied by (I + DMs/(3a))⁻¹ to reduce stiffness in the transverse modes. This leaves the equilibrium equation and the circulating mode unchanged. Reduce the time constant relative to the drive period and refine the circuit time step to test the quasistatic limit. At one cycle per second the ring test uses 1 µs and 0.2 µs and checks both current-driven loops within 0.5%. A voltage-driven test compares the current with the host winding solve at the same integrated linkage. The 10¹⁵ Ω DC paths give these state capacitors a 10¹⁵ s leakage time. The netlist from a static grid result instead uses its incremental inductance and effective turn area at the operating point. `python examples/wound_ring.py --netlist ring.cir --device cpu` writes a two-winding sine-driven circuit. Tests compare a voltage-driven peak with independent integration, exercise an RL step and measure the open-secondary voltage ratio of the static matrix.
