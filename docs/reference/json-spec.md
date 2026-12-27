# Study specification

A study is one JSON object with a `model` and a `study`. The command line
runs it (`atomsim run study.json`); the Python package builds the same object
(`model.spec()`, and `am.run(model, study)` for a study given as a dict).
Every study function writes it instead of running when called with
`device="spec"`:

```python
am.modal(model, fixed, n_modes=4, device="spec").save("study.json")
```

`am.Result.load(folder, "study.json")` reads back what `atomsim run` wrote
into its `--out` folder.

```json
{
  "model": {
    "grid": {"min": [0, 0, 0], "max": [200e-6, 10e-6, 2e-6], "cell": [2.5e-6, 5e-6, 1e-6]},
    "bodies": [{"type": "box", "min": [0, 0, 0], "max": [200e-6, 10e-6, 2e-6], "material": "polysilicon"}]
  },
  "study": {"type": "modal", "n_modes": 4, "fixed": [{"region": {"min": [0, -1, -1], "max": [0, 1, 1]}}]}
}
```

## Model

| Field | Meaning |
|---|---|
| `grid` | `{"min", "max", "cell", "snap"}`: a box meshed with cells no larger than `cell` (a number or one per axis), with grid lines on the flat faces of the bodies unless `snap` is false. Or `{"x": [...], "y": [...], "z": [...]}`: explicit grid lines. |
| `materials` | name to material; names missing here are taken from the library |
| `bodies` | shapes with a `material`, painted in order; `"void"` carves |
| `min_fill` | cells filled to less than this fraction are left empty (default 0.001) |

Shapes:

| `type` | Fields |
|---|---|
| `box` | `min`, `max` |
| `prism` | `polygon` (list of two coordinates), `span` (two heights), `axis` (default `"z"`) |
| `cylinder` | `center`, `radius`, `span`, `inner_radius` (0), `axis` |
| `sphere` | `center`, `radius` |
| `mesh` | `vertices` (points), `triangles` (three indices each): a closed surface, the solid is what it encloses |
| `stl` | `path` of an STL file (binary or text), `scale` (1), `translate` (three lengths): read where the study runs, as a `mesh` |

The shapes of a lightsim simulation are read too, so that one description
of a structure serves both simulators: `poly_slab` (`vertices`, `slab_min`,
`slab_max`, `axis` as 0, 1 or 2, with the vertices in the natural order of
the two other axes) is a prism, and a `cylinder` may have a `center` of
three coordinates and a `length`. An `axis` is a name (`"z"`) or an index.

Material fields (SI units, all optional): `density`, `stiffness` (6 x 6 Voigt
matrix; absent for a fluid), `permittivity` (3 x 3, relative), `piezo` (3 x 6
e-matrix), `conductor`, `conductivity`, `thermal_conductivity`,
`heat_capacity`, `expansion` (three values), `loss_factor`, `residual_stress`
(six values), `sound_speed`, `viscosity`, `dielectric_loss`, `piezo_loss`,
`tc_stiffness` (two values), `tc_resistivity`, `tc_thermal_conductivity`,
`seebeck` (V/K at 293.15 K and slope in V/K²), `emissivity`, `phase_change` (melting temperature, latent heat, half width
of the melting range), `heat_ratio`, `narrow`, `porous`, `electrostriction`
(two values), `ferroelectric`, `piezoresistive` (6 x 6), `plasticity`,
`hyperelastic`, `viscoelastic` (pairs of share and time), `creep`, `fatigue`,
`weibull`. The [materials page](../modules/materials.md) has
units and meaning. A `magnetic` block supplies relative scalar or tensor `permeability`, a `remanence` vector in tesla, or a reversible saturation `curve`. [Magnetic material laws](../modules/magnetostatics.md).

A model may have a `temperature` (K): the materials are then taken at that
temperature through their temperature coefficients.

A region is `{"min": [...], "max": [...], "material": "name"}`, each field
optional.

## Studies

| `type` | Fields (defaults in parentheses) |
|---|---|
| `magnetostatic` | Uniform `applied` H (zero), `windings` (empty), `axis` (z) for the demagnetizing factor, `exterior_scale` (6) in largest-grid-span units for the potential solver |
| `magnetic_history` | `law`, ordered `values`, `flux_driven` and `resolve_jumps` (both false) |
| `tape_loss` | `thickness`, `resistivity`, `mu_r`, `frequency`, `peak_b` |
| `wound_core` | Grid model, `direction`, `windings`, optional transient `drive` |
| `wound_ring` | `ring` dimensions and sectors, `windings`, optional transient `drive` |
| `fluxgate` | `ring`, three `windings`, `law`, and `excitation` with frequency, peak current, fields, sample count and periods |
| `amr` | `strip`, `bridge`, `fields`, optional `straps` and `currents` |
| `magnetic_head` | `strip`, `bridge`, `head` axis geometry and converter, `fields` |
| `search_coil` | `coil` area-turns, circuit and noise properties, `frequencies` in Hz. Optional `coil.feedback` takes `gain` (V/V), `resistance` (total series Ω), `inductance` and `mutual` (H), and signed `area` (m²-turn). With feedback, `transfer` is the amplifier output in complex V/T. |
| `static` | `fixed`, `loads`, `method` (`auto`, `direct`, `iterative`), `preconditioner` of the iterative method (`multigrid`, `jacobi`), `tol` (1e-8), `max_iter`, `connectors`, `joints` |
| `modal` | `fixed`, `n_modes` (6), `shift_hz`, `prestress` (loads), `method`, `preconditioner`, `thermoelastic` (false), `temperature` (293.15), `film` (with `perforation`: `{"pitch", "radius", "thickness"}`), `slide` (list of `{"region", "face", "gap", "pressure", "viscosity", "density", "mean_free_path"}`), `pml`, `rotation` (three rates in rad/s), `connectors`, `joints` |
| `harmonic` | `fixed`, `loads`, `freqs`, `damping` (`{"alpha", "beta"}`), `n_modes`, `q`, `probes`, `fields`, `pml`, `connectors`, `joints` |
| `transient` | `fixed`, `loads`, `signal`, `steps` or `duration`, `method` (`explicit`, `implicit`), `cfl` (0.9), `dt`, `absorbing`, `damping` (`{"alpha", "beta"}`, implicit), `probes`, `snapshots` |
| `nonlinear` | `fixed`, `loads`, `large` (false), `steps` (1) or `factors`, `dt`, `stops` (`{"region", "face", "gap"}`), `contacts` (`{"axis", "region", "offset"}`), `probes`, `n_modes` (0), `tol` (1e-8) |
| `fatigue` | `fixed`, `loads`, `steady` (loads), `ratio` (-1), `blocks` (`{"factor", "cycles"}`), `target` (1e6) |
| `frame` | `analysis` (`static`, `modal`, `buckling`, `harmonic`), `nodes`, `beams` (`{"nodes", "material", "section", "up", "release"}`), `masses`, `springs`, `links`, `ties`, `supports` (`{"node", "dofs"}`), `materials`, `shear` (true), `loads`, `n_modes`, `prestress`, `freqs`, `damping`; no `model` |
| `plate` | `analysis` (`static`, `modal`, `buckling`), `x`, `y` (grid lines), `layers` (`{"material", "thickness", "regions"}`), `holes`, `supports` (`{"region", "dofs"}`), `materials`, `loads`, `n_modes`, `prestress`; no `model` |
| `multibody` | `bodies` (`{"name", "mass", "inertia", "position", "rotation", "velocity", "angular_velocity"}`), `joints` (`type`: `hinge`, `ball`, `slider`, `weld`; `a`, `b`, `at`, `axis`), `springs`, `forces`, `gravity`, `dt`, `steps`, `every` (1); no `model` |
| `electrostatics` | `terminals`, `domain` |
| `pull_in` | `fixed`, `terminals`, `domain`, `travel`, `steps` (30), `control`, `loads` |
| `bias` | `fixed`, `terminals`, `domain`, `scales`, `n_modes` (0), `motional` (`[mode, terminal]`), `q`, `loads`, `stops`, `contacts` |
| `rom` | `fixed`, `terminals`, `domain`, `n_modes`, `step` (0.02: the mode displacement of the capacitance differences, in cells), optional [`lorentz` current paths and pickup](../modules/magnetic-pickups.md), optional `planar` pickup region for the first two modes and `environment` with `temperature` (K), `pressure` (Pa), `pressures` (sweep grid), lists `film` and `slide`, `thermoelastic`, `pml` and common `expansion` (1/K). [Loss budget](../modules/resonator-losses.md) |
| `bias_response` | `fixed`, `terminals`, `domain`, `scale` (1), `terminal` (index), `freqs`, `n_modes` (6), `q`, `loads`, `probes` |
| `electrostriction` | `fixed`, `terminals`, `domain`, `loads` |
| `ferroelectric` | `terminals`, `domain`, `scales`, `fixed`, `probes` |
| `piezoresistive` | `fixed`, `loads`, `terminals`, `probes` |
| `piezo` | `analysis` (`static`, `modal`, `admittance`, `transient`), `fixed`, `terminals`, `loads`, `n_modes`, `port`, `shift_hz`, `freqs`, `damping`, `probes`, `fields`; for `transient`: `signal`, `volts`, `dt`, `steps` or `duration`, `snapshots` |
| `thermal` | `bcs`, `dt`, `steps`, `probes`, `initial` (0), `reference` (293.15: the absolute temperature of the study's zero), `velocity` (three components: the material moves through the grid) |
| `flow` | `bcs` (`type`: `pressure` (`region`, `face`, `value`), `velocity` (`region`, `value`), `slip` (`region`, `face`)), `fixed`, `loads`, `two_way` (false), `heat` (thermal conditions) |
| `thermoviscous` | `bcs` (as for `flow`), `freqs`, `probes`, `fields` |
| `thermoelectric` | `terminals` (driven or floating), `bcs` (absolute kelvin), optional `dt` in seconds, `steps` (1), `initial` (293.15 K). [Transport equations](../modules/thermopile.md) |
| `joule` | `terminals`, `bcs`, `fixed`, `reference` |
| `acoustic` | `analysis` (`modal`, `harmonic`, `transient`), `bcs`, `n_modes`, `freqs`, `structure`, `fixed`, `loads`, `damping`, `probes`, `fields`; for `harmonic`: `pml` (`{"thickness": [[lo, hi]] * 3, "strength": 6}`), `flow` (three components), `far_field` (`{"surface": region, "points": [...], "baffle": ["z", 0]}`); for `transient`: `signal`, `dt`, `steps` or `duration`, `snapshots` |
| `rays` | `sources` (`{"origin", "count", "directions", "axis", "half_angle"}`), `receivers` (`{"center", "radius"}`), `max_time`, `absorption` (0), `speed_gradient`, `min_power` (1e-6), `paths` (false) |

Constraints: `{"region": {...}, "dofs": "xyz", "value": [0, 0, 0]}`.

Connectors: `{"region", "name", "point", "fixed", "force", "moment", "mass",
"inertia"}`; joints between them: `{"a", "b", "at", "free"}`.

Loads (`type`): `force` (`region`, `force`), `pressure` (`region`, `face`,
`pressure`), `acceleration` (`accel`), `thermal` (`delta_t`),
`residual_stress`.

Terminals: `{"name", "region", "voltage", "floating"}`.

Signals (`type`): `step`, `sine` (`freq`, `ramp`), `tone_burst` (`freq`,
`cycles`), `gaussian` (`t0`, `sigma`), `ricker` (`freq`), `samples`
(`values`).

Thermal conditions (`type`): `temperature` (`region`, `value`), `flux`
(`region`, `face`, `flux`), `convection` (`region`, `face`, `h`, `ambient`),
`radiation` (`region`, `face`, `ambient`, `emissivity`: without it that of
the material), `source` (`region`, `power_density`).

Acoustic conditions (`type`): `radiation` (`region`, `face`), `impedance`
(`region`, `face`, `z`), `pressure` (`region`, `value`), `acceleration`
(`region`, `face`, `accel`).

Probes: `{"name", "region"}`.

## Results

`atomsim run` writes a folder with `meta.json` (scalars and small tables),
one `.npy` file per array and `fields.vtk`. Nodal arrays have the shape
(nx, ny, nz[, components]), element arrays (nx - 1, ny - 1, nz - 1[,
components]); complex arrays carry a last axis of length 2 (real, imaginary).
