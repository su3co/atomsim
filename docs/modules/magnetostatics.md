# Magnetostatics

`am.magnetostatic(model, applied=(0,0,1), windings=[], axis=(0,0,1), device="cpu")` returns cell fields in SI units, winding linkages and a result for each named magnetic material. Give separate bodies separate material names when their forces or moments are needed independently. The same model and study run with `atomsim run study.json --device cpu`.

```python
import atomsim as am

core = am.Material("core", magnetic={"permeability": 1000.})
model = am.Model(cell=0.25e-3)
model.add(am.Sphere([0, 0, 0], 1e-3), core)
paths = am.magnetics.solenoid([0, 0, 0], 1.5e-3, 4e-3, 12)
winding = {"paths": paths, "wire_radius": 25e-6, "current": 0.01}
r = am.magnetostatic(model, applied=[0, 0, 1], windings=[winding], device="cpu")
print(r.magnetic_bodies["core"]["moment"], r.flux_linkage)
```

## Fields and boundary

The host solver uses piecewise constant magnetization on rectilinear bricks. A body occupies cells at least half filled by the voxelizer. It solves the total internal field equation **H + D M(H) = Hs**, where Hs includes the applied and free-current fields. The dense Newton Jacobian is I + D ∂M/∂H. H is an unknown even at high permeability. B = μ₀(H + M). The cell interaction D averages the free-space Coulomb kernel over both bricks, including the self term. At distances over 40 maximum cell widths it uses the leading dipole term. No outer boundary condition or periodic image enters the solve. Air cells sample the solution. The limit of 2,400 magnetic cells bounds the memory of the dense host factorization. Thin layers require a grid line on each film face and a check of the tensor at the intended aspect ratio. [Newell, Williams and Dunlop (1993), A generalization of the demagnetizing tensor for nonuniform magnetization](https://doi.org/10.1029/93JB00694).

A material's `magnetic` dictionary accepts a positive scalar or symmetric positive-definite 3×3 relative `permeability`, and an optional `remanence` vector in tesla. For isotropic reversible saturation, replace permeability by `curve={"type":"tanh","ms":Ms,"h_scale":a}`, giving M = Ms tanh(H/a), or `curve={"type":"table","bh":[[0,0], ...]}` with increasing H (A/m) and B (T). Beyond the table the magnetization is constant. The remanence adds Br/μ₀ in each case.

## Windings and forces

Each winding has `paths` of successive xyz vertices in metres, a positive `wire_radius`, and optional `turns` (multiplicity) and `current` (A). Repeat the first vertex to close a turn. `circle`, `rectangle`, `solenoid` and `toroid` build oriented paths. Solenoid pitches are represented by separate circular turns and the toroid by separate poloidal turns. Leads can be supplied as additional paths. A single open segment is useful for its local field. Linkage for a physical circuit requires its return path. Distinct windings must have spatially distinct wires.

The finite-segment Biot–Savart integral gives Hs at the cell centre. Outside conductors the wire is a filament. Within the wire radius the model smooths the transverse field. The air inductance uses a Neumann path integral with round-wire geometric mean distance a exp(−¼) for a winding's self integral. Mutual inductance uses the two wire centre lines. Flux linkage adds the applied flux through the oriented area and the reciprocal core flux μ₀Σ V M·h₁, where h₁ is the source field for one ampere. Winding matrices include both self and mutual entries in input order. The apparent matrix freezes each cell's secant permeability at the operating point. The incremental matrix uses the constitutive tangent there. Bias and permanent flux can give a nonzero linkage at zero current. [NIST DLMF §19.34, Mutual inductance of coaxial circles](https://dlmf.nist.gov/19.34).

`energy` and `coenergy` are winding-port quantities in joules with fixed bias and remanence. Coenergy is ∫λ·dI from zero winding current, evaluated from the constitutive primitive and the demagnetizing energy. Energy is I·λ minus coenergy. These definitions omit the constant energy of the bias source. For linear unbiased windings each equals ½ IᵀLI.

`magnetic_bodies` gives volume, volume centroid, moment Σ VM, and magnetometric factor −⟨Hd⟩·axis / ⟨M⟩·axis (null for zero projected moment). Force uses virtual translation at fixed magnetization in the field of the coils and other bodies, μ₀Σ V ∇(M·Hother). The central difference step is 0.001 times the smallest cell width. Torque about the centroid adds each force's lever arm and μ₀VM × Hother. This treats a material group as one rigid body.

## Resolution and checks

`python examples/magnetic_convergence.py --device cpu` prints both zero and two layers of outer air for each grid. The applied field is 1 A/m, the radius is 1 m and χ = 100,000. These dimensions provide normalized checks. Values at both boundary distances agree to the displayed precision.

| Shape | Grid across × axial | Mean H along axis (A/m) | Moment (A m²) | Volume factor | Middle-slice factor |
|---|---:|---:|---:|---:|---:|
| sphere 1 | 6 × 6 | 3.2749902e-05 | 16.496247 | 0.30533443 | 0.32639602 |
| sphere 1 | 8 × 8 | 3.2570518e-05 | 14.249602 | 0.30701613 | 0.32418526 |
| sphere 1 | 10 × 10 | 3.2530266e-05 | 14.365366 | 0.30739603 | 0.31474818 |
| rod 10 | 4 × 15 | 0.00046157488 | 2769.4493 | 0.021654957 | 0.016410381 |
| rod 10 | 4 × 51 | 0.00050842091 | 3050.5255 | 0.019658742 | 0.014875414 |
| rod 10 | 4 × 85 | 0.00051283883 | 3077.033 | 0.019489304 | 0.014753861 |
| rod 50 | 4 × 15 | 0.0032680204 | 98040.613 | 0.0030499564 | 0.0021964339 |
| rod 50 | 4 × 51 | 0.0053022348 | 159067.04 | 0.0018759972 | 0.0013319091 |
| rod 50 | 4 × 85 | 0.0057467111 | 172401.33 | 0.0017301257 | 0.001230205 |

The smooth sphere has H = 3H₀/(μr + 2) and m = V(μr − 1)H. Refinement changes both the staircase surface and the magnetization within it, so the moment need not converge monotonically. In the separate nine-cell validation, the sphere's mean H error increases from 4.14% at μr = 10 to 9.59% at 1,000 and 9.75% at 100,000. The high-permeability check allows 12% in H and 15% in moment. These errors limit accuracy for a device represented by so few cells. The sphere, prolate 2:1 and oblate 1:2 spheroid factors are compared with smooth ellipsoids. [Osborn (1945), Demagnetizing factors of the general ellipsoid](https://doi.org/10.1103/PhysRev.67.351).

Rod checks use both a central-slice and whole-volume average. For L/D = 10, χ = 10,000, Tables IV and V give 0.01545 and 0.02013. For L/D = 50, Table II gives 0.001222 at χ = 100,000. The magnetometric comparison uses the authors' infinite-susceptibility approximation, Eq. 43b, because Table V ends before that susceptibility for this aspect ratio. These are published calculations. [Chen, Brug and Goldfarb (1991), Demagnetizing factors for cylinders](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=905398).

For the 80-turn gapped ring the field model gives 4.099 mH against 3.705 mH from the unfringed series reluctance (+10.63%). The comparison includes fringing, leakage, discrete wires and voxelization. Halving the gap reduces the deviation to −1.50%, and removing the gap gives −10.85%. The differences cannot be assigned entirely to fringing. The air toroid includes finite pitch and wire self flux absent from the current-sheet reference. The complete tolerances and results are in the validation suite.

The turn test evaluates R = 1 m, I = 1 A at z = R/2. The Helmholtz pair compares the fractional field drop between its centre and z = 0.2R. The 64-turn finite solenoid has length 2R. Its reference integrates the axial turn field along a continuous winding. [Ling, Sanny and Moebs, University Physics II, §12.4](https://openstax.org/books/university-physics-volume-2/pages/12-4-magnetic-field-of-a-current-loop) and [§12.6](https://openstax.org/books/university-physics-volume-2/pages/12-6-solenoids-and-toroids).

| Validation quantity | Observed relative error | Allowed relative error |
|---|---:|---:|
| Sphere mean H at μr 10, 10³, 10⁵ | 4.14%, 9.59%, 9.75% | 12% each |
| Sphere moment at the same permeabilities | 6.13%, 11.69%, 11.85% | 15% each |
| Prolate factors, axial and transverse | 2.32%, 5.71% | 12% each |
| Oblate factors, axial and transverse | 5.56%, 4.31% | 12% each |
| Rod L/D 10, fluxmetric and magnetometric | 1.90%, 0.33% | 12% each |
| Rod L/D 50, fluxmetric and magnetometric | 0.67%, 2.07% | 12% each |
| Turn axial field and finite solenoid centre field | 0.014%, 0.021% | 0.1% each |
| Helmholtz fractional field drop | 1.37% | 3% |
| Coaxial-turn mutual inductance | 0.088% | 0.1% |
| Air toroid and gapped-ring inductance | 11.86%, 10.63% | 30%, 15% |
| Magnet pair force and uniform-field torque | 0.078%, below 10⁻⁶% | 1%, 10⁻⁶% |
| Saturating sphere moment, low and high field | 6.39%, 1.91% | 15%, 5% |
