# Magnetostatics

`am.magnetostatic(model, applied=(0,0,0), windings=(), axis=(0,0,1), exterior_scale=6, device="cpu")` returns cell fields in SI units, winding linkages and a result for each named magnetic material. Give separate bodies separate material names when their forces or moments are needed independently. The same model and study run with `atomsim run study.json --device cpu`.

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

The host solver writes H = Hs − ∇u, where Hs is the applied field plus the free-current field. The scalar potential u has one value per mesh vertex. Integrating ∇·B = 0 against each potential basis function enforces the normal flux condition across material boundaries. The constitutive Jacobian uses ∂B/∂H on each tetrahedron. The host solves the sparse positive-definite linear system by preconditioned conjugate gradients. The same operator gives the differential winding response. Each matrix product and smoothing sweep visits the stored neighbours of each vertex.

Each rectilinear brick splits into tetrahedra. A tetrahedron cut by a surface shares its intersection vertices with its neighbours. Spheres, cylinders and boxes use their primitive surfaces. For other shapes and already voxelized models, the solver interpolates the voxelizer's volume fractions. Material integrals use the fitted subvolumes. H, M and B in cut cells are averages in the magnetic portion. The exterior uses graded air with zero scattered potential on the outer boundary. `exterior_scale` gives the added distance on each side in units of the longest grid span. Its default is 6. Double it and refine the grid to measure truncation and discretization separately.

Compact aligned rectangular samples in uniform fields and small fixed-magnetization models retain the volume-integrated free-space brick interaction. Its self term gives −M/3 for a uniformly magnetized cube. Beyond forty maximum cell widths the interaction uses its leading dipole. The sparse potential solver also handles grids above the former 2,400-cell limit. [Newell, Williams and Dunlop (1993), *A generalization of the demagnetizing tensor for nonuniform magnetization*](https://doi.org/10.1029/93JB00694).

A material's `magnetic` dictionary accepts a positive scalar or symmetric positive-definite 3×3 relative `permeability`, and an optional `remanence` vector in tesla. For isotropic reversible saturation, replace permeability by `curve={"type":"tanh","ms":Ms,"h_scale":a}`, giving M = Ms tanh(H/a), or `curve={"type":"table","bh":[[0,0], ...]}` with increasing H (A/m) and B (T). Beyond the table the magnetization is constant. The remanence adds Br/μ₀ in each case.

## Windings and forces

Each winding has `paths` of successive xyz vertices in metres, a positive `wire_radius`, and optional `turns` (multiplicity) and `current` (A). Repeat the first vertex to close a turn. `circle`, `rectangle`, `solenoid` and `toroid` build oriented paths. Solenoid pitches are represented by separate circular turns and the toroid by separate poloidal turns. Leads can be supplied as additional paths. A single open segment is useful for its local field. Linkage for a physical circuit requires its return path. Distinct windings must have spatially distinct wires.

For a closed winding the potential solver integrates Hs along mesh edges from differences of the winding's solid angle plus signed crossings of its spanning surface. This retains NI around a linked path and zero circulation along a contractible path in the current-free core. The differential, apparent and bias linkages use the same excitation basis in the reciprocal volume integral. Open paths and the brick kernel use the finite-segment Biot–Savart field at the cell centre. Outside conductors the wire is a filament. Within the wire radius the model smooths the transverse field. The air inductance uses a Neumann path integral with round-wire geometric mean distance a exp(−¼) for a winding's self integral. Mutual inductance uses the two wire centre lines. Flux linkage adds the applied flux through the oriented area and the reciprocal core flux μ₀Σ V M·h₁, where h₁ is the source field for one ampere. Winding matrices include both self and mutual entries in input order. The apparent matrix freezes each cell's secant permeability at the operating point. The incremental matrix uses the constitutive tangent there. Bias and permanent flux can give a nonzero linkage at zero current. [NIST DLMF §19.34, Mutual inductance of coaxial circles](https://dlmf.nist.gov/19.34).

`energy` and `coenergy` are winding-port quantities in joules with fixed bias and remanence. Coenergy is ∫λ·dI from zero winding current, evaluated from the constitutive primitive and the demagnetizing energy. Energy is I·λ minus coenergy. These definitions omit the constant energy of the bias source. For linear unbiased windings each equals ½ IᵀLI.

`magnetic_bodies` gives volume, volume centroid, moment Σ VM, and magnetometric factor −⟨Hd⟩·axis / ⟨M⟩·axis (null for zero projected moment). Force uses virtual translation at fixed magnetization in the field of the coils and other bodies, μ₀Σ V ∇(M·Hother). The central difference step is 0.001 times the smallest cell width. Torque about the centroid adds each force's lever arm and μ₀VM × Hother. This treats a material group as one rigid body.

## Resolution and checks

`python examples/magnetic_convergence.py --device cpu` refines spheres and finite rods. The sphere has radius 1 m in an applied field of 1 A/m. At χ = 100,000 and 32 cells across, the mean axial field is 3.02948 × 10⁻⁵ A/m and the moment is 12.6659 A m². The exact values are 2.99991 × 10⁻⁵ A/m and 12.5660 A m². Doubling the exterior extent from six to twelve spans changes the moment by 0.025%. The two components of each 2:1 prolate and 1:2 oblate spheroid are also checked independently on a 40³ grid made by stretching a voxelized sphere. [Osborn (1945), *Demagnetizing factors of the general ellipsoid*](https://doi.org/10.1103/PhysRev.67.351).

The rod study uses a primitive circular cylinder and an axial applied field. The magnetometric factor uses the induced moment over the entire fitted volume. The fluxmetric estimate averages the central slice with the voxelizer's area fractions. The 12- and 16-cell meshes have eight additional uniform air cells on each side before the graded exterior. The 20-cell mesh has ten. Run `python examples/magnetic_convergence.py --device cpu --rods` to reproduce the refinement.

| Length/diameter | Susceptibility | Grid across × along | Volume factor | Mid-slice factor |
|---:|---:|---:|---:|---:|
| 10 | 10,000 | 12 × 129 | 0.019873 | 0.01507 |
| 10 | 10,000 | 16 × 161 | 0.019929 | 0.01511 |
| 10 | 10,000 | 20 × 201 | 0.0199725 | 0.015136 |
| 10 | 10,000 | Tables V and IV | 0.02013 | 0.01545 |
| 50 | 100,000 | 12 × 129 | 0.00166355 | 0.001189 |
| 50 | 100,000 | 16 × 161 | 0.00166859 | 0.001192 |
| 50 | 100,000 | 20 × 201 | 0.00167250 | 0.00119409 |
| 50 | 100,000 | 24 × 241 | 0.00167490 | 0.00119547 |
| 50 | 100,000 | Eq. 43b and Table II | 0.00169512 | 0.001222 |

At 16 × 161 the volume factors lie 1.0% and 1.6% below the references. Eq. 43b is an infinite-susceptibility fit with a stated maximum error of 1.5%. From 16 × 161 to 20 × 201 both mid-slice estimates rise by less than 0.2%. At 20 × 201 they are 2.03% and 2.28% below the tabulated values. Table II is the authors' one-dimensional model. At L/D = 10 and χ = 10,000 it gives 0.01526 where the two-dimensional Table IV gives 0.01545. The newer two-dimensional calculation below resolves the sign at 50:1. All of these references are published calculations. The validation command counts the two volume factors. [Chen, Brug and Goldfarb (1991), *Demagnetizing factors for cylinders*](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=905398).

At 50:1 the new 24 × 241 grid has twelve uniform air cells per side. The mid-slice factor rises by 0.12% from 20 × 201 and remains 2.17% below the one-dimensional value. The later two-dimensional Table 1 omits χ = 100,000 at this aspect ratio. At its published χ = 999 the same fine grid gives 0.00106294 against 0.0010771 (−1.31%). The old one-dimensional model levels off at 0.001224 for susceptibilities of 10⁶ and more, **above** the newer two-dimensional 0.0012111 by 1.07%. The last row of the old table is not the one-dimensional model: it quotes an earlier infinite-susceptibility calculation by Templeton and Arrott, 0.001211, which agrees with the newer value. At χ = 10⁸ the package gives 0.00119695, 1.17% below the newer limit. Both the reference choice and the finite mesh contribute to the old discrepancy. [Chen, Pardo and Sanchez (2006), *Fluxmetric and magnetometric demagnetizing factors for cylinders*, Table 1](https://www.sciencedirect.com/science/article/pii/S0304885306005804).

For an aligned cube at χ = 10⁶ the free-space brick calculation gives 3.58958 and 3.60778 for the axial moment per volume and unit applied field at 10 and 13 cells per edge. The conductor-limit reference is 3.644305190268. [Helsing and Perfekt (2013), *On the polarizability and capacitance of the cube*, Table 1](https://arxiv.org/abs/1203.5997).

A toroidal current sheet enclosing a ring of height h and radii a and b adds μ₀N²(μr − 1)h ln(b/a)/(2π) to the air inductance. For a = 3, b = 4.5, h = 1 and 80 poloidal wire turns on a 2.95 to 4.55 by 1.1 winding, the 40 × 40 × 2 field solution gives the following values. These are tests of the general field solver. The wound-ring transient has its own annular-sector discretization. [Ling, Sanny and Moebs, *University Physics II*, §12.6](https://openstax.org/books/university-physics-volume-2/pages/12-6-solenoids-and-toroids).

| Relative permeability | Closed-ring added L (H) | Sheet (H) | Error |
|---:|---:|---:|---:|
| 10 | 0.00468961 | 0.00467096 | +0.40% |
| 1,000 | 0.517878 | 0.518476 | −0.12% |
| 100,000 | 51.8266 | 51.8990 | −0.14% |

With a 0.5-wide transverse air gap centred on the positive x limb, the reference includes fringing and leakage. Run `python examples/magnetic_convergence.py --device cpu --rings` to reproduce the independent finer grids. Values below are added inductance after subtracting the same winding in air.

| Grid | μr = 10 (H) | μr = 1,000 (H) | μr = 100,000 (H) |
|---|---:|---:|---:|
| 60 × 60 × 4 | 0.00430375 | 0.0861195 | 0.104621 |
| 60 × 60 × 6 | 0.00429918 | 0.0855020 | 0.103725 |
| 80 × 80 × 8 | 0.00429986 | 0.0855387 | 0.103758 |
| 120 × 120 × 12 | 0.00429616 | 0.0849135 | 0.102856 |
| 160 × 160 × 16 | — | — | 0.102454 |

The 60 × 60 × 6 mesh has 8,568 occupied cells. The finest high-permeability case has 148,608 occupied cells and 2,175,089 potential vertices including exterior air. The solve took 195.3 s with 2.36 GiB peak resident memory on a CPU.

A single current loop threading a square frame of mean side 7.9 m and section 0.1 × 0.1 m gives 40.475 µH added at μr = 100,000. The mean-path reluctance predicts 39.767 µH. This approximation neglects the nonuniform field at the corners. The air-toroid comparison uses 640 discrete turns with wire radius 0.0125, giving 0.038628 H against the continuous sheet's 0.039048 H. The close-wound solenoid comparison uses 400 circular turns with diameter equal to length, and the published current-sheet coefficient 0.688423. [Nagaoka (1909), *The inductance coefficients of solenoids*, table of K against diameter/length, p. 32](http://www.tsf-radio.org/forum/im/198991nagaoka.pdf).

The axial turn field, finite-solenoid centre field, Helmholtz uniformity, coaxial mutual inductance, magnet force and torque, and saturation limits have separate rows in the validation table. Each magnetic tolerance is at most 2%. [Validation results](../validation.md).
