# Concepts

## One grid, many physics

A model lives on a rectilinear grid: three lists of coordinates, with a brick
between consecutive grid lines. Bodies are painted onto it: every brick gets
a material and the fraction of its volume that the body fills. Flat faces of
the bodies are grid lines, so a layered device is represented exactly; curved
outlines (a ring, a circular membrane) are represented by partly filled
bricks, whose stiffness and mass scale with the filled fraction.

This suits what MEMS are: patterned layers. A layout and a layer stack are
the whole geometry (`Model.from_layout`, `Model.from_gdsfactory`), there is no
mesher to drive, and the same grid carries every physics:

| Physics | Unknown per node | Lives in |
|---|---|---|
| Mechanics | displacement (3) | solids |
| Electrostatics | potential | dielectrics and empty space |
| Piezoelectricity | displacement and potential | piezoelectric solids |
| Heat | temperature | everything that conducts heat |
| Electric currents | potential | conductors |
| Acoustics | pressure | fluids |

Couplings act where the fields share nodes: a pressure on the faces between
fluid and solid, Maxwell stress on the surfaces of the structure, thermal
strain in the solid.

## The element

The solid element is the eight-node brick with the incompatible modes of
Wilson and Taylor. The plain trilinear brick cannot bend without shearing,
which makes thin structures far too stiff (shear locking); the three
additional modes per displacement component remove that, and are eliminated
element by element, so the element still has 24 degrees of freedom. On a
cantilever with one element through its thickness, the deflection is within
1 % of beam theory, where the plain element gives less than 80 % of it
([validation](../validation.md)).

Stresses and strains are reported at the centre of each element, where the
element is most accurate. A stress at a surface is the extrapolation of the
element values through the thickness.

## The lattice operator

Every matrix of atomsim is a sum of element matrices over the grid. Bricks
of the same size and material share one element matrix, so a stiffness
operator on a million bricks is a table of a few matrices and two arrays with
one entry per brick (which matrix, which fill fraction). It is used in two
ways:

- **Applied**: each node gathers the contributions of its eight bricks. This
  is one GPU kernel, and the only operation the iterative solvers and the
  explicit time stepping need. A multigrid cycle preconditions the
  iterations, so that thin, stiff structures take tens of them as compact
  ones do ([GPU backend](gpu.md)).
- **Assembled** into a sparse matrix and factorised on the CPU: the faster
  route for a small model, and the one of the coupled studies.

`method="direct"` and `method="iterative"` choose between them where a study
offers both; `"auto"` takes the direct route for a small model on a CPU,
and the iterative one on a GPU and for a large static model anywhere.

## Regions

Constraints, loads, electrodes and probes act on regions: all nodes inside a
box, optionally of one material. `am.where(x=0)` is a plane, `am.where(z=(0,
2e-6))` a slab, `am.where(material="gold")` a body. Pressures, heat fluxes
and gas films act on the free faces of a body that face a direction (`"z+"`,
`"x-"`) inside a region.

## Units and conventions

SI units throughout. Stress and strain vectors are in Voigt order `xx, yy,
zz, yz, xz, xy` with engineering shear strains. Mode shapes have unit modal
mass. Complex amplitudes use the time dependence `exp(i omega t)`.
Temperatures are differences from the stress-free reference.

## What limits accuracy

- **Resolution through the thickness**: one element suffices for bending
  stiffness; stress profiles and thermoelastic damping need several.
- **Curved boundaries**: partly filled bricks converge with the cell size;
  check a curved device at two resolutions.
- **Explicit time stepping**: sixteen cells per wavelength give a wave speed
  within 1.5 %.
- **Linear studies**: deflections must stay small against the thickness
  (the stiffening of a prestress is included). The nonlinear study follows
  large deflections and rotations, materials that yield or creep, and
  contact.
