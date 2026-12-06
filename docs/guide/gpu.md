# GPU backend

## What runs where

| Work | CPU | GPU |
|---|---|---|
| Static solution | sparse direct, or matrix-free conjugate gradients with multigrid | matrix-free conjugate gradients with multigrid |
| Modes | shift-invert Lanczos on a sparse factorisation, or the block eigen-solver with multigrid | the block eigen-solver with multigrid, no factorisation of the stiffness |
| Explicit time stepping | threads | one kernel launch per step |
| Frequency response, electrostatics, pull-in, piezoelectricity, heat, acoustics, flow, damping, nonlinear statics | sparse direct | the CPU's |

A GPU pays off where the work is an operator applied over and over to a
large grid: explicit wave propagation, and the static solution and the modes
of large models, which the matrix-free solvers find without a factorisation
of the stiffness. A sparse factorisation is the faster route for a small
model. `device="auto"` therefore stays on the CPU for static and modal
studies below 300 000 nodes and for short transient runs; name a device to
override it. From that size on, `method="auto"` takes the iteration for a
static study on a CPU as well: the accelerometer of the
[examples](examples.md#accelerometer) on a grid of 900 000 nodes is solved
in 3.9 s there, where its factorisation takes 657 s and 28.8 GB.

## Multigrid

Conjugate gradients with the diagonal as preconditioner take a number of
iterations that grows with the size of the grid and, far more, with the
slenderness of the structure: the stiffness matrix of a thin plate has a
condition number of 10^8 and more, because bending it takes so little force
next to stretching it. The diagonal removes the error that changes from
node to node and leaves the smooth error, the bending of the whole plate,
to the iteration.

atomsim removes the smooth error on a coarse model of the structure. The
nodes are gathered into aggregates: boxes of the grid, a few nodes along
each axis and about as long as they are wide and high, cut where the solid
is not connected inside the box (a plate over its electrode makes two). An
aggregate moves as a rigid body, with three translations and three
rotations. These motions are the coarse model; its matrix is assembled
element by element and factorised on the CPU. One cycle smooths on the
device (a Chebyshev polynomial of the diagonally scaled operator), corrects
with the coarse solve, and smooths again. The operator, the smoothing and
the vector algebra stay on the device; the residual crosses to the host
once per cycle.

`cargo run --release -p atomsim-core --example multigrid_bench` solves a
cantilever of each shape to a relative residual of 1e-10 with both
preconditioners (CPU, 32 threads; seconds):

| Structure (elements) | Unknowns | Sparse direct | Diagonal: iterations | time | Multigrid: iterations | set-up and solve |
|---|---|---|---|---|---|---|
| Plate, 30 x 30 x 2, cells 10 x 10 x 2 um | 8 370 | 0.05 | 15 447 | 2.42 | 18 | 0.03 |
| Plate, 60 x 60 x 2, cells 10 x 10 x 1 um | 32 940 | 0.23 | 300 664 | 279 | 34 | 0.26 |
| Beam, 200 x 4 x 4 | 15 000 | 0.06 | 2 999 | 0.73 | 22 | 0.04 |
| Plate, 60 x 60 x 2, cells 5 x 5 x 2 um | 32 940 | 0.21 | 14 815 | 12.8 | 34 | 0.16 |
| Plate, 120 x 120 x 2 | 130 680 | 1.04 | 15 778 | 22.1 | 22 | 0.35 |
| Plate, 150 x 150 x 4 | 339 750 | 7.81 | 4 348 | 10.8 | 28 | 0.88 |
| Block, 16 x 16 x 16 | 13 872 | 0.21 | 146 | 0.04 | 18 | 0.05 |
| Block, 36 x 36 x 36 | 147 852 | 5.80 | 325 | 0.54 | 28 | 0.32 |
| Block, 64 x 64 x 64 | 811 200 | | 571 | 2.97 | 32 | 1.58 |

The size of the aggregates is chosen so that the coarse factorisation stays
cheap next to the structure: boxes of two cells for small models, more for
large blocks. The boxes are equal in length, not in nodes, so that they
keep their shape where the grid is finer. And an aggregate must not be
flat, since a flat piece bends with little force, which neither its rigid
motion nor the smoother takes up: a part of a box that is more than twice
as long as it is thick is cut again along its length. In a plate of three
node layers meshed with cells five times wider than thick the aggregates
are then single columns of nodes (the first two rows of the table), and in
a suspension beam one cell wide they are the pairs of nodes across it. The
structures of the examples take as many iterations as the plain shapes: an
accelerometer on four beams 38, a gyroscope on folded beams 49.

The block eigen-solver uses the same cycle. With the diagonal it does not
find the modes of a thin plate at all (the plate of 60 x 60 x 2 elements:
no convergence, frequencies off by a factor); with the cycle it takes 18 to
24 iterations there, and also finds the modes of a structure that is held
nowhere, where a small share of the mass makes the coarse matrix definite.
An eigen-residual cannot fall below what rounding leaves of `K x`, which
is as large as the stiffness times the vector while the residual of a
converged pair of a thin structure is a millionth of that: the solver ends
at the tolerance or at that level, whichever comes first.

A step of the eigen-solver for six modes takes about 700 dot products (the
two Gram matrices of its 18 vectors, and the parts of every new direction
along the others, which are taken out twice so that rounding leaves nothing
of them) and forms 36 new vectors as combinations of the 18. It asks its
device for them together. A CPU then reads the vectors once for all the
products of a batch, and once for all the combinations of a set, in blocks
that stay in its cache; a GPU hands a batch of products back in one read,
where each alone is a round trip to the device; a worker on another machine
answers a batch with one message. Conjugate gradients read the two products
that follow a step the same way.

`preconditioner="jacobi"` gives the diagonal back.

## Two backends

| Device string | GPUs | Kernels | Arithmetic |
|---|---|---|---|
| `cuda:N` | NVIDIA | Rust compiled to PTX (cuda-oxide), crate `atomsim-cuda` | double precision |
| `vulkan:N` | AMD, NVIDIA and Intel, through their Vulkan drivers | WGSL through wgpu, crate `atomsim-wgpu` | double precision |
| `metal:N` | Apple | the same WGSL kernels through wgpu | single precision (Metal has no doubles) |

`atomsim.devices()` and `atomsim info` list what a machine has. `device="auto"`
takes a CUDA GPU when there is one, else a Vulkan or Metal GPU, else the CPU
(and stays on the CPU for small models, as above). The Linux wheels carry
both backends, the Windows wheel the Vulkan one and the macOS wheels the
Metal one; the drivers are opened at
run time, so a wheel also runs on a machine without any GPU. A driver is
asked for its devices once, the first time they are needed: `vulkan:0` names
the same GPU for as long as the program runs.

On a GPU in single precision the numbers still cross to the host as doubles,
and each solver does what single precision allows:

- explicit time stepping runs as it is (a wave run agrees with the CPU to
  2e-7 of its amplitude after 200 steps);
- the conjugate gradients share the work with the host. A thin structure is
  beyond an iteration in single precision whatever its preconditioner: the
  operator applied to a smooth vector is the small difference of large
  numbers, of which single precision leaves nothing once the condition
  number passes 10^7. The multigrid cycle has no such difficulty: its
  smoothing acts on what changes from node to node, which single precision
  holds, and its coarse solve is in double precision on the CPU as on any
  device. So the GPU computes the cycle of each residual, and the host
  keeps the residual, the search directions and the operator applied to
  them in double precision. A beam a hundred times longer than thick, which
  0.1.0 refused on such a device, is solved to 1e-9 in the tests;
- with the diagonal as preconditioner (`preconditioner="jacobi"`) the
  conjugate gradients run on the GPU and are refined in double precision
  on the CPU, as far as single precision allows: a slender structure takes
  several rounds, a thin one ends with an error that names the cure;
- the block eigen-solver is refused with an error that says so (single
  precision would leave it three digits of a frequency).

`method="auto"` therefore takes the device for static studies and for
explicit runs, and the direct solver on the CPU for the modes.

## The kernels

There are nine of them, the same in both backends: in Rust for CUDA
(`kernels/cuda/src/main.rs`, compiled to PTX by NVIDIA's cuda-oxide and
embedded in `atomsim-cuda`), in WGSL for Vulkan and Metal
(`crates/atomsim-wgpu/src/kernels.wgsl`, compiled by wgpu for the driver at
start-up).

| Kernel | Work |
|---|---|
| `ebe_apply` | `y = A x`: each node gathers the rows of the element matrices of its eight bricks; no two threads write the same entry |
| `ebe_step` | the explicit time step fused with the operator: one launch per step |
| `vec_dot`, `vec_axpy`, `vec_xpby`, `vec_mul`, `vec_scale` | the vector algebra of the solvers |
| `leapfrog`, `gather` | the unfused time step and the probes |

The solvers themselves (conjugate gradients, the block eigen-solver, the time
loop) are written once in `atomsim-core` against a small device interface.
The CPU implements the interface with threads, the GPUs with these kernels,
so a GPU run executes the algorithm of the CPU reference step for step.

The Vulkan and Metal backend queues its kernels and submits them in short
batches, each sized from the measured time of the one before: some drivers
reset a GPU job that runs for seconds and tell no one, and the dropped work
reads back as zeros. Every batch ends with a kernel that counts it, and a
read that finds the count short fails instead of returning such numbers.

## What has been run

| GPU | Backend | atomsim | Tests of the backend | `atomsim validate` on the device | On two slabs of the device |
|---|---|---|---|---|---|
| AMD Radeon 8065S, integrated (x86-64, Linux, RADV) | `vulkan:0` | 0.1.1, from source | pass | 102 of 102 checks | 102 of 102 |
| Apple M4 Pro (macOS) | `metal:0`, single precision | 0.1.1, from source | pass | 98 of 98 checks (the four of the block eigen-solver do not apply) | 98 of 98 |
| the Radeon and the M4 Pro, each behind a worker on its machine, joined | `HOST:vulkan:0+HOST:metal:0` | 0.1.1, from source | | 98 of 98 | |
| the CPU of a third machine and the Radeon behind its worker | `cpu+HOST:vulkan:0` | 0.1.1, from source | | 102 of 102 | |
| NVIDIA RTX PRO 6000 Blackwell (x86-64, Linux) | `cuda:0` | 0.1.1, from source | pass | 102 of 102 | |
| the same card | `vulkan:0` | 0.1.1, from source | pass | 102 of 102 | |
| two RTX PRO 6000 cards as one device | `cuda:0+cuda:1` | 0.1.1, from source | pass | 102 of 102 | |
| the two cards through Vulkan | `vulkan:0+vulkan:1` | 0.1.1, from source | pass | 102 of 102 | |
| one card through CUDA with the other through Vulkan | `cuda:0+vulkan:1` | 0.1.1, from source | | 102 of 102 | |
| NVIDIA GB10 (arm64, Linux) | `cuda:0` | 0.1.1, from source | pass | 102 of 102 | 102 of 102 |
| the same GPU | `vulkan:0` | 0.1.1, from source | pass | 102 of 102 | 102 of 102 |

A row "from source" is a build on that machine with what the release
workflow runs (the Rust and Python tests, the smoke test, the validation on
the CPU) and, on its GPU, the tests of the backend, the validation suite on
the device alone, on two slabs of it (the device opened twice and joined
with `+`), joined with the CPU, and behind a worker process. The machine
with the RTX cards has two of them: there the pair is joined, in place of
two slabs of one card and of a card with the CPU, and the tests of each
backend also run on the pair. A row "wheel" is a wheel of the release
workflow installed in a clean environment. The Metal row's arithmetic,
single precision, is also run on the CPU by the tests of `atomsim-core` on
every platform, and on any Vulkan device with `ATOMSIM_WGPU_SINGLE=1`.

Static studies with the multigrid cycle on the Radeon and on the M4 Pro,
against their CPUs (the whole run of `atomsim run`, model and output
included; seconds):

| Study | Unknowns | Iterations | Radeon 8065S | its CPU, 32 threads | M4 Pro (mixed precision) | its CPU, 12 threads |
|---|---|---|---|---|---|---|
| Plate, 200 x 200 x 2 elements, 250 times wider than thick | 364 000 | 31 | 1.00 | 1.30 | 0.93 | 1.44 |
| Plate, 400 x 400 x 2, 500 times wider than thick | 1 450 000 | 32 | 4.35 | 5.30 | 4.18 | 6.12 |
| Block, 64 x 64 x 64 | 811 000 | 27 | 0.98 | 1.80 | 1.48 | 3.08 |

The same block with the diagonal takes 515 iterations on the Radeon (1.04
s) and, refined in double precision, 1199 on the M4 Pro (3.09 s); the
smaller plate takes the sparse direct solver 3.3 s and 4.4 s on the two
CPUs. The six lowest modes of the smaller plate take the block eigen-solver
26 iterations: 5.8 s on the Radeon and 10.4 s on its CPU.

A run reports what its preconditioner was and what it cost: the set-up of
the coarse model, which is the CPU's work on any device, and the iteration.
For the larger plate the set-up takes 1.3 s on the first machine and 1.6 s
on the second, and the iteration 2.9 s on the Radeon against 3.9 s on its
CPU, and 2.4 s on the M4 Pro against 4.4 s; for the block the iteration
takes 0.60 s against 1.42 s, and 0.94 s against 2.60 s. On a thin plate the
coarse model is large (a quarter of a million unknowns for the larger one),
and its solves on the CPU are much of every iteration: the GPU gains less
there than on the block.

The tests of a backend (`cargo test -p atomsim-cuda`, `cargo test -p
atomsim-wgpu`) compare it with the CPU: the operator on the GPU equals the
CPU operator, the static and modal solutions equal those of the direct
solvers, and explicit runs agree with the CPU sample by sample (to 1e-9 in
double precision). `atomsim validate --device NAME` runs the closed-form
cases with the cases that iterate or step in time on the GPU.

The node loop of the CUDA kernels (`kernels/cuda/src/rows.rs`, the code that
is compiled to PTX) is also compiled for the host by the test `kernel_logic`
and agrees with the CPU operator to 13 digits, for every operator shape in
use (3 x 3 stiffness, mass, scalar fields, the 3 x 1 and 1 x 3 couplings),
with absent and partly filled elements. That test needs no GPU and runs
everywhere.

Throughput of the explicit solver (`atomsim bench --device NAME --n
NX,NY,NZ --steps 200`), in million node updates per second:

| Grid | Degrees of freedom | RTX PRO 6000, CUDA | RTX PRO 6000, Vulkan | Radeon 8065S, Vulkan | M4 Pro, Metal |
|---|---|---|---|---|---|
| 100 x 100 x 50 elements | 1.6 million | 1003 | 803 | 204 | 227 |
| 200 x 200 x 100 | 12.2 million | 910 | 831 | 208 | 230 |
| 320 x 320 x 160 | 49.8 million | 917 | 833 | | |

The CPUs of the same three machines reach 105 (128 threads, middle grid),
37 (32 threads) and 17 (12 threads, both on the first grid): the RTX card is
eight to nine times as fast as its 128 threads, the integrated Radeon five
times as fast as its CPU, the M4 Pro's GPU thirteen times. The Vulkan
backend runs at 80 to 91 % of the CUDA one on the same card. The step fused
with the operator (one kernel launch per step) gives these numbers, and
every explicit study takes it, on one device, on slabs and behind workers;
with separate launches for the operator and the update (`--no-fused`) the
middle grid runs at 842 (CUDA) and 755 (Vulkan). A small model does not
gain: `device="auto"` keeps it on the CPU.

Two slabs on one GPU step at 77 to 94 % of the rate of the GPU alone (on
the Radeon 181 against 204 million node updates per second for the first
grid and 197 against 211 for the second; on the M4 Pro 165 against 215 and
215 against 229): the planes that cross between the slabs, which weigh
less on the larger grid. That is the cost a second GPU has to win back.

Not run yet on real hardware: Intel GPUs, and the Vulkan backend on Windows.
The release workflow tests the Windows wheel on the CPU, and on Linux it runs
the Vulkan kernels on Mesa's software driver (llvmpipe) and compares them
with the CPU.

## Several devices

A device string may name several devices joined by `+`:

```python
res = am.static(model, fixed, loads, device="cuda:0+cuda:1")       # two GPUs of this machine
res = am.transient(model, fixed, loads, signal, device="2*cuda:0+cuda:1+lab-b:cuda:0")
```

The grid is cut into slabs along x, one per device, in equal shares or in
the shares given (`2*` for a device twice as fast). A slab holds its node
planes and one plane of each neighbour. Everything the matrix-free solvers
do entry by entry and every dot product needs nothing from the neighbours;
before the operator is applied, each slab receives the plane next to it
from its neighbour. The solvers are the ones of a single device, written
against the same interface: conjugate gradients with the multigrid cycle,
the block eigen-solver and explicit time stepping all run on the slabs
unchanged, and give what one device gives (the tests compare them: the
explicit run to 1e-12 of its amplitude on slabs of the CPU, the static
solution and the modes to the tolerance of the solvers).

`HOST:DEVICE` is a device of another machine: atomsim starts `atomsim
worker --device DEVICE` there through ssh and sends it the operations of
the device interface; the worker answers the ones that return numbers.
What crosses the network per step of a solver is a few dozen bytes per
operation, the planes between the slabs, and the dot products. atomsim has
to be installed on that machine in the same version (`ATOMSIM_WORKER` names
its command when it is not `atomsim` on the path, `ATOMSIM_SSH` the command
that reaches the machine when it is not `ssh -o BatchMode=yes`).
`local:DEVICE` is a worker process on this machine.

What a second device brings depends on what the planes cost. Run so far,
with the explicit solver on a grid of 200 x 200 x 100 elements (12.2
million degrees of freedom; million node updates per second):

| Devices | Rate | |
|---|---|---|
| Radeon 8065S, in the program's own process | 211 | |
| the same GPU as two slabs | 197 | the planes between the slabs through the host |
| the same GPU behind a worker on another machine | 208 | every operation through ssh |
| the same GPU as two slabs behind two workers | 157 | the planes through the driving machine, 10 Gbit/s |
| RTX PRO 6000 through CUDA, in the program's own process | 907 | |
| two RTX PRO 6000 cards of one machine, `cuda:0+cuda:1` | 1735 | |
| RTX PRO 6000 through Vulkan | 832 | |
| the two cards through Vulkan, `vulkan:0+vulkan:1` | 739 | |
| M4 Pro, in the program's own process | 229 | |
| the same GPU as two slabs | 215 | |
| the M4 Pro behind a worker on another machine | 228 | |
| the Radeon and the M4 Pro, two machines, driven from a third | 93 | the Mac on a link of 1 Gbit/s |

A device behind a worker steps as fast as in its own program: a step is
one message. Two slabs cost the planes between them, 6 % on one machine and
a quarter through another one at 10 Gbit/s. Two RTX cards through CUDA step
1.9 times as fast as one on this grid, and as much on larger ones (1767
against 905 with 49.8 million degrees of freedom, 1862 with 97 million); on
a grid of 1.6 million degrees of freedom the pair reaches 1404 against 999.
Through Vulkan the pair is slower than one card: there the planes that
cross cost more than the second card saves. The pair of machines with the
slow link is slower than either GPU alone: a step moves four planes of half
a megabyte each through the driving machine, and at 1 Gbit/s that takes
longer than the step itself. The validation suite passes on that pair (98
of 98 checks, single precision on the Mac's side), so a model too large for
one machine can be shared between two; for speed the devices want a fast
link between them, or to sit in one machine.

For many studies rather than one large one (a sweep of a dimension, of a
load, of a frequency band), `am.run_many(specs, hosts=[...])` hands each
machine one study at a time and returns the results in order: there the
machines do not talk to each other, and the sweep is as many times faster
as there are machines.

## Building the kernels

The WGSL kernels need no build step. The CUDA ones:

```bash
scripts/build_kernels.sh         # writes crates/atomsim-cuda/ptx/atomsim_kernels.ptx
```

This needs the cuda-oxide toolchain (`cargo oxide`, Rust 1.99.1 with
`rustc-dev`, CUDA 13). The PTX targets `sm_80`, so one file serves GPUs from
Ampere to Blackwell. `ATOMSIM_PTX=/path/to/file.ptx` loads another PTX at run
time without relinking.
