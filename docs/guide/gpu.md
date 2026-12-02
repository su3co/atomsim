# GPU backend

## What runs where

| Work | CPU | GPU |
|---|---|---|
| Static solution | sparse direct, or matrix-free conjugate gradients | matrix-free conjugate gradients |
| Modes | shift-invert Lanczos on a sparse factorisation | block preconditioned eigen-solver, no factorisation |
| Explicit time stepping | threads | one kernel launch per step |
| Frequency response, electrostatics, pull-in, piezoelectricity, heat, acoustics, damping | sparse direct | not yet |

The split follows the numerics. Thin MEMS structures give stiffness matrices
with condition numbers of 10^8 and more: a sparse factorisation solves them
in one pass, an iteration needs many steps. A GPU pays off where the work is
an operator applied over and over to a large grid: explicit wave propagation
and the iterative solution of large, bulky models. `device="auto"` therefore
stays on the CPU for static and modal studies below about 300 000 nodes and
for short transient runs; name a device to override it.

All GPU arithmetic is double precision.

## The kernels

The kernels are Rust (`kernels/cuda/src/main.rs`), compiled to PTX by
NVIDIA's cuda-oxide and embedded in the `atomsim-cuda` crate. There are nine:

| Kernel | Work |
|---|---|
| `ebe_apply` | `y = A x`: each node gathers the rows of the element matrices of its eight bricks; no two threads write the same entry |
| `ebe_step` | the explicit time step fused with the operator: one launch per step |
| `vec_dot`, `vec_axpy`, `vec_xpby`, `vec_mul`, `vec_scale` | the vector algebra of the solvers |
| `leapfrog`, `gather` | the unfused time step and the probes |

The solvers themselves (conjugate gradients, the block eigen-solver, the time
loop) are written once in `atomsim-core` against a small device interface.
The CPU implements the interface with threads, the GPU with these kernels, so
a GPU run executes the algorithm of the CPU reference step for step.

## State of the GPU backend in 0.1.0

What is verified:

- The node loop of the kernels (`kernels/cuda/src/rows.rs`, the code that is
  compiled to PTX) is compiled for the host by the test `kernel_logic` and
  agrees with the CPU operator to 13 digits, for every operator shape in use
  (3 x 3 stiffness, mass, scalar fields, the 3 x 1 and 1 x 3 couplings), with
  absent and partly filled elements.
- The solvers that drive the kernels pass their tests on the CPU device, and
  the kernels compile to PTX and load into the backend.

What is not yet verified: a run on a GPU. The comparison of the GPU against
the CPU (`cargo test -p atomsim-cuda`: the operator, static and modal
solutions against the direct solvers, explicit runs sample by sample) and the
throughput measurement (`atomsim bench --device cuda:0`) had not been run on
a GPU when this page was written. Until they are recorded here, check GPU
results with `atomsim validate --device cuda:0`.

On 128 CPU threads the explicit solver advances 33 million nodes per second
(a 240 x 60 x 60 um block of silicon, 2 um cells, 349 000 degrees of freedom).

## Building the kernels

```bash
scripts/build_kernels.sh         # writes crates/atomsim-cuda/ptx/atomsim_kernels.ptx
```

This needs the cuda-oxide toolchain (`cargo oxide`, Rust 1.99.1 with
`rustc-dev`, CUDA 13). The PTX targets `sm_80`, so one file serves GPUs from
Ampere to Blackwell. `ATOMSIM_PTX=/path/to/file.ptx` loads another PTX at run
time without relinking.
