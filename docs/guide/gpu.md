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

The backend has been run on an NVIDIA RTX PRO 6000 Blackwell (CUDA 13,
double precision):

- `cargo test -p atomsim-cuda` passes: the operator on the GPU equals the
  CPU operator, the static and modal solutions equal those of the direct
  solvers, and explicit runs agree with the CPU sample by sample.
- `atomsim validate --device cuda:0` passes its 20 checks with the values
  of the CPU run: the cases that iterate or step in time run on the GPU.
- The node loop of the kernels (`kernels/cuda/src/rows.rs`, the code that is
  compiled to PTX) is also compiled for the host by the test `kernel_logic`
  and agrees with the CPU operator to 13 digits, for every operator shape in
  use (3 x 3 stiffness, mass, scalar fields, the 3 x 1 and 1 x 3 couplings),
  with absent and partly filled elements. That test needs no GPU and runs
  everywhere.

Throughput of the explicit solver (`atomsim bench --device cuda:0 --n
NX,NY,NZ --steps 200`), in node updates per second:

| Grid | Degrees of freedom | GPU | 128 CPU threads |
|---|---|---|---|
| 100 x 100 x 50 elements | 1.6 million | 998 million | |
| 200 x 200 x 100 | 12.2 million | 902 million | 112 million |
| 320 x 320 x 160 | 49.8 million | 901 million | |

The step fused with the operator (one kernel launch per step) gives these
numbers; with separate launches for the operator and the update
(`--no-fused`) the middle grid runs at 827 million. The GPU is eight times as
fast as the 128 threads on that grid, and holds its rate up to 50 million
degrees of freedom. A small model does not gain: `device="auto"` keeps it on
the CPU.

Not run yet: a second GPU model, and GPUs of other vendors (the backend is
CUDA only).

## Building the kernels

```bash
scripts/build_kernels.sh         # writes crates/atomsim-cuda/ptx/atomsim_kernels.ptx
```

This needs the cuda-oxide toolchain (`cargo oxide`, Rust 1.99.1 with
`rustc-dev`, CUDA 13). The PTX targets `sm_80`, so one file serves GPUs from
Ampere to Blackwell. `ATOMSIM_PTX=/path/to/file.ptx` loads another PTX at run
time without relinking.
