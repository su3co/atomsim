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

## Two backends

| Device string | GPUs | Kernels | Arithmetic |
|---|---|---|---|
| `cuda:N` | NVIDIA | Rust compiled to PTX (cuda-oxide), crate `atomsim-cuda` | double precision |
| `vulkan:N` | AMD, NVIDIA and Intel, through their Vulkan drivers | WGSL through wgpu, crate `atomsim-wgpu` | double precision |
| `metal:N` | Apple | the same WGSL kernels through wgpu | single precision (Metal has no doubles) |

`atomsim.devices()` and `atomsim info` list what a machine has. `device="auto"`
takes a CUDA GPU when there is one, else a Vulkan or Metal GPU, else the CPU
(and stays on the CPU for small models, as above). The Linux wheels carry
both backends and the macOS wheels the Metal one; the drivers are opened at
run time, so a wheel also runs on a machine without any GPU. A driver is
asked for its devices once, the first time they are needed: `vulkan:0` names
the same GPU for as long as the program runs.

On a GPU in single precision the numbers still cross to the host as doubles,
and each solver does what single precision allows:

- explicit time stepping runs as it is (a wave run agrees with the CPU to
  2e-7 of its amplitude after 200 steps);
- the conjugate gradients are refined in double precision: the GPU solves
  for corrections, the CPU takes the residual of their sum in double
  precision, and the tolerance is compared with that true residual (down to
  the rounding of its own evaluation, where the solve ends as converged).
  On a compact structure the static solution then meets the same tolerance
  as on a GPU with doubles (2e-11 from the direct solver in the test of the
  backend). A slender one takes several rounds of corrections and with them
  more iterations than in double precision (the stub of the validation, 25
  times longer than thick, is such a case and passes). On a thin one (a beam
  a hundred times longer than thick: a condition number beyond what single
  precision resolves) the corrections stop gaining, and the solve ends with
  an error that says so and names the direct solver;
- the block eigen-solver is refused with an error that says so (single
  precision would leave it three digits of a frequency).

`method="auto"` therefore takes the direct solver on the CPU for static and
modal studies on such a device, and the device for explicit runs.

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

| GPU | Backend | `cargo test` of the backend | `atomsim validate` on the device |
|---|---|---|---|
| NVIDIA RTX PRO 6000 Blackwell (x86-64, Linux) | `cuda:0` | passes | 20 of 20 checks |
| the same card | `vulkan:0` | passes | 20 of 20 checks |
| NVIDIA GB10 (arm64, Linux) | `cuda:0` | | 20 of 20 checks |
| the same GPU | `vulkan:0` | | 20 of 20 checks |
| AMD Radeon 8065S, integrated (x86-64, Linux, RADV) | `vulkan:0` | passes | 20 of 20 checks |
| Apple M4 Pro (macOS) | `metal:0`, single precision | passes | 18 of 18 checks (the two of the block eigen-solver do not apply) |

The `atomsim validate` column is from the wheels the release workflow
builds (Linux x86-64 and arm64, macOS arm64), each installed in a clean
environment on a machine with that GPU. The Metal row's arithmetic, single
precision, is also run on the CPU by the tests of `atomsim-core` on every
platform, and on any Vulkan device with `ATOMSIM_WGPU_SINGLE=1`.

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
with the operator (one kernel launch per step) gives these numbers; with
separate launches for the operator and the update (`--no-fused`) the middle
grid runs at 842 (CUDA) and 755 (Vulkan). A small model does not gain:
`device="auto"` keeps it on the CPU.

Not run yet: Intel GPUs, the Vulkan backend on Windows (the Windows wheel is
CPU only) and a run on more than one GPU.

## Building the kernels

The WGSL kernels need no build step. The CUDA ones:

```bash
scripts/build_kernels.sh         # writes crates/atomsim-cuda/ptx/atomsim_kernels.ptx
```

This needs the cuda-oxide toolchain (`cargo oxide`, Rust 1.99.1 with
`rustc-dev`, CUDA 13). The PTX targets `sm_80`, so one file serves GPUs from
Ampere to Blackwell. `ATOMSIM_PTX=/path/to/file.ptx` loads another PTX at run
time without relinking.
