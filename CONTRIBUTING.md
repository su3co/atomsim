# Contributing to atomsim

## Layout

| Path | What |
|---|---|
| `crates/atomsim-core` | model, elements, lattice operator, solvers, the physics, the CPU device |
| `crates/atomsim-cuda` | CUDA device: embedded PTX and its host side |
| `crates/atomsim-wgpu` | Vulkan and Metal device: WGSL kernels through wgpu |
| `crates/atomsim-cli` | the `atomsim` command |
| `crates/atomsim-py` | Python extension module `atomsim._core` |
| `kernels/cuda` | the GPU kernels in Rust (cuda-oxide), a standalone project |
| `python/atomsim` | the Python package |
| `examples`, `tests` | worked devices and the Python tests that run them |
| `docs` | the documentation, built into the website |

## Checks before a change is merged

```bash
cargo test -p atomsim-core                 # unit tests, the validation suite (in double and in single precision) and the kernel node loop on the host
cargo build --release -p atomsim-cli && ./target/release/atomsim validate
maturin develop --release && python -m pytest tests
```

On a machine with an NVIDIA GPU, also:

```bash
cargo test -p atomsim-cuda                 # the GPU against the CPU
ATOMSIM_WGPU_DEVICE=vulkan:0 cargo test -p atomsim-wgpu   # a Vulkan or Metal GPU against the CPU (skipped unless a device is named; auto takes the first)
ATOMSIM_WGPU_SINGLE=1 ATOMSIM_WGPU_DEVICE=vulkan:0 cargo test -p atomsim-wgpu   # the same in single precision: the arithmetic of a Metal GPU on any Vulkan device
atomsim validate --device cuda:0           # built with --features cuda
```

## Rules

- Every capability has a check against a closed-form result, in the unit
  tests and, when it is user-facing, in `validation.rs`.
- A solver that runs on a device is written against `device::Device`, never
  twice.
- A change of `kernels/cuda` is followed by `scripts/build_kernels.sh`, and
  the PTX is committed with it.
- Numbers in the documentation are the output of a script in the repository
  (`scripts/make_figures.py`, the examples, `atomsim validate`).
- Nothing committed names machines, user names or internal paths.
