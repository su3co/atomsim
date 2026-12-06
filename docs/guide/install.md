# Installing

```bash
pip install atomsim
```

There are wheels for Linux (x86-64 and arm64, glibc 2.28 or newer), macOS
(Apple silicon and Intel) and Windows (x86-64), for Python 3.10 and newer.
The package holds the Python API and the `atomsim` command.

| Wheel | GPU backends in it |
|---|---|
| Linux | CUDA (NVIDIA, driver for CUDA 13) and Vulkan (AMD, NVIDIA, Intel) |
| macOS | Metal (Apple GPUs; single precision, see [GPU backend](gpu.md)) |
| Windows | Vulkan (AMD, NVIDIA, Intel) |

The drivers are opened at run time: a wheel also runs on a machine without a
GPU, and nothing has to be installed for a GPU beyond its own driver.
CUDA needs an NVIDIA GPU of compute capability 8.0 or later (Ampere, Ada,
Hopper, Blackwell) and the driver of CUDA 13 (version 580 or later). Vulkan
computes in double precision, so it needs a GPU whose driver offers it; Metal
computes in single precision ([GPU backend](gpu.md)).

Check the installation:

```bash
python -c "import atomsim as am; print(am.__version__, am.devices())"
atomsim validate
```

`atomsim validate` runs the closed-form cases of the
[validation record](../validation.md) and must end with every check passed;
`--device cuda:0` (or `vulkan:0`, `metal:0`) runs them on a GPU.

## From source

It needs Rust 1.99.1 (the repository pins it in `rust-toolchain.toml`) and
Python 3.10 or newer.

```bash
git clone https://github.com/su3co/atomsim && cd atomsim
python -m venv .venv && source .venv/bin/activate
pip install maturin numpy
maturin develop --release                    # the Python package with the `atomsim` command, CPU only
cargo build --release -p atomsim-cli         # the `atomsim` program alone
```

### With GPUs

```bash
maturin develop --release --features cuda,vulkan            # Linux
cargo build --release -p atomsim-cli --features cuda,vulkan
atomsim info                                                # the devices of this machine
atomsim validate --device cuda:0                            # or vulkan:0
```

```bash
maturin develop --release --features metal                  # macOS
cargo build --release -p atomsim-cli --features metal
atomsim validate --device metal:0
```

The Vulkan and Metal backend (`vulkan`, `metal`) needs nothing to build: its
kernels are compiled at start-up for the driver the machine has (AMD, NVIDIA
and Intel GPUs through Vulkan, Apple GPUs through Metal).

The CUDA build needs the CUDA 13 toolkit (for the driver interface; no
compiler is involved) and a GPU of the Ampere generation or newer. The
kernels are committed as PTX in `crates/atomsim-cuda/ptx`, so a build does not
need the kernel compiler. To change the kernels, see
[GPU backend](gpu.md#building-the-kernels).

### Devices of other machines

A device string may name a GPU of another machine (`"lab-b:cuda:0"`), alone
or sharing a grid with others. That machine needs atomsim installed in the
same version, the `atomsim` command on the path of a non-interactive ssh
session (or its location in `ATOMSIM_WORKER` on the machine that runs the
study), and an ssh key that logs in without a prompt. Check it with

```bash
atomsim validate --device lab-b:cuda:0 --case thin-plate-multigrid
```

See [several devices](gpu.md#several-devices).

## Optional Python packages

| Package | For |
|---|---|
| `matplotlib` | `atomsim.plot` |
| `gdsfactory` | `Model.from_gdsfactory` |
| `electronsim` | simulating the equivalent circuits of [circuits](circuits.md) |
| `pytest` | the test suite (`python -m pytest tests`) |
