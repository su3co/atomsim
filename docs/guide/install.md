# Installing

atomsim 0.1.0 is built from source. It needs Rust 1.99.1 (the repository pins
it in `rust-toolchain.toml`) and Python 3.10 or newer.

```bash
git clone https://github.com/su3co/atomsim && cd atomsim
python -m venv .venv && source .venv/bin/activate
pip install maturin numpy
maturin develop --release                    # the Python package, CPU only
cargo build --release -p atomsim-cli         # the `atomsim` command
```

Check the build:

```bash
python -c "import atomsim as am; print(am.__version__, am.devices())"
atomsim validate
```

`atomsim validate` runs the closed-form cases of the
[validation record](../validation.md) and must end with every check passed.

## With GPUs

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

## Optional Python packages

| Package | For |
|---|---|
| `matplotlib` | `atomsim.plot` |
| `gdsfactory` | `Model.from_gdsfactory` |
| `electronsim` | simulating the equivalent circuits of [circuits](circuits.md) |
| `pytest` | the test suite (`python -m pytest tests`) |
