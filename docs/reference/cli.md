# Command line

The `atomsim` command comes with the Python package (`pip install atomsim`
puts it beside the interpreter; `python -m atomsim` is the same), and builds
by itself from the source (`cargo build --release -p atomsim-cli`).

```text
atomsim info
atomsim materials [NAME]
atomsim run STUDY.json [--device DEVICE] [--out DIR]
atomsim validate [--device DEVICE] [--case NAME]
atomsim bench [--device DEVICE] [--n NX,NY,NZ] [--steps N] [--no-fused]
atomsim worker [--device DEVICE]
atomsim --help | --version
```

| Command | What it does |
|---|---|
| `info` | version and devices |
| `materials` | the library; with a name, the properties of one material as JSON |
| `run` | runs a [study](json-spec.md) and writes `meta.json`, one `.npy` per array and `fields.vtk` into `--out` (by default a folder named after the study file) |
| `validate` | runs the closed-form cases of the [validation record](../validation.md); `--case` runs one of them |
| `bench` | times the explicit time step on a block of silicon of `NX x NY x NZ` elements; `--no-fused` takes the operator and the update as two passes |
| `worker` | serves a device of this machine to another atomsim on its standard input and output: what `HOST:DEVICE` starts on `HOST` |

A `DEVICE` is:

| | |
|---|---|
| `cpu` | the CPU |
| `cuda:N`, `vulkan:N`, `metal:N` | a GPU (`atomsim info` lists them) |
| `auto` | a CUDA GPU, else a Vulkan or Metal one, else the CPU; small models stay on the CPU ([GPU backend](../guide/gpu.md)) |
| `HOST:DEVICE` | a device of another machine, reached with `ssh HOST atomsim worker --device DEVICE` |
| `local:DEVICE` | a device of this machine in a process of its own |
| `A+B` | several devices that share the grid, in equal shares or as `2*A+B` says |

The exit status is 0, 1 when a command fails (the error is on standard
error) and 2 for a wrong use: a command that does not exist, an option the
command does not have, an option without its value. Nothing runs then.

`validate` runs on the CPU unless a device is named. `ATOMSIM_WORKER` is
the command of a worker when it is not `atomsim` on the path, `ATOMSIM_SSH`
the command that reaches another machine (default `ssh -o BatchMode=yes`).

Standalone winding and sensor studies use empty grid axes. `atomsim run` saves their metadata and any arrays in the output folder. A VTK field file is produced for a spatial grid.
