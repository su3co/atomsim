# Command line

The `atomsim` command comes with the Python package (`pip install atomsim`
puts it beside the interpreter; `python -m atomsim` is the same), and builds
by itself from the source (`cargo build --release -p atomsim-cli`).

```text
atomsim info
atomsim materials [NAME]
atomsim run STUDY.json [--device cpu|cuda[:N]|vulkan[:N]|metal[:N]|auto] [--out DIR]
atomsim validate [--device ...] [--case NAME]
atomsim bench [--device ...] [--n NX,NY,NZ] [--steps N]
```

| Command | What it does |
|---|---|
| `info` | version and devices |
| `materials` | the library; with a name, the properties of one material as JSON |
| `run` | runs a [study](json-spec.md) and writes `meta.json`, one `.npy` per array and `fields.vtk` into `--out` (by default a folder named after the study file) |
| `validate` | runs the closed-form cases of the [validation record](../validation.md); `--case` runs one of them |
| `bench` | times the explicit time step on a block of silicon of `NX x NY x NZ` elements |

`--device auto` keeps small models on the CPU ([GPU backend](../guide/gpu.md)).
`validate` runs on the CPU unless a device is named.
