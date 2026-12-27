"""Results of a study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Result:
    """Scalars and small tables in `meta`, fields in `arrays` (NumPy).

    Nodal fields have the shape (nx, ny, nz[, components]), element fields
    (nx - 1, ny - 1, nz - 1[, components]); complex fields are complex
    arrays. Every entry is also an attribute: `res.frequencies`,
    `res.displacement`.
    """

    def __init__(self, meta, arrays, study=None):
        self.meta = meta
        self.study = study
        self.arrays = {}
        complex_keys = _complex_keys(study)
        for k, a in arrays.items():
            if a.shape and a.shape[-1] == 2 and not np.iscomplexobj(a) and _is_complex(k, complex_keys):
                a = a[..., 0] + 1j * a[..., 1]
            self.arrays[k] = a
        g = meta["grid"]
        self.x, self.y, self.z = (np.asarray(g[k]) for k in "xyz")

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self.arrays:
            return self.arrays[name]
        if name in self.meta:
            v = self.meta[name]
            if name == "path_indices":
                return np.asarray(v, dtype=np.intp)
            return np.asarray(v, dtype=float) if isinstance(v, list) and v and all(isinstance(q, (int, float)) for q in v) else v
        raise AttributeError(f"this result has no {name!r}; it has {sorted(list(self.meta) + list(self.arrays))}")

    def __contains__(self, name):
        return name in self.arrays or name in self.meta

    def __repr__(self):
        return f"Result(meta={sorted(self.meta)}, arrays={ {k: v.shape for k, v in self.arrays.items()} })"

    @property
    def nodes(self):
        """Node coordinates, shape (nx, ny, nz, 3)."""
        return np.stack(np.meshgrid(self.x, self.y, self.z, indexing="ij"), axis=-1)

    @property
    def centers(self):
        """Element centres, shape (nx - 1, ny - 1, nz - 1, 3)."""
        c = [0.5 * (v[1:] + v[:-1]) for v in (self.x, self.y, self.z)]
        return np.stack(np.meshgrid(*c, indexing="ij"), axis=-1)

    @property
    def solid(self):
        """Mask of the filled elements."""
        return self.arrays["material"] > 0

    def node_index(self, point):
        """Indices (i, j, k) of the node nearest to a point."""
        return tuple(int(np.argmin(np.abs(v - p))) for v, p in zip((self.x, self.y, self.z), point))

    def at(self, name, point):
        """Value of a nodal field at the node nearest to a point."""
        return self.arrays[name][self.node_index(point)]

    def save(self, folder):
        """Write `meta.json` and one `.npy` file per array into a folder."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=1))
        for k, a in self.arrays.items():
            np.save(folder / f"{k}.npy", a)
        return folder

    @classmethod
    def load(cls, folder, study=None):
        """Read a folder written by `save` or by `atomsim run --out`:
        `meta.json` and one `.npy` file per array. `study` (the study dict,
        or the path of the study file) tells which arrays written by the
        command-line program are complex."""
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        if isinstance(study, (str, Path)):
            study = json.loads(Path(study).read_text())["study"]
        arrays = {f.stem: np.load(f) for f in sorted(folder.glob("*.npy"))}
        return cls(meta, arrays, study)

    def to_vtk(self, path, scale=1.0):
        """Write the real nodal and element fields as a legacy VTK
        rectilinear grid (ParaView). Complex fields are written as real part
        and magnitude, mode sets as one field per mode."""
        nn = (len(self.x), len(self.y), len(self.z))
        ne = tuple(n - 1 for n in nn)
        with open(path, "wb") as f:
            f.write(f"# vtk DataFile Version 3.0\natomsim\nBINARY\nDATASET RECTILINEAR_GRID\nDIMENSIONS {nn[0]} {nn[1]} {nn[2]}\n".encode())
            for name, v in zip("XYZ", (self.x, self.y, self.z)):
                f.write(f"{name}_COORDINATES {len(v)} double\n".encode())
                f.write(np.asarray(v * scale, dtype=">f8").tobytes())
                f.write(b"\n")
            for cells, dims in ((False, nn), (True, ne)):
                f.write(f"{'CELL_DATA' if cells else 'POINT_DATA'} {dims[0] * dims[1] * dims[2]}\n".encode())
                for key, a in self.arrays.items():
                    fields = []
                    if a.shape[:3] == dims:
                        fields = [(key, a)]
                    elif a.ndim >= 4 and a.shape[1:4] == dims:
                        fields = [(f"{key}_{m}", a[m]) for m in range(a.shape[0])]
                    for nm, arr in fields:
                        parts = [(nm + "_re", arr.real), (nm + "_abs", np.abs(arr))] if np.iscomplexobj(arr) else [(nm, arr)]
                        for pn, p in parts:
                            comps = 1 if p.ndim == 3 else p.shape[3]
                            if comps > 9:
                                continue
                            f.write((f"VECTORS {pn} double\n" if comps == 3 else f"SCALARS {pn} double {comps}\nLOOKUP_TABLE default\n").encode())
                            # VTK runs x fastest
                            f.write(np.asarray(p.reshape(dims + (comps,)).transpose(2, 1, 0, 3), dtype=">f8").tobytes())
                            f.write(b"\n")
        return path


def _complex_keys(study):
    t = (study or {}).get("type")
    if t == "harmonic":
        return ("probe_", "displacement_", "connector_motion")
    if t == "bias_response":
        return ("admittance", "probe_")
    if t == "thermoviscous":
        return ("rates", "probe_", "pressure_", "temperature_", "velocity_")
    if t == "frame":
        return ("displacement",) if (study or {}).get("analysis") == "harmonic" else ()
    if t == "acoustic":
        # (the time-domain study returns real probes and fields)
        return ("probe_", "pressure_", "displacement_", "far_pressure") if (study or {}).get("analysis") == "harmonic" else ()
    if t == "piezo":
        # (the probes and fields of the frequency response are complex, those of a transient run real)
        return ("admittance", "probe_", "displacement_") if (study or {}).get("analysis") == "admittance" else ("admittance",)
    return ()


def _is_complex(key, prefixes):
    return any(key.startswith(p) for p in prefixes)
