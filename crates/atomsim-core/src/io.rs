//! Result files: NumPy `.npy` arrays and legacy VTK rectilinear grids
//! (ParaView, VisIt).

use crate::grid::Grid;
use crate::run::{Array, Output};
use anyhow::{Context, Result};
use std::io::Write;
use std::path::Path;

/// Write an array as a NumPy `.npy` file (version 1.0, little-endian f64).
pub fn write_npy(path: &Path, a: &Array) -> Result<()> {
    let shape = a.shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ");
    let shape = if a.shape.len() == 1 { format!("{shape},") } else { shape };
    let mut header = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({shape}), }}");
    // magic (6) + version (2) + header length (2) + header, padded to 64 bytes
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    for v in &a.data {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

/// Write the results of a study into a folder: `meta.json`, one `.npy` per
/// array, and, for spatial grids, `fields.vtk` with every nodal and element field.
pub fn write_output<'a>(dir: &Path, out: &Output, grid: impl Into<Option<&'a Grid>>) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&out.meta)?)?;
    for (name, a) in &out.arrays {
        write_npy(&dir.join(format!("{name}.npy")), a)?;
    }
    let vtk = dir.join("fields.vtk");
    if let Some(grid) = grid.into() {
        return write_vtk(&vtk, out, grid);
    }
    // A reused output directory may hold a field file from a spatial run.
    match std::fs::remove_file(vtk) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Write the nodal and element fields of an output as a legacy VTK
/// rectilinear grid (binary). Complex fields are written as their real part
/// and magnitude; mode sets as one field per mode.
pub fn write_vtk(path: &Path, out: &Output, grid: &Grid) -> Result<()> {
    let [nx, ny, nz] = grid.nn();
    let [ex, ey, ez] = grid.ne();
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?);
    writeln!(f, "# vtk DataFile Version 3.0\natomsim\nBINARY\nDATASET RECTILINEAR_GRID\nDIMENSIONS {nx} {ny} {nz}")?;
    for (name, v) in [("X", &grid.x), ("Y", &grid.y), ("Z", &grid.z)] {
        writeln!(f, "{name}_COORDINATES {} double", v.len())?;
        for c in v {
            f.write_all(&c.to_be_bytes())?;
        }
        writeln!(f)?;
    }
    // VTK runs x fastest; the arrays here run z fastest
    let field = |f: &mut std::io::BufWriter<std::fs::File>, name: &str, data: &[f64], dims: [usize; 3], comps: usize, stride: usize, offset: usize| -> Result<()> {
        if comps == 3 {
            writeln!(f, "VECTORS {name} double")?;
        } else {
            writeln!(f, "SCALARS {name} double {comps}\nLOOKUP_TABLE default")?;
        }
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let n = (i * dims[1] + j) * dims[2] + k;
                    for c in 0..comps {
                        f.write_all(&data[offset + n * stride + c].to_be_bytes())?;
                    }
                }
            }
        }
        writeln!(f)?;
        Ok(())
    };
    let clean = |s: &str| s.replace([' ', '/'], "_");
    for (cells, dims) in [(false, [nx, ny, nz]), (true, [ex, ey, ez])] {
        let count = dims[0] * dims[1] * dims[2];
        writeln!(f, "{} {count}", if cells { "CELL_DATA" } else { "POINT_DATA" })?;
        for (name, a) in &out.arrays {
            let s = &a.shape;
            let name = clean(name);
            let matches = |at: usize| s.len() >= at + 3 && s[at..at + 3] == dims;
            if matches(0) {
                match &s[3..] {
                    [] => field(&mut f, &name, &a.data, dims, 1, 1, 0)?,
                    [c] if *c <= 9 => field(&mut f, &name, &a.data, dims, *c, *c, 0)?,
                    // complex: real part and magnitude
                    [2] | [_, 2] => {
                        let c = if s.len() == 4 { 1 } else { s[3] };
                        let re: Vec<f64> = a.data.chunks(2).map(|v| v[0]).collect();
                        let mag: Vec<f64> = a.data.chunks(2).map(|v| v[0].hypot(v[1])).collect();
                        field(&mut f, &format!("{name}_re"), &re, dims, c, c, 0)?;
                        field(&mut f, &format!("{name}_abs"), &mag, dims, c, c, 0)?;
                    }
                    _ => {}
                }
            } else if matches(1) {
                // a set of fields (modes): one per entry
                let c = if s.len() == 5 { s[4] } else { 1 };
                for m in 0..s[0] {
                    field(&mut f, &format!("{name}_{m}"), &a.data, dims, c, c, m * count * c)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_header_is_aligned() {
        let dir = std::env::temp_dir().join(format!("atomsim-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.npy");
        write_npy(&p, &Array { shape: vec![2, 3], data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0] }).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(&bytes[..6], b"\x93NUMPY");
        let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + hlen) % 64, 0);
        assert_eq!(bytes.len(), 10 + hlen + 48);
        assert_eq!(f64::from_le_bytes(bytes[10 + hlen + 40..].try_into().unwrap()), 6.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
