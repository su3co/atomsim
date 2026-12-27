//! The model: a grid, materials and the bodies painted onto the grid, and
//! the regions that boundary conditions, loads, terminals and probes refer
//! to.

use crate::geometry::Shape;
use crate::grid::{Aabb, Grid};
use crate::material::{Material, library};
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// How the grid is given.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GridSpec {
    /// Explicit grid lines.
    Lines { x: Vec<f64>, y: Vec<f64>, z: Vec<f64> },
    /// A box meshed with cells no larger than `cell`, with grid lines on the
    /// flat faces of the bodies (`snap`, on by default).
    Auto {
        min: [f64; 3],
        max: [f64; 3],
        cell: CellSize,
        #[serde(default = "yes")]
        snap: bool,
    },
}

fn yes() -> bool {
    true
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CellSize {
    Uniform(f64),
    PerAxis([f64; 3]),
}

impl CellSize {
    pub fn xyz(&self) -> [f64; 3] {
        match self {
            CellSize::Uniform(h) => [*h; 3],
            CellSize::PerAxis(h) => *h,
        }
    }
}

/// A shape filled with a material. Later bodies paint over earlier ones; the
/// material `"void"` carves.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Body {
    #[serde(flatten)]
    pub shape: Shape,
    pub material: String,
}

fn default_min_fill() -> f64 {
    1e-3
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelSpec {
    pub grid: GridSpec,
    /// Materials by name; names missing here are taken from the library.
    #[serde(default)]
    pub materials: BTreeMap<String, Material>,
    pub bodies: Vec<Body>,
    /// Cells filled to less than this fraction are left empty.
    #[serde(default = "default_min_fill")]
    pub min_fill: f64,
    /// The temperature (K) at which the properties of the materials are
    /// taken, through their temperature coefficients; 293.15 K without it.
    #[serde(default)]
    pub temperature: Option<f64>,
}

impl Default for ModelSpec {
    /// No grid and no bodies: the model of a study that brings its own
    /// structure (a frame, a plate).
    fn default() -> Self {
        ModelSpec { grid: GridSpec::Lines { x: vec![], y: vec![], z: vec![] }, materials: BTreeMap::new(), bodies: vec![], min_fill: default_min_fill(), temperature: None }
    }
}

/// A voxelised model.
#[derive(Clone, Debug)]
pub struct Model {
    pub grid: Grid,
    /// Materials; element material `m > 0` is `materials[m - 1]`.
    pub materials: Vec<Material>,
    /// Material of each element (0: empty).
    pub mat: Vec<u16>,
    /// Filled fraction of each element.
    pub fill: Vec<f32>,
}

impl Model {
    pub fn build(spec: &ModelSpec) -> Result<Model> {
        Self::voxelize(spec, false)
    }

    pub(crate) fn voxelize(spec: &ModelSpec, allow_empty: bool) -> Result<Model> {
        // materials in order of first use
        let mut materials: Vec<Material> = vec![];
        let mut ids: BTreeMap<String, u16> = BTreeMap::new();
        for b in &spec.bodies {
            if b.material == "void" || ids.contains_key(&b.material) {
                continue;
            }
            let mut m = match spec.materials.get(&b.material) {
                Some(m) => m.clone(),
                None => library(&b.material).ok_or_else(|| anyhow!("unknown material {:?}: define it under \"materials\" or use a library name", b.material))?,
            };
            m.name = b.material.clone();
            m.check()?;
            if let Some(t) = spec.temperature {
                m = m.at_temperature(t);
            }
            materials.push(m);
            ids.insert(b.material.clone(), materials.len() as u16);
        }
        let grid = match &spec.grid {
            GridSpec::Lines { x, y, z } => Grid::new(x.clone(), y.clone(), z.clone())?,
            GridSpec::Auto { min, max, cell, snap } => {
                let mut lines: [Vec<f64>; 3] = Default::default();
                if *snap {
                    for b in &spec.bodies {
                        let s = b.shape.snap_lines();
                        for a in 0..3 {
                            lines[a].extend_from_slice(&s[a]);
                        }
                    }
                }
                Grid::auto(*min, *max, cell.xyz(), &lines)?
            }
        };
        let mut mat = vec![0u16; grid.n_elems()];
        let mut fill = vec![0f32; grid.n_elems()];
        for b in &spec.bodies {
            if b.material == "void" {
                b.shape.coverage(&grid, |e, c| {
                    fill[e] *= (1.0 - c) as f32;
                });
                continue;
            }
            let id = ids[&b.material];
            b.shape.coverage(&grid, |e, c| {
                let c = c as f32;
                if mat[e] == 0 || fill[e] == 0.0 {
                    mat[e] = id;
                    fill[e] = c;
                } else if mat[e] == id {
                    fill[e] = (fill[e] + c).min(1.0);
                } else if c >= 0.5 {
                    mat[e] = id;
                    fill[e] = (fill[e] + c).min(1.0);
                } else {
                    fill[e] = (fill[e] + c).min(1.0);
                }
            });
        }
        for e in 0..mat.len() {
            if (fill[e] as f64) < spec.min_fill {
                mat[e] = 0;
                fill[e] = 0.0;
            } else if fill[e] > 1.0 - 1e-6 {
                fill[e] = 1.0;
            }
        }
        if !allow_empty && mat.iter().all(|m| *m == 0) {
            bail!("the model is empty: no body overlaps the grid");
        }
        Ok(Model { grid, materials, mat, fill })
    }

    /// The material of element `e`, if any.
    #[inline]
    pub fn material(&self, e: usize) -> Option<&Material> {
        match self.mat[e] {
            0 => None,
            m => Some(&self.materials[m as usize - 1]),
        }
    }
    pub fn material_id(&self, name: &str) -> Option<u16> {
        self.materials.iter().position(|m| m.name == name).map(|i| i as u16 + 1)
    }
    #[inline]
    pub fn is_solid(&self, e: usize) -> bool {
        self.material(e).is_some_and(|m| m.is_solid())
    }
    #[inline]
    pub fn is_fluid(&self, e: usize) -> bool {
        self.material(e).is_some_and(|m| m.is_fluid())
    }

    /// The model with the frames of its porous absorbers as solids, each
    /// with the stiffness of the frame in vacuum, its density and its loss
    /// factor: the structure of a study in which the frames move (Biot's
    /// model; the fluid in their pores stays with the model itself). None
    /// when no porous material has a frame.
    pub fn framed(&self) -> Option<Model> {
        if !self.materials.iter().any(|m| m.frame().is_some()) {
            return None;
        }
        let mut model = self.clone();
        for m in model.materials.iter_mut() {
            if let Some(f) = m.frame().cloned() {
                m.stiffness = Some(crate::material::isotropic_stiffness(f.young, f.poisson));
                m.density = f.density;
                m.loss_factor = f.loss_factor;
            }
        }
        Some(model)
    }
    /// Volume of the elements of each material.
    pub fn volumes(&self) -> Vec<f64> {
        let mut v = vec![0.0; self.materials.len()];
        for e in 0..self.mat.len() {
            if self.mat[e] > 0 {
                v[self.mat[e] as usize - 1] += self.grid.elem_volume(e) * self.fill[e] as f64;
            }
        }
        v
    }
    /// Total mass.
    pub fn mass(&self) -> f64 {
        self.volumes().iter().zip(&self.materials).map(|(v, m)| v * m.density).sum()
    }
}

/// A set of nodes, elements or faces: everything inside a box (the whole
/// model when absent), optionally restricted to one material.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Region {
    #[serde(default)]
    pub min: Option<[f64; 3]>,
    #[serde(default)]
    pub max: Option<[f64; 3]>,
    #[serde(default)]
    pub material: Option<String>,
}

impl Region {
    pub fn all() -> Region {
        Region::default()
    }
    pub fn boxed(min: [f64; 3], max: [f64; 3]) -> Region {
        Region { min: Some(min), max: Some(max), material: None }
    }
    pub fn of_material(name: &str) -> Region {
        Region { min: None, max: None, material: Some(name.into()) }
    }
    pub fn aabb(&self) -> Aabb {
        Aabb { min: self.min.unwrap_or([f64::NEG_INFINITY; 3]), max: self.max.unwrap_or([f64::INFINITY; 3]) }
    }

    /// Elements whose centre lies in the region (and that are of its
    /// material).
    pub fn elements(&self, model: &Model) -> Result<Vec<usize>> {
        let bx = self.aabb();
        let id = match &self.material {
            Some(n) => Some(model.material_id(n).ok_or_else(|| anyhow!("region refers to material {n:?}, which the model does not use"))?),
            None => None,
        };
        Ok((0..model.grid.n_elems()).filter(|&e| id.is_none_or(|i| model.mat[e] == i) && bx.contains(model.grid.elem_center(e), 0.0)).collect())
    }

    /// Nodes inside the box. With a material, only the nodes of elements of
    /// that material; `allowed` restricts the result further (the active
    /// nodes of a field).
    pub fn nodes(&self, model: &Model, allowed: Option<&[bool]>) -> Result<Vec<usize>> {
        let bx = self.aabb();
        let tol = model.grid.tol();
        let of_mat: Option<Vec<bool>> = match &self.material {
            Some(n) => {
                let id = model.material_id(n).ok_or_else(|| anyhow!("region refers to material {n:?}, which the model does not use"))?;
                let mut m = vec![false; model.grid.n_nodes()];
                for e in 0..model.grid.n_elems() {
                    if model.mat[e] == id {
                        for nd in model.grid.elem_nodes(e) {
                            m[nd] = true;
                        }
                    }
                }
                Some(m)
            }
            None => None,
        };
        Ok((0..model.grid.n_nodes()).filter(|&n| allowed.is_none_or(|a| a[n]) && of_mat.as_ref().is_none_or(|m| m[n]) && bx.contains(model.grid.node_pos(n), tol)).collect())
    }
}

/// One of the six face directions of a brick: axis and side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaceDir {
    pub axis: usize,
    /// true: the face with the outward normal along +axis
    pub plus: bool,
}

impl FaceDir {
    pub fn parse(s: &str) -> Result<FaceDir> {
        let axis = match s.chars().next() {
            Some('x') | Some('X') => 0,
            Some('y') | Some('Y') => 1,
            Some('z') | Some('Z') => 2,
            _ => bail!("face direction {s:?}: expected one of x+, x-, y+, y-, z+, z-"),
        };
        let plus = match s.chars().nth(1) {
            Some('+') => true,
            Some('-') => false,
            _ => bail!("face direction {s:?}: expected one of x+, x-, y+, y-, z+, z-"),
        };
        Ok(FaceDir { axis, plus })
    }
    /// The four local nodes of the face.
    pub fn local_nodes(&self) -> [usize; 4] {
        let mut out = [0; 4];
        let mut q = 0;
        for a in 0..8usize {
            if ((a >> self.axis) & 1 == 1) == self.plus {
                out[q] = a;
                q += 1;
            }
        }
        out
    }
    pub fn normal(&self) -> [f64; 3] {
        let mut n = [0.0; 3];
        n[self.axis] = if self.plus { 1.0 } else { -1.0 };
        n
    }
}

/// The neighbour of element `e` across the face `dir`, if inside the grid.
pub fn neighbour(grid: &Grid, e: usize, dir: FaceDir) -> Option<usize> {
    let mut ijk = grid.elem_ijk(e);
    let ne = grid.ne();
    if dir.plus {
        if ijk[dir.axis] + 1 >= ne[dir.axis] {
            return None;
        }
        ijk[dir.axis] += 1;
    } else {
        if ijk[dir.axis] == 0 {
            return None;
        }
        ijk[dir.axis] -= 1;
    }
    Some(grid.elem(ijk[0], ijk[1], ijk[2]))
}

/// Area of the face `dir` of element `e`.
pub fn face_area(grid: &Grid, e: usize, dir: FaceDir) -> f64 {
    let h = grid.elem_size(e);
    h[(dir.axis + 1) % 3] * h[(dir.axis + 2) % 3]
}

/// Centre of the face `dir` of element `e`.
pub fn face_center(grid: &Grid, e: usize, dir: FaceDir) -> [f64; 3] {
    let mut c = grid.elem_center(e);
    let h = grid.elem_size(e);
    c[dir.axis] += if dir.plus { 0.5 * h[dir.axis] } else { -0.5 * h[dir.axis] };
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(json: &str) -> ModelSpec {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn builds_a_layered_model() {
        let m = Model::build(&spec(
            r#"{"grid": {"min": [0,0,0], "max": [10e-6, 4e-6, 3e-6], "cell": 1e-6},
                "bodies": [
                  {"type": "box", "min": [0,0,0], "max": [10e-6, 4e-6, 2e-6], "material": "silicon"},
                  {"type": "box", "min": [2e-6,0,2e-6], "max": [8e-6, 4e-6, 2.5e-6], "material": "aln"},
                  {"type": "cylinder", "center": [5e-6, 2e-6], "radius": 1e-6, "span": [0, 3e-6], "material": "void"}
                ]}"#,
        ))
        .unwrap();
        // the nitride top face is a grid line
        assert!(m.grid.z.iter().any(|z| (z - 2.5e-6).abs() < 1e-15));
        let v = m.volumes();
        let hole = std::f64::consts::PI * 1e-12;
        assert!((v[0] - (80e-18 - hole * 2e-6)).abs() < 1e-3 * 80e-18, "{}", v[0]);
        assert!((v[1] - (12e-18 - hole * 0.5e-6)).abs() < 1e-3 * 12e-18);
        assert_eq!(m.materials[1].name, "aln");
        assert!(m.materials[1].piezo.is_some());
        let top = Region { min: Some([0.0, 0.0, 2.5e-6]), max: Some([1.0, 1.0, 2.5e-6]), material: Some("aln".into()) };
        let nodes = top.nodes(&m, None).unwrap();
        assert!(!nodes.is_empty());
        assert!(nodes.iter().all(|n| (m.grid.node_pos(*n)[2] - 2.5e-6).abs() < 1e-15));
    }

    #[test]
    fn unknown_materials_are_reported() {
        let e = Model::build(&spec(r#"{"grid": {"min": [0,0,0], "max": [1,1,1], "cell": 0.5}, "bodies": [{"type": "box", "min": [0,0,0], "max": [1,1,1], "material": "unobtainium"}]}"#));
        assert!(format!("{:#}", e.unwrap_err()).contains("unobtainium"));
    }
}
