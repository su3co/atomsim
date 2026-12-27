//! # atomsim-core
//!
//! Structural mechanics, acoustics and MEMS multiphysics on a structured
//! grid: the model, the elements, the solvers and the CPU reference engine
//! of atomsim.
//!
//! * [`grid`], [`geometry`], [`material`]: the rectilinear grid, shapes and
//!   their voxelisation, materials and their library.
//! * [`element`], [`blockop`]: brick element matrices and the lattice
//!   operator that applies them matrix-free or assembles them.
//! * [`sparse`], [`linsolve`], [`eigen`]: sparse matrices, direct and
//!   iterative solvers, eigen-solvers.

pub mod acoustic;
pub mod blockop;
pub mod connect;
pub mod damping;
pub mod device;
pub mod eigen;
pub mod element;
pub mod emech;
pub mod estat;
pub mod fatigue;
pub mod film_optics;
pub mod flow;
pub mod frame;
pub mod geometry;
pub mod grid;
pub mod io;
pub mod linsolve;
pub mod material;
pub mod magnetics;
pub mod mech;
pub mod model;
pub mod multibody;
pub mod multigrid;
pub mod nonlinear;
pub mod piezo;
pub mod plate;
mod planar;
pub mod rays;
pub mod remote;
pub mod revolution;
pub mod rom_loss;
pub mod run;
pub mod scalar;
pub mod sparse;
pub mod split;
pub mod thermal;
pub mod validation;

pub use grid::{Aabb, Grid};
pub use material::Material;
pub use model::{Model, ModelSpec, Region};
pub use scalar::Scalar;

/// Version of the crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
