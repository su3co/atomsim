//! Python extension module `atomsim._core`.

use atomsim_cli::devices;
use atomsim_core::device::Device;
use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn err(e: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{e:#}"))
}

/// What went wrong: with the device named (a ValueError in Python), or in the study.
enum Failure {
    Device(anyhow::Error),
    Study(anyhow::Error),
}

impl From<Failure> for PyErr {
    fn from(f: Failure) -> PyErr {
        match f {
            Failure::Device(e) => PyValueError::new_err(format!("{e:#}")),
            Failure::Study(e) => err(e),
        }
    }
}

/// Run a study given as JSON text on a device. Returns the scalar results
/// as JSON text and the arrays as a dict of NumPy arrays.
///
/// `device`: "cpu", "cuda:N", "vulkan:N", "metal:N", "auto", a device of
/// another machine ("HOST:cuda:0"), or several joined by "+", which share
/// the grid ("cuda:0+cuda:1").
#[pyfunction]
#[pyo3(signature = (spec, device="auto"))]
fn run<'py>(py: Python<'py>, spec: &str, device: &str) -> PyResult<(String, Bound<'py, PyDict>)> {
    let mut name = device.to_string();
    if device == "auto" && devices::auto() != "cpu" {
        // small models are faster with the direct solvers of the CPU
        let parsed: atomsim_core::run::Spec = serde_json::from_str(spec).map_err(|e| PyValueError::new_err(format!("the study specification is not valid: {e}")))?;
        if atomsim_core::run::auto_prefers_cpu(&parsed) {
            name = "cpu".into();
        }
    }
    let out = py.detach(|| -> Result<_, Failure> {
        let (dev, gpu) = devices::open(&name).map_err(Failure::Device)?;
        atomsim_core::run::run_json(spec, &dev, gpu).map_err(Failure::Study)
    })?;
    let arrays = PyDict::new(py);
    for (name, a) in out.arrays {
        let arr = a.data.into_pyarray(py);
        arrays.set_item(name, arr.reshape(a.shape)?)?;
    }
    Ok((out.meta.to_string(), arrays))
}

/// Available devices.
#[pyfunction(name = "devices")]
fn devices_list() -> Vec<String> {
    let mut d = vec!["cpu".to_string()];
    for i in 0..devices::cuda_count() {
        d.push(format!("cuda:{i} {}", devices::cuda_name(i)));
    }
    for (api, i, name, _) in devices::portable_devices() {
        d.push(format!("{api}:{i} {name}"));
    }
    d
}

/// A material of the library as JSON text.
#[pyfunction]
fn library_material(name: &str) -> PyResult<String> {
    let m = atomsim_core::material::library(name).ok_or_else(|| PyValueError::new_err(format!("no library material {name:?}")))?;
    serde_json::to_string(&m).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn p_silicon_factor(acceptors_cm3: f64, temperature: f64) -> PyResult<f64> {
    atomsim_core::material::p_silicon_factor(acceptors_cm3,temperature).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Names of the library materials.
#[pyfunction]
fn library_names() -> Vec<&'static str> {
    atomsim_core::material::library_names()
}

/// Run the validation cases on a device: a list of
/// (name, unit, value, reference, relative error, passed).
#[pyfunction]
#[pyo3(signature = (device="auto", case=None))]
fn validate(py: Python<'_>, device: &str, case: Option<&str>) -> PyResult<Vec<(String, String, f64, f64, f64, bool)>> {
    // the cases are small: "auto" runs them on the CPU; name a GPU to check it
    let name = if device == "auto" { "cpu".to_string() } else { device.to_string() };
    let case = case.map(|s| s.to_string());
    let rows = py.detach(move || -> Result<_, Failure> {
        let (dev, gpu) = devices::open(&name).map_err(Failure::Device)?;
        let mut rows = vec![];
        for name in atomsim_core::validation::names() {
            if case.as_deref().is_some_and(|c| c != name) {
                continue;
            }
            for c in atomsim_core::validation::run_case(name, &dev, gpu).map_err(Failure::Study)? {
                rows.push((c.name.to_string(), c.unit.to_string(), c.value, c.reference, c.error(), c.passed()));
            }
        }
        Ok(rows)
    })?;
    Ok(rows)
}

/// The `atomsim` command with these arguments; returns its exit status.
#[pyfunction]
fn command(py: Python<'_>, args: Vec<String>) -> i32 {
    py.detach(|| atomsim_cli::run_command(&args))
}

/// Frequencies and Coriolis projection from a quadratic meridional mesh.
#[pyfunction]
fn harmonic_shell(py: Python<'_>, points: Vec<[f64;2]>, fixed: Vec<usize>, harmonic: usize, young: f64, poisson: f64, density: f64) -> PyResult<[f64;3]> {
    py.detach(move || atomsim_core::revolution::harmonic(&points,&fixed,harmonic,young,poisson,density)).map_err(err)
}

#[pyfunction]
fn film_absorptance(wavelength: Vec<f64>, indices: Vec<Vec<[f64;2]>>, thickness: Vec<f64>, sheets: Vec<f64>, mu: f64, tm: bool) -> PyResult<Vec<f64>> {
    if indices.len()!=thickness.len() || indices.iter().any(|n| n.len()!=wavelength.len()) {
        return Err(PyValueError::new_err("each layer needs an index for every wavelength"));
    }
    wavelength.iter().enumerate().map(|(i,w)| {
        let layers: Vec<_> = indices.iter().zip(&thickness).map(|(n,d)| (atomsim_core::film_optics::Index::new(n[i][0],n[i][1]),*d)).collect();
        atomsim_core::film_optics::absorptance(*w,&layers,&sheets,mu,tm).map_err(err)
    }).collect()
}

#[pyfunction]
fn limb_radiance(radius: f64, altitude: f64, cant: Vec<f64>, half_angle: f64, heights: Vec<f64>, radiance: Vec<f64>) -> PyResult<Vec<f64>> {
    cant.into_iter().map(|angle| atomsim_core::rays::limb_radiance(radius,altitude,angle,half_angle,&heights,&radiance).map_err(err)).collect()
}

#[pyfunction]
fn expansion_scale(temperature:f64,expansion:f64)->PyResult<f64> {
    atomsim_core::rom_loss::expansion_scale(temperature,expansion).map_err(err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("cuda", cfg!(feature = "cuda"))?;
    m.add_function(wrap_pyfunction!(expansion_scale, m)?)?;
    m.add_function(wrap_pyfunction!(limb_radiance, m)?)?;
    m.add_function(wrap_pyfunction!(film_absorptance, m)?)?;
    m.add_function(wrap_pyfunction!(harmonic_shell, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(devices_list, m)?)?;
    m.add_function(wrap_pyfunction!(library_material, m)?)?;
    m.add_function(wrap_pyfunction!(p_silicon_factor, m)?)?;
    m.add_function(wrap_pyfunction!(library_names, m)?)?;
    m.add_function(wrap_pyfunction!(validate, m)?)?;
    m.add_function(wrap_pyfunction!(command, m)?)?;
    Ok(())
}
