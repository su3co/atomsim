//! Python extension module `atomsim._core`.

use atomsim_core::device::Cpu;
use atomsim_core::run::Output;
use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn err(e: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{e:#}"))
}

fn cuda_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        atomsim_cuda::device_count().unwrap_or(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// `None` for the CPU, the ordinal of a GPU otherwise.
fn parse_device(s: &str) -> PyResult<Option<usize>> {
    match s {
        "cpu" => Ok(None),
        "auto" => Ok(if cuda_count() > 0 { Some(0) } else { None }),
        _ if s == "cuda" || s.starts_with("cuda:") => {
            if !cfg!(feature = "cuda") {
                return Err(PyValueError::new_err("this atomsim build has no CUDA support; use device='cpu'"));
            }
            let i: usize = match s.strip_prefix("cuda:") {
                Some(n) => n.parse().map_err(|_| PyValueError::new_err(format!("device {s:?}: expected 'cuda:N'")))?,
                None => 0,
            };
            if i >= cuda_count() {
                return Err(PyValueError::new_err(format!("GPU {i} does not exist: this machine has {} CUDA device(s)", cuda_count())));
            }
            Ok(Some(i))
        }
        _ => Err(PyValueError::new_err(format!("unknown device {s:?}: use 'cpu', 'cuda', 'cuda:N' or 'auto'"))),
    }
}

fn run_on(spec: &str, gpu: Option<usize>) -> anyhow::Result<Output> {
    match gpu {
        None => atomsim_core::run::run_json(spec, &Cpu, false),
        #[cfg(feature = "cuda")]
        Some(i) => atomsim_core::run::run_json(spec, &atomsim_cuda::Cuda::new(i)?, true),
        #[cfg(not(feature = "cuda"))]
        Some(_) => unreachable!(),
    }
}

/// Run a study given as JSON text on a device. Returns the scalar results
/// as JSON text and the arrays as a dict of NumPy arrays.
#[pyfunction]
#[pyo3(signature = (spec, device="auto"))]
fn run<'py>(py: Python<'py>, spec: &str, device: &str) -> PyResult<(String, Bound<'py, PyDict>)> {
    let mut gpu = parse_device(device)?;
    if device == "auto" && gpu.is_some() {
        // small models are faster with the direct solvers of the CPU
        let parsed: atomsim_core::run::Spec = serde_json::from_str(spec).map_err(|e| PyValueError::new_err(format!("the study specification is not valid: {e}")))?;
        if atomsim_core::run::auto_prefers_cpu(&parsed) {
            gpu = None;
        }
    }
    let out = py.detach(|| run_on(spec, gpu)).map_err(err)?;
    let arrays = PyDict::new(py);
    for (name, a) in out.arrays {
        let arr = a.data.into_pyarray(py);
        arrays.set_item(name, arr.reshape(a.shape)?)?;
    }
    Ok((out.meta.to_string(), arrays))
}

/// Available devices.
#[pyfunction]
fn devices() -> Vec<String> {
    #[allow(unused_mut)]
    let mut d = vec!["cpu".to_string()];
    #[cfg(feature = "cuda")]
    for i in 0..cuda_count() {
        d.push(format!("cuda:{i} {}", atomsim_cuda::device_name(i).unwrap_or_else(|_| "GPU".into())));
    }
    d
}

/// A material of the library as JSON text.
#[pyfunction]
fn library_material(name: &str) -> PyResult<String> {
    let m = atomsim_core::material::library(name).ok_or_else(|| PyValueError::new_err(format!("no library material {name:?}")))?;
    serde_json::to_string(&m).map_err(|e| PyRuntimeError::new_err(e.to_string()))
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
    let gpu = if device == "auto" { None } else { parse_device(device)? };
    let case = case.map(|s| s.to_string());
    py.detach(move || -> anyhow::Result<_> {
        let mut rows = vec![];
        for name in atomsim_core::validation::names() {
            if case.as_deref().is_some_and(|c| c != name) {
                continue;
            }
            let checks = match gpu {
                None => atomsim_core::validation::run_case(name, &Cpu, false)?,
                #[cfg(feature = "cuda")]
                Some(i) => atomsim_core::validation::run_case(name, &atomsim_cuda::Cuda::new(i)?, true)?,
                #[cfg(not(feature = "cuda"))]
                Some(_) => unreachable!(),
            };
            for c in checks {
                rows.push((c.name.to_string(), c.unit.to_string(), c.value, c.reference, c.error(), c.passed()));
            }
        }
        Ok(rows)
    })
    .map_err(err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("cuda", cfg!(feature = "cuda"))?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(devices, m)?)?;
    m.add_function(wrap_pyfunction!(library_material, m)?)?;
    m.add_function(wrap_pyfunction!(library_names, m)?)?;
    m.add_function(wrap_pyfunction!(validate, m)?)?;
    Ok(())
}
