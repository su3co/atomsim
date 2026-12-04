//! The `atomsim` command-line interface, as a library: the program
//! `atomsim` (`src/main.rs`) and the console script of the Python package
//! call [`run_command`].
//!
//! ```text
//! atomsim info
//! atomsim materials [NAME]
//! atomsim run STUDY.json [--device cpu|cuda[:N]|vulkan[:N]|metal[:N]|auto] [--out DIR]
//! atomsim validate [--device ...] [--case NAME]
//! atomsim bench [--device ...] [--n NX,NY,NZ] [--steps N]
//! ```
//!
//! `run` executes a study (`docs/reference/json-spec.md`) and writes
//! `meta.json`, one `.npy` file per array and `fields.vtk` into `--out`
//! (default: a folder named after the study file). `validate` runs the
//! closed-form cases of `docs/validation.md`; `bench` times the explicit
//! time step of a block of silicon.

use anyhow::{Context, Result, anyhow, bail};
use atomsim_core::device::{Cpu, Device};
use atomsim_core::run::{Output, Spec};
use atomsim_core::validation;

enum Dev {
    Cpu,
    #[allow(dead_code)]
    Cuda(usize),
    /// A Vulkan or Metal device: the API's name and the device's number.
    #[allow(dead_code)]
    Portable(&'static str, usize),
}

/// The Vulkan and Metal devices of this machine as `(api, number, name,
/// whether it is a GPU and not a software device)`, for the APIs this build
/// has.
fn portable_devices() -> Vec<(&'static str, usize, String, bool)> {
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    {
        atomsim_wgpu::all_devices()
            .into_iter()
            .filter(|d| (d.api.name() == "vulkan" && cfg!(feature = "vulkan")) || (d.api.name() == "metal" && cfg!(feature = "metal")))
            .map(|d| (d.api.name(), d.index, format!("{}{}", d.name, if d.double { "" } else { " (single precision)" }), d.kind != "CPU"))
            .collect()
    }
    #[cfg(not(any(feature = "vulkan", feature = "metal")))]
    {
        vec![]
    }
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

fn parse_device(s: &str) -> Result<Dev> {
    match s {
        "cpu" => Ok(Dev::Cpu),
        // a CUDA GPU, else a Vulkan or Metal one (a software device is no gain), else the CPU
        "auto" => Ok(if cuda_count() > 0 {
            Dev::Cuda(0)
        } else {
            match portable_devices().iter().find(|d| d.3) {
                Some(d) => Dev::Portable(d.0, d.1),
                None => Dev::Cpu,
            }
        }),
        _ if s == "cuda" || s.starts_with("cuda:") => {
            if !cfg!(feature = "cuda") {
                bail!("this atomsim build has no CUDA support: build with --features cuda, or use --device cpu");
            }
            let i = match s.strip_prefix("cuda:") {
                Some(n) => n.parse().map_err(|_| anyhow!("device {s:?}: expected cuda:N"))?,
                None => 0,
            };
            if i >= cuda_count() {
                bail!("GPU {i} does not exist: this machine has {} CUDA device(s)", cuda_count());
            }
            Ok(Dev::Cuda(i))
        }
        _ if ["vulkan", "metal"].contains(&s.split(':').next().unwrap_or("")) => {
            let api: &'static str = if s.starts_with("vulkan") { "vulkan" } else { "metal" };
            if !((api == "vulkan" && cfg!(feature = "vulkan")) || (api == "metal" && cfg!(feature = "metal"))) {
                bail!("this atomsim build has no {api} support: build with --features {api}, or use --device cpu");
            }
            let i: usize = match s.split_once(':') {
                Some((_, n)) => n.parse().map_err(|_| anyhow!("device {s:?}: expected {api}:N"))?,
                None => 0,
            };
            let found = portable_devices().iter().filter(|d| d.0 == api).count();
            if i >= found {
                bail!("{api}:{i} was requested, but this machine has {found} {api} device(s)");
            }
            Ok(Dev::Portable(api, i))
        }
        _ => bail!("unknown device {s:?}: use cpu, cuda, cuda:N, vulkan:N, metal:N or auto"),
    }
}

/// Open a Vulkan or Metal device.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn portable(api: &str, i: usize) -> Result<atomsim_wgpu::Wgpu> {
    atomsim_wgpu::Wgpu::new(if api == "vulkan" { atomsim_wgpu::Api::Vulkan } else { atomsim_wgpu::Api::Metal }, i)
}

/// Run `$body` with `$dev` bound to the device and `$gpu` to whether it is a GPU.
macro_rules! on_device {
    ($device:expr, |$dev:ident, $gpu:ident| $body:expr) => {
        match parse_device($device)? {
            Dev::Cpu => {
                let $dev = &Cpu;
                let $gpu = false;
                $body
            }
            #[cfg(feature = "cuda")]
            Dev::Cuda(i) => {
                let cuda = atomsim_cuda::Cuda::new(i)?;
                let $dev = &cuda;
                let $gpu = true;
                $body
            }
            #[cfg(not(feature = "cuda"))]
            Dev::Cuda(_) => unreachable!(),
            #[cfg(any(feature = "vulkan", feature = "metal"))]
            Dev::Portable(api, i) => {
                let gpu = portable(api, i)?;
                let $dev = &gpu;
                let $gpu = true;
                $body
            }
            #[cfg(not(any(feature = "vulkan", feature = "metal")))]
            Dev::Portable(..) => unreachable!(),
        }
    };
}

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn info() {
    println!("atomsim {}", atomsim_core::VERSION);
    println!("devices:");
    println!("  cpu ({} threads)", std::thread::available_parallelism().map_or(1, |n| n.get()));
    #[cfg(feature = "cuda")]
    for i in 0..cuda_count() {
        println!("  cuda:{i} {}", atomsim_cuda::device_name(i).unwrap_or_else(|_| "GPU".into()));
    }
    for (api, i, name, _) in portable_devices() {
        println!("  {api}:{i} {name}");
    }
    if !cfg!(feature = "cuda") {
        println!("  (built without CUDA support)");
    }
    if !cfg!(any(feature = "vulkan", feature = "metal")) {
        println!("  (built without Vulkan and Metal support)");
    }
}

fn materials(args: &[String]) -> Result<()> {
    match args.first() {
        Some(name) => {
            let m = atomsim_core::material::library(name).ok_or_else(|| anyhow!("no library material {name:?}"))?;
            println!("{}", serde_json::to_string_pretty(&m)?);
        }
        None => {
            for n in atomsim_core::material::library_names() {
                let m = atomsim_core::material::library(n).unwrap();
                let kind = if m.piezo.is_some() { "piezoelectric" } else if m.is_fluid() { "fluid" } else if m.is_solid() { "solid" } else { "" };
                println!("{n:<14} {kind:<14} density {:>8.1} kg/m^3", m.density);
            }
        }
    }
    Ok(())
}

fn summary(out: &Output) {
    if let Some(obj) = out.meta.as_object() {
        for (k, v) in obj {
            if k == "grid" {
                println!("grid: {} nodes", v["nodes"]);
                continue;
            }
            let s = v.to_string();
            if s.len() <= 200 {
                println!("{k}: {s}");
            }
        }
    }
    let mut names: Vec<String> = out.arrays.iter().map(|(k, a)| format!("{k}{:?}", a.shape)).collect();
    names.sort();
    println!("arrays: {}", names.join(", "));
}

fn run(args: &[String]) -> Result<()> {
    let path = args.first().ok_or_else(|| anyhow!("usage: atomsim run STUDY.json [--device ...] [--out DIR]"))?;
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let spec: Spec = serde_json::from_str(&text).with_context(|| format!("{path} is not a valid study"))?;
    // "auto" keeps small models on the CPU, where the direct solvers are faster
    let device = match opt(args, "--device") {
        Some(d) if d != "auto" => d,
        _ if atomsim_core::run::auto_prefers_cpu(&spec) => "cpu",
        _ => "auto",
    };
    let t0 = std::time::Instant::now();
    let out = on_device!(device, |dev, gpu| atomsim_core::run::run(&spec, dev, gpu))?;
    summary(&out);
    let dir = opt(args, "--out").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::Path::new(path).with_extension(""));
    let grid = atomsim_core::Model::build(&spec.model)?.grid;
    atomsim_core::io::write_output(&dir, &out, &grid)?;
    println!("wrote {} ({:.2} s)", dir.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

fn validate(args: &[String]) -> Result<()> {
    // the cases are small: without --device they run on the CPU
    let device = opt(args, "--device").unwrap_or("cpu");
    let only = opt(args, "--case");
    let mut failed = 0;
    let mut total = 0;
    on_device!(device, |dev, gpu| {
        println!("atomsim {} validation on {}", atomsim_core::VERSION, dev.name());
        println!("{:<62} {:>14} {:>14} {:>9} {:>8}", "case", "atomsim", "reference", "error", "");
        for name in validation::names() {
            if only.is_some_and(|o| o != name) {
                continue;
            }
            for c in validation::run_case(name, dev, gpu)? {
                total += 1;
                if !c.passed() {
                    failed += 1;
                }
                println!("{:<62} {:>14.6e} {:>14.6e} {:>8.3}% {:>8}", format!("{} [{}]", c.name, c.unit), c.value, c.reference, 100.0 * c.error(), if c.passed() { "ok" } else { "FAILED" });
            }
        }
        Ok::<(), anyhow::Error>(())
    })?;
    if total == 0 {
        bail!("no validation case of that name; the cases are: {}", validation::names().join(", "));
    }
    println!("{} of {total} checks passed", total - failed);
    if failed > 0 {
        bail!("{failed} validation check(s) failed");
    }
    Ok(())
}

fn bench(args: &[String]) -> Result<()> {
    let device = opt(args, "--device").unwrap_or("auto");
    let n: Vec<usize> = opt(args, "--n").unwrap_or("120,120,60").split(',').map(|v| v.parse().map_err(|_| anyhow!("--n takes NX,NY,NZ"))).collect::<Result<_>>()?;
    if n.len() != 3 {
        bail!("--n takes NX,NY,NZ");
    }
    let steps: usize = opt(args, "--steps").unwrap_or("200").parse()?;
    let h = 1e-6;
    let spec = format!(
        r#"{{"grid": {{"min": [0,0,0], "max": [{}, {}, {}], "cell": {h}}}, "bodies": [{{"type": "box", "min": [0,0,0], "max": [1,1,1], "material": "silicon"}}]}}"#,
        n[0] as f64 * h,
        n[1] as f64 * h,
        n[2] as f64 * h
    );
    let model = atomsim_core::Model::build(&serde_json::from_str(&spec)?)?;
    let mech = atomsim_core::mech::Mech::new(&model, &[], true)?;
    let mut run = mech.explicit(0.9, None, steps, None);
    let mut pattern = vec![0.0; mech.n_lattice()];
    pattern[3 * model.grid.node(n[0] / 2, n[1] / 2, n[2] / 2) + 2] = 1e-6;
    run.sources = vec![atomsim_core::device::Source { pattern, signal: atomsim_core::device::signal::ricker(1.0 / (40.0 * run.dt), run.dt, steps) }];
    let nodes = model.grid.n_nodes();
    let fused = !args.iter().any(|a| a == "--no-fused");
    let r = match parse_device(device)? {
        Dev::Cpu => {
            println!("device: {}", Cpu.name());
            atomsim_core::device::explicit(&Cpu, &run)?
        }
        #[cfg(feature = "cuda")]
        Dev::Cuda(i) => {
            let cuda = atomsim_cuda::Cuda::new(i)?;
            println!("device: {}", cuda.name());
            if fused { cuda.explicit_fused(&run)? } else { atomsim_core::device::explicit(&cuda, &run)? }
        }
        #[cfg(not(feature = "cuda"))]
        Dev::Cuda(_) => unreachable!(),
        #[cfg(any(feature = "vulkan", feature = "metal"))]
        Dev::Portable(api, i) => {
            let gpu = portable(api, i)?;
            println!("device: {}", gpu.name());
            if fused { gpu.explicit_fused(&run)? } else { atomsim_core::device::explicit(&gpu, &run)? }
        }
        #[cfg(not(any(feature = "vulkan", feature = "metal")))]
        Dev::Portable(..) => unreachable!(),
    };
    let _ = fused;
    println!("explicit elastodynamics, {} x {} x {} elements ({nodes} nodes, {} degrees of freedom), {steps} steps", n[0], n[1], n[2], 3 * nodes);
    println!("{:.3} s, {:.1} million node updates per second", r.seconds, (nodes * steps) as f64 / r.seconds / 1e6);
    Ok(())
}

/// The `atomsim` command with these arguments (without the program's name).
/// Returns the exit status: 0, 1 for an error (reported on standard error),
/// 2 for a wrong use. The program `atomsim` and the Python package's console
/// script of the same name both call this.
pub fn run_command(args: &[String]) -> i32 {
    let status = command_status(args);
    // (inside Python nothing flushes Rust's standard output when the process ends)
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    status
}

fn command_status(args: &[String]) -> i32 {
    let r = match args.first().map(|s| s.as_str()) {
        Some("info") => {
            info();
            Ok(())
        }
        Some("materials") => materials(&args[1..]),
        Some("run") => run(&args[1..]),
        Some("validate") => validate(&args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("--version") | Some("-V") => {
            println!("atomsim {}", atomsim_core::VERSION);
            Ok(())
        }
        _ => {
            eprintln!("atomsim {}: structural mechanics, acoustics and MEMS multiphysics\n\nusage:\n  atomsim info\n  atomsim materials [NAME]\n  atomsim run STUDY.json [--device cpu|cuda[:N]|vulkan[:N]|metal[:N]|auto] [--out DIR]\n  atomsim validate [--device ...] [--case NAME]\n  atomsim bench [--device ...] [--n NX,NY,NZ] [--steps N]", atomsim_core::VERSION);
            return 2;
        }
    };
    if let Err(e) = r {
        eprintln!("error: {e:#}");
        return 1;
    }
    0
}
