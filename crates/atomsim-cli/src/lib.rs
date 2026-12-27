//! The `atomsim` command-line interface, as a library: the program
//! `atomsim` (`src/main.rs`) and the console script of the Python package
//! call [`run_command`].
//!
//! ```text
//! atomsim info
//! atomsim materials [NAME]
//! atomsim run STUDY.json [--device DEVICE] [--out DIR]
//! atomsim validate [--device DEVICE] [--case NAME]
//! atomsim bench [--device DEVICE] [--n NX,NY,NZ] [--steps N] [--no-fused]
//! atomsim worker [--device DEVICE]
//! atomsim --help | --version
//! ```
//!
//! `DEVICE` is `cpu`, `cuda:N`, `vulkan:N`, `metal:N`, `auto`, a device of
//! another machine (`HOST:cuda:0`, reached with ssh), or several of these
//! joined by `+`, which share the grid (see [`devices`]).
//!
//! `run` executes a study (`docs/reference/json-spec.md`) and writes
//! `meta.json`, one `.npy` file per array and `fields.vtk` into `--out`
//! (default: a folder named after the study file). `validate` runs the
//! closed-form cases of `docs/validation.md`; `bench` times the explicit
//! time step of a block of silicon.

pub mod devices;

use anyhow::{Context, Result, anyhow, bail};
use atomsim_core::device::Device;
use atomsim_core::run::{Output, Spec};
use atomsim_core::validation;
use devices::{cuda_count, portable_devices};

const USAGE: &str = "usage:
  atomsim info
  atomsim materials [NAME]
  atomsim run STUDY.json [--device DEVICE] [--out DIR]
  atomsim validate [--device DEVICE] [--case NAME]
  atomsim bench [--device DEVICE] [--n NX,NY,NZ] [--steps N] [--no-fused]
  atomsim worker [--device DEVICE]
  atomsim --help | --version

DEVICE: cpu, cuda:N, vulkan:N, metal:N, auto, HOST:DEVICE (a device of another machine, through ssh),
or several joined by + (they share the grid), as in cuda:0+cuda:1";

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

/// What a command takes after its name: how many words, its options with a
/// value, and its options without one.
fn takes(command: &str) -> Option<(usize, &'static [&'static str], &'static [&'static str])> {
    Some(match command {
        "info" => (0, &[], &[]),
        "materials" => (1, &[], &[]),
        "run" => (1, &["--device", "--out"], &[]),
        "validate" => (0, &["--device", "--case"], &[]),
        "bench" => (0, &["--device", "--n", "--steps"], &["--no-fused"]),
        "worker" => (0, &["--device"], &[]),
        _ => return None,
    })
}

/// What is wrong with the arguments of a command, if anything: an option it
/// does not have, an option without its value, a word too many. (Passed
/// over, a misspelt `--device` ran the study on another device, and `-o`
/// for `--out` wrote the results beside the study.)
fn wrong_use(command: &str, args: &[String]) -> Option<String> {
    let (words, valued, flags) = takes(command)?;
    let (mut seen, mut i) = (0, 0);
    while i < args.len() {
        let a = args[i].as_str();
        if valued.contains(&a) {
            if i + 1 == args.len() {
                return Some(format!("{a} needs a value"));
            }
            i += 2;
        } else if flags.contains(&a) {
            i += 1;
        } else if a.len() > 1 && a.starts_with('-') {
            return Some(format!("atomsim {command} has no option {a}"));
        } else {
            seen += 1;
            if seen > words {
                return Some(format!("atomsim {command} does not take {a:?}"));
            }
            i += 1;
        }
    }
    None
}

fn info() {
    println!("atomsim {}", atomsim_core::VERSION);
    println!("devices:");
    println!("  cpu ({} threads)", std::thread::available_parallelism().map_or(1, |n| n.get()));
    for i in 0..cuda_count() {
        println!("  cuda:{i} {}", devices::cuda_name(i));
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
                if let Some(nodes) = v.get("nodes") { println!("grid: {nodes} nodes"); }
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
    let (dev, gpu) = devices::open(device)?;
    let out = atomsim_core::run::run(&spec, &dev, gpu)?;
    summary(&out);
    let dir = opt(args, "--out").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::Path::new(path).with_extension(""));
    let grid = match &spec.model.grid {
        atomsim_core::model::GridSpec::Lines { x, y, z } if x.is_empty() && y.is_empty() && z.is_empty() => None,
        _ => Some(atomsim_core::Model::build(&spec.model)?.grid),
    };
    atomsim_core::io::write_output(&dir, &out, grid.as_ref())?;
    println!("wrote {} ({:.2} s)", dir.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

fn validate(args: &[String]) -> Result<()> {
    // the cases are small: without --device they run on the CPU
    let device = opt(args, "--device").unwrap_or("cpu");
    let only = opt(args, "--case");
    let mut failed = 0;
    let mut total = 0;
    let (dev, gpu) = devices::open(device)?;
    println!("atomsim {} validation on {}", atomsim_core::VERSION, dev.name());
    println!("{:<62} {:>14} {:>14} {:>9} {:>8}", "case", "atomsim", "reference", "error", "");
    for name in validation::names() {
        if only.is_some_and(|o| o != name) {
            continue;
        }
        for c in validation::run_case(name, &dev, gpu)? {
            total += 1;
            if !c.passed() {
                failed += 1;
            }
            println!("{:<62} {:>14.6e} {:>14.6e} {:>8.3}% {:>8}", format!("{} [{}]", c.name, c.unit), c.value, c.reference, 100.0 * c.error(), if c.passed() { "ok" } else { "FAILED" });
        }
    }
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
    let (dev, _) = devices::open(device)?;
    println!("device: {}", dev.name());
    // (--no-fused: the operator and the update as separate passes, where the device has them fused into one)
    let r = atomsim_core::device::explicit_with(&dev, &run, fused)?;
    println!("explicit elastodynamics, {} x {} x {} elements ({nodes} nodes, {} degrees of freedom), {steps} steps", n[0], n[1], n[2], 3 * nodes);
    println!("{:.3} s, {:.1} million node updates per second", r.seconds, (nodes * steps) as f64 / r.seconds / 1e6);
    Ok(())
}

/// Serve a device of this machine to the client on standard input and
/// output (see `atomsim_core::remote`): what `HOST:DEVICE` in a device
/// string starts on the machine `HOST`.
fn worker(args: &[String]) -> Result<()> {
    let (dev, gpu) = devices::open(opt(args, "--device").unwrap_or("auto"))?;
    let (stdin, stdout) = (std::io::stdin(), std::io::stdout());
    atomsim_core::remote::serve(&dev, gpu, &mut stdin.lock(), &mut stdout.lock())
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
    if args.iter().any(|a| a == "--help" || a == "-h") || args.first().is_some_and(|a| a == "help") {
        println!("atomsim {}: structural mechanics, acoustics and MEMS multiphysics\n\n{USAGE}", atomsim_core::VERSION);
        return 0;
    }
    if let Some(what) = args.first().and_then(|command| wrong_use(command, &args[1..])) {
        // (the reason last: a program that runs atomsim shows the last line of what it said)
        eprintln!("{USAGE}\n\nerror: {what}");
        return 2;
    }
    let r = match args.first().map(|s| s.as_str()) {
        Some("info") => {
            info();
            Ok(())
        }
        Some("materials") => materials(&args[1..]),
        Some("run") => run(&args[1..]),
        Some("validate") => validate(&args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("worker") => worker(&args[1..]),
        Some("--version") | Some("-V") => {
            println!("atomsim {}", atomsim_core::VERSION);
            Ok(())
        }
        _ => {
            eprintln!("atomsim {}: structural mechanics, acoustics and MEMS multiphysics\n\n{USAGE}", atomsim_core::VERSION);
            return 2;
        }
    };
    if let Err(e) = r {
        eprintln!("error: {e:#}");
        return 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Vec<String> {
        line.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn writes_feedback_search_coil_without_spatial_fields() {
        let dir = std::env::temp_dir().join(format!("atomsim-feedback-cli-{}", std::process::id()));
        let path = dir.join("study.json");
        let results = dir.join("output");
        std::fs::create_dir_all(&results).unwrap();
        std::fs::write(results.join("fields.vtk"), "old spatial grid").unwrap();
        let spec = serde_json::json!({
            "model":{"grid":{"x":[],"y":[],"z":[]},"bodies":[]},
            "study":{"type":"search_coil","frequencies":[1./std::f64::consts::TAU],
                "coil":{"area":3.,"resistance":2.,"inductance":4.,"capacitance":0.25,"load":4.,
                    "temperature":300.,"voltage_noise":0.,"current_noise":0.,
                    "feedback":{"gain":4.,"resistance":2.,"inductance":2.,"mutual":2.,"area":1.}}}
        });
        std::fs::write(&path, spec.to_string()).unwrap();
        run(&[path.display().to_string(), "--device".into(), "cpu".into(), "--out".into(), results.display().to_string()]).unwrap();
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(results.join("meta.json")).unwrap()).unwrap();
        assert!((meta["transfer"][0][0].as_f64().unwrap()-164./85.).abs()<1e-12);
        assert!(!results.join("fields.vtk").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn arguments_a_command_does_not_take_are_a_wrong_use() {
        // what the commands take
        for line in ["info", "materials", "materials silicon", "run study.json", "run study.json --device cuda:0+cuda:1 --out results", "run --out results study.json", "validate --case cantilever-cg --device cpu", "bench --n 10,10,10 --steps 5 --no-fused", "worker --device cpu"] {
            let a = args(line);
            assert_eq!(wrong_use(&a[0], &a[1..]), None, "{line}");
        }
        // and what they do not: each ends with status 2 before anything runs
        for (line, what) in [
            ("run study.json -o results", "no option -o"),
            ("run study.json --devcie cuda:0", "no option --devcie"),
            ("run study.json --device", "--device needs a value"),
            ("run study.json other.json", "does not take \"other.json\""),
            ("validate cantilever-cg", "does not take"),
            ("bench --fused", "no option --fused"),
            ("info --device cpu", "no option --device"),
        ] {
            let a = args(line);
            let found = wrong_use(&a[0], &a[1..]).unwrap_or_else(|| panic!("{line} was taken"));
            assert!(found.contains(what), "{line}: {found}");
            assert_eq!(command_status(&a), 2, "{line}");
        }
        // help is no error, wherever it stands; a command that does not exist is one
        assert_eq!(command_status(&args("--help")), 0);
        assert_eq!(command_status(&args("run --help")), 0);
        assert_eq!(command_status(&args("help")), 0);
        assert_eq!(command_status(&args("solve study.json")), 2);
        assert_eq!(command_status(&[]), 2);
    }
}
