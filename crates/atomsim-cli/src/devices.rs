//! The devices a device string names.
//!
//! ```text
//! cpu                       the CPU
//! cuda, cuda:1              an NVIDIA GPU through CUDA
//! vulkan:0, metal:0         a GPU through Vulkan or Metal
//! auto                      a CUDA GPU, else a Vulkan or Metal one, else the CPU
//! HOST:cuda:0               a device of another machine: `ssh HOST atomsim worker --device cuda:0`
//! local:cuda:1              a device of this machine in a process of its own
//! cuda:0+cuda:1             several devices sharing the grid (slabs along x)
//! 2*cuda:0+HOST:cuda:0      the same with shares: the first device takes two thirds
//! ```
//!
//! Whatever the string names is opened as one [`Split`] of [`Any`] devices,
//! which the solvers of `atomsim-core` take as they take a single GPU.
//!
//! `ATOMSIM_WORKER` is the command of a worker (default `atomsim`, which the
//! Python package installs), `ATOMSIM_SSH` the command that reaches another
//! machine (default `ssh -o BatchMode=yes`).

use anyhow::{Result, anyhow, bail};
use atomsim_core::blockop::BlockOp;
use atomsim_core::device::{Cpu, Device};
use atomsim_core::remote::Remote;
use atomsim_core::split::Split;

fn mixed() -> anyhow::Error {
    anyhow!("a vector or an operator of one device was given to another")
}

/// One enum per kind of thing a device holds, with a variant per backend
/// this build has, and [`Device`] for the device enum.
macro_rules! any_device {
    ($( $(#[$cfg:meta])? $var:ident($ty:ty) ),* $(,)?) => {
        /// A device of any backend of this build.
        pub enum Any { $( $(#[$cfg])? $var($ty) ),* }
        pub enum AnyVec { $( $(#[$cfg])? $var(<$ty as Device>::V) ),* }
        pub enum AnyOp { $( $(#[$cfg])? $var(<$ty as Device>::Op) ),* }
        pub enum AnyIdx { $( $(#[$cfg])? $var(<$ty as Device>::Idx) ),* }

        impl Device for Any {
            type V = AnyVec;
            type Op = AnyOp;
            type Idx = AnyIdx;

            fn name(&self) -> String {
                match self { $( $(#[$cfg])? Any::$var(d) => d.name() ),* }
            }
            fn lattice(&self, nn: [usize; 3]) -> Result<()> {
                match self { $( $(#[$cfg])? Any::$var(d) => d.lattice(nn) ),* }
            }
            fn zeros(&self, n: usize) -> Result<AnyVec> {
                match self { $( $(#[$cfg])? Any::$var(d) => Ok(AnyVec::$var(d.zeros(n)?)) ),* }
            }
            fn upload(&self, x: &[f64]) -> Result<AnyVec> {
                match self { $( $(#[$cfg])? Any::$var(d) => Ok(AnyVec::$var(d.upload(x)?)) ),* }
            }
            fn write(&self, x: &[f64], v: &mut AnyVec) -> Result<()> {
                match (self, v) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(v)) => d.write(x, v), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn download(&self, v: &AnyVec) -> Result<Vec<f64>> {
                match (self, v) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(v)) => d.download(v), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn upload_indices(&self, idx: &[usize]) -> Result<AnyIdx> {
                match self { $( $(#[$cfg])? Any::$var(d) => Ok(AnyIdx::$var(d.upload_indices(idx)?)) ),* }
            }
            fn operator(&self, op: &BlockOp<f64>) -> Result<AnyOp> {
                match self { $( $(#[$cfg])? Any::$var(d) => Ok(AnyOp::$var(d.operator(op)?)) ),* }
            }
            fn apply(&self, op: &AnyOp, x: &AnyVec, y: &mut AnyVec) -> Result<()> {
                match (self, op, x, y) { $( $(#[$cfg])? (Any::$var(d), AnyOp::$var(a), AnyVec::$var(x), AnyVec::$var(y)) => d.apply(a, x, y), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn dot(&self, a: &AnyVec, b: &AnyVec) -> Result<f64> {
                match (self, a, b) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(a), AnyVec::$var(b)) => d.dot(a, b), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn dots(&self, pairs: &[(&AnyVec, &AnyVec)]) -> Result<Vec<f64>> {
                match self {
                    $( $(#[$cfg])? Any::$var(d) => {
                        let mut inner = Vec::with_capacity(pairs.len());
                        for pair in pairs {
                            match pair {
                                (AnyVec::$var(a), AnyVec::$var(b)) => inner.push((a, b)),
                                #[allow(unreachable_patterns)]
                                _ => return Err(mixed()),
                            }
                        }
                        d.dots(&inner)
                    } )*
                }
            }
            fn axpy(&self, alpha: f64, x: &AnyVec, y: &mut AnyVec) -> Result<()> {
                match (self, x, y) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(x), AnyVec::$var(y)) => d.axpy(alpha, x, y), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn combine(&self, basis: &[&AnyVec], coef: &[f64], out: &mut AnyVec) -> Result<()> {
                match (self, out) {
                    $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(out)) => {
                        let mut inner = Vec::with_capacity(basis.len());
                        for b in basis {
                            match b {
                                AnyVec::$var(v) => inner.push(v),
                                #[allow(unreachable_patterns)]
                                _ => return Err(mixed()),
                            }
                        }
                        d.combine(&inner, coef, out)
                    } )*
                    #[allow(unreachable_patterns)]
                    _ => Err(mixed()),
                }
            }
            fn combine_many(&self, basis: &[&AnyVec], coefs: &[&[f64]], outs: &mut [&mut AnyVec]) -> Result<()> {
                match self {
                    $( $(#[$cfg])? Any::$var(d) => {
                        let mut inner = Vec::with_capacity(basis.len());
                        for b in basis {
                            match b {
                                AnyVec::$var(v) => inner.push(v),
                                #[allow(unreachable_patterns)]
                                _ => return Err(mixed()),
                            }
                        }
                        let mut into = Vec::with_capacity(outs.len());
                        for o in outs.iter_mut() {
                            match &mut **o {
                                AnyVec::$var(v) => into.push(v),
                                #[allow(unreachable_patterns)]
                                _ => return Err(mixed()),
                            }
                        }
                        d.combine_many(&inner, coefs, &mut into)
                    } )*
                }
            }
            fn xpby(&self, x: &AnyVec, beta: f64, y: &mut AnyVec) -> Result<()> {
                match (self, x, y) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(x), AnyVec::$var(y)) => d.xpby(x, beta, y), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn mul(&self, a: &AnyVec, b: &AnyVec, y: &mut AnyVec) -> Result<()> {
                match (self, a, b, y) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(a), AnyVec::$var(b), AnyVec::$var(y)) => d.mul(a, b, y), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn mul_assign(&self, s: &AnyVec, x: &mut AnyVec) -> Result<()> {
                match (self, s, x) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(s), AnyVec::$var(x)) => d.mul_assign(s, x), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn copy(&self, x: &AnyVec, y: &mut AnyVec) -> Result<()> {
                match (self, x, y) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(x), AnyVec::$var(y)) => d.copy(x, y), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn scale(&self, alpha: f64, x: &mut AnyVec) -> Result<()> {
                match (self, x) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(x)) => d.scale(alpha, x), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn leapfrog(&self, u: &AnyVec, uold: &mut AnyVec, r: &AnyVec, ca: &AnyVec, cb: &AnyVec, cc: &AnyVec) -> Result<()> {
                match (self, u, uold, r, ca, cb, cc) {
                    $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(u), AnyVec::$var(uold), AnyVec::$var(r), AnyVec::$var(ca), AnyVec::$var(cb), AnyVec::$var(cc)) => d.leapfrog(u, uold, r, ca, cb, cc), )*
                    #[allow(unreachable_patterns)]
                    _ => Err(mixed()),
                }
            }
            fn gather(&self, x: &AnyVec, idx: &AnyIdx, n: usize, out: &mut AnyVec, offset: usize) -> Result<()> {
                match (self, x, idx, out) { $( $(#[$cfg])? (Any::$var(d), AnyVec::$var(x), AnyIdx::$var(i), AnyVec::$var(out)) => d.gather(x, i, n, out, offset), )* #[allow(unreachable_patterns)] _ => Err(mixed()) }
            }
            fn has_step(&self) -> bool {
                match self { $( $(#[$cfg])? Any::$var(d) => d.has_step() ),* }
            }
            fn step(&self, op: &AnyOp, u: &AnyVec, uold: &mut AnyVec, ca: &AnyVec, cb: &AnyVec, cc: &AnyVec, pattern: &AnyVec, amp: f64) -> Result<()> {
                match (self, op, u, uold, ca, cb, cc, pattern) {
                    $( $(#[$cfg])? (Any::$var(d), AnyOp::$var(a), AnyVec::$var(u), AnyVec::$var(uold), AnyVec::$var(ca), AnyVec::$var(cb), AnyVec::$var(cc), AnyVec::$var(p)) => d.step(a, u, uold, ca, cb, cc, p, amp), )*
                    #[allow(unreachable_patterns)]
                    _ => Err(mixed()),
                }
            }
            fn sync(&self) -> Result<()> {
                match self { $( $(#[$cfg])? Any::$var(d) => d.sync() ),* }
            }
            fn double(&self) -> bool {
                match self { $( $(#[$cfg])? Any::$var(d) => d.double() ),* }
            }
        }
    };
}

any_device!(
    Cpu(Cpu),
    #[cfg(feature = "cuda")]
    Cuda(atomsim_cuda::Cuda),
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    Portable(atomsim_wgpu::Wgpu),
    Remote(Remote),
);

/// The Vulkan and Metal devices of this machine as `(api, number, name,
/// whether it is a GPU and not a software device)`, for the APIs this build
/// has.
pub fn portable_devices() -> Vec<(&'static str, usize, String, bool)> {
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

/// CUDA devices of this machine (none in a build without CUDA).
pub fn cuda_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        atomsim_cuda::device_count().unwrap_or(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// Name of CUDA device `i`.
pub fn cuda_name(i: usize) -> String {
    #[cfg(feature = "cuda")]
    {
        atomsim_cuda::device_name(i).unwrap_or_else(|_| "GPU".into())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = i;
        "GPU".into()
    }
}

/// What "auto" names on this machine: a CUDA GPU, else a Vulkan or Metal
/// one (a software device is no gain), else the CPU.
pub fn auto() -> String {
    if cuda_count() > 0 {
        return "cuda:0".into();
    }
    match portable_devices().iter().find(|d| d.3) {
        Some(d) => format!("{}:{}", d.0, d.1),
        None => "cpu".into(),
    }
}

fn words(var: &str, default: &str) -> Vec<String> {
    std::env::var(var).unwrap_or_else(|_| default.to_string()).split_whitespace().map(|s| s.to_string()).collect()
}

/// One device of a device string, and whether it is a GPU.
fn one(s: &str) -> Result<(Any, bool)> {
    let kind = s.split(':').next().unwrap_or("");
    match kind {
        "cpu" if s == "cpu" => Ok((Any::Cpu(Cpu), false)),
        "auto" if s == "auto" => one(&auto()),
        "cpu" | "auto" => bail!("device {s:?}: {kind} takes no number"),
        "cuda" => {
            if !cfg!(feature = "cuda") {
                bail!("this atomsim build has no CUDA support: use another device");
            }
            let i: usize = match s.strip_prefix("cuda:") {
                Some(n) => n.parse().map_err(|_| anyhow!("device {s:?}: expected cuda:N"))?,
                None if s == "cuda" => 0,
                None => bail!("device {s:?}: expected cuda:N"),
            };
            if i >= cuda_count() {
                bail!("GPU {i} does not exist: this machine has {} CUDA device(s)", cuda_count());
            }
            #[cfg(feature = "cuda")]
            {
                Ok((Any::Cuda(atomsim_cuda::Cuda::new(i)?), true))
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!()
        }
        "vulkan" | "metal" => {
            if !((kind == "vulkan" && cfg!(feature = "vulkan")) || (kind == "metal" && cfg!(feature = "metal"))) {
                bail!("this atomsim build has no {kind} support: use another device");
            }
            let i: usize = match s.split_once(':') {
                Some((_, n)) => n.parse().map_err(|_| anyhow!("device {s:?}: expected {kind}:N"))?,
                None => 0,
            };
            let found = portable_devices().iter().filter(|d| d.0 == kind).count();
            if i >= found {
                bail!("{kind}:{i} was requested, but this machine has {found} {kind} device(s)");
            }
            #[cfg(any(feature = "vulkan", feature = "metal"))]
            {
                let gpu = portable_devices().iter().any(|d| d.0 == kind && d.1 == i && d.3);
                Ok((Any::Portable(atomsim_wgpu::Wgpu::new(if kind == "vulkan" { atomsim_wgpu::Api::Vulkan } else { atomsim_wgpu::Api::Metal }, i)?), gpu))
            }
            #[cfg(not(any(feature = "vulkan", feature = "metal")))]
            unreachable!()
        }
        // a device in another process: of this machine ("local"), or of the machine named
        host if !host.is_empty() && s.len() > host.len() && host.chars().all(|c| c.is_ascii_alphanumeric() || "@.-_".contains(c)) => {
            let there = &s[host.len() + 1..];
            if there.is_empty() || there.contains('+') {
                bail!("device {s:?}: expected HOST:DEVICE, as in {host}:cuda:0");
            }
            let mut command = if host == "local" { vec![] } else { words("ATOMSIM_SSH", "ssh -o BatchMode=yes") };
            if host != "local" {
                command.push(host.to_string());
            }
            command.extend(words("ATOMSIM_WORKER", "atomsim"));
            command.extend(["worker".to_string(), "--device".to_string(), there.to_string()]);
            let dev = Remote::spawn(&command, host)?;
            let gpu = dev.is_gpu();
            Ok((Any::Remote(dev), gpu))
        }
        _ => bail!("unknown device {s:?}: use cpu, cuda:N, vulkan:N, metal:N, auto, HOST:DEVICE, or several joined by +"),
    }
}

/// Open what a device string names: the device (several as one) and
/// whether it computes on GPUs.
pub fn open(s: &str) -> Result<(Split<Any>, bool)> {
    let (mut devs, mut weights, mut gpu) = (vec![], vec![], false);
    for part in s.split('+') {
        let part = part.trim();
        let (weight, name) = match part.split_once('*') {
            Some((w, name)) => (w.trim().parse::<f64>().map_err(|_| anyhow!("device {part:?}: expected SHARE*DEVICE, as in 2*cuda:0"))?, name.trim()),
            None => (1.0, part),
        };
        if !(weight > 0.0) {
            bail!("device {part:?}: the share must be positive");
        }
        let (d, g) = one(name)?;
        gpu |= g;
        devs.push(d);
        weights.push(weight);
    }
    Ok((Split::with_weights(devs, weights)?, gpu))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_strings() {
        let (dev, gpu) = open("cpu").unwrap();
        assert!(!gpu && dev.devices().len() == 1 && dev.name().starts_with("cpu"));
        let (dev, _) = open("cpu + 3*cpu").unwrap();
        assert!(dev.name().starts_with("2 devices: cpu"));
        dev.lattice([41, 2, 2]).unwrap();
        assert_eq!(dev.slabs().unwrap(), vec![0, 10, 41]);
        for bad in ["", "gpu", "cuda:x", "0*cpu", "cpu+", "host:", "x*cpu"] {
            assert!(open(bad).is_err(), "{bad:?} should not name a device");
        }
    }
}
