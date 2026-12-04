//! # atomsim-wgpu
//!
//! Portable GPU backend of atomsim: the device kernels of `kernels.wgsl`
//! run through wgpu on Vulkan (AMD through RADV, NVIDIA, Intel; device
//! strings `vulkan:N`) and on Metal (Apple GPUs, `metal:N`). The crate
//! implements [`atomsim_core::device::Device`], so the solvers of
//! `atomsim-core` (conjugate gradients, the block eigen-solver, explicit
//! time stepping) run on these GPUs unchanged, as they do on the CUDA
//! backend. The Vulkan loader is opened at run time: building needs no SDK.
//!
//! The kernels are double precision where the GPU has it (Vulkan drivers of
//! AMD, NVIDIA and Intel GPUs). Metal has no double precision at all: there
//! the kernels are single precision ([`Wgpu::double`] says which), and the
//! numbers cross to the host as doubles.
//!
//! Kernels are queued and submitted in batches, as a CUDA stream orders
//! them. Submissions are kept short: some drivers reset a GPU job that runs
//! longer than about two seconds (amdgpu) and report it to no one, the
//! dropped work reading back as zeros. Each submission is sized from the
//! measured time of the one before, and each ends with a dispatch that
//! counts it: a read-back that finds the count short fails.

use anyhow::{Context as _, Result, anyhow, bail};
use atomsim_core::blockop::BlockOp;
use atomsim_core::device::{Device, Explicit, ExplicitResult};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const KERNELS: &str = include_str!("kernels.wgsl");

/// Which wgpu backend a device string names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Api {
    Vulkan,
    Metal,
}

impl Api {
    fn backends(self) -> wgpu::Backends {
        match self {
            Api::Vulkan => wgpu::Backends::VULKAN,
            Api::Metal => wgpu::Backends::METAL,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Api::Vulkan => "vulkan",
            Api::Metal => "metal",
        }
    }
    /// The APIs this build can use on this platform.
    pub fn available() -> Vec<Api> {
        let mut v = vec![Api::Vulkan];
        if cfg!(target_vendor = "apple") {
            v.push(Api::Metal);
        }
        v
    }
    /// The API a device string names (`vulkan`, `vulkan:1`, `metal:0`) and
    /// the device's number.
    pub fn parse(s: &str) -> Option<(Api, usize)> {
        let (name, n) = s.split_once(':').unwrap_or((s, "0"));
        let api = match name {
            "vulkan" => Api::Vulkan,
            "metal" => Api::Metal,
            _ => return None,
        };
        Some((api, n.parse().ok()?))
    }
}

/// What a device offers.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub api: Api,
    pub index: usize,
    pub name: String,
    /// "integrated GPU", "discrete GPU", "CPU", ...
    pub kind: String,
    pub driver: String,
    /// Double precision in shaders.
    pub double: bool,
    max_buffer: u64,
    max_storage_buffers: u32,
    max_immediates: u32,
    max_workgroups: u32,
}

impl DeviceInfo {
    /// The device string (`vulkan:0`, `metal:0`).
    pub fn id(&self) -> String {
        format!("{}:{}", self.api.name(), self.index)
    }
}

/// What `list` gives for `api`, asked once and kept for the life of the process.
fn once_per_api<T: Clone>(kept: &Mutex<Vec<(Api, T)>>, api: Api, list: impl FnOnce() -> T) -> T {
    let mut kept = kept.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, l)) = kept.iter().find(|(a, _)| *a == api) {
        return l.clone();
    }
    let l = list();
    kept.push((api, l.clone()));
    l
}

/// The adapters of an API. The driver is asked once in the life of the
/// process, so a device string (`vulkan:0`) names the same GPU for as long
/// as the program runs. Asking again at every call made a new driver
/// instance each time, and NVIDIA's Vulkan driver for the GB10 (arm64,
/// driver 580) stops reporting its GPU after about a dozen of them in one
/// process: `vulkan:0` then named the next device, the software one.
fn adapters(api: Api) -> Vec<wgpu::Adapter> {
    static KEPT: Mutex<Vec<(Api, Vec<wgpu::Adapter>)>> = Mutex::new(Vec::new());
    if !Api::available().contains(&api) {
        return vec![];
    }
    once_per_api(&KEPT, api, || {
        // (a platform without the API's loader has no adapters: not an error)
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = api.backends();
        desc.flags = wgpu::InstanceFlags::empty().with_env();
        let inst = wgpu::Instance::new(desc);
        pollster::block_on(inst.enumerate_adapters(api.backends()))
    })
}

/// `ATOMSIM_WGPU_SINGLE=1` runs the kernels in single precision on a device
/// that has double precision too: the arithmetic of a Metal device on any
/// Vulkan GPU, to test the solvers' single-precision paths without a Mac.
fn single_asked() -> bool {
    std::env::var_os("ATOMSIM_WGPU_SINGLE").is_some_and(|v| v == "1")
}

fn info_of(api: Api, index: usize, a: &wgpu::Adapter) -> DeviceInfo {
    let i = a.get_info();
    let l = a.limits();
    DeviceInfo {
        api,
        index,
        name: i.name.clone(),
        kind: match i.device_type {
            wgpu::DeviceType::IntegratedGpu => "integrated GPU",
            wgpu::DeviceType::DiscreteGpu => "discrete GPU",
            wgpu::DeviceType::VirtualGpu => "virtual GPU",
            wgpu::DeviceType::Cpu => "CPU",
            _ => "other",
        }
        .to_string(),
        driver: format!("{} {}", i.driver, i.driver_info).trim().to_string(),
        double: a.features().contains(wgpu::Features::SHADER_F64) && !single_asked(),
        max_buffer: l.max_buffer_size.min(l.max_storage_buffer_binding_size),
        max_storage_buffers: l.max_storage_buffers_per_shader_stage,
        max_immediates: l.max_immediate_size,
        max_workgroups: l.max_compute_workgroups_per_dimension,
    }
}

/// The devices of one API, in the order `vulkan:N` / `metal:N` count them.
pub fn devices(api: Api) -> Vec<DeviceInfo> {
    adapters(api).iter().enumerate().map(|(i, a)| info_of(api, i, a)).collect()
}

/// Every device of every API available here.
pub fn all_devices() -> Vec<DeviceInfo> {
    Api::available().into_iter().flat_map(devices).collect()
}

/// Invocations per workgroup of the kernels.
const THREADS: u32 = 256;
/// Workgroups of a dot product (one partial sum each).
const DOT_GROUPS: u32 = 512;
/// Real numbers one submission can hand to its kernels.
const SCALARS: usize = 1024;
/// Largest number of dispatches in one submission.
const BATCH: usize = 512;
/// Work (invocations) of the first submission; the budget then follows the
/// measured rate, growing by at most a factor of 4 per submission.
const WORK_FIRST: f64 = (1u64 << 22) as f64;
/// GPU time one submission should take at most.
const SUBMIT_TARGET: Duration = Duration::from_millis(100);
/// Longest wait for one submission before the device is declared hung.
const SUBMIT_WAIT: Duration = Duration::from_secs(120);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kernel {
    Axpy,
    Xpby,
    Mul,
    MulAssign,
    Scale,
    Leapfrog,
    Gather,
    Dot,
    Apply,
    Step,
    Sentinel,
}

impl Kernel {
    const ALL: [Kernel; 11] = [Kernel::Axpy, Kernel::Xpby, Kernel::Mul, Kernel::MulAssign, Kernel::Scale, Kernel::Leapfrog, Kernel::Gather, Kernel::Dot, Kernel::Apply, Kernel::Step, Kernel::Sentinel];
    /// The section of `kernels.wgsl` and, per binding, whether it is read-only.
    fn layout(self) -> (&'static str, &'static [bool]) {
        match self {
            Kernel::Axpy => ("vec_axpy", &[true, false, true]),
            Kernel::Xpby => ("vec_xpby", &[true, false, true]),
            Kernel::Mul => ("vec_mul", &[true, true, false]),
            Kernel::MulAssign => ("vec_mul_assign", &[true, false]),
            Kernel::Scale => ("vec_scale", &[false, true]),
            Kernel::Leapfrog => ("leapfrog", &[true, false, true, true, true, true]),
            Kernel::Gather => ("gather", &[true, true, false]),
            Kernel::Dot => ("vec_dot", &[true, true, false]),
            Kernel::Apply => ("ebe_apply", &[true, false, true, true, true]),
            Kernel::Step => ("ebe_step", &[true, false, true, true, true, true, true, true, true, true]),
            Kernel::Sentinel => ("sentinel", &[false]),
        }
    }
}

/// The source of one kernel: the common part, the parts it asks for with
/// `//+ name`, and its own, with the real type filled in.
fn source(kernel: &str, double: bool) -> String {
    let mut parts: HashMap<&str, String> = HashMap::new();
    let mut name = "";
    for line in KERNELS.lines() {
        if let Some(n) = line.strip_prefix("//# ") {
            name = n.trim();
            continue;
        }
        let part = parts.entry(name).or_default();
        part.push_str(line);
        part.push('\n');
    }
    let mut out = parts["common"].clone();
    for line in parts[kernel].lines() {
        match line.strip_prefix("//+ ") {
            Some(other) => out.push_str(&parts[other.trim()]),
            None => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    out.replace("REAL", if double { "f64" } else { "f32" })
}

struct Pipe {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// What is queued and what is in flight.
struct Queue {
    enc: Option<wgpu::CommandEncoder>,
    pass: Option<wgpu::ComputePass<'static>>,
    /// dispatches and work (invocations) recorded since the last submission
    count: usize,
    work: f64,
    /// work one submission may hold
    budget: f64,
    /// the real numbers of the kernels queued (uploaded with the submission)
    scalars: Vec<f64>,
    /// the submission in flight: its index, when it went, its work
    inflight: Option<(wgpu::SubmissionIndex, Instant, f64)>,
    /// submissions made (the sentinel counts them on the device)
    expected: u32,
    groups: HashMap<(Kernel, Vec<u64>), wgpu::BindGroup>,
}

/// One GPU.
pub struct Wgpu {
    info: DeviceInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: HashMap<Kernel, Pipe>,
    q: Mutex<Queue>,
    /// the real numbers of the kernels of one submission
    scalars: Buf,
    /// partial sums of the dot products
    partial: Buf,
    sentinel: Buf,
    /// buffers freed since the bind groups were last cleaned
    dead: Arc<Mutex<Vec<u64>>>,
    error: Arc<Mutex<Option<String>>>,
}

/// A device buffer. Its memory is freed once nothing queued uses it any
/// more (kernels queued before the drop still run on it).
struct Buf {
    buf: wgpu::Buffer,
    id: u64,
    dead: Arc<Mutex<Vec<u64>>>,
}

impl Drop for Buf {
    fn drop(&mut self) {
        self.dead.lock().unwrap_or_else(|e| e.into_inner()).push(self.id);
    }
}

/// A vector on the GPU.
pub struct WVec {
    buf: Buf,
    n: usize,
}

/// A lattice operator on the GPU.
pub struct WOp {
    eidx: Buf,
    escale: Buf,
    table: Buf,
    nn: [usize; 3],
    dr: usize,
    dc: usize,
    flags: u32,
}

/// An index list on the GPU.
pub struct WIdx {
    buf: Buf,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

impl Wgpu {
    /// Open device `index` of `api` and build the kernels.
    pub fn new(api: Api, index: usize) -> Result<Wgpu> {
        let list = adapters(api);
        let found = list.len();
        let Some(adapter) = list.into_iter().nth(index) else {
            bail!("{}:{index} was requested, but this machine has {found} {} device(s)", api.name(), api.name());
        };
        let info = info_of(api, index, &adapter);
        let af = adapter.features();
        if !af.contains(wgpu::Features::IMMEDIATES) {
            bail!("{} ({}) lacks immediates (push constants), which the kernels use", info.name, api.name());
        }
        if info.max_storage_buffers < 10 || info.max_immediates < 32 {
            bail!("{} ({}) allows {} storage buffers per kernel and {} bytes of immediates; the kernels need 10 and 32", info.name, api.name(), info.max_storage_buffers, info.max_immediates);
        }
        let mut features = wgpu::Features::IMMEDIATES;
        if info.double {
            features |= wgpu::Features::SHADER_F64;
        }
        let desc = wgpu::DeviceDescriptor { label: Some("atomsim"), required_features: features, required_limits: adapter.limits(), ..Default::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&desc)).map_err(|e| anyhow!("opening {} ({}): {e}", info.name, api.name()))?;
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let e2 = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let mut g = e2.lock().unwrap_or_else(|p| p.into_inner());
            if g.is_none() {
                // (the message with its causes: wgpu's own is often just "Validation Error")
                let mut msg = e.to_string();
                let mut src = std::error::Error::source(&e);
                while let Some(s) = src {
                    msg.push_str(&format!(": {s}"));
                    src = s.source();
                }
                *g = Some(msg);
            }
        }));
        let check = |what: &str| -> Result<()> {
            match error.lock().unwrap_or_else(|p| p.into_inner()).take() {
                Some(e) => bail!("{} ({}): {what}: {e}", info.name, api.name()),
                None => Ok(()),
            }
        };
        let mut pipes = HashMap::new();
        for k in Kernel::ALL {
            let (name, access) = k.layout();
            // (the kernels index their buffers with the model's own indices, as the CUDA kernels do: no bounds checks)
            let module = unsafe {
                device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(source(name, info.double).into()) }, wgpu::ShaderRuntimeChecks::unchecked())
            };
            check(&format!("compiling kernel {name}"))?;
            let entries: Vec<wgpu::BindGroupLayoutEntry> = access
                .iter()
                .enumerate()
                .map(|(b, ro)| wgpu::BindGroupLayoutEntry {
                    binding: b as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: *ro }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                })
                .collect();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(name), entries: &entries });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(name), bind_group_layouts: &[Some(&layout)], immediate_size: 32 });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                // (the dot product writes its workgroup memory before reading it)
                compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() },
                cache: None,
            });
            check(&format!("building kernel {name}"))?;
            pipes.insert(k, Pipe { pipeline, layout });
        }
        let dead = Arc::new(Mutex::new(vec![]));
        let real = if info.double { 8 } else { 4 };
        let make = |bytes: u64| -> Buf {
            let buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes.max(16).next_multiple_of(16), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            Buf { buf, id: NEXT_ID.fetch_add(1, Ordering::Relaxed), dead: dead.clone() }
        };
        let (scalars, partial, sentinel) = (make(SCALARS as u64 * real), make(DOT_GROUPS as u64 * real), make(16));
        check("allocating")?;
        let q = Queue { enc: None, pass: None, count: 0, work: 0.0, budget: WORK_FIRST, scalars: vec![], inflight: None, expected: 0, groups: HashMap::new() };
        Ok(Wgpu { info, device, queue, pipes, q: Mutex::new(q), scalars, partial, sentinel, dead, error })
    }

    /// The device this is.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn check(&self) -> Result<()> {
        if let Some(e) = self.error.lock().unwrap_or_else(|p| p.into_inner()).take() {
            bail!("{} ({}): {e}", self.info.name, self.info.api.name());
        }
        Ok(())
    }

    fn real(&self) -> u64 {
        if self.info.double { 8 } else { 4 }
    }

    /// A zeroed storage buffer.
    fn buffer(&self, bytes: u64) -> Result<Buf> {
        let size = bytes.max(16).next_multiple_of(16);
        if size > self.info.max_buffer {
            bail!("a buffer of {:.2} GB exceeds the largest storage buffer of {} ({:.2} GB)", size as f64 / 1e9, self.info.name, self.info.max_buffer as f64 / 1e9);
        }
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.check().with_context(|| format!("allocating {:.3} GB on {}", size as f64 / 1e9, self.info.name))?;
        Ok(Buf { buf, id: NEXT_ID.fetch_add(1, Ordering::Relaxed), dead: self.dead.clone() })
    }

    /// A buffer holding `data` as bytes (written when it is made: nothing queued reads it yet).
    fn filled(&self, data: &[u8]) -> Result<Buf> {
        let b = self.buffer(data.len() as u64)?;
        if !data.is_empty() {
            let mut padded;
            let bytes = if data.len().is_multiple_of(4) {
                data
            } else {
                padded = data.to_vec();
                padded.resize(data.len().next_multiple_of(4), 0);
                &padded
            };
            self.queue.write_buffer(&b.buf, 0, bytes);
        }
        Ok(b)
    }

    /// Real numbers as the device holds them.
    fn reals(&self, x: &[f64]) -> Result<Buf> {
        if self.info.double {
            self.filled(bytes_of(x))
        } else {
            let single: Vec<f32> = x.iter().map(|v| *v as f32).collect();
            self.filled(bytes_of(&single))
        }
    }

    /// Queue one kernel: its buffers in the order of its bindings, its whole
    /// numbers (`n` items and up to five more), and its real number if any.
    fn dispatch(&self, k: Kernel, bufs: &[&Buf], n: usize, more: [u32; 5], scalar: Option<f64>, groups: Option<u32>) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut q = self.q.lock().unwrap_or_else(|e| e.into_inner());
        if q.scalars.len() >= SCALARS {
            self.submit(&mut q)?;
        }
        let slot = q.scalars.len() as u32;
        if let Some(s) = scalar {
            q.scalars.push(s);
        }
        // the workgroups: one row, or rows of the most a row may hold
        let total = groups.unwrap_or((n as u64).div_ceil(THREADS as u64) as u32);
        let per_row = self.info.max_workgroups.min(65535);
        let (gx, gy) = if total <= per_row { (total, 1) } else { (per_row, total.div_ceil(per_row)) };
        let words = [n as u32, gx * THREADS, slot, more[0], more[1], more[2], more[3], more[4]];
        self.record(&mut q, k, bufs, &words, [gx, gy, 1]);
        q.count += 1;
        q.work += total as f64 * THREADS as f64 * if matches!(k, Kernel::Apply | Kernel::Step) { 64.0 } else { 1.0 };
        if q.count >= BATCH || q.work >= q.budget {
            self.submit(&mut q)?;
        }
        Ok(())
    }

    fn record(&self, q: &mut Queue, k: Kernel, bufs: &[&Buf], words: &[u32; 8], groups: [u32; 3]) {
        // bind groups of buffers that are gone hold their memory: let go of them
        {
            let mut dead = self.dead.lock().unwrap_or_else(|e| e.into_inner());
            if !dead.is_empty() {
                q.groups.retain(|(_, ids), _| !ids.iter().any(|i| dead.contains(i)));
                dead.clear();
            }
        }
        let pipe = &self.pipes[&k];
        let key = (k, bufs.iter().map(|b| b.id).collect::<Vec<_>>());
        if !q.groups.contains_key(&key) {
            let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.buf.as_entire_binding() }).collect();
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.layout, entries: &entries });
            q.groups.insert(key.clone(), bg);
        }
        if q.enc.is_none() {
            q.enc = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None }));
        }
        if q.pass.is_none() {
            let pass = q.enc.as_mut().unwrap().begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None }).forget_lifetime();
            q.pass = Some(pass);
        }
        let bg = q.groups[&key].clone();
        let pass = q.pass.as_mut().unwrap();
        pass.set_pipeline(&pipe.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.set_immediates(0, bytes_of(words));
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
    }

    /// Wait for the submission in flight; its measured time sets the size of the next ones.
    fn retire(&self, q: &mut Queue) -> Result<()> {
        let Some((idx, t0, work)) = q.inflight.take() else { return Ok(()) };
        self.device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: Some(SUBMIT_WAIT) }).map_err(|e| anyhow!("waiting for {}: {e}", self.info.name))?;
        let dt = t0.elapsed();
        if work > 0.0 {
            let fit = work * SUBMIT_TARGET.as_secs_f64() / dt.as_secs_f64().max(1e-6);
            q.budget = fit.min(4.0 * q.budget).max(THREADS as f64);
        }
        Ok(())
    }

    /// Submit what is queued, ending with the sentinel, after the submission
    /// in flight has finished (returns without waiting for this one).
    fn submit(&self, q: &mut Queue) -> Result<()> {
        if q.enc.is_none() {
            return self.check();
        }
        self.record(q, Kernel::Sentinel, &[&self.sentinel], &[0; 8], [1, 1, 1]);
        q.pass = None;
        let commands = q.enc.take().unwrap().finish();
        self.retire(q)?;
        if !q.scalars.is_empty() {
            if self.info.double {
                self.queue.write_buffer(&self.scalars.buf, 0, bytes_of(&q.scalars));
            } else {
                let single: Vec<f32> = q.scalars.iter().map(|v| *v as f32).collect();
                self.queue.write_buffer(&self.scalars.buf, 0, bytes_of(&single));
            }
            q.scalars.clear();
        }
        let idx = self.queue.submit(Some(commands));
        q.expected += 1;
        q.inflight = Some((idx, Instant::now(), q.work));
        q.count = 0;
        q.work = 0.0;
        self.check()
    }

    /// Submit everything, wait, and read `bytes` bytes of a buffer (if any)
    /// together with the sentinel's count, which must equal the submissions
    /// made: otherwise the driver dropped work.
    fn read_back(&self, src: Option<(&Buf, u64)>) -> Result<Vec<u8>> {
        let mut q = self.q.lock().unwrap_or_else(|e| e.into_inner());
        let size = src.map(|s| s.1.next_multiple_of(4)).unwrap_or(0);
        self.submit(&mut q)?;
        self.retire(&mut q)?;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: size + 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        if let Some((b, _)) = src {
            enc.copy_buffer_to_buffer(&b.buf, 0, &staging, 0, size);
        }
        enc.copy_buffer_to_buffer(&self.sentinel.buf, 0, &staging, size, 4);
        let idx = self.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: Some(SUBMIT_WAIT) }).map_err(|e| anyhow!("waiting for {}: {e}", self.info.name))?;
        rx.recv().map_err(|e| anyhow!("{e}"))?.map_err(|e| anyhow!("reading back from {}: {e}", self.info.name))?;
        let out = slice.get_mapped_range().map_err(|e| anyhow!("mapping a read-back buffer: {e:?}"))?.to_vec();
        staging.unmap();
        self.check()?;
        let got = u32::from_le_bytes(out[size as usize..size as usize + 4].try_into().unwrap());
        if got != q.expected {
            bail!("{} ({}) dropped queued work: {got} of {} submissions completed. The driver reset the GPU (on Linux, `journalctl -k` names it), and the results are not valid", self.info.name, self.info.api.name(), q.expected);
        }
        Ok(out)
    }

    /// Real numbers read from the device.
    fn read_reals(&self, b: &Buf, n: usize) -> Result<Vec<f64>> {
        let bytes = self.read_back(Some((b, n as u64 * self.real())))?;
        Ok(if self.info.double { bytes.as_chunks::<8>().0.iter().take(n).map(|c| f64::from_le_bytes(*c)).collect() } else { bytes.as_chunks::<4>().0.iter().take(n).map(|c| f32::from_le_bytes(*c) as f64).collect() })
    }

    /// The explicit time loop with the fused step kernel: one dispatch per
    /// step and source instead of three. The same arithmetic as
    /// [`atomsim_core::device::explicit`], in a different order of the terms.
    pub fn explicit_fused(&self, run: &Explicit) -> Result<ExplicitResult> {
        let n = run.minv.len();
        let d = run.k.dr;
        if run.k.dr != run.k.dc || run.sources.len() > 1 {
            return atomsim_core::device::explicit(self, run);
        }
        let dt = run.dt;
        let a: Vec<f64> = run.damp.iter().map(|v| 0.5 * v * dt).collect();
        let ca = self.upload(&(0..n).map(|i| dt * dt * run.minv[i] / (1.0 + a[i])).collect::<Vec<_>>())?;
        let cb = self.upload(&(0..n).map(|i| if run.minv[i] != 0.0 { (1.0 - a[i]) / (1.0 + a[i]) } else { 0.0 }).collect::<Vec<_>>())?;
        let cc = self.upload(&(0..n).map(|i| if run.minv[i] != 0.0 { 2.0 / (1.0 + a[i]) } else { 0.0 }).collect::<Vec<_>>())?;
        let k = self.operator(&run.k)?;
        let pattern = match run.sources.first() {
            Some(s) => self.upload(&s.pattern)?,
            None => self.zeros(n)?,
        };
        let mut u = self.zeros(n)?;
        let mut uold = self.zeros(n)?;
        let np = run.probes.len();
        let idx = self.upload_indices(&run.probes)?;
        let mut rec = self.zeros((np * run.steps).max(1))?;
        let mut snapshots = vec![];
        let nodes = k.nn[0] * k.nn[1] * k.nn[2];
        self.sync()?;
        let t0 = Instant::now();
        for step in 0..run.steps {
            let amp = run.sources.first().and_then(|s| s.signal.get(step).copied()).unwrap_or(0.0);
            self.dispatch(Kernel::Step, &[&u.buf, &uold.buf, &k.eidx, &k.escale, &k.table, &ca.buf, &cb.buf, &cc.buf, &pattern.buf, &self.scalars], nodes, [k.nn[0] as u32, k.nn[1] as u32, k.nn[2] as u32, (d | (d << 8)) as u32, k.flags], Some(amp), None)?;
            std::mem::swap(&mut u, &mut uold);
            if np > 0 {
                self.gather(&u, &idx, np, &mut rec, step * np)?;
            }
            if run.snapshots.contains(&(step + 1)) {
                snapshots.push(self.download(&u)?);
            }
        }
        self.sync()?;
        let seconds = t0.elapsed().as_secs_f64();
        let flat = self.download(&rec)?;
        let probes = (0..np).map(|p| (0..run.steps).map(|s| flat[s * np + p]).collect()).collect();
        Ok(ExplicitResult { probes, snapshots, last: self.download(&u)?, seconds, rate: (n * run.steps) as f64 / seconds.max(1e-12) })
    }
}

impl Device for Wgpu {
    type V = WVec;
    type Op = WOp;
    type Idx = WIdx;

    fn name(&self) -> String {
        format!("{} ({}{})", self.info.id(), self.info.name, if self.info.double { "" } else { ", single precision" })
    }
    fn zeros(&self, n: usize) -> Result<WVec> {
        Ok(WVec { buf: self.buffer(n as u64 * self.real())?, n })
    }
    fn upload(&self, x: &[f64]) -> Result<WVec> {
        Ok(WVec { buf: self.reals(x)?, n: x.len() })
    }
    fn write(&self, x: &[f64], v: &mut WVec) -> Result<()> {
        if x.len() != v.n {
            bail!("writing {} values into a vector of {}", x.len(), v.n);
        }
        if x.is_empty() {
            return Ok(());
        }
        // wgpu writes a buffer ahead of the commands of the next submission: what is queued and uses the vector goes first
        let mut q = self.q.lock().unwrap_or_else(|e| e.into_inner());
        self.submit(&mut q)?;
        let mut bytes: Vec<u8> = if self.info.double { bytes_of(x).to_vec() } else { bytes_of(&x.iter().map(|v| *v as f32).collect::<Vec<f32>>()).to_vec() };
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        self.queue.write_buffer(&v.buf.buf, 0, &bytes);
        self.check()
    }
    fn download(&self, v: &WVec) -> Result<Vec<f64>> {
        if v.n == 0 {
            return Ok(vec![]);
        }
        self.read_reals(&v.buf, v.n)
    }
    fn upload_indices(&self, idx: &[usize]) -> Result<WIdx> {
        if idx.iter().any(|i| *i > u32::MAX as usize) {
            bail!("an index list reaches beyond 2^32 entries, more than this backend addresses");
        }
        let v: Vec<u32> = if idx.is_empty() { vec![0] } else { idx.iter().map(|i| *i as u32).collect() };
        Ok(WIdx { buf: self.filled(bytes_of(&v))? })
    }
    fn operator(&self, op: &BlockOp<f64>) -> Result<WOp> {
        if op.dr > 4 {
            bail!("the GPU operator supports up to four degrees of freedom per node");
        }
        let nodes = op.nn[0] * op.nn[1] * op.nn[2];
        if nodes * op.dr.max(op.dc) > u32::MAX as usize {
            bail!("a lattice of {nodes} nodes is more than this backend addresses (2^32 entries)");
        }
        let table: &[f64] = if op.table.is_empty() { &[0.0] } else { &op.table };
        let escale: &[f64] = if op.escale.is_empty() { &[1.0] } else { &op.escale };
        Ok(WOp { eidx: self.filled(bytes_of(&op.eidx))?, escale: self.reals(escale)?, table: self.reals(table)?, nn: op.nn, dr: op.dr, dc: op.dc, flags: (op.kron as u32) | ((!op.escale.is_empty() as u32) << 1) })
    }
    fn apply(&self, op: &WOp, x: &WVec, y: &mut WVec) -> Result<()> {
        let nodes = op.nn[0] * op.nn[1] * op.nn[2];
        debug_assert_eq!(x.n, nodes * op.dc);
        debug_assert_eq!(y.n, nodes * op.dr);
        self.dispatch(Kernel::Apply, &[&x.buf, &y.buf, &op.eidx, &op.escale, &op.table], nodes, [op.nn[0] as u32, op.nn[1] as u32, op.nn[2] as u32, (op.dr | (op.dc << 8)) as u32, op.flags], None, None)
    }
    fn dot(&self, a: &WVec, b: &WVec) -> Result<f64> {
        if a.n == 0 {
            return Ok(0.0);
        }
        self.dispatch(Kernel::Dot, &[&a.buf, &b.buf, &self.partial], a.n, [DOT_GROUPS * THREADS, 0, 0, 0, 0], None, Some(DOT_GROUPS))?;
        Ok(self.read_reals(&self.partial, DOT_GROUPS as usize)?.iter().sum())
    }
    fn axpy(&self, alpha: f64, x: &WVec, y: &mut WVec) -> Result<()> {
        self.dispatch(Kernel::Axpy, &[&x.buf, &y.buf, &self.scalars], x.n, [0; 5], Some(alpha), None)
    }
    fn xpby(&self, x: &WVec, beta: f64, y: &mut WVec) -> Result<()> {
        self.dispatch(Kernel::Xpby, &[&x.buf, &y.buf, &self.scalars], x.n, [0; 5], Some(beta), None)
    }
    fn mul(&self, a: &WVec, b: &WVec, y: &mut WVec) -> Result<()> {
        self.dispatch(Kernel::Mul, &[&a.buf, &b.buf, &y.buf], a.n, [0; 5], None, None)
    }
    fn mul_assign(&self, d: &WVec, x: &mut WVec) -> Result<()> {
        self.dispatch(Kernel::MulAssign, &[&d.buf, &x.buf], d.n, [0; 5], None, None)
    }
    fn copy(&self, x: &WVec, y: &mut WVec) -> Result<()> {
        if x.n == 0 {
            return Ok(());
        }
        let mut q = self.q.lock().unwrap_or_else(|e| e.into_inner());
        q.pass = None;
        if q.enc.is_none() {
            q.enc = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None }));
        }
        q.enc.as_mut().unwrap().copy_buffer_to_buffer(&x.buf.buf, 0, &y.buf.buf, 0, (x.n as u64 * self.real()).next_multiple_of(4));
        q.count += 1;
        if q.count >= BATCH {
            self.submit(&mut q)?;
        }
        Ok(())
    }
    fn scale(&self, alpha: f64, x: &mut WVec) -> Result<()> {
        self.dispatch(Kernel::Scale, &[&x.buf, &self.scalars], x.n, [0; 5], Some(alpha), None)
    }
    fn leapfrog(&self, u: &WVec, uold: &mut WVec, r: &WVec, ca: &WVec, cb: &WVec, cc: &WVec) -> Result<()> {
        self.dispatch(Kernel::Leapfrog, &[&u.buf, &uold.buf, &r.buf, &ca.buf, &cb.buf, &cc.buf], u.n, [0; 5], None, None)
    }
    fn gather(&self, x: &WVec, idx: &WIdx, n: usize, out: &mut WVec, offset: usize) -> Result<()> {
        self.dispatch(Kernel::Gather, &[&x.buf, &idx.buf, &out.buf], n, [offset as u32, 0, 0, 0, 0], None, None)
    }
    fn sync(&self) -> Result<()> {
        self.read_back(None).map(|_| ())
    }
    fn double(&self) -> bool {
        self.info.double
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The driver is asked for the devices of an API once, whatever the
    /// number of calls: a driver that reports fewer devices the second time
    /// (as NVIDIA's does for the GB10 after a dozen instances) cannot move
    /// `vulkan:0` to another device while the program runs.
    #[test]
    fn the_devices_of_an_api_are_listed_once() {
        let kept: Mutex<Vec<(Api, Vec<&str>)>> = Mutex::new(Vec::new());
        let asked = std::cell::Cell::new(0);
        for _ in 0..20 {
            let list = once_per_api(&kept, Api::Vulkan, || {
                asked.set(asked.get() + 1);
                if asked.get() == 1 { vec!["the GPU", "the software device"] } else { vec!["the software device"] }
            });
            assert_eq!(list, vec!["the GPU", "the software device"]);
        }
        assert_eq!(asked.get(), 1);
        // each API has its own list
        let metal = once_per_api(&kept, Api::Metal, || {
            asked.set(asked.get() + 1);
            vec!["the Mac's GPU"]
        });
        assert_eq!((metal, asked.get()), (vec!["the Mac's GPU"], 2));
    }
}
