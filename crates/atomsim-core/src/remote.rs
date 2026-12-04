//! A device in another process: on this machine, or on another one.
//!
//! [`serve`] gives a device to whoever writes to its input: it reads the
//! operations of [`Device`] as messages, runs them on its device and answers
//! the ones that return numbers (dot products, downloads). [`Remote`] is the
//! other end: a [`Device`] whose vectors and operators are numbers that name
//! what the worker holds. The `atomsim worker` command serves a device on
//! its standard input and output, so `ssh HOST atomsim worker --device
//! cuda:0` puts the GPU of another machine behind a [`Remote`], with ssh as
//! the transport and its keys as the only credentials.
//!
//! With [`crate::split::Split`] several such devices share one grid: the
//! solvers then run on the GPUs of several machines. Operations that return
//! nothing are sent without waiting, so the workers compute at the same
//! time; what crosses the network per step of a solver is a few dozen
//! bytes per operation, the planes between the slabs, and the dot products.
//!
//! Messages are little-endian: one byte for the operation, then its
//! numbers; vectors travel as their bytes.

use crate::blockop::BlockOp;
use crate::device::Device;
use anyhow::{Context as _, Result, anyhow, bail};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Read, Write};
use std::rc::Rc;

const _: () = assert!(cfg!(target_endian = "little"), "the worker protocol sends numbers as they lie in memory, little-endian");

/// What a worker says first. A login shell may print before it: the client
/// reads up to these bytes.
const MAGIC: &[u8; 16] = b"\x00atomsim-worker\x01";
/// The version of the messages; both ends must have the same.
const PROTOCOL: u64 = 3;

mod op {
    pub const LATTICE: u8 = 1;
    pub const ZEROS: u8 = 2;
    pub const UPLOAD: u8 = 3;
    pub const WRITE: u8 = 4;
    pub const DOWNLOAD: u8 = 5;
    pub const INDICES: u8 = 6;
    pub const OPERATOR: u8 = 7;
    pub const APPLY: u8 = 8;
    pub const DOT: u8 = 9;
    pub const AXPY: u8 = 10;
    pub const XPBY: u8 = 11;
    pub const MUL: u8 = 12;
    pub const MUL_ASSIGN: u8 = 13;
    pub const COPY: u8 = 14;
    pub const SCALE: u8 = 15;
    pub const LEAPFROG: u8 = 16;
    pub const GATHER: u8 = 17;
    pub const SYNC: u8 = 18;
    pub const FREE_VECTOR: u8 = 19;
    pub const FREE_OPERATOR: u8 = 20;
    pub const FREE_INDICES: u8 = 21;
    pub const BYE: u8 = 22;
    pub const STEP: u8 = 23;
    pub const DOTS: u8 = 24;
    pub const COMBINE: u8 = 25;
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn put_u64(w: &mut dyn Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn put_f64(w: &mut dyn Write, v: f64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn put_text(w: &mut dyn Write, s: &str) -> std::io::Result<()> {
    put_u64(w, s.len() as u64)?;
    w.write_all(s.as_bytes())
}

fn get_u8(r: &mut dyn Read) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn get_u64(r: &mut dyn Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn get_f64(r: &mut dyn Read) -> std::io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

/// Most entries one message may carry (a corrupted length must not ask for all the memory there is).
const MOST: u64 = 1 << 36;

fn get_vec<T: Copy + Default>(r: &mut dyn Read) -> std::io::Result<Vec<T>> {
    let n = get_u64(r)?;
    if n > MOST {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("a message announces {n} entries")));
    }
    let mut v = vec![T::default(); n as usize];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v.as_slice())) };
    r.read_exact(bytes)?;
    Ok(v)
}

fn put_vec<T: Copy>(w: &mut dyn Write, v: &[T]) -> std::io::Result<()> {
    put_u64(w, v.len() as u64)?;
    w.write_all(bytes_of(v))
}

fn get_text(r: &mut dyn Read) -> std::io::Result<String> {
    Ok(String::from_utf8_lossy(&get_vec::<u8>(r)?).into_owned())
}

/// Serve `dev` to the client on `input` and `output` until it says goodbye
/// or goes away. `gpu` says whether the device is a GPU (the client decides
/// with it between direct and iterative methods, as for a device of its
/// own).
pub fn serve<D: Device>(dev: &D, gpu: bool, input: &mut dyn Read, output: &mut dyn Write) -> Result<()> {
    let mut r = BufReader::with_capacity(1 << 20, input);
    let mut w = BufWriter::with_capacity(1 << 20, output);
    w.write_all(MAGIC)?;
    put_u64(&mut w, PROTOCOL)?;
    put_text(&mut w, &dev.name())?;
    w.write_all(&[dev.double() as u8, gpu as u8, dev.has_step() as u8])?;
    w.flush()?;
    let mut vecs: HashMap<u64, D::V> = HashMap::new();
    let mut ops: HashMap<u64, D::Op> = HashMap::new();
    let mut lists: HashMap<u64, D::Idx> = HashMap::new();
    // the first failure, told with the next answer
    let mut failed: Option<String> = None;
    loop {
        let code = match get_u8(&mut r) {
            Ok(c) => c,
            // the client went away
            Err(_) => return Ok(()),
        };
        let mut reply: Option<Vec<u8>> = None;
        let step = (|| -> Result<bool> {
            let vec = |m: &HashMap<u64, D::V>, id: u64| -> Result<()> { if m.contains_key(&id) { Ok(()) } else { Err(anyhow!("the worker has no vector {id}")) } };
            match code {
                op::LATTICE => {
                    let nn = [get_u64(&mut r)? as usize, get_u64(&mut r)? as usize, get_u64(&mut r)? as usize];
                    dev.lattice(nn)?;
                }
                op::ZEROS => {
                    let (id, n) = (get_u64(&mut r)?, get_u64(&mut r)?);
                    vecs.insert(id, dev.zeros(n as usize)?);
                }
                op::UPLOAD => {
                    let id = get_u64(&mut r)?;
                    let x: Vec<f64> = get_vec(&mut r)?;
                    vecs.insert(id, dev.upload(&x)?);
                }
                op::WRITE => {
                    let id = get_u64(&mut r)?;
                    let x: Vec<f64> = get_vec(&mut r)?;
                    dev.write(&x, vecs.get_mut(&id).ok_or_else(|| anyhow!("the worker has no vector {id}"))?)?;
                }
                op::DOWNLOAD => {
                    let id = get_u64(&mut r)?;
                    let x = dev.download(vecs.get(&id).ok_or_else(|| anyhow!("the worker has no vector {id}"))?)?;
                    let mut out = Vec::with_capacity(8 + 8 * x.len());
                    put_vec(&mut out, &x)?;
                    reply = Some(out);
                }
                op::INDICES => {
                    let id = get_u64(&mut r)?;
                    let idx: Vec<u64> = get_vec(&mut r)?;
                    lists.insert(id, dev.upload_indices(&idx.iter().map(|i| *i as usize).collect::<Vec<_>>())?);
                }
                op::OPERATOR => {
                    let id = get_u64(&mut r)?;
                    let nn = [get_u64(&mut r)? as usize, get_u64(&mut r)? as usize, get_u64(&mut r)? as usize];
                    let (dr, dc, kron) = (get_u64(&mut r)? as usize, get_u64(&mut r)? as usize, get_u8(&mut r)? != 0);
                    let (eidx, escale, table): (Vec<u32>, Vec<f64>, Vec<f64>) = (get_vec(&mut r)?, get_vec(&mut r)?, get_vec(&mut r)?);
                    ops.insert(id, dev.operator(&BlockOp { nn, dr, dc, kron, eidx, escale, table })?);
                }
                op::APPLY => {
                    let (a, x, y) = (get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?);
                    vec(&vecs, x)?;
                    let mut out = vecs.remove(&y).ok_or_else(|| anyhow!("the worker has no vector {y}"))?;
                    let done = match (ops.get(&a), vecs.get(&x)) {
                        (Some(a), Some(x)) => dev.apply(a, x, &mut out),
                        _ => Err(anyhow!("the worker lacks the operator or the vector of an application")),
                    };
                    vecs.insert(y, out);
                    done?;
                }
                op::DOT => {
                    let (a, b) = (get_u64(&mut r)?, get_u64(&mut r)?);
                    let (Some(a), Some(b)) = (vecs.get(&a), vecs.get(&b)) else { bail!("the worker lacks a vector of a dot product") };
                    reply = Some(dev.dot(a, b)?.to_le_bytes().to_vec());
                }
                op::DOTS => {
                    let ids: Vec<u64> = get_vec(&mut r)?;
                    let mut pairs = Vec::with_capacity(ids.len() / 2);
                    for p in ids.chunks_exact(2) {
                        let (Some(a), Some(b)) = (vecs.get(&p[0]), vecs.get(&p[1])) else { bail!("the worker lacks a vector of a dot product") };
                        pairs.push((a, b));
                    }
                    let mut out = Vec::with_capacity(8 + 8 * pairs.len());
                    put_vec(&mut out, &dev.dots(&pairs)?)?;
                    reply = Some(out);
                }
                op::COMBINE => {
                    let y = get_u64(&mut r)?;
                    let (ids, coef): (Vec<u64>, Vec<f64>) = (get_vec(&mut r)?, get_vec(&mut r)?);
                    let mut out = vecs.remove(&y).ok_or_else(|| anyhow!("the worker has no vector {y}"))?;
                    let basis: Option<Vec<&D::V>> = ids.iter().map(|i| vecs.get(i)).collect();
                    let done = match basis {
                        Some(basis) => dev.combine(&basis, &coef, &mut out),
                        None => Err(anyhow!("the worker lacks a vector of a combination (or it is both read and written)")),
                    };
                    vecs.insert(y, out);
                    done?;
                }
                op::AXPY | op::XPBY => {
                    let (alpha, x, y) = (get_f64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?);
                    vec(&vecs, x)?;
                    let mut out = vecs.remove(&y).ok_or_else(|| anyhow!("the worker has no vector {y}"))?;
                    let done = match vecs.get(&x) {
                        Some(x) if code == op::AXPY => dev.axpy(alpha, x, &mut out),
                        Some(x) => dev.xpby(x, alpha, &mut out),
                        None => Err(anyhow!("a vector is both read and written")),
                    };
                    vecs.insert(y, out);
                    done?;
                }
                op::MUL => {
                    let (a, b, y) = (get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?);
                    let mut out = vecs.remove(&y).ok_or_else(|| anyhow!("the worker has no vector {y}"))?;
                    let done = match (vecs.get(&a), vecs.get(&b)) {
                        (Some(a), Some(b)) => dev.mul(a, b, &mut out),
                        _ => Err(anyhow!("the worker lacks a vector of a product")),
                    };
                    vecs.insert(y, out);
                    done?;
                }
                op::MUL_ASSIGN | op::COPY => {
                    let (x, y) = (get_u64(&mut r)?, get_u64(&mut r)?);
                    let mut out = vecs.remove(&y).ok_or_else(|| anyhow!("the worker has no vector {y}"))?;
                    let done = match vecs.get(&x) {
                        Some(x) if code == op::COPY => dev.copy(x, &mut out),
                        Some(x) => dev.mul_assign(x, &mut out),
                        None => Err(anyhow!("the worker lacks a vector")),
                    };
                    vecs.insert(y, out);
                    done?;
                }
                op::SCALE => {
                    let (alpha, x) = (get_f64(&mut r)?, get_u64(&mut r)?);
                    dev.scale(alpha, vecs.get_mut(&x).ok_or_else(|| anyhow!("the worker has no vector {x}"))?)?;
                }
                op::LEAPFROG => {
                    let ids: [u64; 6] = [get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?];
                    let mut out = vecs.remove(&ids[1]).ok_or_else(|| anyhow!("the worker has no vector {}", ids[1]))?;
                    let done = match (vecs.get(&ids[0]), vecs.get(&ids[2]), vecs.get(&ids[3]), vecs.get(&ids[4]), vecs.get(&ids[5])) {
                        (Some(u), Some(res), Some(ca), Some(cb), Some(cc)) => dev.leapfrog(u, &mut out, res, ca, cb, cc),
                        _ => Err(anyhow!("the worker lacks a vector of a time step")),
                    };
                    vecs.insert(ids[1], out);
                    done?;
                }
                op::STEP => {
                    let ids: [u64; 7] = [get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?];
                    let amp = get_f64(&mut r)?;
                    let mut out = vecs.remove(&ids[2]).ok_or_else(|| anyhow!("the worker has no vector {}", ids[2]))?;
                    let done = match (ops.get(&ids[0]), vecs.get(&ids[1]), vecs.get(&ids[3]), vecs.get(&ids[4]), vecs.get(&ids[5]), vecs.get(&ids[6])) {
                        (Some(a), Some(u), Some(ca), Some(cb), Some(cc), Some(pattern)) => dev.step(a, u, &mut out, ca, cb, cc, pattern, amp),
                        _ => Err(anyhow!("the worker lacks the operator or a vector of a time step")),
                    };
                    vecs.insert(ids[2], out);
                    done?;
                }
                op::GATHER => {
                    let (x, idx, n, y, offset) = (get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)? as usize, get_u64(&mut r)?, get_u64(&mut r)? as usize);
                    let mut out = vecs.remove(&y).ok_or_else(|| anyhow!("the worker has no vector {y}"))?;
                    let done = match (vecs.get(&x), lists.get(&idx)) {
                        (Some(x), Some(idx)) => dev.gather(x, idx, n, &mut out, offset),
                        _ => Err(anyhow!("the worker lacks the vector or the list of a gather")),
                    };
                    vecs.insert(y, out);
                    done?;
                }
                op::SYNC => {
                    dev.sync()?;
                    reply = Some(vec![]);
                }
                op::FREE_VECTOR => {
                    vecs.remove(&get_u64(&mut r)?);
                }
                op::FREE_OPERATOR => {
                    ops.remove(&get_u64(&mut r)?);
                }
                op::FREE_INDICES => {
                    lists.remove(&get_u64(&mut r)?);
                }
                op::BYE => return Ok(true),
                other => bail!("unknown message {other} (the client is of another version of atomsim?)"),
            }
            Ok(false)
        })();
        let answers = matches!(code, op::DOWNLOAD | op::DOT | op::DOTS | op::SYNC);
        match step {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(e) => {
                // a message that could not be read leaves the stream out of step: nothing more can be done
                if e.downcast_ref::<std::io::Error>().is_some() {
                    return Err(e).context("reading from the client");
                }
                if failed.is_none() {
                    failed = Some(format!("{e:#}"));
                }
            }
        }
        if answers {
            match (&failed, reply) {
                (None, Some(body)) => {
                    w.write_all(&[0])?;
                    w.write_all(&body)?;
                }
                (f, _) => {
                    w.write_all(&[1])?;
                    put_text(&mut w, f.as_deref().unwrap_or("the worker has no answer"))?;
                }
            }
            w.flush()?;
        }
    }
}

struct Conn {
    w: BufWriter<Box<dyn Write>>,
    r: BufReader<Box<dyn Read>>,
    next: u64,
    /// Who the worker is, for messages.
    what: String,
    child: Option<std::process::Child>,
}

impl Conn {
    fn gone(&self, e: std::io::Error) -> anyhow::Error {
        anyhow!("the worker {} went away: {e}", self.what)
    }
    /// Send a message that has no answer.
    fn send(&mut self, f: impl FnOnce(&mut dyn Write) -> std::io::Result<()>) -> Result<()> {
        let r = f(&mut self.w).and_then(|_| self.w.flush());
        r.map_err(|e| self.gone(e))
    }
    /// The status of an answer.
    fn status(&mut self) -> Result<()> {
        match get_u8(&mut self.r).map_err(|e| self.gone(e))? {
            0 => Ok(()),
            _ => {
                let msg = get_text(&mut self.r).map_err(|e| self.gone(e))?;
                bail!("{}: {msg}", self.what)
            }
        }
    }
}

impl Drop for Conn {
    fn drop(&mut self) {
        let _ = self.w.write_all(&[op::BYE]);
        let _ = self.w.flush();
        if let Some(mut c) = self.child.take() {
            let _ = c.wait();
        }
    }
}

/// A device served by a worker.
pub struct Remote {
    conn: Rc<RefCell<Conn>>,
    name: String,
    double: bool,
    gpu: bool,
    step: bool,
}

/// What a worker holds, by its number; told to let go of it when dropped.
pub struct Handle {
    id: u64,
    n: usize,
    free: u8,
    conn: Rc<RefCell<Conn>>,
}

impl Drop for Handle {
    fn drop(&mut self) {
        if let Ok(mut c) = self.conn.try_borrow_mut() {
            let (code, id) = (self.free, self.id);
            let _ = c.send(|w| {
                w.write_all(&[code])?;
                put_u64(w, id)
            });
        }
    }
}

impl Remote {
    /// The device behind a worker that reads `output` and writes `input`
    /// (`what` names it in messages).
    pub fn connect(input: Box<dyn Read>, output: Box<dyn Write>, what: &str) -> Result<Remote> {
        Remote::over(input, output, what, None)
    }

    /// Start a worker (`command` with its arguments) and take its device:
    /// `["atomsim", "worker", "--device", "cuda:1"]` on this machine, or the
    /// same behind `ssh HOST` on another.
    pub fn spawn(command: &[String], what: &str) -> Result<Remote> {
        let (program, args) = command.split_first().ok_or_else(|| anyhow!("no command for the worker {what}"))?;
        let mut child = std::process::Command::new(program)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .with_context(|| format!("starting the worker {what} ({})", command.join(" ")))?;
        let (stdin, stdout) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
        Remote::over(Box::new(stdout), Box::new(stdin), what, Some(child))
    }

    fn over(input: Box<dyn Read>, output: Box<dyn Write>, what: &str, child: Option<std::process::Child>) -> Result<Remote> {
        let mut conn = Conn { w: BufWriter::with_capacity(1 << 20, output), r: BufReader::with_capacity(1 << 20, input), next: 1, what: what.to_string(), child };
        // what a shell printed before the worker started is skipped
        let mut seen = 0usize;
        let mut skipped = 0usize;
        while seen < MAGIC.len() {
            let b = get_u8(&mut conn.r).map_err(|_| anyhow!("the worker {what} did not start (is atomsim installed there, and of this version?)"))?;
            seen = if b == MAGIC[seen] { seen + 1 } else if b == MAGIC[0] { 1 } else { 0 };
            skipped += 1;
            if skipped > 1 << 20 {
                bail!("the worker {what} did not answer as an atomsim worker");
            }
        }
        let version = get_u64(&mut conn.r).map_err(|e| conn.gone(e))?;
        if version != PROTOCOL {
            bail!("the worker {what} speaks version {version} of the worker messages, this atomsim version {PROTOCOL}: install the same atomsim on both machines");
        }
        let name = get_text(&mut conn.r).map_err(|e| conn.gone(e))?;
        let mut flags = [0u8; 3];
        conn.r.read_exact(&mut flags).map_err(|e| conn.gone(e))?;
        Ok(Remote { conn: Rc::new(RefCell::new(conn)), name: format!("{what}: {name}"), double: flags[0] != 0, gpu: flags[1] != 0, step: flags[2] != 0 })
    }

    /// Whether the worker's device is a GPU.
    pub fn is_gpu(&self) -> bool {
        self.gpu
    }

    fn handle(&self, n: usize, free: u8) -> Handle {
        let mut c = self.conn.borrow_mut();
        c.next += 1;
        Handle { id: c.next, n, free, conn: self.conn.clone() }
    }

    fn ids(&self, code: u8, ids: &[u64]) -> Result<()> {
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[code])?;
            ids.iter().try_for_each(|i| put_u64(w, *i))
        })
    }
}

impl Device for Remote {
    type V = Handle;
    type Op = Handle;
    type Idx = Handle;

    fn name(&self) -> String {
        self.name.clone()
    }
    fn lattice(&self, nn: [usize; 3]) -> Result<()> {
        self.ids(op::LATTICE, &[nn[0] as u64, nn[1] as u64, nn[2] as u64])
    }
    fn zeros(&self, n: usize) -> Result<Handle> {
        let h = self.handle(n, op::FREE_VECTOR);
        self.ids(op::ZEROS, &[h.id, n as u64])?;
        Ok(h)
    }
    fn upload(&self, x: &[f64]) -> Result<Handle> {
        let h = self.handle(x.len(), op::FREE_VECTOR);
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[op::UPLOAD])?;
            put_u64(w, h.id)?;
            put_vec(w, x)
        })?;
        Ok(h)
    }
    fn write(&self, x: &[f64], v: &mut Handle) -> Result<()> {
        if x.len() != v.n {
            bail!("writing {} values into a vector of {}", x.len(), v.n);
        }
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[op::WRITE])?;
            put_u64(w, v.id)?;
            put_vec(w, x)
        })
    }
    fn download(&self, v: &Handle) -> Result<Vec<f64>> {
        self.ids(op::DOWNLOAD, &[v.id])?;
        let mut c = self.conn.borrow_mut();
        c.status()?;
        let x = get_vec(&mut c.r);
        x.map_err(|e| c.gone(e))
    }
    fn upload_indices(&self, idx: &[usize]) -> Result<Handle> {
        let h = self.handle(idx.len(), op::FREE_INDICES);
        let wide: Vec<u64> = idx.iter().map(|i| *i as u64).collect();
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[op::INDICES])?;
            put_u64(w, h.id)?;
            put_vec(w, &wide)
        })?;
        Ok(h)
    }
    fn operator(&self, a: &BlockOp<f64>) -> Result<Handle> {
        let h = self.handle(0, op::FREE_OPERATOR);
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[op::OPERATOR])?;
            for v in [h.id, a.nn[0] as u64, a.nn[1] as u64, a.nn[2] as u64, a.dr as u64, a.dc as u64] {
                put_u64(w, v)?;
            }
            w.write_all(&[a.kron as u8])?;
            put_vec(w, &a.eidx)?;
            put_vec(w, &a.escale)?;
            put_vec(w, &a.table)
        })?;
        Ok(h)
    }
    fn apply(&self, a: &Handle, x: &Handle, y: &mut Handle) -> Result<()> {
        self.ids(op::APPLY, &[a.id, x.id, y.id])
    }
    fn dot(&self, a: &Handle, b: &Handle) -> Result<f64> {
        self.ids(op::DOT, &[a.id, b.id])?;
        let mut c = self.conn.borrow_mut();
        c.status()?;
        let v = get_f64(&mut c.r);
        v.map_err(|e| c.gone(e))
    }
    fn dots(&self, pairs: &[(&Handle, &Handle)]) -> Result<Vec<f64>> {
        if pairs.is_empty() {
            return Ok(vec![]);
        }
        let ids: Vec<u64> = pairs.iter().flat_map(|(a, b)| [a.id, b.id]).collect();
        let mut c = self.conn.borrow_mut();
        c.send(|w| {
            w.write_all(&[op::DOTS])?;
            put_vec(w, &ids)
        })?;
        c.status()?;
        let v = get_vec(&mut c.r);
        v.map_err(|e| c.gone(e))
    }
    fn combine(&self, basis: &[&Handle], coef: &[f64], out: &mut Handle) -> Result<()> {
        if basis.len() != coef.len() {
            bail!("a combination of {} vectors with {} coefficients", basis.len(), coef.len());
        }
        let ids: Vec<u64> = basis.iter().map(|b| b.id).collect();
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[op::COMBINE])?;
            put_u64(w, out.id)?;
            put_vec(w, &ids)?;
            put_vec(w, coef)
        })
    }
    fn axpy(&self, alpha: f64, x: &Handle, y: &mut Handle) -> Result<()> {
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[op::AXPY])?;
            put_f64(w, alpha)?;
            put_u64(w, x.id)?;
            put_u64(w, y.id)
        })
    }
    fn xpby(&self, x: &Handle, beta: f64, y: &mut Handle) -> Result<()> {
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[op::XPBY])?;
            put_f64(w, beta)?;
            put_u64(w, x.id)?;
            put_u64(w, y.id)
        })
    }
    fn mul(&self, a: &Handle, b: &Handle, y: &mut Handle) -> Result<()> {
        self.ids(op::MUL, &[a.id, b.id, y.id])
    }
    fn mul_assign(&self, d: &Handle, x: &mut Handle) -> Result<()> {
        self.ids(op::MUL_ASSIGN, &[d.id, x.id])
    }
    fn copy(&self, x: &Handle, y: &mut Handle) -> Result<()> {
        self.ids(op::COPY, &[x.id, y.id])
    }
    fn scale(&self, alpha: f64, x: &mut Handle) -> Result<()> {
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[op::SCALE])?;
            put_f64(w, alpha)?;
            put_u64(w, x.id)
        })
    }
    fn leapfrog(&self, u: &Handle, uold: &mut Handle, r: &Handle, ca: &Handle, cb: &Handle, cc: &Handle) -> Result<()> {
        self.ids(op::LEAPFROG, &[u.id, uold.id, r.id, ca.id, cb.id, cc.id])
    }
    fn gather(&self, x: &Handle, idx: &Handle, n: usize, out: &mut Handle, offset: usize) -> Result<()> {
        self.ids(op::GATHER, &[x.id, idx.id, n as u64, out.id, offset as u64])
    }
    fn has_step(&self) -> bool {
        self.step
    }
    fn step(&self, a: &Handle, u: &Handle, uold: &mut Handle, ca: &Handle, cb: &Handle, cc: &Handle, pattern: &Handle, amp: f64) -> Result<()> {
        self.conn.borrow_mut().send(|w| {
            w.write_all(&[op::STEP])?;
            for id in [a.id, u.id, uold.id, ca.id, cb.id, cc.id, pattern.id] {
                put_u64(w, id)?;
            }
            put_f64(w, amp)
        })
    }
    fn sync(&self) -> Result<()> {
        self.ids(op::SYNC, &[])?;
        self.conn.borrow_mut().status()
    }
    fn double(&self) -> bool {
        self.double
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Cpu, Source, explicit, lobpcg_with, pcg_with, signal};
    use crate::material::Material;
    use crate::mech::tests::{beam_model, face};
    use crate::mech::{Fixed, Load, Mech};
    use crate::split::Split;

    /// A worker on a thread of this process, serving the CPU through pipes.
    fn worker(name: &str) -> (Remote, std::thread::JoinHandle<()>) {
        let (mut to_worker_r, to_worker_w) = std::io::pipe().unwrap();
        let (from_worker_r, mut from_worker_w) = std::io::pipe().unwrap();
        let t = std::thread::spawn(move || serve(&Cpu, false, &mut to_worker_r, &mut from_worker_w).unwrap());
        (Remote::connect(Box::new(from_worker_r), Box::new(to_worker_w), name).unwrap(), t)
    }

    #[test]
    fn a_worker_runs_the_solvers_of_its_client() {
        let (l, w, t) = (40e-6, 8e-6, 4e-6);
        let model = beam_model(l, w, t, [20, 4, 2], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f = mech.load_vector(&[Load::Force { region: face(0, l), force: [0.0, 1e-7, -1e-6] }], None).unwrap();
        let (mask, dinv): (Vec<f64>, Vec<f64>) = (mech.mask(), mech.k.diagonal().iter().map(|d| if *d > 0.0 { 1.0 / d } else { 0.0 }).collect());
        let mg = mech.multigrid(0.0, Default::default()).unwrap();
        let (here, _) = pcg_with(&Cpu, &mech.k, &f, &mask, &dinv, Some(&mg), 1e-11, 500).unwrap();
        let scale = here.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        // one worker
        let (dev, thread) = worker("one");
        assert!(dev.name().starts_with("one: cpu") && dev.double() && !dev.is_gpu());
        let (there, info) = pcg_with(&dev, &mech.k, &f, &mask, &dinv, Some(&mg), 1e-11, 500).unwrap();
        assert!(info.converged && here == there, "the worker computes what its device computes, to the bit");
        // an explicit run through the worker, with its fused step
        let mut run = mech.explicit(0.9, None, 200, None);
        run.sources = vec![Source { pattern: f.clone(), signal: signal::ricker(1.0 / (40.0 * run.dt), run.dt, 200) }];
        run.probes = vec![3 * model.grid.node(20, 2, 1) + 2];
        assert!(dev.has_step());
        assert_eq!(explicit(&dev, &run).unwrap().probes, explicit(&Cpu, &run).unwrap().probes);
        // the block eigen-solver: its dot products and its combinations are one message each
        let n = mech.n_lattice();
        let guess: Vec<Vec<f64>> = (0..5).map(|j| (0..n).map(|d| ((d * (j + 3) * 2654435761) % 1009) as f64 / 1009.0 - 0.5).collect()).collect();
        let near = lobpcg_with(&Cpu, &mech.k, &mech.m, &mask, &dinv, Some((&mg, 0.0)), &guess, 3, 1e-8, 500).unwrap();
        let far = lobpcg_with(&dev, &mech.k, &mech.m, &mask, &dinv, Some((&mg, 0.0)), &guess, 3, 1e-8, 500).unwrap();
        assert!(near.converged && far.converged && near.iterations == far.iterations && near.values == far.values && near.vectors == far.vectors, "modes through the worker, to the bit");
        // an operation on something the worker does not hold is told with the next answer
        let stray = Handle { id: 99_999, n: 3, free: op::FREE_VECTOR, conn: dev.conn.clone() };
        let mut y = dev.zeros(3).unwrap();
        dev.axpy(1.0, &stray, &mut y).unwrap();
        let err = dev.sync().err().expect("an error from the worker").to_string();
        assert!(err.contains("one") && err.contains("vector"), "{err}");
        drop((stray, y));
        drop(dev);
        thread.join().unwrap();
        // (also when the next answer is that of the operation itself)
        let (dev, thread) = worker("other");
        let stray = Handle { id: 99_999, n: 3, free: op::FREE_VECTOR, conn: dev.conn.clone() };
        let y = dev.upload(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(dev.dots(&[(&y, &y), (&y, &y)]).unwrap(), vec![14.0, 14.0]);
        let err = dev.dots(&[(&y, &y), (&stray, &y)]).err().expect("an error from the worker").to_string();
        assert!(err.contains("other") && err.contains("dot product"), "{err}");
        drop((stray, y));
        drop(dev);
        thread.join().unwrap();
        // two workers share the grid
        let ((a, ta), (b, tb)) = (worker("left"), worker("right"));
        let both = Split::new(vec![a, b]).unwrap();
        let (cut, info) = pcg_with(&both, &mech.k, &f, &mask, &dinv, Some(&mg), 1e-11, 500).unwrap();
        assert!(info.converged && here.iter().zip(&cut).all(|(p, q)| (p - q).abs() < 1e-8 * scale));
        assert_eq!(both.slabs().unwrap(), vec![0, 11, 21]);
        drop(both);
        ta.join().unwrap();
        tb.join().unwrap();
    }

    #[test]
    fn a_stream_that_is_no_worker_is_refused() {
        let (r, mut w) = std::io::pipe().unwrap();
        let (_, sink) = std::io::pipe().unwrap();
        w.write_all(b"Welcome to this machine\n").unwrap();
        drop(w);
        let err = Remote::connect(Box::new(r), Box::new(sink), "elsewhere").err().expect("no worker").to_string();
        assert!(err.contains("elsewhere") && err.contains("did not start"), "{err}");
        // a worker of another version of the messages
        let (r, mut w) = std::io::pipe().unwrap();
        let (_, sink) = std::io::pipe().unwrap();
        w.write_all(b"motd\n").unwrap();
        w.write_all(MAGIC).unwrap();
        put_u64(&mut w, PROTOCOL + 1).unwrap();
        drop(w);
        let err = Remote::connect(Box::new(r), Box::new(sink), "elsewhere").err().expect("another version").to_string();
        assert!(err.contains("version"), "{err}");
    }
}
