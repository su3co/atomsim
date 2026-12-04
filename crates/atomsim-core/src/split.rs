//! Several devices as one.
//!
//! [`Split`] is a [`Device`] made of devices: the grid is cut into slabs
//! along x, one per device, and every operation runs on all of them. Since
//! the solvers (conjugate gradients with its multigrid cycle, the block
//! eigen-solver, explicit time stepping) are written against [`Device`],
//! they run on two GPUs, or on GPUs of several machines (a device may be a
//! [`crate::remote::Remote`] one), as they run on one.
//!
//! A slab holds the node planes it owns and one more on each side where it
//! has a neighbour (a ghost plane). Operations that act entry by entry and
//! dot products need nothing from the neighbours: the ghost entries are kept
//! at zero, so that a dot product counts every node once. The operator needs
//! the neighbours' values: before it is applied, each slab receives the
//! plane next to it from its neighbour; afterwards the ghost entries are
//! zero again. The planes cross through the host, two per interface and
//! application: next to the operator on a slab of a large grid that is
//! little.
//!
//! A vector whose length is a whole number of values per node of the
//! lattice (one to four) is cut into slabs; any other (the record of the
//! probes) lives on the first device.

use crate::blockop::BlockOp;
use crate::device::Device;
use anyhow::{Result, bail};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// How a lattice is cut into slabs.
#[derive(Clone, Debug, PartialEq)]
struct Layout {
    nn: [usize; 3],
    /// First node plane of each slab, and the number of planes at the end.
    bounds: Vec<usize>,
}

impl Layout {
    /// Nodes of a plane.
    fn plane(&self) -> usize {
        self.nn[1] * self.nn[2]
    }
    fn nodes(&self) -> usize {
        self.nn[0] * self.plane()
    }
    fn slabs(&self) -> usize {
        self.bounds.len() - 1
    }
    /// Whether slab `s` has a ghost plane below and above.
    fn ghosts(&self, s: usize) -> (bool, bool) {
        (s > 0, s + 1 < self.slabs())
    }
    /// The first plane a slab holds and how many it holds, ghosts included.
    fn held(&self, s: usize) -> (usize, usize) {
        let (lo, hi) = self.ghosts(s);
        (self.bounds[s] - lo as usize, self.bounds[s + 1] - self.bounds[s] + lo as usize + hi as usize)
    }
    /// The slab that owns a plane.
    fn owner(&self, plane: usize) -> usize {
        (0..self.slabs()).find(|s| plane < self.bounds[s + 1]).unwrap_or(self.slabs() - 1)
    }
}

/// Several devices as one device.
pub struct Split<D: Device> {
    devs: Vec<D>,
    /// Share of the planes each device takes.
    weights: Vec<f64>,
    layout: RefCell<Option<Rc<Layout>>>,
    /// Index lists `start..start + n` on a device.
    ranges: RefCell<HashMap<(usize, usize, usize), Rc<D::Idx>>>,
    /// A vector of `n` zeros on a device, and one of `n` entries to work in.
    zeros: RefCell<HashMap<(usize, usize), Rc<D::V>>>,
    scratch: RefCell<HashMap<(usize, usize), Rc<RefCell<D::V>>>>,
}

/// A vector on the devices.
pub struct SVec<D: Device> {
    n: usize,
    /// Values per node of a vector cut into slabs; 0: the whole vector is on
    /// the first device.
    comps: usize,
    layout: Option<Rc<Layout>>,
    parts: Vec<RefCell<D::V>>,
}

/// A lattice operator on the devices.
pub struct SOp<D: Device> {
    layout: Rc<Layout>,
    parts: Vec<D::Op>,
    dr: usize,
    dc: usize,
}

/// Per slab: the entries of a list that lie in it, as the slab numbers them,
/// and where they stand in the list.
type Lists<D> = Vec<(<D as Device>::Idx, Vec<usize>)>;

/// An index list on the devices.
pub struct SIdx<D: Device> {
    idx: Vec<usize>,
    /// The list on the first device (for vectors that live there).
    whole: D::Idx,
    /// The list cut by slab, for vectors of each number of values per node.
    cut: RefCell<HashMap<(usize, usize), Rc<Lists<D>>>>,
}

impl<D: Device> Split<D> {
    /// The devices as one, with equal shares of the grid.
    pub fn new(devs: Vec<D>) -> Result<Split<D>> {
        let n = devs.len();
        Split::with_weights(devs, vec![1.0; n])
    }

    /// The devices as one; device `i` takes the share `weights[i]` of the
    /// planes of the grid (a faster device a larger one).
    pub fn with_weights(devs: Vec<D>, weights: Vec<f64>) -> Result<Split<D>> {
        if devs.is_empty() {
            bail!("a split device needs at least one device");
        }
        if weights.len() != devs.len() || weights.iter().any(|w| !(*w > 0.0)) {
            bail!("a split device needs one positive weight per device");
        }
        Ok(Split { devs, weights, layout: RefCell::new(None), ranges: RefCell::new(HashMap::new()), zeros: RefCell::new(HashMap::new()), scratch: RefCell::new(HashMap::new()) })
    }

    /// The devices.
    pub fn devices(&self) -> &[D] {
        &self.devs
    }

    /// The first node plane of each slab of the current lattice, and the
    /// number of planes at the end.
    pub fn slabs(&self) -> Option<Vec<usize>> {
        self.layout.borrow().as_ref().map(|l| l.bounds.clone())
    }

    fn cut(&self, nn: [usize; 3]) -> Rc<Layout> {
        if let Some(l) = self.layout.borrow().as_ref() {
            if l.nn == nn {
                return l.clone();
            }
        }
        // a slab owns at least two planes: a grid with fewer planes than that uses fewer devices
        let slabs = self.devs.len().min((nn[0] / 2).max(1));
        let total: f64 = self.weights[..slabs].iter().sum();
        let mut bounds = vec![0usize];
        let mut acc = 0.0;
        for s in 0..slabs {
            acc += self.weights[s];
            let end = if s + 1 == slabs { nn[0] } else { ((nn[0] as f64 * acc / total).round() as usize).clamp(bounds[s] + 2, nn[0] - 2 * (slabs - s - 1)) };
            bounds.push(end);
        }
        let l = Rc::new(Layout { nn, bounds });
        *self.layout.borrow_mut() = Some(l.clone());
        l
    }

    /// The layout of a vector of `n` entries: cut into slabs with so many
    /// values per node, or whole on the first device.
    fn kind(&self, n: usize) -> (usize, Option<Rc<Layout>>) {
        if let Some(l) = self.layout.borrow().as_ref() {
            let nodes = l.nodes();
            if n > 0 && n % nodes == 0 && n / nodes <= 4 {
                return (n / nodes, Some(l.clone()));
            }
        }
        (0, None)
    }

    fn range(&self, d: usize, start: usize, n: usize) -> Result<Rc<D::Idx>> {
        if let Some(i) = self.ranges.borrow().get(&(d, start, n)) {
            return Ok(i.clone());
        }
        let i = Rc::new(self.devs[d].upload_indices(&(start..start + n).collect::<Vec<_>>())?);
        self.ranges.borrow_mut().insert((d, start, n), i.clone());
        Ok(i)
    }

    fn zero(&self, d: usize, n: usize) -> Result<Rc<D::V>> {
        if let Some(z) = self.zeros.borrow().get(&(d, n)) {
            return Ok(z.clone());
        }
        let z = Rc::new(self.devs[d].zeros(n)?);
        self.zeros.borrow_mut().insert((d, n), z.clone());
        Ok(z)
    }

    fn work(&self, d: usize, n: usize) -> Result<Rc<RefCell<D::V>>> {
        if let Some(z) = self.scratch.borrow().get(&(d, n)) {
            return Ok(z.clone());
        }
        let z = Rc::new(RefCell::new(self.devs[d].zeros(n)?));
        self.scratch.borrow_mut().insert((d, n), z.clone());
        Ok(z)
    }

    /// `n` entries of a part from `start` on, on the host.
    fn read(&self, d: usize, part: &D::V, start: usize, n: usize) -> Result<Vec<f64>> {
        let (idx, work) = (self.range(d, start, n)?, self.work(d, n)?);
        self.devs[d].gather(part, &idx, n, &mut work.borrow_mut(), 0)?;
        self.devs[d].download(&work.borrow())
    }

    /// Host values into a part from `start` on.
    fn put(&self, d: usize, values: &[f64], part: &mut D::V, start: usize) -> Result<()> {
        let n = values.len();
        let work = self.work(d, n)?;
        self.devs[d].write(values, &mut work.borrow_mut())?;
        self.devs[d].gather(&work.borrow(), &*self.range(d, 0, n)?, n, part, start)
    }

    /// Zeros into the ghost planes of a vector.
    fn clear_ghosts(&self, v: &SVec<D>) -> Result<()> {
        let Some(l) = &v.layout else { return Ok(()) };
        let n = l.plane() * v.comps;
        for s in 0..l.slabs() {
            let (lo, hi) = l.ghosts(s);
            let (_, held) = l.held(s);
            let (zero, idx) = (self.zero(s, n)?, self.range(s, 0, n)?);
            if lo {
                self.devs[s].gather(&zero, &idx, n, &mut v.parts[s].borrow_mut(), 0)?;
            }
            if hi {
                self.devs[s].gather(&zero, &idx, n, &mut v.parts[s].borrow_mut(), (held - 1) * n)?;
            }
        }
        Ok(())
    }

    /// The ghost planes of a vector filled from the neighbours.
    fn exchange(&self, v: &SVec<D>) -> Result<()> {
        let Some(l) = &v.layout else { return Ok(()) };
        let n = l.plane() * v.comps;
        // every plane is read before any is written (a slab's kernels are queued while the host waits for another's)
        let mut planes = vec![];
        for s in 0..l.slabs() - 1 {
            let b = l.bounds[s + 1];
            // the last plane slab s owns and the first that slab s + 1 owns
            let below = self.read(s, &v.parts[s].borrow(), (b - 1 - l.held(s).0) * n, n)?;
            let above = self.read(s + 1, &v.parts[s + 1].borrow(), (b - l.held(s + 1).0) * n, n)?;
            planes.push((below, above));
        }
        for (s, (below, above)) in planes.into_iter().enumerate() {
            self.put(s + 1, &below, &mut v.parts[s + 1].borrow_mut(), 0)?;
            self.put(s, &above, &mut v.parts[s].borrow_mut(), (l.held(s).1 - 1) * n)?;
        }
        Ok(())
    }

    fn same(&self, a: &SVec<D>, b: &SVec<D>) -> Result<()> {
        if a.n != b.n || a.comps != b.comps || a.layout != b.layout {
            bail!("vectors of different layouts on a split device (they were made for different lattices)");
        }
        Ok(())
    }
}

impl<D: Device> Device for Split<D> {
    type V = SVec<D>;
    type Op = SOp<D>;
    type Idx = SIdx<D>;

    fn name(&self) -> String {
        if self.devs.len() == 1 {
            return self.devs[0].name();
        }
        format!("{} devices: {}", self.devs.len(), self.devs.iter().map(|d| d.name()).collect::<Vec<_>>().join(" + "))
    }
    fn lattice(&self, nn: [usize; 3]) -> Result<()> {
        // each device is told the lattice of its slab (it may be made of several itself)
        let l = self.cut(nn);
        for s in 0..l.slabs() {
            self.devs[s].lattice([l.held(s).1, nn[1], nn[2]])?;
        }
        Ok(())
    }
    fn zeros(&self, n: usize) -> Result<SVec<D>> {
        let (comps, layout) = self.kind(n);
        let parts = match &layout {
            Some(l) => (0..l.slabs()).map(|s| Ok(RefCell::new(self.devs[s].zeros(l.held(s).1 * l.plane() * comps)?))).collect::<Result<_>>()?,
            None => vec![RefCell::new(self.devs[0].zeros(n)?)],
        };
        Ok(SVec { n, comps, layout, parts })
    }
    fn upload(&self, x: &[f64]) -> Result<SVec<D>> {
        let (comps, layout) = self.kind(x.len());
        let parts = match &layout {
            Some(l) => {
                let per = l.plane() * comps;
                (0..l.slabs())
                    .map(|s| {
                        let (first, held) = l.held(s);
                        let mut local = vec![0.0; held * per];
                        let (a, b) = (l.bounds[s], l.bounds[s + 1]);
                        local[(a - first) * per..(b - first) * per].copy_from_slice(&x[a * per..b * per]);
                        Ok(RefCell::new(self.devs[s].upload(&local)?))
                    })
                    .collect::<Result<_>>()?
            }
            None => vec![RefCell::new(self.devs[0].upload(x)?)],
        };
        Ok(SVec { n: x.len(), comps, layout, parts })
    }
    fn write(&self, x: &[f64], v: &mut SVec<D>) -> Result<()> {
        if x.len() != v.n {
            bail!("writing {} values into a vector of {}", x.len(), v.n);
        }
        match &v.layout {
            Some(l) => {
                let per = l.plane() * v.comps;
                for s in 0..l.slabs() {
                    let (first, held) = l.held(s);
                    let mut local = vec![0.0; held * per];
                    let (a, b) = (l.bounds[s], l.bounds[s + 1]);
                    local[(a - first) * per..(b - first) * per].copy_from_slice(&x[a * per..b * per]);
                    self.devs[s].write(&local, &mut v.parts[s].borrow_mut())?;
                }
                Ok(())
            }
            None => self.devs[0].write(x, &mut v.parts[0].borrow_mut()),
        }
    }
    fn download(&self, v: &SVec<D>) -> Result<Vec<f64>> {
        match &v.layout {
            Some(l) => {
                let per = l.plane() * v.comps;
                let mut out = Vec::with_capacity(v.n);
                for s in 0..l.slabs() {
                    let local = self.devs[s].download(&v.parts[s].borrow())?;
                    let first = l.held(s).0;
                    out.extend_from_slice(&local[(l.bounds[s] - first) * per..(l.bounds[s + 1] - first) * per]);
                }
                Ok(out)
            }
            None => self.devs[0].download(&v.parts[0].borrow()),
        }
    }
    fn upload_indices(&self, idx: &[usize]) -> Result<SIdx<D>> {
        Ok(SIdx { idx: idx.to_vec(), whole: self.devs[0].upload_indices(idx)?, cut: RefCell::new(HashMap::new()) })
    }
    fn operator(&self, op: &BlockOp<f64>) -> Result<SOp<D>> {
        let l = self.cut(op.nn);
        let per = (op.nn[1] - 1) * (op.nn[2] - 1);
        let parts = (0..l.slabs())
            .map(|s| {
                let (first, held) = l.held(s);
                let (a, b) = (first * per, (first + held - 1) * per);
                let part = BlockOp { nn: [held, op.nn[1], op.nn[2]], dr: op.dr, dc: op.dc, kron: op.kron, eidx: op.eidx[a..b].to_vec(), escale: if op.escale.is_empty() { vec![] } else { op.escale[a..b].to_vec() }, table: op.table.clone() };
                self.devs[s].operator(&part)
            })
            .collect::<Result<_>>()?;
        Ok(SOp { layout: l, parts, dr: op.dr, dc: op.dc })
    }
    fn apply(&self, op: &SOp<D>, x: &SVec<D>, y: &mut SVec<D>) -> Result<()> {
        let l = &op.layout;
        if x.layout.as_ref() != Some(l) || y.layout.as_ref() != Some(l) || x.comps != op.dc || y.comps != op.dr {
            bail!("an operator of a split device was applied to vectors that are not cut as it is (make the operator before the vectors)");
        }
        self.exchange(x)?;
        for s in 0..l.slabs() {
            self.devs[s].apply(&op.parts[s], &x.parts[s].borrow(), y.parts[s].get_mut())?;
        }
        self.clear_ghosts(x)?;
        self.clear_ghosts(y)
    }
    fn dot(&self, a: &SVec<D>, b: &SVec<D>) -> Result<f64> {
        self.same(a, b)?;
        let mut sum = 0.0;
        for s in 0..a.parts.len() {
            sum += self.devs[s].dot(&a.parts[s].borrow(), &b.parts[s].borrow())?;
        }
        Ok(sum)
    }
    fn dots(&self, pairs: &[(&SVec<D>, &SVec<D>)]) -> Result<Vec<f64>> {
        let Some((first, _)) = pairs.first() else { return Ok(vec![]) };
        for (a, b) in pairs {
            self.same(a, b)?;
        }
        // (vectors cut in different ways are taken pair by pair)
        if pairs.iter().any(|(a, _)| self.same(first, a).is_err()) {
            return pairs.iter().map(|(a, b)| self.dot(a, b)).collect();
        }
        // every slab answers for all the pairs at once
        let mut sums = vec![0.0; pairs.len()];
        for s in 0..first.parts.len() {
            let parts: Vec<(std::cell::Ref<D::V>, std::cell::Ref<D::V>)> = pairs.iter().map(|(a, b)| (a.parts[s].borrow(), b.parts[s].borrow())).collect();
            let got = self.devs[s].dots(&parts.iter().map(|(a, b)| (&**a, &**b)).collect::<Vec<_>>())?;
            for (t, v) in sums.iter_mut().zip(got) {
                *t += v;
            }
        }
        Ok(sums)
    }
    fn axpy(&self, alpha: f64, x: &SVec<D>, y: &mut SVec<D>) -> Result<()> {
        self.same(x, y)?;
        for s in 0..x.parts.len() {
            self.devs[s].axpy(alpha, &x.parts[s].borrow(), y.parts[s].get_mut())?;
        }
        Ok(())
    }
    fn xpby(&self, x: &SVec<D>, beta: f64, y: &mut SVec<D>) -> Result<()> {
        self.same(x, y)?;
        for s in 0..x.parts.len() {
            self.devs[s].xpby(&x.parts[s].borrow(), beta, y.parts[s].get_mut())?;
        }
        Ok(())
    }
    fn combine(&self, basis: &[&SVec<D>], coef: &[f64], out: &mut SVec<D>) -> Result<()> {
        for b in basis {
            self.same(b, out)?;
        }
        for s in 0..out.parts.len() {
            let parts: Vec<std::cell::Ref<D::V>> = basis.iter().map(|b| b.parts[s].borrow()).collect();
            let parts: Vec<&D::V> = parts.iter().map(|p| &**p).collect();
            self.devs[s].combine(&parts, coef, out.parts[s].get_mut())?;
        }
        Ok(())
    }
    fn combine_many(&self, basis: &[&SVec<D>], coefs: &[&[f64]], outs: &mut [&mut SVec<D>]) -> Result<()> {
        let Some(slabs) = outs.first().map(|o| o.parts.len()) else { return Ok(()) };
        for o in outs.iter() {
            self.same(o, &*outs[0])?;
            for b in basis {
                self.same(b, o)?;
            }
        }
        for s in 0..slabs {
            let parts: Vec<std::cell::Ref<D::V>> = basis.iter().map(|b| b.parts[s].borrow()).collect();
            let parts: Vec<&D::V> = parts.iter().map(|p| &**p).collect();
            let mut into: Vec<&mut D::V> = outs.iter_mut().map(|o| o.parts[s].get_mut()).collect();
            self.devs[s].combine_many(&parts, coefs, &mut into)?;
        }
        Ok(())
    }
    fn mul(&self, a: &SVec<D>, b: &SVec<D>, y: &mut SVec<D>) -> Result<()> {
        self.same(a, b)?;
        self.same(a, y)?;
        for s in 0..a.parts.len() {
            self.devs[s].mul(&a.parts[s].borrow(), &b.parts[s].borrow(), y.parts[s].get_mut())?;
        }
        Ok(())
    }
    fn mul_assign(&self, d: &SVec<D>, x: &mut SVec<D>) -> Result<()> {
        self.same(d, x)?;
        for s in 0..d.parts.len() {
            self.devs[s].mul_assign(&d.parts[s].borrow(), x.parts[s].get_mut())?;
        }
        Ok(())
    }
    fn copy(&self, x: &SVec<D>, y: &mut SVec<D>) -> Result<()> {
        self.same(x, y)?;
        for s in 0..x.parts.len() {
            self.devs[s].copy(&x.parts[s].borrow(), y.parts[s].get_mut())?;
        }
        Ok(())
    }
    fn scale(&self, alpha: f64, x: &mut SVec<D>) -> Result<()> {
        for s in 0..x.parts.len() {
            self.devs[s].scale(alpha, x.parts[s].get_mut())?;
        }
        Ok(())
    }
    fn leapfrog(&self, u: &SVec<D>, uold: &mut SVec<D>, r: &SVec<D>, ca: &SVec<D>, cb: &SVec<D>, cc: &SVec<D>) -> Result<()> {
        for v in [r, ca, cb, cc] {
            self.same(u, v)?;
        }
        self.same(u, uold)?;
        for s in 0..u.parts.len() {
            self.devs[s].leapfrog(&u.parts[s].borrow(), uold.parts[s].get_mut(), &r.parts[s].borrow(), &ca.parts[s].borrow(), &cb.parts[s].borrow(), &cc.parts[s].borrow())?;
        }
        Ok(())
    }
    fn has_step(&self) -> bool {
        self.devs.iter().all(|d| d.has_step())
    }
    fn step(&self, op: &SOp<D>, u: &SVec<D>, uold: &mut SVec<D>, ca: &SVec<D>, cb: &SVec<D>, cc: &SVec<D>, pattern: &SVec<D>, amp: f64) -> Result<()> {
        let l = &op.layout;
        if u.layout.as_ref() != Some(l) || u.comps != op.dc || op.dr != op.dc {
            bail!("the fused step of a split device was given vectors that are not cut as its operator is");
        }
        for v in [&*uold, ca, cb, cc, pattern] {
            self.same(u, v)?;
        }
        self.exchange(u)?;
        for s in 0..l.slabs() {
            self.devs[s].step(&op.parts[s], &u.parts[s].borrow(), uold.parts[s].get_mut(), &ca.parts[s].borrow(), &cb.parts[s].borrow(), &cc.parts[s].borrow(), &pattern.parts[s].borrow(), amp)?;
        }
        self.clear_ghosts(u)?;
        self.clear_ghosts(uold)
    }
    fn gather(&self, x: &SVec<D>, idx: &SIdx<D>, n: usize, out: &mut SVec<D>, offset: usize) -> Result<()> {
        // (a vector in one piece is numbered as the list numbers it, whatever it is)
        let whole = |v: &SVec<D>| v.layout.as_ref().is_none_or(|l| l.slabs() == 1);
        if !whole(out) {
            bail!("a split device gathers into a vector that is in one piece only");
        }
        if whole(x) {
            return self.devs[0].gather(&x.parts[0].borrow(), &idx.whole, n, out.parts[0].get_mut(), offset);
        }
        let l = x.layout.as_ref().unwrap();
        if n != idx.idx.len() {
            bail!("a split device gathers a whole index list ({} entries were asked of {})", n, idx.idx.len());
        }
        if n == 0 {
            return Ok(());
        }
        // the list cut by slab, once per layout
        let key = (Rc::as_ptr(l) as usize, x.comps);
        let lists = match idx.cut.borrow().get(&key) {
            Some(c) => Some(c.clone()),
            None => None,
        };
        let lists = match lists {
            Some(c) => c,
            None => {
                let per = l.plane() * x.comps;
                let mut by: Vec<(Vec<usize>, Vec<usize>)> = vec![(vec![], vec![]); l.slabs()];
                for (i, e) in idx.idx.iter().enumerate() {
                    if *e >= x.n {
                        bail!("an index list reaches beyond its vector");
                    }
                    let s = l.owner(e / per);
                    by[s].0.push(e - l.held(s).0 * per);
                    by[s].1.push(i);
                }
                let made: Lists<D> = by.into_iter().enumerate().map(|(s, (local, at))| Ok((self.devs[s].upload_indices(&local)?, at))).collect::<Result<_>>()?;
                let made = Rc::new(made);
                idx.cut.borrow_mut().insert(key, made.clone());
                made
            }
        };
        let mut host = vec![0.0; n];
        let mut waiting = vec![];
        for (s, (list, at)) in lists.iter().enumerate() {
            if at.is_empty() {
                continue;
            }
            let work = self.work(s, at.len())?;
            self.devs[s].gather(&x.parts[s].borrow(), list, at.len(), &mut work.borrow_mut(), 0)?;
            waiting.push((s, work, at));
        }
        for (s, work, at) in waiting {
            let got = self.devs[s].download(&work.borrow())?;
            for (v, i) in got.iter().zip(at) {
                host[*i] = *v;
            }
        }
        self.put(0, &host, out.parts[0].get_mut(), offset)
    }
    fn sync(&self) -> Result<()> {
        for d in &self.devs {
            d.sync()?;
        }
        Ok(())
    }
    fn double(&self) -> bool {
        self.devs.iter().all(|d| d.double())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Cpu, Explicit, Source, explicit, explicit_with, lobpcg_with, pcg_with, signal};
    use crate::material::Material;
    use crate::mech::tests::{beam_model, face};
    use crate::mech::{Fixed, Load, Mech};

    fn three() -> Split<Cpu> {
        Split::with_weights(vec![Cpu, Cpu, Cpu], vec![1.0, 2.0, 1.0]).unwrap()
    }

    #[test]
    fn the_grid_is_cut_by_the_weights() {
        let dev = three();
        dev.lattice([41, 3, 3]).unwrap();
        assert_eq!(dev.slabs().unwrap(), vec![0, 10, 31, 41]);
        // a grid of three planes cannot be shared by three devices: one takes it
        dev.lattice([3, 5, 5]).unwrap();
        assert_eq!(dev.slabs().unwrap(), vec![0, 3]);
        dev.lattice([5, 5, 5]).unwrap();
        assert_eq!(dev.slabs().unwrap(), vec![0, 2, 5]);
    }

    #[test]
    fn the_operator_on_slabs_is_the_operator() {
        let model = beam_model(40e-6, 8e-6, 4e-6, [20, 4, 2], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let n = mech.n_lattice();
        let x: Vec<f64> = (0..n).map(|d| (((d * 2654435761) % 1000) as f64 / 500.0 - 1.0) * 1e-9).collect();
        let dev = three();
        for op in [&mech.k, &mech.m] {
            let exact = op.apply_vec(&x);
            let a = dev.operator(op).unwrap();
            let xd = dev.upload(&x).unwrap();
            let mut yd = dev.zeros(n).unwrap();
            dev.apply(&a, &xd, &mut yd).unwrap();
            let y = dev.download(&yd).unwrap();
            let scale = exact.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(y.iter().zip(&exact).all(|(a, b)| (a - b).abs() <= 1e-14 * scale));
            // the vector algebra, with every node counted once
            assert!((dev.dot(&xd, &yd).unwrap() - crate::sparse::dot(&x, &exact)).abs() <= 1e-12 * crate::sparse::dot(&x, &exact).abs());
            // a second application finds the ghost planes as the first one did
            dev.apply(&a, &xd, &mut yd).unwrap();
            assert_eq!(dev.download(&yd).unwrap(), y);
            assert_eq!(dev.download(&xd).unwrap(), x);
        }
    }

    #[test]
    fn combinations_and_dot_products_on_slabs() {
        let model = beam_model(40e-6, 8e-6, 4e-6, [20, 4, 2], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let n = mech.n_lattice();
        let v = |j: usize| -> Vec<f64> { (0..n).map(|i| ((i * (j + 3) * 2654435761) % 1009) as f64 / 1009.0 - 0.5).collect() };
        let dev = three();
        dev.lattice(mech.k.nn).unwrap();
        let host: Vec<Vec<f64>> = (0..4).map(v).collect();
        let on: Vec<_> = host.iter().map(|h| dev.upload(h).unwrap()).collect();
        let coefs = [vec![0.5, -2.0, 0.0, 1.5], vec![1.0, 0.0, 0.0, -1.0]];
        let coefs: Vec<&[f64]> = coefs.iter().map(|c| c.as_slice()).collect();
        let mut exact = vec![v(7), vec![0.0; n]];
        Cpu.combine_many(&host.iter().collect::<Vec<_>>(), &coefs, &mut exact.iter_mut().collect::<Vec<_>>()).unwrap();
        let mut outs = vec![dev.upload(&v(7)).unwrap(), dev.zeros(n).unwrap()];
        dev.combine_many(&on.iter().collect::<Vec<_>>(), &coefs, &mut outs.iter_mut().collect::<Vec<_>>()).unwrap();
        for (o, e) in outs.iter().zip(&exact) {
            assert_eq!(&dev.download(o).unwrap(), e);
        }
        let mut one = dev.upload(&v(7)).unwrap();
        dev.combine(&on.iter().collect::<Vec<_>>(), coefs[0], &mut one).unwrap();
        assert_eq!(dev.download(&one).unwrap(), exact[0]);
        // dot products: every node counted once, and each as it is alone
        let which: Vec<(usize, usize)> = (0..4).flat_map(|i| (0..2).map(move |j| (i, j))).collect();
        let got = dev.dots(&which.iter().map(|(i, j)| (&on[*i], &outs[*j])).collect::<Vec<_>>()).unwrap();
        for ((i, j), g) in which.iter().zip(&got) {
            let size = (crate::sparse::dot(&host[*i], &host[*i]) * crate::sparse::dot(&exact[*j], &exact[*j])).sqrt();
            assert!((g - crate::sparse::dot(&host[*i], &exact[*j])).abs() <= 1e-13 * size);
            assert_eq!(g.to_bits(), dev.dot(&on[*i], &outs[*j]).unwrap().to_bits());
        }
        // vectors that are not cut as the lattice is (they live on the first device) among them
        let (small, cut) = (dev.upload(&[1.0, 2.0, 3.0]).unwrap(), &on[0]);
        let mixed = dev.dots(&[(cut, cut), (&small, &small)]).unwrap();
        assert_eq!(mixed, vec![dev.dot(cut, cut).unwrap(), 14.0]);
        assert!(dev.dots(&[(cut, &small)]).is_err() && dev.dots(&[]).unwrap().is_empty());
    }

    #[test]
    fn the_solvers_run_on_slabs_as_on_one_device() {
        let (l, w, t) = (40e-6, 8e-6, 4e-6);
        let model = beam_model(l, w, t, [20, 4, 2], Material::isotropic("m", 160e9, 0.22, 2320.0));
        let mech = Mech::new(&model, &[Fixed::clamp(face(0, 0.0))], true).unwrap();
        let f = mech.load_vector(&[Load::Force { region: face(0, l), force: [0.0, 1e-7, -1e-6] }], None).unwrap();
        let (mask, n) = (mech.mask(), mech.n_lattice());
        let dinv: Vec<f64> = mech.k.diagonal().iter().map(|d| if *d > 0.0 { 1.0 / d } else { 0.0 }).collect();
        let mg = mech.multigrid(0.0, Default::default()).unwrap();
        let dev = three();
        // conjugate gradients, with the diagonal and with the multigrid cycle
        for pre in [None, Some(&mg)] {
            let (one, info1) = pcg_with(&Cpu, &mech.k, &f, &mask, &dinv, pre, 1e-11, 20_000).unwrap();
            let (cut, info) = pcg_with(&dev, &mech.k, &f, &mask, &dinv, pre, 1e-11, 20_000).unwrap();
            // (the sums of the dot products are taken in another order: a few iterations more or less)
            assert!(info.converged && 20 * info.iterations.abs_diff(info1.iterations) <= info1.iterations.max(40), "{info:?} against {info1:?}");
            let scale = one.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(one.iter().zip(&cut).all(|(a, b)| (a - b).abs() < 1e-8 * scale));
        }
        // the block eigen-solver
        let guess: Vec<Vec<f64>> = (0..6).map(|j| (0..n).map(|d| ((d * (j + 3) * 2654435761) % 1009) as f64 / 1009.0 - 0.5).collect()).collect();
        let one = lobpcg_with(&Cpu, &mech.k, &mech.m, &mask, &dinv, Some((&mg, 0.0)), &guess, 3, 1e-8, 500).unwrap();
        let cut = lobpcg_with(&dev, &mech.k, &mech.m, &mask, &dinv, Some((&mg, 0.0)), &guess, 3, 1e-8, 500).unwrap();
        assert!(one.converged && cut.converged);
        for i in 0..3 {
            assert!((one.values[i] - cut.values[i]).abs() < 1e-9 * one.values[i], "mode {i}: {} against {}", cut.values[i], one.values[i]);
        }
        // explicit time stepping with a probe and a snapshot
        let mut run: Explicit = mech.explicit(0.9, None, 300, None);
        run.sources = vec![Source { pattern: f.clone(), signal: signal::ricker(1.0 / (40.0 * run.dt), run.dt, 300) }];
        run.probes = vec![3 * model.grid.node(20, 2, 1) + 2, 3 * model.grid.node(7, 0, 0), 3 * model.grid.node(13, 4, 2) + 1];
        run.snapshots = vec![150];
        let one = explicit(&Cpu, &run).unwrap();
        let scale = one.last.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        // with the step fused with the operator on each slab, and as two passes
        for fused in [true, false] {
            let cut = explicit_with(&dev, &run, fused).unwrap();
            assert!(scale > 0.0 && one.last.iter().zip(&cut.last).all(|(a, b)| (a - b).abs() <= 1e-12 * scale));
            assert!(one.snapshots[0].iter().zip(&cut.snapshots[0]).all(|(a, b)| (a - b).abs() <= 1e-12 * scale));
            for p in 0..3 {
                assert!(one.probes[p].iter().zip(&cut.probes[p]).all(|(a, b)| (a - b).abs() <= 1e-12 * scale), "probe {p}");
            }
        }
        // (one device takes the same numbers either way, to the bit)
        assert_eq!(explicit_with(&Cpu, &run, false).unwrap().last, one.last);
    }

    #[test]
    fn the_validation_cases_of_the_device_pass_on_slabs() {
        let dev = three();
        for name in ["cantilever-cg", "cantilever-block-modes", "ring-down", "thin-plate-multigrid"] {
            for c in crate::validation::run_case(name, &dev, true).unwrap_or_else(|e| panic!("{name}: {e:#}")) {
                assert!(c.passed(), "{name}: {} = {} against {} (error {:.2e})", c.name, c.value, c.reference, c.error());
            }
        }
    }
}
