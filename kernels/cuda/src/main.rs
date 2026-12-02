//! Device kernels of atomsim, in double precision.
//!
//! * `ebe_apply`: the lattice operator. Every node gathers the rows of the
//!   element matrices of its (up to) eight adjacent bricks, so no two threads
//!   write the same entry. Elements that share a size and a material share one
//!   matrix of the table (`crates/atomsim-core/src/blockop.rs` is the CPU
//!   reference of exactly this loop).
//! * `ebe_step`: the explicit time step fused with the operator, one launch
//!   per step.
//! * vector kernels of conjugate gradients, of the block eigen-solver and of
//!   explicit time stepping.
//!
//! Nodes are numbered x-major, `n = (i ny + j) nz + k`; local nodes of a
//! brick by the bits of `a` (bit 0: +x, bit 1: +y, bit 2: +z).

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

use cuda_device::{DynamicSharedArray, kernel, thread};
use cuda_host::cuda_module;

mod rows;
use rows::node_rows;

#[cuda_module]
pub mod atomsim_kernels {
    use super::*;

    /// `y = A x` on the lattice (one thread per node).
    #[kernel]
    pub unsafe fn ebe_apply(x: *const f64, y: *mut f64, eidx: *const u32, escale: *const f64, table: *const f64, nx: u64, ny: u64, nz: u64, dr: u64, dc: u64, flags: u64) {
        let n = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if n >= nx * ny * nz {
            return;
        }
        unsafe {
            let acc = node_rows(x, eidx, escale, table, n as usize, nx as usize, ny as usize, nz as usize, dr as usize, dc as usize, flags);
            let mut r = 0usize;
            while r < dr as usize {
                *y.add(n as usize * dr as usize + r) = acc[r];
                r += 1;
            }
        }
    }

    /// The explicit step fused with the operator: with `r = A u - f` at the
    /// node, `uold = cc u - cb uold - ca r` (`uold` receives the new
    /// displacement; `f = amp * pattern`, skipped when `amp` is zero).
    #[kernel]
    pub unsafe fn ebe_step(u: *const f64, uold: *mut f64, eidx: *const u32, escale: *const f64, table: *const f64, ca: *const f64, cb: *const f64, cc: *const f64, pattern: *const f64, amp: f64, nx: u64, ny: u64, nz: u64, d: u64, flags: u64) {
        let n = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if n >= nx * ny * nz {
            return;
        }
        unsafe {
            let acc = node_rows(u, eidx, escale, table, n as usize, nx as usize, ny as usize, nz as usize, d as usize, d as usize, flags);
            let mut r = 0usize;
            while r < d as usize {
                let q = n as usize * d as usize + r;
                let mut res = acc[r];
                if amp != 0.0 {
                    res -= amp * *pattern.add(q);
                }
                *uold.add(q) = *cc.add(q) * *u.add(q) - *cb.add(q) * *uold.add(q) - *ca.add(q) * res;
                r += 1;
            }
        }
    }

    /// Partial dot products: `out[block] = sum over a grid-stride range of
    /// a b` (`stride`: threads in the grid; dynamic shared memory: one f64
    /// per thread, a power-of-two block).
    #[kernel]
    pub unsafe fn vec_dot(a: *const f64, b: *const f64, out: *mut f64, n: u64, stride: u64) {
        let tid = thread::threadIdx_x() as usize;
        let bd = thread::blockDim_x() as u64;
        let mut i = (thread::blockIdx_x() as u64) * bd + tid as u64;
        let mut s = 0.0f64;
        unsafe {
            while i < n {
                s += *a.add(i as usize) * *b.add(i as usize);
                i += stride;
            }
            let smem: *mut f64 = DynamicSharedArray::<f64>::get();
            *smem.add(tid) = s;
            thread::sync_threads();
            let mut h = (bd as usize) / 2;
            while h > 0 {
                if tid < h {
                    *smem.add(tid) += *smem.add(tid + h);
                }
                thread::sync_threads();
                h /= 2;
            }
            if tid == 0 {
                *out.add(thread::blockIdx_x() as usize) = *smem;
            }
        }
    }

    /// `y += alpha x`
    #[kernel]
    pub unsafe fn vec_axpy(x: *const f64, y: *mut f64, alpha: f64, n: u64) {
        let m = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if m >= n {
            return;
        }
        unsafe {
            *y.add(m as usize) += alpha * *x.add(m as usize);
        }
    }

    /// `y = x + beta y`
    #[kernel]
    pub unsafe fn vec_xpby(x: *const f64, y: *mut f64, beta: f64, n: u64) {
        let m = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if m >= n {
            return;
        }
        unsafe {
            *y.add(m as usize) = *x.add(m as usize) + beta * *y.add(m as usize);
        }
    }

    /// `y = a .* b`
    #[kernel]
    pub unsafe fn vec_mul(a: *const f64, b: *const f64, y: *mut f64, n: u64) {
        let m = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if m >= n {
            return;
        }
        unsafe {
            *y.add(m as usize) = *a.add(m as usize) * *b.add(m as usize);
        }
    }

    /// `x *= alpha`
    #[kernel]
    pub unsafe fn vec_scale(x: *mut f64, alpha: f64, n: u64) {
        let m = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if m >= n {
            return;
        }
        unsafe {
            *x.add(m as usize) *= alpha;
        }
    }

    /// `uold = cc u - cb uold - ca r`
    #[kernel]
    pub unsafe fn leapfrog(u: *const f64, uold: *mut f64, r: *const f64, ca: *const f64, cb: *const f64, cc: *const f64, n: u64) {
        let m = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if m >= n {
            return;
        }
        unsafe {
            let q = m as usize;
            *uold.add(q) = *cc.add(q) * *u.add(q) - *cb.add(q) * *uold.add(q) - *ca.add(q) * *r.add(q);
        }
    }

    /// `out[offset + i] = x[idx[i]]`
    #[kernel]
    pub unsafe fn gather(x: *const f64, idx: *const u64, out: *mut f64, offset: u64, n: u64) {
        let m = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if m >= n {
            return;
        }
        unsafe {
            *out.add((offset + m) as usize) = *x.add(*idx.add(m as usize) as usize);
        }
    }
}

// The crate is only built for its PTX module.
fn main() {}
