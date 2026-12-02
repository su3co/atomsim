//! The arithmetic of the lattice operator at one node, shared by the
//! `ebe_apply` and `ebe_step` kernels. It is plain Rust on raw pointers with
//! no device intrinsics, so the host test `crates/atomsim-core/tests/kernel_logic.rs`
//! compiles this very file and checks it against the CPU operator.

/// `(A x)` at node `n`: up to four components (`dr <= 4`).
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub unsafe fn node_rows(x: *const f64, eidx: *const u32, escale: *const f64, table: *const f64, n: usize, nx: usize, ny: usize, nz: usize, dr: usize, dc: usize, flags: u64) -> [f64; 4] {
    let mut acc = [0.0f64; 4];
    let i = n / (ny * nz);
    let j = (n / nz) % ny;
    let k = n % nz;
    let kron = flags & 1 != 0;
    let has_scale = flags & 2 != 0;
    let ms = if kron { 64 } else { 64 * dr * dc };
    let mut o = 0usize;
    while o < 8 {
        let ox = o & 1;
        let oy = (o >> 1) & 1;
        let oz = (o >> 2) & 1;
        if i + ox >= 1 && j + oy >= 1 && k + oz >= 1 && i + ox < nx && j + oy < ny && k + oz < nz {
            let ei = i + ox - 1;
            let ej = j + oy - 1;
            let ek = k + oz - 1;
            let e = (ei * (ny - 1) + ej) * (nz - 1) + ek;
            unsafe {
                let id = *eidx.add(e);
                if id != 0 {
                    let s = if has_scale { *escale.add(e) } else { 1.0 };
                    let ke = table.add((id as usize - 1) * ms);
                    let a = (1 - ox) | ((1 - oy) << 1) | ((1 - oz) << 2);
                    let mut b = 0usize;
                    while b < 8 {
                        let m = ((ei + (b & 1)) * ny + ej + ((b >> 1) & 1)) * nz + ek + ((b >> 2) & 1);
                        if kron {
                            let w = *ke.add(a * 8 + b) * s;
                            let mut c = 0usize;
                            while c < dr {
                                acc[c] += w * *x.add(m * dr + c);
                                c += 1;
                            }
                        } else {
                            let mut r = 0usize;
                            while r < dr {
                                let row = ke.add((a * dr + r) * 8 * dc + b * dc);
                                let mut t = 0.0f64;
                                let mut c = 0usize;
                                while c < dc {
                                    t += *row.add(c) * *x.add(m * dc + c);
                                    c += 1;
                                }
                                acc[r] += t * s;
                                r += 1;
                            }
                        }
                        b += 1;
                    }
                }
            }
        }
        o += 1;
    }
    acc
}
