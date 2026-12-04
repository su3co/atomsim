// Device kernels of atomsim for wgpu (Vulkan, Metal), the counterpart of
// kernels/cuda/src: the lattice operator, the fused explicit step and the
// vector kernels of conjugate gradients, of the block eigen-solver and of
// explicit time stepping.
//
// This file is a template: `real` is `f64` on a GPU with double precision
// and `f32` on one without (Metal), and each kernel is compiled as a module
// of its own from the common part and its own part, which declare its
// buffers (bind group 0, in the order the host binds them).
//
// Nodes are numbered x-major, n = (i ny + j) nz + k; local nodes of a brick
// by the bits of a (bit 0: +x, bit 1: +y, bit 2: +z).

//# common
alias real = REAL;

// The whole numbers of a dispatch: `n` items, `row` invocations per row of
// workgroups (the dispatch is two-dimensional when one row cannot hold
// them), `s` the slot of the kernel's real number, and what each kernel
// names below.
struct Params {
    n: u32,
    row: u32,
    s: u32,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
}
var<immediate> p: Params;

fn item(gid: vec3<u32>) -> u32 {
    return gid.x + gid.y * p.row;
}

//# vec_axpy
// y += alpha x
@group(0) @binding(0) var<storage, read> x: array<real>;
@group(0) @binding(1) var<storage, read_write> y: array<real>;
@group(0) @binding(2) var<storage, read> sc: array<real>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = item(gid);
    if (i >= p.n) {
        return;
    }
    y[i] += sc[p.s] * x[i];
}

//# vec_xpby
// y = x + beta y
@group(0) @binding(0) var<storage, read> x: array<real>;
@group(0) @binding(1) var<storage, read_write> y: array<real>;
@group(0) @binding(2) var<storage, read> sc: array<real>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = item(gid);
    if (i >= p.n) {
        return;
    }
    y[i] = x[i] + sc[p.s] * y[i];
}

//# vec_mul
// y = a .* b
@group(0) @binding(0) var<storage, read> a: array<real>;
@group(0) @binding(1) var<storage, read> b: array<real>;
@group(0) @binding(2) var<storage, read_write> y: array<real>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = item(gid);
    if (i >= p.n) {
        return;
    }
    y[i] = a[i] * b[i];
}

//# vec_mul_assign
// x *= d (entry-wise)
@group(0) @binding(0) var<storage, read> d: array<real>;
@group(0) @binding(1) var<storage, read_write> x: array<real>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = item(gid);
    if (i >= p.n) {
        return;
    }
    x[i] *= d[i];
}

//# vec_scale
// x *= alpha
@group(0) @binding(0) var<storage, read_write> x: array<real>;
@group(0) @binding(1) var<storage, read> sc: array<real>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = item(gid);
    if (i >= p.n) {
        return;
    }
    x[i] *= sc[p.s];
}

//# leapfrog
// uold = cc u - cb uold - ca r
@group(0) @binding(0) var<storage, read> u: array<real>;
@group(0) @binding(1) var<storage, read_write> uold: array<real>;
@group(0) @binding(2) var<storage, read> r: array<real>;
@group(0) @binding(3) var<storage, read> ca: array<real>;
@group(0) @binding(4) var<storage, read> cb: array<real>;
@group(0) @binding(5) var<storage, read> cc: array<real>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = item(gid);
    if (i >= p.n) {
        return;
    }
    uold[i] = cc[i] * u[i] - cb[i] * uold[i] - ca[i] * r[i];
}

//# gather
// out[a + i] = x[idx[i]]
@group(0) @binding(0) var<storage, read> x: array<real>;
@group(0) @binding(1) var<storage, read> idx: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = item(gid);
    if (i >= p.n) {
        return;
    }
    out[p.a + i] = x[idx[i]];
}

//# vec_dot
// Partial dot products: out[b + workgroup] = the sum of a b over the items
// its invocations reach in strides of `a` (the invocations of the dispatch).
// Parameter b places the sums of one product among those of several.
@group(0) @binding(0) var<storage, read> a: array<real>;
@group(0) @binding(1) var<storage, read> b: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;

var<workgroup> sums: array<real, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    var i = w.x * 256u + t;
    var s = real(0.0);
    loop {
        if (i >= p.n) {
            break;
        }
        s += a[i] * b[i];
        i += p.a;
    }
    sums[t] = s;
    workgroupBarrier();
    var h = 128u;
    loop {
        if (h == 0u) {
            break;
        }
        if (t < h) {
            sums[t] += sums[t + h];
        }
        workgroupBarrier();
        h = h / 2u;
    }
    if (t == 0u) {
        out[p.b + w.x] = sums[0];
    }
}

//# rows
// (A x) at node n, up to four components: every node gathers the rows of
// the element matrices of its (up to) eight bricks. Parameters: a, b, c =
// nodes along x, y, z; d = components per node of the result and of x
// (dr | dc << 8); e = flags (1: one matrix per brick for all components,
// 2: a scale per element).
fn node_rows(n: u32) -> array<real, 4> {
    var acc = array<real, 4>(real(0.0), real(0.0), real(0.0), real(0.0));
    let nx = p.a;
    let ny = p.b;
    let nz = p.c;
    let dr = p.d & 255u;
    let dc = p.d >> 8u;
    let kron = (p.e & 1u) != 0u;
    let scaled = (p.e & 2u) != 0u;
    let i = n / (ny * nz);
    let j = (n / nz) % ny;
    let k = n % nz;
    var ms = 64u * dr * dc;
    if (kron) {
        ms = 64u;
    }
    for (var o = 0u; o < 8u; o++) {
        let ox = o & 1u;
        let oy = (o >> 1u) & 1u;
        let oz = (o >> 2u) & 1u;
        if (i + ox < 1u || j + oy < 1u || k + oz < 1u || i + ox >= nx || j + oy >= ny || k + oz >= nz) {
            continue;
        }
        let ei = i + ox - 1u;
        let ej = j + oy - 1u;
        let ek = k + oz - 1u;
        let e = (ei * (ny - 1u) + ej) * (nz - 1u) + ek;
        let id = eidx[e];
        if (id == 0u) {
            continue;
        }
        var s = real(1.0);
        if (scaled) {
            s = escale[e];
        }
        let ke = (id - 1u) * ms;
        let a = (1u - ox) | ((1u - oy) << 1u) | ((1u - oz) << 2u);
        for (var b = 0u; b < 8u; b++) {
            let m = ((ei + (b & 1u)) * ny + ej + ((b >> 1u) & 1u)) * nz + ek + ((b >> 2u) & 1u);
            if (kron) {
                let w = table[ke + a * 8u + b] * s;
                for (var c = 0u; c < dr; c++) {
                    acc[c] += w * x[m * dr + c];
                }
            } else {
                for (var r = 0u; r < dr; r++) {
                    let row = ke + (a * dr + r) * 8u * dc + b * dc;
                    var t = real(0.0);
                    for (var c = 0u; c < dc; c++) {
                        t += table[row + c] * x[m * dc + c];
                    }
                    acc[r] += t * s;
                }
            }
        }
    }
    return acc;
}

//# ebe_apply
// y = A x on the lattice (one invocation per node).
@group(0) @binding(0) var<storage, read> x: array<real>;
@group(0) @binding(1) var<storage, read_write> y: array<real>;
@group(0) @binding(2) var<storage, read> eidx: array<u32>;
@group(0) @binding(3) var<storage, read> escale: array<real>;
@group(0) @binding(4) var<storage, read> table: array<real>;

//+ rows

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = item(gid);
    if (n >= p.n) {
        return;
    }
    let acc = node_rows(n);
    let dr = p.d & 255u;
    for (var r = 0u; r < dr; r++) {
        y[n * dr + r] = acc[r];
    }
}

//# ebe_step
// The explicit step fused with the operator: with r = A u - f at the node,
// uold = cc u - cb uold - ca r (uold receives the new displacement;
// f = amp * pattern, amp the kernel's real number).
@group(0) @binding(0) var<storage, read> x: array<real>;
@group(0) @binding(1) var<storage, read_write> uold: array<real>;
@group(0) @binding(2) var<storage, read> eidx: array<u32>;
@group(0) @binding(3) var<storage, read> escale: array<real>;
@group(0) @binding(4) var<storage, read> table: array<real>;
@group(0) @binding(5) var<storage, read> ca: array<real>;
@group(0) @binding(6) var<storage, read> cb: array<real>;
@group(0) @binding(7) var<storage, read> cc: array<real>;
@group(0) @binding(8) var<storage, read> pattern: array<real>;
@group(0) @binding(9) var<storage, read> sc: array<real>;

//+ rows

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = item(gid);
    if (n >= p.n) {
        return;
    }
    let acc = node_rows(n);
    let d = p.d & 255u;
    let amp = sc[p.s];
    for (var r = 0u; r < d; r++) {
        let q = n * d + r;
        let res = acc[r] - amp * pattern[q];
        uold[q] = cc[q] * x[q] - cb[q] * uold[q] - ca[q] * res;
    }
}

//# sentinel
// Counts the submissions that ran: the host compares it with those it made.
@group(0) @binding(0) var<storage, read_write> count: array<u32>;

@compute @workgroup_size(1)
fn main() {
    count[0] += 1u;
}
