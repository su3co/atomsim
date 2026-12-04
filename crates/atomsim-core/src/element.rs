//! Element matrices of the eight-node brick.
//!
//! Every brick of the rectilinear grid is a rectangular hexahedron with
//! trilinear shape functions, integrated with 2 x 2 x 2 Gauss points (exact
//! for a brick with constant coefficients). The solid element carries the
//! nine incompatible modes of Wilson and Taylor (`1 - xi^2` per axis and
//! displacement component), condensed out of the element matrix, so that one
//! element through the thickness of a beam or plate bends without shear
//! locking.
//!
//! The routines are generic over [`Scalar`]: a brick with complex edge
//! lengths is the perfectly matched layer of the same element.
//!
//! Voigt order of strains and stresses: `xx, yy, zz, yz, xz, xy`, with
//! engineering shear strains.

use crate::scalar::{Scalar, dense_solve};

/// 1 / sqrt(3): the 2-point Gauss abscissa.
pub const GP: f64 = 0.577_350_269_189_625_8;

/// Sign of local node `a` along axis `d`.
#[inline]
pub fn sgn(a: usize, d: usize) -> f64 {
    if (a >> d) & 1 == 1 { 1.0 } else { -1.0 }
}

/// Shape functions and their physical gradients at the natural point `xi` of
/// a brick with edge lengths `h`.
#[inline]
pub fn shape<T: Scalar>(h: [T; 3], xi: [f64; 3]) -> ([f64; 8], [[T; 3]; 8]) {
    let mut n = [0.0; 8];
    let mut g = [[T::zero(); 3]; 8];
    let two_over = [T::fr(2.0) / h[0], T::fr(2.0) / h[1], T::fr(2.0) / h[2]];
    for a in 0..8 {
        let f = [1.0 + sgn(a, 0) * xi[0], 1.0 + sgn(a, 1) * xi[1], 1.0 + sgn(a, 2) * xi[2]];
        n[a] = 0.125 * f[0] * f[1] * f[2];
        g[a][0] = two_over[0].scale(0.125 * sgn(a, 0) * f[1] * f[2]);
        g[a][1] = two_over[1].scale(0.125 * sgn(a, 1) * f[0] * f[2]);
        g[a][2] = two_over[2].scale(0.125 * sgn(a, 2) * f[0] * f[1]);
    }
    (n, g)
}

/// The eight Gauss points of the brick (natural coordinates; weight 1 each).
pub fn gauss_points() -> [[f64; 3]; 8] {
    let mut p = [[0.0; 3]; 8];
    for (q, pq) in p.iter_mut().enumerate() {
        *pq = [GP * sgn(q, 0), GP * sgn(q, 1), GP * sgn(q, 2)];
    }
    p
}

/// Column of the strain-displacement matrix for a displacement along `i`
/// with shape gradient `g`: the six Voigt strains.
#[inline]
fn bcol<T: Scalar>(g: [T; 3], i: usize) -> [T; 6] {
    let z = T::zero();
    match i {
        0 => [g[0], z, z, z, g[2], g[1]],
        1 => [z, g[1], z, g[2], z, g[0]],
        _ => [z, z, g[2], g[1], g[0], z],
    }
}

/// The matrices of a solid brick before condensation: displacement block
/// (24 x 24), coupling to the nine incompatible modes (24 x 9) and their
/// block (9 x 9).
struct SolidParts<T> {
    kuu: Vec<T>,
    kua: Vec<T>,
    kaa: Vec<T>,
    /// strain columns per Gauss point: displacement (24) then modes (9)
    bq: Vec<[[T; 6]; 33]>,
    detj: T,
}

fn solid_parts<T: Scalar>(h: [T; 3], c: &[[f64; 6]; 6]) -> SolidParts<T> {
    let detj = h[0] * h[1] * h[2] * T::fr(0.125);
    let mut kuu = vec![T::zero(); 24 * 24];
    let mut kua = vec![T::zero(); 24 * 9];
    let mut kaa = vec![T::zero(); 81];
    let mut bq = Vec::with_capacity(8);
    for xi in gauss_points() {
        let (_, g) = shape(h, xi);
        let mut b = [[T::zero(); 6]; 33];
        for a in 0..8 {
            for i in 0..3 {
                b[3 * a + i] = bcol(g[a], i);
            }
        }
        // incompatible mode m: P = 1 - xi_m^2, gradient along m only
        for m in 0..3 {
            let mut gm = [T::zero(); 3];
            gm[m] = (T::fr(2.0) / h[m]).scale(-2.0 * xi[m]);
            for i in 0..3 {
                b[24 + 3 * m + i] = bcol(gm, i);
            }
        }
        // C B
        let mut cb = [[T::zero(); 6]; 33];
        for (col, cbc) in cb.iter_mut().enumerate() {
            for r in 0..6 {
                let mut s = T::zero();
                for k in 0..6 {
                    if c[r][k] != 0.0 {
                        s += b[col][k].scale(c[r][k]);
                    }
                }
                cbc[r] = s;
            }
        }
        for p in 0..33 {
            for q in 0..33 {
                let mut s = T::zero();
                for r in 0..6 {
                    s += b[p][r] * cb[q][r];
                }
                let s = s * detj;
                match (p < 24, q < 24) {
                    (true, true) => kuu[p * 24 + q] += s,
                    (true, false) => kua[p * 9 + (q - 24)] += s,
                    (false, false) => kaa[(p - 24) * 9 + (q - 24)] += s,
                    _ => {}
                }
            }
        }
        bq.push(b);
    }
    SolidParts { kuu, kua, kaa, bq, detj }
}

/// Stiffness matrix (24 x 24, row-major, dof `3 a + i`) of a solid brick with
/// edge lengths `h` and Voigt stiffness `c` (Pa). With `incompatible`, the
/// Wilson-Taylor modes are added and condensed.
pub fn elastic_brick<T: Scalar>(h: [T; 3], c: &[[f64; 6]; 6], incompatible: bool) -> Vec<T> {
    let p = solid_parts(h, c);
    if !incompatible {
        return p.kuu;
    }
    // X = Kaa^-1 Kau (9 x 24); K = Kuu - Kua X
    let mut kaa = p.kaa.clone();
    let mut x = vec![T::zero(); 9 * 24];
    for r in 0..9 {
        for q in 0..24 {
            x[r * 24 + q] = p.kua[q * 9 + r];
        }
    }
    let ok = dense_solve(&mut kaa, 9, &mut x, 24);
    debug_assert!(ok, "singular incompatible-mode block");
    let mut k = p.kuu;
    for a in 0..24 {
        for b in 0..24 {
            let mut s = T::zero();
            for r in 0..9 {
                s += p.kua[a * 9 + r] * x[r * 24 + b];
            }
            k[a * 24 + b] -= s;
        }
    }
    k
}

/// The condensed matrices of a piezoelectric brick.
pub struct PiezoBrick<T> {
    /// 24 x 24
    pub kuu: Vec<T>,
    /// 24 x 8 (row dof `3 a + i`, column node `b`)
    pub kup: Vec<T>,
    /// 8 x 8 (positive definite; it enters the system with a minus sign)
    pub kpp: Vec<T>,
}

/// Piezoelectric brick in stress-charge form: `T = c S - e^T E`,
/// `D = e S + eps E`, with `e` in C/m^2 (3 x 6) and `eps` the absolute
/// permittivity (F/m, 3 x 3). The incompatible modes of the strain are
/// condensed out of all three blocks.
pub fn piezo_brick<T: Scalar>(h: [T; 3], c: &[[f64; 6]; 6], e: &[[f64; 6]; 3], eps: &[[f64; 3]; 3]) -> PiezoBrick<T> {
    let p = solid_parts(h, c);
    let mut kup = vec![T::zero(); 24 * 8];
    let mut kap = vec![T::zero(); 9 * 8];
    let mut kpp = vec![T::zero(); 64];
    for (q, xi) in gauss_points().into_iter().enumerate() {
        let (_, g) = shape(h, xi);
        // e^T G: 6 x 8
        let mut etg = [[T::zero(); 6]; 8];
        for b in 0..8 {
            for r in 0..6 {
                let mut s = T::zero();
                for k in 0..3 {
                    if e[k][r] != 0.0 {
                        s += g[b][k].scale(e[k][r]);
                    }
                }
                etg[b][r] = s;
            }
        }
        let bm = &p.bq[q];
        for row in 0..33 {
            for b in 0..8 {
                let mut s = T::zero();
                for r in 0..6 {
                    s += bm[row][r] * etg[b][r];
                }
                let s = s * p.detj;
                if row < 24 {
                    kup[row * 8 + b] += s;
                } else {
                    kap[(row - 24) * 8 + b] += s;
                }
            }
        }
        for a in 0..8 {
            for b in 0..8 {
                let mut s = T::zero();
                for i in 0..3 {
                    for j in 0..3 {
                        if eps[i][j] != 0.0 {
                            s += (g[a][i] * g[b][j]).scale(eps[i][j]);
                        }
                    }
                }
                kpp[a * 8 + b] += s * p.detj;
            }
        }
    }
    // X = Kaa^-1 [Kau | Kap]: 9 x 32
    let mut kaa = p.kaa.clone();
    let mut x = vec![T::zero(); 9 * 32];
    for r in 0..9 {
        for q in 0..24 {
            x[r * 32 + q] = p.kua[q * 9 + r];
        }
        for b in 0..8 {
            x[r * 32 + 24 + b] = kap[r * 8 + b];
        }
    }
    let ok = dense_solve(&mut kaa, 9, &mut x, 32);
    debug_assert!(ok, "singular incompatible-mode block");
    let mut kuu = p.kuu;
    for a in 0..24 {
        for b in 0..24 {
            let mut s = T::zero();
            for r in 0..9 {
                s += p.kua[a * 9 + r] * x[r * 32 + b];
            }
            kuu[a * 24 + b] -= s;
        }
        for b in 0..8 {
            let mut s = T::zero();
            for r in 0..9 {
                s += p.kua[a * 9 + r] * x[r * 32 + 24 + b];
            }
            kup[a * 8 + b] -= s;
        }
    }
    for a in 0..8 {
        for b in 0..8 {
            let mut s = T::zero();
            for r in 0..9 {
                s += kap[r * 8 + a] * x[r * 32 + 24 + b];
            }
            kpp[a * 8 + b] += s;
        }
    }
    PiezoBrick { kuu, kup, kpp }
}

/// Stiffness matrix (8 x 8) of a scalar field with the symmetric coefficient
/// tensor `k`: `K_ab = int grad N_a . k grad N_b`. Heat conduction (thermal
/// conductivity), electrostatics (permittivity), electric currents
/// (conductivity), acoustics (`1 / rho`) and the geometric stiffness (stress).
pub fn scalar_brick<T: Scalar>(h: [T; 3], k: &[[f64; 3]; 3]) -> Vec<T> {
    let detj = h[0] * h[1] * h[2] * T::fr(0.125);
    let mut m = vec![T::zero(); 64];
    for xi in gauss_points() {
        let (_, g) = shape(h, xi);
        for a in 0..8 {
            for b in 0..8 {
                let mut s = T::zero();
                for i in 0..3 {
                    for j in 0..3 {
                        if k[i][j] != 0.0 {
                            s += (g[a][i] * g[b][j]).scale(k[i][j]);
                        }
                    }
                }
                m[a * 8 + b] += s * detj;
            }
        }
    }
    m
}

/// Consistent mass matrix (8 x 8) of a unit-density scalar field:
/// `M_ab = int N_a N_b`.
pub fn mass_brick<T: Scalar>(h: [T; 3]) -> Vec<T> {
    let detj = h[0] * h[1] * h[2] * T::fr(0.125);
    let mut m = vec![T::zero(); 64];
    for xi in gauss_points() {
        let (n, _) = shape::<T>(h, xi);
        for a in 0..8 {
            for b in 0..8 {
                m[a * 8 + b] += detj.scale(n[a] * n[b]);
            }
        }
    }
    m
}

/// Advection matrix (8 x 8) of a scalar field carried by the uniform
/// velocity `u`: `G_ab = int N_a u . grad N_b`. Sound in a moving fluid, heat
/// carried by a flow.
pub fn advect_brick<T: Scalar>(h: [T; 3], u: [f64; 3]) -> Vec<T> {
    let detj = h[0] * h[1] * h[2] * T::fr(0.125);
    let mut m = vec![T::zero(); 64];
    for xi in gauss_points() {
        let (n, g) = shape(h, xi);
        for a in 0..8 {
            for b in 0..8 {
                let along = g[b][0].scale(u[0]) + g[b][1].scale(u[1]) + g[b][2].scale(u[2]);
                m[a * 8 + b] += (along * detj).scale(n[a]);
            }
        }
    }
    m
}

/// The 24 x 8 matrix `G[3 a + i][b] = int N_a dN_b / dx_i` of a brick: the
/// force on the displacements of a medium per unit of the gradient of a
/// pressure in it (the frame of a porous absorber and the sound in its
/// pores).
pub fn gradient_brick<T: Scalar>(h: [T; 3]) -> Vec<T> {
    let detj = h[0] * h[1] * h[2] * T::fr(0.125);
    let mut m = vec![T::zero(); 24 * 8];
    for xi in gauss_points() {
        let (n, g) = shape(h, xi);
        for a in 0..8 {
            for b in 0..8 {
                for i in 0..3 {
                    m[(3 * a + i) * 8 + b] += (g[b][i] * detj).scale(n[a]);
                }
            }
        }
    }
    m
}

/// Gradient of local shape function `a` at the element centre.
#[inline]
pub fn center_grad(h: [f64; 3], a: usize) -> [f64; 3] {
    [sgn(a, 0) / (4.0 * h[0]), sgn(a, 1) / (4.0 * h[1]), sgn(a, 2) / (4.0 * h[2])]
}

/// Voigt strain at the centre of a brick from its 24 nodal displacements.
/// The incompatible modes vanish there, so this is the strain of the
/// enhanced element as well.
pub fn center_strain(h: [f64; 3], ue: &[f64; 24]) -> [f64; 6] {
    let mut s = [0.0; 6];
    for a in 0..8 {
        let g = center_grad(h, a);
        let (ux, uy, uz) = (ue[3 * a], ue[3 * a + 1], ue[3 * a + 2]);
        s[0] += g[0] * ux;
        s[1] += g[1] * uy;
        s[2] += g[2] * uz;
        s[3] += g[2] * uy + g[1] * uz;
        s[4] += g[2] * ux + g[0] * uz;
        s[5] += g[1] * ux + g[0] * uy;
    }
    s
}

/// `int grad N_a dV` of a brick: the nodal force of a constant stress
/// `sigma` is `sigma g_a` (internal force; a constant eigen-stress loads the
/// element with the opposite sign).
#[inline]
pub fn area_vector(h: [f64; 3], a: usize) -> [f64; 3] {
    [sgn(a, 0) * h[1] * h[2] * 0.25, sgn(a, 1) * h[0] * h[2] * 0.25, sgn(a, 2) * h[0] * h[1] * 0.25]
}

/// The symmetric 3 x 3 tensor of a Voigt stress vector.
#[inline]
pub fn voigt_to_tensor(s: &[f64; 6]) -> [[f64; 3]; 3] {
    [[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]]
}

/// Von Mises stress of a Voigt stress vector.
#[inline]
pub fn von_mises(s: &[f64; 6]) -> f64 {
    (0.5 * ((s[0] - s[1]).powi(2) + (s[1] - s[2]).powi(2) + (s[2] - s[0]).powi(2)) + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])).sqrt()
}

/// Jacobian data of a general (deformed) hexahedron at a natural point:
/// shape values, physical gradients and the determinant.
pub fn hex_shape(x: &[[f64; 3]; 8], xi: [f64; 3]) -> ([f64; 8], [[f64; 3]; 8], f64) {
    let mut n = [0.0; 8];
    let mut dn = [[0.0; 3]; 8];
    for a in 0..8 {
        let f = [1.0 + sgn(a, 0) * xi[0], 1.0 + sgn(a, 1) * xi[1], 1.0 + sgn(a, 2) * xi[2]];
        n[a] = 0.125 * f[0] * f[1] * f[2];
        dn[a] = [0.125 * sgn(a, 0) * f[1] * f[2], 0.125 * sgn(a, 1) * f[0] * f[2], 0.125 * sgn(a, 2) * f[0] * f[1]];
    }
    // J[i][j] = d x_i / d xi_j
    let mut j = [[0.0; 3]; 3];
    for a in 0..8 {
        for i in 0..3 {
            for d in 0..3 {
                j[i][d] += x[a][i] * dn[a][d];
            }
        }
    }
    let det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0]) + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
    let inv = [
        [(j[1][1] * j[2][2] - j[1][2] * j[2][1]) / det, (j[0][2] * j[2][1] - j[0][1] * j[2][2]) / det, (j[0][1] * j[1][2] - j[0][2] * j[1][1]) / det],
        [(j[1][2] * j[2][0] - j[1][0] * j[2][2]) / det, (j[0][0] * j[2][2] - j[0][2] * j[2][0]) / det, (j[0][2] * j[1][0] - j[0][0] * j[1][2]) / det],
        [(j[1][0] * j[2][1] - j[1][1] * j[2][0]) / det, (j[0][1] * j[2][0] - j[0][0] * j[2][1]) / det, (j[0][0] * j[1][1] - j[0][1] * j[1][0]) / det],
    ];
    // grad N_a = J^-T dN_a: (grad)_i = sum_d inv[d][i] dn[d]
    let mut g = [[0.0; 3]; 8];
    for a in 0..8 {
        for i in 0..3 {
            g[a][i] = inv[0][i] * dn[a][0] + inv[1][i] * dn[a][1] + inv[2][i] * dn[a][2];
        }
    }
    (n, g, det)
}

/// Scalar stiffness (8 x 8) of a general hexahedron with nodes `x` and the
/// isotropic coefficient `k`: the electrostatic element of the deformed air
/// gap.
pub fn scalar_hex(x: &[[f64; 3]; 8], k: f64) -> [f64; 64] {
    let mut m = [0.0; 64];
    for xi in gauss_points() {
        let (_, g, det) = hex_shape(x, xi);
        for a in 0..8 {
            for b in a..8 {
                let s = k * det * (g[a][0] * g[b][0] + g[a][1] * g[b][1] + g[a][2] * g[b][2]);
                m[a * 8 + b] += s;
                if b != a {
                    m[b * 8 + a] += s;
                }
            }
        }
    }
    m
}

/// Nodal electrostatic forces (8 x 3) of an element of the dielectric with
/// nodes `x`, potentials `phi` and absolute permittivity `eps`: minus the
/// integral of the Maxwell stress `eps (E E^T - |E|^2 / 2)` against the shape
/// gradients (the force of the field on whatever carries the node).
pub fn maxwell_forces(x: &[[f64; 3]; 8], phi: &[f64; 8], eps: f64) -> [[f64; 3]; 8] {
    let mut f = [[0.0; 3]; 8];
    for xi in gauss_points() {
        let (_, g, det) = hex_shape(x, xi);
        let mut e = [0.0; 3];
        for a in 0..8 {
            for i in 0..3 {
                e[i] -= phi[a] * g[a][i];
            }
        }
        let e2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        for a in 0..8 {
            let eg = e[0] * g[a][0] + e[1] * g[a][1] + e[2] * g[a][2];
            for i in 0..3 {
                f[a][i] -= eps * det * (e[i] * eg - 0.5 * e2 * g[a][i]);
            }
        }
    }
    f
}

/// Largest eigenvalue of the symmetric matrix `k` (n x n) by power
/// iteration: bounds the highest frequency of an element.
pub fn max_eigenvalue(k: &[f64], n: usize) -> f64 {
    let mut v: Vec<f64> = (0..n).map(|i| 1.0 + 0.37 * ((i * 7 + 3) % 11) as f64).collect();
    let mut lam = 0.0;
    for _ in 0..400 {
        let nv = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nv == 0.0 {
            return 0.0;
        }
        v.iter_mut().for_each(|x| *x /= nv);
        let w: Vec<f64> = (0..n).map(|i| (0..n).map(|j| k[i * n + j] * v[j]).sum()).collect();
        let new: f64 = w.iter().zip(&v).map(|(a, b)| a * b).sum();
        let done = (new - lam).abs() <= 1e-10 * new.abs();
        lam = new;
        v = w;
        if done {
            break;
        }
    }
    lam
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::isotropic_stiffness;
    use num_complex::Complex64;

    fn rigid_and_strain_fields(h: [f64; 3]) -> Vec<([f64; 24], bool)> {
        // displacement fields u(x) evaluated at the brick nodes (origin at a corner)
        let pos = |a: usize| [h[0] * (a & 1) as f64, h[1] * ((a >> 1) & 1) as f64, h[2] * ((a >> 2) & 1) as f64];
        let mut out = vec![];
        let fields: Vec<(Box<dyn Fn([f64; 3]) -> [f64; 3]>, bool)> = vec![
            (Box::new(|_| [1.0, 0.0, 0.0]), true),
            (Box::new(|_| [0.0, 1.0, 0.0]), true),
            (Box::new(|_| [0.0, 0.0, 1.0]), true),
            (Box::new(|p| [-p[1], p[0], 0.0]), true),
            (Box::new(|p| [0.0, -p[2], p[1]]), true),
            (Box::new(|p| [p[2], 0.0, -p[0]]), true),
            (Box::new(|p| [p[0], 0.0, 0.0]), false),
            (Box::new(|p| [p[1], p[0], 0.3 * p[2]]), false),
        ];
        for (f, rigid) in fields {
            let mut u = [0.0; 24];
            for a in 0..8 {
                let v = f(pos(a));
                u[3 * a..3 * a + 3].copy_from_slice(&v);
            }
            out.push((u, rigid));
        }
        out
    }

    #[test]
    fn solid_brick_is_symmetric_and_has_six_rigid_modes() {
        let h = [1.0e-6, 2.5e-6, 0.4e-6];
        let c = isotropic_stiffness(170e9, 0.28);
        for im in [false, true] {
            let k = elastic_brick::<f64>(h, &c, im);
            let scale = k[0].abs();
            for a in 0..24 {
                for b in 0..24 {
                    assert!((k[a * 24 + b] - k[b * 24 + a]).abs() < 1e-9 * scale);
                }
            }
            for (u, rigid) in rigid_and_strain_fields(h) {
                let f: Vec<f64> = (0..24).map(|a| (0..24).map(|b| k[a * 24 + b] * u[b]).sum()).collect();
                let energy: f64 = f.iter().zip(&u).map(|(a, b)| a * b).sum();
                let fmax = f.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                if rigid {
                    assert!(fmax < 1e-9 * scale * h[1], "rigid mode gives force {fmax}");
                } else {
                    assert!(energy > 0.0);
                }
            }
        }
    }

    #[test]
    fn constant_strain_energy_is_exact() {
        // uniaxial strain e_xx = 1: energy = c11 V / 2, with and without the modes
        let h = [2.0, 3.0, 5.0];
        let c = isotropic_stiffness(100.0, 0.3);
        for im in [false, true] {
            let k = elastic_brick::<f64>(h, &c, im);
            let mut u = [0.0; 24];
            for a in 0..8 {
                u[3 * a] = h[0] * (a & 1) as f64;
            }
            let e: f64 = (0..24).map(|a| (0..24).map(|b| u[a] * k[a * 24 + b] * u[b]).sum::<f64>()).sum();
            assert!((0.5 * e - 0.5 * c[0][0] * 30.0).abs() < 1e-9 * c[0][0] * 30.0);
        }
    }

    #[test]
    fn incompatible_modes_bend_exactly() {
        // pure bending about z of one brick: u_x = x y, u_y = -x^2 / 2 (nu = 0).
        // The enhanced element stores the exact energy E I kappa^2 L / 2; the
        // plain element is too stiff (shear locking).
        let h = [10.0, 1.0, 1.0];
        let (e, nu) = (1000.0, 0.0);
        let c = isotropic_stiffness(e, nu);
        let mut u = [0.0; 24];
        for a in 0..8 {
            let x = h[0] * (a & 1) as f64;
            let y = h[1] * (((a >> 1) & 1) as f64 - 0.5);
            u[3 * a] = x * y;
            u[3 * a + 1] = -0.5 * x * x;
        }
        let energy = |k: &[f64]| 0.5 * (0..24).map(|a| (0..24).map(|b| u[a] * k[a * 24 + b] * u[b]).sum::<f64>()).sum::<f64>();
        let exact = 0.5 * e * (h[2] * h[1].powi(3) / 12.0) * h[0];
        let enhanced = energy(&elastic_brick::<f64>(h, &c, true));
        let plain = energy(&elastic_brick::<f64>(h, &c, false));
        assert!((enhanced - exact).abs() < 1e-9 * exact, "enhanced {enhanced} exact {exact}");
        assert!(plain > 10.0 * exact, "plain {plain} exact {exact}");
    }

    #[test]
    fn scalar_and_mass_bricks() {
        let h = [2.0, 3.0, 4.0];
        let k = scalar_brick::<f64>(h, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        // constant field: no flux; linear field phi = x: energy = V
        for a in 0..8 {
            assert!((0..8).map(|b| k[a * 8 + b]).sum::<f64>().abs() < 1e-12);
        }
        let phi: Vec<f64> = (0..8).map(|a| h[0] * (a & 1) as f64).collect();
        let en: f64 = (0..8).map(|a| (0..8).map(|b| phi[a] * k[a * 8 + b] * phi[b]).sum::<f64>()).sum();
        assert!((en - 24.0).abs() < 1e-12);
        let m = mass_brick::<f64>(h);
        assert!((m.iter().sum::<f64>() - 24.0).abs() < 1e-12);
        // the general hexahedron reduces to the brick
        let mut x = [[0.0; 3]; 8];
        for a in 0..8 {
            x[a] = [h[0] * (a & 1) as f64, h[1] * ((a >> 1) & 1) as f64, h[2] * ((a >> 2) & 1) as f64];
        }
        let kh = scalar_hex(&x, 1.0);
        for i in 0..64 {
            assert!((kh[i] - k[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn advection_of_a_linear_field() {
        // int N_a u . grad(x) = u_x V / 8 at every node; a constant field is not carried
        let h = [2.0, 3.0, 5.0];
        let g = advect_brick::<f64>(h, [0.7, -0.2, 0.4]);
        for a in 0..8 {
            let linear: f64 = (0..8).map(|b| g[a * 8 + b] * if b & 1 == 1 { h[0] } else { 0.0 }).sum();
            assert!((linear - 0.7 * 30.0 / 8.0).abs() < 1e-12, "{linear}");
            assert!((0..8).map(|b| g[a * 8 + b]).sum::<f64>().abs() < 1e-12);
        }
    }

    #[test]
    fn complex_brick_continues_the_real_one() {
        let c = isotropic_stiffness(170e9, 0.28);
        let h = [1.0e-6, 2.0e-6, 3.0e-6];
        let kr = elastic_brick::<f64>(h, &c, true);
        let kc = elastic_brick::<Complex64>([Complex64::new(h[0], 0.0), Complex64::new(h[1], 0.0), Complex64::new(h[2], 0.0)], &c, true);
        for i in 0..576 {
            assert!((kc[i].re - kr[i]).abs() < 1e-9 * kr[0].abs() && kc[i].im.abs() < 1e-12 * kr[0].abs());
        }
    }

    #[test]
    fn maxwell_force_of_a_parallel_plate_cell() {
        // unit cube between plates at z = 0 (0 V) and z = 1 (1 V): the top
        // nodes are pulled down with eps E^2 / 2 per unit area in total
        let mut x = [[0.0; 3]; 8];
        let mut phi = [0.0; 8];
        for a in 0..8 {
            x[a] = [(a & 1) as f64, ((a >> 1) & 1) as f64, ((a >> 2) & 1) as f64];
            phi[a] = x[a][2];
        }
        let f = maxwell_forces(&x, &phi, 2.0);
        let top: f64 = (4..8).map(|a| f[a][2]).sum();
        let bottom: f64 = (0..4).map(|a| f[a][2]).sum();
        assert!((top + 1.0).abs() < 1e-12 && (bottom - 1.0).abs() < 1e-12);
    }

    #[test]
    fn piezo_brick_reduces_to_the_elastic_brick() {
        let c = isotropic_stiffness(60e9, 0.3);
        let h = [1.0e-6, 2.0e-6, 3.0e-6];
        let e = [[0.0; 6]; 3];
        let eps = [[8.854e-12, 0.0, 0.0], [0.0, 8.854e-12, 0.0], [0.0, 0.0, 8.854e-12]];
        let p = piezo_brick::<f64>(h, &c, &e, &eps);
        let k = elastic_brick::<f64>(h, &c, true);
        for i in 0..576 {
            assert!((p.kuu[i] - k[i]).abs() < 1e-9 * k[0].abs());
        }
        assert!(p.kup.iter().all(|v| *v == 0.0));
        let ks = scalar_brick::<f64>(h, &eps);
        for i in 0..64 {
            assert!((p.kpp[i] - ks[i]).abs() < 1e-12 * ks[0].abs());
        }
    }
}
