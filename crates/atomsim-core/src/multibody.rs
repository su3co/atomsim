//! Rigid bodies in time: masses joined by hinges, sliders, balls and welds,
//! with springs, dampers, gravity and forces, at any rotation.
//!
//! Each body has a position and an orientation (a unit quaternion); the
//! joints are constraints between body-fixed points and directions, kept
//! by forces solved for at every evaluation (Lagrange multipliers at the
//! level of the accelerations). Time is stepped by the classical
//! fourth-order Runge-Kutta rule, and after every step the positions and
//! velocities are brought back onto the constraints, so that nothing drifts
//! apart.

use crate::scalar::dense_solve;
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};

type V3 = [f64; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn unit(a: V3) -> Result<V3> {
    let n = dot(a, a).sqrt();
    if !(n > 0.0) {
        bail!("an axis needs a direction");
    }
    Ok(scale(a, 1.0 / n))
}

/// Rotation matrix of a unit quaternion `(w, x, y, z)`.
fn matrix(q: [f64; 4]) -> [V3; 3] {
    let [w, x, y, z] = q;
    [[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)]]
}
fn rotate(r: &[V3; 3], v: V3) -> V3 {
    [dot(r[0], v), dot(r[1], v), dot(r[2], v)]
}
fn back(r: &[V3; 3], v: V3) -> V3 {
    [r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2], r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2], r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2]]
}
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2], a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]
}
/// The quaternion of a rotation vector (axis times angle).
fn quat_of(v: V3) -> [f64; 4] {
    let angle = dot(v, v).sqrt();
    if angle < 1e-14 {
        return [1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]];
    }
    let s = (0.5 * angle).sin() / angle;
    [(0.5 * angle).cos(), s * v[0], s * v[1], s * v[2]]
}
fn normalised(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BodySpec {
    #[serde(default)]
    pub name: String,
    pub mass: f64,
    /// Principal moments of inertia about the body's own axes (kg m^2).
    pub inertia: V3,
    /// Position of the centre of mass (m).
    pub position: V3,
    /// Orientation at the start: a rotation vector (axis times angle, rad)
    /// that turns the body's axes from the global ones.
    #[serde(default)]
    pub rotation: V3,
    #[serde(default)]
    pub velocity: V3,
    /// Angular velocity (rad/s), in the global axes.
    #[serde(default)]
    pub angular_velocity: V3,
}

/// A joint between body `b` and body `a` (the ground when `a` is absent),
/// at a point given in the global axes at the start.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum JointSpec {
    /// The bodies turn about an axis through the point.
    Hinge {
        #[serde(default)]
        a: Option<usize>,
        b: usize,
        at: V3,
        axis: V3,
    },
    /// The bodies turn freely about the point.
    Ball {
        #[serde(default)]
        a: Option<usize>,
        b: usize,
        at: V3,
    },
    /// The bodies slide along an axis without turning.
    Slider {
        #[serde(default)]
        a: Option<usize>,
        b: usize,
        at: V3,
        axis: V3,
    },
    /// The bodies move as one.
    Weld {
        #[serde(default)]
        a: Option<usize>,
        b: usize,
        at: V3,
    },
}

/// A spring and damper between a point of body `b` and a point of body `a`
/// (or of the ground), given in the global axes at the start.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpringSpec {
    #[serde(default)]
    pub a: Option<usize>,
    pub b: usize,
    pub at_a: V3,
    pub at_b: V3,
    pub stiffness: f64,
    #[serde(default)]
    pub damping: f64,
    /// Length without force; the length at the start when absent.
    #[serde(default)]
    pub length: Option<f64>,
}

/// A steady force (N, global axes) on a point of a body (its centre of mass
/// when absent) and a steady torque (N m).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForceSpec {
    pub body: usize,
    #[serde(default)]
    pub force: V3,
    #[serde(default)]
    pub torque: V3,
    #[serde(default)]
    pub at: Option<V3>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MultibodySpec {
    pub bodies: Vec<BodySpec>,
    #[serde(default)]
    pub joints: Vec<JointSpec>,
    #[serde(default)]
    pub springs: Vec<SpringSpec>,
    #[serde(default)]
    pub forces: Vec<ForceSpec>,
    #[serde(default)]
    pub gravity: V3,
}

/// One row of a constraint, in body-fixed data.
enum Row {
    /// Component `axis` of the distance between a point of `b` and a point of `a` vanishes.
    Point { a: Option<usize>, b: usize, ra: V3, rb: V3, axis: usize },
    /// A direction fixed in `a` stays perpendicular to one fixed in `b`.
    Square { a: Option<usize>, b: usize, pa: V3, nb: V3 },
    /// The distance between the points has no component along a direction fixed in `a`.
    Line { a: Option<usize>, b: usize, ra: V3, rb: V3, pa: V3 },
}

#[derive(Clone, Debug)]
pub struct State {
    pub x: Vec<V3>,
    pub q: Vec<[f64; 4]>,
    pub v: Vec<V3>,
    pub w: Vec<V3>,
}

pub struct Multibody {
    pub spec: MultibodySpec,
    rows: Vec<Row>,
    /// Anchor points of the springs in the axes of their bodies (global for the ground), and rest lengths.
    springs: Vec<(V3, V3, f64)>,
    /// Points of application of the forces in the axes of their bodies.
    arms: Vec<V3>,
    pub state: State,
    pub time: f64,
}

impl Multibody {
    pub fn new(spec: &MultibodySpec) -> Result<Multibody> {
        let nb = spec.bodies.len();
        if nb == 0 {
            bail!("a multibody system needs bodies");
        }
        for b in &spec.bodies {
            if !(b.mass > 0.0) || b.inertia.iter().any(|i| !(*i > 0.0)) {
                bail!("body {:?} needs a positive mass and moments of inertia", b.name);
            }
        }
        let state = State { x: spec.bodies.iter().map(|b| b.position).collect(), q: spec.bodies.iter().map(|b| normalised(quat_of(b.rotation))).collect(), v: spec.bodies.iter().map(|b| b.velocity).collect(), w: spec.bodies.iter().map(|b| b.angular_velocity).collect() };
        let rot: Vec<[V3; 3]> = state.q.iter().map(|q| matrix(*q)).collect();
        // a point or direction of the global axes, in the axes of a body
        let local_point = |body: Option<usize>, p: V3| match body {
            Some(i) => back(&rot[i], sub(p, state.x[i])),
            None => p,
        };
        let local_dir = |body: Option<usize>, d: V3| match body {
            Some(i) => back(&rot[i], d),
            None => d,
        };
        let check = |a: &Option<usize>, b: usize| -> Result<()> {
            if b >= nb || a.is_some_and(|i| i >= nb) || *a == Some(b) {
                bail!("a joint is between two different bodies of the system (or one body and the ground)");
            }
            Ok(())
        };
        // two directions across an axis
        let across = |axis: V3| -> Result<(V3, V3)> {
            let ax = unit(axis)?;
            let helper = if ax[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let n1 = unit(cross(ax, helper))?;
            Ok((n1, cross(ax, n1)))
        };
        let mut rows = vec![];
        for j in &spec.joints {
            match j {
                JointSpec::Ball { a, b, at } | JointSpec::Hinge { a, b, at, .. } | JointSpec::Weld { a, b, at } => {
                    check(a, *b)?;
                    for axis in 0..3 {
                        rows.push(Row::Point { a: *a, b: *b, ra: local_point(*a, *at), rb: local_point(Some(*b), *at), axis });
                    }
                    match j {
                        JointSpec::Hinge { axis, .. } => {
                            let (n1, n2) = across(*axis)?;
                            let ax = unit(*axis)?;
                            for n in [n1, n2] {
                                rows.push(Row::Square { a: *a, b: *b, pa: local_dir(*a, ax), nb: local_dir(Some(*b), n) });
                            }
                        }
                        JointSpec::Weld { .. } => {
                            let e = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                            for (p, n) in [(0, 1), (1, 2), (2, 0)] {
                                rows.push(Row::Square { a: *a, b: *b, pa: local_dir(*a, e[p]), nb: local_dir(Some(*b), e[n]) });
                            }
                        }
                        _ => {}
                    }
                }
                JointSpec::Slider { a, b, at, axis } => {
                    check(a, *b)?;
                    let (n1, n2) = across(*axis)?;
                    let ax = unit(*axis)?;
                    for n in [n1, n2] {
                        rows.push(Row::Line { a: *a, b: *b, ra: local_point(*a, *at), rb: local_point(Some(*b), *at), pa: local_dir(*a, n) });
                    }
                    for (p, n) in [(ax, n1), (ax, n2), (n1, n2)] {
                        rows.push(Row::Square { a: *a, b: *b, pa: local_dir(*a, p), nb: local_dir(Some(*b), n) });
                    }
                }
            }
        }
        let mut springs = vec![];
        for s in &spec.springs {
            check(&s.a, s.b)?;
            let d = sub(s.at_b, s.at_a);
            springs.push((local_point(s.a, s.at_a), local_point(Some(s.b), s.at_b), s.length.unwrap_or(dot(d, d).sqrt())));
        }
        let mut arms = vec![];
        for f in &spec.forces {
            if f.body >= nb {
                bail!("a force names body {}, beyond the {nb} of the system", f.body);
            }
            arms.push(f.at.map_or([0.0; 3], |p| back(&rot[f.body], sub(p, state.x[f.body]))));
        }
        Ok(Multibody { spec: spec.clone(), rows, springs, arms, state, time: 0.0 })
    }

    /// Value of every constraint row, its Jacobian (rows x 6 per body:
    /// velocity then angular velocity) and the part of its second derivative
    /// that does not hold accelerations.
    fn constraints(&self, s: &State) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let nb = s.x.len();
        let n = 6 * nb;
        let rot: Vec<[V3; 3]> = s.q.iter().map(|q| matrix(*q)).collect();
        let (mut g, mut jac, mut gamma) = (vec![0.0; self.rows.len()], vec![0.0; self.rows.len() * n], vec![0.0; self.rows.len()]);
        // a body-fixed vector in the global axes, the angular velocity and velocity of its body, and its position
        let of = |body: Option<usize>, r: V3| match body {
            Some(i) => (rotate(&rot[i], r), s.w[i], s.v[i], s.x[i]),
            None => (r, [0.0; 3], [0.0; 3], [0.0; 3]),
        };
        for (row, c) in self.rows.iter().enumerate() {
            let mut put = |body: Option<usize>, lin: V3, ang: V3| {
                if let Some(i) = body {
                    for k in 0..3 {
                        jac[row * n + 6 * i + k] += lin[k];
                        jac[row * n + 6 * i + 3 + k] += ang[k];
                    }
                }
            };
            match c {
                Row::Point { a, b, ra, rb, axis } => {
                    let (sa, wa, _, xa) = match a {
                        Some(_) => of(*a, *ra),
                        // a point of the ground: no arm, the point itself
                        None => ([0.0; 3], [0.0; 3], [0.0; 3], *ra),
                    };
                    let (sb, wb, _, xb) = of(Some(*b), *rb);
                    let d = sub(add(xb, sb), add(xa, sa));
                    g[row] = d[*axis];
                    let mut e = [0.0; 3];
                    e[*axis] = 1.0;
                    // d' = v_b + w_b x s_b - v_a - w_a x s_a
                    put(Some(*b), e, cross(sb, e));
                    put(*a, scale(e, -1.0), scale(cross(sa, e), -1.0));
                    gamma[row] = -(cross(wb, cross(wb, sb))[*axis] - cross(wa, cross(wa, sa))[*axis]);
                }
                Row::Square { a, b, pa, nb: n_b } => {
                    let (p, wa, _, _) = of(*a, *pa);
                    let (nv, wb, _, _) = of(Some(*b), *n_b);
                    g[row] = dot(p, nv);
                    let c = cross(p, nv);
                    put(*a, [0.0; 3], c);
                    put(Some(*b), [0.0; 3], scale(c, -1.0));
                    gamma[row] = -dot(sub(wa, wb), add(cross(cross(wa, p), nv), cross(p, cross(wb, nv))));
                }
                Row::Line { a, b, ra, rb, pa } => {
                    let (sa, wa, va, xa) = match a {
                        Some(_) => of(*a, *ra),
                        None => ([0.0; 3], [0.0; 3], [0.0; 3], *ra),
                    };
                    let (p, _, _, _) = of(*a, *pa);
                    let (sb, wb, vb, xb) = of(Some(*b), *rb);
                    let d = sub(add(xb, sb), add(xa, sa));
                    g[row] = dot(d, p);
                    put(Some(*b), p, cross(sb, p));
                    put(*a, scale(p, -1.0), add(scale(cross(sa, p), -1.0), cross(p, d)));
                    let rate = sub(add(vb, cross(wb, sb)), add(va, cross(wa, sa)));
                    gamma[row] = -(dot(sub(cross(wb, cross(wb, sb)), cross(wa, cross(wa, sa))), p) + 2.0 * dot(rate, cross(wa, p)) + dot(d, cross(wa, cross(wa, p))));
                }
            }
        }
        (g, jac, gamma)
    }

    /// `M^-1 f` for forces and torques on every body (6 per body).
    fn accelerate(&self, s: &State, f: &[f64]) -> Vec<f64> {
        let mut a = vec![0.0; f.len()];
        for (i, b) in self.spec.bodies.iter().enumerate() {
            let r = matrix(s.q[i]);
            for k in 0..3 {
                a[6 * i + k] = f[6 * i + k] / b.mass;
            }
            let t = back(&r, [f[6 * i + 3], f[6 * i + 4], f[6 * i + 5]]);
            let al = rotate(&r, [t[0] / b.inertia[0], t[1] / b.inertia[1], t[2] / b.inertia[2]]);
            a[6 * i + 3..6 * i + 6].copy_from_slice(&al);
        }
        a
    }

    /// Forces and torques on every body: gravity, springs, loads, and the
    /// gyroscopic torque of its spin.
    fn forces(&self, s: &State) -> Vec<f64> {
        let nb = s.x.len();
        let rot: Vec<[V3; 3]> = s.q.iter().map(|q| matrix(*q)).collect();
        let mut f = vec![0.0; 6 * nb];
        let mut push = |body: usize, force: V3, arm: V3, torque: V3| {
            let t = add(cross(arm, force), torque);
            for k in 0..3 {
                f[6 * body + k] += force[k];
                f[6 * body + 3 + k] += t[k];
            }
        };
        for (i, b) in self.spec.bodies.iter().enumerate() {
            // -w x (I w), with I in the global axes
            let wl = back(&rot[i], s.w[i]);
            let l = rotate(&rot[i], [b.inertia[0] * wl[0], b.inertia[1] * wl[1], b.inertia[2] * wl[2]]);
            push(i, scale(self.spec.gravity, b.mass), [0.0; 3], scale(cross(s.w[i], l), -1.0));
        }
        for (sp, (ra, rb, rest)) in self.spec.springs.iter().zip(&self.springs) {
            let (pa, va, arm_a) = match sp.a {
                Some(i) => {
                    let arm = rotate(&rot[i], *ra);
                    (add(s.x[i], arm), add(s.v[i], cross(s.w[i], arm)), arm)
                }
                None => (*ra, [0.0; 3], [0.0; 3]),
            };
            let arm_b = rotate(&rot[sp.b], *rb);
            let (pb, vb) = (add(s.x[sp.b], arm_b), add(s.v[sp.b], cross(s.w[sp.b], arm_b)));
            let d = sub(pb, pa);
            let len = dot(d, d).sqrt();
            if len == 0.0 {
                continue;
            }
            let dir = scale(d, 1.0 / len);
            let pull = sp.stiffness * (len - rest) + sp.damping * dot(sub(vb, va), dir);
            push(sp.b, scale(dir, -pull), arm_b, [0.0; 3]);
            if let Some(i) = sp.a {
                push(i, scale(dir, pull), arm_a, [0.0; 3]);
            }
        }
        for (ld, arm) in self.spec.forces.iter().zip(&self.arms) {
            push(ld.body, ld.force, rotate(&rot[ld.body], *arm), ld.torque);
        }
        f
    }

    /// Solve `(J M^-1 J^T) mu = rhs` and return `M^-1 J^T mu`.
    fn correction(&self, s: &State, jac: &[f64], rhs: &[f64]) -> Result<Vec<f64>> {
        let m = self.rows.len();
        let n = 6 * s.x.len();
        if m == 0 {
            return Ok(vec![0.0; n]);
        }
        // columns of M^-1 J^T
        let minv_jt: Vec<Vec<f64>> = (0..m).map(|r| self.accelerate(s, &jac[r * n..(r + 1) * n])).collect();
        let mut a: Vec<f64> = (0..m * m).map(|k| (0..n).map(|d| jac[(k / m) * n + d] * minv_jt[k % m][d]).sum()).collect();
        // Joints often say the same thing twice (two hinges of a mechanism in a plane both keep it in the plane):
        // a trace of softness in each shares such a force between them instead of leaving it undetermined.
        for r in 0..m {
            a[r * m + r] *= 1.0 + 1e-11;
        }
        let mut mu = rhs.to_vec();
        if !dense_solve(&mut a, m, &mut mu, 1) {
            bail!("the joints cannot all hold: a body is tied to nothing that has mass");
        }
        Ok((0..n).map(|d| (0..m).map(|r| minv_jt[r][d] * mu[r]).sum()).collect())
    }

    /// Accelerations and angular accelerations of every body in the state `s`.
    fn accelerations(&self, s: &State) -> Result<Vec<f64>> {
        let free = self.accelerate(s, &self.forces(s));
        let (_, jac, gamma) = self.constraints(s);
        let n = free.len();
        // J (free + c) = gamma
        let rhs: Vec<f64> = (0..self.rows.len()).map(|r| gamma[r] - (0..n).map(|d| jac[r * n + d] * free[d]).sum::<f64>()).collect();
        let c = self.correction(s, &jac, &rhs)?;
        Ok((0..n).map(|d| free[d] + c[d]).collect())
    }

    /// One step of Runge and Kutta, then back onto the constraints.
    pub fn step(&mut self, dt: f64) -> Result<()> {
        let nb = self.state.x.len();
        let advance = |s: &State, rate: &(Vec<V3>, Vec<V3>, Vec<f64>), h: f64| -> State {
            let mut out = s.clone();
            for i in 0..nb {
                out.x[i] = add(s.x[i], scale(rate.0[i], h));
                out.q[i] = normalised(quat_mul(quat_of(scale(rate.1[i], h)), s.q[i]));
                for k in 0..3 {
                    out.v[i][k] += h * rate.2[6 * i + k];
                    out.w[i][k] += h * rate.2[6 * i + 3 + k];
                }
            }
            out
        };
        let rate_of = |me: &Multibody, s: &State| -> Result<(Vec<V3>, Vec<V3>, Vec<f64>)> { Ok((s.v.clone(), s.w.clone(), me.accelerations(s)?)) };
        let start = self.state.clone();
        let k1 = rate_of(self, &start)?;
        let k2 = rate_of(self, &advance(&start, &k1, 0.5 * dt))?;
        let k3 = rate_of(self, &advance(&start, &k2, 0.5 * dt))?;
        let k4 = rate_of(self, &advance(&start, &k3, dt))?;
        let mix = |a: V3, b: V3, c: V3, d: V3| scale(add(add(a, scale(add(b, c), 2.0)), d), 1.0 / 6.0);
        let mean = (
            (0..nb).map(|i| mix(k1.0[i], k2.0[i], k3.0[i], k4.0[i])).collect::<Vec<_>>(),
            (0..nb).map(|i| mix(k1.1[i], k2.1[i], k3.1[i], k4.1[i])).collect::<Vec<_>>(),
            (0..6 * nb).map(|d| (k1.2[d] + 2.0 * (k2.2[d] + k3.2[d]) + k4.2[d]) / 6.0).collect::<Vec<_>>(),
        );
        self.state = advance(&start, &mean, dt);
        self.time += dt;
        self.project()
    }

    /// Bring positions and velocities back onto the constraints.
    fn project(&mut self) -> Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        let nb = self.state.x.len();
        let n = 6 * nb;
        for _ in 0..4 {
            let (g, jac, _) = self.constraints(&self.state);
            if g.iter().all(|v| v.abs() < 1e-13) {
                break;
            }
            let c = self.correction(&self.state, &jac, &g.iter().map(|v| -v).collect::<Vec<_>>())?;
            for i in 0..nb {
                self.state.x[i] = add(self.state.x[i], [c[6 * i], c[6 * i + 1], c[6 * i + 2]]);
                self.state.q[i] = normalised(quat_mul(quat_of([c[6 * i + 3], c[6 * i + 4], c[6 * i + 5]]), self.state.q[i]));
            }
        }
        let (_, jac, _) = self.constraints(&self.state);
        let vel: Vec<f64> = (0..nb).flat_map(|i| [self.state.v[i], self.state.w[i]]).flatten().collect();
        let rhs: Vec<f64> = (0..self.rows.len()).map(|r| -(0..n).map(|d| jac[r * n + d] * vel[d]).sum::<f64>()).collect();
        let c = self.correction(&self.state, &jac, &rhs)?;
        for i in 0..nb {
            for k in 0..3 {
                self.state.v[i][k] += c[6 * i + k];
                self.state.w[i][k] += c[6 * i + 3 + k];
            }
        }
        Ok(())
    }

    /// Kinetic energy, and the potential energy of gravity and springs (J).
    pub fn energy(&self) -> (f64, f64) {
        let s = &self.state;
        let (mut kinetic, mut potential) = (0.0, 0.0);
        for (i, b) in self.spec.bodies.iter().enumerate() {
            let wl = back(&matrix(s.q[i]), s.w[i]);
            kinetic += 0.5 * b.mass * dot(s.v[i], s.v[i]) + 0.5 * (b.inertia[0] * wl[0] * wl[0] + b.inertia[1] * wl[1] * wl[1] + b.inertia[2] * wl[2] * wl[2]);
            potential -= b.mass * dot(self.spec.gravity, s.x[i]);
        }
        for (sp, (ra, rb, rest)) in self.spec.springs.iter().zip(&self.springs) {
            let pa = match sp.a {
                Some(i) => add(s.x[i], rotate(&matrix(s.q[i]), *ra)),
                None => *ra,
            };
            let d = sub(add(s.x[sp.b], rotate(&matrix(s.q[sp.b]), *rb)), pa);
            potential += 0.5 * sp.stiffness * (dot(d, d).sqrt() - rest).powi(2);
        }
        (kinetic, potential)
    }

    /// Angular momentum about the origin (global axes).
    pub fn angular_momentum(&self) -> V3 {
        let s = &self.state;
        let mut l = [0.0; 3];
        for (i, b) in self.spec.bodies.iter().enumerate() {
            let r = matrix(s.q[i]);
            let wl = back(&r, s.w[i]);
            l = add(l, add(scale(cross(s.x[i], s.v[i]), b.mass), rotate(&r, [b.inertia[0] * wl[0], b.inertia[1] * wl[1], b.inertia[2] * wl[2]])));
        }
        l
    }

    /// How far the joints are from holding (the largest constraint value).
    pub fn violation(&self) -> f64 {
        self.constraints(&self.state).0.iter().fold(0.0f64, |m, v| m.max(v.abs()))
    }

    /// A point given in the axes of a body, in the global axes now.
    pub fn point(&self, body: usize, local: V3) -> Result<V3> {
        let x = self.state.x.get(body).ok_or_else(|| anyhow!("no body {body}"))?;
        Ok(add(*x, rotate(&matrix(self.state.q[body]), local)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const PI: f64 = std::f64::consts::PI;

    fn rod(name: &str, mass: f64, length: f64, centre: V3) -> BodySpec {
        // a thin rod along its own x axis
        let i = mass * length * length / 12.0;
        BodySpec { name: name.into(), mass, inertia: [1e-6 * i, i, i], position: centre, rotation: [0.0; 3], velocity: [0.0; 3], angular_velocity: [0.0; 3] }
    }

    /// The complete elliptic integral of the first kind, by the arithmetic-geometric mean.
    fn elliptic_k(k: f64) -> f64 {
        let (mut a, mut b) = (1.0, (1.0 - k * k).sqrt());
        for _ in 0..40 {
            (a, b) = (0.5 * (a + b), (a * b).sqrt());
        }
        PI / (2.0 * a)
    }

    #[test]
    fn a_pendulum_swinging_far() {
        // a rod hinged at one end, let go from the horizontal: the period is 4 sqrt(I / m g d) K(sin 45)
        let (m, l, g) = (2e-9, 100e-6, 9.81);
        let spec = MultibodySpec { bodies: vec![rod("rod", m, l, [0.5 * l, 0.0, 0.0])], joints: vec![JointSpec::Hinge { a: None, b: 0, at: [0.0; 3], axis: [0.0, 1.0, 0.0] }], gravity: [0.0, 0.0, -g], ..Default::default() };
        let mut sys = Multibody::new(&spec).unwrap();
        let period = 4.0 * (m * l * l / 3.0 / (m * g * 0.5 * l)).sqrt() * elliptic_k((PI / 4.0).sin());
        let steps = 2000;
        let dt = period / steps as f64;
        let (k0, p0) = sys.energy();
        let mut lowest = 0.0f64;
        for _ in 0..steps {
            sys.step(dt).unwrap();
            lowest = lowest.min(sys.state.x[0][2]);
        }
        // back where it started, having swung through the bottom and up the other side
        assert!((sys.state.x[0][0] - 0.5 * l).abs() < 1e-6 * l && sys.state.x[0][2].abs() < 1e-5 * l, "{:?}", sys.state.x[0]);
        assert!((lowest + 0.5 * l).abs() < 1e-6 * l);
        let (k1, p1) = sys.energy();
        assert!((k1 + p1 - k0 - p0).abs() < 1e-8 * (m * g * 0.5 * l), "{} {}", k1 + p1, k0 + p0);
        assert!(sys.violation() < 1e-12 * l);
        // a small swing: the period 2 pi sqrt(2 l / 3 g)
        let mut small = spec.clone();
        small.bodies[0].position = [0.5 * l * 0.01f64.sin(), 0.0, -0.5 * l * 0.01f64.cos()];
        small.bodies[0].rotation = [0.0, PI / 2.0 - 0.01, 0.0];
        let mut sys = Multibody::new(&small).unwrap();
        let period = 2.0 * PI * (2.0 * l / (3.0 * g)).sqrt();
        for _ in 0..1000 {
            sys.step(period / 1000.0).unwrap();
        }
        assert!((sys.state.x[0][0] - 0.5 * l * 0.01f64.sin()).abs() < 1e-4 * 0.5 * l * 0.01, "{}", sys.state.x[0][0]);
    }

    #[test]
    fn a_free_body_that_spins() {
        // no forces: the angular momentum stays, and in its own axes the spin of a symmetric body goes
        // round its axis at w3 (I3 - I1) / I1
        let (i1, i3) = (2e-18, 3e-18);
        let (w1, w3) = (300.0, 1000.0);
        let spec = MultibodySpec { bodies: vec![BodySpec { name: "top".into(), mass: 1e-9, inertia: [i1, i1, i3], position: [0.0; 3], rotation: [0.0; 3], velocity: [0.0; 3], angular_velocity: [w1, 0.0, w3] }], ..Default::default() };
        let mut sys = Multibody::new(&spec).unwrap();
        let l0 = sys.angular_momentum();
        let rate = w3 * (i3 - i1) / i1;
        let period = 2.0 * PI / rate;
        let steps = 4000;
        for step in 1..=steps {
            sys.step(period / steps as f64).unwrap();
            if step == steps / 4 {
                // a quarter of the way round: the spin across the axis has turned by a right angle in the body
                let wl = back(&matrix(sys.state.q[0]), sys.state.w[0]);
                assert!(wl[0].abs() < 1e-5 * w1 && (wl[1].abs() - w1).abs() < 1e-6 * w1 && (wl[2] - w3).abs() < 1e-9 * w3, "{wl:?}");
            }
        }
        let wl = back(&matrix(sys.state.q[0]), sys.state.w[0]);
        assert!((wl[0] - w1).abs() < 1e-6 * w1 && wl[1].abs() < 1e-5 * w1, "{wl:?}");
        let l = sys.angular_momentum();
        for k in 0..3 {
            assert!((l[k] - l0[k]).abs() < 1e-8 * (i3 * w3), "{l:?} vs {l0:?}");
        }
    }

    #[test]
    fn a_mass_on_a_rail() {
        // a mass on a rail with a spring: sqrt(k / m) / 2 pi, and it stays on the rail whatever pushes it across
        let (m, k) = (1e-9, 1.0);
        let body = BodySpec { name: "mass".into(), mass: m, inertia: [1e-20; 3], position: [1e-6, 0.0, 0.0], rotation: [0.0; 3], velocity: [0.0; 3], angular_velocity: [0.0; 3] };
        let spec = MultibodySpec {
            bodies: vec![body],
            joints: vec![JointSpec::Slider { a: None, b: 0, at: [0.0; 3], axis: [1.0, 0.0, 0.0] }],
            springs: vec![SpringSpec { a: None, b: 0, at_a: [-10e-6, 0.0, 0.0], at_b: [1e-6, 0.0, 0.0], stiffness: k, damping: 0.0, length: Some(10e-6) }],
            forces: vec![ForceSpec { body: 0, force: [0.0, 1e-7, 2e-7], torque: [0.0; 3], at: None }],
            ..Default::default()
        };
        let mut sys = Multibody::new(&spec).unwrap();
        let period = 2.0 * PI * (m / k).sqrt();
        for step in 1..=1000 {
            sys.step(period / 1000.0).unwrap();
            if step == 500 {
                assert!((sys.state.x[0][0] + 1e-6).abs() < 1e-8 * 1e-6, "{}", sys.state.x[0][0]);
            }
        }
        assert!((sys.state.x[0][0] - 1e-6).abs() < 1e-8 * 1e-6 && sys.state.x[0][1].abs() < 1e-12 && sys.state.x[0][2].abs() < 1e-12, "{:?}", sys.state.x[0]);
        // with a damper the swing dies as exp(-c t / 2 m)
        let mut damped = spec.clone();
        damped.forces.clear();
        damped.springs[0].damping = 0.1 * 2.0 * (k * m).sqrt();
        let mut sys = Multibody::new(&damped).unwrap();
        let slow = period / (1.0f64 - 0.01).sqrt();
        for _ in 0..3000 {
            sys.step(slow / 1000.0).unwrap();
        }
        let want = 1e-6 * (-0.1 * 2.0 * PI * 3.0 / (1.0f64 - 0.01).sqrt()).exp();
        assert!((sys.state.x[0][0] - want).abs() < 1e-6 * 1e-6, "{} vs {want}", sys.state.x[0][0]);
    }

    #[test]
    fn a_crank_a_rod_and_a_piston() {
        // hinges all in one plane and a rail: the piston is at r cos(t) + sqrt(l^2 - r^2 sin^2(t)) for every
        // angle t of the crank. (In space these joints say several things twice.)
        let (r, l) = (10e-6, 30e-6);
        let crank = rod("crank", 1e-9, r, [0.5 * r, 0.0, 0.0]);
        let link = rod("rod", 1e-9, l, [r + 0.5 * l, 0.0, 0.0]);
        let piston = BodySpec { name: "piston".into(), mass: 2e-9, inertia: [1e-19; 3], position: [r + l, 0.0, 0.0], rotation: [0.0; 3], velocity: [0.0; 3], angular_velocity: [0.0; 3] };
        let axis = [0.0, 0.0, 1.0];
        let mut spec = MultibodySpec {
            bodies: vec![crank, link, piston],
            joints: vec![
                JointSpec::Hinge { a: None, b: 0, at: [0.0; 3], axis },
                JointSpec::Hinge { a: Some(0), b: 1, at: [r, 0.0, 0.0], axis },
                JointSpec::Hinge { a: Some(1), b: 2, at: [r + l, 0.0, 0.0], axis },
                JointSpec::Slider { a: None, b: 2, at: [r + l, 0.0, 0.0], axis: [1.0, 0.0, 0.0] },
            ],
            ..Default::default()
        };
        // started with the crank turning, the rest moving as the joints ask
        let spin = 1000.0;
        spec.bodies[0].angular_velocity = [0.0, 0.0, spin];
        spec.bodies[0].velocity = [0.0, 0.5 * r * spin, 0.0];
        spec.bodies[1].angular_velocity = [0.0, 0.0, -spin * r / l];
        spec.bodies[1].velocity = [0.0, 0.5 * r * spin, 0.0];
        let mut sys = Multibody::new(&spec).unwrap();
        let (k0, _) = sys.energy();
        let mut turned = 0.0f64;
        for _ in 0..6000 {
            sys.step(2e-6).unwrap();
            let tip = sys.point(0, [0.5 * r, 0.0, 0.0]).unwrap();
            let angle = tip[1].atan2(tip[0]);
            let want = r * angle.cos() + (l * l - r * r * angle.sin().powi(2)).sqrt();
            assert!((sys.state.x[2][0] - want).abs() < 1e-8 * l, "{} vs {want} at {angle}", sys.state.x[2][0]);
            turned = turned.max(angle.abs());
        }
        // it has gone round, and nothing was lost
        assert!(turned > 3.0 && (sys.energy().0 - k0).abs() < 1e-5 * k0, "{turned} {} vs {k0}", sys.energy().0);
        assert!(sys.violation() < 1e-10 * l && sys.state.x[2][1].abs() < 1e-12 * l);
    }
}
