//! Ray acoustics: sound as rays through the fluids of the model, for spaces
//! many wavelengths across, where the wave equation on a grid is out of
//! reach. A ray runs straight through a fluid at its speed of sound, or
//! along the curve that a speed rising in some direction bends it into (the
//! ray equations, integrated with the fourth-order Runge-Kutta rule); it is
//! refracted at a face between two fluids (Snell's law) and reflected by
//! everything that is not a fluid, and beyond the critical angle. Receivers
//! collect the rays that pass them: arrival times and the sound intensity.

use crate::model::Model;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Where rays start.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RaySource {
    pub origin: [f64; 3],
    /// Explicit directions (need not be normalised).
    #[serde(default)]
    pub directions: Vec<[f64; 3]>,
    /// Without directions: this many rays spread evenly over the sphere, or
    /// over the cone `axis`, `half_angle` (degrees).
    #[serde(default)]
    pub count: usize,
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
    #[serde(default)]
    pub half_angle: Option<f64>,
}

/// A sphere that records the rays passing through it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Receiver {
    pub center: [f64; 3],
    pub radius: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RayOptions {
    /// Rays are followed for this long (s).
    pub max_time: f64,
    /// Fraction of the power a wall takes at each reflection.
    #[serde(default)]
    pub absorption: f64,
    /// The speed of sound of every fluid is multiplied by
    /// `1 + gradient . (x - corner)`, `corner` being the low corner of the
    /// grid: a speed that rises with height or depth (1/m).
    #[serde(default)]
    pub speed_gradient: Option<[f64; 3]>,
    /// Rays are dropped when their power has fallen below this fraction.
    #[serde(default)]
    pub min_power: f64,
}

#[derive(Clone, Debug)]
pub struct Ray {
    /// Where the ray starts, turns and ends.
    pub points: Vec<[f64; 3]>,
    /// The time at each of them (s).
    pub times: Vec<f64>,
    /// Fraction of its power left at the end.
    pub power: f64,
    /// Number of reflections.
    pub reflections: usize,
}

/// A ray passing a receiver.
#[derive(Clone, Debug)]
pub struct Arrival {
    pub receiver: usize,
    pub ray: usize,
    /// Time of the closest approach to the centre of the receiver (s).
    pub time: f64,
    /// Fraction of the ray's power it still carries.
    pub power: f64,
}

/// Evenly spread unit vectors: all directions, or those within
/// `half_angle` (rad) of `axis`. Each stands for the same solid angle.
pub fn directions(count: usize, axis: Option<[f64; 3]>, half_angle: Option<f64>) -> Vec<[f64; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let lowest = half_angle.map_or(-1.0, |a| a.cos());
    // a frame with its third axis along `axis`
    let w = axis.map_or([0.0, 0.0, 1.0], |a| {
        let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        [a[0] / n, a[1] / n, a[2] / n]
    });
    let helper = if w[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let u = cross(helper, w);
    let un = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    let u = [u[0] / un, u[1] / un, u[2] / un];
    let v = cross(w, u);
    (0..count)
        .map(|i| {
            // equal steps of the cosine: equal solid angles
            let c = 1.0 - (1.0 - lowest) * (i as f64 + 0.5) / count as f64;
            let s = (1.0 - c * c).max(0.0).sqrt();
            let (sp, cp) = (golden * i as f64).sin_cos();
            [s * cp * u[0] + s * sp * v[0] + c * w[0], s * cp * u[1] + s * sp * v[1] + c * w[1], s * cp * u[2] + s * sp * v[2] + c * w[2]]
        })
        .collect()
}

/// The solid angle (sr) that the rays of a source share.
pub fn solid_angle(half_angle: Option<f64>) -> f64 {
    2.0 * std::f64::consts::PI * (1.0 - half_angle.map_or(-1.0, |a| a.cos()))
}

/// Follow rays from `origin` along `dirs` through the model. Returns the
/// rays and the arrivals at the receivers.
pub fn trace(model: &Model, origin: [f64; 3], dirs: &[[f64; 3]], receivers: &[Receiver], opt: &RayOptions) -> Result<(Vec<Ray>, Vec<Arrival>)> {
    if !(opt.max_time > 0.0) {
        bail!("rays need a positive max_time");
    }
    let g = &model.grid;
    let lines = [g.axis(0), g.axis(1), g.axis(2)];
    let ne = g.ne();
    let corner = g.min();
    let gradient = opt.speed_gradient.filter(|gr| gr.iter().any(|v| *v != 0.0));
    if let Some(gr) = gradient {
        // the speed must stay positive over the whole grid
        let far = g.max();
        if (0..8).any(|q| 1.0 + (0..3).map(|a| gr[a] * if (q >> a) & 1 == 1 { far[a] - corner[a] } else { 0.0 }).sum::<f64>() <= 0.0) {
            bail!("the speed gradient makes the speed of sound zero or negative within the grid");
        }
    }
    // speed of sound (at the point `at`, with a gradient) and density of a cell, if it is a fluid
    let speed_at = |idx: [usize; 3], at: &[f64; 3]| -> Option<(f64, f64)> {
        let e = g.elem(idx[0], idx[1], idx[2]);
        let m = model.material(e).filter(|m| m.is_fluid())?;
        let mut c = m.sound_speed.unwrap();
        if let Some(gr) = gradient {
            c *= 1.0 + gr[0] * (at[0] - corner[0]) + gr[1] * (at[1] - corner[1]) + gr[2] * (at[2] - corner[2]);
        }
        Some((c, m.density))
    };
    let mut start = [0usize; 3];
    for a in 0..3 {
        if origin[a] < lines[a][0] || origin[a] > lines[a][ne[a]] {
            bail!("the ray source at {origin:?} lies outside the grid");
        }
        start[a] = lines[a].partition_point(|v| *v <= origin[a]).clamp(1, ne[a]) - 1;
    }
    if speed_at(start, &origin).is_none() {
        bail!("the ray source at {origin:?} is not in a fluid");
    }
    let mut rays = vec![];
    let mut arrivals = vec![];
    for (r, d0) in dirs.iter().enumerate() {
        let n = (d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2]).sqrt();
        if !(n > 0.0) {
            bail!("a ray needs a direction");
        }
        let mut d = [d0[0] / n, d0[1] / n, d0[2] / n];
        let (mut p, mut idx, mut time, mut power, mut reflections) = (origin, start, 0.0, 1.0, 0usize);
        let mut ray = Ray { points: vec![origin], times: vec![0.0], power: 1.0, reflections: 0 };
        let mut within = vec![false; receivers.len()];
        for _ in 0..50_000_000usize {
            let e = g.elem(idx[0], idx[1], idx[2]);
            let (base, rho) = {
                let m = model.material(e).unwrap();
                (m.sound_speed.unwrap(), m.density)
            };
            let lo = [lines[0][idx[0]], lines[1][idx[1]], lines[2][idx[2]]];
            let hi = [lines[0][idx[0] + 1], lines[1][idx[1] + 1], lines[2][idx[2] + 1]];
            // the nearest face along the tangent of the ray
            let (mut axis, mut len) = (3, f64::INFINITY);
            for a in 0..3 {
                let t = if d[a] > 0.0 { (hi[a] - p[a]) / d[a] } else if d[a] < 0.0 { (lo[a] - p[a]) / d[a] } else { f64::INFINITY };
                if t < len {
                    (axis, len) = (a, t.max(0.0));
                }
            }
            let c = speed_at(idx, &p).unwrap().0;
            // the end of this stretch: position, direction, time taken, and the face reached (if any)
            let (pn, dn, dt, mut reached) = match gradient {
                None => ([p[0] + len * d[0], p[1] + len * d[1], p[2] + len * d[2]], d, len / c, if axis < 3 { Some(axis) } else { None }),
                Some(gr) => {
                    // the speed and its gradient in this cell
                    let field = |x: &[f64; 3]| -> (f64, [f64; 3]) { (base * (1.0 + gr[0] * (x[0] - corner[0]) + gr[1] * (x[1] - corner[1]) + gr[2] * (x[2] - corner[2])), [base * gr[0], base * gr[1], base * gr[2]]) };
                    // d(position)/ds = direction, d(direction)/ds = -(grad c - (grad c . direction) direction) / c, d(time)/ds = 1 / c
                    let rate = |x: &[f64; 3], t: &[f64; 3]| -> ([f64; 3], [f64; 3], f64) {
                        let (cc, gc) = field(x);
                        let along = gc[0] * t[0] + gc[1] * t[1] + gc[2] * t[2];
                        (*t, [-(gc[0] - along * t[0]) / cc, -(gc[1] - along * t[1]) / cc, -(gc[2] - along * t[2]) / cc], 1.0 / cc)
                    };
                    let step = |length: f64| -> ([f64; 3], [f64; 3], f64) {
                        let add = |a: &[f64; 3], b: &[f64; 3], f: f64| [a[0] + f * b[0], a[1] + f * b[1], a[2] + f * b[2]];
                        let k1 = rate(&p, &d);
                        let k2 = rate(&add(&p, &k1.0, 0.5 * length), &add(&d, &k1.1, 0.5 * length));
                        let k3 = rate(&add(&p, &k2.0, 0.5 * length), &add(&d, &k2.1, 0.5 * length));
                        let k4 = rate(&add(&p, &k3.0, length), &add(&d, &k3.1, length));
                        let mut x = p;
                        let mut t = d;
                        for a in 0..3 {
                            x[a] += length / 6.0 * (k1.0[a] + 2.0 * k2.0[a] + 2.0 * k3.0[a] + k4.0[a]);
                            t[a] += length / 6.0 * (k1.1[a] + 2.0 * k2.1[a] + 2.0 * k3.1[a] + k4.1[a]);
                        }
                        let n = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
                        (x, [t[0] / n, t[1] / n, t[2] / n], length / 6.0 * (k1.2 + 2.0 * k2.2 + 2.0 * k3.2 + k4.2))
                    };
                    // a stretch short against the radius of the ray's curve, and no further than the face
                    let bend = (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]).sqrt() * base / c;
                    let size = (hi[0] - lo[0]).min(hi[1] - lo[1]).min(hi[2] - lo[2]);
                    let mut length = (0.005 / bend).min(len * (1.0 + 1e-9) + 1e-9 * size);
                    let out_of = |x: &[f64; 3]| (0..3).find(|a| x[*a] < lo[*a] || x[*a] > hi[*a]);
                    let (mut x, mut t, mut took) = step(length);
                    let mut face = out_of(&x);
                    if face.is_some() {
                        // the longest stretch that stays in the cell ends on its face
                        let (mut inside, mut outside) = (0.0, length);
                        for _ in 0..60 {
                            let mid = 0.5 * (inside + outside);
                            match out_of(&step(mid).0) {
                                Some(a) => {
                                    outside = mid;
                                    face = Some(a);
                                }
                                None => inside = mid,
                            }
                        }
                        length = inside;
                        (x, t, took) = step(length);
                        // on the face exactly
                        let a = face.unwrap();
                        x[a] = if (x[a] - lo[a]).abs() < (x[a] - hi[a]).abs() { lo[a] } else { hi[a] };
                    }
                    (x, t, took, face)
                }
            };
            let last = time + dt >= opt.max_time;
            let chord = [pn[0] - p[0], pn[1] - p[1], pn[2] - p[2]];
            let run = (chord[0] * chord[0] + chord[1] * chord[1] + chord[2] * chord[2]).sqrt();
            // the part of the stretch within the time left
            let part = if last && dt > 0.0 { ((opt.max_time - time) / dt).clamp(0.0, 1.0) } else { 1.0 };
            let u = if run > 0.0 { [chord[0] / run, chord[1] / run, chord[2] / run] } else { d };
            // receivers on this stretch
            for (i, rc) in receivers.iter().enumerate() {
                let to = [rc.center[0] - p[0], rc.center[1] - p[1], rc.center[2] - p[2]];
                let ahead = to[0] * u[0] + to[1] * u[1] + to[2] * u[2];
                let along = ahead.clamp(0.0, run * part);
                let miss = ((to[0] - along * u[0]).powi(2) + (to[1] - along * u[1]).powi(2) + (to[2] - along * u[2]).powi(2)).sqrt();
                let hit = miss <= rc.radius;
                if hit && !within[i] {
                    // the closest approach, as if the ray went straight on from here
                    arrivals.push(Arrival { receiver: i, ray: r, time: time + ahead.max(0.0) / c, power });
                }
                within[i] = hit;
            }
            for a in 0..3 {
                p[a] += part * chord[a];
            }
            time += part * dt;
            if last {
                break;
            }
            d = dn;
            if gradient.is_some() {
                ray.points.push(p);
                ray.times.push(time);
            }
            let Some(axis) = reached.take() else {
                if gradient.is_some() {
                    continue;
                }
                break;
            };
            // what lies across the face
            let beyond = if d[axis] > 0.0 { idx[axis] + 1 < ne[axis] } else { idx[axis] > 0 };
            if !beyond {
                // the ray leaves the grid
                break;
            }
            let mut next = idx;
            next[axis] = if d[axis] > 0.0 { idx[axis] + 1 } else { idx[axis] - 1 };
            let c = speed_at(idx, &p).unwrap().0;
            match speed_at(next, &p) {
                None => {
                    d[axis] = -d[axis];
                    power *= 1.0 - opt.absorption;
                    reflections += 1;
                    ray.points.push(p);
                    ray.times.push(time);
                }
                Some((c2, rho2)) => {
                    if c2 == c && rho2 == rho {
                        idx = next;
                        continue;
                    }
                    let ratio = c2 / c;
                    let sin2 = (1.0 - d[axis] * d[axis]) * ratio * ratio;
                    if sin2 >= 1.0 {
                        // beyond the critical angle
                        d[axis] = -d[axis];
                        reflections += 1;
                    } else {
                        let (cos1, cos2) = (d[axis].abs(), (1.0 - sin2).sqrt());
                        // power through a face between two fluids
                        let (z1, z2) = (rho * c, rho2 * c2);
                        power *= 4.0 * z1 * z2 * cos1 * cos2 / (z2 * cos1 + z1 * cos2).powi(2);
                        for a in 0..3 {
                            if a != axis {
                                d[a] *= ratio;
                            }
                        }
                        d[axis] = d[axis].signum() * cos2;
                        idx = next;
                    }
                    ray.points.push(p);
                    ray.times.push(time);
                }
            }
            if power < opt.min_power {
                break;
            }
        }
        if ray.points.last() != Some(&p) {
            ray.points.push(p);
            ray.times.push(time);
        }
        ray.power = power;
        ray.reflections = reflections;
        rays.push(ray);
    }
    Ok((rays, arrivals))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Shape;
    use crate::material::library;
    use crate::model::{Body, CellSize, GridSpec, ModelSpec};
    use std::collections::BTreeMap;

    fn room(size: [f64; 3], cell: [f64; 3]) -> Model {
        let mut materials = BTreeMap::new();
        materials.insert("air".to_string(), library("air").unwrap());
        Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: size, cell: CellSize::PerAxis(cell), snap: true }, materials, bodies: vec![Body { shape: Shape::Box { min: [0.0; 3], max: size }, material: "air".into() }], min_fill: 1e-3, temperature: None }).unwrap()
    }

    #[test]
    fn a_ray_bends_in_a_speed_that_rises_with_height() {
        // c = c0 (1 + g z): a ray started at the angle a above the horizontal follows a circle, comes back
        // to its height after the range 2 c tan(a) / (c0 g) and the time ln((1 + sin a) / (1 - sin a)) / (c0 g)
        let (c0, g) = (343.2, 0.02);
        let angle = 0.3f64;
        let z0 = 5.0;
        let c_start = c0 * (1.0 + g * z0);
        let range = 2.0 * c_start * angle.tan() / (c0 * g);
        let time = ((1.0 + angle.sin()) / (1.0 - angle.sin())).ln() / (c0 * g);
        let model = room([1.2 * range, 1.0, 12.0], [0.3 * range, 1.0, 3.0]);
        let opt = RayOptions { max_time: 1.5 * time, speed_gradient: Some([0.0, 0.0, g]), ..Default::default() };
        let (rays, _) = trace(&model, [0.0, 0.5, z0 + 0.005], &[[angle.cos(), 0.0, angle.sin()]], &[], &opt).unwrap();
        let ray = &rays[0];
        // where the ray comes down through its starting height
        let back = (1..ray.points.len()).find(|i| ray.points[*i][2] <= z0 + 0.005 && ray.points[*i - 1][2] > z0 + 0.005 && ray.points[*i][0] > 0.1 * range).unwrap();
        assert!((ray.points[back][0] - range).abs() < 5e-3 * range, "{} vs {range}", ray.points[back][0]);
        assert!((ray.times[back] - time).abs() < 5e-3 * time, "{} vs {time}", ray.times[back]);
        // the top of the circle: where the speed is c / cos(a)
        let top = ray.points.iter().map(|p| p[2]).fold(0.0f64, f64::max);
        let want = ((1.0 + g * z0) / angle.cos() - 1.0) / g;
        assert!((top - want).abs() < 0.02, "{top} vs {want}");
    }

    #[test]
    fn echoes_and_intensity_in_a_room() {
        // a source and a receiver above a floor (the low face of the grid lets rays out, so the floor is a slab)
        let mut materials = BTreeMap::new();
        materials.insert("air".to_string(), library("air").unwrap());
        materials.insert("floor".to_string(), library("sio2").unwrap());
        let size = [40.0, 40.0, 21.0];
        let bodies = vec![Body { shape: Shape::Box { min: [0.0; 3], max: size }, material: "air".into() }, Body { shape: Shape::Box { min: [0.0; 3], max: [40.0, 40.0, 1.0] }, material: "floor".into() }];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: size, cell: CellSize::PerAxis([40.0, 40.0, 1.0]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let (src, rec) = ([15.0, 20.0, 4.0], [25.0, 20.0, 6.0]);
        let dirs = directions(200_000, None, None);
        let radius = 0.5;
        let opt = RayOptions { max_time: 0.2, absorption: 0.3, ..Default::default() };
        let (_, arrivals) = trace(&model, src, &dirs, &[Receiver { center: rec, radius }], &opt).unwrap();
        // the direct sound and the echo of the floor (the image of the source lies 3 m under it)
        let direct = (100.0f64 + 4.0).sqrt();
        let echo = (100.0f64 + 64.0).sqrt();
        let (mut n_direct, mut n_echo) = (0.0, 0.0);
        for a in &arrivals {
            if (a.time - direct / 343.2).abs() < 1e-4 {
                n_direct += a.power;
            } else {
                assert!((a.time - echo / 343.2).abs() < 1e-4, "an arrival at {} s", a.time);
                n_echo += a.power;
            }
        }
        // intensity per watt of the source: 1 / (4 pi r^2), the echo with the 70 % the floor gives back
        let per_ray = 1.0 / dirs.len() as f64 / (std::f64::consts::PI * radius * radius);
        let want = 1.0 / (4.0 * std::f64::consts::PI * direct * direct);
        assert!((n_direct * per_ray - want).abs() < 0.05 * want, "{} vs {want}", n_direct * per_ray);
        let want = 0.7 / (4.0 * std::f64::consts::PI * echo * echo);
        assert!((n_echo * per_ray - want).abs() < 0.08 * want, "{} vs {want}", n_echo * per_ray);
    }

    #[test]
    fn refraction_between_two_fluids() {
        // air above water: a ray from the air at 10 degrees from the normal goes on at asin(sin(10) c_w / c_a), with
        // a thousandth of its power (the impedances differ 3500 times); beyond 13.4 degrees it is turned back whole
        let mut materials = BTreeMap::new();
        materials.insert("air".to_string(), library("air").unwrap());
        materials.insert("water".to_string(), library("water").unwrap());
        let bodies = vec![Body { shape: Shape::Box { min: [0.0; 3], max: [10.0, 1.0, 1.0] }, material: "water".into() }, Body { shape: Shape::Box { min: [0.0, 0.0, 1.0], max: [10.0, 1.0, 2.0] }, material: "air".into() }];
        let model = Model::build(&ModelSpec { grid: GridSpec::Auto { min: [0.0; 3], max: [10.0, 1.0, 2.0], cell: CellSize::PerAxis([10.0, 1.0, 1.0]), snap: true }, materials, bodies, min_fill: 1e-3, temperature: None }).unwrap();
        let a = 10f64.to_radians();
        let opt = RayOptions { max_time: 1.0, ..Default::default() };
        let (rays, _) = trace(&model, [1.0, 0.5, 1.5], &[[a.sin(), 0.0, -a.cos()]], &[], &opt).unwrap();
        let p = &rays[0].points;
        let inside = ((p[2][0] - p[1][0]) / (p[1][2] - p[2][2])).atan();
        let want = (a.sin() * 1481.0 / 343.2).asin();
        assert!((inside - want).abs() < 1e-9, "{inside} vs {want}");
        let (z1, z2) = (1.204 * 343.2, 998.0 * 1481.0);
        let t = 4.0 * z1 * z2 * a.cos() * want.cos() / (z2 * a.cos() + z1 * want.cos()).powi(2);
        assert!((rays[0].power - t).abs() < 1e-12 && t < 2e-3);
        let b = 20f64.to_radians();
        let (rays, _) = trace(&model, [1.0, 0.5, 1.5], &[[b.sin(), 0.0, -b.cos()]], &[], &opt).unwrap();
        assert!(rays[0].reflections == 1 && rays[0].power == 1.0 && rays[0].points[2][2] > 1.5, "{:?}", rays[0]);
        // from the water every ray gets out, bent towards the normal
        let (rays, _) = trace(&model, [1.0, 0.5, 0.5], &[[b.sin(), 0.0, b.cos()]], &[], &opt).unwrap();
        let p = &rays[0].points;
        assert!((((p[2][0] - p[1][0]) / (p[2][2] - p[1][2])).atan() - (b.sin() * 343.2 / 1481.0).asin()).abs() < 1e-9 && rays[0].reflections == 0);
    }
}

/// Mean band radiance in an axisymmetric circular field of view. The source
/// profile is given against the tangent height above a spherical surface, in
/// the same length unit as the radius. Angles (radians) are relative to nadir.
/// Below the first height the profile holds its Earth-facing value. Above the
/// last height and for outward-pointing rays the scene is dark.
pub fn limb_radiance(radius: f64, altitude: f64, cant: f64, half_angle: f64, heights: &[f64], radiance: &[f64]) -> anyhow::Result<f64> {
    anyhow::ensure!(radius.is_finite() && radius>0. && altitude.is_finite() && altitude>0. && cant.is_finite() &&
                    (0.0..=std::f64::consts::FRAC_PI_2).contains(&half_angle), "invalid spherical view geometry");
    anyhow::ensure!(heights.len()>=2 && heights.len()==radiance.len() && heights.iter().all(|h| h.is_finite()) &&
                    heights.windows(2).all(|h| h[0]<h[1]) && radiance.iter().all(|r| r.is_finite() && *r>=0.),
                    "give increasing heights and nonnegative band radiances");
    let (s,c) = cant.sin_cos();
    let mut sum = 0.;
    // Midpoints are equally spaced in cos(theta) and phi, hence solid angle.
    for i in 0..16 {
        let mu = 1.-(i as f64+0.5)/16.*(1.-half_angle.cos());
        let transverse = (1.-mu*mu).sqrt();
        for j in 0..48 {
            let phi = std::f64::consts::TAU*(j as f64+0.5)/48.;
            let direction = c*mu+s*transverse*phi.cos();
            if direction<=0. { continue; }
            let h = (radius+altitude)*(1.-direction*direction).max(0.).sqrt()-radius;
            let k = heights.partition_point(|v| *v<h);
            sum += if k==0 { radiance[0] } else if k==heights.len() { 0. } else {
                let t = (h-heights[k-1])/(heights[k]-heights[k-1]);
                radiance[k-1]+t*(radiance[k]-radiance[k-1])
            };
        }
    }
    Ok(sum/(16.*48.))
}

#[cfg(test)]
mod limb_tests {
    use super::*;
    #[test]
    fn pencil_view_interpolates_and_outward_view_is_dark() {
        let (r,h) = (6371.,600.);
        let angle = f64::asin((r+25.)/(r+h));
        let profile = [1.,0.];
        assert!((limb_radiance(r,h,angle,0.,&[20.,40.],&profile).unwrap()-0.75).abs()<1e-9);
        assert_eq!(limb_radiance(r,h,std::f64::consts::PI-angle,0.,&[20.,40.],&profile).unwrap(),0.);
    }
}
