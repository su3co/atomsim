//! Oriented filament paths. Each straight segment has an analytic vector
//! potential and Biot–Savart field, with a finite wire radius for self flux.
use super::{V, add, sub, mul, dot, cross, norm, MU0};
use anyhow::{Result, ensure};
use serde::{Deserialize,Serialize};
use std::f64::consts::PI;

#[derive(Clone,Debug,Deserialize,Serialize)]
pub struct Winding {
    pub paths: Vec<Vec<V>>,
    pub wire_radius: f64,
    #[serde(default)]
    pub current: f64,
    #[serde(default="one")]
    pub turns: usize,
}
fn one() -> usize { 1 }

pub(super) struct Segment { a: V, dir: V, length: f64 }
impl Winding {
    pub(super) fn segments(&self) -> Result<Vec<Segment>> {
        ensure!(self.turns>0 && self.wire_radius>0. && !self.paths.is_empty(), "winding needs turns, paths and positive wire radius");
        let mut segments = vec![];
        for p in &self.paths {
            ensure!(p.len() >= 2, "each current path needs at least two points");
            for w in p.windows(2) {
                let dl = sub(w[1],w[0]);
                let length = norm(dl);
                ensure!(length>0., "zero length wire segment");
                segments.push(Segment { a:w[0], dir:mul(dl,1./length), length });
            }
        }
        Ok(segments)
    }
    pub(super) fn area(&self) -> V {
        self.paths.iter().flat_map(|p| p.windows(2)).map(|w| mul(cross(w[0],w[1]),0.5*self.turns as f64)).fold([0.;3],add)
    }
}
/// Per ampere, exterior to a round wire. Inside use a uniform-current
/// continuation of its transverse factor to avoid a filament singularity.
pub(super) fn field(w: &Winding, segments: &[Segment], p: V) -> V {
    let mut h = [0.;3];
    for s in segments {
        let d = sub(p,s.a);
        let z = dot(d,s.dir);
        let q = sub(d,mul(s.dir,z));
        let q2 = dot(q,q).max(w.wire_radius.powi(2));
        let end = z-s.length;
        let weight = (z/(z*z+q2).sqrt()-end/(end*end+q2).sqrt())/q2;
        h = add(h,mul(cross(s.dir,q),weight));
    }
    mul(h,w.turns as f64/(4.*PI))
}
// Integrate the analytic segment potential along the receiving wire.
// The geometric mean distance of a solid round wire is a exp(-1/4).
pub(super) fn inductance(a: &Winding, sa: &[Segment], b: &Winding, sb: &[Segment], same: bool) -> f64 {
    let radius = if same { a.wire_radius*(-0.25_f64).exp() } else { 0. };
    let mut total = 0.;
    for s in sa {
        for t in sb {
            let projection = dot(s.dir,t.dir);
            if projection.abs()<1e-15 { continue; }
            if same && std::ptr::eq(s,t) {
                total += 2.*(s.length*(s.length/radius).asinh()-s.length.hypot(radius)+radius);
                continue;
            }
            for (x,weight) in [(0.0694318442029737,0.173927422568727),(0.330009478207572,0.326072577431273),
                               (0.669990521792428,0.326072577431273),(0.930568155797026,0.173927422568727)] {
                let d = sub(add(s.a,mul(s.dir,x*s.length)),t.a);
                let z = dot(d,t.dir);
                let r = norm(sub(d,mul(t.dir,z))).hypot(radius);
                let integral = if z<0. || z>t.length {
                    // Equivalent logarithm stays finite on collinear extensions.
                    let sum = z.hypot(r)+(z-t.length).hypot(r);
                    (2.*t.length/(sum-t.length)).ln_1p()
                } else { (z/r).asinh()+((t.length-z)/r).asinh() };
                total += projection*s.length*weight*integral;
            }
        }
    }
    total * MU0/(4.*PI)*a.turns as f64*b.turns as f64
}
