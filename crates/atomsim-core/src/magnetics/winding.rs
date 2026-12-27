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
    let total=if same && is_translated_array(a) {
        // All pairs with a given axial separation are translations. Keep
        // both quadrature directions, as in the full Neumann sum.
        let count=a.paths.len();
        let group=a.paths[0].len()-1;
        let first=&sa[..group];
        let mut value=count as f64*segment_sum(first,first,radius,true);
        for lag in 1..count {
            let other=&sa[lag*group..(lag+1)*group];
            value+=(count-lag) as f64*(segment_sum(first,other,radius,false)+segment_sum(other,first,radius,false));
        }
        value
    } else {segment_sum(sa,sb,radius,same)};
    total * MU0/(4.*PI)*a.turns as f64*b.turns as f64
}

fn is_translated_array(w:&Winding)->bool {
    if w.paths.len()<2 {return false;}
    let first=&w.paths[0];
    let pitch=sub(w.paths[1][0],first[0]);
    let scale=first.iter().map(|&p|norm(sub(p,first[0]))).fold(norm(pitch),f64::max);
    w.paths.iter().enumerate().all(|(i,path)|{
        let offset=mul(pitch,i as f64);
        path.len()==first.len() && path.iter().zip(first).all(|(&p,&q)|norm(sub(sub(p,q),offset))<=1e-11*scale)
    })
}

fn segment_sum(sa:&[Segment],sb:&[Segment],radius:f64,same:bool)->f64 {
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
    total
}

/// An oriented spanning surface of a closed filament. Its solid angle is
/// the magnetic scalar potential modulo one ampere-turn. Crossing the cut
/// adds the signed linking number to a potential difference.
pub(super) struct Cut { a:V, b:V, c:V, normal:V, min:V, max:V }
impl Cut {
    pub(super) fn surface(w:&Winding)->Option<Vec<Self>> {
        let mut cut=vec![];
        for p in &w.paths {
            if p.first()!=p.last() {return None;}
            let a=p[0];
            for pair in p[1..p.len()-1].windows(2) {
                let (b,c)=(pair[0],pair[1]);
                let normal=cross(sub(b,a),sub(c,a));
                if norm(normal)==0. {continue;}
                cut.push(Self {a,b,c,normal,min:std::array::from_fn(|j|a[j].min(b[j]).min(c[j])),
                              max:std::array::from_fn(|j|a[j].max(b[j]).max(c[j]))});
            }
        }
        Some(cut)
    }
    pub(super) fn angle(&self,p:V)->f64 {
        let [a,b,c]=[self.a,self.b,self.c].map(|q|sub(q,p));
        let (x,y,z)=(norm(a),norm(b),norm(c));
        2.*dot(a,cross(b,c)).atan2(x*y*z+dot(a,b)*z+dot(b,c)*x+dot(c,a)*y)
    }
    pub(super) fn crossing(&self,p:V,q:V)->f64 {
        if (0..3).any(|j|p[j].min(q[j])>self.max[j] || p[j].max(q[j])<self.min[j]) {return 0.;}
        let d=sub(q,p);
        let den=dot(self.normal,d);
        if den==0. {return 0.;}
        let t=dot(self.normal,sub(self.a,p))/den;
        if !(0. ..1.).contains(&t) {return 0.;}
        let u=add(p,mul(d,t));
        for (a,b) in [(self.a,self.b),(self.b,self.c),(self.c,self.a)] {
            if dot(self.normal,cross(sub(b,a),sub(u,a)))<0. {return 0.;}
        }
        den.signum()
    }
}
