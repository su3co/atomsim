//! Free-space demagnetizing tensor between two rectangular cells. The
//! integrated Coulomb Green function is evaluated at the limits of both
//! volumes (Newell, Williams & Dunlop, JGR 98, 9551–9555, 1993).
use super::{V, T, dot};
use std::f64::consts::PI;

fn hyper(a: f64, b: f64, c: f64) -> f64 {
    let d = b.hypot(c);
    if d == 0. { 0. } else { (a/d).asinh() }
}
fn angle(a: f64, b: f64) -> f64 {
    if b == 0. { 0. } else { (a/b).atan() }
}
fn f(x: f64, y: f64, z: f64, r: f64) -> f64 {
    (2.*x*x-y*y-z*z)*r/6. - x*y*z*angle(y*z,x*r)
        + 0.5*y*(z*z-x*x)*hyper(y,x,z) + 0.5*z*(y*y-x*x)*hyper(z,x,y)
}
fn g(x: f64, y: f64, z: f64, r: f64) -> f64 {
    -x*y*r/3. + x*y*z*hyper(z,x,y)
        + y*(3.*z*z-y*y)*hyper(x,y,z)/6. + x*(3.*z*z-x*x)*hyper(y,x,z)/6.
        - z*z*z*angle(x*y,z*r)/6. - z*y*y*angle(x*z,y*r)/2. - z*x*x*angle(y*z,x*r)/2.
}

/// Positive D with H_demag = -D M. The far dipole avoids subtracting
/// nearly equal cubic primitives for a distant or extremely thin cell.
pub(super) fn tensor(offset: V, target: V, source: V) -> T {
    let r2 = dot(offset,offset);
    let size = target.into_iter().chain(source).fold(0.,f64::max);
    if r2 > (40.*size).powi(2) {
        let scale = source.iter().product::<f64>()/(4.*PI*r2*r2.sqrt());
        return std::array::from_fn(|i| std::array::from_fn(|j|
            scale*(f64::from(i==j)-3.*offset[i]*offset[j]/r2)));
    }
    let mut vals = [0.;6];
    let limits = |k: usize| {
        let (a,b) = (target[k]/2.,source[k]/2.);
        [(offset[k]-a-b,1.),(offset[k]+a-b,-1.),(offset[k]-a+b,-1.),(offset[k]+a+b,1.)]
    };
    for (x,sx) in limits(0) { for (y,sy) in limits(1) { for (z,sz) in limits(2) {
        let r = (x*x+y*y+z*z).sqrt();
        let w = -sx*sy*sz;
        for (v, term) in vals.iter_mut().zip([f(x,y,z,r),f(y,z,x,r),f(z,x,y,r),
                                               g(x,y,z,r),g(x,z,y,r),g(y,z,x,r)]) {
            *v += w*term;
        }
    }}}
    let [xx,yy,zz,xy,xz,yz] = vals.map(|v| v/(4.*PI*target.iter().product::<f64>()));
    [[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]]
}
