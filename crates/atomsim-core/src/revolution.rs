//! Isotropic elasticity of a solid of revolution for one Fourier harmonic.
//! Q2 sections run along a meridian (three nodes through the thickness).
use anyhow::{ensure, Result};
use std::f64::consts::PI;
use crate::{eigen, linsolve::Direct, sparse::Csr};

const GAUSS: [(f64, f64); 3] = [(-0.7745966692414834, 5./9.), (0., 8./9.), (0.7745966692414834, 5./9.)];

fn quadratic(x: f64) -> ([f64; 3], [f64; 3]) {
    ([0.5*x*(x-1.), 1.-x*x, 0.5*x*(x+1.)], [x-0.5, -2.*x, x+0.5])
}

struct Point {
    shape: [f64; 9],
    strain: [[f64; 6]; 27],
    volume: f64,
    orientation: f64,
}

fn sample(nodes: &[[f64; 2]], x: f64, y: f64, harmonic: f64) -> Result<Point> {
    let (nx, dx) = quadratic(x);
    let (ny, dy) = quadratic(y);
    let mut shape = [0.; 9];
    let mut jac = [[0.; 2]; 2];
    let mut radius = 0.;
    for i in 0..9 {
        let (a,b) = (i/3, i%3);
        shape[i] = nx[a]*ny[b];
        radius += shape[i]*nodes[i][0];
        for j in 0..2 {
            jac[0][j] += dx[a]*ny[b]*nodes[i][j];
            jac[1][j] += nx[a]*dy[b]*nodes[i][j];
        }
    }
    let [[rx,zx],[ry,zy]] = jac;
    let det = rx*zy-ry*zx;
    ensure!(det.is_finite() && det != 0. && radius > 0., "degenerate meridional section");
    let mut strain = [[0.; 6]; 27];
    for i in 0..9 {
        let (sx,sy) = (dx[i/3]*ny[i%3], nx[i/3]*dy[i%3]);
        let (dr,dz) = ((zy*sx-zx*sy)/det, (rx*sy-ry*sx)/det);
        let h = shape[i]/radius;
        strain[3*i]   = [dr, h, 0., -harmonic*h, 0., dz];
        strain[3*i+1] = [0., harmonic*h, 0., dr-h, dz, 0.];
        strain[3*i+2] = [0., 0., dz, 0., -harmonic*h, dr];
    }
    Ok(Point {shape, strain, volume: PI*radius*det.abs(), orientation: det.signum()})
}

fn stress(b: &[f64; 6], lame: f64, shear: f64) -> [f64; 6] {
    let bulk = lame*(b[0]+b[1]+b[2]);
    [bulk+2.*shear*b[0], bulk+2.*shear*b[1], bulk+2.*shear*b[2], shear*b[3], shear*b[4], shear*b[5]]
}

/// Lowest harmonic pair. Return its centre frequency in Hz, signed pattern
/// angle per body angle and first-order half-split in Hz per fractional
/// thickness perturbation cos(2 n phi). The thickness coordinate is affine.
pub fn harmonic(points: &[[f64; 2]], fixed: &[usize], n: usize, young: f64, poisson: f64, density: f64) -> Result<[f64; 3]> {
    ensure!(points.len() >= 9 && points.len()%6 == 3, "expected three nodes at each of 2e+1 meridian stations");
    ensure!(n >= 2 && young.is_finite() && density.is_finite() && young > 0. && density > 0. && poisson > -1. && poisson < 0.5, "invalid harmonic or isotropic material");
    let mut constrained = vec![false; points.len()];
    for &i in fixed { ensure!(i < points.len(), "fixed node outside mesh"); constrained[i] = true; }
    for (i, p) in points.iter().enumerate() {
        ensure!(p[0].is_finite() && p[0]>=0. && p[1].is_finite(), "invalid meridian coordinate");
        if p[0]==0. { constrained[i] = true; } // regularity for n >= 2
    }
    let mut size = 0;
    let mut index = vec![None; 3*points.len()];
    for (i, v) in index.iter_mut().enumerate() {
        if !constrained[i/3] { *v = Some(size); size += 1; }
    }
    ensure!(size > 0, "all displacements are fixed");
    let shear = young/(2.*(1.+poisson));
    let lame = 2.*shear*poisson/(1.-2.*poisson);
    let (mut row, mut col, mut stiff, mut mass) = (vec![],vec![],vec![],vec![]);
    let mut orientation = 0.;
    for start in (0..points.len()-3).step_by(6) {
        let mut ke = [[0.;27];27];
        let mut me = [[0.;9];9];
        for (x,wx) in GAUSS { for (y,wy) in GAUSS {
            let q = sample(&points[start..],x,y,n as f64)?;
            ensure!(orientation==0. || q.orientation==orientation, "folded meridional mesh");
            orientation = q.orientation;
            let dv = wx*wy*q.volume;
            for i in 0..27 {
                let s = stress(&q.strain[i],lame,shear);
                for j in 0..27 { ke[i][j] += dv*crate::sparse::dot(&s,&q.strain[j]); }
            }
            for i in 0..9 { for j in 0..9 { me[i][j] += density*dv*q.shape[i]*q.shape[j]; } }
        }}
        for i in 0..27 { for j in 0..27 {
            if let (Some(a),Some(b)) = (index[3*start+i],index[3*start+j]) {
                row.push(a); col.push(b); stiff.push(ke[i][j]);
                mass.push(if i%3==j%3 {me[i/3][j/3]} else {0.});
            }
        }}
    }
    let k = Csr::from_triplets(size,size,&row,&col,&stiff);
    let m = Csr::from_triplets(size,size,&row,&col,&mass);
    let factor = Direct::cholesky(&k)?;
    let eig = eigen::lanczos(size,0.,&mut |b| factor.solve(b),&mut |u| m.matvec(u),&eigen::EigOptions {nev:1,..Default::default()})?;
    ensure!(eig.converged && eig.values[0]>0., "harmonic mode failed to converge");
    let lambda = eig.values[0];
    let v: Vec<_> = index.iter().map(|i| i.map_or(0.,|j| eig.vectors[0][j])).collect();
    // Coriolis overlap with the quadrature mode, normalized to unit modal mass.
    let mut radial = vec![0.;size];
    let mut tangent = vec![0.;size];
    for i in 0..points.len() { if let Some(j) = index[3*i] {
        radial[j] = v[3*i]; tangent[j] = v[3*i+1];
    }}
    let gain = 2.*crate::sparse::dot(&radial,&m.matvec(&tangent))/n as f64;
    // Free-surface shape derivative of K-lambda M. For the two waves the
    // integrals of cos(2n phi) times cos² or sin² are opposite (+/- pi/2).
    let mut shift = 0.;
    for start in (0..points.len()-3).step_by(6) {
        for (x,wx) in GAUSS { for face in [-1.,1.] {
            let q = sample(&points[start..],x,face,n as f64)?;
            let mut b = [0.;6];
            let mut u = [0.;3];
            for i in 0..27 {
                let a = v[3*start+i];
                for j in 0..6 { b[j] += a*q.strain[i][j]; }
                u[i%3] += a*q.shape[i/3];
            }
            let s = stress(&b,lame,shear);
            let elastic = (0..6).map(|i| if i==3 || i==4 {-s[i]*b[i]} else {s[i]*b[i]}).sum::<f64>();
            let inertia = density*(u[0]*u[0]-u[1]*u[1]+u[2]*u[2]);
            shift += wx*q.volume*(elastic-lambda*inertia)/2.;
        }}
    }
    let hz = lambda.sqrt()/(2.*PI);
    Ok([hz,gain,hz*shift/(2.*lambda)])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn free_ring_lag_and_shape_derivative() {
        // Ma et al. (2021), doi:10.3390/mi12121483, Eq. 2.
        // Euler-Bernoulli ring: K varies as t^3, M as t. For a cos(2n phi)
        // error the cos and sin quadratures split in opposite directions.
        let mut nodes = vec![];
        for i in 0..5 { for j in [-1.,0.,1.] {
            nodes.push([0.01+j*5e-5, i as f64*7.5e-5]);
        }}
        let [f,g,shift] = harmonic(&nodes,&[],2,70e9,0.2,2200.).unwrap();
        assert!((g+0.4).abs()<0.001);
        // Half-split/f = [3 - (1-1/n²)/(1+1/n²)]/4 = 0.6 for n=2.
        assert!((shift/f-0.6).abs()<0.015, "half split {}",shift/f);
    }
}
