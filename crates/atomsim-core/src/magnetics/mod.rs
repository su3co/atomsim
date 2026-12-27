//! Magnetostatic fields and winding responses. The general solver uses a
//! nodal scalar potential on fitted material interfaces with a graded air
//! exterior. Compact blocks and small permanent-magnet models can instead
//! use the free-space volume interaction of uniformly magnetized bricks.
pub(crate) mod checks;
mod kernel;
mod potential;
mod material;
pub mod history;
pub mod amr;
pub mod head;
pub mod pickup;
pub mod fluxgate;
pub mod ring;
mod winding;
pub use material::{Magnetic,Curve,Permeability};
pub use winding::Winding;
use crate::model::Model;
use anyhow::{Result,ensure,bail};
use faer::{Mat,prelude::Solve};
use serde_json::{json,Value};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::array::from_fn;

pub const MU0: f64 = 4e-7*PI;
pub type V = [f64;3];
type T = [V;3];
fn add(a:V,b:V)->V { from_fn(|i|a[i]+b[i]) }
fn sub(a:V,b:V)->V { from_fn(|i|a[i]-b[i]) }
fn mul(a:V,s:f64)->V { a.map(|x|x*s) }
fn dot(a:V,b:V)->f64 { (0..3).map(|i|a[i]*b[i]).sum() }
fn cross(a:V,b:V)->V { from_fn(|i|a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3]) }
fn norm(a:V)->f64 { dot(a,a).sqrt() }
fn apply(t:T,a:V)->V { t.map(|row|dot(row,a)) }

struct Cell<'a> {
    e: usize, id: usize, center: V, size: V, volume: f64, law: &'a Magnetic,
}
struct Kernel<'a> {
    model: &'a Model,
    uniform: bool,
    cache: HashMap<[isize;3],T>,
}
impl<'a> Kernel<'a> {
    fn new(model:&'a Model)->Self {
    let uniform=(0..3).all(|a| {
        let x=model.grid.axis(a); let step=x[1]-x[0];
        x.windows(2).all(|p|(p[1]-p[0]-step).abs()<1e-10*step)
    });
        Self { model,uniform,cache:HashMap::new() }
    }
    fn between(&mut self,i:usize,j:usize) -> T {
        let g=&self.model.grid;
        let calculate=||kernel::tensor(sub(g.elem_center(i),g.elem_center(j)),g.elem_size(i),g.elem_size(j));
        if self.uniform {
            let (a,b)=(g.elem_ijk(i),g.elem_ijk(j));
            *self.cache.entry(from_fn(|k|a[k] as isize-b[k] as isize)).or_insert_with(calculate)
        } else { calculate() }
    }
}

fn linearize(d:&Mat<f64>, slope:&[T]) -> Mat<f64> {
    Mat::from_fn(d.nrows(),d.ncols(),|i,j| {
        let base=j/3*3;
        f64::from(i==j)+(0..3).map(|k|d[(i,base+k)]*slope[j/3][k][j%3]).sum::<f64>()
    })
}

fn equilibrium(cells:&[Cell],d:&Mat<f64>,source:&[V]) -> Result<Vec<V>> {
    let mut h=vec![[0.;3];cells.len()];
    if h.is_empty() { return Ok(h); }
    let residual=|h:&[V]| {
        let m:Vec<_>=cells.iter().zip(h).map(|(c,&v)|c.law.response(v).m).collect();
        let col=Mat::from_fn(d.nrows(),1,|i,_|m[i/3][i%3]);
        let mut r=d*&col;
        for i in 0..r.nrows() { r[(i,0)] += h[i/3][i%3]-source[i/3][i%3]; }
        r
    };
    let mut r=residual(&h);
    let tolerance=1e-11*r.norm_l2().max(1e-12);
    for _ in 0..60 {
        let err=r.norm_l2();
        if err<=tolerance { return Ok(h); }
        let slopes:Vec<_>=cells.iter().zip(&h).map(|(c,&v)|c.law.response(v).tangent).collect();
        let delta=linearize(d,&slopes).partial_piv_lu().solve(&r);
        let mut scale=1.;
        loop {
            let trial:Vec<V>=h.iter().enumerate().map(|(i,v)|from_fn(|k|v[k]-scale*delta[(3*i+k,0)])).collect();
            let next=residual(&trial);
            if next.norm_l2()<err { h=trial; r=next; break; }
            scale*=0.5;
            ensure!(scale>1e-10,"magnetostatic Newton step stalled (residual {err:e})");
        }
    }
    bail!("magnetostatic constitutive iteration did not converge")
}

fn air_matrix(windings:&[Winding],seg:&[Vec<winding::Segment>])->Result<Vec<Vec<f64>>> {
    let nw=windings.len();
    let mut air=vec![vec![0.;nw];nw];
    for i in 0..nw { for j in 0..=i {
        let l=winding::inductance(&windings[i],&seg[i],&windings[j],&seg[j],i==j);
        ensure!(l.is_finite(),"coincident windings: use turns for a common path");
        air[i][j]=l; air[j][i]=l;
    }}
    Ok(air)
}

pub struct Fields { pub h: Vec<V>, pub b: Vec<V>, pub m:Vec<V>, pub meta:Value }

pub(crate) fn exterior_scale()->f64 {6.}

pub fn solve(model:&Model,applied:V,windings:&[Winding],axis:V) -> Result<Fields> {
    solve_geometry(model,applied,windings,axis,&[],exterior_scale())
}

pub(crate) fn solve_geometry(model:&Model,applied:V,windings:&[Winding],axis:V,bodies:&[crate::model::Body],extent:f64)->Result<Fields> {
    ensure!(extent.is_finite() && extent>0.,"exterior_scale must be positive and finite");
    ensure!(norm(axis)>0.,"demagnetizing axis must be nonzero");
    let axis=mul(axis,1./norm(axis));
    let grid=&model.grid;
    let seg:Vec<_>=windings.iter().map(Winding::segments).collect::<Result<_>>()?;
    let unit_field=|i:usize,p:V|winding::field(&windings[i],&seg[i],p);
    let excitation=|p:V|windings.iter().enumerate().fold(applied,|s,(i,w)|add(s,mul(unit_field(i,p),w.current)));
    let mut cells=vec![];
    for mat in &model.materials { if let Some(law)=&mat.magnetic { law.check()?; } }
    let mut lower=grid.ne();
    let mut upper=[0;3];
    let mut full=true;
    for (e,&mat) in model.mat.iter().enumerate() {
        if mat==0 || model.fill[e]==0. {continue;}
        let id=mat as usize-1;
        if let Some(law)=&model.materials[id].magnetic {
            let ijk=grid.elem_ijk(e);
            for a in 0..3 {lower[a]=lower[a].min(ijk[a]); upper[a]=upper[a].max(ijk[a]);}
            full &= model.fill[e]==1.;
            cells.push(Cell { e,id,law,center:grid.elem_center(e),size:grid.elem_size(e),
                              volume:grid.elem_volume(e)*model.fill[e] as f64 });
        }
    }
    // Retain the integrated brick kernel for compact, exactly aligned
    // rectangular samples and permanent magnets, including their self field.
    let block=!cells.is_empty() && full &&
        (0..3).map(|a|upper[a]-lower[a]+1).product::<usize>()==cells.len();
    let permanent=cells.iter().all(|c|c.law.curve.is_none() && matches!(c.law.permeability,None|Some(Permeability::Scalar(1.))));
    if cells.len()>2400 || (!cells.is_empty() && !block && !permanent) || (cells.len()>1 && !windings.is_empty() && !permanent) {
        return potential::solve(model,applied,windings,axis,&seg,cells,&excitation,bodies,extent);
    }
    cells.retain(|c|model.fill[c.e]>=0.5);
    for c in &mut cells {c.volume=grid.elem_volume(c.e);}
    let n=cells.len();
    let mut kernel=Kernel::new(model);
    let mut d=Mat::zeros(3*n,3*n);
    for (i,a) in cells.iter().enumerate() { for (j,b) in cells.iter().enumerate() {
        let t=kernel.between(a.e,b.e);
        for k in 0..3 { for l in 0..3 { d[(3*i+k,3*j+l)]=t[k][l]; } }
    }}
    let source:Vec<_>=cells.iter().map(|c|excitation(c.center)).collect();
    let inner=equilibrium(&cells,&d,&source)?;
    let response:Vec<_>=cells.iter().zip(&inner).map(|(c,&h)|c.law.response(h)).collect();
    let mut m=vec![[0.;3];grid.n_elems()];
    let mut h=(0..grid.n_elems()).map(|e|excitation(grid.elem_center(e))).collect::<Vec<_>>();
    let mut inside=vec![false;h.len()];
    for (i,c) in cells.iter().enumerate() {
        h[c.e]=inner[i]; m[c.e]=response[i].m; inside[c.e]=true;
    }
    for (e,v) in h.iter_mut().enumerate().filter(|(e,_)|!inside[*e]) {
        for c in &cells { *v=sub(*v,apply(kernel.between(e,c.e),m[c.e])); }
    }
    let b=h.iter().zip(&m).map(|(&h,&m)|mul(add(h,m),MU0)).collect();

    let nw=windings.len();
    let air=air_matrix(windings,&seg)?;
    let currents=windings.iter().map(|w|w.current).collect::<Vec<_>>();
    let air_flux:Vec<f64>=air.iter().map(|row|row.iter().zip(&currents).map(|(l,i)|l*i).sum()).collect();
    let external:Vec<f64>=windings.iter().map(|w|MU0*dot(applied,w.area())).collect();
    let unit=Mat::from_fn(3*n,nw,|i,j|unit_field(j,cells[i/3].center)[i%3]);
    let linkage:Vec<f64>=(0..nw).map(|j|air_flux[j]+external[j]+MU0*cells.iter().enumerate().map(|(i,c)|
        c.volume*(0..3).map(|k|m[c.e][k]*unit[(3*i+k,j)]).sum::<f64>()).sum::<f64>()).collect();
    let matrix=|slopes:&[T]| {
        let mut l=air.clone();
        let mut area:Vec<_>=windings.iter().map(Winding::area).collect();
        if nw>0 && n>0 {
            let dh=linearize(&d,slopes).partial_piv_lu().solve(&unit);
            for j in 0..nw { for (i,c) in cells.iter().enumerate() {
                let dm=apply(slopes[i],from_fn(|k|dh[(3*i+k,j)]));
                area[j]=add(area[j],mul(dm,c.volume));
                for k in 0..nw { l[k][j]+=MU0*c.volume*dot(dm,from_fn(|a|unit[(3*i+a,k)])); }
            }}
        }
        (l,area)
    };
    let (incremental,area)=matrix(&response.iter().map(|r|r.tangent).collect::<Vec<_>>());
    let nonlinear=cells.iter().any(|c|c.law.curve.is_some());
    let apparent=if nonlinear { matrix(&response.iter().map(|r|r.secant).collect::<Vec<_>>()).0 } else { incremental.clone() };
    let mut coenergy=external.iter().zip(&currents).map(|(l,i)|l*i).sum::<f64>()
        +0.5*air_flux.iter().zip(&currents).map(|(l,i)|l*i).sum::<f64>();
    if currents.iter().any(|&i|i!=0.) && !cells.is_empty() {
        let base=equilibrium(&cells,&d,&vec![applied;n])?;
        for (i,c) in cells.iter().enumerate() {
            let zero=c.law.response(base[i]);
            coenergy+=MU0*c.volume*(response[i].integral-zero.integral +
                0.5*(dot(m[c.e],sub(source[i],inner[i]))-dot(zero.m,sub(applied,base[i]))));
        }
    }
    let energy=linkage.iter().zip(&currents).map(|(l,i)|l*i).sum::<f64>()-coenergy;
    let bodies=body_results(model,&cells,&source,&inner,&m,axis,windings,&excitation);
    Ok(Fields { h,b,m,meta:json!({"magnetic_bodies":bodies,"flux_linkage":linkage,"inductance":apparent,
        "incremental_inductance":incremental,"incremental_area":area,"energy":energy,"coenergy":coenergy}) })
}

fn body_results(model:&Model,cells:&[Cell],source:&[V],inner:&[V],m:&[V],axis:V,
                windings:&[Winding],excitation:&impl Fn(V)->V)->serde_json::Map<String,Value> {
    let nw=windings.len();
    let mut bodies=serde_json::Map::new();
    for (id,mat) in model.materials.iter().enumerate().filter(|(_,m)|m.magnetic.is_some()) {
        let group:Vec<_>=cells.iter().enumerate().filter(|(_,c)|c.id==id).collect();
        if group.is_empty() { continue; }
        let volume=group.iter().map(|(_,c)|c.volume).sum::<f64>();
        let center=mul(group.iter().fold([0.;3],|s,(_,c)|add(s,mul(c.center,c.volume))),1./volume);
        let mut moment=[0.;3]; let mut demag=[0.;3]; let mut force=[0.;3]; let mut torque=[0.;3];
        for &(i,c) in &group {
            let dm=mul(m[c.e],c.volume);
            moment=add(moment,dm);
            demag=add(demag,mul(sub(source[i],inner[i]),c.volume));
            let other_field=|p| {
                let mut field=excitation(p);
                if group.len()==cells.len() {return field;}
                for other in cells.iter().filter(|x|x.id!=id) {
                    field=sub(field,apply(kernel::tensor(sub(p,other.center),c.size,other.size),m[other.e]));
                }
                field
            };
            let step=c.size.into_iter().fold(f64::INFINITY,f64::min)*1e-3;
            let mut df=[0.;3];
            if nw>0 || cells.len()!=group.len() {
                for a in 0..3 {
                    let mut dx=[0.;3]; dx[a]=step;
                    df[a]=MU0*dot(dm,sub(other_field(add(c.center,dx)),other_field(sub(c.center,dx))))/(2.*step);
                }
            }
            force=add(force,df);
            torque=add(torque,add(cross(sub(c.center,center),df),mul(cross(dm,other_field(c.center)),MU0)));
        }
        let denom=dot(moment,axis);
        bodies.insert(mat.name.clone(),json!({"volume":volume,"center":center,"moment":moment,"force":force,"torque":torque,
            "demagnetizing_factor":if denom!=0. {Some(dot(demag,axis)/denom)} else {None}}));
    }
    bodies
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cubic_self_and_reciprocity() {
        let cube=kernel::tensor([0.;3],[1.;3],[1.;3]);
        for i in 0..3 { for j in 0..3 {
            assert!((cube[i][j]-f64::from(i==j)/3.).abs()<1e-12);
        }}
        let a=[0.7,1.2,0.4]; let b=[1.1,0.3,0.9]; let r=[1.4,0.6,0.2];
        let ab=kernel::tensor(r,a,b);
        let ba=kernel::tensor(mul(r,-1.),b,a);
        for i in 0..3 { for j in 0..3 {
            assert!((ab[i][j]*a.iter().product::<f64>()-ba[j][i]*b.iter().product::<f64>()).abs()<1e-12);
        }}
    }
}
