//! Annular-sector reduction of the free-space field equation. Piecewise linear
//! tangential magnetization produces a distributed angular charge.
//! A circulating mode therefore has exactly zero demagnetizing energy.
use super::*;
use serde::{Deserialize,Serialize};
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Ring {
    pub inner_radius:f64, pub outer_radius:f64, pub height:f64, pub sectors:usize,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct RingRom {
    pub volumes:Vec<f64>, pub tangents:Vec<V>, pub demag:Vec<Vec<f64>>,
    pub coupling:Vec<Vec<f64>>, pub air_inductance:Vec<Vec<f64>>, pub turn_areas:Vec<V>,
}
const GAUSS:[(f64,f64);4]=[(0.0694318442029737,0.173927422568727),(0.330009478207572,0.326072577431273),
                             (0.669990521792428,0.326072577431273),(0.930568155797026,0.173927422568727)];

pub fn reduce(shape:&Ring,windings:&[Winding])->Result<RingRom> {
    let (ri,ro,height,n)=(shape.inner_radius,shape.outer_radius,shape.height,shape.sectors);
    ensure!(ro>ri && ri>0. && height>0. && (2..=128).contains(&n),"ring needs 0 < inner < outer radius, positive height and 2..128 sectors");
    let width=ro-ri;
    let area=width*height;
    let step=2.*PI/n as f64;
    let volume=0.5*(ro+ri)*step*area;
    let segments:Vec<_>=windings.iter().map(Winding::segments).collect::<Result<_>>()?;
    // A continuous angular hat basis gives constant charge between adjacent
    // coefficients. Average the Coulomb kernel over both charged arcs. The
    // difference of their angles has a triangular density. Integrate the
    // two axial coordinates analytically before the radial quadrature.
    let inverse_distance=|angle:f64| {
        let chord=2.*(angle/2.).sin();
        let mut mean=0.;
        for (p,wp) in GAUSS { for (q,wq) in GAUSS {
            let (r,t)=(ri+width*p,ri+width*q);
            let d=((r-t).powi(2)+r*t*chord*chord).sqrt();
            mean+=wp*wq*2./height*((height/d).asinh()-height/(height.hypot(d)+d));
        }}
        mean
    };
    let mut pole=vec![0.;n];
    for k in 0..=n/2 {
        let mut mean=0.;
        // Cluster quadrature near coinciding faces at zero separation.
        let cuts=[0.,0.00001,0.0001,0.001,0.01,0.05,0.2,0.5,1.];
        for j in [k as isize-1,k as isize] {
            for bounds in cuts.windows(2) { for (t,wt) in GAUSS {
                let delta=bounds[1]-bounds[0];
                let u=bounds[0]+delta*t;
                // Reflect the [-1,0] interval so the quadrature clusters at zero.
                let pos=if j<0 {u} else {j as f64+u};
                let weight=if j<0 {1.-u} else {1.-(pos-k as f64).abs()};
                mean+=delta*wt*weight*inverse_distance(step*pos);
            }}
        }
        pole[k]=mean;
        pole[(n-k)%n]=mean;
    }
    let demag=(0..n).map(|i|(0..n).map(|j| {
        let d=(n+i-j)%n;
        area*area/(4.*PI*volume)*(2.*pole[d]-pole[(d+1)%n]-pole[(d+n-1)%n])
    }).collect()).collect();
    let mut coupling=vec![vec![0.;windings.len()];n];
    let mut tangents=vec![[0.;3];n];
    for i in 0..n {
        let phi0=(i as f64+0.5)*step;
        let sinc=(step/2.).sin()/(step/2.);
        tangents[i]=[-phi0.sin()*sinc*sinc,phi0.cos()*sinc*sinc,0.];
        // Project external winding fields onto the same hat functions.
        // Resolve the discrete drive turns even for coarse material meshes.
        let panels=128usize.div_ceil(n);
        for (p,wp) in GAUSS { for (q,wq) in GAUSS {
            let r=ri+width*p;
            let z=height*(q-0.5);
            for panel in 0..2*panels { for (t,wt) in GAUSS {
                let u=(panel as f64+t)/panels as f64-1.;
                let phi=phi0+step*u;
                let unit=[-phi.sin(),phi.cos(),0.];
                let point=[r*phi.cos(),r*phi.sin(),z];
                let weight=wp*wq*wt*(1.-u.abs())*2.*r/((ri+ro)*panels as f64);
                for (j,w) in windings.iter().enumerate() {
                    coupling[i][j]+=weight*dot(unit,winding::field(w,&segments[j],point));
                }
            }}
        }}
    }
    let air_inductance=air_matrix(windings,&segments)?;
    Ok(RingRom { volumes:vec![volume;n],tangents,demag,coupling,air_inductance,
                 turn_areas:windings.iter().map(Winding::area).collect() })
}

use super::history::{JilesAtherton,State};
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(untagged)]
pub enum CoreLaw { Linear {permeability:f64}, Hysteretic(JilesAtherton) }
impl CoreLaw {
    fn moment(&self,old:State,he:f64)->State {
        match self {
            Self::Linear {permeability}=>State {he,m:(permeability-1.)*he,irreversible:0.},
            Self::Hysteretic(law)=>law.along(old,he),
        }
    }
    fn tangent(&self,old:State,he:f64)->f64 {
        match self {
            Self::Linear {permeability}=>permeability-1.,
            Self::Hysteretic(law)=>{
                law.susceptibility(law.along(old,he),(he-old.he).signum())
            }
        }
    }
    fn alpha(&self)->f64 { if let Self::Hysteretic(law)=self {law.alpha} else {0.} }
}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct RingDrive {
    pub law:CoreLaw, pub time:Vec<f64>, pub signals:Vec<Vec<f64>>,
    #[serde(default)]
    pub external:Vec<V>,
    /// None marks prescribed winding current. A resistance marks a winding
    /// driven by a terminal voltage, v = R i + d(lambda)/dt.
    pub resistance:Vec<Option<f64>>,
}
pub struct Trace {pub currents:Vec<f64>,pub flux:Vec<f64>,pub volts:Vec<f64>,pub magnetization:Vec<f64>}

impl RingRom {
    fn link(&self,amps:&[f64],external:V,states:&[State])->Vec<f64> {
        (0..amps.len()).map(|j|dot(external,self.turn_areas[j])*MU0+
            self.air_inductance[j].iter().zip(amps).map(|(l,i)|l*i).sum::<f64>() +
            MU0*states.iter().enumerate().map(|(i,s)|self.volumes[i]*self.coupling[i][j]*s.m).sum::<f64>()).collect()
    }

    pub fn simulate(&self,drive:&RingDrive)->Result<Trace> {
        let n=self.volumes.len();
        let nw=self.air_inductance.len();
        let nt=drive.time.len();
        match drive.law {CoreLaw::Linear {permeability}=>ensure!(permeability>0.,"positive permeability required"),
                         CoreLaw::Hysteretic(law)=>law.check()?}
        ensure!(nt>=2 && drive.time.windows(2).all(|p|p[1]>p[0]),"time must increase");
        ensure!(drive.resistance.len()==nw && drive.resistance.iter().flatten().all(|r|*r>=0.) &&
                drive.signals.len()==nt && drive.signals.iter().all(|s|s.len()==nw),"one signal per time and winding required");
        ensure!(drive.external.is_empty() || drive.external.len()==nt,"one applied field per time required");
        let free:Vec<_>=(0..nw).filter(|&j|drive.resistance[j].is_some()).collect();
        let mut previous=vec![State::default();n];
        let mut prev_flux=vec![0.;nw];
        let mut last_current=vec![0.;nw];
        let mut trace=Trace {currents:vec![],flux:vec![],volts:vec![],magnetization:vec![]};
        for t in 0..nt {
            let dt=if t==0 {0.} else {drive.time[t]-drive.time[t-1]};
            let field=drive.external.get(t).copied().unwrap_or([0.;3]);
            let mut x:Vec<f64>=previous.iter().map(|s|s.he).chain(free.iter().map(|&j|last_current[j])).collect();
            let evaluate=|x:&[f64],base:&[State],drag:f64|{
                let mut amps=drive.signals[t].clone();
                for (a,&j) in free.iter().enumerate() {amps[j]=x[n+a];}
                let states:Vec<_>=(0..n).map(|i|drive.law.moment(base[i],x[i])).collect();
                let flux=self.link(&amps,field,&states);
                let mut residual:Vec<f64>=(0..n).map(|i|x[i]+drag*(x[i]-base[i].he)-drive.law.alpha()*states[i].m-dot(self.tangents[i],field)
                    +self.demag[i].iter().zip(&states).map(|(d,s)|d*s.m).sum::<f64>()
                    -self.coupling[i].iter().zip(&amps).map(|(c,a)|c*a).sum::<f64>()).collect();
                for &j in &free {
                    let r=drive.resistance[j].unwrap();
                    residual.push(if t==0 { amps[j] } else {
                        (flux[j]-prev_flux[j]+dt*(r*amps[j]-drive.signals[t][j]))/self.air_inductance[j][j]
                    });
                }
                (states,amps,flux,residual)
            };
            // A positive effective-field relaxation follows the attracting
            // branch through a fold. Each implicit relaxation solve has a
            // monotone local constitutive equation; accept its history before
            // taking the next step at the same physical source and time.
            let mut base=previous.clone();
            let mut drag=match drive.law {
                CoreLaw::Hysteretic(law) if law.alpha*law.ms>=3.*law.a => law.alpha*law.ms/(3.*law.a),
                _=>0.,
            };
            // For a circulating mode the equations reduce exactly to one
            // driven material point. Use its first-crossing continuation.
            if let CoreLaw::Hysteretic(law)=drive.law {
                if drag>0. && free.is_empty() {
                    let applied:Vec<_>=self.tangents.iter().zip(&self.coupling).map(|(&tangent,f)|
                        dot(tangent,field)+f.iter().zip(&drive.signals[t]).map(|(f,i)|f*i).sum::<f64>()).collect();
                    let d=self.demag[0].iter().sum::<f64>();
                    if (0..n).all(|i|(applied[i]-applied[0]).abs()<1e-12*law.a &&
                        (previous[i].he-previous[0].he).abs()<1e-12*law.a &&
                        (previous[i].m-previous[0].m).abs()<1e-12*law.ms &&
                        (self.demag[i].iter().sum::<f64>()-d).abs()*law.ms<1e-10*law.a) {
                        let s=law.at(previous[0],applied[0],law.alpha-d);
                        base.fill(s);x.fill(s.he);drag=0.;
                    }
                }
            }
            let mut equilibrated=false;
            for _ in 0..8192 {
                let mut converged=false;
                for _ in 0..60 {
                    let (_,_,_,residual)=evaluate(&x,&base,drag);
                    let err=residual.iter().map(|v|v*v).sum::<f64>().sqrt();
                    if err < 1e-8*(1.+x.iter().map(|v|v*v).sum::<f64>().sqrt()) { converged=true; break; }
                    let slope:Vec<_>=(0..n).map(|i|drive.law.tangent(base[i],x[i])).collect();
                    let a=Mat::from_fn(x.len(),x.len(),|i,j|match(i<n,j<n) {
                        (true,true)=> (1.+drag)*f64::from(i==j)+(self.demag[i][j]-f64::from(i==j)*drive.law.alpha())*slope[j],
                        (true,false)=> -self.coupling[i][free[j-n]],
                        (false,_) if t==0 => f64::from(i==j),
                        (false,true)=>{ let k=free[i-n]; MU0*self.volumes[j]*self.coupling[j][k]*slope[j]/self.air_inductance[k][k] },
                        (false,false)=>{ let k=free[i-n]; (self.air_inductance[k][free[j-n]]+f64::from(i==j)*dt*drive.resistance[k].unwrap())/self.air_inductance[k][k] },
                    });
                    let dx=a.partial_piv_lu().solve(Mat::from_fn(x.len(),1,|i,_|residual[i]));
                    let mut step=1.;
                    loop {
                        let trial:Vec<_>=(0..x.len()).map(|i|x[i]-step*dx[(i,0)]).collect();
                        if evaluate(&trial,&base,drag).3.iter().map(|v|v*v).sum::<f64>()<err*err {x=trial;break;}
                        step*=0.5;
                        ensure!(step>1e-9,"wound core Newton step stalled at sample {t}");
                    }
                }
                ensure!(converged,"wound core failed to converge at sample {t}");
                let (states,_,_,residual)=evaluate(&x,&base,0.);
                base=states;
                if drag==0. || residual.iter().map(|v|v*v).sum::<f64>().sqrt()<2e-8*(1.+x.iter().map(|v|v*v).sum::<f64>().sqrt()) {equilibrated=true;break;}
            }
            ensure!(equilibrated,"wound core branch relaxation failed at sample {t}");
            let (states,amps,flux,_)=evaluate(&x,&base,0.);
            for j in 0..nw {
                let emf=if t==0 {0.} else {(flux[j]-prev_flux[j])/dt};
                trace.volts.push(emf+drive.resistance[j].unwrap_or(0.)*amps[j]);
            }
            trace.currents.extend_from_slice(&amps); trace.flux.extend_from_slice(&flux);
            trace.magnetization.extend(states.iter().map(|s|s.m));
            previous=states; last_current=amps; prev_flux=flux;
        }
        Ok(trace)
    }
}

/// Uniaxial magnetic material points on an arbitrary voxelized structure.
/// The winding and pole kernels are the same as in the 3-D static solver.
pub fn reduce_grid(model:&Model,windings:&[Winding],direction:V)->Result<RingRom> {
    let length=norm(direction);
    ensure!(length>0.,"nonzero core axis required");
    let axis=mul(direction,1./length);
    let g=&model.grid;
    let cells:Vec<_>=(0..g.n_elems()).filter(|&e|model.mat[e]>0 && model.fill[e]>=0.5 &&
                        model.materials[model.mat[e] as usize-1].magnetic.is_some()).collect();
    ensure!(!cells.is_empty() && cells.len()<=2400,"provide 1..2400 magnetic cells");
    let volumes=cells.iter().map(|&e|g.elem_volume(e)).collect();
    let seg:Vec<_>=windings.iter().map(Winding::segments).collect::<Result<_>>()?;
    let coupling=cells.iter().map(|&e|windings.iter().zip(&seg).map(|(w,s)|dot(axis,winding::field(w,s,g.elem_center(e)))).collect()).collect();
    let mut kernel=Kernel::new(model);
    let demag=cells.iter().map(|&i|cells.iter().map(|&j|dot(axis,apply(kernel.between(i,j),axis))).collect()).collect();
    let air_inductance=air_matrix(windings,&seg)?;
    Ok(RingRom { volumes,tangents:vec![axis;cells.len()],demag,coupling,air_inductance,
                 turn_areas:windings.iter().map(Winding::area).collect() })
}
