//! Scalar Jiles–Atherton history. The independent coordinate for a local
//! step is effective field, so the same update accepts either total H or B.
use super::MU0;
use anyhow::{Result,ensure};
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
pub struct JilesAtherton { pub ms:f64, pub a:f64, pub k:f64, pub c:f64, pub alpha:f64 }
#[derive(Clone,Copy,Debug,Default)]
pub struct State { pub he:f64, pub irreversible:f64, pub m:f64 }

impl JilesAtherton {
    pub fn check(self)->Result<()> {
        ensure!([self.ms,self.a,self.k,self.c,self.alpha].iter().all(|x|x.is_finite()) && self.ms>0. && self.a>0. && self.k>0. && (0. ..=1.).contains(&self.c) && self.alpha>=0.,
                "Jiles-Atherton requires positive Ms, a, k, 0 <= c <= 1 and alpha >= 0");
        Ok(())
    }
    pub fn anhysteretic(self,he:f64)->f64 {
        let x=he/self.a;
        self.ms*if x.abs()<0.01 { x*(1./3.-x*x*(1./45.-2.*x*x/945.)) } else { 1./x.tanh()-1./x }
    }
    /// Integrate dMirr/d|He|=(Man-Mirr)/k when the wall motion agrees
    /// with the drive. Man is linearly interpolated over the local step.
    pub fn advance(self,old:State,he:f64)->State {
        let a0=self.anhysteretic(old.he);
        let a1=self.anhysteretic(he);
        let direction=(he-old.he).signum();
        let mut irr=old.irreversible;
        if direction*(a1-irr)>0. && he!=old.he {
            let start=if direction*(a0-irr)<0. {irr} else {a0};
            let fraction=if a1==a0 {1.} else {(a1-start)/(a1-a0)};
            let s=(he-old.he).abs()/self.k*fraction;
            if s>0. {
                let decay=-(-s).exp_m1();
                let ramp=if s<1e-4 { s*(0.5-s*(1./6.-s/24.)) } else { 1.-decay/s };
                irr+=(start-irr)*decay+(a1-start)*ramp;
            }
        }
        State {he,irreversible:irr,m:self.c*a1+(1.-self.c)*irr}
    }
    fn step_size(self,he:f64)->f64 {
        0.025*(self.a.min(self.k)+(he.abs()-12.*self.a.max(self.k)).max(0.))
    }

    /// Integrate along a specified effective-field path, independent of
    /// the external sampling interval. Useful for coupled winding states.
    pub fn along(self,mut old:State,he:f64)->State {
        let direction=(he-old.he).signum();
        while (he-old.he).abs()>self.step_size(old.he) {
            let next=old.he+direction*self.step_size(old.he);
            if next==old.he {break;}
            old=self.advance(old,next);
        }
        self.advance(old,he)
    }

    pub(super) fn susceptibility(self,s:State,direction:f64)->f64 {
        let x=s.he/self.a;
        let langevin=if x.abs()<0.01 {1./3.-x*x/15.+2.*x.powi(4)/189.}
            else {1./(x*x)-1./x.sinh().powi(2)};
        self.c*self.ms/self.a*langevin+(1.-self.c)*(direction*(self.anhysteretic(s.he)-s.irreversible)).max(0.)/self.k
    }

    /// Walk from the last accepted state. Limit root finding to the first
    /// interval that crosses the requested source, including a turning
    /// point inside a step. While crossing a fold the source stays fixed.
    fn follow(self,mut old:State,target:f64,feedback:f64,mut visit:impl FnMut(f64,State))->State {
        let source=|s:State|s.he-feedback*s.m;
        let mut envelope=source(old);
        let direction=(target-envelope).signum();
        if target==envelope {return old;}
        let beyond=target+direction*feedback.abs()*self.ms;
        loop {
            let delta=direction*(beyond-old.he);
            let end=self.advance(old,old.he+direction*delta.min(self.step_size(old.he)));
            let mut points=[end,end];
            if feedback>0. && feedback*self.susceptibility(old,direction)<1. && feedback*self.susceptibility(end,direction)>1. {
                let (mut a,mut b)=(old.he,end.he);
                for _ in 0..40 {
                    let mid=0.5*(a+b);
                    if feedback*self.susceptibility(self.advance(old,mid),direction)<1. {a=mid;} else {b=mid;}
                }
                points[0]=self.advance(old,0.5*(a+b));
            }
            for &next in &points {
                if direction*(source(next)-target)>=0. || next.he==old.he || next.he==beyond {
                    let (mut a,mut b)=(old.he,next.he);
                    for _ in 0..48 {
                        let mid=0.5*(a+b);
                        if mid==a || mid==b {break;}
                        if direction*(source(self.advance(old,mid))-target)<0. {a=mid;} else {b=mid;}
                    }
                    let result=self.advance(old,0.5*(a+b));
                    visit(target,result);
                    return result;
                }
                if direction*(source(next)-envelope)>0. {envelope=source(next);}
                visit(envelope,next);
                if next.he==end.he {break;}
            }
            old=end;
        }
    }
    pub fn at(self,old:State,source:f64,feedback:f64)->State {
        self.follow(old,source,feedback,|_,_|{})
    }
}

#[derive(Default)]
pub struct Path {pub h:Vec<f64>, pub b:Vec<f64>, pub indices:Vec<usize>}

pub fn history_path(law:JilesAtherton,values:&[f64],flux_driven:bool,mut path:Option<&mut Path>)->Result<(Vec<f64>,Vec<f64>,Vec<f64>)> {
    law.check()?;
    ensure!(!values.is_empty() && values.iter().all(|x|x.is_finite()),"provide finite magnetic samples");
    let mut state=State::default();
    let (mut h,mut b,mut m)=(vec![],vec![],vec![]);
    let feedback=law.alpha-if flux_driven {1.} else {0.};
    let fields=|source:f64,s:State|if flux_driven {(source-s.m,MU0*source)} else {(source,MU0*(source+s.m))};
    for &value in values {
        let source=if flux_driven {value/MU0} else {value};
        state=if let Some(p)=path.as_deref_mut() {
            let prev_len=p.h.len();
            let s=law.follow(state,source,feedback,|u,s|{
                let (h,b)=fields(u,s);p.h.push(h);p.b.push(b);
            });
            if p.h.len()==prev_len {let (h,b)=fields(source,s);p.h.push(h);p.b.push(b);}
            p.indices.push(p.h.len()-1);
            s
        } else {law.at(state,source,feedback)};
        let (internal,flux)=fields(source,state);
        h.push(internal);m.push(state.m);b.push(flux);
    }
    Ok((h,b,m))
}
pub fn history(law:JilesAtherton,values:&[f64],flux_driven:bool)->Result<(Vec<f64>,Vec<f64>,Vec<f64>)> {
    history_path(law,values,flux_driven,None)
}

pub fn tape_loss(thickness:f64,resistivity:f64,mu_r:f64,frequency:f64,peak_b:f64)->Result<(f64,f64)> {
    ensure!(thickness>0. && resistivity>0. && mu_r>0. && frequency>0. && peak_b>=0.,"invalid tape loss parameters");
    let omega=std::f64::consts::TAU*frequency;
    let skin=(2.*resistivity/(MU0*mu_r*omega)).sqrt();
    // RMS current density under spatially uniform sinusoidal B is
    // omega*Bpk*|z|/(sqrt(2)*rho). Integrate rho*J_rms^2 through the sheet.
    Ok((skin,(omega*peak_b*thickness).powi(2)/(24.*resistivity)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn field_is_held_on_the_jump_from_a_fold() {
        // Zhang et al., Materials 16 (2023), Table 1. The independent
        // midpoint integration in test_wound_core locates Hc at 4.97798.
        let law=JilesAtherton {ms:876000.,a:4.94,k:4.99,c:0.17,alpha:2.37e-5};
        let mut path=Path::default();
        history_path(law,&[0.,20.5,-20.5,20.5,-20.5],false,Some(&mut path)).unwrap();
        let start=path.indices[3];
        let k=(start..path.b.len()-1).find(|&i|path.b[i]>=0. && path.b[i+1]<0.).unwrap();
        assert!((path.h[k]+4.97798).abs()<0.002);
        assert_eq!(path.h[k],path.h[k+1]);
    }
    #[test]
    fn inverse_retraces_field_driven_history() {
        let law=JilesAtherton {ms:8e5,a:8.,k:3.,c:0.18,alpha:4e-6};
        let drive:Vec<_>=(0..1001).map(|i|30.*(std::f64::consts::TAU*i as f64/250.).sin()).collect();
        let (_,b,_)=history(law,&drive,false).unwrap();
        let (h,_,_)=history(law,&b,true).unwrap();
        assert!(drive.iter().zip(&h).all(|(x,y)|(x-y).abs()<0.008));
    }
}
