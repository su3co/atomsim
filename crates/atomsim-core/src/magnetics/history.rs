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
        ensure!(self.ms>0. && self.a>0. && self.k>0. && (0. ..=1.).contains(&self.c) && self.alpha>=0.,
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
    pub fn at(self,old:State,source:f64,feedback:f64)->State {
        // He = source + feedback*M. |M| <= Ms brackets every root.
        let mut lo=source-feedback.abs()*self.ms;
        let mut hi=source+feedback.abs()*self.ms;
        for _ in 0..56 {
            let mid=(lo+hi)/2.;
            if mid <= lo || mid >= hi { break; }
            let trial=self.advance(old,mid);
            if mid-source-feedback*trial.m>0. { hi=mid; } else { lo=mid; }
        }
        self.advance(old,(lo+hi)/2.)
    }
}
pub fn history(law:JilesAtherton,values:&[f64],flux_driven:bool)->Result<(Vec<f64>,Vec<f64>,Vec<f64>)> {
    law.check()?;
    ensure!(!values.is_empty(),"provide at least one magnetic sample");
    let mut state=State::default();
    let (mut h,mut b,mut m)=(vec![],vec![],vec![]);
    for &value in values {
        let source=if flux_driven {value/MU0} else {value};
        let feedback=law.alpha-if flux_driven {1.} else {0.};
        // Refine on the *effective field excursion*, also for inverse
        // driving, where B/mu0 can be orders of magnitude larger.
        let previous=state.he-feedback*state.m;
        let end=law.at(state,source,feedback);
        let steps=((end.he-state.he).abs()/(0.08*law.a.min(law.k))).ceil().clamp(1.,4096.) as usize;
        for j in 1..=steps { state=law.at(state,previous+(source-previous)*j as f64/steps as f64,feedback); }
        let internal=state.he-law.alpha*state.m;
        h.push(internal); m.push(state.m); b.push(MU0*(internal+state.m));
    }
    Ok((h,b,m))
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
    fn inverse_retraces_field_driven_history() {
        let law=JilesAtherton {ms:8e5,a:8.,k:3.,c:0.18,alpha:4e-6};
        let drive:Vec<_>=(0..1001).map(|i|30.*(std::f64::consts::TAU*i as f64/250.).sin()).collect();
        let (_,b,_)=history(law,&drive,false).unwrap();
        let (h,_,_)=history(law,&b,true).unwrap();
        assert!(drive.iter().zip(&h).all(|(x,y)|(x-y).abs()<0.008));
    }
}
