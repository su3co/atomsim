use super::{V,T,add,mul,apply,dot,norm,MU0};
use serde::{Deserialize,Serialize};
use anyhow::{Result,ensure};

#[derive(Debug,Clone,PartialEq,Serialize,Deserialize)]
#[serde(untagged)]
pub enum Permeability { Scalar(f64), Tensor(T) }

#[derive(Debug,Clone,PartialEq,Serialize,Deserialize)]
#[serde(tag="type",rename_all="snake_case")]
pub enum Curve { Tanh { ms: f64, h_scale: f64 }, Table { bh: Vec<[f64;2]> } }

#[derive(Debug,Clone,Default,PartialEq,Serialize,Deserialize)]
pub struct Magnetic {
    #[serde(default)]
    pub permeability: Option<Permeability>,
    #[serde(default)]
    pub remanence: V,
    #[serde(default)]
    pub curve: Option<Curve>,
}

pub(super) struct Response {
    pub m: V,
    pub tangent: T,
    pub secant: T,
    /// Integral M.dH from zero internal field.
    pub integral: f64,
}
fn diagonal(v:f64) -> T { [[v,0.,0.],[0.,v,0.],[0.,0.,v]] }
impl Magnetic {
    pub(super) fn check(&self) -> Result<()> {
        ensure!(self.curve.is_none() || self.permeability.is_none(),"choose a permeability or a saturation curve");
        match &self.permeability {
            Some(Permeability::Scalar(x)) => ensure!(*x>0., "relative permeability must be positive"),
            Some(Permeability::Tensor(t)) => {
                ensure!((0..3).all(|i|(0..3).all(|j|t[i][j]==t[j][i])), "permeability tensor must be symmetric");
                ensure!(t[0][0]>0. && t[0][0]*t[1][1]>t[0][1]*t[0][1] &&
                    dot(t[0],super::cross(t[1],t[2]))>0., "permeability tensor must be positive definite");
            }
            None => {}
        }
        match &self.curve {
            Some(Curve::Tanh {ms,h_scale}) => ensure!(*ms>0. && *h_scale>0.,"positive saturation and field scale required"),
            Some(Curve::Table {bh}) => ensure!(bh.len()>=2 && bh[0]==[0.,0.] &&
                bh.windows(2).all(|w|w[1][0]>w[0][0] && w[1][1]>w[0][1]),"B(H) must start at zero and increase strictly"),
            None => {}
        }
        Ok(())
    }
    pub(super) fn response(&self,h:V) -> Response {
        let mr = mul(self.remanence,1./MU0);
        if let Some(curve) = &self.curve {
            let u = norm(h);
            let (mag,derivative,area) = match curve {
                Curve::Tanh {ms,h_scale} => {
                    let x = u/h_scale;
                    let s = x.tanh();
                    let logcosh = if x<0.01 { (2.*(0.5*x).sinh().powi(2)).ln_1p() }
                        else { x+(-2.*x).exp().ln_1p()-std::f64::consts::LN_2 };
                    (ms*s,ms/h_scale*(1.-s*s),ms*h_scale*logcosh)
                }
                Curve::Table { bh } => {
                    let mut area = 0.;
                    let mut mag = 0.;
                    let mut slope = 0.;
                    for w in bh.windows(2) {
                        let [h0,b0]=w[0]; let [h1,b1]=w[1];
                        let du = u.min(h1)-h0;
                        slope = (b1-b0)/(MU0*(h1-h0))-1.;
                        mag = b0/MU0-h0+slope*du;
                        area += (b0/MU0-h0+mag)*du/2.;
                        if u<=h1 { break; }
                    }
                    let last=bh.last().unwrap()[0];
                    if u>last { area += mag*(u-last); slope=0.; }
                    (mag,slope,area)
                }
            };
            let s = if u==0. { derivative } else { mag/u };
            let unit = if u==0. { [0.;3] } else { mul(h,1./u) };
            let secant = diagonal(s);
            let tangent = std::array::from_fn(|i|std::array::from_fn(|j|secant[i][j]+(derivative-s)*unit[i]*unit[j]));
            Response { m:add(mr,mul(h,s)), tangent, secant, integral:dot(mr,h)+area }
        } else {
            let mut chi = match &self.permeability {
                Some(Permeability::Tensor(t)) => *t,
                Some(Permeability::Scalar(x)) => diagonal(*x),
                None => diagonal(1.),
            };
            for (i,row) in chi.iter_mut().enumerate() { row[i]-=1.; }
            let m = apply(chi,h);
            Response { m:add(mr,m), tangent:chi, secant:chi, integral:dot(h,add(mr,mul(m,0.5))) }
        }
    }
}
