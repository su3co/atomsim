//! In-plane single-domain AMR bridge. Follow the occupied energy minimum
//! on a field sweep until its angular curvature vanishes.
use super::*;
use serde::{Deserialize,Serialize};
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Strip {
    pub size:V, pub ms:f64, #[serde(default)] pub induced_field:f64,
    /// Measured total anisotropy, including shape (A/m).
    #[serde(default)] pub total_field:Option<f64>, pub r0:f64, pub delta_r:f64,
    pub carrier_density:f64, pub strips_per_arm:usize, pub hooge:f64,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Bridge {
    pub supply:f64, pub temperature:f64, pub noise_frequency:f64,
    #[serde(default)] pub mismatch:[f64;4],
    #[serde(default)] pub reversed:bool,
}
fn tilt(hx:f64,hy:f64,hk:f64,branch:&mut f64)->f64 {
    // E/(mu0 Ms) = Hk sin²(theta)/2 - Hx cos(theta) - Hy sin(theta).
    // Parameterize the stable branch by its inclination to +/-x.
    let mut along=hx* *branch;
    let mut hi=PI/2.;
    if along<0. {
        hi=(-along/hk).min(1.).cbrt().acos();
        if along <= -hk || hy.abs()>hk*hi.sin()+along*hi.tan() {
            *branch= -*branch; along= -along; hi=PI/2.;
        }
    }
    let mut lo=0.;
    for _ in 0..55 {
        let u=(lo+hi)/2.;
        if hk*u.sin()+along*u.tan() < hy.abs() { lo=u; } else {hi=u;}
    }
    let a=(lo+hi)/2.;
    (hy.signum()*a.sin()).atan2(*branch*a.cos())
}
pub fn compute(strip:&Strip,bridge:&Bridge,fields:&[V],straps:&[Winding],currents:&[Vec<f64>])->Result<Value> {
    let size=strip.size;
    ensure!(size.into_iter().all(|s|s>0.) && strip.ms>0. && strip.r0>0. && strip.delta_r>=0. &&
        strip.carrier_density>0. && strip.strips_per_arm>0 && strip.hooge>=0.,"invalid AMR strip properties");
    ensure!(bridge.temperature>0. && bridge.noise_frequency>0. && bridge.supply>0. &&
        bridge.mismatch.iter().all(|x|*x> -1.),"invalid AMR bridge operating point");
    let demag=kernel::tensor([0.;3],size,size);
    let hk=strip.total_field.unwrap_or(strip.induced_field+strip.ms*(demag[1][1]-demag[0][0]));
    ensure!(hk>0.,"strip needs an easy axis along x");
    ensure!(currents.is_empty() || (currents.len()==fields.len() && currents.iter().all(|v|v.len()==straps.len())),
            "supply one strap current per winding and field");
    let factors:Vec<V>=straps.iter().map(|s|->Result<V>{
        let segments=s.segments()?;
        // Uniform macrospin feels the volume-mean field. Use midpoint
        // panels along the strip with four-point averaging across its width.
        let mut mean=[0.;3];
        for i in 0..128 { for j in 0..4 { for k in 0..2 {
            let p=[size[0]*((i as f64+0.5)/128.-0.5),size[1]*((j as f64+0.5)/4.-0.5),size[2]*((k as f64+0.5)/2.-0.5)];
            mean=add(mean,mul(winding::field(s,&segments,p),MU0/1024.));
        }}}
        Ok(mean)
    }).collect::<Result<_>>()?;
    let mut angles=vec![]; let mut arms=vec![]; let mut output=vec![];
    let mut branch=if bridge.reversed {-1.}else{1.};
    let carrier_count=strip.carrier_density*size.iter().product::<f64>()*strip.strips_per_arm as f64;
    let mut thermal=vec![]; let mut flicker=vec![];
    for (i,&b) in fields.iter().enumerate() {
        let mut field=b;
        if !currents.is_empty() { for (&amp,&factor) in currents[i].iter().zip(&factors) {field=add(field,mul(factor,amp));} }
        let a=tilt(field[0]/MU0,field[1]/MU0,hk,&mut branch);
        let r:[f64;4]=from_fn(|j|{
            let bar=if j==0 || j==3 {-PI/4.} else {PI/4.};
            (1.+bridge.mismatch[j])*(strip.r0+strip.delta_r*(a-bar).cos().powi(2))
        });
        let vl=r[1]/(r[0]+r[1]); let vr=r[3]/(r[2]+r[3]);
        let rout=r[0]*vl+r[2]*vr;
        angles.push(a); arms.push(r); output.push(bridge.supply*(vl-vr));
        thermal.push((4.*1.380649e-23*bridge.temperature*rout).sqrt());
        flicker.push(bridge.supply*(2.*strip.hooge/(carrier_count*bridge.noise_frequency)*
            ((vl*(1.-vl)).powi(2)+(vr*(1.-vr)).powi(2))).sqrt());
    }
    Ok(json!({"demag_factors":[demag[0][0],demag[1][1],demag[2][2]],"anisotropy_field":hk,
              "strap_field":factors,"angle":angles,"arms":arms,"bridge_voltage":output,
              "johnson_noise":thermal,"flicker_noise":flicker}))
}

pub fn checks()->Result<Vec<crate::validation::Check>> {
    // Stoner & Wohlfarth (1948), Phil. Trans. R. Soc. A 240, 599.
    // Approach a metastable branch at 30 degrees from the reverse easy axis.
    let mut branch=1.;
    let angle=PI/6.;
    let mut switching=0.;
    for i in 0..=2000 {
        let field=i as f64/2000.;
        tilt(-field*angle.cos(),field*angle.sin(),1.,&mut branch);
        if branch<0. {switching=field;break;}
    }
    let astroid=(angle.cos().powf(2./3.)+angle.sin().powf(2./3.)).powf(-1.5);
    let strip=Strip {size:[4e-4,20e-6,30e-9],ms:8e5,induced_field:600.,total_field:None,r0:1000.,delta_r:15.,
        carrier_density:8.5e28,strips_per_arm:1,hooge:0.016};
    let bridge=Bridge {supply:1.,temperature:300.,noise_frequency:1.,reversed:false,mismatch:[0.;4]};
    let r=compute(&strip,&bridge,&[[0.,-MU0,0.],[0.,MU0,0.]],&[],&[])?;
    let slope=(r["bridge_voltage"][1].as_f64().unwrap()-r["bridge_voltage"][0].as_f64().unwrap())/2.;
    Ok(vec![
        crate::validation::Check {name:"AMR strip: switching astroid",value:switching,reference:astroid,tolerance:0.001,unit:"H/Hk",seconds:0.},
        crate::validation::Check {name:"AMR bridge: zero-field slope",value:slope,
            reference:strip.delta_r/((strip.r0+strip.delta_r/2.)*r["anisotropy_field"].as_f64().unwrap()),
            tolerance:1e-5,unit:"m/A",seconds:0.}])
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn longitudinal_flip_changes_the_hard_axis_slope() {
        let mut sign=1.;
        let a=tilt(0.,0.1,1.,&mut sign);
        tilt(-2.,0.,1.,&mut sign);
        let b=tilt(0.,0.1,1.,&mut sign);
        assert!((a+b-PI).abs()<1e-12);
    }
}
