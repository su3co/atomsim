//! Synchronously flipped three-axis AMR head with a midscale-biased ADC.
use super::*;
use super::amr::{Strip,Bridge};
use serde::{Deserialize,Serialize};

#[derive(Clone,Debug,Deserialize,Serialize)]
pub struct Head {
    pub sensitive_axes:[V;3], pub easy_axes:[V;3],
    pub gains:V, pub gain_tc:V, pub offsets:V, pub offset_tc:V,
    pub adc_span:f64, pub bits:u32, pub sample_rate:f64, pub adc_rms:f64, pub input_noise:f64,
}

fn unit(v:V)->Result<V> {
    ensure!(norm(v)>1e-12,"each head axis needs a direction");
    Ok(mul(v,1./norm(v)))
}
fn digitize(value:f64,span:f64,bits:u32)->(u32,f64) {
    let count=1u32<<bits;
    let lsb=span/count as f64;
    let code=((value+span/2.)/lsb).floor().clamp(0.,(count-1) as f64) as u32;
    (code,(code as f64+0.5)*lsb-span/2.)
}
pub fn compute(strip:&Strip,bridge:&Bridge,head:&Head,fields:&[V])->Result<Value> {
    ensure!(head.adc_span>0. && (2..=30).contains(&head.bits) && head.sample_rate>0.
        && head.adc_rms>=0. && head.input_noise>=0.,"invalid converter or noise parameters");
    let mut volts=vec![[0.;3];fields.len()];
    let mut codes=vec![[0;3];fields.len()];
    let mut scale=[0.;3]; let mut noise=[0.;3]; let mut offset=[0.;3];
    let dt=bridge.temperature-293.15;
    for i in 0..3 {
        let sense=unit(head.sensitive_axes[i])?;
        let easy=unit(sub(head.easy_axes[i],mul(sense,dot(sense,head.easy_axes[i]))))?;
        let gain=head.gains[i]*(1.+dt*head.gain_tc[i]);
        ensure!(gain>0.,"gain must be positive throughout operating temperatures");
        let mut local=vec![[0.,-1e-9,0.],[0.,1e-9,0.],[0.;3]];
        local.extend(fields.iter().map(|&b|[dot(easy,b),dot(sense,b),0.]));
        let read=|reversed|super::amr::compute(strip,&Bridge{reversed,..bridge.clone()},&local,&[],&[]);
        let set=read(false)?; let reset=read(true)?;
        let amplitude=|j:usize|0.5*gain*(set["bridge_voltage"][j].as_f64().unwrap()
                                        -reset["bridge_voltage"][j].as_f64().unwrap());
        scale[i]=(amplitude(1)-amplitude(0))/2e-9;
        ensure!(scale[i]>0.,"head needs nonzero magnetic sensitivity");
        offset[i]=head.offsets[i]+dt*head.offset_tc[i];
        // adc_rms is total per-conversion rms noise including quantization.
        let converter=head.adc_rms.max(head.adc_span/(1u32<<head.bits) as f64/12f64.sqrt());
        noise[i]=gain*set["johnson_noise"][2].as_f64().unwrap()
            .hypot(set["flicker_noise"][2].as_f64().unwrap())
            .hypot(head.input_noise).hypot(converter/gain*(2./head.sample_rate).sqrt())/scale[i];
        for j in 0..fields.len() {
            let (code,v)=digitize(amplitude(j+3)+offset[i],head.adc_span,head.bits);
            codes[j][i]=code; volts[j][i]=v;
        }
    }
    Ok(json!({"codes":codes,"sample_voltage":volts,"scale":scale,"offset_voltage":offset,"noise_density":noise}))
}
pub fn checks()->Vec<crate::validation::Check> {
    let (code,v)=digitize(-0.5,4.,12);
    vec![crate::validation::Check {name:"head ADC: offset-binary code",value:code as f64,reference:1536.,tolerance:1e-12,unit:"count",seconds:0.},
         crate::validation::Check {name:"head ADC: bin centre",value:v,reference:-0.5+1./2048.,tolerance:1e-12,unit:"V",seconds:0.}]
}
