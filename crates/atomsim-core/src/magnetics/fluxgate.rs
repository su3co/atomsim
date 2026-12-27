//! Sample the second harmonic of the physical pickup voltage. The drive,
//! pickup and compensation winding order is common to the circuit export.
use super::{MU0,ring::{Ring,reduce,RingDrive,CoreLaw},history::JilesAtherton,Winding};
use anyhow::{Result,ensure};
use serde::{Deserialize,Serialize};
use num_complex::Complex64;
use std::f64::consts::TAU;

#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Excitation {
    pub frequency:f64, pub peak:f64, pub fields:Vec<f64>, pub samples:usize, pub periods:usize,
    #[serde(default)] pub imbalance:f64,
    #[serde(default)] pub shock:f64,
    #[serde(default)] pub feedback_current:f64,
}
pub fn spectrum(values:&[f64])->Vec<Complex64> {
    let n=values.len();
    if n==0 { return vec![]; }
    let mut bins:Vec<_>=values.iter().map(|&x|Complex64::new(x,0.)).collect();
    let fft=rustfft::FftPlanner::new().plan_fft_forward(n);
    fft.process(&mut bins);
    bins.truncate(n/2+1);
    for (k,bin) in bins.iter_mut().enumerate() {
        let scale=if k==0 || 2*k==n {1.} else {2.};
        *bin*=scale/n as f64;
    }
    bins
}
pub struct Acquisition {
    pub pickup:Vec<f64>, pub spectra:Vec<f64>, pub saturation:Vec<f64>,
}
pub fn acquire(ring:&Ring,windings:&[Winding],law:JilesAtherton,ex:&Excitation)->Result<Acquisition> {
    ensure!(windings.len()==3 && ex.frequency>0. && ex.peak>0. && ex.samples>=16 && ex.periods>=2 && !ex.fields.is_empty(),"fluxgate needs drive, pickup and feedback windings, positive excitation, at least two periods and 16 samples per period");
    let rom=reduce(ring,windings)?;
    let n=ex.samples;
    let count=ex.periods.checked_mul(n).and_then(|x|x.checked_add(1)).ok_or_else(||anyhow::anyhow!("sample count overflows"))?;
    let time:Vec<_>=(0..count).map(|i|i as f64/(n as f64*ex.frequency)).collect();
    let signals:Vec<_>=(0..count).map(|i|{
        let s=(TAU*(i%n) as f64/n as f64).sin();
        vec![ex.peak*(s+ex.imbalance*s.abs()),0.,ex.feedback_current]
    }).collect();
    let mut trace=Acquisition {pickup:vec![],spectra:vec![],saturation:vec![]};
    for &b in &ex.fields {
        let external=(0..count).map(|i|[(b+if i<n {ex.shock} else {0.})/MU0,0.,0.]).collect();
        let drive=RingDrive {law:CoreLaw::Hysteretic(law),time:time.clone(),signals:signals.clone(),
                             external,resistance:vec![None;3]};
        let r=rom.simulate(&drive)?;
        let start=count-n-1;
        let pickup:Vec<f64>=(start..start+n).map(|i|r.volts[3*i+1]).collect();
        let peak=(0..ring.sectors).map(|j|(start..start+n).map(|i|r.magnetization[i*ring.sectors+j].abs()).fold(0.,f64::max))
                                .fold(f64::INFINITY,f64::min)/law.ms;
        trace.saturation.push(peak);
        trace.spectra.extend(spectrum(&pickup).iter().flat_map(|v|[v.re,v.im]));
        trace.pickup.extend(pickup);
    }
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spectrum_uses_peak_volts_and_cosine_phase() {
        let v:Vec<_>=(0..128).map(|i|0.3+0.7*(2.*TAU*i as f64/128.+0.4).cos()).collect();
        let s=spectrum(&v);
        assert!((s[2]-Complex64::from_polar(0.7,0.4)).norm()<1e-12);
        assert!((s[0].re-0.3).abs()<1e-12);
    }
}
