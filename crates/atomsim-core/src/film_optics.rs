//! Coherent plane-wave optics of isotropic layers in air (n + i k).
use anyhow::{ensure, Result};
pub use num_complex::Complex64 as Index;
use Index as C;
use std::f64::consts::TAU;

/// Power absorbed by a stack, with a dimensionless shunt admittance Z0/R
/// at each interface. Compose scattering amplitudes from the exit inwards:
/// propagation in a passive, opaque layer remains bounded.
pub fn absorptance(wavelength: f64, layers: &[(C,f64)], sheets: &[f64], mu: f64, tm: bool) -> Result<f64> {
    ensure!(wavelength.is_finite() && wavelength>0. && mu>0. && mu<=1., "invalid wavelength or incidence cosine");
    ensure!(sheets.len()==layers.len()+1 && sheets.iter().all(|s| s.is_finite() && *s>=0.), "expected a nonnegative sheet admittance at each interface");
    let air = C::new(if tm {1./mu} else {mu},0.);
    let (mut right,mut reflection,mut transmission) = (air,C::ZERO,C::ONE);
    for i in (0..sheets.len()).rev() {
        let (left,phase) = if i==0 { (air,C::ONE) } else {
            let (index,thickness) = layers[i-1];
            ensure!(index.re.is_finite() && index.re>0. && index.im.is_finite() && index.im>=0. && thickness.is_finite() && thickness>=0., "invalid passive layer");
            let kz = (index*index-(1.-mu*mu)).sqrt();
            ensure!(kz.norm()>0., "layer at its exact critical angle");
            (if tm { index*index/kz } else { kz }, (C::I*kz*(TAU*thickness/wavelength)).exp())
        };
        let den = left+right+sheets[i];
        let r = (left-right-sheets[i])/den;
        let back = (right-left-sheets[i])/den;
        let t = 2.*left/den;
        let cavity = 1.-back*reflection;
        transmission *= t*phase/cavity;
        reflection = phase*phase*(r+(2.*right/den)*t*reflection/cavity);
        right = left;
    }
    Ok((1.-reflection.norm_sqr()-transmission.norm_sqr()).clamp(0.,1.))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn air_spacer_does_not_change_resistive_sheet_absorption() {
        for tm in [true,false] {
            let mu = 0.7;
            let y = if tm {1./mu} else {mu};
            let a = absorptance(1e-6,&[(C::ONE,0.3e-6)],&[0.,1.4],mu,tm).unwrap();
            assert!((a-4.*y*1.4/(2.*y+1.4).powi(2)).abs()<1e-12);
        }
    }
}
