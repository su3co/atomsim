//! Inductive and motional pickup in small alternating fields.
use super::*;
use crate::grid::Grid;
use num_complex::Complex64;
use serde::{Deserialize,Serialize};
const KB:f64=1.380649e-23;

#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct SearchCoil {
    pub area:f64, pub resistance:f64, pub inductance:f64, pub capacitance:f64,
    pub load:f64, pub temperature:f64, pub voltage_noise:f64, pub current_noise:f64,
    #[serde(default)] pub feedback:Option<FluxFeedback>,
}

/// Opposing winding driven by the output of a flat, ideal voltage amplifier.
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct FluxFeedback {
    pub gain:f64, pub resistance:f64, pub inductance:f64, pub mutual:f64, pub area:f64,
}
impl SearchCoil {
    pub fn response(&self,frequencies:&[f64])->Result<Value> {
        let s=self;
        ensure!(s.area>0. && s.resistance>0. && s.inductance>0. && s.capacitance>=0. && s.load>0.
                && s.temperature>0. && s.voltage_noise>=0. && s.current_noise>=0.,"invalid search coil");
        if let Some(fb)=&s.feedback {
            ensure!(fb.gain>0. && fb.resistance>0. && fb.inductance>0. && fb.area.is_finite()
                    && fb.mutual>=0. && fb.mutual<=s.inductance.sqrt()*fb.inductance.sqrt(),
                    "flux feedback requires positive gain, resistance and self-inductance, and coupling between zero and one");
        }
        let mut gain=vec![]; let mut noise=vec![];
        for &f in frequencies {
            ensure!(f>0.,"search coil needs a positive frequency");
            let w=2.*PI*f;
            let z=Complex64::new(s.resistance,w*s.inductance);
            let y=Complex64::new(1./s.load,w*s.capacitance);
            if let Some(fb)=&s.feedback {
                let jw=Complex64::new(0.,w);
                // Eliminate the secondary current from the two winding equations.
                // The same applied field induces a voltage in each winding.
                let reflected=jw*fb.mutual/Complex64::new(fb.resistance,w*fb.inductance);
                let input_z=z-reflected*jw*fb.mutual;
                let passive=1.+input_z*y;
                let emf=jw*(s.area-reflected*fb.area);
                let transfer=fb.gain*emf/(passive+fb.gain*reflected);
                let thermal=4.*KB*s.temperature;
                let series=thermal*(s.resistance+reflected.norm_sqr()*fb.resistance);
                let shunt=input_z.norm_sqr()*(thermal/s.load+s.current_noise.powi(2));
                let amplifier=passive.norm_sqr()*s.voltage_noise.powi(2);
                gain.push([transfer.re,transfer.im]);
                noise.push((series+shunt+amplifier).sqrt()/emf.norm());
                continue;
            }
            let divider=1./(1.+z*y);
            let transfer=w*s.area*Complex64::i()*divider;
            let es=(4.*KB*s.temperature*s.resistance).sqrt()*divider.norm();
            let ishunt=(4.*KB*s.temperature/s.load+s.current_noise.powi(2)).sqrt();
            noise.push(es.hypot(ishunt*(z*divider).norm()).hypot(s.voltage_noise)/transfer.norm());
            gain.push([transfer.re,transfer.im]);
        }
        Ok(json!({"transfer":gain,"noise_density":noise}))
    }
}

#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Lorentz {
    pub paths:Vec<Vec<V>>, pub direction:V,
    /// Peak sinusoidal carrier current in amperes.
    pub current:f64, pub q:f64, pub temperature:f64,
    /// Moving terminal, positive pickup terminal, negative pickup terminal.
    pub pickup:[usize;3],
}
fn weights(grid:&Grid,p:V)->[(usize,f64);8] {
    let ix:[usize;3]=from_fn(|a|grid.axis(a).partition_point(|&v|v<=p[a]).saturating_sub(1).min(grid.ne()[a]-1));
    let e=grid.elem(ix[0],ix[1],ix[2]);
    let h=grid.elem_size(e);
    let local:V=from_fn(|a|(p[a]-grid.axis(a)[ix[a]])/h[a]);
    let nodes=grid.elem_nodes(e);
    from_fn(|n|(nodes[n],(0..3).map(|a|if n&(1<<a)!=0 {local[a]}else{1.-local[a]}).product()))
}
fn forces(grid:&Grid,shapes:&[Vec<f64>],paths:&[Vec<V>],axis:V,scale:f64)->Result<Vec<f64>> {
    ensure!(norm(axis)>0. && !paths.is_empty(),"specify a field axis and at least one path");
    let axis=mul(axis,1./norm(axis));
    let mut out=vec![0.;shapes.len()];
    for path in paths {
        ensure!(path.len()>1,"a current path needs at least two points");
        ensure!(path.iter().all(|&p|(0..3).all(|a| (grid.min()[a]..=grid.max()[a]).contains(&(p[a]*scale)))),
                "a Lorentz path leaves the mechanical grid");
        for ends in path.windows(2) {
            let start=mul(ends[0],scale); let dl=mul(sub(ends[1],ends[0]),scale);
            let force=cross(dl,axis);
            let mut cuts=vec![0.,1.];
            for a in 0..3 { if dl[a]!=0. {
                cuts.extend(grid.axis(a).iter().map(|&x|(x-start[a])/dl[a]).filter(|&t|t>0. && t<1.));
            }}
            cuts.sort_by(f64::total_cmp); cuts.dedup();
            // Trilinear interpolation along each segment is at most cubic.
            for pair in cuts.windows(2) {
                let half=(pair[1]-pair[0])/2.; let mid=pair[0]+half;
                for t in [mid-half/3f64.sqrt(),mid+half/3f64.sqrt()] {
                    for (n,weight) in weights(grid,add(start,mul(dl,t))) {
                        for (f,shape) in out.iter_mut().zip(shapes) {
                            *f+=half*weight*dot(force,from_fn(|a|shape[3*n+a]));
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
impl Lorentz {
    pub fn response(&self,grid:&Grid,shapes:&[Vec<f64>],lambda:&[f64],dc:&[Vec<Vec<f64>>],scale:f64)->Result<Value> {
        ensure!(self.q>0. && self.current!=0. && self.temperature>0. && !dc.is_empty() &&
                self.pickup.iter().all(|&k|k<dc[0].len()) && lambda.iter().all(|&k|k>0.),"invalid Lorentz readout");
        let f=forces(grid,shapes,&self.paths,self.direction,scale)?;
        let [drive,pos,neg]=self.pickup;
        let mut cap=vec![]; let mut brownian=vec![];
        for &l in lambda {
            let mut signal=Complex64::default(); let mut thermal=0.;
            for i in 0..lambda.len() {
                let damp=lambda[i].sqrt()/self.q;
                let x=(dc[i][pos][drive]-dc[i][neg][drive])/Complex64::new(lambda[i]-l,l.sqrt()*damp);
                signal+=x*f[i]*self.current;
                thermal+=4.*KB*self.temperature*damp*x.norm_sqr();
            }
            cap.push([signal.re,signal.im]);
            brownian.push(if signal.norm()>0. {Some((2.*thermal).sqrt()/signal.norm())} else {None});
        }
        Ok(json!({"force_per_amp_tesla":f,"capacitance_per_tesla":cap,"brownian_field":brownian}))
    }
}
pub fn checks()->Result<Vec<crate::validation::Check>> {
    let coil=SearchCoil{area:2.,resistance:100.,inductance:1.,capacitance:0.,load:1e20,temperature:300.,voltage_noise:0.,current_noise:0.,feedback:None};
    let transfer=coil.response(&[10.])?["transfer"][0][1].as_f64().unwrap();
    // At omega=1 the two winding equations reduce to (3 + 3.5j)V = 2 + 10j
    // for the output voltage under one tesla. All values are chosen circuit inputs.
    let coupled=SearchCoil{area:3.,resistance:2.,inductance:4.,capacitance:0.25,load:4.,
        feedback:Some(FluxFeedback{gain:4.,resistance:2.,inductance:2.,mutual:2.,area:1.}),..coil};
    let induced=coupled.response(&[1./(2.*PI)])?["transfer"][0][0].as_f64().unwrap();
    let grid=Grid::uniform([0.;3],[1.;3],[3;3])?;
    let shape=(0..grid.n_nodes()).flat_map(|n|[0.,-grid.node_pos(n)[0],0.]).collect();
    let f=forces(&grid,&[shape],&[vec![[0.,0.5,0.5],[1.,0.5,0.5]]],[0.,0.,1.],1.)?[0];
    Ok(vec![
        crate::validation::Check{name:"search coil: Faraday sensitivity",value:transfer,reference:40.*PI,tolerance:1e-9,unit:"V/T",seconds:0.},
        crate::validation::Check{name:"search coil: coupled feedback in-phase voltage",value:induced,reference:164./85.,tolerance:1e-9,unit:"V/T",seconds:0.},
        crate::validation::Check{name:"Lorentz force: linear displacement mode",value:f,reference:0.5,tolerance:1e-12,unit:"m",seconds:0.}])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shorted_secondary_noise_and_feedback_phase() -> Result<()> {
        let coil=SearchCoil{area:3.,resistance:2.,inductance:4.,capacitance:0.25,load:4.,
            temperature:300.,voltage_noise:1e-9,current_noise:2e-12,
            feedback:Some(FluxFeedback{gain:4.,resistance:2.,inductance:2.,mutual:2.,area:1.})};
        let r=coil.response(&[1./(2.*PI)])?;
        // Reflected voltage ratio (1+j)/2, effective Z=3+3j ohm,
        // series signal 0.5+2.5j V/T. Independent sources add in power.
        let expected=((4.*KB*300.*(3.+18./4.)+18.*(2e-12_f64).powi(2)+3.25e-18)/6.5).sqrt();
        assert!((r["noise_density"][0].as_f64().unwrap()/expected-1.).abs()<1e-12);
        assert!((r["transfer"][0][1].as_f64().unwrap()-92./85.).abs()<1e-12);
        Ok(())
    }

    #[test]
    fn brownian_density_uses_rms_carrier_force() -> Result<()> {
        let grid=Grid::uniform([0.;3],[1.;3],[2;3])?;
        let shape=(0..grid.n_nodes()).flat_map(|_|[0.,-1.,0.]).collect();
        let sensor=Lorentz{paths:vec![vec![[0.,0.5,0.5],[1.,0.5,0.5]]],direction:[0.,0.,1.],
            current:2.,q:5.,temperature:300.,pickup:[0,1,2]};
        let dc=vec![vec![vec![0.;3],vec![1.,0.,0.],vec![-1.,0.,0.]]];
        let response=sensor.response(&grid,&[shape],&[100.],&dc,1.)?;
        let expected=(4.*KB*300.*10./5.).sqrt()/(2./2f64.sqrt());
        assert!((response["brownian_field"][0].as_f64().unwrap()/expected-1.).abs()<1e-12);
        Ok(())
    }
}
