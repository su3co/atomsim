//! Independent references for the command-line validation suite.
use super::*;
use crate::{grid::Grid, material::Material, model::ModelSpec, validation::Check};
use serde_json::json;

fn geometry(bounds:V, counts:[usize;3], bodies:Value, magnetic:Value) -> Result<Model> {
    let grid=Grid::uniform(mul(bounds,-1.),bounds,counts)?;
    let spec:ModelSpec=serde_json::from_value(json!({"grid":grid,"materials":{"core":{"magnetic":magnetic}},"bodies":bodies}))?;
    Model::build(&spec)
}
fn spheroid(mu:f64,aspect:f64,n:usize)->Result<Model> {
    let mut model=geometry([1.;3],[n;3],json!([{"type":"sphere","center":[0,0,0],"radius":1,"material":"core"}]),
                           json!({"permeability":mu}))?;
    for z in &mut model.grid.z { *z*=aspect; }
    Ok(model)
}
fn loop_at(z:f64)->Vec<V> {
    (0..=96).map(|i| { let p=(i%96) as f64*2.*PI/96.; [p.cos(),p.sin(),z] }).collect()
}
fn coil(paths:Vec<Vec<V>>,wire_radius:f64)->Winding { Winding {paths,wire_radius,turns:1,current:1.} }

pub fn checks() -> Result<Vec<Check>> {
    let mut rows=vec![];
    let mut check=|name,value,reference,tolerance,unit|rows.push(Check {name,value,reference,tolerance,unit,seconds:0.});
    let z=[0.,0.,1.];
    // Osborn (1945), Phys Rev 67, 351, SI factors sum to one.
    for (mu,hn,mn) in [(10.,"sphere mu=10: mean internal H","sphere mu=10: dipole moment"),
                        (1e3,"sphere mu=1000: mean internal H","sphere mu=1000: dipole moment"),
                        (1e5,"sphere mu=100000: mean internal H","sphere mu=100000: dipole moment")] {
        let model=spheroid(mu,1.,32)?;
        let out=solve(&model,z,&[],z)?;
        let body=&out.meta["magnetic_bodies"]["core"];
        let moment=body["moment"][2].as_f64().unwrap();
        // A constant scalar susceptibility converts the integrated dipole
        // to a volume-weighted internal field, including interface cells.
        let hz=moment/(body["volume"].as_f64().unwrap()*(mu-1.));
        check(hn,hz,3./(mu+2.),0.02,"A/m");
        check(mn,moment,4.*PI*(mu-1.)/(mu+2.),0.02,"A m²");
    }
    for (aspect,axial,transverse) in [(2_f64,"prolate: axial factor","prolate: transverse factor"),
                                      (0.5,"oblate: axial factor","oblate: transverse factor")] {
        let e=(1.-1./aspect.powi(2)).abs().sqrt();
        let nz=if aspect>1. { (1.-e*e)*(e.atanh()-e)/e.powi(3) }
            else { (1.+e*e)*(e-e.atan())/e.powi(3) };
        let model=spheroid(11.,aspect,40)?;
        for (dir,reference,name) in [(z,nz,axial),([1.,0.,0.],(1.-nz)/2.,transverse)] {
            let out=solve(&model,dir,&[],dir)?;
            check(name,out.meta["magnetic_bodies"]["core"]["demagnetizing_factor"].as_f64().unwrap(),reference,0.02,"");
        }
    }
    // Chen, Brug & Goldfarb (1991), IEEE Trans Magn 27, 3601, Table V
    // and Eq. 43b (maximum fit error 1.5%). The fluxmetric discrepancies
    // are reported with the grid study on the magnetostatics page.
    let eccentricity=(1.-1./2500_f64).sqrt();
    let osborn=(1.-eccentricity*eccentricity)*(eccentricity.atanh()-eccentricity)/eccentricity.powi(3);
    for (aspect,chi,nm,name) in [(10.,1e4,0.02013,"rod 10: magnetometric factor"),
                                (50.,1e5,osborn*(1.+0.25*(50_f64.log10()-1.)),"rod 50: magnetometric factor")] {
        let axis=|n:i32,r:f64|(-8..=n+8).map(|i|(2.*i as f64/n as f64-1.)*r).collect::<Vec<_>>();
        let grid=Grid::new(axis(12,1.),axis(12,1.),axis(129,aspect))?;
        let spec:ModelSpec=serde_json::from_value(json!({"grid":grid,"materials":{"core":{"magnetic":{"permeability":1.+chi}}},
            "bodies":[{"type":"cylinder","axis":"z","center":[0,0],"span":[-aspect,aspect],"radius":1,"material":"core"}]}))?;
        let rod=Model::build(&spec)?;
        let out=solve_geometry(&rod,z,&[],z,&spec.bodies,exterior_scale())?;
        check(name,out.meta["magnetic_bodies"]["core"]["demagnetizing_factor"].as_f64().unwrap(),nm,0.02,"");
    }
    // Helsing & Perfekt, Appl. Comput. Harmon. Anal. 34 (2013) 445,
    // Table 1, https://arxiv.org/abs/1203.5997, conductor limit.
    let cube=geometry([1.;3],[13;3],json!([{"type":"box","min":[-1,-1,-1],"max":[1,1,1],"material":"core"}]),
                      json!({"permeability":1000001.}))?;
    let out=solve(&cube,z,&[],z)?;
    check("cube: polarizability per volume",out.meta["magnetic_bodies"]["core"]["moment"][2].as_f64().unwrap()/8.,
          3.644305190268,0.02,"");
    let turn=coil(vec![loop_at(0.)],0.001);
    let s=turn.segments()?;
    let h=|z|winding::field(&turn,&s,[0.,0.,z])[2];
    check("turn: axial field",h(0.5),0.5/1.25_f64.powf(1.5),0.001,"A/m");
    let pair=|z|h(z-0.5)+h(z+0.5);
    let analytic=|z:f64|0.5/(1.+z*z).powf(1.5);
    check("Helmholtz pair: drop at 0.2 radius",1.-pair(0.2)/pair(0.),
          1.-(analytic(0.7)+analytic(-0.3))/(2.*analytic(0.5)),0.02,"");
    let sol=coil((0..64).map(|i|loop_at(-1.+(i as f64+0.5)/32.)).collect(),0.001);
    check("finite solenoid: centre field",winding::field(&sol,&sol.segments()?,[0.;3])[2],32./2_f64.sqrt(),0.001,"A/m");
    // Nagaoka, 1909, The inductance coefficients of solenoids, Table I
    // (diameter/length = 1). Wire radius 0.45 pitch, 400 discrete turns.
    let many=coil((0..400).map(|i|loop_at(-1.+(i as f64+0.5)/200.)).collect(),0.9/400.);
    let series=many.segments()?;
    check("close-wound solenoid: Nagaoka inductance",winding::inductance(&many,&series,&many,&series,true),
          MU0*400_f64.powi(2)*PI/2.*0.688423,0.02,"H");
    let other=coil(vec![loop_at(1.)],0.001);
    // Maxwell's elliptic integral expression, DLMF 19.34, k²=4/5.
    check("coaxial turns: mutual inductance",winding::inductance(&turn,&s,&other,&other.segments()?,false),
          MU0*0.39317514837200473,0.001,"H");

    let toroid=|turns:usize,radius:f64|coil((0..turns).map(|i| {
        let a=i as f64*2.*PI/turns as f64;
        [(2.95,-0.55),(2.95,0.55),(4.55,0.55),(4.55,-0.55),(2.95,-0.55)].map(|(r,z)|[r*a.cos(),r*a.sin(),z]).to_vec()
    }).collect(),radius);
    // OpenStax University Physics II, section 12.6, equation 12.27.
    // Keep the wire radius proportional to angular pitch on refinement.
    let turns=640;
    let winding=toroid(turns,0.0125);
    let segments=winding.segments()?;
    check("rectangular toroid: air inductance",winding::inductance(&winding,&segments,&winding,&segments,true),
          MU0*(turns*turns) as f64*1.1*(4.55_f64/2.95).ln()/(2.*PI),0.02,"H");
    let winding=toroid(80,0.025);
    let segments=winding.segments()?;
    let air=winding::inductance(&winding,&segments,&winding,&segments,true);
    for (mu,name) in [(10.,"closed ring mu=10: added inductance"),(1000.,"closed ring mu=1000: added inductance"),
                      (1e5,"closed ring mu=100000: added inductance")] {
        let bodies=json!([{"type":"cylinder","axis":"z","center":[0,0],"span":[-0.5,0.5],"radius":4.5,"inner_radius":3,"material":"core"}]);
        let ring=geometry([5.,5.,0.5],[40,40,2],bodies.clone(),json!({"permeability":mu}))?;
        let shapes=serde_json::from_value::<Vec<_>>(bodies)?;
        let out=solve_geometry(&ring,[0.;3],std::slice::from_ref(&winding),z,&shapes,exterior_scale())?;
        check(name,out.meta["inductance"][0][0].as_f64().unwrap()-air,MU0*6400.*(mu-1.)*1.5_f64.ln()/(2.*PI),0.02,"H");
    }
    // Independent mesh-refinement reference with the discrete winding,
    // finite gap, full leakage and fringing. Reproduce with
    // examples/magnetic_convergence.py --rings (120 x 120 x 12, and 160 x 160 x 16 at mu_r=100000).
    for (mu,reference,name) in [(10.,0.0042961592,"gapped ring mu=10: added inductance"),
                                (1000.,0.084913463,"gapped ring mu=1000: added inductance"),
                                (1e5,0.102453854,"gapped ring mu=100000: added inductance")] {
        let bodies=json!([{"type":"cylinder","axis":"z","center":[0,0],"span":[-0.5,0.5],"radius":4.5,"inner_radius":3,"material":"core"},
                          {"type":"box","min":[0,-0.25,-0.5],"max":[5,0.25,0.5],"material":"void"}]);
        let ring=geometry([5.,5.,0.5],[60,60,6],bodies.clone(),json!({"permeability":mu}))?;
        let shapes=serde_json::from_value::<Vec<_>>(bodies)?;
        let mut probe=winding.clone();probe.current=0.;
        let out=solve_geometry(&ring,[0.;3],&[probe],z,&shapes,exterior_scale())?;
        check(name,out.meta["inductance"][0][0].as_f64().unwrap()-air,reference,0.02,"H");
    }
    // A single circuit threads a slender square frame. Four equal limbs
    // give reluctance 8*r_mean/(mu*A), neglecting the corner correction.
    let outer=4.;let inner=3.9;
    let mut line=vec![-outer,-3.95];
    line.extend((0..=32).map(|i|-inner+2.*inner*i as f64/32.));
    line.extend([3.95,outer]);
    let grid=Grid::new(line.clone(),line,vec![-0.05,0.,0.05])?;
    let spec:ModelSpec=serde_json::from_value(json!({"grid":grid,"materials":{"core":{"magnetic":{"permeability":1e5}}},
        "bodies":[{"type":"box","min":[-4,-4,-0.05],"max":[4,4,0.05],"material":"core"},
                  {"type":"box","min":[-3.9,-3.9,-0.05],"max":[3.9,3.9,0.05],"material":"void"}]}))?;
    let frame=Model::build(&spec)?;
    let drive=coil(vec![vec![[0.,0.,-9.],[0.,0.,9.],[10.,0.,9.],[10.,0.,-9.],[0.,0.,-9.]]],0.1);
    let segment=drive.segments()?;
    let air=winding::inductance(&drive,&segment,&drive,&segment,true);
    let out=solve_geometry(&frame,[0.;3],&[drive],z,&spec.bodies,exterior_scale())?;
    check("square frame: added inductance",out.meta["inductance"][0][0].as_f64().unwrap()-air,
          MU0*(1e5-1.)*0.01/(4.*(outer+inner)),0.02,"H");

    // Two cubic magnets, separated by six widths centre to centre.
    let grid=Grid::uniform([-0.5,-0.5,-0.5],[0.5,0.5,6.5],[1,1,7])?;
    let magnet=|name:&str|Material{name:name.into(),magnetic:Some(Magnetic {remanence:mul(z,MU0),..Default::default()}),..Default::default()};
    let magnets=Model {grid,materials:vec![magnet("first"),magnet("second")],mat:vec![1,0,0,0,0,0,2],fill:vec![1.;7]};
    let out=solve(&magnets,[1.,0.,0.],&[],z)?;
    let body=&out.meta["magnetic_bodies"]["first"];
    check("coaxial magnets: attractive force",body["force"][2].as_f64().unwrap(),3.*MU0/(2.*PI*6_f64.powi(4)),0.01,"N");
    check("permanent magnet: uniform-field torque",body["torque"][1].as_f64().unwrap(),MU0,1e-8,"N m");
    let mut sphere=spheroid(1.,1.,24)?;
    let ms=1000.;
    sphere.materials[0].magnetic=Some(Magnetic{curve:Some(Curve::Tanh { ms,h_scale:100. }),..Default::default()});
    let low=solve(&sphere,mul(z,0.01),&[],z)?;
    let high=solve(&sphere,mul(z,1e5),&[],z)?;
    check("saturating sphere: low-field moment",low.meta["magnetic_bodies"]["core"]["moment"][2].as_f64().unwrap(),
          4.*PI*0.01*10./13.,0.02,"A m²");
    check("saturating sphere: saturation moment",high.meta["magnetic_bodies"]["core"]["moment"][2].as_f64().unwrap(),
          4.*PI*ms/3.,0.02,"A m²");
    Ok(rows)
}

pub fn core_checks()->Result<Vec<Check>> {
    use super::history::{JilesAtherton,history,tape_loss};
    let mut rows=vec![];
    let mut check=|name,value,reference,tolerance,unit|rows.push(Check {name,value,reference,tolerance,unit,seconds:0.});
    // Zhang, Zhang and Li (2023), Materials 16, 2850, Table 1,
    // https://doi.org/10.3390/ma16072850. Numerical fold regression.
    let law=JilesAtherton {ms:8.76e5,a:4.94,k:4.99,c:0.17,alpha:2.37e-5};
    let reversible=JilesAtherton {c:1.,alpha:0.,..law};
    let (_,_,m)=history(reversible,&[0.,2.*law.a],false)?;
    check("core: anhysteretic Langevin limit",m[1],law.ms*(1./2_f64.tanh()-0.5),1e-10,"A/m");
    let field:Vec<_>=(0..=4000).map(|i|3.*(std::f64::consts::TAU*i as f64/200.).sin()).collect();
    let (_,b,_)=history(law,&field,false)?;
    check("core: repeated minor loop closure",b[3950]/b[3750],1.,1e-6,"");
    let (inverse,_,_)=history(law,&b,true)?;
    check("core: inverse loop at peak field",inverse[2250],3.,1e-3,"A/m");
    // Reference areas use an explicit midpoint march in He with the
    // applied field held at a fold (tests/test_wound_core.py).
    for (fit,peak,reference,name) in [(law,20.5,17.73140,"core: folded loop energy"),
            (JilesAtherton {a:40.,k:20.,..law},120.,45.94911,"core: stable loop energy")] {
        let steps=500;
        let drive:Vec<_>=(0..=4*steps).map(|i|peak*(2.*PI*i as f64/steps as f64).sin()).collect();
        let mut path=super::history::Path::default();
        super::history::history_path(fit,&drive,false,Some(&mut path))?;
        let start=path.indices[3*steps];
        let area=path.h[start..].windows(2).zip(path.b[start..].windows(2))
            .map(|(h,b)|0.5*(h[0]+h[1])*(b[1]-b[0])).sum::<f64>();
        check(name,area.abs(),reference,0.005,"J/m³");
    }
    let (depth,loss)=tape_loss(20e-6,1.2e-6,30000.,1e4,0.2)?;
    check("tape: skin depth",depth,(1.2e-6/(PI*1e4*MU0*3e4)).sqrt(),1e-10,"m");
    // Independent numerical average of J(z,t)^2 rho through a tape
    // using Faraday's law E=-z dB/dt.
    let mut heat=0.;
    for i in 0..200 { for j in 0..40 {
        let z=20e-6*((i as f64+0.5)/200.-0.5);
        let e=z*2.*PI*1e4*0.2*(2.*PI*j as f64/40.).cos();
        heat+=e*e/1.2e-6/8000.;
    }}
    check("tape: classical eddy loss",loss,heat,3e-5,"W/m³");
    let r=ring::reduce(&ring::Ring {inner_radius:1.,outer_radius:1.2,height:0.1,sectors:8},&[])?;
    let drop=r.demag[0].iter().sum::<f64>();
    check("ring: internal H for circulating magnetization",1.-1e5*drop,1.,1e-8,"A/m");
    Ok(rows)
}
