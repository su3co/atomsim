//! Coupled charge and heat conservation on trilinear bricks. Currents
//! entering the body are positive. Heat flux includes transported Peltier heat.
use super::{Conduction, Thermal, ThermalBc};
use crate::blockop::number_free;
use crate::element::{gauss_points, shape};
use crate::estat::Terminal;
use crate::linsolve::Direct;
use crate::material::T_REF;
use crate::model::Model;
use anyhow::{Result, ensure, bail};

pub struct Fields {
    pub temperature: Vec<f64>,
    pub potential: Vec<f64>,
    pub volts: Vec<f64>,
    pub currents: Vec<f64>,
    pub heat_reaction: Vec<f64>,
    pub joule: Vec<f64>,
    pub thomson: Vec<f64>,
    pub peltier_flux: Vec<[f64;3]>,
    pub power: f64,
}

fn dot(x: [f64;3], y: [f64;3]) -> f64 { x[0]*y[0]+x[1]*y[1]+x[2]*y[2] }

pub struct Coupled<'m> {
    thermal: Thermal<'m>,
    conductor: Conduction<'m>,
    /// Free lattice numbering, and its contraction onto equipotential electrodes.
    free: Vec<i32>,
    merged: Vec<usize>,
    n_unknown: usize,
    fixed_v: Vec<f64>,
    terminal_node: Vec<usize>,
}

impl<'m> Coupled<'m> {
    pub fn new(model: &'m Model, terminals: &[Terminal]) -> Result<Self> {
        ensure!(terminals.iter().any(|t| !t.floating), "provide a potential reference");
        let driven: Vec<_> = terminals.iter().map(|t| Terminal { floating:false, ..t.clone() }).collect();
        let conductor = Conduction::new(model,&driven)?;
        let mut thermal = Thermal::new(model)?;
        thermal.reference = 0.;
        ensure!((0..model.grid.n_elems()).all(|e| conductor.k.eidx[e]==0 || thermal.k.eidx[e]!=0),
                "every electrical conductor needs thermal conductivity");
        let mut terminal_node = Vec::new();
        for (t,term) in terminals.iter().enumerate() {
            let nodes = term.region.nodes(model,Some(&conductor.active))?;
            ensure!(nodes.iter().all(|n| conductor.term[*n]==t as i32),"electrical terminals overlap");
            terminal_node.push(nodes[0]);
        }
        let movable: Vec<_> = conductor.active.iter().zip(&conductor.term).map(|(&on,&t)| on && (t<0 || terminals[t as usize].floating)).collect();
        let (free,_) = number_free(&movable);
        let fixed_v = conductor.term.iter().map(|&t| if t>=0 && !terminals[t as usize].floating {terminals[t as usize].voltage} else {0.}).collect();
        let mut first = vec![None;terminals.len()];
        let mut n_unknown = 0;
        let mut merged = Vec::new();
        for (&on,&t) in movable.iter().zip(&conductor.term) {
            if !on { continue; }
            if t>=0 {
                if let Some(idx) = first[t as usize] { merged.push(idx); continue; }
                first[t as usize] = Some(n_unknown);
            }
            merged.push(n_unknown);
            n_unknown += 1;
        }
        Ok(Self { thermal,conductor,free,merged,n_unknown,fixed_v,terminal_node })
    }

    fn transport(&self,t: &[f64]) -> Result<(Fields,Vec<f64>)> {
        let cond = &self.conductor;
        let model = cond.model;
        let g = &model.grid;
        let mut op = cond.k.clone();
        let mut emf = vec![0.;t.len()];
        for e in 0..g.n_elems() {
            if op.eidx[e]==0 { continue; }
            let mat = model.material(e).unwrap();
            let nodes = g.elem_nodes(e);
            let temp = nodes.map(|n| t[n]);
            let avg = temp.iter().sum::<f64>()/8.;
            let factor = 1.+mat.tc_resistivity*(avg-T_REF);
            ensure!(factor>0.,"nonpositive resistivity at {avg} K");
            op.escale[e] /= factor;
            let weight = mat.conductivity*op.escale[e]*g.elem_volume(e)/8.;
            for xi in gauss_points() {
                let (n,b) = shape(g.elem_size(e),xi);
                let tq = (0..8).map(|i| n[i]*temp[i]).sum();
                let gt = std::array::from_fn(|a| (0..8).map(|i| b[i][a]*(temp[i]-avg)).sum());
                let s = mat.thermopower(tq)[0];
                for i in 0..8 { emf[nodes[i]] += weight*s*dot(b[i],gt); }
            }
        }
        let mut v = self.fixed_v.clone();
        if self.n_unknown>0 {
            let n = self.merged.len();
            let k = op.assemble(&self.free,&self.free,n,n).merged(&self.merged,self.n_unknown);
            let kv = op.apply_vec(&v);
            let mut rhs = vec![0.;self.n_unknown];
            for (i,&j) in self.free.iter().enumerate() {
                if j>=0 { rhs[self.merged[j as usize]] -= kv[i]+emf[i]; }
            }
            let sol = Direct::cholesky(&k)?.solve(&rhs);
            for (i,&j) in self.free.iter().enumerate() {
                if j>=0 { v[i]=sol[self.merged[j as usize]]; }
            }
        }
        let mut currents = vec![0.;cond.terminals.len()];
        for (i,kv) in op.apply_vec(&v).iter().enumerate() {
            if cond.term[i]>=0 { currents[cond.term[i] as usize] += kv+emf[i]; }
        }
        let volts: Vec<_> = self.terminal_node.iter().map(|&i| v[i]).collect();
        let power = volts.iter().zip(&currents).map(|(a,b)| a*b).sum();
        let mut heat = vec![0.;t.len()];
        let ne = g.n_elems();
        let (mut joule,mut thomson,mut peltier_flux) = (vec![0.;ne],vec![0.;ne],vec![[0.;3];ne]);
        for e in 0..ne {
            if op.eidx[e]==0 { continue; }
            let mat = model.material(e).unwrap();
            let nodes = g.elem_nodes(e);
            let fill = model.fill[e] as f64;
            let sigma = mat.conductivity*op.escale[e]/fill;
            let weight = g.elem_volume(e)*fill/8.;
            for xi in gauss_points() {
                let (n,b) = shape(g.elem_size(e),xi);
                let tq = (0..8).map(|i| n[i]*t[nodes[i]]).sum();
                let [s,pi,tau] = mat.thermopower(tq);
                let grad = |field: &[f64]| -> [f64;3] { std::array::from_fn(|a|
                    (0..8).map(|i| b[i][a]*(field[nodes[i]]-field[nodes[0]])).sum()) };
                let (gv,gt) = (grad(&v),grad(t));
                let j = std::array::from_fn(|a| -sigma*(gv[a]+s*gt[a]));
                let transported = j.map(|a| pi*a);
                joule[e] += dot(j,j)/(8.*sigma);
                thomson[e] -= tau*dot(j,gt)/8.;
                for a in 0..3 { peltier_flux[e][a] += transported[a]/8.; }
                // div q = J.E, q = -k grad T + Pi J. Conservative assembly
                // includes the interfacial Peltier term without differentiating S.
                for i in 0..8 { heat[nodes[i]] += weight*(-n[i]*dot(j,gv)+dot(b[i],transported)); }
            }
        }
        Ok((Fields { temperature:t.to_vec(),potential:v,volts,currents,power,joule,thomson,peltier_flux,heat_reaction:vec![] },heat))
    }

    pub fn advance(&self,bcs: &[ThermalBc],old: &[f64],dt: Option<f64>) -> Result<Fields> {
        let th = &self.thermal;
        let mut setup = th.setup(bcs,None)?;
        ensure!(dt.is_some() || th.active.iter().zip(&setup.free).any(|(a,f)| *a && !*f)
                || setup.hdiag.iter().any(|&x| x>0.) || !setup.radiation.is_empty(),"steady heat transport needs a heat sink");
        let applied = setup.q.clone();
        let step = dt.map(|d| (old,d));
        let mut t = old.to_vec();
        for i in 0..t.len() { if !setup.free[i] { t[i]=setup.prescribed[i]; } }
        for _ in 0..300 {
            ensure!(t.iter().zip(&th.active).all(|(v,a)| !*a || v.is_finite() && *v>0.),"thermoelectric temperatures must be positive kelvin");
            let (mut state,source) = self.transport(&t)?;
            for i in 0..t.len() { setup.q[i]=applied[i]+source[i]; }
            let k = th.conductivity_at(&t);
            let residual = th.full_residual(&setup,&k,&t,step);
            let imbalance = residual.iter().zip(&setup.free).filter(|(_,f)| **f).map(|(r,_)| r.abs()).fold(0.,f64::max);
            let scale = residual.iter().chain(&setup.q).map(|r| r.abs()).fold(1e-30,f64::max);
            // Include roundoff in applying a conductivity matrix to absolute kelvin.
            let rounding = k.diagonal().iter().zip(&t).map(|(a,b)| (a*b).abs()).fold(0.,f64::max)*3e-15;
            if imbalance <= 1e-10*scale+rounding {
                state.heat_reaction = residual.iter().zip(&setup.free).map(|(r,f)| if *f {0.} else {*r}).collect();
                return Ok(state);
            }
            let next = th.balance(&setup,t.clone(),step)?;
            for i in 0..t.len() { t[i] += 0.7*(next[i]-t[i]); }
        }
        bail!("coupled thermoelectric fields did not reach heat balance in 300 iterations")
    }
}

#[cfg(test)]
mod tests {
    use crate::Material;
    #[test]
    fn kelvin_relations_for_temperature_dependent_thermopower() {
        let mut leg = Material::default();
        leg.seebeck=[-75e-6,0.43e-6];
        let t = 318.;
        let [s,pi,tau] = leg.thermopower(t);
        let slope = leg.thermopower(t+0.5)[0]-leg.thermopower(t-0.5)[0];
        assert!((pi-t*s).abs()<1e-15 && (tau-t*slope).abs()<1e-15);
    }
}
