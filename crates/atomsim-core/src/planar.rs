//! Matrices for the two modes of a planar proof mass, expressed in the
//! measured x and y displacements of a region of the mass.
use crate::mech::{Mech, ModalResult};
use crate::model::Region;
use crate::sparse::dot;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

fn inverse(h: [[f64; 2]; 2]) -> Result<[[f64; 2]; 2]> {
    let [[a,b],[c,d]] = h;
    let det = a*d-b*c;
    ensure!(det.abs() > 1e-10*a.hypot(c)*b.hypot(d), "the selected modes do not span two independent in-plane translations");
    Ok([[d/det,-b/det],[-c/det,a/det]])
}

pub fn project(mech: &Mech, modes: &ModalResult, region: &Region) -> Result<Value> {
    ensure!(modes.shapes.len() >= 2, "planar projection needs two modes");
    let nodes = region.nodes(mech.model, Some(&mech.active))?;
    ensure!(!nodes.is_empty(), "the planar displacement region selects no solid nodes");
    let h = std::array::from_fn(|a| std::array::from_fn(|i| nodes.iter().map(|n| modes.shapes[i][3*n+a]).sum::<f64>()/nodes.len() as f64));
    let inv = inverse(h)?;
    // Columns are the full displacement fields for unit x or y motion
    // at the pickup. Project the full operators independently of lambda.
    let u: [Vec<f64>; 2] = std::array::from_fn(|j| modes.shapes[0].iter().zip(&modes.shapes[1]).map(|(a,b)| a*inv[0][j]+b*inv[1][j]).collect());
    let project = |op: &crate::blockop::BlockOp<f64>| -> [[f64;2];2] {
        let v = u.each_ref().map(|col| op.apply_vec(col));
        std::array::from_fn(|i| std::array::from_fn(|j| dot(&u[i],&v[j])))
    };
    Ok(json!({"pickup": h, "stiffness":project(&mech.k), "mass":project(&mech.m), "coriolis_z":mech.coriolis(&u[1],&u[0])[2]}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn translating_axes_and_dependent_modes() {
        let h = [[0.8, -1.2], [0.6, 1.6]];
        let u = inverse(h).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let value = h[i][0]*u[0][j]+h[i][1]*u[1][j];
                assert!((value - if i == j {1.0} else {0.0}).abs() < 1e-14);
            }
        }
        assert!(inverse([[1.0,2.0],[0.0,0.0]]).is_err());
    }
}
