//! The node loop of the GPU kernels (`kernels/cuda/src/rows.rs`) is plain
//! Rust: compiled here for the host and compared with the CPU operator. This
//! checks the indexing and arithmetic that the GPU executes, without a GPU
//! (the launch and memory plumbing is checked by `atomsim-cuda`'s tests).

#[path = "../../../kernels/cuda/src/rows.rs"]
mod rows;

use atomsim_core::blockop::BlockOp;

fn rnd(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn check(nn: [usize; 3], dr: usize, dc: usize, kron: bool, scaled: bool) {
    let mut seed = 0x1234_5678_9abc_def1u64 ^ ((dr * 7 + dc * 3 + kron as usize) as u64);
    let ne = (nn[0] - 1) * (nn[1] - 1) * (nn[2] - 1);
    let nmat = 5;
    let ms = if kron { 64 } else { 64 * dr * dc };
    let table: Vec<f64> = (0..nmat * ms).map(|_| rnd(&mut seed)).collect();
    // a third of the elements are absent
    let eidx: Vec<u32> = (0..ne).map(|e| if e % 3 == 1 { 0 } else { (e % nmat) as u32 + 1 }).collect();
    let escale: Vec<f64> = if scaled { (0..ne).map(|_| 0.2 + rnd(&mut seed).abs()).collect() } else { vec![] };
    let op = BlockOp { nn, dr, dc, kron, eidx: eidx.clone(), escale: escale.clone(), table: table.clone() };
    let n = nn[0] * nn[1] * nn[2];
    let x: Vec<f64> = (0..n * dc).map(|_| rnd(&mut seed)).collect();
    let y = op.apply_vec(&x);
    let flags = (kron as u64) | ((scaled as u64) << 1);
    let one = [1.0f64];
    let scale_ptr = if scaled { escale.as_ptr() } else { one.as_ptr() };
    let mut worst = 0.0f64;
    for node in 0..n {
        let acc = unsafe { rows::node_rows(x.as_ptr(), eidx.as_ptr(), scale_ptr, table.as_ptr(), node, nn[0], nn[1], nn[2], dr, dc, flags) };
        for r in 0..dr {
            worst = worst.max((acc[r] - y[node * dr + r]).abs());
        }
    }
    assert!(worst < 1e-13, "{nn:?} dr {dr} dc {dc} kron {kron} scaled {scaled}: kernel and CPU operator differ by {worst}");
}

#[test]
fn kernel_node_loop_matches_the_cpu_operator() {
    for nn in [[4, 3, 5], [2, 2, 2], [7, 4, 2]] {
        for scaled in [false, true] {
            check(nn, 3, 3, false, scaled); // stiffness
            check(nn, 3, 3, true, scaled); // mass
            check(nn, 1, 1, false, scaled); // scalar fields
            check(nn, 3, 1, false, scaled); // piezoelectric and fluid coupling
            check(nn, 1, 3, false, scaled); // their transposes
            check(nn, 4, 4, false, scaled); // displacement and potential together
        }
    }
}
