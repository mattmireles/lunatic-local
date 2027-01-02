#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use half::f16;
use kernels::nemotron_decision::{PcNdAttn, ND_ATTN_SPV};
use model::nemotron_decision::DecisionSegment;
use vk::{Gpu, Item};

#[test]
fn decision_m1_roofline_probe() -> Result<()> {
    const HEADS: u32 = 32;
    const KV: u32 = 8;
    const HD: u32 = 128;
    const MAX: usize = 4096;
    const REPS: usize = 8;
    let g = Gpu::new()?;
    let q_words = MAX * (HEADS * HD / 2) as usize;
    let kv_words = MAX * (KV * HD / 2) as usize;
    let alloc = |n: usize| g.alloc((n * 4) as u64);
    let init = |n: usize, mut state: u32| -> Result<_> {
        let mut next_half = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f16::from_f32(((state >> 16) as i32 - 32_768) as f32 / 16384.0).to_bits() as u32
        };
        let values: Vec<_> = (0..n).map(|_| next_half() | (next_half() << 16)).collect();
        let b = alloc(n)?;
        g.write_buf(&b, bytemuck::cast_slice(&values))?;
        Ok(b)
    };
    let q = init(q_words, 0x41)?;
    let k = init(kv_words, 0x9a)?;
    let v = init(kv_words, 0xde)?;
    let o = [alloc(q_words)?, alloc(q_words)?];
    let seg = g.alloc(std::mem::size_of::<DecisionSegment>() as u64)?;
    let brs = [32u32, 16];
    let pipe = |i: usize| g.new_pipe(ND_ATTN_SPV, &[&q, &k, &v, &o[i], &seg], 20, 256, &[(0, HD), (1, brs[i])]);
    let pipes = [pipe(0)?, pipe(1)?];
    let pc = PcNdAttn { n_head: HEADS, n_kv: KV, n_segs: 1, pad: 0, scale: 1.0 / (HD as f32).sqrt() };
    let push = bytemuck::bytes_of(&pc);
    let mut a = vec![0u32; q_words];
    let mut b = vec![0u32; q_words];

    for n in [512u32, 2048, 4096] {
        g.write_buf(&seg, bytemuck::bytes_of(&DecisionSegment::new(0, n, 0, n, 0, 0)))?;
        let one = |i: usize| Item::Dispatch3(&pipes[i], push, n.div_ceil(brs[i]), HEADS, 1, true);
        g.run_items(&[one(0), one(1)], 1)?;
        let rec = |i: usize| g.record_items(&(0..REPS).map(|_| one(i)).collect::<Vec<_>>());
        let cmds = [rec(0)?, rec(1)?];
        let mut samples = [[0.0f64; 2]; 2];
        for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            samples[i][j] = g.submit_recorded(&cmds[i])? / REPS as f64;
        }
        let words = n as usize * (HEADS * HD / 2) as usize;
        g.read_buf(&o[0], bytemuck::cast_slice_mut(&mut a[..words]))?;
        g.read_buf(&o[1], bytemuck::cast_slice_mut(&mut b[..words]))?;
        ensure!(a[..words].iter().any(|&w| w != 0), "attention output was all zero");
        let diff = a[..words].iter().zip(&b[..words]).filter(|(x, y)| x != y).count();
        let flops = 4.0 * n as f64 * n as f64 * HD as f64 * HEADS as f64;
        for i in 0..2 {
            let best = samples[i][0].min(samples[i][1]);
            println!("n={n} BR={} sample_ms={:.4},{:.4} best_ms={:.4} TFLOPS={:.4} differing_words={diff}/{words}",
                brs[i], samples[i][0] * 1000.0, samples[i][1] * 1000.0, best * 1000.0, flops / best / 1e12);
        }
    }
    Ok(())
}
