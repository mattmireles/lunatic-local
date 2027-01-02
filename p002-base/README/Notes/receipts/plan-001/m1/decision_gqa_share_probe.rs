#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use half::f16;
use kernels::nemotron_decision::PcNdAttn;
use model::nemotron_decision::DecisionSegment;
use vk::{Gpu, Item};

#[test]
fn decision_gqa_share_probe() -> Result<()> {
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
    let seg = g.alloc(4 * std::mem::size_of::<DecisionSegment>() as u64)?;
    let stock = std::fs::read_to_string(std::env::var("ND_STOCK_MSL")?)?;
    let candidate = include_str!("../../vk/metal_shaders/nemotron_decision_attn.metal");
    let sources = [stock.as_str(), candidate];
    let brs = [32u32, 24];
    let heads = [HEADS, HEADS / 2];
    let sg_threads = [256, 384];
    let pipe = |i: usize| {
        let src = sources[i].replace("[[buffer(30)]]", "[[buffer(5)]]");
        g.native_pipe(&src, &[&q, &k, &v, &o[i], &seg], 20, sg_threads[i])
    };
    let pipes = [pipe(0)?, pipe(1)?];
    let mut a = vec![0u32; q_words];
    let mut b = vec![0u32; q_words];

    for n in [257u32, 512, 2048, 4096] {
        let mut segments = vec![DecisionSegment::new(0, n, 0, n, 0, 0)];
        let max_q = if n == 257 {
            segments = vec![
                DecisionSegment::new(3, 18, 1, 57, 59, 82),
                DecisionSegment::new(22, 73, 3, 257, 0, 0),
                DecisionSegment::new(80, 113, 0, 0, 0, 0),
                DecisionSegment::new(116, 257, 61, 64, 111, 257),
            ];
            141u32
        } else {
            n
        };
        let pc = PcNdAttn { n_head: HEADS, n_kv: KV, n_segs: segments.len() as u32, pad: 0, scale: 1.0 / (HD as f32).sqrt() };
        let push = bytemuck::bytes_of(&pc);
        g.write_buf(&seg, bytemuck::cast_slice(&segments))?;
        let words = n as usize * (HEADS * HD / 2) as usize;
        a[..words].fill(0x3c00_3c00);
        for out in &o { g.write_buf(out, bytemuck::cast_slice(&a[..words]))?; }
        let one = |i: usize| Item::Dispatch3(&pipes[i], push, max_q.div_ceil(brs[i]), heads[i], pc.n_segs, true);
        g.run_items(&[one(0), one(1)], 1)?;
        let rec = |i: usize| g.record_items(&(0..REPS).map(|_| one(i)).collect::<Vec<_>>());
        let cmds = [rec(0)?, rec(1)?];
        let mut samples = [[0.0f64; 2]; 2];
        for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            samples[i][j] = g.submit_recorded(&cmds[i])? / REPS as f64;
        }
        g.read_buf(&o[0], bytemuck::cast_slice_mut(&mut a[..words]))?;
        g.read_buf(&o[1], bytemuck::cast_slice_mut(&mut b[..words]))?;
        ensure!(a[..words].iter().any(|&w| w != 0 && w != 0x3c00_3c00), "attention output was not computed");
        let diff = a[..words].iter().zip(&b[..words]).filter(|(x, y)| x != y).count();
        ensure!(diff == 0, "n={n}: {diff}/{words} packed output words differ");
        for i in 0..2 {
            let best = samples[i][0].min(samples[i][1]);
            let groups = segments.iter().map(|s| (s.q_end - s.q_start).div_ceil(brs[i]) * heads[i]).sum::<u32>();
            println!("n={n} variant={i} groups={groups} sample_ms={:.4},{:.4} best_ms={:.4} differing_words={diff}/{words}",
                samples[i][0] * 1000.0, samples[i][1] * 1000.0, best * 1000.0);
        }
    }
    Ok(())
}
