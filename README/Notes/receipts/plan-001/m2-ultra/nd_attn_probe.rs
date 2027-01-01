//! Scratch (not committed): time the decision model's bidirectional attention kernel
//! (`nemotron_decision_attn.metal`) alone at one state length, drained, and report TFLOPS.
//! usage: nd_attn_probe MODEL.gguf N_TOK [trials=3]
//! One segment that covers every token: each of the N_TOK queries attends all N_TOK keys.
use anyhow::Result;
use vk::Item;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let g = gguf::Gguf::open(std::path::Path::new(&args[0]))?;
    let cfg = model::nemotron_decision::NemotronDecisionConfig::from_gguf(&g)?;
    let n_tok: u32 = args[1].parse()?;
    let trials: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let (nh, nkv, hd) = (cfg.n_head, cfg.n_kv, cfg.head_dim);
    let gpu = vk::Gpu::new()?;
    let q_bytes = (n_tok as u64 * nh as u64 * hd as u64 * 2).max(16);
    let kv_bytes = (n_tok as u64 * nkv as u64 * hd as u64 * 2).max(16);
    let b_q = gpu.alloc(q_bytes)?;
    let b_k = gpu.alloc(kv_bytes)?;
    let b_v = gpu.alloc(kv_bytes)?;
    let b_o = gpu.alloc(q_bytes)?;
    let b_seg = gpu.alloc(32)?;
    let seg: Vec<u8> = [0u32, n_tok, 0, n_tok, 0, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    gpu.write_buf(&b_seg, &seg)?;
    let pipe = kernels::nemotron_decision::pipe_nd_attn(&gpu, hd, &b_q, &b_k, &b_v, &b_o, &b_seg)?;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut push = Vec::with_capacity(20);
    for w in [nh, nkv, 1u32, 0u32] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    push.extend_from_slice(&scale.to_le_bytes());
    let gx = n_tok.div_ceil(kernels::nemotron_decision::attn_br_for_hd(hd));
    let items: Vec<Item> = (0..8).map(|_| Item::Dispatch3(&pipe, &push, gx, nh, 1, true)).collect();
    let mut best = f64::MAX;
    for _ in 0..trials {
        best = best.min(gpu.run_items(&items, 1)?);
    }
    let t = best / 8.0;
    let flops = 4.0 * n_tok as f64 * n_tok as f64 * hd as f64 * nh as f64;
    println!(
        "decision attention: {n_tok} tokens, {nh} heads ({nkv} kv), hd {hd}: {:.0} us per layer for all heads, {:.2} TFLOPS",
        t * 1e6,
        flops / t / 1e12
    );
    Ok(())
}
