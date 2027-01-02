//! Scratch (not committed): time the dense prefill attention kernel (`attn.metal`, `ATTEND_PREFILL`)
//! for one layer, all heads of a model, drained: eight back-to-back dispatches, best of `trials`.
//! usage: attn_pf_probe KV_BEFORE N_Q N_HEAD N_KV HD [trials=5]
//! The prompt is laid out as one prefill chunk: N_Q new queries (the push constant's `meta`) against
//! the KV_BEFORE keys before them (`pos`). FLOP counted as 4 x pairs x hd x heads, where a query
//! sees KV_BEFORE keys on average and the chunk's own keys add half of N_Q.
//! RANGE_TEST=1: every key, query and value is zero except the value at key KV_BEFORE, so each
//! visible key has the same score and the output is 0.5 / (visible keys) (the output gate halves it
//! when its input is zero). Reports how many keys the first and last query of the chunk attend.
use anyhow::Result;
use half::f16;
use vk::Item;

fn main() -> Result<()> {
    let a: Vec<u32> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let (kv_before, n_q, nh, nkv, hd) = (a[0], a[1], a[2], a[3], a[4]);
    let trials = a.get(5).copied().unwrap_or(5);
    let range_test = std::env::var_os("RANGE_TEST").is_some();
    let n_tok = kv_before + n_q;
    let gpu = vk::Gpu::new()?;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let q_bytes = (n_tok * 2 * nh * hd * 4) as u64;
    let kv_bytes = (n_tok * nkv * hd * 2) as u64;
    let b_q = gpu.alloc(q_bytes)?;
    let b_x = gpu.alloc(q_bytes)?; // B is not read by this path
    let b_k = gpu.alloc(kv_bytes)?;
    let b_v = gpu.alloc(kv_bytes)?;
    if range_test {
        let zeros = vec![0u8; q_bytes as usize];
        gpu.write_buf(&b_q, &zeros)?;
        let zeros = vec![0u8; kv_bytes as usize];
        gpu.write_buf(&b_k, &zeros)?;
        let mut v = vec![0u8; kv_bytes as usize];
        for h in 0..nkv {
            for d in 0..hd {
                let off = (((kv_before * nkv + h) * hd + d) * 2) as usize;
                v[off..off + 2].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
            }
        }
        gpu.write_buf(&b_v, &v)?;
    }
    let b_o = gpu.alloc((n_tok * nh * hd * 2) as u64)?;
    let b_s = gpu.alloc(64)?;
    let b_pos = gpu.alloc(16)?;
    let pipe = kernels::attn_pipe_pos(&gpu, &b_q, &b_x, &b_k, &b_v, &b_o, &b_s, &b_pos)?;
    let mut push = Vec::with_capacity(32);
    for w in [2u32, kv_before, n_tok, nh, nkv, hd] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    push.extend_from_slice(&scale.to_le_bytes());
    push.extend_from_slice(&n_q.to_le_bytes());
    let gx = n_q.div_ceil(32) * nh;
    if range_test {
        let items: Vec<Item> = vec![Item::Dispatch2(&pipe, &push, gx, 1, true)];
        gpu.run_items(&items, 1)?;
        let mut out = vec![0u8; (n_q * nh * hd * 2) as usize];
        gpu.read_buf(&b_o, &mut out)?;
        let sample = |row: usize| -> f32 {
            let off = (row * nh as usize) * hd as usize * 2;
            f16::from_bits(u16::from_le_bytes([out[off], out[off + 1]])).to_f32()
        };
        for (row, seen) in [(0usize, kv_before as u64 + 1), ((n_q - 1) as usize, kv_before as u64 + n_q as u64)] {
            let o = sample(row);
            println!(
                "range test: query {row} after {kv_before}: output {o:.7}, so it attends {} keys (expected {seen})",
                if o > 0.0 { (0.5 / o) as u64 } else { 0 }
            );
        }
        return Ok(());
    }
    let run = || -> Result<f64> {
        let items: Vec<Item> = (0..8).map(|_| Item::Dispatch2(&pipe, &push, gx, 1, true)).collect();
        let mut best = f64::MAX;
        for _ in 0..trials {
            best = best.min(gpu.run_items(&items, 1)?);
        }
        Ok(best / 8.0)
    };
    let _ = run()?;
    let t = run()?;
    let pairs = n_q as f64 * (kv_before as f64 + n_q as f64 / 2.0);
    let flops = 4.0 * pairs * hd as f64 * nh as f64;
    println!(
        "attn prefill chunk: {n_q} new tokens after {kv_before}, {nh} heads ({nkv} kv), hd {hd}: {:.0} us per layer for all heads, {:.2} TFLOPS",
        t * 1e6,
        flops / t / 1e12
    );
    Ok(())
}
