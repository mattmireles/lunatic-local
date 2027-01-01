//! Scratch (not committed): the dense prefill attention kernel of this checkout against the stock
//! kernel from a file, on the same random buffers: every packed output word compared, then both timed.
//! usage: attn_pf_words STOCK.metal KV_BEFORE N_Q [trials=3]
use anyhow::Result;
use half::f16;
use vk::Item;


fn words(g: &vk::Gpu, n: usize, seed: u32) -> Result<vk::Buf> {
    let mut state = seed;
    let mut next_half = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f16::from_f32(((state >> 16) as i32 - 32_768) as f32 / 8192.0).to_bits() as u32
    };
    let values: Vec<u32> = (0..n).map(|_| next_half() | (next_half() << 16)).collect();
    let b = g.alloc((n * 4) as u64)?;
    let bytes: Vec<u8> = values.iter().flat_map(|w| w.to_le_bytes()).collect();
    g.write_buf(&b, &bytes)?;
    Ok(b)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let a: Vec<u32> = args[1..].iter().filter_map(|s| s.parse().ok()).collect();
    let (kv_before, n_q) = (a[0], a[1]);
    let trials = a.get(2).copied().unwrap_or(3);
    let (nh, nkv, hd) = (16u32, 4u32, 256u32);
    let n_tok = kv_before + n_q;
    let g = vk::Gpu::new()?;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let a_words = (n_tok * 2 * nh * hd) as usize; // query rows and gate rows, one f32 each
    let kv_words = (n_tok * nkv * hd / 2) as usize;
    // A (queries and gates) is f32 in this kernel; K and V hold packed 16-bit halves.
    let b_q = {
        let mut state = 0x41u32;
        let values: Vec<f32> = (0..a_words).map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) as i32 - 32_768) as f32 / 8192.0
        }).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|f| f.to_le_bytes()).collect();
        let b = g.alloc(bytes.len() as u64)?;
        g.write_buf(&b, &bytes)?;
        b
    };
    let b_gate_unused = g.alloc(16)?;
    let b_k = words(&g, kv_words, 0x9a)?;
    let b_v = words(&g, kv_words, 0xde)?;
    let out_words = (n_tok * nh * hd / 2) as usize;
    let outs = [g.alloc((out_words * 4) as u64)?, g.alloc((out_words * 4) as u64)?];
    let b_s = g.alloc(64)?;
    let b_pos = g.alloc(16)?;
    let bufs: [&vk::Buf; 7] = [&b_q, &b_gate_unused, &b_k, &b_v, &outs[0], &b_s, &b_pos];
    let mut push = Vec::with_capacity(32);
    for w in [2u32, kv_before, n_tok, nh, nkv, hd] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    push.extend_from_slice(&scale.to_le_bytes());
    push.extend_from_slice(&n_q.to_le_bytes());
    let custom = std::env::var("NEW_SHADER").ok().map(|p| std::fs::read_to_string(p).unwrap().replace("[[buffer(30)]]", "[[buffer(7)]]"));
    let bufs7: [&vk::Buf; 7] = [&b_q, &b_gate_unused, &b_k, &b_v, &outs[1], &b_s, &b_pos];
    let pipe1 = match &custom {
        Some(src) => g.native_pipe(src, &bufs7, 32, 256)?,
        None => kernels::attn_pipe_pos_reg(&g, &b_q, &b_gate_unused, &b_k, &b_v, &outs[1], &b_s, &b_pos)?,
    };
    let pipes = [
        kernels::attn_pipe_pos(&g, &b_q, &b_gate_unused, &b_k, &b_v, &outs[0], &b_s, &b_pos)?,
        pipe1,
    ];
    let mut times = [0.0f64; 2];
    let mut got = [vec![0u32; out_words], vec![0u32; out_words]];
    for i in 0..2 {
        let gx = n_q.div_ceil(if i == 1 && custom.is_none() { 64u32 } else { 32u32 }) * nh;
        let items: Vec<Item> = (0..8).map(|_| Item::Dispatch2(&pipes[i], &push, gx, 1, true)).collect();
        let _ = g.run_items(&items, 1)?;
        let mut best = f64::MAX;
        for _ in 0..trials {
            best = best.min(g.run_items(&items, 1)?);
        }
        times[i] = best / 8.0;
        let mut bytes = vec![0u8; out_words * 4];
        g.read_buf(&outs[i], &mut bytes)?;
        for (w, chunk) in got[i].iter_mut().zip(bytes.chunks_exact(4)) {
            *w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }
    let differing = got[0].iter().zip(&got[1]).filter(|(x, y)| x != y).count();
    let nonblank = got[0].iter().filter(|&&w| w != 0).count();
    let to_h = |w: u32| (f16::from_bits(w as u16).to_f32(), f16::from_bits((w >> 16) as u16).to_f32());
    let mut tokens = std::collections::BTreeMap::new();
    for (idx, (x, y)) in got[0].iter().zip(&got[1]).enumerate().filter(|(_, (x, y))| x != y) {
        let tok = idx / (nh as usize * hd as usize / 2);
        *tokens.entry(tok).or_insert(0usize) += 1;
    }
    println!("  {} tokens have differing words; first ten: {:?}", tokens.len(), tokens.iter().take(10).collect::<Vec<_>>());
    let maxdiff = got[0].iter().zip(&got[1]).filter(|(x, y)| x != y).map(|(x, y)| (to_h(*x).0 - to_h(*y).0).abs().max((to_h(*x).1 - to_h(*y).1).abs())).fold(0.0f32, f32::max);
    println!("  largest difference between the two kernels' halves: {maxdiff}");
    println!(
        "{kv_before} keys before, {n_q} new: stock {:.3} ms, register-resident {:.3} ms a layer ({:.0}% of stock); {differing} of {out_words} packed output words differ"
    , times[0] * 1e3, times[1] * 1e3, 100.0 * times[1] / times[0]);
    Ok(())
}
