//! Scratch (not committed): the dense prefill attention kernel of this checkout against the stock
//! kernel from a file, on the same random buffers: every packed output word compared, then both timed.
//! usage: attn_pf_words STOCK.metal KV_BEFORE N_Q [trials=3]
use anyhow::Result;
use half::f16;
use vk::Item;

const NEW: &str = include_str!("../../../vk/metal_shaders/attn.metal");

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
    let stock = std::fs::read_to_string(&args[1])?;
    let a: Vec<u32> = args[2..].iter().filter_map(|s| s.parse().ok()).collect();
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
    let gx = n_q.div_ceil(32) * nh;
    let sources = [stock.replace("[[buffer(30)]]", "[[buffer(7)]]"), NEW.replace("[[buffer(30)]]", "[[buffer(7)]]")];
    let mut times = [0.0f64; 2];
    let mut got = [vec![0u32; out_words], vec![0u32; out_words]];
    for i in 0..2 {
        let mut bufs_i: Vec<&vk::Buf> = bufs.to_vec();
        bufs_i[4] = &outs[i];
        let pipe = g.native_pipe(&sources[i], &bufs_i, 32, 256)?;
        let n_disp: usize = std::env::var("ATTN_WORDS_DISPATCHES").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let items: Vec<Item> = (0..n_disp).map(|_| Item::Dispatch2(&pipe, &push, gx, 1, true)).collect();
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
    // CPU reference for three tokens of head 0 (f32 arithmetic): which run, if either, is right?
    let q_words_buf = {
        let mut b = vec![0u8; a_words * 4];
        g.read_buf(&b_q, &mut b)?;
        b
    };
    let h2 = |w: u32, half: usize| f16::from_bits((w >> (16 * half as u32)) as u16).to_f32();
    let a_at = |row: usize, col: usize| -> f32 {
        let i = (row * nh as usize * hd as usize + col) * 4;
        f32::from_le_bytes([q_words_buf[i], q_words_buf[i + 1], q_words_buf[i + 2], q_words_buf[i + 3]])
    };
    let mut read_all = |buf: &vk::Buf, words: usize| -> Vec<u32> {
        let mut b = vec![0u8; words * 4];
        g.read_buf(buf, &mut b).expect("read");
        (0..words).map(|i| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])).collect()
    };
    let k_all = read_all(&b_k, kv_words);
    let v_all = read_all(&b_v, kv_words);
    let kvw = (nkv * hd / 2) as usize;
    let kvf = |all: &[u32], tok: usize, kvh: usize, col: usize| -> f32 { h2(all[tok * kvw + kvh * hd as usize / 2 + col / 2], col % 2) };
    for tok in [0usize, 455, 500, 511] {
        let mut worst = [0.0f32; 2];
        for col in (0..hd as usize).step_by(16) {
            let mut m = f32::NEG_INFINITY;
            let scores: Vec<f32> = (0..=tok).map(|k| {
                let mut d = 0.0;
                for c in 0..hd as usize { d += a_at(tok * 2, c) * kvf(&k_all, k, 0, c); }
                d * scale
            }).collect();
            for s in &scores { m = m.max(*s); }
            let l: f32 = scores.iter().map(|s| (s - m).exp()).sum();
            let mut o = 0.0;
            for (k, s) in scores.iter().enumerate() { o += (s - m).exp() * kvf(&v_all, k, 0, col); }
            let gate = a_at(tok * 2 + 1, col);
            let expected = o / l / (1.0 + (-gate).exp());
            for (i, got) in got.iter().enumerate() {
                let w = got[tok * nh as usize * hd as usize / 2 + col / 2];
                let actual = h2(w, col % 2);
                worst[i] = worst[i].max((actual - expected).abs());
            }
        }
        println!("  token {tok}, head 0: largest |output - CPU| over 16 channels: run 0 {:.4}, run 1 {:.4}", worst[0], worst[1]);
    }
    let hash = |v: &[u32]| v.iter().fold(0u64, |h, w| (h ^ (*w as u64)).wrapping_mul(0x100000001b3));
    println!("  hashes: run 0 {:#x}, run 1 {:#x}; dispatches a run: {}", hash(&got[0]), hash(&got[1]), std::env::var("ATTN_WORDS_DISPATCHES").unwrap_or_else(|_| "8".into()));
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
        "{kv_before} keys before, {n_q} new: stock {:.3} ms, new {:.3} ms a layer ({:.0}% of stock); {differing} of {out_words} packed output words differ ({nonblank} nonzero)"
    , times[0] * 1e3, times[1] * 1e3, 100.0 * times[1] / times[0]);
    Ok(())
}
