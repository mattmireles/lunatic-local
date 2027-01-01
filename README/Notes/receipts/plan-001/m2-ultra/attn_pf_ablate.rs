//! Scratch (not committed): where the time of the dense prefill attention kernel goes on this chip.
//! Each variant is the stock shader with one phase removed; the time it saves is that phase's cost.
//! usage: attn_pf_ablate KV_BEFORE N_Q [trials=3]
use anyhow::Result;
use half::f16;
use vk::Item;

const SRC: &str = include_str!("../../../vk/metal_shaders/attn.metal");

fn variant(name: &str) -> String {
    let mut s = SRC.replace("[[buffer(30)]]", "[[buffer(7)]]");
    fn replace(s: &mut String, name: &str, old: &str, new: &str, count: usize) {
        assert!(s.matches(old).count() >= count, "{name}: pattern not found: {old:?}");
        *s = s.replacen(old, new, count);
    }
    if name == "stock" {
        return s;
    }
    s.insert_str(0, "#define SPEC_4 1\n");
    match name {
        "reg" => {}
        "noqk" => replace(&mut s, name, "simdgroup_multiply_accumulate(s_tile[0], q_reg[ks], mk0, s_tile[0]);", "(void)mk0;", 1),
        "nopv" => {
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_reg[d], mp0, mv0, o_reg[d]);", "(void)mp0; (void)mv0;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_reg[d], mp1, mv1, o_reg[d]);", "(void)mp1; (void)mv1;", 1);
        }
        "norescale" => replace(&mut s, name, "simdgroup_multiply(o_reg[d], amat, o_reg[d]);", "(void)amat;", 1),
        "nosoftmax" => replace(&mut s, name, "if (lane < 8u) {\n                    uint qr = q0r + lane;", "if (false) {\n                    uint qr = q0r + lane;", 1),
        "noqfill" => {
            replace(&mut s, name, "q_reg[d].thread_elements()[0] = half(v0);", "(void)v0;", 1);
            replace(&mut s, name, "q_reg[d].thread_elements()[1] = half(v1);", "(void)v1;", 1);
        }
        "noqk_nopv" => {
            replace(&mut s, name, "simdgroup_multiply_accumulate(s_tile[0], q_reg[ks], mk0, s_tile[0]);", "(void)mk0;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(s_tile[1], q_reg[ks], mk1, s_tile[1]);", "(void)mk1;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_reg[d], mp0, mv0, o_reg[d]);", "(void)mp0; (void)mv0;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_reg[d], mp1, mv1, o_reg[d]);", "(void)mp1; (void)mv1;", 1);
        }
        _ => panic!("unknown variant {name}"),
    }
    s
}

fn main() -> Result<()> {
    let a: Vec<u32> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let (kv_before, n_q) = (a[0], a[1]);
    let trials = a.get(2).copied().unwrap_or(3);
    let (nh, nkv, hd) = (16u32, 4u32, 256u32);
    let n_tok = kv_before + n_q;
    let gpu = vk::Gpu::new()?;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let q_bytes = (n_tok * 2 * nh * hd * 4) as u64;
    let kv_bytes = (n_tok * nkv * hd * 2) as u64;
    let b_q = gpu.alloc(q_bytes)?;
    let b_x = gpu.alloc(q_bytes)?;
    let b_k = gpu.alloc(kv_bytes)?;
    let b_v = gpu.alloc(kv_bytes)?;
    let touched: Vec<u8> = half::f16::from_f32(0.5).to_bits().to_le_bytes().iter().cycle().take(kv_bytes as usize).copied().collect();
    gpu.write_buf(&b_k, &touched)?;
    gpu.write_buf(&b_v, &touched)?;
    let b_o = gpu.alloc((n_tok * nh * hd * 2) as u64)?;
    let b_s = gpu.alloc(64)?;
    let b_pos = gpu.alloc(16)?;
    let bufs = [&b_q, &b_x, &b_k, &b_v, &b_o, &b_s, &b_pos];
    let mut push = Vec::with_capacity(32);
    for w in [2u32, kv_before, n_tok, nh, nkv, hd] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    push.extend_from_slice(&scale.to_le_bytes());
    push.extend_from_slice(&n_q.to_le_bytes());
    let gx_for = |name: &str| n_q.div_ceil(if name == "stock" { 32 } else { 64 }) * nh;
    let names: Vec<String> = std::env::var("VARIANTS").unwrap_or_else(|_| "reg".into()).split(',').map(str::to_string).collect();
    let mut stock = 0.0f64;
    for (round, name) in names.iter().enumerate() {
        let src = variant(name);
        let pipe = gpu.native_pipe(&src, &bufs, 32, 256)?;
        let items: Vec<Item> = (0..8).map(|_| Item::Dispatch2(&pipe, &push, gx_for(name), 1, true)).collect();
        let _ = gpu.run_items(&items, 1)?;
        let mut best = f64::MAX;
        for _ in 0..trials {
            best = best.min(gpu.run_items(&items, 1)?);
        }
        let t = best / 8.0;
        if *name == names[0].as_str() {
            stock = t;
        }
        println!(
            "{name:<10} {kv_before:>6} keys before, {n_q:>5} new: {:.3} ms a layer for all heads, {:.0}% of the stock time, {:.1} TFLOPS-equivalent",
            t * 1e3,
            100.0 * t / stock,
            4.0 * n_q as f64 * (kv_before as f64 + n_q as f64 / 2.0) * hd as f64 * nh as f64 / t / 1e12
        );
    }
    Ok(())
}
