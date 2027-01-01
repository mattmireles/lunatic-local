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
    match name {
        "stock" => {}
        "noqk" => replace(&mut s, name, "simdgroup_multiply_accumulate(s_tile, mq, mk, s_tile);", "(void)mq; (void)mk;", 1),
        "nosoftmax" => replace(&mut s, name, "if (warp == 0u) {\n                uint qr = lane;", "if (false) {\n                uint qr = lane;", 1),
        "nopv" => {
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_acc[d8], mp0, mv0, o_acc[d8]);", "(void)mp0; (void)mv0;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_acc[d8], mp1, mv1, o_acc[d8]);", "(void)mp1; (void)mv1;", 1);
        }
        "norescale" => {
            replace(&mut s, name, "o_acc[d8].thread_elements()[0] *= a_r0;", "(void)a_r0;", 1);
            replace(&mut s, name, "o_acc[d8].thread_elements()[1] *= a_r1;", "(void)a_r1;", 1);
        }
        "nokvload" => {
            replace(&mut s, name, "*reinterpret_cast<device const half4*>(K_h + (kp_phys * kvw + kvh * FA_HD + kc))", "half4(1.0h)", 1);
            replace(&mut s, name, "*reinterpret_cast<device const half4*>(V_h + (vp_phys * kvw + kvh * FA_HD + vc))", "half4(1.0h)", 1);
        }
        "nostats_norescale" => {
            replace(&mut s, name, "if (warp == 0u) {\n                uint qr = lane;", "if (false) {\n                uint qr = lane;", 1);
            replace(&mut s, name, "o_acc[d8].thread_elements()[0] *= a_r0;", "(void)a_r0;", 1);
            replace(&mut s, name, "o_acc[d8].thread_elements()[1] *= a_r1;", "(void)a_r1;", 1);
        }
        "noqk_nopv" => {
            replace(&mut s, name, "simdgroup_multiply_accumulate(s_tile, mq, mk, s_tile);", "(void)mq; (void)mk;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_acc[d8], mp0, mv0, o_acc[d8]);", "(void)mp0; (void)mv0;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_acc[d8], mp1, mv1, o_acc[d8]);", "(void)mp1; (void)mv1;", 1);
        }
        "none_all_four" => {
            replace(&mut s, name, "if (warp == 0u) {\n                uint qr = lane;", "if (false) {\n                uint qr = lane;", 1);
            replace(&mut s, name, "o_acc[d8].thread_elements()[0] *= a_r0;", "(void)a_r0;", 1);
            replace(&mut s, name, "o_acc[d8].thread_elements()[1] *= a_r1;", "(void)a_r1;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(s_tile, mq, mk, s_tile);", "(void)mq; (void)mk;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_acc[d8], mp0, mv0, o_acc[d8]);", "(void)mp0; (void)mv0;", 1);
            replace(&mut s, name, "simdgroup_multiply_accumulate(o_acc[d8], mp1, mv1, o_acc[d8]);", "(void)mp1; (void)mv1;", 1);
        }
        "noexp" => {
            // timing only: every exponential replaced by its argument
            replace(&mut s, name, "exp(m_prev - m_new)", "(m_prev - m_new)", 1);
            replace(&mut s, name, "exp(sh_s[qr * 17u + kc] - m_new)", "(sh_s[qr * 17u + kc] - m_new)", 1);
        }
        "exp2fast" => {
            // timing only: exp(x) as exp2(x * 1.4426950408889634) through the fast path
            replace(&mut s, name, "exp(m_prev - m_new)", "precise::exp2((m_prev - m_new) * 1.4426950408889634f)", 1);
            replace(&mut s, name, "exp(sh_s[qr * 17u + kc] - m_new)", "precise::exp2((sh_s[qr * 17u + kc] - m_new) * 1.4426950408889634f)", 1);
        }
        "alpha_const" => {
            // timing only: the row factors read as constants instead of from shared memory
            replace(&mut s, name, "float a_r0 = sh_alpha[q0 + tr0];", "float a_r0 = 1.0f;", 1);
            replace(&mut s, name, "float a_r1 = sh_alpha[q0 + tr1];", "float a_r1 = 1.0f;", 1);
        }
        "alpha_mul_noload_nostats" => {
            replace(&mut s, name, "float a_r0 = sh_alpha[q0 + tr0];", "float a_r0 = 1.0f;", 1);
            replace(&mut s, name, "float a_r1 = sh_alpha[q0 + tr1];", "float a_r1 = 1.0f;", 1);
            replace(&mut s, name, "if (warp == 0u) {\n                uint qr = lane;", "if (false) {\n                uint qr = lane;", 1);
        }
        "nobar_all" | "nobar_1_3" => {
            let head = "for (uint k0 = 0u; k0 < max_kv; k0 += 16u) {";
            let i = s.find(head).expect("loop head");
            let tail_at = s[i..].find("        // 5. Normalize").expect("loop end");
            let (pre, rest, post) = (s[..i].to_string(), s[i..i + tail_at].to_string(), s[i + tail_at..].to_string());
            let bar = "threadgroup_barrier(mem_flags::mem_threadgroup);";
            let parts: Vec<&str> = rest.split(bar).collect();
            assert_eq!(parts.len(), 5, "{name}: {} barriers in the loop", parts.len() - 1);
            let drop: &[usize] = if name == "nobar_all" { &[0, 1, 2, 3] } else { &[0, 2] };
            let mut out = String::new();
            for (n, part) in parts.iter().enumerate() {
                out.push_str(part);
                if n < 4 && !drop.contains(&n) {
                    out.push_str(bar);
                }
            }
            s = pre + &out + &post;
        }
        "nobar" => {
            // the loop's four barriers: leave out the second and the fourth (timing only)
            let head = "for (uint k0 = 0u; k0 < max_kv; k0 += 16u) {";
            let i = s.find(head).expect("loop head");
            let tail_at = s[i..].find("        // 5. Normalize").expect("loop end");
            let (pre, rest) = (s[..i].to_string(), s[i..i + tail_at].to_string());
            let post = s[i + tail_at..].to_string();
            let bar = "threadgroup_barrier(mem_flags::mem_threadgroup);";
            let parts: Vec<&str> = rest.split(bar).collect();
            assert_eq!(parts.len(), 5, "{name}: {} barriers in the loop", parts.len() - 1);
            let mut out = String::new();
            for (n, part) in parts.iter().enumerate() {
                out.push_str(part);
                if n < 4 && n != 1 && n != 3 {
                    out.push_str(bar);
                }
            }
            s = pre + &out + &post;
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
    let gx = n_q.div_ceil(32) * nh;
    let names = ["stock", "nobar", "nobar_1_3", "nobar_all", "norescale"];
    let mut stock = 0.0f64;
    for (round, name) in names.iter().enumerate() {
        let src = variant(name);
        let pipe = gpu.native_pipe(&src, &bufs, 32, 256)?;
        let items: Vec<Item> = (0..8).map(|_| Item::Dispatch2(&pipe, &push, gx, 1, true)).collect();
        let _ = gpu.run_items(&items, 1)?;
        let mut best = f64::MAX;
        for _ in 0..trials {
            best = best.min(gpu.run_items(&items, 1)?);
        }
        let t = best / 8.0;
        if round == 0 {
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
