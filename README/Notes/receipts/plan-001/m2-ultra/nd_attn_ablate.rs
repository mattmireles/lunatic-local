//! Scratch (not committed): where the time of the decision attention kernel goes on this chip.
//! Each variant is the stock shader with one phase left out; the time it saves is that phase's cost.
//! usage: nd_attn_ablate N_TOK [trials=3]
use anyhow::Result;
use vk::Item;

const SRC: &str = include_str!("../../../vk/metal_shaders/nemotron_decision_attn.metal");

fn replace(s: &mut String, name: &str, old: &str, new: &str) {
    assert!(s.contains(old), "{name}: pattern not found: {old:?}");
    *s = s.replacen(old, new, 1);
}

fn variant(name: &str) -> String {
    let mut s = SRC.replace("[[buffer(30)]]", "[[buffer(5)]]");
    match name {
        "stock" => {}
        "noqk" => replace(&mut s, name, "simdgroup_multiply_accumulate(s_tile[ct], ma, mb, s_tile[ct]);", "(void)ma; (void)mb;"),
        "qknotrans" => replace(&mut s, name, "simdgroup_load(mb, sh_kvh + (c0 + ct * 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);", "simdgroup_load(mb, sh_kvh + (c0 + ct * 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), false);"),
        "nopv" => replace(&mut s, name, "simdgroup_multiply_accumulate(o_reg[j], ma, mb, o_reg[j]);", "(void)ma; (void)mb;"),
        "norescale" => replace(&mut s, name, "simdgroup_multiply(o_reg[j], dmat, o_reg[j]);", "(void)dmat;"),
        "nostats" => {
            // the second of the two loops with this head is the one that updates each row's statistics
            let old = "for (uint rr = 0u; rr < RR_PER_SG; ++rr) {";
            assert_eq!(s.matches(old).count(), 2, "{name}: expected the staging loop and the statistics loop");
            let at = s.rfind(old).expect("statistics loop");
            s.replace_range(at..at + old.len(), "for (uint rr = 0u; rr < 0u; ++rr) {");
        }
        "noquant" => replace(&mut s, name, "if (tid < N_SG_M * 64u) {", "if (false) {"),
        "nokvload" => {
            replace(&mut s, name, "as_type<half2>(b1u[k_base + col2])", "half2(1.0h)");
            replace(&mut s, name, "as_type<half2>(b2u[v_base + col2])", "half2(1.0h)");
        }
        "nobar" => {
            // the step loop's five barriers: leave out the second and the fourth (timing only)
            let head = "for (uint k_start = ks_beg; k_start < ks_end; k_start += 32u) {";
            let i = s.find(head).expect("loop head");
            let end = s[i..].find("\n    }\n").expect("loop end") + i;
            let (pre, rest, post) = (s[..i].to_string(), s[i..end].to_string(), s[end..].to_string());
            let bar = "threadgroup_barrier(mem_flags::mem_threadgroup);";
            let parts: Vec<&str> = rest.split(bar).collect();
            assert_eq!(parts.len(), 6, "{name}: {} barriers in the loop", parts.len() - 1);
            let mut out = String::new();
            for (n, part) in parts.iter().enumerate() {
                out.push_str(part);
                if n < 5 && n != 1 && n != 3 {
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
    let n_tok = a[0];
    let trials = a.get(1).copied().unwrap_or(3);
    let (nh, nkv, hd) = (32u32, 8u32, 128u32);
    let gpu = vk::Gpu::new()?;
    let q_bytes = (n_tok as u64 * nh as u64 * hd as u64 * 2).max(16);
    let kv_bytes = (n_tok as u64 * nkv as u64 * hd as u64 * 2).max(16);
    let half1 = half::f16::from_f32(0.5).to_bits().to_le_bytes();
    let touched: Vec<u8> = half1.iter().cycle().take(kv_bytes as usize).copied().collect();
    let b_q = gpu.alloc(q_bytes)?;
    let b_k = gpu.alloc(kv_bytes)?;
    let b_v = gpu.alloc(kv_bytes)?;
    gpu.write_buf(&b_q, &touched)?;
    gpu.write_buf(&b_k, &touched)?;
    gpu.write_buf(&b_v, &touched)?;
    let b_o = gpu.alloc(q_bytes)?;
    let b_seg = gpu.alloc(32)?;
    let seg: Vec<u8> = [0u32, n_tok, 0, n_tok, 0, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    gpu.write_buf(&b_seg, &seg)?;
    let bufs = [&b_q, &b_k, &b_v, &b_o, &b_seg];
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut push = Vec::with_capacity(20);
    for w in [nh, nkv, 1u32, 0u32] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    push.extend_from_slice(&scale.to_le_bytes());
    let gx = n_tok.div_ceil(32);
    let names = ["stock", "noqk", "qknotrans", "nopv", "norescale", "nostats", "noquant", "nokvload", "nobar"];
    let mut stock = 0.0f64;
    for (round, name) in names.iter().enumerate() {
        let pipe = gpu.native_pipe(&variant(name), &bufs, 20, 256)?;
        let items: Vec<Item> = (0..8).map(|_| Item::Dispatch3(&pipe, &push, gx, nh, 1, true)).collect();
        let _ = gpu.run_items(&items, 1)?;
        let mut best = f64::MAX;
        for _ in 0..trials {
            best = best.min(gpu.run_items(&items, 1)?);
        }
        let t = best / 8.0;
        if round == 0 {
            stock = t;
        }
        println!("{name:<10} {n_tok:>6} tokens: {:.3} ms a layer for all heads, {:.0}% of the stock time", t * 1e3, 100.0 * t / stock);
    }
    Ok(())
}
