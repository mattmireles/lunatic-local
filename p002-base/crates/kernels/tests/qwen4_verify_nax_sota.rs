#![cfg(target_os = "macos")]
//! Parity and microbenchmark tests for Qwen4 verify/decode/replay SOTA optimizations on Apple Silicon Metal 4:
//! - INT8xINT8->INT32 (`SPEC_1 == 5`) and BF16xBF16 (`SPEC_1 == 4`) `matmul2d` lane-layout verification
//! - `Q4_OP_GDN_CONV_SILU` (linear + tree) and `Q4_OP_GDN_QK_NORM_GB` at M=8 and M=16
//! - `pipe_q4_gdn_verify_nax` and `pipe_q4_qsa_dec_nax_m` at M=8 and M=16
//! - `qwen4_gdn` replay (`state_only`) parity & timing

use half::f16;
use kernels::qwen4::*;
use vk::{Buf, Gpu, Item};

fn try_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    Gpu::new().ok().filter(verify_nax_ok)
}

fn buf<T: bytemuck::Pod>(g: &Gpu, v: &[T]) -> Buf {
    let bytes: &[u8] = bytemuck::cast_slice(v);
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().next_multiple_of(4).max(64), 0);
    let b = g.alloc(padded.len() as u64).unwrap();
    g.write_buf(&b, &padded).unwrap();
    b
}

#[test]
fn probe_int8_and_bf16_lane_layouts() {
    let Some(g) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return;
    };
    for &(cols, depth, types, name) in &[
        (16usize, 32usize, 1u32, "f16xbf16 16x32"),
        (32, 32, 1, "f16xbf16 32x32"),
        (16, 32, 4, "bf16xbf16 16x32"),
        (32, 32, 4, "bf16xbf16 32x32"),
        (16, 32, 5, "int8xint8->i32 16x32"),
        (32, 32, 5, "int8xint8->i32 32x32"),
        (32, 16, 5, "int8xint8->i32 32x16"),
    ] {
        let res = verify_nax_layout_ok(&g, cols, depth, types);
        eprintln!("layout probe {name}: {res:?}");
        if depth == 32 {
            assert_eq!(res.unwrap(), true, "expected standard lane layout for {name}");
        }
    }
}

fn bench_items(g: &Gpu, items: &[Item], copies: usize) -> (f64, f64, f64) {
    // Warm up GPU clocks before sampling.
    for _ in 0..5 {
        let _ = g.run_items(items, 1).unwrap();
    }
    let mut ts = Vec::new();
    for _ in 0..9 {
        let us = g.run_items(items, 1).unwrap() * 1e6 / copies as f64;
        ts.push(us);
    }
    ts.sort_by(f64::total_cmp);
    (ts[ts.len() / 2], ts[0], ts[ts.len() - 1])
}

#[test]
#[ignore = "diagnostic microbenchmark"]
fn profile_state_and_replay_cliffs() {
    let Some(g) = try_gpu() else { return };
    // Real Qwen4-35B-A3B dimensions: 30 GDN layers, 10 QSA layers
    let (n_gdn, n_qsa) = (30usize, 10usize);
    let (nk, nv, hd_gdn, conv_dim, qkvz_dim) = (16usize, 32usize, 128usize, 8192usize, 12288usize);
    let gdn_conv_elems = n_gdn * conv_dim * 3;
    let gdn_snap_stride = n_gdn * nv * hd_gdn * hd_gdn;

    let qkvz = buf(&g, &vec![0.1f32; 16 * qkvz_dim]);
    let conv_w = buf(&g, &vec![0.25f32; conv_dim * 4]);
    let gdn_conv = buf(&g, &vec![0.05f32; 2 * gdn_conv_elems]);
    let qkv_silu = buf(&g, &vec![0.1f32; 16 * conv_dim]);
    let ba = buf(&g, &vec![0.1f32; 16 * 2 * nv]);
    let ssm_dt = buf(&g, &vec![0.0f32; nv]);
    let ssm_a = buf(&g, &vec![-0.1f32; nv]);
    let gb = buf(&g, &vec![0.1f32; 16 * 2 * nv]);
    let norm = buf(&g, &vec![1.0f32; hd_gdn]);
    let gdn_state = buf(&g, &vec![f16::from_f32(0.05).to_bits(); 2 * gdn_snap_stride]);
    let out_q8 = buf(&g, &vec![0u32; 16 * nv * hd_gdn / 4]);
    let out_sa = buf(&g, &vec![0.0f32; 16 * nv * 4]);
    let delta_out = buf(&g, &vec![0.0f32; 16 * nv * hd_gdn]);
    let dummy = buf(&g, &vec![0u32; 64]);

    let make_frame = |pos0: u32, m: u32, tree: bool, replay: bool, state_only: bool| -> Buf {
        let mut f = vec![0u32; 24];
        f[0] = pos0;
        f[1] = 0;
        f[2] = 2;
        f[6] = m
            | if replay { 0x4000_0000 } else { 0x2000_0000 }
            | if tree { Q4_RMODE_TREE } else { 0 }
            | if state_only { 0x1000_0000 } else { 0 };
        if tree {
            // realistic 2-branch / 16-node tree
            let parents: [u32; 16] = [0, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 1, 12, 13, 14];
            let depths: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 2, 3, 4, 5];
            for i in 0..16 {
                if i < 8 {
                    f[8] |= parents[i] << (4 * i);
                    f[9] |= depths[i] << (4 * i);
                } else {
                    f[13] |= parents[i] << (4 * (i - 8));
                    f[14] |= depths[i] << (4 * (i - 8));
                }
            }
            f[10] = 0x0F07_0301;
            f[11] = 0xFF7F_3F1F;
            for i in 0..16 {
                let mut mask = 1u32 << i;
                let mut a = i;
                while a > 0 {
                    a = parents[a] as usize;
                    mask |= 1u32 << a;
                }
                f[16 + i / 2] |= mask << (16 * (i % 2));
            }
        }
        buf(&g, &f)
    };

    println!("=== Bottleneck 1: gdn_ops (30 layers total, us/30-layers) ===");
    for &m in &[8u32, 16u32] {
        for &tree in &[false, true] {
            let fr = make_frame(256, m, tree, false, false);
            let p_cs = pipe_q4_op(&g, Q4_OP_GDN_CONV_SILU, m, &qkvz, &conv_w, &gdn_conv, &qkv_silu, &dummy, &fr).unwrap();
            let pushes: Vec<Vec<u8>> = (0..n_gdn)
                .map(|gi| q4_op_push(Q4_OP_GDN_CONV_SILU, conv_dim as u32, (gi * conv_dim * 3) as u32, qkvz_dim as u32, gdn_conv_elems as u32, 0, 0.0, 0.0))
                .collect();
            let items: Vec<Item> = pushes.iter().map(|p| Item::Dispatch2(&p_cs, p, (conv_dim as u32).div_ceil(256), 1, true)).collect();
            let (med, lo, hi) = bench_items(&g, &items, 1);
            println!("GDN_CONV_SILU M={m:2} tree={tree:<5} (30x): {med:7.1} us ({lo:.1}-{hi:.1})");
        }
        let fr = make_frame(256, m, false, false, false);
        let p_qk = pipe_q4_op(&g, Q4_OP_GDN_QK_NORM_GB, m, &qkv_silu, &ba, &ssm_dt, &ssm_a, &gb, &fr).unwrap();
        let push = q4_op_push(Q4_OP_GDN_QK_NORM_GB, nk as u32, hd_gdn as u32, nv as u32, conv_dim as u32, 0, 1e-6, 0.0);
        let items: Vec<Item> = (0..n_gdn).map(|_| Item::Dispatch2(&p_qk, &push, (2 * nk + 1) as u32, m, true)).collect();
        let (med, lo, hi) = bench_items(&g, &items, 1);
        println!("GDN_QK_NORM   M={m:2}            (30x): {med:7.1} us ({lo:.1}-{hi:.1})");
    }

    println!("=== Bottleneck 2: gdn_verify_nax (30x) & qsa_dec_nax (10x) ===");
    for &m in &[8u32, 16u32] {
        for &tree in &[false, true] {
            let fr = make_frame(256, m, tree, false, false);
            let p_gdn = pipe_q4_gdn_verify_nax(&g, m, &qkv_silu, &gb, &gdn_state, &fr, &qkvz, &norm, &out_q8, &out_sa).unwrap();
            let pcs: Vec<PcQ4GdnVerify> = (0..n_gdn)
                .map(|gi| PcQ4GdnVerify {
                    block: gi as u32,
                    n_v_heads: nv as u32,
                    n_k_heads: nk as u32,
                    z_stride: qkvz_dim as u32,
                    conv_dim: conv_dim as u32,
                    snap_stride: (gdn_snap_stride as u32) | 0x8000_0000,
                    eps: 1e-6,
                })
                .collect();
            let items: Vec<Item> = pcs.iter().map(|pc| Item::Dispatch2(&p_gdn, bytemuck::bytes_of(pc), nv as u32, 1, true)).collect();
            let (med, lo, hi) = bench_items(&g, &items, 1);
            println!("GDN_VERIFY    M={m:2} tree={tree:<5} (30x): {med:7.1} us ({lo:.1}-{hi:.1})");
        }
    }

    // QSA dec NAX (10 layers, nh=16, nkv=2, hd=256, ctx=4096, split_k=8)
    let (nh, nkv, hd_qsa, ctx, sk) = (16usize, 2usize, 256usize, 4096usize, 8usize);
    let kv_f16 = buf(&g, &vec![f16::from_f32(0.05).to_bits(); n_qsa * ctx * 2 * nkv * hd_qsa]);
    let q_buf = buf(&g, &vec![0.1f32; 16 * nh * hd_qsa]);
    let sel = buf(&g, &vec![0u32; 16 * 512]);
    let part_o = buf(&g, &vec![0.0f32; 16 * sk * nh * hd_qsa]);
    let part_ml = buf(&g, &vec![0.0f32; 16 * sk * nh * 2]);
    for &pos0 in &[256u32, 2048u32] {
        for &m in &[8u32, 16u32] {
            let fr = make_frame(pos0, m, false, false, false);
            let p_qsa = pipe_q4_qsa_dec_nax_m(&g, m, false, &q_buf, &kv_f16, &sel, &part_o, &part_ml, &fr).unwrap();
            let pcs: Vec<PcQ4QsaDecXmx> = (0..n_qsa)
                .map(|li| PcQ4QsaDecXmx {
                    layer: li as u32,
                    ctx: ctx as u32,
                    n_head: nh as u32,
                    n_kv: nkv as u32,
                    top_blk: 512,
                    split_k: sk as u32,
                    scale: 1.0 / (hd_qsa as f32).sqrt(),
                })
                .collect();
            let items: Vec<Item> = pcs.iter().map(|pc| Item::Dispatch2(&p_qsa, bytemuck::bytes_of(pc), sk as u32, m * nkv as u32, true)).collect();
            let (med, lo, hi) = bench_items(&g, &items, 1);
            println!("QSA_DEC_NAX   M={m:2} pos={pos0:4}   (10x): {med:7.1} us ({lo:.1}-{hi:.1})");
        }
    }

    println!("=== Bottleneck 4: qwen4_gdn state_only replay A/B/A/B (30x parallel wave) ===");
    for &(m_cap, kept) in &[(8u32, 2u32), (8, 8), (16, 2), (16, 8)] {
        let fr = make_frame(256, kept, false, true, true);
        let p_old = pipe_q4_gdn(&g, m_cap, &qkv_silu, &gb, &gdn_state, &delta_out, &fr).unwrap();
        let p_new = pipe_q4_gdn_state_only(&g, m_cap, &qkv_silu, &gb, &gdn_state, &delta_out, &fr).unwrap();
        let pcs: Vec<PcQ4Gdn> = (0..n_gdn)
            .map(|gi| PcQ4Gdn {
                block: gi as u32,
                n_v_heads: nv as u32,
                n_k_heads: nk as u32,
                s_v: hd_gdn as u32,
                conv_dim: conv_dim as u32,
                snap_stride: (gdn_snap_stride as u32) | 0x8000_0000,
            })
            .collect();
        let items_old: Vec<Item> = pcs.iter().enumerate().map(|(i, pc)| Item::Dispatch2(&p_old, bytemuck::bytes_of(pc), nv as u32, 4, i == 0)).collect();
        let items_new: Vec<Item> = pcs.iter().enumerate().map(|(i, pc)| Item::Dispatch2(&p_new, bytemuck::bytes_of(pc), nv as u32, 4, i == 0)).collect();
        let mut t_old = Vec::new();
        let mut t_new = Vec::new();
        for r in 0..9 {
            let a = g.run_items(&items_old, 1).unwrap() * 1e6;
            let b = g.run_items(&items_new, 1).unwrap() * 1e6;
            if r >= 2 {
                t_old.push(a);
                t_new.push(b);
            }
        }
        t_old.sort_by(f64::total_cmp);
        t_new.sort_by(f64::total_cmp);
        let mo = t_old[t_old.len() / 2];
        let mn = t_new[t_new.len() / 2];
        println!(
            "GDN_REPLAY m_cap={m_cap:2} kept={kept:2} (30x par): old={mo:6.1} us ({:.1}-{:.1}) | lean={mn:6.1} us ({:.1}-{:.1}) | speedup={:.2}x",
            t_old[0], t_old[t_old.len() - 1], t_new[0], t_new[t_new.len() - 1], mo / mn
        );
    }
}

#[test]
fn gdn_state_only_matches_full_kernel_bit_for_bit() {
    let Some(g) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return;
    };
    let (nk, nv, s, n_gdn) = (2usize, 4usize, 128usize, 2usize);
    let conv_dim = (2 * nk + nv) * s;
    let snap_stride = n_gdn * nv * s * s;
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((seed >> 33) % 2001) as f32 / 1000.0) - 1.0
    };
    for &st_f16 in &[false, true] {
        for &(m_cap, kept, replay_commit) in &[(8u32, 1u32, true), (8, 2, true), (8, 8, true), (16, 2, true), (16, 12, true), (8, 4, false)] {
            let mut qkv: Vec<f32> = (0..m_cap as usize * conv_dim).map(|_| next_f() * 0.25).collect();
            for v in qkv.iter_mut() { *v *= 0.5; }
            let gb: Vec<f32> = (0..2 * m_cap as usize * nv)
                .map(|i| if (i / nv) % 2 == 0 { -0.05 - next_f().abs() * 0.1 } else { 0.3 + next_f().abs() * 0.5 })
                .collect();
            let mut fr = vec![0u32; 16];
            fr[1] = 0;
            fr[2] = 2;
            fr[6] = 0x1000_0000 | if replay_commit { 0x4000_0000 } else { 0 } | kept;
            let (b_qkv, b_gb, b_fr) = (buf(&g, &qkv), buf(&g, &gb), buf(&g, &fr));
            let b_out = buf(&g, &vec![0u32; 64]);
            let state_bytes: Vec<u8> = if st_f16 {
                let st: Vec<u16> = (0..2 * snap_stride).map(|_| f16::from_f32(next_f() * 0.5).to_bits()).collect();
                bytemuck::cast_slice(&st).to_vec()
            } else {
                let st: Vec<f32> = (0..2 * snap_stride).map(|_| next_f() * 0.5).collect();
                bytemuck::cast_slice(&st).to_vec()
            };
            let b_st_ref = buf(&g, &state_bytes);
            let b_st_lean = buf(&g, &state_bytes);
            let p_ref = pipe_q4_gdn(&g, m_cap, &b_qkv, &b_gb, &b_st_ref, &b_out, &b_fr).unwrap();
            let p_lean = pipe_q4_gdn_state_only(&g, m_cap, &b_qkv, &b_gb, &b_st_lean, &b_out, &b_fr).unwrap();
            let pc = PcQ4Gdn {
                block: 1,
                n_v_heads: nv as u32,
                n_k_heads: nk as u32,
                s_v: s as u32,
                conv_dim: conv_dim as u32,
                snap_stride: (snap_stride as u32) | if st_f16 { 0x8000_0000 } else { 0 },
            };
            g.run_items(&[Item::Dispatch2(&p_ref, bytemuck::bytes_of(&pc), nv as u32, 4, false)], 1).unwrap();
            g.run_items(&[Item::Dispatch2(&p_lean, bytemuck::bytes_of(&pc), nv as u32, 4, false)], 1).unwrap();
            let mut got_ref = vec![0u8; state_bytes.len()];
            let mut got_lean = vec![0u8; state_bytes.len()];
            g.read_buf(&b_st_ref, &mut got_ref).unwrap();
            g.read_buf(&b_st_lean, &mut got_lean).unwrap();
            assert_eq!(got_lean, got_ref, "state_only mismatch st_f16={st_f16} m_cap={m_cap} kept={kept} replay={replay_commit}");
        }
    }
    eprintln!("gdn_state_only_matches_full_kernel_bit_for_bit OK");
}
