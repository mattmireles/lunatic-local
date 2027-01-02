#![cfg(target_os = "macos")]
//! TDD GPU tests for PR 2 Part B: Hadamard-128 (`WHT-128`) activation transforms and Apple10 NAX `Q4_0`
//! dense verify & prefill kernels.

use kernels::qwen4::*;
use kernels::inkling::{pipe_id_misc_m_tab, pipe_id_misc_m_tab_rows, PcIdMisc, PcQ8, MISC_Q4_0};
use quant::Canonical;
use vk::{Buf, Gpu, Item};

fn try_metal_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    let g = Gpu::new().ok();
    if g.is_none() && std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
        panic!("LUNATIC_REQUIRE_GPU=1 but Gpu::new() failed");
    }
    g
}

fn try_nax_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    let g = Gpu::new().ok().filter(verify_nax_ok);
    if g.is_none() && std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
        panic!("LUNATIC_REQUIRE_GPU=1 but verify_nax_ok(Gpu::new()) failed");
    }
    g
}

fn rng(seed: u64) -> impl FnMut(f32) -> f32 {
    let mut s = seed;
    move |scale| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 20) % 2001) as f32 / 1000.0 * scale - scale
    }
}

fn upload(gpu: &Gpu, b: &[u8]) -> Buf {
    let buf = gpu.alloc(b.len().max(4) as u64).unwrap();
    if !b.is_empty() {
        gpu.write_buf(&buf, b).unwrap();
    }
    buf
}

fn read<T: bytemuck::Pod>(gpu: &Gpu, buf: &Buf, n: usize) -> Vec<T> {
    let mut v = vec![T::zeroed(); n];
    gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

/// Exact normalized block-128 Fast Walsh-Hadamard Transform (`H_128 / sqrt(128)`).
fn fwht128_inplace(x: &mut [f32]) {
    assert_eq!(x.len() % 128, 0);
    let inv_sqrt = 1.0f32 / 128.0f32.sqrt();
    for chunk in x.chunks_exact_mut(128) {
        let mut h = 1usize;
        while h < 128 {
            let mut i = 0usize;
            while i < 128 {
                for j in i..i + h {
                    let a = chunk[j];
                    let b = chunk[j + h];
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
                i += h * 2;
            }
            h *= 2;
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

fn quant_q8_cpu(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(x.len() % 32, 0);
    let nb = x.len() / 32;
    let mut q = vec![0i8; x.len()];
    let mut sa = vec![0.0f32; nb];
    for b in 0..nb {
        let sl = &x[b * 32..(b + 1) * 32];
        let amax = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        sa[b] = d;
        for i in 0..32 {
            q[b * 32 + i] = (sl[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, sa)
}

fn quant_q4_0_cpu(w: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(w.len(), rows * k);
    assert_eq!(k % 32, 0);
    let nb = k / 32;
    let mut codes = vec![0u8; rows * (k / 2)];
    let mut params = vec![0u16; rows * nb];
    for r in 0..rows {
        for b in 0..nb {
            let sl = &w[r * k + b * 32..r * k + (b + 1) * 32];
            // Standard ggml Q4_0 signed-max scale: uses all 16 levels [-8, 7] and exercises signed half scales.
            let mut max_v = 0.0f32;
            let mut amax = 0.0f32;
            for &v in sl {
                if v.abs() > amax {
                    amax = v.abs();
                    max_v = v;
                }
            }
            let d_h = half::f16::from_f32(max_v / -8.0);
            params[r * nb + b] = d_h.to_bits();
            let d = d_h.to_f32();
            let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
            let cb = &mut codes[r * (k / 2) + b * 16..r * (k / 2) + (b + 1) * 16];
            for j in 0..16 {
                let q0 = ((sl[j] * inv + 8.5) as i32).clamp(0, 15) as u8;
                let q1 = ((sl[j + 16] * inv + 8.5) as i32).clamp(0, 15) as u8;
                cb[j] = q0 | (q1 << 4);
            }
        }
    }
    (codes, params)
}

fn dequant_q4_0_cpu(codes: &[u8], params: &[u16], rows: usize, k: usize) -> Vec<f32> {
    let nb = k / 32;
    let mut out = vec![0.0f32; rows * k];
    for r in 0..rows {
        for b in 0..nb {
            let d = half::f16::from_bits(params[r * nb + b]).to_f32();
            let cb = &codes[r * (k / 2) + b * 16..r * (k / 2) + (b + 1) * 16];
            let dst = &mut out[r * k + b * 32..r * k + (b + 1) * 32];
            for j in 0..16 {
                dst[j] = ((cb[j] & 0x0F) as i32 - 8) as f32 * d;
                dst[j + 16] = ((cb[j] >> 4) as i32 - 8) as f32 * d;
            }
        }
    }
    out
}

#[test]
fn q4_0_dense_verify_nax_matches_cpu() {
    let Some(gpu) = try_nax_gpu() else { return };
    let mut rnd = rng(0x1122_3344_5566_7788);
    for &(m, rows, k, cols, splits) in &[
        (2u32, 64usize, 128usize, 16u32, 4u32),
        (4, 256, 512, 16, 16),
        (8, 512, 2048, 32, 8),
        (16, 1024, 2048, 32, 8),
        (24, 128, 4096, 16, 16),
        (16, 48, 256, 32, 4), // non-multiple of COLS overlap tile
    ] {
        let w_f32: Vec<f32> = (0..rows * k).map(|_| rnd(0.25)).collect();
        let (codes, params) = quant_q4_0_cpu(&w_f32, rows, k);
        let w_dq = dequant_q4_0_cpu(&codes, &params, rows, k);
        let x_f32: Vec<f32> = (0..m as usize * k).map(|_| rnd(1.5)).collect();
        let (x_q8, x_sa) = quant_q8_cpu(&x_f32);

        let mut want = vec![0.0f32; m as usize * rows];
        for t in 0..m as usize {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for j in 0..k {
                    let xv = x_q8[t * k + j] as f64 * x_sa[t * (k / 32) + j / 32] as f64;
                    acc += xv * w_dq[r * k + j] as f64;
                }
                want[t * rows + r] = acc as f32;
            }
        }

        let b_c = upload(&gpu, &codes);
        let b_p = upload(&gpu, bytemuck::cast_slice(&params));
        let b_x = upload(&gpu, bytemuck::cast_slice(&x_q8));
        let b_s = upload(&gpu, bytemuck::cast_slice(&x_sa));
        let b_o = upload(&gpu, &vec![0xFFu8; m as usize * rows * 4]);

        let pipe = pipe_dense_verify_nax(&gpu, Canonical::Q4_0, m, cols, splits, &b_c, &b_p, &b_x, &b_s, &b_o).unwrap();
        let pc = PcQ8 { n_rows: rows as u32, n_blocks: (k / 32) as u32, mode: 0 };
        gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(cols), 1, false)], 1).unwrap();
        let got: Vec<f32> = read(&gpu, &b_o, m as usize * rows);
        let top = want.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 2e-5 * top, "Q4_0 verify m={m} {rows}x{k} idx={i}: got {g} want {w}");
        }
    }
}

#[test]
fn wht128_q8_and_f16_kernels_match_cpu() {
    let Some(gpu) = try_metal_gpu() else { return };
    let mut rnd = rng(0x2233_4455_6677_8899);
    let dummy = upload(&gpu, &[0u8; 16]);

    // 1. Q4_OP_WHT128_Q8: FP32 [M, K] -> WHT-128 -> (Q8_0, sa)
    for &(m, k) in &[(1u32, 128usize), (4, 512), (16, 2048)] {
        let x: Vec<f32> = (0..m as usize * k).map(|_| rnd(2.0)).collect();
        let mut want = x.clone();
        fwht128_inplace(&mut want);

        let b_x = upload(&gpu, bytemuck::cast_slice(&x));
        let b_q8 = upload(&gpu, &vec![0x7Fu8; m as usize * k]);
        let b_sa = upload(&gpu, &vec![0xFFu8; m as usize * (k / 32) * 4]);
        let p = pipe_q4_op(&gpu, Q4_OP_WHT128_Q8, m, &b_x, &b_q8, &b_sa, &dummy, &dummy, &dummy).unwrap();
        let push = q4_op_push(Q4_OP_WHT128_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0);
        gpu.run_items(&[Item::Dispatch2(&p, &push, ((k / 128) as u32).div_ceil(8), m, false)], 1).unwrap();

        let got_q8: Vec<i8> = read(&gpu, &b_q8, m as usize * k);
        let got_sa: Vec<f32> = read(&gpu, &b_sa, m as usize * (k / 32));
        for i in 0..want.len() {
            let d = got_sa[i / 32];
            let deq = got_q8[i] as f32 * d;
            assert!((deq - want[i]).abs() <= 0.505 * d + 1e-4, "WHT128_Q8 m={m} k={k} i={i}: got {deq} want {} d={d}", want[i]);
        }
    }

    // 2. PF_OP_WHT128_F16: FP16 [N, K] -> WHT-128 -> FP16 [N, K] (both out-of-place and in-place)
    for &(n, k, inplace) in &[(1u32, 128usize, false), (17, 2048, false), (64, 512, true), (33, 4096, true)] {
        let x_f16: Vec<half::f16> = (0..n as usize * k).map(|_| half::f16::from_f32(rnd(2.0))).collect();
        let mut want: Vec<f32> = x_f16.iter().map(|v| v.to_f32()).collect();
        fwht128_inplace(&mut want);
        let x_bits: Vec<u16> = x_f16.iter().map(|v| v.to_bits()).collect();
        let b_in = upload(&gpu, bytemuck::cast_slice(&x_bits));
        let b_out = if inplace {
            upload(&gpu, &[0u8; 4])
        } else {
            upload(&gpu, &vec![0xFFu8; n as usize * k * 2])
        };
        let dst = if inplace { &b_in } else { &b_out };
        let p = pipe_q4_pf_op(&gpu, PF_OP_WHT128_F16, &b_in, dst, &dummy, &dummy, &dummy, &dummy).unwrap();
        let push = q4_op_push(PF_OP_WHT128_F16, k as u32, n, 0, 0, 0, 0.0, 0.0);
        gpu.run_items(&[Item::Dispatch2(&p, &push, ((k / 128) as u32).div_ceil(8), n, false)], 1).unwrap();
        let got_bits: Vec<u16> = read(&gpu, dst, n as usize * k);
        let top = want.iter().fold(1e-4f32, |a, v| a.max(v.abs()));
        for (i, (&gb, &w)) in got_bits.iter().zip(&want).enumerate() {
            let g = half::f16::from_bits(gb).to_f32();
            assert!((g - w).abs() <= 2e-3 * top + 1e-3, "PF_WHT128_F16 n={n} k={k} inplace={inplace} i={i}: got {g} want {w}");
        }
    }
}

#[test]
fn fused_wht128_gdn_qsa_swiglu_match_cpu() {
    let Some(gpu) = try_metal_gpu() else { return };
    let mut rnd = rng(0x3344_5566_7788_99AA);
    let dummy = upload(&gpu, &[0u8; 16]);

    // A. Q4_OP_GDN_NORM_GATE_Q with WHT-128 (pc.a4 = 4)
    for m in [1u32, 2] {
        let (hd, nv, conv_dim, qkvz_dim, eps) = (128usize, 4usize, 1024usize, 1536usize, 1e-6f32);
        let delta: Vec<f32> = (0..m as usize * nv * hd).map(|_| rnd(1.5)).collect();
        let qkvz: Vec<f32> = (0..m as usize * qkvz_dim).map(|_| rnd(1.5)).collect();
        let norm: Vec<f32> = (0..hd).map(|_| 0.8 + rnd(0.2)).collect();
        let mut want = vec![0.0f32; m as usize * nv * hd];
        for tok in 0..m as usize {
            for h in 0..nv {
                let sl = &delta[(tok * nv + h) * hd..(tok * nv + h + 1) * hd];
                let ss: f32 = sl.iter().map(|v| v * v).sum();
                let sc = 1.0 / (ss / hd as f32 + eps).sqrt();
                let dst = &mut want[(tok * nv + h) * hd..(tok * nv + h + 1) * hd];
                for i in 0..hd {
                    let z = qkvz[tok * qkvz_dim + conv_dim + h * hd + i];
                    dst[i] = sl[i] * sc * norm[i] / (1.0 + (-z).exp());
                }
                fwht128_inplace(dst);
            }
        }
        let b_d = upload(&gpu, bytemuck::cast_slice(&delta));
        let b_q = upload(&gpu, bytemuck::cast_slice(&qkvz));
        let b_n = upload(&gpu, bytemuck::cast_slice(&norm));
        let b_q8 = upload(&gpu, &vec![0u8; m as usize * nv * hd]);
        let b_sa = upload(&gpu, &vec![0u8; m as usize * nv * 4 * 4]);
        let p = pipe_q4_op(&gpu, Q4_OP_GDN_NORM_GATE_Q, m, &b_d, &b_q, &b_n, &b_q8, &b_sa, &dummy).unwrap();
        let push = q4_op_push(Q4_OP_GDN_NORM_GATE_Q, hd as u32, nv as u32, conv_dim as u32, qkvz_dim as u32, 4, eps, 0.0);
        gpu.run_items(&[Item::Dispatch2(&p, &push, nv as u32, m, false)], 1).unwrap();
        let got_q8: Vec<i8> = read(&gpu, &b_q8, want.len());
        let got_sa: Vec<f32> = read(&gpu, &b_sa, want.len() / 32);
        for i in 0..want.len() {
            let d = got_sa[i / 32];
            let deq = got_q8[i] as f32 * d;
            assert!((deq - want[i]).abs() <= 0.51 * d + 1e-4, "GDN_NORM_GATE_Q WHT m={m} i={i}: got {deq} want {} d={d}", want[i]);
        }
    }

    // B. Q4_OP_SWIGLU_Q with WHT-128 (pc.a4 = 1), fused gate+up layout
    for m in [1u32, 8] {
        let n_ff = 512usize;
        let gu: Vec<f32> = (0..m as usize * 2 * n_ff).map(|_| rnd(1.5)).collect();
        let mut want = vec![0.0f32; m as usize * n_ff];
        for tok in 0..m as usize {
            let dst = &mut want[tok * n_ff..(tok + 1) * n_ff];
            for i in 0..n_ff {
                let g = gu[tok * 2 * n_ff + i];
                let u = gu[tok * 2 * n_ff + n_ff + i];
                dst[i] = (g / (1.0 + (-g).exp())) * u;
            }
            fwht128_inplace(dst);
        }
        let b_gu = upload(&gpu, bytemuck::cast_slice(&gu));
        let b_q8 = upload(&gpu, &vec![0u8; m as usize * n_ff]);
        let b_sa = upload(&gpu, &vec![0u8; m as usize * (n_ff / 32) * 4]);
        let p = pipe_q4_op(&gpu, Q4_OP_SWIGLU_Q, m, &b_gu, &dummy, &dummy, &b_q8, &b_sa, &dummy).unwrap();
        let push = q4_op_push(Q4_OP_SWIGLU_Q, n_ff as u32, (n_ff / 32) as u32, 1, 0, 1, 0.0, 0.0);
        gpu.run_items(&[Item::Dispatch2(&p, &push, ((n_ff / 32) as u32).div_ceil(8), m, false)], 1).unwrap();
        let got_q8: Vec<i8> = read(&gpu, &b_q8, want.len());
        let got_sa: Vec<f32> = read(&gpu, &b_sa, want.len() / 32);
        for i in 0..want.len() {
            let d = got_sa[i / 32];
            let deq = got_q8[i] as f32 * d;
            assert!((deq - want[i]).abs() <= 0.51 * d + 1e-4, "SWIGLU_Q WHT m={m} i={i}: got {deq} want {} d={d}", want[i]);
        }
    }

    // C. pipe_q4_qsa_dec_xmx spec_op=2 (reduce + gate + WHT-128 + Q8_0)
    for m in [1u32, 4] {
        let (nh, sk, hd) = (4usize, 4usize, 256usize);
        let gate: Vec<f32> = (0..m as usize * nh * hd).map(|_| rnd(1.5)).collect();
        let part_o: Vec<f32> = (0..m as usize * sk * nh * hd).map(|_| rnd(1.0)).collect();
        let mut part_ml = vec![0.0f32; m as usize * sk * nh * 2];
        for i in 0..m as usize * sk * nh {
            part_ml[i * 2] = rnd(1.0);
            part_ml[i * 2 + 1] = 0.5 + rnd(0.4).abs();
        }
        let mut want = vec![0.0f32; m as usize * nh * hd];
        for tok in 0..m as usize {
            for h in 0..nh {
                let mut m_tot = -3.4e38f32;
                for s in 0..sk {
                    m_tot = m_tot.max(part_ml[((tok * sk + s) * nh + h) * 2]);
                }
                let mut l_tot = 0.0f32;
                let dst = &mut want[(tok * nh + h) * hd..(tok * nh + h + 1) * hd];
                for s in 0..sk {
                    let ms = part_ml[((tok * sk + s) * nh + h) * 2];
                    let ls = part_ml[((tok * sk + s) * nh + h) * 2 + 1];
                    let w = (ms - m_tot).exp();
                    l_tot += ls * w;
                    for d in 0..hd {
                        dst[d] += part_o[((tok * sk + s) * nh + h) * hd + d] * w;
                    }
                }
                for d in 0..hd {
                    let g = gate[(tok * nh + h) * hd + d];
                    dst[d] = (dst[d] / l_tot) / (1.0 + (-g).exp());
                }
                fwht128_inplace(dst);
            }
        }
        let b_g = upload(&gpu, bytemuck::cast_slice(&gate));
        let b_po = upload(&gpu, bytemuck::cast_slice(&part_o));
        let b_ml = upload(&gpu, bytemuck::cast_slice(&part_ml));
        let b_q8 = upload(&gpu, &vec![0u8; want.len()]);
        let b_sa = upload(&gpu, &vec![0u8; want.len() / 32 * 4]);
        let p = pipe_q4_qsa_dec_xmx(&gpu, 2, Qwen4KvFmt::F16, &b_g, &b_po, &b_ml, &b_q8, &b_sa, &dummy).unwrap();
        let pc = PcQ4QsaDecXmx { layer: 0, ctx: 64, n_head: nh as u32, n_kv: 1, top_blk: 512, split_k: sk as u32, scale: 1.0 / 16.0 };
        gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), nh as u32, m, false)], 1).unwrap();
        let got_q8: Vec<i8> = read(&gpu, &b_q8, want.len());
        let got_sa: Vec<f32> = read(&gpu, &b_sa, want.len() / 32);
        for i in 0..want.len() {
            let d = got_sa[i / 32];
            let deq = got_q8[i] as f32 * d;
            assert!((deq - want[i]).abs() <= 0.51 * d + 1e-4, "QSA_DEC_XMX WHT m={m} i={i}: got {deq} want {} d={d}", want[i]);
        }
    }

    // D. pipe_q4_gdn_verify_nax_opt(..., wht128 = true) vs wht128 = false + CPU fwht128
    if verify_nax_ok(&gpu) {
        for m in [4u32, 16] {
        let (s, nv, nk) = (128usize, 4usize, 2usize);
        let conv = (2 * nk + nv) * s;
        let z_stride = conv + nv * s;
        let qkv: Vec<f32> = (0..m as usize * conv).map(|_| rnd(0.4)).collect();
        let mut gb = vec![0.0f32; m as usize * 2 * nv];
        for tok in 0..m as usize {
            for h in 0..nv {
                gb[tok * 2 * nv + h] = -0.3 + rnd(0.2);
                gb[tok * 2 * nv + nv + h] = 0.3 + rnd(0.2).abs();
            }
        }
        let state: Vec<u16> = (0..nv * s * s).map(|_| half::f16::from_f32(rnd(0.2)).to_bits()).collect();
        let qkvz: Vec<f32> = (0..m as usize * z_stride).map(|_| rnd(1.0)).collect();
        let norm: Vec<f32> = (0..s).map(|_| 0.9 + rnd(0.1)).collect();
        let mut frame = [0u32; 24];
        frame[6] = 0x2000_0000 | m;

        let b_qkv = upload(&gpu, bytemuck::cast_slice(&qkv));
        let b_gb = upload(&gpu, bytemuck::cast_slice(&gb));
        let b_st = upload(&gpu, bytemuck::cast_slice(&state));
        let b_fr = upload(&gpu, bytemuck::cast_slice(&frame));
        let b_qkvz = upload(&gpu, bytemuck::cast_slice(&qkvz));
        let b_norm = upload(&gpu, bytemuck::cast_slice(&norm));
        let b_q8_plain = upload(&gpu, &vec![0u8; m as usize * nv * s]);
        let b_sa_plain = upload(&gpu, &vec![0u8; m as usize * nv * 4 * 4]);
        let b_q8_wht = upload(&gpu, &vec![0u8; m as usize * nv * s]);
        let b_sa_wht = upload(&gpu, &vec![0u8; m as usize * nv * 4 * 4]);

        let pc = PcQ4GdnVerify { block: 0, n_v_heads: nv as u32, n_k_heads: nk as u32, z_stride: z_stride as u32, conv_dim: conv as u32, snap_stride: (nv * s * s) as u32, eps: 1e-6 };
        let p0 = pipe_q4_gdn_verify_nax_opt(&gpu, m, false, &b_qkv, &b_gb, &b_st, &b_fr, &b_qkvz, &b_norm, &b_q8_plain, &b_sa_plain).unwrap();
        let p1 = pipe_q4_gdn_verify_nax_opt(&gpu, m, true, &b_qkv, &b_gb, &b_st, &b_fr, &b_qkvz, &b_norm, &b_q8_wht, &b_sa_wht).unwrap();
        gpu.run_items(&[
            Item::Dispatch2(&p0, bytemuck::bytes_of(&pc), nv as u32, 1, false),
            Item::Dispatch2(&p1, bytemuck::bytes_of(&pc), nv as u32, 1, false),
        ], 1).unwrap();

        let q0: Vec<i8> = read(&gpu, &b_q8_plain, m as usize * nv * s);
        let s0: Vec<f32> = read(&gpu, &b_sa_plain, m as usize * nv * 4);
        let q1: Vec<i8> = read(&gpu, &b_q8_wht, m as usize * nv * s);
        let s1: Vec<f32> = read(&gpu, &b_sa_wht, m as usize * nv * 4);

        // Dequantize plain, apply CPU fwht128, and compare against fused WHT GPU output!
        let mut approx_want: Vec<f32> = (0..q0.len()).map(|i| q0[i] as f32 * s0[i / 32]).collect();
        fwht128_inplace(&mut approx_want);
        let got: Vec<f32> = (0..q1.len()).map(|i| q1[i] as f32 * s1[i / 32]).collect();
        let mut num = 0.0f64;
        let mut den_a = 0.0f64;
        let mut den_b = 0.0f64;
        for (&a, &b) in got.iter().zip(&approx_want) {
            num += a as f64 * b as f64;
            den_a += a as f64 * a as f64;
            den_b += b as f64 * b as f64;
        }
        let cos = num / (den_a.sqrt() * den_b.sqrt());
        assert!(cos > 0.9999, "GDN verify_nax WHT m={m} cosine too low: {cos}");
        }
    }
}

#[test]
fn q4_0_prefill_nax_and_int8_repack_match_cpu() {
    let Some(gpu) = try_nax_gpu() else { return };
    let mut rnd = rng(0x4455_6677_8899_AABB);
    let dummy = upload(&gpu, &[0u8; 16]);

    // 1. qwen4_prefill_nax.metal FMT=Q4_0 (F32 & F16 output)
    for &(n, rows, k, out_mode) in &[(1u32, 128usize, 256usize, 0u32), (81, 256, 512, 1), (64, 512, 2048, 0)] {
        assert!(mm_prefill_nax_supported(&gpu, Canonical::Q4_0, out_mode, rows as u32, k as u32, 1));
        let w_f32: Vec<f32> = (0..rows * k).map(|_| rnd(0.25)).collect();
        let (codes, params) = quant_q4_0_cpu(&w_f32, rows, k);
        let w_dq = dequant_q4_0_cpu(&codes, &params, rows, k);
        let x_f16: Vec<half::f16> = (0..n as usize * k).map(|_| half::f16::from_f32(rnd(1.0))).collect();
        let x_bits: Vec<u16> = x_f16.iter().map(|v| v.to_bits()).collect();
        let mut want = vec![0.0f32; n as usize * rows];
        for t in 0..n as usize {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += x_f16[t * k + j].to_f32() as f64 * w_dq[r * k + j] as f64;
                }
                want[t * rows + r] = acc as f32;
            }
        }
        let b_c = upload(&gpu, &codes);
        let b_p = upload(&gpu, bytemuck::cast_slice(&params));
        let b_x = upload(&gpu, bytemuck::cast_slice(&x_bits));
        let out_bytes = n as usize * rows * if out_mode == 1 { 2 } else { 4 };
        let b_y = upload(&gpu, &vec![0xFFu8; out_bytes]);
        let p = pipe_q4_mm_prefill_nax(&gpu, Canonical::Q4_0, out_mode, &b_c, &b_p, &b_x, &b_y, &dummy, &dummy).unwrap();
        let pc = PcQ4Mm { m: rows as u32, n, k: k as u32, split_k: 1, hc: 1 };
        gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(PREFILL_NAX_ROWS), n.div_ceil(PREFILL_NAX_TOKENS), 1, false)], 1).unwrap();
        let top = want.iter().fold(1e-5f32, |a, v| a.max(v.abs()));
        if out_mode == 0 {
            let got: Vec<f32> = read(&gpu, &b_y, want.len());
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 2e-3 * top + 1e-3, "prefill_nax Q4_0 f32 n={n} i={i}: got {g} want {w}");
            }
        } else {
            let got: Vec<u16> = read(&gpu, &b_y, want.len());
            for (i, (&gb, &w)) in got.iter().zip(&want).enumerate() {
                let g = half::f16::from_bits(gb).to_f32();
                assert!((g - w).abs() <= 3e-3 * top + 2e-3, "prefill_nax Q4_0 f16 n={n} i={i}: got {g} want {w}");
            }
        }
    }

    // 2. qwen4_prefill_int8_nax.metal repack_q4_0 + quant_x + matmul
    for &(n, rows, k, kgrp) in &[(64u32, 256usize, 512usize, 0u32), (128, 512, 2048, 256), (64, 256, 2048, 512)] {
        assert!(mm_prefill_int8_nax_supported(&gpu, Canonical::Q4_0, 0, rows as u32, k as u32, kgrp));
        let w_f32: Vec<f32> = (0..rows * k).map(|_| rnd(0.25)).collect();
        let (codes, params) = quant_q4_0_cpu(&w_f32, rows, k);
        let w_dq = dequant_q4_0_cpu(&codes, &params, rows, k);
        let x_f16: Vec<half::f16> = (0..n as usize * k).map(|_| half::f16::from_f32(rnd(1.0))).collect();
        let x_bits: Vec<u16> = x_f16.iter().map(|v| v.to_bits()).collect();
        let mut want = vec![0.0f32; n as usize * rows];
        for t in 0..n as usize {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += x_f16[t * k + j].to_f32() as f64 * w_dq[r * k + j] as f64;
                }
                want[t * rows + r] = acc as f32;
            }
        }
        let grp_sz = if kgrp == 0 { k } else { kgrp as usize };
        let n_grp = k / grp_sz;
        let b_c = upload(&gpu, &codes);
        let b_p = upload(&gpu, bytemuck::cast_slice(&params));
        let b_x = upload(&gpu, bytemuck::cast_slice(&x_bits));
        let b_wi8 = upload(&gpu, &vec![0u8; rows * k]);
        let b_wsc = upload(&gpu, &vec![0u8; rows * n_grp * 4]);
        let b_xi8 = upload(&gpu, &vec![0u8; n as usize * k]);
        let b_xsc = upload(&gpu, &vec![0u8; n as usize * n_grp * 4]);
        let b_out = upload(&gpu, &vec![0xFFu8; n as usize * rows * 4]);

        let p_rep = pipe_q4_pf_int8_repack_q4_0(&gpu, kgrp, &b_c, &b_p, &b_wi8, &b_wsc, &dummy).unwrap();
        let p_qx = pipe_q4_pf_int8_quant_x(&gpu, kgrp, &b_x, &b_xi8, &b_xsc, &dummy).unwrap();
        let p_mm = pipe_q4_pf_int8_matmul(&gpu, 128, false, kgrp, &b_wi8, &b_wsc, &b_xi8, &b_xsc, &b_out).unwrap();
        let pc = PcQ4PfInt8 { m: rows as u32, n, k: k as u32, pad: 0 };
        gpu.run_items(&[
            Item::Dispatch2(&p_rep, bytemuck::bytes_of(&pc), ((rows * n_grp) as u32).div_ceil(4), 1, false),
            Item::Dispatch2(&p_qx, bytemuck::bytes_of(&pc), ((n as usize * n_grp) as u32).div_ceil(4), 1, false),
            Item::Dispatch2(&p_mm, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(128), n.div_ceil(64), true),
        ], 1).unwrap();
        let got: Vec<f32> = read(&gpu, &b_out, want.len());
        let mut num = 0.0f64;
        let mut den_a = 0.0f64;
        let mut den_b = 0.0f64;
        for (&a, &b) in got.iter().zip(&want) {
            num += a as f64 * b as f64;
            den_a += a as f64 * a as f64;
            den_b += b as f64 * b as f64;
        }
        let cos = num / (den_a.sqrt() * den_b.sqrt());
        assert!(cos > 0.9995, "prefill_int8 repack_q4_0 n={n} k={k} kgrp={kgrp} cos={cos}");
    }
}

#[test]
fn end_to_end_wht128_orthogonality_on_gpu() {
    let Some(gpu) = try_nax_gpu() else { return };
    let mut rnd = rng(0x5566_7788_99AA_BBCC);
    let dummy = upload(&gpu, &[0u8; 16]);
    let (m, rows, k) = (16usize, 512usize, 2048usize);
    let w_orig: Vec<f32> = (0..rows * k).map(|_| rnd(0.2)).collect();
    let x_orig: Vec<f32> = (0..m * k).map(|_| rnd(1.5)).collect();

    // True unrotated reference: X @ W^T
    let mut y_ref = vec![0.0f32; m * rows];
    for t in 0..m {
        for r in 0..rows {
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += x_orig[t * k + j] as f64 * w_orig[r * k + j] as f64;
            }
            y_ref[t * rows + r] = acc as f32;
        }
    }

    // Rotate W on CPU -> Q4_0, rotate X on GPU -> Q8_0, multiply via NAX Q4_0 verify!
    let mut w_rot = w_orig.clone();
    fwht128_inplace(&mut w_rot);
    let (w_codes, w_params) = quant_q4_0_cpu(&w_rot, rows, k);

    let b_x = upload(&gpu, bytemuck::cast_slice(&x_orig));
    let b_xq8 = upload(&gpu, &vec![0u8; m * k]);
    let b_xsa = upload(&gpu, &vec![0u8; m * (k / 32) * 4]);
    let b_wc = upload(&gpu, &w_codes);
    let b_wp = upload(&gpu, bytemuck::cast_slice(&w_params));
    let b_out = upload(&gpu, &vec![0u8; m * rows * 4]);

    let p_wht = pipe_q4_op(&gpu, Q4_OP_WHT128_Q8, m as u32, &b_x, &b_xq8, &b_xsa, &dummy, &dummy, &dummy).unwrap();
    let p_mm = pipe_dense_verify_nax(&gpu, Canonical::Q4_0, m as u32, 32, 8, &b_wc, &b_wp, &b_xq8, &b_xsa, &b_out).unwrap();
    let push_wht = q4_op_push(Q4_OP_WHT128_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0);
    let pc_mm = PcQ8 { n_rows: rows as u32, n_blocks: (k / 32) as u32, mode: 0 };
    gpu.run_items(&[
        Item::Dispatch2(&p_wht, &push_wht, ((k / 128) as u32).div_ceil(8), m as u32, false),
        Item::Dispatch2(&p_mm, bytemuck::bytes_of(&pc_mm), (rows as u32).div_ceil(32), 1, true),
    ], 1).unwrap();

    let y_got: Vec<f32> = read(&gpu, &b_out, m * rows);
    let mut num = 0.0f64;
    let mut den_a = 0.0f64;
    let mut den_b = 0.0f64;
    let mut sq_err = 0.0f64;
    for (&a, &b) in y_got.iter().zip(&y_ref) {
        num += a as f64 * b as f64;
        den_a += a as f64 * a as f64;
        den_b += b as f64 * b as f64;
        let d = (a - b) as f64;
        sq_err += d * d;
    }
    let cos = num / (den_a.sqrt() * den_b.sqrt());
    let rel_rmse = (sq_err / den_b).sqrt();
    eprintln!("WHT-128 Q4_0 orthogonality (16x512x2048): cos={cos:.6} rel_rmse={rel_rmse:.4}");
    assert!(cos > 0.996 && rel_rmse < 0.09, "WHT-128 Q4_0 orthogonality failed: cos={cos:.6} rel_rmse={rel_rmse:.4}");
}

#[test]
fn qsa_op_attn_gate_wht_q_matches_cpu() {
    let Some(gpu) = try_metal_gpu() else { return };
    let mut rnd = rng(0x9001_0001);
    let dummy = upload(&gpu, &[0u8; 64]);

    for &(m, nh, nkv, hd, pos0) in &[
        (1u32, 4usize, 1usize, 256usize, 12u32),
        (4, 4, 2, 256, 20),
        (2, 4, 1, 128, 8),
    ] {
        let ctx = 64u32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..m as usize * nh * hd).map(|_| rnd(0.8)).collect();
        let gate: Vec<f32> = (0..m as usize * nh * hd).map(|_| rnd(1.5)).collect();
        let total_kv = ctx as usize * 2 * nkv * hd;
        let kv_f16: Vec<half::f16> = (0..total_kv).map(|_| half::f16::from_f32(rnd(0.6))).collect();
        let kv_u16: Vec<u16> = kv_f16.iter().map(|v| v.to_bits()).collect();
        let mut frame = [0u32; 24];
        frame[0] = pos0;
        frame[6] = m;

        let gqa = nh / nkv;
        let mut want = vec![0.0f32; m as usize * nh * hd];
        for tok in 0..m as usize {
            let end_pos = pos0 as usize + tok;
            for h in 0..nh {
                let kvh = h / gqa;
                let q_sl = &q[(tok * nh + h) * hd..(tok * nh + h + 1) * hd];
                let g_sl = &gate[(tok * nh + h) * hd..(tok * nh + h + 1) * hd];
                let mut scores = Vec::with_capacity(end_pos + 1);
                let mut mmax = f32::NEG_INFINITY;
                for p in 0..=end_pos {
                    let k_off = (p * 2 * nkv + kvh) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += (q_sl[d] * scale) * kv_f16[k_off + d].to_f32();
                    }
                    mmax = mmax.max(dot);
                    scores.push(dot);
                }
                let mut lsum = 0.0f32;
                let dst = &mut want[(tok * nh + h) * hd..(tok * nh + h + 1) * hd];
                for p in 0..=end_pos {
                    let w = (scores[p] - mmax).exp();
                    lsum += w;
                    let v_off = (p * 2 * nkv + nkv + kvh) * hd;
                    for d in 0..hd {
                        dst[d] += w * kv_f16[v_off + d].to_f32();
                    }
                }
                for d in 0..hd {
                    dst[d] = (dst[d] / lsum) / (1.0 + (-g_sl[d]).exp());
                }
                fwht128_inplace(dst);
            }
        }

        let b_q = upload(&gpu, bytemuck::cast_slice(&q));
        let b_g = upload(&gpu, bytemuck::cast_slice(&gate));
        let b_kv = upload(&gpu, bytemuck::cast_slice(&kv_u16));
        let b_fr = upload(&gpu, bytemuck::cast_slice(&frame));
        let b_q8 = upload(&gpu, &vec![0u8; want.len()]);
        let b_sa = upload(&gpu, &vec![0u8; (want.len() / 32) * 4]);

        let p = pipe_q4_qsa_kv(
            &gpu,
            QSA_OP_ATTN_GATE_WHT_Q,
            m,
            Qwen4KvFmt::F16,
            &b_q,
            &b_g,
            &b_kv,
            &dummy,
            &dummy,
            &b_fr,
            &b_q8,
            &b_sa,
        )
        .unwrap();
        let pc = PcQ4Qsa {
            op: QSA_OP_ATTN_GATE_WHT_Q,
            layer: 0,
            ctx,
            n_head: nh as u32,
            n_kv: nkv as u32,
            hd: hd as u32,
            n_rot: 64,
            top_blk: 512,
            f0: scale,
            f1: 0.0,
        };
        gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), nh as u32, m, false)], 1).unwrap();
        let got_q8: Vec<i8> = read(&gpu, &b_q8, want.len());
        let got_sa: Vec<f32> = read(&gpu, &b_sa, want.len() / 32);
        for i in 0..want.len() {
            let d = got_sa[i / 32];
            let deq = got_q8[i] as f32 * d;
            assert!(
                (deq - want[i]).abs() <= 0.55 * d + 5e-4,
                "QSA_OP_ATTN_GATE_WHT_Q m={m} hd={hd} i={i}: got {deq} want {} d={d}",
                want[i]
            );
        }
    }
}

#[test]
fn gemv_id_misc_and_qwen4_mm_signed_q4_0_match_cpu() {
    let Some(gpu) = try_metal_gpu() else { return };
    let mut rnd = rng(0x9002_0002);
    let dummy = upload(&gpu, &[0u8; 64]);
    let tab = upload(&gpu, bytemuck::cast_slice(&kernels::tables_u32()));
    let zero_ids = upload(&gpu, &[0u8; 64]);
    let ones_rw = upload(&gpu, bytemuck::cast_slice(&[1.0f32; 64]));

    for &(m, rows, k, two_rows) in &[
        (1u32, 256usize, 2048usize, false),
        (1, 512, 2048, true),
        (4, 256, 4096, true),
        (8, 512, 4096, true),
        (16, 256, 2048, false),
    ] {
        let w_f32: Vec<f32> = (0..rows * k).map(|_| rnd(0.25)).collect();
        let (codes, params) = quant_q4_0_cpu(&w_f32, rows, k);
        let w_dq = dequant_q4_0_cpu(&codes, &params, rows, k);
        let x_f32: Vec<f32> = (0..m as usize * k).map(|_| rnd(1.5)).collect();
        let (x_q8, x_sa) = quant_q8_cpu(&x_f32);

        let mut want = vec![0.0f32; m as usize * rows];
        for t in 0..m as usize {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += (x_q8[t * k + j] as f64 * x_sa[t * (k / 32) + j / 32] as f64) * w_dq[r * k + j] as f64;
                }
                want[t * rows + r] = acc as f32;
            }
        }
        let b_c = upload(&gpu, &codes);
        let b_p = upload(&gpu, bytemuck::cast_slice(&params));
        let b_x = upload(&gpu, bytemuck::cast_slice(&x_q8));
        let b_s = upload(&gpu, bytemuck::cast_slice(&x_sa));
        let b_o = upload(&gpu, &vec![0xFFu8; m as usize * rows * 4]);
        let pc = PcIdMisc {
            n_rows: rows as u32,
            n_blocks: (k / 32) as u32,
            act_stride_u32: (k / 4) as u32,
            sa_stride: (k / 32) as u32,
            apply_rw: 1,
        };
        if m <= 8 {
            let ids = if m == 1 {
                upload(&gpu, &[0u8; 64])
            } else {
                let desc: Vec<u32> = [1, 0, m].into_iter().chain(0..m).collect();
                upload(&gpu, bytemuck::cast_slice(&desc))
            };
            let p = pipe_id_misc_m_tab_rows(&gpu, MISC_Q4_0, m, two_rows, &b_c, &b_p, &b_x, &b_s, &ids, &ones_rw, &b_o, &tab).unwrap();
            let gx = (rows as u32).div_ceil(if two_rows { 16 } else { 8 });
            gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), gx, 1, false)], 1).unwrap();
        } else {
            let p = pipe_id_misc_m_tab(&gpu, MISC_Q4_0, 1, &b_c, &b_p, &b_x, &b_s, &zero_ids, &ones_rw, &b_o, &tab).unwrap();
            gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), m, false)], 1).unwrap();
        }
        let got: Vec<f32> = read(&gpu, &b_o, want.len());
        let top = want.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 2e-4 * top + 1e-4, "gemv_id_misc Q4_0 m={m} two={two_rows} {rows}x{k} i={i}: got {g} want {w}");
        }
    }

    for &(n, rows, k, out_mode) in &[(17u32, 128usize, 512usize, 0u32), (65, 256, 2048, 1), (32, 512, 2048, 0)] {
        let w_f32: Vec<f32> = (0..rows * k).map(|_| rnd(0.25)).collect();
        let (codes, params) = quant_q4_0_cpu(&w_f32, rows, k);
        let w_dq = dequant_q4_0_cpu(&codes, &params, rows, k);
        let x_f16: Vec<half::f16> = (0..n as usize * k).map(|_| half::f16::from_f32(rnd(1.0))).collect();
        let x_bits: Vec<u16> = x_f16.iter().map(|v| v.to_bits()).collect();
        let mut want = vec![0.0f32; n as usize * rows];
        for t in 0..n as usize {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += x_f16[t * k + j].to_f32() as f64 * w_dq[r * k + j] as f64;
                }
                want[t * rows + r] = acc as f32;
            }
        }
        let b_c = upload(&gpu, &codes);
        let b_p = upload(&gpu, bytemuck::cast_slice(&params));
        let b_x = upload(&gpu, bytemuck::cast_slice(&x_bits));
        let b_y = upload(&gpu, &vec![0xFFu8; n as usize * rows * if out_mode == 1 { 2 } else { 4 }]);
        let p = pipe_q4_mm(&gpu, Q4_MM_Q4_0, true, out_mode, 64, 64, &b_c, &b_p, &b_x, &b_y, &tab, &dummy).unwrap();
        let pc = PcQ4Mm { m: rows as u32, n, k: k as u32, split_k: 1, hc: 1 };
        gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(64), n.div_ceil(64), 1, false)], 1).unwrap();
        let top = want.iter().fold(1e-5f32, |a, v| a.max(v.abs()));
        if out_mode == 0 {
            let got: Vec<f32> = read(&gpu, &b_y, want.len());
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 3e-3 * top + 1e-3, "qwen4_mm Q4_0 f32 n={n} i={i}: got {g} want {w}");
            }
        } else {
            let got: Vec<u16> = read(&gpu, &b_y, want.len());
            for (i, (&gb, &w)) in got.iter().zip(&want).enumerate() {
                let g = half::f16::from_bits(gb).to_f32();
                assert!((g - w).abs() <= 4e-3 * top + 2e-3, "qwen4_mm Q4_0 f16 n={n} i={i}: got {g} want {w}");
            }
        }
    }
}

#[test]
fn swiglu_unfused_tail_and_verify_nax_m32_cols32() {
    let Some(gpu) = try_metal_gpu() else { return };
    let mut rnd = rng(0x9003_0003);
    let dummy = upload(&gpu, &[0u8; 64]);

    for &(m, n_ff) in &[(1u32, 384usize), (8, 384), (4, 640)] {
        let gate: Vec<f32> = (0..m as usize * n_ff).map(|_| rnd(1.5)).collect();
        let up: Vec<f32> = (0..m as usize * n_ff).map(|_| rnd(1.5)).collect();
        let mut want = vec![0.0f32; m as usize * n_ff];
        for tok in 0..m as usize {
            let dst = &mut want[tok * n_ff..(tok + 1) * n_ff];
            for i in 0..n_ff {
                let g = gate[tok * n_ff + i];
                let u = up[tok * n_ff + i];
                dst[i] = (g / (1.0 + (-g).exp())) * u;
            }
            fwht128_inplace(dst);
        }
        let b_g = upload(&gpu, bytemuck::cast_slice(&gate));
        let b_u = upload(&gpu, bytemuck::cast_slice(&up));
        let b_q8 = upload(&gpu, &vec![0x7Fu8; want.len()]);
        let b_sa = upload(&gpu, &vec![0xFFu8; (want.len() / 32) * 4]);
        let p = pipe_q4_op(&gpu, Q4_OP_SWIGLU_Q, m, &b_g, &b_u, &dummy, &b_q8, &b_sa, &dummy).unwrap();
        let push = q4_op_push(Q4_OP_SWIGLU_Q, n_ff as u32, (n_ff / 32) as u32, 0, 0, 1, 0.0, 0.0);
        gpu.run_items(&[Item::Dispatch2(&p, &push, ((n_ff / 32) as u32).div_ceil(8), m, false)], 1).unwrap();
        let got_q8: Vec<i8> = read(&gpu, &b_q8, want.len());
        let got_sa: Vec<f32> = read(&gpu, &b_sa, want.len() / 32);
        for i in 0..want.len() {
            let d = got_sa[i / 32];
            let deq = got_q8[i] as f32 * d;
            assert!((deq - want[i]).abs() <= 0.51 * d + 1e-4, "SWIGLU unfused tail m={m} n_ff={n_ff} i={i}: got {deq} want {} d={d}", want[i]);
        }
    }

    if !verify_nax_ok(&gpu) {
        return;
    }
    for &(m, rows, k, cols, splits) in &[
        (20u32, 512usize, 2048usize, 32u32, 8u32),
        (32, 1024, 2048, 32, 8),
        (32, 48, 128, 32, 4),
    ] {
        let w_f32: Vec<f32> = (0..rows * k).map(|_| rnd(0.25)).collect();
        let (codes, params) = quant_q4_0_cpu(&w_f32, rows, k);
        let w_dq = dequant_q4_0_cpu(&codes, &params, rows, k);
        let x_f32: Vec<f32> = (0..m as usize * k).map(|_| rnd(1.5)).collect();
        let (x_q8, x_sa) = quant_q8_cpu(&x_f32);
        let mut want = vec![0.0f32; m as usize * rows];
        for t in 0..m as usize {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += (x_q8[t * k + j] as f64 * x_sa[t * (k / 32) + j / 32] as f64) * w_dq[r * k + j] as f64;
                }
                want[t * rows + r] = acc as f32;
            }
        }
        let b_c = upload(&gpu, &codes);
        let b_p = upload(&gpu, bytemuck::cast_slice(&params));
        let b_x = upload(&gpu, bytemuck::cast_slice(&x_q8));
        let b_s = upload(&gpu, bytemuck::cast_slice(&x_sa));
        let b_o = upload(&gpu, &vec![0xFFu8; m as usize * rows * 4]);
        let pipe = pipe_dense_verify_nax(&gpu, Canonical::Q4_0, m, cols, splits, &b_c, &b_p, &b_x, &b_s, &b_o).unwrap();
        let pc = PcQ8 { n_rows: rows as u32, n_blocks: (k / 32) as u32, mode: 0 };
        gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(cols), 1, false)], 1).unwrap();
        let got: Vec<f32> = read(&gpu, &b_o, want.len());
        let top = want.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 2e-5 * top, "verify_nax Q4_0 m={m} {rows}x{k} i={i}: got {g} want {w}");
        }
    }
}
