#![cfg(target_os = "macos")]
//! Parity test for M5+ INT8xINT8->INT32 NAX dense prefill kernels (`qwen4_prefill_int8_nax.metal`).

use anyhow::Result;
use half::f16;
use kernels::qwen4::*;
use vk::{Gpu, Item};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*seed >> 33) as i32) as f32) / (i32::MAX as f32)
}

fn run_case(gpu: &Gpu, m: u32, n: u32, k: u32, tn: u32, out_f16: bool, kgrp: u32) -> Result<()> {
    let grp_sz = if kgrp == 0 { k } else { kgrp };
    let n_grp = k / grp_sz;
    let nb32 = k / 32;

    let mut seed = ((m as u64) << 32) ^ ((n as u64) << 16) ^ (k as u64) ^ (tn as u64 * 17) ^ (kgrp as u64 * 31) ^ u64::from(out_f16);
    // Synthesize Q8_0 weights with realistic varying block scales
    let mut w_codes = vec![0u8; (m * k) as usize];
    let mut w_params = vec![0u16; (m * nb32) as usize];
    for r in 0..m as usize {
        let row_gain = 0.25 + 0.75 * lcg(&mut seed).abs();
        for b in 0..nb32 as usize {
            let sc = row_gain * (0.005 + 0.02 * lcg(&mut seed).abs());
            w_params[r * nb32 as usize + b] = f16::from_f32(sc).to_bits();
            for j in 0..32 {
                let q = (lcg(&mut seed) * 126.0).round().clamp(-127.0, 127.0) as i8;
                w_codes[r * k as usize + b * 32 + j] = q as u8;
            }
        }
    }
    // Synthesize F16 activations
    let mut x_f16 = vec![0u16; (n * k) as usize];
    for t in 0..n as usize {
        let tok_gain = 0.5 + 1.5 * lcg(&mut seed).abs();
        for j in 0..k as usize {
            x_f16[t * k as usize + j] = f16::from_f32(tok_gain * lcg(&mut seed)).to_bits();
        }
    }

    // Upload
    let b_codes = gpu.alloc(w_codes.len() as u64)?;
    gpu.write_buf(&b_codes, &w_codes)?;
    let b_params = gpu.alloc((w_params.len() * 2) as u64)?;
    gpu.write_buf(&b_params, bytemuck::cast_slice(&w_params))?;
    let b_x = gpu.alloc((x_f16.len() * 2) as u64)?;
    gpu.write_buf(&b_x, bytemuck::cast_slice(&x_f16))?;

    let b_wi8 = gpu.alloc((m * k) as u64)?;
    let b_wsc = gpu.alloc((m * n_grp * 4) as u64)?;
    let b_xi8 = gpu.alloc((n * k) as u64)?;
    let b_xsc = gpu.alloc((n * n_grp * 4) as u64)?;
    let out_bytes = (m * n * if out_f16 { 2 } else { 4 }) as u64;
    let b_out = gpu.alloc(out_bytes)?;
    let b_dummy = gpu.alloc(16)?;

    let p_rw = pipe_q4_pf_int8_repack_q8(gpu, kgrp, &b_codes, &b_params, &b_wi8, &b_wsc, &b_dummy)?;
    let p_qx = pipe_q4_pf_int8_quant_x(gpu, kgrp, &b_x, &b_xi8, &b_xsc, &b_dummy)?;
    let p_mm = pipe_q4_pf_int8_matmul(gpu, tn, out_f16, kgrp, &b_wi8, &b_wsc, &b_xi8, &b_xsc, &b_out)?;

    let pc = PcQ4PfInt8 { m, n, k, pad: 0 };
    let pc_b = bytemuck::bytes_of(&pc);
    let items = [
        Item::Dispatch3(&p_rw, pc_b, (m * n_grp).div_ceil(4), 1, 1, false),
        Item::Dispatch3(&p_qx, pc_b, (n * n_grp).div_ceil(4), 1, 1, false),
        Item::Dispatch3(&p_mm, pc_b, m.div_ceil(tn), n.div_ceil(64), 1, true),
    ];
    let rec = gpu.record_items(&items)?;
    let _ = gpu.submit_recorded(&rec)?;

    // Read back GPU repacked int8/scales and output
    let mut got_wi8 = vec![0u8; (m * k) as usize];
    let mut got_wsc = vec![0f32; (m * n_grp) as usize];
    let mut got_xi8 = vec![0u8; (n * k) as usize];
    let mut got_xsc = vec![0f32; (n * n_grp) as usize];
    gpu.read_buf(&b_wi8, &mut got_wi8)?;
    gpu.read_buf(&b_wsc, bytemuck::cast_slice_mut(&mut got_wsc))?;
    gpu.read_buf(&b_xi8, &mut got_xi8)?;
    gpu.read_buf(&b_xsc, bytemuck::cast_slice_mut(&mut got_xsc))?;

    let got: Vec<f32> = if out_f16 {
        let mut h = vec![0u16; (m * n) as usize];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut h))?;
        h.into_iter().map(|v| f16::from_bits(v).to_f32()).collect()
    } else {
        let mut f = vec![0f32; (m * n) as usize];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut f))?;
        f
    };

    // 1. Exact f64 oracle of the quantized int8xint8 matmul (verifies matmul + clamping + edge stores bit-cleanly)
    // 2. Full dequantized Q8_0 x F16 oracle (verifies end-to-end quantization fidelity)
    let mut max_i8_rel = 0.0f64;
    let mut max_i8_abs = 0.0f64;
    let mut dot_q = 0.0f64;
    let mut na_q = 0.0f64;
    let mut nb_q = 0.0f64;
    // Check all edge rows/tokens plus sampled interior points
    let sample_t: Vec<usize> = (0..n as usize).filter(|&t| t < 4 || t + 6 >= n as usize || t % 17 == 0).collect();
    let sample_r: Vec<usize> = (0..m as usize).filter(|&r| r < 4 || r + 6 >= m as usize || r % 23 == 0).collect();
    for &t in &sample_t {
        for &r in &sample_r {
            let mut acc_i8 = 0.0f64;
            for g in 0..n_grp as usize {
                let mut s = 0i64;
                let k0 = g * grp_sz as usize;
                for j in 0..grp_sz as usize {
                    let xv = got_xi8[t * k as usize + k0 + j] as i8 as i64;
                    let wv = got_wi8[r * k as usize + k0 + j] as i8 as i64;
                    s += xv * wv;
                }
                acc_i8 += (s as f64) * (got_xsc[t * n_grp as usize + g] as f64) * (got_wsc[r * n_grp as usize + g] as f64);
            }
            let expected_i8 = if out_f16 { f16::from_f32(acc_i8.clamp(-65504.0, 65504.0) as f32).to_f32() as f64 } else { acc_i8 };
            let gv = got[t * m as usize + r] as f64;
            assert!(gv.is_finite(), "non-finite output at t={t} r={r}");
            let err = (gv - expected_i8).abs();
            let rel = err / expected_i8.abs().max(1.0);
            if err > max_i8_abs { max_i8_abs = err; }
            if rel > max_i8_rel { max_i8_rel = rel; }

            let mut acc_ref = 0.0f64;
            for b in 0..nb32 as usize {
                let sc = f16::from_bits(w_params[r * nb32 as usize + b]).to_f32() as f64;
                let k0 = b * 32;
                let mut bs = 0.0f64;
                for j in 0..32 {
                    let wv = w_codes[r * k as usize + k0 + j] as i8 as f64;
                    let xv = f16::from_bits(x_f16[t * k as usize + k0 + j]).to_f32() as f64;
                    bs += wv * xv;
                }
                acc_ref += bs * sc;
            }
            dot_q += gv * acc_ref;
            na_q += gv * gv;
            nb_q += acc_ref * acc_ref;
        }
    }
    let cos = dot_q / (na_q.sqrt() * nb_q.sqrt());
    // 1 ULP of FP16 is 2^-10 (~9.8e-4); FP32 FMA vs f64 is <= 1e-5 relative.
    let rel_tol = if out_f16 { 1.1e-3 } else { 1e-5 };
    eprintln!(
        "case M={m} N={n} K={k} TN={tn} f16={out_f16} kgrp={kgrp}: max_abs={max_i8_abs:.6} max_rel={max_i8_rel:.6} cos_vs_q8f16={cos:.6}"
    );
    assert!(max_i8_rel <= rel_tol, "INT8 matmul mismatch: max_rel={max_i8_rel} > {rel_tol} (max_abs={max_i8_abs})");
    assert!(cos >= 0.999, "Q8xF16 cosine too low: {cos}");
    Ok(())
}

#[test]
fn prefill_int8_nax_parity() -> Result<()> {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping (no GPU): {e}");
            return Ok(());
        }
    };
    if !prefill_nax_ok(&gpu) {
        eprintln!("skipping (GPU does not support prefill NAX)");
        return Ok(());
    }
    for &kgrp in &[0u32, 256u32] {
        for &tn in &[64u32, 128u32] {
            for &out_f16 in &[false, true] {
                run_case(&gpu, 512, 64, 512, tn, out_f16, kgrp)?;
                run_case(&gpu, 516, 67, 512, tn, out_f16, kgrp)?;
                run_case(&gpu, 532, 131, 1024, tn, out_f16, kgrp)?;
            }
        }
    }
    Ok(())
}

#[test]
fn hc_up_mix_i8_xn_parity() -> Result<()> {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(_) => return Ok(()),
    };
    if !prefill_nax_ok(&gpu) {
        return Ok(());
    }
    let (m, n, k, hc) = (256usize, 77usize, 256usize, 4usize);
    let mut seed = 0x5150_BEEFu64;
    let w_i8: Vec<u8> = (0..hc * m * k).map(|_| (lcg(&mut seed) * 120.0).round() as i8 as u8).collect();
    let w_sc: Vec<f32> = (0..hc * m).map(|_| 0.005 + 0.02 * lcg(&mut seed).abs()).collect();
    let x_i8: Vec<u8> = (0..n * k).map(|_| (lcg(&mut seed) * 120.0).round() as i8 as u8).collect();
    let x_sc: Vec<f32> = (0..n).map(|_| 0.01 + 0.03 * lcg(&mut seed).abs()).collect();
    let xn_f: Vec<f32> = (0..n * hc * m).map(|_| lcg(&mut seed) * 3.0).collect();
    let xn_h: Vec<u16> = xn_f.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let mut xn_i8 = vec![0u8; n * hc * m];
    let mut xn_sc = vec![0.0f32; n];
    for t in 0..n {
        let row = &xn_f[t * hc * m..(t + 1) * hc * m];
        let amax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let sc = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        xn_sc[t] = sc;
        for (i, &v) in row.iter().enumerate() {
            xn_i8[t * hc * m + i] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    let b_wi8 = gpu.alloc(w_i8.len() as u64)?; gpu.write_buf(&b_wi8, &w_i8)?;
    let b_wsc = gpu.alloc((w_sc.len() * 4) as u64)?; gpu.write_buf(&b_wsc, bytemuck::cast_slice(&w_sc))?;
    let b_xi8 = gpu.alloc(x_i8.len() as u64)?; gpu.write_buf(&b_xi8, &x_i8)?;
    let b_xsc = gpu.alloc((x_sc.len() * 4) as u64)?; gpu.write_buf(&b_xsc, bytemuck::cast_slice(&x_sc))?;
    let b_xnh = gpu.alloc((xn_h.len() * 2) as u64)?; gpu.write_buf(&b_xnh, bytemuck::cast_slice(&xn_h))?;
    let b_xni = gpu.alloc(xn_i8.len() as u64)?; gpu.write_buf(&b_xni, &xn_i8)?;
    let b_xns = gpu.alloc((xn_sc.len() * 4) as u64)?; gpu.write_buf(&b_xns, bytemuck::cast_slice(&xn_sc))?;
    let b_out_ref = gpu.alloc((n * m * 2) as u64)?;
    let b_out_i8  = gpu.alloc((n * m * 2) as u64)?;
    let dummy = gpu.alloc(256)?;

    let p_ref = pipe_q4_pf_int8_hc_up_mix(&gpu, true, 256, &b_wi8, &b_wsc, &b_xi8, &b_xsc, &b_xnh, &b_out_ref, &dummy)?;
    let p_i8  = pipe_q4_pf_int8_hc_up_mix_i8(&gpu, 256, &b_wi8, &b_wsc, &b_xi8, &b_xsc, &b_xni, &b_xns, &b_out_i8)?;
    let pc = PcQ4PfInt8 { m: m as u32, n: n as u32, k: k as u32, pad: hc as u32 };
    gpu.run_items(
        &[
            Item::Dispatch3(&p_ref, bytemuck::bytes_of(&pc), (m as u32).div_ceil(128), (n as u32).div_ceil(32), 1, false),
            Item::Dispatch3(&p_i8,  bytemuck::bytes_of(&pc), (m as u32).div_ceil(128), (n as u32).div_ceil(32), 1, false),
        ],
        1,
    )?;
    let mut ref_h = vec![0u16; n * m];
    let mut got_h = vec![0u16; n * m];
    gpu.read_buf(&b_out_ref, bytemuck::cast_slice_mut(&mut ref_h))?;
    gpu.read_buf(&b_out_i8,  bytemuck::cast_slice_mut(&mut got_h))?;
    let (mut dot, mut na, mut nb, mut mse) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&rh, &gh) in ref_h.iter().zip(&got_h) {
        let (r, g) = (f16::from_bits(rh).to_f32() as f64, f16::from_bits(gh).to_f32() as f64);
        assert!(r.is_finite() && g.is_finite());
        dot += r * g; na += r * r; nb += g * g; mse += (g - r) * (g - r);
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    let rel = (mse / na.max(1e-30)).sqrt();
    eprintln!("hc_up_mix_i8_xn vs f16_xn: cos={cos:.6} rel={rel:.5}");
    assert!(cos >= 0.9999 && rel <= 0.01, "hc_up_mix_i8_xn mismatch: cos={cos} rel={rel}");
    Ok(())
}

#[test]
fn moe_int8_pair_load_parity() -> Result<()> {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(_) => return Ok(()),
    };
    if !prefill_nax_ok(&gpu) {
        return Ok(());
    }
    let (n_exp, m_gu, k_gu, d_m, k_exp) = (4usize, 512usize, 512usize, 256usize, 8usize);
    let cnts = [7u32, 23, 32, 49, 64, 71];
    let total_slots: usize = cnts.iter().map(|&c| c as usize).sum();
    let n_tok = total_slots.div_ceil(k_exp) + 2;
    let mut seed = 0xCAFE_BABEu64;

    let mut ttab = vec![cnts.len() as u32];
    let mut start = 0u32;
    for (ti, &cnt) in cnts.iter().enumerate() {
        ttab.push((ti % n_exp) as u32);
        ttab.push(start);
        ttab.push(cnt);
        start += cnt;
    }
    let sslots: Vec<u32> = (0..total_slots as u32).map(|i| (i * 7) % (n_tok * k_exp) as u32).collect();
    let rw: Vec<f32> = (0..n_tok * k_exp).map(|_| 0.1 + 0.4 * lcg(&mut seed).abs()).collect();
    let x_f: Vec<f32> = (0..n_tok * k_gu).map(|_| lcg(&mut seed) * 2.0).collect();
    let x_h: Vec<u16> = x_f.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let mut x_i8 = vec![0u8; n_tok * k_gu];
    let mut x_sc = vec![0.0f32; n_tok];
    for t in 0..n_tok {
        let row = &x_f[t * k_gu..(t + 1) * k_gu];
        let amax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        x_sc[t] = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for (i, &v) in row.iter().enumerate() {
            x_i8[t * k_gu + i] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }

    let b_ttab = gpu.alloc((ttab.len() * 4) as u64)?; gpu.write_buf(&b_ttab, bytemuck::cast_slice(&ttab))?;
    let b_sslots = gpu.alloc((sslots.len() * 4) as u64)?; gpu.write_buf(&b_sslots, bytemuck::cast_slice(&sslots))?;
    let b_rw = gpu.alloc((rw.len() * 4) as u64)?; gpu.write_buf(&b_rw, bytemuck::cast_slice(&rw))?;
    let b_xh = gpu.alloc((x_h.len() * 2) as u64)?; gpu.write_buf(&b_xh, bytemuck::cast_slice(&x_h))?;
    let b_xi8 = gpu.alloc(x_i8.len() as u64)?; gpu.write_buf(&b_xi8, &x_i8)?;
    let b_xsc = gpu.alloc((x_sc.len() * 4) as u64)?; gpu.write_buf(&b_xsc, bytemuck::cast_slice(&x_sc))?;
    let dummy = gpu.alloc(256)?;
    let b_med_i8 = gpu.alloc((total_slots * m_gu * 2) as u64)?;
    let b_med_f16 = gpu.alloc((total_slots * m_gu * 2) as u64)?;
    let b_ri8 = gpu.alloc(((total_slots + 64) * m_gu) as u64)?;
    let b_rsc = gpu.alloc(((total_slots + 64) * 4) as u64)?;

    for &(fmt, cb, pb) in &[(Q4_MOE_IQ4XS, 128usize, 8usize), (Q4_MOE_Q4K, 128, 16), (Q4_MOE_Q5K, 160, 16), (Q4_MOE_Q6K, 192, 18)] {
        let blocks = k_gu / 256;
        let gc: Vec<u8> = (0..n_exp * m_gu * blocks * cb).map(|_| (lcg(&mut seed).abs() * 255.0) as u8).collect();
        let uc: Vec<u8> = (0..n_exp * m_gu * blocks * cb).map(|_| (lcg(&mut seed).abs() * 255.0) as u8).collect();
        let dc: Vec<u8> = (0..n_exp * d_m * (m_gu / 256) * cb).map(|_| (lcg(&mut seed).abs() * 255.0) as u8).collect();
        let make_p = |n_rows: usize, n_blks: usize, s: &mut u64| -> Vec<u8> {
            let mut v = vec![0u8; n_exp * n_rows * n_blks * pb];
            for chunk in v.chunks_exact_mut(pb) {
                for b in chunk.iter_mut() { *b = (lcg(s).abs() * 63.0) as u8; }
                let d_bits = f16::from_f32(0.002 + 0.004 * lcg(s).abs()).to_le_bytes();
                let m_bits = f16::from_f32(0.001 + 0.002 * lcg(s).abs()).to_le_bytes();
                if fmt == Q4_MOE_Q6K {
                    chunk[16..18].copy_from_slice(&d_bits);
                } else {
                    chunk[0..2].copy_from_slice(&d_bits);
                    if pb >= 4 { chunk[2..4].copy_from_slice(&m_bits); }
                }
            }
            v
        };
        let gp = make_p(m_gu, blocks, &mut seed);
        let up = make_p(m_gu, blocks, &mut seed);
        let dp = make_p(d_m, m_gu / 256, &mut seed);
        let b_gc = gpu.alloc(gc.len() as u64)?; gpu.write_buf(&b_gc, &gc)?;
        let b_uc = gpu.alloc(uc.len() as u64)?; gpu.write_buf(&b_uc, &uc)?;
        let b_dc = gpu.alloc(dc.len() as u64)?; gpu.write_buf(&b_dc, &dc)?;
        let b_gp = gpu.alloc(gp.len() as u64)?; gpu.write_buf(&b_gp, &gp)?;
        let b_up = gpu.alloc(up.len() as u64)?; gpu.write_buf(&b_up, &up)?;
        let b_dp = gpu.alloc(dp.len() as u64)?; gpu.write_buf(&b_dp, &dp)?;

        let b_out_i8 = gpu.alloc((total_slots * d_m * 2) as u64)?;
        let b_out_f16 = gpu.alloc((total_slots * d_m * 2) as u64)?;
        let pc_gu = PcQ4MoeMm { m: m_gu as u32, k: k_gu as u32, k_exp: k_exp as u32 };
        let pc_q = PcQ4PfInt8 { m: d_m as u32, n: total_slots as u32, k: m_gu as u32, pad: 0 };
        let pc_dn = PcQ4MoeMm { m: d_m as u32, k: m_gu as u32, k_exp: k_exp as u32 };

        let p_gu_i8 = pipe_q4_pf_int8_moe(&gpu, true, fmt, &b_gc, &b_gp, &b_xi8, &b_xsc, &b_sslots, &b_ttab, &b_uc, &b_up, &b_med_i8)?;
        let p_q = pipe_q4_pf_int8_quant_bf16_256(&gpu, &b_med_i8, &b_ri8, &b_rsc, &dummy)?;
        let p_dn_i8 = pipe_q4_pf_int8_moe(&gpu, false, fmt, &b_dc, &b_dp, &b_ri8, &b_rsc, &b_sslots, &b_ttab, &b_rw, &b_rw, &b_out_i8)?;
        let p_gu_f16 = pipe_q4_moe_prefill_nax(&gpu, true, fmt, 0, 0, false, &b_gc, &b_gp, &b_xh, &b_sslots, &b_ttab, &b_uc, &b_up, &b_med_f16)?;
        let p_dn_f16 = pipe_q4_moe_prefill_nax(&gpu, false, fmt, 0, 0, false, &b_dc, &b_dp, &b_med_f16, &b_sslots, &b_ttab, &b_rw, &b_rw, &b_out_f16)?;
        gpu.run_items(
            &[
                Item::Dispatch3(&p_gu_i8, bytemuck::bytes_of(&pc_gu), (m_gu / 32) as u32, cnts.len() as u32, 1, false),
                Item::Dispatch3(&p_q, bytemuck::bytes_of(&pc_q), (total_slots as u32).div_ceil(4), 1, 1, true),
                Item::Dispatch3(&p_dn_i8, bytemuck::bytes_of(&pc_dn), (d_m / 64) as u32, cnts.len() as u32, 1, true),
                Item::Dispatch3(&p_gu_f16, bytemuck::bytes_of(&pc_gu), (m_gu / 32) as u32, cnts.len() as u32, 1, false),
                Item::Dispatch3(&p_dn_f16, bytemuck::bytes_of(&pc_dn), (d_m / 64) as u32, cnts.len() as u32, 1, true),
            ],
            1,
        )?;
        let mut h_i8 = vec![0u16; total_slots * d_m];
        let mut h_f16 = vec![0u16; total_slots * d_m];
        gpu.read_buf(&b_out_i8, bytemuck::cast_slice_mut(&mut h_i8))?;
        gpu.read_buf(&b_out_f16, bytemuck::cast_slice_mut(&mut h_f16))?;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in h_i8.iter().zip(&h_f16) {
            let (x, y) = (f16::from_bits(a).to_f32() as f64, f16::from_bits(b).to_f32() as f64);
            assert!(x.is_finite() && y.is_finite());
            dot += x * y; na += x * x; nb += y * y;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        eprintln!("moe_int8_pair_load fmt={fmt} vs fp16_nax: cos={cos:.6}");
        assert!(cos >= 0.99, "moe_int8_pair_load mismatch fmt={fmt}: cos={cos}");
    }
    Ok(())
}
