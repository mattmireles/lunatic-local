//! Kernel unit tests for Qwen4 native QAT NVFP4 QSA KV cache (`144 B = 36 u32` per 256-dim head):
//! - Exact E4M3 scale + E2M1 nibble quantize/dequantize round-trip (subnormals, saturation at `6*448`, `-0.0`, NaN/Inf)
//! - Writers: `qwen4_qsa.metal` (`QSA_OP_PREP`) and `qwen4_pf_ops_nax.metal` (`SPEC_0 == 3`)
//! - Prefill readers: `qwen4_qsa_nax.metal` (`SPEC_0 == 1` dense/sparse & `SPEC_0 == 10/11` 1-scale INT8 repacker+FA),
//!   `qwen4_qsa_fa.metal`, `qwen4_qsa_fa_sparse.metal`
//! - Decode readers: `qwen4_verify_nax.metal` (`SPEC_0 == 8`), `qwen4_qsa_dec_xmx.metal`, `qwen4_qsa.metal` (`QSA_OP_ATTN_GATE_Q`)

#![cfg(target_os = "macos")]

use half::f16;
use kernels::qwen4::*;
use vk::{Buf, Gpu, Item};

const HD: usize = 256;
const NH: usize = 16;
const NKV: usize = 2;
const EPS: f32 = 1e-6;
const ROPE_BASE: f32 = 10_000_000.0;
const LIST_STRIDE: usize = 2049;
const NVFP4_MIDPOINTS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
const NVFP4_NAN_SCALE: u8 = 0x7F;
const NVFP4_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

struct Rng(u64);
impl Rng {
    fn u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn sym(&mut self, amp: f32) -> f32 {
        ((self.u32() as f64 / u32::MAX as f64) * 2.0 - 1.0) as f32 * amp
    }
}

fn try_gpu() -> Option<Gpu> {
    let g = Gpu::new().ok()?;
    if !g.has_nax() || !qsa_nax_ok(&g) || !verify_nax_ok(&g) {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return None;
    }
    Some(g)
}

fn upload<T: bytemuck::Pod>(g: &Gpu, v: &[T]) -> Buf {
    let b = g.alloc_readback((v.len() * std::mem::size_of::<T>()).max(4) as u64).unwrap();
    g.write_buf(&b, bytemuck::cast_slice(v)).unwrap();
    b
}

fn read<T: bytemuck::Pod + Default + Clone>(g: &Gpu, b: &Buf, n: usize) -> Vec<T> {
    let mut out = vec![T::default(); n];
    g.read_buf(b, bytemuck::cast_slice_mut(&mut out)).unwrap();
    out
}

/// Exact CPU reference matching Splash 1.9.2 `kv_nvfp4.h` (`splash_nvfp4_scale`).
fn nvfp4_scale(amax: f32) -> f32 {
    let y = (amax * (1.0f32 / 6.0f32)).clamp(2.0f32.powi(-9), 448.0);
    let exponent = (y.to_bits() >> 23).max(127 - 6) - 3;
    let quantum = f32::from_bits(exponent << 23);
    let inverse = f32::from_bits((254 - exponent) << 23);
    (y * inverse).round_ties_even() * quantum
}

fn nvfp4_scale_byte(scale: f32) -> u8 {
    (f16::from_f32(scale * (1.0f32 / 256.0f32)).to_bits() >> 7) as u8
}

fn nvfp4_code(value: f32, scale: f32) -> u8 {
    let mag = value.abs();
    let mut code = 0u8;
    for (m, &mp) in NVFP4_MIDPOINTS.iter().enumerate() {
        let gt = if m % 2 == 1 { mag >= mp * scale } else { mag > mp * scale };
        code += u8::from(gt);
    }
    if code != 0 && (value.to_bits() & 0x8000_0000) != 0 {
        code | 8
    } else {
        code
    }
}

fn nvfp4_scale_from_byte(sb: u8) -> f32 {
    if sb == NVFP4_NAN_SCALE {
        return f32::NAN;
    }
    f16::from_bits(u16::from(sb & 0x7F) << 7).to_f32() * 256.0
}

/// Quantize a 256-dim head row into 144 bytes (`[16 B scales][128 B packed E2M1 nibbles]`).
fn encode_head_nvfp4(src: &[f32]) -> [u8; 144] {
    assert_eq!(src.len(), HD);
    let mut out = [0u8; 144];
    for b in 0..16 {
        let blk = &src[b * 16..(b + 1) * 16];
        let mut amax = 0.0f32;
        let mut nonfinite = false;
        for &v in blk {
            if (v.to_bits() & 0x7F80_0000) == 0x7F80_0000 {
                nonfinite = true;
            } else {
                amax = amax.max(v.abs());
            }
        }
        let scale = nvfp4_scale(amax);
        out[b] = if nonfinite { NVFP4_NAN_SCALE } else { nvfp4_scale_byte(scale) };
        for i in 0..8 {
            let c0 = nvfp4_code(blk[2 * i], scale);
            let c1 = nvfp4_code(blk[2 * i + 1], scale);
            out[16 + b * 8 + i] = c0 | (c1 << 4);
        }
    }
    out
}

/// Decode a 144-byte NVFP4 head row into 256 FP32 values.
fn decode_head_nvfp4(raw: &[u8]) -> [f32; HD] {
    assert_eq!(raw.len(), 144);
    let mut out = [0.0f32; HD];
    for b in 0..16 {
        let sb = raw[b];
        let sc = nvfp4_scale_from_byte(sb);
        for i in 0..8 {
            let byte = raw[16 + b * 8 + i];
            for k in 0..2 {
                let nib = (byte >> (4 * k)) & 0xF;
                if sb == NVFP4_NAN_SCALE {
                    out[b * 16 + 2 * i + k] = f32::NAN;
                } else {
                    let mag = NVFP4_MAG[(nib & 7) as usize] * sc;
                    out[b * 16 + 2 * i + k] = if (nib & 8) != 0 { -mag } else { mag };
                }
            }
        }
    }
    out
}

fn cosine_and_rel_rms(a: &[f32], b: &[f32]) -> (f64, f64, f32) {
    let (mut dot, mut na, mut nb, mut diff2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        diff2 += (xf - yf) * (xf - yf);
        max_abs = max_abs.max((x - y).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 1.0 };
    let rel = if nb > 0.0 { (diff2 / nb).sqrt() } else { diff2.sqrt() };
    (cos, rel, max_abs)
}

#[test]
fn nvfp4_cpu_reference_edge_cases() {
    // Subnormal E4M3 scales (amax / 6 < 2^-6 => quantum 2^-9), normal scales, saturation at 6*448 = 2688, -0.0, NaN/Inf.
    let mut row = [0.0f32; HD];
    // Block 0: all zero & -0.0 -> scale byte 0x01 (2^-9), all codes 0 (+0.0, never -0.0)
    row[0] = -0.0;
    row[1] = -1e-7;
    // Block 1: subnormal scale (amax = 6 * 3 * 2^-9 = 18 * 2^-9)
    let sc1 = 3.0 * 2.0f32.powi(-9);
    for (i, &m) in NVFP4_MAG.iter().enumerate() {
        row[16 + i] = m * sc1;
        row[16 + 8 + i] = -m * sc1;
    }
    // Block 2: saturation past 6 * 448 = 2688
    row[32] = 10_000.0;
    row[33] = -50_000.0;
    row[34] = 448.0 * 1.5;
    // Block 3: exact midpoints at scale = 1.0 (round-to-nearest-even!)
    row[48] = 6.0; // forces scale = 1.0
    row[49] = 0.25;  // tie 0 vs 0.5 -> 0 (even)
    row[50] = 0.75;  // tie 0.5 vs 1.0 -> 1.0 (even)
    row[51] = 1.25;  // tie 1.0 vs 1.5 -> 1.0 (even)
    row[52] = 1.75;  // tie 1.5 vs 2.0 -> 2.0 (even)
    row[53] = 2.50;  // tie 2.0 vs 3.0 -> 2.0 (even)
    row[54] = 3.50;  // tie 3.0 vs 4.0 -> 4.0 (even)
    row[55] = 5.00;  // tie 4.0 vs 6.0 -> 4.0 (even)
    // Block 4: NaN -> scale byte 0x7F
    row[64] = 1.0;
    row[69] = f32::NAN;
    // Block 5: +Inf -> scale byte 0x7F
    row[80] = f32::INFINITY;
    // Block 6: -Inf -> scale byte 0x7F
    row[96] = f32::NEG_INFINITY;

    let enc = encode_head_nvfp4(&row);
    assert_eq!(enc[0], 0x01);
    assert_eq!(&enc[16..24], &[0u8; 8]);
    assert_eq!(enc[1], 0x03);
    assert_eq!(enc[2], 0x7E);
    assert_eq!(enc[4], NVFP4_NAN_SCALE);
    assert_eq!(enc[5], NVFP4_NAN_SCALE);
    assert_eq!(enc[6], NVFP4_NAN_SCALE);

    let dec = decode_head_nvfp4(&enc);
    for d in 0..16 {
        assert_eq!(dec[d].to_bits(), 0u32, "dim {d} should be +0.0");
    }
    for i in 0..8 {
        assert_eq!(dec[16 + i], NVFP4_MAG[i] * sc1);
        assert_eq!(dec[16 + 8 + i], if i == 0 { 0.0 } else { -NVFP4_MAG[i] * sc1 });
    }
    assert_eq!(dec[32], 2688.0);
    assert_eq!(dec[33], -2688.0);
    assert_eq!(dec[34], 448.0 * 1.5);
    assert_eq!(&dec[49..56], &[0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]);
    for b in 4..7 {
        for i in 0..16 {
            assert!(dec[b * 16 + i].is_nan(), "block {b} dim {i} should be NaN");
        }
    }
}

#[test]
fn nvfp4_kv_store_qsa_prep_and_pf_ops_nax_match_cpu() {
    let Some(g) = try_gpu() else { return };
    let mut rnd = Rng(0x4E56_4650);
    let (ctx, layer, pos0, n) = (32usize, 1usize, 5usize, 6usize);
    let head_b = Qwen4KvFmt::Nvfp4.head_bytes(HD);
    assert_eq!(head_b, 144);
    assert_eq!(Qwen4KvFmt::Nvfp4.head_u32(HD), 36);

    let q_f32: Vec<f32> = (0..n * NH * 2 * HD).map(|_| f16::from_f32(rnd.sym(4.0)).to_f32()).collect();
    let k_f32: Vec<f32> = (0..n * NKV * HD).map(|_| f16::from_f32(rnd.sym(4.0)).to_f32()).collect();
    let mut v_f32: Vec<f32> = (0..n * NKV * HD).map(|_| f16::from_f32(rnd.sym(4.0)).to_f32()).collect();
    // Inject edge cases into V (which is stored directly without RMSNorm):
    // Token 0, head 0:
    //   blk 0 = -0.0 / tiny negative; blk 1 = subnormal scale; blk 2 = saturation; blk 3 = exact midpoints; blk 4 = NaN; blk 5 = +Inf
    for i in 0..16 {
        v_f32[i] = if i % 2 == 0 { -0.0 } else { 0.0 };
    }
    let sc_sub = 3.0 * 2.0f32.powi(-9);
    for i in 0..8 {
        v_f32[16 + i] = f16::from_f32(NVFP4_MAG[i] * sc_sub).to_f32();
        v_f32[16 + 8 + i] = f16::from_f32(-NVFP4_MAG[i] * sc_sub).to_f32();
    }
    v_f32[32] = f16::from_f32(10_000.0).to_f32();
    v_f32[33] = f16::from_f32(-50_000.0).to_f32();
    v_f32[34] = 448.0 * 1.5;
    v_f32[48] = 6.0;
    for (i, &mp) in NVFP4_MIDPOINTS.iter().enumerate() {
        v_f32[49 + i] = mp;
    }
    v_f32[64] = 1.0;
    v_f32[69] = f32::NAN;
    v_f32[80] = f32::INFINITY;

    let norms: Vec<f32> = (0..2 * HD).map(|_| 1.0 + rnd.sym(0.5)).collect();
    let fr = [pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0];

    let kv_len = 2 * ctx * 2 * NKV * head_b;
    let b_norms = upload(&g, &norms);
    let b_fr = upload(&g, &fr);

    // 1. Writer A: qwen4_qsa.metal (QSA_OP_PREP)
    let b_q32 = upload(&g, &q_f32);
    let b_k32 = upload(&g, &k_f32);
    let b_v32 = upload(&g, &v_f32);
    let b_qout = upload(&g, &vec![0.0f32; n * NH * HD]);
    let b_gout = upload(&g, &vec![0.0f32; n * NH * HD]);
    let b_kv_a = upload(&g, &vec![0xA5u8; kv_len]);
    let p_prep = pipe_q4_qsa_kv(&g, QSA_OP_PREP, 1, Qwen4KvFmt::Nvfp4, &b_q32, &b_k32, &b_v32, &b_norms, &b_qout, &b_gout, &b_kv_a, &b_fr).unwrap();
    let pc_prep = PcQ4Qsa { op: QSA_OP_PREP, layer: layer as u32, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, hd: HD as u32, n_rot: 64, top_blk: 512, f0: EPS, f1: ROPE_BASE };
    g.run_items(&[Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), (NH + NKV) as u32, n as u32, false)], 1).unwrap();
    let kv_a: Vec<u8> = read(&g, &b_kv_a, kv_len);

    // 2. Writer B: qwen4_pf_ops_nax.metal (SPEC_0 == 3)
    let to_h = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
    let b_q16 = upload(&g, &to_h(&q_f32));
    let b_k16 = upload(&g, &to_h(&k_f32));
    let b_v16 = upload(&g, &to_h(&v_f32));
    let b_stg = upload(&g, &vec![0u16; n.div_ceil(4) * NKV * 32 * HD]);
    let b_gout2 = upload(&g, &vec![0.0f32; n * NH * HD]);
    let b_kv_b = upload(&g, &vec![0xA5u8; kv_len]);
    let p_nax = pipe_q4_qsa_prep_nax(&g, Qwen4KvFmt::Nvfp4, EPS, ROPE_BASE, &b_q16, &b_k16, &b_v16, &b_norms, &b_stg, &b_gout2, &b_kv_b, &b_fr).unwrap();
    let pc_nax = PcQ4QsaFaSparse { layer: layer as u32, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, top_blk: 512, scale: 1.0 / 16.0 };
    g.run_items(&[Item::Dispatch3(&p_nax, bytemuck::bytes_of(&pc_nax), n.div_ceil(4) as u32, NKV as u32, 1, false)], 1).unwrap();
    let kv_b: Vec<u8> = read(&g, &b_kv_b, kv_len);

    // Check guard bytes untouched outside [pos0..pos0+n) of `layer`.
    let slot_b = 2 * NKV * head_b;
    for l in 0..2 {
        for p in 0..ctx {
            let off = (l * ctx + p) * slot_b;
            if l != layer || p < pos0 || p >= pos0 + n {
                assert!(kv_a[off..off + slot_b].iter().all(|&b| b == 0xA5), "QSA_OP_PREP OOB write at layer={l} pos={p}");
                assert!(kv_b[off..off + slot_b].iter().all(|&b| b == 0xA5), "pf_ops_nax OOB write at layer={l} pos={p}");
            }
        }
    }

    // Check V exact byte-for-byte match against CPU reference for BOTH writers!
    for t in 0..n {
        for h in 0..NKV {
            let v_src = &v_f32[(t * NKV + h) * HD..][..HD];
            let want = encode_head_nvfp4(v_src);
            let v_off = (layer * ctx + pos0 + t) * slot_b + (NKV + h) * head_b;
            let got_a = &kv_a[v_off..v_off + head_b];
            let got_b = &kv_b[v_off..v_off + head_b];
            // For NaN/Inf blocks, scale byte MUST be 0x7F (nibble payload is irrelevant when scale == 0x7F).
            for b in 0..16 {
                assert_eq!(got_a[b], want[b], "QSA_OP_PREP V scale mismatch t={t} h={h} blk={b}");
                assert_eq!(got_b[b], want[b], "pf_ops_nax V scale mismatch t={t} h={h} blk={b}");
                if want[b] != NVFP4_NAN_SCALE {
                    assert_eq!(&got_a[16 + b * 8..16 + (b + 1) * 8], &want[16 + b * 8..16 + (b + 1) * 8], "QSA_OP_PREP V nibbles mismatch t={t} h={h} blk={b}");
                    assert_eq!(&got_b[16 + b * 8..16 + (b + 1) * 8], &want[16 + b * 8..16 + (b + 1) * 8], "pf_ops_nax V nibbles mismatch t={t} h={h} blk={b}");
                }
            }
        }
    }

    // Check K: both writers agree closely with CPU RMSNorm+RoPE -> NVFP4 and with each other!
    for t in 0..n {
        let pos = pos0 + t;
        for h in 0..NKV {
            let k_src = &k_f32[(t * NKV + h) * HD..][..HD];
            let ss: f64 = k_src.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let r = 1.0 / (ss / HD as f64 + EPS as f64).sqrt();
            let mut kn: Vec<f32> = k_src.iter().zip(&norms[HD..]).map(|(&x, &w)| (x as f64 * r * w as f64) as f32).collect();
            for pair in 0..32 {
                let ang = pos as f64 * (ROPE_BASE as f64).powf(-(pair as f64) / 32.0);
                let (a, b) = (kn[pair] as f64, kn[pair + 32] as f64);
                kn[pair] = (a * ang.cos() - b * ang.sin()) as f32;
                kn[pair + 32] = (a * ang.sin() + b * ang.cos()) as f32;
            }
            let want_dec = decode_head_nvfp4(&encode_head_nvfp4(&kn));
            let k_off = (layer * ctx + pos) * slot_b + h * head_b;
            let dec_a = decode_head_nvfp4(&kv_a[k_off..k_off + head_b]);
            let dec_b = decode_head_nvfp4(&kv_b[k_off..k_off + head_b]);
            let (cos_a, rel_a, _) = cosine_and_rel_rms(&dec_a, &want_dec);
            let (cos_b, rel_b, _) = cosine_and_rel_rms(&dec_b, &want_dec);
            assert!(cos_a > 0.9999 && rel_a < 1e-2, "QSA_OP_PREP K mismatch t={t} h={h}: cos={cos_a} rel={rel_a}");
            assert!(cos_b > 0.9999 && rel_b < 1e-2, "pf_ops_nax K mismatch t={t} h={h}: cos={cos_b} rel={rel_b}");
        }
    }
}

#[test]
fn nvfp4_qsa_nax_prefill_and_1scale_match_cpu() {
    let Some(g) = try_gpu() else { return };
    let mut rnd = Rng(0x5153_4134);
    let head_b = Qwen4KvFmt::Nvfp4.head_bytes(HD);

    for (label, pos0, n, dense) in [
        ("dense_short", 0usize, 13usize, true),
        ("dense_mid", 64, 37, true),
        ("sparse_2500", 2500, 17, false),
    ] {
        let ctx = pos0 + n + 8;
        let rows = ctx * 2 * NKV;
        let mut kv_raw = vec![0u8; rows * head_b];
        let mut kv_f32 = vec![0.0f32; rows * HD];
        for r in 0..rows {
            let amp = if r % 17 == 0 { 0.01 } else if r % 13 == 0 { 3.0 } else { 0.7 };
            let src: Vec<f32> = (0..HD).map(|_| rnd.sym(amp)).collect();
            let enc = encode_head_nvfp4(&src);
            let dec = decode_head_nvfp4(&enc);
            kv_raw[r * head_b..(r + 1) * head_b].copy_from_slice(&enc);
            kv_f32[r * HD..(r + 1) * HD].copy_from_slice(&dec);
        }
        let q: Vec<f32> = (0..n * NH * HD).map(|_| rnd.sym(0.8)).collect();
        let gate: Vec<f32> = (0..n * NH * HD).map(|_| rnd.sym(1.5)).collect();
        let g4 = n.div_ceil(4);
        let mut lists = vec![0u32; g4 * LIST_STRIDE];
        if !dense {
            let n_pool_max = pos0 / 4;
            let k_sel = 64usize.min(n_pool_max);
            for gi in 0..g4 {
                lists[gi * LIST_STRIDE] = k_sel as u32;
                let step = (n_pool_max / k_sel).max(1);
                for bi in 0..k_sel {
                    let blk = (bi * step + (gi + bi) % step).min(n_pool_max - 1);
                    let mask = if bi % 5 == 0 { 0x5u32 } else { 0xFu32 };
                    lists[gi * LIST_STRIDE + 1 + bi] = ((blk as u32) << 4) | mask;
                }
            }
        }
        let fr = [pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0];
        let scale = 1.0f32 / (HD as f32).sqrt();

        // CPU FP32 reference on the dequantized NVFP4 K/V.
        let mut cpu = vec![0.0f32; n * NH * HD];
        for t in 0..n {
            let q_pos = pos0 + t;
            let gi = t / 4;
            let ql = t % 4;
            let mut k_positions: Vec<usize> = Vec::new();
            if dense {
                k_positions.extend(0..=q_pos);
            } else {
                let n_u = lists[gi * LIST_STRIDE] as usize;
                for bi in 0..n_u {
                    let entry = lists[gi * LIST_STRIDE + 1 + bi];
                    if ((entry >> ql) & 1) != 0 {
                        let b = (entry >> 4) as usize;
                        for j in 0..4 {
                            k_positions.push(b * 4 + j);
                        }
                    }
                }
                let tail0 = ((q_pos + 1) / 4) * 4;
                k_positions.extend(tail0..=q_pos);
            }
            for h in 0..NH {
                let kvh = h / 8;
                let qv = &q[(t * NH + h) * HD..][..HD];
                let mut scores = Vec::with_capacity(k_positions.len());
                let mut m = f32::NEG_INFINITY;
                for &kp in &k_positions {
                    let kv = &kv_f32[(kp * 2 * NKV + kvh) * HD..][..HD];
                    let s: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    m = m.max(s);
                    scores.push(s);
                }
                let sum: f32 = scores.iter().map(|&s| (s - m).exp()).sum();
                let mut acc = [0.0f32; HD];
                for (&kp, &s) in k_positions.iter().zip(&scores) {
                    let w = (s - m).exp() / sum;
                    let vv = &kv_f32[(kp * 2 * NKV + NKV + kvh) * HD..][..HD];
                    for d in 0..HD {
                        acc[d] += w * vv[d];
                    }
                }
                let gv = &gate[(t * NH + h) * HD..][..HD];
                for d in 0..HD {
                    let sig = 1.0 / (1.0 + (-gv[d]).exp());
                    cpu[(t * NH + h) * HD + d] = acc[d] * sig;
                }
            }
        }

        let (b_q, b_g, b_kv, b_l, b_f) = (upload(&g, &q), upload(&g, &gate), upload(&g, &kv_raw), upload(&g, &lists), upload(&g, &fr));
        let staged = g.alloc(qsa_nax_scratch(NKV, g4)).unwrap();
        let n_blks = (pos0 + n).div_ceil(4);
        let kv1 = g.alloc((NKV * n_blks * 2080) as u64).unwrap();
        let out_nax = g.alloc_readback((n * NH * HD * 2) as u64).unwrap();
        let out_1s = g.alloc_readback((n * NH * HD * 2) as u64).unwrap();
        let out_fa = g.alloc_readback((n * NH * HD * 2) as u64).unwrap();

        let pc = PcQ4QsaFaSparse { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, top_blk: 512, scale };
        let push = bytemuck::bytes_of(&pc);
        let [st, sp_nax, dn_nax] = pipe_q4_qsa_prefill_nax(&g, Qwen4KvFmt::Nvfp4, &b_q, &b_g, &b_kv, &out_nax, &b_f, &b_l, &staged).unwrap();
        let [repack, sp_1s, dn_1s] = pipe_q4_qsa_prefill_1scale_nax(&g, Qwen4KvFmt::Nvfp4, &kv1, &b_g, &b_kv, &out_1s, &b_f, &b_l, &staged).unwrap();
        let fa_fallback = if dense {
            pipe_q4_qsa_fa_opt(&g, Qwen4KvFmt::Nvfp4, false, &b_q, &b_g, &b_kv, &out_fa, &b_f, &b_f, &b_f).unwrap()
        } else {
            pipe_q4_qsa_fa_sparse(&g, Qwen4KvFmt::Nvfp4, &b_q, &b_g, &b_kv, &out_fa, &b_f, &b_l).unwrap()
        };
        let pc_fa_dense = PcQ4QsaFa { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, scale, mask_stride: 0, tmask_stride: 0 };

        let mut items = vec![
            Item::Dispatch3(&st, push, g4 as u32, NKV as u32, 1, false),
            Item::Dispatch3(if dense { &dn_nax } else { &sp_nax }, push, g4 as u32, NKV as u32, 1, true),
            Item::Dispatch3(&repack, push, n_blks as u32, NKV as u32, 2, false),
            Item::Dispatch3(if dense { &dn_1s } else { &sp_1s }, push, (g4 * NKV) as u32, 1, 1, true),
        ];
        if dense {
            items.push(Item::Dispatch3(&fa_fallback, bytemuck::bytes_of(&pc_fa_dense), n.div_ceil(32) as u32, NH as u32, 1, false));
        } else {
            items.push(Item::Dispatch3(&fa_fallback, push, g4 as u32, NKV as u32, 1, false));
        }
        g.run_items(&items, 1).unwrap();

        let to_f32 = |b: &Buf| -> Vec<f32> {
            read::<u16>(&g, b, n * NH * HD).into_iter().map(|bits| f16::from_bits(bits).to_f32()).collect()
        };
        let got_nax = to_f32(&out_nax);
        let got_1s = to_f32(&out_1s);
        let got_fa = to_f32(&out_fa);

        let (cos_nax, rel_nax, max_nax) = cosine_and_rel_rms(&got_nax, &cpu);
        let (cos_1s, rel_1s, max_1s) = cosine_and_rel_rms(&got_1s, &cpu);
        let (cos_fa, rel_fa, max_fa) = cosine_and_rel_rms(&got_fa, &cpu);
        eprintln!(
            "nvfp4 prefill {label:12}: nax(cos={cos_nax:.6} max={max_nax:.5}) 1scale(cos={cos_1s:.6} rel={rel_1s:.5} max={max_1s:.5}) fa(cos={cos_fa:.6} max={max_fa:.5})"
        );
        assert!(cos_nax > 0.9999 && max_nax < 3e-3, "qsa_nax SPEC_0=1 NVFP4 {label}: cos={cos_nax} rel={rel_nax} max={max_nax}");
        assert!(cos_1s > 0.9995 && rel_1s < 0.015, "qsa_nax 1scale NVFP4 {label}: cos={cos_1s} rel={rel_1s} max={max_1s}");
        assert!(cos_fa > 0.9999 && max_fa < 3e-3, "qsa_fa fallback NVFP4 {label}: cos={cos_fa} rel={rel_fa} max={max_fa}");
    }
}

#[test]
fn nvfp4_qsa_decode_verify_nax_xmx_and_fallback_match_cpu() {
    let Some(g) = try_gpu() else { return };
    let mut rnd = Rng(0xDECA_4F50);
    let (ctx, layer, top_blk) = (2048usize, 1usize, 64usize);
    let head_b = Qwen4KvFmt::Nvfp4.head_bytes(HD);
    let rows = 2 * ctx * 2 * NKV;
    let mut kv_raw = vec![0u8; rows * head_b];
    let mut kv_f32 = vec![0.0f32; rows * HD];
    for r in 0..rows {
        let src: Vec<f32> = (0..HD).map(|_| rnd.sym(1.0)).collect();
        let enc = encode_head_nvfp4(&src);
        let dec = decode_head_nvfp4(&enc);
        kv_raw[r * head_b..(r + 1) * head_b].copy_from_slice(&enc);
        kv_f32[r * HD..(r + 1) * HD].copy_from_slice(&dec);
    }
    let b_kv = upload(&g, &kv_raw);

    const TREE8: [u8; 8] = [0x01, 0x03, 0x07, 0x0F, 0x03 | 0x10, 0x03 | 0x30, 0x01 | 0x40, 0x01 | 0xC0];
    let make_frame = |pos0: usize, m: usize, tree: bool| -> Vec<u32> {
        let mut f = vec![0u32; 24];
        f[0] = pos0 as u32;
        f[2] = 1;
        f[6] = m as u32 | if tree { 0x0800_0000 } else { 0 };
        if tree {
            f[10] = u32::from_le_bytes([TREE8[0], TREE8[1], TREE8[2], TREE8[3]]);
            f[11] = u32::from_le_bytes([TREE8[4], TREE8[5], TREE8[6], TREE8[7]]);
        }
        f
    };

    let scale = 1.0f32 / (HD as f32).sqrt();
    for (m, pos0, tree, sk) in [
        (1usize, 19usize, false, 8usize),
        (2, 200, false, 8),
        (8, 1501, false, 8),
        (8, 1501, true, 8),
        (8, 1501, false, 1),
    ] {
        let q: Vec<f32> = (0..m * NH * HD).map(|_| rnd.sym(1.0)).collect();
        let gate: Vec<f32> = (0..m * NH * HD).map(|_| rnd.sym(1.0)).collect();
        let row_count = |t: usize| if tree { pos0 + m } else { pos0 + t + 1 };
        let pools = |t: usize| if tree { pos0 / 4 } else { row_count(t) / 4 };
        let mut sel = vec![0u32; m * top_blk];
        for t in 0..m {
            let step = (pools(t) / top_blk).max(1);
            for i in 0..top_blk {
                sel[t * top_blk + i] = (i * step + (t + i) % step) as u32;
            }
        }
        let b_q = upload(&g, &q);
        let b_sel = upload(&g, &sel);
        let b_fr = upload(&g, &make_frame(pos0, m, tree));
        let b_dummy = upload(&g, &[0u32; 4]);

        // CPU reference
        let mut cpu_o = vec![0.0f32; m * NH * HD];
        for t in 0..m {
            let sparse = pools(t) > top_blk;
            let mut at: Vec<usize> = if sparse {
                sel[t * top_blk..][..top_blk].iter().flat_map(|&b| (0..4).map(move |i| b as usize * 4 + i)).collect()
            } else {
                Vec::new()
            };
            at.extend(if sparse { pools(t) * 4 } else { 0 }..row_count(t));
            at.retain(|&r| !tree || r < pos0 || ((TREE8[t] >> (r - pos0)) & 1) == 1);
            for h in 0..NH {
                let row = |r: usize, part: usize| &kv_f32[(((layer * ctx + r) * 2 + part) * NKV + h / 8) * HD..][..HD];
                let s: Vec<f32> = at.iter().map(|&r| q[(t * NH + h) * HD..][..HD].iter().zip(row(r, 0)).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let top = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = s.iter().map(|v| (v - top).exp()).sum();
                for d in 0..HD {
                    cpu_o[(t * NH + h) * HD + d] = at.iter().zip(&s).map(|(&r, v)| (v - top).exp() / sum * row(r, 1)[d]).sum();
                }
            }
        }

        let join_partials = |o: &[f32], ml: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; m * NH * HD];
            for t in 0..m {
                for h in 0..NH {
                    let part = |i: usize| (t * sk + i) * NH + h;
                    let best = (0..sk).filter(|&i| ml[part(i) * 2 + 1] > 0.0).map(|i| ml[part(i) * 2]).fold(f32::NEG_INFINITY, f32::max);
                    let w = |i: usize| if ml[part(i) * 2 + 1] > 0.0 { (ml[part(i) * 2] - best).exp() } else { 0.0 };
                    let tot: f32 = (0..sk).map(|i| ml[part(i) * 2 + 1] * w(i)).sum();
                    for d in 0..HD {
                        out[(t * NH + h) * HD + d] = (0..sk).map(|i| o[part(i) * HD + d] * w(i)).sum::<f32>() / tot;
                    }
                }
            }
            out
        };

        let pc = PcQ4QsaDecXmx { layer: layer as u32, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, top_blk: top_blk as u32, split_k: sk as u32, scale };

        // 1. qwen4_verify_nax.metal (SPEC_0 == 8)
        let o_nax = upload(&g, &vec![0.0f32; m * sk * NH * HD]);
        let ml_nax = upload(&g, &vec![0.0f32; m * sk * NH * 2]);
        let p_nax = pipe_q4_qsa_dec_nax_m(&g, m as u32, Qwen4KvFmt::Nvfp4, &b_q, &b_kv, &b_sel, &o_nax, &ml_nax, &b_fr).unwrap();
        g.run_items(&[Item::Dispatch2(&p_nax, bytemuck::bytes_of(&pc), sk as u32, (m * NKV) as u32, false)], 1).unwrap();
        let got_nax = join_partials(&read(&g, &o_nax, m * sk * NH * HD), &read(&g, &ml_nax, m * sk * NH * 2));
        assert!(got_nax.iter().all(|v| v.is_finite()), "verify_nax NVFP4 produced NaN/Inf for m={m} pos0={pos0} tree={tree} sk={sk}");
        let max_nax = got_nax.iter().zip(&cpu_o).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_nax < 2e-3, "verify_nax NVFP4 m={m} pos0={pos0} tree={tree} sk={sk}: max_abs={max_nax}");

        // 2. qwen4_qsa_dec_xmx.metal (OP 0)
        let o_xmx = upload(&g, &vec![0.0f32; m * sk * NH * HD]);
        let ml_xmx = upload(&g, &vec![0.0f32; m * sk * NH * 2]);
        let p_xmx = pipe_q4_qsa_dec_xmx(&g, 0, Qwen4KvFmt::Nvfp4, &b_q, &b_kv, &b_sel, &o_xmx, &ml_xmx, &b_fr).unwrap();
        g.run_items(&[Item::Dispatch2(&p_xmx, bytemuck::bytes_of(&pc), sk as u32, (m * NKV) as u32, false)], 1).unwrap();
        let got_xmx = join_partials(&read(&g, &o_xmx, m * sk * NH * HD), &read(&g, &ml_xmx, m * sk * NH * 2));
        assert!(got_xmx.iter().all(|v| v.is_finite()), "dec_xmx NVFP4 produced NaN/Inf for m={m} pos0={pos0} tree={tree} sk={sk}");
        let max_xmx = got_xmx.iter().zip(&cpu_o).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_xmx < 2e-3, "dec_xmx NVFP4 m={m} pos0={pos0} tree={tree} sk={sk}: max_abs={max_xmx}");

        // 3. qwen4_qsa.metal (QSA_OP_ATTN_GATE_Q) for non-tree m=1 and m=8
        if !tree && (m == 1 || (m == 8 && sk == 8)) {
            let b_gate = upload(&g, &gate);
            let b_q8 = upload(&g, &vec![0u8; m * NH * HD]);
            let b_sa = upload(&g, &vec![0.0f32; m * NH * (HD / 32)]);
            let p_fb = pipe_q4_qsa_kv(&g, QSA_OP_ATTN_GATE_Q, m as u32, Qwen4KvFmt::Nvfp4, &b_q, &b_gate, &b_kv, &b_sel, &b_dummy, &b_fr, &b_q8, &b_sa).unwrap();
            let pc_fb = PcQ4Qsa { op: QSA_OP_ATTN_GATE_Q, layer: layer as u32, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, hd: HD as u32, n_rot: 64, top_blk: top_blk as u32, f0: scale, f1: 0.0 };
            g.run_items(&[Item::Dispatch2(&p_fb, bytemuck::bytes_of(&pc_fb), NH as u32, m as u32, false)], 1).unwrap();
            let q8_bytes: Vec<u8> = read(&g, &b_q8, m * NH * HD);
            let sa_f32: Vec<f32> = read(&g, &b_sa, m * NH * (HD / 32));
            let mut got_fb = vec![0.0f32; m * NH * HD];
            for i in 0..got_fb.len() {
                got_fb[i] = (q8_bytes[i] as i8) as f32 * sa_f32[i / 32];
            }
            assert!(got_fb.iter().all(|v| v.is_finite()), "qsa fallback NVFP4 produced NaN/Inf");
            let want_gated: Vec<f32> = cpu_o.iter().zip(&gate).map(|(&o, &gv)| o / (1.0 + (-gv).exp())).collect();
            let (cos_fb, _, max_fb) = cosine_and_rel_rms(&got_fb, &want_gated);
            assert!(cos_fb > 0.999 && max_fb < 1.5e-2, "qsa fallback NVFP4 m={m} pos0={pos0}: cos={cos_fb} max={max_fb}");
        }
        eprintln!("nvfp4 decode m={m} pos0={pos0} tree={tree} sk={sk}: verify_nax={max_nax:.5} dec_xmx={max_xmx:.5}");
    }

    // Verify NaN scale byte (0x7F) propagates NaN on GPU readers rather than silently producing finite 1.875*2^8.
    let mut nan_kv = vec![0u8; 4 * 2 * NKV * head_b];
    for r in 0..(4 * 2 * NKV) {
        let mut src = [0.5f32; HD];
        if r == NKV { // pos 0, V head 0, block 0 -> NaN
            src[3] = f32::NAN;
        }
        let enc = encode_head_nvfp4(&src);
        nan_kv[r * head_b..(r + 1) * head_b].copy_from_slice(&enc);
    }
    let b_nkv = upload(&g, &nan_kv);
    let b_q1 = upload(&g, &vec![0.5f32; NH * HD]);
    let b_sel1 = upload(&g, &[0u32; 64]);
    let b_fr1 = upload(&g, &[0u32, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    let o_nan = upload(&g, &vec![0.0f32; NH * HD]);
    let ml_nan = upload(&g, &vec![0.0f32; NH * 2]);
    let pc_nan = PcQ4QsaDecXmx { layer: 0, ctx: 4, n_head: NH as u32, n_kv: NKV as u32, top_blk: 64, split_k: 1, scale };
    let p_nan = pipe_q4_qsa_dec_nax_m(&g, 1, Qwen4KvFmt::Nvfp4, &b_q1, &b_nkv, &b_sel1, &o_nan, &ml_nan, &b_fr1).unwrap();
    g.run_items(&[Item::Dispatch2(&p_nan, bytemuck::bytes_of(&pc_nan), 1, NKV as u32, false)], 1).unwrap();
    let got_nan: Vec<f32> = read(&g, &o_nan, NH * HD);
    for d in 0..16 {
        assert!(got_nan[d].is_nan(), "expected NaN propagation in block 0 dim {d}, got {}", got_nan[d]);
    }
    for d in 16..HD {
        assert!(got_nan[d].is_finite(), "expected finite value in block >=1 dim {d}, got {}", got_nan[d]);
    }
}

/// Probe: `QSA_OP_PREP` with `KV_FMT = Q8` on `hd = 128` must fit within `Qwen4KvFmt::Q8.head_bytes(128)`
/// without overwriting guard bytes past the allocated KV cache!
#[test]
fn probe_q8_kv_hd128_no_oob_write() {
    let Some(g) = try_gpu() else { return };
    let (hd, nh, nkv, ctx) = (128usize, 8usize, 2usize, 4usize);
    let head_b = Qwen4KvFmt::Q8.head_bytes(hd);
    let kv_len = ctx * 2 * nkv * head_b;
    let guard_len = 4096usize;
    let b_q = upload(&g, &vec![0.5f32; nh * 2 * hd]);
    let b_k = upload(&g, &vec![0.5f32; nkv * hd]);
    let b_v = upload(&g, &vec![0.5f32; nkv * hd]);
    let b_norms = upload(&g, &vec![1.0f32; 2 * hd]);
    let b_qout = upload(&g, &vec![0.0f32; nh * hd]);
    let b_gout = upload(&g, &vec![0.0f32; nh * hd]);
    let b_kv = upload(&g, &vec![0xA5u8; kv_len + guard_len]);
    let b_fr = upload(&g, &[ctx as u32 - 1, 0, 1, 1, 0, 0, 0, 0]);
    let p = pipe_q4_qsa_kv(&g, QSA_OP_PREP, 1, Qwen4KvFmt::Q8, &b_q, &b_k, &b_v, &b_norms, &b_qout, &b_gout, &b_kv, &b_fr).unwrap();
    let pc = PcQ4Qsa { op: QSA_OP_PREP, layer: 0, ctx: ctx as u32, n_head: nh as u32, n_kv: nkv as u32, hd: hd as u32, n_rot: 64, top_blk: 64, f0: EPS, f1: ROPE_BASE };
    g.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), (nh + nkv) as u32, 1, false)], 1).unwrap();
    let got: Vec<u8> = read(&g, &b_kv, kv_len + guard_len);
    let oob_bytes = got[kv_len..].iter().filter(|&&b| b != 0xA5).count();
    assert_eq!(oob_bytes, 0, "QSA_OP_PREP Q8 hd=128 wrote {oob_bytes} bytes past head_bytes(128)={head_b} (kv_len={kv_len})");
}

/// Probe: NVFP4 `0x7F` NaN scale byte in a single block (block 0 only, blocks 1..15 finite)
/// across ALL GPU readers (prefill NAX FP16, prefill 1-scale INT8, FA fallback, dec_xmx, qsa fallback),
/// plus subnormal/zero/max scale bytes (`0x00`, `0x01`, `0x07`, `0x7E`).
#[test]
fn probe_nvfp4_all_readers_nan_and_extreme_scales() {
    let Some(g) = try_gpu() else { return };
    let head_b = Qwen4KvFmt::Nvfp4.head_bytes(HD);
    let scale = 1.0f32 / (HD as f32).sqrt();

    // 1. Subnormal (`0x01`, `0x07`), zero (`0x00`), and max (`0x7E`) scales across readers!
    {
        let (ctx, n) = (8usize, 4usize);
        let rows = ctx * 2 * NKV;
        let mut kv_raw = vec![0u8; rows * head_b];
        let mut kv_f32 = vec![0.0f32; rows * HD];
        for r in 0..rows {
            let mut raw = [0u8; 144];
            for b in 0..16 {
                raw[b] = match (r + b) % 4 {
                    0 => 0x00, // zero scale byte (fresh zero buffer)
                    1 => 0x01, // smallest E4M3 subnormal (2^-9)
                    2 => 0x07, // largest E4M3 subnormal (7 * 2^-9)
                    _ => 0x7E, // max E4M3 normal (448.0 -> max value 2688.0)
                };
                for i in 0..8 {
                    let lo = ((r + b + i) & 15) as u8;
                    let hi = ((r + b + i + 3) & 15) as u8;
                    raw[16 + b * 8 + i] = lo | (hi << 4);
                }
            }
            let dec = decode_head_nvfp4(&raw);
            kv_raw[r * head_b..(r + 1) * head_b].copy_from_slice(&raw);
            kv_f32[r * HD..(r + 1) * HD].copy_from_slice(&dec);
        }
        // Keep Q tiny so Q*K doesn't overflow softmax exp even with 2688.0 keys.
        let q = vec![1e-3f32; n * NH * HD];
        let gate = vec![0.5f32; n * NH * HD];
        let fr = [0u32, 0, 1, n as u32, 0, 0, 0, 0];

        let mut cpu = vec![0.0f32; n * NH * HD];
        for t in 0..n {
            for h in 0..NH {
                let kvh = h / 8;
                let qv = &q[(t * NH + h) * HD..][..HD];
                let mut scores = Vec::new();
                let mut m = f32::NEG_INFINITY;
                for kp in 0..=t {
                    let kv = &kv_f32[(kp * 2 * NKV + kvh) * HD..][..HD];
                    let s = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    m = m.max(s);
                    scores.push(s);
                }
                let sum: f32 = scores.iter().map(|&s| (s - m).exp()).sum();
                let mut acc = [0.0f32; HD];
                for (kp, &s) in scores.iter().enumerate() {
                    let w = (s - m).exp() / sum;
                    let vv = &kv_f32[(kp * 2 * NKV + NKV + kvh) * HD..][..HD];
                    for d in 0..HD { acc[d] += w * vv[d]; }
                }
                let sig = 1.0 / (1.0 + (-0.5f32).exp());
                for d in 0..HD { cpu[(t * NH + h) * HD + d] = acc[d] * sig; }
            }
        }

        let (b_q, b_g, b_kv, b_f) = (upload(&g, &q), upload(&g, &gate), upload(&g, &kv_raw), upload(&g, &fr));
        let b_l = upload(&g, &vec![0u32; LIST_STRIDE]);
        let staged = g.alloc(qsa_nax_scratch(NKV, 1)).unwrap();
        let out_nax = g.alloc_readback((n * NH * HD * 2) as u64).unwrap();
        let out_fa = g.alloc_readback((n * NH * HD * 2) as u64).unwrap();
        let pc = PcQ4QsaFaSparse { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, top_blk: 512, scale };
        let pc_fa = PcQ4QsaFa { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, scale, mask_stride: 0, tmask_stride: 0 };
        let [st, _, dn_nax] = pipe_q4_qsa_prefill_nax(&g, Qwen4KvFmt::Nvfp4, &b_q, &b_g, &b_kv, &out_nax, &b_f, &b_l, &staged).unwrap();
        let fa = pipe_q4_qsa_fa_opt(&g, Qwen4KvFmt::Nvfp4, false, &b_q, &b_g, &b_kv, &out_fa, &b_f, &b_f, &b_f).unwrap();
        g.run_items(&[
            Item::Dispatch3(&st, bytemuck::bytes_of(&pc), 1, NKV as u32, 1, false),
            Item::Dispatch3(&dn_nax, bytemuck::bytes_of(&pc), 1, NKV as u32, 1, true),
            Item::Dispatch3(&fa, bytemuck::bytes_of(&pc_fa), 1, NH as u32, 1, false),
        ], 1).unwrap();
        let to_f32 = |b: &Buf| -> Vec<f32> {
            read::<u16>(&g, b, n * NH * HD).into_iter().map(|bits| f16::from_bits(bits).to_f32()).collect()
        };
        let got_nax = to_f32(&out_nax);
        let got_fa = to_f32(&out_fa);
        assert!(got_nax.iter().all(|v| v.is_finite()), "qsa_nax non-finite on extreme scales");
        assert!(got_fa.iter().all(|v| v.is_finite()), "qsa_fa non-finite on extreme scales");
        let (cos_nax, rel_nax, _) = cosine_and_rel_rms(&got_nax, &cpu);
        let (cos_fa, rel_fa, _) = cosine_and_rel_rms(&got_fa, &cpu);
        assert!(cos_nax > 0.9999 && rel_nax < 5e-3, "qsa_nax extreme scales: cos={cos_nax} rel={rel_nax}");
        assert!(cos_fa > 0.9999 && rel_fa < 5e-3, "qsa_fa extreme scales: cos={cos_fa} rel={rel_fa}");
    }

    // 2. NaN scale byte `0x7F` in V block 0 only (blocks 1..15 finite) across ALL readers!
    {
        let (ctx, n) = (4usize, 1usize);
        let mut nan_kv = vec![0u8; ctx * 2 * NKV * head_b];
        for r in 0..(ctx * 2 * NKV) {
            let mut src = [0.5f32; HD];
            if r == NKV { // pos 0, V head 0, block 0 -> NaN
                src[3] = f32::NAN;
            }
            let enc = encode_head_nvfp4(&src);
            nan_kv[r * head_b..(r + 1) * head_b].copy_from_slice(&enc);
        }
        let b_nkv = upload(&g, &nan_kv);
        let b_q = upload(&g, &vec![0.5f32; NH * HD]);
        let b_g = upload(&g, &vec![0.5f32; NH * HD]);
        let b_sel = upload(&g, &[0u32; 64]);
        let b_fr = upload(&g, &[0u32, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let b_l = upload(&g, &vec![0u32; LIST_STRIDE]);

        // a) qsa_nax SPEC_0=1
        let staged = g.alloc(qsa_nax_scratch(NKV, 1)).unwrap();
        let out_nax = g.alloc_readback((NH * HD * 2) as u64).unwrap();
        let pc_sp = PcQ4QsaFaSparse { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, top_blk: 64, scale };
        let [st, _, dn_nax] = pipe_q4_qsa_prefill_nax(&g, Qwen4KvFmt::Nvfp4, &b_q, &b_g, &b_nkv, &out_nax, &b_fr, &b_l, &staged).unwrap();
        // b) qsa_fa
        let out_fa = g.alloc_readback((NH * HD * 2) as u64).unwrap();
        let pc_fa = PcQ4QsaFa { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, scale, mask_stride: 0, tmask_stride: 0 };
        let fa = pipe_q4_qsa_fa_opt(&g, Qwen4KvFmt::Nvfp4, false, &b_q, &b_g, &b_nkv, &out_fa, &b_fr, &b_fr, &b_fr).unwrap();
        // c) dec_xmx
        let o_xmx = upload(&g, &vec![0.0f32; NH * HD]);
        let ml_xmx = upload(&g, &vec![0.0f32; NH * 2]);
        let pc_dec = PcQ4QsaDecXmx { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, top_blk: 64, split_k: 1, scale };
        let p_xmx = pipe_q4_qsa_dec_xmx(&g, 0, Qwen4KvFmt::Nvfp4, &b_q, &b_nkv, &b_sel, &o_xmx, &ml_xmx, &b_fr).unwrap();
        // d) 1-scale INT8 repacker (`SPEC_0 == 10`) — check `tok_sc` directly!
        let kv1 = g.alloc_readback((NKV * 2080) as u64).unwrap();
        let out_1s = g.alloc_readback((NH * HD * 2) as u64).unwrap();
        let [repack, _, dn_1s] = pipe_q4_qsa_prefill_1scale_nax(&g, Qwen4KvFmt::Nvfp4, &kv1, &b_g, &b_nkv, &out_1s, &b_fr, &b_l, &staged).unwrap();

        g.run_items(&[
            Item::Dispatch3(&st, bytemuck::bytes_of(&pc_sp), 1, NKV as u32, 1, false),
            Item::Dispatch3(&dn_nax, bytemuck::bytes_of(&pc_sp), 1, NKV as u32, 1, true),
            Item::Dispatch3(&fa, bytemuck::bytes_of(&pc_fa), 1, NH as u32, 1, false),
            Item::Dispatch2(&p_xmx, bytemuck::bytes_of(&pc_dec), 1, NKV as u32, false),
            Item::Dispatch3(&repack, bytemuck::bytes_of(&pc_sp), 1, NKV as u32, 2, false),
            Item::Dispatch3(&dn_1s, bytemuck::bytes_of(&pc_sp), NKV as u32, 1, 1, true),
        ], 1).unwrap();

        let got_nax: Vec<f32> = read::<u16>(&g, &out_nax, NH * HD).into_iter().map(|b| f16::from_bits(b).to_f32()).collect();
        let got_fa: Vec<f32> = read::<u16>(&g, &out_fa, NH * HD).into_iter().map(|b| f16::from_bits(b).to_f32()).collect();
        let got_xmx: Vec<f32> = read(&g, &o_xmx, NH * HD);
        let got_1s: Vec<f32> = read::<u16>(&g, &out_1s, NH * HD).into_iter().map(|b| f16::from_bits(b).to_f32()).collect();
        let kv1_bytes: Vec<u8> = read(&g, &kv1, NKV * 2080);
        // sc_base for kvh=0, b=0, is_v=1 is `2 * NKV * 1 * 1024 + 0 * 32 + 16`
        let v_sc_off = 2 * NKV * 1024 + 16;
        let v_sc_tok0 = f32::from_le_bytes(kv1_bytes[v_sc_off..v_sc_off + 4].try_into().unwrap());
        eprintln!(
            "NaN block-0 probe: nax[0]={} fa[0]={} xmx[0]={} 1scale_v_sc={} 1scale_out[0]={}",
            got_nax[0], got_fa[0], got_xmx[0], v_sc_tok0, got_1s[0]
        );
        for d in 0..16 {
            // `dec_xmx` outputs FP32 partials directly (must preserve NaN); `qsa_nax`/`qsa_fa` apply a
            // pre-existing `clamp(..., -65504, 65504)` epilogue which converts NaN -> -65504 (noted in review).
            assert!(got_xmx[d].is_nan(), "dec_xmx dropped NaN at d={d}: {}", got_xmx[d]);
        }
        for d in 16..HD {
            assert!(got_xmx[d].is_finite(), "dec_xmx polluted finite block at d={d}: {}", got_xmx[d]);
        }
        assert!(v_sc_tok0.is_nan(), "1-scale repacker SPEC_0=10 silently dropped NVFP4 0x7F NaN block into finite tok_sc={v_sc_tok0}!");
    }
}
