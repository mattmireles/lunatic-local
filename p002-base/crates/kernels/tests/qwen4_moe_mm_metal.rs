#![cfg(target_os = "macos")]
//! GPU-vs-CPU parity for the grouped MoE GEMM (`qwen4_moe_mm.metal`) over every tile size and token count its kernels
//! branch on: the 1-2 token column GEMV, the 3-8 token tile (`matmul2d` on Apple10+), the double-row down pass, the
//! two-simdgroup prefill tile, the fused gate+up and NVFP4's per-expert scales. Outputs start as NaN, so a grid or
//! threadgroup size that disagrees with the shader (which skips rows instead of raising an error) fails too.
//!
//! `LUNATIC_ENABLE_NAX=0` selects the M1-M4 variants on an M5.

use kernels::qwen4::*;
use quant::Canonical;
use vk::{Buf, Gpu, Item};

const M: usize = 320; // not a multiple of the 128-row tile
const K: usize = 512;
const N_EXP: usize = 5;
const K_EXP: usize = 4;

fn try_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            if std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("LUNATIC_REQUIRE_GPU=1 but Gpu::new failed: {e}");
            }
            eprintln!("skipping MoE GEMM parity test: {e}");
            None
        }
    }
}

fn upload(gpu: &Gpu, bytes: &[u8]) -> Buf {
    let b = gpu.alloc(bytes.len().max(16) as u64).unwrap();
    gpu.write_buf(&b, bytes).unwrap();
    b
}

fn rnd(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed >> 16
}

/// `N_EXP` experts of random `M x K` blocks: (codes, params, dequantized rows).
fn experts(gpu: &Gpu, c: Canonical, mut seed: u64) -> (Buf, Buf, Vec<f32>) {
    let (be, bb) = (c.block_elems() as usize, c.block_bytes() as usize);
    let half = |v: f32| half::f16::from_f32(v).to_le_bytes();
    let (mut codes, mut params, mut w) = (Vec::new(), Vec::new(), vec![0.0f32; N_EXP * M * K]);
    for b in 0..N_EXP * M * K / be {
        let mut raw: Vec<u8> = (0..bb).map(|_| rnd(&mut seed) as u8).collect();
        match c {
            Canonical::Q4K | Canonical::Q5K => {
                raw[..2].copy_from_slice(&half(0.0008));
                raw[2..4].copy_from_slice(&half(0.0004));
            }
            Canonical::Q6K => raw[208..210].copy_from_slice(&half(0.0002)),
            Canonical::Q8 => raw[..2].copy_from_slice(&half(0.004)),
            Canonical::Iq4Xs => raw[..2].copy_from_slice(&half(0.0001)),
            Canonical::Iq2Xxs => raw[..2].copy_from_slice(&half(0.002)),
            // Four UE4M3 scales, one per 16 weights, all near 0.03.
            Canonical::Nvfp4 => raw[..4].iter_mut().for_each(|s| *s = 0x18 + *s % 8),
            Canonical::Bf16 => {
                let v = (rnd(&mut seed) % 255) as f32 / 256.0 - 0.5;
                raw.copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
            _ => unreachable!(),
        }
        quant::dequant_row(c, &raw, &mut w[b * be..(b + 1) * be]);
        for &(stream, off, len) in quant::segments(c) {
            let dst = if stream == quant::STREAM_CODES { &mut codes } else { &mut params };
            dst.extend_from_slice(&raw[off as usize..(off + len) as usize]);
        }
    }
    (upload(gpu, &codes), upload(gpu, &params), w)
}

fn bf16(v: f32) -> u16 {
    half::bf16::from_f32(v).to_bits()
}

struct Tiles {
    /// (expert, first sorted index, tokens)
    tiles: Vec<(usize, usize, usize)>,
    /// sorted index -> token-major slot
    slots: Vec<usize>,
}

fn tiles(counts: &[usize]) -> Tiles {
    let used: usize = counts.iter().sum();
    let total = used.next_multiple_of(K_EXP);
    let mut start = 0;
    let mut tiles: Vec<_> = Vec::new();
    for (i, &c) in counts.iter().enumerate() {
        tiles.push((i % N_EXP, start, c));
        start += c;
    }
    if total > used {
        tiles.push((0, start, total - used));
    }
    // A stride coprime to `total` permutes the slots.
    let stride = (total / 2 + 1..).find(|s| (2..=*s).all(|d| s % d != 0 || total % d != 0)).unwrap();
    Tiles { tiles, slots: (0..total).map(|i| i * stride % total).collect() }
}

fn check(got: &[f32], want: &[f32], tol: f32, case: &str) {
    let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    assert!(scale > 0.1, "{case}: degenerate reference");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && (g - w).abs() <= tol * scale,
            "{case}: slot {} row {}: got {g}, want {w} (scale {scale})",
            i / M,
            i % M
        );
    }
}

fn run(gpu: &Gpu, c: Canonical, bn: u32, counts: &[usize]) {
    let fmt = canonical_moe_fmt(c);
    let t = tiles(counts);
    let total = t.slots.len();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ fmt as u64;
    let mut act = |n: usize| -> Vec<f32> {
        // Exact in F16 and BF16.
        (0..n * K).map(|_| ((rnd(&mut seed) % 127) as f32 - 63.0) / 64.0).collect()
    };
    let (x_tok, x_sorted) = (act(total / K_EXP), act(total));
    let rw: Vec<f32> = (0..total).map(|s| 0.25 + (s % 7) as f32 * 0.125).collect();
    let (gc, gp, gw) = experts(gpu, c, 11);
    let (uc, up, uw) = experts(gpu, c, 23);

    let f16s = |v: &[f32]| v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
    let ttab: Vec<u32> = std::iter::once(t.tiles.len() as u32)
        .chain(t.tiles.iter().flat_map(|&(e, s, n)| [e as u32, s as u32, n as u32]))
        .collect();
    let b_ttab = upload(gpu, bytemuck::cast_slice(&ttab));
    let b_slots = upload(gpu, bytemuck::cast_slice(&t.slots.iter().map(|&s| s as u32).collect::<Vec<_>>()));
    let b_rw = upload(gpu, bytemuck::cast_slice(&rw));
    // NVFP4 reads one scale per expert from the slot where the IQ formats read their tables.
    let nvfp4 = c == Canonical::Nvfp4;
    let scale = |e: usize| if nvfp4 { 0.5 + e as f32 * 0.25 } else { 1.0 };
    let b_tab = if nvfp4 {
        upload(gpu, bytemuck::cast_slice(&(0..N_EXP).map(scale).collect::<Vec<f32>>()))
    } else {
        upload(gpu, bytemuck::cast_slice(&kernels::tables_u32()))
    };
    let b_x_tok = upload(gpu, bytemuck::cast_slice(&f16s(&x_tok)));
    let x_gathered: Vec<f32> = t.slots.iter().flat_map(|s| x_tok[s / K_EXP * K..][..K].iter().copied()).collect();
    let b_x_gathered = upload(gpu, bytemuck::cast_slice(&f16s(&x_gathered)));
    let b_x_sorted = upload(gpu, bytemuck::cast_slice(&x_sorted.iter().map(|&x| bf16(x)).collect::<Vec<_>>()));

    let mul = |w: &[f32], e: usize, r: usize, x: &[f32]| -> f32 {
        w[(e * M + r) * K..][..K].iter().zip(x).map(|(a, b)| a * b).sum::<f32>() * scale(e)
    };
    let nan16 = vec![half::f16::NAN.to_bits(); total * M];
    let nan_bf = vec![half::bf16::NAN.to_bits(); total * M];
    let nan32 = vec![f32::NAN; total * M];
    let pc = PcQ4MoeMm { m: M as u32, k: K as u32, k_exp: K_EXP as u32 };
    let dispatch = |p: &vk::Pipe, rows: u32| {
        let grid = (M as u32).div_ceil(rows);
        gpu.run_items(&[Item::Dispatch2(p, bytemuck::bytes_of(&pc), grid, t.tiles.len() as u32, false)], 1).unwrap();
    };
    let read16 = |b: &Buf| {
        let mut v = vec![0u16; total * M];
        gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
        v
    };
    let bm = if bn == 8 { 64 } else { 128 };

    // Gate and up, by sorted index.
    let (mut want_gate, mut want_gu) = (vec![0.0f32; total * M], vec![0.0f32; total * M]);
    let mut want_down = vec![0.0f32; total * M];
    for &(e, s, n) in &t.tiles {
        for i in s..s + n {
            let (x, xs) = (&x_gathered[i * K..][..K], &x_sorted[i * K..][..K]);
            for r in 0..M {
                let (g, u) = (mul(&gw, e, r, x), mul(&uw, e, r, x));
                want_gate[i * M + r] = g;
                want_gu[i * M + r] = g / (1.0 + (-g).exp()) * u;
                want_down[i * M + r] = mul(&gw, e, r, xs) * rw[t.slots[i]];
            }
        }
    }

    // Fused gate + up + SwiGLU. The engine never fuses NVFP4.
    if !nvfp4 {
        let b_gu = upload(gpu, bytemuck::cast_slice(&nan_bf));
        let b_x = if moe_gate_up_reads_gathered(gpu, fmt, bn) { &b_x_gathered } else { &b_x_tok };
        let p = pipe_q4_moe_gate_up_strided(gpu, fmt, bn, 0, 0, false, &gc, &gp, &uc, &up, b_x, &b_slots, &b_ttab, &b_gu, &b_tab).unwrap();
        dispatch(&p, bm / 2);
        let got: Vec<f32> = read16(&b_gu).iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
        check(&got, &want_gu, 1e-2, &format!("{c:?} BN={bn} fused gate+up"));
    }

    // Separate gate (F16) and up (BF16).
    let b_gate = upload(gpu, bytemuck::cast_slice(&nan16));
    let p = pipe_q4_moe_mm(gpu, 0, fmt, bn, true, &gc, &gp, &b_x_tok, &b_slots, &b_ttab, &b_tab, &b_gate).unwrap();
    // `pipe_q4_moe_mm` binds `aux_in` as the lookup table too, which mode 0 does not read as activations.
    dispatch(&p, bm);
    let got: Vec<f32> = read16(&b_gate).iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
    check(&got, &want_gate, 4e-3, &format!("{c:?} BN={bn} gate"));
    let b_up = upload(gpu, bytemuck::cast_slice(&nan_bf));
    let p = pipe_q4_moe_mm_ws(gpu, 1, fmt, bn, true, &uc, &up, &b_x_tok, &b_slots, &b_ttab, &b_gate, &b_up, &b_tab).unwrap();
    dispatch(&p, bm);
    let got: Vec<f32> = read16(&b_up).iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
    check(&got, &want_gu, 1e-2, &format!("{c:?} BN={bn} up"));

    // Down: mode 2 keeps sorted order, mode 3 writes token-major slots.
    for mode in [2u32, 3] {
        let b_down = upload(gpu, bytemuck::cast_slice(&nan32));
        let p = pipe_q4_moe_mm_ws(gpu, mode, fmt, bn, false, &gc, &gp, &b_x_sorted, &b_slots, &b_ttab, &b_rw, &b_down, &b_tab).unwrap();
        // The verify tile (BN=8, mode 3) covers two row tiles per threadgroup, except in NVFP4.
        dispatch(&p, if bn == 8 && mode == 3 && !nvfp4 { 2 * bm } else { bm });
        let mut got = vec![0.0f32; total * M];
        gpu.read_buf(&b_down, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut want = want_down.clone();
        if mode == 3 {
            for (i, &s) in t.slots.iter().enumerate() {
                want[s * M..][..M].copy_from_slice(&want_down[i * M..][..M]);
            }
        }
        check(&got, &want, 4e-3, &format!("{c:?} BN={bn} down mode {mode}"));
        // Prefill takes mode 2 in F16.
        if mode == 2 {
            let b_down = upload(gpu, bytemuck::cast_slice(&nan16));
            let p = pipe_q4_moe_mm_ws(gpu, mode, fmt, bn, true, &gc, &gp, &b_x_sorted, &b_slots, &b_ttab, &b_rw, &b_down, &b_tab).unwrap();
            dispatch(&p, bm);
            let got: Vec<f32> = read16(&b_down).iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
            check(&got, &want, 4e-3, &format!("{c:?} BN={bn} down mode 2 F16"));
        }
    }
}

/// The M5+ verify tiles, whose tokens each route to `K_EXP` different experts, as a router's top 8 do.
fn run_verify_nax(gpu: &Gpu, c: Canonical, m: usize, splits: u32) {
    let fmt = canonical_moe_fmt(c);
    assert!(moe_verify_nax_supported(gpu, fmt, M as u32, K as u32), "{c:?}: lane layout or format not supported");
    // Expert 2 serves one token, the others 1 to 8.
    let route = |t: usize| [0, if t == 0 { 2 } else { 3 }, 4, 1];
    let mut slots: Vec<usize> = (0..m * K_EXP).collect();
    slots.sort_by_key(|&s| (route(s / K_EXP)[s % K_EXP], s));
    let mut ttab = vec![0u32];
    for (i, &s) in slots.iter().enumerate() {
        let e = route(s / K_EXP)[s % K_EXP] as u32;
        if ttab[0] == 0 || ttab[ttab.len() - 3] != e {
            ttab.extend([e, i as u32, 0]);
            ttab[0] += 1;
        }
        *ttab.last_mut().unwrap() += 1;
    }
    let mut seed = 0xD1B5_4A32_D192_ED03u64 ^ fmt as u64;
    // Q8_0 activations: codes, a scale per 32 and their values.
    let mut act = |n: usize| {
        let codes: Vec<i8> = (0..n * K).map(|_| (rnd(&mut seed) % 255) as i8).collect();
        let sa: Vec<f32> = (0..n * K / 32).map(|_| (1 + rnd(&mut seed) % 100) as f32 * 1e-4).collect();
        let x: Vec<f32> = codes.iter().enumerate().map(|(i, &c)| c as f32 * sa[i / 32]).collect();
        (upload(gpu, bytemuck::cast_slice(&codes)), upload(gpu, bytemuck::cast_slice(&sa)), x)
    };
    let ((b_x, b_xa, x_tok), (b_s, b_sa, x_sorted)) = (act(m), act(m * K_EXP));
    let rw: Vec<f32> = (0..slots.len()).map(|s| 0.25 + (s % 7) as f32 * 0.125).collect();
    let ((gc, gp, gw), (uc, up, uw)) = (experts(gpu, c, 11), experts(gpu, c, 23));
    let b_ttab = upload(gpu, bytemuck::cast_slice(&ttab));
    let b_slots = upload(gpu, bytemuck::cast_slice(&slots.iter().map(|&s| s as u32).collect::<Vec<_>>()));
    let b_rw = upload(gpu, bytemuck::cast_slice(&rw));
    let (mut want_gu, mut want_down) = (vec![0.0f32; slots.len() * M], vec![0.0f32; slots.len() * M]);
    let dot = |w: &[f32], e: usize, r: usize, x: &[f32]| -> f32 { w[(e * M + r) * K..][..K].iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32 };
    for (i, &s) in slots.iter().enumerate() {
        let (e, x) = (route(s / K_EXP)[s % K_EXP], &x_tok[s / K_EXP * K..][..K]);
        for r in 0..M {
            let g = dot(&gw, e, r, x);
            want_gu[i * M + r] = g / (1.0 + (-g).exp()) * dot(&uw, e, r, x);
            want_down[s * M + r] = dot(&gw, e, r, &x_sorted[i * K..][..K]) * rw[s];
        }
    }
    let pc = PcQ4MoeMm { m: M as u32, k: K as u32, k_exp: K_EXP as u32 };
    let dispatch = |p: &vk::Pipe, rows: u32| {
        gpu.run_items(&[Item::Dispatch2(p, bytemuck::bytes_of(&pc), M as u32 / rows, ttab[0] + 1, false)], 1).unwrap();
    };
    let n = slots.len() * M;
    let (b_gu, b_ga) = (upload(gpu, &vec![0u8; n]), upload(gpu, bytemuck::cast_slice(&vec![f32::NAN; n / 32])));
    let p = pipe_q4_moe_verify_nax(gpu, true, fmt, m as u32, splits, &gc, &gp, &b_x, &b_xa, &b_slots, &b_ttab, &uc, &up, &b_gu, &b_ga).unwrap();
    dispatch(&p, VERIFY_NAX_GATE_UP_ROWS);
    let (mut q, mut sa) = (vec![0i8; n], vec![0.0f32; n / 32]);
    gpu.read_buf(&b_gu, bytemuck::cast_slice_mut(&mut q)).unwrap();
    gpu.read_buf(&b_ga, bytemuck::cast_slice_mut(&mut sa)).unwrap();
    let top = want_gu.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    for (i, want) in want_gu.iter().enumerate() {
        // The scale is the block's largest value over 127, and each code is the nearest.
        let d = want_gu[i / 32 * 32..][..32].iter().fold(0.0f32, |a, v| a.max(v.abs())) / 127.0;
        assert!((sa[i / 32] - d).abs() <= 1e-5 * d + 1e-8 * top, "{c:?} M={m} NAX gate+up scale {}: got {}, want {d}", i / 32, sa[i / 32]);
        assert!((q[i] as f32 * d - want).abs() <= 0.501 * d + 1e-6 * top, "{c:?} M={m} NAX gate+up {i}: got {} * {d}, want {want}", q[i]);
    }
    let b_down = upload(gpu, bytemuck::cast_slice(&vec![f32::NAN; n]));
    let p = pipe_q4_moe_verify_nax(gpu, false, fmt, m as u32, splits, &gc, &gp, &b_s, &b_sa, &b_slots, &b_ttab, &b_rw, &b_rw, &b_down, &b_rw).unwrap();
    dispatch(&p, VERIFY_NAX_DOWN_ROWS);
    let mut got = vec![0.0f32; n];
    gpu.read_buf(&b_down, bytemuck::cast_slice_mut(&mut got)).unwrap();
    check(&got, &want_down, 2e-6, &format!("{c:?} M={m} NAX down"));
}

#[test]
fn moe_verify_nax_tiles_match_cpu() {
    let Some(gpu) = try_gpu().filter(|g| g.has_nax()) else { return };
    for c in [Canonical::Q4K, Canonical::Q5K, Canonical::Iq4Xs, Canonical::Q6K, Canonical::Q8] {
        // Covers cnt=1,2 (column fast path), cnt=3,4,7,8 (single-frag NAX), and cnt=17,18 (second-frag flive=1,2 tail).
        for (m, splits) in [(2, 2), (3, 1), (4, 2), (8, 1), (8, 2), (18, 1), (18, 2)] {
            run_verify_nax(&gpu, c, m, splits);
        }
    }
    // Formats without a tile, and shapes it would misread, must report so.
    for (c, rows, k) in [(Canonical::Iq2Xxs, M, K), (Canonical::Bf16, M, K), (Canonical::Nvfp4, M, K), (Canonical::Q4K, 96, K), (Canonical::Q8, M, 384)] {
        assert!(!moe_verify_nax_supported(&gpu, canonical_moe_fmt(c), rows as u32, k as u32), "{c:?} {rows}x{k}");
    }
}

#[test]
fn moe_chained_verify_nax_matches_unfused() {
    let Some(gpu) = try_gpu().filter(|g| g.has_nax()) else { return };
    let n_ff = 256usize;
    let e_dim = 512usize;
    let route = |t: usize| [0, if t == 0 { 2 } else { 3 }, 4, 1];
    let make_exp = |c: Canonical, rows: usize, k: usize, mut seed: u64| -> (Buf, Buf) {
        let (be, bb) = (c.block_elems() as usize, c.block_bytes() as usize);
        let half = |v: f32| half::f16::from_f32(v).to_le_bytes();
        let (mut codes, mut params) = (Vec::new(), Vec::new());
        for _ in 0..N_EXP * rows * k / be {
            let mut raw: Vec<u8> = (0..bb).map(|_| rnd(&mut seed) as u8).collect();
            match c {
                Canonical::Q4K | Canonical::Q5K => {
                    raw[..2].copy_from_slice(&half(0.0008));
                    raw[2..4].copy_from_slice(&half(0.0004));
                }
                Canonical::Q6K => raw[208..210].copy_from_slice(&half(0.0002)),
                Canonical::Q8 => raw[..2].copy_from_slice(&half(0.004)),
                Canonical::Iq4Xs => raw[..2].copy_from_slice(&half(0.0001)),
                _ => unreachable!(),
            }
            for &(stream, off, len) in quant::segments(c) {
                let dst = if stream == quant::STREAM_CODES { &mut codes } else { &mut params };
                dst.extend_from_slice(&raw[off as usize..(off + len) as usize]);
            }
        }
        (upload(&gpu, &codes), upload(&gpu, &params))
    };
    for &(c_gu, c_dn) in &[
        (Canonical::Iq4Xs, Canonical::Q5K),
        (Canonical::Q4K, Canonical::Q5K),
        (Canonical::Q5K, Canonical::Q6K),
        (Canonical::Q6K, Canonical::Iq4Xs),
        (Canonical::Q8, Canonical::Q4K),
        (Canonical::Q8, Canonical::Q8),
    ] {
        let fmt_gu = canonical_moe_fmt(c_gu);
        let fmt_dn = canonical_moe_fmt(c_dn);
        let (gc, gp) = make_exp(c_gu, n_ff, e_dim, 11 ^ (fmt_gu as u64));
        let (uc, up) = make_exp(c_gu, n_ff, e_dim, 23 ^ (fmt_gu as u64));
        let (dc, dp) = make_exp(c_dn, e_dim, n_ff, 37 ^ (fmt_dn as u64));
        for &m in &[1usize, 4, 8, 16, 24, 32] {
            let mut slots: Vec<usize> = (0..m * K_EXP).collect();
            slots.sort_by_key(|&s| (route(s / K_EXP)[s % K_EXP], s));
            let mut ttab = vec![0u32];
            for (i, &s) in slots.iter().enumerate() {
                let e = route(s / K_EXP)[s % K_EXP] as u32;
                if ttab[0] == 0 || ttab[ttab.len() - 3] != e {
                    ttab.extend([e, i as u32, 0]);
                    ttab[0] += 1;
                }
                *ttab.last_mut().unwrap() += 1;
            }
            let mut seed = 0x1234_5678u64 ^ (m as u64) ^ ((fmt_gu as u64) << 8);
            let codes_x: Vec<i8> = (0..m * e_dim).map(|_| (rnd(&mut seed) % 255) as i8).collect();
            let sa_x: Vec<f32> = (0..m * e_dim / 32).map(|_| (1 + rnd(&mut seed) % 100) as f32 * 1e-4).collect();
            let rw: Vec<f32> = (0..slots.len()).map(|s| 0.25 + (s % 7) as f32 * 0.125).collect();
            let b_x = upload(&gpu, bytemuck::cast_slice(&codes_x));
            let b_xa = upload(&gpu, bytemuck::cast_slice(&sa_x));
            let b_ttab = upload(&gpu, bytemuck::cast_slice(&ttab));
            let b_slots = upload(&gpu, bytemuck::cast_slice(&slots.iter().map(|&s| s as u32).collect::<Vec<_>>()));
            let b_rw = upload(&gpu, bytemuck::cast_slice(&rw));

            for &dn_splits in &[1u32, 2u32] {
                // Reference: unfused gate_up (splits=2) + down (splits=dn_splits).
                let b_gu_ref = upload(&gpu, &vec![0u8; slots.len() * n_ff]);
                let b_ga_ref = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; slots.len() * n_ff / 32]));
                let b_dn_ref = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; slots.len() * e_dim]));
                let p_gu = pipe_q4_moe_verify_nax(&gpu, true, fmt_gu, m as u32, 2, &gc, &gp, &b_x, &b_xa, &b_slots, &b_ttab, &uc, &up, &b_gu_ref, &b_ga_ref).unwrap();
                let p_dn = pipe_q4_moe_verify_nax(&gpu, false, fmt_dn, m as u32, dn_splits, &dc, &dp, &b_gu_ref, &b_ga_ref, &b_slots, &b_ttab, &b_rw, &b_rw, &b_dn_ref, &b_rw).unwrap();
                let pc_gu = PcQ4MoeMm { m: n_ff as u32, k: e_dim as u32, k_exp: K_EXP as u32 };
                let pc_dn = PcQ4MoeMm { m: e_dim as u32, k: n_ff as u32, k_exp: K_EXP as u32 };
                gpu.run_items(
                    &[
                        Item::Dispatch2(&p_gu, bytemuck::bytes_of(&pc_gu), (n_ff / 32) as u32, ttab[0], false),
                        Item::Dispatch2(&p_dn, bytemuck::bytes_of(&pc_dn), (e_dim / 64) as u32, ttab[0], true),
                    ],
                    1,
                ).unwrap();
                let mut ref_dn = vec![0.0f32; slots.len() * e_dim];
                gpu.read_buf(&b_dn_ref, bytemuck::cast_slice_mut(&mut ref_dn)).unwrap();

                let g_tiles = (n_ff / 32) as u32;
                let d_tiles = if dn_splits == 1 { (e_dim / 128) as u32 } else { (e_dim / 64) as u32 };
                for &polls in &[0u32, 256u32] {
                    let b_gu_got = upload(&gpu, &vec![0u8; slots.len() * n_ff]);
                    let b_ga_got = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; slots.len() * n_ff / 32]));
                    let b_dn_got = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; slots.len() * e_dim]));
                    let mut grids = vec![0u32; 16 + ttab[0] as usize * (1 + d_tiles as usize)];
                    grids[8] = (g_tiles + d_tiles) * ttab[0];
                    grids[9] = 1;
                    grids[10] = 1;
                    let b_grids = upload(&gpu, bytemuck::cast_slice(&grids));
                    let p_ch = pipe_q4_moe_chained_verify_nax(
                        &gpu, fmt_gu, fmt_dn, m as u32, dn_splits,
                        &gc, &gp, &uc, &up, &dc, &dp, &b_x, &b_xa,
                        &b_slots, &b_ttab, &b_rw, &b_gu_got, &b_ga_got, &b_dn_got, &b_grids,
                    ).unwrap();
                    let pc_ch = PcQ4MoeChained { n_ff: n_ff as u32, e: e_dim as u32, k_exp: K_EXP as u32, polls };
                    gpu.run_items(
                        &[Item::DispatchIndirect(&p_ch, bytemuck::bytes_of(&pc_ch), &b_grids, 32, false)],
                        1,
                    ).unwrap();
                    let mut got_dn = vec![0.0f32; slots.len() * e_dim];
                    gpu.read_buf(&b_dn_got, bytemuck::cast_slice_mut(&mut got_dn)).unwrap();
                    for (idx, (&g, &w)) in got_dn.iter().zip(&ref_dn).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            w.to_bits(),
                            "chained mismatch {c_gu:?}/{c_dn:?} m={m} dn_splits={dn_splits} polls={polls} [{idx}]: got {g} ({:#010x}), want {w} ({:#010x})",
                            g.to_bits(),
                            w.to_bits(),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn moe_chained_rejects_unsupported_formats() {
    let Some(gpu) = try_gpu().filter(|g| g.has_nax()) else { return };
    let d = gpu.alloc(256).unwrap();
    for bad in [Q4_MOE_NVFP4, Q4_MOE_Q3K, Q4_MOE_Q2K, Q4_MOE_Q4_0, Q4_MOE_IQ4NL] {
        assert!(
            pipe_q4_moe_chained_verify_nax(
                &gpu, bad, Q4_MOE_Q5K, 8, 1,
                &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d,
            ).is_err(),
            "fmt_gu={bad} should be rejected"
        );
        assert!(
            pipe_q4_moe_chained_verify_nax(
                &gpu, Q4_MOE_Q4K, bad, 8, 1,
                &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d, &d,
            ).is_err(),
            "fmt_dn={bad} should be rejected"
        );
    }
}

#[test]
fn moe_chained_route_verify_multipass_and_zero_experts() {
    let Some(gpu) = try_gpu().filter(|g| g.has_nax()) else { return };
    // Real Q4_OP_ROUTE_VERIFY (n_exp=256, k_exp=8) -> pipe_q4_moe_chained_verify_nax across
    // 3 consecutive passes reusing poisoned grids/exp_q8/exp_sa/exp_down buffers (G=16 tiles).
    const N_EXPS: usize = 256;
    const K8: usize = 8;
    let (n_ff, e_dim) = (512usize, 512usize);
    let c_gu = Canonical::Q4K;
    let c_dn = Canonical::Q5K;
    let fmt_gu = canonical_moe_fmt(c_gu);
    let fmt_dn = canonical_moe_fmt(c_dn);
    let make_exp_256 = |c: Canonical, rows: usize, k: usize, mut seed: u64| -> (Buf, Buf) {
        let (be, bb) = (c.block_elems() as usize, c.block_bytes() as usize);
        let half = |v: f32| half::f16::from_f32(v).to_le_bytes();
        let (mut codes, mut params) = (Vec::new(), Vec::new());
        for _ in 0..N_EXPS * rows * k / be {
            let mut raw: Vec<u8> = (0..bb).map(|_| rnd(&mut seed) as u8).collect();
            raw[..2].copy_from_slice(&half(0.0008));
            raw[2..4].copy_from_slice(&half(0.0004));
            for &(stream, off, len) in quant::segments(c) {
                let dst = if stream == quant::STREAM_CODES { &mut codes } else { &mut params };
                dst.extend_from_slice(&raw[off as usize..(off + len) as usize]);
            }
        }
        (upload(&gpu, &codes), upload(&gpu, &params))
    };
    let (gc, gp) = make_exp_256(c_gu, n_ff, e_dim, 101);
    let (uc, up) = make_exp_256(c_gu, n_ff, e_dim, 202);
    let (dc, dp) = make_exp_256(c_dn, e_dim, n_ff, 303);

    for &m in &[16usize, 32usize] {
        let slots_n = m * K8;
        let g_tiles = (n_ff / 32) as u32;
        let d_tiles = (e_dim / 128) as u32;
        let max_tiles = slots_n.min(N_EXPS);
        let b_router = gpu.alloc((m * N_EXPS * 4) as u64).unwrap();
        let b_rw = gpu.alloc((slots_n * 4) as u64).unwrap();
        let b_slots = gpu.alloc((slots_n * 4) as u64).unwrap();
        let b_ttab = gpu.alloc(((1 + 3 * max_tiles) * 4) as u64).unwrap();
        let b_used = upload(&gpu, bytemuck::cast_slice(&[u32::MAX, 0u32, 0, 0]));
        let b_grids = upload(&gpu, bytemuck::cast_slice(&vec![0xDEAD_BEEFu32; 16 + max_tiles * (1 + d_tiles as usize)]));
        let b_gu_got = upload(&gpu, &vec![0x7Fu8; slots_n * n_ff]);
        let b_ga_got = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; slots_n * n_ff / 32]));
        let b_dn_got = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; slots_n * e_dim]));
        let b_gu_ref = gpu.alloc((slots_n * n_ff) as u64).unwrap();
        let b_ga_ref = gpu.alloc((slots_n * n_ff / 32 * 4) as u64).unwrap();
        let b_dn_ref = gpu.alloc((slots_n * e_dim * 4) as u64).unwrap();
        let b_x = gpu.alloc((m * e_dim) as u64).unwrap();
        let b_xa = gpu.alloc((m * e_dim / 32 * 4) as u64).unwrap();

        let p_route = pipe_q4_route_verify_rows(&gpu, m as u32, &b_router, &b_rw, &b_slots, &b_ttab, &b_grids, &b_used).unwrap();
        let p_ch = pipe_q4_moe_chained_verify_nax(
            &gpu, fmt_gu, fmt_dn, m as u32, 1,
            &gc, &gp, &uc, &up, &dc, &dp, &b_x, &b_xa,
            &b_slots, &b_ttab, &b_rw, &b_gu_got, &b_ga_got, &b_dn_got, &b_grids,
        ).unwrap();
        let p_gu = pipe_q4_moe_verify_nax(&gpu, true, fmt_gu, m as u32, 2, &gc, &gp, &b_x, &b_xa, &b_slots, &b_ttab, &uc, &up, &b_gu_ref, &b_ga_ref).unwrap();
        let p_dn = pipe_q4_moe_verify_nax(&gpu, false, fmt_dn, m as u32, 1, &dc, &dp, &b_gu_ref, &b_ga_ref, &b_slots, &b_ttab, &b_rw, &b_rw, &b_dn_ref, &b_rw).unwrap();

        let ind_arg = g_tiles | (((e_dim / 64) as u32) << 16);
        let push_route = q4_op_push(Q4_OP_ROUTE_VERIFY, 0, d_tiles, 0, 0, ind_arg, 1.0, 0.0);
        let pc_ch = PcQ4MoeChained { n_ff: n_ff as u32, e: e_dim as u32, k_exp: K8 as u32, polls: 256 };
        let pc_gu = PcQ4MoeMm { m: n_ff as u32, k: e_dim as u32, k_exp: K8 as u32 };
        let pc_dn = PcQ4MoeMm { m: e_dim as u32, k: n_ff as u32, k_exp: K8 as u32 };

        for pass in 0u64..3 {
            let mut seed = 0xCAFE_0000 ^ (m as u64) ^ (pass << 12);
            let logits: Vec<f32> = (0..m * N_EXPS).map(|_| ((rnd(&mut seed) % 2000) as f32 - 1000.0) * 0.01).collect();
            let codes_x: Vec<i8> = (0..m * e_dim).map(|_| (rnd(&mut seed) % 255) as i8).collect();
            let sa_x: Vec<f32> = (0..m * e_dim / 32).map(|_| (1 + rnd(&mut seed) % 100) as f32 * 1e-4).collect();
            gpu.write_buf(&b_router, bytemuck::cast_slice(&logits)).unwrap();
            gpu.write_buf(&b_x, bytemuck::cast_slice(&codes_x)).unwrap();
            gpu.write_buf(&b_xa, bytemuck::cast_slice(&sa_x)).unwrap();
            gpu.run_items(
                &[
                    Item::Dispatch2(&p_route, &push_route, 1, 1, false),
                    Item::DispatchIndirect(&p_ch, bytemuck::bytes_of(&pc_ch), &b_grids, 32, true),
                    Item::DispatchIndirect(&p_gu, bytemuck::bytes_of(&pc_gu), &b_grids, 0, true),
                    Item::DispatchIndirect(&p_dn, bytemuck::bytes_of(&pc_dn), &b_grids, 16, true),
                ],
                1,
            ).unwrap();
            let mut got_dn = vec![0.0f32; slots_n * e_dim];
            let mut ref_dn = vec![0.0f32; slots_n * e_dim];
            gpu.read_buf(&b_dn_got, bytemuck::cast_slice_mut(&mut got_dn)).unwrap();
            gpu.read_buf(&b_dn_ref, bytemuck::cast_slice_mut(&mut ref_dn)).unwrap();
            for (idx, (&g, &w)) in got_dn.iter().zip(&ref_dn).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "multipass m={m} pass={pass} [{idx}]: got {g}, want {w}");
            }
        }

        // Zero live experts (`used_mask == 0`): grids[8] == 0, indirect dispatch must be a clean no-op.
        gpu.write_buf(&b_used, bytemuck::cast_slice(&[0u32, 0, 0, 0])).unwrap();
        gpu.write_buf(&b_dn_got, bytemuck::cast_slice(&vec![42.0f32; slots_n * e_dim])).unwrap();
        gpu.run_items(
            &[
                Item::Dispatch2(&p_route, &push_route, 1, 1, false),
                Item::DispatchIndirect(&p_ch, bytemuck::bytes_of(&pc_ch), &b_grids, 32, true),
            ],
            1,
        ).unwrap();
        let mut after_zero = vec![0.0f32; slots_n * e_dim];
        gpu.read_buf(&b_dn_got, bytemuck::cast_slice_mut(&mut after_zero)).unwrap();
        assert!(after_zero.iter().all(|&v| v == 42.0), "m={m} live_experts=0 must leave exp_down untouched");
    }
}

#[test]
fn moe_tiles_match_cpu() {
    let Some(gpu) = try_gpu() else { return };
    check_all(&gpu);
}

/// macOS 15 has no `matmul2d`, so the shader takes other tiles with other threadgroup sizes. The device reads these
/// switches once, at creation, hence the separate process.
#[test]
fn moe_tiles_match_cpu_as_on_macos_15() {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "moe_tiles_match_cpu", "--nocapture"])
        .envs([("LUNATIC_MSL3", "1"), ("LUNATIC_METAL4", "0")])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("matmul2d=false") || text.contains("skipping"), "still ran the Metal 4 shaders: {text}");
}

/// Metal runs a dispatch with as many threads as the pipeline allows, without an error. A shader that needs an exact
/// number must be refused instead.
#[test]
fn a_pipeline_that_allows_too_few_threads_is_refused() {
    let Some(gpu) = try_gpu() else { return };
    let src = "#include <metal_stdlib>
        [[max_total_threads_per_threadgroup(64)]]
        kernel void main0(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = i; }";
    let out = gpu.alloc(4096).unwrap();
    let pipe = |threads| gpu.native_pipe(src, &[&out], 0, threads).unwrap();
    assert!(require_threads(pipe(64), "the test shader").is_ok());
    let err = require_threads(pipe(128), "the test shader").err().expect("128 threads cannot run").to_string();
    assert!(err.contains("the test shader needs 128 threads") && err.contains("allows it 64"), "{err}");
}

fn check_all(gpu: &Gpu) {
    eprintln!("has_nax={} has_metal4={} matmul2d={}", gpu.has_nax(), gpu.has_metal4(), gpu.has_matmul2d());
    for c in [Canonical::Q4K, Canonical::Iq4Xs, Canonical::Q6K, Canonical::Q8, Canonical::Iq2Xxs, Canonical::Bf16, Canonical::Nvfp4] {
        run(gpu, c, 8, &[1, 2, 3, 5, 8, 1, 7, 4]);
        run(gpu, c, 16, &[1, 8, 9, 16]);
        run(gpu, c, 32, &[1, 8, 9, 16, 17, 24, 25, 32]);
        run(gpu, c, 64, &[3, 16, 32, 33, 40, 41, 48, 56, 57, 64]);
    }
}
