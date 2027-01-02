#![cfg(target_os = "macos")]
//! The M5+ prefill tiles (`qwen4_prefill_nax.metal`) against a CPU reference in f64 and against the kernels they replace,
//! for every format they take. Skips without Neural Accelerators.
//!
//! Bounds. The tiles round each decoded weight to half once, as the kernels they replace do, multiply exactly and sum in
//! FP32. The reference takes the same rounded weights, so what is left is the rounding of the sums: a sum of `n` FP32
//! terms is off by at most `n * 2^-24 * sum |w x|` in whatever order it is taken. A step of `matmul2d` adds 32 products, so
//! it rounds their sum and the total it goes to: 2 roundings a step, a 16th of that worst case. Results stored in F16 or
//! BF16 are rounded once more, by half a unit in the last place.

use half::{bf16, f16};
use kernels::qwen4::*;
use quant::Canonical;
use vk::{Buf, Gpu, Item, Pipe};

const EPS: f64 = 1.0 / (1u64 << 24) as f64;

const DENSE: [Canonical; 8] =
    [Canonical::Q8, Canonical::Q4K, Canonical::Q5K, Canonical::Q6K, Canonical::Iq4Xs, Canonical::Bf16, Canonical::F16, Canonical::F32];
const EXPERTS: [Canonical; 6] = [Canonical::Q4K, Canonical::Q5K, Canonical::Iq4Xs, Canonical::Q6K, Canonical::Q8, Canonical::Bf16];

fn try_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    let gpu = Gpu::new().ok().filter(|g| g.has_nax())?;
    assert!(prefill_nax_ok(&gpu), "this GPU's lane layout is not the one the tiles are written for");
    Some(gpu)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 16
    }
    /// Uniform in `-scale ..= scale`.
    fn f(&mut self, scale: f32) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 * scale - scale
    }
}

fn upload<T: bytemuck::Pod>(gpu: &Gpu, v: &[T]) -> Buf {
    let bytes: &[u8] = bytemuck::cast_slice(v);
    let b = gpu.alloc(bytes.len().max(16) as u64).unwrap();
    gpu.write_buf(&b, bytes).unwrap();
    b
}

fn read<T: bytemuck::Pod>(gpu: &Gpu, b: &Buf, n: usize) -> Vec<T> {
    let mut v = vec![T::zeroed(); n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

fn read_f16(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f64> {
    read::<u16>(gpu, b, n).iter().map(|&v| f16::from_bits(v).to_f64()).collect()
}

/// `n` weights in random blocks of about 0.03: (codes, params, values as the tiles round them).
fn weights(gpu: &Gpu, c: Canonical, n: usize, rng: &mut Rng) -> (Buf, Buf, Vec<f64>) {
    let (be, bb) = (c.block_elems() as usize, c.block_bytes() as usize);
    let (mut codes, mut params, mut w) = (Vec::new(), Vec::new(), vec![0.0f32; n]);
    for b in 0..n / be {
        let mut raw: Vec<u8> = (0..bb).map(|_| rng.next() as u8).collect();
        let mut head = |at: usize, v: f32| raw[at..at + 2].copy_from_slice(&f16::from_f32(v * (1.0 + (b % 7) as f32 * 0.1)).to_le_bytes());
        match c {
            Canonical::Q4K => (head(0, 1.2e-4), head(2, 1e-3)).0,
            Canonical::Q5K => (head(0, 6e-5), head(2, 1e-3)).0,
            Canonical::Q6K => head(208, 2e-5),
            Canonical::Q8 => head(0, 3e-4),
            Canonical::Iq4Xs => head(0, 1.5e-5),
            Canonical::Bf16 => raw.copy_from_slice(&bf16::from_f32(rng.f(0.03)).to_le_bytes()),
            Canonical::F16 => raw.copy_from_slice(&f16::from_f32(rng.f(0.03)).to_le_bytes()),
            Canonical::F32 => raw.copy_from_slice(&rng.f(0.03).to_le_bytes()),
            _ => unreachable!(),
        }
        quant::dequant_row(c, &raw, &mut w[b * be..(b + 1) * be]);
        for &(stream, off, len) in quant::segments(c) {
            let dst = if stream == quant::STREAM_CODES { &mut codes } else { &mut params };
            dst.extend_from_slice(&raw[off as usize..(off + len) as usize]);
        }
    }
    let rounded = |v: f32| if c == Canonical::Bf16 { v as f64 } else { f16::from_f32(v).to_f64() };
    (upload(gpu, &codes), upload(gpu, &params), w.into_iter().map(rounded).collect())
}

/// (sum, sum of magnitudes) of a weight row times an activation row.
fn dot(w: &[f64], x: &[f64]) -> (f64, f64) {
    w.iter().zip(x).fold((0.0, 0.0), |(s, a), (w, x)| (s + w * x, a + (w * x).abs()))
}

fn sum_bound(k: usize, abs: f64) -> f64 {
    k as f64 / 32.0 * 2.0 * EPS * abs
}

/// Largest error in units of its bound.
#[derive(Default)]
struct Worst(f64, String);
impl Worst {
    fn see(&mut self, got: f64, want: f64, bound: f64, at: impl Fn() -> String) {
        let e = if got == want { 0.0 } else if got.is_finite() { (got - want).abs() / bound } else { f64::INFINITY };
        if e > self.0 {
            *self = Worst(e, format!("{}: got {got}, want {want} +- {bound:.3e}", at()));
        }
    }
    fn check(&self, case: &str) {
        assert!(self.0 <= 1.0, "{case} {}", self.1);
    }
}

fn f16_ulp(v: f64) -> f64 {
    v.abs() / 2048.0 + 2f64.powi(-25)
}

/// F16 activations: `scale` times values in -1 ..= 1, some of them the largest F16.
fn activations(rng: &mut Rng, n: usize, scale: f32, huge: bool) -> (Vec<u16>, Vec<f64>) {
    let v: Vec<f16> = (0..n)
        .map(|_| {
            let v = rng.f(scale);
            f16::from_f32(if huge && rng.next() % 16 == 0 { 65504.0f32.copysign(v) } else { v })
        })
        .collect();
    (v.iter().map(|v| v.to_bits()).collect(), v.iter().map(|v| v.to_f64()).collect())
}

fn dispatch(gpu: &Gpu, p: &Pipe, pc: &PcQ4Mm, rows: u32, tokens: u32) {
    let grid = (pc.m.div_ceil(rows), pc.n.div_ceil(tokens), pc.split_k);
    gpu.run_items(&[Item::Dispatch3(p, bytemuck::bytes_of(pc), grid.0, grid.1, grid.2, false)], 1).unwrap();
}

#[test]
fn dense_tiles_match_cpu_and_old_kernel() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let dummy = gpu.alloc(16).unwrap();
    for c in DENSE {
        // Rows that 32 and 128 do not divide, a single tile, and K in parts.
        for (m, k, sk) in [(260usize, 1024usize, 4usize), (32, 256, 1), (164, 2048, 1)] {
            let (bc, bp, w) = weights(&gpu, c, m * k, &mut rng);
            for (n, scale, huge) in [(1usize, 2.0f32, false), (16, 2.0, false), (17, 40.0, false), (32, 2.0, true), (33, 2.0, false), (70, 2.0, true)] {
                assert!(mm_prefill_nax_supported(&gpu, c, 0, m as u32, k as u32, sk as u32), "{c:?}");
                let (xb, x) = activations(&mut rng, n * k, scale, huge);
                let bx = upload(&gpu, &xb);
                let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: sk as u32, hc: 1 };
                let case = format!("{c:?} {m}x{k} n={n} parts={sk} huge={huge}");
                let part = k / sk;
                for out_mode in [0u32, 1] {
                    let run = |new: bool| -> Vec<f64> {
                        let bytes = sk * n * m * if out_mode == 0 { 4 } else { 2 };
                        let y = upload(&gpu, &vec![0xFFu8; bytes]); // NaN: rows left out fail
                        if new {
                            let p = pipe_q4_mm_prefill_nax(&gpu, c, out_mode, &bc, &bp, &bx, &y, &dummy, &dummy).unwrap();
                            dispatch(&gpu, &p, &pc, PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS);
                        } else {
                            let p = pipe_q4_mm(&gpu, canonical_mm_fmt(c), true, out_mode, 64, 64, &bc, &bp, &bx, &y, &dummy, &dummy).unwrap();
                            dispatch(&gpu, &p, &pc, 64, 64);
                        }
                        if out_mode == 0 { read::<f32>(&gpu, &y, sk * n * m).iter().map(|&v| v as f64).collect() } else { read_f16(&gpu, &y, sk * n * m) }
                    };
                    let (new, old) = (run(true), run(false));
                    let (mut worst, mut worst_old) = (Worst::default(), Worst::default());
                    for i in 0..sk * n * m {
                        let (s, t, r) = (i / (n * m), i / m % n, i % m);
                        let (want, abs) = dot(&w[r * k + s * part..][..part], &x[t * k + s * part..][..part]);
                        let mut bound = sum_bound(part, abs);
                        let mut want = want;
                        if out_mode == 1 {
                            // Past F16's range the tile stores its largest value.
                            want = want.clamp(-65504.0, 65504.0);
                            bound += f16_ulp(want);
                        }
                        let at = || format!("part {s} token {t} row {r}");
                        worst.see(new[i], want, bound, at);
                        // The old tile lets F16 overflow, and in Q5_K and IQ4_XS rounds scales and code products to half too.
                        let scales = if matches!(c, Canonical::Q5K | Canonical::Iq4Xs) { abs / 512.0 } else { 0.0 };
                        if old[i].is_finite() {
                            worst_old.see(new[i], old[i], 2.0 * bound + scales, at);
                        }
                    }
                    worst.check(&format!("{case} out={out_mode}"));
                    worst_old.check(&format!("{case} out={out_mode} against the old kernel"));
                }
            }
        }
    }
}

/// `eval_logits_batch` compares prompts evaluated in chunks of different sizes.
#[test]
fn a_tokens_result_does_not_depend_on_its_tile() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(77);
    let dummy = gpu.alloc(16).unwrap();
    let (m, k, n) = (96usize, 512usize, 70usize);
    for c in DENSE {
        let (bc, bp, _) = weights(&gpu, c, m * k, &mut rng);
        let (xb, _) = activations(&mut rng, n * k, 3.0, false);
        let run = |x: &[u16]| -> Vec<u32> {
            let n = x.len() / k;
            let (bx, y) = (upload(&gpu, x), upload(&gpu, &vec![f32::NAN; n * m]));
            let p = pipe_q4_mm_prefill_nax(&gpu, c, 0, &bc, &bp, &bx, &y, &dummy, &dummy).unwrap();
            dispatch(&gpu, &p, &PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 }, PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS);
            read(&gpu, &y, n * m)
        };
        let all = run(&xb);
        for (first, count) in [(0usize, 1usize), (5, 16), (13, 17), (30, 40), (69, 1)] {
            assert!(run(&xb[first * k..(first + count) * k]) == all[first * m..(first + count) * m], "{c:?} tokens {first} .. +{count}");
        }
    }
}

#[test]
fn hyper_connection_mix_matches_cpu_and_old_kernel() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(5);
    let (m, k, hc) = (160usize, 256usize, 4usize);
    for c in DENSE {
        let (bc, bp, w) = weights(&gpu, c, hc * m * k, &mut rng);
        for (n, scale) in [(1usize, 3.0f32), (16, 3.0), (31, 300.0), (70, 3.0)] {
            assert!(mm_prefill_nax_supported(&gpu, c, 2, m as u32, k as u32, 1));
            let ((xb, x), (sb, xn)) = (activations(&mut rng, n * k, scale, false), activations(&mut rng, n * hc * m, 5.0, false));
            let (bx, bs) = (upload(&gpu, &xb), upload(&gpu, &sb));
            let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: hc as u32 };
            let run = |new: bool| {
                let (y, y16) = (upload(&gpu, &vec![f32::NAN; n * m]), upload(&gpu, &vec![0xFFFFu16; n * m]));
                if new {
                    let p = pipe_q4_mm_prefill_nax(&gpu, c, 2, &bc, &bp, &bx, &y, &bs, &y16).unwrap();
                    dispatch(&gpu, &p, &pc, PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS);
                } else {
                    let p = pipe_q4_mm(&gpu, canonical_mm_fmt(c), true, 2, 32, 64, &bc, &bp, &bx, &y, &bs, &y16).unwrap();
                    dispatch(&gpu, &p, &pc, 32, 64);
                }
                (read::<f32>(&gpu, &y, n * m), read_f16(&gpu, &y16, n * m))
            };
            let ((new, new16), (old, _)) = (run(true), run(false));
            let (mut worst, mut worst16, mut worst_old) = (Worst::default(), Worst::default(), Worst::default());
            for i in 0..n * m {
                let (t, r) = (i / m, i % m);
                let (mut want, mut bound, mut scales) = (0.0, 0.0, 0.0);
                for h in 0..hc {
                    let (g, abs) = dot(&w[(h * m + r) * k..][..k], &x[t * k..][..k]);
                    let v = xn[(t * hc + h) * m + r];
                    want += v / (1.0 + (-g).exp()) / hc as f64;
                    // The sigmoid's slope is at most 1/4. exp, the division and the sum add a few units of FP32's last place.
                    bound += v.abs() / hc as f64 * (sum_bound(k, abs) / 4.0 + 8.0 * EPS);
                    if matches!(c, Canonical::Q5K | Canonical::Iq4Xs) {
                        scales += v.abs() / hc as f64 * abs / 512.0 / 4.0;
                    }
                }
                let at = || format!("token {t} row {r}");
                worst.see(new[i] as f64, want, bound, at);
                worst_old.see(new[i] as f64, old[i] as f64, 2.0 * bound + scales, at);
                worst16.see(new16[i], want, bound + f16_ulp(want), at);
            }
            worst.check(&format!("{c:?} mix n={n} scale={scale}"));
            worst16.check(&format!("{c:?} mix F16 n={n} scale={scale}"));
            worst_old.check(&format!("{c:?} mix n={n} scale={scale} against the old kernel"));
        }
    }
}

const M: usize = 192;
const K: usize = 512;
const N_EXP: usize = 5;
const K_EXP: usize = 4;

/// Where an expert's weights lie: at its number, at a multiple of a given size, or with the codes elsewhere than the
/// parameters.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Place {
    Resident,
    Strided,
    Pinned,
}

fn experts_case(gpu: &Gpu, c: Canonical, place: Place, scale: f32, rng: &mut Rng) {
    let fmt = canonical_moe_fmt(c);
    assert!(moe_prefill_nax_supported(gpu, fmt, M as u32, K as u32), "{c:?}");
    // (expert, tokens): none, one, and around the 16 and 32 tokens of a pass; the longest takes three.
    let tiles = [(1usize, 0usize), (0, 1), (4, 15), (2, 16), (3, 17), (0, 32), (1, 33), (2, 64), (4, 70)];
    let total: usize = tiles.iter().map(|t| t.1).sum::<usize>();
    assert_eq!(total % K_EXP, 0);
    let tokens = total / K_EXP;
    let slots: Vec<usize> = (0..total).map(|i| i * 101 % total).collect();
    let per = |b: &Buf| b.size as usize / N_EXP;
    let ((gc, gp, gw), (uc, up, uw)) = (weights(gpu, c, N_EXP * M * K, rng), weights(gpu, c, N_EXP * M * K, rng));
    // Pinned: codes in another order than the parameters, which stay in the experts' own.
    let order: Vec<usize> = if place == Place::Pinned { vec![3, 0, 4, 1, 2] } else { (0..N_EXP).collect() };
    let shuffle = |b: &Buf| {
        let (n, all) = (per(b), read::<u8>(gpu, b, b.size as usize));
        let mut to = vec![0u8; all.len()];
        order.iter().enumerate().for_each(|(e, &slot)| to[slot * n..][..n].copy_from_slice(&all[e * n..][..n]));
        upload(gpu, &to)
    };
    let (gc, uc) = (shuffle(&gc), shuffle(&uc));
    let mut ttab = vec![tiles.len() as u32];
    let mut start = 0;
    for &(e, n) in &tiles {
        ttab.extend([if place == Place::Pinned { (e << 16 | order[e]) as u32 } else { e as u32 }, start as u32, n as u32]);
        start += n;
    }
    let (cb, pb) = if place == Place::Resident { (0, 0) } else { (per(&gc) as u32, if c == Canonical::Bf16 { 0 } else { per(&gp) as u32 }) };
    let (xb, x) = activations(rng, tokens * K, scale, false);
    // BF16, past what half holds where the scale is large.
    let xs: Vec<bf16> = (0..total * K).map(|_| bf16::from_f32(rng.f(scale * if scale > 100.0 { 1000.0 } else { 1.0 }))).collect();
    let rw: Vec<f32> = (0..total).map(|s| 0.25 + (s % 7) as f32 * 0.125).collect();
    let (bx, bs) = (upload(gpu, &xb), upload(gpu, &xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>()));
    let (b_slots, b_ttab, b_rw) = (upload(gpu, &slots.iter().map(|&s| s as u32).collect::<Vec<_>>()), upload(gpu, &ttab), upload(gpu, &rw));
    let xs: Vec<f64> = xs.iter().map(|v| v.to_f64()).collect();
    let pc = PcQ4MoeMm { m: M as u32, k: K as u32, k_exp: K_EXP as u32 };
    let run = |p: &Pipe, rows: u32| {
        // More rows of threadgroups than tiles, as the prefill records it.
        gpu.run_items(&[Item::Dispatch2(p, bytemuck::bytes_of(&pc), (M as u32).div_ceil(rows), tiles.len() as u32 + 3, false)], 1).unwrap();
    };
    let nan = || upload(gpu, &vec![0xFFFFu16; total * M]);
    let bf = |b: &Buf| -> Vec<f64> { read::<u16>(gpu, b, total * M).iter().map(|&v| bf16::from_bits(v).to_f64()).collect() };
    let (gu, down) = (nan(), nan());
    run(&pipe_q4_moe_prefill_nax(gpu, true, fmt, cb, pb, place == Place::Pinned, &gc, &gp, &bx, &b_slots, &b_ttab, &uc, &up, &gu).unwrap(), PREFILL_NAX_GATE_UP_ROWS);
    run(&pipe_q4_moe_prefill_nax(gpu, false, fmt, cb, pb, place == Place::Pinned, &gc, &gp, &bs, &b_slots, &b_ttab, &b_rw, &b_rw, &down).unwrap(), PREFILL_NAX_DOWN_ROWS);
    let (gu, down) = (bf(&gu), read_f16(gpu, &down, total * M));
    // The old tiles, which take 64 tokens at most and activations in sorted order.
    let old = (place == Place::Resident && scale < 100.0).then(|| {
        let tab = upload(gpu, &kernels::tables_u32());
        let split: Vec<[usize; 3]> = tiles.iter().scan(0, |s, &(e, n)| { let at = *s; *s += n; Some((e, at, n)) })
            .flat_map(|(e, at, n)| (0..n).step_by(64).map(move |o| [e, at + o, (n - o).min(64)])).collect();
        let old_ttab: Vec<u32> = std::iter::once(split.len() as u32).chain(split.iter().flatten().map(|&v| v as u32)).collect();
        let b_ttab = upload(gpu, &old_ttab);
        let sorted: Vec<u16> = slots.iter().flat_map(|s| xb[s / K_EXP * K..][..K].iter().copied()).chain(std::iter::repeat_n(0, 64 * K)).collect();
        let bx = upload(gpu, &sorted);
        let pad: Vec<u16> = read::<u16>(gpu, &bs, total * K).into_iter().chain(std::iter::repeat_n(0, 64 * K)).collect();
        let bs = upload(gpu, &pad);
        let (gu, down) = (nan(), nan());
        let go = |p: &Pipe, rows: u32| gpu.run_items(&[Item::Dispatch2(p, bytemuck::bytes_of(&pc), (M as u32).div_ceil(rows), split.len() as u32, false)], 1).unwrap();
        go(&pipe_q4_moe_gate_up_strided(gpu, fmt, 64, 0, 0, false, &gc, &gp, &uc, &up, &bx, &b_slots, &b_ttab, &gu, &tab).unwrap(), 64);
        go(&pipe_q4_moe_mm_ws(gpu, 2, fmt, 64, true, &gc, &gp, &bs, &b_slots, &b_ttab, &b_rw, &down, &tab).unwrap(), 128);
        (bf(&gu), read_f16(gpu, &down, total * M))
    });
    let mut worst = [(); 4].map(|_| Worst::default());
    let mut at0 = 0;
    for &(e, n) in &tiles {
        for i in at0..at0 + n {
            let (x, xs) = (&x[slots[i] / K_EXP * K..][..K], &xs[i * K..][..K]);
            for r in 0..M {
                let at = || format!("expert {e} of {n} tokens, slot {i} row {r}");
                let ((g, ga), (u, ua)) = (dot(&gw[(e * M + r) * K..][..K], x), dot(&uw[(e * M + r) * K..][..K], x));
                let sg = 1.0 / (1.0 + (-g).exp());
                let want = g * sg * u;
                // The slope of silu is below 1.1.
                let bound = 1.1 * sum_bound(K, ga) * u.abs() + (g * sg).abs() * sum_bound(K, ua) + want.abs() * (1.0 / 256.0 + 8.0 * EPS) + 1e-30;
                let (gu_new, down_new) = (gu[i * M + r], down[i * M + r]);
                worst[0].see(gu_new, want, bound, at);
                let (d, da) = dot(&gw[(e * M + r) * K..][..K], xs);
                let want_d = (d * rw[slots[i]] as f64).clamp(-65504.0, 65504.0);
                let bound_d = (sum_bound(K, da) + EPS * d.abs()) * rw[slots[i]] as f64 + f16_ulp(want_d);
                worst[1].see(down_new, want_d, bound_d, at);
                if let Some((gu, down)) = &old {
                    // The old gate + up also rounds the gate to half.
                    worst[2].see(gu_new, gu[i * M + r], 2.0 * bound + 1.1 * f16_ulp(g) * u.abs(), at);
                    worst[3].see(down_new, down[i * M + r], 2.0 * bound_d, at);
                }
            }
        }
        at0 += n;
    }
    worst[0].check(&format!("{c:?} {place:?} scale={scale} gate+up"));
    worst[1].check(&format!("{c:?} {place:?} scale={scale} down"));
    worst[2].check(&format!("{c:?} {place:?} scale={scale} gate+up against the old kernel"));
    worst[3].check(&format!("{c:?} {place:?} scale={scale} down against the old kernel"));
}

#[test]
fn expert_tiles_match_cpu_and_old_kernel() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    for c in EXPERTS {
        for place in [Place::Resident, Place::Strided, Place::Pinned] {
            experts_case(&gpu, c, place, 3.0, &mut rng);
        }
        experts_case(&gpu, c, Place::Resident, 60000.0, &mut rng);
    }
}

/// What the tiles would misread stays with the old kernels.
#[test]
fn other_formats_and_shapes_are_refused() {
    let Some(gpu) = try_gpu() else { return };
    for (c, mode, rows, k, sk) in [
        (Canonical::Iq2Xxs, 0, 128, 512, 1),
        (Canonical::Nvfp4, 0, 128, 512, 1),
        (Canonical::Q8, 3, 128, 512, 1),
        (Canonical::Q8, 0, 16, 512, 1),
        (Canonical::Q8, 0, 128, 384, 1),
        (Canonical::Q8, 0, 128, 512, 4),
    ] {
        assert!(!mm_prefill_nax_supported(&gpu, c, mode, rows, k, sk), "{c:?} mode {mode} {rows}x{k} in {sk}");
    }
    for (c, rows, k) in [(Canonical::Iq2Xxs, M, K), (Canonical::Nvfp4, M, K), (Canonical::Q4K, 96, K), (Canonical::Q8, M, 384)] {
        assert!(!moe_prefill_nax_supported(&gpu, canonical_moe_fmt(c), rows as u32, k as u32), "{c:?} {rows}x{k}");
    }
}

/// Tiles of 1 to 1,003 tokens at any slot give the same bits, and write nothing outside their slots.
#[test]
fn an_expert_tokens_result_does_not_depend_on_its_tile() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(31337);
    for c in EXPERTS {
        let fmt = canonical_moe_fmt(c);
        let ((gc, gp, _), (uc, up, _)) = (weights(&gpu, c, 2 * M * K, &mut rng), weights(&gpu, c, 2 * M * K, &mut rng));
        let total = 1003usize;
        let (xb, _) = activations(&mut rng, total * K, 3.0, false);
        let xs: Vec<u16> = (0..total * K).map(|_| bf16::from_f32(rng.f(3.0)).to_bits()).collect();
        // (out gate+up, out down) of tokens first..first+cnt as one tile starting at slot `pad`.
        let run = |first: usize, cnt: usize, pad: usize, split: usize| -> (Vec<u16>, Vec<u16>) {
            let slots: Vec<u32> = (0..pad as u32).chain((first..first + cnt).map(|v| v as u32)).collect();
            let mut t = vec![0u32];
            let mut o = 0;
            while o < cnt { let l = (cnt - o).min(split); t.extend([1u32, (pad + o) as u32, l as u32]); o += l; t[0] += 1; }
            let rw: Vec<f32> = (0..total + 64).map(|s| 0.25 + (s % 7) as f32 * 0.125).collect();
            let mut sorted = vec![0u16; pad * K];
            sorted.extend_from_slice(&xs[first * K..(first + cnt) * K]);
            let (bx, bs, b_s, b_t, b_rw) = (upload(&gpu, &xb), upload(&gpu, &sorted), upload(&gpu, &slots), upload(&gpu, &t), upload(&gpu, &rw));
            let pc = PcQ4MoeMm { m: M as u32, k: K as u32, k_exp: 1 };
            let end = (pad + cnt) * M;
            let go = |p: &Pipe, y: &Buf, rows: u32| -> Vec<u16> {
                gpu.run_items(&[Item::Dispatch2(p, bytemuck::bytes_of(&pc), (M as u32).div_ceil(rows), t[0] + 2, false)], 1).unwrap();
                let v: Vec<u16> = read(&gpu, y, end + 256);
                assert!(v[..pad * M].iter().chain(&v[end..]).all(|&b| b == 0xFFFF), "{c:?} wrote outside its slots");
                v[pad * M..end].to_vec()
            };
            let (y0, y1) = (upload(&gpu, &vec![0xFFFFu16; end + 256]), upload(&gpu, &vec![0xFFFFu16; end + 256]));
            let gu = go(&pipe_q4_moe_prefill_nax(&gpu, true, fmt, 0, 0, false, &gc, &gp, &bx, &b_s, &b_t, &uc, &up, &y0).unwrap(), &y0, PREFILL_NAX_GATE_UP_ROWS);
            let dn = go(&pipe_q4_moe_prefill_nax(&gpu, false, fmt, 0, 0, false, &gc, &gp, &bs, &b_s, &b_t, &b_rw, &b_rw, &y1).unwrap(), &y1, PREFILL_NAX_DOWN_ROWS);
            (gu, dn)
        };
        let all = run(0, total, 0, 1 << 20);
        for (first, cnt, pad, split) in [(0usize, total, 0usize, 32usize), (0, total, 5, 64), (7, 1, 3, 32), (990, 13, 0, 32), (100, 17, 1, 32), (33, 500, 0, 1 << 20)] {
            let part = run(first, cnt, pad, split);
            assert!(part.0 == all.0[first * M..(first + cnt) * M], "{c:?} gate+up {first}+{cnt} pad {pad} split {split}");
            assert!(part.1 == all.1[first * M..(first + cnt) * M], "{c:?} down {first}+{cnt} pad {pad} split {split}");
        }
    }
}

/// 164 rows, so that the last tile overlaps the one before it.
#[test]
fn a_mixed_tokens_result_does_not_depend_on_its_tile() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(8);
    let (m, k, hc, n) = (164usize, 256usize, 4usize, 45usize);
    for c in DENSE {
        let (bc, bp, w) = weights(&gpu, c, hc * m * k, &mut rng);
        let ((xb, x), (sb, xn)) = (activations(&mut rng, n * k, 3.0, false), activations(&mut rng, n * hc * m, 5.0, false));
        let run = |first: usize, n: usize| {
            let (bx, bs) = (upload(&gpu, &xb[first * k..(first + n) * k]), upload(&gpu, &sb[first * hc * m..(first + n) * hc * m]));
            let (y, y16) = (upload(&gpu, &vec![f32::NAN; n * m + 64]), upload(&gpu, &vec![0xFFFFu16; n * m + 64]));
            let p = pipe_q4_mm_prefill_nax(&gpu, c, 2, &bc, &bp, &bx, &y, &bs, &y16).unwrap();
            dispatch(&gpu, &p, &PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: hc as u32 }, PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS);
            let (a, b) = (read::<u32>(&gpu, &y, n * m + 64), read::<u16>(&gpu, &y16, n * m + 64));
            assert!(a[n * m..].iter().all(|&v| f32::from_bits(v).is_nan()) && b[n * m..].iter().all(|&v| v == 0xFFFF));
            (a[..n * m].to_vec(), b[..n * m].to_vec())
        };
        let all = run(0, n);
        for (first, cnt) in [(0usize, 1usize), (9, 17), (20, 25)] {
            let p = run(first, cnt);
            assert!(p.0 == all.0[first * m..(first + cnt) * m] && p.1 == all.1[first * m..(first + cnt) * m], "{c:?} mix {first}+{cnt}");
        }
        let mut worst = Worst::default();
        for t in 0..n { for r in 0..m {
            let (mut want, mut bound) = (0.0, 0.0);
            for h in 0..hc {
                let (g, abs) = dot(&w[(h * m + r) * k..][..k], &x[t * k..][..k]);
                let v = xn[(t * hc + h) * m + r];
                want += v / (1.0 + (-g).exp()) / hc as f64;
                bound += v.abs() / hc as f64 * (sum_bound(k, abs) / 4.0 + 8.0 * EPS);
            }
            worst.see(f32::from_bits(all.0[t * m + r]) as f64, want, bound, || format!("token {t} row {r}"));
        } }
        worst.check(&format!("{c:?} mix of 164 rows"));
    }
}
