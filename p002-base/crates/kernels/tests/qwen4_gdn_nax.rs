#![cfg(target_os = "macos")]
//! `qwen4_gdn_nax.metal` (the recurrent layers' delta rule over a prompt chunk on M5+) against its definition in f64 and
//! against `qwen4_gdn_chunk.metal`. Skips without Neural Accelerators.
//!
//! The kernel rounds the normalized keys and queries to half, as the older one does, and nothing else. So the test reads
//! them back, checks them against f64 on their own, and runs the reference from them: what is left is FP32 noise.
//! `reference` carries a bound on it. With S a state row, e its error and b a bound on its size, a token does
//! S' = d S (I - beta k k') + beta v k'. As |k| <= 1 and 0 <= beta <= 1, the factor on S stretches no error, so
//! e' = d e + NOISE * b', b' = d b + |delta|, and an output errs by at most e' plus the same noise of its own.

use half::f16;
use kernels::qwen4::*;
use vk::{Buf, Gpu, Item};

const S: usize = 128;
/// FP32 roundings a token's update or read may add up to: 2^-24 of the operands' size for each of the steps between a
/// product's operands and its sum (two halves a value, a scale, its inverse, the solution's 16 terms, the decays).
const NOISE: f64 = 8.0 / (1u64 << 24) as f64;

fn gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    Gpu::new().ok().filter(verify_nax_ok)
}

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
    fn sym(&mut self, a: f32) -> f32 {
        (self.unit() * 2.0 - 1.0) * a
    }
}

fn buf<T: bytemuck::Pod>(g: &Gpu, v: &[T]) -> Buf {
    let bytes: &[u8] = bytemuck::cast_slice(v);
    let b = g.alloc((bytes.len() as u64).max(64)).unwrap();
    g.write_buf(&b, bytes).unwrap();
    b
}
fn read<T: bytemuck::Pod>(g: &Gpu, b: &Buf, n: usize) -> Vec<T> {
    let mut v = vec![T::zeroed(); n];
    g.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

fn bits(v: &[f16]) -> Vec<u16> { v.iter().map(|v| v.to_bits()).collect() }
fn read_halves(g: &Gpu, b: &Buf, n: usize) -> Vec<f16> { read(g, b, n).into_iter().map(f16::from_bits).collect() }

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Plain,
    /// Values up to 1000, states at the top of half's range, decays from none to all.
    Large,
    /// All keys alike and beta 1: every token writes over the one before.
    Overwrite,
    /// Keys, queries and values of zero.
    Zero,
    /// Keys so small that the norm's epsilon shows.
    Tiny,
}

struct Case {
    nv: usize,
    nk: usize,
    n: usize,
    qkv: Vec<f16>,
    gb: Vec<f32>,
    /// Two slots of two layers. The kernels get slot 1, layer 1.
    state: Vec<f32>,
}
impl Case {
    fn new(nv: usize, nk: usize, n: usize, kind: Kind, f16_state: bool) -> Self {
        let mut r = Rng((n * 31 + nv) as u64 ^ (kind as u64) << 32);
        let conv = (2 * nk + nv) * S;
        let (key, value, state) = match kind {
            Kind::Plain => (2.0, 1.0, 0.5),
            Kind::Large => (300.0, 1000.0, 60000.0),
            Kind::Overwrite => (1.0, 40.0, 1.0),
            Kind::Zero => (0.0, 0.0, 3.0),
            Kind::Tiny => (2e-4, 1.0, 1.0),
        };
        let mut qkv = vec![f16::ZERO; n * conv];
        for t in 0..n {
            for i in 0..conv {
                let v = if i < 2 * nk * S { r.sym(key) } else { r.sym(value) };
                qkv[t * conv + i] = f16::from_f32(v);
                if kind == Kind::Overwrite && t > 0 && i < 2 * nk * S { qkv[t * conv + i] = qkv[i]; }
            }
        }
        let mut gb = vec![0.0f32; n * 2 * nv];
        for t in 0..n {
            for h in 0..nv {
                gb[t * 2 * nv + h] = match (kind, (t + h) % 7) {
                    (Kind::Large, 0) => 0.0,
                    (Kind::Large, 1) if t % 5 == 0 => -60.0,
                    (Kind::Large, _) => -r.unit() * 1e-3,
                    (Kind::Overwrite, _) => -1e-6,
                    _ => -0.3 * r.unit() * r.unit(),
                };
                gb[t * 2 * nv + nv + h] = match (kind, (t * 3 + h) % 11) {
                    (Kind::Overwrite, _) => 1.0,
                    (Kind::Large, 0) => 0.0,
                    (Kind::Large, 1) => 1.0,
                    _ => r.unit(),
                };
            }
        }
        let state = (0..4 * nv * S * S)
            .map(|_| { let v = r.sym(state); if f16_state { f16::from_f32(v).to_f32() } else { v } })
            .collect();
        Self { nv, nk, n, qkv, gb, state }
    }
    fn layer(&self) -> usize { self.nv * S * S }
    fn state_buf(&self, g: &Gpu, f16_state: bool) -> Buf {
        if f16_state { buf(g, &self.state.iter().map(|&v| f16::from_f32(v).to_bits()).collect::<Vec<_>>()) } else { buf(g, &self.state) }
    }
    fn read_state(&self, g: &Gpu, b: &Buf, f16_state: bool) -> Vec<f32> {
        if f16_state { read_halves(g, b, self.state.len()).iter().map(|v| v.to_f32()).collect() } else { read(g, b, self.state.len()) }
    }
    fn pc(&self, n: u32, f16_state: bool) -> PcQ4GdnChunk {
        PcQ4GdnChunk {
            block: 1,
            n_v_heads: self.nv as u32,
            n_k_heads: self.nk as u32,
            conv_dim: ((2 * self.nk + self.nv) * S) as u32,
            snap_stride: 2 * self.layer() as u32 | (f16_state as u32) << 31,
            n_tokens: n,
        }
    }
}

struct Ran { out: Vec<f32>, state: Vec<f32>, keys: Vec<f16> }

/// `segments`: none for the whole chunk, or the lengths of a read-only batch.
fn run(g: &Gpu, c: &Case, f16_state: bool, segments: &[usize], new: bool) -> Ran {
    let mut frame = vec![777u32, 1, 2, c.n as u32, 0, 0, 0, 0];
    let (mut off, mut groups) = (0, 0);
    if !segments.is_empty() {
        frame[3] |= 0xE000_0000;
        frame[5] = segments.len() as u32;
        frame[6] = 8;
        for &l in segments {
            frame.extend([off as u32, l as u32, 0, groups as u32]);
            off += l;
            groups += l.div_ceil(4);
        }
        assert_eq!(off, c.n);
    }
    let gz = segments.len().max(1);
    let longest = segments.iter().copied().max().unwrap_or(c.n);
    let blocks = if segments.is_empty() { c.n.div_ceil(16) } else { (groups + 3 * gz) / 4 };
    let (kb, sb) = gdn_nax_scratch(c.nk, c.nv, blocks);
    // Garbage in the scratch and behind the output, which must not matter and must stay.
    let keys = buf(g, &vec![0x7E00_7E00u32; kb as usize / 4 + 64]);
    let sol = buf(g, &vec![0x7FC0_0000u32; sb as usize / 4 + 64]);
    let out = buf(g, &vec![-12345.0f32; (c.n * c.nv + 1) * S]);
    let (qkv, gb, fr, st) = (buf(g, &bits(&c.qkv)), buf(g, &c.gb), buf(g, &frame), c.state_buf(g, f16_state));
    let pc = c.pc(if segments.is_empty() { c.n as u32 } else { 0 }, f16_state);
    let push = bytemuck::bytes_of(&pc);
    let scan = |p, bar| Item::Dispatch3(p, push, c.nv as u32, Q4_GDN_CHUNK_GY, gz as u32, bar);
    if new {
        let (solve, sc) = pipe_q4_gdn_nax(g, f16_state, (c.nv / c.nk) as u32, &qkv, &gb, &keys, &sol, &st, &out, &fr).unwrap();
        g.run_items(&[Item::Dispatch3(&solve, push, c.nk as u32, longest.div_ceil(16) as u32, gz as u32, false), scan(&sc, true)], 1).unwrap();
        assert!(read::<u32>(g, &keys, kb as usize / 4 + 64)[kb as usize / 4..].iter().all(|&w| w == 0x7E00_7E00));
        assert!(read::<u32>(g, &sol, sb as usize / 4 + 64)[sb as usize / 4..].iter().all(|&w| w == 0x7FC0_0000));
    } else {
        let p = pipe_q4_gdn_chunk_opt(g, true, &qkv, &gb, &st, &out, &fr).unwrap();
        g.run_items(&[scan(&p, false)], 1).unwrap();
    }
    let mut o: Vec<f32> = read(g, &out, (c.n * c.nv + 1) * S);
    assert!(o.split_off(c.n * c.nv * S).iter().all(|&v| v == -12345.0), "wrote past its output");
    let state = c.read_state(g, &st, f16_state);
    let live = 3 * c.layer()..4 * c.layer();
    assert!(state.iter().zip(&c.state).enumerate().all(|(i, (a, b))| live.contains(&i) || a.to_bits() == b.to_bits()), "wrote another layer's state");
    Ran { out: o, state: state[live].to_vec(), keys: read_halves(g, &keys, kb as usize / 2) }
}

/// The kernel's normalized rows of token `t`, which must be f64's to half a unit of half, give or take FP32's noise.
fn key_rows(c: &Case, keys: &[f16], kh: usize, t: usize) -> [Vec<f64>; 2] {
    let conv = (2 * c.nk + c.nv) * S;
    [c.nk, 0].map(|at| {
        let raw: Vec<f64> = c.qkv[t * conv + (at + kh) * S..][..S].iter().map(|v| v.to_f64()).collect();
        let scale = 1.0 / (raw.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
        let row = ((t / 16 * c.nk + kh) * 32 + t % 16 + if at == 0 { 16 } else { 0 }) * S;
        keys[row..][..S].iter().zip(&raw).map(|(k, r)| {
            let (k, want) = (k.to_f64(), r * scale);
            let half_unit = (want.abs() / 2048.0).max(2f64.powi(-25));
            assert!((k - want).abs() <= half_unit * 1.01 + want.abs() * NOISE, "token {t} head {kh}: {k} for {want}");
            k
        }).collect()
    })
}

/// Largest error of the outputs and of the state, each as a part of its bound.
fn check(c: &Case, r: &Ran, old: Option<&Ran>, f16_state: bool) -> [f64; 4] {
    let conv = (2 * c.nk + c.nv) * S;
    let worst: Vec<[f64; 4]> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..c.nv).map(|h| sc.spawn(move || {
            let mut st: Vec<f64> = c.state[3 * c.layer() + h * S * S..][..S * S].iter().map(|&v| v as f64).collect();
            let mut size: Vec<f64> = st.chunks(S).map(|r| r.iter().map(|v| v * v).sum::<f64>().sqrt()).collect();
            let mut err = vec![0.0f64; S];
            let mut worst = [0.0f64; 4];
            for t in 0..c.n {
                let [k, q] = key_rows(c, &r.keys, h % c.nk, t);
                let (d, beta) = ((c.gb[t * 2 * c.nv + h] as f64).exp(), c.gb[t * 2 * c.nv + c.nv + h] as f64);
                for j in 0..S {
                    let row = &mut st[j * S..][..S];
                    let v = c.qkv[t * conv + (2 * c.nk + h) * S + j].to_f64();
                    let dot: f64 = row.iter().zip(&k).map(|(s, k)| s * k).sum();
                    let delta = beta * (v - d * dot);
                    let mut o = 0.0;
                    for i in 0..S { row[i] = d * row[i] + delta * k[i]; o += row[i] * q[i]; }
                    size[j] = d * size[j] + delta.abs() + beta * v.abs();
                    err[j] = d * err[j] + NOISE * size[j];
                    let limit = (err[j] + NOISE * size[j] + 1e-30) / (S as f64).sqrt();
                    let at = (t * c.nv + h) * S + j;
                    let want = o / (S as f64).sqrt();
                    worst[0] = worst[0].max((r.out[at] as f64 - want).abs() / limit);
                    if let Some(old) = old { worst[2] = worst[2].max((old.out[at] as f64 - want).abs() / limit); }
                }
            }
            for i in 0..S * S {
                let want = st[i].clamp(if f16_state { -65504.0 } else { f64::MIN }, if f16_state { 65504.0 } else { f64::MAX });
                let limit = err[i / S] + 1e-30 + if f16_state { (want.abs() / 2048.0).max(2f64.powi(-25)) * 1.001 } else { 0.0 };
                worst[1] = worst[1].max((r.state[h * S * S + i] as f64 - want).abs() / limit);
                if let Some(old) = old { worst[3] = worst[3].max((old.state[h * S * S + i] as f64 - want).abs() / limit); }
            }
            worst
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all = [0.0f64; 4];
    for w in worst { for i in 0..4 { all[i] = if w[i].is_nan() { f64::NAN } else { all[i].max(w[i]) } } }
    all
}

#[test]
fn chunk_matches_f64() {
    let Some(g) = gpu() else { return };
    let mut failed = false;
    for f16_state in [true, false] {
        let mut cases = vec![(32, 16, 77, Kind::Plain), (32, 16, 77, Kind::Large), (4, 2, 4093, Kind::Plain), (4, 2, 4096, Kind::Large), (4, 2, 1000, Kind::Overwrite)];
        cases.extend([1, 2, 15, 16, 17, 31, 32, 33, 47, 240].map(|n| (4, 2, n, Kind::Plain)));
        cases.extend([Kind::Large, Kind::Overwrite, Kind::Zero, Kind::Tiny].into_iter().flat_map(|k| [1, 21, 48].map(|n| (4, 2, n, k))));
        for (nv, nk, n, kind) in cases {
            let c = Case::new(nv, nk, n, kind, f16_state);
            let new = run(&g, &c, f16_state, &[], true);
            let old = run(&g, &c, f16_state, &[], false);
            let [o, s, oo, os] = check(&c, &new, Some(&old), f16_state);
            eprintln!("{kind:?} nv={nv} n={n} f16={f16_state}: error/bound out {o:.3} state {s:.3} (old kernel {oo:.1} {os:.1})");
            failed |= !(o <= 1.0 && s <= 1.0);
        }
    }
    assert!(!failed, "over the bound");
}

/// Segments must equal their own runs bit for bit, in any order, and leave the state alone.
#[test]
fn segments_match_their_own_runs() {
    let Some(g) = gpu() else { return };
    for f16_state in [true, false] {
        for lens in [vec![1usize, 16, 17, 3, 40, 4, 15, 33, 2, 64], vec![1; 60], vec![77], vec![5, 5, 5, 5, 128]] {
            let c = Case::new(4, 2, lens.iter().sum(), Kind::Plain, f16_state);
            let conv = 8 * S;
            let batch = run(&g, &c, f16_state, &lens, true);
            let before = &c.state[3 * c.layer()..];
            assert!(batch.state.iter().zip(before).all(|(a, b)| a.to_bits() == b.to_bits()), "a read-only batch wrote the state");
            let (mut rev, mut spans, mut off) = (Case { qkv: vec![], gb: vec![], state: c.state.clone(), ..c }, vec![], 0);
            for &l in &lens {
                spans.push((off, l));
                let one = Case { n: l, qkv: c.qkv[off * conv..][..l * conv].to_vec(), gb: c.gb[off * 8..][..l * 8].to_vec(), state: c.state.clone(), ..c };
                let alone = run(&g, &one, f16_state, &[], true);
                assert!(alone.out == batch.out[off * 4 * S..][..l * 4 * S], "segment at {off}, {l} tokens, f16={f16_state}");
                off += l;
            }
            for &(o, l) in spans.iter().rev() {
                rev.qkv.extend_from_slice(&c.qkv[o * conv..][..l * conv]);
                rev.gb.extend_from_slice(&c.gb[o * 8..][..l * 8]);
            }
            let r = run(&g, &rev, f16_state, &lens.iter().rev().copied().collect::<Vec<_>>(), true);
            let mut at = 0;
            for &(o, l) in spans.iter().rev() {
                assert!(r.out[at..][..l * 4 * S] == batch.out[o * 4 * S..][..l * 4 * S], "order changes segment at {o}");
                at += l * 4 * S;
            }
        }
    }
}

/// `cargo test --release ... gdn_speed -- --ignored --nocapture`: a layer of Qwen4-35B-A3B over a chunk, in turns.
#[test]
#[ignore]
fn gdn_speed() {
    let Some(g) = gpu() else { return };
    for n in [64usize, 512, 4096] {
        let c = Case::new(32, 16, n, Kind::Plain, true);
        let (kb, sb) = gdn_nax_scratch(16, 32, n.div_ceil(16));
        let (keys, sol, out) = (g.alloc(kb).unwrap(), g.alloc(sb).unwrap(), g.alloc((n * 32 * S * 4) as u64).unwrap());
        let (qkv, gb, fr, st) = (buf(&g, &bits(&c.qkv)), buf(&g, &c.gb), buf(&g, &[0u32, 0, 1, n as u32, 0, 0, 0, 0]), c.state_buf(&g, true));
        let mut pc = c.pc(n as u32, true);
        pc.block = 0;
        let push = bytemuck::bytes_of(&pc);
        let (solve, scan) = pipe_q4_gdn_nax(&g, true, 2, &qkv, &gb, &keys, &sol, &st, &out, &fr).unwrap();
        let old = pipe_q4_gdn_chunk_opt(&g, true, &qkv, &gb, &st, &out, &fr).unwrap();
        let i_solve = Item::Dispatch2(&solve, push, 16, n.div_ceil(16) as u32, true);
        let i_scan = Item::Dispatch2(&scan, push, 32, Q4_GDN_CHUNK_GY, true);
        let i_old = Item::Dispatch2(&old, push, 32, Q4_GDN_CHUNK_GY, true);
        let runs = if n > 1000 { 5 } else { 40 };
        let mut ms = [const { Vec::new() }; 3];
        for _ in 0..8 {
            for (v, item) in ms.iter_mut().zip([&i_old, &i_solve, &i_scan]) {
                v.push(g.run_items(std::slice::from_ref(item), runs).unwrap() * 1e3);
            }
        }
        for (v, name) in ms.iter_mut().zip(["old", "solve", "scan"]) {
            v.remove(0);
            v.sort_by(f64::total_cmp);
            eprintln!("n={n} {name}: {:.3} ms ({:.3} to {:.3})", v[3], v[0], v[6]);
        }
    }
}

fn run_fast(g: &Gpu, c: &Case, f16_state: bool, scan_gy: u32, segments: &[usize]) -> Ran {
    let mut frame = vec![777u32, 1, 2, c.n as u32, 0, 0, 0, 0];
    let (mut off, mut groups) = (0, 0);
    if !segments.is_empty() {
        frame[3] |= 0xE000_0000;
        frame[5] = segments.len() as u32;
        frame[6] = 8;
        for &l in segments {
            frame.extend([off as u32, l as u32, 0, groups as u32]);
            off += l;
            groups += l.div_ceil(4);
        }
        assert_eq!(off, c.n);
    }
    let gz = segments.len().max(1);
    let longest = segments.iter().copied().max().unwrap_or(c.n);
    let blocks = if segments.is_empty() { c.n.div_ceil(16) } else { (groups + 3 * gz) / 4 };
    let (kb, sb) = gdn_nax_scratch(c.nk, c.nv, blocks);
    let keys = buf(g, &vec![0x7E00_7E00u32; kb as usize / 4 + 64]);
    let sol = buf(g, &vec![0x7FC0_0000u32; sb as usize / 4 + 64]);
    let out = buf(g, &vec![-12345.0f32; (c.n * c.nv + 1) * S]);
    let (qkv, gb, fr, st) = (buf(g, &bits(&c.qkv)), buf(g, &c.gb), buf(g, &frame), c.state_buf(g, f16_state));
    let pc = c.pc(if segments.is_empty() { c.n as u32 } else { 0 }, f16_state);
    let push = bytemuck::bytes_of(&pc);
    let (solve, sc) = pipe_q4_gdn_nax_fast(g, f16_state, (c.nv / c.nk) as u32, scan_gy, &qkv, &gb, &keys, &sol, &st, &out, &fr).unwrap();
    g.run_items(
        &[
            Item::Dispatch3(&solve, push, c.nk as u32, longest.div_ceil(16) as u32, gz as u32, false),
            Item::Dispatch3(&sc, push, c.nv as u32, scan_gy, gz as u32, true),
        ],
        1,
    )
    .unwrap();
    let mut o: Vec<f32> = read(g, &out, (c.n * c.nv + 1) * S);
    assert!(o.split_off(c.n * c.nv * S).iter().all(|&v| v == -12345.0), "wrote past its output");
    let state = c.read_state(g, &st, f16_state);
    let live = 3 * c.layer()..4 * c.layer();
    assert!(state.iter().zip(&c.state).enumerate().all(|(i, (a, b))| live.contains(&i) || a.to_bits() == b.to_bits()), "wrote another layer's state");
    Ran { out: o, state: state[live].to_vec(), keys: read_halves(g, &keys, kb as usize / 2) }
}

fn rel_rms_and_cos(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut mse) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite());
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
        let d = (x - y) as f64;
        mse += d * d;
    }
    let cos = if na == 0.0 && nb == 0.0 { 1.0 } else { dot / (na.sqrt() * nb.sqrt()).max(1e-30) };
    let rel = if nb == 0.0 { mse.sqrt() } else { (mse / nb).sqrt() };
    (rel, cos)
}

#[test]
fn fast_f16_matches_exact() {
    let Some(g) = gpu() else { return };
    for f16_state in [true, false] {
        for (nv, nk, n, kind) in [
            (32, 16, 77, Kind::Plain),
            (32, 16, 77, Kind::Large),
            (4, 2, 1024, Kind::Plain),
            (4, 2, 1000, Kind::Overwrite),
            (4, 2, 48, Kind::Zero),
            (4, 2, 48, Kind::Tiny),
        ] {
            let c = Case::new(nv, nk, n, kind, f16_state);
            let exact = run(&g, &c, f16_state, &[], true);
            for scan_gy in [2u32, 4, 8] {
                let fast = run_fast(&g, &c, f16_state, scan_gy, &[]);
                let (o_rel, o_cos) = rel_rms_and_cos(&fast.out, &exact.out);
                let (s_rel, s_cos) = rel_rms_and_cos(&fast.state, &exact.state);
                if scan_gy == 2 {
                    eprintln!("fast_f16 {kind:?} nv={nv} n={n} f16={f16_state}: out rel={o_rel:.5} cos={o_cos:.6} | state rel={s_rel:.5} cos={s_cos:.6}");
                }
                assert!(o_cos >= 0.9999, "out cos {o_cos} < 0.9999 ({kind:?} n={n} f16={f16_state})");
                assert!(s_cos >= 0.9999, "state cos {s_cos} < 0.9999 ({kind:?} n={n} f16={f16_state})");
                assert!(o_rel <= 0.005, "out rel {o_rel} > 0.005 ({kind:?} n={n} f16={f16_state})");
            }
        }
    }
}

#[test]
fn fast_f16_segments_match_their_own_runs() {
    let Some(g) = gpu() else { return };
    for f16_state in [true, false] {
        for lens in [vec![1usize, 16, 17, 3, 40, 4, 15, 33, 2, 64], vec![1; 60], vec![77]] {
            let c = Case::new(4, 2, lens.iter().sum(), Kind::Plain, f16_state);
            let conv = 8 * S;
            let batch = run_fast(&g, &c, f16_state, 4, &lens);
            let before = &c.state[3 * c.layer()..];
            assert!(batch.state.iter().zip(before).all(|(a, b)| a.to_bits() == b.to_bits()), "read-only batch wrote state");
            let (mut rev, mut spans, mut off) = (Case { qkv: vec![], gb: vec![], state: c.state.clone(), ..c }, vec![], 0);
            for &l in &lens {
                spans.push((off, l));
                let one = Case { n: l, qkv: c.qkv[off * conv..][..l * conv].to_vec(), gb: c.gb[off * 8..][..l * 8].to_vec(), state: c.state.clone(), ..c };
                let alone = run_fast(&g, &one, f16_state, 4, &[]);
                assert!(alone.out == batch.out[off * 4 * S..][..l * 4 * S], "fast segment at {off}, {l} tokens, f16={f16_state}");
                off += l;
            }
            for &(o, l) in spans.iter().rev() {
                rev.qkv.extend_from_slice(&c.qkv[o * conv..][..l * conv]);
                rev.gb.extend_from_slice(&c.gb[o * 8..][..l * 8]);
            }
            let r = run_fast(&g, &rev, f16_state, 4, &lens.iter().rev().copied().collect::<Vec<_>>());
            let mut at = 0;
            for &(o, l) in spans.iter().rev() {
                assert!(r.out[at..][..l * 4 * S] == batch.out[o * 4 * S..][..l * 4 * S], "fast order changes segment at {o}");
                at += l * 4 * S;
            }
        }
    }
}

#[test]
fn fast_scan_f16_and_norm_gate_i8_parity() {
    let Some(g) = gpu() else { return };
    let n = 64usize;
    let nv = 32usize;
    let nk = 16usize;
    let conv_dim = (2 * nk + nv) * S;
    let qkvz_dim = conv_dim + nv * S;
    let c = Case::new(nv, nk, n, Kind::Plain, true);
    let (kb, sb) = gdn_nax_scratch(nk, nv, n.div_ceil(16));
    let keys = g.alloc(kb).unwrap();
    let sol = g.alloc(sb).unwrap();
    let out_f32 = g.alloc((n * nv * S * 4) as u64).unwrap();
    let out_f16 = g.alloc((n * nv * S * 4) as u64).unwrap();
    let (qkv, gb, fr) = (buf(&g, &bits(&c.qkv)), buf(&g, &c.gb), buf(&g, &[0u32, 0, 1, n as u32, 0, 0, 0, 0]));
    let st0 = c.state_buf(&g, true);
    let st1 = c.state_buf(&g, true);
    let mut pc = c.pc(n as u32, true);
    pc.block = 0;
    let push = bytemuck::bytes_of(&pc);
    let (solve0, scan_f32) = pipe_q4_gdn_nax_fast(&g, true, 2, 4, &qkv, &gb, &keys, &sol, &st0, &out_f32, &fr).unwrap();
    let (solve1, _) = pipe_q4_gdn_nax_fast(&g, true, 2, 4, &qkv, &gb, &keys, &sol, &st1, &out_f16, &fr).unwrap();
    let scan_f16 = pipe_q4_gdn_nax_fast_scan_f16(&g, true, 2, 4, &qkv, &gb, &keys, &sol, &st1, &out_f16, &fr).unwrap();
    g.run_items(
        &[
            Item::Dispatch2(&solve0, push, nk as u32, n.div_ceil(16) as u32, false),
            Item::Dispatch2(&scan_f32, push, nv as u32, 4, true),
        ],
        1,
    )
    .unwrap();
    g.run_items(
        &[
            Item::Dispatch2(&solve1, push, nk as u32, n.div_ceil(16) as u32, false),
            Item::Dispatch2(&scan_f16, push, nv as u32, 4, true),
        ],
        1,
    )
    .unwrap();
    let got_f32: Vec<f32> = read(&g, &out_f32, n * nv * S);
    let got_f16: Vec<f32> = read_halves(&g, &out_f16, n * nv * S).into_iter().map(f16::to_f32).collect();
    let (rel, cos) = rel_rms_and_cos(&got_f16, &got_f32);
    eprintln!("fast_scan_f16 vs f32: rel={rel:.6} cos={cos:.6}");
    assert!(cos >= 0.99999 && rel <= 0.002, "scan_f16 mismatch: rel={rel} cos={cos}");

    // Now feed both into `pipe_q4_pf_gdn_norm_gate_i8_nax` (f32 in) vs `pipe_q4_pf_gdn_norm_gate_i8_nax_f16` (f16 in).
    let mut r = Rng(12345);
    let qkvz_h: Vec<f16> = (0..n * qkvz_dim).map(|_| f16::from_f32(r.sym(2.0))).collect();
    let norm_w: Vec<f32> = (0..S).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
    let b_qkvz = buf(&g, &bits(&qkvz_h));
    let b_nw = buf(&g, &norm_w);
    let i8_a = g.alloc((n * nv * S) as u64).unwrap();
    let sc_a = g.alloc((n * 4) as u64).unwrap();
    let i8_b = g.alloc((n * nv * S) as u64).unwrap();
    let sc_b = g.alloc((n * 4) as u64).unwrap();
    let p_a = pipe_q4_pf_gdn_norm_gate_i8_nax(&g, &out_f32, &b_qkvz, &b_nw, &i8_a, &sc_a).unwrap();
    let p_b = pipe_q4_pf_gdn_norm_gate_i8_nax_f16(&g, &out_f16, &b_qkvz, &b_nw, &i8_b, &sc_b).unwrap();
    let push_ng = q4_op_push(PF_OP_GDN_NORM_GATE_F16, S as u32, nv as u32, conv_dim as u32, qkvz_dim as u32, 0, 1e-6, 0.0);
    g.run_items(
        &[
            Item::Dispatch2(&p_a, &push_ng, 1, n as u32, false),
            Item::Dispatch2(&p_b, &push_ng, 1, n as u32, false),
        ],
        1,
    )
    .unwrap();
    let mut raw_a = vec![0u8; n * nv * S];
    let mut raw_b = vec![0u8; n * nv * S];
    g.read_buf(&i8_a, &mut raw_a).unwrap();
    g.read_buf(&i8_b, &mut raw_b).unwrap();
    let sca: Vec<f32> = read(&g, &sc_a, n);
    let scb: Vec<f32> = read(&g, &sc_b, n);
    let deq = |raw: &[u8], sc: &[f32]| -> Vec<f32> {
        raw.iter()
            .enumerate()
            .map(|(i, &b)| (b as i8 as f32) * sc[i / (nv * S)])
            .collect()
    };
    let (ng_rel, ng_cos) = rel_rms_and_cos(&deq(&raw_b, &scb), &deq(&raw_a, &sca));
    let max_i8_diff = raw_a.iter().zip(&raw_b).map(|(&a, &b)| (a as i8 as i32 - b as i8 as i32).abs()).max().unwrap_or(0);
    eprintln!("gdn_norm_gate_i8 f16-in vs f32-in: rel={ng_rel:.6} cos={ng_cos:.6} max_i8_diff={max_i8_diff}");
    assert!(ng_cos >= 0.99999 && ng_rel <= 0.005 && max_i8_diff <= 1, "norm_gate_i8_f16 mismatch: rel={ng_rel} cos={ng_cos} max_i8_diff={max_i8_diff}");
}

/// `cargo test --release -p kernels --test qwen4_gdn_nax fast_gdn_speed -- --ignored --nocapture`
#[test]
#[ignore]
fn fast_gdn_speed() {
    let Some(g) = gpu() else { return };
    for n in [512usize, 4096] {
        let c = Case::new(32, 16, n, Kind::Plain, true);
        let (kb, sb) = gdn_nax_scratch(16, 32, n.div_ceil(16));
        let (keys, sol, out) = (g.alloc(kb).unwrap(), g.alloc(sb).unwrap(), g.alloc((n * 32 * S * 4) as u64).unwrap());
        let (qkv, gb, fr, st) = (buf(&g, &bits(&c.qkv)), buf(&g, &c.gb), buf(&g, &[0u32, 0, 1, n as u32, 0, 0, 0, 0]), c.state_buf(&g, true));
        let mut pc = c.pc(n as u32, true);
        pc.block = 0;
        let push = bytemuck::bytes_of(&pc);
        let (solve_ex, scan_ex) = pipe_q4_gdn_nax(&g, true, 2, &qkv, &gb, &keys, &sol, &st, &out, &fr).unwrap();
        let (solve_f2, _) = pipe_q4_gdn_nax_fast(&g, true, 2, 2, &qkv, &gb, &keys, &sol, &st, &out, &fr).unwrap();
        let (_, scan_f4) = pipe_q4_gdn_nax_fast(&g, true, 2, 4, &qkv, &gb, &keys, &sol, &st, &out, &fr).unwrap();
        let scan_f4_h = pipe_q4_gdn_nax_fast_scan_f16(&g, true, 2, 4, &qkv, &gb, &keys, &sol, &st, &out, &fr).unwrap();
        let (_, scan_f8) = pipe_q4_gdn_nax_fast(&g, true, 2, 8, &qkv, &gb, &keys, &sol, &st, &out, &fr).unwrap();
        let configs: Vec<(&str, Vec<Item>)> = vec![
            ("exact(gy=2)", vec![
                Item::Dispatch2(&solve_ex, push, 16, n.div_ceil(16) as u32, false),
                Item::Dispatch2(&scan_ex, push, 32, 2, true),
            ]),
            ("fast(gy=4)", vec![
                Item::Dispatch2(&solve_f2, push, 16, n.div_ceil(16) as u32, false),
                Item::Dispatch2(&scan_f4, push, 32, 4, true),
            ]),
            ("fast_f16out(gy=4)", vec![
                Item::Dispatch2(&solve_f2, push, 16, n.div_ceil(16) as u32, false),
                Item::Dispatch2(&scan_f4_h, push, 32, 4, true),
            ]),
            ("scan_fast_f32", vec![Item::Dispatch2(&scan_f4, push, 32, 4, false)]),
            ("scan_fast_f16", vec![Item::Dispatch2(&scan_f4_h, push, 32, 4, false)]),
        ];
        let _ = scan_f8;
        let runs = if n > 1000 { 5 } else { 30 };
        let mut ms = vec![vec![]; configs.len()];
        for _ in 0..6 {
            for (v, (_, items)) in ms.iter_mut().zip(&configs) {
                v.push(g.run_items(items, runs).unwrap() * 1e3);
            }
        }
        for (v, (name, _)) in ms.iter_mut().zip(&configs) {
            v.remove(0);
            v.sort_by(f64::total_cmp);
            eprintln!("n={n:4} {name:20}: {:.3} ms ({:.3}..{:.3}) | 30L={:.1} ms", v[2], v[0], v[4], v[2] * 30.0);
        }
    }
}

/// Probe: `fast_scan_f16` (`SPEC_3=1, SPEC_4=1`) on odd/partial token counts (`n=1, 15, 17, 77`) and
/// `fast_f16` on `n=4096, Kind::Large` (checking no precision collapse or OOB writes on partial blocks).
#[test]
fn fast_gdn_odd_f16_and_long_large() {
    let Some(g) = gpu() else { return };
    for &n in &[1usize, 15, 17, 77] {
        let (nv, nk) = (4usize, 2usize);
        let c = Case::new(nv, nk, n, Kind::Plain, true);
        let (kb, sb) = gdn_nax_scratch(nk, nv, n.div_ceil(16));
        let keys = g.alloc(kb).unwrap();
        let sol = g.alloc(sb).unwrap();
        let out_f32 = buf(&g, &vec![-999.0f32; (n * nv + 1) * S]);
        let sentinel_h = f16::from_f32(-999.0).to_bits();
        let out_f16 = buf(&g, &vec![sentinel_h; (n * nv + 1) * S]);
        let (qkv, gb, fr) = (buf(&g, &bits(&c.qkv)), buf(&g, &c.gb), buf(&g, &[0u32, 0, 1, n as u32, 0, 0, 0, 0]));
        let st0 = c.state_buf(&g, true);
        let st1 = c.state_buf(&g, true);
        let mut pc = c.pc(n as u32, true);
        pc.block = 0;
        let push = bytemuck::bytes_of(&pc);
        let (solve0, scan_f32) = pipe_q4_gdn_nax_fast(&g, true, (nv / nk) as u32, 4, &qkv, &gb, &keys, &sol, &st0, &out_f32, &fr).unwrap();
        let (solve1, _) = pipe_q4_gdn_nax_fast(&g, true, (nv / nk) as u32, 4, &qkv, &gb, &keys, &sol, &st1, &out_f16, &fr).unwrap();
        let scan_f16 = pipe_q4_gdn_nax_fast_scan_f16(&g, true, (nv / nk) as u32, 4, &qkv, &gb, &keys, &sol, &st1, &out_f16, &fr).unwrap();
        g.run_items(&[
            Item::Dispatch2(&solve0, push, nk as u32, n.div_ceil(16) as u32, false),
            Item::Dispatch2(&scan_f32, push, nv as u32, 4, true),
        ], 1).unwrap();
        g.run_items(&[
            Item::Dispatch2(&solve1, push, nk as u32, n.div_ceil(16) as u32, false),
            Item::Dispatch2(&scan_f16, push, nv as u32, 4, true),
        ], 1).unwrap();
        let got_f32: Vec<f32> = read(&g, &out_f32, (n * nv + 1) * S);
        let got_f16_raw: Vec<u16> = read(&g, &out_f16, (n * nv + 1) * S);
        assert!(got_f16_raw[n * nv * S..].iter().all(|&w| w == sentinel_h), "fast_scan_f16 wrote past output for n={n}");
        let got_f16: Vec<f32> = got_f16_raw[..n * nv * S].iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        let (rel, cos) = rel_rms_and_cos(&got_f16, &got_f32[..n * nv * S]);
        assert!(cos >= 0.99999 && rel <= 0.002, "fast_scan_f16 n={n}: rel={rel} cos={cos}");
    }
    // Long Large case: n=4096, Kind::Large
    let c = Case::new(4, 2, 4096, Kind::Large, true);
    let exact = run(&g, &c, true, &[], true);
    let fast = run_fast(&g, &c, true, 4, &[]);
    let (o_rel, o_cos) = rel_rms_and_cos(&fast.out, &exact.out);
    let (s_rel, s_cos) = rel_rms_and_cos(&fast.state, &exact.state);
    eprintln!("fast_f16 Large n=4096: out rel={o_rel:.5} cos={o_cos:.6} | state rel={s_rel:.5} cos={s_cos:.6}");
    assert!(o_cos >= 0.9999 && s_cos >= 0.9999 && o_rel <= 0.005, "fast_f16 Large n=4096 drift");
}
