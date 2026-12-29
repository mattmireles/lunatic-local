#![cfg(target_os = "macos")]
//! `qwen4_qsa_nax.metal` (a prompt chunk's attention and block scores on M5+) against its definition in f64 and against
//! `qwen4_qsa_fa_sparse.metal`, `qwen4_qsa_fa.metal` and `qwen4_qsa_idx.metal`. Skips without Neural Accelerators.
//!
//! Both kernels round the scaled queries, keys and values to half once each, exactly, so the reference does too. What
//! else may differ, with p the softmax weights, o the output, and d_i = |v_i - o|:
//! - a weight is stored in FP16: 2^-11 of itself, or 2^-25 where it is subnormal, against a sum of at least 2^4;
//! - its score is an FP32 sum: SCORE_NOISE of the summed magnitudes, which moves a weight by as large a part.
//!
//! An error r_i of weight i, as a part of it, moves o by at most r_i p_i d_i. Rounding the result to half comes on top.

use half::f16;
use kernels::qwen4::*;
use vk::{Buf, Gpu, Item};

const HD: usize = 256;
const NH: usize = 16;
const NKV: usize = 2;
const LIST: usize = 2049;
const LAYER: usize = 1;
const U32: f64 = 1.0 / (1u64 << 24) as f64;
/// In parts of the summed magnitudes: the 8 partial sums of 32 products, the change of base and the reference.
const SCORE_NOISE: f64 = 8.0 * U32;

fn gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    let g = Gpu::new().ok().filter(|g| g.has_nax())?;
    assert!(qsa_nax_ok(&g), "a Neural Accelerator with another lane layout: the kernels would be off");
    Some(g)
}

struct Rng(u64);
impl Rng {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn sym(&mut self, a: f32) -> f32 {
        ((self.bits() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * a
    }
    fn below(&mut self, n: usize) -> usize {
        (self.bits() % n.max(1) as u64) as usize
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Plain,
    /// Scores of hundreds either way: nearly all the weight on a token or two.
    Sharp,
    /// Scores that grow along the history, so that references must keep rising.
    Rising,
    /// Values near the top of half's range, open gates.
    Large,
    Zero,
}

/// One run of tokens from position `pos0` on. Its KV rows are those of the history, then its own.
#[derive(Clone)]
struct Case {
    pos0: usize,
    n: usize,
    q: Vec<f32>,
    gate: Vec<f32>,
    /// [row][k0, k1, v0, v1][HD]
    history: std::sync::Arc<Vec<f32>>,
    own: Vec<f32>,
    /// Per group of 4 tokens, block << 4 | mask.
    lists: Vec<Vec<u32>>,
    /// Every token sees all before it; no lists.
    dense: bool,
}

const KV: usize = 2 * NKV * HD;

fn kv_row(r: &mut Rng, kind: Kind, pos: usize, total: usize) -> Vec<f32> {
    let (k, v) = match kind {
        Kind::Plain => (0.6, 1.0),
        Kind::Sharp => (40.0, 1.0),
        Kind::Rising => (0.1, 1.0),
        Kind::Large => (0.6, 60000.0),
        Kind::Zero => (0.0, 0.0),
    };
    (0..KV)
        .map(|i| match kind {
            _ if i >= NKV * HD => r.sym(v),
            Kind::Rising if i % HD == 0 => 200.0 * pos as f32 / total as f32,
            _ => r.sym(k),
        })
        .collect()
}

fn history(kind: Kind, pos0: usize, total: usize) -> std::sync::Arc<Vec<f32>> {
    let mut r = Rng(pos0 as u64 ^ 0x55 ^ (kind as u64) << 32);
    std::sync::Arc::new((0..pos0).flat_map(|p| kv_row(&mut r, kind, p, total)).collect())
}

impl Case {
    /// Lists of about `len` blocks each.
    fn new(kind: Kind, hist: &std::sync::Arc<Vec<f32>>, n: usize, len: usize, seed: u64) -> Self {
        let mut r = Rng(seed ^ 0xABCD);
        let pos0 = hist.len() / KV;
        let lists = (0..n.div_ceil(4))
            .map(|g| {
                let rows = (n - g * 4).min(4);
                let pooled = |q: usize| (pos0 + g * 4 + q + 1) / 4;
                let all = pooled(rows - 1);
                let mut blocks: Vec<usize> = (0..all).collect();
                for i in 0..len.min(all) { let j = i + r.below(all - i); blocks.swap(i, j); }
                blocks.truncate(len);
                blocks.sort_unstable();
                blocks.into_iter()
                    .map(|b| {
                        let can = (0..rows).filter(|&q| b < pooled(q)).fold(0, |m, q| m | 1u32 << q);
                        // Now and then a block that no token sees.
                        let mask = if r.below(50) == 0 { 0 } else { let m = can & r.bits() as u32; if m == 0 { can } else { m } };
                        (b as u32) << 4 | mask
                    })
                    .collect()
            })
            .collect();
        Self {
            pos0,
            n,
            q: (0..n * NH * HD).map(|i| match kind {
                Kind::Rising if i % HD == 0 => 30.0,
                Kind::Sharp => r.sym(20.0),
                _ => r.sym(4.0),
            }).collect(),
            gate: (0..n * NH * HD).map(|_| if kind == Kind::Large { 30.0 } else { r.sym(6.0) }).collect(),
            own: (0..n).flat_map(|t| kv_row(&mut r, kind, pos0 + t, pos0 + n)).collect(),
            history: hist.clone(),
            lists,
            dense: false,
        }
    }
    fn dense(kind: Kind, hist: &std::sync::Arc<Vec<f32>>, n: usize, seed: u64) -> Self {
        Self { dense: true, ..Self::new(kind, hist, n, 0, seed) }
    }
    fn row(&self, pos: usize) -> &[f32] {
        if pos < self.pos0 { &self.history[pos * KV..][..KV] } else { &self.own[(pos - self.pos0) * KV..][..KV] }
    }
    /// The positions token `t` attends to.
    fn seen(&self, t: usize) -> Vec<usize> {
        let pos = self.pos0 + t;
        if self.dense { return (0..=pos).collect(); }
        let mut v: Vec<usize> = self.lists[t / 4].iter().filter(|e| *e >> (t % 4) & 1 != 0).flat_map(|e| (0..4).map(move |i| (e >> 4) as usize * 4 + i)).collect();
        v.extend((pos + 1) / 4 * 4..=pos);
        v
    }
}

/// A head's row as the cache stores it, and as the kernels read it.
fn encode(row: &[f32], q8: bool, bytes: &mut Vec<u8>) -> Vec<f64> {
    if !q8 {
        let h: Vec<f16> = row.iter().map(|&v| f16::from_f32(v)).collect();
        for v in &h { bytes.extend(v.to_bits().to_le_bytes()); }
        return h.iter().map(|v| v.to_f64()).collect();
    }
    let scales: Vec<f16> = row.chunks(32).map(|c| f16::from_f32(c.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0)).collect();
    for s in &scales { bytes.extend(s.to_bits().to_le_bytes()); }
    row.iter().enumerate().map(|(i, v)| {
        let s = scales[i / 32].to_f32();
        let c = if s > 0.0 { (v / s).round().clamp(-127.0, 127.0) } else { 0.0 };
        bytes.push(c as i8 as u8);
        f16::from_f32(c * s).to_f64()
    }).collect()
}

/// Runs the segments (one: a plain chunk) and returns each one's output.
fn run(g: &Gpu, segs: &[&Case], q8: bool, new: bool) -> Vec<Vec<f32>> {
    let pos0 = segs[0].pos0;
    let n: usize = segs.iter().map(|c| c.n).sum();
    let ctx = pos0 + n + 9;
    let row = if q8 { 272 } else { 512 };
    // Rows that no token may use are NaN, as are the other layer's.
    let mut used = vec![false; ctx];
    let mut off = 0;
    for c in segs {
        for t in 0..c.n { for p in c.seen(t) { used[if p < pos0 { p } else { p + off }] = true; } }
        off += c.n;
    }
    let mut kv = vec![0x7Eu8; ctx * 4 * row];
    let own: Vec<&[f32]> = segs.iter().flat_map(|c| c.own.chunks(KV)).collect();
    for p in 0..ctx {
        if used[p] {
            let src = if p < pos0 { &segs[0].history[p * KV..][..KV] } else { own[p - pos0] };
            for h in src.chunks(HD) { encode(h, q8, &mut kv); }
        } else {
            kv.resize(kv.len() + 4 * row, 0x7E);
        }
    }
    let groups: usize = segs.iter().map(|c| c.lists.len()).sum();
    let mut lists = vec![0xFFFF_FFFFu32; groups * LIST];
    let mut frame = vec![pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0];
    if segs.len() > 1 {
        frame[3] |= 0x4000_0000;
        frame[5] = segs.len() as u32;
        frame[6] = 8;
    }
    let (mut off, mut base) = (0, 0);
    for c in segs {
        if segs.len() > 1 { frame.extend([off as u32, c.n as u32, 0, base as u32]); }
        for l in &c.lists {
            lists[base * LIST] = l.len() as u32;
            lists[base * LIST + 1..][..l.len()].copy_from_slice(l);
            base += 1;
        }
        off += c.n;
    }
    let cat = |f: fn(&Case) -> &Vec<f32>| segs.iter().flat_map(|c| f(c).iter().copied()).collect::<Vec<f32>>();
    let (b_q, b_g, b_kv, b_l, b_f) = (buf(g, &cat(|c| &c.q)), buf(g, &cat(|c| &c.gate)), buf(g, &kv), buf(g, &lists), buf(g, &frame));
    let words = n * NH * HD / 2;
    let out = buf(g, &vec![0xABAB_ABABu32; words + 256]);
    let pc = PcQ4QsaFaSparse { layer: LAYER as u32, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: if segs.len() > 1 { 0 } else { n as u32 }, top_blk: 512, scale: 1.0 / 16.0 };
    let push = bytemuck::bytes_of(&pc);
    let gx = segs.iter().map(|c| c.lists.len()).max().unwrap() as u32;
    let item = |p, bar| Item::Dispatch3(p, push, gx, NKV as u32, segs.len() as u32, bar);
    if new {
        let size = qsa_nax_scratch(NKV, groups) as usize / 4;
        let staged = buf(g, &vec![0x7E00_7E00u32; size + 64]);
        let [stage, sparse, dense] = pipe_q4_qsa_prefill_nax(g, q8, &b_q, &b_g, &b_kv, &out, &b_f, &b_l, &staged).unwrap();
        g.run_items(&[item(&stage, false), item(if segs[0].dense { &dense } else { &sparse }, true)], 1).unwrap();
        assert!(read::<u32>(g, &staged, size + 64)[size..].iter().all(|&w| w == 0x7E00_7E00));
    } else if segs[0].dense {
        let p = pipe_q4_qsa_fa_opt(g, q8, false, &b_q, &b_g, &b_kv, &out, &b_f, &b_f, &b_f).unwrap();
        let pc = PcQ4QsaFa { layer: LAYER as u32, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: pc.n_tokens, scale: pc.scale, mask_stride: 0, tmask_stride: 0 };
        g.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), gx.div_ceil(8), NH as u32, segs.len() as u32, false)], 1).unwrap();
    } else {
        let p = pipe_q4_qsa_fa_sparse(g, q8, &b_q, &b_g, &b_kv, &out, &b_f, &b_l).unwrap();
        g.run_items(&[item(&p, false)], 1).unwrap();
    }
    let got: Vec<u32> = read(g, &out, words + 256);
    assert!(got[words..].iter().all(|&w| w == 0xABAB_ABAB), "wrote past its output");
    let all: Vec<f32> = got[..words].iter().flat_map(|w| [*w as u16, (w >> 16) as u16]).map(|b| f16::from_bits(b).to_f32()).collect();
    let mut at = 0;
    segs.iter().map(|c| { let r = all[at..][..c.n * NH * HD].to_vec(); at += r.len(); r }).collect()
}

/// Largest error of each output as a part of its bound.
fn check(c: &Case, q8: bool, outs: &[&[f32]]) -> Vec<f64> {
    let each: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..c.n * NH).map(|r| sc.spawn(move || {
            let (t, h) = (r / NH, r % NH);
            let seen = c.seen(t);
            let q: Vec<f64> = c.q[r * HD..][..HD].iter().map(|v| f16::from_f32(v / 16.0).to_f64()).collect();
            let (mut s, mut noise, mut vals) = (vec![], vec![], vec![]);
            for &p in &seen {
                let row = c.row(p);
                let k = encode(&row[h / 8 * HD..][..HD], q8, &mut vec![]);
                let (mut dot, mut mag) = (0.0, 0.0);
                for (a, b) in q.iter().zip(&k) { dot += a * b; mag += (a * b).abs(); }
                s.push(dot);
                noise.push((mag + 1.0) * SCORE_NOISE);
                vals.push(encode(&row[(NKV + h / 8) * HD..][..HD], q8, &mut vec![]));
            }
            let top = s.iter().copied().fold(f64::MIN, f64::max);
            let top_noise = s.iter().zip(&noise).filter(|(v, _)| **v > top - 1.0).fold(0.0f64, |m, (_, n)| m.max(*n));
            let w: Vec<f64> = s.iter().map(|v| (v - top).exp()).collect();
            let sum: f64 = w.iter().sum();
            let mut worst = vec![0.0f64; outs.len()];
            for d in 0..HD {
                let o: f64 = w.iter().zip(&vals).map(|(w, v)| w * v[d]).sum::<f64>() / sum.max(1e-300);
                let mut err = 0.0;
                for i in 0..w.len() {
                    let far = (vals[i][d] - o).abs();
                    err += (w[i] / sum * (1.0 / 2048.0 + noise[i] + top_noise) + 0.5f64.powi(25) / 16.0) * far + 16.0 * U32 * w[i] / sum * vals[i][d].abs();
                }
                let gate = 1.0 / (1.0 + (-c.gate[r * HD + d] as f64).exp());
                let want = (o * gate).clamp(-65504.0, 65504.0);
                let limit = err * gate + (want.abs() * (1.0 / 2048.0 + 16.0 * U32)).max(0.5f64.powi(25)) + 1e-30;
                for (m, out) in worst.iter_mut().zip(outs) {
                    let e = (out[r * HD + d] as f64 - want).abs() / limit;
                    *m = if e.is_nan() { f64::INFINITY } else { m.max(e) };
                }
            }
            worst
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (0..outs.len()).map(|i| each.iter().fold(0.0f64, |m, w| m.max(w[i]))).collect()
}

#[test]
fn dense_attention_matches_f64() {
    let Some(g) = gpu() else { return };
    let mut failed = false;
    for q8 in [true, false] {
        let mut cases: Vec<_> = [1, 3, 4, 31, 32, 33, 127, 128, 129, 260].map(|n| (Kind::Plain, 0, n)).to_vec();
        cases.extend([(Kind::Plain, 1, 6), (Kind::Plain, 130, 3), (Kind::Plain, 2043, 7)]);
        for kind in [Kind::Sharp, Kind::Rising, Kind::Large, Kind::Zero] { cases.extend([(kind, 0, 67), (kind, 501, 5)]); }
        for (kind, pos0, n) in cases {
            let c = Case::dense(kind, &history(kind, pos0, pos0 + n), n, (pos0 + n) as u64);
            let (new, old) = (run(&g, &[&c], q8, true), run(&g, &[&c], q8, false));
            let e = check(&c, q8, &[&new[0], &old[0]]);
            eprintln!("dense {kind:?} pos={pos0} n={n} q8={q8}: error/bound {:.3} (old kernel {:.3})", e[0], e[1]);
            failed |= !(e[0] <= 1.0);
        }
    }
    assert!(!failed, "over the bound");
}

#[test]
fn sparse_attention_matches_f64() {
    let Some(g) = gpu() else { return };
    let mut failed = false;
    for q8 in [true, false] {
        let mut cases = vec![];
        // List lengths about a value product's 8 blocks, a step's 32, and the longest.
        cases.extend([0, 1, 7, 8, 9, 31, 32, 33, 64, 65, 500].map(|len| (Kind::Plain, 2003, 7, len)));
        cases.extend([(Kind::Plain, 8300, 4, 2048), (Kind::Plain, 8301, 1, 2047), (Kind::Rising, 8300, 3, 2048)]);
        cases.extend([1, 2, 3, 5, 45].map(|n| (Kind::Plain, 512, n, 100)));
        cases.extend((0..4).map(|p| (Kind::Plain, 400 + p, 6, 70)));
        cases.push((Kind::Plain, 0, 9, 5));
        for kind in [Kind::Sharp, Kind::Rising, Kind::Large, Kind::Zero] { cases.extend([(kind, 1201, 6, 40), (kind, 1200, 4, 300)]); }
        for (kind, pos0, n, len) in cases {
            let c = Case::new(kind, &history(kind, pos0, pos0 + n), n, len, (pos0 * 100 + len) as u64);
            let (new, old) = (run(&g, &[&c], q8, true), run(&g, &[&c], q8, false));
            let e = check(&c, q8, &[&new[0], &old[0]]);
            let apart = new[0].iter().zip(&old[0]).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            eprintln!("{kind:?} pos={pos0} n={n} list={len} q8={q8}: error/bound {:.3} (old kernel {:.3}), apart {apart:.2e}", e[0], e[1]);
            failed |= !(e[0] <= 1.0);
        }
    }
    assert!(!failed, "over the bound");
}

/// Segments must equal their own runs bit for bit, in any order.
#[test]
fn segments_match_their_own_runs() {
    let Some(g) = gpu() else { return };
    for (q8, dense) in [(true, false), (false, false), (true, true), (false, true)] {
        for pos0 in [2300usize, 2301, 2303].map(|p| if dense { p - 2000 } else { p }) {
            let hist = history(Kind::Plain, pos0, pos0 + 64);
            let cases: Vec<Case> = [1usize, 4, 5, 3, 21, 2, 8, 1].iter().enumerate().map(|(i, &n)| if dense { Case::dense(Kind::Plain, &hist, n, i as u64) } else { Case::new(Kind::Plain, &hist, n, 60 + 200 * (i % 3), i as u64) }).collect();
            let mut order: Vec<&Case> = cases.iter().collect();
            let batch = run(&g, &order, q8, true);
            order.reverse();
            let mut back = run(&g, &order, q8, true);
            back.reverse();
            for (i, c) in cases.iter().enumerate() {
                assert!(batch[i] == run(&g, &[c], q8, true)[0], "segment {i} at {pos0}, q8={q8}");
                assert!(batch[i] == back[i], "order changes segment {i} at {pos0}, q8={q8}");
            }
        }
    }
}

const IDX: usize = 128;

struct Index { pos0: usize, max_pool: usize, q: Vec<f16>, pool: Vec<f16>, frame: Vec<u32>, segs: Vec<[usize; 4]> }

impl Index {
    /// `lens`: one plain chunk, or segments.
    fn new(pos0: usize, lens: &[usize], size: f32) -> Self {
        let mut r = Rng(pos0 as u64);
        let n: usize = lens.iter().sum();
        let mut frame = vec![pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0];
        let (mut off, mut pbase, mut groups, mut segs) = (0, pos0 / 4, 0, vec![]);
        for &l in lens {
            segs.push([off, l, pbase, groups]);
            off += l;
            pbase += (pos0 + l) / 4 - pos0 / 4;
            groups += l.div_ceil(4);
        }
        if lens.len() > 1 {
            frame[3] |= 0x4000_0000;
            frame[5] = lens.len() as u32;
            frame[6] = 8;
            frame.extend(segs.iter().flatten().map(|&v| v as u32));
        }
        // An odd size, and NaN in the pool's other layer and where no block lies yet.
        let max_pool = pbase + 3 + pbase % 2;
        let mut pool = vec![f16::NAN; 2 * max_pool * IDX];
        for v in &mut pool[max_pool * IDX..][..pbase * IDX] { *v = f16::from_f32(r.sym(size)); }
        Self { pos0, max_pool, q: (0..n * 4 * IDX).map(|_| f16::from_f32(r.sym(size))).collect(), pool, frame, segs }
    }
    /// Scores of the tokens from `q_off` on, `[token][max_pool rounded up to even]`.
    fn run(&self, g: &Gpu, top: usize, q_off: usize, q_cnt: usize, new: Option<u32>) -> Vec<f32> {
        let bits = |v: &[f16]| buf(g, &v.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let (q, pool, fr) = (bits(&self.q), bits(&self.pool), buf(g, &self.frame));
        let stride = self.max_pool.next_multiple_of(2);
        let words = q_cnt * stride / 2;
        let out = buf(g, &vec![0x7E00_7E00u32; words + 64]);
        let pc = PcQ4QsaIdx { layer: 1, max_pool: self.max_pool as u32, q_off: q_off as u32, q_cnt: q_cnt as u32, top_blk: top as u32, scale: 1.0 / (IDX as f32).sqrt() };
        let longest = if self.segs.len() > 1 { self.segs.iter().map(|s| s[1]).max().unwrap() } else { q_cnt };
        let gz = self.segs.len() as u32;
        let (p, gx, gy) = match new {
            Some(gy) => (pipe_q4_qsa_idx_nax(g, &q, &pool, &out, &fr).unwrap(), longest.div_ceil(16), gy),
            None => (pipe_q4_qsa_idx(g, 0, &q, &pool, &out, &out, &fr).unwrap(), longest.div_ceil(32), self.max_pool.div_ceil(32) as u32),
        };
        g.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), gx as u32, gy, gz, false)], 1).unwrap();
        let got: Vec<u32> = read(g, &out, words + 64);
        assert!(got[words..].iter().all(|&w| w == 0x7E00_7E00), "wrote past its output");
        got[..words].iter().flat_map(|w| [*w as u16, (w >> 16) as u16]).map(|b| f16::from_bits(b).to_f32()).collect()
    }
    /// Largest error of the scores that the selection reads, as a part of the bound: rounding to half, and an FP32 sum.
    fn check(&self, got: &[f32], top: usize, q_off: usize, q_cnt: usize) -> f64 {
        let stride = self.max_pool.next_multiple_of(2);
        let mut worst = 0.0f64;
        for &[off, len, pbase, _] in &self.segs {
            for t in 0..len.min(if self.segs.len() > 1 { len } else { q_cnt }) {
                let (row, blocks) = (off + q_off + t, (self.pos0 + q_off + t + 1) / 4);
                if blocks <= top { continue; }
                for b in 0..blocks {
                    let at = self.max_pool + if b >= self.pos0 / 4 { pbase + b - self.pos0 / 4 } else { b };
                    let (mut score, mut size) = (0.0, 0.0);
                    for h in 0..4 {
                        let (mut dot, mut mag) = (0.0, 0.0);
                        for d in 0..IDX {
                            let p = self.q[(row * 4 + h) * IDX + d].to_f64() * self.pool[at * IDX + d].to_f64();
                            dot += p;
                            mag += p.abs();
                        }
                        score += dot.max(0.0);
                        size += mag;
                    }
                    let scale = (1.0 / (IDX as f32).sqrt()) as f64;
                    let limit = (score * scale / 2048.0).max(0.5f64.powi(25)) + SCORE_NOISE * size * scale;
                    let e = (got[(off + t) * stride + b] as f64 - score * scale).abs() / limit;
                    worst = if e.is_nan() { f64::INFINITY } else { worst.max(e) };
                }
            }
        }
        worst
    }
}

#[test]
fn index_scores_match_f64() {
    let Some(g) = gpu() else { return };
    let mut failed = false;
    for (pos0, lens, q_off, top, size) in [
        (2100usize, vec![1usize], 0, 512usize, 0.3f32),
        (2047, vec![33], 0, 512, 0.3),
        (2046, vec![15], 0, 512, 0.3),
        (4001, vec![77], 32, 512, 0.3),
        (513, vec![48], 0, 8, 12.0),
        (0, vec![130], 0, 5, 1e-3),
        (0, vec![300], 256, 5, 0.0),
        (2101, vec![1, 16, 17, 3, 40, 4, 5], 0, 512, 0.3),
        (30, vec![2, 2, 60, 9], 0, 8, 0.3),
    ] {
        let c = Index::new(pos0, &lens, size);
        let cnt = lens.iter().sum::<usize>() - q_off;
        let old = c.check(&c.run(&g, top, q_off, cnt, None), top, q_off, cnt);
        let one = c.run(&g, top, q_off, cnt, Some(1));
        let e = c.check(&one, top, q_off, cnt);
        // However many threadgroups share the blocks, the scores are the same.
        for gy in [2, 3, 40] {
            assert!(c.run(&g, top, q_off, cnt, Some(gy)).iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()), "{gy} runs of blocks");
        }
        eprintln!("index pos={pos0} {lens:?} from {q_off}: error/bound {e:.3} (old kernel {old:.3})");
        failed |= !(e <= 1.0);
    }
    assert!(!failed, "over the bound");
}

/// `cargo test --release ... index_speed -- --ignored --nocapture`: a layer of Qwen4-35B-A3B, in turns.
#[test]
#[ignore]
fn index_speed() {
    let Some(g) = gpu() else { return };
    for (pos0, n) in [(32768usize, 4096usize), (32768, 8), (4096, 512)] {
        let c = Index::new(pos0, &[n], 0.3);
        let bits = |v: &[f16]| buf(&g, &v.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let (q, pool, fr, out) = (bits(&c.q), bits(&c.pool), buf(&g, &c.frame), g.alloc((n * (c.max_pool + 1) * 2) as u64).unwrap());
        let pc = PcQ4QsaIdx { layer: 1, max_pool: c.max_pool as u32, q_off: 0, q_cnt: n as u32, top_blk: 512, scale: 0.0883883 };
        let old = pipe_q4_qsa_idx(&g, 0, &q, &pool, &out, &out, &fr).unwrap();
        let new = pipe_q4_qsa_idx_nax(&g, &q, &pool, &out, &fr).unwrap();
        let push = bytemuck::bytes_of(&pc);
        let mut items = vec![("old".to_string(), Item::Dispatch2(&old, push, n.div_ceil(32) as u32, c.max_pool.div_ceil(32) as u32, true))];
        for gy in [1, 2, 4, 8, 16, 32, 64] { items.push((format!("new, {gy} runs"), Item::Dispatch2(&new, push, n.div_ceil(16) as u32, gy, true))); }
        let mut ms = vec![vec![]; items.len()];
        for _ in 0..7 { for (v, (_, i)) in ms.iter_mut().zip(&items) { v.push(g.run_items(std::slice::from_ref(i), if n > 1000 { 3 } else { 30 }).unwrap() * 1e3); } }
        for (v, (name, _)) in ms.iter_mut().zip(&items) {
            v.sort_by(f64::total_cmp);
            eprintln!("index at {pos0}, {n} tokens, {name}: {:.3} ms ({:.3} to {:.3})", v[3], v[0], v[6]);
        }
    }
}

#[test]
fn int8_lane_layouts_probe() {
    let Some(g) = gpu() else { return };
    let got = probe_qsa_nax_int8_layouts(&g).unwrap();
    let sections = [
        ("SCORE.k", 0, 16),
        ("SCORE.s", 16, 16),
        ("OUTPUT.w", 32, 32),
        ("OUTPUT.v", 64, 32),
        ("OUTPUT.o", 96, 32),
        ("MOE32.a", 128, 32),
        ("MOE32.b", 160, 32),
        ("MOE32.d", 192, 32),
    ];
    for &(name, off, cnt) in &sections {
        for lane in [0usize, 1, 2, 8, 16] {
            let vals: Vec<String> = (0..cnt).map(|e| {
                let w = got[lane * 224 + off + e];
                if w == 0xFFFFFFFF { "-".into() } else { format!("({},{})", w & 0xFF, w >> 8) }
            }).collect();
            eprintln!("{name:9} lane {lane:2}: {}", vals.join(" "));
        }
    }
    // Verify deterministic formula across all 32 lanes!
    for lane in 0..32usize {
        let (x, y) = ((lane >> 3 & 1) * 8 + (lane & 1) * 4, (lane >> 4 & 1) * 4 + (lane >> 1 & 3));
        let word = |low: usize, high: usize| (low | (high << 8)) as u32;
        let g = &got[lane * 224..];
        assert!((0..16).all(|e| g[e] == word(e / 8 * 16 + x + e % 4, y + e / 4 % 2 * 8)), "SCORE.k mismatch lane {lane}");
        assert!((0..16).all(|e| g[16 + e] == word(x + e % 4, y + e / 4 * 8)), "SCORE.s mismatch lane {lane}");
        assert!((0..32).all(|e| g[64 + e] == word(e / 8 % 2 * 16 + x + e % 4, y + (e / 16 * 2 + e / 4 % 2) * 8)), "OUTPUT.v mismatch lane {lane}");
    }
    assert!(qsa_nax_int8_ok(&g), "qsa_nax_int8_ok returned false");
}

fn cosine_and_rel_rms(a: &[f32], b: &[f32]) -> (f64, f64, f32) {
    let (mut dot, mut na, mut nb, mut mse, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite(), "non-finite output");
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
        let d = (x - y) as f64;
        mse += d * d;
        max_abs = max_abs.max((x - y).abs());
    }
    let cos = if na == 0.0 && nb == 0.0 { 1.0 } else { dot / (na.sqrt() * nb.sqrt()).max(1e-30) };
    let rel_rms = if nb == 0.0 { mse.sqrt() } else { (mse / nb).sqrt() };
    (cos, rel_rms, max_abs)
}

#[test]
fn qsa_idx_topk_and_union_exact_parity() {
    let Some(g) = gpu() else { return };
    let top_blk = 512usize;
    let max_pool = 10240usize;
    let sc_stride2 = (max_pool + 1) / 2;
    let n = 13usize; // exercises partial last group (13 = 3*4 + 1)
    let pos0 = 36000usize; // n_pool = 9000..9003 (both even and odd!)
    let mut scores_u16 = vec![0u16; n * sc_stride2 * 2];
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u32 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 16) as u32
    };
    for q in 0..n {
        let n_pool = (pos0 + q + 1) >> 2;
        for b in 0..n_pool {
            let v: u16 = match q {
                // Case 0: all zeros / negative (forces piv_hi == 0 and tie_tot > 512 fallback!)
                0 => if b % 3 == 0 { 0x8000 } else { 0x0000 },
                // Case 1: >600 exact ties at a single positive FP16 score (forces tie_tot > 512 fallback!)
                1 => if b % 12 == 0 { 0x4200 } else if b < 100 { 0x4500 } else { 0x3800 },
                // Case 2: ~100 ties inside the 8-ULP piv_hi bucket (tests in-TG tie resolution!)
                2 => if b < 450 { 0x4800 + (b as u16 % 40) } else if b < 650 { 0x4400 + (b as u16 & 7) } else { 0x3000 },
                // General random positive + occasional negative/zero FP16 scores
                _ => {
                    let r = next_u32();
                    if r % 11 == 0 { 0x8000 | ((r & 0x3FFF) as u16) }
                    else if r % 7 == 0 { 0 }
                    else { (0x2000 + (r % 0x3800)) as u16 }
                }
            };
            scores_u16[q * sc_stride2 * 2 + b] = v;
        }
    }
    let scores_u32: Vec<u32> = scores_u16.chunks_exact(2).map(|c| (c[0] as u32) | ((c[1] as u32) << 16)).collect();
    let b_dummy = buf(&g, &[0u32; 64]);
    let b_sc = buf(&g, &scores_u32);
    let b_sel = buf(&g, &vec![0xDEAD_BEEFu32; n * top_blk]);
    let n_grp = n.div_ceil(4);
    let b_u2 = buf(&g, &vec![0xDEAD_BEEFu32; n_grp * LIST]);
    let b_u3 = buf(&g, &vec![0xDEAD_BEEFu32; n_grp * LIST]);
    let b_fr = buf(&g, &[pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0]);

    let p_top = pipe_q4_qsa_idx(&g, 1, &b_dummy, &b_dummy, &b_sc, &b_sel, &b_fr).unwrap();
    let p_u2  = pipe_q4_qsa_idx(&g, 2, &b_dummy, &b_dummy, &b_u2, &b_sel, &b_fr).unwrap();
    let p_u3  = pipe_q4_qsa_idx(&g, 3, &b_dummy, &b_dummy, &b_u3, &b_sel, &b_fr).unwrap();
    let pc = PcQ4QsaIdx { layer: 0, max_pool: max_pool as u32, q_off: 0, q_cnt: n as u32, top_blk: top_blk as u32, scale: 1.0 };
    let push = bytemuck::bytes_of(&pc);
    g.run_items(&[
        Item::Dispatch3(&p_top, push, n as u32, 1, 1, false),
        Item::Dispatch3(&p_u2, push, n_grp as u32, 1, 1, true),
        Item::Dispatch3(&p_u3, push, n_grp as u32, 1, 1, false),
    ], 1).unwrap();

    // 1. Verify top-512 selected set matches exact CPU oracle for every single query!
    let sel_gpu: Vec<u32> = read(&g, &b_sel, n * top_blk);
    for q in 0..n {
        let n_pool = (pos0 + q + 1) >> 2;
        let mut pairs: Vec<(u16, u32)> = (0..n_pool).map(|b| {
            let raw = scores_u16[q * sc_stride2 * 2 + b];
            let eff = if (raw & 0x8000) != 0 { 0u16 } else { raw };
            (eff, b as u32)
        }).collect();
        // Descending score, ascending block index on ties
        pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp: Vec<u32> = pairs.iter().take(top_blk).map(|x| x.1).collect();
        exp.sort_unstable();
        let mut got: Vec<u32> = sel_gpu[q * top_blk..(q + 1) * top_blk].to_vec();
        got.sort_unstable();
        assert_eq!(got, exp, "qsa_idx_topk mismatch on query {q} (n_pool={n_pool})");
    }

    // 2. Verify OP 3 (bitmap union) is 100% BIT-EXACT with OP 2 (bitonic sort union)!
    let u2: Vec<u32> = read(&g, &b_u2, n_grp * LIST);
    let u3: Vec<u32> = read(&g, &b_u3, n_grp * LIST);
    for grp in 0..n_grp {
        let c2 = u2[grp * LIST] as usize;
        let c3 = u3[grp * LIST] as usize;
        assert_eq!(c3, c2, "union count mismatch on group {grp}");
        assert_eq!(
            &u3[grp * LIST + 1..grp * LIST + 1 + c3],
            &u2[grp * LIST + 1..grp * LIST + 1 + c2],
            "union entries mismatch on group {grp}"
        );
    }

    // 3. Also verify segmented mode (n_segs = 3) for OP 1 and OP 3 vs OP 2!
    let lens = [5usize, 1, 7];
    let tot: usize = lens.iter().sum();
    let mut fr_seg = vec![pos0 as u32, 0, 1, (tot as u32) | 0x4000_0000, 0, lens.len() as u32, 8, 0];
    let (mut off, mut gbase) = (0u32, 0u32);
    for &l in &lens {
        fr_seg.extend([off, l as u32, 0, gbase]);
        off += l as u32;
        gbase += l.div_ceil(4) as u32;
    }
    let max_l = *lens.iter().max().unwrap() as u32;
    let max_g = lens.iter().map(|l| l.div_ceil(4)).max().unwrap() as u32;
    let b_fr_seg = buf(&g, &fr_seg);
    let b_sel_s = buf(&g, &vec![0xDEAD_BEEFu32; tot * top_blk]);
    let b_u2_s = buf(&g, &vec![0xDEAD_BEEFu32; gbase as usize * LIST]);
    let b_u3_s = buf(&g, &vec![0xDEAD_BEEFu32; gbase as usize * LIST]);
    let p_top_s = pipe_q4_qsa_idx(&g, 1, &b_dummy, &b_dummy, &b_sc, &b_sel_s, &b_fr_seg).unwrap();
    let p_u2_s  = pipe_q4_qsa_idx(&g, 2, &b_dummy, &b_dummy, &b_u2_s, &b_sel_s, &b_fr_seg).unwrap();
    let p_u3_s  = pipe_q4_qsa_idx(&g, 3, &b_dummy, &b_dummy, &b_u3_s, &b_sel_s, &b_fr_seg).unwrap();
    let pc_s = PcQ4QsaIdx { layer: 0, max_pool: max_pool as u32, q_off: 0, q_cnt: max_l, top_blk: top_blk as u32, scale: 1.0 };
    let push_s = bytemuck::bytes_of(&pc_s);
    g.run_items(&[
        Item::Dispatch3(&p_top_s, push_s, max_l, 1, lens.len() as u32, false),
        Item::Dispatch3(&p_u2_s, push_s, max_g, 1, lens.len() as u32, true),
        Item::Dispatch3(&p_u3_s, push_s, max_g, 1, lens.len() as u32, false),
    ], 1).unwrap();
    let u2_s: Vec<u32> = read(&g, &b_u2_s, gbase as usize * LIST);
    let u3_s: Vec<u32> = read(&g, &b_u3_s, gbase as usize * LIST);
    for grp in 0..gbase as usize {
        let c2 = u2_s[grp * LIST] as usize;
        let c3 = u3_s[grp * LIST] as usize;
        assert_eq!(c3, c2, "seg union count mismatch on group {grp}");
        assert_eq!(
            &u3_s[grp * LIST + 1..grp * LIST + 1 + c3],
            &u2_s[grp * LIST + 1..grp * LIST + 1 + c2],
            "seg union entries mismatch on group {grp}"
        );
    }
}

#[test]
#[ignore]
fn qsa_idx_speed() {
    let Some(g) = gpu() else { return };
    let n = 4096usize;
    let pos0 = 32768usize;
    let max_pool = 10240usize;
    let top_blk = 512usize;
    let sc_stride2 = (max_pool + 1) / 2;
    let b_dummy = buf(&g, &[0u32; 64]);
    let mut sc_init = vec![0u32; n * sc_stride2];
    for (i, w) in sc_init.iter_mut().enumerate() {
        let lo = (0x3000 + ((i.wrapping_mul(2654435761)) & 0x1FFF)) as u32;
        let hi = (0x3000 + (((i + 7).wrapping_mul(2246822519)) & 0x1FFF)) as u32;
        *w = lo | (hi << 16);
    }
    let b_sc = buf(&g, &sc_init);
    let b_sel = g.alloc((n * top_blk * 4) as u64).unwrap();
    let n_grp = n.div_ceil(4);
    let b_u = g.alloc((n_grp * LIST * 4) as u64).unwrap();
    let b_fr = buf(&g, &[pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0]);
    let p_top = pipe_q4_qsa_idx(&g, 1, &b_dummy, &b_dummy, &b_sc, &b_sel, &b_fr).unwrap();
    let p_u2  = pipe_q4_qsa_idx(&g, 2, &b_dummy, &b_dummy, &b_u, &b_sel, &b_fr).unwrap();
    let p_u3  = pipe_q4_qsa_idx(&g, 3, &b_dummy, &b_dummy, &b_u, &b_sel, &b_fr).unwrap();
    let pc = PcQ4QsaIdx { layer: 0, max_pool: max_pool as u32, q_off: 0, q_cnt: n as u32, top_blk: top_blk as u32, scale: 1.0 };
    let push = bytemuck::bytes_of(&pc);
    let i_top = [Item::Dispatch3(&p_top, push, n as u32, 1, 1, false)];
    let i_u2  = [Item::Dispatch3(&p_u2, push, n_grp as u32, 1, 1, false)];
    let i_u3  = [Item::Dispatch3(&p_u3, push, n_grp as u32, 1, 1, false)];
    let _ = g.run_items(&i_top, 1).unwrap();
    let _ = g.run_items(&i_u2, 1).unwrap();
    let _ = g.run_items(&i_u3, 1).unwrap();
    let (mut vt, mut v2, mut v3) = (vec![], vec![], vec![]);
    for _ in 0..5 {
        vt.push(g.run_items(&i_top, 5).unwrap() * 1e3);
        v2.push(g.run_items(&i_u2, 5).unwrap() * 1e3);
        v3.push(g.run_items(&i_u3, 5).unwrap() * 1e3);
    }
    vt.sort_by(f64::total_cmp);
    v2.sort_by(f64::total_cmp);
    v3.sort_by(f64::total_cmp);
    eprintln!("topk(2-pass 12b) : {:.3}ms (10L={:.1}ms)", vt[2], vt[2] * 10.0);
    eprintln!("union(bitonic)   : {:.3}ms (10L={:.1}ms)", v2[2], v2[2] * 10.0);
    eprintln!("union(bitmap)    : {:.3}ms (10L={:.1}ms) -> {:.2}x speedup (10L save={:.1}ms)", v3[2], v3[2] * 10.0, v2[2] / v3[2], (v2[2] - v3[2]) * 10.0);
}

#[test]
fn qsa_idx_i8_parity() {
    let Some(g) = gpu() else { return };
    assert!(qsa_nax_int8_ok(&g));
    let (n, pos0, max_pool, top_blk) = (73usize, 4096usize, 1088usize, 512usize);
    let stride = (max_pool + 1) / 2 * 2;
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let q_f16: Vec<u16> = (0..n * 4 * 128).map(|_| f16::from_f32(r.sym(1.0)).to_bits()).collect();
    let p_f16: Vec<u16> = (0..max_pool * 128).map(|_| f16::from_f32(r.sym(1.0)).to_bits()).collect();
    let b_q = buf(&g, &q_f16);
    let b_p = buf(&g, &p_f16);
    let b_fr = buf(&g, &[pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0]);
    let b_sc_fp16 = buf(&g, &vec![0u16; n * stride]);
    let b_sc_i8 = buf(&g, &vec![0u16; n * stride]);
    let k_pad = max_pool.next_multiple_of(32);
    let q_pad = n.next_multiple_of(16) * 4;
    let b_codes = g.alloc(((k_pad + q_pad) * 128) as u64).unwrap();
    let b_scales = g.alloc(((k_pad + q_pad) * 4) as u64).unwrap();

    let p_fp16 = pipe_q4_qsa_idx_nax(&g, &b_q, &b_p, &b_sc_fp16, &b_fr).unwrap();
    let [p_code, p_score] = pipe_q4_qsa_idx_i8_nax(&g, &b_q, &b_p, &b_codes, &b_scales, &b_sc_i8, &b_fr).unwrap();
    let pc = PcQ4QsaIdx { layer: 0, max_pool: max_pool as u32, q_off: 0, q_cnt: n as u32, top_blk: top_blk as u32, scale: 1.0 / (128.0f32).sqrt() };
    let push = bytemuck::bytes_of(&pc);
    let blocks = ((pos0 + n) / 4).min(max_pool) as u32;
    let code_entries = blocks.next_multiple_of(32) + q_pad as u32;
    g.run_items(&[
        Item::Dispatch3(&p_fp16, push, (n as u32).div_ceil(16), 4, 1, false),
        Item::Dispatch3(&p_code, push, code_entries.div_ceil(8), 1, 1, false),
        Item::Dispatch3(&p_score, push, (n as u32).div_ceil(64), 4, 1, true),
    ], 1).unwrap();

    let s_ref: Vec<u16> = read(&g, &b_sc_fp16, n * stride);
    let s_got: Vec<u16> = read(&g, &b_sc_i8, n * stride);
    let (mut dot, mut na, mut nb, mut mse) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for row in 0..n {
        let valid = ((pos0 + row + 1) / 4).min(max_pool);
        for b in 0..valid {
            let x = f16::from_bits(s_got[row * stride + b]).to_f32() as f64;
            let y = f16::from_bits(s_ref[row * stride + b]).to_f32() as f64;
            assert!(x.is_finite() && y.is_finite());
            dot += x * y; na += x * x; nb += y * y;
            let d = x - y; mse += d * d;
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    let rel = (mse / nb.max(1e-30)).sqrt();
    eprintln!("qsa_idx_i8_parity: cos={cos:.6} rel_rms={rel:.5}");
    assert!(cos > 0.999 && rel < 0.02, "INT8 idx score drift: cos={cos} rel={rel}");
}

#[test]
#[ignore]
fn qsa_idx_i8_speed() {
    let Some(g) = gpu() else { return };
    let (n, pos0, max_pool, top_blk) = (4096usize, 32768usize, 10240usize, 512usize);
    let stride = (max_pool + 1) / 2 * 2;
    let b_q = g.alloc((n * 4 * 128 * 2) as u64).unwrap();
    let b_p = g.alloc((max_pool * 128 * 2) as u64).unwrap();
    let b_fr = buf(&g, &[pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0]);
    let b_sc = g.alloc((n * stride * 2) as u64).unwrap();
    let k_pad = max_pool.next_multiple_of(32);
    let q_pad = n.next_multiple_of(16) * 4;
    let b_codes = g.alloc(((k_pad + q_pad) * 128) as u64).unwrap();
    let b_scales = g.alloc(((k_pad + q_pad) * 4) as u64).unwrap();

    let p_fp16 = pipe_q4_qsa_idx_nax(&g, &b_q, &b_p, &b_sc, &b_fr).unwrap();
    let [p_code, p_score] = pipe_q4_qsa_idx_i8_nax(&g, &b_q, &b_p, &b_codes, &b_scales, &b_sc, &b_fr).unwrap();
    let pc = PcQ4QsaIdx { layer: 0, max_pool: max_pool as u32, q_off: 0, q_cnt: n as u32, top_blk: top_blk as u32, scale: 1.0 / (128.0f32).sqrt() };
    let push = bytemuck::bytes_of(&pc);
    let blocks = ((pos0 + n) / 4).min(max_pool) as u32;
    let code_entries = blocks.next_multiple_of(32) + q_pad as u32;
    let i_fp16 = [Item::Dispatch3(&p_fp16, push, (n as u32).div_ceil(16), 4, 1, false)];
    let i_i8_4 = [
        Item::Dispatch3(&p_code, push, code_entries.div_ceil(8), 1, 1, false),
        Item::Dispatch3(&p_score, push, (n as u32).div_ceil(64), 4, 1, true),
    ];
    let i_i8_8 = [
        Item::Dispatch3(&p_code, push, code_entries.div_ceil(8), 1, 1, false),
        Item::Dispatch3(&p_score, push, (n as u32).div_ceil(64), 8, 1, true),
    ];
    let _ = g.run_items(&i_fp16, 1).unwrap();
    let _ = g.run_items(&i_i8_4, 1).unwrap();
    let _ = g.run_items(&i_i8_8, 1).unwrap();
    let (mut vf, mut v4, mut v8) = (vec![], vec![], vec![]);
    for _ in 0..5 {
        vf.push(g.run_items(&i_fp16, 3).unwrap() * 1e3);
        v4.push(g.run_items(&i_i8_4, 3).unwrap() * 1e3);
        v8.push(g.run_items(&i_i8_8, 3).unwrap() * 1e3);
    }
    vf.sort_by(f64::total_cmp);
    v4.sort_by(f64::total_cmp);
    v8.sort_by(f64::total_cmp);
    eprintln!(
        "idx_score @ 32K (n=4096): FP16={:.3}ms (10L={:.1}ms) | INT8_gy4={:.3}ms (10L={:.1}ms) | INT8_gy8={:.3}ms (10L={:.1}ms) -> {:.2}x (10L save={:.1}ms)",
        vf[2], vf[2] * 10.0, v4[2], v4[2] * 10.0, v8[2], v8[2] * 10.0, vf[2] / v4[2].min(v8[2]), (vf[2] - v4[2].min(v8[2])) * 10.0
    );
}

#[test]
fn u8_lane_layouts_probe() {
    let Some(g) = gpu() else { return };
    let v = probe_qsa_u8_layouts(&g).unwrap();
    for lane in [0usize, 1, 2, 8, 16] {
        let b = lane * 224;
        let fmt = |s: usize, n: usize| -> String {
            (0..n).map(|i| {
                let w = v[b + s + i];
                if w == 0xFFFF_FFFF { "-".to_string() } else { format!("({},{})", w & 0xFF, w >> 8) }
            }).collect::<Vec<_>>().join(" ")
        };
        eprintln!("lane {lane:2} k(16): {}", fmt(0, 16));
        eprintln!("lane {lane:2} s(16): {}", fmt(16, 16));
        eprintln!("lane {lane:2} v(64): {}", fmt(32, 64));
        eprintln!("lane {lane:2} o(32): {}", fmt(96, 32));
    }
    // Verify exact formulas across all 32 lanes!
    for lane in 0..32usize {
        let x = ((lane >> 3) & 1) * 8 + (lane & 1) * 4;
        let y = ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3);
        let b = lane * 224;
        // k (32,16,32 transB=false): right [K=32, N=16] -> col=x+i (tok), row=y+8*k (dim)
        for k_i in 0..4 {
            for i in 0..4 {
                let w = v[b + k_i * 4 + i];
                assert_eq!((w & 0xFF, w >> 8), ((x + i) as u32, (y + 8 * k_i) as u32), "k mismatch lane={lane} k_i={k_i} i={i}");
            }
        }
        // s (32,16): col=x+i, row=y+8*r
        for r in 0..4 {
            for i in 0..4 {
                let w = v[b + 16 + r * 4 + i];
                assert_eq!((w & 0xFF, w >> 8), ((x + i) as u32, (y + 8 * r) as u32), "s mismatch lane={lane} r={r} i={i}");
            }
        }
        // v (32,32,64 transB=true): right [N=32, K=64] -> col=16*t+x+i (tok), row=y+8*k (dim)
        for t in 0..4 {
            for k_i in 0..4 {
                for i in 0..4 {
                    let w = v[b + 32 + t * 16 + k_i * 4 + i];
                    assert_eq!((w & 0xFF, w >> 8), ((16 * t + x + i) as u32, (y + 8 * k_i) as u32), "v mismatch lane={lane} t={t} k_i={k_i} i={i}");
                }
            }
        }
        // o (32,32): e = 16*(r/2) + 8*t + 4*(r%2) + i -> col=16*t+x+i, row=y+8*r
        for r in 0..4 {
            for t in 0..2 {
                for i in 0..4 {
                    let e = 16 * (r / 2) + 8 * t + 4 * (r % 2) + i;
                    let w = v[b + 96 + e];
                    assert_eq!((w & 0xFF, w >> 8), ((16 * t + x + i) as u32, (y + 8 * r) as u32), "o mismatch lane={lane} t={t} r={r} i={i}");
                }
            }
        }
    }
}

#[test]
fn qsa_1scale_parity() {
    let Some(g) = gpu() else { return };
    assert!(qsa_nax_int8_ok(&g));
    for (label, pos0, n, dense, kind) in [
        ("dense_1", 0usize, 1usize, true, Kind::Plain),
        ("dense_33", 0, 33, true, Kind::Plain),
        ("dense_130_19", 130, 19, true, Kind::Plain),
        ("sparse_2100_17", 2100, 17, false, Kind::Plain),
        ("sparse_2200_37", 2200, 37, false, Kind::Plain),
        ("sparse_2200_12_rising", 2200, 12, false, Kind::Rising),
    ] {
        let hist = history(kind, pos0, pos0 + n);
        let seed = 0xABCD_1234 + pos0 as u64 + n as u64;
        let c = if dense { Case::dense(kind, &hist, n, seed) } else { Case::new(kind, &hist, n, 200, seed) };
        let ctx = pos0 + n + 8;
        let row = 272usize;
        let mut kv = Vec::with_capacity(ctx * 4 * row);
        for p in 0..ctx {
            if p < pos0 + n {
                for h in c.row(p).chunks(HD) { encode(h, true, &mut kv); }
            } else {
                kv.resize(kv.len() + 4 * row, 0x7E);
            }
        }
        let g4 = n.div_ceil(4);
        let mut lists = vec![0xFFFF_FFFFu32; g4 * LIST];
        for (gi, l) in c.lists.iter().enumerate() {
            lists[gi * LIST] = l.len() as u32;
            lists[gi * LIST + 1..][..l.len()].copy_from_slice(l);
        }
        let frame = vec![pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0];
        let (b_q, b_g, b_kv, b_l, b_f) = (buf(&g, &c.q), buf(&g, &c.gate), buf(&g, &kv), buf(&g, &lists), buf(&g, &frame));
        let staged = g.alloc(qsa_nax_scratch(NKV, g4)).unwrap();
        let n_blks = (pos0 + n).div_ceil(4);
        let kv1 = g.alloc((NKV * n_blks * 2080) as u64).unwrap();
        let out_ref = g.alloc((n * NH * HD * 2) as u64).unwrap();
        let out_got = g.alloc((n * NH * HD * 2) as u64).unwrap();
        let pc = PcQ4QsaFaSparse { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, top_blk: 512, scale: 1.0 / 16.0 };
        let push = bytemuck::bytes_of(&pc);
        let [st, sp_ref, dn_ref] = pipe_q4_qsa_prefill_nax(&g, true, &b_q, &b_g, &b_kv, &out_ref, &b_f, &b_l, &staged).unwrap();
        let [repack, sp_1s, dn_1s] = pipe_q4_qsa_prefill_1scale_nax(&g, true, &kv1, &b_g, &b_kv, &out_got, &b_f, &b_l, &staged).unwrap();
        g.run_items(&[
            Item::Dispatch3(&st, push, g4 as u32, NKV as u32, 1, false),
            Item::Dispatch3(if dense { &dn_ref } else { &sp_ref }, push, g4 as u32, NKV as u32, 1, true),
            Item::Dispatch3(&repack, push, n_blks as u32, NKV as u32, 2, false),
            Item::Dispatch3(if dense { &dn_1s } else { &sp_1s }, push, g4 as u32, NKV as u32, 1, true),
        ], 1).unwrap();
        let words = n * NH * HD / 2;
        let to_f32 = |raw: Vec<u32>| raw.into_iter().flat_map(|w| [w as u16, (w >> 16) as u16]).map(|b| f16::from_bits(b).to_f32()).collect::<Vec<_>>();
        let r = to_f32(read::<u32>(&g, &out_ref, words));
        let v = to_f32(read::<u32>(&g, &out_got, words));
        let (cos, rel, max_abs) = cosine_and_rel_rms(&v, &r);
        eprintln!("qsa_1scale {label:22}: cos={cos:.6} rel_rms={rel:.5} max_abs={max_abs:.5}");
        if matches!(kind, Kind::Rising) {
            assert!(cos > 0.995 && rel < 0.10, "qsa_1scale rising parity failed on {label}: cos={cos} rel={rel}");
        } else {
            assert!(cos > 0.9995 && rel < 0.015, "qsa_1scale parity failed on {label}: cos={cos} rel={rel}");
        }
    }
}

#[test]
#[ignore]
fn qsa_1scale_speed() {
    let Some(g) = gpu() else { return };
    for (label, pos0, n, l4, dense) in [
        ("dense_4096_pos0", 0usize, 4096usize, 0usize, true),
        ("sparse_4096_L900", 32768usize, 4096usize, 900usize, false),
        ("sparse_4096_L1280", 32768usize, 4096usize, 1280usize, false),
    ] {
        let ctx = pos0 + n;
        let g4 = n.div_ceil(4);
        let n_blks = ctx.div_ceil(4);
        let kv = g.alloc((ctx * 2 * NKV * 272) as u64).unwrap();
        let kv1 = g.alloc((NKV * n_blks * 2080) as u64).unwrap();
        let q = g.alloc((n * NH * HD * 4) as u64).unwrap();
        let gate = g.alloc((n * NH * HD * 4) as u64).unwrap();
        let out = g.alloc((n * NH * HD * 2) as u64).unwrap();
        let staged = g.alloc(qsa_nax_scratch(NKV, g4)).unwrap();
        let frame = buf(&g, &[pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0]);
        let mut lv4 = vec![0u32; g4 * LIST];
        if !dense {
            let s4 = (pos0 / 4) / l4.max(1);
            for grp in 0..g4 {
                lv4[grp * LIST] = l4 as u32;
                for i in 0..l4 { lv4[grp * LIST + 1 + i] = (((i * s4.max(1)) as u32) << 4) | 0xF; }
            }
        }
        let bl4 = buf(&g, &lv4);
        let pc = PcQ4QsaFaSparse { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, top_blk: 512, scale: 1.0 / 16.0 };
        let push = bytemuck::bytes_of(&pc);
        let [st, sp_fp16, dn_fp16] = pipe_q4_qsa_prefill_nax(&g, true, &q, &gate, &kv, &out, &frame, &bl4, &staged).unwrap();
        let [repack, sp_1s, dn_1s] = pipe_q4_qsa_prefill_1scale_nax(&g, true, &kv1, &gate, &kv, &out, &frame, &bl4, &staged).unwrap();
        let fa_fp16 = if dense { &dn_fp16 } else { &sp_fp16 };
        let fa_1s = if dense { &dn_1s } else { &sp_1s };
        let it_fp16 = [Item::Dispatch3(&st, push, g4 as u32, NKV as u32, 1, false), Item::Dispatch3(fa_fp16, push, g4 as u32, NKV as u32, 1, true)];
        let it_1s_2d = [
            Item::Dispatch3(&st, push, g4 as u32, NKV as u32, 1, false),
            Item::Dispatch3(&repack, push, n_blks as u32, NKV as u32, 2, false),
            Item::Dispatch3(fa_1s, push, g4 as u32, NKV as u32, 1, true),
        ];
        let it_1s_kv = [
            Item::Dispatch3(&st, push, g4 as u32, NKV as u32, 1, false),
            Item::Dispatch3(&repack, push, n_blks as u32, NKV as u32, 2, false),
            Item::Dispatch3(fa_1s, push, (g4 * NKV) as u32, 1, 1, true),
        ];
        let it_rep = [Item::Dispatch3(&repack, push, n_blks as u32, NKV as u32, 2, false)];
        let _ = g.run_items(&it_fp16, 1).unwrap();
        let _ = g.run_items(&it_1s_2d, 1).unwrap();
        let _ = g.run_items(&it_1s_kv, 1).unwrap();
        let (mut vf, mut v2, mut vk, mut vr) = (vec![], vec![], vec![], vec![]);
        for _ in 0..5 {
            vf.push(g.run_items(&it_fp16, 2).unwrap() * 1e3);
            v2.push(g.run_items(&it_1s_2d, 2).unwrap() * 1e3);
            vk.push(g.run_items(&it_1s_kv, 2).unwrap() * 1e3);
            vr.push(g.run_items(&it_rep, 2).unwrap() * 1e3);
        }
        vf.sort_by(f64::total_cmp); v2.sort_by(f64::total_cmp); vk.sort_by(f64::total_cmp); vr.sort_by(f64::total_cmp);
        let best = v2[2].min(vk[2]);
        eprintln!(
            "{label:20}: FP16={:.3}ms | 1S_2d={:.3}ms | 1S_kvh={:.3}ms (repack={:.3}ms) | speedup={:.2}x (10L save={:.1}ms)",
            vf[2], v2[2], vk[2], vr[2], vf[2] / best, (vf[2] - best) * 10.0
        );
    }
}

/// Probe: OP 3 atomic bitmap union must NEVER write OOB past `sh_bits[7168]` when `max_pool > 57344`
/// (e.g. `ctx = 262144`, `max_pool = 65536`), where `blk in 57344..limit_blk` otherwise clobbers TG variables.
#[test]
fn qsa_idx_bitmap_union_over_57344_no_oob() {
    let Some(g) = gpu() else { return };
    let top_blk = 512usize;
    let max_pool = 65536usize; // ctx = 262144
    let pos0 = 230_000usize;   // limit_blk = 57501 > 57344
    let n = 4usize;
    let mut sel = vec![0xFFFF_FFFFu32; n * top_blk];
    for r in 0..n {
        // 10 valid blocks strictly below 57344
        for k in 0..10 {
            sel[r * top_blk + k] = (k * 100 + r) as u32;
        }
        // Blocks in 57344..57500 (words 7168..7187 -> past sh_bits[7168], hitting sm_wcnt/sm_woff/sm_wr_tot!)
        for k in 0..24 {
            sel[r * top_blk + 10 + k] = 57344 + (k as u32) * 8;
        }
    }
    let b_dummy = buf(&g, &[0u32; 64]);
    let b_sel = buf(&g, &sel);
    let b_u3 = buf(&g, &vec![0xDEAD_BEEFu32; LIST]);
    let b_fr = buf(&g, &[pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0]);
    let p_u3 = pipe_q4_qsa_idx(&g, 3, &b_dummy, &b_dummy, &b_u3, &b_sel, &b_fr).unwrap();
    let pc = PcQ4QsaIdx { layer: 0, max_pool: max_pool as u32, q_off: 0, q_cnt: n as u32, top_blk: top_blk as u32, scale: 1.0 };
    g.run_items(&[Item::Dispatch3(&p_u3, bytemuck::bytes_of(&pc), 1, 1, 1, false)], 1).unwrap();
    let u3: Vec<u32> = read(&g, &b_u3, LIST);
    // Only the 40 distinct blocks < 57344 (10 per query) should be emitted, with zero TG corruption.
    assert_eq!(u3[0], 40, "bitmap union TG clobbered by blk >= 57344: got count {}", u3[0]);
    for k in 0..10u32 {
        for r in 0..4u32 {
            let idx = (k * 4 + r) as usize;
            assert_eq!(u3[1 + idx], ((k * 100 + r) << 4) | (1u32 << r), "entry {idx} corrupted");
        }
    }
}

/// Probe: `qsa_idx_topk` edge cases (NaN, +Inf, -Inf, -0.0h, odd `n_pool = top_blk + 1 = 513`, `n_pool == top_blk`),
/// `qsa_idx_i8` non-zero `q_off` sub-chunk & odd `max_pool`, and `qsa_1scale` mixed boundary + zero-V + 1D grid.
#[test]
fn qsa_idx_and_1scale_edge_cases() {
    let Some(g) = gpu() else { return };
    // 1. Top-k with NaN, +/-Inf, -0.0, n_pool = 512 and 513 (odd)
    {
        let top_blk = 512usize;
        let max_pool = 520usize;
        let sc_stride2 = (max_pool + 1) / 2;
        let pos0 = 2047usize; // q=0 -> n_pool=512, q=1..3 -> n_pool=512, q=4 -> n_pool=513 (odd!)
        let n = 5usize;
        let mut scores_u16 = vec![0u16; n * sc_stride2 * 2];
        for q in 0..n {
            let n_pool = (pos0 + q + 1) >> 2;
            for b in 0..n_pool {
                scores_u16[q * sc_stride2 * 2 + b] = match b % 7 {
                    0 => 0x7E00, // +NaN
                    1 => 0xFE00, // -NaN (treated as 0)
                    2 => 0x7C00, // +Inf
                    3 => 0xFC00, // -Inf (treated as 0)
                    4 => 0x8000, // -0.0 (treated as 0)
                    5 => 0x3C00, // +1.0
                    _ => 0x0001, // smallest positive subnormal
                };
            }
        }
        let scores_u32: Vec<u32> = scores_u16.chunks_exact(2).map(|c| (c[0] as u32) | ((c[1] as u32) << 16)).collect();
        let b_dummy = buf(&g, &[0u32; 64]);
        let b_sc = buf(&g, &scores_u32);
        let b_sel = buf(&g, &vec![0xDEAD_BEEFu32; n * top_blk]);
        let b_fr = buf(&g, &[pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0]);
        let p_top = pipe_q4_qsa_idx(&g, 1, &b_dummy, &b_dummy, &b_sc, &b_sel, &b_fr).unwrap();
        let pc = PcQ4QsaIdx { layer: 0, max_pool: max_pool as u32, q_off: 0, q_cnt: n as u32, top_blk: top_blk as u32, scale: 1.0 };
        g.run_items(&[Item::Dispatch3(&p_top, bytemuck::bytes_of(&pc), n as u32, 1, 1, false)], 1).unwrap();
        let sel_gpu: Vec<u32> = read(&g, &b_sel, n * top_blk);
        for q in 0..n {
            let n_pool = (pos0 + q + 1) >> 2;
            let mut pairs: Vec<(u16, u32)> = (0..n_pool).map(|b| {
                let raw = scores_u16[q * sc_stride2 * 2 + b];
                (if (raw & 0x8000) != 0 { 0u16 } else { raw }, b as u32)
            }).collect();
            pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut exp: Vec<u32> = pairs.iter().take(top_blk).map(|x| x.1).collect();
            exp.sort_unstable();
            let mut got: Vec<u32> = sel_gpu[q * top_blk..(q + 1) * top_blk].to_vec();
            got.sort_unstable();
            assert_eq!(got, exp, "topk special-value mismatch on q={q} n_pool={n_pool}");
        }
    }

    // 2. INT8 indexer with non-zero q_off=32 and odd max_pool=1089 + cached-grid replay at pos0=2052 (recorded at 2049)
    {
        let (n, pos0, max_pool, top_blk) = (512usize, 2052usize, 1089usize, 512usize);
        let stride = (max_pool + 1) / 2 * 2;
        let mut r = Rng(0x5555_AAAA);
        let q_f16: Vec<u16> = (0..n * 4 * 128).map(|_| f16::from_f32(r.sym(1.0)).to_bits()).collect();
        let p_f16: Vec<u16> = (0..max_pool * 128).map(|_| f16::from_f32(r.sym(1.0)).to_bits()).collect();
        let b_q = buf(&g, &q_f16);
        let b_p = buf(&g, &p_f16);
        let b_fr = buf(&g, &[pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0]);
        let b_sc_fp16 = buf(&g, &vec![0u16; n * stride]);
        let b_sc_i8 = buf(&g, &vec![0u16; n * stride]);
        let k_pad = max_pool.next_multiple_of(32);
        let q_pad = n.next_multiple_of(16) * 4;
        // Pre-fill codes/scales with poison to catch any unencoded query rows!
        let b_codes = buf(&g, &vec![0x7Fu8; (k_pad + q_pad) * 128]);
        let b_scales = buf(&g, &vec![999.0f32; k_pad + q_pad]);

        let p_fp16 = pipe_q4_qsa_idx_nax(&g, &b_q, &b_p, &b_sc_fp16, &b_fr).unwrap();
        let [p_code, p_score] = pipe_q4_qsa_idx_i8_nax(&g, &b_q, &b_p, &b_codes, &b_scales, &b_sc_i8, &b_fr).unwrap();
        let pc_all = PcQ4QsaIdx { layer: 0, max_pool: max_pool as u32, q_off: 0, q_cnt: n as u32, top_blk: top_blk as u32, scale: 1.0 / (128.0f32).sqrt() };
        // Grid computed with ceil `(pos0_rec + n + 3) / 4` at pos0_rec = 2049 (same sparse_key bucket as 2052!)
        let blocks_ceil = ((2049u32 + n as u32 + 3) / 4).min(max_pool as u32);
        let code_entries = blocks_ceil.next_multiple_of(32) + q_pad as u32;
        // Score in two sub-chunks (q_off=0, q_cnt=256 and q_off=256, q_cnt=256)
        let pc_sub0 = PcQ4QsaIdx { q_off: 0, q_cnt: 256, ..pc_all };
        let pc_sub1 = PcQ4QsaIdx { q_off: 256, q_cnt: 256, ..pc_all };
        g.run_items(&[
            Item::Dispatch3(&p_fp16, bytemuck::bytes_of(&pc_all), (n as u32).div_ceil(16), 4, 1, false),
            Item::Dispatch3(&p_code, bytemuck::bytes_of(&pc_all), code_entries.div_ceil(8), 1, 1, false),
            Item::Dispatch3(&p_score, bytemuck::bytes_of(&pc_sub0), 256u32.div_ceil(64), 4, 1, true),
        ], 1).unwrap();
        let s_got_0: Vec<u16> = read(&g, &b_sc_i8, 256 * stride);
        g.run_items(&[
            Item::Dispatch3(&p_score, bytemuck::bytes_of(&pc_sub1), 256u32.div_ceil(64), 4, 1, false),
        ], 1).unwrap();
        let s_got_1: Vec<u16> = read(&g, &b_sc_i8, 256 * stride);
        let s_ref: Vec<u16> = read(&g, &b_sc_fp16, n * stride);
        let mut s_got = s_got_0;
        s_got.extend_from_slice(&s_got_1);
        let (mut dot, mut na, mut nb, mut mse) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for row in 0..n {
            let valid = ((pos0 + row + 1) / 4).min(max_pool);
            for b in 0..valid {
                let x = f16::from_bits(s_got[row * stride + b]).to_f32() as f64;
                let y = f16::from_bits(s_ref[row * stride + b]).to_f32() as f64;
                assert!(x.is_finite() && y.is_finite());
                dot += x * y; na += x * x; nb += y * y;
                mse += (x - y) * (x - y);
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        let rel = (mse / nb.max(1e-30)).sqrt();
        assert!(cos > 0.999 && rel < 0.02, "sub-chunked INT8 idx drift: cos={cos} rel={rel}");
    }

    // 3. 1-scale QSA: pos0=2050 mixed tail/pool boundary, all-zero V (Kind::Zero), and 1D kvh-major grid
    for (label, pos0, n, dense, kind) in [
        ("sparse_2050_4_mixed", 2050usize, 4usize, false, Kind::Plain),
        ("sparse_2100_9_zero", 2100, 9, false, Kind::Zero),
        ("dense_0_19_zero", 0, 19, true, Kind::Zero),
    ] {
        let hist = history(kind, pos0, pos0 + n);
        let seed = 0xBEEF + pos0 as u64 + n as u64;
        let c = if dense { Case::dense(kind, &hist, n, seed) } else { Case::new(kind, &hist, n, 200, seed) };
        let ctx = pos0 + n + 8;
        let row = 272usize;
        let mut kv = Vec::with_capacity(ctx * 4 * row);
        for p in 0..ctx {
            if p < pos0 + n {
                for h in c.row(p).chunks(HD) { encode(h, true, &mut kv); }
            } else {
                kv.resize(kv.len() + 4 * row, 0x7E);
            }
        }
        let g4 = n.div_ceil(4);
        let mut lists = vec![0xFFFF_FFFFu32; g4 * LIST];
        for (gi, l) in c.lists.iter().enumerate() {
            lists[gi * LIST] = l.len() as u32;
            lists[gi * LIST + 1..][..l.len()].copy_from_slice(l);
        }
        let frame = vec![pos0 as u32, 0, 1, n as u32, 0, 0, 0, 0];
        let (b_q, b_g, b_kv, b_l, b_f) = (buf(&g, &c.q), buf(&g, &c.gate), buf(&g, &kv), buf(&g, &lists), buf(&g, &frame));
        let staged = g.alloc(qsa_nax_scratch(NKV, g4)).unwrap();
        let n_blks = (pos0 + n).div_ceil(4);
        let kv1 = g.alloc((NKV * n_blks * 2080) as u64).unwrap();
        let out_ref = g.alloc((n * NH * HD * 2) as u64).unwrap();
        let out_1d = g.alloc((n * NH * HD * 2) as u64).unwrap();
        let pc = PcQ4QsaFaSparse { layer: 0, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: n as u32, top_blk: 512, scale: 1.0 / 16.0 };
        let push = bytemuck::bytes_of(&pc);
        let [st, sp_ref, dn_ref] = pipe_q4_qsa_prefill_nax(&g, true, &b_q, &b_g, &b_kv, &out_ref, &b_f, &b_l, &staged).unwrap();
        let [repack, sp_1s, dn_1s] = pipe_q4_qsa_prefill_1scale_nax(&g, true, &kv1, &b_g, &b_kv, &out_1d, &b_f, &b_l, &staged).unwrap();
        g.run_items(&[
            Item::Dispatch3(&st, push, g4 as u32, NKV as u32, 1, false),
            Item::Dispatch3(if dense { &dn_ref } else { &sp_ref }, push, g4 as u32, NKV as u32, 1, true),
            Item::Dispatch3(&repack, push, n_blks as u32, NKV as u32, 2, false),
            // Exercise 1D kvh-major grid `(g4 * NKV, 1, 1)` used in `qwen4_prefill.rs`!
            Item::Dispatch3(if dense { &dn_1s } else { &sp_1s }, push, (g4 * NKV) as u32, 1, 1, true),
        ], 1).unwrap();
        let words = n * NH * HD / 2;
        let to_f32 = |raw: Vec<u32>| raw.into_iter().flat_map(|w| [w as u16, (w >> 16) as u16]).map(|b| f16::from_bits(b).to_f32()).collect::<Vec<_>>();
        let r = to_f32(read::<u32>(&g, &out_ref, words));
        let v = to_f32(read::<u32>(&g, &out_1d, words));
        let (cos, rel, _) = cosine_and_rel_rms(&v, &r);
        assert!(cos > 0.9995 && rel < 0.015, "qsa_1scale 1D edge failed on {label}: cos={cos} rel={rel}");
    }
}
