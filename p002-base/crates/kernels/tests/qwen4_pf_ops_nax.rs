#![cfg(target_os = "macos")]
//! The M5+ prefill passes (`qwen4_pf_ops_nax.metal`) against their definition in f64. The operators they replace must
//! meet the same bounds on the same data, so old and new differ by at most two of them. Skips below M5.
//!
//! Bounds, with u = 2^-24 (half a unit in FP32's last place, relative):
//! - A sum of k FP32 terms, in any order, is off by at most k u times the sum of their magnitudes. Terms that are sums
//!   already count by their depth: `DEPTH` for the dot products over a threadgroup or simdgroup (a lane's 8 products, 32
//!   lanes, 16 simdgroups).
//! - The Metal specification allows its fast functions 4 ulp for exp, 2 for rsqrt, 16 for pow (an ulp is 2 u) and 2^-13
//!   for sin and cos up to pi. It promises nothing for larger angles; these GPUs keep to 2^-13 there as well.
//! - Storing in F16 rounds by half a unit in its last place, at least 2^-25.
//! What a pass reads back from its own output is taken from there, as it is exact.

use half::f16;
use kernels::qwen4::*;
use vk::{Buf, Gpu, Item, Pipe};

const U: f64 = 1.0 / (1u64 << 24) as f64;
const DEPTH: f64 = (8 + 32 + 16) as f64;
const EPS: f32 = 1e-6;
const GUARD: f32 = -77.0; // past the tokens of a run; nothing may write there

fn gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    Gpu::new().ok().filter(|g| g.has_nax())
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
    fn vec(&mut self, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|_| self.sym(a)).collect()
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
/// Rounded to F16, as F16 bits and as the values they hold.
fn halves(v: &[f32]) -> (Vec<u16>, Vec<f32>) {
    let h: Vec<f16> = v.iter().map(|&v| f16::from_f32(v)).collect();
    (h.iter().map(|h| h.to_bits()).collect(), h.iter().map(|h| h.to_f32()).collect())
}
fn read_f16(g: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
    read::<u16>(g, b, n).iter().map(|&v| f16::from_bits(v).to_f32()).collect()
}
fn guards(n: usize) -> Vec<u16> {
    vec![f16::from_f32(GUARD).to_bits(); n]
}
fn run(g: &Gpu, p: &Pipe, push: &[u8], grid: (usize, usize, usize)) {
    g.run_items(&[Item::Dispatch3(p, push, grid.0 as u32, grid.1 as u32, grid.2 as u32, false)], 1).unwrap();
}

#[track_caller]
fn close(got: f32, want: f64, bound: f64, at: impl Fn() -> String) {
    assert!((got as f64 - want).abs() <= bound, "{}: got {got}, want {want} +- {bound:.3e}", at());
}
/// `want` stored in F16, off by at most `err` before.
#[track_caller]
fn close_f16(got: f32, want: f64, err: f64, at: impl Fn() -> String) {
    let want = want.clamp(-65504.0, 65504.0);
    close(got, want, err + (want.abs() + err) / 2048.0 + 2f64.powi(-25), at);
}

const N: usize = 2048;
const HC: usize = 4;
const K: usize = 8;

/// The inputs of both halves of a layer for `rows` tokens.
struct Layer {
    rows: usize,
    streams: Vec<f32>,
    mixer: Vec<f32>,
    w_mixer: Vec<f32>,
    experts: Vec<f32>,
    shared: Vec<f32>,
    x: Vec<f32>,
    w: Vec<f32>,
    slots: Vec<u32>,
    gate: Vec<f32>,
    norms: [Vec<f32>; 2],
}

impl Layer {
    fn new(rows: usize) -> Layer {
        let mut r = Rng(rows as u64);
        // By token: ordinary values, large ones, nothing but zeros, zero streams, small ones.
        let scale = |tok: usize, by: [f32; 5]| by[tok % 5];
        let mut fill = |per_tok: usize, by: [f32; 5]| -> Vec<f32> { (0..rows).flat_map(|t| r.vec(per_tok, scale(t, by))).collect() };
        let streams = fill(HC * N, [3.0, 1e6, 0.0, 0.0, 1e-4]);
        let [mixer, shared, x] = [[2.0, 65504.0, 0.0, 1.0, 1e-4], [1.0, 65504.0, 0.0, 1.0, 1e-4], [1.0, 9.0, 0.0, 1.0, 1e-3]].map(|by| halves(&fill(N, by)).1);
        let (w_mixer, w) = (fill(HC, [2.0; 5]), fill(HC, [2.0; 5]));
        let by_token = halves(&fill(K * N, [0.5, 65504.0, 0.0, 0.5, 1e-4])).1;
        // Token t's k-th expert lies at a slot of its own.
        let mut slots: Vec<u32> = (0..(rows * K) as u32).collect();
        for i in (1..slots.len()).rev() {
            slots.swap(i, (r.bits() % (i as u64 + 1)) as usize);
        }
        let mut experts = vec![0.0; rows * K * N];
        for (i, &s) in slots.iter().enumerate() {
            experts[s as usize * N..][..N].copy_from_slice(&by_token[i * N..][..N]);
        }
        let mut norm = || (0..HC * N).map(|i| if i % 97 == 0 { r.sym(60000.0) } else { 1.0 + r.sym(0.9) }).collect();
        let norms = [norm(), norm()];
        let gate = r.vec(N, 0.2);
        Layer { rows, streams, mixer, w_mixer, experts, shared, x, w, slots, gate, norms }
    }

    /// The first `n` tokens through a layer: the feed-forward half's norms, the streams after both halves, the next norms.
    fn run(&self, g: &Gpu, n: usize, new: bool, fuse_next: bool) -> [Vec<f32>; 3] {
        let len = (n + 2).min(self.rows) * HC * N; // two tokens past the run, where there are
        let streams = buf(g, &self.streams[..len]);
        let [normed, next] = [buf(g, &guards(len)), buf(g, &guards(len))];
        let inv_off = n * HC;
        let mut inject = buf_of(&self.w[..inv_off]);
        inject.extend_from_slice(&self.slots[..n * K]);
        let (inject, w_mixer, gate) = (buf(g, &inject), buf(g, &self.w_mixer), buf(g, &self.gate));
        let norms = [buf(g, &self.norms[0]), buf(g, &self.norms[1])];
        let experts = buf(g, &halves(&self.experts).0);
        let input = |v: &[f32]| if new { buf(g, &halves(&v[..n * N]).0) } else { buf(g, &v[..n * N]) };
        let (mixer, shared, x) = (input(&self.mixer), input(&self.shared), input(&self.x));
        let first = if new {
            pipe_q4_pf_mixer_norm_nax(g, false, &streams, &mixer, &w_mixer, &norms[0], &normed)
        } else {
            pipe_q4_pf_op(g, PF_OP_HC_COMBINE_NORM_F16, &streams, &mixer, &w_mixer, &norms[0], &normed, &normed)
        }
        .unwrap();
        run(g, &first, &q4_op_push(PF_OP_HC_COMBINE_NORM_F16, N as u32, HC as u32, 0, 0, 0, EPS, 0.0), (if new { 1 } else { HC }, n, 1));
        let second = if new {
            pipe_q4_pf_moe_combine_nax(g, false, false, &[&experts, &shared, &x, &gate, &inject, &streams, &norms[1], &next, &mixer, &w_mixer])
        } else {
            pipe_q4_pf_op8(g, PF_OP_MOE_SHEXP_COMBINE, &experts, &shared, &x, &gate, &inject, &streams, &norms[1], &next)
        }
        .unwrap();
        run(g, &second, &q4_op_push(PF_OP_MOE_SHEXP_COMBINE, N as u32, K as u32, HC as u32, inv_off as u32, fuse_next as u32, EPS, 0.0), (1, n, 1));
        [read_f16(g, &normed, len), read(g, &streams, len), read_f16(g, &next, len)]
    }

    fn check(&self, n: usize, [normed, streams, next]: &[Vec<f32>; 3], fuse_next: bool, case: &str) {
        for tok in 0..n {
            let row = |v: &[f32], i: usize| v[tok * N + i] as f64;
            let at = |s: usize, i: usize| (tok * HC + s) * N + i;
            let (dot, dot_abs) = (0..N).fold((0.0, 0.0), |(d, a), i| {
                let p = row(&self.x, i) * self.gate[i] as f64;
                (d + p, a + p.abs())
            });
            let open = 1.0 / (1.0 + (-dot).exp());
            // exp's error and the rounding of the sum and the quotient, then the dot product's.
            let open_err = open * (8.0 + 2.0 + 2.0) * U + open * (1.0 - open) * DEPTH * U * dot_abs * 1.01;
            let sum: Vec<(f64, f64)> = (0..N)
                .map(|i| {
                    let own = row(&self.shared, i);
                    let (s, a) = (0..K).fold((own * open, (own * open).abs()), |(s, a), k| {
                        let v = self.experts[self.slots[tok * K + k] as usize * N + i] as f64;
                        (s + v, a + v.abs())
                    });
                    (s, a * (K + 1) as f64 * U + own.abs() * open_err)
                })
                .collect();
            for s in 0..HC {
                let (w_mixer, w) = (self.w_mixer[tok * HC + s] as f64, self.w[tok * HC + s] as f64);
                let mixed: Vec<f64> = (0..N).map(|i| self.streams[at(s, i)] as f64 + row(&self.mixer, i) * w_mixer).collect();
                for i in 0..N {
                    let ((sum, err), got) = (sum[i], streams[at(s, i)]);
                    let want = mixed[i] + sum * w;
                    close(got, want, (mixed[i].abs() + want.abs()) * U * 1.01 + err * w.abs(), || format!("{case}: stream {s} of token {tok} of {n}, value {i}"));
                }
                // The first norm's input is off by a rounding; the second's is what the streams hold.
                let stored: Vec<f64> = (0..N).map(|i| streams[at(s, i)] as f64).collect();
                for (v, norm, out, name, used) in [(&mixed, &self.norms[0], normed, "first", true), (&stored, &self.norms[1], next, "next", fuse_next)] {
                    if !used {
                        continue;
                    }
                    let scale = 1.0 / (v.iter().map(|v| v * v).sum::<f64>() / N as f64 + EPS as f64).sqrt();
                    for i in 0..N {
                        // Half the sum of squares' error, rsqrt's, two roundings and the input's own.
                        let want = v[i] * scale * norm[s * N + i] as f64;
                        close_f16(out[at(s, i)], want, want.abs() * (DEPTH / 2.0 + 4.0 + 3.0 + 2.0) * U, || format!("{case}: {name} norm {s} of token {tok} of {n}, value {i}"));
                    }
                }
            }
        }
        let end = n * HC * N;
        assert!(normed[end..].iter().all(|&v| v == GUARD), "{case}: norms past token {n}");
        assert_eq!(streams[end..], self.streams[end..streams.len()], "{case}: streams past token {n}");
        assert!(next[if fuse_next { end } else { 0 }..].iter().all(|&v| v == GUARD), "{case}: next norms past token {n}");
    }
}

fn buf_of(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn streams_and_norms_match_f64() {
    let Some(g) = gpu() else { return };
    let small = Layer::new(72);
    for n in 1..=70 {
        for fuse_next in [true, false] {
            small.check(n, &small.run(&g, n, true, fuse_next), fuse_next, "new");
        }
    }
    small.check(70, &small.run(&g, 70, false, true), true, "old");
    let large = Layer::new(4098);
    for n in [4095, 4096, 4097] {
        large.check(n, &large.run(&g, n, true, true), true, "new");
    }
    large.check(4096, &large.run(&g, 4096, false, true), true, "old");
}

const CH: usize = 8192;
const WIDE: usize = 12288;
const STATE: usize = 3 * CH * 2; // of two layers
const LAYER_AT: usize = 3 * CH; // the second's

/// [pos0, state slot, _, tokens and flags, position mode, segments, their table's place, _, positions, segments].
fn frame(pos0: usize, slot: u32, n: usize, flags: u32, segs: &[usize]) -> Vec<u32> {
    let mut f = vec![pos0 as u32, slot, 1, n as u32 | flags, 0, segs.len() as u32, 8 + 3 * n as u32, 0];
    f.resize(8 + 3 * n, 0);
    let (mut off, mut group) = (0, 0);
    for &len in segs {
        f.extend([off as u32, len as u32, 0, group as u32]);
        off += len;
        group += len.div_ceil(4);
    }
    if !segs.is_empty() {
        f[3] |= 0x4000_0000;
    }
    f
}

struct Conv {
    x: Vec<f32>,
    taps: Vec<f32>,
    state: Vec<f32>, // of two slots
}

impl Conv {
    fn new(rows: usize) -> Conv {
        let mut r = Rng(7 + rows as u64);
        let mut taps = r.vec(CH * 4, 1.5);
        taps[..64].fill(0.0);
        let x = (0..rows * WIDE).map(|i| match i / WIDE % 7 {
            2 => 0.0,
            4 => r.sym(65504.0),
            5 => r.sym(200.0),
            _ => r.sym(3.0),
        });
        let x = halves(&x.collect::<Vec<_>>()).1;
        Conv { x, taps, state: r.vec(2 * STATE, 3.0) }
    }

    /// Tokens `from .. from + n` in one call: (output, states).
    fn run(&self, g: &Gpu, from: usize, state: &[f32], n: usize, flags: u32, segs: &[usize], new: bool) -> (Vec<f32>, Vec<f32>) {
        let x = buf(g, &halves(&self.x[from * WIDE..(from + n) * WIDE]).0);
        let (taps, state, out, fr) = (buf(g, &self.taps), buf(g, state), buf(g, &guards((n + 1) * CH)), buf(g, &frame(0, 1, n, flags, segs)));
        let push = q4_op_push(PF_OP_GDN_CONV_SILU, CH as u32, LAYER_AT as u32, WIDE as u32, STATE as u32, 0, 0.0, 0.0);
        let longest = segs.iter().copied().max().unwrap_or(n);
        if new {
            let p = pipe_q4_pf_gdn_conv_nax(g, &x, &taps, &state, &out, &fr).unwrap();
            run(g, &p, &push, (CH.div_ceil(PF_CONV_NAX_CHANNELS as usize), longest.div_ceil(PF_CONV_NAX_TOKENS as usize), segs.len().max(1)));
        } else {
            let p = pipe_q4_pf_op(g, PF_OP_GDN_CONV_SILU, &x, &taps, &state, &out, &fr, &fr).unwrap();
            run(g, &p, &push, (CH / 256, 1, segs.len().max(1)));
        }
        (read_f16(g, &out, (n + 1) * CH), read(g, &state, 2 * STATE))
    }

    /// A run of `n` tokens from `from` on behind `state`, whose output is `out`: also the state it should leave.
    fn check(&self, from: usize, state: &[f32], n: usize, out: &[f32], case: &str) -> Vec<f32> {
        let own = STATE + LAYER_AT; // slot 1, layer 1
        let mut after = state.to_vec();
        for c in 0..CH {
            let at = |t: usize| if t < 3 { state[own + c * 3 + t] } else { self.x[(from + t - 3) * WIDE + c] };
            for t in 0..n {
                let (y, abs) = (0..4).fold((0.0, 0.0), |(y, a), i| {
                    let p = at(t + i) as f64 * self.taps[c * 4 + i] as f64;
                    (y + p, a + p.abs())
                });
                // SiLU's slope is below 1.1; exp's error, and the rounding of its sum and of the quotient (2.5 ulp).
                let want = y / (1.0 + (-y).exp());
                close_f16(out[t * CH + c], want, 1.1 * 5.0 * U * abs + want.abs() * (8.0 + 1.0 + 5.0) * U, || format!("{case}: channel {c} of token {t} of {n}"));
            }
            for i in 0..3 {
                after[own + c * 3 + i] = at(n + i);
            }
        }
        after
    }
}

#[test]
fn convolution_matches_f64() {
    let Some(g) = gpu() else { return };
    let small = Conv::new(80);
    for n in 1..=70 {
        let (out, state) = small.run(&g, 0, &small.state, n, 0, &[], true);
        let after = small.check(0, &small.state, n, &out, "new");
        assert!(state == after, "the state after {n} tokens");
        assert!(out[n * CH..].iter().all(|&v| v == GUARD), "output past token {n}");
        // The next chunk goes on where this one ended.
        if n % 9 < 4 {
            let (out, _) = small.run(&g, n, &state, 10, 0, &[], true);
            small.check(n, &state, 10, &out, "next chunk");
        }
    }
    let (out, state) = small.run(&g, 0, &small.state, 70, 0, &[], false);
    assert!(state == small.check(0, &small.state, 70, &out, "old"));
    let (_, state) = small.run(&g, 0, &small.state, 40, 0x2000_0000, &[], true);
    assert!(state == small.state, "a read-only chunk leaves the state");

    let large = Conv::new(4097);
    for (n, new) in [(4095, true), (4096, true), (4097, true), (4096, false)] {
        let (out, state) = large.run(&g, 0, &large.state, n, 0, &[], new);
        assert!(state == large.check(0, &large.state, n, &out, if new { "new" } else { "old" }), "the state after {n} tokens");
    }
}

#[test]
fn convolution_segments_match_their_own_runs() {
    let Some(g) = gpu() else { return };
    let c = Conv::new(80);
    let segs = [1, 33, 2, 5, 32, 3];
    let n = segs.iter().sum();
    let (out, state) = c.run(&g, 0, &c.state, n, 0, &segs, true);
    assert!(state == c.state, "segments leave the state");
    let mut from = 0;
    for len in segs {
        c.check(from, &c.state, len, &out[from * CH..], "segment");
        assert_eq!(out[from * CH..(from + len) * CH], c.run(&g, from, &c.state, len, 0, &[], true).0[..len * CH]);
        from += len;
    }
}

const HD: usize = 256;
const NH: usize = 16;
const NKV: usize = 2;
const ROPE_BASE: f32 = 1e7;
const KV_LAYER: usize = 1;

struct Qkv {
    q: Vec<f32>, // [token][head][queries, gates]
    k: Vec<f32>,
    v: Vec<f32>,
    norms: Vec<f32>,
}

/// Staged queries by list, gates by token, and the cache's bytes.
type Prepared = (Vec<f32>, Vec<f32>, Vec<u8>);

impl Qkv {
    fn new(rows: usize) -> Qkv {
        let mut r = Rng(70 + rows as u64);
        let mut fill = |per_tok: usize| {
            let v: Vec<f32> = (0..rows).flat_map(|t| r.vec(per_tok, [4.0, 65504.0, 0.0, 1e-3, 30.0][t % 5])).collect();
            halves(&v).1
        };
        let (q, k, v) = (fill(NH * 2 * HD), fill(NKV * HD), fill(NKV * HD));
        Qkv { q, k, v, norms: (0..2 * HD).map(|_| 1.0 + r.sym(0.9)).collect() }
    }

    fn row_bytes(q8: bool) -> usize {
        if q8 { 16 + HD } else { 2 * HD }
    }

    fn run(&self, g: &Gpu, n: usize, fr: &[u32], q8: bool, new: bool) -> Prepared {
        let segs = if fr[3] & 0x4000_0000 != 0 { fr[5] as usize } else { 0 };
        let seg = |z: usize| &fr[fr[6] as usize + 4 * z..][..4];
        let groups = if segs > 0 { seg(segs - 1)[3] as usize + (seg(segs - 1)[1] as usize).div_ceil(4) } else { n.div_ceil(4) };
        let longest = (0..segs).map(|z| seg(z)[1] as usize).max().unwrap_or(n);
        let ctx = fr[0] as usize + n + 1;
        let staged_len = groups * NKV * 32 * HD;
        let kv_len = 2 * ctx * 2 * NKV * Self::row_bytes(q8);
        let (staged, gates, kv) = (buf(g, &guards(staged_len + 64)), buf(g, &vec![GUARD; (n + 1) * NH * HD]), buf(g, &vec![0xA5u8; kv_len]));
        let input = |v: &[f32]| if new { buf(g, &halves(v).0) } else { buf(g, v) };
        let (q, k, v) = (input(&self.q[..n * NH * 2 * HD]), input(&self.k[..n * NKV * HD]), input(&self.v[..n * NKV * HD]));
        let (norms, fr) = (buf(g, &self.norms), buf(g, fr));
        let pc = PcQ4QsaFaSparse { layer: KV_LAYER as u32, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, n_tokens: if segs > 0 { 0 } else { n as u32 }, top_blk: 512, scale: 1.0 / 16.0 };
        let stage = if new {
            pipe_q4_qsa_prep_nax(g, q8, EPS, ROPE_BASE, &q, &k, &v, &norms, &staged, &gates, &kv, &fr).unwrap()
        } else {
            let queries = buf(g, &vec![0.0f32; n * NH * HD]);
            let p = pipe_q4_qsa_kv(g, QSA_OP_PREP, 1, q8, &q, &k, &v, &norms, &queries, &gates, &kv, &fr).unwrap();
            let pc = PcQ4Qsa { op: QSA_OP_PREP, layer: KV_LAYER as u32, ctx: ctx as u32, n_head: NH as u32, n_kv: NKV as u32, hd: HD as u32, n_rot: 64, top_blk: 512, f0: EPS, f1: ROPE_BASE };
            run(g, &p, bytemuck::bytes_of(&pc), (NH + NKV, n, 1));
            let [stage, ..] = pipe_q4_qsa_prefill_nax(g, q8, &queries, &gates, &kv, &queries, &fr, &queries, &staged).unwrap();
            run(g, &stage, bytemuck::bytes_of(&pc_of(&pc, n, segs)), (longest.div_ceil(4), NKV, segs.max(1)));
            return (read_f16(g, &staged, staged_len + 64), read(g, &gates, (n + 1) * NH * HD), read(g, &kv, kv_len));
        };
        run(g, &stage, bytemuck::bytes_of(&pc), (longest.div_ceil(4), NKV, segs.max(1)));
        (read_f16(g, &staged, staged_len + 64), read(g, &gates, (n + 1) * NH * HD), read(g, &kv, kv_len))
    }

    /// A head's row normalized and turned: (values, their error).
    fn turned(row: &[f32], norm: &[f32], at: [u32; 3]) -> (Vec<f64>, Vec<f64>) {
        let scale = 1.0 / (row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / HD as f64 + EPS as f64).sqrt();
        let v: Vec<f64> = row.iter().zip(norm).map(|(&v, &n)| v as f64 * scale * n as f64).collect();
        let rel = (DEPTH / 2.0 + 4.0 + 3.0) * U;
        let (mut out, mut err) = (v.clone(), v.iter().map(|v| v.abs() * rel).collect::<Vec<_>>());
        for pair in 0..32 {
            let p = if pair % 3 == 1 { at[1] } else if pair % 3 == 2 && pair < 30 { at[2] } else { at[0] };
            let angle = p as f64 * (ROPE_BASE as f64).powf(-(pair as f64) / 32.0);
            let (a, b) = (v[pair], v[pair + 32]);
            out[pair] = a * angle.cos() - b * angle.sin();
            out[pair + 32] = a * angle.sin() + b * angle.cos();
            // The angle's own error, sin's and cos's, and the products' and their sum's.
            let e = (a.abs() + b.abs()) * (rel + angle * (32.0 + 2.0) * U + 2f64.powi(-13) + 2.0 * U);
            err[pair] = e;
            err[pair + 32] = e;
        }
        (out, err)
    }

    fn check(&self, n: usize, fr: &[u32], q8: bool, (staged, gates, kv): &Prepared, case: &str) {
        let pos0 = fr[0] as usize;
        let segs: Vec<[usize; 3]> = if fr[3] & 0x4000_0000 != 0 {
            (0..fr[5] as usize).map(|z| [0, 1, 3].map(|i| fr[fr[6] as usize + 4 * z + i] as usize)).collect()
        } else {
            vec![[0, n, 0]]
        };
        let (mut seen, stride) = (vec![false; staged.len()], 2 * NKV * Self::row_bytes(q8));
        for &[off, len, group] in &segs {
            for t in 0..len.next_multiple_of(4) {
                let tok = off + t.min(len - 1); // past them, rows of zeros
                let at = match fr[4] {
                    _ if fr[3] & 0x8000_0000 == 0 => [(pos0 + tok) as u32; 3],
                    1 => [fr[5] + tok as u32; 3],
                    _ => [fr[8 + tok * 3], fr[9 + tok * 3], fr[10 + tok * 3]],
                };
                for h in 0..NH {
                    let to = (((group + t / 4) * NKV + h / 8) * 32 + t % 4 * 8 + h % 8) * HD;
                    seen[to..to + HD].fill(true);
                    if t >= len {
                        assert!(staged[to..to + HD].iter().all(|&v| v == 0.0), "{case}: queries of a missing token");
                        continue;
                    }
                    let from = (tok * NH + h) * 2 * HD;
                    let (want, err) = Self::turned(&self.q[from..from + HD], &self.norms[..HD], at);
                    for i in 0..HD {
                        close_f16(staged[to + i], want[i] / 16.0, err[i] / 16.0, || format!("{case}: query {h} of token {tok} of {n}, value {i}"));
                    }
                    assert_eq!(gates[(tok * NH + h) * HD..][..HD], self.q[from + HD..][..HD], "{case}: gates {h} of token {tok}");
                }
                if t >= len {
                    continue;
                }
                let slot = (KV_LAYER * (pos0 + n + 1) + pos0 + tok) * stride;
                for h in 0..NKV {
                    let from = (tok * NKV + h) * HD;
                    let v = &self.v[from..from + HD];
                    let value = (v.iter().map(|&v| v as f64).collect::<Vec<_>>(), vec![0.0; HD]);
                    for (what, (want, err)) in [Self::turned(&self.k[from..from + HD], &self.norms[HD..], at), value].iter().enumerate() {
                        let row = &kv[slot + (what * NKV + h) * Self::row_bytes(q8)..][..Self::row_bytes(q8)];
                        let half = |i: usize| f16::from_le_bytes([row[2 * i], row[2 * i + 1]]).to_f32();
                        for b in 0..HD / 32 {
                            let block = b * 32..b * 32 + 32;
                            let most = want[block.clone()].iter().fold(0.0f64, |m, v| m.max(v.abs()));
                            let off = err[block.clone()].iter().fold(0.0f64, |m, &v| m.max(v));
                            for i in block {
                                let at = || format!("{case}: {} {h} of token {tok} of {n}, value {i}", ["key", "value"][what]);
                                if q8 {
                                    // Half a step of a 127th of the block's largest, that step's rounding to F16, and
                                    // what the error of the largest and of the value itself add.
                                    let code = row[16 + i] as i8 as f64;
                                    let step = (most + off) / 127.0;
                                    close((code * half(b) as f64) as f32, want[i], step * 0.501 + code.abs() * (step / 2048.0 + 2f64.powi(-25)) + 2.0 * off, at);
                                } else {
                                    close_f16(half(i), want[i], err[i], at);
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(staged.iter().zip(&seen).all(|(&v, &s)| s || v == GUARD), "{case}: queries past the lists");
        assert!(gates[n * NH * HD..].iter().all(|&v| v == GUARD), "{case}: gates past token {n}");
        let own = (KV_LAYER * (pos0 + n + 1) + pos0) * stride..(KV_LAYER * (pos0 + n + 1) + pos0 + n) * stride;
        assert!(kv.iter().enumerate().all(|(i, &b)| own.contains(&i) || b == 0xA5), "{case}: another row of the cache");
    }
}

fn pc_of(pc: &PcQ4Qsa, n: usize, segs: usize) -> PcQ4QsaFaSparse {
    PcQ4QsaFaSparse { layer: pc.layer, ctx: pc.ctx, n_head: pc.n_head, n_kv: pc.n_kv, n_tokens: if segs > 0 { 0 } else { n as u32 }, top_blk: pc.top_blk, scale: 1.0 / 16.0 }
}

#[test]
fn attention_inputs_match_f64() {
    let Some(g) = gpu() else { return };
    let small = Qkv::new(70);
    for n in 1..=70 {
        for q8 in [false, true] {
            let fr = frame([0, 3, 1001][n % 3], 0, n, 0, &[]);
            small.check(n, &fr, q8, &small.run(&g, n, &fr, q8, true), "new");
        }
    }
    let large = Qkv::new(4097);
    for (n, pos0) in [(4095, 1), (4096, 4096), (4097, 0)] {
        let fr = frame(pos0, 0, n, 0, &[]);
        large.check(n, &fr, n % 2 == 0, &large.run(&g, n, &fr, n % 2 == 0, true), "new");
    }
}

/// Far along, FP32 angles are coarse. The cache's other rows come from the operator this one replaces and from decoding,
/// which turn by the same coarse angles, so the two have to agree more closely than either does with f64.
#[test]
fn attention_inputs_match_old_kernels() {
    let Some(g) = gpu() else { return };
    let c = Qkv::new(50);
    let mut images = frame(37_001, 0, 50, 0x8000_0000, &[]);
    images[4] = 2;
    for t in 0..150 {
        images[8 + t] = 36_000 + (t * t) as u32 % 1009;
    }
    let mut shifted = frame(37_001, 0, 50, 0x8000_0000, &[]);
    (shifted[4], shifted[5]) = (1, 36_500);
    let mut segments = frame(37_001, 0, 50, 0x8000_0000, &[1, 6, 4, 31, 8]);
    segments[4] = 2;
    segments[8..158].copy_from_slice(&images[8..158]);
    for (fr, case) in [(frame(37_001, 0, 50, 0, &[]), "text"), (images, "images"), (shifted, "shifted"), (segments, "segments")] {
        for q8 in [false, true] {
            let (new, old) = (c.run(&g, 50, &fr, q8, true), c.run(&g, 50, &fr, q8, false));
            c.check(50, &fr, q8, &new, case);
            c.check(50, &fr, q8, &old, case);
            // Twice the norm's error on both values of a pair, then a rounding to F16 each.
            for (i, (&a, &b)) in new.0.iter().zip(&old.0).enumerate() {
                let largest = new.0[i / HD * HD..].iter().take(HD).fold(0.0f32, |m, v| m.max(v.abs())) as f64;
                close(a, b as f64, 4.0 * largest * (DEPTH / 2.0 + 12.0) * U + a.abs() as f64 / 1024.0 + 2f64.powi(-24), || format!("{case}: staged value {i}, new against old"));
            }
            assert_eq!(new.1, old.1, "{case}: gates");
            if q8 {
                let codes = |i: usize| i % Qkv::row_bytes(true) >= 16;
                assert!(new.2.iter().zip(&old.2).enumerate().all(|(i, (&a, &b))| !codes(i) || (a as i8 as i32 - b as i8 as i32).abs() <= 1), "{case}: cache codes");
            }
        }
    }
}
