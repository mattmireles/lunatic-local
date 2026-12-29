#![cfg(target_os = "macos")]
//! What the stateless steps of a Qwen4 verify pass cost at 8 and at 16 tokens, in the shapes and formats of
//! Qwen4-35B-A3B UD-Q4_K_M: each step alone, and all of them in the engine's order. Weights are synthetic but as large as
//! the model's, so that they come from memory as they do there. Needs an M5 or later and about 7 GB:
//! `cargo test --release --locked --features metal -p kernels --test qwen4_verify_nax_timing -- --ignored --nocapture`

use kernels::inkling::{pipe_ink_op_spec, PcQ8, OP_ARGMAX_REDUCE, OP_SOFTCAP_ARGMAX};
use kernels::inkling::ink_op_push;
use kernels::qwen4::*;
use quant::Canonical::{self, *};
use vk::{Buf, Gpu, Item, Pipe};

const E: usize = 2048;
const VOCAB: usize = 248_320;
const TOKENS: usize = 32;

fn rnd(s: &mut u64) -> usize {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 20) as usize
}

struct Step {
    pipe: Pipe,
    push: Vec<u8>,
    grid: (u32, u32),
    indirect: Option<(usize, u64)>,
    barrier: bool,
}

struct Bench {
    gpu: Gpu,
    noise: Vec<u8>,
    bufs: Vec<Buf>,
}

/// Codes and parameters.
type Weights = (usize, usize);

impl Bench {
    /// Random bytes that make finite halves, bfloats and floats.
    fn random(&mut self, bytes: usize) -> usize {
        let b = self.gpu.alloc(bytes.max(64) as u64).unwrap();
        let mut at = 0;
        while at < bytes {
            let n = (bytes - at).min(self.noise.len());
            self.gpu.write_buf_at(&b, at as u64, &self.noise[..n]).unwrap();
            at += n;
        }
        self.bufs.push(b);
        self.bufs.len() - 1
    }
    fn words(&mut self, v: &[u32]) -> usize {
        let b = self.gpu.alloc((v.len() * 4).max(64) as u64).unwrap();
        self.gpu.write_buf(&b, bytemuck::cast_slice(v)).unwrap();
        self.bufs.push(b);
        self.bufs.len() - 1
    }
    fn floats(&mut self, n: usize) -> usize {
        self.words(&vec![0.01f32.to_bits(); n])
    }
    fn weights(&mut self, c: Canonical, rows: usize, k: usize) -> Weights {
        let per = |s: u8| quant::segments(c).iter().filter(|x| x.0 == s).map(|x| x.2 as usize).sum::<usize>() * rows * k / c.block_elems() as usize;
        (self.random(per(quant::STREAM_CODES)), self.random(per(quant::STREAM_PARAMS)))
    }
    fn b(&self, i: usize) -> &Buf {
        &self.bufs[i]
    }
    /// Seconds of GPU time.
    fn run(&self, steps: &[Step]) -> f64 {
        let items: Vec<Item> = steps
            .iter()
            .map(|s| match s.indirect {
                Some((b, off)) => Item::DispatchIndirect(&s.pipe, &s.push, &self.bufs[b], off, s.barrier),
                None => Item::Dispatch2(&s.pipe, &s.push, s.grid.0, s.grid.1, s.barrier),
            })
            .collect();
        self.gpu.run_items(&items, 1).unwrap()
    }
}

/// The buffers between steps, each as large as 16 tokens need.
struct Io {
    x: usize,
    q8: usize,
    sa: usize,
    out: [usize; 6],
    xn: usize,
    res: usize,
    inject: usize,
    norm: usize,
    down: usize,
    rw: usize,
    slots: usize,
    tab: usize,
    grids: usize,
    live: usize,
}

struct Dense {
    canon: Canonical,
    rows: usize,
    k: usize,
    w: Weights,
}

impl Dense {
    /// `DenseW::nax_verify_tile`.
    fn tile(&self) -> (u32, u32) {
        match (self.rows, self.k) {
            (_, 8192..) => (16, 32),
            (..=512, _) => (16, 16),
            (_, ..=512) => (32, 4),
            _ => (32, 8),
        }
    }
    fn step(&self, b: &Bench, io: &Io, m: usize, out: usize, mode: u32, barrier: bool) -> Step {
        let (cols, splits) = self.tile();
        let x = if self.canon == Q8 { io.q8 } else { io.x };
        let pipe = pipe_dense_verify_nax(&b.gpu, self.canon, m as u32, cols, splits, b.b(self.w.0), b.b(self.w.1), b.b(x), b.b(io.sa), b.b(out)).unwrap();
        let push = bytemuck::bytes_of(&PcQ8 { n_rows: self.rows as u32, n_blocks: self.k as u32 / 32, mode }).to_vec();
        Step { pipe, push, grid: ((self.rows as u32).div_ceil(cols), 1), indirect: None, barrier }
    }
}

fn mix(b: &Bench, io: &Io, w: Weights, m: usize) -> Step {
    let pipe = pipe_q4_hc_mix_verify_nax(&b.gpu, m as u32, b.b(w.0), b.b(w.1), b.b(io.q8), b.b(io.sa), b.b(io.xn), b.b(io.out[0]), b.b(io.out[1]), b.b(io.out[2])).unwrap();
    Step { pipe, push: q4_op_push(Q4_OP_HC_UP_MIX_VERIFY, E as u32, 256, 0, 0, 0, 0.25, 0.0), grid: (E as u32 / 32, 1), indirect: None, barrier: true }
}

fn op(b: &Bench, m: usize, op: u32, bufs: [usize; 6], a: [u32; 5], f: [f32; 2], grid: (u32, u32), barrier: bool) -> Step {
    let [b0, b1, b2, b3, b4, b5] = bufs.map(|i| b.b(i));
    let pipe = pipe_q4_op(&b.gpu, op, m as u32, b0, b1, b2, b3, b4, b5).unwrap();
    Step { pipe, push: q4_op_push(op, a[0], a[1], a[2], a[3], a[4], f[0], f[1]), grid, indirect: None, barrier }
}

fn lo_silu(b: &Bench, io: &Io, m: usize) -> Step {
    op(b, m, Q4_OP_HC_LO_SILU_Q, [io.out[3], io.inject, io.out[4], io.out[1], io.out[2], io.out[2]], [256, 260, 4, 1, 0], [0.25, 0.0], (1, m as u32), true)
}

fn combine(b: &Bench, io: &Io, m: usize, moe: bool) -> Step {
    let all = [io.down, io.out[5], io.x, io.norm, io.inject, io.res, io.norm, io.xn, io.out[1], io.out[2]].map(|i| b.b(i));
    let mixer = [io.res, io.out[5], io.inject, io.norm, io.xn, io.out[1], io.out[2]].map(|i| b.b(i));
    let pipe = pipe_q4_combine_norm_verify(&b.gpu, if moe { &all } else { &mixer }).unwrap();
    Step { pipe, push: q4_op_push(0, E as u32, if moe { 8 } else { 4 }, 4, 0, 0, 1e-6, 0.0), grid: (4, m as u32), indirect: None, barrier: true }
}

/// Router scores by which `m` tokens choose `tiles` different experts among them.
fn logits(m: usize, tiles: usize, seed: &mut u64) -> Vec<u32> {
    let mut pool: Vec<usize> = (0..256).collect();
    (0..tiles).for_each(|i| { let j = i + rnd(seed) % (256 - i); pool.swap(i, j) });
    let mut l = vec![(-20.0f32).to_bits(); 256 * TOKENS];
    let mut slots: Vec<usize> = (0..m * 8).collect();
    (0..m * 8).for_each(|i| { let j = i + rnd(seed) % (m * 8 - i); slots.swap(i, j) });
    let mut taken = vec![std::collections::HashSet::new(); m];
    for (i, s) in slots.iter().enumerate() {
        // Every expert once, then the first ones more often than the last.
        let mut e = i;
        while i >= tiles && (e >= tiles || taken[s / 8].contains(&e)) {
            e = (rnd(seed) % 1024 * (rnd(seed) % 1024) * tiles) >> 20;
        }
        taken[s / 8].insert(e);
        l[s / 8 * 256 + pool[e]] = (1.0f32 + (rnd(seed) % 64) as f32 / 64.0).to_bits();
    }
    l
}

fn route(b: &Bench, io: &Io, m: usize, logits: usize, barrier: bool) -> Step {
    let [l, w, s, t, g, r] = [logits, io.rw, io.slots, io.tab, io.grids, io.live].map(|i| b.b(i));
    let pipe = if m > 8 { pipe_q4_route_verify_rows(&b.gpu, m as u32, l, w, s, t, g, r) } else { pipe_q4_route_verify(&b.gpu, m as u32, l, w, s, t, g) }.unwrap();
    Step { pipe, push: q4_op_push(Q4_OP_ROUTE_VERIFY, 0, 0, 0, 0, 16 | 32 << 16, 1.0, 0.0), grid: (1, 1), indirect: None, barrier }
}

struct Experts {
    gate_up: Canonical,
    down: Canonical,
    w: [Weights; 3],
}

fn experts(b: &Bench, io: &Io, x: &Experts, m: usize) -> [Step; 2] {
    let [g, u, d] = x.w;
    let gu = pipe_q4_moe_verify_nax(&b.gpu, true, canonical_moe_fmt(x.gate_up), m as u32, 2, b.b(g.0), b.b(g.1), b.b(io.q8), b.b(io.sa), b.b(io.slots), b.b(io.tab), b.b(u.0), b.b(u.1), b.b(io.out[1]), b.b(io.out[2])).unwrap();
    let dn = pipe_q4_moe_verify_nax(&b.gpu, false, canonical_moe_fmt(x.down), m as u32, 1, b.b(d.0), b.b(d.1), b.b(io.q8), b.b(io.sa), b.b(io.slots), b.b(io.tab), b.b(io.rw), b.b(io.rw), b.b(io.down), b.b(io.rw)).unwrap();
    let pc = |m: usize, k: usize| bytemuck::bytes_of(&PcQ4MoeMm { m: m as u32, k: k as u32, k_exp: 8 }).to_vec();
    [
        Step { pipe: gu, push: pc(512, E), grid: (0, 0), indirect: Some((io.grids, 0)), barrier: true },
        Step { pipe: dn, push: pc(E, 512), grid: (0, 0), indirect: Some((io.grids, 16)), barrier: true },
    ]
}

/// Median and range of alternating runs, in microseconds a copy.
fn compare(b: &Bench, name: &str, copies: usize, variants: &[(&str, &Vec<Step>)]) -> Vec<f64> {
    let mut t = vec![Vec::new(); variants.len()];
    for round in 0..9 {
        for (t, (_, steps)) in t.iter_mut().zip(variants) {
            let s = b.run(steps) * 1e6 / copies as f64;
            if round > 1 { t.push(s) }
        }
    }
    let mut line = format!("{name:34}");
    let mut med = Vec::new();
    for (t, (v, _)) in t.iter_mut().zip(variants) {
        t.sort_by(f64::total_cmp);
        med.push(t[t.len() / 2]);
        line += &format!(" | {v} {:8.2} us ({:.2}-{:.2})", t[t.len() / 2], t[0], t[t.len() - 1]);
    }
    if med.len() > 1 { line += &format!(" | x{:.2}", med[med.len() - 1] / med[0]) }
    println!("{line}");
    med
}

#[test]
#[ignore = "a benchmark"]
fn stateless_steps() {
    let Some(gpu) = Gpu::new().ok().filter(verify_nax_ok) else { return };
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let noise: Vec<u8> = (0..(32 << 20) + 4099).map(|_| (rnd(&mut seed) & 0x3B) as u8).collect();
    let mut b = Bench { gpu, noise, bufs: Vec::new() };
    let t = TOKENS;
    let io = Io {
        x: b.floats(t * 4 * E),
        q8: b.random(t * 8 * E.max(8192)),
        sa: b.floats(t * 8 * E / 8),
        out: [0; 6].map(|_| b.floats(t * 12288)),
        xn: b.floats(t * 4 * E),
        res: b.floats(t * 4 * E),
        inject: b.floats(t * 4),
        norm: b.floats(4 * E),
        down: b.floats(t * 8 * E),
        rw: b.floats(t * 8),
        slots: b.floats(t * 8),
        tab: b.floats(1 + 3 * (t * 8).min(256)),
        grids: b.words(&[0; 8]),
        live: b.words(&[0xFFFF_FFFF; 16]),
    };
    let dense = |b: &mut Bench, canon, rows, k| Dense { canon, rows, k, w: b.weights(canon, rows, k) };

    // Each layer its own dense weights.
    struct Layer { down: [Dense; 2], up: [Weights; 2], mixer: Vec<Dense>, router: Dense, sh_gu: Dense, sh_down: Dense }
    let layers: Vec<Layer> = (0..40)
        .map(|il| Layer {
            down: [0; 2].map(|_| dense(&mut b, Q8, 260, 8192)),
            up: [0; 2].map(|_| b.weights(Q8, 8192, 256)),
            mixer: if il % 4 == 3 {
                [(Q8, 8192, E), (Q8, 512, E), (Q8, 512, E), (Bf16, 512, E), (Bf16, 128, E), (Q8, E, 4096)].into_iter().map(|(c, r, k)| dense(&mut b, c, r, k)).collect()
            } else {
                [(Q8, 12288, E), (Q8, 64, E), (Q8, E, 4096)].into_iter().map(|(c, r, k)| dense(&mut b, c, r, k)).collect()
            },
            router: dense(&mut b, F16, 256, E),
            sh_gu: dense(&mut b, Q8, 1024, E),
            sh_down: dense(&mut b, Q8, E, 512),
        })
        .collect();
    let head = dense(&mut b, Q8, VOCAB, E);
    let ple = [dense(&mut b, Bf16, 8192, E), dense(&mut b, Bf16, E, E)];
    // The experts of a few layers, of which each layer of the pass takes others.
    let mut banks = |gate_up: Canonical, down: Canonical, n: usize| -> Vec<Experts> {
        (0..n).map(|_| Experts { gate_up, down, w: [b.weights(gate_up, 512 * 256, E), b.weights(gate_up, 512 * 256, E), b.weights(down, E * 256, 512)] }).collect()
    };
    let banks = [banks(Iq4Xs, Q5K, 3), banks(Q4K, Q5K, 3), banks(Q5K, Q6K, 3)];
    let bank = |il: usize| &banks[if il < 8 { 0 } else if il < 32 { 1 } else { 2 }][il % 3];

    let (out_down, out_up) = (dense(&mut b, Q8, 256, 8192), b.weights(Q8, 8192, 256));
    let (scores, ple_norms, x_f16, dummy) = (b.floats(t * VOCAB), b.floats(3 * 4 * E), b.random(t * 8192 * 2), b.words(&[0; 16]));
    // Tokens, different experts among them (realistic T from real concurrent runs).
    let cases = [(8usize, 29usize), (16, 42), (16, 51), (24, 60), (24, 68), (32, 75), (32, 85)];
    let scores_of = cases.map(|(m, n)| -> Vec<usize> { (0..40).map(|_| b.words(&logits(m, n, &mut seed))).collect() });

    println!("-- each step alone, over the weights of all layers (M=8, 16, 24, 32)");
    let ms = [8usize, 16, 24, 32];
    let each = |name: &str, n: usize, f: &dyn Fn(usize, usize) -> Step| {
        let v: Vec<(String, Vec<Step>)> = ms.iter().map(|&m| (format!("{m}:"), (0..n).map(|i| Step { barrier: true, ..f(i, m) }).collect())).collect();
        compare(&b, name, n, &v.iter().map(|(n, s)| (n.as_str(), s)).collect::<Vec<_>>());
    };
    each("Q8 260x8192 (hc down)", 80, &|i, m| layers[i / 2].down[i % 2].step(&b, &io, m, io.out[3], 0, true));
    each("Q8 8192x256 + mix (hc up)", 80, &|i, m| mix(&b, &io, layers[i / 2].up[i % 2], m));
    let gdn: Vec<usize> = (0..40).filter(|i| i % 4 != 3).collect();
    each("Q8 12288x2048 (qkvz)", 30, &|i, m| layers[gdn[i]].mixer[0].step(&b, &io, m, io.out[0], 0, true));
    each("Q8 64x2048 (beta alpha)", 30, &|i, m| layers[gdn[i]].mixer[1].step(&b, &io, m, io.out[0], 0, true));
    each("Q8 2048x4096 (out)", 40, &|i, m| layers[i].mixer.last().unwrap().step(&b, &io, m, io.out[0], 0, true));
    each("Q8 8192x2048 (q)", 10, &|i, m| layers[i * 4 + 3].mixer[0].step(&b, &io, m, io.out[0], 0, true));
    each("Q8 512x2048 (k, v)", 20, &|i, m| layers[i / 2 * 4 + 3].mixer[1 + i % 2].step(&b, &io, m, io.out[0], 0, true));
    each("BF16 512x2048 (index q)", 10, &|i, m| layers[i * 4 + 3].mixer[3].step(&b, &io, m, io.out[0], 0, true));
    each("BF16 128x2048 (index k)", 10, &|i, m| layers[i * 4 + 3].mixer[4].step(&b, &io, m, io.out[0], 0, true));
    each("F16 256x2048 (router)", 40, &|i, m| layers[i].router.step(&b, &io, m, io.out[0], 0, true));
    each("Q8 1024x2048 (shared gate + up)", 40, &|i, m| layers[i].sh_gu.step(&b, &io, m, io.out[0], 0, true));
    each("Q8 2048x512 (shared down)", 40, &|i, m| layers[i].sh_down.step(&b, &io, m, io.out[5], 0, true));
    each("BF16 8192x2048 (PLE key)", 1, &|_, m| ple[0].step(&b, &io, m, io.out[0], 0, true));
    each("BF16 2048x2048 (PLE value)", 1, &|_, m| ple[1].step(&b, &io, m, io.out[0], 0, true));
    each("combine + norm, mixer", 40, &|_, m| combine(&b, &io, m, false));
    each("combine + norm, experts", 40, &|_, m| combine(&b, &io, m, true));
    each("low-rank SiLU", 80, &|_, m| lo_silu(&b, &io, m));
    let swiglu = |m: usize| op(&b, m, Q4_OP_SWIGLU_Q, [io.out[0], io.out[0], io.out[0], io.out[1], io.out[2], io.out[2]], [512, 16, 1, 0, 0], [0.0; 2], (2, m as u32), true);
    each("shared SwiGLU", 40, &|_, m| swiglu(m));
    let tap = |m: usize| op(&b, m, Q4_OP_PACK_TAP_F16, [io.x, io.out[0], io.x, io.x, io.x, io.x], [E as u32, 5 * E as u32, 0, 0, 0], [0.0; 2], (4, m as u32), true);
    each("drafter tap", 40, &|_, m| tap(m));
    let ple_gate = |m: usize| op(&b, m, Q4_OP_PLE_GATE_NORM, [io.xn, io.res, io.x, ple_norms, io.out[0], io.out[4]], [E as u32, 4, 0, 0, 0], [1e-6, 0.0], (4, m as u32), true);
    each("PLE gate + norm", 10, &|_, m| ple_gate(m));
    let head_steps = |m: usize, full: bool| -> Vec<Step> {
        let tiles = (VOCAB as u32).div_ceil(32);
        let d = b.b(io.x);
        let ink = |op: u32, bufs: [usize; 4], a0: u32, a1: u32, a2: u32, gx: u32| Step {
            pipe: pipe_ink_op_spec(&b.gpu, op, b.b(bufs[0]), b.b(bufs[1]), d, b.b(bufs[2]), b.b(bufs[3]), d).unwrap(),
            push: ink_op_push(op, a0, a1, a2, 0, 0, 0.0, 0.0),
            grid: (gx, m as u32),
            indirect: None,
            barrier: true,
        };
        let mut v = vec![head.step(&b, &io, m, scores, if full { 0 } else { 2 }, true)];
        if full {
            v.push(ink(OP_SOFTCAP_ARGMAX, [scores, io.out[0], io.out[4], io.out[3]], VOCAB as u32, 0, VOCAB as u32, 64));
            v.push(ink(OP_ARGMAX_REDUCE, [io.out[0], io.out[1], io.out[4], io.out[3]], 64, 0, 0, 1));
        } else {
            v.push(ink(OP_ARGMAX_REDUCE, [scores, io.out[1], scores, io.out[3]], tiles, m as u32 * tiles, 0, 1));
        }
        v
    };
    for full in [false, true] {
        let v: Vec<(String, Vec<Step>)> = ms.iter().map(|&m| (format!("{m}:"), head_steps(m, full))).collect();
        compare(&b, if full { "head, all logits + argmax" } else { "head, best of each tile + argmax" }, 1, &v.iter().map(|(n, s)| (n.as_str(), s)).collect::<Vec<_>>());
    }
    // Head-to-head: verify dense (`pipe_dense_verify_nax`) vs prefill NAX (`pipe_q4_mm_prefill_nax`) at M=16, 24, 32!
    if prefill_nax_ok(&b.gpu) {
        println!("-- verify_nax vs prefill_nax (F16 act) dense head-to-head at M=16, 24, 32");
        let pf_step = |d: &Dense, m: usize| -> Step {
            let p = pipe_q4_mm_prefill_nax(&b.gpu, d.canon, 0, b.b(d.w.0), b.b(d.w.1), b.b(x_f16), b.b(scores), b.b(dummy), b.b(dummy)).unwrap();
            let pc = PcQ4Mm { m: d.rows as u32, n: m as u32, k: d.k as u32, split_k: 1, hc: 1 };
            Step {
                pipe: p,
                push: bytemuck::bytes_of(&pc).to_vec(),
                grid: ((d.rows as u32).div_ceil(PREFILL_NAX_ROWS), (m as u32).div_ceil(PREFILL_NAX_TOKENS)),
                indirect: None,
                barrier: true,
            }
        };
        for &(name, count) in &[
            ("Q8 260x8192 (hc down)", 80usize),
            ("Q8 12288x2048 (qkvz)", 30),
            ("Q8 2048x4096 (out)", 40),
            ("Q8 8192x2048 (q)", 10),
            ("F16 256x2048 (router)", 40),
            ("Q8 248320x2048 (head)", 1),
        ] {
            let get_d = |i: usize| -> &Dense {
                match name {
                    "Q8 260x8192 (hc down)" => &layers[i / 2].down[i % 2],
                    "Q8 12288x2048 (qkvz)" => &layers[gdn[i]].mixer[0],
                    "Q8 2048x4096 (out)" => layers[i].mixer.last().unwrap(),
                    "Q8 8192x2048 (q)" => &layers[i * 4 + 3].mixer[0],
                    "F16 256x2048 (router)" => &layers[i].router,
                    _ => &head,
                }
            };
            let mut vars: Vec<(String, Vec<Step>)> = Vec::new();
            for &m in &[16usize, 24, 32] {
                vars.push((format!("ver{m}:"), (0..count).map(|i| get_d(i).step(&b, &io, m, scores, 0, true)).collect()));
                vars.push((format!("pf{m}:"), (0..count).map(|i| pf_step(get_d(i), m)).collect()));
            }
            compare(&b, name, count, &vars.iter().map(|(n, s)| (n.as_str(), s)).collect::<Vec<_>>());
        }
    }
    let routes: Vec<(String, Vec<Step>)> = [0usize, 2, 4, 6]
        .iter()
        .map(|&c| (format!("{}:", cases[c].0), (0..40).map(|il| route(&b, &io, cases[c].0, scores_of[c][il], true)).collect()))
        .collect();
    compare(&b, "routing", 40, &routes.iter().map(|(n, s)| (n.as_str(), s)).collect::<Vec<_>>());
    println!("-- the experts of a layer: routing, gate + up and down; tokens / different experts");
    let label = |c: usize| format!("{}/{}:", cases[c].0, cases[c].1);
    for (il, name) in [(0usize, "IQ4_XS, down Q5_K"), (8, "Q4_K, down Q5_K"), (32, "Q5_K, down Q6_K")] {
        for part in 0..3 {
            let v: Vec<(String, Vec<Step>)> = (0..cases.len())
                .map(|c| {
                    let steps = (0..6).flat_map(|i| {
                        let [gu, dn] = experts(&b, &io, bank(il + i), cases[c].0);
                        let r = route(&b, &io, cases[c].0, scores_of[c][i], true);
                        match part { 0 => vec![r, gu, dn], 1 => vec![r, gu], _ => vec![r, dn] }
                    });
                    (label(c), steps.collect())
                })
                .collect();
            compare(&b, &format!("{name}{}", ["", " (gate + up)", " (down)"][part]), 6, &v.iter().map(|(n, s)| (n.as_str(), s)).collect::<Vec<_>>());
        }
    }
    println!("-- every stateless step of a pass, in the engine's order");
    let pass = |c: usize, full: bool| -> Vec<Step> {
        let m = cases[c].0;
        let mut v = Vec::new();
        for (il, l) in layers.iter().enumerate() {
            if il == 1 {
                v.push(ple[0].step(&b, &io, m, io.out[0], 0, true));
                v.push(ple[1].step(&b, &io, m, io.out[4], 0, false));
                v.push(ple_gate(m));
            }
            v.push(l.down[0].step(&b, &io, m, io.out[3], 0, true));
            v.push(lo_silu(&b, &io, m));
            v.push(mix(&b, &io, l.up[0], m));
            if il >= 20 && il % 4 == 0 { v.push(tap(m)) }
            let n = l.mixer.len() - 1;
            v.extend(l.mixer[..n].iter().enumerate().map(|(i, d)| d.step(&b, &io, m, io.out[i], 0, i == 0)));
            v.push(l.mixer[n].step(&b, &io, m, io.out[5], 0, true));
            v.push(combine(&b, &io, m, false));
            v.push(l.down[1].step(&b, &io, m, io.out[3], 0, true));
            v.push(lo_silu(&b, &io, m));
            v.push(mix(&b, &io, l.up[1], m));
            v.push(l.router.step(&b, &io, m, io.out[4], 0, true));
            v.push(l.sh_gu.step(&b, &io, m, io.out[0], 0, false));
            v.push(swiglu(m));
            v.push(route(&b, &io, m, scores_of[c][il], false));
            let [gu, dn] = experts(&b, &io, bank(il), m);
            v.push(gu);
            v.push(l.sh_down.step(&b, &io, m, io.out[5], 0, false));
            v.push(dn);
            v.push(combine(&b, &io, m, true));
        }
        v.push(out_down.step(&b, &io, m, io.out[3], 0, true));
        v.push(lo_silu(&b, &io, m));
        v.push(mix(&b, &io, out_up, m));
        v.extend(head_steps(m, full));
        v
    };
    for full in [false, true] {
        let v: Vec<(String, Vec<Step>)> = (0..cases.len()).map(|c| (label(c), pass(c, full))).collect();
        compare(&b, if full { "pass, all logits" } else { "pass, greedy" }, 1, &v.iter().map(|(n, s)| (n.as_str(), s)).collect::<Vec<_>>());
    }
}

#[test]
#[ignore = "a benchmark"]
fn moe_chained_ab() {
    let Some(gpu) = Gpu::new().ok().filter(verify_nax_ok) else { return };
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let noise: Vec<u8> = (0..(32 << 20) + 4099).map(|_| (rnd(&mut seed) & 0x3B) as u8).collect();
    let mut b = Bench { gpu, noise, bufs: Vec::new() };
    let t = TOKENS;
    let io = Io {
        x: b.floats(t * 4 * E),
        q8: b.random(t * 8 * E.max(8192)),
        sa: b.floats(t * 8 * E / 8),
        out: [0; 6].map(|_| b.floats(t * 12288)),
        xn: b.floats(t * 4 * E),
        res: b.floats(t * 4 * E),
        inject: b.floats(t * 4),
        norm: b.floats(4 * E),
        down: b.floats(t * 8 * E),
        rw: b.floats(t * 8),
        slots: b.floats(t * 8),
        tab: b.floats(1 + 3 * (t * 8).min(256)),
        grids: b.words(&[0; 16 + 256 * 33]),
        live: b.words(&[0xFFFF_FFFF; 16]),
    };
    let mut banks = |gate_up: Canonical, down: Canonical, n: usize| -> Vec<Experts> {
        (0..n).map(|_| Experts { gate_up, down, w: [b.weights(gate_up, 512 * 256, E), b.weights(gate_up, 512 * 256, E), b.weights(down, E * 256, 512)] }).collect()
    };
    let banks = [banks(Iq4Xs, Q5K, 6), banks(Q4K, Q5K, 6), banks(Q5K, Q6K, 6)];
    let cases = [(8usize, 29usize), (16, 42), (16, 51), (24, 68)];
    let scores_of: Vec<Vec<usize>> = cases.iter().map(|&(m, n)| (0..6).map(|_| b.words(&logits(m, n, &mut seed))).collect()).collect();

    let route_ch = |b: &Bench, m: usize, sc: usize, d_tiles: u32| -> Step {
        let [l, w, s, t, g, r] = [sc, io.rw, io.slots, io.tab, io.grids, io.live].map(|i| b.b(i));
        let pipe = if m > 8 { pipe_q4_route_verify_rows(&b.gpu, m as u32, l, w, s, t, g, r) } else { pipe_q4_route_verify(&b.gpu, m as u32, l, w, s, t, g) }.unwrap();
        Step { pipe, push: q4_op_push(Q4_OP_ROUTE_VERIFY, 0, d_tiles, 0, 0, 16 | (32 << 16), 1.0, 0.0), grid: (1, 1), indirect: None, barrier: true }
    };
    let unfused = |b: &Bench, x: &Experts, m: usize, dn_splits: u32, sc: usize| -> Vec<Step> {
        let [g, u, d] = x.w;
        let r = route(b, &io, m, sc, true);
        let gu = pipe_q4_moe_verify_nax(&b.gpu, true, canonical_moe_fmt(x.gate_up), m as u32, 2, b.b(g.0), b.b(g.1), b.b(io.q8), b.b(io.sa), b.b(io.slots), b.b(io.tab), b.b(u.0), b.b(u.1), b.b(io.out[1]), b.b(io.out[2])).unwrap();
        let dn = pipe_q4_moe_verify_nax(&b.gpu, false, canonical_moe_fmt(x.down), m as u32, dn_splits, b.b(d.0), b.b(d.1), b.b(io.out[1]), b.b(io.out[2]), b.b(io.slots), b.b(io.tab), b.b(io.rw), b.b(io.rw), b.b(io.down), b.b(io.rw)).unwrap();
        let pc = |mm: usize, kk: usize| bytemuck::bytes_of(&PcQ4MoeMm { m: mm as u32, k: kk as u32, k_exp: 8 }).to_vec();
        vec![
            r,
            Step { pipe: gu, push: pc(512, E), grid: (0, 0), indirect: Some((io.grids, 0)), barrier: true },
            Step { pipe: dn, push: pc(E, 512), grid: (0, 0), indirect: Some((io.grids, 16)), barrier: true },
        ]
    };
    let chained = |b: &Bench, x: &Experts, m: usize, dn_splits: u32, polls: u32, sc: usize| -> Vec<Step> {
        let [g, u, d] = x.w;
        let d_tiles = if dn_splits == 1 { (E / 128) as u32 } else { (E / 64) as u32 };
        let r = route_ch(b, m, sc, d_tiles);
        let p = pipe_q4_moe_chained_verify_nax(
            &b.gpu, canonical_moe_fmt(x.gate_up), canonical_moe_fmt(x.down), m as u32, dn_splits,
            b.b(g.0), b.b(g.1), b.b(u.0), b.b(u.1), b.b(d.0), b.b(d.1),
            b.b(io.q8), b.b(io.sa), b.b(io.slots), b.b(io.tab), b.b(io.rw),
            b.b(io.out[1]), b.b(io.out[2]), b.b(io.down), b.b(io.grids),
        ).unwrap();
        let pc = PcQ4MoeChained { n_ff: 512, e: E as u32, k_exp: 8, polls };
        vec![
            r,
            Step { pipe: p, push: bytemuck::bytes_of(&pc).to_vec(), grid: (0, 0), indirect: Some((io.grids, 32)), barrier: true },
        ]
    };

    for (bi, name) in [(0, "IQ4_XS/Q5_K"), (1, "Q4_K/Q5_K"), (2, "Q5_K/Q6_K")] {
        for (ci, &(m, nt)) in cases.iter().enumerate() {
            let v_u1: Vec<Step> = (0..6).flat_map(|i| unfused(&b, &banks[bi][i], m, 1, scores_of[ci][i])).collect();
            let v_u2: Vec<Step> = (0..6).flat_map(|i| unfused(&b, &banks[bi][i], m, 2, scores_of[ci][i])).collect();
            let v_c1: Vec<Step> = (0..6).flat_map(|i| chained(&b, &banks[bi][i], m, 1, 256, scores_of[ci][i])).collect();
            let v_c2: Vec<Step> = (0..6).flat_map(|i| chained(&b, &banks[bi][i], m, 2, 256, scores_of[ci][i])).collect();
            compare(&b, &format!("{name} {m}/{nt}"), 6, &[("unfused_s1", &v_u1), ("unfused_s2", &v_u2), ("chain_d16", &v_c1), ("chain_d32", &v_c2)]);
        }
    }
}
