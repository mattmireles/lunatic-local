#![cfg(target_os = "macos")]
//! CPU-oracle & M=8 bit-parity tests for widened M5+ NAX verify kernels:
//! - Stateless verify kernels widened to M=17..=32 (dense, HC mix, routing, MoE gate+up & down with cnt up to 32)
//! - Single-stream M=16 state steps (linear + 16-node tree): GDN verify NAX, idx score NAX, QSA dec NAX,
//!   PLE_CONV_ADD (including depth >= 9), GDN_CONV_SILU, qwen4_gdn, QSA_OP_ATTN_GATE_Q, qsa_dec_xmx.

use half::{bf16, f16};
use kernels::inkling::{ink_op_push, pipe_ink_op_spec, OP_ARGMAX_REDUCE};
use kernels::qwen4::*;
use quant::Canonical;
use vk::{Buf, Gpu, Item, Pipe};

fn try_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    Gpu::new().ok().filter(verify_nax_ok)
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
    fn unit(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn sym(&mut self, a: f32) -> f32 {
        (self.unit() * 2.0 - 1.0) * a
    }
}

const GUARD: usize = 256;

fn buf<T: bytemuck::Pod>(g: &Gpu, v: &[T]) -> Buf {
    let bytes: &[u8] = bytemuck::cast_slice(v);
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().next_multiple_of(4).max(64), 0);
    let b = g.alloc(padded.len() as u64).unwrap();
    g.write_buf(&b, &padded).unwrap();
    b
}

fn guarded(g: &Gpu, words: usize) -> Buf {
    buf(g, &vec![0xABAB_ABABu32; words + GUARD])
}

fn read_words(g: &Gpu, b: &Buf, n: usize) -> Vec<u32> {
    let mut v = vec![0u32; n + GUARD];
    g.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    assert!(v[n..].iter().all(|&w| w == 0xABAB_ABAB), "wrote past end of output");
    v.truncate(n);
    v
}

fn go(g: &Gpu, p: &Pipe, push: &[u8], gx: u32, gy: u32) {
    g.run_items(&[Item::Dispatch2(p, push, gx, gy, false)], 1).unwrap();
}

fn f32s(w: &[u32]) -> &[f32] {
    bytemuck::cast_slice(w)
}
fn i8s(w: &[u32]) -> &[i8] {
    bytemuck::cast_slice(w)
}

fn check_q8(name: &str, q: &[i8], sa: &[f32], want: &[f64], slack: impl Fn(usize) -> f64) {
    for (b, w) in want.chunks(32).enumerate() {
        let top = w.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let s = slack(b * 32);
        let d = sa[b] as f64;
        assert!(
            (d * 127.0 - top).abs() <= s + 1e-6 * top,
            "{name} block {b}: scale {d}, want {}",
            top / 127.0
        );
        for (i, v) in w.iter().enumerate() {
            let got = q[b * 32 + i] as f64 * d;
            assert!(
                (got - v).abs() <= 0.5001 * d + 2.0 * s,
                "{name} block {b} val {i}: got {got}, want {v} (d={d})"
            );
        }
    }
}

#[test]
fn routing_wide_up_to_32() {
    let Some(g) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return;
    };
    let mut r = Rng(0x7001);
    let cases: &[(usize, bool, u32)] = &[
        (9, false, 0),
        (16, false, 0),
        (24, false, 0),
        (32, false, 0),
        (17, true, 0),
        (24, true, 0),
        (24, true, 0x00A5_00F0),
        (31, true, 0x4000_0001),
        (32, true, 0),
        (32, true, 0xAAAA_5555),
        (32, true, 0xFFFF_FFFE),
        (32, true, 0xFFFF_FFFF),
    ];
    for &(m, by_rows, unused) in cases {
        for style in 0..3 {
            let logits: Vec<f32> = (0..m * 256)
                .map(|i| match style {
                    0 => 0.0, // all ties -> experts 0..7 for every active token (cnt up to 32!)
                    1 => if (i % 256) / 8 == (i / 256) { 5.0 } else { -5.0 }, // 256 distinct experts at m=32!
                    _ => r.sym(10.0),
                })
                .collect();
            let (mut chosen, mut want_w): (Vec<(usize, u32)>, Vec<f64>) = Default::default();
            for t in 0..m {
                let l = &logits[t * 256..][..256];
                let top = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
                let p: Vec<f64> = l.iter().map(|v| (*v as f64 - top).exp()).collect();
                let mut o: Vec<usize> = (0..256).collect();
                o.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
                if by_rows && ((unused >> t) & 1 == 1) {
                    want_w.extend([f64::NAN; 8]);
                    continue;
                }
                let sum: f64 = p.iter().sum();
                let picked: f64 = o[..8].iter().map(|&i| p[i] / sum).sum();
                for (i, &e) in o[..8].iter().enumerate() {
                    chosen.push((e, (t * 8 + i) as u32));
                    want_w.push(p[e] / sum / picked * 0.75);
                }
            }
            chosen.sort();
            let mut tab = vec![0u32];
            for (i, c) in chosen.iter().enumerate() {
                if i == 0 || chosen[i - 1].0 != c.0 {
                    tab.extend([c.0 as u32, i as u32, 0]);
                    tab[0] += 1;
                }
                *tab.last_mut().unwrap() += 1;
            }
            let n = m * 8;
            let max_tiles = n.min(256);
            let (b_l, bw, bs, bt, bg) = (
                buf(&g, &logits),
                guarded(&g, n),
                guarded(&g, n),
                guarded(&g, 1 + 3 * max_tiles),
                guarded(&g, 8),
            );
            let rows = buf(&g, &[0, 0, !unused, 0]);
            let p = if by_rows {
                pipe_q4_route_verify_rows(&g, m as u32, &b_l, &bw, &bs, &bt, &bg, &rows).unwrap()
            } else {
                pipe_q4_route_verify(&g, m as u32, &b_l, &bw, &bs, &bt, &bg).unwrap()
            };
            go(&g, &p, &q4_op_push(Q4_OP_ROUTE_VERIFY, 2, 0, 0, 0, 16 | 32 << 16, 0.75, 0.0), 1, 1);
            let got_w = read_words(&g, &bw, n);
            let got_s = read_words(&g, &bs, n);
            let got_t = read_words(&g, &bt, 1 + 3 * max_tiles);
            let got_g = read_words(&g, &bg, 8);
            assert_eq!(got_s[..chosen.len()], chosen.iter().map(|c| c.1).collect::<Vec<_>>(), "m={m} style={style} by_rows={by_rows} unused={unused:x}");
            assert_eq!(got_t[..tab.len()], tab, "ttab m={m} style={style}");
            assert_eq!([got_g[0], got_g[1], got_g[2], got_g[4], got_g[5], got_g[6]], [16, tab[0], 1, 32, tab[0], 1]);
            for (i, (a, b)) in f32s(&got_w).iter().zip(&want_w).enumerate() {
                if b.is_nan() {
                    assert_eq!(a.to_bits(), 0xABAB_ABAB);
                } else {
                    assert!((*a as f64 - b).abs() < 2e-5, "w[{i}] m={m}: got {a}, want {b}");
                }
            }
        }
    }
    eprintln!("routing_wide_up_to_32 OK");
}

#[test]
fn dense_and_hc_mix_wide_up_to_32() {
    let Some(g) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return;
    };
    let mut r = Rng(0x7002);
    let shapes = [
        (260usize, 8192usize, 16u32, 32u32),
        (64, 2048, 16, 16),
        (2048, 512, 32, 4),
        (1027, 2048, 32, 8),
    ];
    for canon in [Canonical::Q8, Canonical::Bf16, Canonical::F16] {
        for (n, k, cols, splits) in shapes {
            let q8 = canon == Canonical::Q8;
            let (mut codes, mut scales, mut asc): (Vec<u8>, Vec<u16>, Vec<f32>) = Default::default();
            let acts: Vec<u8>;
            if q8 {
                let c: Vec<i8> = (0..n * k).map(|_| r.bits() as i8).collect();
                let s: Vec<f16> = (0..n * k / 32).map(|_| f16::from_f32(r.sym(4.0).exp2() * 1e-3)).collect();
                let a: Vec<i8> = (0..32 * k).map(|_| (r.bits() % 255) as i32 as i8).collect();
                asc = (0..32 * k / 32).map(|_| r.sym(4.0).exp2() * 1e-2).collect();
                codes = bytemuck::cast_slice(&c).to_vec();
                scales = s.iter().map(|v| v.to_bits()).collect();
                acts = bytemuck::cast_slice(&a).to_vec();
            } else {
                for _ in 0..n * k {
                    let v = r.sym(0.5);
                    let bits = if canon == Canonical::F16 { f16::from_f32(v).to_bits() } else { bf16::from_f32(v).to_bits() };
                    codes.extend(bits.to_le_bytes());
                }
                let a: Vec<f32> = (0..32 * k).map(|_| r.sym(5.0)).collect();
                acts = bytemuck::cast_slice(&a).to_vec();
                asc.push(0.0);
                scales.push(0);
            }
            let (b_c, b_s, b_x, b_a) = (buf(&g, &codes), buf(&g, &scales), buf(&g, &acts), buf(&g, &asc));
            let eight: Vec<Vec<u32>> = (0..4)
                .map(|blk| {
                    let sz = acts.len() / 32;
                    let (x, a) = (
                        buf(&g, &acts[blk * 8 * sz..][..8 * sz]),
                        if q8 { buf(&g, &asc[blk * 8 * k / 32..][..8 * k / 32]) } else { buf(&g, &asc) },
                    );
                    let out = guarded(&g, 8 * n);
                    let p = pipe_dense_verify_nax(&g, canon, 8, cols, splits, &b_c, &b_s, &x, &a, &out).unwrap();
                    go(&g, &p, bytemuck::cast_slice(&[n as u32, k as u32 / 32, 0]), (n as u32).div_ceil(cols), 1);
                    read_words(&g, &out, 8 * n)
                })
                .collect();
            for m in [17usize, 24, 25, 32] {
                let out = guarded(&g, m * n);
                let p = pipe_dense_verify_nax(&g, canon, m as u32, cols, splits, &b_c, &b_s, &b_x, &b_a, &out).unwrap();
                go(&g, &p, bytemuck::cast_slice(&[n as u32, k as u32 / 32, 0]), (n as u32).div_ceil(cols), 1);
                let got = read_words(&g, &out, m * n);
                for t in 0..m {
                    assert_eq!(
                        got[t * n..][..n],
                        eight[t / 8][(t % 8) * n..][..n],
                        "dense {canon:?} {n}x{k} m={m} token {t} differs from M=8"
                    );
                }
                if q8 && cols == 32 {
                    let tiles = n.div_ceil(32);
                    let out_m2 = guarded(&g, 2 * m * tiles);
                    let p2 = pipe_dense_verify_nax(&g, canon, m as u32, cols, splits, &b_c, &b_s, &b_x, &b_a, &out_m2).unwrap();
                    go(&g, &p2, bytemuck::cast_slice(&[n as u32, k as u32 / 32, 2]), tiles as u32, 1);
                    let top = guarded(&g, m);
                    let pr = pipe_ink_op_spec(&g, OP_ARGMAX_REDUCE, &out_m2, &b_a, &b_a, &out_m2, &top, &b_a).unwrap();
                    go(&g, &pr, &ink_op_push(OP_ARGMAX_REDUCE, tiles as u32, (m * tiles) as u32, 0, 0, 0, 0.0, 0.0), 1, m as u32);
                    for (t, at) in read_words(&g, &top, m).into_iter().enumerate() {
                        let row = &f32s(&got)[t * n..][..n];
                        let want = (0..n).fold(0, |b, i| if row[i] > row[b] { i } else { b });
                        assert_eq!(at as usize, want, "mode=2 argmax {n}x{k} m={m} tok {t}");
                    }
                }
            }
        }
    }

    // HC up + mix at M=17, 24, 32
    let (n, k) = (2048usize, 256usize);
    let codes: Vec<i8> = (0..4 * n * k).map(|_| r.bits() as i8).collect();
    let scales: Vec<f16> = (0..4 * n * k / 32).map(|_| f16::from_f32(r.sym(3.0).exp2() * 1e-4)).collect();
    let q: Vec<i8> = (0..32 * k).map(|_| (r.bits() % 255) as i32 as i8).collect();
    let sa: Vec<f32> = (0..32 * k / 32).map(|_| r.sym(3.0).exp2() * 1e-3).collect();
    let xn: Vec<f32> = (0..32 * 4 * n).map(|_| r.sym(2.0)).collect();
    let (b_c, b_s) = (buf(&g, &codes), buf(&g, &scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>()));
    let run_mix = |t0: usize, m: usize| {
        let (bx, ba, bxn) = (buf(&g, &q[t0 * k..][..m * k]), buf(&g, &sa[t0 * k / 32..][..m * k / 32]), buf(&g, &xn[t0 * 4 * n..][..m * 4 * n]));
        let (cur, oq, os) = (guarded(&g, m * n), guarded(&g, m * n / 4), guarded(&g, m * n / 32));
        let p = pipe_q4_hc_mix_verify_nax(&g, m as u32, &b_c, &b_s, &bx, &ba, &bxn, &cur, &oq, &os).unwrap();
        go(&g, &p, &q4_op_push(Q4_OP_HC_UP_MIX_VERIFY, n as u32, k as u32, 0, 0, 0, 0.25, 0.0), n as u32 / 32, 1);
        (read_words(&g, &cur, m * n), read_words(&g, &oq, m * n / 4), read_words(&g, &os, m * n / 32))
    };
    let ref8: Vec<_> = (0..4).map(|b| run_mix(b * 8, 8)).collect();
    for m in [17usize, 24, 32] {
        let (cur, oq, os) = run_mix(0, m);
        for t in 0..m {
            assert_eq!(cur[t * n..][..n], ref8[t / 8].0[(t % 8) * n..][..n], "hc_mix cur m={m} t={t}");
            assert_eq!(oq[t * (n / 4)..][..n / 4], ref8[t / 8].1[(t % 8) * (n / 4)..][..n / 4], "hc_mix q8 m={m} t={t}");
            assert_eq!(os[t * (n / 32)..][..n / 32], ref8[t / 8].2[(t % 8) * (n / 32)..][..n / 32], "hc_mix sa m={m} t={t}");
        }
    }
    eprintln!("dense_and_hc_mix_wide_up_to_32 OK");
}

#[test]
fn moe_wide_up_to_32_including_cnt_32() {
    use Canonical::*;
    let Some(g) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return;
    };
    let mut r = Rng(0x7003);
    // Experts:
    // - 0: routed to ALL 32 tokens (cnt == 32 > 16!)
    // - 1: routed ONLY to tokens 0..15 (fragment 0 only!)
    // - 2: routed ONLY to tokens 16..31 (fragment 1 only!)
    // - 3: routed to 17 tokens (0..17 -> crosses 16 boundary by 1!)
    // - 4..10: varying mixes
    let used: Vec<usize> = vec![0, 5, 17, 64, 100, 128, 200, 201, 250, 254, 255];
    let route: Vec<Vec<usize>> = (0..32)
        .map(|t| {
            let mut v = vec![0usize]; // expert 0 -> all 32 tokens (cnt=32)
            v.push(if t < 16 { 1 } else { 2 }); // expert 1 -> frag 0 only; expert 2 -> frag 1 only
            v.push(if t < 17 { 3 } else { 4 }); // expert 3 -> cnt=17
            v.extend([5, 6, 7, 8, if t % 2 == 0 { 9 } else { 10 }]);
            v
        })
        .collect();

    let (n_ff, e) = (256usize, 512usize);
    for c in [Iq4Xs, Q4K, Q5K, Q6K, Q8] {
        let (be, bb) = (c.block_elems() as usize, c.block_bytes() as usize);
        let seg = |s: u8| quant::segments(c).iter().filter(|x| x.0 == s).map(|x| x.2 as usize).sum::<usize>();
        let (cs, ps) = (seg(quant::STREAM_CODES), seg(quant::STREAM_PARAMS));
        let make_w = |rows: usize, k: usize, r: &mut Rng| {
            let blocks = rows * k / be;
            let mut codes = vec![0x5Au8; 256 * blocks * cs];
            let mut params = vec![0x5Au8; 256 * blocks * ps];
            for &eid in &used {
                for b in 0..blocks {
                    let mut raw: Vec<u8> = (0..bb).map(|_| r.bits() as u8).collect();
                    let s = r.sym(3.0).exp2();
                    let mut put = |at: usize, v: f32| raw[at..at + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
                    match c {
                        Q4K | Q5K => { put(0, 1e-4 * s); put(2, 7e-5 * s); }
                        Q6K => put(208, 1e-5 * s),
                        Iq4Xs => put(0, 1e-5 * s),
                        Q8 => put(0, 3e-4 * s),
                        _ => unreachable!(),
                    }
                    let (mut cat, mut pat) = ((eid * blocks + b) * cs, (eid * blocks + b) * ps);
                    for &(stream, off, len) in quant::segments(c) {
                        let (dst, at) = if stream == quant::STREAM_CODES { (&mut codes, &mut cat) } else { (&mut params, &mut pat) };
                        dst[*at..*at + len as usize].copy_from_slice(&raw[off as usize..(off + len) as usize]);
                        *at += len as usize;
                    }
                }
            }
            (buf(&g, &codes), buf(&g, &params))
        };
        let ((gc, gp), (uc, up), (dc, dp)) = (make_w(n_ff, e, &mut r), make_w(n_ff, e, &mut r), make_w(e, n_ff, &mut r));
        let fmt = canonical_moe_fmt(c);

        let x_q: Vec<i8> = (0..32 * e).map(|_| (r.bits() % 255) as i32 as i8).map(|v| v.max(-127)).collect();
        let x_s: Vec<f32> = (0..32 * e / 32).map(|_| r.sym(3.0).exp2() * 1e-2).collect();
        let xs_q: Vec<i8> = (0..256 * n_ff).map(|_| (r.bits() % 255) as i32 as i8).map(|v| v.max(-127)).collect();
        let xs_s: Vec<f32> = (0..256 * n_ff / 32).map(|_| r.sym(3.0).exp2() * 1e-2).collect();
        let rw: Vec<f32> = (0..256).map(|_| r.unit()).collect();

        let run = |t0: usize, m: usize, down_splits: u32| -> (Vec<i8>, Vec<u32>, Vec<u32>) {
            let mut slots: Vec<(usize, u32)> = (0..m)
                .flat_map(|t| route[t0 + t].iter().enumerate().map(move |(i, &ex)| (ex, (t * 8 + i) as u32)))
                .collect();
            slots.sort();
            let mut tab = vec![0u32];
            for (i, s) in slots.iter().enumerate() {
                if i == 0 || slots[i - 1].0 != s.0 {
                    tab.extend([used[s.0] as u32, i as u32, 0]);
                    tab[0] += 1;
                }
                *tab.last_mut().unwrap() += 1;
            }
            let (b_slots, b_tab) = (buf(&g, &slots.iter().map(|s| s.1).collect::<Vec<_>>()), buf(&g, &tab));
            let n = m * 8;
            let (bx, bsa) = (buf(&g, &x_q[t0 * e..][..m * e]), buf(&g, &x_s[t0 * e / 32..][..m * e / 32]));
            let (oq, os) = (guarded(&g, n * n_ff / 4), guarded(&g, n * n_ff / 32));
            let p_gu = pipe_q4_moe_verify_nax(&g, true, fmt, m as u32, 2, &gc, &gp, &bx, &bsa, &b_slots, &b_tab, &uc, &up, &oq, &os).unwrap();
            let pc_gu = PcQ4MoeMm { m: n_ff as u32, k: e as u32, k_exp: 8 };
            go(&g, &p_gu, bytemuck::bytes_of(&pc_gu), n_ff as u32 / VERIFY_NAX_GATE_UP_ROWS, tab[0]);
            let sq = read_words(&g, &oq, n * n_ff / 4);
            let ss = read_words(&g, &os, n * n_ff / 32);
            let (mut q_out, mut sa_out) = (vec![0i8; n * n_ff], vec![0u32; n * n_ff / 32]);
            for (i, s) in slots.iter().enumerate() {
                q_out[s.1 as usize * n_ff..][..n_ff].copy_from_slice(&i8s(&sq)[i * n_ff..][..n_ff]);
                sa_out[s.1 as usize * n_ff / 32..][..n_ff / 32].copy_from_slice(&ss[i * n_ff / 32..][..n_ff / 32]);
            }

            let d_xq: Vec<i8> = slots.iter().flat_map(|s| xs_q[(t0 * 8 + s.1 as usize) * n_ff..][..n_ff].iter().copied()).collect();
            let d_xs: Vec<f32> = slots.iter().flat_map(|s| xs_s[(t0 * 8 + s.1 as usize) * n_ff / 32..][..n_ff / 32].iter().copied()).collect();
            let (bdx, bds, brw, o_dn) = (buf(&g, &d_xq), buf(&g, &d_xs), buf(&g, &rw[t0 * 8..][..n]), guarded(&g, n * e));
            let p_dn = pipe_q4_moe_verify_nax(&g, false, fmt, m as u32, down_splits, &dc, &dp, &bdx, &bds, &b_slots, &b_tab, &brw, &brw, &o_dn, &brw).unwrap();
            let pc_dn = PcQ4MoeMm { m: e as u32, k: n_ff as u32, k_exp: 8 };
            go(&g, &p_dn, bytemuck::bytes_of(&pc_dn), e as u32 / VERIFY_NAX_DOWN_ROWS, tab[0]);
            let dn_out = read_words(&g, &o_dn, n * e);
            (q_out, sa_out, dn_out)
        };

        let ref8: Vec<_> = (0..4).map(|b| run(b * 8, 8, 1)).collect();
        for &(m, ds) in &[(17usize, 1u32), (24, 1), (32, 1), (32, 2)] {
            let (q_out, sa_out, dn_out) = run(0, m, ds);
            for t in 0..m {
                assert_eq!(q_out[t * 8 * n_ff..][..8 * n_ff], ref8[t / 8].0[(t % 8) * 8 * n_ff..][..8 * n_ff], "{c:?} gu q m={m} t={t}");
                assert_eq!(sa_out[t * 8 * n_ff / 32..][..8 * n_ff / 32], ref8[t / 8].1[(t % 8) * 8 * n_ff / 32..][..8 * n_ff / 32], "{c:?} gu sa m={m} t={t}");
                if ds == 1 {
                    assert_eq!(dn_out[t * 8 * e..][..8 * e], ref8[t / 8].2[(t % 8) * 8 * e..][..8 * e], "{c:?} dn m={m} t={t}");
                } else {
                    for (a, b) in f32s(&dn_out[t * 8 * e..][..8 * e]).iter().zip(f32s(&ref8[t / 8].2[(t % 8) * 8 * e..][..8 * e])) {
                        assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{c:?} dn splits={ds} m={m} t={t}: {a} vs {b}");
                    }
                }
            }
        }
    }
    eprintln!("moe_wide_up_to_32_including_cnt_32 OK");
}

/// 16-node tree with depth up to 11 (tests PLE_CONV_ADD d >= 9 AND 16-node ancestor masks!).
const TREE16_PARENTS: [usize; 16] = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 12, 14];
const TREE16_PATH: [usize; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

fn tree16_depth(m: usize) -> usize {
    if m == 0 { 0 } else { 1 + tree16_depth(TREE16_PARENTS[m]) }
}

fn tree16_anc_mask(m: usize) -> u16 {
    if m == 0 { 1 } else { tree16_anc_mask(TREE16_PARENTS[m]) | (1u16 << m) }
}

/// 24-word extended frame for 16-node trees (backward-compatible with 16-word frame for m <= 8).
fn frame16(pos0: usize, used: usize, tree: bool, replay: bool) -> Vec<u32> {
    let mut f = vec![0u32; 24];
    f[0] = pos0 as u32;
    f[1] = 1; // live slot
    f[2] = 2; // n_slots
    f[6] = (if replay { 0x4000_0000 } else { 0x2000_0000 }) | used as u32;
    if tree {
        f[6] |= Q4_RMODE_TREE;
        for m in 0..16 {
            let p = TREE16_PARENTS[m] as u32;
            let d = tree16_depth(m) as u32;
            if m < 8 {
                f[8] |= p << (4 * m);
                f[9] |= d << (4 * m);
            } else {
                f[13] |= p << (4 * (m - 8));
                f[14] |= d << (4 * (m - 8));
            }
            f[16 + m / 2] |= (tree16_anc_mask(m) as u32) << (16 * (m % 2));
        }
        for (k, &node) in TREE16_PATH.iter().enumerate() {
            if k < 8 {
                f[12] |= (node as u32) << (4 * k);
            } else {
                f[15] |= (node as u32) << (4 * (k - 8));
            }
        }
    }
    f
}

#[test]
fn state_steps_m16_linear_and_tree() {
    let Some(g) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return;
    };
    let mut r = Rng(0x7004);

    // 1. GDN verify NAX (`pipe_q4_gdn_verify_nax`) at m = 9, 12, 16 (linear + 16-node tree)
    {
        let (nv, nk, s, layer) = (4usize, 2usize, 128usize, 1usize);
        let conv = (2 * nk + nv) * s;
        let zs = conv + nv * s;
        let slot = 2 * nv * s * s;
        let state: Vec<f16> = (0..2 * slot).map(|_| f16::from_f32(r.sym(0.5))).collect();
        let b_st = buf(&g, &state.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        for &(m, used, tree) in &[(9usize, 9usize, false), (16, 13, false), (16, 16, false), (16, 16, true), (12, 11, true)] {
            let mut qkv: Vec<f32> = (0..m * conv).map(|_| r.sym(1.0)).collect();
            for t in 0..m {
                qkv[t * conv..][..2 * nk * s].iter_mut().for_each(|v| *v *= 0.15);
            }
            let gb: Vec<f32> = (0..2 * m * nv)
                .map(|i| if i / nv % 2 == 0 { -0.05 - r.unit() * 0.2 } else { 0.3 + r.unit() * 0.5 })
                .collect();
            let qkvz: Vec<f32> = (0..m * zs).map(|_| r.sym(3.0)).collect();
            let norm: Vec<f32> = (0..s).map(|_| 1.0 + r.sym(0.3)).collect();

            let mut want = vec![0.0f64; used * nv * s];
            for h in 0..nv {
                let kh = h % nk;
                for j in 0..s {
                    let mut rows: Vec<Vec<f64>> = Vec::new();
                    for t in 0..used {
                        let mut row: Vec<f64> = if t == 0 {
                            state[slot + ((layer * nv + h) * s + j) * s..][..s].iter().map(|v| v.to_f64()).collect()
                        } else {
                            rows[if tree { TREE16_PARENTS[t] } else { t - 1 }].clone()
                        };
                        let x = &qkv[t * conv..][..conv];
                        let d = (gb[2 * t * nv + h] as f64).exp();
                        row.iter_mut().for_each(|v| *v *= d);
                        let k = &x[(nk + kh) * s..][..s];
                        let dl = (x[(2 * nk + h) * s + j] as f64 - row.iter().zip(k).map(|(a, b)| a * *b as f64).sum::<f64>()) * gb[(2 * t + 1) * nv + h] as f64;
                        row.iter_mut().zip(k).for_each(|(v, k)| *v += dl * *k as f64);
                        want[(t * nv + h) * s + j] = row.iter().zip(&x[kh * s..]).map(|(a, b)| a * *b as f64).sum::<f64>() / (s as f64).sqrt();
                        rows.push(row);
                    }
                }
            }
            for (i, head) in want.chunks_mut(s).enumerate() {
                let rms = (head.iter().map(|v| v * v).sum::<f64>() / s as f64 + 1e-6).sqrt();
                for (j, v) in head.iter_mut().enumerate() {
                    *v *= norm[j] as f64 / rms / (1.0 + (-qkvz[i / nv * zs + conv + i % nv * s + j] as f64).exp());
                }
            }
            let b = [&qkv, &gb, &qkvz, &norm].map(|v| buf(&g, v));
            let bf = buf(&g, &frame16(9, used, tree, false));
            let (oq, os) = (guarded(&g, m * nv * s / 4), guarded(&g, m * nv * 4));
            let pc = PcQ4GdnVerify { block: layer as u32, n_v_heads: nv as u32, n_k_heads: nk as u32, z_stride: zs as u32, conv_dim: conv as u32, snap_stride: slot as u32 | 0x8000_0000, eps: 1e-6 };
            let p = pipe_q4_gdn_verify_nax(&g, m as u32, &b[0], &b[1], &b_st, &bf, &b[2], &b[3], &oq, &os).unwrap();
            go(&g, &p, bytemuck::bytes_of(&pc), nv as u32, 1);
            let got_q = read_words(&g, &oq, m * nv * s / 4);
            let got_s = read_words(&g, &os, m * nv * 4);
            check_q8(&format!("gdn_verify_nax m={m} used={used} tree={tree}"), &i8s(&got_q)[..want.len()], &f32s(&got_s)[..want.len() / 32], &want, |_| 5e-5);
        }
    }

    // 2. Index scores NAX (`pipe_q4_idx_score_verify_nax`) at m = 9, 12, 16
    {
        let (ctx, layer, top_blk, hd) = (2088usize, 1usize, 512usize, 128usize);
        let mp = ctx / 4;
        let pool: Vec<f16> = (0..2 * mp * hd).map(|_| f16::from_f32(r.sym(1.5))).collect();
        let b_pool = buf(&g, &pool.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        for &(m, pos0, tree) in &[(9usize, 2052usize, false), (16, 2052, true), (16, ctx - 16, false)] {
            let q: Vec<f32> = (0..m * 4 * hd).map(|_| r.sym(2.0)).collect();
            let (bq, bf, out) = (buf(&g, &q), buf(&g, &frame16(pos0, m, tree, false)), guarded(&g, m * mp));
            let pc = PcQ4Qsa { op: QSA_OP_IDX_SCORE, layer: layer as u32, ctx: ctx as u32, n_head: 4, n_kv: 1, hd: hd as u32, n_rot: 0, top_blk: top_blk as u32, f0: 0.0, f1: 1.0 / (hd as f32).sqrt() };
            let p = pipe_q4_idx_score_verify_nax(&g, m as u32, &bq, &b_pool, &out, &bf).unwrap();
            go(&g, &p, bytemuck::bytes_of(&pc), (mp as u32).div_ceil(32), 1);
            let got = read_words(&g, &out, m * mp);
            for t in 0..m {
                let n = if tree { pos0 / 4 } else { (pos0 + t + 1) / 4 };
                for b in 0..mp {
                    let v = got[t * mp + b];
                    if n <= top_blk || b >= n {
                        assert_eq!(v, 0xABAB_ABAB);
                        continue;
                    }
                    let want: f64 = (0..4).map(|h| (0..hd).map(|i| q[(t * 4 + h) * hd + i] as f64 * pool[(layer * mp + b) * hd + i].to_f64()).sum::<f64>().max(0.0)).sum::<f64>() / (hd as f64).sqrt();
                    assert!((f32::from_bits(v) as f64 - want).abs() < 1e-5 * (1.0 + want), "idx_score m={m} t={t} b={b}");
                }
            }
        }
    }

    // 3. QSA dec NAX (`pipe_q4_qsa_dec_nax_m`) at m = 16 (linear + 16-node tree, FP16 & Q8 KV)
    {
        let (nh, nkv, hd, top_blk, ctx, layer, sk) = (16usize, 2usize, 256usize, 64usize, 1024usize, 1usize, 4usize);
        for kv_q8 in [false, true] {
            let stride = if kv_q8 { 272 } else { 512 };
            let rows = 2 * ctx * 2 * nkv;
            let mut raw = vec![0u8; rows * stride];
            let mut kv = vec![0.0f32; rows * hd];
            for (i, row) in raw.chunks_mut(stride).enumerate() {
                for b in 0..8 {
                    let d = f16::from_f32(1.0 / 127.0 * (0.5 + r.unit()));
                    if kv_q8 { row[2 * b..2 * b + 2].copy_from_slice(&d.to_le_bytes()); }
                    for j in 0..32 {
                        let at = b * 32 + j;
                        kv[i * hd + at] = if kv_q8 {
                            let c = (r.bits() % 255) as i32 - 127;
                            row[16 + at] = c as i8 as u8;
                            f16::from_f32(c as f32 * d.to_f32()).to_f32()
                        } else {
                            let v = f16::from_f32(r.sym(1.0));
                            row[2 * at..2 * at + 2].copy_from_slice(&v.to_le_bytes());
                            v.to_f32()
                        };
                    }
                }
            }
            let b_kv = buf(&g, &raw);
            for &(pos0, used, tree) in &[(200usize, 16usize, false), (401, 16, true), (401, 13, true)] {
                let m = 16usize;
                let q: Vec<f32> = (0..m * nh * hd).map(|_| r.sym(1.0)).collect();
                let pools = |t: usize| if tree { pos0 / 4 } else { (pos0 + t + 1) / 4 };
                let mut sel = vec![0u32; m * top_blk];
                for t in 0..m {
                    let n = pools(t);
                    if n > top_blk {
                        for i in 0..top_blk { sel[t * top_blk + i] = ((i * n) / top_blk) as u32; }
                    }
                }
                let (bq, bsel, bf) = (buf(&g, &q), buf(&g, &sel), buf(&g, &frame16(pos0, used, tree, false)));
                let (no, nl) = (m * sk * nh * hd, m * sk * nh * 2);
                let (o, ml) = (guarded(&g, no), guarded(&g, nl));
                let scale = 1.0 / (hd as f32).sqrt();
                let pc = PcQ4QsaDecXmx { layer: layer as u32, ctx: ctx as u32, n_head: nh as u32, n_kv: nkv as u32, top_blk: top_blk as u32, split_k: sk as u32, scale };
                let p = pipe_q4_qsa_dec_nax_m(&g, m as u32, kv_q8, &bq, &b_kv, &bsel, &o, &ml, &bf).unwrap();
                go(&g, &p, bytemuck::bytes_of(&pc), sk as u32, (m * nkv) as u32);
                let (o_w, ml_w) = (read_words(&g, &o, no), read_words(&g, &ml, nl));
                let (ov, mlv) = (f32s(&o_w), f32s(&ml_w));
                for t in 0..used {
                    let n = pools(t);
                    let last = if tree { pos0 + used - 1 } else { pos0 + t };
                    let mut at: Vec<usize> = if n > top_blk { sel[t * top_blk..][..top_blk].iter().flat_map(|&b| (0..4).map(move |i| b as usize * 4 + i)).collect() } else { vec![] };
                    at.extend(if n > top_blk { n * 4 } else { 0 }..=last);
                    at.retain(|&p| !tree || p < pos0 || ((tree16_anc_mask(t) >> (p - pos0)) & 1 == 1));
                    for h in (0..nh).step_by(4) {
                        let row = |p: usize, part: usize| &kv[(((layer * ctx + p) * 2 + part) * nkv + h / 8) * hd..][..hd];
                        let qh = &q[(t * nh + h) * hd..][..hd];
                        let s: Vec<f64> = at.iter().map(|&p| qh.iter().zip(row(p, 0)).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale as f64).collect();
                        let top = s.iter().cloned().fold(f64::MIN, f64::max);
                        let total: f64 = s.iter().map(|v| (v - top).exp()).sum();
                        let part = |i: usize| (t * sk + i) * nh + h;
                        let best = (0..sk).filter(|&i| mlv[part(i) * 2 + 1] > 0.0).map(|i| mlv[part(i) * 2] as f64).fold(f64::MIN, f64::max);
                        let f = |i: usize| if mlv[part(i) * 2 + 1] > 0.0 { (mlv[part(i) * 2] as f64 - best).exp() } else { 0.0 };
                        let sum: f64 = (0..sk).map(|i| mlv[part(i) * 2 + 1] as f64 * f(i)).sum();
                        for d in (0..hd).step_by(19) {
                            let want: f64 = at.iter().zip(&s).map(|(&p, v)| (v - top).exp() / total * row(p, 1)[d] as f64).sum();
                            let got: f64 = (0..sk).map(|i| ov[part(i) * hd + d] as f64 * f(i)).sum::<f64>() / sum;
                            assert!((got - want).abs() < 2e-3, "qsa_dec_nax_m=16 q8={kv_q8} pos0={pos0} tree={tree} t={t} h={h} d={d}: got {got}, want {want}");
                        }
                    }
                }
            }
        }
    }

    // 4. PLE_CONV_ADD & GDN_CONV_SILU at BATCH_M=16 with 16-node tree (depth up to 11 -> tests d >= 9 in PLE_CONV_ADD!)
    {
        let ch = 64usize;
        let m = 16usize;
        let x: Vec<f32> = (0..m * ch).map(|_| r.sym(1.5)).collect();
        let w: Vec<f32> = (0..ch * 4).map(|_| r.sym(0.5)).collect();
        let hist9: Vec<f32> = (0..2 * ch * 9).map(|_| r.sym(1.0)).collect();
        let gated: Vec<f32> = (0..m * ch).map(|_| r.sym(1.0)).collect();
        let res0: Vec<f32> = (0..m * ch).map(|_| r.sym(1.0)).collect();
        let mut res_g: Vec<u32> = bytemuck::cast_slice(&res0).to_vec();
        res_g.extend(std::iter::repeat_n(0xABAB_ABABu32, GUARD));
        let (bx, bw, bh, bg, bres, bf) = (buf(&g, &x), buf(&g, &w), buf(&g, &hist9), buf(&g, &gated), buf(&g, &res_g), buf(&g, &frame16(20, m, true, false)));
        let p = pipe_q4_op(&g, Q4_OP_PLE_CONV_ADD, m as u32, &bx, &bw, &bh, &bg, &bres, &bf).unwrap();
        go(&g, &p, &q4_op_push(Q4_OP_PLE_CONV_ADD, ch as u32, (ch * 9) as u32, 0, 0, 0, 0.0, 0.0), 1, 1);
        let got_res = read_words(&g, &bres, m * ch);
        let got_res_f = f32s(&got_res);
        for c in 0..ch {
            let ih = &hist9[ch * 9 + c * 9..][..9];
            let wc = &w[c * 4..][..4];
            for t in 0..m {
                let d = tree16_depth(t);
                let anc = |steps: usize| {
                    let mut a = t;
                    for _ in 0..steps { a = TREE16_PARENTS[a]; }
                    a
                };
                let t0 = if d < 9 { ih[d] } else { x[anc(9) * ch + c] };
                let t1 = if d < 6 { ih[d + 3] } else { x[anc(6) * ch + c] };
                let t2 = if d < 3 { ih[d + 6] } else { x[anc(3) * ch + c] };
                let acc = t0 * wc[0] + t1 * wc[1] + t2 * wc[2] + x[t * ch + c] * wc[3];
                let want = res0[t * ch + c] + gated[t * ch + c] + acc / (1.0 + (-acc).exp());
                assert!((got_res_f[t * ch + c] - want).abs() < 1e-5, "PLE_CONV_ADD m=16 tree c={c} t={t} d={d}: got {}, want {want}", got_res_f[t * ch + c]);
            }
        }

        // GDN_CONV_SILU tree M=16
        let hist3: Vec<f32> = (0..2 * ch * 3).map(|_| r.sym(1.0)).collect();
        let (bh3, bout, dummy) = (buf(&g, &hist3), guarded(&g, m * ch), buf(&g, &[0u32; 16]));
        let p_g = pipe_q4_op(&g, Q4_OP_GDN_CONV_SILU, m as u32, &bx, &bw, &bh3, &bout, &dummy, &bf).unwrap();
        go(&g, &p_g, &q4_op_push(Q4_OP_GDN_CONV_SILU, ch as u32, 0, ch as u32, (ch * 3) as u32, 0, 0.0, 0.0), 1, 1);
        let got_g = read_words(&g, &bout, m * ch);
        let got_gf = f32s(&got_g);
        for c in 0..ch {
            let ih = &hist3[ch * 3 + c * 3..][..3];
            let wc = &w[c * 4..][..4];
            for t in 0..m {
                let d = tree16_depth(t);
                let p1 = TREE16_PARENTS[t];
                let p2 = TREE16_PARENTS[p1];
                let p3 = TREE16_PARENTS[p2];
                let (h0, h1, h2) = match d {
                    0 => (ih[0], ih[1], ih[2]),
                    1 => (ih[1], ih[2], x[p1 * ch + c]),
                    2 => (ih[2], x[p2 * ch + c], x[p1 * ch + c]),
                    _ => (x[p3 * ch + c], x[p2 * ch + c], x[p1 * ch + c]),
                };
                let y = h0 * wc[0] + h1 * wc[1] + h2 * wc[2] + x[t * ch + c] * wc[3];
                let want = y / (1.0 + (-y).exp());
                assert!((got_gf[t * ch + c] - want).abs() < 1e-5, "GDN_CONV_SILU m=16 tree c={c} t={t} d={d}");
            }
        }
    }

    eprintln!("state_steps_m16_linear_and_tree OK");
}
