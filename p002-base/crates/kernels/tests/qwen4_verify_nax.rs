#![cfg(target_os = "macos")]
//! The M5+ kernels of a Qwen4 verify pass (`qwen4_verify_nax.metal`) against the CPU: the delta rule for linear and
//! branched drafts and for fewer tokens than the graph is built for, the hyper-connection mix and the MoE sum. Skips
//! without Neural Accelerators.
//! Its dense tiles are covered by `model`'s `dense_verify_projections_match_cpu`, its MoE tiles by `qwen4_moe_mm_metal`.

use kernels::qwen4::*;
use vk::{Buf, Gpu, Item};

const S: usize = 128;
const NV: usize = 4;
const NK: usize = 2;
const CONV: usize = (2 * NK + NV) * S;
const BLOCK: usize = 1;

fn try_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    let g = Gpu::new().ok().filter(verify_nax_ok);
    if g.is_none() && std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
        panic!("LUNATIC_REQUIRE_GPU=1 but verify_nax_ok(Gpu::new()) failed");
    }
    g
}

/// Uniform in `-scale ..= scale`.
fn rng() -> impl FnMut(f32) -> f32 {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    move |scale| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 20) % 2001) as f32 / 1000.0 * scale - scale
    }
}

fn upload(gpu: &Gpu, b: &[u8]) -> Buf {
    let buf = gpu.alloc(b.len() as u64).unwrap();
    gpu.write_buf(&buf, b).unwrap();
    buf
}

fn read<T: bytemuck::Pod>(gpu: &Gpu, buf: &Buf, n: usize) -> Vec<T> {
    let mut v = vec![T::zeroed(); n];
    gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

/// `got` within `tol` of `want`, relative to its largest value; `q8`/`sa` the Q8_0 form of `got`.
fn check(name: &str, got: &[f32], want: &[f32], tol: f32, q8: &[i8], sa: &[f32]) {
    let top = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol * top, "{name}[{i}]: got {g}, want {w}");
        let d = sa[i / 32];
        assert!((q8[i] as f32 * d - g).abs() <= 0.501 * d, "{name}[{i}]: {g} quantized to {} * {d}", q8[i]);
    }
}

#[test]
fn hyper_connection_mix_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rnd = rng();
    let (n, k) = (96usize, 256usize);
    for m in [2usize, 4, 7, 8, 16, 24] {
        let codes: Vec<i8> = (0..4 * n * k).map(|_| rnd(127.0) as i8).collect();
        let scales: Vec<half::f16> = (0..4 * n * k / 32).map(|_| half::f16::from_f32(6e-4 + rnd(3e-4))).collect();
        let x: Vec<i8> = (0..m * k).map(|_| rnd(127.0) as i8).collect();
        let sa: Vec<f32> = (0..m * k / 32).map(|_| 0.01 + rnd(0.005)).collect();
        let xn: Vec<f32> = (0..m * 4 * n).map(|_| rnd(3.0)).collect();
        let mut want = vec![0.0f32; m * n];
        for (i, w) in want.iter_mut().enumerate() {
            let (t, c) = (i / n, i % n);
            *w = (0..4).map(|s| {
                let r = s * n + c;
                let g: f64 = (0..k).map(|j| {
                    let (a, b) = (codes[r * k + j] as f64 * scales[(r * k + j) / 32].to_f64(), x[t * k + j] as f64 * sa[(t * k + j) / 32] as f64);
                    a * b
                }).sum();
                xn[(t * 4 + s) * n + c] / (1.0 + (-g as f32).exp())
            }).sum::<f32>() * 0.25;
        }
        let nan = |bytes: usize| upload(&gpu, &vec![0xFFu8; bytes]);
        let (cur, q8, qs) = (nan(m * n * 4), nan(m * n), nan(m * n / 8));
        let scale_bits: Vec<u16> = scales.iter().map(|v| v.to_bits()).collect();
        // A pipe holds addresses: the buffers must outlive the run.
        let input = [bytemuck::cast_slice(&codes), bytemuck::cast_slice(&scale_bits), bytemuck::cast_slice(&x), bytemuck::cast_slice(&sa), bytemuck::cast_slice(&xn)]
            .map(|b: &[u8]| upload(&gpu, b));
        let p = pipe_q4_hc_mix_verify_nax(&gpu, m as u32, &input[0], &input[1], &input[2], &input[3], &input[4], &cur, &q8, &qs).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p, &q4_op_push(Q4_OP_HC_UP_MIX_VERIFY, n as u32, k as u32, 0, 0, 0, 0.25, 0.0), n as u32 / 32, 1, false)], 1).unwrap();
        let got: Vec<f32> = read(&gpu, &cur, m * n);
        check(&format!("hyper-connection mix m={m}"), &got, &want, 2e-6, &read(&gpu, &q8, m * n), &read(&gpu, &qs, m * n / 32));

        // Also test fused `lo_silu` + `inject_w` path (`pc.a2 = stride = k + 4`, `pc.a3 = 4`).
        let stride = k + 4;
        let lo_inj: Vec<f32> = (0..m * stride).map(|_| rnd(2.0)).collect();
        let mut x_f = vec![0i8; m * k];
        let mut sa_f = vec![0.0f32; m * k / 32];
        let mut want_inj = vec![0.0f32; m * 4];
        for t in 0..m {
            for b in 0..k / 32 {
                let mut vals = [0.0f32; 32];
                let mut amax = 0.0f32;
                for i in 0..32 {
                    let v = lo_inj[t * stride + b * 32 + i] * 0.25;
                    vals[i] = v / (1.0 + (-v).exp());
                    amax = amax.max(vals[i].abs());
                }
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                sa_f[t * (k / 32) + b] = amax / 127.0;
                for i in 0..32 {
                    x_f[t * k + b * 32 + i] = (vals[i] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
            for s in 0..4 {
                let iv = lo_inj[t * stride + k + s] * 0.25;
                want_inj[t * 4 + s] = 2.0 / (1.0 + (-iv).exp());
            }
        }
        let mut want_f = vec![0.0f32; m * n];
        for (i, w) in want_f.iter_mut().enumerate() {
            let (t, c) = (i / n, i % n);
            *w = (0..4).map(|s| {
                let r = s * n + c;
                let g: f64 = (0..k).map(|j| {
                    let (a, b) = (codes[r * k + j] as f64 * scales[(r * k + j) / 32].to_f64(), x_f[t * k + j] as f64 * sa_f[(t * k + j) / 32] as f64);
                    a * b
                }).sum();
                xn[(t * 4 + s) * n + c] / (1.0 + (-g as f32).exp())
            }).sum::<f32>() * 0.25;
        }
        let b_lo = upload(&gpu, bytemuck::cast_slice(&lo_inj));
        let b_inj = nan(m * 4 * 4);
        let (cur2, q82, qs2) = (nan(m * n * 4), nan(m * n), nan(m * n / 8));
        let p2 = pipe_q4_hc_mix_verify_nax(&gpu, m as u32, &input[0], &input[1], &b_lo, &b_inj, &input[4], &cur2, &q82, &qs2).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p2, &q4_op_push(Q4_OP_HC_UP_MIX_VERIFY, n as u32, k as u32, stride as u32, 4, 0, 0.25, 0.0), n as u32 / 32, 1, false)], 1).unwrap();
        let got_f: Vec<f32> = read(&gpu, &cur2, m * n);
        check(&format!("hyper-connection fused mix m={m}"), &got_f, &want_f, 5e-5, &read(&gpu, &q82, m * n), &read(&gpu, &qs2, m * n / 32));
        let got_inj: Vec<f32> = read(&gpu, &b_inj, m * 4);
        for (i, (g, w)) in got_inj.iter().zip(&want_inj).enumerate() {
            assert!((g - w).abs() < 1e-5, "inject_w m={m}[{i}]: got {g}, want {w}");
        }
    }
}

#[test]
fn combine_and_norm_match_cpu() {
    let Some(gpu) = try_gpu() else { return };
    // The experts' sum with the shared expert behind its gate, then the mixer's output, which is one plain addend.
    for m in [3, 16] {
        combine(&gpu, true, m);
        combine(&gpu, false, m);
    }
}

fn combine(gpu: &Gpu, moe: bool, m: usize) {
    let mut rnd = rng();
    const N: usize = 2048;
    let (k_exp, eps) = (5usize, 1e-6f32);
    let mut v = |len: usize, scale: f32| -> Vec<f32> { (0..len).map(|_| rnd(scale)).collect() };
    let (down, sh_down, cur, gate_w) = (v(m * k_exp * N, 0.2), v(m * N, 0.5), v(m * N, 1.0), v(N, 0.02));
    let (inject, res, norm) = (v(m * 4, 1.5), v(m * 4 * N, 2.0), v(4 * N, 1.0));
    let (mut want_res, mut want_xn) = (vec![0.0f32; m * 4 * N], vec![0.0f32; m * 4 * N]);
    for t in 0..m {
        let g: f32 = (0..N).map(|i| cur[t * N + i] * gate_w[i]).sum();
        let g = 1.0 / (1.0 + (-g).exp());
        for s in 0..4 {
            let at = (t * 4 + s) * N;
            for i in 0..N {
                let sum: f32 = if !moe { sh_down[t * N + i] } else { (0..k_exp).map(|e| down[(t * k_exp + e) * N + i]).sum::<f32>() + g * sh_down[t * N + i] };
                want_res[at + i] = res[at + i] + sum * inject[t * 4 + s];
            }
            let ms = want_res[at..][..N].iter().map(|v| v * v).sum::<f32>() / N as f32;
            for i in 0..N {
                want_xn[at + i] = want_res[at + i] / (ms + eps).sqrt() * norm[s * N + i];
            }
        }
    }
    let up = |v: &[f32]| upload(gpu, bytemuck::cast_slice(v));
    let (b_res, xn, q8, sa) = (up(&res), up(&vec![f32::NAN; m * 4 * N]), upload(gpu, &vec![0xFFu8; m * 4 * N]), up(&vec![f32::NAN; m * 4 * N / 32]));
    let input = [&down, &sh_down, &cur, &gate_w, &inject, &norm].map(|v| up(v));
    let all = [&input[0], &input[1], &input[2], &input[3], &input[4], &b_res, &input[5], &xn, &q8, &sa];
    let mixer = [&b_res, &input[1], &input[4], &input[5], &xn, &q8, &sa];
    let p = pipe_q4_combine_norm_verify(gpu, if moe { &all } else { &mixer }).unwrap();
    let push = q4_op_push(0, N as u32, k_exp as u32, 4, 0, 0, eps, 0.0);
    gpu.run_items(&[Item::Dispatch2(&p, &push, 4, m as u32, false)], 1).unwrap();
    let got: Vec<f32> = read(gpu, &b_res, m * 4 * N);
    assert!(got.iter().zip(&want_res).all(|(g, w)| (g - w).abs() < 1e-5), "residual");
    check("next norm", &read::<f32>(gpu, &xn, m * 4 * N), &want_xn, 1e-5, &read(gpu, &q8, m * 4 * N), &read(gpu, &sa, m * 4 * N / 32));
}

#[test]
fn gdn_verify_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rnd = rng();
    let up = |b: &[u8]| upload(&gpu, b);
    let slot_elems = 2 * NV * S * S; // two blocks a slot
    let state: Vec<half::f16> = (0..2 * slot_elems).map(|_| half::f16::from_f32(rnd(0.5))).collect();
    let b_state = up(bytemuck::cast_slice(&state.iter().map(|v| v.to_bits()).collect::<Vec<u16>>()));
    // (tokens the graph is built for, tokens in use, parents of a branched draft)
    for (m, used, parents) in [(2, 2, None), (4, 3, None), (8, 8, None), (8, 6, None), (8, 8, Some([0usize, 0, 0, 1, 1, 2, 3, 6])), (4, 4, Some([0, 0, 0, 1, 0, 0, 0, 0]))] {
        let mut qkv: Vec<f32> = (0..m * CONV).map(|_| rnd(1.0)).collect();
        for t in 0..m {
            // Keys and queries are RMS-normed in the engine: unit scale over sqrt(S).
            qkv[t * CONV..][..2 * NK * S].iter_mut().for_each(|v| *v *= 0.15);
        }
        // [ln decay | gate] per token and head.
        let gb: Vec<f32> = (0..2 * m * NV).map(|i| if i / NV % 2 == 0 { -0.05 - rnd(0.02).abs() } else { 0.5 + rnd(0.4) }).collect();
        let mut frame = vec![0u32; 16];
        frame[1] = 1; // state slot
        frame[2] = 2;
        frame[6] = 0x2000_0000 | used as u32;
        if let Some(p) = parents {
            frame[6] |= Q4_RMODE_TREE;
            frame[8] = p.iter().enumerate().map(|(i, &p)| (p as u32) << (4 * i)).sum();
        }
        let mut want = vec![0.0f32; used * NV * S];
        for h in 0..NV {
            let kh = h % NK;
            for j in 0..S {
                let mut rows: Vec<Vec<f32>> = Vec::new();
                for t in 0..used {
                    let base = slot_elems + ((BLOCK * NV + h) * S + j) * S;
                    let mut row: Vec<f32> = match t {
                        0 => state[base..][..S].iter().map(|v| v.to_f32()).collect(),
                        _ => rows[parents.map_or(t - 1, |p| p[t])].clone(),
                    };
                    let x = &qkv[t * CONV..][..CONV];
                    let (q, k) = (&x[kh * S..][..S], &x[(NK + kh) * S..][..S]);
                    let d = gb[2 * t * NV + h].exp();
                    row.iter_mut().for_each(|v| *v *= d);
                    let dk: f32 = row.iter().zip(k).map(|(a, b)| a * b).sum();
                    let dl = (x[(2 * NK + h) * S + j] - dk) * gb[(2 * t + 1) * NV + h];
                    row.iter_mut().zip(k).for_each(|(v, k)| *v += dl * k);
                    want[(t * NV + h) * S + j] = row.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() / (S as f32).sqrt();
                    rows.push(row);
                }
            }
        }
        // The head's RMS norm, its weights, the sigmoid gate and Q8_0.
        let (z_stride, eps) = (CONV + NV * S, 1e-6f32);
        let qkvz: Vec<f32> = (0..m * z_stride).map(|_| rnd(3.0)).collect();
        let norm: Vec<f32> = (0..S).map(|_| 1.0 + rnd(0.3)).collect();
        for (i, head) in want.chunks_mut(S).enumerate() {
            let sc = 1.0 / (head.iter().map(|v| v * v).sum::<f32>() / S as f32 + eps).sqrt();
            for (j, v) in head.iter_mut().enumerate() {
                *v *= sc * norm[j] / (1.0 + (-qkvz[i / NV * z_stride + CONV + i % NV * S + j]).exp());
            }
        }
        let input = [&qkv, &gb, &qkvz, &norm].map(|v| up(bytemuck::cast_slice(v)));
        let b_frame = up(bytemuck::cast_slice(&frame));
        let (q8, sa) = (up(&vec![0u8; m * NV * S]), up(bytemuck::cast_slice(&vec![f32::NAN; m * NV * S / 32])));
        let pc = PcQ4GdnVerify { block: BLOCK as u32, n_v_heads: NV as u32, n_k_heads: NK as u32, z_stride: z_stride as u32, conv_dim: CONV as u32, snap_stride: slot_elems as u32 | 0x8000_0000, eps };
        let p = pipe_q4_gdn_verify_nax(&gpu, m as u32, &input[0], &input[1], &b_state, &b_frame, &input[2], &input[3], &q8, &sa).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), NV as u32, 1, false)], 1).unwrap();
        let (q8, sa): (Vec<i8>, Vec<f32>) = (read(&gpu, &q8, want.len()), read(&gpu, &sa, want.len() / 32));
        for (i, w) in want.iter().enumerate() {
            let (g, d) = (q8[i] as f32 * sa[i / 32], sa[i / 32]);
            assert!((g - w).abs() <= 0.5 * d + 2e-5, "GDN verify m={m} used={used} tree={} at {i}: got {g}, want {w}", parents.is_some());
        }
    }
}

#[test]
fn routing_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rnd = rng();
    for m in [2usize, 3, 4, 8] {
        // Few distinct values make ties, which go to the lower expert; tokens share most of their favourites.
        let shared: Vec<f32> = (0..256).map(|_| (rnd(1.0) * 6.0).round()).collect();
        let logits: Vec<f32> = (0..m * 256).map(|i| shared[i % 256] + (rnd(1.0) * 2.0).round() * 0.5).collect();
        let mut chosen: Vec<(usize, usize)> = Vec::new(); // (expert, slot)
        let mut want_w = Vec::new();
        for t in 0..m {
            let l = &logits[t * 256..][..256];
            let mut order: Vec<usize> = (0..256).collect();
            order.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
            let e: Vec<f32> = order[..8].iter().map(|&i| l[i].exp()).collect();
            want_w.extend(e.iter().map(|v| v / e.iter().sum::<f32>() * 1.5));
            chosen.extend(order[..8].iter().enumerate().map(|(r, &e)| (e, t * 8 + r)));
        }
        chosen.sort_unstable();
        let nan = |n: usize| upload(&gpu, &vec![0xFFu8; n * 4]);
        let (b_l, w, slots, ttab, grids) = (upload(&gpu, bytemuck::cast_slice(&logits)), nan(m * 8), nan(m * 8), nan(1 + 3 * m * 8), nan(8));
        let p = pipe_q4_route_verify(&gpu, m as u32, &b_l, &w, &slots, &ttab, &grids).unwrap();
        let push = q4_op_push(Q4_OP_ROUTE_VERIFY, 0, 0, 0, 0, 16 | 32 << 16, 1.5, 0.0);
        gpu.run_items(&[Item::Dispatch2(&p, &push, 1, 1, false)], 1).unwrap();
        for (g, w) in read::<f32>(&gpu, &w, m * 8).iter().zip(&want_w) {
            assert!((g - w).abs() < 1e-5, "routing weight m={m}: got {g}, want {w}");
        }
        assert_eq!(read::<u32>(&gpu, &slots, m * 8), chosen.iter().map(|c| c.1 as u32).collect::<Vec<_>>(), "m={m}");
        let mut want: Vec<u32> = vec![0];
        for (i, c) in chosen.iter().enumerate() {
            if i == 0 || chosen[i - 1].0 != c.0 {
                want.extend([c.0 as u32, i as u32, 0]);
                want[0] += 1;
            }
            *want.last_mut().unwrap() += 1;
        }
        assert_eq!(read::<u32>(&gpu, &ttab, want.len()), want, "m={m}");
        let g = read::<u32>(&gpu, &grids, 7);
        assert_eq!([g[0], g[1], g[2], g[4], g[5], g[6]], [16, want[0], 1, 32, want[0], 1]);
    }
}

/// `[pos0, slot, slots, .., rmode, .., ancestor masks at 10 and 11]` as the engine stages it.
fn frame(pos0: usize, tokens: usize, ancestors: Option<[u8; 8]>) -> Vec<u32> {
    let mut f = vec![0u32; 16];
    f[0] = pos0 as u32;
    f[6] = 0x2000_0000 | tokens as u32;
    if let Some(a) = ancestors {
        f[6] |= Q4_RMODE_TREE;
        (f[10], f[11]) = (u32::from_le_bytes(a[..4].try_into().unwrap()), u32::from_le_bytes(a[4..].try_into().unwrap()));
    }
    f
}

const TREE: [u8; 8] = [0b1, 0b11, 0b101, 0b1011, 0b10011, 0b100101, 0b1001011, 0b11001011];

#[test]
fn index_scores_match_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rnd = rng();
    let (ctx, layer, top_blk, hd) = (2048usize, 1usize, 16usize, 128usize);
    let max_pool = ctx / 4;
    let pool: Vec<f32> = (0..2 * max_pool * hd).map(|_| half::f16::from_f32(rnd(0.3)).to_f32()).collect();
    let b_pool = upload(&gpu, bytemuck::cast_slice(&pool.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect::<Vec<_>>()));
    // At the start of sparse attention, in the middle and on the last block.
    for (m, pos0, tree) in [(2usize, 66usize, false), (4, 1000, false), (8, 1001, false), (8, 1001, true), (8, ctx - 8, false)] {
        let q: Vec<f32> = (0..m * 4 * hd).map(|_| rnd(0.3)).collect();
        let (b_q, b_f) = (upload(&gpu, bytemuck::cast_slice(&q)), upload(&gpu, bytemuck::cast_slice(&frame(pos0, m, tree.then_some(TREE)))));
        let out = upload(&gpu, bytemuck::cast_slice(&vec![-1.0f32; m * max_pool]));
        let pc = PcQ4Qsa { op: QSA_OP_IDX_SCORE, layer: layer as u32, ctx: ctx as u32, n_head: 4, n_kv: 1, hd: hd as u32, n_rot: 0, top_blk: top_blk as u32, f0: 0.0, f1: 1.0 / (hd as f32).sqrt() };
        let p = pipe_q4_idx_score_verify_nax(&gpu, m as u32, &b_q, &b_pool, &out, &b_f).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), max_pool as u32 / 32, 1, false)], 1).unwrap();
        let got: Vec<f32> = read(&gpu, &out, m * max_pool);
        for t in 0..m {
            let n = if tree { pos0 / 4 } else { (pos0 + t + 1) / 4 };
            for b in 0..max_pool {
                let want = if n <= top_blk || b >= n {
                    -1.0 // left alone
                } else {
                    let dot = |h: usize| -> f32 { (0..hd).map(|i| q[(t * 4 + h) * hd + i] * pool[(layer * max_pool + b) * hd + i]).sum() };
                    (0..4).map(|h| dot(h).max(0.0)).sum::<f32>() * pc.f1
                };
                let g = got[t * max_pool + b];
                assert!((g - want).abs() < 2e-6, "index score m={m} pos0={pos0} tree={tree} token {t} block {b}: got {g}, want {want}");
            }
        }
    }
}

#[test]
fn sparse_attention_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rnd = rng();
    let (ctx, layer, top_blk) = (2048usize, 1usize, 64usize);
    let (nh, nkv, hd) = (16usize, 2usize, 256usize);
    let rows = 2 * ctx * 2 * nkv; // two layers of [position][keys | values][kv head]
    for kv_q8 in [false, true] {
        let mut kv = vec![0.0f32; rows * hd];
        let mut raw: Vec<u8> = Vec::new();
        for r in 0..rows {
            let v: Vec<f32> = (0..hd).map(|_| rnd(1.0)).collect();
            if kv_q8 {
                let d: Vec<half::f16> = v.chunks(32).map(|c| half::f16::from_f32(c.iter().fold(0.0f32, |a, x| a.max(x.abs())) / 127.0)).collect();
                raw.extend(d.iter().flat_map(|d| d.to_le_bytes()));
                for (i, x) in v.iter().enumerate() {
                    let c = (x / d[i / 32].to_f32()).round().clamp(-127.0, 127.0) as i8;
                    raw.push(c as u8);
                    kv[r * hd + i] = c as f32 * d[i / 32].to_f32();
                }
            } else {
                for (i, x) in v.iter().enumerate() {
                    let h = half::f16::from_f32(*x);
                    raw.extend(h.to_le_bytes());
                    kv[r * hd + i] = h.to_f32();
                }
            }
        }
        let b_kv = upload(&gpu, &raw);
        // Few rows, dense, the last dense position, sparse with and without an unpooled tail, and branched drafts.
        // One part per head runs several steps of 128 rows in a threadgroup, 8 parts one at most.
        for (m, pos0, tree, sk) in [
            (2usize, 5usize, false, 8usize), (8, 200, false, 8), (4, 256, false, 8), (8, 1501, false, 8), (8, 201, true, 8), (8, 1501, true, 8),
            (8, 255, false, 1), (8, 1501, false, 1), (8, 1501, true, 2),
        ] {
            let q: Vec<f32> = (0..m * nh * hd).map(|_| rnd(1.0)).collect();
            let row_count = |t: usize| if tree { pos0 + m } else { pos0 + t + 1 };
            let pools = |t: usize| if tree { pos0 / 4 } else { row_count(t) / 4 };
            let mut sel = vec![0u32; m * top_blk];
            for t in 0..m {
                let step = pools(t) / top_blk;
                (0..top_blk).for_each(|i| sel[t * top_blk + i] = (i * step.max(1) + (t + i) % step.max(1)) as u32);
            }
            let scale = 1.0 / (hd as f32).sqrt();
            let input = [bytemuck::cast_slice(&q), bytemuck::cast_slice(&sel), bytemuck::cast_slice(&frame(pos0, m, tree.then_some(TREE)))].map(|b: &[u8]| upload(&gpu, b));
            let (o, ml) = (upload(&gpu, &vec![0xFFu8; m * sk * nh * hd * 4]), upload(&gpu, &vec![0xFFu8; m * sk * nh * 8]));
            let pc = PcQ4QsaDecXmx { layer: layer as u32, ctx: ctx as u32, n_head: nh as u32, n_kv: nkv as u32, top_blk: top_blk as u32, split_k: sk as u32, scale };
            let p = pipe_q4_qsa_dec_nax(&gpu, kv_q8, &input[0], &b_kv, &input[1], &o, &ml, &input[2]).unwrap();
            gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), sk as u32, (m * nkv) as u32, false)], 1).unwrap();
            let (o, ml): (Vec<f32>, Vec<f32>) = (read(&gpu, &o, m * sk * nh * hd), read(&gpu, &ml, m * sk * nh * 2));
            for t in 0..m {
                let sparse = pools(t) > top_blk;
                let mut at: Vec<usize> = if sparse { sel[t * top_blk..][..top_blk].iter().flat_map(|&b| (0..4).map(move |i| b as usize * 4 + i)).collect() } else { Vec::new() };
                at.extend(if sparse { pools(t) * 4 } else { 0 }..row_count(t));
                at.retain(|&r| !tree || r < pos0 || TREE[t] >> (r - pos0) & 1 == 1);
                for h in 0..nh {
                    let row = |r: usize, part: usize| &kv[(((layer * ctx + r) * 2 + part) * nkv + h / 8) * hd..][..hd];
                    let s: Vec<f32> = at.iter().map(|&r| q[(t * nh + h) * hd..][..hd].iter().zip(row(r, 0)).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                    let top = s.iter().cloned().fold(f32::MIN, f32::max);
                    let sum: f32 = s.iter().map(|v| (v - top).exp()).sum();
                    // Joining the parts as operator 1 does.
                    let part = |i: usize| (t * sk + i) * nh + h;
                    let best = (0..sk).filter(|&i| ml[part(i) * 2 + 1] > 0.0).map(|i| ml[part(i) * 2]).fold(f32::MIN, f32::max);
                    let weight = |i: usize| if ml[part(i) * 2 + 1] > 0.0 { (ml[part(i) * 2] - best).exp() } else { 0.0 };
                    let total: f32 = (0..sk).map(|i| ml[part(i) * 2 + 1] * weight(i)).sum();
                    for d in (0..hd).step_by(5) {
                        let want: f32 = at.iter().zip(&s).map(|(&r, v)| (v - top).exp() / sum * row(r, 1)[d]).sum();
                        let got: f32 = (0..sk).map(|i| o[part(i) * hd + d] * weight(i)).sum::<f32>() / total;
                        assert!((got - want).abs() < 2e-3, "attention kv_q8={kv_q8} m={m} pos0={pos0} tree={tree} parts={sk} token {t} head {h} dim {d}: got {got}, want {want}");
                    }
                }
            }
        }
    }
}

#[test]
fn gdn_conv_qk_gb_verify_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rnd = rng();
    for &(nk, nv, layer_idx, use_rec, fr6_zero) in &[
        (4usize, 8usize, 0usize, false, false),
        (16usize, 32usize, 29usize, true, true),
    ] {
        let (hd, eps) = (128usize, 1e-6f32);
        let conv_dim = (2 * nk + nv) * hd;
        let qkvz_dim = conv_dim + nv * hd;
        let n_layers = layer_idx + 1;
        let conv_elems = n_layers * conv_dim * 3;
        let layer_conv_off = layer_idx * conv_dim * 3;
        for &(m, used, tree, replay) in &[
            (1usize, 1usize, false, false),
            (1, 1, false, false),
            (1, 1, false, false),
            (1, 1, false, false),
            (1, 1, false, false),
            (4, 3, false, false),
            (8, 8, true, false),
            (8, 5, true, true),
            (16, 12, true, false),
            (16, 10, true, true),
        ] {
            let qkvz: Vec<f32> = (0..m * qkvz_dim).map(|_| rnd(1.5)).collect();
            let conv_w: Vec<f32> = (0..conv_dim * 4).map(|_| rnd(0.5)).collect();
            let gdn_conv_init: Vec<f32> = (0..2 * conv_elems).map(|_| rnd(1.0)).collect();
            let ba: Vec<f32> = (0..m * 2 * nv).map(|_| rnd(2.0)).collect();
            let ssm_dt: Vec<f32> = (0..nv).map(|_| rnd(0.5)).collect();
            let ssm_a: Vec<f32> = (0..nv).map(|_| -0.1 - rnd(0.1).abs()).collect();
            let mut fr = vec![0u32; 24];
            fr[1] = if fr6_zero { 0 } else { 1 }; // src_slot
            fr[2] = 2; // n_slots
            fr[6] = if fr6_zero && m == 1 {
                0
            } else {
                (if replay { 0x4000_0000 } else if m > 1 { 0x2000_0000 } else { 0 })
                    | (if tree { Q4_RMODE_TREE } else { 0 })
                    | (used as u32)
            };
            // Valid tree parents & depths for m=8 / m=16, and path for replay.
            let parents: [usize; 16] = [0, 0, 0, 1, 1, 2, 3, 6, 4, 5, 7, 8, 9, 10, 11, 12];
            let depths: [usize; 16] = [0, 1, 1, 2, 2, 2, 3, 4, 3, 3, 5, 4, 4, 6, 5, 5];
            let path: [usize; 16] = [0, 1, 3, 6, 7, 10, 13, 2, 5, 9, 12, 15, 4, 8, 11, 14];
            if m <= 8 {
                fr[8] = (0..8).map(|i| ((parents[i] & 7) as u32) << (4 * i)).sum();
                fr[9] = (0..8).map(|i| ((depths[i] & 7) as u32) << (4 * i)).sum();
                fr[12] = (0..8).map(|i| ((path[i] & 7) as u32) << (4 * i)).sum();
            } else {
                fr[8] = (0..8).map(|i| ((parents[i] & 15) as u32) << (4 * i)).sum();
                fr[13] = (0..8).map(|i| ((parents[8 + i] & 15) as u32) << (4 * i)).sum();
                fr[9] = (0..8).map(|i| ((depths[i] & 15) as u32) << (4 * i)).sum();
                fr[14] = (0..8).map(|i| ((depths[8 + i] & 15) as u32) << (4 * i)).sum();
                fr[12] = (0..8).map(|i| ((path[i] & 15) as u32) << (4 * i)).sum();
                fr[15] = (0..8).map(|i| ((path[8 + i] & 15) as u32) << (4 * i)).sum();
            }
            let b_qkvz = upload(&gpu, bytemuck::cast_slice(&qkvz));
            let b_cw = upload(&gpu, bytemuck::cast_slice(&conv_w));
            let b_ba = upload(&gpu, bytemuck::cast_slice(&ba));
            let b_dt = upload(&gpu, bytemuck::cast_slice(&ssm_dt));
            let b_a = upload(&gpu, bytemuck::cast_slice(&ssm_a));
            let b_fr = upload(&gpu, bytemuck::cast_slice(&fr));
            let b_dummy = upload(&gpu, &[0u8; 64]);

            // Reference: existing 2-dispatch path (`Q4_OP_GDN_CONV_SILU` + `Q4_OP_GDN_QK_NORM_GB`).
            let b_conv_ref = upload(&gpu, bytemuck::cast_slice(&gdn_conv_init));
            let b_silu_ref = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; m * conv_dim]));
            let b_gb_ref = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; m * 2 * nv]));
            let p_cs = pipe_q4_op(&gpu, Q4_OP_GDN_CONV_SILU, m as u32, &b_qkvz, &b_cw, &b_conv_ref, &b_silu_ref, &b_dummy, &b_fr).unwrap();
            let p_qk = pipe_q4_op(&gpu, Q4_OP_GDN_QK_NORM_GB, m as u32, &b_silu_ref, &b_ba, &b_dt, &b_a, &b_gb_ref, if replay { &b_fr } else { &b_dummy }).unwrap();
            gpu.run_items(
                &[
                    Item::Dispatch2(&p_cs, &q4_op_push(Q4_OP_GDN_CONV_SILU, conv_dim as u32, layer_conv_off as u32, qkvz_dim as u32, conv_elems as u32, 0, 0.0, 0.0), (conv_dim as u32).div_ceil(256), 1, false),
                    Item::Dispatch2(&p_qk, &q4_op_push(Q4_OP_GDN_QK_NORM_GB, nk as u32, hd as u32, nv as u32, conv_dim as u32, replay as u32, eps, 0.0), (2 * nk + 1) as u32, m as u32, true),
                ],
                1,
            ).unwrap();

            // Fused single-dispatch path (`pipe_q4_gdn_conv_qk_gb_verify`).
            let b_conv_got = upload(&gpu, bytemuck::cast_slice(&gdn_conv_init));
            let b_silu_got = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; m * conv_dim]));
            let b_gb_got = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; m * 2 * nv]));
            let p_fused = pipe_q4_gdn_conv_qk_gb_verify(&gpu, m as u32, &b_qkvz, &b_cw, &b_conv_got, &b_silu_got, &b_ba, &b_dt, &b_a, &b_gb_got, &b_fr).unwrap();
            let pc = PcQ4GdnConvQk {
                conv_dim: conv_dim as u32,
                layer_conv_off: layer_conv_off as u32,
                qkvz_dim: qkvz_dim as u32,
                gdn_conv_elems: conv_elems as u32,
                nk: nk as u32,
                nv: nv as u32,
                flags: replay as u32,
                eps,
            };
            if use_rec {
                let rec = gpu.record_items(&[Item::Dispatch2(&p_fused, bytemuck::bytes_of(&pc), (2 * nk + nv + 1) as u32, 1, false)]).unwrap();
                gpu.submit_recorded(&rec).unwrap();
            } else {
                gpu.run_items(&[Item::Dispatch2(&p_fused, bytemuck::bytes_of(&pc), (2 * nk + nv + 1) as u32, 1, false)], 1).unwrap();
            }

            let (silu_ref, silu_got): (Vec<f32>, Vec<f32>) = (read(&gpu, &b_silu_ref, used * conv_dim), read(&gpu, &b_silu_got, used * conv_dim));
            for (i, (&g, &w)) in silu_got.iter().zip(&silu_ref).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "gdn_conv_qk_gb silu bit-exact mismatch nk={nk} nv={nv} l={layer_idx} rec={use_rec} m={m} used={used} tree={tree} replay={replay} [{i}]: got {g} ({:#010x}), want {w} ({:#010x})",
                    g.to_bits(),
                    w.to_bits(),
                );
            }
            let (gb_ref, gb_got): (Vec<f32>, Vec<f32>) = (read(&gpu, &b_gb_ref, used * 2 * nv), read(&gpu, &b_gb_got, used * 2 * nv));
            for (i, (&g, &w)) in gb_got.iter().zip(&gb_ref).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "gdn_conv_qk_gb gb bit-exact mismatch nk={nk} nv={nv} l={layer_idx} rec={use_rec} m={m} used={used} tree={tree} replay={replay} [{i}]: got {g} ({:#010x}), want {w} ({:#010x})",
                    g.to_bits(),
                    w.to_bits(),
                );
            }
            let (conv_ref, conv_got): (Vec<f32>, Vec<f32>) = (read(&gpu, &b_conv_ref, 2 * conv_elems), read(&gpu, &b_conv_got, 2 * conv_elems));
            assert_eq!(conv_got, conv_ref, "gdn_conv state mismatch m={m} used={used} tree={tree} replay={replay}");
        }
    }
}

#[test]
fn sh_gu_swiglu_verify_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rnd = rng();
    let (n_ff, k) = (512usize, 2048usize);
    let codes: Vec<i8> = (0..2 * n_ff * k).map(|_| rnd(127.0) as i8).collect();
    let scales: Vec<half::f16> = (0..2 * n_ff * k / 32).map(|_| half::f16::from_f32(5e-4 + rnd(2e-4))).collect();
    let scale_bits: Vec<u16> = scales.iter().map(|v| v.to_bits()).collect();
    let b_c = upload(&gpu, bytemuck::cast_slice(&codes));
    let b_p = upload(&gpu, bytemuck::cast_slice(&scale_bits));
    for m in [2usize, 4, 8, 16, 24] {
        let x: Vec<i8> = (0..m * k).map(|_| rnd(127.0) as i8).collect();
        let sa: Vec<f32> = (0..m * k / 32).map(|_| 0.01 + rnd(0.005)).collect();
        let mut want = vec![0.0f32; m * n_ff];
        for t in 0..m {
            for r in 0..n_ff {
                let dot = |row: usize| -> f32 {
                    let mut sum = 0.0f64;
                    for b in 0..k / 32 {
                        let mut isum = 0i32;
                        for e in 0..32 {
                            isum += codes[row * k + b * 32 + e] as i32 * x[t * k + b * 32 + e] as i32;
                        }
                        sum += isum as f64 * scales[row * (k / 32) + b].to_f64() * sa[t * (k / 32) + b] as f64;
                    }
                    sum as f32
                };
                let g = dot(r);
                let u = dot(n_ff + r);
                want[t * n_ff + r] = g / (1.0 + (-g).exp()) * u;
            }
        }
        let b_x = upload(&gpu, bytemuck::cast_slice(&x));
        let b_sa = upload(&gpu, bytemuck::cast_slice(&sa));
        let out_q8 = upload(&gpu, &vec![0xFFu8; m * n_ff]);
        let out_sa = upload(&gpu, bytemuck::cast_slice(&vec![f32::NAN; m * n_ff / 32]));
        let p = pipe_q4_sh_gu_swiglu_verify_nax(&gpu, m as u32, 4, &b_c, &b_p, &b_x, &b_sa, &out_q8, &out_sa).unwrap();
        let pc = PcQ4ShGu { n_ff: n_ff as u32, n_blocks: (k / 32) as u32, pad0: 0, pad1: 0 };
        gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), (n_ff / 32) as u32, 1, false)], 1).unwrap();
        let (gq, gsa): (Vec<i8>, Vec<f32>) = (read(&gpu, &out_q8, m * n_ff), read(&gpu, &out_sa, m * n_ff / 32));
        let top = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        for (i, &w) in want.iter().enumerate() {
            let d = gsa[i / 32];
            assert!((gq[i] as f32 * d - w).abs() <= 0.501 * d + 2e-5 * top, "sh_gu_swiglu m={m}[{i}]: got {} * {d}, want {w}", gq[i]);
        }
    }
}
