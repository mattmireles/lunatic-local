#![cfg(target_os = "macos")]
//! CPU-oracle & baseline parity + timing benchmark for M5+ NAX `Q4_OP_DF2_ATTN_RING`.
//!
//! Parity:
//!   `cargo test --release --locked -p kernels --test qwen4_df2_attn_ring_nax -- --nocapture`
//! Timing (1-lane and 3-lane, 5 layers):
//!   `cargo test --release --locked -p kernels --test qwen4_df2_attn_ring_nax bench_df2_attn_ring -- --ignored --nocapture`

use half::f16;
use kernels::qwen4::*;
use vk::{Buf, Gpu, Item};

fn try_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    Gpu::new().ok().filter(qsa_nax_ok)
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
    fn sym(&mut self, scale: f32) -> f32 {
        (self.unit() * 2.0 - 1.0) * scale
    }
}

const GUARD: usize = 256;

fn upload<T: bytemuck::Pod>(gpu: &Gpu, v: &[T]) -> Buf {
    let bytes: &[u8] = bytemuck::cast_slice(v);
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().next_multiple_of(4).max(64), 0);
    let b = gpu.alloc(padded.len() as u64).unwrap();
    gpu.write_buf(&b, &padded).unwrap();
    b
}

fn guarded_f16(gpu: &Gpu, n_halves: usize) -> Buf {
    let n_u32 = n_halves.div_ceil(2);
    upload(gpu, &vec![0xABAB_ABABu32; n_u32 + GUARD])
}

fn read_guarded_f16(gpu: &Gpu, b: &Buf, n_halves: usize) -> Vec<u16> {
    let n_u32 = n_halves.div_ceil(2);
    let mut raw = vec![0u32; n_u32 + GUARD];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut raw)).unwrap();
    assert!(
        raw[n_u32..].iter().all(|&w| w == 0xABAB_ABAB),
        "kernel wrote past end of output buffer"
    );
    let halves: &[u16] = bytemuck::cast_slice(&raw[..n_u32]);
    halves[..n_halves].to_vec()
}

/// Exact f64 CPU oracle matching `Q4_OP_DF2_ATTN_RING` semantics in `qwen4_ops.metal`.
#[allow(clippy::too_many_arguments)]
fn cpu_df2_attn_ring(
    q: &[f32],
    k_ring: &[u16],
    v_ring: &[u16],
    noise_kv: &[u16],
    nh: usize,
    nkv: usize,
    hd: usize,
    win: usize,
    bs: usize,
    ctx_len: usize,
    noncausal: bool,
) -> Vec<f32> {
    let gqa = nh / nkv;
    let scale = 1.0 / (hd as f64).sqrt();
    let noise_stride = bs * nkv * hd;
    let kn = &noise_kv[..noise_stride];
    let vn = &noise_kv[noise_stride..2 * noise_stride];
    let mut out = vec![0.0f32; bs * nh * hd];

    for row in 0..bs {
        let q_pos = ctx_len + row;
        let win_lo = (q_pos + 1).saturating_sub(win);
        let visible = if noncausal { bs } else { row + 1 };
        for qh in 0..nh {
            let kh = qh / gqa;
            let qv = &q[(row * nh + qh) * hd..][..hd];
            let mut scores = Vec::new();
            let mut vals: Vec<&[u16]> = Vec::new();
            for p in win_lo..ctx_len {
                let sl = p % win;
                let off = (sl * nkv + kh) * hd;
                let kv = &k_ring[off..off + hd];
                let dot: f64 = qv
                    .iter()
                    .zip(kv)
                    .map(|(&a, &b)| a as f64 * f16::from_bits(b).to_f64())
                    .sum();
                scores.push(dot * scale);
                vals.push(&v_ring[off..off + hd]);
            }
            for jn in 0..visible {
                let off = (jn * nkv + kh) * hd;
                let kv = &kn[off..off + hd];
                let dot: f64 = qv
                    .iter()
                    .zip(kv)
                    .map(|(&a, &b)| a as f64 * f16::from_bits(b).to_f64())
                    .sum();
                scores.push(dot * scale);
                vals.push(&vn[off..off + hd]);
            }
            let rmax = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ws: Vec<f64> = scores.iter().map(|&s| (s - rmax).exp()).collect();
            let rsum: f64 = ws.iter().sum();
            let inv = if rsum > 0.0 { 1.0 / rsum } else { 0.0 };
            let dst = &mut out[(row * nh + qh) * hd..][..hd];
            for d in 0..hd {
                let acc: f64 = ws
                    .iter()
                    .zip(&vals)
                    .map(|(&w, v)| w * f16::from_bits(v[d]).to_f64())
                    .sum();
                dst[d] = (acc * inv) as f32;
            }
        }
    }
    out
}

fn check_case(
    gpu: &Gpu,
    rng: &mut Rng,
    nh: usize,
    nkv: usize,
    hd: usize,
    win: usize,
    bs: usize,
    ctx_len: usize,
    noncausal: bool,
    q_scale: f32,
) {
    assert!(
        df2_attn_ring_nax_supported(gpu, nh as u32, nkv as u32, hd as u32),
        "expected NAX support for nh={nh} nkv={nkv} hd={hd}"
    );
    let q: Vec<f32> = (0..bs * nh * hd).map(|_| rng.sym(q_scale)).collect();
    let k_ring: Vec<u16> = (0..win * nkv * hd).map(|_| f16::from_f32(rng.sym(1.2)).to_bits()).collect();
    let v_ring: Vec<u16> = (0..win * nkv * hd).map(|_| f16::from_f32(rng.sym(1.5)).to_bits()).collect();
    let noise_kv: Vec<u16> = (0..2 * bs * nkv * hd).map(|_| f16::from_f32(rng.sym(1.3)).to_bits()).collect();
    let frame = [ctx_len as u32, 0, 0, 0];

    let b_q = upload(gpu, &q);
    let b_kr = upload(gpu, &k_ring);
    let b_vr = upload(gpu, &v_ring);
    let b_noise = upload(gpu, &noise_kv);
    let b_frame = upload(gpu, &frame);
    let b_out_old = guarded_f16(gpu, bs * nh * hd);
    let b_out_nax = guarded_f16(gpu, bs * nh * hd);

    let push = q4_op_push(
        Q4_OP_DF2_ATTN_RING,
        nh as u32,
        nkv as u32,
        hd as u32,
        win as u32,
        bs as u32,
        if noncausal { 1.0 } else { 0.0 },
        0.0,
    );

    let p_old = pipe_q4_op(gpu, Q4_OP_DF2_ATTN_RING, 8, &b_q, &b_kr, &b_vr, &b_noise, &b_out_old, &b_frame).unwrap();
    gpu.run_items(&[Item::Dispatch2(&p_old, &push, nh as u32, bs as u32, false)], 1).unwrap();
    let got_old = read_guarded_f16(gpu, &b_out_old, bs * nh * hd);
    let want = cpu_df2_attn_ring(&q, &k_ring, &v_ring, &noise_kv, nh, nkv, hd, win, bs, ctx_len, noncausal);

    for &(variant, row_tile) in &[(0u32, 2u32), (1u32, 1u32), (2u32, 2u32)] {
        let b_out_v = guarded_f16(gpu, bs * nh * hd);
        let p_nax = if variant == 0 {
            pipe_q4_df2_attn_ring_nax(gpu, &b_q, &b_kr, &b_vr, &b_noise, &b_out_v, &b_frame).unwrap()
        } else {
            pipe_q4_df2_attn_ring_nax_variant(gpu, variant, &b_q, &b_kr, &b_vr, &b_noise, &b_out_v, &b_frame).unwrap()
        };
        let (gx, gy) = df2_attn_ring_nax_grid_for(nh as u32, nkv as u32, bs as u32, row_tile);

        gpu.run_items(&[Item::Dispatch2(&p_nax, &push, gx, gy, false)], 1).unwrap();
        let got_nax = read_guarded_f16(gpu, &b_out_v, bs * nh * hd);

        // Determinism check: second run must be bit-for-bit identical.
        gpu.run_items(&[Item::Dispatch2(&p_nax, &push, gx, gy, false)], 1).unwrap();
        let got_nax2 = read_guarded_f16(gpu, &b_out_v, bs * nh * hd);
        assert_eq!(got_nax, got_nax2, "non-deterministic NAX v{variant} output");

        let mut max_err_nax = 0.0f32;
        let mut max_err_old = 0.0f32;
        let mut max_diff_old_nax = 0.0f32;
        for i in 0..want.len() {
            let vn = f16::from_bits(got_nax[i]).to_f32();
            let vo = f16::from_bits(got_old[i]).to_f32();
            let w = want[i];
            assert!(vn.is_finite(), "non-finite NAX v{variant} output at {i}");
            max_err_nax = max_err_nax.max((vn - w).abs());
            max_err_old = max_err_old.max((vo - w).abs());
            max_diff_old_nax = max_diff_old_nax.max((vn - vo).abs());
        }
        let tol = (3e-3f32).max(max_err_old * 4.0 + 2e-3);
        assert!(
            max_err_nax <= tol,
            "DF2 NAX v{variant} parity fail nh={nh} nkv={nkv} win={win} bs={bs} ctx={ctx_len} nc={noncausal} qs={q_scale}: \
             max_err_nax={max_err_nax:.4e}, max_err_old={max_err_old:.4e}, diff_old_nax={max_diff_old_nax:.4e} (tol={tol:.4e})"
        );
        if variant == 0 {
            eprintln!(
                "df2_attn_ring_nax OK nh={nh} nkv={nkv} win={win} bs={bs} ctx={ctx_len} nc={noncausal} qs={q_scale}: \
                 err_nax={max_err_nax:.2e}, err_old={max_err_old:.2e}, diff={max_diff_old_nax:.2e}"
            );
        }
    }
    let _ = b_out_nax;
}

#[test]
fn df2_attn_ring_nax_parity_edge_cases() {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return;
    };
    let mut rng = Rng(0xD520_2026_0001);
    // Real DFlash-2 shape across empty, partial, boundary, wrapped mid-tile rings
    for &(win, ctx_len, bs, nc) in &[
        (512, 0, 8, true),
        (512, 0, 8, false),
        (512, 1, 8, true),
        (512, 7, 8, false),
        (512, 63, 8, true),
        (512, 64, 8, true),
        (512, 65, 8, false),
        (512, 127, 8, true),
        (512, 128, 8, true),
        (512, 129, 8, true),
        (512, 511, 8, true),
        (512, 512, 8, true),
        (512, 513, 8, true),
        (512, 515, 8, false),
        (512, 777, 8, true),
        (2048, 0, 8, true),
        (2048, 512, 8, true),
        (2048, 2047, 8, true),
        (2048, 2048, 8, true),
        (2048, 2051, 8, true),
        (2048, 2500, 8, true),
        (2048, 2500, 8, false),
        (2048, 4099, 8, true),
        // Non-power-of-2 window & tiny window < bs
        (300, 500, 8, true),
        (4, 10, 8, true),
        (4, 10, 8, false),
        // Varying block sizes
        (512, 700, 4, true),
        (512, 700, 4, false),
        (512, 700, 1, true),
        (512, 700, 3, false),
        (512, 700, 7, true),
        (512, 700, 16, true),
    ] {
        check_case(&gpu, &mut rng, 16, 2, 128, win, bs, ctx_len, nc, 1.5);
    }
    // Sharp softmax concentration (high Q scale)
    check_case(&gpu, &mut rng, 16, 2, 128, 2048, 8, 2500, true, 12.0);
    // Other GQA ratios: gqa=4 (32/8), gqa=16 (16/1), gqa=1 (1/1)
    check_case(&gpu, &mut rng, 32, 8, 128, 512, 8, 700, true, 1.5);
    check_case(&gpu, &mut rng, 16, 1, 128, 512, 8, 700, true, 1.5);
    check_case(&gpu, &mut rng, 1, 1, 128, 512, 8, 700, false, 1.5);
}

#[test]
#[ignore = "a benchmark"]
fn bench_df2_attn_ring() {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return;
    };
    let mut rng = Rng(0xD520_BE4C_0001);
    let (nh, nkv, hd, bs, n_layers) = (16usize, 2usize, 128usize, 8usize, 5usize);
    let max_lanes = 3usize;
    let max_win = 2048usize;

    let q_data: Vec<f32> = (0..bs * nh * hd).map(|_| rng.sym(1.5)).collect();
    let k_data: Vec<u16> = (0..max_win * nkv * hd).map(|_| f16::from_f32(rng.sym(1.0)).to_bits()).collect();
    let v_data: Vec<u16> = (0..max_win * nkv * hd).map(|_| f16::from_f32(rng.sym(1.0)).to_bits()).collect();
    let n_data: Vec<u16> = (0..2 * bs * nkv * hd).map(|_| f16::from_f32(rng.sym(1.0)).to_bits()).collect();

    // Separate K/V rings per (lane, layer) so DRAM/L2 traffic matches real 5-layer multi-lane drafting!
    let qs: Vec<Buf> = (0..max_lanes).map(|_| upload(&gpu, &q_data)).collect();
    let noises: Vec<Buf> = (0..max_lanes).map(|_| upload(&gpu, &n_data)).collect();
    let outs: Vec<Buf> = (0..max_lanes).map(|_| guarded_f16(&gpu, bs * nh * hd)).collect();
    let rings_k: Vec<Vec<Buf>> = (0..max_lanes).map(|_| (0..n_layers).map(|_| upload(&gpu, &k_data)).collect()).collect();
    let rings_v: Vec<Vec<Buf>> = (0..max_lanes).map(|_| (0..n_layers).map(|_| upload(&gpu, &v_data)).collect()).collect();

    // Warm up GPU clocks before timing win=512..2048.
    {
        let wf = upload(&gpu, &[2500u32, 0, 0, 0]);
        let wp = q4_op_push(Q4_OP_DF2_ATTN_RING, nh as u32, nkv as u32, hd as u32, max_win as u32, bs as u32, 1.0, 0.0);
        let wp_old = pipe_q4_op(&gpu, Q4_OP_DF2_ATTN_RING, 8, &qs[0], &rings_k[0][0], &rings_v[0][0], &noises[0], &outs[0], &wf).unwrap();
        let wp_nax = pipe_q4_df2_attn_ring_nax(&gpu, &qs[0], &rings_k[0][0], &rings_v[0][0], &noises[0], &outs[0], &wf).unwrap();
        let (gx, gy) = df2_attn_ring_nax_grid(nh as u32, nkv as u32, bs as u32);
        for _ in 0..8 {
            let _ = gpu.run_items(&[Item::Dispatch2(&wp_old, &wp, nh as u32, bs as u32, true), Item::Dispatch2(&wp_nax, &wp, gx, gy, true)], 1);
        }
    }

    for &win in &[512usize, 1024, 2048] {
        let ctx_len = win + 453;
        let frames: Vec<Buf> = (0..max_lanes).map(|l| upload(&gpu, &[(ctx_len + l * 17) as u32, 0, 0, 0])).collect();
        let push = q4_op_push(Q4_OP_DF2_ATTN_RING, nh as u32, nkv as u32, hd as u32, win as u32, bs as u32, 1.0, 0.0);

        for &n_lanes in &[1usize, 3] {
            let mut old_pipes = Vec::new();
            let mut nax0_pipes = Vec::new();
            let mut nax1_pipes = Vec::new();
            let mut nax2_pipes = Vec::new();
            for il in 0..n_layers {
                for l in 0..n_lanes {
                    old_pipes.push(pipe_q4_op(&gpu, Q4_OP_DF2_ATTN_RING, 8, &qs[l], &rings_k[l][il], &rings_v[l][il], &noises[l], &outs[l], &frames[l]).unwrap());
                    nax0_pipes.push(pipe_q4_df2_attn_ring_nax_variant(&gpu, 0, &qs[l], &rings_k[l][il], &rings_v[l][il], &noises[l], &outs[l], &frames[l]).unwrap());
                    nax1_pipes.push(pipe_q4_df2_attn_ring_nax_variant(&gpu, 1, &qs[l], &rings_k[l][il], &rings_v[l][il], &noises[l], &outs[l], &frames[l]).unwrap());
                    nax2_pipes.push(pipe_q4_df2_attn_ring_nax_variant(&gpu, 2, &qs[l], &rings_k[l][il], &rings_v[l][il], &noises[l], &outs[l], &frames[l]).unwrap());
                }
            }
            let (gx0, gy0) = df2_attn_ring_nax_grid_for(nh as u32, nkv as u32, bs as u32, 2);
            let (gx1, gy1) = df2_attn_ring_nax_grid_for(nh as u32, nkv as u32, bs as u32, 1);
            let old_items: Vec<Item> = old_pipes.iter().enumerate().map(|(i, p)| Item::Dispatch2(p, &push, nh as u32, bs as u32, i % n_lanes == 0)).collect();
            let nax0_items: Vec<Item> = nax0_pipes.iter().enumerate().map(|(i, p)| Item::Dispatch2(p, &push, gx0, gy0, i % n_lanes == 0)).collect();
            let nax1_items: Vec<Item> = nax1_pipes.iter().enumerate().map(|(i, p)| Item::Dispatch2(p, &push, gx1, gy1, i % n_lanes == 0)).collect();
            let nax2_items: Vec<Item> = nax2_pipes.iter().enumerate().map(|(i, p)| Item::Dispatch2(p, &push, gx0, gy0, i % n_lanes == 0)).collect();

            let mut t_old = Vec::new();
            let mut t_nax0 = Vec::new();
            let mut t_nax1 = Vec::new();
            let mut t_nax2 = Vec::new();
            for r in 0..13 {
                let s0 = gpu.run_items(&old_items, 1).unwrap() * 1e3;
                let s1 = gpu.run_items(&nax0_items, 1).unwrap() * 1e3;
                let s2 = gpu.run_items(&nax1_items, 1).unwrap() * 1e3;
                let s3 = gpu.run_items(&nax2_items, 1).unwrap() * 1e3;
                if r >= 3 {
                    t_old.push(s0);
                    t_nax0.push(s1);
                    t_nax1.push(s2);
                    t_nax2.push(s3);
                }
            }
            for t in [&mut t_old, &mut t_nax0, &mut t_nax1, &mut t_nax2] {
                t.sort_by(f64::total_cmp);
            }
            let (m_old, m0, m1, m2) = (t_old[t_old.len() / 2], t_nax0[t_nax0.len() / 2], t_nax1[t_nax1.len() / 2], t_nax2[t_nax2.len() / 2]);
            println!(
                "DF2_ATTN_RING 5L win={win:4} lanes={n_lanes}: old {m_old:5.3} ms | v0(R2,SGS8) {m0:5.3} ms ({:.2}x) | v1(R1,SGS8) {m1:5.3} ms ({:.2}x) | v2(R2,SGS4) {m2:5.3} ms ({:.2}x)",
                m_old / m0, m_old / m1, m_old / m2,
            );
        }
    }
}
