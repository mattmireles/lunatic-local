//! Scratch probe (not committed): rate of the Qwen3.5 dense prefill matrix multiplies through the
//! trunk pipe (`qwen4_mm`, 64-row weight tiles by BN tokens), drained.
//! Usage: pf_gemm_probe MODEL.gguf [tokens=512] [bn=64]
use anyhow::Result;
use kernels::qwen4::{canonical_mm_fmt, pipe_q4_mm_acc};
use sidecar::Sidecar;
use vk::{Buf, Gpu, Item};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or_else(|| anyhow::anyhow!("model"))?;
    let tokens: u32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(512);
    let bn: u32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(64);
    let g = gguf::Gguf::open(std::path::Path::new(&model))?;
    let gpu = Gpu::new()?;
    let sc: Sidecar = model::weight_image::open(&g, &gpu, 16384, 0)?;
    println!("{}: {}", gpu.device_name(), gpu.info().lines().next().unwrap_or(""));
    let tab = {
        let tv = kernels::tables_u32();
        let b = gpu.alloc(tv.len() as u64 * 4)?;
        gpu.write_buf(&b, &tv.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        b
    };
    let dummy = gpu.alloc(64)?;
    for name in ["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight", "blk.0.ssm_out.weight"] {
        let plan = kernels::Resident::plan(&sc, name)?;
        let e = sc.tensor(name).ok_or_else(|| anyhow::anyhow!("tensor"))?.clone();
        let codes = kernels::upload_sidecar_stream(&gpu, &sc, e.codes_off, sc.codes(&e))?;
        let params = kernels::upload_sidecar_stream(&gpu, &sc, e.params_off, sc.params(&e))?;
        let fmt = canonical_mm_fmt(plan.canonical);
        let (rows, k) = (plan.rows, plan.weights_per_row);
        // PROBE_F16=1: the same shape with plain F16 weights (the direct Metal 4 matmul2d path).
        let (codes, params, fmt) = if std::env::var("PROBE_F16").is_ok() {
            let n = rows as usize * k as usize;
            let b = gpu.alloc((n * 2) as u64)?;
            let v: Vec<u16> = (0..n).map(|i| half::f16::from_f32(0.01 * (((i % 13) as f32) - 6.0)).to_bits()).collect();
            gpu.write_buf(&b, &v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>())?;
            (b, gpu.alloc(64)?, kernels::qwen4::Q4_MM_F16)
        } else {
            (codes, params, fmt)
        };
        let x: Buf = {
            let b = gpu.alloc((tokens as u64 * k as u64) * 2)?;
            let mut v = vec![0u16; (tokens * k) as usize];
            for (i, h) in v.iter_mut().enumerate() {
                *h = half::f16::from_f32(0.01 * ((i % 13) as f32 - 6.0)).to_bits();
            }
            gpu.write_buf(&b, &v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>())?;
            b
        };
        let y = gpu.alloc((tokens as u64 * rows as u64) * 2 + 16)?;
        let pipe = pipe_q4_mm_acc(&gpu, fmt, true, 1, 64, bn, false, &codes, &params, &x, &y, &tab, &dummy)?;
        let pc = kernels::qwen4::PcQ4Mm { m: rows, n: tokens, k, split_k: 1, hc: 0 };
        let gx = rows.div_ceil(64);
        let gy = tokens.div_ceil(bn);
        let push: Vec<u8> = [pc.m, pc.n, pc.k, pc.split_k, pc.hc].iter().flat_map(|x| x.to_le_bytes()).collect();
        let items: Vec<Item> = (0..8).map(|_| Item::Dispatch2(&pipe, &push, gx, gy, true)).collect();
        let _ = gpu.run_items(&items, 1)?;
        let mut best = f64::MAX;
        for _ in 0..4 {
            best = best.min(gpu.run_items(&items, 1)?);
        }
        let t = best / 8.0;
        let tf = 2.0 * rows as f64 * k as f64 * tokens as f64 / t / 1e12;
        println!(
            "{name:<26} {:?} rows {rows:>6} x k {k:>5}, {tokens} tokens, tile 64x{bn}: {:.0} us per dispatch, {:.1} TFLOPS, weight bytes {:.1} MiB",
            plan.canonical,
            t * 1e6,
            tf,
            plan.bytes as f64 / 1048576.0
        );
    }
    Ok(())
}
