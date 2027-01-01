//! Scratch probe (not committed): rate of the Qwen3.5 dense prefill matrix multiplies through the
//! trunk pipe (`qwen4_mm`, 64-row weight tiles by BN tokens), drained, and with `PROBE_CMP=1` a
//! comparison of the quantized-weight pipe against the direct 16-bit-weight pipe on the same weights.
//! Usage: pf_gemm_probe MODEL.gguf [tokens=512] [bn=64]   (PROBE_F16=1, PROBE_CMP=1)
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
    let u32s = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    for name in ["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight", "blk.0.ssm_out.weight"] {
        let plan = kernels::Resident::plan(&sc, name)?;
        let e = sc.tensor(name).ok_or_else(|| anyhow::anyhow!("tensor"))?.clone();
        let codes = kernels::upload_sidecar_stream(&gpu, &sc, e.codes_off, sc.codes(&e))?;
        let params = kernels::upload_sidecar_stream(&gpu, &sc, e.params_off, sc.params(&e))?;
        let fmt = canonical_mm_fmt(plan.canonical);
        let (rows, k) = (plan.rows, plan.weights_per_row);
        let x: Buf = {
            let b = gpu.alloc((tokens as u64 * k as u64) * 2)?;
            let v: Vec<u16> = (0..(tokens * k) as usize).map(|i| half::f16::from_f32(0.01 * ((i % 13) as f32 - 6.0)).to_bits()).collect();
            gpu.write_buf(&b, &v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>())?;
            b
        };
        let y = gpu.alloc((tokens as u64 * rows as u64) * 2 + 16)?;
        let pc = kernels::qwen4::PcQ4Mm { m: rows, n: tokens, k, split_k: 1, hc: 0 };
        let push = u32s(&[pc.m, pc.n, pc.k, pc.split_k, pc.hc]);
        let gx = rows.div_ceil(64);
        let run = |codes: &Buf, params: &Buf, fmt: u32, bn: u32| -> Result<(f64, Vec<u16>)> {
            let pipe = pipe_q4_mm_acc(&gpu, fmt, true, 1, 64, bn, false, codes, params, &x, &y, &tab, &dummy)?;
            let items: Vec<Item> = (0..8).map(|_| Item::Dispatch2(&pipe, &push, gx, tokens.div_ceil(bn), true)).collect();
            let _ = gpu.run_items(&items, 1)?;
            let mut best = f64::MAX;
            for _ in 0..4 {
                best = best.min(gpu.run_items(&items, 1)?);
            }
            let n = (tokens * rows) as usize;
            let mut bytes = vec![0u8; n * 2];
            gpu.read_buf(&y, &mut bytes)?;
            let out: Vec<u16> = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            Ok((best / 8.0, out))
        };
        let report = |tag: &str, t: f64| {
            println!(
                "{name:<26} {:?} rows {rows:>6} x k {k:>5}, {tokens} tokens, tile 64x{bn}, {tag}: {:.0} us per dispatch, {:.1} TFLOPS, weight bytes {:.1} MiB",
                plan.canonical,
                t * 1e6,
                2.0 * rows as f64 * k as f64 * tokens as f64 / t / 1e12,
                plan.bytes as f64 / 1048576.0
            );
        };
        let (tq, yq) = run(&codes, &params, fmt, bn)?;
        report("quantized weights", tq);
        let cmp = std::env::var("PROBE_CMP").is_ok();
        let f16_only = std::env::var("PROBE_F16").is_ok();
        if cmp || f16_only {
            // The same weights as plain 16-bit, dequantized on the host block by block.
            let be = plan.canonical.block_elems() as usize;
            let bb = plan.canonical.block_bytes() as usize;
            let raw = g.tensor_bytes(name)?;
            let n = rows as usize * k as usize;
            let mut v = vec![0u16; n];
            let mut f = vec![0f32; be];
            for (bi, src) in raw.chunks_exact(bb).enumerate() {
                quant::dequant_block(plan.canonical, src, &mut f);
                for (j, o) in v[bi * be..bi * be + be].iter_mut().enumerate() {
                    *o = half::f16::from_f32(f[j]).to_bits();
                }
            }
            let f16w = gpu.alloc((n * 2) as u64)?;
            gpu.write_buf(&f16w, &v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>())?;
            let p16 = gpu.alloc(64)?;
            let bn16: u32 = std::env::var("PROBE_BN16").ok().and_then(|s| s.parse().ok()).unwrap_or(bn);
            let (tf, yf) = run(&f16w, &p16, kernels::qwen4::Q4_MM_F16, bn16)?;
            report("16-bit weights", tf);
            if cmp {
                let diff = yq.iter().zip(&yf).filter(|(a, b)| a != b).count();
                let maxd = yq.iter().zip(&yf).map(|(a, b)| (half::f16::from_bits(*a).to_f32() - half::f16::from_bits(*b).to_f32()).abs()).fold(0.0f32, f32::max);
                println!("{name:<26} identical 16-bit outputs: {} of {} differ, max abs diff {maxd:e}", diff, yq.len());
            }
        }
    }
    Ok(())
}
