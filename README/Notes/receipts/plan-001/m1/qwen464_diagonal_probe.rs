#![cfg(all(target_os = "macos", feature = "vulkan"))]

use anyhow::{ensure, Result};
use gguf::Gguf;
use model::{gpu::GpuDecode, gpu_prefill::GpuPrefill, Config};
use sha2::{Digest, Sha256};
use std::{fmt::Write, path::PathBuf, time::Instant};
use vk::Gpu;

#[test]
fn diagonal_rescale_probe() -> Result<()> {
    let path = PathBuf::from(std::env::var("QWEN35_GGUF")?);
    let g = Gguf::open(&path)?;
    let cfg = Config::from_gguf(&g)?;
    let tk = tokenizer::Tokenizer::from_gguf(&g)?;
    let mut text = String::new();
    for i in 0..300 {
        writeln!(text, "agent: task {i}; reading src/lib.rs, comparing collection offsets and deciding whether to rerun the filtering assertion; baseline 12, expected 18.")?;
    }
    let ids = tk.encode(&text)?;
    let gpu = Gpu::new()?;
    ensure!(gpu.apple_family() == 7, "base Apple7 gate");
    let sc = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    ensure!(!sc.needs_rebuild(&g), "stale sidecar");
    let dec = GpuDecode::new(&g, &cfg, &sc, &gpu, 4608)?;
    let pf = GpuPrefill::new(&dec, &g, &sc, &gpu, 512)?;
    dec.reset_state(&gpu)?;
    pf.run_logits(&dec, &gpu, &g, &ids[..512], 0)?;
    for (label, lo, hi) in [("cold512", 0, 512), ("cold4096", 0, 4096), ("append512", 4096, 4608)] {
        if lo == 0 {
            dec.reset_state(&gpu)?;
        }
        let start = Instant::now();
        let (logits, secs) = pf.run_logits(&dec, &gpu, &g, &ids[lo..hi], lo as u32)?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
        ensure!(logits.len() == 248320 && logits.iter().all(|x| x.is_finite()));
        let digest = Sha256::digest(bytemuck::cast_slice(&logits));
        println!("{{\"case\":\"{label}\",\"digest\":\"{digest:x}\",\"gpu_ms\":{:.3},\"wall_ms\":{wall_ms:.3}}}", secs * 1000.0);
    }
    Ok(())
}
