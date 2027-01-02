#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use gguf::Gguf;
use model::{gpu::GpuDecode, gpu_prefill::GpuPrefill, Config};
use sha2::{Digest, Sha256};
use std::{fmt::Write, path::PathBuf, time::Instant};
use vk::Gpu;

#[test]
fn qwen_alpha_engine_probe() -> Result<()> {
    let model = PathBuf::from(std::env::var("QWEN_ALPHA_GGUF")?);
    let g = Gguf::open(&model)?;
    let cfg = Config::from_gguf(&g)?;
    let tk = tokenizer::Tokenizer::from_gguf(&g)?;
    let mut text = String::new();
    for i in 0..300 {
        writeln!(text, "agent: task {i}; reading src/lib.rs, comparing collection offsets and deciding whether to rerun the filtering assertion; baseline 12, expected 18.")?;
    }
    let ids = tk.encode(&text)?;
    let gpu = Gpu::new()?;
    ensure!(gpu.apple_family() == 7, "Apple7 proof only");
    let sc = model::weight_image::open(&g, &gpu, 16384, 0)?;
    let dec = GpuDecode::new(&g, &cfg, &sc, &gpu, 4352)?;
    let pf = GpuPrefill::new(&dec, &g, &sc, &gpu, 512)?;
    dec.reset_state(&gpu)?;
    for (label, lo, hi) in [("prefix", 0, 3584), ("append", 3584, 4096)] {
        let start = Instant::now();
        let (logits, secs) = pf.run_logits(&dec, &gpu, &g, &ids[lo..hi], lo as u32)?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
        ensure!(logits.iter().all(|x| x.is_finite()) && logits.iter().any(|&x| x != 0.0));
        let digest = Sha256::digest(bytemuck::cast_slice(&logits));
        println!("{label}: pos0={lo} queries={} full_logits={} digest={digest:x} gpu_ms={:.3} wall_ms={wall_ms:.3}", hi - lo, logits.len(), secs * 1000.0);
    }
    Ok(())
}
