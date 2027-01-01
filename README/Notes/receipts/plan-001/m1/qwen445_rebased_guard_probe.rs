#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use gguf::Gguf;
use model::qwen35_metal::Qwen35MetalEngine;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::Instant;
use vk::Gpu;

#[test]
#[ignore = "paired real-model warm-suffix prefill sweep"]
fn pf16_guard_probe() -> Result<()> {
    let path = PathBuf::from(std::env::var("QWEN35_GGUF")?);
    let g = Gguf::open(&path)?;
    let sc = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    ensure!(!sc.needs_rebuild(&g), "wrong pinned sidecar");
    let gpu = Gpu::new()?;
    let mut eng = Qwen35MetalEngine::open(&g, &sc, &gpu, 4096, None, true)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let source = tok.encode(include_str!("../../../LICENSE"))?;
    let prefix = &source[..1024];
    let suffix = &source[128..128 + 512];
    ensure!(eng.prime_prefix(&gpu, &g, prefix)? == 0);
    let mut ids = Vec::with_capacity(prefix.len() + suffix.len());
    ids.extend_from_slice(prefix);
    let order = [127usize, 128, 512];
    for round in 0..2 {
        for j in 0..order.len() {
            let i = if round == 0 { j } else { order.len() - 1 - j };
            let rows = order[i];
            ids.truncate(prefix.len());
            ids.extend_from_slice(&suffix[..rows]);
            ids[prefix.len()] = (15 + round * order.len() + i) as u32;
            eng.invalidate_live();
            ensure!(eng.reusable_prefix_len(&ids) == prefix.len(), "unexpected preflight for {rows} rows");
            let start = Instant::now();
            let (logits, cached) = eng.eval_logits(&gpu, &g, &ids)?;
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            ensure!(cached == prefix.len(), "cache mismatch for {rows} rows");
            let digest = Sha256::digest(bytemuck::cast_slice(&logits));
            println!("{{\"round\":{round},\"rows\":{rows},\"cached\":{cached},\"ms\":{ms:.4},\"logits\":\"{digest:x}\"}}");
        }
    }
    Ok(())
}
