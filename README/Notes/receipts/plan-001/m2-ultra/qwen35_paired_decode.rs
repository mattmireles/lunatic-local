#![cfg(all(feature = "vulkan", target_os = "macos"))]
//! Scratch (not committed): the paired-head decode attention against the stock one-head
//! threadgroup, both with the staged loop: logits compared bit for bit after each of 16 greedy
//! steps at each position, and the step timed for each.
//!
//! ```sh
//! QWEN35_TEST_MODEL=models/Qwen3.5-4B-Q4_K_M.gguf QWEN35_TEST_POSITIONS=2048,16384,32768 \
//! cargo test --release --locked --features metal -p model --test qwen35_paired_decode -- --ignored --nocapture
//! ```
use anyhow::{Context, Result};
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::gpu_prefill::GpuPrefill;
use model::Config;
use std::path::PathBuf;
use std::time::Instant;

const CHUNK: usize = 512;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn prefill(graph: &mut GpuDecode, pf: &GpuPrefill, gpu: &vk::Gpu, g: &Gguf, ids: &[u32]) -> Result<f64> {
    graph.reset_state(gpu)?;
    let mut pos = 0u32;
    let mut gpu_secs = 0.0;
    for chunk in ids.chunks(CHUNK) {
        let (_, gs) = pf.run(graph, gpu, g, chunk, pos)?;
        gpu_secs += gs;
        pos += chunk.len() as u32;
    }
    Ok(gpu_secs)
}

fn time_steps(graph: &mut GpuDecode, gpu: &vk::Gpu, g: &Gguf, token: u32, pos: u32, steps: usize) -> Result<(f64, f64)> {
    let _ = graph.step(gpu, g, token, pos)?;
    let t = Instant::now();
    let mut gpu_secs = 0.0;
    for _ in 0..steps {
        let (_, gs) = graph.step(gpu, g, token, pos)?;
        gpu_secs += gs;
    }
    Ok((t.elapsed().as_secs_f64() / steps as f64, gpu_secs / steps as f64))
}

#[test]
#[ignore = "needs QWEN35_TEST_MODEL and a Metal GPU"]
fn paired_head_decode_matches_the_one_head_threadgroup() -> Result<()> {
    let Some(model) = std::env::var_os("QWEN35_TEST_MODEL").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN35_TEST_MODEL");
        return Ok(());
    };
    let positions: Vec<usize> = std::env::var("QWEN35_TEST_POSITIONS")
        .unwrap_or_else(|_| "2048,16384".into())
        .split(',')
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    let steps = env_usize("QWEN35_TEST_STEPS", 12);
    let check_steps = env_usize("QWEN35_TEST_CHECK_STEPS", 16);
    let ctx = (positions.iter().copied().max().unwrap_or(1024) + 1024 + check_steps).max(4096) as u32;
    let gpu = vk::Gpu::new()?;
    let g = Gguf::open(&model)?;
    let cfg = Config::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;

    let build = |paired: Option<&str>| -> Result<(GpuDecode, GpuPrefill)> {
        unsafe { std::env::set_var("LUNATIC_ATTN_STAGE", "4") };
        match paired {
            Some(p) => unsafe { std::env::set_var("LUNATIC_ATTN_PAIRED_DECODE", p) },
            None => unsafe { std::env::remove_var("LUNATIC_ATTN_PAIRED_DECODE") },
        }
        let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx).context("graph")?;
        let pf = GpuPrefill::new(&graph, &g, &sc, &gpu, CHUNK).context("prefill")?;
        Ok((graph, pf))
    };
    let (mut stock, pf_stock) = build(None)?;
    let (mut pair2, pf_pair2) = build(Some("2"))?;
    let (mut pair4, pf_pair4) = build(Some("4"))?;
    unsafe { std::env::remove_var("LUNATIC_ATTN_STAGE") };

    for &n in &positions {
        let ids: Vec<u32> = (0..n).map(|i| ((i as u64 * 7919 + 13) % 150_000) as u32).collect();
        let pos = n as u32;
        for (name, graph, pf) in [("stock", &mut stock, &pf_stock), ("paired2", &mut pair2, &pf_pair2), ("paired4", &mut pair4, &pf_pair4)] {
            prefill(graph, pf, &gpu, &g, &ids)?;
            let (a, _) = time_steps(graph, &gpu, &g, 7, pos, steps)?;
            let (b, _) = time_steps(graph, &gpu, &g, 7, pos, steps)?;
            println!("position {n}: {name} step {:.3} ms", 0.5 * (a + b) * 1e3);
        }
        // Both restart from the same prefill and take greedy steps with the same tokens.
        prefill(&mut stock, &pf_stock, &gpu, &g, &ids)?;
        prefill(&mut pair2, &pf_pair2, &gpu, &g, &ids)?;
        prefill(&mut pair4, &pf_pair4, &gpu, &g, &ids)?;
        let mut tok = 7u32;
        let (mut worst2, mut worst4) = (0.0f32, 0.0f32);
        let (mut diff2, mut diff4) = (0usize, 0usize);
        for k in 0..check_steps as u32 {
            let _ = stock.step(&gpu, &g, tok, pos + k)?;
            let _ = pair2.step(&gpu, &g, tok, pos + k)?;
            let _ = pair4.step(&gpu, &g, tok, pos + k)?;
            let ls = stock.read_role(&gpu, "logits")?;
            let l2 = pair2.read_role(&gpu, "logits")?;
            let l4 = pair4.read_role(&gpu, "logits")?;
            for ((x, y), z) in ls.iter().zip(&l2).zip(&l4) {
                if x.to_bits() != y.to_bits() {
                    diff2 += 1;
                    worst2 = worst2.max((x - y).abs());
                }
                if x.to_bits() != z.to_bits() {
                    diff4 += 1;
                    worst4 = worst4.max((x - z).abs());
                }
            }
            tok = argmax(&ls);
        }
        println!(
            "position {n}: after {check_steps} greedy steps, paired-2 differs in {diff2} logits (largest {worst2:.3e}); paired-4 in {diff4} (largest {worst4:.3e}); last token {tok}"
        );
        anyhow::ensure!(diff2 == 0 && diff4 == 0, "position {n}: paired logits differ");
    }
    Ok(())
}

fn argmax(v: &[f32]) -> u32 {
    let (mut best, mut bi) = (f32::NEG_INFINITY, 0usize);
    for (i, &x) in v.iter().enumerate() {
        if x > best {
            best = x;
            bi = i;
        }
    }
    bi as u32
}
