#![cfg(all(feature = "vulkan", target_os = "macos"))]
//! Where the Metal DFlash drafter's greedy text leaves plain decode, with the plain model's
//! top-two logit margin at that token.
//!
//! Speculative decoding that verifies against the target's own logits must return the greedy
//! sequence exactly. When a batched verify pass sums in a different order from the single-token
//! pass, a token whose top two logits are close can be decided the other way. This test finds
//! the first differing token between the two paths on a real checkpoint and prints the
//! single-token margins around it, so the size of that near tie is on record.
//!
//! ```sh
//! QWEN35_TEST_MODEL=models/Qwen3.5-4B-Q4_K_M.gguf \
//! QWEN35_TEST_DFLASH=models/Qwen3.5-4B-DFlash-Q8_0.gguf \
//! cargo test --release --locked --features metal -p model --test qwen35_dflash_divergence -- --ignored --nocapture
//! ```
use gguf::Gguf;
use model::qwen35_metal::Qwen35MetalEngine;
use std::path::PathBuf;

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key).map(PathBuf::from)
}

const PROMPTS: [&str; 3] = [
    "Explain how a bicycle works, in plain prose with no headings.",
    "Write a Python function that returns the n-th Fibonacci number, then explain it.",
    "List five practical ways to reduce the energy a home uses, with one sentence each.",
];

fn generate(g: &Gguf, sc: &sidecar::Sidecar, gpu: &vk::Gpu, ids: &[u32], dflash: Option<&std::path::Path>, margin: Option<f32>, n: usize) -> anyhow::Result<(Vec<u32>, String, model::qwen35_metal::ExactRescoreStats)> {
    let mut q = Qwen35MetalEngine::open(g, sc, gpu, 4096, dflash, dflash.is_some())?;
    if let Some(m) = margin {
        q.set_exact_margin(m);
    }
    let mut out = Vec::new();
    q.generate_stream(gpu, g, ids, n, None, None, &[], &mut |t| { out.push(t); true })?;
    let text = tokenizer::Tokenizer::from_gguf(g)?.decode(&out)?;
    Ok((out, text, q.exact_rescore_stats()))
}

/// Plain decode against the DFlash drafter with every batched decision kept (the stock
/// behaviour, margin 0) and with near ties rescored by the single-token step.
#[test]
#[ignore = "needs QWEN35_TEST_MODEL, QWEN35_TEST_DFLASH and a Metal GPU"]
fn dflash_greedy_matches_plain_with_exact_rescore() -> anyhow::Result<()> {
    let (Some(model), Some(dflash)) = (env_path("QWEN35_TEST_MODEL"), env_path("QWEN35_TEST_DFLASH")) else {
        eprintln!("skipping: set QWEN35_TEST_MODEL and QWEN35_TEST_DFLASH");
        return Ok(());
    };
    let gpu = vk::Gpu::new()?;
    let g = Gguf::open(&model)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    let n_gen: usize = std::env::var("QWEN35_TEST_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(512);

    for (p, question) in PROMPTS.iter().enumerate() {
        let text = format!("<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n");
        let ids = tok.encode(&text)?;
        let t0 = std::time::Instant::now();
        let (plain, plain_text, _) = generate(&g, &sc, &gpu, &ids, None, None, n_gen)?;
        let plain_s = t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        let (stock, stock_text, _) = generate(&g, &sc, &gpu, &ids, Some(dflash.as_path()), Some(0.0), n_gen)?;
        let stock_s = t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        let (exact, exact_text, stats) = generate(&g, &sc, &gpu, &ids, Some(dflash.as_path()), None, n_gen)?;
        let exact_s = t0.elapsed().as_secs_f64();
        let common_stock = plain.iter().zip(&stock).take_while(|(a, b)| a == b).count();
        let same_text = |a: &str, b: &str| if a == b { "same text" } else { "text differs" };
        println!(
            "prompt {p}: plain {} tokens in {plain_s:.2} s ({:.1} tok/s); stock drafter {} tokens in {stock_s:.2} s ({:.1} tok/s), same as plain for the first {common_stock} tokens ({}); exact drafter {} tokens in {exact_s:.2} s ({:.1} tok/s), same tokens as plain: {}, same text: {}; stats {stats:?}",
            plain.len(), plain.len() as f64 / plain_s,
            stock.len(), stock.len() as f64 / stock_s, same_text(&stock_text, &plain_text),
            exact.len(), exact.len() as f64 / exact_s, exact == plain, same_text(&exact_text, &plain_text),
        );
        assert_eq!(exact, plain, "prompt {p}: exact drafter left plain decode");
    }
    Ok(())
}

/// Two measurements on one prompt. First, with every decision row rescored by the single-token
/// step: how many rows that changes, and how far a batched FP16 logit lies from the single-token
/// logit at the tokens the single-token step ranks best. Second, where that fully rescored
/// drafter still leaves plain decode, with plain decode's top-two margin at that token: a large
/// margin there means the two paths differ in their state, not only in one row's logits.
#[test]
#[ignore = "needs QWEN35_TEST_MODEL, QWEN35_TEST_DFLASH and a Metal GPU; slow (every row rescored)"]
fn dflash_batched_logit_delta_census() -> anyhow::Result<()> {
    let (Some(model), Some(dflash)) = (env_path("QWEN35_TEST_MODEL"), env_path("QWEN35_TEST_DFLASH")) else {
        eprintln!("skipping: set QWEN35_TEST_MODEL and QWEN35_TEST_DFLASH");
        return Ok(());
    };
    let gpu = vk::Gpu::new()?;
    let g = Gguf::open(&model)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    let n_gen: usize = std::env::var("QWEN35_TEST_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let plain_margin_at = |prefix: &[u32]| -> anyhow::Result<(usize, f32, usize, f32)> {
        let mut q = Qwen35MetalEngine::open(&g, &sc, &gpu, 4096, None, false)?;
        let (logits, _) = q.eval_logits(&gpu, &g, prefix)?;
        let (t1, v1, t2, v2) = top_two(&logits);
        Ok((t1, v1, t2, v2))
    };
    for (p, question) in PROMPTS.iter().enumerate() {
        let text = format!("<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n");
        let ids = tok.encode(&text)?;
        let (plain, _, _) = generate(&g, &sc, &gpu, &ids, None, None, n_gen)?;
        let (all, _, stats) = generate(&g, &sc, &gpu, &ids, Some(dflash.as_path()), Some(f32::INFINITY), n_gen)?;
        let common = plain.iter().zip(&all).take_while(|(a, b)| a == b).count();
        let mut seq = ids.clone();
        seq.extend_from_slice(&plain[..common]);
        let (t1, v1, t2, v2) = plain_margin_at(&seq)?;
        println!(
            "prompt {p}: every row rescored: {} of {} decision rows rescored, {} of them with a different best token than the batched row; largest batched-vs-single-token logit difference at the single-token best tokens {:.4}; identical to plain for the first {common} tokens of {}",
            stats.rescored, stats.rows, stats.flips, stats.max_delta, plain.len());
        if common < plain.len() {
            println!(
                "  at the first differing token plain decode picks {} over {} by a margin of {:.4} on its own state; the fully rescored drafter picked {}",
                t1, t2, v1 - v2, all[common]);
        }
    }
    Ok(())
}

fn top_two(row: &[f32]) -> (usize, f32, usize, f32) {
    let mut b = (0usize, f32::NEG_INFINITY);
    let mut s = (0usize, f32::NEG_INFINITY);
    for (i, &v) in row.iter().enumerate() {
        if v > b.1 {
            s = b;
            b = (i, v);
        } else if v > s.1 {
            s = (i, v);
        }
    }
    (b.0, b.1, s.0, s.1)
}
