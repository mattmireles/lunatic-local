#![cfg(target_os = "macos")]
//! Verify passes of a real Qwen4 checkpoint against plain decode, from the same state: `QWEN4_GGUF=<trunk> cargo test
//! --release -p model --test qwen4_verify_real -- --ignored --nocapture`. A pass that reads something it did not write,
//! or races, changes from run to run.

use anyhow::{Context, Result};
use gguf::Gguf;
use model::{qwen4::Qwen4Config, qwen4_dflash2_gpu::Df2DraftTree, qwen4_gpu::Qwen4Gpu};
use vk::Gpu;

fn softmax(l: &[f32]) -> Vec<f64> {
    let top = l.iter().cloned().fold(f32::MIN, f32::max);
    let p: Vec<f64> = l.iter().map(|v| ((v - top) as f64).exp()).collect();
    let s: f64 = p.iter().sum();
    p.iter().map(|v| v / s).collect()
}

fn kl(a: &[f32], b: &[f32]) -> f64 {
    let (p, q) = (softmax(a), softmax(b));
    p.iter().zip(&q).map(|(p, q)| if *p > 1e-12 { p * (p / q.max(1e-300)).ln() } else { 0.0 }).sum()
}

#[test]
#[ignore = "needs QWEN4_GGUF"]
fn verify_repeats_and_follows_decode() -> Result<()> {
    let path = std::env::var("QWEN4_GGUF").context("set QWEN4_GGUF")?;
    let gpu = Gpu::new()?;
    let g = Gguf::open(std::path::Path::new(&path))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let sc = model::weight_image::open(&g, &gpu, 16384, 0)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let vocab = cfg.vocab_size as usize;
    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 4096, 8, None, false)?;
    let text = tok.tokenize_protocol_segment(include_str!("../../../LICENSE"))?;
    // Within dense attention, across its end at 2048 tokens for each row in turn, and past it.
    let starts = [40u32, 2037, 2042, 2046, 2100];
    let mut pos = 0u32;
    let mut worst = 0.0f64;
    for start in starts {
        while pos < start {
            eng.step(&gpu, text[pos as usize], pos)?;
            pos += 1;
        }
        let mut passes: Vec<(usize, Vec<f32>)> = Vec::new();
        for n in 2..=8usize {
            let toks = &text[start as usize..][..n];
            let mut first: Vec<f32> = Vec::new();
            let (preds, _) = eng.step_verify_slice(&gpu, toks, start, Some(&mut first))?;
            for (i, row) in first.chunks(vocab).enumerate() {
                assert_eq!(model::sample::argmax(row), preds[i], "pos {start} n {n} row {i}: sampled head");
            }
            for run in 0..6 {
                let mut again = Vec::new();
                eng.step_verify_slice(&gpu, toks, start, Some(&mut again))?;
                let moved = first.iter().zip(&again).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(moved, 0, "pos {start} n {n}: run {run} moved {moved} logits");
                assert_eq!(eng.step_verify_slice(&gpu, toks, start, None)?.0, preds, "pos {start} n {n}: greedy head");
            }
            passes.push((n, first));
        }
        // On M5+ no kernel mixes tokens, so a row does not depend on the ones after it, padding included.
        if gpu.has_nax() {
            for pair in passes.windows(2).filter(|p| p[0].0 != 2 && p[0].0 != 4) {
                let (short, long) = (&pair[0].1, &pair[1].1);
                assert!(short.iter().zip(long).all(|(a, b)| a.to_bits() == b.to_bits()), "pos {start}: {} tokens give other rows than {}", pair[0].0, pair[1].0);
            }
        }
        // A tree whose nodes 0, 1, 3, 6 are the text and whose other nodes are wrong drafts: the text's rows must not see them.
        let t = &text[start as usize..];
        let tree = Df2DraftTree {
            tokens: vec![t[0], t[1], 11, t[2], 25, 13, t[3], 220],
            parents: vec![0, 0, 0, 1, 1, 2, 3, 3],
            depths: vec![0, 1, 1, 2, 2, 2, 3, 3],
            anc_masks: vec![1, 0b11, 0b101, 0b1011, 0b10011, 0b100101, 0b1001011, 0b10001011],
            cum_probs: vec![1.0; 8],
            raw_probs: vec![1.0; 8],
            is_linear: false,
            raw_pred_acc: 0.0,
            ..Default::default()
        };
        let mut branched = Vec::new();
        eng.step_verify_tree(&gpu, &tree, start, Some(&mut branched))?;
        for run in 0..6 {
            let mut again = Vec::new();
            eng.step_verify_tree(&gpu, &tree, start, Some(&mut again))?;
            assert!(branched.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()), "tree at {start}: run {run} differs");
        }
        // What plain decode says; it moves the state on.
        let mut plain = Vec::new();
        for (i, &t) in text[start as usize..][..8].iter().enumerate() {
            plain.push(eng.step_logits(&gpu, t, start + i as u32)?.1);
        }
        pos = start + 8;
        for (n, l) in &passes {
            let d: Vec<f64> = l.chunks(vocab).zip(&plain).map(|(a, b)| kl(b, a)).collect();
            eprintln!("pos {start} n {n}: KL from decode {}", d.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>().join(" "));
            worst = d.iter().cloned().fold(worst, f64::max);
        }
        let d: Vec<f64> = [0usize, 1, 3, 6].iter().enumerate().map(|(i, &node)| kl(&plain[i], &branched[node * vocab..][..vocab])).collect();
        eprintln!("pos {start} tree: KL from decode {}", d.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>().join(" "));
        worst = d.iter().cloned().fold(worst, f64::max);
    }
    eprintln!("worst KL {worst:.2e}");
    // At 2042, on a near tie, the kernels of M1-M4 (`LUNATIC_ENABLE_NAX=0`) reach 0.2.
    assert!(worst < 0.4, "a verify pass strays from decode: KL {worst}");
    Ok(())
}
