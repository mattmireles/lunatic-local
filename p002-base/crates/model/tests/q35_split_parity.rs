#![cfg(all(feature = "metal", target_os = "macos"))]
//! Greedy and teacher-forced parity between the stock and split-KV Qwen3.5
//! Metal decode schedules, using real prefill KV from the same token sequence.
//!
//! `Q35_TEXT_FILE` tokenizes a frozen text file (repeating/truncating to
//! `Q35_N`); otherwise a deterministic synthetic token sequence is used.
//! `Q35_AUTO=1` selects the automatic policy; otherwise `Q35_FORCE_S` forces a
//! split count. `Q35_TEACHER=1` feeds the stock token to both engines and
//! reports next-token agreement; the default free-runs both and reports the
//! first divergence.
//!
//! Q35_MODEL=<gguf> Q35_QSC=<qsc> [Q35_N=2048] [Q35_NEW=32] [Q35_AUTO=1] \
//! [Q35_TEACHER=1] [Q35_TEXT_FILE=frozen.txt] \
//!   cargo test --release --locked --features metal -p model --test q35_split_parity -- --ignored --nocapture
use anyhow::Result;
use gguf::Gguf;
use model::config::Config;
use model::gpu::GpuDecode;
use model::gpu_prefill::GpuPrefill;
use sidecar::Sidecar;
use tokenizer::Tokenizer;
use vk::Gpu;

fn engine(
    g: &Gguf,
    sc: &Sidecar,
    cfg: &Config,
    gpu: &Gpu,
    split: &str,
) -> Result<(GpuDecode, GpuPrefill)> {
    // SAFETY: this test is single-threaded and sets the split policy before each engine load.
    unsafe { std::env::set_var("LUNATIC_ATTN_SPLIT", split) };
    let dec = GpuDecode::new(g, cfg, sc, gpu, 131072)?;
    let pf = GpuPrefill::new(&dec, g, sc, gpu, 512)?;
    Ok((dec, pf))
}

fn tokens_for(g: &Gguf, n: usize) -> Result<Vec<u32>> {
    if let Ok(path) = std::env::var("Q35_TEXT_FILE") {
        let text = std::fs::read_to_string(path)?;
        let tok = Tokenizer::from_gguf(g)?;
        let mut ids = tok.encode(&text)?;
        assert!(!ids.is_empty(), "frozen text has no tokens");
        while ids.len() < n {
            let copy = ids.clone();
            ids.extend_from_slice(&copy);
        }
        ids.truncate(n);
        Ok(ids)
    } else {
        Ok((0..n).map(|i| 1 + ((i * 7 + 3) % 1000) as u32).collect())
    }
}

#[test]
#[ignore = "needs Q35_MODEL/Q35_QSC"]
fn q35_split_parity() -> Result<()> {
    let model = std::env::var("Q35_MODEL")?;
    let qsc = std::env::var("Q35_QSC")?;
    let n: usize = std::env::var("Q35_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let new_tokens: usize = std::env::var("Q35_NEW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let auto = std::env::var("Q35_AUTO").is_ok();
    let teacher = std::env::var("Q35_TEACHER").is_ok();
    let force = if auto {
        String::new()
    } else {
        std::env::var("Q35_FORCE_S").unwrap_or_else(|_| "16".into())
    };
    let gpu = Gpu::new()?;
    let g = Gguf::open(std::path::Path::new(&model))?;
    let cfg = Config::from_gguf(&g)?;
    let sc = Sidecar::open(std::path::Path::new(&qsc))?;
    let tokens = tokens_for(&g, n)?;

    let (stock, pf_stock) = engine(&g, &sc, &cfg, &gpu, "0")?;
    let (mut stock_tok, _) = pf_stock.run(&stock, &gpu, &g, &tokens, 0)?;
    let (split, pf_split) = engine(&g, &sc, &cfg, &gpu, &force)?;
    let (mut split_tok, _) = pf_split.run(&split, &gpu, &g, &tokens, 0)?;
    let mut first_divergence = if stock_tok == split_tok {
        None
    } else {
        Some(0usize)
    };
    let mut mismatches = 0usize;
    let mut stock_gen = Vec::with_capacity(new_tokens);
    let mut split_gen = Vec::with_capacity(new_tokens);
    for i in 0..new_tokens {
        if first_divergence.is_some() && !teacher {
            break;
        }
        let pos = n as u32 + i as u32;
        let feed = if teacher { stock_tok } else { split_tok };
        let (a, _) = stock.step(&gpu, &g, stock_tok, pos)?;
        let (b, _) = split.step(&gpu, &g, feed, pos)?;
        stock_tok = a;
        stock_gen.push(a);
        split_gen.push(b);
        if teacher {
            if a != b {
                mismatches += 1;
                if first_divergence.is_none() {
                    first_divergence = Some(i + 1);
                }
            }
        } else {
            split_tok = b;
            if stock_tok != split_tok {
                first_divergence = Some(i + 1);
            }
        }
    }
    let policy = if auto {
        "auto policy".to_string()
    } else {
        format!("forced S={force}")
    };
    if teacher {
        println!(
            "teacher-forced: {mismatches} / {new_tokens} next-token mismatches at N={n} ({policy})"
        );
    } else if let Some(at) = first_divergence {
        println!("DIVERGED at generated token {at} (stock {stock_tok}, split {split_tok})");
    } else {
        println!("identical: {new_tokens} greedy tokens at N={n} ({policy})");
    }
    if std::env::var("Q35_DUMP_TEXT").is_ok() {
        let tok = Tokenizer::from_gguf(&g)?;
        println!("stock text: {}", tok.decode(&stock_gen)?);
        println!("split text: {}", tok.decode(&split_gen)?);
    }
    Ok(())
}
