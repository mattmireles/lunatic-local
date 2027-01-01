#![cfg(all(feature = "metal", target_os = "macos"))]
//! Greedy output parity between the stock fused attention schedule and split-KV.
//!
//! Prefills the same real token sequence into two copies of the model (one with
//! `LUNATIC_ATTN_SPLIT=0`, one with the policy under test), then free-runs both
//! from the last logits. `Q35_AUTO=1` exercises the automatic policy; otherwise
//! `Q35_FORCE_S` forces a split count (default 16).
//!
//! Q35_MODEL=<gguf> Q35_QSC=<qsc> [Q35_N=2048] [Q35_NEW=32] [Q35_AUTO=1] \
//!   cargo test --release --locked --features metal -p model --test q35_split_parity -- --ignored --nocapture
use anyhow::Result;
use gguf::Gguf;
use model::config::Config;
use model::gpu::GpuDecode;
use model::gpu_prefill::GpuPrefill;
use sidecar::Sidecar;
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
    let force = if auto {
        String::new()
    } else {
        std::env::var("Q35_FORCE_S").unwrap_or_else(|_| "16".into())
    };
    let gpu = Gpu::new()?;
    let g = Gguf::open(std::path::Path::new(&model))?;
    let cfg = Config::from_gguf(&g)?;
    let sc = Sidecar::open(std::path::Path::new(&qsc))?;
    // Ordinary text token sequence; prefill fills KV with real non-zero values.
    let tokens: Vec<u32> = (0..n).map(|i| 1 + ((i * 7 + 3) % 1000) as u32).collect();

    let (stock, pf_stock) = engine(&g, &sc, &cfg, &gpu, "0")?;
    let (mut stock_tok, _) = pf_stock.run(&stock, &gpu, &g, &tokens, 0)?;
    let (split, pf_split) = engine(&g, &sc, &cfg, &gpu, &force)?;
    let (mut split_tok, _) = pf_split.run(&split, &gpu, &g, &tokens, 0)?;
    let mut first_divergence = None;
    if stock_tok != split_tok {
        first_divergence = Some(0);
    }
    for i in 0..new_tokens {
        if first_divergence.is_some() {
            break;
        }
        let pos = n as u32 + i as u32;
        let (a, _) = stock.step(&gpu, &g, stock_tok, pos)?;
        let (b, _) = split.step(&gpu, &g, split_tok, pos)?;
        stock_tok = a;
        split_tok = b;
        if stock_tok != split_tok {
            first_divergence = Some(i + 1);
        }
    }
    match first_divergence {
        Some(at) => {
            println!("DIVERGED at generated token {at} (stock {stock_tok}, split {split_tok})")
        }
        None => println!(
            "identical: {new_tokens} greedy tokens at N={n} ({})",
            if auto {
                "auto policy".to_string()
            } else {
                format!("forced S={force}")
            }
        ),
    }
    Ok(())
}
