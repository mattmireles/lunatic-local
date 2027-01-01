#![cfg(all(feature = "metal", target_os = "macos"))]
//! Fast M=1 decode timing of the Qwen3.5 Metal graph at a given KV position.
//!
//! No prompt prefill: the KV cache is reset and the timing is the attention
//! schedule itself (weights are the real checkpoint's). Used for long-context
//! decode A/B (for example `LUNATIC_ATTN_SPLIT=0` vs the split-KV default).
//!
//! Q35_MODEL=<gguf> Q35_QSC=<qsc> Q35_POS=32768 [Q35_SWEEP=1] \
//!   cargo test --release --locked --features metal -p model --test q35_step_profile -- --ignored --nocapture
use anyhow::Result;
use gguf::Gguf;
use model::config::Config;
use model::gpu::GpuDecode;
use sidecar::Sidecar;
use vk::Gpu;

#[test]
#[ignore = "needs Q35_MODEL/Q35_QSC"]
fn q35_step_profile() -> Result<()> {
    let model = std::env::var("Q35_MODEL")?;
    let qsc = std::env::var("Q35_QSC")?;
    let pos: u32 = std::env::var("Q35_POS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32768);
    let gpu = Gpu::new()?;
    let g = Gguf::open(std::path::Path::new(&model))?;
    let cfg = Config::from_gguf(&g)?;
    let sc = Sidecar::open(std::path::Path::new(&qsc))?;
    let mut dec = GpuDecode::new(&g, &cfg, &sc, &gpu, 131072)?;
    dec.reset_state(&gpu)?;
    if std::env::var("Q35_SWEEP").is_ok() {
        let n = dec.steps();
        let kinds = dec.step_kinds(n);
        let mut prev = 0.0;
        for i in 1..=n {
            dec.debug_max_steps = Some(i);
            let t = std::time::Instant::now();
            let _ = dec.step(&gpu, &g, 1, pos)?;
            let dt = t.elapsed().as_secs_f64();
            println!(
                "{:4} {:70} step={:8.3} ms delta={:8.3} ms",
                i,
                kinds[i - 1],
                dt * 1e3,
                (dt - prev) * 1e3
            );
            prev = dt;
        }
        return Ok(());
    }
    dec.debug_max_steps = None;
    for _ in 0..5 {
        let t = std::time::Instant::now();
        let (_, gpu_s) = dec.step(&gpu, &g, 1, pos)?;
        println!(
            "fast step pos={pos}: wall={:.3} ms gpu={:.3} ms",
            t.elapsed().as_secs_f64() * 1e3,
            gpu_s * 1e3
        );
    }
    Ok(())
}
