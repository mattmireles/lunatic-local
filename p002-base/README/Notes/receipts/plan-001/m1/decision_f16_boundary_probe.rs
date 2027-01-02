#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use gguf::Gguf;
use model::nemotron_decision::{pack_decision_batch, DecisionAttnLayoutKind, NemotronDecisionConfig};
use model::nemotron_decision_gpu::{
    decision_f16_copies, estimate_workspace_bytes, read_decision_output_rows, workspace_growth_cap,
    NemotronDecisionGpu, WORKSPACE_CAP_B, WORKSPACE_CAP_SEGS, WORKSPACE_INITIAL_CAP_N,
};
use sidecar::Sidecar;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::Instant;
use vk::Gpu;

#[test]
fn decision_f16_threshold_real() -> Result<()> {
    let gpu = Gpu::new()?;
    let path = PathBuf::from(std::env::var("NEMOTRON_DECISION_GGUF")?);
    let output = std::env::var("ND_F16_OUTPUT")?;
    let enabled = std::env::var("LUNATIC_DEC_F16")? == "1";
    assert_eq!(decision_f16_copies(&gpu), enabled);
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sc = Sidecar::open(&path.with_extension("qsc"))?;
    let mut eng = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
    let mut cap = WORKSPACE_INITIAL_CAP_N;
    let labels = read_decision_output_rows(&g, &cfg, &[1065, 1066, 1067, 1068])?;
    let suffix = [2019, 2050, 2147, 2377, 2340, 2551, 100];
    let mut bytes = Vec::new();
    for count in [1023usize, 1024, 1025, 2048] {
        let state: Vec<u32> = (0..count - suffix.len())
            .map(|i| 1000 + ((i as u32 * 331) % 1009))
            .collect();
        let (ids, pos, segs, readouts) = pack_decision_batch(
            DecisionAttnLayoutKind::StateSeesOwnQuestion, &state, &[&suffix],
        );
        assert_eq!(ids.len(), count);
        let start_allocated = gpu.allocated.load(Ordering::Relaxed);
        let h = eng.eval_readout_hidden(&gpu, &ids, &pos, &segs, &readouts)?;
        let new_cap = workspace_growth_cap(count, cap);
        let estimate = estimate_workspace_bytes(&gpu, &cfg, new_cap, WORKSPACE_CAP_SEGS, WORKSPACE_CAP_B);
        let allocated = gpu.allocated.load(Ordering::Relaxed);
        assert_eq!(allocated-start_allocated, if new_cap == cap { 0 } else { estimate });
        cap = new_cap;
        ensure!(h.iter().all(|y| y.is_finite()) && h.iter().any(|&y| y != 0.0));
        let d = cfg.n_embd as usize;
        assert_eq!(h.len(), d);
        let logits: Vec<f32> = labels.chunks_exact(d)
            .map(|w| h.iter().zip(w).fold(0.0, |s, (&x, &w)| s + x * w))
            .collect();
        assert_eq!(logits.len(), 4);
        ensure!(logits.iter().all(|y| y.is_finite()));
        bytes.extend_from_slice(bytemuck::cast_slice(&h));
        bytes.extend_from_slice(bytemuck::cast_slice(&logits));
        let mut ms = Vec::new();
        for _ in 0..2 {
            let t = Instant::now();
            let replay = eng.eval_readout_hidden(&gpu, &ids, &pos, &segs, &readouts)?;
            ms.push(t.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(bytemuck::cast_slice::<_, u8>(&h), bytemuck::cast_slice::<_, u8>(&replay));
            assert_eq!(gpu.allocated.load(Ordering::Relaxed), allocated);
        }
        println!("decision-f16 arm={} tokens={count} cap={cap} workspace={estimate} hidden={} logits={} warm_ms={ms:?}",
                 u8::from(enabled), h.len(), logits.len());
    }
    std::fs::write(output, bytes)?;
    Ok(())
}
