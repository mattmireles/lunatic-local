#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use gguf::Gguf;
use model::nemotron_decision::{pack_decision_batch, read_decision_output_rows, DecisionAttnLayoutKind, NemotronDecisionConfig};
use model::nemotron_decision_gpu::{estimate_workspace_bytes, workspace_growth_cap, NemotronDecisionGpu, WORKSPACE_CAP_B, WORKSPACE_CAP_SEGS, WORKSPACE_INITIAL_CAP_N};
use sha2::{Digest, Sha256};
use std::{path::PathBuf, sync::atomic::Ordering, time::Instant};
use vk::Gpu;

#[test]
fn decision_alias_workspace_probe() -> Result<()> {
    let path = PathBuf::from(std::env::var("NEMOTRON_DECISION_GGUF")?);
    let requested = std::env::var("LUNATIC_ND_SCRATCH_ALIAS").as_deref() == Ok("1");
    let g = Gguf::open(&path)?;
    let sc = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    ensure!(!sc.needs_rebuild(&g), "expected pinned sidecar");
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let gpu = Gpu::new()?;
    ensure!(gpu.apple_family() == 7, "Apple7 proof only");
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
    let weights = read_decision_output_rows(&g, &cfg, &[1065, 1066, 1067, 1068])?;
    let score = |h: &[f32]| -> Vec<f32> {
        let e = cfg.n_embd as usize;
        h.chunks_exact(e).flat_map(|x| weights.chunks_exact(e).map(move |w| x.iter().zip(w).fold(0.0, |sum, (&x, &w)| sum + x * w))).collect()
    };
    let questions: Vec<Vec<u32>> = (0..8).map(|i| vec![105 + i, 77, 291, 11, 16, 21, 23, cfg.readout_token_id]).collect();
    let suffixes: Vec<_> = questions.iter().map(Vec::as_slice).collect();
    let ws = |cap| estimate_workspace_bytes(&gpu, &cfg, cap, WORKSPACE_CAP_SEGS, WORKSPACE_CAP_B);
    let flat_start = gpu.allocated.load(Ordering::Relaxed);
    for (i, (state_len, suffix)) in [(2294u32, &suffixes[..1]), (260, &suffixes[..])].into_iter().enumerate() {
        let state: Vec<_> = (0..state_len).map(|i| 20 + i % 83).collect();
        let (ids, pos, seg, ro) = pack_decision_batch(DecisionAttnLayoutKind::StateSeesOwnQuestion, &state, suffix);
        let cap = workspace_growth_cap(ids.len(), WORKSPACE_INITIAL_CAP_N);
        ensure!(cap == 2560);
        if requested && i == 0 {
            for bad_start in [1, 0] {
                let mut bad = seg.clone();
                if bad_start != 0 { bad[0].q_start = bad_start; }
                else { bad.push(bad[0]); }
                let e = engine.eval_readout_hidden(&gpu, &ids, &pos, &bad, &ro).unwrap_err();
                ensure!(e.to_string().contains("sorted full query partition"));
                ensure!(gpu.allocated.load(Ordering::Relaxed) == flat_start, "unsafe partition allocated before rejection");
            }
            println!("unsafe partitions rejected before allocation: gap and overlap");
        }
        let start = Instant::now();
        let hidden = engine.eval_readout_hidden(&gpu, &ids, &pos, &seg, &ro)?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        ensure!(hidden.iter().all(|x| x.is_finite()) && hidden.iter().any(|&x| x != 0.0));
        let logits = score(&hidden);
        let allocated = gpu.allocated.load(Ordering::Relaxed) - flat_start;
        ensure!(allocated == ws(cap), "actual {allocated} versus predicted {}", ws(cap));
        let h = Sha256::digest(bytemuck::cast_slice(&hidden));
        let l = Sha256::digest(bytemuck::cast_slice(&logits));
        println!("alias={requested} rows={} cap={cap} hidden_values={} hidden={h:x} label_logits={} logits={l:x} ws_actual={allocated} ws32k={} ws100k={} ms={ms:.3}", ids.len(), hidden.len(), logits.len(), ws(32768), ws(100000));
    }
    Ok(())
}
