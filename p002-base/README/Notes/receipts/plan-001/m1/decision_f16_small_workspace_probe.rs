#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use gguf::Gguf;
use model::nemotron_decision::{pack_decision_batch, DecisionAttnLayoutKind, NemotronDecisionConfig};
use model::nemotron_decision_gpu::{
    decision_f16_copies, estimate_workspace_bytes, read_decision_output_rows, NemotronDecisionGpu,
    WORKSPACE_CAP_B, WORKSPACE_CAP_SEGS, WORKSPACE_INITIAL_CAP_N,
};
use sidecar::Sidecar;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use vk::Gpu;

#[test]
fn decision_f16_small_workspace_real() -> Result<()> {
    let gpu = Gpu::new()?;
    assert!(decision_f16_copies(&gpu));
    let model = PathBuf::from(std::env::var("NEMOTRON_DECISION_GGUF")?);
    let old = std::fs::read(std::env::var("ND_F16_REFERENCE_BITS")?)?;
    let g = Gguf::open(&model)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sc = Sidecar::open(&model.with_extension("qsc"))?;
    let mut eng = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
    let estimate = |n| estimate_workspace_bytes(&gpu, &cfg, n, WORKSPACE_CAP_SEGS, WORKSPACE_CAP_B);
    assert_eq!(WORKSPACE_INITIAL_CAP_N, 256);
    assert_eq!(estimate(256), 59_508_888);
    assert_eq!(estimate(512), 118_230_168);
    assert_eq!(estimate(1024), 353_113_240);
    let labels = read_decision_output_rows(&g, &cfg, &[1065, 1066, 1067, 1068])?;
    let suffix = [2019, 2050, 2147, 2377, 2340, 2551, 100];
    for count in [512usize, 1024] {
        let state: Vec<u32> = (0..count-suffix.len()).map(|i| 1000 + ((i as u32*331)%1009)).collect();
        let (ids, pos, segs, ro) = pack_decision_batch(
            DecisionAttnLayoutKind::StateSeesOwnQuestion, &state, &[&suffix],
        );
        let before = gpu.allocated.load(Ordering::Relaxed);
        let hidden = eng.eval_readout_hidden(&gpu, &ids, &pos, &segs, &ro)?;
        let delta = gpu.allocated.load(Ordering::Relaxed)-before;
        assert_eq!(delta, estimate(count));
        assert_eq!(hidden.len(), cfg.n_embd as usize);
        ensure!(hidden.iter().all(|x| x.is_finite()) && hidden.iter().any(|&x| x != 0.0));
        if count == 1024 {
            let logits: Vec<f32> = labels.chunks_exact(hidden.len())
                .map(|w| hidden.iter().zip(w).fold(0.0, |s, (&x,&w)| s+x*w))
                .collect();
            let h = bytemuck::cast_slice::<_,u8>(&hidden);
            let l = bytemuck::cast_slice::<_,u8>(&logits);
            let off = h.len()+l.len();
            ensure!(&old[off..off+h.len()] == h && &old[off+h.len()..off+h.len()+l.len()] == l,
                    "1024 differs from original forced-off decision");
        }
        println!("cap {count}: actual grow and estimate={delta}; 1024 compares hidden and labels to original forced-off");
    }
    Ok(())
}
