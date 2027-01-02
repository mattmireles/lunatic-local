#![cfg(all(feature = "metal", target_os = "macos"))]
//! Scratch (M2 lane): time a prefill of the frozen ids at two lengths and dump the last logit row.
//!
//! Q35_MODEL=<gguf> Q35_IDS=<ids.json> Q35_LENS=4096,16384 Q35_OUT=<file> \
//! cargo test --release --locked --features metal -p model --test q35_prefill_time -- --ignored --nocapture
use gguf::Gguf;
use model::config::Config;
use model::gpu::GpuDecode;
use model::gpu_prefill::GpuPrefill;
use sidecar::Sidecar;
use std::io::Write;
use std::time::Instant;

fn json_ids(file: &str) -> anyhow::Result<Vec<u32>> {
    let v: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(file)?)?;
    Ok(v.into_iter().map(|x| x.as_u64().unwrap() as u32).collect())
}

#[test]
#[ignore = "needs Q35_MODEL and a Metal GPU"]
fn prefill_time() -> anyhow::Result<()> {
    let Some(model) = std::env::var_os("Q35_MODEL").map(std::path::PathBuf::from) else {
        eprintln!("skipping: set Q35_MODEL");
        return Ok(());
    };
    let ids = json_ids(&std::env::var("Q35_IDS")?)?;
    let lens: Vec<usize> = std::env::var("Q35_LENS").unwrap_or_else(|_| "4096".into()).split(',').filter_map(|s| s.parse().ok()).collect();
    let ctx = (ids.len() + 4096).max(8192) as u32;
    let gpu = vk::Gpu::new()?;
    let g = Gguf::open(&model)?;
    let cfg = Config::from_gguf(&g)?;
    let sc = Sidecar::open(&model.with_extension("qsc"))?;
    let mut graph = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
    let pf = GpuPrefill::new(&graph, &g, &sc, &gpu, 4096)?;
    let mut out = std::fs::File::create(std::env::var("Q35_OUT")?)?;
    for &n in &lens {
        let reps: usize = std::env::var("Q35_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        for rep in 0..reps {
            graph.reset_state(&gpu)?;
            let t = Instant::now();
            let mut pos = 0u32;
            let mut gpu_s = 0.0;
            for chunk in ids[..n].chunks(4096) {
                let (_, gs) = pf.run(&mut graph, &gpu, &g, chunk, pos)?;
                gpu_s += gs;
                pos += chunk.len() as u32;
            }
            println!("prefill {n} tokens rep {rep}: wall {:.2} s, GPU {:.2} s", t.elapsed().as_secs_f64(), gpu_s);
        }
        let logits = graph.read_role(&gpu, "logits")?;
        out.write_all(bytemuck::cast_slice(&logits))?;
    }
    Ok(())
}
