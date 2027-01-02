#![cfg(all(feature = "metal", target_os = "macos"))]
//! Scratch diagnostic (Plan 003, M2 lane): fused stage 8 attention against the forced split path with
//! three query heads per warp, both stepping from one saved state. A-B-B-A plus a split R1 sanity run.
//!
//! Q35_SAME_MODEL=<gguf> Q35_SAME_IDS=<ids.json> Q35_SAME_TOKENS=<toks.json> \
//! cargo test --release --locked --features metal -p model --test q35_r3_same_state -- --ignored --nocapture
use gguf::Gguf;
use model::config::Config;
use model::gpu::GpuDecode;
use model::gpu_prefill::GpuPrefill;
use sidecar::Sidecar;
use std::path::PathBuf;
use std::time::Instant;

const CHUNK: usize = 4096;

fn prefill(graph: &mut GpuDecode, pf: &GpuPrefill, gpu: &vk::Gpu, g: &Gguf, ids: &[u32]) -> anyhow::Result<f64> {
    graph.reset_state(gpu)?;
    let t = Instant::now();
    let mut pos = 0u32;
    for chunk in ids.chunks(CHUNK) {
        pf.run(graph, gpu, g, chunk, pos)?;
        pos += chunk.len() as u32;
    }
    Ok(t.elapsed().as_secs_f64())
}

fn json_ids(file: &str) -> anyhow::Result<Vec<u32>> {
    let text = std::fs::read_to_string(file)?;
    let v: Vec<serde_json::Value> = serde_json::from_str(&text)?;
    Ok(v.into_iter().map(|x| x.as_u64().unwrap() as u32).collect())
}

struct Run {
    gpu_ms: Vec<f64>,
    wall_ms: Vec<f64>,
    logits: Vec<Vec<f32>>,
    top1: Vec<u32>,
}

fn run_from_state(graph: &GpuDecode, gpu: &vk::Gpu, g: &Gguf, saved: &(vk::Buf, vk::Buf, vk::Buf), layer_bytes: u64, ids_len: usize, toks: &[u32], steps: usize) -> anyhow::Result<Run> {
    graph.reset_state(gpu)?;
    graph.p003_same_rewind(gpu, saved, layer_bytes)?;
    let pos0 = ids_len as u32;
    let mut r = Run { gpu_ms: vec![], wall_ms: vec![], logits: vec![], top1: vec![] };
    let mut tok = toks[0];
    for k in 0..steps {
        let t = Instant::now();
        let (top, gpu_s) = graph.step(gpu, g, tok, pos0 + k as u32)?;
        r.wall_ms.push(t.elapsed().as_secs_f64() * 1e3);
        r.gpu_ms.push(gpu_s * 1e3);
        r.logits.push(graph.read_role(gpu, "logits")?);
        r.top1.push(top);
        tok = toks[k + 1];
    }
    Ok(r)
}

fn stats(v: &[f64]) -> (f64, f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (s[s.len() / 2], s[0], *s.last().unwrap())
}

fn compare(a: &Run, b: &Run) -> (usize, f32, f64, usize, usize) {
    // differing entries, largest difference, lowest cosine, top-1 mismatches, first differing step
    let (mut differing, mut worst, mut cos, mut top_mis, mut first) = (0usize, 0.0f32, 1.0f64, 0usize, usize::MAX);
    for (k, (x, y)) in a.logits.iter().zip(b.logits.iter()).enumerate() {
        let mut d = 0usize;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (p, q) in x.iter().zip(y.iter()) {
            if p.to_bits() != q.to_bits() {
                d += 1;
                worst = worst.max((p - q).abs());
            }
            dot += (*p as f64) * (*q as f64);
            na += (*p as f64) * (*p as f64);
            nb += (*q as f64) * (*q as f64);
        }
        differing += d;
        cos = cos.min(dot / (na.sqrt() * nb.sqrt()));
        if a.top1[k] != b.top1[k] {
            top_mis += 1;
        }
        if d > 0 && first == usize::MAX {
            first = k;
        }
    }
    if first == usize::MAX {
        first = usize::MAX;
    }
    (differing, worst, cos, top_mis, first)
}

#[test]
#[ignore = "needs Q35_SAME_MODEL and a Metal GPU"]
fn fused_vs_split_r3_from_one_state() -> anyhow::Result<()> {
    let Some(model) = std::env::var_os("Q35_SAME_MODEL").map(PathBuf::from) else {
        eprintln!("skipping: set Q35_SAME_MODEL");
        return Ok(());
    };
    let ids = json_ids(&std::env::var("Q35_SAME_IDS")?)?;
    let toks = json_ids(&std::env::var("Q35_SAME_TOKENS")?)?;
    let steps = toks.len().saturating_sub(1).min(63);
    let ctx = (ids.len() + toks.len() + 4096).max(8192) as u32;
    let gpu = vk::Gpu::new()?;
    let g = Gguf::open(&model)?;
    let cfg = Config::from_gguf(&g)?;
    let sc = Sidecar::open(&model.with_extension("qsc"))?;
    let layer_bytes = ids.len() as u64 * 4 * 256 * 2;

    // The prefill graph: fused attention, stage 0, split off.
    let saved = {
        unsafe { std::env::set_var("LUNATIC_ATTN_STAGE", "0"); std::env::set_var("LUNATIC_ATTN_SPLIT", "0"); std::env::remove_var("P003_SPLIT"); std::env::remove_var("LUNATIC_ATTN_R3") };
        let mut graph = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
        let pf = GpuPrefill::new(&graph, &g, &sc, &gpu, CHUNK)?;
        let secs = prefill(&mut graph, &pf, &gpu, &g, &ids)?;
        println!("one prefill of {} tokens took {secs:.1} s; {} KV planes", ids.len(), graph.p003_same_planes());
        graph.p003_same_save(&gpu, layer_bytes)?
    };

    let build = |stage: u32, split: Option<u32>, r3: Option<u32>| -> anyhow::Result<GpuDecode> {
        unsafe {
            std::env::set_var("LUNATIC_ATTN_STAGE", stage.to_string());
            match split { Some(s) => std::env::set_var("LUNATIC_ATTN_SPLIT", s.to_string()), None => std::env::set_var("LUNATIC_ATTN_SPLIT", "0") }
            match split { Some(_) => std::env::set_var("P003_SPLIT", "1"), None => std::env::remove_var("P003_SPLIT") }
            match r3 { Some(v) => std::env::set_var("LUNATIC_ATTN_R3", v.to_string()), None => std::env::remove_var("LUNATIC_ATTN_R3") }
        }
        let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
        unsafe { std::env::remove_var("LUNATIC_ATTN_STAGE"); std::env::remove_var("LUNATIC_ATTN_SPLIT"); std::env::remove_var("P003_SPLIT"); std::env::remove_var("LUNATIC_ATTN_R3") };
        Ok(graph)
    };
    let a = build(8, None, None)?;
    let b = build(8, Some(32), Some(1))?;
    let c = build(8, Some(32), Some(0))?;

    let ra1 = run_from_state(&a, &gpu, &g, &saved, layer_bytes, ids.len(), &toks, steps)?;
    let rb1 = run_from_state(&b, &gpu, &g, &saved, layer_bytes, ids.len(), &toks, steps)?;
    let rb2 = run_from_state(&b, &gpu, &g, &saved, layer_bytes, ids.len(), &toks, steps)?;
    let ra2 = run_from_state(&a, &gpu, &g, &saved, layer_bytes, ids.len(), &toks, steps)?;
    let rc = run_from_state(&c, &gpu, &g, &saved, layer_bytes, ids.len(), &toks, steps)?;

    for (name, r) in [("A fused stage 8, split off, run 1", &ra1), ("B forced split, R3, run 1", &rb1), ("B forced split, R3, run 2", &rb2), ("A fused stage 8, split off, run 2", &ra2), ("C forced split, R1 (sanity)", &rc)] {
        let (med, min, max) = stats(&r.gpu_ms[1..]);
        let (wmed, _, _) = stats(&r.wall_ms[1..]);
        println!("{name}: {} steps after one warm-up; GPU ms per step median {med:.3} [{min:.3}, {max:.3}], wall median {wmed:.3}; total GPU {:.1} ms", steps - 1, r.gpu_ms[1..].iter().sum::<f64>());
    }
    for (name, x, y) in [("A1 vs A2", &ra1, &ra2), ("B1 vs B2", &rb1, &rb2), ("A vs B", &ra1, &rb1), ("B vs A2", &rb2, &ra2), ("A vs C", &ra1, &rc), ("C vs B", &rc, &rb1)] {
        let (differing, worst, cos, top_mis, first) = compare(x, y);
        println!("{name}: {differing} differing logit entries, largest {worst:.3e}, lowest cosine {cos:.6}, {top_mis} top-1 mismatches, first differing step {}", if first == usize::MAX { "none".to_string() } else { first.to_string() });
    }
    println!("generated top-1 (A1): {:?}", &ra1.top1[..steps.min(16)]);
    println!("reference tokens    : {:?}", &toks[1..1 + steps.min(16)]);
    Ok(())
}
