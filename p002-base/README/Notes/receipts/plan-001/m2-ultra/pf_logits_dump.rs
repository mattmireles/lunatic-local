//! Scratch (not committed): logits after a prefill of real text, written as f32 to a file, so two
//! builds or two token tiles can be compared exactly.
//! usage: pf_logits_dump MODEL.gguf TEXT.txt OUT.bin TOKENS [MAX_BATCH=512] [segmented]
use anyhow::Result;
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::Config;
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(Path::new(&args[0]))?;
    let cfg = Config::from_gguf(&g)?;
    let tk = tokenizer::Tokenizer::from_gguf(&g)?;
    let text = std::fs::read_to_string(&args[1])?;
    let n: usize = args[3].parse()?;
    let max_batch: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(512);
    let segmented = args.get(5).map(|s| s == "segmented").unwrap_or(false);
    let ids: Vec<u32> = tk.encode(&text)?.into_iter().take(n).collect();
    let gpu = vk::Gpu::new()?;
    let req_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
    let sc = model::weight_image::open(&g, &gpu, req_align, 0)?;
    let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, (n + 256).max(1024) as u32)?;
    let pf = model::gpu_prefill::GpuPrefill::new(&graph, &g, &sc, &gpu, max_batch)?;
    graph.reset_state(&gpu)?;
    let mut out: Vec<f32> = Vec::new();
    if segmented {
        // four segments of 130, 200, 64 and 17 tokens: both tiles inside one call
        let cuts = [0usize, 130, 330, 394, 411];
        let segs: Vec<&[u32]> = cuts.windows(2).map(|w| &ids[w[0]..w[1]]).collect();
        let (logits, _) = pf.run_segmented(&graph, &gpu, &g, &segs, 0)?;
        for l in logits {
            out.extend(l);
        }
    } else {
        let (logits, _) = pf.run_logits(&graph, &gpu, &g, &ids, 0)?;
        out.extend(logits);
    }
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&args[2], bytes)?;
    println!("{} logits from {} tokens written to {}", out.len(), ids.len(), args[2]);
    Ok(())
}
