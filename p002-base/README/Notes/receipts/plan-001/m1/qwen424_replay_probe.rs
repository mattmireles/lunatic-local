#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use gguf::Gguf;
use model::{gpu::GpuDecode, gpu_prefill::GpuPrefill, Config};
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};
use vk::Gpu;

fn mem() -> Result<(u64, u64)> {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, info: *mut libc::c_void) -> i32;
    }
    let mut counters = [0u64; 24];
    ensure!(unsafe { proc_pid_rusage(std::process::id() as i32, 2, counters.as_mut_ptr().cast()) } == 0);
    Ok((counters[9], counters[8]))
}

#[test]
fn qwen424_replay_probe() -> Result<()> {
    let path = PathBuf::from(std::env::var("QWEN424_GGUF")?);
    let g = Gguf::open(&path)?;
    let cfg = Config::from_gguf(&g)?;
    let (pre_phys, pre_rss) = mem()?;
    let start = Instant::now();
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let (post_phys, post_rss) = mem()?;
    println!("tokenizer loaded_ms={ms:.3} phys_before={pre_phys} phys_after={post_phys} rss_before={pre_rss} rss_after={post_rss}");
    let corpus = [
        "fn main() {\r\n\tlet path = \"src/bin/a.rs\"; // use 🚀 & café\r\n}\n",
        "<|im_start|>assistant\n<think>look</think><tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call><|im_end|>",
        "漢字 한글 العربية café\u{301} 👩\u{200d}💻 —\u{a0}  Ａ\0end",
        "  \n\n\t   spaces + bytes: 0x00, 0xff, `&lt;span&gt;` /ß?\n",
    ];
    let mut replay = Sha256::new();
    for s in corpus {
        for ids in [tok.encode(s)?, tok.encode_ordinary(s)?, tok.tokenize_protocol_segment(s)?] {
            replay.update((ids.len() as u64).to_le_bytes());
            replay.update(bytemuck::cast_slice(&ids));
            let decoded = tok.decode_bytes(&ids)?;
            replay.update((decoded.len() as u64).to_le_bytes());
            replay.update(decoded);
        }
    }
    let mut raw = Sha256::new();
    for id in 0..tok.vocab_size() as u32 {
        if let Some(b) = tok.token_raw_bytes(id) {
            raw.update((b.len() as u64).to_le_bytes());
            raw.update(b);
        } else {
            raw.update(u64::MAX.to_le_bytes());
        }
    }
    println!("tokenizer replay_digest={:x} raw_vocab_digest={:x} vocab={}", replay.finalize(), raw.finalize(), tok.vocab_size());
    let gpu = Gpu::new()?;
    ensure!(gpu.apple_family() == 7, "Apple7 only");
    let image = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    ensure!(!image.needs_rebuild(&g), "missing fresh prebuilt sidecar");
    let dec = GpuDecode::new(&g, &cfg, &image, &gpu, 512)?;
    let pf = GpuPrefill::new(&dec, &g, &image, &gpu, 256)?;
    let text = corpus.join("\n").repeat(8);
    let ids = tok.encode_ordinary(&text)?;
    dec.reset_state(&gpu)?;
    let (before, _) = pf.run_logits(&dec, &gpu, &g, &ids[..130], 0)?;
    let (_, _) = dec.step(&gpu, &g, ids[130], 130)?;
    let after = dec.read_role(&gpu, "logits")?;
    let hash = |xs: &[f32]| Sha256::digest(bytemuck::cast_slice(xs));
    ensure!(before.iter().chain(&after).all(|x| x.is_finite()));
    println!("model prefill_digest={:x} step_digest={:x} prefill_values={} step_values={}", hash(&before), hash(&after), before.len(), after.len());
    Ok(())
}
