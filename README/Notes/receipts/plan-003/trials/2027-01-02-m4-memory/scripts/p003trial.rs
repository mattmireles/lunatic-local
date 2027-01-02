// Standalone diagnostic CLI from an archive. No changes to the baseline forward path.
use anyhow::{Result, ensure};
use gguf::Gguf;
use model::{qwen35_metal::Qwen35MetalEngine as Engine, sample::argmax};
use model::gpu_prefill::GpuPrefill;
use serde_json::{Value, json};
use std::{fs, path::Path, time::Instant};
use vk::Gpu;

fn memory() -> Value {
    unsafe {
        let mut stat: libc::vm_statistics64 = std::mem::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        let host = libc::mach_host_self();
        let host_rc = libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&raw mut stat).cast(),
            &mut count,
        );
        let mut ru: libc::rusage_info_v0 = std::mem::zeroed();
        let proc_rc =
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V0, (&raw mut ru).cast());
        let mut pressure = 0i32;
        let mut len = std::mem::size_of_val(&pressure);
        let pressure_rc = libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&raw mut pressure).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        );
        let swapouts = stat.swapouts;
        let page = libc::sysconf(libc::_SC_PAGESIZE) as u64;
        json!({"host_rc":host_rc,"proc_rc":proc_rc,"pressure_rc":pressure_rc,"phys_bytes":ru.ri_phys_footprint,
            "swapouts":swapouts,"pressure":pressure,"wired_bytes":stat.wire_count as u64 *page,"page_size":page})
    }
}
fn timed(
    e: &mut Engine,
    gpu: &Gpu,
    g: &Gguf,
    ids: &[u32],
    want: usize,
    stem: &Path,
) -> Result<(Value, Vec<u32>)> {
    let started = Instant::now();
    let (logits, hit) = e.eval_logits(gpu, g, ids)?;

    let token = argmax(&logits);
    let ttft = started.elapsed().as_secs_f64() * 1e3;
    ensure!(hit == want, "Expected {want} cached tokens, got {hit}");
    decode(e, gpu, g, ids.len(), hit, ttft, logits, token, stem)
}
fn decode(
    e: &mut Engine,
    gpu: &Gpu,
    g: &Gguf,
    n: usize,
    hit: usize,
    ttft: f64,
    logits: Vec<f32>,
    mut token: u32,
    stem: &Path,
) -> Result<(Value, Vec<u32>)> {
    let mut generated = Vec::with_capacity(64);
    let mut ms = Vec::with_capacity(63);
    let mut submit_ms = Vec::with_capacity(63);
    generated.push(token);
    e.invalidate_live();
    let decode = Instant::now();
    for i in 0..63 {
        let t = Instant::now();
        let (next, d) = e.dec.step(gpu, g, token, (n + i) as u32)?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        submit_ms.push(d * 1e3);
        generated.push(next);
        token = next;
    }
    let decode_ms = decode.elapsed().as_secs_f64() * 1e3;
    ensure!(
        logits.iter().all(|v| v.is_finite())
            && generated.iter().all(|t| (*t as usize) < logits.len())
    );
    fs::write(
        stem.with_extension("logits.f32"),
        bytemuck::cast_slice(&logits),
    )?;
    let result = json!({"prompt_tokens":n,"cached_tokens":hit,"ttft_ms":ttft,
        "generated":generated,"n_predict":64,"decode_steps":63,"decode_ms":decode_ms,"ms_per_step":decode_ms/63.,
        "decode_tps":63000./decode_ms,"wall_ms":ms,"submit_ms":submit_ms,"memory_after":memory(),"spec_passes":0});
    fs::write(
        stem.with_extension("json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    eprintln!(
        "{} prompt={} cached={} ttft={ttft:.3}ms decode={:.3}tok/s",
        stem.display(),
        n,
        hit,
        63000. / decode_ms
    );
    Ok((result, generated))
}
fn restore(e: &mut Engine, gpu: &Gpu, g: &Gguf, ids: &[u32], first: u32) -> Result<()> {
    e.invalidate_live();
    let (logits, hit) = e.eval_logits(gpu, g, ids)?;
    ensure!(
        hit == ids.len() && argmax(&logits) == first,
        "Failed to restore identical 32k anchor {hit}/{}",
        ids.len()
    );
    e.invalidate_live();
    Ok(())
}
fn capture(
    e: &Engine,
    gpu: &Gpu,
    g: &Gguf,
    base: usize,
    cached_ids: &[u32],
    out: &Path,
) -> Result<()> {
    let mut toks = vec![cached_ids[0]];
    let mut fixtures = [Vec::new(), Vec::new(), Vec::new()];
    let roles = ["xn", "gdn", "gatef"];
    for j in 0..128 {
        let (pred, _) = e.dec.step(gpu, g, toks[j], (base + j) as u32)?;
        toks.push(pred);
        for (r, role) in roles.iter().enumerate() {
            let row = e.dec.read_role(gpu, role)?;
            ensure!(row.iter().all(|v| v.is_finite()) && row.iter().any(|v| v.abs() > 0.0));
            fixtures[r].extend(row);
        }
    }
    ensure!(cached_ids == &toks[..64], "Greedy fixture replay differs");
    for (role, x) in roles.iter().zip(&fixtures) {
        fs::write(out.join(format!("{role}.f32")), bytemuck::cast_slice(x))?;
    }
    fs::write(
        out.join("fixture_ids.json"),
        serde_json::to_vec_pretty(&toks)?,
    )?;
    Ok(())
}
const SIZES: [usize; 1] = [32000];
fn probe(e: &mut Engine, gpu: &Gpu, g: &Gguf, token: u32, out: &Path) -> Result<()> {
    for n in SIZES {
        e.dec.reset_state(gpu)?;
        let state = e.dec.p003_save(gpu)?;
        let (expected, _) = e.dec.step(gpu, g, token, n as u32)?;
        e.dec.p003_rewind(gpu, &state)?;
        let replay = e.dec.p003_replay(gpu, g, token, n as u32, expected)?;
        fs::write(
            out.join(format!("probe_{n}.json")),
            serde_json::to_vec_pretty(&replay)?,
        )?;
        eprintln!("zero-state probe n={n} complete");
    }
    Ok(())
}
fn sweep(
    e: &mut Engine,
    gpu: &Gpu,
    g: &Gguf,
    sc: &sidecar::Sidecar,
    ids: &[u32],
    suffix: &[u32],
    out: &Path,
) -> Result<()> {
    use std::io::Write;
    e.dec.reset_state(gpu)?;
    ensure!(suffix.len() == 64, "extension requires 64 suffix token IDs");
    let mut stats = fs::File::create(out.join("chunks.jsonl"))?;
    let mut prev = 0;
    let mut total = 0.;
    let release_pf = std::env::var("P003_RELEASE_PF").as_deref() == Ok("1");
    let pf_chunk = std::env::var("LUNATIC_Q35_PF_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| (64..=4096).contains(&v))
        .unwrap_or(512);
    let mut lifecycle: Vec<Value> = Vec::new();
    for n in SIZES {
        let stem = out.join(n.to_string());
        fs::create_dir_all(&stem)?;
        let mut cursor = prev;
        let mut elapsed = 0.;
        while cursor + 4096 < n {
            let end = cursor + 4096;
            let t = Instant::now();
            let d =
                e.pf.run_no_head(&e.dec, gpu, g, &ids[cursor..end], cursor as u32)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            elapsed += ms;
            writeln!(
                stats,
                "{}",
                json!({"from":cursor,"to":end,"wall_ms":ms,"submit_ms":d*1e3,"memory":memory()})
            )?;
            eprintln!(
                "prefix {end}/{n} {:.1} tok/s, cumulative {:.1}s",
                4096000. / ms,
                (total + elapsed) / 1000.
            );
            cursor = end;
        }
        let started = Instant::now();
        let (logits, d) =
            e.pf.run_logits(&e.dec, gpu, g, &ids[cursor..n], cursor as u32)?;
        let first = argmax(&logits);
        let ms = started.elapsed().as_secs_f64() * 1e3;
        elapsed += ms;
        writeln!(
            stats,
            "{}",
            json!({"from":cursor,"to":n,"wall_ms":ms,"submit_ms":d*1e3,"memory":memory(),"head":true})
        )?;
        total += elapsed;
        lifecycle.push(json!({"event":"after_prefill","memory":memory()}));
        if release_pf {
            let t = Instant::now();
            let small = GpuPrefill::new(&e.dec, g, sc, gpu, 16)?;
            let old = std::mem::replace(&mut e.pf, small);
            drop(old);
            lifecycle.push(json!({"event":"released_pf",
                "ms":t.elapsed().as_secs_f64()*1e3,"memory":memory()}));
        }
        let state = e.dec.p003_save(gpu)?;
        let (prefix, pred) = decode(
            e,
            gpu,
            g,
            n,
            prev,
            elapsed,
            logits,
            first,
            &stem.join("prefix"),
        )?;
        // Of 64 generated tokens, the first 63 have advanced the live prefix.
        // Prefill the pending final token and the user's 64-token continuation.
        let cached_start = n + pred.len() - 1;
        let tail = [&pred[63..], suffix].concat();
        let cached_end = cached_start + tail.len();
        ensure!(cached_end == n + 128);
        lifecycle.push(json!({"event":"after_prefix_decode","memory":memory()}));
        if release_pf {
            let t = Instant::now();
            let big = GpuPrefill::new(&e.dec, g, sc, gpu, pf_chunk)?;
            let old = std::mem::replace(&mut e.pf, big);
            drop(old);
            lifecycle.push(json!({"event":"rebuilt_pf",
                "ms":t.elapsed().as_secs_f64()*1e3,"memory":memory()}));
        }
        let t = Instant::now();
        let (slogits, _) =
            e.pf.run_logits(&e.dec, gpu, g, &tail, cached_start as u32)?;
        let next = argmax(&slogits);
        let suffix_ms = t.elapsed().as_secs_f64() * 1e3;
        let suffix_state = e.dec.p003_save(gpu)?;
        let (cached, sids) = decode(
            e,
            gpu,
            g,
            cached_end,
            cached_start,
            suffix_ms,
            slogits,
            next,
            &stem.join("cached"),
        )?;
        println!(
            "{}",
            json!({"n":n,"incremental_from":prev,"cumulative_prefill_ms":total,"prefix":prefix,"cached":cached})
        );
        if n == 32000 {
            e.dec.p003_rewind(gpu, &suffix_state)?;
            capture(e, gpu, g, cached_end, &sids, &stem)?;
        }
        e.dec.p003_rewind(gpu, &state)?;
        let replay = e.dec.p003_replay(gpu, g, pred[0], n as u32, pred[1])?;
        fs::write(
            stem.join("replay.json"),
            serde_json::to_vec_pretty(&replay)?,
        )?;
        lifecycle.push(json!({"event":"after_cached","memory":memory()}));
        fs::write(
            out.join("scratch_lifecycle.json"),
            serde_json::to_vec_pretty(&lifecycle)?,
        )?;
        e.dec.p003_rewind(gpu, &state)?;
        prev = n;
        eprintln!("completed {n} with fixed-state replays");
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        (5..=6).contains(&args.len()),
        "p003 MODEL.gguf PROMPT_IDS.json SUFFIX_IDS.json OUTDIR [REPEATS=1]"
    );
    let before = memory();
    let ids: Vec<u32> = serde_json::from_slice(&fs::read(&args[2])?)?;
    let suffix: Vec<u32> = serde_json::from_slice(&fs::read(&args[3])?)?;
    let full = [ids.as_slice(), suffix.as_slice()].concat();
    let do_probe = std::env::var("P003_PROBE").as_deref() == Ok("1");
    let extend = std::env::var("P003_EXTEND").as_deref() == Ok("1");
    let ctx = std::env::var("CAP")
        .ok()
        .or_else(|| std::env::var("P003_CTX").ok())
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(if do_probe || extend {
            49152
        } else {
            match ids.len() {
                32000 => 49152,
                64000 => 65536,
                128000 => 131072,
                256000 => 262144,
                _ => anyhow::bail!("invalid prompt length"),
            }
        });
    ensure!(
        !ids.is_empty()
            && (!extend || ids.len() == 32000)
            && !suffix.is_empty()
            && full.len() + 128 < ctx as usize
    );
    let out = Path::new(&args[4]);
    fs::create_dir_all(out)?;
    let n = args.get(5).map_or(Ok(1), |s| s.parse::<u32>())?;
    let started = Instant::now();
    let g = Gguf::open(Path::new(&args[1]))?;
    let cfg = model::Config::from_gguf(&g)?;
    ensure!(
        cfg.n_embd == 5120
            && cfg.n_ff == 17408
            && cfg.dt_rank == 48
            && cfg.n_group == 16
            && cfg.n_layer() == 64
    );
    let gpu = Gpu::new()?;
    let sc = model::weight_image::open(
        &g,
        &gpu,
        16384,
        model::weight_image::kv_bytes(&g, ctx, 1).unwrap_or(0),
    )?;
    let env = std::env::vars()
        .filter(|(k, _)| {
            matches!(
                k.as_str(),
                "P003_PROBE"
                    | "P003_EXTEND"
                    | "P003_BUILD_ONLY"
                    | "CAP"
                    | "P003_CTX"
                    | "P003_RELEASE_PF"
                    | "P003_NO_SPEC_SCRATCH"
                    | "LUNATIC_Q35_PF_CHUNK"
                    | "LUNATIC_SIDECAR"
                    | "LUNATIC_BANK_BUDGET_MB"
                    | "LUNATIC_ATTN_SPLIT"
                    | "LUNATIC_ATTN_STAGE"
                    | "LUNATIC_SINGLE_BANK"
                    | "LUNATIC_NO_BURST"
                    | "LUNATIC_METAL4"
                    | "LUNATIC_ENABLE_NAX"
                    | "QWEN_CPU_SHARE"
            )
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let after_sidecar = memory();
    let info = json!({"before":before,"gguf_and_sidecar_ms":started.elapsed().as_secs_f64()*1e3,"ctx":ctx,
        "gpu":gpu.device_name(),"sidecar_in_memory":sc.in_memory(),"sidecar_bytes":sc.raw_bytes().len(),
        "working_set_bytes":sc.working_set(),"after_sidecar":after_sidecar,"env":env});
    fs::write(out.join("info.json"), serde_json::to_vec_pretty(&info)?)?;
    if std::env::var("P003_BUILD_ONLY").as_deref() == Ok("1") {
        println!("{}", info);
        return Ok(());
    }
    for i in 0..n {
        let t = Instant::now();
        let mut e = Engine::open(&g, &sc, &gpu, ctx, None, false)?;
        let opened = t.elapsed().as_secs_f64() * 1e3;
        let after_load = memory();
        ensure!(!e.has_dflash() && !e.dec.has_cpu_lane());
        ensure!(full.iter().all(|t| *t < e.dec.vocab()));
        eprintln!("engine warm in {opened:.1}ms");
        if do_probe || extend {
            ensure!(n == 1);
            fs::write(
                out.join("after_load.json"),
                serde_json::to_vec_pretty(&json!({
                    "open_ms":opened,
                    "memory":after_load,
                    "dispatch": e.dec.p003_dispatch_info(ctx),
                }))?,
            )?;
            if do_probe {
                probe(&mut e, &gpu, &g, ids[0], out)?;
            }
            if extend {
                sweep(&mut e, &gpu, &g, &sc, &ids, &suffix, out)?;
            }
            return Ok(());
        }
        let (cold, cold_ids) = timed(&mut e, &gpu, &g, &ids, 0, &out.join(format!("cold_{i}")))?;
        let (cached, cached_ids) = timed(
            &mut e,
            &gpu,
            &g,
            &full,
            ids.len(),
            &out.join(format!("cached_{i}")),
        )?;
        println!(
            "{}",
            json!({"run":i,"after_load":after_load,"open_ms":opened,"cold":cold,"cached":cached})
        );
        if i == n - 1 {
            restore(&mut e, &gpu, &g, &full, cached_ids[0])?;
            capture(&e, &gpu, &g, full.len(), &cached_ids, out)?;
            restore(&mut e, &gpu, &g, &ids, cold_ids[0])?;
            let replay = e
                .dec
                .p003_replay(&gpu, &g, cold_ids[0], ids.len() as u32, cold_ids[1])?;
            fs::write(out.join("replay.json"), serde_json::to_vec_pretty(&replay)?)?;
            eprintln!("fixed-state replay and 128 fixture rows completed");
        }
    }
    Ok(())
}
