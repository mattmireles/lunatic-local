#![cfg(feature = "vulkan")]
//! Engine-level replay of a `/v1/systemone` request on the real Decision-8B model, without the
//! HTTP server or the Tokio request worker: parse the same body, build the same prompt tokens,
//! and call the same `Engine::eval_nemotron_decision_batch` the handler calls.
//!
//! Set `NEMOTRON_DECISION_GGUF` to the real GGUF (and optionally `NEMOTRON_DECISION_CTX`).

use anyhow::Result;
use serde_json::json;
use std::io::{Read, Write};

fn decision_meta(eng: &serve::Engine) -> (Vec<String>, Option<u32>, u32) {
    let (labels, state_end, readout) = eng
        .nemotron_decision_meta()
        .expect("engine is not a Nemotron-3.5-Decision model");
    (labels.to_vec(), state_end, readout)
}

#[test]
fn nemotron_decision_systemone_replay_on_real_engine() -> Result<()> {
    let Ok(model) = std::env::var("NEMOTRON_DECISION_GGUF") else {
        return Ok(());
    };
    let path = std::path::Path::new(&model);
    if !path.is_file() {
        return Ok(());
    }
    let ctx: u32 = std::env::var("NEMOTRON_DECISION_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32768);
    let mut eng = serve::Engine::open(path, ctx)?;
    // `REPLAY_IDLE_SECS`: leave the freshly opened engine idle before the first eval, as `serve`
    // does between startup and its first request.
    if let Some(idle) = std::env::var("REPLAY_IDLE_SECS").ok().and_then(|v| v.parse::<u64>().ok()) {
        std::thread::sleep(std::time::Duration::from_secs(idle));
    }

    let body = json!({
        "model": "default",
        "state": {
            "ticket_id": "SMALL-1",
            "tier": "enterprise",
            "message": "invoice receipt ledger balance ticket queue agent My card was charged twice for the same invoice."
        },
        "questions": {
            "is_duplicate": {
                "type": "noul",
                "instructions": "Is the customer reporting a duplicate charge?"
            }
        }
    });
    let bytes = serde_json::to_vec(&body)?;
    let parsed = serve::decisions::parse_systemone_request("application/json", false, &bytes)
        .map_err(|e| anyhow::anyhow!("parse_systemone_request: {e:?}"))?;
    let (labels, state_end, readout) = decision_meta(&eng);
    let (state_ids, suffixes, _opt_counts) = serve::decisions::build_nemotron_decision_prompt_tokens(
        &eng.tok,
        &parsed.input,
        &parsed.questions,
        &labels,
        state_end,
        readout,
    )
    .map_err(|m| anyhow::anyhow!("build_nemotron_decision_prompt_tokens: {m}"))?;
    let suffix_refs: Vec<&[u32]> = suffixes.iter().map(|v| v.as_slice()).collect();
    eprintln!(
        "replay: state_ids={} suffixes={} (first {:?}) total packed={}",
        state_ids.len(),
        suffixes.len(),
        suffixes.first().map(|s| s.len()),
        state_ids.len() + suffixes.iter().map(|s| s.len()).sum::<usize>()
    );
    // Same eval, run on a Tokio blocking worker thread behind the same `Arc<Mutex<Engine>>` the
    // request handler uses (`REPLAY_THREAD=1`); the direct call stays as the control.
    // `REPLAY_HTTP=1`: run the real `serve::http::serve_with_opts` on a loopback port with this
    // engine and send the same body over a socket, as the `serve` binary does. A hang fails the
    // test on the client timeout instead of blocking forever.
    if std::env::var("REPLAY_HTTP").map(|v| v == "1").unwrap_or(false) {
        let engine = std::sync::Arc::new(std::sync::Mutex::new(eng));
        let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = std_listener.local_addr()?;
        drop(std_listener);
        let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
        let srv_engine = engine.clone();
        // `serve_with_opts` only returns on SIGTERM, so the server thread is detached: joining it
        // would keep the test process alive.
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
            rt.block_on(serve::http::serve_with_opts(srv_engine, addr, None, 1.0))
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if std::net::TcpStream::connect(addr).is_ok() {
                break;
            }
            if std::time::Instant::now() > deadline {
                anyhow::bail!("server did not listen within 30 s");
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let body_s = serde_json::to_string(&body)?;
        let req_s = format!(
            "POST /v1/systemone HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
            body_s.len()
        );
        let t0 = std::time::Instant::now();
        let mut s = std::net::TcpStream::connect(addr)?;
        s.set_read_timeout(Some(std::time::Duration::from_secs(120)))?;
        s.write_all(req_s.as_bytes())?;
        let mut resp = Vec::new();
        s.read_to_end(&mut resp)?;
        let secs = t0.elapsed().as_secs_f64();
        let txt = String::from_utf8_lossy(&resp);
        let status = txt.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("?");
        let payload = txt.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
        eprintln!("replay(http): status={status} in {secs:.2}s body={}", &payload[..payload.len().min(160)]);
        anyhow::ensure!(status == "200", "http status {status}");
        anyhow::ensure!(payload.contains("\"is_duplicate\""), "no answer");
        // `serve_with_opts` only returns on SIGTERM, so the server thread is detached here.
        drop(rt);
        return Ok(());
    }

    let thread_mode = std::env::var("REPLAY_THREAD").map(|v| v == "1").unwrap_or(false);
    let t0 = std::time::Instant::now();
    let (logits, n_toks) = if thread_mode {
        let eng = std::sync::Arc::new(std::sync::Mutex::new(eng));
        let eng2 = eng.clone();
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()?;
        let out = rt.spawn_blocking(move || {
            let mut e = eng2.lock().unwrap();
            let suffix_refs: Vec<&[u32]> = suffixes.iter().map(|v| v.as_slice()).collect();
            let (l, n, ..) = e.eval_nemotron_decision_batch(&state_ids, &suffix_refs)?;
            Ok::<_, anyhow::Error>((l, n))
        });
        let (logits, n_toks) = rt.block_on(out).map_err(|e| anyhow::anyhow!("join: {e}"))??;
        drop(rt);
        (logits, n_toks)
    } else {
        let (logits, n_toks, ..) = eng.eval_nemotron_decision_batch(&state_ids, &suffix_refs)?;
        (logits, n_toks)
    };
    let secs = t0.elapsed().as_secs_f64();
    let l0 = logits
        .first()
        .and_then(|l| l.first().copied())
        .unwrap_or(f32::NAN);
    eprintln!("replay: thread_mode={thread_mode} n_toks={n_toks} logit[0][0]={l0:.6} in {secs:.2}s");
    assert!(!logits.is_empty() && n_toks > 0, "empty result");
    assert!(l0.is_finite(), "non-finite logit");
    Ok(())
}
