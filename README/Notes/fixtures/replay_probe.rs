
#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal and the Qwen3.5-0.8B Q4_K_M QWEN35_GGUF"]
fn anchor_control() -> Result<()> {
    let path = std::env::var("QWEN35_GGUF")?;
    let g = Gguf::open(Path::new(&path))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut e = Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, None, false)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let fact = "The steam train departs each morning at sunrise and passes through the valley. ";
    let first = format!(
        "<|im_start|>user\n{}Summarize the trip in one sentence.<|im_end|>\n<|im_start|>assistant\n",
        fact.repeat(12)
    );
    let turn = "The trip begins in the morning.<|im_end|>\n<|im_start|>user\n\
                List five landmarks that might be seen along the way.<|im_end|>\n<|im_start|>assistant\n";
    let scaffold = "<think>\n\n</think>\n\n";
    let base = tok.encode(&format!("{first}{scaffold}"))?;
    let ids = tok.encode(&format!("{first}{turn}{scaffold}"))?;
    assert_eq!((base.len(), ids.len(), common_prefix_len(&base, &ids)), (201, 229, 197));
    assert_eq!(ids[225..], base[197..]);

    // Only populated rows are defined after a restore. Preserve FP16 state as bytes.
    type State = [Vec<u8>; 4];
    let snapshot = |e: &Qwen35MetalEngine, pos: usize| -> Result<State> {
        let d = &e.dec;
        let span = pos * e.kv_row_bytes();
        let mut s = [
            vec![0; e.ssm_byte_len()], vec![0; e.conv_byte_len()],
            vec![0; span * d.kv_idx.len()], vec![0; span * d.kv_idx.len()],
        ];
        gpu.read_buf(&d.keep[d.i_ssm], &mut s[0])?;
        gpu.read_buf(&d.keep[d.i_conv_state], &mut s[1])?;
        for (layer, &(k, v)) in d.kv_idx.iter().enumerate() {
            let rows = layer * span..(layer + 1) * span;
            gpu.read_buf(&d.keep[k], &mut s[2][rows.clone()])?;
            gpu.read_buf(&d.keep[v], &mut s[3][rows])?;
        }
        Ok(s)
    };
    let changed = |a: &State, b: &State| -> [usize; 4] {
        std::array::from_fn(|i| {
            assert_eq!(a[i].len(), b[i].len());
            a[i].iter().zip(&b[i]).filter(|(x, y)| x != y).count()
        })
    };

    // Probe the same draw on each row, but always feed the reference token
    // to the next M=1 step. No lookup proposal can consume extra RNG draws.
    const STEPS: usize = 17;
    let cfg = SampleCfg { temp: 0.6, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let walk = |e: &Qwen35MetalEngine, forced: &[u32]| -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        let mut rng = Rng::new(947);
        let mut rows = Vec::new();
        let mut draws = Vec::new();
        for i in 0..=STEPS {
            let logits = e.dec.read_role(&gpu, "logits")?;
            assert_eq!(logits.len(), e.dec.vocab as usize);
            assert!(logits.iter().all(|x| x.is_finite()), "nonfinite logits at {i}");
            let draw = sample::sample(&logits, &cfg, &mut rng);
            rows.push(logits);
            draws.push(draw);
            if i < STEPS {
                let input = forced.get(i).copied().unwrap_or(draw);
                e.dec.step(&gpu, &g, input, (ids.len() + i) as u32)?;
            }
        }
        Ok((rows, draws))
    };

    assert_eq!(e.dec.vocab as usize, 248_320);
    assert!(e.dflash.is_none());
    assert!(!e.cfg.hunyuan);
    let row_bytes = e.kv_row_bytes() * e.dec.kv_idx.len() * 2;
    let rec = e.ssm_byte_len() + e.conv_byte_len();
    let head = e.dec.vocab as usize * std::mem::size_of::<f32>();
    assert_eq!((row_bytes, rec, head), (12_288, 10_764_288, 993_280));
    let reset = |e: &mut Qwen35MetalEngine, max_anchors: usize| {
        e.invalidate_live();
        e.cache = GpuHistoryCache::new(8, max_anchors, 1 << 30);
        e.set_prompt_hints(prefix_cache::PromptHints::default());
    };
    let b = &ids[..128];
    let nbest = |e: &Qwen35MetalEngine, prompt: &[u32], allow_no_logits: bool| {
        e.cache.find_best(prompt, allow_no_logits).map_or(0, |(_, _, n)| n)
    };
    let mismatches = |row: &[f32], target: &[f32]| {
        assert_eq!((row.len(), target.len()), (248_320, 248_320));
        assert!(row.iter().chain(target).all(|x| x.is_finite()));
        row.iter().zip(target).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
    };
    e.dec.reset_state(&gpu)?;
    e.pf.run(&e.dec, &gpu, &g, b, 0)?;
    let gold = e.dec.read_role(&gpu, "logits")?;

    // Prime publishes a recurrent checkpoint without a scored row. Replaying the
    // same prefix must charge the new logits even if no additional KV is needed.
    for short in [0usize, 1, head] {
        reset(&mut e, 16);
        assert_eq!(e.prime_prefix(&gpu, &g, b)?, 0);
        assert_eq!(e.cache.total_anchors(), 1);
        assert_eq!(nbest(&e, b, true), 128);
        assert_eq!(nbest(&e, b, false), 0);
        let initial = e.cache.total_bytes;
        assert_eq!(initial, 512 * row_bytes + rec);
        let cap = initial + head - short;
        e.cache.max_bytes = cap;
        let (out, hit) = e.eval_logits(&gpu, &g, b)?;
        let err = mismatches(&out, &gold);
        let report = e.last_prefix_report();
        eprintln!("anchor_control upgrade short={short} initial={initial} cap={cap} charged={} over={} anchors={} prime={} scored={} hit={hit} reported={} prompt={} logits_diff={err}",
            e.cache.total_bytes, e.cache.total_bytes.saturating_sub(cap), e.cache.total_anchors(),
            nbest(&e, b, true), nbest(&e, b, false), report.restored_tokens, report.prompt_tokens);
    }

    // A one-byte shortfall while preserving an existing checkpoint in the same KV.
    for short in [0usize, 1] {
        reset(&mut e, 16);
        assert_eq!(e.eval_logits(&gpu, &g, b)?.1, 0);
        let initial = e.cache.total_bytes;
        assert_eq!(initial, 512 * row_bytes + rec + head);
        let cap = initial + rec + head - short;
        e.cache.max_bytes = cap;
        let (out, hit) = e.eval_logits(&gpu, &g, &ids[..145])?;
        assert_eq!(out.len(), 248_320);
        assert!(out.iter().all(|v| v.is_finite()));
        let report = e.last_prefix_report();
        eprintln!("anchor_control extend short={short} initial={initial} cap={cap} charged={} over={} anchors={} old={} new={} hit={hit} reported={} prompt={}",
            e.cache.total_bytes, e.cache.total_bytes.saturating_sub(cap), e.cache.total_anchors(),
            nbest(&e, b, false), nbest(&e, &ids[..145], false), report.restored_tokens, report.prompt_tokens);
    }

    // Even deleting the old checkpoint cannot fit a 1,024-row bank at this cap.
    reset(&mut e, 16);
    let long: Vec<u32> = (0..529).map(|j| 15 + j % 10).collect();
    let (prev, initial_hit) = e.eval_logits(&gpu, &g, &long[..512])?;
    assert_eq!(initial_hit, 0);
    let cap = e.cache.total_bytes;
    assert_eq!(cap, 512 * row_bytes + rec + head);
    let min = 1024 * row_bytes + rec + head;
    assert!(min > cap);
    e.cache.max_bytes = cap;
    let (out, hit) = e.eval_logits(&gpu, &g, &long)?;
    assert_eq!(out.len(), 248_320);
    assert!(out.iter().all(|v| v.is_finite()));
    let charged = e.cache.total_bytes;
    let anchors = e.cache.total_anchors();
    let old = nbest(&e, &long[..512], false);
    let new = nbest(&e, &long, false);
    let reported = e.last_prefix_report().restored_tokens;
    e.invalidate_live();
    e.cache.max_bytes = 1 << 30;
    let (again, retry) = e.eval_logits(&gpu, &g, &long[..512])?;
    let err = mismatches(&again, &prev);
    eprintln!("anchor_control impossible cap={cap} minimum={min} charged={charged} over={} anchors={anchors} old={old} new={new} hit={hit} reported={reported} retry={retry} logits_diff={err}", charged.saturating_sub(cap));

    // Build [197, 28] with no scored row at 225. Inserting a different
    // conversation consumes the last anchor slot, evicting only the 197 cut.
    reset(&mut e, 2);
    let whole = &ids[..225];
    assert_eq!(e.prime_prefix(&gpu, &g, &ids[..197])?, 0);
    assert_eq!(e.prime_prefix(&gpu, &g, whole)?, 197);
    let split = snapshot(&e, 225)?;
    assert_eq!(e.cache.total_anchors(), 2);
    let c = &long[..128];
    assert_ne!(c[0], ids[0]);
    assert_eq!(e.eval_logits(&gpu, &g, c)?.1, 0);
    assert_eq!(e.cache.total_anchors(), 2);
    assert_eq!(nbest(&e, c, false), 128);
    assert_eq!(nbest(&e, whole, true), 225);
    assert_eq!(nbest(&e, whole, false), 0);
    assert_eq!(nbest(&e, &whole[..224], true), 0);
    e.invalidate_live();
    let (fresh, hit) = e.eval_logits(&gpu, &g, whole)?;
    let live = snapshot(&e, 225)?;
    let prompt = e.last_prefix_report().prompt_tokens;
    let reported = e.last_prefix_report().restored_tokens;
    let [s0, c0, k0, v0] = changed(&split, &live);
    assert!(k0 + v0 > 0, "fixture needs distinguishable KV from the two prefill schedules");
    let saved = nbest(&e, whole, false);
    let peer = nbest(&e, c, false);
    eprintln!("anchor_control replay hit={hit} reported={reported} prompt={prompt} saved={saved} peer={peer} split_ssm={s0} split_conv={c0} split_k={k0} split_v={v0}");
    // Extend directly without changing the cache. Compare the returned
    // state to the live run with exactly the same final four input rows.
    e.pf.run(&e.dec, &gpu, &g, &ids[225..], 225)?;
    let live_suffix = snapshot(&e, ids.len())?;
    let (reference, forced) = walk(&e, &[])?;
    let live_end = snapshot(&e, ids.len() + STEPS)?;
    e.invalidate_live();
    let (cached, retry) = e.eval_logits(&gpu, &g, whole)?;
    let restored = snapshot(&e, 225)?;
    let [s1, c1, k1, v1] = changed(&live, &restored);
    let diff = mismatches(&fresh, &cached);
    eprintln!("anchor_control restore hit={retry} reported={} prompt={} logits_diff={diff} ssm={s1} conv={c1} k={k1} v={v1}",
        e.last_prefix_report().restored_tokens, e.last_prefix_report().prompt_tokens);
    assert_eq!(retry, 225, "an actual scored restore is required for this comparison");
    e.pf.run(&e.dec, &gpu, &g, &ids[225..], 225)?;
    let [s2, c2, k2, v2] = changed(&live_suffix, &snapshot(&e, ids.len())?);
    let (rows, draws) = walk(&e, &forced)?;
    let [s3, c3, k3, v3] = changed(&live_end, &snapshot(&e, ids.len() + STEPS)?);
    assert_eq!(rows.len(), STEPS + 1);
    assert_eq!(rows.len(), reference.len());
    assert_eq!(draws.len(), forced.len());
    let counts: Vec<_> = rows.iter().zip(&reference).map(|(x,y)| mismatches(x,y)).collect();
    let diff_rows = counts.iter().filter(|&&x| x != 0).count();
    let diff_logits: usize = counts.iter().sum();
    let diff_draws = draws.iter().zip(&forced).filter(|(a,b)| a != b).count();
    eprintln!("anchor_control tail steps={STEPS} rows={} differing_rows={diff_rows} logits_diff={diff_logits} draws_diff={diff_draws} ssm={s2} conv={c2} k={k2} v={v2} end_ssm={s3} end_conv={c3} end_k={k3} end_v={v3}", rows.len());
    eprintln!("anchor_control complete cases=7");
    Ok(())
}
