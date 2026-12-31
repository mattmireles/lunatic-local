
/// A presence penalty disables draft injection during decode. Only the saved
/// prompt is reusable when the next request includes the 17 emitted tokens.
#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal, QWEN35_GGUF, QWEN35_DRAFT, LUNATIC_DFLASH_VOCAB=0"]
fn metal_dflash_penalty_switch_restores_only_injected_rows() -> Result<()> {
    let target = std::env::var("QWEN35_GGUF")?;
    let draft = std::env::var("QWEN35_DRAFT")?;
    let g = Gguf::open(Path::new(&target))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut e = Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, Some(Path::new(&draft)), true)?;
    ensure!(e.has_dflash() && e.cache.max_banks >= 2, "need DFlash and multiple banks");
    let df = &e.dflash.as_ref().unwrap().runner;
    ensure!(df.draft_vocab as usize == e.dec.vocab as usize, "set LUNATIC_DFLASH_VOCAB=0");
    let layers = df.cfg.n_layer;
    let row = df.kv_row_bytes();
    ensure!(layers > 0 && row > 0);
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let text = tok.tokenize_protocol_segment(include_str!("../../../LICENSE"))?;
    let a = &text[..128];
    let b = &text[256..416];
    const N: usize = 17;
    let penalty = SampleCfg { temp: 0.6, presence_penalty: 0.75, ..Default::default() };
    let mut turn = a.to_vec();
    let result = e.generate_stream(&gpu, &g, a, N, Some((&penalty, 947)), None, &[], &mut |t| {
        turn.push(t);
        true
    })?;
    assert_eq!(result, (N, 0));
    assert_eq!(turn.len(), a.len() + N);
    assert_eq!(e.reusable_prefix_len(&turn), a.len(), "draft KV ends at the prompt");
    assert_eq!(e.cache.banks.len(), 1);
    assert_eq!(e.cache.banks[0].tokens.as_slice(), a);
    assert!(e.cache.banks[0].anchors.iter().all(|x| x.len <= a.len()));

    // B overwrites both the prompt and the future suffix in live draft KV.
    let draft_rows = |e: &Qwen35MetalEngine, n| {
        e.dflash.as_ref().unwrap().runner.snapshot_kv(&gpu, n)
    };
    let saved = draft_rows(&e, a.len())?;
    assert_eq!(saved.len(), layers);
    assert_eq!(e.eval_logits(&gpu, &g, b)?.1, 0);
    let overwritten = draft_rows(&e, turn.len())?;
    assert_eq!(overwritten.len(), layers);
    for ((ak, av), (bk, bv)) in saved.iter().zip(&overwritten) {
        assert_eq!((ak.len(), av.len()), (a.len() * row, a.len() * row));
        assert_eq!((bk.len(), bv.len()), (turn.len() * row, turn.len() * row));
        assert!(ak[..] != bk[..ak.len()] && av[..] != bv[..av.len()]);
    }
    assert_eq!(e.reusable_prefix_len(&turn), a.len());

    // Compare every valid draft and target KV byte, recurrent state, logits
    // and an actual unpenalized DFlash continuation at identical prefill cuts.
    let resume = |e: &mut Qwen35MetalEngine| -> Result<_> {
        let (logits, hit) = e.eval_logits(&gpu, &g, &turn)?;
        assert_eq!(hit, a.len());
        assert_eq!(e.last_prefix_report().restored_tokens, hit);
        assert_eq!(logits.len(), e.dec.vocab as usize);
        assert!(logits.iter().all(|x| x.is_finite()));
        let dk = draft_rows(e, turn.len())?;
        assert_eq!(dk.len(), layers);
        for (((k, v), (ak, av)), (bk, bv)) in dk.iter().zip(&saved).zip(&overwritten) {
            assert_eq!((k.len(), v.len()), (turn.len() * row, turn.len() * row));
            assert!(k[..ak.len()] == ak[..] && v[..av.len()] == av[..]);
            assert!(k[ak.len()..] != bk[ak.len()..] && v[av.len()..] != bv[av.len()..]);
        }
        let mut state = Vec::new();
        let mut read = |index: usize, size: usize| -> Result<()> {
            let start = state.len();
            state.resize(start + size, 0u8);
            gpu.read_buf(&e.dec.keep[index], &mut state[start..])?;
            Ok(())
        };
        read(e.dec.i_ssm, e.ssm_byte_len())?;
        read(e.dec.i_conv_state, e.conv_byte_len())?;
        for &(k, v) in &e.dec.kv_idx {
            read(k, e.kv_row_bytes() * turn.len())?;
            read(v, e.kv_row_bytes() * turn.len())?;
        }
        let mut emitted = Vec::new();
        let r = e.generate_stream(&gpu, &g, &turn, N, None, None, &[], &mut |t| {
            emitted.push(t);
            true
        })?;
        assert_eq!(r, (N, turn.len()));
        assert_eq!(emitted.len(), N);
        assert!(e.live_tokens.len() > turn.len());
        Ok((dk, state, logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(), emitted))
    };
    let restored = resume(&mut e)?;
    assert!(e.active_bank.is_some());
    e.invalidate_live();
    e.cache = GpuHistoryCache::new(1, 2, 0);
    assert_eq!(e.eval_logits(&gpu, &g, b)?.1, 0);
    assert_eq!(e.eval_logits(&gpu, &g, a)?.1, 0);
    let live = resume(&mut e)?;
    assert_eq!(e.cache.total_anchors(), 0);
    assert!(restored.0 == live.0, "draft KV changed");
    assert!(restored.1 == live.1, "target KV or recurrent state changed");
    assert!(restored.2 == live.2, "target logits changed");
    assert_eq!(restored.3, live.3);
    eprintln!("DFlash penalty emitted={N} switched=160 restored=128/145 replayed=17 layers={layers} draft_kv_bytes={} target_state_bytes={} logits={} continuation={N} bitwise_equal=true", 2 * layers * row * turn.len(), live.1.len(), live.2.len());
    Ok(())
}
