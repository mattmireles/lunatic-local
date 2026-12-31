
#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "Metal Qwen3.5-0.8B"]
fn pin_bank_hardware_regression() -> Result<()> {
    let path = std::env::var("QWEN35_GGUF")?;
    let g = Gguf::open(Path::new(&path))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut e = Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, None, false)?;
    let text = tokenizer::Tokenizer::from_gguf(&g)?
        .tokenize_protocol_segment(include_str!("../../../LICENSE"))?;
    let b = &text[..128];
    let ext = &text[..145];
    let c = &text[256..384];
    assert_ne!(c[0], b[0]);
    let check = |row: &[f32], gold: &[f32]| {
        assert_eq!(row.len(), 248320);
        assert_eq!(row.len(), gold.len());
        assert!(
            row.iter()
                .zip(gold)
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
        );
    };
    let b_gold = e.eval_logits(&gpu, &g, b)?.0;
    let ext_gold = e.eval_logits(&gpu, &g, ext)?.0;
    let next_gold = e.eval_logits(&gpu, &g, &text[..162])?.0;
    let c_gold = e.eval_logits(&gpu, &g, c)?.0;
    for predecessors in [1, 2, 3] {
        e.invalidate_live();
        e.cache = GpuHistoryCache::new(8, 16, 1 << 30);
        for tag in 0..predecessors {
            let mut p = b.to_vec();
            p[0] = 1000 + tag;
            assert_ne!(p[0], b[0]);
            assert_ne!(p[0], c[0]);
            assert_eq!(e.eval_logits(&gpu, &g, &p)?.1, 0);
        }
        check(&e.eval_logits(&gpu, &g, b)?.0, &b_gold);
        check(&e.eval_logits(&gpu, &g, c)?.0, &c_gold);
        let single = e.cache.total_bytes / e.cache.banks.len();
        assert_eq!(e.cache.total_bytes, single * (predecessors as usize + 2));
        e.cache.max_bytes = 3 * single;
        let (logits, hit) = e.eval_logits(&gpu, &g, ext)?;
        check(&logits, &ext_gold);
        assert_eq!(hit, b.len());
        eprintln!(
            "pin predecessors={predecessors} after={:?} banks={}",
            e.active_bank,
            e.cache.banks.len()
        );
        assert_eq!(e.active_bank, Some(0), "pinned bank moved");
        assert_eq!(e.cache.banks.len(), 2);
        assert_eq!(e.cache.banks[0].tokens, ext);
        assert_eq!(e.cache.banks[1].tokens, c);
        assert!(e.cache.total_bytes <= e.cache.max_bytes);
        e.cache.max_bytes = 1 << 30;
        for (prompt, gold) in [
            (c, &c_gold),
            (ext, &ext_gold),
            (c, &c_gold),
            (b, &b_gold),
            (c, &c_gold),
        ] {
            e.invalidate_live();
            let (row, n) = e.eval_logits(&gpu, &g, prompt)?;
            assert_eq!(n, prompt.len());
            check(&row, gold);
        }
        let (row, n) = e.eval_logits(&gpu, &g, &text[..162])?;
        assert_eq!(n, ext.len());
        check(&row, &next_gold);
        eprintln!(
            "verified predecessors={predecessors} hits=128,145,128,128,128,145 subsequent=17 logits=248320 exact=true"
        );
    }
    Ok(())
}
