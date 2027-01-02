//! PLE rows gathered after a background prefetch match the table, whatever repeats or collides.
#[path = "../../sidecar/tests/common/mod.rs"]
mod common;
use model::qwen4::PleTable;

#[test]
fn prefetched_rows_match_the_table_with_repeats_and_collisions() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("ple.gguf");
    let (cols, n_rows) = (64u64, 100_000u64);
    let data: Vec<u8> = (0..n_rows * cols).flat_map(|i| half::f16::from_f32((i % 60_000) as f32).to_le_bytes()).collect();
    common::make_gguf(&path, &[("per_layer_token_embd.weight", &[cols, n_rows], 1, data)]);
    // One MiB holds 4,096 to 8,192 of the 100,000 rows, so most sets collide.
    let mut pread = PleTable::open_with_mode(&path, 1, true).unwrap();
    let mut mmap = PleTable::open_with_mode(&path, 1, false).unwrap();
    assert!(!pread.is_mmap() && mmap.is_mmap());

    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move |n: u64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 20) % n
    };
    for n in [1usize, 7, 40, 700, 20_000] {
        for spread in [3, 5_000, n_rows] {
            let rows: Vec<u32> = (0..n).map(|_| rnd(spread) as u32).collect();
            // Out-of-range rows are skipped by the prefetch, not fetched.
            let mut asked = rows.clone();
            asked.push(n_rows as u32 + 5);
            let before = pread.misses;
            pread.start_prefetch(&asked);
            let distinct = rows.iter().collect::<std::collections::HashSet<_>>().len() as u64;
            assert!(pread.misses - before <= distinct, "a repeated row was fetched twice");
            let (mut a, mut b) = (vec![0.0f32; n * cols as usize], vec![1.0f32; n * cols as usize]);
            pread.gather_into(&rows, &mut a).unwrap();
            mmap.gather_into(&rows, &mut b).unwrap();
            assert!(a == b, "n={n} spread={spread}");
        }
    }
}

/// Rows the prefetch could not read must not be served from the cache as if they had been.
#[test]
fn a_failed_prefetch_read_reaches_the_caller() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("ple.gguf");
    let (cols, n_rows) = (64u64, 20_000u64);
    let data: Vec<u8> = (0..n_rows * cols).flat_map(|i| half::f16::from_f32((i % 60_000) as f32).to_le_bytes()).collect();
    common::make_gguf(&path, &[("per_layer_token_embd.weight", &[cols, n_rows], 1, data)]);
    let len = std::fs::metadata(&path).unwrap().len();
    let mut ple = PleTable::open_with_mode(&path, 1, true).unwrap();
    // The last 10,000 rows vanish after the table is open.
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(len - 10_000 * cols * 2).unwrap();

    let gather = |ple: &mut PleTable, rows: &[u32]| {
        let mut out = vec![0.0f32; rows.len() * cols as usize];
        ple.gather_into(rows, &mut out).map(|()| out)
    };
    let (good, bad): (Vec<u32>, Vec<u32>) = ((10..60).collect(), (15_000..15_050).collect());
    // One batch holds both kinds. The good rows still arrive; the bad ones are an error, twice.
    ple.start_prefetch(&[good.clone(), bad.clone()].concat());
    let out = gather(&mut ple, &good).unwrap();
    assert!(out.iter().enumerate().all(|(i, &v)| v == half::f16::from_f32((640 + i) as f32).to_f32()));
    assert!(gather(&mut ple, &bad).is_err());
    assert!(gather(&mut ple, &bad).is_err(), "a failed row was cached");
    assert!(gather(&mut ple, &bad[..1]).is_err());
}
