#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use half::f16;
use kernels::nemotron_decision::{attn_br_for_hd, pipe_nd_attn, PcNdAttn};
use model::nemotron_decision::{pack_decision_batch, DecisionAttnLayoutKind, DecisionSegment};
use vk::{Gpu, Item};

#[test]
fn decision_readout_tiles_probe() -> Result<()> {
    const HD: u32 = 128;
    const HEAD: u32 = 32;
    const KV: u32 = 8;
    const MAX: usize = 4096;
    const REPS: usize = 8;
    const OUT_SENTINEL: u32 = 0x3c00_3c00;
    let row_words = (HEAD * HD / 2) as usize;
    let br = attn_br_for_hd(HD);
    let g = Gpu::new()?;
    let init = |words: usize, mut s: u32| -> Result<_> {
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            f16::from_f32(((s >> 16) as i32 - 32768) as f32 / 16384.0).to_bits() as u32
        };
        let data: Vec<_> = (0..words).map(|_| next() | next() << 16).collect();
        let buf = g.alloc((words * 4) as u64)?;
        g.write_buf(&buf, bytemuck::cast_slice(&data))?;
        Ok(buf)
    };
    let q = init(MAX * row_words, 11)?;
    let k = init(MAX * (KV * HD / 2) as usize, 13)?;
    let v = init(MAX * (KV * HD / 2) as usize, 17)?;
    let split = (0..2).map(|_| g.alloc(16 * std::mem::size_of::<DecisionSegment>() as u64)).collect::<Result<Vec<_>>>()?;
    let out = (0..2).map(|_| g.alloc((MAX * row_words * 4) as u64)).collect::<Result<Vec<_>>>()?;
    let pipes = (0..2).map(|i| pipe_nd_attn(&g, HD, &q, &k, &v, &out[i], &split[i])).collect::<Result<Vec<_>>>()?;
    let mut a = vec![0u32; MAX * row_words];
    let mut b = vec![0u32; MAX * row_words];

    let suffixes: Vec<Vec<_>> = [3, 66, 15, 33, 17, 31, 77, 38].into_iter().map(|n| vec![2u32; n]).collect();
    let suffix_refs: Vec<_> = suffixes.iter().map(Vec::as_slice).collect();
    let layout = DecisionAttnLayoutKind::StateSeesOwnQuestion;
    let mut cases = Vec::new();
    for (name, mode, state, suffix) in [
        ("q1-4k", layout, 4058, &suffix_refs[7..]),
        ("q8-isolated", layout, 465, &suffix_refs[..]),
        ("q8-shared-no", DecisionAttnLayoutKind::StateSeesNoQuestions, 3816, &suffix_refs[..]),
        ("q8-shared-all", DecisionAttnLayoutKind::StateSeesAllQuestions, 3816, &suffix_refs[..]),
    ] {
        let (ids, _, segments, readouts) = pack_decision_batch(mode, &vec![1; state], suffix);
        cases.push((name, ids.len(), segments, readouts));
    }
    cases.push(("arbitrary-readouts", 131, vec![DecisionSegment::new(3, 128, 0, 17, 30, 131)], vec![33, 4, 4, 39, 93, 127]));

    for (name, n, full, readouts) in cases {
        ensure!(n <= MAX, "{name} too large for the probe");
        let mut tiles = Vec::new();
        for readout in readouts {
            let s = full.iter().find(|s| (s.q_start..s.q_end).contains(&readout)).unwrap();
            let start = s.q_start + (readout - s.q_start) / br * br;
            let mut tile = *s;
            tile.q_start = start;
            tile.q_end = s.q_end.min(start + br);
            if !tiles.iter().any(|t: &DecisionSegment| t.q_start == start) { tiles.push(tile); }
        }
        let all = [&full, &tiles];
        let words = n * row_words;
        a[..words].fill(OUT_SENTINEL);
        let mut pc = Vec::new();
        let mut counts = [0; 2];
        for i in 0..2 {
            counts[i] = all[i].iter().map(|s| (s.q_end - s.q_start).div_ceil(br)).sum::<u32>();
            g.write_buf(&split[i], bytemuck::cast_slice(all[i]))?;
            g.write_buf(&out[i], bytemuck::cast_slice(&a[..words]))?;
            pc.push(PcNdAttn { n_head: HEAD, n_kv: KV, n_segs: all[i].len() as u32, pad: 0, scale: 1.0 / (HD as f32).sqrt() });
        }
        let max_tiles = full.iter().map(|s| (s.q_end - s.q_start).div_ceil(br)).max().unwrap();
        let one = |i: usize| Item::Dispatch3(&pipes[i], bytemuck::bytes_of(&pc[i]), if i == 0 { max_tiles } else { 1 }, HEAD, pc[i].n_segs, true);
        g.run_items(&[one(0), one(1)], 1)?;
        let rec = |i| g.record_items(&(0..REPS).map(|_| one(i)).collect::<Vec<_>>());
        let cmds = [rec(0)?, rec(1)?];
        let mut sample = [[0f64; 2]; 2];
        for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] { sample[i][j] = g.submit_recorded(&cmds[i])? * 1000.0 / REPS as f64; }
        g.read_buf(&out[0], bytemuck::cast_slice_mut(&mut a[..words]))?;
        g.read_buf(&out[1], bytemuck::cast_slice_mut(&mut b[..words]))?;
        let mut exact = 0;
        for r in 0..n {
            let span = r * row_words..(r + 1) * row_words;
            if tiles.iter().any(|t| (t.q_start..t.q_end).contains(&(r as u32))) {
                ensure!(a[span.clone()] == b[span.clone()], "{name} retained row {r} differs");
                exact += row_words;
            } else {
                ensure!(b[span].iter().all(|&w| w == OUT_SENTINEL), "{name} wrote unneeded row {r}");
            }
        }
        ensure!(exact > 0 && b[..words].iter().any(|&w| w != OUT_SENTINEL && w != 0), "{name} output was not computed");
        println!("{name}: tokens={n} tiles={counts:?} times_ms={sample:?} exact_retained_words={exact}");
    }
    Ok(())
}
