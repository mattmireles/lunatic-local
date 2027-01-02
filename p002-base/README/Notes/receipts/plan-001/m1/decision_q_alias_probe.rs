#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use half::f16;
use kernels::nemotron_decision::{attn_br_for_hd, pipe_nd_attn, PcNdAttn};
use model::nemotron_decision::DecisionSegment;
use vk::{Gpu, Item};

#[test]
fn decision_q_alias_probe() -> Result<()> {
    const HD: u32 = 128;
    const N_HEAD: u32 = 32;
    const N_KV: u32 = 8;
    const N_KEYS: usize = 129;
    let gpu = Gpu::new()?;
    let br = attn_br_for_hd(HD);
    let q_row = (N_HEAD * HD / 2) as usize;
    let kv_row = (N_KV * HD / 2) as usize;
    let mut rows = 3;
    let mut segs = Vec::new();
    // All tail lengths, with unaligned starts, untouched gaps, and up to three query blocks per segment.
    for m in 1..=2 * br + 1 {
        let start = rows;
        rows += m;
        let (k1s, k1e) = if m % 3 == 0 { (0, 0) } else { (69, N_KEYS as u32) };
        segs.push(DecisionSegment::new(start, rows, 1 + m % 7, 59, k1s, k1e));
        rows += m % 3;
    }
    segs.push(DecisionSegment::new(rows, rows, 0, 0, 0, 0));
    rows += 3;
    let make_data = |n: usize, seed: u32| {
        let mut x = seed;
        let mut next_half = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f16::from_f32(((x >> 16) as i32 - 32768) as f32 / 12800.0).to_bits() as u32
        };
        (0..n).map(|_| next_half() | (next_half() << 16)).collect::<Vec<_>>()
    };
    let q = make_data(rows as usize * q_row, 0x41);
    let alloc = |v: &[u32]| -> Result<_> {
        let bytes = bytemuck::cast_slice(v);
        let b = gpu.alloc(bytes.len() as u64)?;
        gpu.write_buf(&b, bytes)?;
        Ok(b)
    };
    let qb = alloc(&q)?;
    let ob = alloc(&q)?;
    let alias = alloc(&q)?;
    let kb = alloc(&make_data(N_KEYS * kv_row, 0x9a))?;
    let vb = alloc(&make_data(N_KEYS * kv_row, 0xde))?;
    let bytes = bytemuck::cast_slice(&segs);
    let sb = gpu.alloc(bytes.len() as u64)?;
    gpu.write_buf(&sb, bytes)?;
    let base = pipe_nd_attn(&gpu, HD, &qb, &kb, &vb, &ob, &sb)?;
    let in_place = pipe_nd_attn(&gpu, HD, &alias, &kb, &vb, &alias, &sb)?;
    let pc = PcNdAttn { n_head: N_HEAD, n_kv: N_KV, n_segs: segs.len() as u32, pad: 0, scale: 1.0 / (HD as f32).sqrt() };
    let push = bytemuck::bytes_of(&pc);
    let n_blocks = (2 * br + 1).div_ceil(br);
    gpu.run_items(&[Item::Dispatch3(&base, push, n_blocks, N_HEAD, pc.n_segs, true)], 1)?;
    let mut want = vec![0u32; q.len()];
    let mut got = vec![0u32; q.len()];
    gpu.read_buf(&ob, bytemuck::cast_slice_mut(&mut want))?;
    let mut cursor = 0;
    let mut written = 0;
    for seg in &segs {
        let a = seg.q_start as usize * q_row;
        let b = seg.q_end as usize * q_row;
        assert_eq!(&want[cursor..a], &q[cursor..a], "untouched gap");
        written += want[a..b].iter().zip(&q[a..b]).filter(|(x,y)| x != y).count();
        cursor = b;
    }
    assert_eq!(&want[cursor..], &q[cursor..]);
    ensure!(written > want.len() / 2, "reference did not calculate the intended output");
    for _ in 0..6 {
        gpu.write_buf(&alias, bytemuck::cast_slice(&q))?;
        gpu.run_items(&[Item::Dispatch3(&in_place, push, n_blocks, N_HEAD, pc.n_segs, true)], 1)?;
        gpu.read_buf(&alias, bytemuck::cast_slice_mut(&mut got))?;
        ensure!(got == want, "{} packed words changed in place", got.iter().zip(&want).filter(|(x,y)| x != y).count());
    }
    println!("aliased attention: {} total rows, {} segments, {written} overwritten u32 words, {} u32 exact across 6 runs", rows, segs.len(), q.len());
    Ok(())
}
