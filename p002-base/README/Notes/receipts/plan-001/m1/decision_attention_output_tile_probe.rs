#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use half::f16;
use kernels::nemotron_decision::PcNdAttn;
use model::nemotron_decision::DecisionSegment;
use vk::{Gpu, Item};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PcTile {
    attn: PcNdAttn,
    out_end: u32,
}

#[test]
fn decision_attention_output_tile_probe() -> Result<()> {
    const HEADS: u32 = 32;
    const KV: u32 = 8;
    const HD: u32 = 128;
    const BR: u32 = 32;
    const MAX: u32 = 2185;
    const TILE: u32 = 1024;
    const SENTINEL: u32 = 0x3c00_3c00;
    let g = Gpu::new()?;
    let row = (HEADS * HD / 2) as usize;
    let kv_row = (KV * HD / 2) as usize;
    let init = |n, mut s: u32| -> Result<_> {
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            f16::from_f32(((s >> 16) as i32 - 32768) as f32 / 16384.0).to_bits() as u32
        };
        let values: Vec<_> = (0..n).map(|_| next() | next() << 16).collect();
        let b = g.alloc((values.len() * 4) as u64)?;
        g.write_buf(&b, bytemuck::cast_slice(&values))?;
        Ok(b)
    };
    let q = init(MAX as usize * row, 41)?;
    let k = init(MAX as usize * kv_row, 43)?;
    let v = init(MAX as usize * kv_row, 47)?;
    let out_full = g.alloc(MAX as u64 * row as u64 * 4)?;
    // Append one extra guard row to make an off-by-one destination write observable.
    let out_tile = g.alloc((TILE as u64 + 1) * row as u64 * 4)?;
    let seg_buf = g.alloc(8 * std::mem::size_of::<DecisionSegment>() as u64)?;
    let stock_src = std::fs::read_to_string(std::env::var("ND_STOCK_MSL")?)?;
    let tile_src = include_str!("../../vk/metal_shaders/nemotron_decision_attn.metal");
    let stock = g.native_pipe(&stock_src.replace("[[buffer(30)]]", "[[buffer(5)]]"), &[&q, &k, &v, &out_full, &seg_buf], 20, 256)?;
    let scratch = g.native_pipe(&tile_src.replace("[[buffer(30)]]", "[[buffer(5)]]"), &[&q, &k, &v, &out_tile, &seg_buf], 24, 256)?;
    let scale = 1.0 / (HD as f32).sqrt();
    let count_tiles = |segs: &[DecisionSegment]| segs.iter().map(|s| (s.q_end - s.q_start).div_ceil(BR)).sum::<u32>();
    let max_tiles = |segs: &[DecisionSegment]| segs.iter().map(|s| (s.q_end - s.q_start).div_ceil(BR)).max().unwrap();
    let pc = |segs: &[DecisionSegment], pad| PcNdAttn { n_head: HEADS, n_kv: KV, n_segs: segs.len() as u32, pad, scale };
    let mut reference = vec![0u32; MAX as usize * row];
    let mut got = vec![0u32; (TILE as usize + 1) * row];
    let clear = vec![SENTINEL; got.len()];

    for (name, n, tile, segs) in [
        ("tiny-and-empty", 257, 17, vec![DecisionSegment::new(3, 17, 0, 9, 0, 0), DecisionSegment::new(76, 139, 1, 64, 87, 245), DecisionSegment::new(140, 155, 0, 0, 0, 0), DecisionSegment::new(191, 255, 5, 128, 144, 257)]),
        ("cross-tile", MAX, TILE, vec![DecisionSegment::new(7, 46, 2, 90, 0, 0), DecisionSegment::new(60, 1071, 0, 1068, 1089, 1126), DecisionSegment::new(1089, 2060, 87, 2000, 2003, 2105), DecisionSegment::new(2062, 2182, 10, 40, 113, 162)]),
    ] {
        reference[..n as usize * row].fill(SENTINEL);
        g.write_buf(&out_full, bytemuck::cast_slice(&reference[..n as usize * row]))?;
        g.write_buf(&seg_buf, bytemuck::cast_slice(&segs))?;
        let p = pc(&segs, 0);
        g.run_items(&[Item::Dispatch3(&stock, bytemuck::bytes_of(&p), max_tiles(&segs), HEADS, p.n_segs, true)], 1)?;
        g.read_buf(&out_full, bytemuck::cast_slice_mut(&mut reference[..n as usize * row]))?;
        let mut dispatched = 0;
        let mut skipped_empty = 0;
        for lo in (0..n).step_by(tile as usize) {
            let hi = (lo + tile).min(n);
            let mut clipped = Vec::new();
            for s in &segs {
                let a = lo.max(s.q_start);
                let b = hi.min(s.q_end);
                if a >= b { continue; }
                let mut t = *s;
                t.q_start = s.q_start + (a - s.q_start) / BR * BR;
                t.q_end = s.q_end.min(s.q_start + (b - s.q_start).div_ceil(BR) * BR);
                clipped.push(t);
            }
            g.write_buf(&out_tile, bytemuck::cast_slice(&clear))?;
            if !clipped.is_empty() {
                g.write_buf(&seg_buf, bytemuck::cast_slice(&clipped))?;
                let p = PcTile { attn: pc(&clipped, lo), out_end: hi };
                g.run_items(&[Item::Dispatch3(&scratch, bytemuck::bytes_of(&p), max_tiles(&clipped), HEADS, p.attn.n_segs, true)], 1)?;
                dispatched += count_tiles(&clipped);
            } else {
                skipped_empty += 1;
            }
            g.read_buf(&out_tile, bytemuck::cast_slice_mut(&mut got))?;
            let width = (hi - lo) as usize * row;
            ensure!(got[..width] == reference[lo as usize * row..hi as usize * row], "{name}: nonexact rows {lo}..{hi}");
            ensure!(got[width..].iter().all(|&w| w == SENTINEL), "{name}: tile {lo} clobbered its end guard");
        }
        ensure!(reference[..n as usize * row].iter().any(|&w| w != 0 && w != SENTINEL), "{name}: reference did not dispatch useful work");
        let full = count_tiles(&segs);
        ensure!(dispatched > full, "{name}: proof did not exercise boundary recomputation");
        println!("{name}: {n} rows tile={tile}, original/replayed blocks={full}/{dispatched}, empty windows={skipped_empty}, exact packed words={}, guard untouched", n as usize * row);
    }
    Ok(())
}
