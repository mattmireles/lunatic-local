#![cfg(target_os = "macos")]
//! Scratch f16 matrix-peak receipt for the M2 Ultra decision roofline: the prefill BF16
//! `simdgroup_matrix` pipe at 12288 x 512 x 2048, same shapes as metal_m4_bench section 4.

use kernels::qwen4::{pipe_q4_mm_acc, PcQ4Mm, Q4_MM_BF16};
use quant::{segments, Canonical, STREAM_CODES, STREAM_PARAMS};
use vk::{Gpu, Item};

fn synth_raw_blocks(canon: Canonical, rows: usize, k: usize) -> Vec<u8> {
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let nb = k / be;
    let mut raw = vec![0u8; rows * nb * bb];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * bb;
            for j in 0..bb {
                raw[off + j] = ((r * 37 + b * 19 + j * 13 + 7) & 0xFF) as u8;
            }
            if canon == Canonical::Bf16 {
                for j in (0..bb).step_by(2) {
                    let v = 0.02f32 * (((r + b + j) % 17) as f32 - 8.0);
                    let bits = (v.to_bits() >> 16) as u16;
                    raw[off + j..off + j + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
    }
    raw
}

#[test]
fn bf16_matrix_peak() {
    let Ok(gpu) = Gpu::new() else { return };
    eprintln!("{}", gpu.info());
    for &(label, bm, bn) in &[
        ("BF16 BM=128 BN=256 (1 WG/core)", 128u32, 256u32),
        ("BF16 BM=128 BN=128 (2 WGs/core)", 128, 128),
        ("BF16 BM=64 BN=128 (2 WGs/core)", 64, 128),
        ("BF16 BM=64 BN=64 (4 WGs/core)", 64, 64),
    ] {
        let (m, n, k_mm) = (12288usize, 512usize, 2048usize);
        let raw = synth_raw_blocks(Canonical::Bf16, 128, k_mm);
        let bb = Canonical::Bf16.block_bytes() as usize;
        let (mut c1, mut p1) = (Vec::new(), Vec::new());
        for blk in raw.chunks_exact(bb) {
            for &(s, st, ln) in segments(Canonical::Bf16) {
                let seg = &blk[st as usize..st as usize + ln as usize];
                if s == STREAM_CODES { c1.extend_from_slice(seg); } else { p1.extend_from_slice(seg); }
            }
        }
        let rep = m / 128;
        let mut codes = Vec::with_capacity(c1.len() * rep);
        let mut params = Vec::with_capacity(p1.len() * rep);
        for _ in 0..rep { codes.extend_from_slice(&c1); params.extend_from_slice(&p1); }
        let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len().next_multiple_of(4).max(4) as u64).unwrap();
        if !params.is_empty() { gpu.write_buf(&bp, &params).unwrap(); }
        let bx = gpu.alloc((n * k_mm * 2) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let dummy = gpu.alloc(16).unwrap();
        let p = pipe_q4_mm_acc(&gpu, Q4_MM_BF16, true, 0, bm, bn, false, &bc, &bp, &bx, &by, &dummy, &dummy).unwrap();
        let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k_mm as u32, split_k: 1, hc: 1 };
        let item = Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (m as u32).div_ceil(bm), (n as u32).div_ceil(bn), 1, false);
        gpu.run_items(&[item], 2).unwrap();
        let item = Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (m as u32).div_ceil(bm), (n as u32).div_ceil(bn), 1, false);
        let secs = gpu.run_items(&[item], 6).unwrap();
        let tflops = 2.0 * (m as f64) * (n as f64) * (k_mm as f64) / secs / 1e12;
        eprintln!("{label}: {:.3} ms -> {tflops:.2} TFLOPS", secs * 1e3);
    }
    let _ = STREAM_PARAMS;
}
