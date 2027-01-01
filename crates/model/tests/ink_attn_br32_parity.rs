#![cfg(all(feature = "metal", target_os = "macos"))]
//! The 32-query Inkling prefill tile must keep the scalar kernel's exact Q8 output.
use anyhow::Result;
use half::f16;
use kernels::inkling::{pipe_ink_attn_prefill, pipe_ink_attn_prefill32, PcInkAttn};
use vk::{Gpu, Item};

fn fill(seed: &mut u32, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((*seed >> 8) & 0xFFFF) as f32 / 65535.0;
            (u - 0.5) * scale
        })
        .collect()
}

fn pack_h(vals: &[f32]) -> Vec<u32> {
    vals.chunks_exact(2)
        .map(|p| {
            let lo = f16::from_f32(p[0]).to_bits() as u32;
            let hi = f16::from_f32(p[1]).to_bits() as u32;
            lo | (hi << 16)
        })
        .collect()
}

fn run_case(n_tok: u32, pos0: u32, window: u32, ring_mask: u32) -> Result<()> {
    let nh = 24u32;
    let n_kv = 8u32;
    let hd = 128u32;
    let ctx = 4096u32;
    let gpu = Gpu::new()?;
    let mut seed = 7u32;
    let q = fill(&mut seed, (n_tok * nh * hd) as usize, 1.0);
    let r = fill(&mut seed, (n_tok * nh * 16) as usize, 0.5);
    let k = pack_h(&fill(&mut seed, (ctx * n_kv * hd) as usize, 0.5));
    let v = pack_h(&fill(&mut seed, (ctx * n_kv * hd) as usize, 0.5));
    let rel = fill(&mut seed, 16 * 1024, 0.2);
    let sinks = fill(&mut seed, (n_tok * nh) as usize, 0.2);
    let gate = fill(&mut seed, (n_tok * nh * hd) as usize, 1.0);
    let b_q = gpu.alloc((q.len() * 4) as u64)?;
    let b_r = gpu.alloc((r.len() * 4) as u64)?;
    let b_k = gpu.alloc((k.len() * 4) as u64)?;
    let b_v = gpu.alloc((v.len() * 4) as u64)?;
    let b_rel = gpu.alloc((rel.len() * 4) as u64)?;
    let b_sinks = gpu.alloc((sinks.len() * 4) as u64)?;
    let b_gate = gpu.alloc((gate.len() * 4) as u64)?;
    let b_out = gpu.alloc((n_tok * nh * hd * 4) as u64)?;
    let b_q8 = gpu.alloc((n_tok * nh * 32 * 4) as u64)?;
    let b_sa = gpu.alloc((n_tok * nh * 4 * 4) as u64)?;
    let b_frame = gpu.alloc(4098 * 4)?;
    gpu.write_buf(&b_q, bytemuck::cast_slice(&q))?;
    gpu.write_buf(&b_r, bytemuck::cast_slice(&r))?;
    gpu.write_buf(&b_k, bytemuck::cast_slice(&k))?;
    gpu.write_buf(&b_v, bytemuck::cast_slice(&v))?;
    gpu.write_buf(&b_rel, bytemuck::cast_slice(&rel))?;
    gpu.write_buf(&b_sinks, bytemuck::cast_slice(&sinks))?;
    gpu.write_buf(&b_gate, bytemuck::cast_slice(&gate))?;
    let mut frame = vec![0u32; 4098];
    frame[0] = pos0;
    frame[1] = 1.0f32.to_bits();
    gpu.write_buf(&b_frame, bytemuck::cast_slice(&frame))?;
    let pc = PcInkAttn {
        op: 2,
        use_frame: 1,
        pos: n_tok,
        ring_mask,
        window,
        extent: 1024,
        slot_base: 0,
        n_kv,
        gqa_rep: nh / n_kv,
        kq_scale: 1.0 / (hd as f32).sqrt(),
    };
    let push = bytemuck::bytes_of(&pc).to_vec();
    let p16 = pipe_ink_attn_prefill(
        &gpu, &b_q, &b_r, &b_k, &b_v, &b_rel, &b_sinks, &b_out, &b_frame, &b_gate, &b_q8, &b_sa,
    )?;
    let p32 = pipe_ink_attn_prefill32(
        &gpu, &b_q, &b_r, &b_k, &b_v, &b_rel, &b_sinks, &b_out, &b_frame, &b_gate, &b_q8, &b_sa,
    )?;
    let run = |pipe: &vk::Pipe, gy: u32| -> Result<()> {
        gpu.run_items(&[Item::Dispatch2(pipe, &push, nh, gy, true)], 1)?;
        Ok(())
    };
    let mut q8_a = vec![0i32; (n_tok * nh * 32) as usize];
    let mut sa_a = vec![0f32; (n_tok * nh * 4) as usize];
    run(&p16, n_tok.div_ceil(16))?;
    gpu.read_buf(&b_q8, bytemuck::cast_slice_mut(&mut q8_a))?;
    gpu.read_buf(&b_sa, bytemuck::cast_slice_mut(&mut sa_a))?;
    let mut q8_b = vec![0i32; (n_tok * nh * 32) as usize];
    let mut sa_b = vec![0f32; (n_tok * nh * 4) as usize];
    run(&p32, n_tok.div_ceil(32))?;
    gpu.read_buf(&b_q8, bytemuck::cast_slice_mut(&mut q8_b))?;
    gpu.read_buf(&b_sa, bytemuck::cast_slice_mut(&mut sa_b))?;
    println!("ink_attn_br32 n_tok={n_tok} pos0={pos0} window={window}: q8_equal={} sa_equal={}", q8_a == q8_b, sa_a == sa_b);
    assert_eq!(q8_a, q8_b, "Q8 differs");
    assert_eq!(sa_a, sa_b, "scales differ");
    Ok(())
}

#[test]
#[ignore = "needs an Apple GPU"]
fn ink_attn_br32_matches_br16_full() -> Result<()> {
    run_case(64, 100, u32::MAX, 4095)
}

#[test]
#[ignore = "needs an Apple GPU"]
fn ink_attn_br32_matches_br16_swa() -> Result<()> {
    run_case(48, 33, 1024, 2047)
}
