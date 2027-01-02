#![cfg(all(feature = "metal", target_os = "macos"))]
//! Resident-F16 dense matmul timing for decision-model shapes.
//! DB_M=1024 DB_SHAPES=qkv:6144:4096,o:4096:4096 DB_ITERS=20 \
//!   cargo test --release --locked --features metal -p kernels \
//!     --test decision_dense_bench -- --ignored --nocapture
use std::time::Instant;
use anyhow::Result;
use half::f16;
use kernels::qwen4::{pipe_q4_mm_acc, PcQ4Mm, Q4_MM_F16};
use vk::{Gpu, Item};

fn bench(m: u32, n: u32, k: u32, iters: usize) -> Result<f64> {
    let gpu = Gpu::new()?;
    let weights = vec![f16::from_f32(1.0); (n * k) as usize];
    let x = vec![f16::from_f32(1.0); (m * k) as usize];
    let bw = gpu.alloc((weights.len() * 2) as u64)?;
    let bx = gpu.alloc((x.len() * 2) as u64)?;
    let by = gpu.alloc((m as u64) * (n as u64) * 2)?;
    let dummy = gpu.alloc(64)?;
    gpu.write_buf(&bw, bytemuck::cast_slice(&weights))?;
    gpu.write_buf(&bx, bytemuck::cast_slice(&x))?;
    let pipe = pipe_q4_mm_acc(&gpu, Q4_MM_F16, true, 1, 64, 64, false, &bw, &dummy, &bx, &by, &dummy, &dummy)?;
    let pc = PcQ4Mm { m: n, n: m, k, split_k: 1, hc: 0 };
    let push = bytemuck::bytes_of(&pc).to_vec();
    let gx = n.div_ceil(64);
    let gy = m.div_ceil(64);
    for _ in 0..2 {
        gpu.run_items(&[Item::Dispatch2(&pipe, &push, gx, gy, true)], 1)?;
    }
    let mut best = f64::INFINITY;
    let mut total = 0.0;
    for _ in 0..iters {
        let t0 = Instant::now();
        gpu.run_items(&[Item::Dispatch2(&pipe, &push, gx, gy, true)], 1)?;
        let dt = t0.elapsed().as_secs_f64();
        best = best.min(dt);
        total += dt;
    }
    let med = total / iters as f64;
    let tflops = |s: f64| 2.0 * m as f64 * n as f64 * k as f64 / s / 1e12;
    println!("M={m} N={n} K={k}: mean {:.3} ms ({:.3} TFLOPS) best {:.3} ms ({:.3} TFLOPS)", med * 1e3, tflops(med), best * 1e3, tflops(best));
    Ok(tflops(med))
}

#[test]
#[ignore = "needs DB_SHAPES"]
fn decision_dense_bench() -> Result<()> {
    let m: u32 = std::env::var("DB_M").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    let iters: usize = std::env::var("DB_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    let shapes = std::env::var("DB_SHAPES")?;
    let mut sum = 0.0;
    for spec in shapes.split(',') {
        let mut p = spec.split(':');
        let name = p.next().unwrap_or("?");
        let n: u32 = p.next().unwrap_or("0").parse()?;
        let k: u32 = p.next().unwrap_or("0").parse()?;
        let v = bench(m, n, k, iters)?;
        println!("shape {name} N={n} K={k}: {v:.3} TFLOPS (mean)");
        sum += v;
    }
    println!("geomean {:.3} TFLOPS", (sum / shapes.split(',').count() as f64));
    Ok(())
}
