//! Per-dispatch cost of Lunatic's own elementwise pipeline through the Metal
//! runtime. A dependent chain in one submission, every dispatch followed by
//! the buffer barrier Lunatic puts between dependent dispatches.
//! `--wide N` adds a second "wide" op (ADD over N floats, N/256 groups) and
//! alternates wide / small, so the cost of a small op between two matvec-sized
//! dispatches is `ws` minus `w` (`--only w|ws|s` picks which chains to time).
//! Usage: chain_bench [--n 2560] [--dispatches 500] [--op 23] [--threads 256]
//!                    [--nobar] [--wide N] [--only w,ws,s] [--sets 4]
use anyhow::Result;
use vk::{Gpu, Item};

fn arg<T: std::str::FromStr>(name: &str, d: T) -> T {
    std::env::args()
        .position(|a| a == name)
        .and_then(|i| std::env::args().nth(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn main() -> Result<()> {
    let n: u32 = arg("--n", 2560);
    let dispatches: usize = arg("--dispatches", 500);
    let op: u32 = arg("--op", 23);
    let threads: u32 = arg("--threads", 256);
    let nobar = std::env::args().any(|a| a == "--nobar");
    let wide: u32 = arg("--wide", 1_000_000);
    let sets: u32 = arg("--sets", 4);
    let only: String = arg("--only", "w,ws,s".to_string());
    let gpu = Gpu::new()?;
    let bytes = (wide as usize * 4).max(1 << 16) as u64;
    let alloc = || -> Result<vk::Buf> {
        let b = gpu.alloc(bytes)?;
        unsafe {
            for (i, f) in b.as_slice_mut(bytes as usize).chunks_exact_mut(4).enumerate() {
                f.copy_from_slice(&((i % 17) as f32 * 0.01).to_le_bytes());
            }
        }
        Ok(b)
    };
    // `sets` independent binding sets, so wide kernels do not all read one cache line stream.
    // `keep` owns the buffers and is declared before `pipes`, so it outlives them.
    let keep: Vec<[vk::Buf; 7]> = (0..sets)
        .map(|_| -> Result<[vk::Buf; 7]> {
            Ok([alloc()?, alloc()?, alloc()?, alloc()?, alloc()?, alloc()?, alloc()?])
        })
        .collect::<Result<_>>()?;
    let pipes: Vec<vk::Pipe> = keep
        .iter()
        .map(|b| gpu.new_pipe(kernels::elementwise::ELEM_SPV, &[&b[0], &b[1], &b[2], &b[3], &b[4], &b[5], &b[6]], 28, threads, &[]))
        .collect::<Result<_>>()?;
    let small = kernels::elementwise::push(op, n, 1e-6, 0.0, 0, 0, 0);
    let wide_push = kernels::elementwise::push(kernels::elementwise::ADD, wide, 0.0, 0.0, 0, 0, 0);
    let wg = wide.div_ceil(256);
    for mode in only.split(',') {
        let mut items: Vec<Item> = Vec::new();
        for i in 0..dispatches {
            let p = &pipes[i % sets as usize];
            match mode {
                "s" => items.push(Item::Dispatch2(p, &small, 1, 1, !nobar)),
                "w" => items.push(Item::Dispatch2(p, &wide_push, wg, 1, !nobar)),
                _ => {
                    items.push(Item::Dispatch2(p, &wide_push, wg, 1, !nobar));
                    items.push(Item::Dispatch2(p, &small, 1, 1, !nobar));
                }
            }
        }
        let per = items.len();
        let _ = gpu.run_items(&items, 2)?;
        let mut best = f64::MAX;
        for _ in 0..5 {
            let secs = gpu.run_items(&items, 1)?;
            best = best.min(secs);
        }
        println!(
            "mode {mode} op {op} n={n} threads={threads} wide={wide} {}: {per} dispatches in {mode}, per {mode} iteration {:.2} us ({:.2} us per dispatch)",
            if nobar { "no barrier" } else { "barrier" },
            best / (dispatches as f64) * 1e6,
            best / per as f64 * 1e6
        );
    }
    Ok(())
}
