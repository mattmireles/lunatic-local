#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use half::f16;
use vk::{Gpu, Item};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Pc {
    op: u32,
    pos: u32,
    ctx: u32,
    heads: u32,
    kv: u32,
    hd: u32,
    scale: f32,
    rows: u32,
}

#[test]
fn qwen_alpha_kernel_probe() -> Result<()> {
    let g = Gpu::new()?;
    let stock = std::fs::read_to_string(std::env::var("QWEN_ALPHA_STOCK_MSL")?)?;
    let guard = include_str!("../../vk/metal_shaders/attn.metal");
    let init = |len: usize, mut seed: u32| -> Result<Vec<f32>> {
        Ok((0..len).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as i32 - 32768) as f32 / 16384.0
        }).collect())
    };
    for (hd, op, cases) in [
        (256, 2, &[(0u32, 512u32), (3584, 512), (0, 4096)][..]),
        (128, 5, &[(271, 129)][..]),
    ] {
        let (heads, kv, q_plane) = (16, 4, if hd == 256 { 2 } else { 1 });
        let max_q = cases.iter().map(|&(_, rows)| rows).max().unwrap();
        let max_ctx = cases.iter().map(|&(pos, rows)| pos + rows).max().unwrap();
        let q = g.alloc(u64::from(max_q * heads * hd * q_plane) * 4)?;
        g.write_buf(&q, bytemuck::cast_slice(&init((max_q * heads * hd * q_plane) as usize, 11)?))?;
        let alloc_kv = |seed| -> Result<_> {
            let half: Vec<_> = init((max_ctx * kv * hd) as usize, seed)?.into_iter().map(|x| f16::from_f32(x).to_bits()).collect();
            let b = g.alloc((half.len() * 2) as u64)?;
            g.write_buf(&b, bytemuck::cast_slice(&half))?;
            Ok(b)
        };
        let k = alloc_kv(17)?;
        let v = alloc_kv(29)?;
        let dummy = g.alloc(64)?;
        let output = (max_q * heads * hd) as usize;
        let out = [g.alloc(output as u64 * 2)?, g.alloc(output as u64 * 2)?];
        let mut ref_out = vec![0u16; output];
        let mut got = vec![0u16; output];
        let pipe = |src: &str, i: usize| {
            let src = format!("#define SPEC_0 {hd}u\n#define SPEC_1 {op}u\n{}", src.replace("[[buffer(30)]]", "[[buffer(7)]]"));
            g.native_pipe(&src, &[&q, &dummy, &k, &v, &out[i], &dummy, &dummy], 32, 256)
        };
        let p = [pipe(&stock, 0)?, pipe(guard, 1)?];
        for &(pos, rows) in cases {
            let pc = Pc { op, pos, ctx: pos + rows, heads, kv, hd, scale: 1.0 / (hd as f32).sqrt(), rows };
            let one = |i: usize| Item::Dispatch2(&p[i], bytemuck::bytes_of(&pc), rows.div_ceil(32) * heads, 1, true);
            g.run_items(&[one(0), one(1)], 1)?;
            const REPS: usize = 8;
            let rec = |i| g.record_items(&(0..REPS).map(|_| one(i)).collect::<Vec<_>>());
            let cmds = [rec(0)?, rec(1)?];
            let mut samples = [[0.0; 2]; 2];
            for (i,j) in [(0,0), (1,0), (1,1), (0,1)] { samples[i][j] = g.submit_recorded(&cmds[i])? * 1e3 / REPS as f64; }
            let n = (rows * heads * hd) as usize;
            g.read_buf(&out[0], bytemuck::cast_slice_mut(&mut ref_out[..n]))?;
            g.read_buf(&out[1], bytemuck::cast_slice_mut(&mut got[..n]))?;
            ensure!(ref_out[..n].iter().any(|&x| x != 0), "stock result not computed");
            ensure!(ref_out[..n] == got[..n], "nonexact output at hd={hd} pos={pos} rows={rows}");
            println!("hd={hd} pos={pos} queries={rows} FP16_exact={n} ABBA_ms={samples:?}");
        }
    }
    Ok(())
}
