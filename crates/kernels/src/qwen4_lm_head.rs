//! Lossless true `5+3` bit-plane split ranked `Q8_0` LM head for Apple10 (M5+) Qwen4 decode & verify (`M = 1..=32`).
//!
//! Builds a compact tile-major 5-bit leading plane `w0` (`640 B` per 32-row tile per K-block, 128-B aligned;
//! `303 MiB` for `248,320 x 2048`), a compact tile-major 3-bit residual plane `w1` (`384 B` per 32-row tile per
//! K-block, 128-B aligned; `181.9 MiB` for `248,320 x 2048`), and per-row Cauchy-Schwarz residual L2
//! `norms[ceil(V/32)*32]` (`1 MiB`). Pass 2 (`most > 0`) adds the 3-bit residual from `w1` in place without
//! reading `src_codes`, while full-vocab calls (`most == 0`) run a single full 8-bit pass on zero-copy `src_codes`.

use anyhow::{ensure, Result};
use vk::{Buf, Gpu, Pipe};

#[cfg(target_os = "macos")]
const QWEN4_LM_HEAD_NAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_lm_head_nax.spv"));
#[cfg(not(target_os = "macos"))]
const QWEN4_LM_HEAD_NAX: &[u8] = &[];

pub const LM_HEAD_TILE_COLS: u32 = 32;
pub const LM_HEAD_W0_BLK_BYTES: u64 = 640;
pub const LM_HEAD_W1_BLK_BYTES: u64 = 384;
pub const LM_HEAD_RANKED_MAX_K: u32 = 64;
/// `sizeof(RankedRow)` in `qwen4_lm_head_nax.metal`: `floor (4) + norm (4) + pad (8) + best[64] (256) = 272 B`.
pub const LM_HEAD_RANKED_ROW_BYTES: u64 = 272;
/// `cfg_stats` buffer: `[most, row_mask (0 = all active), tiles_survived, tiles_total]`.
pub const LM_HEAD_CFG_STATS_BYTES: u64 = 16;
/// Sentinel stored in `survived_tiles[0]` when `most == 0` (full dense logits written to `out_logits`).
pub const LM_HEAD_TILES_FULL_SENTINEL: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcLmRepack {
    pub n_rows: u32,
    pub n_blocks: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcLmPrep {
    pub m: u32,
    pub n_blocks: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcLmSplit {
    pub n_rows: u32,
    pub n_blocks: u32,
    pub most: u32,
    pub flags: u32,
}

#[inline]
pub fn n_tiles(vocab: u32) -> u32 {
    vocab.div_ceil(LM_HEAD_TILE_COLS)
}

#[inline]
pub fn w0_bytes(vocab: u32, k: u32) -> u64 {
    u64::from(n_tiles(vocab)) * u64::from(k / 32) * LM_HEAD_W0_BLK_BYTES
}

#[inline]
pub fn w1_bytes(vocab: u32, k: u32) -> u64 {
    u64::from(n_tiles(vocab)) * u64::from(k / 32) * LM_HEAD_W1_BLK_BYTES
}

#[inline]
pub fn norms_bytes(vocab: u32) -> u64 {
    u64::from(n_tiles(vocab)) * u64::from(LM_HEAD_TILE_COLS) * 4
}

#[inline]
pub fn survived_tiles_bytes(vocab: u32) -> u64 {
    // `[count, tile_0, tile_1, ...]` where `count == LM_HEAD_TILES_FULL_SENTINEL` signals full dense logits.
    u64::from(1 + n_tiles(vocab)) * 4
}

/// Decode the GPU `survived_tiles` header buffer (`[count, t0, t1, ...]`).
/// Returns `None` when full dense logits were written (`count == LM_HEAD_TILES_FULL_SENTINEL` or empty buffer),
/// or `Some(&buf[1..1 + count])` for the compact list of surviving tile indices.
#[inline]
pub fn decode_survived_tiles(buf: &[u32]) -> Option<&[u32]> {
    let &count = buf.first()?;
    if count == LM_HEAD_TILES_FULL_SENTINEL {
        return None;
    }
    let n = (count as usize).min(buf.len().saturating_sub(1));
    Some(&buf[1..1 + n])
}

#[inline]
pub fn ranked_rows_bytes(max_m: u32) -> u64 {
    u64::from(max_m.max(1)) * LM_HEAD_RANKED_ROW_BYTES
}

#[inline]
pub fn sum_a_bytes(max_m: u32, k: u32) -> u64 {
    u64::from(max_m.max(1)) * u64::from(k / 32) * 4
}

#[inline]
pub fn tile_am_bytes(max_m: u32, vocab: u32) -> u64 {
    // `[M * n_tiles]` f32 values followed by `[M * n_tiles]` u32 indices (matching `OP_ARGMAX_REDUCE`).
    u64::from(max_m.max(1)) * u64::from(n_tiles(vocab)) * 8
}

/// Whether this GPU supports the Apple10 NAX bit-plane split `Q8_0` LM head.
pub fn split_lm_head_supported(gpu: &Gpu) -> bool {
    cfg!(target_os = "macos") && crate::qwen4::verify_nax_ok(gpu)
}

/// One-shot GPU repack of canonical `Q8_0` `(src_codes, src_params)` into `(dst_w0, dst_w1, dst_norms)`.
pub fn pipe_repack_split_q8(
    gpu: &Gpu,
    src_codes: &Buf,
    src_params: &Buf,
    dst_w0: &Buf,
    dst_w1: &Buf,
    dst_norms: &Buf,
) -> Result<Pipe> {
    ensure!(cfg!(target_os = "macos"), "pipe_repack_split_q8 is macOS Metal only");
    gpu.new_pipe_sg(
        QWEN4_LM_HEAD_NAX,
        &[
            src_codes, src_params, dst_w0, dst_norms, dst_w1, dst_norms,
            dst_norms, dst_norms, dst_norms, dst_norms, dst_norms, dst_norms, dst_norms,
        ],
        16,
        256,
        &[(0, 0)],
        32,
    )
}

/// Per-step ranked-row prep (`||x||_2`, per-block `3.5 * sum(a)`, zero `floor`/`best`/`stats`).
pub fn pipe_rank_rows(
    gpu: &Gpu,
    act_q8: &Buf,
    act_sa: &Buf,
    ranked: &Buf,
    sum_a: &Buf,
    cfg_stats: &Buf,
) -> Result<Pipe> {
    pipe_rank_rows_inner(gpu, false, act_q8, act_sa, ranked, sum_a, cfg_stats, cfg_stats)
}

/// Per-step ranked-row prep that also resets `survived_tiles[0] = 0` for zero-write compact tile emission.
pub fn pipe_rank_rows_compact(
    gpu: &Gpu,
    act_q8: &Buf,
    act_sa: &Buf,
    ranked: &Buf,
    sum_a: &Buf,
    cfg_stats: &Buf,
    survived_tiles: &Buf,
) -> Result<Pipe> {
    pipe_rank_rows_inner(gpu, true, act_q8, act_sa, ranked, sum_a, cfg_stats, survived_tiles)
}

#[allow(clippy::too_many_arguments)]
fn pipe_rank_rows_inner(
    gpu: &Gpu,
    compact_tiles: bool,
    act_q8: &Buf,
    act_sa: &Buf,
    ranked: &Buf,
    sum_a: &Buf,
    cfg_stats: &Buf,
    survived_tiles: &Buf,
) -> Result<Pipe> {
    ensure!(cfg!(target_os = "macos"), "pipe_rank_rows is macOS Metal only");
    gpu.new_pipe_sg(
        QWEN4_LM_HEAD_NAX,
        &[
            act_q8, act_sa, ranked, sum_a, cfg_stats, cfg_stats,
            cfg_stats, cfg_stats, cfg_stats, cfg_stats, cfg_stats, survived_tiles, cfg_stats,
        ],
        16,
        256,
        &[(0, 1), (5, u32::from(compact_tiles))],
        32,
    )
}

/// Apple10 INT8 NAX bit-plane split ranked/full `Q8_0` LM head (`M = 1..=32`, `splits = 4 | 8`).
/// Legacy mode (`COMPACT_TILES = 0`): rejected tiles write `-inf` to `out_logits`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_lm_head_split_nax(
    gpu: &Gpu,
    m: u32,
    splits: u32,
    write_logits: bool,
    dynamic_cfg: bool,
    w0: &Buf,
    w1: &Buf,
    src_codes: &Buf,
    src_params: &Buf,
    norms: &Buf,
    act_q8: &Buf,
    act_sa: &Buf,
    sum_a: &Buf,
    ranked: &Buf,
    out_logits: &Buf,
    out_am: &Buf,
    cfg_stats: &Buf,
) -> Result<Pipe> {
    pipe_lm_head_split_nax_inner(
        gpu,
        m,
        splits,
        write_logits,
        dynamic_cfg,
        false,
        w0,
        w1,
        src_codes,
        src_params,
        norms,
        act_q8,
        act_sa,
        sum_a,
        ranked,
        out_logits,
        out_am,
        cfg_stats,
        cfg_stats,
    )
}

/// Apple10 INT8 NAX bit-plane split ranked/full `Q8_0` LM head with zero-write compact `survived_tiles`.
/// Rejected tiles perform ZERO writes to `out_logits` (only `out_am` is set to `-inf`); surviving tiles
/// atomically append their tile ID to `survived_tiles` (`[count, t0, t1, ...]`); full passes (`most == 0`)
/// write `LM_HEAD_TILES_FULL_SENTINEL` to `survived_tiles[0]`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_lm_head_split_nax_compact(
    gpu: &Gpu,
    m: u32,
    splits: u32,
    write_logits: bool,
    dynamic_cfg: bool,
    w0: &Buf,
    w1: &Buf,
    src_codes: &Buf,
    src_params: &Buf,
    norms: &Buf,
    act_q8: &Buf,
    act_sa: &Buf,
    sum_a: &Buf,
    ranked: &Buf,
    out_logits: &Buf,
    out_am: &Buf,
    cfg_stats: &Buf,
    survived_tiles: &Buf,
) -> Result<Pipe> {
    pipe_lm_head_split_nax_inner(
        gpu,
        m,
        splits,
        write_logits,
        dynamic_cfg,
        true,
        w0,
        w1,
        src_codes,
        src_params,
        norms,
        act_q8,
        act_sa,
        sum_a,
        ranked,
        out_logits,
        out_am,
        cfg_stats,
        survived_tiles,
    )
}

#[allow(clippy::too_many_arguments)]
fn pipe_lm_head_split_nax_inner(
    gpu: &Gpu,
    m: u32,
    splits: u32,
    write_logits: bool,
    dynamic_cfg: bool,
    compact_tiles: bool,
    w0: &Buf,
    w1: &Buf,
    src_codes: &Buf,
    src_params: &Buf,
    norms: &Buf,
    act_q8: &Buf,
    act_sa: &Buf,
    sum_a: &Buf,
    ranked: &Buf,
    out_logits: &Buf,
    out_am: &Buf,
    cfg_stats: &Buf,
    survived_tiles: &Buf,
) -> Result<Pipe> {
    ensure!(
        split_lm_head_supported(gpu)
            && (1..=crate::qwen4::VERIFY_NAX_TOKENS).contains(&m)
            && matches!(splits, 4 | 8),
        "pipe_lm_head_split_nax: m={m} splits={splits}"
    );
    gpu.new_pipe_sg(
        QWEN4_LM_HEAD_NAX,
        &[
            w0, src_codes, src_params, norms, act_q8, act_sa, sum_a, ranked, out_logits, out_am, cfg_stats,
            survived_tiles, w1,
        ],
        16,
        splits * 32,
        &[
            (0, 2),
            (1, m),
            (2, splits),
            (3, u32::from(write_logits)),
            (4, u32::from(dynamic_cfg)),
            (5, u32::from(compact_tiles)),
        ],
        32,
    )
}

/// Allocate `(w0, w1, norms)` on GPU and build the 5-bit leading plane, 3-bit residual plane, and
/// Cauchy-Schwarz residual norms in one GPU dispatch.
pub fn repack_split_q8_gpu(
    gpu: &Gpu,
    src_codes: &Buf,
    src_params: &Buf,
    vocab: u32,
    k: u32,
) -> Result<(Buf, Buf, Buf)> {
    ensure!(k > 0 && k % 32 == 0, "repack_split_q8_gpu: k={k} must be a positive multiple of 32");
    ensure!(vocab > 0, "repack_split_q8_gpu: vocab must be > 0");
    let w0 = gpu.alloc(w0_bytes(vocab, k))?;
    let w1 = gpu.alloc(w1_bytes(vocab, k))?;
    let norms = gpu.alloc(norms_bytes(vocab))?;
    let pipe = pipe_repack_split_q8(gpu, src_codes, src_params, &w0, &w1, &norms)?;
    let pc = PcLmRepack { n_rows: vocab, n_blocks: k / 32, pad0: 0, pad1: 0 };
    gpu.run_items(&[vk::Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), n_tiles(vocab), 1, false)], 1)?;
    Ok((w0, w1, norms))
}
