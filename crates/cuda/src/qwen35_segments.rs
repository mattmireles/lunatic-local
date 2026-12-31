//! Host layout for a single Qwen3.5 packed prefill slice. Projections and experts use
//! all packed rows. Each stateful launch uses one segment, its own (pos, slot) frame
//! with flags zero, and no decode row table. The caller owns restore, fork and commit.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cursor {
    pub request: usize,
    pub slot: usize,
    /// Next logical position after restore, fork or a synchronized earlier slice.
    pub pos: usize,
    pub end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Segment {
    pub request: usize,
    pub slot: usize,
    pub pos: usize,
    /// First row in the shared activation buffers.
    pub row: usize,
    pub len: usize,
    pub complete: bool,
}

#[derive(Debug)]
pub(crate) struct Packed {
    pub segments: Vec<Segment>,
    pub rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeadRow {
    pub request: usize,
    pub slot: usize,
    pub src: usize,
    pub dst: usize,
}

impl Packed {
    /// Fill up to the scratch budget in scheduler order. Only the final segment may
    /// be partial. Rotate cursors between slices in the scheduler as needed. No
    /// cursor advances here, since a launch or synchronization can still fail.
    pub(crate) fn plan(
        cursors: &[Cursor],
        n_slots: usize,
        ctx: usize,
        budget: usize,
        mut cancelled: impl FnMut(usize) -> bool,
    ) -> Result<Self, &'static str> {
        if !(1..=u64::BITS as usize).contains(&n_slots) || cursors.len() > n_slots {
            return Err("invalid packed prefill slot count");
        }
        if ctx == 0 || ctx > i32::MAX as usize || budget == 0 || budget > i32::MAX as usize {
            return Err("invalid packed prefill context or row budget");
        }
        // Check even the part of this wave deferred to another slice before any
        // state can be overwritten. Request indices may be sparse after filtering.
        let mut slots = 0u64;
        for (i, c) in cursors.iter().enumerate() {
            if c.slot >= n_slots || slots & (1u64 << c.slot) != 0 {
                return Err("invalid or repeated packed prefill slot");
            }
            if cursors[..i].iter().any(|prev| prev.request == c.request) {
                return Err("repeated packed prefill request");
            }
            if c.pos > c.end || c.end > ctx {
                return Err("packed prefill cursor outside context");
            }
            slots |= 1u64 << c.slot;
        }

        let mut rows = 0;
        let mut segments = Vec::with_capacity(cursors.len());
        for &Cursor { request, slot, pos, end } in cursors {
            if rows == budget {
                break;
            }
            if pos == end || cancelled(request) {
                continue;
            }
            let len = (end - pos).min(budget - rows);
            segments.push(Segment {
                request,
                slot,
                pos,
                row: rows,
                len,
                complete: pos + len == end,
            });
            rows += len;
        }
        Ok(Self { segments, rows })
    }

    /// In packed row order, (request, private slot, absolute token position).
    pub(crate) fn row_map(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.segments
            .iter()
            .flat_map(|s| (s.pos..s.pos + s.len).map(move |pos| (s.request, s.slot, pos)))
    }

    /// Compact final normalized rows in place in this order for every input plane.
    /// Sources strictly increase and dst <= src, so a copy cannot clobber a later
    /// source. Skip a device copy when src == dst. Keep dst for output demultiplexing.
    pub(crate) fn heads(&self) -> impl Iterator<Item = HeadRow> + '_ {
        self.segments.iter().filter(|s| s.complete).enumerate().map(|(dst, s)| HeadRow {
            request: s.request,
            slot: s.slot,
            src: s.row + s.len - 1,
            dst,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scan {
    Step,
    Chunk16,
    Wy32,
}

/// Byte offsets into packed GDN activations. State addressing comes from the slot
/// frame. Q/K norm and output gating both operate on the entire packed buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnOffsets {
    pub qkv: u64,
    pub qkv_silu: u64,
    pub gb: u64,
    pub delta_out: u64,
}

/// Byte offsets into attention activations. K/V inputs share a stride, as do Q
/// and gate outputs. The KV cache and sequentially reused split-K scratch stay based.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttentionOffsets {
    pub q_gate: u64,
    pub kv: u64,
    pub q: u64,
    pub out_bf16: u64,
    pub out_q8: u64,
    pub out_ds: u64,
}

/// Beta and alpha byte offsets for row `row` of the packed projection. The split
/// projection has two complete [total_m, nv] planes. Pass total_m to q4_gdn_qk_norm_gb.
pub(crate) fn ba_offsets(row: usize, total_m: usize, nv: usize, split_ba: bool) -> (u64, u64) {
    debug_assert!(row < total_m);
    let stride = (nv * 4) as u64;
    if split_ba {
        (row as u64 * stride, (total_m + row) as u64 * stride)
    } else {
        ((2 * row) as u64 * stride, (2 * row + 1) as u64 * stride)
    }
}

impl Segment {
    /// The parallel convolution requires a separate three-row tail update, which
    /// skips lengths 1 and 2. Match serial prefill's dispatch at the 16-row tile.
    pub(crate) fn parallel_conv(&self) -> bool {
        self.len > 16
    }

    pub(crate) fn scan(&self, nv: usize, scratch_bytes: usize, force_c16: bool) -> Scan {
        if self.len <= 16 {
            Scan::Step
        } else if self.len >= 32 && !force_c16 && scratch_bytes >= nv * self.len.div_ceil(32) * 9408 * 2 {
            Scan::Wy32
        } else {
            Scan::Chunk16
        }
    }

    pub(crate) fn prefill_attention(&self) -> bool {
        self.len > 4
    }

    pub(crate) fn gdn_offsets(&self, cd: usize, vd: usize, nv: usize, split_qkvz: bool) -> GdnOffsets {
        let row = self.row * 4;
        GdnOffsets {
            qkv: (row * if split_qkvz { cd } else { cd + vd }) as u64,
            qkv_silu: (row * cd) as u64,
            gb: (row * 2 * nv) as u64,
            delta_out: (row * vd) as u64,
        }
    }

    pub(crate) fn attention_offsets(&self, nh: usize, nkv: usize, hd: usize) -> AttentionOffsets {
        let q = self.row * nh * hd;
        AttentionOffsets {
            q_gate: (q * 2 * 4) as u64,
            kv: (self.row * nkv * hd * 4) as u64,
            q: (q * 4) as u64,
            out_bf16: (q * 2) as u64,
            out_q8: q as u64,
            out_ds: (q / 16 * 8) as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LENGTHS: [usize; 10] = [1, 2, 3, 4, 5, 16, 17, 31, 32, 33];

    fn mixed() -> Packed {
        let cursors: Vec<_> = LENGTHS
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                let pos = if i % 3 == 0 { 0 } else { 13 + i * 2 };
                Cursor {
                    request: (3 * i + 1) % LENGTHS.len(),
                    slot: LENGTHS.len() - 1 - i,
                    pos,
                    end: pos + len,
                }
            })
            .collect();
        Packed::plan(&cursors, LENGTHS.len(), 128, 2048, |_| false).unwrap()
    }

    #[test]
    fn common_prefix_once_then_sixteen_suffixes() {
        let parent = Cursor {
            request: 0,
            slot: 15,
            pos: 0,
            end: 2048 + 128,
        };
        let first = Packed::plan(&[parent], 16, 32768, 2048, |_| false).unwrap();
        assert_eq!(first.rows, 2048);
        assert_eq!(first.heads().count(), 0);
        // The scheduler has copied the parent's synchronized state to all children.
        for budget in [128, 256, 512, 1024, 2048] {
            let mut cursors: Vec<_> = (0..16)
                .map(|request| Cursor {
                    request,
                    slot: 15 - request,
                    pos: first.rows,
                    end: parent.end,
                })
                .collect();
            let mut rows = first.rows;
            let mut heads = vec![];
            for _ in 0..2048 / budget {
                let p = Packed::plan(&cursors, 16, 32768, budget, |_| false).unwrap();
                assert_eq!(p.rows, budget);
                assert_eq!(p.segments.len(), budget / 128);
                for s in &p.segments {
                    assert_eq!((s.pos, s.len), (2048, 128));
                    cursors[s.request].pos += s.len;
                }
                heads.extend(p.heads().map(|h| h.request));
                rows += p.rows;
            }
            assert_eq!(rows, 4096);
            assert_eq!(heads, (0..16).collect::<Vec<_>>());
            assert!(cursors.iter().all(|c| c.pos == c.end));
        }
    }

    #[test]
    fn lengths_select_local_convolution_scan_and_attention() {
        let nv = 32;
        let tile = nv * 9408 * 2;
        for (s, len) in mixed().segments.iter().zip(LENGTHS) {
            assert_eq!(s.len, len);
            assert_eq!(s.prefill_attention(), len >= 5);
            assert_eq!(s.parallel_conv(), len >= 17);
            let fallback = if len < 17 { Scan::Step } else { Scan::Chunk16 };
            assert_eq!(s.scan(nv, 2 * tile, true), fallback);
            assert_eq!(s.scan(nv, tile - 1, false), fallback);
            assert_eq!(s.scan(nv, tile, false), if len == 32 { Scan::Wy32 } else { fallback });
            assert_eq!(s.scan(nv, 2 * tile, false), if len >= 32 { Scan::Wy32 } else { fallback });
        }
    }

    #[test]
    fn packed_planes_cover_exactly_their_own_rows() {
        let p = mixed();
        let (nv, cd, vd) = (4, 8 * 128, 4 * 128);
        let (nh, nkv, hd) = (8, 2, 256);
        assert_eq!(p.rows, LENGTHS.iter().sum::<usize>());
        for (i, s) in p.segments.iter().enumerate() {
            let first = LENGTHS[..i].iter().sum::<usize>();
            let last = first + LENGTHS[i];
            let check = |offset: u64, stride: usize| {
                let start = offset as usize;
                assert_eq!(start..start + s.len * stride, first * stride..last * stride);
            };
            let a = s.attention_offsets(nh, nkv, hd);
            check(a.q_gate, nh * hd * 8);
            check(a.q, nh * hd * 4);
            check(a.kv, nkv * hd * 4);
            check(a.out_bf16, nh * hd * 2);
            check(a.out_q8, nh * hd);
            check(a.out_ds, nh * hd / 16 * 8);

            for split_qkvz in [false, true] {
                let g = s.gdn_offsets(cd, vd, nv, split_qkvz);
                let width = if split_qkvz { cd } else { cd + vd };
                check(g.qkv, width * 4);
                check(g.qkv_silu, cd * 4);
                check(g.gb, nv * 8);
                check(g.delta_out, vd * 4);

                // Model one convolution channel with poisoned neighbours. A short
                // suffix must retain the correct history from the private slot.
                let mut input = vec![f32::NAN; p.rows * width];
                for row in first..last {
                    input[row * width] = row as f32;
                }
                let base = g.qkv as usize / 4;
                let mut history = [-3., -2., -1.];
                if s.parallel_conv() {
                    for (j, x) in history.iter_mut().enumerate() {
                        *x = input[base + (s.len - 3 + j) * width];
                    }
                } else {
                    for j in 0..s.len {
                        history.rotate_left(1);
                        history[2] = input[base + j * width];
                    }
                }
                let reference: Vec<_> = [-3., -2., -1.].into_iter().chain((first..last).map(|r| r as f32)).collect();
                assert_eq!(history.as_slice(), &reference[reference.len() - 3..]);
            }
        }
    }

    #[test]
    fn split_alpha_follows_all_beta_rows_including_partial_suffixes() {
        let cursors = [
            Cursor {
                request: 4,
                slot: 1,
                pos: 13,
                end: 46,
            },
            Cursor {
                request: 0,
                slot: 0,
                pos: 0,
                end: 17,
            },
        ];
        let p = Packed::plan(&cursors, 2, 46, 34, |_| false).unwrap();
        assert_eq!(p.rows, 34);
        assert_eq!(p.segments[1].len, 1);
        let nv = 16;
        for split in [false, true] {
            let mut ba = vec![f32::NAN; p.rows * 2 * nv];
            for s in &p.segments {
                for row in s.row..s.row + s.len {
                    let (beta, alpha) = ba_offsets(row, p.rows, nv, split);
                    for (offset, value) in [(beta, row as f32), (alpha, -(row as f32 + 1.))] {
                        let index = offset as usize / 4;
                        let slice = &mut ba[index..index + nv];
                        assert!(slice.iter().all(|v| v.is_nan()));
                        slice.fill(value);
                    }
                }
            }
            for (block, values) in ba.chunks_exact(nv).enumerate() {
                let (row, alpha) = if split {
                    (block % p.rows, block >= p.rows)
                } else {
                    (block / 2, block % 2 == 1)
                };
                let expected = if alpha { -(row as f32 + 1.) } else { row as f32 };
                assert!(values.iter().all(|&v| v == expected));
            }
        }
    }

    #[test]
    fn slot_and_position_implement_a_private_causal_mask() {
        let p = mixed();
        let rows: Vec<_> = p.row_map().collect();
        assert_eq!(rows.len(), p.rows);
        for (i, s) in p.segments.iter().enumerate() {
            let slot = LENGTHS.len() - 1 - i;
            let pos = if i % 3 == 0 { 0 } else { 13 + 2 * i };
            for (offset, row) in (s.row..s.row + s.len).enumerate() {
                let (request, q_slot, q_pos) = rows[row];
                assert_eq!((request, q_slot, q_pos), ((3 * i + 1) % LENGTHS.len(), slot, pos + offset));
                // q4_qsa_prep and attention see the private restored prefix
                // [0, pos), then this segment up to and including the query.
                for (key, &(_, k_slot, k_pos)) in rows.iter().enumerate() {
                    let visible = k_slot == q_slot && k_pos <= q_pos;
                    assert_eq!(visible, (s.row..=row).contains(&key));
                }
            }
        }
    }

    #[test]
    fn ascending_compaction_preserves_all_three_head_inputs() {
        let p = mixed();
        let heads: Vec<_> = p.heads().collect();
        assert_eq!(heads.len(), LENGTHS.len());
        assert_eq!((heads[0].src, heads[0].dst), (0, 0));
        let e = 128;
        for stride in [e * 2, e, e / 16 * 8] {
            let original: Vec<_> = (0..p.rows * stride).collect();
            let mut data = original.clone();
            for h in &heads {
                assert!(h.dst <= h.src);
                data.copy_within(h.src * stride..(h.src + 1) * stride, h.dst * stride);
            }
            for (i, h) in heads.iter().enumerate() {
                assert_eq!((h.request, h.slot, h.dst), ((3 * i + 1) % LENGTHS.len(), LENGTHS.len() - 1 - i, i));
                let end = LENGTHS[..=i].iter().sum::<usize>() * stride;
                assert_eq!(&data[i * stride..(i + 1) * stride], &original[end - stride..end]);
            }
        }
    }

    #[test]
    fn partial_and_cancelled_requests_never_consume_a_head() {
        let mut cursors: Vec<_> = (0..16)
            .map(|i| Cursor {
                request: i,
                slot: 15 - i,
                pos: 0,
                end: 170,
            })
            .collect();
        let first = Packed::plan(&cursors, 16, 170, 2048, |_| false).unwrap();
        assert_eq!(first.rows, 2048);
        assert_eq!(first.heads().count(), 12);
        assert_eq!((first.segments[12].request, first.segments[12].len), (12, 8));
        for s in first.segments {
            cursors[s.request].pos += s.len;
        }
        let second = Packed::plan(&cursors, 16, 170, 2048, |request| request == 12 || request == 14).unwrap();
        assert_eq!(second.rows, 340);
        assert_eq!(
            second.heads().collect::<Vec<_>>(),
            [
                HeadRow {
                    request: 13,
                    slot: 2,
                    src: 169,
                    dst: 0
                },
                HeadRow {
                    request: 15,
                    slot: 0,
                    src: 339,
                    dst: 1
                },
            ]
        );
        let empty = Packed::plan(&cursors, 16, 170, 2048, |_| true).unwrap();
        assert_eq!(empty.rows, 0);
        assert!(empty.segments.is_empty());
    }

    #[test]
    fn validates_the_entire_wave_before_a_short_slice() {
        let c = Cursor {
            request: 0,
            slot: 63,
            pos: 8,
            end: 9,
        };
        let other = Cursor { request: 1, slot: 0, ..c };
        assert!(Packed::plan(&[c, other], 64, 9, 1, |_| false).is_ok());
        for invalid in [
            Cursor { slot: 64, ..other },
            Cursor { slot: c.slot, ..other },
            Cursor {
                request: c.request,
                ..other
            },
            Cursor { pos: 10, ..other },
            Cursor { end: 10, ..other },
        ] {
            assert!(Packed::plan(&[c, invalid], 64, 9, 1, |_| panic!("invalid wave reached scheduling")).is_err());
        }
        for (slots, ctx, budget) in [
            (0, 9, 1),
            (65, 9, 1),
            (64, 0, 1),
            (64, usize::MAX, 1),
            (64, 9, 0),
            (64, 9, usize::MAX),
        ] {
            assert!(Packed::plan(&[c], slots, ctx, budget, |_| false).is_err());
        }
    }
}
