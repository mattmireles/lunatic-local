//! Wave-local Qwen35 prefill scheduling and byte addresses. No device state.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fork {
    /// Request index, independent of the physical slot number.
    pub source: usize,
    pub rows: usize,
}

/// Each source is the earliest unclaimed cold row in input order. Among its
/// possible cuts choose the one that skips the most token evaluations. Leave
/// at least one row per request for the ordinary final head and sampler.
pub(crate) fn plan<T>(
    reqs: &[(usize, &[u32], T)],
    slots: usize,
    ctx: usize,
    min: usize,
    eligible: impl Fn(usize) -> bool,
) -> Vec<Option<Fork>> {
    // A repeated slot may depend on the preceding prompt's completed snapshot.
    // Preserve the original serial ordering and validation in that case.
    if reqs.len() > slots
        || reqs.iter().enumerate().any(|(i, (slot, ids, _))| {
            *slot >= slots || ids.is_empty() || ids.len() > ctx || reqs[..i].iter().any(|r| r.0 == *slot)
        })
    {
        return Vec::new();
    }
    let cold: Vec<_> = (0..reqs.len()).map(eligible).collect();
    let mut forks = vec![None; reqs.len()];
    let mut matches = Vec::with_capacity(reqs.len());
    for (source, &(_, ids, _)) in reqs.iter().enumerate() {
        if !cold[source] || forks[source].is_some() || ids.len() <= min {
            continue;
        }
        matches.clear();
        for j in source + 1..reqs.len() {
            if !cold[j] || forks[j].is_some() {
                continue;
            }
            let other = reqs[j].1;
            let n = ids.len().min(other.len()) - 1;
            if n < min || ids[..min] != other[..min] {
                continue;
            }
            let common = min
                + ids[min..n]
                    .iter()
                    .zip(&other[min..n])
                    .take_while(|(x, y)| x == y)
                    .count();
            matches.push((common, j));
        }
        matches.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        if let Some((last, &(rows, _))) = matches.iter().enumerate().max_by_key(|(i, (n, _))| (i + 1) * n) {
            let fork = Some(Fork { source, rows });
            forks[source] = fork;
            for &(_, child) in &matches[..=last] {
                forks[child] = fork;
            }
        }
    }
    forks
}

/// All addresses and strides here are bytes. KV is [slot, layer, context, K/V].
/// Only the initialized prefix of each layer may be read or overwritten.
pub(crate) struct Layout {
    pub kv: u64,
    pub layers: usize,
    pub ctx: usize,
    pub token_bytes: usize,
    pub conv: u64,
    pub conv_bytes: usize,
    pub gdn: u64,
    pub gdn_bytes: usize,
}

impl Layout {
    /// (destination, source, length) in stream submission order.
    pub fn copies(&self, src: usize, dst: usize, rows: usize) -> impl Iterator<Item = (u64, u64, usize)> + '_ {
        debug_assert_ne!(src, dst);
        debug_assert!(rows < self.ctx);
        let range = move |base, stride: usize, len| (base + (dst * stride) as u64, base + (src * stride) as u64, len);
        let layer_bytes = self.ctx * self.token_bytes;
        let kv = (0..self.layers).map(move |i| {
            range(
                self.kv + (i * layer_bytes) as u64,
                self.layers * layer_bytes,
                rows * self.token_bytes,
            )
        });
        kv.chain([
            range(self.conv, self.conv_bytes, self.conv_bytes),
            range(self.gdn, self.gdn_bytes, self.gdn_bytes),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_shared_prefix_for_sixteen_requests() {
        let prompts: Vec<Vec<_>> = (0..16)
            .map(|i| {
                let mut v = vec![1; 2048];
                v.extend([i; 128]);
                v
            })
            .collect();
        let reqs: Vec<_> = prompts
            .iter()
            .enumerate()
            .map(|(i, ids)| (15 - i, ids.as_slice(), ()))
            .collect();
        let forks = plan(&reqs, 16, 32768, 16, |_| true);
        assert_eq!(forks, vec![Some(Fork { source: 0, rows: 2048 }); 16]);
        let mut launched = 0;
        for (i, (_, ids, _)) in reqs.iter().enumerate() {
            let f = forks[i].unwrap();
            launched += ids.len() - if f.source == i { 0 } else { f.rows };
        }
        assert_eq!(launched, 4096);
    }

    #[test]
    fn cold_groups_do_not_claim_ineligible_or_unrelated_slots() {
        let a = [1; 79];
        let b = [2; 64];
        let reqs = [
            (4, &a[..], ()),
            (7, &a[..], ()),
            (5, &b[..], ()),
            (1, &a[..34], ()),
            (3, &a[..], ()),
            (0, &b[..], ()),
            (2, &a[..16], ()),
            (6, &[3; 44][..], ()),
        ];
        let forks = plan(&reqs, 8, 79, 16, |i| i != 0);
        let fa = Some(Fork { source: 1, rows: 78 });
        let fb = Some(Fork { source: 2, rows: 63 });
        assert_eq!(forks, [None, fa, fb, None, fa, fb, None, None]);
    }

    #[test]
    fn exact_unaligned_cut_preserves_all_tails() {
        let prompts: Vec<_> = [1, 2, 3, 4, 5, 16, 17, 31, 32, 33]
            .into_iter()
            .enumerate()
            .map(|(i, n)| [vec![6u32; 29], vec![i as u32; n]].concat())
            .collect();
        let reqs: Vec<_> = prompts
            .iter()
            .enumerate()
            .map(|(i, ids)| (i, ids.as_slice(), ()))
            .collect();
        let fork = Some(Fork { source: 0, rows: 29 });
        assert_eq!(plan(&reqs, 10, 62, 16, |_| true), [fork; 10]);
        // Identical first 16 and last 28 tokens do not mask a mismatch at 17.
        let mut other = prompts[9].clone();
        other[17] ^= 1;
        assert_eq!(
            plan(&[(0, &prompts[9], ()), (1, &other, ())], 2, 62, 16, |_| true),
            [Some(Fork { source: 0, rows: 17 }); 2]
        );
    }

    #[test]
    fn malformed_or_repeated_slots_fall_back_before_mutation() {
        let ids = &[3; 18][..];
        for reqs in [
            [(0, ids, ()), (0, ids, ())],
            [(2, ids, ()), (0, ids, ())],
            [(0, ids, ()), (1, &[], ())],
            [(0, ids, ()), (1, &[0; 19][..], ())],
        ] {
            assert!(plan(&reqs, 2, 18, 16, |_| true).is_empty());
        }
    }

    #[test]
    fn fork_copies_only_valid_bytes_and_leaves_source_private() {
        for (token_bytes, gdn_bytes) in [(68 * 8, 32), (128 * 8, 64)] {
            let kv_layer = 32 * token_bytes;
            let conv = 3 * 2 * kv_layer;
            let gdn = conv + 3 * 12;
            let layout = Layout {
                kv: 0,
                layers: 2,
                ctx: 32,
                token_bytes,
                conv: conv as u64,
                conv_bytes: 12,
                gdn: gdn as u64,
                gdn_bytes,
            };
            let original: Vec<_> = (0..gdn + 3 * gdn_bytes).map(|n| (n % 251) as u8).collect();
            let mut got = original.clone();
            let mut want = original.clone();
            for (dst, src, bytes) in layout.copies(2, 0, 17) {
                got.copy_within(src as usize..src as usize + bytes, dst as usize);
            }
            for (base, stride, len) in [
                (0, 2 * kv_layer, 17 * token_bytes),
                (kv_layer, 2 * kv_layer, 17 * token_bytes),
                (conv, 12, 12),
                (gdn, gdn_bytes, gdn_bytes),
            ] {
                let from = base + 2 * stride;
                want[base..base + len].copy_from_slice(&original[from..from + len]);
            }
            assert_eq!(got, want);
        }
    }
}
