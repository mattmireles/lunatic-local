//! Zero-VRAM retrieval & edit speculative drafter (`ShadowBurstDrafter`) + Ratio-of-Sums
//! `SpecGovernor` for coding-agent tool calls, multi-hunk edits, and OpenAI `prediction` buffers.
//!
//! Combines three empirically validated techniques:
//! 1. **Intrusive O(1) 3-gram index + Warm Forward Cursor (`fwd_win = 512`, `+16` score bonus)**:
//!    Remembers where the previous accepted burst ended in the source buffer so multi-hunk edits
//!    re-lock onto the very next unchanged line after an edited hunk instead of jumping to distant
//!    duplicate boilerplate (`}`, `return Ok(())`).
//! 2. **JSON-Escaped & Unified-Diff Shadow Views (`SENTINEL = u32::MAX`)**:
//!    Agents read raw files in prompts (`fn foo()\n`) but emit edits inside JSON tool-call strings
//!    (`\"`, `\n`, `\\`) or `+`-prefixed unified diffs. Shadow views let lookup match across format
//!    boundaries while `SENTINEL` prevents any match or continuation from crossing views.
//! 3. **Ratio-of-Sums Live Speculation Governor (`sum(ms) / sum(tokens)`)**:
//!    Prevents speculative slowdown on greenfield prose when no neural drafter is loaded, avoiding
//!    the per-step ratio-averaging bias.

pub const SENTINEL: u32 = u32::MAX;
const N_BUCKETS: usize = 1 << 16; // 65,536 buckets (256 KiB head table)
const BUCKET_MASK: usize = N_BUCKETS - 1;
const FWD_WIN: usize = 512;
const CURSOR_BONUS: usize = 16;
const MAX_CURSOR_AGE: u32 = 512;
const MAX_CHAIN_SCAN: usize = 256;
const MAX_MATCH_LEN: usize = 64;

#[inline]
fn hash3(a: u32, b: u32, c: u32) -> usize {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B1_85EB_CA87);
    h ^= (b as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= (c as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 33;
    (h as usize) & BUCKET_MASK
}

/// Produce a JSON-string-escaped shadow view of `raw` (for `write_file` / `edit` JSON tool arguments).
pub fn json_escape_shadow(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + raw.len() / 8);
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Produce `+`-prefixed and space-prefixed unified-diff shadow views of `raw`.
pub fn diff_shadow_views(raw: &str) -> (String, String) {
    let mut plus = String::with_capacity(raw.len() + 128);
    let mut space = String::with_capacity(raw.len() + 128);
    for (i, line) in raw.split('\n').enumerate() {
        if i > 0 {
            plus.push('\n');
            space.push('\n');
        }
        plus.push('+');
        plus.push_str(line);
        space.push(' ');
        space.push_str(line);
    }
    (plus, space)
}

#[derive(Clone, Debug)]
pub struct BurstProposal {
    pub tokens: Vec<u32>,
    pub match_len: usize,
    pub consistency: f32,
    pub locked_cursor: bool,
    pub from_prediction: bool,
    pub from_prompt: bool,
    source_end_idx: usize,
}

/// Unified intrusive 3-gram index over `[prediction | SENTINEL | shadow_views | SENTINEL | prompt | live_gen]`.
pub struct ShadowBurstDrafter {
    buf: Vec<u32>,
    head: Vec<u32>, // u32::MAX = empty
    prev: Vec<u32>, // intrusive chain pointer per `buf` index
    indexed_up_to: usize,
    pred_end: usize,
    hist_start: usize,
    prompt_end: usize,
    // Warm forward cursor tracking the end index in `buf` of the last accepted burst
    cursor_idx: Option<usize>,
    cursor_age: u32,
}

impl ShadowBurstDrafter {
    pub fn new(
        prompt_tokens: &[u32],
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
    ) -> Self {
        let pred_len = prediction_tokens.map_or(0, |p| p.len());
        let shad_len: usize = shadow_views.iter().map(|v| v.len() + 1).sum();
        let cap = pred_len + shad_len + prompt_tokens.len() + 2048;
        let mut buf = Vec::with_capacity(cap);
        if let Some(pred) = prediction_tokens {
            if !pred.is_empty() {
                buf.extend_from_slice(pred);
                buf.push(SENTINEL);
            }
        }
        let pred_end = buf.len();
        for sv in shadow_views {
            if !sv.is_empty() {
                buf.extend_from_slice(sv);
                buf.push(SENTINEL);
            }
        }
        let hist_start = buf.len();
        buf.extend_from_slice(prompt_tokens);
        let prompt_end = buf.len();

        let mut s = Self {
            buf,
            head: vec![u32::MAX; N_BUCKETS],
            prev: Vec::with_capacity(cap),
            indexed_up_to: 0,
            pred_end,
            hist_start,
            prompt_end,
            cursor_idx: if pred_end > 0 { Some(0) } else { None },
            cursor_age: 0,
        };
        s.index_pending();
        s
    }

    fn index_pending(&mut self) {
        let n = self.buf.len();
        if self.prev.len() < n {
            self.prev.resize(n, u32::MAX);
        }
        // Index every 3-gram `buf[i..i+3]` where none of the 3 tokens (nor `buf[i+3]` continuation) is SENTINEL.
        let end_i = n.saturating_sub(3);
        while self.indexed_up_to < end_i {
            let i = self.indexed_up_to;
            self.indexed_up_to += 1;
            let (a, b, c, nxt) = (self.buf[i], self.buf[i + 1], self.buf[i + 2], self.buf[i + 3]);
            if a == SENTINEL || b == SENTINEL || c == SENTINEL || nxt == SENTINEL {
                continue;
            }
            let h = hash3(a, b, c);
            self.prev[i] = self.head[h];
            self.head[h] = i as u32;
        }
    }

    /// Append newly committed target tokens to live history and advance cursor age.
    pub fn push_committed(&mut self, toks: &[u32]) {
        if toks.is_empty() {
            return;
        }
        self.buf.extend_from_slice(toks);
        self.index_pending();
        if self.cursor_idx.is_some() {
            self.cursor_age = self.cursor_age.saturating_add(toks.len() as u32);
            if self.cursor_age > MAX_CURSOR_AGE {
                self.cursor_idx = None;
            }
        }
    }

    /// Notify drafter how many draft tokens (`accepted_drafts`) were accepted from `proposal`, plus `bonus_tok`.
    pub fn record_outcome(&mut self, proposal: &BurstProposal, accepted_drafts: usize, bonus_tok: u32) {
        self.record(proposal, accepted_drafts, bonus_tok, accepted_drafts);
    }

    /// `record_outcome` where fewer tokens were verified than proposed: the bonus token counts too if the proposal has it.
    /// Otherwise passes with room for 3 drafts could never confirm the 4 tokens that lock the cursor.
    pub fn record_cut_outcome(&mut self, proposal: &BurstProposal, accepted_drafts: usize, bonus_tok: u32) {
        let confirmed = accepted_drafts + usize::from(proposal.tokens.get(accepted_drafts) == Some(&bonus_tok));
        self.record(proposal, accepted_drafts, bonus_tok, confirmed);
    }

    fn record(&mut self, proposal: &BurstProposal, accepted_drafts: usize, bonus_tok: u32, confirmed: usize) {
        let min_lock = if proposal.from_prediction { 3 } else { 4 };
        if confirmed >= min_lock || proposal.locked_cursor {
            // Anti-hijack guard: don't let an unlocked distant duplicate boilerplate match overwrite a fresh prompt cursor!
            if !proposal.locked_cursor {
                if let Some(prev_c) = self.cursor_idx {
                    if prev_c < self.prompt_end
                        && self.cursor_age <= 12
                        && proposal.source_end_idx.abs_diff(prev_c) > 32
                    {
                        return;
                    }
                }
            }
            let next_src = proposal.source_end_idx + accepted_drafts;
            let live_resync_end = self.buf.len().saturating_sub(3);
            let after_bonus = if next_src < self.buf.len()
                && (self.buf[next_src] == bonus_tok
                    || next_src < self.prompt_end
                    || next_src < live_resync_end)
            {
                next_src + 1
            } else {
                next_src
            };
            if after_bonus < self.buf.len() && self.buf[after_bonus] != SENTINEL {
                self.cursor_idx = Some(after_bonus);
                self.cursor_age = 0;
            }
        }
    }

    /// Propose up to `max_draft` continuation tokens given the committed history + `pending` anchor token.
    pub fn propose(&mut self, pending: u32, max_draft: usize) -> Option<BurstProposal> {
        if max_draft == 0 {
            return None;
        }
        let hist_len = self.buf.len().saturating_sub(self.hist_start);
        if hist_len < 2 {
            return None;
        }
        let t_prev2 = self.buf[self.buf.len() - 2];
        let t_prev1 = self.buf[self.buf.len() - 1];
        if t_prev2 == SENTINEL || t_prev1 == SENTINEL || pending == SENTINEL {
            return None;
        }

        let live_end = self.buf.len(); // `buf[hist_start..live_end]` + virtual `pending`

        // 1. O(1) Locked Forward Cursor + Local Post-Edit Resync (`< prompt_end`):
        //    a) Exact O(1) continuation at `cidx` (`distance = 0`) — exact locked cursor
        //    b) Immediate 1-token in-place substitution bridge at `cidx` (`distance = 0`, e.g. `3 -> 5`, `< -> <=`) — fuzzy
        //    c) Local 16-token 3-gram / 2-gram resync past short edits/insertions — fuzzy (merges into DFlash-2 tree, never kills it)
        if let Some(cidx) = self.cursor_idx {
            if cidx >= 3
                && cidx < self.buf.len()
                && self.buf[cidx - 1] == pending
                && self.buf[cidx - 2] == t_prev1
                && self.buf[cidx - 3] == t_prev2
            {
                let toks = self.collect_slice(cidx, max_draft);
                if toks.len() >= 3 {
                    let mlen = self.extend_match_len(cidx - 3, live_end);
                    return Some(BurstProposal {
                        tokens: toks,
                        match_len: mlen,
                        consistency: 1.0,
                        locked_cursor: true,
                        from_prediction: cidx <= self.pred_end,
                        from_prompt: cidx <= self.prompt_end,
                        source_end_idx: cidx,
                    });
                }
            }
            let resync_end = if cidx < self.prompt_end {
                self.prompt_end
            } else {
                self.buf.len().saturating_sub(3)
            };
            if cidx < resync_end {
                // 1b. Immediate 1-token substitution bridge at `distance = 0` (`buf[cidx-3..cidx-1] == [t_prev2, t_prev1]`)!
                if self.cursor_age == 0
                    && cidx >= 3
                    && self.buf[cidx - 2] == t_prev1
                    && self.buf[cidx - 3] == t_prev2
                {
                    let toks = self.collect_slice(cidx, max_draft.min(7));
                    if toks.len() >= 3 {
                        return Some(BurstProposal {
                            tokens: toks,
                            match_len: 3,
                            consistency: 1.0,
                            locked_cursor: false,
                            from_prediction: cidx <= self.pred_end,
                            from_prompt: cidx <= self.prompt_end,
                            source_end_idx: cidx,
                        });
                    }
                }
                // 1c. Local 3-gram resync (`cidx + 1 .. cidx + 16`)
                let max_scan = (cidx + 16).min(resync_end);
                for r in (cidx + 1).max(3)..max_scan {
                    if self.buf[r - 1] == pending
                        && self.buf[r - 2] == t_prev1
                        && self.buf[r - 3] == t_prev2
                    {
                        let toks = self.collect_slice(r, max_draft.min(7));
                        if toks.len() >= 3 {
                            let mlen = self.extend_match_len(r - 3, live_end);
                            return Some(BurstProposal {
                                tokens: toks,
                                match_len: mlen,
                                consistency: 1.0,
                                locked_cursor: false,
                                from_prediction: r <= self.pred_end,
                                from_prompt: r <= self.prompt_end,
                                source_end_idx: r,
                            });
                        }
                        break;
                    }
                    if self.buf[r] == SENTINEL {
                        break;
                    }
                }
                // 1d. Local 2-gram resync (`cidx - 2 .. cidx + 16`) right after a 1..8-token edit/insertion (`cursor_age <= 12`)
                if self.cursor_age <= 12 {
                    let start2 = cidx.saturating_sub(2).max(2);
                    let scan2 = (cidx + 16).min(resync_end);
                    for r in start2..scan2 {
                        if self.buf[r - 1] == pending && self.buf[r - 2] == t_prev1 {
                            let toks = self.collect_slice(r, max_draft.min(7));
                            if toks.len() >= 3 {
                                return Some(BurstProposal {
                                    tokens: toks,
                                    match_len: 3,
                                    consistency: 1.0,
                                    locked_cursor: false,
                                    from_prediction: r <= self.pred_end,
                                    from_prompt: r <= self.prompt_end,
                                    source_end_idx: r,
                                });
                            }
                            break;
                        }
                        if self.buf[r] == SENTINEL {
                            break;
                        }
                    }
                }
            }
        }

        // 2. O(1) Intrusive 3-gram Chain Lookup with Warm Forward Cursor Bonus (`+16` within `FWD_WIN`)
        //    and Empirical Continuation Consistency Tracking!
        self.index_pending();
        let h = hash3(t_prev2, t_prev1, pending);
        let mut cur = self.head[h];
        if cur == u32::MAX {
            return None;
        }

        let mut best_score = 0usize;
        let mut best_raw_match = 0usize;
        let mut best_cont_start = 0usize;
        let mut total_hits = 0usize;
        let mut first_tok_counts: [(u32, u16); 8] = [(SENTINEL, 0); 8];
        let mut scanned = 0usize;

        while cur != u32::MAX && scanned < MAX_CHAIN_SCAN {
            let idx = cur as usize;
            cur = self.prev[idx];
            let cont_start = idx + 3;
            if cont_start >= live_end {
                continue;
            }
            if self.buf[idx] != t_prev2 || self.buf[idx + 1] != t_prev1 || self.buf[idx + 2] != pending {
                continue;
            }
            let first_c = self.buf[cont_start];
            if first_c == SENTINEL {
                continue;
            }
            scanned += 1;
            total_hits += 1;
            for slot in &mut first_tok_counts {
                if slot.0 == first_c {
                    slot.1 += 1;
                    break;
                } else if slot.1 == 0 {
                    *slot = (first_c, 1);
                    break;
                }
            }

            // Extend backward beyond the 3-gram up to `MAX_MATCH_LEN` (64) tokens (stopping at `SENTINEL` or `hist_start`)
            let mlen = self.extend_match_len(idx, live_end);

            let mut eff_score = mlen;
            if cont_start <= self.pred_end {
                eff_score += 4; // Prefer explicit OpenAI `prediction` buffer over general history
            }
            if let Some(cidx) = self.cursor_idx {
                if cont_start >= cidx && cont_start <= cidx + FWD_WIN {
                    let dist = cont_start - cidx;
                    eff_score += CURSOR_BONUS + (FWD_WIN - dist) / 32;
                }
            }

            let better = if eff_score != best_score {
                eff_score > best_score
            } else if self.cursor_idx.is_some() && best_cont_start > 0 {
                cont_start < best_cont_start
            } else {
                false
            };
            if better {
                best_score = eff_score;
                best_raw_match = mlen;
                best_cont_start = cont_start;
            }
        }

        if total_hits == 0 || best_raw_match < 3 {
            return None;
        }
        let best_first = self.buf[best_cont_start];
        let agree_hits = first_tok_counts
            .iter()
            .find(|&&(t, _)| t == best_first)
            .map_or(1u16, |&(_, c)| c) as f32;
        let consistency = agree_hits / (total_hits as f32);

        let from_pred = best_cont_start <= self.pred_end;
        let in_cursor_win = self
            .cursor_idx
            .is_some_and(|c| best_cont_start >= c && best_cont_start <= c + FWD_WIN);

        // Reject ambiguous 3-grams whose historical occurrences disagree (`consistency < 0.75`),
        // while allowing unambiguous unique (`1/1 = 1.0`) or consistent (`>= 75%`) 3-gram matches!
        if best_raw_match == 3 && !in_cursor_win && !from_pred && consistency < 0.75 {
            return None;
        }
        if best_raw_match <= 4 && !in_cursor_win && consistency < 0.50 {
            return None;
        }

        let cap = if best_raw_match >= 6 || in_cursor_win || from_pred || consistency >= 0.85 {
            max_draft
        } else {
            max_draft.min(7)
        };
        let toks = self.collect_slice(best_cont_start, cap);
        if toks.is_empty() {
            return None;
        }
        Some(BurstProposal {
            tokens: toks,
            match_len: best_raw_match,
            consistency,
            locked_cursor: in_cursor_win && best_raw_match >= 4,
            from_prediction: from_pred,
            from_prompt: best_cont_start <= self.prompt_end,
            source_end_idx: best_cont_start,
        })
    }

    /// Extend an exact 3-gram match starting at `idx` (`buf[idx..idx+3] == [t_prev2, t_prev1, pending]`)
    /// backward up to [`MAX_MATCH_LEN`] (64) tokens, stopping at `SENTINEL` or `hist_start`.
    fn extend_match_len(&self, idx: usize, live_end: usize) -> usize {
        let mut mlen = 3usize;
        while mlen < MAX_MATCH_LEN {
            let back = mlen - 2; // 1 -> compares idx-1 vs live_end-3
            if idx < back || live_end < self.hist_start + 2 + back {
                break;
            }
            let src_tok = self.buf[idx - back];
            let qry_tok = self.buf[live_end - 2 - back];
            if src_tok == SENTINEL || src_tok != qry_tok {
                break;
            }
            mlen += 1;
        }
        mlen
    }

    fn collect_slice(&self, start: usize, max_len: usize) -> Vec<u32> {
        let end = (start + max_len).min(self.buf.len());
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for &t in &self.buf[start..end] {
            if t == SENTINEL {
                break;
            }
            out.push(t);
        }
        out
    }
}

/// Ratio-of-Sums live speculation governor (`sum(ms) / sum(tokens)` over a 16-step decaying window).
/// Used when running zero-draft `ShadowBurstDrafter` without a neural drafter (`DFlash`) so greenfield
/// generation automatically stays on `RecordedCmd` `M=1` when lookup misses or fails to pay off.
pub struct SpecGovernor {
    spec_ms_sum: f64,
    spec_tok_sum: f64,
    spec_steps: u32,
    plain_ms_ewma: f64,
    plain_samples: u32,
    paused: bool,
    plain_since_pause: u32,
    probe_interval: u32,
    probe_left: u32,
}

impl Default for SpecGovernor {
    fn default() -> Self {
        Self::new()
    }
}

impl SpecGovernor {
    pub fn new() -> Self {
        Self {
            spec_ms_sum: 0.0,
            spec_tok_sum: 0.0,
            spec_steps: 0,
            plain_ms_ewma: 0.0,
            plain_samples: 0,
            paused: false,
            plain_since_pause: 0,
            probe_interval: 32,
            probe_left: 0,
        }
    }

    /// Reset per-request backoff so every new request starts eligible for burst speculation.
    pub fn reset_for_request(&mut self) {
        self.paused = false;
        self.plain_since_pause = 0;
        self.probe_interval = 32;
        self.probe_left = 0;
        self.spec_ms_sum = 0.0;
        self.spec_tok_sum = 0.0;
        self.spec_steps = 0;
    }

    /// Whether to run a speculative verify step for `proposal` (high-confidence `locked_cursor` / `from_prediction`
    /// / `match_len >= 8` always bypass pause!).
    pub fn allow_spec(&mut self, proposal: &BurstProposal) -> bool {
        if proposal.locked_cursor || proposal.from_prediction || proposal.match_len >= 8 {
            return true;
        }
        if !self.paused {
            return true;
        }
        if self.probe_left > 0 {
            return true;
        }
        if self.plain_since_pause >= self.probe_interval {
            self.plain_since_pause = 0;
            self.probe_left = 3;
            self.spec_ms_sum = 0.0;
            self.spec_tok_sum = 0.0;
            return true;
        }
        false
    }

    /// Whether to run a neural speculative step (DFlash-2 / MTP).
    /// When acceptance is healthy (`>= 2.2` produced tokens/step), stays active with zero
    /// calibration overhead; when acceptance drops and `plain_samples < 2`, takes 2 plain
    /// `M=1` steps to measure `plain_ms_ewma` so the governor can pause losing speculation
    /// and periodically probe to re-engage once acceptance recovers.
    pub fn allow_neural_spec(&mut self) -> bool {
        if !self.paused {
            if self.plain_samples < 2
                && self.spec_steps >= 4
                && (self.spec_tok_sum / (self.spec_steps as f64)) < 2.2
            {
                return false;
            }
            return true;
        }
        if self.probe_left > 0 {
            return true;
        }
        if self.plain_since_pause >= self.probe_interval {
            self.plain_since_pause = 0;
            self.probe_left = 3;
            self.spec_ms_sum = 0.0;
            self.spec_tok_sum = 0.0;
            return true;
        }
        false
    }

    pub fn record_plain_step(&mut self, step_ms: f64) {
        if self.plain_samples == 0 {
            self.plain_ms_ewma = step_ms;
        } else if step_ms < self.plain_ms_ewma * 4.0 {
            self.plain_ms_ewma = 0.88 * self.plain_ms_ewma + 0.12 * step_ms;
        }
        self.plain_samples = self.plain_samples.saturating_add(1);
        if self.paused {
            self.plain_since_pause = self.plain_since_pause.saturating_add(1);
        }
    }

    pub fn record_spec_step(&mut self, step_ms: f64, produced_tokens: usize) {
        let decay = 15.0 / 16.0;
        self.spec_ms_sum = self.spec_ms_sum * decay + step_ms;
        self.spec_tok_sum = self.spec_tok_sum * decay + (produced_tokens.max(1) as f64);
        self.spec_steps = self.spec_steps.saturating_add(1);

        if self.paused && self.probe_left > 0 {
            self.probe_left -= 1;
            let spec_mpt = self.spec_ms_sum / self.spec_tok_sum.max(1.0);
            if self.plain_samples > 0 && spec_mpt <= self.plain_ms_ewma * 0.97 {
                self.paused = false;
                self.probe_interval = 32;
                self.probe_left = 0;
            } else if self.probe_left == 0 {
                self.probe_interval = (self.probe_interval * 2).min(256);
            }
            return;
        }

        if self.spec_steps >= 6 && self.plain_samples >= 2 {
            let spec_mpt = self.spec_ms_sum / self.spec_tok_sum.max(1.0);
            if spec_mpt > self.plain_ms_ewma * 1.05 {
                self.paused = true;
                self.plain_since_pause = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Passes with room for 3 drafts lock the cursor on a long copy as wider ones do, though none confirms 4 drafts.
    #[test]
    fn a_long_copy_locks_the_cursor_at_any_width() {
        for rows in [4usize, 8] {
            let doc: Vec<u32> = (100..400).collect();
            let mut drafter = ShadowBurstDrafter::new(&[&doc[..], &[7, 8, 9]].concat(), None, &[]);
            let mut at = 3;
            drafter.push_committed(&doc[..at]);
            let mut locked = 0;
            for _ in 0..20 {
                let p = drafter.propose(doc[at], 7).expect("a match");
                locked += usize::from(p.locked_cursor);
                let n = (rows - 1).min(p.tokens.len());
                assert_eq!(p.tokens[..n], doc[at + 1..at + 1 + n]);
                drafter.push_committed(&doc[at..at + 1 + n]);
                drafter.record_cut_outcome(&p, n, doc[at + 1 + n]);
                at += 1 + n;
            }
            assert_eq!(locked, 19, "{rows} rows: all but the first proposal come from the cursor");
        }
    }

    #[test]
    fn warm_forward_cursor_relocks_after_edit_hunk_over_distant_boilerplate() {
        // File has two functions sharing the 3-gram `[10, 11, 12]` (`let res =`),
        // followed by `[20, 21, 22, 23, 24]` in fn1 and `[90, 91, 92, 93, 94]` in fn2 (later in file -> newer in hash chain!).
        let orig_file = vec![
            1, 2, 3, 4, 5, 6, 7, // fn1 header (accepted burst 1!)
            8, 9, // old hunk in fn1
            10, 11, 12, 20, 21, 22, 23, 24, // unchanged post-hunk line in fn1!
            50, 51, 52, // fn2 header (400 tokens away conceptually, still newer in index)
            10, 11, 12, 90, 91, 92, 93, 94, // duplicate `let res =` in fn2!
        ];
        let mut drafter = ShadowBurstDrafter::new(&orig_file, None, &[]);
        // Start generating fn1: `[1, 2, 3]` -> proposes `[4, 5, 6, 7, ...]`
        drafter.push_committed(&[1, 2]);
        let p1 = drafter.propose(3, 8).expect("initial fn1 burst");
        assert_eq!(&p1.tokens[..4], &[4, 5, 6, 7]);
        // Model accepts 4 tokens `[4, 5, 6, 7]` and edits `8, 9` -> `88, 99`, then emits `10, 11, 12`!
        drafter.record_outcome(&p1, 4, 88);
        drafter.push_committed(&[3, 4, 5, 6, 7, 88, 99, 10, 11]);

        // Without warm forward cursor, newest-first chain would pick fn2's `[90, 91, 92, ...]`.
        // With warm forward cursor (`cidx` right near `8`), fn1's `[20, 21, 22, 23, 24]` gets +16 bonus and wins!
        let p2 = drafter.propose(12, 5).expect("re-locked post-hunk burst");
        assert_eq!(p2.tokens, vec![20, 21, 22, 23, 24]);
    }

    #[test]
    fn shadow_views_and_sentinel_never_cross_boundaries() {
        let escaped = json_escape_shadow("fn main() {\n    println!(\"hi\");\n}");
        assert!(escaped.contains("\\n"));
        assert!(escaped.contains("\\\"hi\\\""));

        let shadow1 = vec![100, 101, 102, 103, 104];
        let shadow2 = vec![200, 201, 202];
        let prompt = vec![1, 2, 100, 101];
        let mut drafter = ShadowBurstDrafter::new(&prompt, None, &[shadow1, shadow2]);
        let prop = drafter.propose(102, 10).expect("shadow view hit");
        // Must stop cleanly at SENTINEL after `104`, never bleeding into `shadow2` (`200..`)!
        assert_eq!(prop.tokens, vec![103, 104]);
    }

    #[test]
    fn ratio_of_sums_governor_pauses_on_bad_spec_and_keeps_good_spec() {
        let dummy = BurstProposal {
            tokens: vec![1, 2, 3],
            match_len: 4,
            consistency: 0.8,
            locked_cursor: false,
            from_prediction: false,
            from_prompt: false,
            source_end_idx: 0,
        };
        let mut gov = SpecGovernor::new();
        gov.record_plain_step(25.0);
        gov.record_plain_step(25.0);
        // Winning spec steps (50 ms producing 5 tokens = 10 ms/tok < 25 ms/tok) stay unpaused:
        for _ in 0..8 {
            assert!(gov.allow_spec(&dummy));
            gov.record_spec_step(50.0, 5);
        }
        assert!(gov.allow_spec(&dummy));

        // Losing spec steps (45 ms producing 1 token = 45 ms/tok > 25 * 1.05) pause after window tips:
        let mut gov_bad = SpecGovernor::new();
        gov_bad.record_plain_step(25.0);
        gov_bad.record_plain_step(25.0);
        for _ in 0..8 {
            gov_bad.record_spec_step(45.0, 1);
        }
        assert!(!gov_bad.allow_spec(&dummy));
    }

    #[test]
    fn neural_spec_governor_calibrates_and_pauses_only_when_losing() {
        // High-acceptance DFlash-2 (>= 2.2 produced tok/step) never interrupts for plain calibration:
        let mut gov_good = SpecGovernor::new();
        for _ in 0..10 {
            assert!(gov_good.allow_neural_spec());
            gov_good.record_spec_step(30.0, 3);
        }
        assert!(gov_good.allow_neural_spec());

        // Low-acceptance DFlash-2 (e.g. T=1.0 thinking: 40 ms for 1.25 tok = 32 ms/tok vs 18 ms plain)
        // triggers 2 plain M=1 calibration steps after 4 losing steps, then pauses and probes later:
        let mut gov_bad = SpecGovernor::new();
        for _ in 0..4 {
            assert!(gov_bad.allow_neural_spec());
            gov_bad.record_spec_step(40.0, 1);
        }
        // Calibration: 2 plain M=1 steps
        assert!(!gov_bad.allow_neural_spec());
        gov_bad.record_plain_step(18.0);
        assert!(!gov_bad.allow_neural_spec());
        gov_bad.record_plain_step(18.0);
        // 2 more spec steps reach spec_steps >= 6 and trip pause
        assert!(gov_bad.allow_neural_spec());
        gov_bad.record_spec_step(40.0, 1);
        assert!(gov_bad.allow_neural_spec());
        gov_bad.record_spec_step(40.0, 1);
        assert!(!gov_bad.allow_neural_spec());

        // After 32 plain steps, governor probes and unpauses if acceptance recovers (25 ms / 3 tok):
        for _ in 0..32 {
            assert!(!gov_bad.allow_neural_spec());
            gov_bad.record_plain_step(18.0);
        }
        for _ in 0..3 {
            assert!(gov_bad.allow_neural_spec());
            gov_bad.record_spec_step(25.0, 3);
        }
        assert!(gov_bad.allow_neural_spec());
    }

    #[test]
    fn fuzzy_resync_and_sub_bridge_do_not_lock_cursor() {
        // Prompt: [1..20]
        let prompt: Vec<u32> = (1..=30).collect();
        // 1b: 1-token substitution at cidx (`[1, 2, 3]` -> lock cursor at index 7 (tok 8) after accepting 4,5,6,7,
        // then emit `999` instead of `8`? No: push 1..7, record_outcome advances cursor to 8 (`buf[7] = 8`),
        // then pending = 999 while prev2=6, prev1=7 matches buf[cidx-3..cidx-1] = [5,6] -> let's align cleanly!)
        let mut drafter = ShadowBurstDrafter::new(&prompt, None, &[]);
        drafter.push_committed(&[1, 2]);
        let p0 = drafter.propose(3, 8).expect("initial match");
        assert_eq!(&p0.tokens[..4], &[4, 5, 6, 7]);
        // Accepted 4 drafts [4,5,6,7], bonus_tok = 999 (diverged from 8!).
        // `next_src = 3 + 4 = 7`, `after_bonus = 8` (since `next_src < prompt_end`).
        // `buf` has [..., 3, 4, 5, 6, 7], so `t_prev2 = 6`, `t_prev1 = 7`, `cidx = 8` (`buf[5]=6, buf[6]=7, buf[7]=8`).
        drafter.push_committed(&[3, 4, 5, 6, 7]);
        drafter.record_outcome(&p0, 4, 999);
        // 1b: pending = 999 (`buf[cidx-1] = 8 != 999`, `buf[cidx-2] = 7`, `buf[cidx-3] = 6`, `cursor_age == 0`)!
        let p_bridge = drafter.propose(999, 8).expect("1b substitution bridge");
        assert_eq!(&p_bridge.tokens[..3], &[9, 10, 11]);
        assert!(!p_bridge.locked_cursor, "1b fuzzy 1-token bridge must not set locked_cursor");

        // 1c: local 3-gram resync (`cidx + 1 .. cidx + 16`): skip ahead to [11, 12, 13]
        drafter.push_committed(&[999, 11, 12]);
        let p_resync3 = drafter.propose(13, 8).expect("1c local 3-gram resync");
        assert_eq!(&p_resync3.tokens[..3], &[14, 15, 16]);
        assert!(!p_resync3.locked_cursor, "1c local 3-gram resync must not set locked_cursor");

        // 1d: local 2-gram resync (`[998, 12, 13]` where 11 was edited so 3-gram misses, 2-gram [12, 13] hits!)
        let mut drafter2 = ShadowBurstDrafter::new(&prompt, None, &[]);
        drafter2.push_committed(&[1, 2]);
        let p0b = drafter2.propose(3, 8).expect("initial match");
        drafter2.push_committed(&[3, 4, 5, 6, 7]);
        drafter2.record_outcome(&p0b, 4, 998);
        drafter2.push_committed(&[998, 12]);
        let p_resync2 = drafter2.propose(13, 8).expect("1d local 2-gram resync");
        assert_eq!(&p_resync2.tokens[..3], &[14, 15, 16]);
        assert!(!p_resync2.locked_cursor, "1d local 2-gram resync must not set locked_cursor");
    }

    #[test]
    fn long_copy_reaches_match_len_64_and_deep_chain_scan() {
        // 100 unique tokens in prompt: after committing 64 tokens, both Section 2 and Section 1a report match_len == 64.
        let doc: Vec<u32> = (1000..1100).collect();
        let mut drafter = ShadowBurstDrafter::new(&doc, None, &[]);
        drafter.push_committed(&doc[..63]);
        let p_hash = drafter.propose(doc[63], 15).expect("hash lookup at len 64");
        assert_eq!(p_hash.match_len, 64, "Section 2 must extend match_len up to 64, got {}", p_hash.match_len);
        assert_eq!(&p_hash.tokens[..4], &doc[64..68]);

        // Lock cursor via record_outcome and verify Section 1a also reports match_len == 64 (not hardcoded 16!).
        drafter.push_committed(&doc[63..68]);
        drafter.record_outcome(&p_hash, 4, doc[68]);
        let p_locked = drafter.propose(doc[68], 15).expect("locked cursor at len 64+");
        assert!(p_locked.locked_cursor);
        assert_eq!(p_locked.match_len, 64, "Section 1a must extend match_len up to 64, got {}", p_locked.match_len);

        // Deep chain scan: 100 duplicate occurrences of 3-gram [10, 11, 12] after an older 12-token match!
        let mut prompt = Vec::new();
        prompt.extend(500..509); // 9 prefix tokens
        prompt.extend([10, 11, 12, 777, 778, 779, 780]); // 12-token match ending at 12, followed by 777..
        for i in 0..100u32 {
            prompt.extend([2000 + i, 10, 11, 12, 3000 + i]);
        }
        let mut drafter_deep = ShadowBurstDrafter::new(&prompt, None, &[]);
        let mut query: Vec<u32> = (500..509).collect();
        query.extend([10, 11]);
        drafter_deep.push_committed(&query);
        let p_deep = drafter_deep.propose(12, 4).expect("deep chain scan past 64");
        assert_eq!(p_deep.tokens, vec![777, 778, 779, 780]);
        assert_eq!(p_deep.match_len, 12);
    }
}
