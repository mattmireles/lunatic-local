//! Measures how far batched (speculative verify, prefill) evaluation drifts from plain M=1 decode on Qwen4.
//!
//! Text comparison cannot answer that: one near-tie flip changes every later token. Here every path is fed the same
//! fixed tokens (teacher forcing) from the same start state, and the full logits are compared position by position.
//!
//! ```text
//! qwen4_divergence --model M.gguf --ctx 4096 --json base.json          # save a baseline
//! qwen4_divergence --model M.gguf --ctx 4096 --baseline base.json      # exit 1 when a path got worse
//! ```

use anyhow::{bail, ensure, Context, Result};
use model::qwen4_dflash2_gpu::Df2DraftTree;
use model::qwen4_gpu::Qwen4Gpu;
use serde_json::{json, Value};
use std::path::PathBuf;
use vk::Gpu;

/// Tokens scored in each short case and in the long one. Divisible by every plausible verify width.
const SCORED: usize = 128;
const SCORED_LONG: usize = 64;
/// The rejected-draft passes cover this many positions per case; they need up to `m` times as many rounds.
const SCORED_REJECT: usize = 32;
/// Unscored prefix of the long case. Decode switches from dense to sparse attention at 2048 tokens.
const LONG_PREFIX: usize = 2064;
const WIDE: usize = 32;
const TOP: usize = 20;
/// Saved per position, so a later run can tell whether the M=1 reference itself moved.
const REF_TOP: usize = 5;

const CODE: &str = r#"use std::collections::HashMap;

/// A fixed-capacity cache that evicts the least recently used entry.
pub struct LruCache<V> {
    capacity: usize,
    clock: u64,
    entries: HashMap<String, (u64, V)>,
}

impl<V: Clone> LruCache<V> {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "capacity must be positive");
        Self { capacity, clock: 0, entries: HashMap::with_capacity(capacity) }
    }

    pub fn get(&mut self, key: &str) -> Option<V> {
        self.clock += 1;
        let now = self.clock;
        self.entries.get_mut(key).map(|(used, value)| {
            *used = now;
            value.clone()
        })
    }

    pub fn put(&mut self, key: String, value: V) {
        self.clock += 1;
        if self.entries.len() >= self.capacity && !self.entries.contains_key(&key) {
            let oldest = self.entries.iter().min_by_key(|(_, (used, _))| *used).map(|(k, _)| k.clone());
            if let Some(oldest) = oldest {
                self.entries.remove(&oldest);
            }
        }
        self.entries.insert(key, (self.clock, value));
    }
}
"#;

const PROSE: &str = "The lighthouse at Carrow Point had been dark for eleven years when the letter arrived. Marta read \
it twice at the kitchen table, then once more by the window, as if better light might change what it said. The county \
wanted the lamp lit again before winter, and they wanted her to do it, because her father had been the last keeper and \
nobody else living knew how the old mechanism worked. She did not know either, not really. What she remembered was the \
smell of oil, the slow tick of the clockwork that turned the lens, and her father counting under his breath on the \
stairs. Still, she packed a bag that evening. The road along the cliff had washed out in two places, so she walked the \
final mile with a lantern in one hand and the iron key in the other. By the time she reached the door the wind had \
come round to the north, and the sea below was throwing itself against the rocks with a sound like distant artillery. \
The lock turned on the first try. Inside, everything was exactly as he had left it: the logbook open on the desk, a \
pencil in the fold, and beside it a cup with a brown ring dried into the bottom.";

const THINKING: &str = "<think>\nThe first train has a head start of 30 minutes. At 200 km/h it covers 100 km in that \
time, so at 14:40 the distance between the two trains is 320 - 100 = 220 km.\n\nAfter 14:40 they approach each other \
at 200 + 160 = 360 km/h. The time to close 220 km is 220 / 360 hours = 0.6111 hours, which is about 36.7 minutes.\n\n\
So they pass at about 15:16 or 15:17. Let me check: the first train travels for 66.7 minutes at 200 km/h, which is \
222.2 km. The second travels 36.7 minutes at 160 km/h, which is 97.8 km. The sum is 320 km, so it is right.\n</think>\n\n\
They pass each other at about **15:17**, roughly 222 km from Lyon.";

const REVIEW: &str = "The user wants a short summary of the Apache License, Version 2.0. The main points are the \
copyright license, the patent license, the conditions for redistribution, and the disclaimer of warranty.\n</think>\n\n\
The Apache License 2.0 lets you use, modify and distribute the work, in source or binary form, as long as you include \
a copy of the license and keep the existing copyright, patent and attribution notices.";

struct Case {
    name: &'static str,
    /// The prompt, decoded one token at a time once; every path starts from that state. Not scored.
    prefix: Vec<u32>,
    /// A fixed answer. It is scored rather than the prompt because answers are what batched verify runs on, and the
    /// model's predictions inside a user turn are close to arbitrary.
    scored: Vec<u32>,
}

fn build_cases(tok: &tokenizer::Tokenizer) -> Result<Vec<Case>> {
    let enc = |s: &str| tok.tokenize_protocol_segment(s);
    let turn = |user: &str| format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n");
    let answer = |name: &str, text: &str, n: usize| -> Result<Vec<u32>> {
        let mut ids = enc(text)?;
        ensure!(ids.len() >= n, "{name}: only {} tokens, need {n}", ids.len());
        ids.truncate(n);
        Ok(ids)
    };
    let quiet = "<think>\n\n</think>\n\n";
    let code = format!("```rust\n{CODE}```\n");
    // The document is cut so that the whole prefix has exactly LONG_PREFIX tokens.
    let tail = enc("\n\nSummarize this license.<|im_end|>\n<|im_start|>assistant\n<think>\n")?;
    let mut long = enc(&format!("<|im_start|>user\n{}", include_str!("../../../../LICENSE")))?;
    ensure!(long.len() + tail.len() >= LONG_PREFIX, "long: the document has only {} tokens", long.len());
    long.truncate(LONG_PREFIX - tail.len());
    long.extend(tail);
    Ok(vec![
        Case {
            name: "code",
            prefix: enc(&(turn("Write a small LRU cache in Rust with `new`, `get` and `put`. Code only.") + quiet))?,
            scored: answer("code", &code, SCORED)?,
        },
        Case {
            name: "prose",
            prefix: enc(&(turn("Write the opening of a short story about a woman who returns to her father's lighthouse.") + quiet))?,
            scored: answer("prose", PROSE, SCORED)?,
        },
        Case {
            name: "thinking",
            prefix: enc(&turn(
                "A train leaves Lyon at 14:10 and travels 320 km to Paris at an average of 200 km/h. A second train \
                 leaves Paris for Lyon at 14:40 at 160 km/h on the parallel track. When do they pass each other?",
            ))?,
            scored: answer("thinking", THINKING, SCORED)?,
        },
        Case { name: "long", prefix: long, scored: answer("long", REVIEW, SCORED_LONG)? },
    ])
}

#[derive(Clone)]
struct Flip {
    case: String,
    pos: usize,
    ref_tok: u32,
    cand_tok: u32,
    margin: f32,
}

struct RowStat {
    mean_all: f64,
    max_all: f64,
    mean_top: f64,
    max_top: f64,
    kl: f64,
    /// Candidate minus reference negative log-likelihood of the token that follows, where there is one.
    d_nll: Option<f64>,
    /// `(reference top-1, candidate top-1, reference top1 - top2 margin)`
    flip: Option<(u32, u32, f32)>,
}

/// Indices of the `k` largest logits, best first; the lower id wins ties, as in the GPU argmax.
fn top_ids(row: &[f32], k: usize) -> Vec<u32> {
    let cmp = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b));
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    if k < ids.len() {
        ids.select_nth_unstable_by(k, cmp);
        ids.truncate(k);
    }
    ids.sort_unstable_by(cmp);
    ids
}

fn lse(row: &[f32]) -> f64 {
    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln()
}

fn compare_row(r: &[f32], c: &[f32], next: Option<u32>) -> Result<RowStat> {
    ensure!(r.iter().chain(c).all(|v| v.is_finite()), "non-finite logit");
    let (lr, lc) = (lse(r), lse(c));
    let (mut sum, mut max, mut kl) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in r.iter().zip(c) {
        let d = a as f64 - b as f64;
        sum += d.abs();
        max = max.max(d.abs());
        // KL = sum p (log p - log q), where log p - log q = d - lr + lc.
        kl += (a as f64 - lr).exp() * (d - lr + lc);
    }
    let top = top_ids(r, TOP);
    let td = || top.iter().map(|&i| (r[i as usize] as f64 - c[i as usize] as f64).abs());
    let cand = top_ids(c, 1)[0];
    Ok(RowStat {
        mean_all: sum / r.len() as f64,
        max_all: max,
        mean_top: td().sum::<f64>() / top.len() as f64,
        max_top: td().fold(0.0, f64::max),
        kl: kl.max(0.0),
        d_nll: next.map(|t| (lc - c[t as usize] as f64) - (lr - r[t as usize] as f64)),
        flip: (cand != top[0]).then(|| (top[0], cand, r[top[0] as usize] - r[top[1] as usize])),
    })
}

#[derive(Default)]
struct Stats {
    n: usize,
    sum_all: f64,
    max_all: f64,
    sum_top: f64,
    max_top: f64,
    sum_kl: f64,
    max_kl: f64,
    sum_d_nll: f64,
    n_nll: usize,
    flips: Vec<Flip>,
    /// Rows where the token the GPU returned is not a maximum of the logits it returned: the two came from different
    /// projections, or the logits are stale, and the other numbers may not describe what generation sees.
    argmax_mismatch: usize,
    /// Only the chosen tokens were measured: the pass that greedy decoding runs returns no logits.
    argmax_only: bool,
}

impl Stats {
    fn add(&mut self, case: &str, pos: usize, s: RowStat) {
        self.n += 1;
        self.sum_all += s.mean_all;
        self.max_all = self.max_all.max(s.max_all);
        self.sum_top += s.mean_top;
        self.max_top = self.max_top.max(s.max_top);
        self.sum_kl += s.kl;
        self.max_kl = self.max_kl.max(s.kl);
        if let Some(d) = s.d_nll {
            self.sum_d_nll += d;
            self.n_nll += 1;
        }
        if let Some((ref_tok, cand_tok, margin)) = s.flip {
            self.flips.push(Flip { case: case.into(), pos, ref_tok, cand_tok, margin });
        }
    }

    /// Mean change in the NLL of the fixed text. Near 0 when the candidate is merely different; clearly positive when
    /// it predicts worse than M=1.
    fn nll_change(&self) -> f64 {
        self.sum_d_nll / self.n_nll.max(1) as f64
    }

    fn to_json(&self, near_tie: f32) -> Value {
        let n = self.n.max(1) as f64;
        let mut v = json!({
            "positions": self.n,
            "max_abs": self.max_all, "mean_abs": self.sum_all / n,
            "top20_max_abs": self.max_top, "top20_mean_abs": self.sum_top / n,
            "nll_change": self.nll_change(),
            "kl_mean": self.sum_kl / n, "kl_max": self.max_kl,
            "flips": self.flips.len(), "flip_rate": self.flips.len() as f64 / n,
            "real_flips": self.flips.iter().filter(|f| f.margin >= near_tie).count(),
            "argmax_mismatch": self.argmax_mismatch,
            "flip_list": self.flips.iter().map(|f| json!({
                "case": f.case, "pos": f.pos, "ref": f.ref_tok, "cand": f.cand_tok,
                "margin": f.margin, "real": f.margin >= near_tie,
            })).collect::<Vec<_>>(),
        });
        if self.argmax_only {
            for key in ["max_abs", "mean_abs", "top20_max_abs", "top20_mean_abs", "nll_change", "kl_mean", "kl_max"] {
                v[key] = Value::Null;
            }
            v["argmax_only"] = json!(true);
        }
        v
    }
}

/// Candidate results in the order they were first measured.
#[derive(Default)]
struct Results(Vec<(String, Stats)>);

impl Results {
    fn stats(&mut self, name: &str) -> &mut Stats {
        let i = self.0.iter().position(|(n, _)| n == name).unwrap_or_else(|| {
            self.0.push((name.into(), Stats::default()));
            self.0.len() - 1
        });
        &mut self.0[i].1
    }

    /// Compare candidate rows with the reference rows of scored positions `at..`, one thread per few rows.
    fn compare(&mut self, name: &str, case: &Case, at: usize, reference: &[f32], cand: &[f32], vocab: usize) -> Result<()> {
        let refs = &reference[at * vocab..at * vocab + cand.len()];
        let rows: Vec<Result<RowStat>> = std::thread::scope(|sc| {
            let hs: Vec<_> = refs
                .chunks(vocab)
                .zip(cand.chunks(vocab))
                .enumerate()
                .map(|(i, (r, c))| {
                    let next = case.scored.get(at + i + 1).copied();
                    sc.spawn(move || compare_row(r, c, next))
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("compare thread")).collect()
        });
        let st = self.stats(name);
        for (i, row) in rows.into_iter().enumerate() {
            let pos = case.prefix.len() + at + i;
            st.add(case.name, pos, row.with_context(|| format!("{name} {} pos {pos}", case.name))?);
        }
        Ok(())
    }

    /// Compare the tokens a pass without logits chose with the reference's top tokens at scored positions `at..`.
    fn compare_argmax(&mut self, name: &str, case: &Case, at: usize, reference: &[f32], preds: &[u32], vocab: usize) {
        let st = self.stats(name);
        st.argmax_only = true;
        for (i, (&cand_tok, r)) in preds.iter().zip(reference[at * vocab..].chunks(vocab)).enumerate() {
            let top = top_ids(r, 2);
            st.n += 1;
            if cand_tok != top[0] {
                let margin = r[top[0] as usize] - r[top[1] as usize];
                st.flips.push(Flip { case: case.name.into(), pos: case.prefix.len() + at + i, ref_tok: top[0], cand_tok, margin });
            }
        }
    }
}

/// Prefix of the paths that repeat another one as greedy decoding runs it, without logits.
const GREEDY: &str = "greedy_";

fn mismatches(preds: &[u32], rows: &[f32], vocab: usize) -> usize {
    preds
        .iter()
        .zip(rows.chunks(vocab))
        .filter(|(p, row)| row[**p as usize] < row.iter().copied().fold(f32::NEG_INFINITY, f32::max))
        .count()
}

/// Put the engine in the state after `case.prefix`. The first call decodes the prefix with M=1 and snapshots it; later
/// ones restore that snapshot, so every path starts from identical state.
fn start(q4: &mut Qwen4Gpu, gpu: &Gpu, case: &Case, first: bool) -> Result<()> {
    if first {
        q4.reset_state(gpu)?;
        for (i, &t) in case.prefix.iter().enumerate() {
            q4.step(gpu, t, i as u32)?;
        }
        q4.save_prefix_ckpt(gpu, false)?;
    }
    let hit = q4.prime_prefix(gpu, &case.prefix)?;
    ensure!(hit == case.prefix.len(), "{}: restored {hit} of {} prefix tokens", case.name, case.prefix.len());
    Ok(())
}

/// M=1 logits at every scored position; also returns rows whose GPU argmax is not their maximum.
fn run_plain(q4: &mut Qwen4Gpu, gpu: &Gpu, case: &Case, vocab: usize, first: bool) -> Result<(Vec<f32>, usize)> {
    start(q4, gpu, case, first)?;
    let mut all = Vec::with_capacity(case.scored.len() * vocab);
    let mut bad = 0;
    for (i, &t) in case.scored.iter().enumerate() {
        let (pred, row, _) = q4.step_logits(gpu, t, (case.prefix.len() + i) as u32)?;
        bad += mismatches(&[pred], &row, vocab);
        all.extend_from_slice(&row);
    }
    Ok((all, bad))
}

/// Verify in blocks of `m`, committing after each as the generation loop does.
///
/// `partial` replaces the tail of every block with wrong tokens and commits only the rows before them, cycling through
/// `1..m` kept rows. Those are ordinary rejected drafts: they must not reach the kept rows or the recurrent state.
/// Returns the logits of the kept rows, in order.
fn run_verify(
    q4: &mut Qwen4Gpu, gpu: &Gpu, case: &Case, m: usize, partial: bool, reference: &[f32], vocab: usize,
    name: &str, out: &mut Results,
) -> Result<Vec<f32>> {
    start(q4, gpu, case, false)?;
    let (mut lo, mut kept) = (Vec::new(), Vec::new());
    let (mut at, mut round) = (0, 0);
    let end = if partial { SCORED_REJECT.min(case.scored.len()) } else { case.scored.len() };
    while at + m <= end {
        let keep = if partial { 1 + round % (m - 1) } else { m };
        let mut block = case.scored[at..at + m].to_vec();
        for t in &mut block[keep..] {
            *t = (*t + 1000) % 100_000;
        }
        let pos = (case.prefix.len() + at) as u32;
        // Asked for logits, M=2 runs another LM head than in greedy decoding. Verifying changes no state, so the block can
        // go through both; the commit then follows the pass with logits, as for every other width.
        let greedy = if m == 2 { Some(q4.step_verify_slice(gpu, &block, pos, None)?.0) } else { None };
        let (preds, _) = q4.step_verify_slice(gpu, &block, pos, Some(&mut lo))?;
        if let Some(greedy) = greedy {
            let name = format!("{GREEDY}{name}");
            out.compare_argmax(&name, case, at, reference, &greedy[..keep], vocab);
            out.stats(&name).argmax_mismatch += mismatches(&greedy[..keep], &lo, vocab);
        }
        q4.commit_linear_tokens(gpu, &block[..keep], pos)?;
        out.compare(name, case, at, reference, &lo[..keep * vocab], vocab)?;
        out.stats(name).argmax_mismatch += mismatches(&preds[..keep], &lo, vocab);
        kept.extend_from_slice(&lo[..keep * vocab]);
        at += keep;
        round += 1;
    }
    Ok(kept)
}

/// Verify draft trees of `m` nodes whose accepted path is the fixed text, with a wrong token beside each step of it (and
/// one under a wrong token), then commit that path. The wrong branches must not reach the path's rows or the state.
fn run_tree(
    q4: &mut Qwen4Gpu, gpu: &Gpu, case: &Case, m: usize, reference: &[f32], vocab: usize, name: &str, out: &mut Results,
) -> Result<()> {
    // Even nodes are the path 0 -> 2 -> 4 -> 6; odd nodes are wrong.
    const PARENTS: [u8; 8] = [0, 0, 0, 2, 2, 1, 4, 6];
    start(q4, gpu, case, false)?;
    let keep = m / 2;
    let (mut lo, mut rows) = (Vec::new(), Vec::new());
    for at in (0..=case.scored.len() - keep).step_by(keep) {
        let mut tree = Df2DraftTree::default();
        tree.clear_with_root(case.scored[at]);
        for node in 1..m {
            let parent = PARENTS[node] as usize;
            let right = case.scored[(at + node / 2).min(case.scored.len() - 1)];
            tree.tokens.push(if node % 2 == 0 { right } else { (right + 1000 + node as u32) % 100_000 });
            tree.parents.push(PARENTS[node]);
            tree.depths.push(tree.depths[parent] + 1);
            tree.anc_masks.push(tree.anc_masks[parent] | 1 << node);
            tree.cum_probs.push(0.0);
        }
        tree.is_linear = false;
        let pos = (case.prefix.len() + at) as u32;
        let (preds, _) = q4.step_verify_tree(gpu, &tree, pos, Some(&mut lo))?;
        let path: Vec<u8> = (0..keep as u8).map(|i| 2 * i).collect();
        q4.commit_tree_path(gpu, &case.scored[at..at + keep], &path, pos)?;
        rows.clear();
        path.iter().for_each(|&n| rows.extend_from_slice(&lo[n as usize * vocab..(n as usize + 1) * vocab]));
        out.compare(name, case, at, reference, &rows, vocab)?;
        out.stats(name).argmax_mismatch += mismatches(&preds, &lo, vocab);
    }
    Ok(())
}

fn run_wide(q4: &mut Qwen4Gpu, gpu: &Gpu, case: &Case, reference: &[f32], vocab: usize, name: &str, out: &mut Results) -> Result<()> {
    start(q4, gpu, case, false)?;
    let mut lo = Vec::new();
    for (i, block) in case.scored.chunks_exact(WIDE).enumerate() {
        let at = i * WIDE;
        let preds = q4.step_verify_wide_logits(gpu, block, (case.prefix.len() + at) as u32, &mut lo)?;
        out.compare(name, case, at, reference, &lo, vocab)?;
        out.stats(name).argmax_mismatch += mismatches(&preds, &lo, vocab);
    }
    Ok(())
}

/// Cold prefill of prompts ending at several scored positions; only the last position's logits exist. This discards the
/// prefix snapshot, so it must come after the paths that start from it.
fn run_prefill(q4: &mut Qwen4Gpu, gpu: &Gpu, case: &Case, reference: &[f32], vocab: usize, name: &str, out: &mut Results) -> Result<()> {
    const LENS: [usize; 9] = [1, 8, 21, 32, 50, 64, 85, 111, 128];
    let all: Vec<u32> = case.prefix.iter().chain(&case.scored).copied().collect();
    // The long case takes about a second per length.
    let every = if case.prefix.len() > 1024 { 3 } else { 1 };
    for len in LENS.into_iter().step_by(every).filter(|&l| l <= case.scored.len()) {
        q4.reset_state(gpu)?;
        let (row, _) = q4.eval_logits(gpu, &all[..case.prefix.len() + len])?;
        out.compare(name, case, len - 1, reference, &row, vocab)?;
    }
    Ok(())
}

/// Metrics held to the baseline, with how many times the tolerance each may grow.
///
/// An unchanged engine reproduces every number exactly, so the tolerance is not for noise: it is for rewrites that
/// round differently but no worse. Between equally good paths (NAX on or off for prefill, `QWEN4_EXACT_VERIFY=1` for
/// verify) the mean differences grew by at most 11%, mean KL by 77% (one position can dominate it) and the maxima by
/// 1.7x. A broken kernel raised mean KL about 90x and the mean differences 6-9x. `kl_max` is left to the flip rules.
const GATED: [(&str, f64); 5] =
    [("mean_abs", 1.0), ("top20_mean_abs", 1.0), ("kl_mean", 4.0), ("max_abs", 8.0), ("top20_max_abs", 8.0)];
/// Differences this small are rounding in the comparison itself, not in the model.
const FLOOR: f64 = 1e-6;
/// Clear flips a path may have beyond its baseline's. Correct variants of the M5 kernels (NAX on and off, other MoE tiles,
/// exact verify, safe math) had 0-2 per path and differed by at most 2. At their rate in the busiest paths, 1.1, a path
/// reaches 4 by chance 3 times in 100. Reading activations nobody wrote gave 29-97.
const MORE_REAL_FLIPS: usize = 3;
/// Short paths may have fewer: one, and one more per this many positions. That is 1 in `prefill` (29 positions), where
/// the healthy runs below had none, and 2 in `reject_*` (112-124), where they had at most 1.
const POSITIONS_PER_FLIP: u64 = 100;
/// New clear flips allowed over all paths together. Healthy runs in `local/divergence`, M5 Pro, 2026-12-24, against
/// `baseline-ctx{4096,16384}-nax0`: `stage0-ctx4096` had 1 (`reject_m4`), `stage0-ctx16384` had 4 (`verify_m4` 1,
/// `verify_m8` 2, `wide_m32` 1). The latter has 7 clear flips in all, so it would pass even if every one were new.
const MORE_REAL_FLIPS_TOTAL: usize = 8;
/// One new flip over this M=1 margin fails: the same variants flipped nothing above 2.03, that fault up to 14.2.
const LARGE_MARGIN: f64 = 3.0;
/// How much the mean NLL of the M=1 reference may rise. Safe math, which rounds every kernel differently, moved it by
/// 0.005; that fault moved the NLL of the paths it hit by 0.4-0.6.
const NLL_RISE: f64 = 0.02;

/// What a comparison found: `bad` fails the gate, `info` is only printed.
#[derive(Default)]
struct Verdict {
    bad: Vec<String>,
    info: Vec<String>,
    new_flips: usize,
}

impl Verdict {
    /// `new` are the clear flips the baseline does not have, as (where, margin); `now` and `was` count all clear flips.
    fn flips(&mut self, path: &str, positions: u64, new: Vec<(String, f64)>, now: usize, was: usize) {
        self.new_flips += new.len();
        for (at, margin) in new {
            let line = format!("{path}: new clear flip at {at} (margin {margin:.3})");
            if margin >= LARGE_MARGIN { self.bad.push(line) } else { self.info.push(line) }
        }
        if now > was + MORE_REAL_FLIPS.min(1 + (positions / POSITIONS_PER_FLIP) as usize) {
            self.bad.push(format!("{path}: {now} clear flips in {positions} positions, baseline {was}"));
        }
    }

    fn total(&mut self) {
        if self.new_flips > MORE_REAL_FLIPS_TOTAL {
            self.bad.push(format!("all paths: {} new clear flips, at most {MORE_REAL_FLIPS_TOTAL} allowed", self.new_flips));
        }
    }
}

/// Everything that makes `cur` worse than `base`. Errors when the two runs did not measure the same thing.
fn regressions(cur: &Value, base: &Value, tol: f64) -> Result<Verdict> {
    for key in ["version", "model", "tokens_hash", "ctx", "kv", "near_tie"] {
        ensure!(cur[key] == base[key], "baseline is not comparable: {key} is {} now, {} there", cur[key], base[key]);
    }
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let real_flips = |c: &Value| -> Vec<Value> { list(&c["flip_list"]).into_iter().filter(|f| f["real"] == true).collect() };
    let find = |v: &Value, name: &str| list(&v["candidates"]).into_iter().find(|c| c["name"] == name);
    let base_cands = list(&base["candidates"]);
    ensure!(!base_cands.is_empty(), "baseline has no candidates");
    let mut out = Verdict::default();
    for b in &base_cands {
        let name = b["name"].as_str().context("baseline candidate without a name")?;
        if find(cur, name).is_none() {
            out.bad.push(format!("{name}: in the baseline but not measured now"));
        }
    }
    for c in list(&cur["candidates"]) {
        let name = c["name"].as_str().unwrap_or_default().to_string();
        // A width the baseline did not have is held to the baseline's widest path of the same kind, and draft trees,
        // which older baselines lack, to its linear verify.
        let kind = |n: &str| n.trim_end_matches(|ch: char| ch.is_ascii_digit()).replace("tree_m", "verify_m");
        let (b, versus) = match find(base, &name) {
            // The passes without logits are held to their twin with logits, which is itself held to the baseline. So a
            // flip that both have counts once, and older baselines, which lack these passes, will do.
            in_base if name.starts_with(GREEDY) => {
                let twin = &name[GREEDY.len()..];
                if in_base.is_none() {
                    out.info.push(format!("{name}: the baseline lacks it; compared with {twin} of this run only"));
                }
                (find(cur, twin).with_context(|| format!("{name}: {twin} was not measured"))?, format!(" (vs {twin} of this run)"))
            }
            Some(b) => (b, String::new()),
            None => match base_cands.iter().rev().find(|b| kind(b["name"].as_str().unwrap_or_default()) == kind(&name)) {
                Some(b) => (b.clone(), format!(" (vs {})", b["name"].as_str().unwrap_or_default())),
                None => {
                    out.bad.push(format!("{name}: nothing in the baseline to compare it with"));
                    continue;
                }
            },
        };
        for (key, slack) in GATED.into_iter().filter(|_| c["argmax_only"] != true) {
            let get = |v: &Value| v[key].as_f64().with_context(|| format!("{name}: missing {key}"));
            let (now, was) = (get(&c)?, get(&b)?);
            if now > was * (1.0 + slack * tol) + FLOOR {
                out.bad.push(format!("{name}: {key} {now:.3e}, baseline {was:.3e}{versus}"));
            }
        }
        if c["argmax_mismatch"].as_u64() > b["argmax_mismatch"].as_u64() {
            out.bad.push(format!("{name}: argmax_mismatch {}, baseline {}{versus}", c["argmax_mismatch"], b["argmax_mismatch"]));
        }
        let (now, was) = (real_flips(&c), real_flips(&b));
        let new = now
            .iter()
            .filter(|f| !was.iter().any(|w| w["case"] == f["case"] && w["pos"] == f["pos"]))
            .map(|f| {
                let margin = f["margin"].as_f64().with_context(|| format!("{name}: flip without a margin"))?;
                Ok((format!("{} pos {}", f["case"].as_str().unwrap_or_default(), f["pos"]), margin))
            })
            .collect::<Result<Vec<_>>>()?;
        let positions = c["positions"].as_u64().with_context(|| format!("{name}: missing positions"))?;
        out.flips(&format!("{name}{versus}"), positions, new, now.len(), was.len());
    }
    Ok(out)
}

/// How far the M=1 reference itself moved since the baseline. A change to a kernel that M=1 shares moves the reference
/// and the candidates together, so the candidate table alone would not show it.
fn reference_drift(cur: &Value, base: &Value, out: &mut Verdict) -> Result<String> {
    let near_tie = cur["near_tie"].as_f64().context("near_tie")?;
    let (a, b) = (&cur["reference"]["rows"], &base["reference"]["rows"]);
    let (a, b) = (a.as_array().context("reference rows")?, b.as_array().context("baseline reference rows")?);
    ensure!(a.len() == b.len(), "baseline has {} reference rows, this run {}", b.len(), a.len());
    let (mut max, mut flips, mut clear) = (0.0f64, 0, Vec::new());
    for (ra, rb) in a.iter().zip(b) {
        let pairs = |r: &Value| -> Vec<(u64, f64)> {
            r["top"].as_array().into_iter().flatten().map(|p| (p[0].as_u64().unwrap_or(0), p[1].as_f64().unwrap_or(f64::NAN))).collect()
        };
        let (ta, tb) = (pairs(ra), pairs(rb));
        ensure!(ta.len() == REF_TOP && tb.len() == REF_TOP, "malformed reference row");
        for (id, v) in &ta {
            if let Some((_, w)) = tb.iter().find(|(j, _)| j == id) {
                max = max.max((v - w).abs());
            }
        }
        if ta[0].0 != tb[0].0 {
            flips += 1;
            let margin = tb[0].1 - tb[1].1;
            if margin >= near_tie {
                clear.push((format!("{} pos {}, {} -> {}", ra["case"].as_str().unwrap_or_default(), ra["pos"], tb[0].0, ta[0].0), margin));
            }
        }
    }
    let n = clear.len();
    out.flips("M=1 reference", a.len() as u64, clear, n, 0);
    let bad = |v: &Value| v["reference"]["argmax_mismatch"].as_u64().context("reference argmax_mismatch");
    let (now, was) = (bad(cur)?, bad(base)?);
    if now > was {
        out.bad.push(format!("M=1 reference: argmax_mismatch {now}, baseline {was}"));
    }
    let nll = |v: &Value| v["reference"]["nll"].as_f64().context("reference NLL");
    let (now, was) = (nll(cur)?, nll(base)?);
    if now > was + NLL_RISE {
        out.bad.push(format!("M=1 reference: mean NLL {now:.4}, baseline {was:.4}"));
    }
    Ok(format!("M=1 reference vs baseline: top-{REF_TOP} max |diff| {max:.3e}, {flips} flips, mean NLL {now:.5} (was {was:.5})"))
}

/// Print how `cur` compares with `base`; `Ok(false)` when it is worse.
fn gate(cur: &Value, base: &Value, tol: f64) -> Result<bool> {
    let mut v = regressions(cur, base, tol)?;
    if cur["nax"] != base["nax"] || cur["device"] != base["device"] {
        println!("\nnote: the baseline is from {} nax={}", base["device"], base["nax"]);
    }
    println!("\n{}", reference_drift(cur, base, &mut v)?);
    v.total();
    println!("new clear flips over all paths: {}", v.new_flips);
    if !cur["candidates"].as_array().into_iter().flatten().any(|c| c["argmax_only"] == true) {
        println!("  info  this run did not measure the LM head of greedy M=2 verify");
    }
    for i in &v.info {
        println!("  info  {i}");
    }
    if v.bad.is_empty() {
        println!("no worse than the baseline (tolerance {:.0}%)", tol * 100.0);
    } else {
        println!("WORSE than the baseline (tolerance {:.0}%):", tol * 100.0);
        for b in &v.bad {
            println!("  {b}");
        }
    }
    println!("{NOT_COVERED}");
    Ok(v.bad.is_empty())
}

const NOT_COVERED: &str = "Not covered: verify blocks shorter than a recorded width (padded).";

struct Args {
    model: PathBuf,
    report: Option<PathBuf>,
    ctx: u32,
    batch_m: usize,
    json: Option<PathBuf>,
    baseline: Option<PathBuf>,
    tolerance: f64,
    near_tie: f32,
}

const USAGE: &str = "qwen4_divergence --model <gguf> [--ctx 4096] [--batch-m 8] [--json <file>]
                 [--baseline <file> [--tolerance 0.25]] [--near-tie 1.0]
       qwen4_divergence --report <saved json> --baseline <file>      (compares two saved runs)
Compares batched verify and prefill logits with plain M=1 decode under teacher forcing.
--near-tie   a top-1 flip is REAL when the reference's top1-top2 margin is at least this many logits
--tolerance  relative growth allowed in the mean differences before --baseline exits 1 (mean KL: 4x this, maxima: 8x)
--baseline also exits 1 when a path has over 3 more REAL flips (fewer in short paths), all paths together have over 8 new
ones, one has a margin of 3 or more, or when the mean NLL of M=1 decode itself rises by over 0.02. Smaller numbers of new
REAL flips are only printed.";

fn parse_args() -> Result<Args> {
    let mut a = Args {
        model: PathBuf::new(), report: None, ctx: 4096, batch_m: 8, json: None, baseline: None, tolerance: 0.25, near_tie: 1.0,
    };
    let mut it = std::env::args().skip(1);
    // Unknown or malformed flags are errors: a gate must not pass because `--baseline` was misspelt.
    while let Some(flag) = it.next() {
        if flag == "--help" || flag == "-h" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        let v = it.next().with_context(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--model" => a.model = v.into(),
            "--report" => a.report = Some(v.into()),
            "--ctx" => a.ctx = v.parse().context("--ctx")?,
            "--batch-m" => a.batch_m = v.parse().context("--batch-m")?,
            "--json" => a.json = Some(v.into()),
            "--baseline" => a.baseline = Some(v.into()),
            "--tolerance" => a.tolerance = v.parse().context("--tolerance")?,
            "--near-tie" => a.near_tie = v.parse().context("--near-tie")?,
            _ => bail!("unknown flag {flag}\n{USAGE}"),
        }
    }
    ensure!(a.model.as_os_str().is_empty() == a.report.is_some(), "give either --model or --report\n{USAGE}");
    ensure!(a.report.is_none() || a.baseline.is_some(), "--report needs --baseline\n{USAGE}");
    ensure!(a.batch_m >= 2, "--batch-m must be at least 2");
    ensure!(a.tolerance >= 0.0 && a.near_tie >= 0.0, "--tolerance and --near-tie must not be negative");
    Ok(a)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    // Read the baseline first, so a bad path fails before the model loads.
    let load = |p: &PathBuf| -> Result<Value> { Ok(serde_json::from_slice(&std::fs::read(p).with_context(|| p.display().to_string())?)?) };
    let baseline = args.baseline.as_ref().map(load).transpose()?;
    if let (Some(p), Some(base)) = (&args.report, &baseline) {
        std::process::exit(if gate(&load(p)?, base, args.tolerance)? { 0 } else { 1 });
    }
    let g = gguf::Gguf::open(&args.model)?;
    let cfg = model::qwen4::Qwen4Config::from_gguf(&g)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let gpu = Gpu::new()?;
    let align = if cfg!(target_os = "macos") { 16_384 } else { 4096 };
    let sc = model::weight_image::open(&g, &gpu, align, u64::from(args.ctx) * 16_384)?;
    let cases = build_cases(&tok)?;
    let need = cases.iter().map(|c| c.prefix.len() + c.scored.len()).max().unwrap_or(0) + 64;
    ensure!(args.ctx as usize >= need, "--ctx must be at least {need}");
    let t = std::time::Instant::now();
    let mut q4 = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, args.ctx, args.batch_m, None, false, None, 1)?;
    let vocab = cfg.vocab_size as usize;
    let widths = q4.verify_widths();
    let kv = q4.kv_fmt.label();
    println!(
        "{} | ctx={} kv={kv} nax={} verify widths={widths:?} | loaded in {:.1}s",
        gpu.device_name(), args.ctx, gpu.has_nax(), t.elapsed().as_secs_f64()
    );

    let t = std::time::Instant::now();
    let mut out = Results::default();
    let (mut ref_rows, mut nll, mut n_nll, mut ref_bad) = (Vec::new(), 0.0f64, 0usize, 0usize);
    for case in &cases {
        let (reference, bad) = run_plain(&mut q4, &gpu, case, vocab, true)?;
        ref_bad += bad;
        for (i, row) in reference.chunks(vocab).enumerate() {
            let top: Vec<Value> = top_ids(row, REF_TOP).iter().map(|&id| json!([id, row[id as usize]])).collect();
            ref_rows.push(json!({ "case": case.name, "pos": case.prefix.len() + i, "top": top }));
            if let Some(&next) = case.scored.get(i + 1) {
                nll += lse(row) - row[next as usize] as f64;
                n_nll += 1;
            }
        }
        let (again, _) = run_plain(&mut q4, &gpu, case, vocab, false)?;
        out.compare("m1_repeat", case, 0, &reference, &again, vocab)?;
        drop(again);
        let mut widest = Vec::new();
        for &m in &widths {
            widest = run_verify(&mut q4, &gpu, case, m, false, &reference, vocab, &format!("verify_m{m}"), &mut out)?;
        }
        // The widest verify against itself: anything but zero means stale scratch or a missing barrier.
        if let Some(&m) = widths.last() {
            run_verify(&mut q4, &gpu, case, m, false, &widest, vocab, "verify_repeat", &mut out)?;
        }
        drop(widest);
        for &m in &widths {
            run_verify(&mut q4, &gpu, case, m, true, &reference, vocab, &format!("reject_m{m}"), &mut out)?;
        }
        for &m in widths.iter().filter(|&&m| m == 4 || m == 8) {
            run_tree(&mut q4, &gpu, case, m, &reference, vocab, &format!("tree_m{m}"), &mut out)?;
        }
        if q4.has_wide_verify() {
            run_wide(&mut q4, &gpu, case, &reference, vocab, &format!("wide_m{WIDE}"), &mut out)?;
        }
        run_prefill(&mut q4, &gpu, case, &reference, vocab, "prefill", &mut out)?;
        if case.prefix.len() < 1024 {
            q4.set_prefill_chunk_cap(Some(64));
            run_prefill(&mut q4, &gpu, case, &reference, vocab, "prefill_chunk64", &mut out)?;
            q4.set_prefill_chunk_cap(None);
        }
    }

    let hash = cases.iter().flat_map(|c| c.prefix.iter().chain(&c.scored)).fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
        (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3)
    });
    let candidates: Vec<Value> = out
        .0
        .iter()
        .map(|(name, st)| {
            let mut v = st.to_json(args.near_tie);
            v["name"] = json!(name);
            v
        })
        .collect();
    let report = json!({
        "version": 1,
        "model": args.model.file_name().map(|s| s.to_string_lossy().into_owned()),
        "tokens_hash": format!("{hash:016x}"),
        "ctx": args.ctx, "kv": kv, "near_tie": args.near_tie,
        "device": gpu.device_name(), "nax": gpu.has_nax(), "verify_widths": widths,
        "cases": cases.iter().map(|c| json!({"name": c.name, "prefix": c.prefix.len(), "scored": c.scored.len()})).collect::<Vec<_>>(),
        "candidates": candidates,
        "reference": { "nll": nll / n_nll.max(1) as f64, "argmax_mismatch": ref_bad, "rows": ref_rows },
    });

    let scored: usize = cases.iter().map(|c| c.scored.len()).sum();
    println!(
        "{scored} scored positions: {} | M=1 mean NLL {:.4} | measured in {:.1}s\n",
        cases.iter().map(|c| format!("{} {}..{}", c.name, c.prefix.len(), c.prefix.len() + c.scored.len())).collect::<Vec<_>>().join(", "),
        nll / n_nll.max(1) as f64,
        t.elapsed().as_secs_f64()
    );
    println!(
        "{:<16} {:>5} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>12} {:>5}",
        "candidate", "n", "max|d|", "mean|d|", "top20max", "top20mean", "KL mean", "KL max", "dNLL", "flips", "REAL"
    );
    for (name, st) in &out.0 {
        let n = st.n.max(1) as f64;
        let real = st.flips.iter().filter(|f| f.margin >= args.near_tie).count();
        if st.argmax_only {
            println!("{name:<16} {:>5} {:>77} {:>4} ({:>4.1}%) {real:>5}", st.n, "tokens only", st.flips.len(), 100.0 * st.flips.len() as f64 / n);
            continue;
        }
        println!(
            "{name:<16} {:>5} {:>9.4} {:>9.5} {:>9.4} {:>9.5} {:>9.2e} {:>9.2e} {:>+9.4} {:>4} ({:>4.1}%) {real:>5}",
            st.n, st.max_all, st.sum_all / n, st.max_top, st.sum_top / n, st.sum_kl / n, st.max_kl,
            st.nll_change(), st.flips.len(), 100.0 * st.flips.len() as f64 / n
        );
    }
    println!("\nd = reference - candidate logit. dNLL = change in the mean NLL of the fixed text. REAL = flip where the M=1 top1-top2 margin is >= {}.", args.near_tie);
    let text = |id: u32| tok.decode(&[id]).unwrap_or_default();
    for (name, st) in &out.0 {
        for f in &st.flips {
            println!(
                "  {} {name} {} pos {}: M=1 {} {:?} -> {} {:?} (margin {:.4})",
                if f.margin >= args.near_tie { "REAL    " } else { "near-tie" },
                f.case, f.pos, f.ref_tok, text(f.ref_tok), f.cand_tok, text(f.cand_tok), f.margin
            );
        }
        if st.argmax_mismatch > 0 {
            println!("  WARNING {name}: {} rows where the GPU's argmax is not the maximum of the logits read back", st.argmax_mismatch);
        }
    }
    if ref_bad > 0 {
        println!("  WARNING M=1: {ref_bad} rows where the GPU's argmax is not the maximum of the logits read back");
    }

    if let Some(p) = &args.json {
        std::fs::write(p, serde_json::to_vec_pretty(&report)?).with_context(|| p.display().to_string())?;
        println!("\nwrote {}", p.display());
    }
    match baseline {
        Some(base) if !gate(&report, &base, args.tolerance)? => std::process::exit(1),
        Some(_) => {}
        None => println!("\n{NOT_COVERED}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flips(margins: &[f64]) -> Value {
        margins.iter().enumerate().map(|(p, m)| json!({"case": "code", "pos": p, "real": true, "margin": m})).collect()
    }

    fn cand(name: &str, mean: f64, margins: &[f64]) -> Value {
        json!({
            "name": name, "mean_abs": mean, "top20_mean_abs": mean, "kl_mean": mean, "max_abs": mean, "top20_max_abs": mean,
            "argmax_mismatch": 0, "flip_list": flips(margins), "positions": 448,
        })
    }

    /// `tops` are the top tokens at successive reference positions, each a clear (margin 4 when `big`, else 1.5) winner.
    fn report(cands: Vec<Value>, tops: &[u32], big: bool, nll: f64) -> Value {
        let v = if big { 9.0 } else { 6.5 };
        let rows: Vec<Value> = tops
            .iter()
            .enumerate()
            .map(|(p, t)| json!({"case": "code", "pos": p, "top": [[t, v], [70, 5.0], [71, 4.0], [72, 3.0], [73, 2.0]]}))
            .collect();
        json!({
            "version": 1, "model": "m", "tokens_hash": "h", "ctx": 4096, "kv": "f16", "near_tie": 1.0,
            "candidates": cands, "reference": {"nll": nll, "argmax_mismatch": 0, "rows": rows},
        })
    }

    #[test]
    fn baseline_gate() {
        let base = report(vec![cand("verify_m8", 0.10, &[1.5])], &[6], true, 1.0);
        let bad = |c: Vec<Value>| regressions(&report(c, &[6], true, 1.0), &base, 0.25).unwrap().bad.len();
        assert_eq!(bad(vec![cand("verify_m8", 0.10, &[1.5])]), 0);
        assert_eq!(bad(vec![cand("verify_m8", 0.12, &[])]), 0);
        // The two mean differences are out of tolerance, then also mean KL, then the maxima.
        assert_eq!(bad(vec![cand("verify_m8", 0.13, &[1.5])]), 2);
        assert_eq!(bad(vec![cand("verify_m8", 0.21, &[1.5])]), 3);
        assert_eq!(bad(vec![cand("verify_m8", 0.40, &[1.5])]), 5);
        // A new width is held to the widest old one; a width that disappears is a failure.
        assert_eq!(bad(vec![cand("verify_m8", 0.10, &[1.5]), cand("verify_m16", 0.21, &[1.5])]), 3);
        assert_eq!(bad(vec![cand("verify_m16", 0.10, &[1.5])]), 1);
        let mut other = report(vec![cand("verify_m8", 0.10, &[1.5])], &[6], true, 1.0);
        other["ctx"] = json!(16384);
        assert!(regressions(&other, &base, 0.25).is_err());
    }

    #[test]
    fn clear_flips_fail_by_count_or_margin() {
        let base = report(vec![cand("verify_m8", 0.10, &[1.5])], &[6], true, 1.0);
        let run = |margins: &[f64]| {
            let v = regressions(&report(vec![cand("verify_m8", 0.10, margins)], &[6], true, 1.0), &base, 0.25).unwrap();
            (v.bad.len(), v.info.len())
        };
        let mut allowed = vec![1.5; 1 + MORE_REAL_FLIPS];
        assert_eq!(run(&allowed), (0, MORE_REAL_FLIPS), "new flips are printed, not failed");
        allowed.push(1.5);
        assert_eq!(run(&allowed), (1, 1 + MORE_REAL_FLIPS), "one more than healthy variants show");
        assert_eq!(run(&[1.5, LARGE_MARGIN]), (1, 0), "one flip no rounding explains");
    }

    #[test]
    fn short_paths_and_the_total_have_their_own_limits() {
        let names = ["verify_m2", "verify_m4", "verify_m8", "reject_m2", "reject_m4", "reject_m8", "wide_m32", "prefill", "prefill_chunk64"];
        let run = |positions: u64, paths: usize, margins: &[f64]| {
            let all = |m: &[f64]| {
                let cands = names.iter().enumerate().map(|(i, n)| {
                    let mut c = cand(n, 0.10, if i < paths { m } else { &[] });
                    c["positions"] = json!(positions);
                    c
                });
                report(cands.collect(), &[6], true, 1.0)
            };
            let mut v = regressions(&all(margins), &all(&[]), 0.25).unwrap();
            v.total();
            v.bad.len()
        };
        // Within each path's own limit, but 27 together.
        assert_eq!(run(448, 9, &[2.9; 3]), 1);
        assert_eq!((run(448, 2, &[1.5; 3]), run(448, 4, &[1.5; 2]), run(448, 9, &[1.5])), (0, 0, 1));
        // `prefill` has 29 positions, `reject_m4` 120.
        assert_eq!((run(29, 1, &[1.5; 3]), run(29, 1, &[1.5; 2]), run(29, 1, &[1.5])), (1, 1, 0));
        assert_eq!((run(120, 1, &[1.5; 3]), run(120, 1, &[1.5; 2])), (1, 0));
    }

    /// Greedy M=2 verify has its own LM head. A baseline from before it was measured neither fails nor hides it.
    #[test]
    fn greedy_m2_is_held_to_its_twin_when_the_baseline_lacks_it() {
        let greedy = |margins: &[f64], wrong: u64| {
            let mut c = json!({"name": "greedy_verify_m2", "argmax_only": true, "positions": 448, "flip_list": flips(margins)});
            c["argmax_mismatch"] = json!(wrong);
            c
        };
        let twin = || cand("verify_m2", 0.10, &[1.5]);
        let old = report(vec![twin()], &[6], true, 1.0);
        let new = |g: Value| report(vec![twin(), g], &[6], true, 1.0);
        let run = |g: Value, base: &Value| {
            let v = regressions(&new(g), base, 0.25).unwrap();
            (v.bad.len(), v.info.len())
        };
        assert_eq!(run(greedy(&[1.5], 0), &old), (0, 1), "passes, and says what it was compared with");
        assert_eq!(run(greedy(&[1.5], 1), &old), (1, 1), "another token than the logits say");
        assert_eq!(run(greedy(&[1.5, 4.0], 0), &old).0, 1, "a large flip its twin does not have");
        let both = new(greedy(&[1.5], 0));
        assert_eq!(run(greedy(&[1.5], 0), &both), (0, 0));
        assert_eq!(regressions(&old, &both, 0.25).unwrap().bad.len(), 1, "no longer measured");
    }

    #[test]
    fn moved_reference_is_reported() {
        let base = report(vec![], &[6; 9], false, 1.0);
        let run = |tops: &[u32], big: bool, nll: f64| {
            let mut v = Verdict::default();
            let base = if big { report(vec![], &[6; 9], true, 1.0) } else { base.clone() };
            reference_drift(&report(vec![], tops, big, nll), &base, &mut v).unwrap();
            (v.bad.len(), v.info.len())
        };
        let moved = |n: usize| -> Vec<u32> { (0..9).map(|i| if i < n { 8 } else { 6 }).collect() };
        assert_eq!(run(&moved(0), false, 1.0), (0, 0));
        assert_eq!(run(&moved(1), false, 1.0), (0, 1));
        assert_eq!(run(&moved(1 + MORE_REAL_FLIPS), false, 1.0), (1, 1 + MORE_REAL_FLIPS));
        assert_eq!(run(&moved(1), true, 1.0), (1, 0));
        assert_eq!(run(&moved(0), false, 1.0 + 2.0 * NLL_RISE), (1, 0));
        assert_eq!(run(&moved(0), false, 0.9), (0, 0));
    }

    /// Plain greedy decode emits the GPU's argmax, which can come from another kernel than the logits.
    #[test]
    fn wrong_argmax_of_plain_decode_fails() {
        let run = |now: u64, was: u64| {
            let (mut a, mut b) = (report(vec![], &[6], true, 1.0), report(vec![], &[6], true, 1.0));
            (a["reference"]["argmax_mismatch"], b["reference"]["argmax_mismatch"]) = (json!(now), json!(was));
            let mut v = Verdict::default();
            reference_drift(&a, &b, &mut v).unwrap();
            v.bad.len()
        };
        assert_eq!((run(0, 0), run(2, 2), run(1, 0)), (0, 0, 1));
    }

    #[test]
    fn row_comparison() {
        let r = [0.0f32, 2.0, 1.0];
        let same = compare_row(&r, &r, Some(1)).unwrap();
        assert!(same.max_all == 0.0 && same.kl < 1e-12 && same.d_nll == Some(0.0) && same.flip.is_none());
        // softmax([0, 0]) against softmax([0, ln 3]): KL = ln(1/2 / 1/4) / 2 + ln(1/2 / 3/4) / 2.
        let s = compare_row(&[0.0, 0.0], &[0.0, 3f32.ln()], Some(0)).unwrap();
        let want = 0.5 * 2f64.ln() + 0.5 * (2f64 / 3.0).ln();
        assert!((s.kl - want).abs() < 1e-6 && (s.d_nll.unwrap() - 2f64.ln()).abs() < 1e-6);
        assert_eq!(s.flip, Some((0, 1, 0.0)));
        assert!(compare_row(&r, &[f32::NAN, 0.0, 0.0], None).is_err());
    }
}
