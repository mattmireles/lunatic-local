//! Qwen4 speculative decoding, the parts that need no GPU: the decode log, step costs, and when and how far to draft.

use std::fmt;
use std::path::Path;
use std::time::Instant;

/// Where decode time goes. Every moment between two [`DecodeLog::lap`] calls is booked to one phase, so the phases add
/// up to the decode wall time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Drafting, including the previous step's state commit when both go to the GPU in one submission.
    Draft,
    /// The target pass over this many tokens (padded to a recorded width), including reading its logits.
    Verify(usize),
    /// Host sampling and acceptance.
    Sample,
    /// State commits that were submitted on their own.
    Commit,
    /// Prompt lookup, token callbacks, shortlist upkeep.
    Other,
}

/// Steps by verified width: 1, 2, up to 4, up to 8, up to 16, wider.
const WIDTHS: [&str; 6] = ["1", "2", "4", "8", "16", "wide"];

pub(crate) fn width_class(rows: usize) -> usize {
    match rows {
        0..=1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        _ => 5,
    }
}

/// Counts every decode step, unlike `SpecStats::rounds`, which leaves out plain steps when a drafter is loaded.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeLog {
    mark: Option<Instant>,
    verify: [f64; 6],
    draft: f64,
    sample: f64,
    commit: f64,
    other: f64,
    steps: [usize; 6],
    tokens: [usize; 6],
    pub drafts: usize,
    /// Drafts of which no token was verified.
    pub dropped: usize,
}

impl DecodeLog {
    pub fn start(&mut self) {
        self.mark = Some(Instant::now());
    }

    /// Book the time since the last lap to `phase`.
    pub fn lap(&mut self, phase: Phase) {
        let now = Instant::now();
        let secs = self.mark.replace(now).map_or(0.0, |m| (now - m).as_secs_f64());
        match phase {
            Phase::Draft => self.draft += secs,
            Phase::Verify(rows) => self.verify[width_class(rows)] += secs,
            Phase::Sample => self.sample += secs,
            Phase::Commit => self.commit += secs,
            Phase::Other => self.other += secs,
        }
    }

    /// Count one step that verified `rows` tokens and advanced the text by `tokens`.
    pub fn step(&mut self, rows: usize, tokens: usize) {
        self.steps[width_class(rows)] += 1;
        self.tokens[width_class(rows)] += tokens;
    }

    pub fn total_steps(&self) -> usize {
        self.steps.iter().sum()
    }

    pub fn total_tokens(&self) -> usize {
        self.tokens.iter().sum()
    }

    pub fn wall_secs(&self) -> f64 {
        self.verify.iter().sum::<f64>() + self.draft + self.sample + self.commit + self.other
    }
}

impl fmt::Display for DecodeLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (steps, tokens, wall) = (self.total_steps().max(1) as f64, self.total_tokens(), self.wall_secs());
        write!(
            f,
            "{tokens} tok in {wall:.3}s = {:.1} tok/s, {} steps, {:.3} tok/step, {:.2} ms/step |",
            tokens as f64 / wall.max(1e-9), self.total_steps(), tokens as f64 / steps, 1e3 * wall / steps
        )?;
        for (i, name) in WIDTHS.iter().enumerate().filter(|&(i, _)| self.steps[i] > 0) {
            let n = self.steps[i] as f64;
            write!(f, " M={name}: {}x{:.2}ms {:.2}tok", self.steps[i], 1e3 * self.verify[i] / n, self.tokens[i] as f64 / n)?;
        }
        write!(
            f,
            " | drafts {} ({} dropped) | verify {:.3}s draft {:.3}s sample {:.3}s commit {:.3}s other {:.3}s",
            self.drafts, self.dropped, self.verify.iter().sum::<f64>(), self.draft, self.sample, self.commit, self.other
        )
    }
}

/// What each part of a decode step costs, in ms (only the ratios matter to [`DraftPolicy`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCosts {
    /// One plain M=1 step.
    pub plain: f32,
    /// One DFlash-2 draft.
    pub draft: f32,
    /// Verifying up to 2, 4, 8 and 16 rows, with the state commit that follows.
    pub verify: [f32; 4],
}

impl StepCosts {
    /// For devices nobody timed. Relative to a whole one-draft round, of which the draft is taken to be a fifth. A plain
    /// step counts as no cheaper than verifying one draft, so a finished draft is always used.
    pub fn untimed(fast_wide_verify: bool) -> Self {
        let (m4, m8, m16) = if fast_wide_verify { (1.24, 1.72, 2.12) } else { (1.34, 1.85, 2.60) };
        Self { plain: 0.85, draft: 0.2, verify: [0.8, m4 - 0.2, m8 - 0.2, m16 - 0.2] }
    }

    /// Expected target pass time for checking `k` drafts (`n = k + 1` active rows), interpolated
    /// piecewise-linearly between the timed widths `(1, 2, 4, 8, 16)` so per-row MoE expert and PLE
    /// costs prune weak tail drafts instead of treating a power-of-2 bucket as free to fill.
    pub fn target(&self, k: usize) -> f32 {
        match k {
            0 => self.plain,
            1 => self.verify[0],
            2..=3 => {
                let t = (k - 1) as f32 / 2.0;
                self.verify[0] + t * (self.verify[1] - self.verify[0])
            }
            4..=7 => {
                let t = (k - 3) as f32 / 4.0;
                self.verify[1] + t * (self.verify[2] - self.verify[1])
            }
            8..=15 => {
                let t = (k - 7) as f32 / 8.0;
                self.verify[2] + t * (self.verify[3] - self.verify[2])
            }
            _ => self.verify[3],
        }
    }

    fn values(&self) -> [f32; 6] {
        [self.plain, self.draft, self.verify[0], self.verify[1], self.verify[2], self.verify[3]]
    }

    /// `None` for numbers no timing can produce.
    pub fn from_values(v: [f32; 6]) -> Option<Self> {
        let ok = v.iter().all(|x| x.is_finite() && *x > 0.0 && *x < 1e5) && v[2] <= v[3] && v[3] <= v[4] && v[4] <= v[5];
        ok.then_some(Self { plain: v[0], draft: v[1], verify: [v[2], v[3], v[4], v[5]] })
    }

    /// Five-number legacy format (M=2, 4, 8 only): extrapolates M=16 at 1.26× M=8.
    pub fn from_values_5(v: [f32; 5]) -> Option<Self> {
        let v16 = (v[4] * 1.26).min(9.9e4);
        Self::from_values([v[0], v[1], v[2], v[3], v[4], v16])
    }
}

/// Step costs at T = 0 and at T > 0, where every verified row's logits are also read back and sampled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostTable {
    pub greedy: StepCosts,
    pub sampled: StepCosts,
}

impl CostTable {
    /// Five or six numbers for both modes, or 10 or 12 for T = 0 and then T > 0, separated by commas or spaces.
    pub fn parse(s: &str) -> Option<Self> {
        let v: Vec<f32> =
            s.split([',', ' ']).filter(|x| !x.is_empty()).map(|x| x.parse().ok()).collect::<Option<_>>()?;
        let at5 = |i: usize| StepCosts::from_values_5(v.get(i..i + 5)?.try_into().ok()?);
        let at6 = |i: usize| StepCosts::from_values(v.get(i..i + 6)?.try_into().ok()?);
        match v.len() {
            5 => Some(Self { greedy: at5(0)?, sampled: at5(0)? }),
            6 => Some(Self { greedy: at6(0)?, sampled: at6(0)? }),
            10 => Some(Self { greedy: at5(0)?, sampled: at5(5)? }),
            12 => Some(Self { greedy: at6(0)?, sampled: at6(6)? }),
            _ => None,
        }
    }

    /// The timing saved under `key` in `file`.
    pub fn load(file: &Path, key: &str) -> Option<Self> {
        let text = std::fs::read_to_string(file).ok()?;
        text.lines().rev().find_map(|l| Self::parse(l.strip_prefix(key)?.strip_prefix(' ')?))
    }

    /// Save under `key`, replacing an older timing and keeping the newest `SAVED` configurations.
    pub fn save(&self, file: &Path, key: &str) -> std::io::Result<()> {
        const SAVED: usize = 32;
        let old = std::fs::read_to_string(file).unwrap_or_default();
        let mut lines: Vec<String> = old.lines().filter(|l| l.split(' ').next() != Some(key)).map(str::to_string).collect();
        lines.push(format!("{key} {self}"));
        let text = lines[lines.len().saturating_sub(SAVED)..].join("\n") + "\n";
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = file.with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, file)
    }
}

impl fmt::Display for CostTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let v: Vec<String> =
            self.greedy.values().iter().chain(&self.sampled.values()).map(|x| format!("{x:.3}")).collect();
        f.write_str(&v.join(","))
    }
}

/// Median of five timings of each of `N` kinds of step; `run(kind)` performs one and returns its time.
///
/// The kinds take turns. One after the other, a moment of other work on the GPU could cover all five timings of one kind
/// and make it look dear next to the rest, and the saved table would then hold drafting back on every later load.
pub fn median_times<const N: usize>(mut run: impl FnMut(usize) -> anyhow::Result<f32>) -> anyhow::Result<[f32; N]> {
    let mut ms = [[0.0f32; 5]; N];
    for round in 0..5 {
        for kind in 0..N {
            ms[kind][round] = run(kind)?;
        }
    }
    Ok(ms.map(|mut t| {
        t.sort_by(f32::total_cmp);
        t[2]
    }))
}

/// Names one configuration in the file of saved timings: this build, macOS, the given files, the `LUNATIC_*`/`QWEN4_*`
/// settings and `rest`. A change to any of them means timing again.
pub fn cost_key(files: &[Option<&Path>], rest: &str) -> String {
    fn stamp(p: &Path) -> String {
        let m = p.metadata().ok();
        let modified = m.as_ref().and_then(|m| m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok());
        format!("{} {:?} {modified:?}\n", p.display(), m.map(|m| m.len()))
    }
    let mut id = format!("{rest}\n");
    if let Ok(exe) = std::env::current_exe() {
        id += &stamp(&exe);
    }
    id += &std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist").unwrap_or_default();
    files.iter().flatten().for_each(|f| id += &stamp(f));
    let mut vars: Vec<String> = std::env::vars_os()
        .map(|(k, v)| format!("{}={}\n", k.to_string_lossy(), v.to_string_lossy()))
        .filter(|kv| kv.starts_with("LUNATIC_") || kv.starts_with("QWEN4_"))
        .filter(|kv| !kv.starts_with("LUNATIC_SPEC_COSTS=") && !kv.starts_with("LUNATIC_LOG_SPEC="))
        .collect();
    vars.sort();
    id += &vars.concat();
    let hash = id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
    format!("{hash:016x}")
}

/// Number of DFlash-2 proposal depths calibrated by [`VerifyBudget`] (`block_size - 1 = 7`).
pub const VERIFY_BUDGET_POSITIONS: usize = 7;

/// Online logistic acceptance calibration parameters: for a draft candidate with raw probability `q` at proposal depth
/// `pos` (`0..7`), its conditional acceptance probability given its parent is accepted is
/// `sigmoid(slope * logit(q) + intercepts[pos])`, capped at `cap`.
///
/// Adapted from Splash 1.9.2 (`runtime/model/VerifyBudget.hpp`, Apache-2.0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Acceptance {
    pub slope: f32,
    pub intercepts: [f32; VERIFY_BUDGET_POSITIONS],
}

impl Acceptance {
    /// Prior parameters used before the first online MAP refit (Splash 1.9.2 `VerifyBudget::kPrior`).
    pub const PRIOR: Self = Self {
        slope: 0.70,
        intercepts: [0.0, -0.35, -0.80, -0.75, -0.75, -0.85, -0.45],
    };

    /// Legacy static calibration curve used when online `VerifyBudget` is not attached.
    pub const LEGACY: Self = Self {
        slope: 0.84,
        intercepts: [0.0, -0.20, -0.38, -0.42, -0.48, -0.52, -0.52],
    };

    /// Predicted conditional acceptance probability for raw draft probability `q` at depth `pos`, clamped to `<= cap`.
    #[inline]
    pub fn predict(&self, q: f32, pos: usize, cap: f32) -> f32 {
        self.predict_with_bias(q, pos, 0.0, cap)
    }

    /// Predicted conditional acceptance probability with an additive `logit_bias`, clamped to `<= cap`.
    #[inline]
    pub fn predict_with_bias(&self, q: f32, pos: usize, logit_bias: f32, cap: f32) -> f32 {
        let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
        let lq = (qc / (1.0 - qc)).ln();
        let z = self.slope * lq + self.intercepts[pos.min(VERIFY_BUDGET_POSITIONS - 1)] + logit_bias;
        let p = 1.0 / (1.0 + (-z).exp());
        p.min(cap.clamp(0.0, 1.0))
    }
}

/// One observed draft row whose parent lay on the target's accepted path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetLabel {
    /// Proposal depth minus one (`0..VERIFY_BUDGET_POSITIONS`).
    pub position: usize,
    /// `logit(q)` of the row's raw draft probability `q`.
    pub feature: f32,
    /// Whether the target selected this row's token from its parent.
    pub accepted: bool,
    /// Upper bound on this row's acceptance probability (`<= 1.0`, from remaining probability mass under its parent).
    pub cap: f32,
}

/// Online MAP logistic acceptance calibrator, maintained separately for greedy (`T == 0`) and sampled (`T > 0`) lanes.
///
/// Keeps a rolling window of [`Self::MAX_LABELS`] labels per sampling mode and refits `(slope, intercepts[0..7])`
/// every [`Self::REFIT_CYCLES`] rounds via damped Newton steps under a Gaussian prior around [`Acceptance::PRIOR`].
///
/// Adapted from Splash 1.9.2 (`runtime/model/VerifyBudget.hpp`, `VerifyBudget.cpp`, Apache-2.0).
#[derive(Clone, Debug)]
pub struct VerifyBudget {
    acceptance: [Acceptance; 2],
    labels: [Vec<BudgetLabel>; 2],
    next: [usize; 2],
    cycles: u64,
}

impl Default for VerifyBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyBudget {
    pub const REFIT_CYCLES: u64 = 64;
    pub const MAX_LABELS: usize = 4096;
    pub const SLOPE_PRECISION: f64 = 50.0;
    pub const INTERCEPT_PRECISION: f64 = 4.0;
    const PARAMS: usize = 1 + VERIFY_BUDGET_POSITIONS;
    const NEWTON_ITERS: usize = 16;

    pub fn new() -> Self {
        Self {
            acceptance: [Acceptance::PRIOR, Acceptance::PRIOR],
            labels: [Vec::new(), Vec::new()],
            next: [0, 0],
            cycles: 0,
        }
    }

    #[inline]
    pub fn acceptance(&self, sampled: bool) -> Acceptance {
        self.acceptance[usize::from(sampled)]
    }

    #[inline]
    pub fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Stored labels for `sampled` mode, oldest first.
    pub fn labels(&self, sampled: bool) -> Vec<BudgetLabel> {
        let idx = usize::from(sampled);
        let kept = &self.labels[idx];
        let split = self.next[idx].min(kept.len());
        let mut out = Vec::with_capacity(kept.len());
        out.extend_from_slice(&kept[split..]);
        out.extend_from_slice(&kept[..split]);
        out
    }

    #[inline]
    fn logit(p: f64) -> f64 {
        let pc = p.clamp(1.0e-6, 1.0 - 1.0e-6);
        (pc / (1.0 - pc)).ln()
    }

    #[inline]
    fn valid_label(l: &BudgetLabel) -> bool {
        l.position < VERIFY_BUDGET_POSITIONS && l.feature.is_finite() && (0.0..=1.0).contains(&l.cap)
    }

    #[inline]
    fn prior_precision(param: usize) -> f64 {
        if param == 0 {
            Self::SLOPE_PRECISION
        } else {
            Self::INTERCEPT_PRECISION
        }
    }

    #[inline]
    fn is_capped(l: &BudgetLabel, z: f64) -> bool {
        l.cap < 1.0 && z > Self::logit(f64::from(l.cap))
    }

    /// Extract calibration labels from one verified draft tree.
    ///
    /// - `tokens[0..n]`, `parents[0..n]`: rooted tree in topological order (`parents[row] < row` for `row > 0`).
    /// - `raw_probs[0..n]`: each node's raw draft probability `q in [0, 1]`, or `NaN` / `< 0` for non-draft lookup nodes.
    /// - `caps[0..n]`: each node's acceptance cap in `[0, 1]`.
    /// - `accepted_path`: accepted node indices `> 0` along the target's walk (as returned by `verify_draft_tree`).
    /// - `bonus_tok`: the target's next token sampled at the end of `accepted_path`.
    pub fn tree_labels(
        tokens: &[u32],
        parents: &[u8],
        raw_probs: &[f32],
        caps: &[f32],
        accepted_path: &[usize],
        bonus_tok: u32,
    ) -> Vec<BudgetLabel> {
        let n = tokens.len();
        if n <= 1 || parents.len() != n || raw_probs.len() != n || caps.len() != n {
            return Vec::new();
        }
        let mut selections = Vec::with_capacity(accepted_path.len() + 1);
        for &node in accepted_path {
            if node >= n {
                return Vec::new();
            }
            selections.push(tokens[node]);
        }
        selections.push(bonus_tok);

        const OFF: usize = usize::MAX;
        let mut place = vec![OFF; n];
        place[0] = 0;
        let mut out = Vec::new();
        for row in 1..n {
            let parent = usize::from(parents[row]);
            if parent >= row {
                return Vec::new();
            }
            let at = place[parent];
            if at == OFF || at >= selections.len() {
                continue;
            }
            let accepted = tokens[row] == selections[at];
            if accepted {
                place[row] = at + 1;
            }
            let q = raw_probs[row];
            let cap = caps[row];
            if q.is_finite() && (0.0..=1.0).contains(&q) && cap.is_finite() && (0.0..=1.0).contains(&cap) {
                out.push(BudgetLabel {
                    position: at.min(VERIFY_BUDGET_POSITIONS - 1),
                    feature: Self::logit(f64::from(q)) as f32,
                    accepted,
                    cap,
                });
            }
        }
        out
    }

    /// Record one round's labels across active lanes (`(sampled, labels)` per lane) and refit every [`Self::REFIT_CYCLES`].
    pub fn observe(&mut self, lanes: &[(bool, &[BudgetLabel])]) {
        if lanes.is_empty() {
            return;
        }
        for &(sampled, batch) in lanes {
            let idx = usize::from(sampled);
            let kept = &mut self.labels[idx];
            let next = &mut self.next[idx];
            for &label in batch {
                if !Self::valid_label(&label) {
                    continue;
                }
                if kept.len() < Self::MAX_LABELS {
                    kept.push(label);
                } else {
                    kept[*next] = label;
                    *next = (*next + 1) % Self::MAX_LABELS;
                }
            }
        }
        self.cycles += 1;
        if self.cycles == 16 || self.cycles % Self::REFIT_CYCLES == 0 {
            self.refit();
        }
    }

    /// Convenience wrapper for single-lane decode.
    pub fn observe_one(&mut self, sampled: bool, labels: &[BudgetLabel]) {
        self.observe(&[(sampled, labels)]);
    }

    /// Force an immediate MAP refit for any mode that has collected labels.
    pub fn refit(&mut self) {
        for sampled in [false, true] {
            let idx = usize::from(sampled);
            if !self.labels[idx].is_empty() {
                let ordered = self.labels(sampled);
                self.acceptance[idx] = Self::fit(&ordered, self.acceptance[idx]);
            }
        }
    }

    /// Maximum a posteriori logistic fit of `labels` under the Gaussian prior around [`Acceptance::PRIOR`],
    /// using damped Newton steps from `start`.
    pub fn fit(labels: &[BudgetLabel], start: Acceptance) -> Acceptance {
        const P: usize = VerifyBudget::PARAMS;
        let to_params = |a: Acceptance| -> [f64; P] {
            let mut v = [0.0f64; P];
            v[0] = f64::from(a.slope);
            for i in 0..VERIFY_BUDGET_POSITIONS {
                v[1 + i] = f64::from(a.intercepts[i]);
            }
            v
        };
        let objective = |theta: &[f64; P], prior: &[f64; P]| -> f64 {
            let mut val = 0.0f64;
            for l in labels {
                if !Self::valid_label(l) {
                    continue;
                }
                let z = theta[0] * f64::from(l.feature) + theta[1 + l.position];
                if Self::is_capped(l, z) {
                    let c = f64::from(l.cap).clamp(1.0e-6, 1.0 - 1.0e-6);
                    val -= if l.accepted { c.ln() } else { (-c).ln_1p() };
                    continue;
                }
                let margin = if l.accepted { z } else { -z };
                val += if margin > 0.0 {
                    (-margin).exp().ln_1p()
                } else {
                    -margin + margin.exp().ln_1p()
                };
            }
            for i in 0..P {
                let d = theta[i] - prior[i];
                val += 0.5 * Self::prior_precision(i) * d * d;
            }
            val
        };
        let solve = |mut h: [[f64; P]; P], mut g: [f64; P]| -> [f64; P] {
            for col in 0..P {
                let mut pivot = col;
                for row in (col + 1)..P {
                    if h[row][col].abs() > h[pivot][col].abs() {
                        pivot = row;
                    }
                }
                h.swap(col, pivot);
                g.swap(col, pivot);
                let diag = h[col][col];
                if diag.abs() < 1e-18 {
                    continue;
                }
                for row in (col + 1)..P {
                    let factor = h[row][col] / diag;
                    for k in col..P {
                        h[row][k] -= factor * h[col][k];
                    }
                    g[row] -= factor * g[col];
                }
            }
            let mut x = [0.0f64; P];
            for row in (0..P).rev() {
                let mut sum = g[row];
                for k in (row + 1)..P {
                    sum -= h[row][k] * x[k];
                }
                x[row] = if h[row][row].abs() >= 1e-18 { sum / h[row][row] } else { 0.0 };
            }
            x
        };

        let prior = to_params(Acceptance::PRIOR);
        let mut theta = to_params(start);
        let mut current = objective(&theta, &prior);
        for _ in 0..Self::NEWTON_ITERS {
            let mut grad = [0.0f64; P];
            let mut hess = [[0.0f64; P]; P];
            for l in labels {
                if !Self::valid_label(l) {
                    continue;
                }
                let b = 1 + l.position;
                let x = f64::from(l.feature);
                let z = theta[0] * x + theta[b];
                if Self::is_capped(l, z) {
                    continue;
                }
                let p = 1.0 / (1.0 + (-z).exp());
                let resid = p - if l.accepted { 1.0 } else { 0.0 };
                let w = p * (1.0 - p);
                grad[0] += resid * x;
                grad[b] += resid;
                hess[0][0] += w * x * x;
                hess[0][b] += w * x;
                hess[b][0] += w * x;
                hess[b][b] += w;
            }
            for i in 0..P {
                let pr = Self::prior_precision(i);
                grad[i] += pr * (theta[i] - prior[i]);
                hess[i][i] += pr;
            }
            let step = solve(hess, grad);
            let mut next = [0.0f64; P];
            let mut val = current;
            let mut scale = 1.0f64;
            let mut moved = false;
            for _ in 0..30 {
                for i in 0..P {
                    next[i] = theta[i] - scale * step[i];
                }
                val = objective(&next, &prior);
                if val <= current {
                    moved = true;
                    break;
                }
                scale *= 0.5;
            }
            if !moved {
                break;
            }
            let largest = (0..P).map(|i| (next[i] - theta[i]).abs()).fold(0.0f64, f64::max);
            theta = next;
            current = val;
            if largest < 1.0e-9 {
                break;
            }
        }
        let mut intercepts = [0.0f32; VERIFY_BUDGET_POSITIONS];
        for i in 0..VERIFY_BUDGET_POSITIONS {
            intercepts[i] = theta[1 + i] as f32;
        }
        Acceptance { slope: theta[0] as f32, intercepts }
    }

    /// Merge descending draft-tree chances and host-lookup chain chances, returning up to `depth.min(15)` best chances.
    pub fn lane_chances(tree: &[f32], chain: &[f32], depth: usize) -> Vec<f32> {
        let cap = depth.min(15);
        let mut out = Vec::with_capacity((tree.len() + chain.len()).min(cap));
        let (mut i, mut j) = (0usize, 0usize);
        while out.len() < cap && (i < tree.len() || j < chain.len()) {
            let take_tree = match (tree.get(i), chain.get(j)) {
                (Some(&a), Some(&b)) => a >= b,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if take_tree {
                out.push(tree[i]);
                i += 1;
            } else {
                out.push(chain[j]);
                j += 1;
            }
        }
        out
    }
}

/// How a prompt-lookup token compares with the drafter's candidates at its depth.
///
/// Adapted from Splash 1.9.3 (`runtime/model/LookupProposals.hpp`, Apache-2.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LookupAgreement {
    Top = 0,
    Candidate = 1,
    Absent = 2,
    /// Past the drafter's proposal horizon, or the drafter did not run.
    Unknown = 3,
}

/// Verified lookup tokens along the target's accepted path, in depth order, and how many were accepted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LookupOutcome {
    pub verified: Vec<LookupAgreement>,
    pub accepted: usize,
}

/// Online probability that the target accepts a prompt-lookup token whose parent it accepted:
/// Splash 1.9.3's fitted prior table updated with exponentially decayed counts of the engine's own
/// rounds, tracked separately for greedy (`T == 0`) and sampled (`T > 0`) decoding.
///
/// Adapted from Splash 1.9.3 (`runtime/model/LookupProposals.{hpp,cpp}`, Apache-2.0).
#[derive(Clone, Debug)]
pub struct LookupAcceptance {
    counts: [[[[LookupCount; 4]; 6]; 6]; 2],
}

#[derive(Clone, Copy, Debug, Default)]
struct LookupCount {
    accepted: f64,
    labels: f64,
}

impl Default for LookupAcceptance {
    fn default() -> Self {
        Self::new()
    }
}

impl LookupAcceptance {
    /// Prior weight per cell, in labels.
    pub const PRIOR_LABELS: f64 = 4.0;
    /// Label age at which a past observation decays to half weight.
    pub const HALF_LIFE: f64 = 4096.0;
    /// Cumulative acceptance threshold above which a prompt copy fills a cycle without running the drafter.
    pub const SURE: f32 = 0.90;

    /// `[length_bucket][depth_bucket][agreement]`:
    /// lengths `3`, `4..7`, `8..15`, `16..31`, `32..63`, `>=64`;
    /// depths `0`, `1`, `2..3`, `4..7`, `8..15`, `>=16`.
    pub const PRIOR: [[[f32; 4]; 6]; 6] = [
        // length == 3
        [
            [0.966, 0.214, 0.125, 0.648],
            [0.973, 0.307, 0.232, 0.709],
            [0.980, 0.516, 0.559, 0.787],
            [0.979, 0.652, 0.732, 0.830],
            [0.973, 0.569, 0.551, 0.856],
            [0.979, 0.634, 0.617, 0.911],
        ],
        // length 4..=7
        [
            [0.975, 0.249, 0.153, 0.749],
            [0.980, 0.349, 0.276, 0.798],
            [0.985, 0.564, 0.614, 0.857],
            [0.984, 0.694, 0.775, 0.888],
            [0.980, 0.616, 0.607, 0.906],
            [0.984, 0.678, 0.670, 0.943],
        ],
        // length 8..=15
        [
            [0.981, 0.307, 0.163, 0.812],
            [0.985, 0.419, 0.292, 0.851],
            [0.989, 0.634, 0.633, 0.897],
            [0.988, 0.753, 0.789, 0.920],
            [0.985, 0.682, 0.626, 0.933],
            [0.989, 0.738, 0.688, 0.960],
        ],
        // length 16..=31
        [
            [0.987, 0.327, 0.220, 0.867],
            [0.990, 0.441, 0.374, 0.896],
            [0.992, 0.655, 0.714, 0.929],
            [0.992, 0.770, 0.844, 0.946],
            [0.990, 0.702, 0.708, 0.955],
            [0.992, 0.756, 0.761, 0.973],
        ],
        // length 32..=63
        [
            [0.995, 0.648, 0.439, 0.935],
            [0.996, 0.750, 0.624, 0.950],
            [0.997, 0.878, 0.874, 0.967],
            [0.997, 0.927, 0.937, 0.975],
            [0.996, 0.899, 0.871, 0.979],
            [0.997, 0.921, 0.898, 0.988],
        ],
        // length >= 64
        [
            [0.999, 0.955, 0.859, 0.993],
            [1.000, 0.972, 0.928, 0.995],
            [1.000, 0.988, 0.982, 0.997],
            [1.000, 0.993, 0.992, 0.997],
            [1.000, 0.990, 0.981, 0.998],
            [1.000, 0.993, 0.986, 0.999],
        ],
    ];

    pub fn new() -> Self {
        Self { counts: [[[[LookupCount::default(); 4]; 6]; 6]; 2] }
    }

    #[inline]
    pub fn length_bucket(length: usize) -> usize {
        let l = length.max(3);
        let bw = (usize::BITS - l.leading_zeros()) as usize;
        bw.saturating_sub(2).min(5)
    }

    #[inline]
    pub fn depth_bucket(depth: usize) -> usize {
        let bw = (usize::BITS - depth.leading_zeros()) as usize;
        bw.min(5)
    }

    /// Conditional probability that a lookup token at `depth` past the anchor is accepted,
    /// given a match of `length` tokens and drafter `agreement`.
    #[inline]
    pub fn rate(&self, sampled: bool, length: usize, depth: usize, agreement: LookupAgreement) -> f32 {
        let l = Self::length_bucket(length);
        let d = Self::depth_bucket(depth);
        let a = agreement as usize;
        let c = self.counts[usize::from(sampled)][l][d][a];
        ((c.accepted + Self::PRIOR_LABELS * f64::from(Self::PRIOR[l][d][a])) / (c.labels + Self::PRIOR_LABELS)) as f32
    }

    /// Cumulative probability that the target accepts each of the first `tokens` lookup tokens and all before it,
    /// evaluated before the drafter runs (`LookupAgreement::Unknown`).
    pub fn chances(&self, sampled: bool, length: usize, tokens: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(tokens);
        let mut p = 1.0f32;
        for depth in 0..tokens {
            p *= self.rate(sampled, length, depth, LookupAgreement::Unknown);
            out.push(p);
        }
        out
    }

    /// Whether a lane that may verify `rows` rows (anchor included) still needs the neural drafter beside
    /// a lookup chain whose cumulative chances are `chances`.
    #[inline]
    pub fn needs_draft(chances: &[f32], rows: usize) -> bool {
        let tokens = rows.max(2) - 1;
        chances.len() < tokens || chances[tokens - 1] < Self::SURE
    }

    /// Record verified lookup tokens in depth order; `accepted` is how many matched before the first rejection.
    pub fn observe(&mut self, sampled: bool, length: usize, verified: &[LookupAgreement], accepted: usize) {
        if verified.is_empty() || length < 3 {
            return;
        }
        let l = Self::length_bucket(length);
        let acc = accepted.min(verified.len());
        let labels = (acc + 1).min(verified.len());
        let decay = (-(labels as f64) / Self::HALF_LIFE).exp2();
        let table = &mut self.counts[usize::from(sampled)];
        for depths in table.iter_mut() {
            for agrees in depths.iter_mut() {
                for cell in agrees.iter_mut() {
                    cell.accepted *= decay;
                    cell.labels *= decay;
                }
            }
        }
        for (depth, &agree) in verified[..labels].iter().enumerate() {
            let cells = &mut table[l][Self::depth_bucket(depth)];
            let y = if depth < acc { 1.0 } else { 0.0 };
            cells[agree as usize].accepted += y;
            cells[agree as usize].labels += 1.0;
            if agree != LookupAgreement::Unknown {
                cells[LookupAgreement::Unknown as usize].accepted += y;
                cells[LookupAgreement::Unknown as usize].labels += 1.0;
            }
        }
    }

    /// Extract verified lookup agreements and accepted prefix length by walking `chain` inside a verified
    /// rooted tree (`tree_tokens`, `tree_parents`, `node_agreements`) against the target's accepted path + `bonus_tok`.
    pub fn tree_outcome(
        chain: &[u32],
        tree_tokens: &[u32],
        tree_parents: &[u8],
        node_agreements: &[Option<LookupAgreement>],
        accepted_path: &[usize],
        bonus_tok: u32,
    ) -> LookupOutcome {
        let n = tree_tokens.len();
        if n <= 1 || tree_parents.len() != n || chain.is_empty() {
            return LookupOutcome::default();
        }
        let mut retained = Vec::with_capacity(accepted_path.len() + 1);
        for &node in accepted_path {
            if node >= n {
                return LookupOutcome::default();
            }
            retained.push(tree_tokens[node]);
        }
        retained.push(bonus_tok);

        let mut outcome = LookupOutcome::default();
        let mut row = 0usize;
        for (depth, &tok) in chain.iter().enumerate() {
            if depth >= retained.len() {
                break;
            }
            let Some(child) = ((row + 1)..n).find(|&at| usize::from(tree_parents[at]) == row && tree_tokens[at] == tok) else {
                break;
            };
            let Some(agree) = node_agreements.get(child).copied().flatten() else {
                break;
            };
            outcome.verified.push(agree);
            if retained[depth] != tok {
                break;
            }
            outcome.accepted += 1;
            row = child;
        }
        outcome
    }
}

/// Pass-width timing model for multi-lane row budgeting ([`share_rows_calibrated`]).
///
/// Models a multi-lane decode round's wall time for recorded pass width `W in {4, 8, 12, 16, 20, 24, 28, 32}` and
/// `active_rows <= W` active rows as:
/// `round_ms = draft_ms + pass_base_ms[W / 4 - 1] + (active_rows - n_lanes) * per_active_row_ms`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanePassCosts {
    /// Fixed per-round draft + commit + host overhead (ms).
    pub draft_ms: f32,
    /// Base target pass time (ms) for recorded pass widths `[4, 8, 12, 16, 20, 24, 28, 32]` at anchor-only active rows.
    pub pass_base_ms: [f32; 8],
    /// Marginal target pass time (ms) per additional active draft row (e.g. unique MoE experts).
    pub per_active_row_ms: f32,
    /// Minimum preserved `16 -> 20` (`FRAGS=1 -> FRAGS=2`) base jump (ms) so online updates never invert the cliff.
    frags2_min_jump: f32,
    /// Which width buckets have been directly timed online via `observe_round`.
    visited: [bool; 8],
}

impl LanePassCosts {
    /// Construct a multi-lane cost model from the single-lane timed [`StepCosts`].
    ///
    /// Preserves the real M5+ `FRAGS=1` (`<= 16` rows) vs `FRAGS=2` (`20..32` rows) dense/QSA step jump while
    /// separating per-active-row MoE expert marginal cost so widening two lanes together (`16 -> 24`) properly
    /// amortizes the `FRAGS=2` step.
    pub fn from_step_costs(c: StepCosts) -> Self {
        // Estimate per-active-row MoE marginal cost from M=4 -> M=8 -> M=16 single-lane timings.
        let slope_4_8 = ((c.verify[2] - c.verify[1]) / 4.0).max(0.05);
        let slope_8_16 = ((c.verify[3] - c.verify[2]) / 8.0).max(0.05);
        // Multi-lane tokens share more experts as batch grows; ~65% of single-lane slope is marginal per active row.
        let per_row = (0.5 * (slope_4_8 + slope_8_16) * 0.65).clamp(0.15, 2.5);
        let b4 = (c.verify[1] - 3.0 * per_row).max(c.plain * 0.7);
        let b8 = (c.verify[2] - 7.0 * per_row).max(b4 + 0.2);
        let b16 = (c.verify[3] - 15.0 * per_row).max(b8 + 0.4);
        let b12 = 0.5 * (b8 + b16);
        // Crossing 16 -> 20 switches NAX dense tiles from FRAGS=1 to FRAGS=2 (~8% of b16 = ~1.6 ms on M5 Pro,
        // measured via `qwen4_verify_nax_timing::stateless_steps` after subtracting MoE expert delta).
        // Going 20 -> 24 -> 28 -> 32 stays inside FRAGS=2 and adds ~4% per 4 rows.
        let frags2_jump = (b16 * 0.08).max(1.2);
        let step_over16 = (b16 * 0.04).max(0.4);
        let b20 = b16 + frags2_jump;
        let b24 = b20 + step_over16;
        let b28 = b24 + step_over16;
        let b32 = b28 + step_over16;
        Self {
            draft_ms: c.draft,
            pass_base_ms: [b4, b8, b12, b16, b20, b24, b28, b32],
            per_active_row_ms: per_row,
            frags2_min_jump: (frags2_jump * 0.5).max(0.6),
            visited: [false; 8],
        }
    }

    /// Reference M5 Pro Qwen4-35B-A3B UD-Q4_K_M + optimized DFlash-2 multi-lane costs.
    pub fn m5_pro_default() -> Self {
        Self {
            draft_ms: 3.1,
            // Pass base costs (ms) for W = 4, 8, 12, 16, 20, 24, 28, 32 (anchors only; active rows add per_active_row_ms).
            pass_base_ms: [18.5, 20.5, 22.0, 23.0, 24.6, 25.4, 26.2, 27.0],
            per_active_row_ms: 0.52,
            frags2_min_jump: 0.8,
            visited: [false; 8],
        }
    }

    /// Predicted total round wall time (ms) for recorded pass width `pass_width` (multiple of 4 in `4..=32`)
    /// with `n_lanes` anchors and `extra_rows` active draft rows.
    #[inline]
    pub fn round_ms(&self, pass_width: usize, extra_rows: usize) -> f32 {
        let idx = (pass_width / 4).saturating_sub(1).min(7);
        self.draft_ms + self.pass_base_ms[idx] + (extra_rows as f32) * self.per_active_row_ms
    }

    /// Update the base cost of `pass_width` and `draft_ms` online from a measured round (`alpha = 1/16`),
    /// clamping outlier stalls at `2.0x` predicted so background stalls do not distort budgeting.
    ///
    /// Propagates the shift to unvisited width buckets and enforces strict monotonicity (including the
    /// `FRAGS=2` jump between `W=16` and `W=20`) so observing one bucket never inverts an unvisited bucket.
    pub fn observe_round(&mut self, pass_width: usize, n_lanes: usize, active_rows: usize, draft_ms: f32, pass_ms: f32) {
        if !(draft_ms.is_finite() && draft_ms > 0.0 && pass_ms.is_finite() && pass_ms > 0.0) {
            return;
        }
        let idx = (pass_width / 4).saturating_sub(1).min(7);
        let extra = active_rows.saturating_sub(n_lanes);
        let pred_pass = self.pass_base_ms[idx] + (extra as f32) * self.per_active_row_ms;
        let clamped_pass = pass_ms.min(2.0 * pred_pass);
        let implied_base = (clamped_pass - (extra as f32) * self.per_active_row_ms).max(1.0);
        const ALPHA: f32 = 1.0 / 16.0;
        let delta = ALPHA * (implied_base - self.pass_base_ms[idx]);
        self.visited[idx] = true;
        self.pass_base_ms[idx] = (self.pass_base_ms[idx] + delta).max(1.0);
        for j in 0..8 {
            if !self.visited[j] {
                self.pass_base_ms[j] = (self.pass_base_ms[j] + delta).max(1.0);
            }
        }
        let min_gap = |j: usize| if j == 4 { self.frags2_min_jump } else { 0.2 };
        for j in (0..idx).rev() {
            self.pass_base_ms[j] = self.pass_base_ms[j].min((self.pass_base_ms[j + 1] - min_gap(j + 1)).max(1.0));
        }
        for j in 1..8 {
            self.pass_base_ms[j] = self.pass_base_ms[j].max(self.pass_base_ms[j - 1] + min_gap(j));
        }
        let clamped_draft = draft_ms.min(2.0 * self.draft_ms.max(0.5));
        self.draft_ms += ALPHA * (clamped_draft - self.draft_ms);
    }
}

/// Canonical slot templates (sorted descending, summing to a multiple of 4) for `1..=4` lanes.
///
/// Restricting lane recordings to these tight canonical slot shapes keeps the `(bank, kind, width, first)`
/// recording cache to ~6-8 entries per lane (eliminating per-round `Lanes::record` churn) while still packing
/// 3 lanes tightly inside `FRAGS=1` (`W = 16`: `[8,4,4]`, `[6,6,4]`, `[6,5,5]`, `[7,5,4]`) and `W = 20`
/// (`[8,8,4]`, `[8,6,6]`).
const TEMPLATES_1: &[&[usize]] = &[&[4], &[8]];
const TEMPLATES_2: &[&[usize]] = &[&[4, 4], &[8, 4], &[6, 6], &[8, 8]];
const TEMPLATES_3: &[&[usize]] = &[
    &[4, 4, 4],
    &[8, 4, 4],
    &[6, 6, 4],
    &[6, 5, 5],
    &[7, 5, 4],
    &[8, 8, 4],
    &[8, 6, 6],
    &[8, 8, 8],
];
const TEMPLATES_4: &[&[usize]] = &[
    &[4, 4, 4, 4],
    &[8, 4, 4, 4],
    &[6, 6, 4, 4],
    &[6, 5, 5, 4],
    &[8, 8, 4, 4],
    &[8, 6, 6, 4],
    &[6, 6, 6, 6],
    &[8, 8, 8, 4],
    &[8, 8, 6, 6],
    &[8, 8, 8, 8],
];

fn canonical_templates(n_lanes: usize) -> &'static [&'static [usize]] {
    match n_lanes {
        1 => TEMPLATES_1,
        2 => TEMPLATES_2,
        3 => TEMPLATES_3,
        4 => TEMPLATES_4,
        _ => &[],
    }
}

/// Map per-lane active row counts (`1..=8`) to the smallest canonical slot widths (`sum % 4 == 0`,
/// `slot_w[i] >= rows[i]`) that cover them with minimal recording-cache cardinality.
pub fn lane_slot_widths(rows: &[usize]) -> Vec<usize> {
    let n = rows.len();
    if n == 0 {
        return Vec::new();
    }
    let templates = canonical_templates(n);
    if templates.is_empty() {
        return rows.iter().map(|&r| if r > 4 { 8 } else { 4 }).collect();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(rows[i]), i));
    let best_tmpl = templates
        .iter()
        .copied()
        .find(|tmpl| order.iter().zip(tmpl.iter()).all(|(&i, &cap)| rows[i] <= cap))
        .unwrap_or(templates[templates.len() - 1]);
    let mut slots = vec![4usize; n];
    for (&i, &cap) in order.iter().zip(best_tmpl.iter()) {
        slots[i] = cap;
    }
    slots
}

/// Enumerate all distinct permutations of a small sorted-descending slot template (`len <= 4`).
fn distinct_slot_perms(tmpl: &[usize]) -> Vec<Vec<usize>> {
    fn recurse(cur: &mut Vec<usize>, rem: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if rem.is_empty() {
            out.push(cur.clone());
            return;
        }
        for i in 0..rem.len() {
            if i > 0 && rem[i] == rem[i - 1] {
                continue;
            }
            let v = rem.remove(i);
            cur.push(v);
            recurse(cur, rem, out);
            cur.pop();
            rem.insert(i, v);
        }
    }
    let mut rem = tmpl.to_vec();
    rem.sort_unstable_by(|a, b| b.cmp(a));
    let mut out = Vec::new();
    recurse(&mut Vec::with_capacity(tmpl.len()), &mut rem, &mut out);
    out
}

/// Calibrated multi-lane row allocator: chooses the exact number of rows (`1..=8`, anchor included) for each lane
/// that globally maximizes expected tokens per millisecond (`E[tokens] / E[round_ms]`) across all canonical
/// tight-packed slot templates (`lane_slot_widths`, `sum <= max_pass_rows`).
///
/// Canonical tight templates let 3 lanes pack `[6, 5, 5]`, `[6, 6, 4]`, `[7, 5, 4]`, or `[8, 4, 4]` inside
/// `FRAGS=1` (`W = 16`) with zero per-lane `{4, 8}` padding waste and minimal `(width, first)` recording cache
/// churn, while still evaluating `W = 20..=32` (`FRAGS=2`) whenever joint widening amortizes the `16 -> 20` step.
///
/// Exact 1D DP per canonical slot assignment runs in `< 3 us` for `L <= 4`, `max_pass_rows <= 32` and respects
/// prefix order even when `reach[i]` is non-monotonic.
///
/// Each lane's `reach[i]` holds the calibrated acceptance probabilities of its draft rows (`<= 7`), ordered best-first.
pub fn share_rows_calibrated(
    reach: &[&[f32]],
    costs: &LanePassCosts,
    max_pass_rows: usize,
    verify_all: bool,
) -> Vec<usize> {
    let n_lanes = reach.len();
    if n_lanes == 0 {
        return Vec::new();
    }
    let cap_k = max_pass_rows.max(n_lanes);
    if verify_all {
        let max_r: Vec<usize> = reach.iter().map(|r| 1 + r.len().min(7)).collect();
        let templates = canonical_templates(n_lanes);
        if !templates.is_empty() {
            let mut order: Vec<usize> = (0..n_lanes).collect();
            order.sort_by_key(|&i| (std::cmp::Reverse(max_r[i]), i));
            // Pick the canonical template with `sum <= cap_k` that verifies the most total rows
            // (tie-breaking toward more balanced per-lane caps, i.e. smaller max slot).
            if let Some(best_tmpl) = templates
                .iter()
                .copied()
                .filter(|tmpl| tmpl.iter().sum::<usize>() <= cap_k)
                .max_by_key(|tmpl| {
                    let covered: usize = order.iter().zip(tmpl.iter()).map(|(&i, &cap)| max_r[i].min(cap)).sum();
                    let max_cap = tmpl.iter().copied().max().unwrap_or(0);
                    (covered, std::cmp::Reverse(max_cap))
                })
            {
                let mut rows = vec![1usize; n_lanes];
                for (&i, &cap) in order.iter().zip(best_tmpl.iter()) {
                    rows[i] = max_r[i].min(cap);
                }
                return rows;
            }
        }
        // Fallback (`L > 4` or `cap_k < 4 * L`): bound raw active rows to `cap_k` (and slot width when possible).
        let mut rows = max_r;
        let mut total: usize = rows.iter().sum();
        while total > cap_k || (cap_k >= 4 * n_lanes && lane_slot_widths(&rows).iter().sum::<usize>() > cap_k) {
            let Some((idx, _)) = rows
                .iter()
                .enumerate()
                .filter(|&(_, &r)| r > 1)
                .max_by_key(|&(i, &r)| (r, i))
            else {
                break;
            };
            rows[idx] -= 1;
            total -= 1;
        }
        return rows;
    }

    // Precompute sanitized prefix sums `prefix[lane][rows]` (rows in `1..=max_r`).
    let mut prefixes: Vec<([f64; 9], usize)> = Vec::with_capacity(n_lanes);
    for r in reach {
        let max_r = 1 + r.len().min(7);
        let mut prefix = [0.0f64; 9];
        prefix[1] = 1.0;
        for step in 0..max_r - 1 {
            let p = r[step];
            let pc = if p.is_finite() { f64::from(p.clamp(0.0, 1.0)) } else { 0.0 };
            prefix[step + 2] = prefix[step + 1] + pc;
        }
        prefixes.push((prefix, max_r));
    }

    let templates = canonical_templates(n_lanes);
    let slot_assignments: Vec<Vec<usize>> = if templates.is_empty() {
        vec![vec![4usize; n_lanes]]
    } else {
        templates
            .iter()
            .filter(|tmpl| tmpl.iter().sum::<usize>() <= cap_k)
            .flat_map(|tmpl| distinct_slot_perms(tmpl))
            .collect()
    };

    let mut best_rate = -1.0f64;
    let mut best_rows = vec![1usize; n_lanes];
    let mut dp = vec![vec![f64::NEG_INFINITY; cap_k + 1]; n_lanes + 1];
    let mut choice = vec![vec![1usize; cap_k + 1]; n_lanes + 1];

    for slots in &slot_assignments {
        let pass_w: usize = slots.iter().sum();
        if pass_w > cap_k {
            continue;
        }
        // Skip redundant slot assignments where a lane gets a >4 slot it can't exceed 4 rows in.
        if slots.iter().enumerate().any(|(i, &s)| s > 4 && prefixes[i].1 <= 4) {
            continue;
        }
        for row in &mut dp {
            row[..=pass_w].fill(f64::NEG_INFINITY);
        }
        dp[0][0] = 0.0;
        for i in 0..n_lanes {
            let (ref prefix, lane_max_r) = prefixes[i];
            let r_cap = lane_max_r.min(slots[i]);
            for k_prev in (i..=pass_w).rev() {
                let base = dp[i][k_prev];
                if !base.is_finite() {
                    continue;
                }
                let r_hi = r_cap.min(pass_w - k_prev);
                for rows in 1..=r_hi {
                    let cand = base + prefix[rows];
                    let k_next = k_prev + rows;
                    if cand > dp[i + 1][k_next] + 1e-12 {
                        dp[i + 1][k_next] = cand;
                        choice[i + 1][k_next] = rows;
                    }
                }
            }
        }
        for k in n_lanes..=pass_w {
            let expected = dp[n_lanes][k];
            if !expected.is_finite() {
                continue;
            }
            let rate = expected / f64::from(costs.round_ms(pass_w, k - n_lanes).max(1e-6));
            if rate > best_rate + 1e-12 {
                best_rate = rate;
                let mut kk = k;
                for i in (0..n_lanes).rev() {
                    let r = choice[i + 1][kk];
                    best_rows[i] = r;
                    kk -= r;
                }
            }
        }
    }
    best_rows
}

/// Decides, for one request, whether to draft and how many drafts to verify.
///
/// A finished draft has been paid for, so the width is the `k` with the largest `tokens(k) - rate * ms(k)`: time spent
/// here is time not spent producing tokens at the recent rate. Whether to draft at all is decided before paying, from
/// what recent drafts brought in. On ordinary text half of all drafts don't repay their cost, but nothing known
/// beforehand tells which, so the pause only triggers on text where drafts lose on average.
///
/// The inputs are past tokens, draft probabilities and fixed costs, never a clock. So a request repeats its decisions,
/// and since each verified row is sampled from the target without looking at the draft, no decision here can change the
/// distribution of the output.
#[derive(Clone, Debug)]
pub struct DraftPolicy {
    costs: StepCosts,
    may_pause: bool,
    /// Decayed totals behind `rate`.
    tokens: f32,
    ms: f32,
    /// What a draft brought in on average, in tokens, after its cost.
    worth: f32,
    /// Plain steps between probes while paused, else 0, and how many are left.
    pause: u32,
    plain_left: u32,
    /// Accepted and predicted drafts per round, averaged; their ratio corrects the draft probabilities.
    accepted: f32,
    predicted: f32,
    /// Optional online-calibrated logistic acceptance model from [`VerifyBudget`].
    acceptance: Option<Acceptance>,
}

impl DraftPolicy {
    /// The rate looks back about 20 steps: long enough to average over rounds, short enough to follow the text.
    const RATE_DECAY: f32 = 0.95;
    /// About 32 drafts. A single draft's worth says next to nothing about the next one.
    const WORTH_STEP: f32 = 1.0 / 32.0;
    const PAUSE: u32 = 4;
    /// At most 1 draft per 32 plain steps on hopeless text, which costs under 1%.
    const MAX_PAUSE: u32 = 32;

    /// `timed` costs may pause drafting; with guessed ones that could lose speed, so drafting never stops.
    pub fn new(costs: StepCosts, timed: bool) -> Self {
        let tokens = 1.0 / (1.0 - Self::RATE_DECAY);
        Self {
            costs,
            may_pause: timed,
            tokens,
            // A modest first guess: 1.4 times plain decoding.
            ms: tokens * costs.plain / 1.4,
            worth: 1.0,
            pause: 0,
            plain_left: 0,
            accepted: 2.2,
            predicted: 2.2,
            acceptance: None,
        }
    }

    /// Attach or update an online-calibrated [`Acceptance`] model from [`VerifyBudget`].
    ///
    /// When replacing an already-attached model mid-request, rescales `self.predicted` by the ratio
    /// of expected chain acceptances (`new / old`) so a server-wide refit does not double-count
    /// against the per-request residual `logit_bias()`, while tiny warm refits preserve the residual.
    pub fn set_acceptance(&mut self, acceptance: Acceptance) {
        if let Some(old) = self.acceptance {
            if old != acceptance {
                let chain_expected = |acc: Acceptance| -> f32 {
                    let (mut reach, mut total) = (1.0f32, 0.0f32);
                    for pos in 0..VERIFY_BUDGET_POSITIONS {
                        reach *= acc.predict(0.75, pos, 1.0);
                        total += reach;
                    }
                    total
                };
                let e_old = chain_expected(old);
                let e_new = chain_expected(acceptance);
                if e_old > 1e-4 && e_new.is_finite() {
                    let ratio = (e_new / e_old).clamp(0.2, 5.0);
                    self.predicted = (self.predicted * ratio).max(0.25);
                }
            }
        }
        self.acceptance = Some(acceptance);
    }

    /// The attached online-calibrated [`Acceptance`] model, if any.
    pub fn acceptance(&self) -> Option<Acceptance> {
        self.acceptance
    }

    /// Calibrated conditional acceptance probability for raw draft probability `q` at proposal depth `pos` (`0..7`).
    /// Applies the per-request residual `self.logit_bias()` on top of the attached [`VerifyBudget`] [`Acceptance`]
    /// model (whose unbiased prediction is tracked by [`Self::prior_step_prob`], avoiding double-counting), or on top
    /// of [`Acceptance::LEGACY`] when no online model is attached.
    #[inline]
    pub fn step_prob(&self, q: f32, pos: usize) -> f32 {
        let base = self.acceptance.unwrap_or(Acceptance::LEGACY);
        base.predict_with_bias(q, pos, self.logit_bias(), 1.0)
    }

    /// Unbiased conditional acceptance probability for raw draft probability `q` at proposal depth `pos`,
    /// used to accumulate `predicted` so [`Self::logit_bias`] measures only the per-request residual.
    #[inline]
    pub fn prior_step_prob(&self, q: f32, pos: usize) -> f32 {
        let base = self.acceptance.unwrap_or(Acceptance::LEGACY);
        base.predict(q, pos, 1.0)
    }

    pub fn want_draft(&self) -> bool {
        self.plain_left == 0
    }

    /// Correction for a drafter that is right more or less often on this text than its probabilities say. It is far
    /// too sure of itself outside English and code.
    pub fn logit_bias(&self) -> f32 {
        (self.accepted / self.predicted.max(0.25)).ln().clamp(-2.0, 0.5)
    }

    /// How many drafts to verify, given the probability `reach[i]` that draft `i` is reached and accepted.
    pub fn width(&self, reach: &[f32]) -> usize {
        let rate = self.tokens / self.ms;
        let plain = 1.0 - rate * self.costs.target(0);
        let (mut best, mut best_k, mut tokens) = (plain, 0, 1.0);
        for (i, p) in reach.iter().enumerate() {
            tokens += p;
            let value = tokens - rate * self.costs.target(i + 1);
            if value >= best {
                (best, best_k) = (value, i + 1);
            }
        }
        best_k
    }

    /// Book a finished step: `k` drafts verified, `tokens` produced. `predicted` is the acceptance the drafter's own
    /// probabilities promised for those `k`.
    pub fn stepped(&mut self, drafted: bool, k: usize, tokens: usize, predicted: Option<f32>) {
        if !drafted && k == 0 {
            self.plain_left = self.plain_left.saturating_sub(1);
        }
        if k > 15 {
            return; // a wide lookup burst, which has no fixed cost
        }
        let ms = self.costs.target(k) + if drafted { self.costs.draft } else { 0.0 };
        if drafted && self.may_pause {
            // Against a plain step, with time valued at the recent rate.
            let worth = tokens as f32 - 1.0 - self.tokens / self.ms * (ms - self.costs.plain);
            self.worth += Self::WORTH_STEP * (worth - self.worth);
            if self.pause > 0 {
                // This was a probe. One that pays resumes drafting at once.
                self.pause = if worth > 0.0 { 0 } else { (2 * self.pause).min(Self::MAX_PAUSE) };
                if self.pause == 0 {
                    self.worth = self.worth.max(0.25);
                }
            } else if self.worth < 0.0 {
                self.pause = Self::PAUSE;
            }
            self.plain_left = self.pause;
        }
        self.tokens = Self::RATE_DECAY * self.tokens + tokens as f32;
        self.ms = Self::RATE_DECAY * self.ms + ms;
        if let Some(p) = predicted.filter(|_| k > 0) {
            self.accepted = 0.93 * self.accepted + 0.07 * (tokens as f32 - 1.0);
            self.predicted = 0.93 * self.predicted + 0.07 * p.max(0.1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const M5: StepCosts = StepCosts { plain: 15.0, draft: 4.0, verify: [19.0, 24.5, 36.0, 45.36] };

    /// Runs `steps` steps where every draft has this probability per token and `accept` of them hold.
    fn drafts_in(policy: &mut DraftPolicy, steps: usize, p: f32, accept: usize) -> usize {
        let mut n = 0;
        for _ in 0..steps {
            let drafted = policy.want_draft();
            let mut k = 0;
            if drafted {
                n += 1;
                let reach: Vec<f32> = (1..=7).map(|i| p.powi(i)).collect();
                k = policy.width(&reach);
            }
            policy.stepped(drafted, k, 1 + accept.min(k), None);
        }
        n
    }

    #[test]
    fn width_treats_the_draft_as_spent() {
        // At 1.4 tokens per 15 ms, one draft is worth verifying when p > 1.4 * (19 - 15) / 15 = 0.373.
        assert_eq!(DraftPolicy::new(M5, true).width(&[0.38]), 1);
        assert_eq!(DraftPolicy::new(M5, true).width(&[0.37]), 0);
        // Sure drafts fill the widest pass; a 0.01 tail draft is pruned because per-row MoE cost is non-zero.
        assert_eq!(DraftPolicy::new(M5, true).width(&[1.0; 7]), 7);
        assert_eq!(DraftPolicy::new(M5, true).width(&[1.0; 15]), 15);
        assert_eq!(DraftPolicy::new(M5, true).width(&[0.95, 0.9, 0.01]), 2);
        assert_eq!(DraftPolicy::new(M5, true).width(&[]), 0);
    }

    #[test]
    fn pauses_only_where_drafts_never_pay_and_recovers() {
        let mut good = DraftPolicy::new(M5, true);
        assert_eq!(drafts_in(&mut good, 500, 0.95, 6), 500);
        let mut p = DraftPolicy::new(M5, true);
        drafts_in(&mut p, 300, 0.05, 0);
        let probes = drafts_in(&mut p, 330, 0.05, 0);
        assert!((8..=12).contains(&probes), "{probes} drafts in 330 hopeless steps");
        // Within one probe interval of the text turning predictable, every step drafts again.
        assert!(drafts_in(&mut p, 33, 0.95, 6) >= 1);
        assert_eq!(drafts_in(&mut p, 100, 0.95, 6), 100);
        // Guessed costs never stop drafting, nor discard a draft.
        let mut guess = DraftPolicy::new(StepCosts::untimed(false), false);
        assert_eq!(drafts_in(&mut guess, 300, 0.05, 0), 300);
        assert!(guess.width(&[0.05]) >= 1);
    }

    /// The table is saved for good, so other work on the GPU for a moment must not make one kind of step look dear.
    #[test]
    fn a_short_load_leaves_the_timings_alone() {
        const QUIET: [f32; 6] = [14.7, 2.7, 19.1, 24.3, 6.0, 32.6];
        for start in (0..500).step_by(5) {
            let load = start as f32..start as f32 + 150.0;
            let mut clock = 0.0;
            let got = median_times::<6>(|kind| {
                let ms = QUIET[kind] * if load.contains(&clock) { 2.0 } else { 1.0 };
                clock += ms;
                Ok(ms)
            });
            assert_eq!(got.unwrap(), QUIET, "150 ms of load from {start} ms on");
        }
    }

    /// Whatever parses, however absurd: a width within the drafts, and drafting that always comes back.
    #[test]
    fn no_cost_table_breaks_the_policy() {
        let mut rng = crate::sample::Rng::new(7);
        for _ in 0..3000 {
            let mut v = [0.0f32; 6].map(|_| 10f32.powf(rng.next_f64() as f32 * 48.0 - 43.5));
            v[2..].sort_by(f32::total_cmp);
            let Some(costs) = StepCosts::from_values(v) else { continue };
            let mut p = DraftPolicy::new(costs, true);
            let mut paused = 0;
            for _ in 0..400 {
                let drafted = p.want_draft();
                let reach: Vec<f32> = (1..=15).map(|i| (rng.next_f64() as f32).powi(i)).collect();
                let k = if drafted { p.width(&reach) } else { 0 };
                assert!(k <= 15);
                p.stepped(drafted, k, 1 + (rng.next_f64() * (k + 1) as f64) as usize, drafted.then_some(1.0));
                paused = if drafted { 0 } else { paused + 1 };
                assert!(paused <= DraftPolicy::MAX_PAUSE, "{v:?} stopped drafting");
                assert!(p.logit_bias().is_finite());
            }
        }
    }

    #[test]
    fn costs_round_trip_and_reject_nonsense() {
        let t = CostTable::parse("15,4,19,24.5,36").unwrap();
        assert_eq!((t.greedy, t.sampled), (M5, M5));
        assert_eq!(CostTable::parse(&t.to_string()), Some(t));
        let t6 = CostTable::parse("15,4,19,24.5,36,45.36").unwrap();
        assert_eq!(t6, t);
        for bad in ["", "1,2,3", "15,4,19,24.5,NaN", "15,4,19,24.5,-36", "15,4,40,24.5,36", "15,4,19,24.5,36,30", "15,4,19,24.5,x"] {
            assert_eq!(CostTable::parse(bad), None, "{bad:?}");
        }
        let dir = std::env::temp_dir().join(format!("lunatic-costs-{}", std::process::id()));
        let file = dir.join("c.txt");
        assert_eq!(CostTable::load(&file, "a"), None);
        t.save(&file, "a").unwrap();
        let u = CostTable::parse("10,3,12,14,20").unwrap();
        u.save(&file, "b").unwrap();
        u.save(&file, "a").unwrap();
        assert_eq!((CostTable::load(&file, "a"), CostTable::load(&file, "b")), (Some(u), Some(u)));
        assert_eq!(std::fs::read_to_string(&file).unwrap().lines().count(), 2);
        std::fs::write(&file, "a garbage\n").unwrap();
        assert_eq!(CostTable::load(&file, "a"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn verify_budget_tree_labels_walk_and_skip_non_draft() {
        // Tree: 0 -> 1 (tok 10, accepted), 0 -> 2 (tok 20, rejected sibling),
        //       1 -> 3 (tok 30, rejected child of 1), 1 -> 4 (tok 40, accepted),
        //       2 -> 5 (tok 50, off-path — must NOT emit a label!),
        //       4 -> 6 (tok 60, lookup node raw_prob=NaN — must NOT emit a label!).
        let tokens = [1, 10, 20, 30, 40, 50, 60];
        let parents = [0, 0, 0, 1, 1, 2, 4];
        let raw_probs = [f32::NAN, 0.8, 0.15, 0.3, 0.6, 0.5, f32::NAN];
        let caps = [1.0, 1.0, 0.5, 1.0, 0.7, 1.0, 1.0];
        let path = [1usize, 4usize];
        let bonus = 99u32;

        let labels = VerifyBudget::tree_labels(&tokens, &parents, &raw_probs, &caps, &path, bonus);
        assert_eq!(labels.len(), 4, "expected labels for rows 1, 2, 3, 4 only: {labels:?}");
        assert_eq!((labels[0].position, labels[0].accepted, labels[0].cap), (0, true, 1.0));
        assert_eq!((labels[1].position, labels[1].accepted, labels[1].cap), (0, false, 0.5));
        assert_eq!((labels[2].position, labels[2].accepted, labels[2].cap), (1, false, 1.0));
        assert_eq!((labels[3].position, labels[3].accepted, labels[3].cap), (1, true, 0.7));
    }

    #[test]
    fn verify_budget_newton_fit_recovers_separable_regime_and_keeps_modes_separate() {
        let mut budget = VerifyBudget::new();
        assert_eq!(budget.acceptance(false), Acceptance::PRIOR);
        assert_eq!(budget.acceptance(true), Acceptance::PRIOR);

        // Greedy sees very high acceptance at pos 0..3; sampled sees low acceptance.
        let mut greedy_labels = Vec::new();
        let mut sampled_labels = Vec::new();
        for i in 0..40 {
            let pos = i % 4;
            greedy_labels.push(BudgetLabel { position: pos, feature: 0.5, accepted: i % 10 != 0, cap: 1.0 });
            sampled_labels.push(BudgetLabel { position: pos, feature: 0.5, accepted: i % 5 == 0, cap: 1.0 });
        }
        // Observe 64 cycles so automatic refit fires once (cycling through all 40 labels across pos 0..3).
        for c in 0..VerifyBudget::REFIT_CYCLES as usize {
            let i = (c * 2) % greedy_labels.len();
            budget.observe(&[(false, &greedy_labels[i..i + 2]), (true, &sampled_labels[i..i + 2])]);
        }
        let g = budget.acceptance(false);
        let s = budget.acceptance(true);
        assert!(g.predict(0.6, 0, 1.0) > Acceptance::PRIOR.predict(0.6, 0, 1.0) + 0.05, "greedy should calibrate up: {g:?}");
        assert!(s.predict(0.6, 0, 1.0) < Acceptance::PRIOR.predict(0.6, 0, 1.0) - 0.05, "sampled should calibrate down: {s:?}");
        // Verify ring buffer wrap at MAX_LABELS preserves oldest-first order.
        for _ in 0..120 {
            budget.observe(&[(false, &greedy_labels)]);
        }
        assert_eq!(budget.labels(false).len(), VerifyBudget::MAX_LABELS);
    }

    #[test]
    fn verify_budget_fit_respects_capped_labels() {
        // Labels capped at 0.25 with high feature logit should not push intercept/slope unboundedly.
        let labels: Vec<BudgetLabel> = (0..200)
            .map(|i| BudgetLabel { position: 0, feature: 4.0, accepted: i % 4 == 0, cap: 0.25 })
            .collect();
        let fitted = VerifyBudget::fit(&labels, Acceptance::PRIOR);
        assert_eq!(fitted, Acceptance::PRIOR, "fully capped labels must leave prior unchanged");
    }

    #[test]
    fn share_rows_calibrated_widens_3_lanes_to_24_when_jointly_profitable() {
        let costs = LanePassCosts::m5_pro_default();
        // Realistic code_gen / concurrent_3 reach where each lane has ~1.35 extra expected tokens in rows 5..8:
        // 16 rows (8+4+4) = (3.95 + 2.60 + 2.60) / (3.1 + 23.0 + 13*0.52) = 9.15 / 32.86 = 0.2785 tok/ms
        // 20 rows (8+8+4) = (3.95 + 3.95 + 2.60) / (3.1 + 26.8 + 17*0.52) = 10.50 / 38.74 = 0.2710 tok/ms (loses!)
        // 24 rows (8+8+8) = (3.95 + 3.95 + 3.95) / (3.1 + 27.6 + 21*0.52) = 11.85 / 41.62 = 0.2847 tok/ms (WINS!)
        let lane = [0.75, 0.50, 0.35, 0.40, 0.36, 0.32, 0.27];
        let rows = share_rows_calibrated(&[&lane, &lane, &lane], &costs, 32, false);
        assert_eq!(rows, vec![8, 8, 8], "joint 16->24 widening must beat 8+4+4 even though 8+8+4 loses: got {rows:?}");
    }

    #[test]
    fn share_rows_calibrated_stays_compact_on_low_confidence_and_packs_8_4_4_in_frags1() {
        let costs = LanePassCosts::m5_pro_default();
        // Low-confidence prose: stays compact inside FRAGS=1 (<= 12 pass width).
        let low = [0.40, 0.15, 0.05, 0.02, 0.01, 0.01, 0.01];
        let r_low = share_rows_calibrated(&[&low, &low, &low], &costs, 32, false);
        let w_low: usize = lane_slot_widths(&r_low).iter().sum();
        assert!(w_low <= 12, "low-confidence 3 lanes must stay <= 12 pass width, got {r_low:?} (w={w_low})");
        assert!(r_low.iter().all(|&r| r <= 3), "low tail rows must be pruned, got {r_low:?}");

        // One confident lane + two weak lanes: widens ONLY the confident lane into free FRAGS=1 slots.
        let high = [0.90, 0.80, 0.70, 0.55, 0.45, 0.35, 0.25];
        let r_mix = share_rows_calibrated(&[&high, &low, &low], &costs, 32, false);
        assert!(r_mix[0] >= 7, "confident lane should widen inside FRAGS=1, got {r_mix:?}");
        assert!(r_mix[1] <= 3 && r_mix[2] <= 3, "weak lanes stay compact, got {r_mix:?}");

        // verify_all honors max_pass_rows with balanced tight packing (`6+5+5=16` instead of rigid `8+4+4`).
        assert_eq!(share_rows_calibrated(&[&low, &low, &low], &costs, 32, true), vec![8, 8, 8]);
        assert_eq!(share_rows_calibrated(&[&low, &low, &low], &costs, 16, true), vec![6, 5, 5]);
    }

    #[test]
    fn lane_pass_costs_from_step_costs_and_observe_round_stable() {
        let mut c = LanePassCosts::from_step_costs(M5);
        assert!(c.pass_base_ms[4] > c.pass_base_ms[3], "FRAGS=2 jump at W=20");
        let before = c.pass_base_ms[3];
        // A huge 500 ms stall must be clamped and not blow up the cost table.
        c.observe_round(16, 3, 14, 3.0, 500.0);
        assert!(c.pass_base_ms[3] < before * 1.15, "stall must be damped: {before} -> {}", c.pass_base_ms[3]);
    }

    #[test]
    fn share_rows_calibrated_respects_prefix_order_on_non_monotonic_reach() {
        let costs = LanePassCosts::m5_pro_default();
        // Row 4 (0.90) sits behind rows 2-3 (0.01, 0.01). Because `truncate(n)` keeps a prefix,
        // `n = 3` only yields 1 + 0.90 + 0.01 = 1.91 expected tokens (0.0844 tok/ms), NOT 2.80!
        // The true prefix optimum is `n = 5` (1 + 0.90 + 0.01 + 0.01 + 0.90 = 2.82 / 25.68 ms = 0.1098 tok/ms).
        let non_mono = [0.90, 0.01, 0.01, 0.90];
        let rows = share_rows_calibrated(&[&non_mono], &costs, 32, false);
        assert_eq!(rows, vec![5], "must evaluate true prefix sum and pick n=5, got {rows:?}");
    }

    #[test]
    fn verify_budget_fit_is_finite_under_extreme_inputs() {
        let extreme = [
            BudgetLabel { position: 0, feature: 1.0e30, accepted: true, cap: 1.0 },
            BudgetLabel { position: 1, feature: -1.0e30, accepted: false, cap: 1.0 },
            BudgetLabel { position: 2, feature: 0.0, accepted: true, cap: 0.0 },
            BudgetLabel { position: 3, feature: 10.0, accepted: false, cap: 0.0 },
            BudgetLabel { position: 6, feature: -10.0, accepted: true, cap: 0.5 },
        ];
        let fitted = VerifyBudget::fit(&extreme, Acceptance::PRIOR);
        assert!(fitted.slope.is_finite(), "slope must be finite: {fitted:?}");
        assert!(fitted.intercepts.iter().all(|x| x.is_finite()), "intercepts must be finite: {fitted:?}");
    }

    #[test]
    fn lane_pass_costs_observe_round_never_inverts_frags2_cliff() {
        // Reproduce d15200d Run 1: startup sampled StepCosts on M5 Pro, followed by 600 rounds at W=16 taking 31.0 ms.
        let sc = StepCosts::from_values([14.917, 1.647, 16.467, 18.594, 21.735, 27.387]).unwrap();
        let mut c = LanePassCosts::from_step_costs(sc);
        for _ in 0..600 {
            c.observe_round(16, 3, 16, 3.1, 31.0);
        }
        assert!(
            c.pass_base_ms[4] >= c.pass_base_ms[3] + c.frags2_min_jump - 1e-4,
            "W=20 FRAGS=2 cliff must never invert below W=16 after W=16 observations: b16={:.2}, b20={:.2}",
            c.pass_base_ms[3],
            c.pass_base_ms[4],
        );
        for i in 1..8 {
            assert!(
                c.pass_base_ms[i] > c.pass_base_ms[i - 1],
                "pass_base_ms must stay strictly monotonic at {i}: {:?}",
                c.pass_base_ms
            );
        }
    }

    #[test]
    fn draft_policy_with_acceptance_tracks_per_request_residual() {
        let mut p = DraftPolicy::new(M5, true);
        let acc = Acceptance { slope: 0.75, intercepts: [0.3, -0.1, -0.4, -0.5, -0.5, -0.6, -0.4] };
        p.set_acceptance(acc);
        // Prior must match attached Acceptance (so predicted matches acc, giving zero double-counting on average text).
        assert!((p.prior_step_prob(0.6, 0) - acc.predict(0.6, 0, 1.0)).abs() < 1e-6);
        let baseline = p.step_prob(0.6, 0);
        // After a streak of harder-than-predicted steps, per-request residual logit_bias must pull step_prob down.
        for _ in 0..25 {
            p.stepped(true, 7, 1, Some(3.0));
        }
        assert!(
            p.step_prob(0.6, 0) < baseline - 0.05,
            "hard request must back off below server-wide Acceptance: baseline={baseline:.3}, after={:.3}",
            p.step_prob(0.6, 0)
        );
    }

    #[test]
    fn lane_pass_costs_observe_round_low_pass_ms_preserves_monotonicity_and_frags2_cliff() {
        for &w in &[20usize, 32usize] {
            let mut c = LanePassCosts::m5_pro_default();
            for _ in 0..200 {
                c.observe_round(w, 3, 12, 1.0, 1.0);
            }
            assert!(
                c.pass_base_ms[4] >= c.pass_base_ms[3] + c.frags2_min_jump - 1e-4,
                "W={w}: W=20 FRAGS=2 cliff collapsed under low pass_ms: {:?}",
                c.pass_base_ms
            );
            for i in 1..8 {
                assert!(
                    c.pass_base_ms[i] > c.pass_base_ms[i - 1],
                    "W={w}: pass_base_ms lost strict monotonicity at {i}: {:?}",
                    c.pass_base_ms
                );
            }
            assert!(c.pass_base_ms.iter().all(|v| v.is_finite() && *v >= 1.0));
        }
    }

    #[test]
    fn draft_policy_mid_request_refit_does_not_double_count_or_latch_pause() {
        // Cold server starting at PRIOR, q = 0.85, true acceptance = 42% (above M5 k=1 break-even ~37.3%).
        let mut vb = VerifyBudget::new();
        let mut p = DraftPolicy::new(M5, true);
        p.set_acceptance(vb.acceptance(false));
        let q = 0.85f32;
        let lq = (q / (1.0 - q)).ln();
        for round in 0..64usize {
            let accepted = (round * 42) % 100 < 42;
            let pred = p.prior_step_prob(q, 0);
            p.stepped(true, 1, 1 + usize::from(accepted), Some(pred));
            vb.observe_one(false, &[BudgetLabel { position: 0, feature: lq, accepted, cap: 1.0 }]);
            p.set_acceptance(vb.acceptance(false));
        }
        let after_refit = p.step_prob(q, 0);
        assert!(
            after_refit >= 0.40,
            "mid-request VerifyBudget refit double-counted negative shift: step_prob({q}, 0)={after_refit:.3}, acc={:?}, bias={:.3}",
            p.acceptance(),
            p.logit_bias(),
        );
        // Warm server: tiny nudge in Acceptance must preserve genuine per-request residual bias.
        let mut p2 = DraftPolicy::new(M5, true);
        let a0 = Acceptance { slope: 0.75, intercepts: [0.3, -0.1, -0.4, -0.5, -0.5, -0.6, -0.4] };
        p2.set_acceptance(a0);
        for _ in 0..25 {
            p2.stepped(true, 7, 1, Some(3.0));
        }
        let before_nudge = p2.step_prob(0.6, 0);
        let a1 = Acceptance { slope: 0.75, intercepts: [0.31, -0.1, -0.4, -0.5, -0.5, -0.6, -0.4] };
        p2.set_acceptance(a1);
        let after_nudge = p2.step_prob(0.6, 0);
        assert!(
            (after_nudge - before_nudge).abs() < 0.03,
            "tiny warm refit must preserve per-request residual: before={before_nudge:.3}, after={after_nudge:.3}"
        );
    }

    #[test]
    fn step_costs_target_interpolates_per_active_row_and_prunes_weak_tail() {
        let m5_real = StepCosts::from_values([14.445, 1.666, 16.211, 18.178, 21.886, 27.681]).unwrap();
        for k in 1..15 {
            assert!(
                m5_real.target(k + 1) > m5_real.target(k),
                "target({k})={} must be strictly less than target({})={}",
                m5_real.target(k),
                k + 1,
                m5_real.target(k + 1),
            );
        }
        // A 0.01 tail row inside an M=4 bucket must be pruned rather than padded on for "free".
        assert_eq!(DraftPolicy::new(m5_real, true).width(&[0.95, 0.90, 0.01]), 2);
        // Realistic M=16 tree with 11 good drafts and 4 weak tail drafts must pick an intermediate width (9..=13),
        // neither stuck at 7 nor blindly padding to 15.
        let reach = [0.85, 0.72, 0.60, 0.48, 0.40, 0.36, 0.32, 0.30, 0.28, 0.25, 0.22, 0.03, 0.02, 0.01, 0.01];
        let k = DraftPolicy::new(m5_real, true).width(&reach);
        assert!((9..=12).contains(&k), "expected intermediate M=16 width in 9..=12, got {k}");
    }

    #[test]
    fn lane_pass_costs_from_step_costs_uses_measured_frags2_step() {
        let m5_real = StepCosts::from_values([14.445, 1.666, 16.211, 18.178, 21.886, 27.681]).unwrap();
        let c = LanePassCosts::from_step_costs(m5_real);
        let jump = c.pass_base_ms[4] - c.pass_base_ms[3];
        assert!(
            (1.0..=2.2).contains(&jump),
            "16->20 FRAGS=2 base jump should reflect measured ~1.6ms, not fake ~4.4ms wall: got {jump:.2}ms"
        );
        assert!(
            c.frags2_min_jump <= 1.2,
            "frags2_min_jump must allow online observe_round to converge: got {:.2}ms",
            c.frags2_min_jump
        );
    }

    #[test]
    fn share_rows_calibrated_packs_6_5_5_in_frags1_for_three_equal_lanes() {
        let costs = LanePassCosts::m5_pro_default();
        // 3 equal lanes where rows 5-6 are profitable inside FRAGS=1 (<= 16 total rows),
        // while rows 7-8 are too weak to justify crossing into FRAGS=2 (W=20).
        // Rigid {4, 8} slots forced [8, 4, 4] (wasting 2 weak rows on lane 0 while capping lanes 1-2 at 4).
        // Tight variable packing packs [6, 5, 5] = 16 rows inside FRAGS=1!
        let lane = [0.85, 0.72, 0.60, 0.48, 0.35, 0.08, 0.04];
        let rows = share_rows_calibrated(&[&lane, &lane, &lane], &costs, 32, false);
        assert_eq!(rows, vec![6, 5, 5], "3 equal lanes must pack 6+5+5=16 in FRAGS=1, got {rows:?}");
    }

    #[test]
    fn share_rows_calibrated_packs_uneven_7_5_4_in_frags1() {
        let costs = LanePassCosts::m5_pro_default();
        // Uneven lanes: lane 0 strong through row 7, lane 1 strong through row 5, lane 2 strong through row 4.
        // Sum = 7 + 5 + 4 = 16 fits in W=16 (FRAGS=1) with zero wasted slots!
        let l0 = [0.92, 0.85, 0.78, 0.70, 0.62, 0.55, 0.05];
        let l1 = [0.88, 0.75, 0.62, 0.50, 0.06, 0.03, 0.01];
        let l2 = [0.82, 0.65, 0.48, 0.06, 0.03, 0.02, 0.01];
        let rows = share_rows_calibrated(&[&l0, &l1, &l2], &costs, 32, false);
        assert_eq!(rows, vec![7, 5, 4], "uneven lanes must pack 7+5+4=16 in FRAGS=1, got {rows:?}");
    }

    #[test]
    fn share_rows_calibrated_verify_all_and_slot_widths_respect_max_pass_rows() {
        let costs = LanePassCosts::m5_pro_default();
        let d7 = [0.5f32; 7];
        let d6 = [0.5f32; 6];
        let d4 = [0.5f32; 4];
        let d0: [f32; 0] = [];
        // All 5 reviewer counterexamples for `verify_all = true`:
        let cases: &[(&[&[f32]], usize)] = &[
            (&[&d7, &d7, &d0], 16),
            (&[&d7, &d7, &d7, &d7], 20),
            (&[&d7, &d7, &d7, &d0], 16),
            (&[&d7, &d4], 12),
            (&[&d7, &d6, &d4], 20),
            (&[&d7], 4),
            (&[&d7], 8),
            (&[&d7, &d7, &d7, &d7, &d7], 24),
        ];
        for &(reach, max_pass) in cases {
            for verify_all in [false, true] {
                let rows = share_rows_calibrated(reach, &costs, max_pass, verify_all);
                assert_eq!(rows.len(), reach.len());
                let slots = lane_slot_widths(&rows);
                let pass_w: usize = slots.iter().sum();
                assert!(
                    pass_w <= max_pass,
                    "L={} max_pass={max_pass} verify_all={verify_all}: rows={rows:?} slots={slots:?} pass_w={pass_w} > {max_pass}",
                    reach.len()
                );
                assert!(
                    rows.iter().zip(&slots).all(|(&r, &s)| r >= 1 && r <= s),
                    "rows {rows:?} exceeded slots {slots:?}"
                );
            }
        }
        // Edge cases: empty, NaN/negative reach, max_pass_rows < 4 * L.
        assert!(share_rows_calibrated(&[], &costs, 32, false).is_empty());
        assert!(lane_slot_widths(&[]).is_empty());
        let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0];
        let r_bad = share_rows_calibrated(&[&bad, &bad], &costs, 16, false);
        assert_eq!(r_bad, vec![1, 1]);
        let r_tiny = share_rows_calibrated(&[&d7, &d7, &d7], &costs, 8, true);
        assert!(r_tiny.iter().sum::<usize>() <= 8 && r_tiny.iter().all(|&r| r >= 1));
    }

    #[test]
    fn verify_budget_refits_early_at_cycle_16_for_cold_server() {
        let mut vb = VerifyBudget::new();
        let batch: Vec<BudgetLabel> = (0..6)
            .map(|i| BudgetLabel { position: i % 4, feature: 0.0, accepted: true, cap: 1.0 })
            .collect();
        for _ in 0..16 {
            vb.observe_one(true, &batch);
        }
        assert!(
            vb.acceptance(true).predict(0.5, 0, 1.0) > Acceptance::PRIOR.predict(0.5, 0, 1.0) + 0.05,
            "cold server must refit early by cycle 16: got {:?}",
            vb.acceptance(true)
        );
    }

    #[test]
    fn lookup_acceptance_prior_needs_draft_and_online_observe() {
        let mut la = LookupAcceptance::new();
        // Bucket boundaries match Splash 1.9.3: 3, 4-7, 8-15, 16-31, 32-63, >=64; depths 0, 1, 2-3, 4-7, 8-15, >=16.
        assert_eq!(LookupAcceptance::length_bucket(3), 0);
        assert_eq!(LookupAcceptance::length_bucket(7), 1);
        assert_eq!(LookupAcceptance::length_bucket(8), 2);
        assert_eq!(LookupAcceptance::length_bucket(31), 3);
        assert_eq!(LookupAcceptance::length_bucket(63), 4);
        assert_eq!(LookupAcceptance::length_bucket(64), 5);
        assert_eq!(LookupAcceptance::depth_bucket(0), 0);
        assert_eq!(LookupAcceptance::depth_bucket(1), 1);
        assert_eq!(LookupAcceptance::depth_bucket(3), 2);
        assert_eq!(LookupAcceptance::depth_bucket(7), 3);
        assert_eq!(LookupAcceptance::depth_bucket(15), 4);
        assert_eq!(LookupAcceptance::depth_bucket(16), 5);
        assert!((la.rate(false, 64, 16, LookupAgreement::Unknown) - 0.999).abs() < 1e-6);

        // Medium matches (16..63) still need the drafter for a 16-row verify cycle; length >= 64 skips it!
        assert!(LookupAcceptance::needs_draft(&la.chances(true, 16, 15), 16));
        assert!(LookupAcceptance::needs_draft(&la.chances(true, 32, 15), 16));
        assert!(!LookupAcceptance::needs_draft(&la.chances(true, 64, 15), 16));
        // Short chain cannot fill 16 rows without the drafter even at match_len == 64.
        assert!(LookupAcceptance::needs_draft(&la.chances(true, 64, 8), 16));

        // Observing rejections on sampled mode pulls down BOTH the observed agreement AND Unknown for sampled only.
        let before_g = la.rate(false, 16, 0, LookupAgreement::Absent);
        let before_s_abs = la.rate(true, 16, 0, LookupAgreement::Absent);
        let before_s_unk = la.rate(true, 16, 0, LookupAgreement::Unknown);
        for _ in 0..10 {
            la.observe(true, 16, &[LookupAgreement::Absent, LookupAgreement::Top], 0);
        }
        assert!((la.rate(false, 16, 0, LookupAgreement::Absent) - before_g).abs() < 1e-6, "greedy table must stay untouched");
        assert!(la.rate(true, 16, 0, LookupAgreement::Absent) < before_s_abs - 0.10);
        assert!(la.rate(true, 16, 0, LookupAgreement::Unknown) < before_s_unk - 0.40);
    }

    #[test]
    fn lookup_acceptance_tree_outcome_walks_accepted_and_stops_on_pruned_or_rejected() {
        // Tree: 0 -> 1 (tok 10, Top), 0 -> 2 (tok 20, None), 1 -> 3 (tok 30, Candidate), 3 -> 4 (tok 40, Absent)
        let tokens = [1, 10, 20, 30, 40];
        let parents = [0, 0, 0, 1, 3];
        let agrees = [None, Some(LookupAgreement::Top), None, Some(LookupAgreement::Candidate), Some(LookupAgreement::Absent)];

        // Chain [10, 30, 40, 50]: 10 accepted, 30 accepted, 40 rejected (bonus = 99), 50 not in tree.
        let out = LookupAcceptance::tree_outcome(&[10, 30, 40, 50], &tokens, &parents, &agrees, &[1, 3], 99);
        assert_eq!(out.accepted, 2);
        assert_eq!(
            out.verified,
            vec![LookupAgreement::Top, LookupAgreement::Candidate, LookupAgreement::Absent]
        );

        // Chain [10, 30, 999]: 999 not in tree -> stops after 10 and 30 (both accepted!).
        let out2 = LookupAcceptance::tree_outcome(&[10, 30, 999], &tokens, &parents, &agrees, &[1, 3], 99);
        assert_eq!(out2.accepted, 2);
        assert_eq!(out2.verified, vec![LookupAgreement::Top, LookupAgreement::Candidate]);

        // Untagged drafted nodes (`node_agreements[child] == None`) must NOT be silently promoted to `Unknown`.
        let out_untagged = LookupAcceptance::tree_outcome(&[20], &tokens, &parents, &agrees, &[2], 99);
        assert_eq!(out_untagged.accepted, 0);
        assert!(out_untagged.verified.is_empty(), "untagged node must not be observed as Unknown: {out_untagged:?}");
    }
}
