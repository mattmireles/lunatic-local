//! Splash 1.9.3–style prefill/decode interleaving scheduler core.
//!
//! Adapted from Splash 1.9.3 (`runtime/engine/Scheduler.{hpp,cpp}`, Apache-2.0):
//! - `decode_debt_ms` accounting (`LUNATIC_DECODE_SHARE`, default `0.5`; `0.0` = strict alternation;
//!   debt clears whenever zero active decoders remain).
//! - Adaptive contended prefill chunk sizing targeting `LUNATIC_DECODE_GAP_MS` (default `500 ms`,
//!   floor `512` rows up to `max_chunk`; uncontended uses full `max_chunk`; optional explicit
//!   override via `LUNATIC_GLIMMER_CONTENDED_CHUNK`).
//! - Shortest-remaining-prefill-first selection with anti-starvation overtake credit and a
//!   long-prompt share (`0.35`) so warm/short agent deltas finish in one wave while long cold
//!   prefills cannot starve indefinitely.

/// Default decode time owed per unit of contended prefill time (`--decode-share`).
pub const DEFAULT_DECODE_SHARE: f64 = 0.5;
/// Default target maximum decode gap during contended prefill (`--decode-gap`, milliseconds).
pub const DEFAULT_DECODE_GAP_MS: f64 = 500.0;
/// Minimum rows in a contended prefill chunk (`kFloorRows = 512`, clamped to `max_chunk`).
pub const DEFAULT_FLOOR_ROWS: usize = 512;
/// Share of prefill time overdue long prompts may claim ahead of shorter prompts.
pub const DEFAULT_LONG_PROMPT_SHARE: f64 = 0.35;
/// Maximum number of peer lanes counted toward the overdue overtake threshold.
pub const DEFAULT_OVERTAKE_LANES: usize = 8;
/// Hard ceiling on overtake wait before a long prompt becomes overdue (milliseconds).
pub const MAX_OVERTAKEN_MS: f64 = 120_000.0;
/// Row alignment granularity for adaptive contended prefill chunks.
const CHUNK_ALIGN_ROWS: usize = 64;
/// EWMA smoothing factor for observed prefill `ms_per_row`.
const MS_PER_ROW_ALPHA: f64 = 0.35;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkKind {
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Debug)]
pub struct InterleaveConfig {
    pub decode_share: f64,
    pub decode_gap_ms: f64,
    pub floor_rows: usize,
    pub long_prompt_share: f64,
    pub max_lanes: usize,
    pub contended_chunk_override: Option<usize>,
}

impl Default for InterleaveConfig {
    fn default() -> Self {
        Self {
            decode_share: DEFAULT_DECODE_SHARE,
            decode_gap_ms: DEFAULT_DECODE_GAP_MS,
            floor_rows: DEFAULT_FLOOR_ROWS,
            long_prompt_share: DEFAULT_LONG_PROMPT_SHARE,
            max_lanes: 4,
            contended_chunk_override: None,
        }
    }
}

fn parse_env_f64(var: &str, min_inclusive: f64, allow_zero: bool) -> Option<f64> {
    let raw = std::env::var(var).ok()?;
    let val: f64 = raw.trim().parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    if allow_zero {
        (val >= min_inclusive).then_some(val)
    } else {
        (val > min_inclusive).then_some(val)
    }
}

impl InterleaveConfig {
    /// Load shared scheduling knobs from `LUNATIC_DECODE_SHARE` (default `0.5`) and
    /// `LUNATIC_DECODE_GAP_MS` (default `500.0`).
    pub fn from_env(max_lanes: usize) -> Self {
        let decode_share =
            parse_env_f64("LUNATIC_DECODE_SHARE", 0.0, true).unwrap_or(DEFAULT_DECODE_SHARE);
        let decode_gap_ms =
            parse_env_f64("LUNATIC_DECODE_GAP_MS", 0.0, false).unwrap_or(DEFAULT_DECODE_GAP_MS);
        Self {
            decode_share,
            decode_gap_ms,
            floor_rows: DEFAULT_FLOOR_ROWS,
            long_prompt_share: DEFAULT_LONG_PROMPT_SHARE,
            max_lanes: max_lanes.max(1),
            contended_chunk_override: None,
        }
    }

    /// Load shared scheduling knobs plus Glimmer's optional explicit contended chunk override
    /// (`LUNATIC_GLIMMER_CONTENDED_CHUNK`).
    pub fn from_env_glimmer(max_lanes: usize) -> Self {
        let mut cfg = Self::from_env(max_lanes);
        cfg.contended_chunk_override = std::env::var("LUNATIC_GLIMMER_CONTENDED_CHUNK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0);
        cfg
    }
}

/// Snapshot of one pending prefill lane for priority ordering and overtake accounting.
#[derive(Clone, Copy, Debug)]
pub struct PrefillLaneView {
    pub order: u64,
    pub remaining_rows: usize,
    pub overtaken_ms: f64,
}

#[derive(Clone, Debug)]
pub struct InterleaveState {
    config: InterleaveConfig,
    decode_debt_ms: f64,
    last_work: Option<WorkKind>,
    ms_per_row_ema: Option<f64>,
    long_prompt_credit_ms: f64,
    since_last_prefill_ms: f64,
}

impl InterleaveState {
    pub fn new(config: InterleaveConfig) -> Self {
        Self {
            config,
            decode_debt_ms: 0.0,
            last_work: None,
            ms_per_row_ema: None,
            long_prompt_credit_ms: 0.0,
            since_last_prefill_ms: 0.0,
        }
    }

    pub fn config(&self) -> InterleaveConfig {
        self.config
    }

    pub fn decode_debt_ms(&self) -> f64 {
        self.decode_debt_ms
    }

    /// Drop any accrued decode debt when no active decoders remain so pending prefills never stall.
    pub fn clear_debt_if_no_decoders(&mut self, has_decoders: bool) {
        if !has_decoders {
            self.decode_debt_ms = 0.0;
        }
    }

    /// Drop any accumulated decode time when no prefill lanes were waiting so newly admitted
    /// prompts never inherit prior decode-only idle periods into `overtaken_ms`.
    pub fn clear_prefill_wait_if_idle(&mut self, has_prefill: bool) {
        if !has_prefill {
            self.since_last_prefill_ms = 0.0;
        }
    }

    /// Choose the next unit of work given whether any prefill lanes and/or decode lanes are ready.
    pub fn next_work(&self, has_prefill: bool, has_decode: bool) -> Option<WorkKind> {
        match (has_prefill, has_decode) {
            (false, false) => None,
            (true, false) => Some(WorkKind::Prefill),
            (false, true) => Some(WorkKind::Decode),
            (true, true) => {
                if self.decode_debt_ms > 0.0 {
                    Some(WorkKind::Decode)
                } else if self.last_work == Some(WorkKind::Decode) {
                    Some(WorkKind::Prefill)
                } else {
                    Some(WorkKind::Decode)
                }
            }
        }
    }

    /// Compute the row budget for the next prefill wave.
    ///
    /// Uncontended prefills use the full `max_chunk`. Contended prefills target `decode_gap_ms`
    /// based on observed per-row prefill latency, floored at `floor_rows` (clamped to `max_chunk`)
    /// unless an explicit `contended_chunk_override` is configured.
    pub fn prefill_chunk_rows(&self, max_chunk: usize, contended: bool) -> usize {
        if max_chunk == 0 {
            return 0;
        }
        if !contended {
            return max_chunk;
        }
        if let Some(ov) = self.config.contended_chunk_override {
            let min_ov = CHUNK_ALIGN_ROWS.min(max_chunk);
            return ov.clamp(min_ov, max_chunk);
        }
        let floor = self.config.floor_rows.max(1).min(max_chunk);
        let Some(ms_per_row) = self.ms_per_row_ema else {
            return floor;
        };
        if !ms_per_row.is_finite() || ms_per_row <= 0.0 {
            return floor;
        }
        let raw = (self.config.decode_gap_ms / ms_per_row).floor() as usize;
        let aligned = if raw >= CHUNK_ALIGN_ROWS {
            (raw / CHUNK_ALIGN_ROWS) * CHUNK_ALIGN_ROWS
        } else {
            raw
        };
        aligned.clamp(floor, max_chunk)
    }

    /// Record completion of one prefill wave (`rows` tokens in `wall_ms` milliseconds).
    pub fn record_prefill(&mut self, rows: usize, wall_ms: f64, contended: bool) {
        self.last_work = Some(WorkKind::Prefill);
        if wall_ms.is_finite() && wall_ms > 0.0 {
            if rows > 0 {
                let sample = wall_ms / rows as f64;
                if sample.is_finite() && sample > 0.0 {
                    self.ms_per_row_ema = Some(match self.ms_per_row_ema {
                        Some(prev) => prev * (1.0 - MS_PER_ROW_ALPHA) + sample * MS_PER_ROW_ALPHA,
                        None => sample,
                    });
                }
            }
            if contended {
                self.decode_debt_ms += self.config.decode_share * wall_ms;
            } else {
                self.decode_debt_ms = 0.0;
            }
        }
    }

    /// Record completion of one decode step (`wall_ms` milliseconds).
    pub fn record_decode(&mut self, wall_ms: f64) {
        self.last_work = Some(WorkKind::Decode);
        if wall_ms.is_finite() && wall_ms > 0.0 {
            self.decode_debt_ms = (self.decode_debt_ms - wall_ms).max(0.0);
            self.since_last_prefill_ms += wall_ms;
        }
    }

    /// Overtake time (ms) a pending lane must endure before it becomes overdue and leads ahead of
    /// shorter arrivals (Splash `Scheduler::overdueAfter`).
    pub fn overdue_after_ms(&self, remaining_rows: usize) -> f64 {
        let others = self
            .config
            .max_lanes
            .min(DEFAULT_OVERTAKE_LANES)
            .saturating_sub(1)
            .max(1) as f64;
        let units = others * self.config.decode_gap_ms * (1.0 + self.config.decode_share);
        let ms_per_row = self
            .ms_per_row_ema
            .unwrap_or(self.config.decode_gap_ms / self.config.floor_rows.max(1) as f64);
        let rest_ms = remaining_rows as f64 * ms_per_row;
        units.max((others * rest_ms).min(MAX_OVERTAKEN_MS))
    }

    /// Whether `lane` is currently eligible to lead as an overdue prompt.
    pub fn is_overdue(&self, lane: PrefillLaneView, chunk_rows: usize) -> bool {
        let long_prompt = lane.remaining_rows > chunk_rows;
        lane.overtaken_ms >= self.overdue_after_ms(lane.remaining_rows)
            && (self.long_prompt_credit_ms >= 0.0 || !long_prompt)
    }

    /// Return indices into `lanes` sorted in execution order:
    /// 1. Overdue lanes (oldest `order` first)
    /// 2. Non-overdue lanes by shortest `remaining_rows` first, ties broken by oldest `order`.
    pub fn order_prefill_lanes(&self, lanes: &[PrefillLaneView], chunk_rows: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..lanes.len()).collect();
        order.sort_by(|&a, &b| {
            let la = lanes[a];
            let lb = lanes[b];
            let oa = self.is_overdue(la, chunk_rows);
            let ob = self.is_overdue(lb, chunk_rows);
            ob.cmp(&oa)
                .then_with(|| {
                    if !oa {
                        la.remaining_rows.cmp(&lb.remaining_rows)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| la.order.cmp(&lb.order))
        });
        order
    }

    /// Update `overtaken_ms` for every pending lane and `long_prompt_credit_ms` after a wave runs.
    /// `served_rows[i]` is the number of rows consumed for `lanes[i]` in this wave (`0` if not served).
    pub fn account_overtake(
        &mut self,
        lanes: &mut [PrefillLaneView],
        served_rows: &[usize],
        wave_ms: f64,
        _chunk_rows: usize,
        leader_was_overdue_long: bool,
    ) {
        if !wave_ms.is_finite() || wave_ms <= 0.0 {
            return;
        }
        let total_rows: usize = served_rows.iter().copied().sum();
        if total_rows == 0 {
            return;
        }
        let turn_ms = wave_ms + std::mem::take(&mut self.since_last_prefill_ms);
        let youngest_served = lanes
            .iter()
            .zip(served_rows)
            .filter(|&(_, &r)| r > 0)
            .map(|(l, _)| l.order)
            .max()
            .unwrap_or(0);
        for (lane, &rows) in lanes.iter_mut().zip(served_rows) {
            if rows > 0 {
                let share = turn_ms * (rows as f64 / total_rows as f64);
                lane.overtaken_ms = (lane.overtaken_ms - share).max(0.0);
            } else if lane.order < youngest_served {
                lane.overtaken_ms += turn_ms;
            }
        }
        let taken = if leader_was_overdue_long { wave_ms } else { 0.0 };
        self.long_prompt_credit_ms =
            (self.long_prompt_credit_ms + self.config.long_prompt_share * wave_ms - taken).min(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_debt_default_half_share_and_clearing_without_decoders() {
        let mut st = InterleaveState::new(InterleaveConfig::default());
        assert_eq!(st.decode_debt_ms(), 0.0);

        // Uncontended prefill accrues zero decode debt.
        st.record_prefill(1024, 400.0, false);
        assert_eq!(st.decode_debt_ms(), 0.0);

        // Contended prefill of 500 ms accrues 0.5 * 500 = 250 ms of decode debt.
        st.record_prefill(512, 500.0, true);
        assert!((st.decode_debt_ms() - 250.0).abs() < 1e-6);

        // While debt > 0, decode runs ahead of prefill.
        assert_eq!(st.next_work(true, true), Some(WorkKind::Decode));
        st.record_decode(100.0);
        assert!((st.decode_debt_ms() - 150.0).abs() < 1e-6);
        assert_eq!(st.next_work(true, true), Some(WorkKind::Decode));

        // Paying off debt lets prefill run next (last_work == Decode).
        st.record_decode(200.0);
        assert_eq!(st.decode_debt_ms(), 0.0);
        assert_eq!(st.next_work(true, true), Some(WorkKind::Prefill));

        // If decoders finish mid-prefill while debt > 0, debt clears and prefill does not deadlock.
        st.record_prefill(512, 400.0, true);
        assert!(st.decode_debt_ms() > 0.0);
        st.clear_debt_if_no_decoders(false);
        assert_eq!(st.decode_debt_ms(), 0.0);
        assert_eq!(st.next_work(true, false), Some(WorkKind::Prefill));
        assert_eq!(st.next_work(false, false), None);
    }

    #[test]
    fn decode_share_zero_strictly_alternates() {
        let cfg = InterleaveConfig {
            decode_share: 0.0,
            ..Default::default()
        };
        let mut st = InterleaveState::new(cfg);

        // Initial tie with both ready prefers Decode, then strictly alternates Prefill <-> Decode.
        assert_eq!(st.next_work(true, true), Some(WorkKind::Decode));
        st.record_decode(40.0);
        assert_eq!(st.next_work(true, true), Some(WorkKind::Prefill));
        st.record_prefill(512, 600.0, true);
        assert_eq!(st.decode_debt_ms(), 0.0);
        assert_eq!(st.next_work(true, true), Some(WorkKind::Decode));
        st.record_decode(40.0);
        assert_eq!(st.next_work(true, true), Some(WorkKind::Prefill));
    }

    #[test]
    fn contended_chunk_sizing_targets_decode_gap_with_512_floor_and_uncontended_full_chunk() {
        let cfg = InterleaveConfig {
            decode_gap_ms: 500.0,
            floor_rows: 512,
            ..Default::default()
        };
        let mut st = InterleaveState::new(cfg);

        // Uncontended always uses full max_chunk.
        assert_eq!(st.prefill_chunk_rows(1024, false), 1024);
        // Contended before any observation starts conservatively at floor (512).
        assert_eq!(st.prefill_chunk_rows(1024, true), 512);
        // Smaller max_chunk clamps floor cleanly.
        assert_eq!(st.prefill_chunk_rows(256, true), 256);

        // Observe 0.7 ms/row (~1428 tok/s): 500 / 0.7 = 714 -> 64-aligned 704 rows.
        st.record_prefill(512, 512.0 * 0.7, true);
        let c1 = st.prefill_chunk_rows(1024, true);
        assert!((512..=768).contains(&c1), "expected ~704 rows, got {c1}");
        assert_eq!(c1 % 64, 0);
        assert_eq!(st.prefill_chunk_rows(1024, false), 1024);

        // Observe slow long-ctx 2.0 ms/row: 500 / 2.0 = 250 -> floored at 512 rows.
        for _ in 0..8 {
            st.record_prefill(512, 512.0 * 2.0, true);
        }
        assert_eq!(st.prefill_chunk_rows(1024, true), 512);

        // Observe fast 0.2 ms/row: 500 / 0.2 = 2500 -> capped at max_chunk (1024).
        for _ in 0..12 {
            st.record_prefill(1024, 1024.0 * 0.2, true);
        }
        assert_eq!(st.prefill_chunk_rows(1024, true), 1024);

        // Explicit contended override wins when contended, but uncontended still uses max_chunk.
        let ov_st = InterleaveState::new(InterleaveConfig {
            contended_chunk_override: Some(384),
            ..cfg
        });
        assert_eq!(ov_st.prefill_chunk_rows(1024, true), 384);
        assert_eq!(ov_st.prefill_chunk_rows(1024, false), 1024);
    }

    #[test]
    fn shortest_remaining_first_and_long_prompt_anti_starvation_overtake_credit() {
        let cfg = InterleaveConfig {
            decode_share: 0.5,
            decode_gap_ms: 500.0,
            floor_rows: 512,
            long_prompt_share: 0.35,
            max_lanes: 4,
            contended_chunk_override: None,
        };
        let mut st = InterleaveState::new(cfg);
        // Seed ms_per_row ~ 0.5 ms/row so rest_ms for a 4096-row prompt is ~2048 ms.
        st.record_prefill(1024, 512.0, false);

        let mut lanes = vec![
            PrefillLaneView { order: 1, remaining_rows: 4096, overtaken_ms: 0.0 },
            PrefillLaneView { order: 2, remaining_rows: 200, overtaken_ms: 0.0 },
            PrefillLaneView { order: 3, remaining_rows: 800, overtaken_ms: 0.0 },
        ];
        // Non-overdue: shortest remaining first -> [1 (200), 2 (800), 0 (4096)].
        assert_eq!(st.order_prefill_lanes(&lanes, 512), vec![1, 2, 0]);

        // Repeatedly let newer short arrivals overtake the older long prompt (order 1).
        let threshold = st.overdue_after_ms(lanes[0].remaining_rows);
        assert!(threshold >= 2000.0 && threshold <= MAX_OVERTAKEN_MS);
        let mut steps = 0usize;
        while !st.is_overdue(lanes[0], 512) {
            steps += 1;
            assert!(steps < 50, "long prompt must become overdue in bounded waves");
            st.record_decode(250.0);
            // Newer arrival (order 2) served 200 rows; older lane 0 served 0 rows.
            st.account_overtake(&mut lanes, &[0, 200, 0], 500.0, 512, false);
        }
        // Now lane 0 is overdue and MUST jump ahead of shorter lanes!
        let ord = st.order_prefill_lanes(&lanes, 512);
        assert_eq!(ord[0], 0, "overdue long prompt must lead ahead of shorter arrivals");

        // Running one overdue long wave consumes long_prompt_credit so it paces at ~35% share
        // and lets short prompts run again instead of monopolizing 100% of waves.
        st.account_overtake(&mut lanes, &[512, 0, 0], 500.0, 512, true);
        assert!(
            !st.is_overdue(lanes[0], 512),
            "long prompt should yield to shorter arrivals while long_prompt_credit < 0"
        );
        // After two short waves (1000 ms * 0.35 = 350 ms >= 325 ms deficit), credit recovers and
        // the overdue long prompt leads again!
        st.account_overtake(&mut lanes, &[0, 200, 0], 500.0, 512, false);
        st.account_overtake(&mut lanes, &[0, 200, 0], 500.0, 512, false);
        assert!(
            st.is_overdue(lanes[0], 512),
            "long prompt credit must recover so it makes steady progress"
        );
    }

    #[test]
    fn decode_only_idle_period_does_not_falsely_make_new_long_prompt_overdue() {
        let mut st = InterleaveState::new(InterleaveConfig::default());
        // Seed ms_per_row ~ 0.5 ms/row.
        st.record_prefill(1024, 512.0, false);
        // 60 seconds of pure decoding with no prefill lanes waiting.
        for _ in 0..120 {
            st.record_decode(500.0);
        }
        // Scheduler clears idle prefill wait right before admitting new prefill lanes.
        st.clear_prefill_wait_if_idle(false);
        // Two brand-new requests arrive: long cold (order 1) and shorter warm (order 2).
        let mut lanes = vec![
            PrefillLaneView { order: 1, remaining_rows: 16_000, overtaken_ms: 0.0 },
            PrefillLaneView { order: 2, remaining_rows: 600, overtaken_ms: 0.0 },
        ];
        // Wave 1 serves only lane 1 (512 rows in 400 ms); lane 0 waited only 400 ms, not 60.4 s!
        st.account_overtake(&mut lanes, &[0, 512], 400.0, 512, false);
        assert!(
            lanes[0].overtaken_ms < 2_000.0,
            "new long prompt must not inherit 60s of prior idle decode time: got {} ms",
            lanes[0].overtaken_ms
        );
        assert!(
            !st.is_overdue(lanes[0], 512),
            "brand-new long prompt must not immediately become overdue on wave 1"
        );
    }

    #[test]
    fn prefill_chunk_rows_never_returns_zero_when_floor_is_zero() {
        let cfg = InterleaveConfig {
            floor_rows: 0,
            decode_gap_ms: 1.0,
            ..Default::default()
        };
        let mut st = InterleaveState::new(cfg);
        st.record_prefill(10, 100.0, true); // 10 ms/row -> raw = 0
        assert!(
            st.prefill_chunk_rows(1024, true) >= 1,
            "prefill_chunk_rows must never return 0 when max_chunk > 0"
        );
    }
}
