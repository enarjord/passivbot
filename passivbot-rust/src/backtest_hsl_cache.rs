//! Disposable simulator-only shortcuts over immutable, ordered execution facts.
//! A miss returns to the shared best-effort reconstruction; it never reuses
//! permission after an input change.
use super::hsl_runtime::{Scope, SignalSettings};
use super::*;
use crate::hsl_controller::Action;

pub(super) type Cutoffs =
    std::collections::BTreeMap<(Option<usize>, Option<usize>), (usize, Option<(i64, usize)>)>;

pub(super) type Traces = std::collections::BTreeMap<(Option<usize>, Option<usize>), Trace>;
pub(super) type Slides = std::collections::BTreeMap<(Option<usize>, Option<usize>), Slide>;

/// Diagnostics derived only from retained executions and current positions.
/// While neither changes, sliding the lookback window cannot add or remove
/// them. Price, timing and numeric diagnostics can, so they disable reuse.
const SLIDE_STABLE_REASONS: &[&str] = &[
    "cohort_cashflow_peak",
    "current_basis_reconciliation",
    "current_flat_timestamp_estimate",
    "current_quantity_reconciliation",
    "estimated_current_opening",
    "estimated_entry_peak",
    "estimated_fill_price",
    "estimated_opening_basis",
    "estimated_opening_quantity",
    "estimated_realized_pnl",
    "invalid_quantity",
    "local_basis_reconciliation",
    "local_quantity_reconciliation",
    "quantity_roundoff",
    "unknown_fee",
];

/// The exact shared-controller trace of the latest minute-close evaluation.
///
/// When no selected execution enters or leaves the lookback window, a fresh
/// reconstruction one minute later differs from this trace in exactly three
/// ways: samples before the new window start drop out, the previous endpoint
/// becomes an ordinary historical sample valued at the reconstructed
/// post-execution inventory, and the new endpoint is valued at the current
/// position and mark. Building that trace directly replaces the per-pair price
/// tape reconstruction; the unchanged shared controller still decides.
pub(super) struct Slide {
    now: i64,
    start: i64,
    fill_count: usize,
    /// Validity of every scope coin at the evaluated bar.
    valid: Vec<(usize, bool)>,
    /// Reconstructed pairs in shared-composer order, with their dataset coin.
    pairs: Vec<(usize, crate::hsl_evaluator::SlidePair)>,
    /// The composer replaced the current episode with an estimated singleton.
    collapsed: bool,
    episodes: Vec<crate::hsl_controller::Episode>,
    reasons: std::collections::BTreeSet<String>,
}
pub(super) struct Trace {
    episodes: Vec<crate::hsl_controller::Episode>,
    realized: crate::hsl_sum::CurrencySum,
    cashflow: f64,
    fill_count: usize,
    reference: Option<f64>,
}
impl Trace {
    fn append(&mut self, now: i64, upnl: f64, exposed: bool) {
        let episode = self.episodes.last_mut().unwrap();
        if !exposed {
            episode.points.truncate(1);
        }
        episode.points.push(crate::hsl_controller::Point {
            timestamp: now,
            pnl: self.cashflow,
            upnl,
            exposed,
            flatten: false,
            cashflow_reference_delta: None,
        });
    }
}

impl Backtest<'_> {
    /// Find the flat prefix immediately before the only episode that can
    /// authorize current panic/cooldown. Simulator executions are globally ordered
    /// and carry the authoritative post-fill position, so no episode inference is
    /// needed here. Cache loss just repeats this factual reverse walk.
    pub(super) fn hsl_history_cutoff(
        &mut self,
        side: Option<usize>,
        coin: Option<usize>,
    ) -> Option<(i64, usize)> {
        let key = (side, coin);
        if let Some((count, cutoff)) = self.hsl_cutoffs.get(&key) {
            // Only executions belonging to this scope can change its flat
            // boundary. Other sides/coins leave the selected positions intact.
            if *count <= self.fills.len()
                && self.fills[*count..].iter().all(|fill| {
                    let s = if fill.order_type.is_long() {
                        LONG
                    } else {
                        SHORT
                    };
                    side.is_some_and(|v| v != s)
                        || coin.is_some_and(|c| self.backtest_params.coins[c] != fill.coin)
                })
            {
                let cutoff = *cutoff;
                let cutoff = cutoff.map(|(timestamp, consumed)| {
                    // No selected execution has ever occurred: advance the
                    // fill-only prefix without changing the lookback timestamp.
                    if timestamp == i64::MIN {
                        (timestamp, self.fills.len())
                    } else {
                        (timestamp, consumed)
                    }
                });
                self.hsl_cutoffs.insert(key, (self.fills.len(), cutoff));
                return cutoff;
            }
        }
        let mut sizes = [
            self.positions
                .long
                .iter()
                .map(|p| p.size)
                .collect::<Vec<_>>(),
            self.positions
                .short
                .iter()
                .map(|p| p.size)
                .collect::<Vec<_>>(),
        ];
        let selected =
            |s: usize, c: usize| side.is_none_or(|v| v == s) && coin.is_none_or(|v| v == c);
        let mut exposed = (0..self.n_coins)
            .map(|c| {
                [LONG, SHORT]
                    .into_iter()
                    .filter(|&s| selected(s, c) && sizes[s][c] != 0.0)
                    .count()
            })
            .sum::<usize>();
        // Flat now: keep its just-completed episode, starting at the preceding
        // flatten. Exposed now: start at the most recent flatten.
        let needed = if exposed == 0 { 2 } else { 1 };
        let mut boundaries = 0;
        let mut cutoff = None;
        for (index, fill) in self.fills.iter().enumerate().rev() {
            let s = if fill.order_type.is_long() {
                LONG
            } else {
                SHORT
            };
            if side.is_some_and(|v| v != s) {
                continue;
            }
            let c = match coin {
                Some(c) if fill.coin != self.backtest_params.coins[c] => continue,
                Some(c) => c,
                None => self
                    .backtest_params
                    .coins
                    .iter()
                    .position(|c| *c == fill.coin)
                    .expect("simulator fill names its own dataset coin"),
            };
            if !selected(s, c) {
                continue;
            }
            let before = round_(
                fill.position_size - fill.fill_qty,
                self.exchange_params_list[c].qty_step,
            );
            if exposed == 0 && before != 0.0 {
                boundaries += 1;
                if boundaries == needed {
                    cutoff = Some((fill.timestamp_ms as i64, index + 1));
                    break;
                }
            }
            exposed = exposed - usize::from(sizes[s][c] != 0.0) + usize::from(before != 0.0);
            sizes[s][c] = before;
        }
        if cutoff.is_none() {
            // Before the first selected simulator entry the scope is known flat.
            // One preceding zero sample preserves the EMA seed; replaying days
            // of identical zero observations adds no information.
            cutoff = self
                .fills
                .iter()
                .find(|fill| {
                    let s = if fill.order_type.is_long() {
                        LONG
                    } else {
                        SHORT
                    };
                    side.is_none_or(|v| v == s)
                        && coin.is_none_or(|c| self.backtest_params.coins[c] == fill.coin)
                })
                .map(|fill| ((fill.timestamp_ms as i64).saturating_sub(60_000), 0))
                // This scope has no execution history. Skip the unrelated tape
                // but retain the configured valuation/diagnostic window.
                .or(Some((i64::MIN, self.fills.len())));
        }
        self.hsl_cutoffs.insert(key, (self.fills.len(), cutoff));
        cutoff
    }

    /// Append a factual mark to an unchanged reconstructed episode. Any fill,
    /// budget/slot change, window clipping or numeric concern leaves this scalar
    /// shortcut. Changed inputs always receive a fresh controller evaluation.
    pub(super) fn advance_hsl_scope(
        &mut self,
        k: usize,
        side: Option<usize>,
        coin: Option<usize>,
        settings: SignalSettings,
    ) -> Option<Scope> {
        let previous = self
            .hsl_scopes
            .iter()
            .find(|s| s.side == side && s.coin == coin)?;
        let cursor = previous.result.cursor.as_ref()?;
        let now = (self.first_timestamp_ms + (k as u64 + 1) * self.interval_ms) as i64;
        let start =
            now - (self.backtest_params.pnls_max_lookback_days * 86_400_000.0).round() as i64;
        let slots = side.map_or(1, |s| self.hard_stop_coin_slot_n_positions(s)) as u64;
        let budget = self
            .hsl_balance_budget(
                side,
                coin,
                slots,
                settings.scale_budget_with_excess_allowance,
            )
            .ok()?;
        let prior = previous.result.decision.as_ref()?;
        if previous.fill_count != self.fills.len()
            || previous.slots != slots
            || previous.budget.to_bits() != budget.to_bits()
            || !budget.is_finite()
            || budget <= 0.0
            || budget.abs() > 1e100
            || prior.numeric_range_approximation
            || now != previous.timestamp + 60_000
            || start > cursor.first_required
        {
            return None;
        }
        let (upnl, exposed) = self.hsl_scope_upnl(k, side, coin)?;
        if exposed != cursor.exposed {
            return None;
        }
        let mut decision = prior.clone();
        let mut events = Vec::new();
        let mut next_peak = cursor.peak_delta;
        let d = &mut decision;
        d.timestamp = now;
        if cursor.exposed {
            let peak_delta = cursor.peak_delta.max(upnl);
            let denominator = budget + peak_delta;
            if !denominator.is_finite() || denominator <= 0.0 {
                return None;
            }
            let raw = (peak_delta - upnl) / denominator;
            let alpha = 2.0 / (settings.span + 1.0);
            let ema = alpha * raw + (1.0 - alpha) * prior.ema;
            let score = raw.min(ema);
            // Let the batch reference adjudicate comparisons near RED, including
            // very small configured thresholds and cancellation-sensitive values.
            if !raw.is_finite()
                || !ema.is_finite()
                || (score - settings.threshold).abs() <= 1e-12 * score.abs().max(1.0)
            {
                return None;
            }
            d.raw = raw;
            d.ema = ema;
            d.flat_at = None;
            if score > settings.threshold {
                d.action = Action::Panic;
                d.reason = "drawdown";
                if d.red_at.is_none() {
                    d.red_at = Some(now);
                    events.push(crate::hsl_controller::LifecycleEvent {
                        timestamp: now,
                        kind: "red",
                        red_at: now,
                        flat_at: None,
                        reason: "drawdown",
                        raw: Some(raw),
                        ema: Some(ema),
                    });
                }
            } else {
                d.action = Action::Normal;
                d.reason = "green";
                d.red_at = None;
            }
            next_peak = peak_delta;
        } else {
            d.reason = "green";
            if d.action == Action::Halted
                && settings.restart == crate::hsl_controller::Restart::Always
                && d.flat_at
                    .is_some_and(|flat| now >= flat + settings.cooldown_ms)
            {
                events.push(crate::hsl_controller::LifecycleEvent {
                    timestamp: now,
                    kind: "restart",
                    red_at: d.red_at?,
                    flat_at: d.flat_at,
                    reason: "cooldown_complete",
                    raw: None,
                    ema: None,
                });
                d.action = Action::Normal;
                d.reason = "cooldown_complete";
                d.red_at = None;
                d.flat_at = None;
            }
        }
        self.hsl_traces
            .get_mut(&(side, coin))?
            .append(now, upnl, exposed);
        // All fallible checks precede moving the old result. The outer loop
        // replaces the complete scope batch atomically after successful evaluation.
        let index = self
            .hsl_scopes
            .iter()
            .position(|s| s.side == side && s.coin == coin)
            .unwrap();
        let mut next = self.hsl_scopes.swap_remove(index);
        next.timestamp = now;
        next.result.decision = Some(decision);
        next.result.events = events;
        next.result.cursor.as_mut().unwrap().peak_delta = next_peak;
        next.result.observations += 1;
        Some(next)
    }
    fn hsl_scope_upnl(
        &self,
        k: usize,
        side: Option<usize>,
        coin: Option<usize>,
    ) -> Option<(f64, bool)> {
        let mut total = crate::hsl_sum::CurrencySum::new();
        let mut first = None;
        let mut multiple = false;
        for c in 0..self.n_coins {
            if coin.is_some_and(|v| v != c) {
                continue;
            }
            for s in [LONG, SHORT] {
                if side.is_some_and(|v| v != s) {
                    continue;
                }
                let position = if s == LONG {
                    self.positions.long[c]
                } else {
                    self.positions.short[c]
                };
                if position.size == 0.0 {
                    continue;
                }
                if !self.coin_is_valid_at(c, k) {
                    return None;
                }
                let mark = self.hlcvs_value(k, c, CLOSE);
                if !mark.is_finite() || mark <= 0.0 {
                    return None;
                }
                let value = if s == LONG {
                    calc_pnl_long(
                        position.price,
                        mark,
                        position.size,
                        self.exchange_params_list[c].c_mult,
                    )
                } else {
                    calc_pnl_short(
                        position.price,
                        mark,
                        position.size,
                        self.exchange_params_list[c].c_mult,
                    )
                };
                if !value.is_finite() || value.abs() > 1e100 {
                    return None;
                }
                if let Some(initial) = first {
                    if !multiple {
                        total.add(initial);
                        multiple = true;
                    }
                    total.add(value);
                } else {
                    first = Some(value);
                }
            }
        }
        let exposed = first.is_some();
        let upnl = if !multiple {
            first.unwrap_or(0.0) // Zero only after proving this scope flat.
        } else {
            let mut reasons = std::collections::BTreeSet::new();
            let value = total.value(&mut reasons);
            if !reasons.is_empty() {
                return None;
            }
            value
        };
        Some((upnl, exposed))
    }

    pub(super) fn seed_hsl_trace(
        &mut self,
        key: (Option<usize>, Option<usize>),
        output: &mut crate::hsl_evaluator::Output,
    ) {
        self.hsl_traces.remove(&key);
        // With no observed opening, each capture is a fresh current-position
        // estimate. Extending yesterday's estimate would invent episode age.
        if output.reasons.contains("estimated_current_opening") {
            return;
        }
        if let Some(episodes) = output.cursor.as_mut().and_then(|c| c.seed.take()) {
            if episodes.iter().any(|e| {
                e.entry_reference.is_some()
                    || e.points
                        .iter()
                        .any(|p| p.cashflow_reference_delta.is_some())
            }) {
                return;
            }
            let reference = episodes[0].entry_reference_delta;
            self.hsl_traces.insert(
                key,
                Trace {
                    episodes,
                    reference,
                    realized: crate::hsl_sum::CurrencySum::new(),
                    cashflow: 0.0,
                    fill_count: self.fills.len(),
                },
            );
        }
    }

    /// Reuse reconstructed facts after cashflow/budget changes, evaluating the
    /// unchanged shared controller again rather than translating its permission.
    pub(super) fn replay_hsl_trace(
        &mut self,
        k: usize,
        side: Option<usize>,
        coin: Option<usize>,
        settings: SignalSettings,
    ) -> Option<Scope> {
        use crate::hsl_controller as controller;
        let previous = self
            .hsl_scopes
            .iter()
            .find(|s| s.side == side && s.coin == coin)?;
        let cursor = previous.result.cursor.as_ref()?;
        let now = (self.first_timestamp_ms + (k as u64 + 1) * self.interval_ms) as i64;
        let start =
            now - (self.backtest_params.pnls_max_lookback_days * 86_400_000.0).round() as i64;
        let slots = side.map_or(1, |s| self.hard_stop_coin_slot_n_positions(s)) as u64;
        if coin.is_some() && slots == 0 {
            return None;
        }
        let budget = self
            .hsl_balance_budget(
                side,
                coin,
                slots,
                settings.scale_budget_with_excess_allowance,
            )
            .ok()?;
        let (upnl, exposed) = self.hsl_scope_upnl(k, side, coin)?;
        if !budget.is_finite()
            || budget <= 0.0
            || budget > 1e100
            || now != previous.timestamp + 60_000
            || start > cursor.first_required
            || cursor.exposed != exposed
            || previous
                .result
                .decision
                .as_ref()?
                .numeric_range_approximation
        {
            return None;
        }
        let trace = self.hsl_traces.get_mut(&(side, coin))?;
        // Estimated missing-opening tapes can change when new fills arrive.
        // Reconstruct those instead of extending an estimate with new evidence.
        if trace.reference.is_some() && trace.fill_count != self.fills.len() {
            return None;
        }
        for fill in &self.fills[trace.fill_count..] {
            let s = if fill.order_type.is_long() {
                LONG
            } else {
                SHORT
            };
            if side.is_some_and(|v| v != s)
                || coin.is_some_and(|c| self.backtest_params.coins[c] != fill.coin)
            {
                continue;
            }
            trace.realized.add(fill.pnl);
            trace.realized.add(fill.fee_paid);
        }
        let mut reasons = std::collections::BTreeSet::new();
        trace.cashflow = trace.realized.value(&mut reasons);
        if !reasons.is_empty() || trace.cashflow.abs() > budget * 100.0 {
            return None;
        }
        trace.fill_count = self.fills.len();
        trace.append(now, upnl, exposed);
        let mut episodes = std::mem::take(&mut trace.episodes);
        if let Some(reference) = trace.reference {
            episodes[0].entry_reference_delta = Some(reference - trace.cashflow);
        }
        let input = controller::Input {
            episodes,
            now,
            start,
            budget,
            span: settings.span,
            threshold: settings.threshold,
            cooldown_ms: settings.cooldown_ms,
            restart: settings.restart,
        };
        let replay = controller::replay_latest_with_events(&input);
        // Restore facts even if reference evaluation fails; no decision is cached.
        trace.episodes = input.episodes;
        let replay = replay.ok()?;
        // Numerical reuse must not decide a threshold comparison at rounding
        // distance, including the terminal sample of a now-flat episode.
        if replay.numeric_range_approximation || replay.cursor.as_ref()?.threshold_sensitive {
            return None;
        }
        let decision = replay.decisions.into_iter().last()?;
        let index = self
            .hsl_scopes
            .iter()
            .position(|s| s.side == side && s.coin == coin)
            .unwrap();
        let mut result = self.hsl_scopes.swap_remove(index).result;
        result.decision = Some(decision);
        result.events = replay.events;
        result.observations = replay.observations;
        result.cursor = replay.cursor;
        Some(Scope {
            timestamp: now,
            fill_count: self.fills.len(),
            budget,
            slots,
            side,
            coin,
            result,
        })
    }

    /// Keep the exact trace of a fresh minute-close evaluation for sliding reuse.
    pub(super) fn store_hsl_slide(
        &mut self,
        k: usize,
        scope: &mut super::hsl_runtime::Scope,
        start: i64,
        observed_reasons: &std::collections::BTreeSet<String>,
    ) {
        let key = (scope.side, scope.coin);
        self.hsl_slides.remove(&key);
        let Some(facts) = scope.result.slide.take() else {
            return;
        };
        let facts = *facts;
        let mut reasons = facts.reasons;
        reasons.extend(observed_reasons.iter().cloned());
        let now = scope.timestamp;
        if facts.pairs.is_empty()
            || scope.result.decision.is_none()
            || !reasons
                .iter()
                .all(|r| SLIDE_STABLE_REASONS.contains(&r.as_str()))
            || facts.episodes.iter().any(|e| {
                e.entry_reference.is_some()
                    || e.points
                        .iter()
                        .any(|p| p.cashflow_reference_delta.is_some())
            })
            || facts
                .episodes
                .last()
                .and_then(|e| e.points.last())
                .is_none_or(|p| p.timestamp != now || p.flatten)
        {
            return;
        }
        let mut pairs = Vec::with_capacity(facts.pairs.len());
        for pair in facts.pairs {
            let Some(c) = self
                .backtest_params
                .coins
                .iter()
                .position(|c| *c == pair.symbol)
            else {
                return;
            };
            pairs.push((c, pair));
        }
        let current = facts.episodes.last().unwrap();
        let exposed = current.points.last().unwrap().exposed;
        let collapsed = exposed
            && pairs.iter().all(|(_, p)| p.tail_flat)
            && pairs.iter().any(|(_, p)| p.estimated_current_opening);
        if collapsed && (current.points.len() != 1 || current.entry_reference_delta.is_none()) {
            return;
        }
        let valid = (0..self.n_coins)
            .filter(|&c| scope.coin.is_none_or(|v| v == c))
            .map(|c| (c, self.coin_is_valid_at(c, k)))
            .collect();
        self.hsl_slides.insert(
            key,
            Slide {
                now,
                start,
                fill_count: self.fills.len(),
                valid,
                pairs,
                collapsed,
                episodes: facts.episodes,
                reasons,
            },
        );
    }

    /// Scope value of the selected pairs, composed exactly as the shared trace
    /// composer does. `quantity` gives each pair's unsigned inventory and basis.
    fn hsl_slide_value(
        &self,
        row: usize,
        pairs: &[(usize, crate::hsl_evaluator::SlidePair)],
        quantity: impl Fn(&crate::hsl_evaluator::SlidePair, &Position) -> (f64, f64),
    ) -> Option<(f64, bool)> {
        let mut values = Vec::with_capacity(pairs.len());
        let mut exposed = false;
        for (c, pair) in pairs {
            let (side, current) = match pair.pside {
                crate::hsl_history::PositionSide::Long => (LONG, self.positions.long[*c]),
                crate::hsl_history::PositionSide::Short => (SHORT, self.positions.short[*c]),
            };
            let (size, basis) = quantity(pair, &current);
            // Every selected pair carries a usable quote at this minute; a
            // missing or unusable one is a reference diagnostic or error.
            let price = self.hlcvs_value(row, *c, CLOSE);
            if !self.coin_is_valid_at(*c, row) || !price.is_finite() || price <= 0.0 {
                return None;
            }
            let value = if size == 0.0 {
                0.0
            } else {
                let direction = if side == LONG { 1.0 } else { -1.0 };
                crate::hsl_history::Position {
                    size: current.size,
                    basis: current.price,
                    mark: price,
                    multiplier: self.exchange_params_list[*c].c_mult,
                    quantity_step: Some(self.exchange_params_list[*c].qty_step),
                    inverse: false,
                    pside: pair.pside,
                }
                .pnl(direction * size, basis, price)
            };
            if !value.is_finite() {
                return None;
            }
            exposed |= size != 0.0;
            values.push(value);
        }
        let value = if values.len() == 1 {
            if values[0] == 0.0 {
                0.0
            } else {
                values[0]
            }
        } else {
            let mut sum = crate::hsl_sum::CurrencySum::new();
            for value in values {
                sum.add(value);
            }
            let mut reasons = std::collections::BTreeSet::new();
            let value = sum.value(&mut reasons);
            if !reasons.is_empty() {
                return None;
            }
            value
        };
        Some((value, exposed))
    }

    /// Advance the latest exact trace by one minute while no selected execution
    /// enters or leaves the window, then evaluate it with the shared controller.
    /// Any other change returns to fresh reconstruction.
    pub(super) fn slide_hsl_scope(
        &mut self,
        k: usize,
        side: Option<usize>,
        coin: Option<usize>,
        settings: SignalSettings,
    ) -> Option<Scope> {
        let key = (side, coin);
        let mut slide = self.hsl_slides.remove(&key)?;
        let now = (self.first_timestamp_ms + (k as u64 + 1) * self.interval_ms) as i64;
        if k == 0
            || self.interval_ms != 60_000
            || slide.now.checked_add(60_000) != Some(now)
            || slide.fill_count != self.fills.len()
            || self
                .fills
                .last()
                .is_some_and(|f| f.timestamp_ms as i64 >= slide.now)
            || slide
                .valid
                .iter()
                .any(|&(c, valid)| self.coin_is_valid_at(c, k) != valid)
        {
            return None;
        }
        let days = self.backtest_params.pnls_max_lookback_days;
        if !days.is_finite() || !(1.0..=90.0).contains(&days) {
            return None;
        }
        let start = now.checked_sub((days * 86_400_000.0).round() as i64)?;
        let start = self
            .hsl_history_cutoff(side, coin)
            .map_or(start, |(timestamp, _)| start.max(timestamp));
        if start < slide.start {
            return None;
        }
        // A selected execution leaving the window changes every reconstructed
        // opening estimate and cashflow, so it needs a fresh reconstruction.
        let from = self
            .fills
            .partition_point(|f| (f.timestamp_ms as i128) < slide.start as i128);
        let to = self
            .fills
            .partition_point(|f| (f.timestamp_ms as i128) < start as i128);
        if self.fills[from..to].iter().any(|fill| {
            let s = if fill.order_type.is_long() {
                LONG
            } else {
                SHORT
            };
            side.is_none_or(|v| v == s)
                && coin.is_none_or(|c| self.backtest_params.coins[c] == fill.coin)
        }) {
            return None;
        }
        let slots = side.map_or(1, |s| self.hard_stop_coin_slot_n_positions(s)) as u64;
        if coin.is_some() && slots == 0 {
            return None;
        }
        let budget = self
            .hsl_balance_budget(
                side,
                coin,
                slots,
                settings.scale_budget_with_excess_allowance,
            )
            .ok()?;
        let previous = slide.now;
        let (upnl, exposed) = self.hsl_slide_value(k, &slide.pairs, |_, current| {
            (current.size.abs(), current.price)
        })?;
        let interior = if slide.collapsed {
            None
        } else {
            Some(self.hsl_slide_value(k - 1, &slide.pairs, |pair, _| {
                if pair.reconciled_flat_at.is_some_and(|at| at < previous) {
                    (0.0, 0.0)
                } else {
                    (pair.quantity, pair.basis)
                }
            })?)
        };
        let mut episodes = std::mem::take(&mut slide.episodes);
        let expired = episodes[0].points.partition_point(|p| p.timestamp < start);
        if expired == episodes[0].points.len()
            || episodes
                .iter()
                .skip(1)
                .any(|e| e.points[0].timestamp < start)
        {
            return None;
        }
        episodes[0].points.drain(..expired);
        let current = episodes.last_mut().unwrap();
        let last = current.points.last_mut().unwrap();
        let point = crate::hsl_controller::Point {
            timestamp: now,
            pnl: last.pnl,
            upnl,
            exposed,
            flatten: false,
            cashflow_reference_delta: None,
        };
        match interior {
            None => *last = point,
            Some((value, interior_exposed)) => {
                last.upnl = value;
                last.exposed = interior_exposed;
                current.points.push(point);
            }
        }
        let input = crate::hsl_controller::Input {
            episodes,
            now,
            start,
            budget,
            span: settings.span,
            threshold: settings.threshold,
            cooldown_ms: settings.cooldown_ms,
            restart: settings.restart,
        };
        let replay = crate::hsl_controller::replay_latest_with_seed(&input).ok()?;
        let decision = replay.decisions.into_iter().last()?;
        let mut reasons = slide.reasons.clone();
        if replay.numeric_range_approximation {
            reasons.insert("numeric_range_approximation".into());
        }
        let mut result = crate::hsl_evaluator::Output {
            decision: Some(decision),
            events: replay.events,
            reasons,
            observations: replay.observations,
            episodes: input.episodes.len(),
            cursor: replay.cursor,
            slide: None,
        };
        #[cfg(test)]
        let unseeded = result.clone();
        self.seed_hsl_trace(key, &mut result);
        slide.episodes = input.episodes;
        slide.now = now;
        slide.start = start;
        self.hsl_slides.insert(key, slide);
        let scope = Scope {
            timestamp: now,
            fill_count: self.fills.len(),
            budget,
            slots,
            side,
            coin,
            result,
        };
        #[cfg(test)]
        if self.hsl_verify_slides {
            self.verify_hsl_slide(k, &scope, unseeded, settings);
        }
        Some(scope)
    }

    /// Test-only: the sliding result must equal a fresh reconstruction exactly.
    #[cfg(test)]
    fn verify_hsl_slide(
        &mut self,
        k: usize,
        scope: &Scope,
        unseeded: crate::hsl_evaluator::Output,
        settings: SignalSettings,
    ) {
        let (mut reference, _, _) = self
            .reference_hsl_scope(k, scope.side, scope.coin, false, settings)
            .expect("reference HSL evaluation");
        let facts = reference.result.slide.take().expect("reference facts");
        let slid = &self.hsl_slides[&(scope.side, scope.coin)].episodes;
        assert_eq!(
            format!("{slid:?}"),
            format!("{:?}", facts.episodes),
            "trace at k={k}"
        );
        assert_eq!(
            format!("{unseeded:?}"),
            format!("{:?}", reference.result),
            "output at k={k}"
        );
        assert_eq!(scope.budget.to_bits(), reference.budget.to_bits());
        assert_eq!(scope.slots, reference.slots);
        self.hsl_slide_checks += 1;
    }
}
