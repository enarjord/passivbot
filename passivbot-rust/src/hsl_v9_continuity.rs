//! Disposable forward cache over retained factual observations. The immutable
//! first snapshot is the bootstrap initializer; later quotes cannot replace it.
//! No serialized risk state, permission or cooldown is accepted from Python.
use super::{
    exact_upnl, scope_budget, BudgetFact, ContinuityStatus, Input, Output, Recorder, ScopeBudget,
};
use crate::hsl_decay::{Event, Policy};
use crate::hsl_history::{self, Fill, Position, PositionSide};
use crate::hsl_prices::HslPriceGrid;
use crate::hsl_snapshot;
use crate::hsl_support::{budget, normalize_admitted};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

type PairKey = (String, u8);

fn input_value(input: &Input) -> Value {
    let snapshot = &input.snapshot;
    let pairs:Vec<_>=snapshot.pairs.iter().map(|p|json!({
        "symbol":p.symbol,"position":p.position,"position_at":p.position_at,"mark_at":p.mark_at,
        "fills_started_at":p.fills_started_at,"fills_at":p.fills_at,"prices_at":p.prices_at,
        "fills":p.fills,"prices":p.prices.iter().map(|(t,p)|(t.to_string(),*p)).collect::<BTreeMap<_,_>>(),
        "revisions":p.revisions,"fills_position_anchor":p.fills_position_anchor.as_ref().map(|a|json!({
            "position_at":a.position_at,"size":a.size,"basis":a.basis,"multiplier":a.multiplier,
            "inverse":a.inverse,"pside":a.pside,"revision":a.revision}))
    })).collect();
    let mode = match snapshot.mode {
        hsl_snapshot::Mode::Coin => "coin",
        hsl_snapshot::Mode::Pside => "pside",
        hsl_snapshot::Mode::Unified => "portfolio",
    };
    json!({"snapshot":{"flat_coin":snapshot.flat_coin.as_ref().map(|f|json!({
            "symbol":f.symbol,"pside":f.pside,"position_at":f.position_at,"fills_at":f.fills_at,"history_start":f.history_start})),
        "global_fill_sequence":snapshot.global_fill_sequence,"fills_before_same_time_price":snapshot.fills_before_same_time_price,
        "now":snapshot.now,"start":snapshot.start,"balance":snapshot.balance,"balance_at":snapshot.balance_at,
        "config_at":snapshot.config_at,"max_current_age_ms":snapshot.max_current_age_ms,
        "mode":mode,"symbol":snapshot.symbol,"pside":snapshot.pside,"pairs":pairs},
        "slots":input.slots,"scale_budget_with_excess_allowance":input.scale_budget_with_excess_allowance,
        "exposure_budget":input.exposure_budget,"memory_ema_span_minutes":input.memory_ema_span_minutes,
        "drawdown_fraction_ema_span_minutes":input.drawdown_fraction_ema_span_minutes,"drawdown_threshold_fraction":input.drawdown_threshold_fraction,"cooldown_ms":input.cooldown_ms,
        "budget_observations":input.budget_observations,"invalidated_price_symbols":input.invalidated_price_symbols})
}

pub(super) fn one_shot(input: Input) -> Result<Output, String> {
    HslV9Replay::default().consume(input_value(&input), input)
}
fn key(symbol: &str, side: PositionSide) -> PairKey {
    (symbol.to_owned(), u8::from(side == PositionSide::Short))
}
fn direction(p: &Position) -> f64 {
    if p.pside == PositionSide::Long {
        1.0
    } else {
        -1.0
    }
}
fn held(pairs: &BTreeMap<PairKey, Position>) -> bool {
    pairs.values().any(|p| p.size != 0.0)
}
fn upnl(pairs: &BTreeMap<PairKey, Position>) -> Result<f64, String> {
    exact_upnl(pairs.values().map(|p| p.pnl(p.size, p.basis, p.mark)))
}

#[derive(Clone, Debug, PartialEq)]
struct Step {
    timestamp: i64,
    budget: f64,
    upnl: f64,
    net: f64,
    exposed: bool,
    seed: bool,
}

// A price revision often changes just one historical UPNL. Reject that
// mismatch without building a second full tape. Match Step equality at ±0.
fn upnl_xor(steps: &[Step]) -> u64 {
    steps
        .iter()
        .filter(|s| s.upnl != 0.0)
        .fold(0, |bits, s| bits ^ s.upnl.to_bits())
}

impl Step {
    fn apply(&self, policy: &Policy, recorder: &mut Recorder) -> Result<(), String> {
        if self.seed {
            let result =
                recorder
                    .state
                    .seed_unknown(policy, self.timestamp, self.budget, self.upnl)?;
            recorder.record(&result);
            Ok(())
        } else {
            recorder.observe(
                policy,
                Event {
                    timestamp_ms: self.timestamp,
                    budget: self.budget,
                    upnl: self.upnl,
                    net_realized_pnl: self.net,
                    exposed: self.exposed,
                },
            )
        }
    }
}

fn history_spare(len: usize) -> usize {
    (len / 8).max(4)
}

// Grow geometrically for small updates without doubling a long replay for
// one new minute. A larger known suffix needs only one reservation.
fn reserve_history<T>(history: &mut Vec<T>, additional: usize) {
    if additional > history.capacity() - history.len() {
        history.reserve_exact(additional.max(history_spare(history.len())));
    }
}

// Full builds use ordinary Vec growth. Release excess capacity once the
// retained length is known, leaving room for chronological updates.
fn trim_history<T>(history: &mut Vec<T>) {
    history.shrink_to(history.len() + history_spare(history.len()));
}

fn push(
    steps: &mut Vec<Step>,
    timestamp: i64,
    budget: f64,
    pairs: &BTreeMap<PairKey, Position>,
    net: f64,
    seed: bool,
) -> Result<(), String> {
    let exposed = held(pairs);
    let was_exposed = steps.last().is_some_and(|s| s.exposed);
    if !was_exposed && !exposed && net != 0.0 {
        return Ok(());
    }
    steps.push(Step {
        timestamp,
        budget,
        upnl: upnl(pairs)?,
        net,
        exposed,
        seed,
    });
    Ok(())
}

fn push_cashflow(
    steps: &mut Vec<Step>,
    timestamp: i64,
    budget: f64,
    pairs: &BTreeMap<PairKey, Position>,
    net: f64,
    reasons: &mut BTreeSet<String>,
) -> Result<(), String> {
    if net != 0.0 && !held(pairs) && !steps.last().is_some_and(|s| s.exposed) {
        reasons.insert("flat_cashflow_without_exposure".into());
    }
    push(steps, timestamp, budget, pairs, net, false)
}

#[path = "hsl_position_history.rs"]
mod history;
use history::{Inventory, PositionHistory};

#[path = "hsl_retained_prices.rs"]
mod retained_prices;
use retained_prices::RetainedPrices;

#[derive(Clone)]
struct PairFacts {
    metadata: Position,
    initial_mark_at: i64,
    prices: Arc<RetainedPrices>,
    fills: Vec<Fill>,
    /// Complete position observations, not replay-derived after-states.
    positions: PositionHistory,
}
#[derive(Clone)]
struct Ledger {
    anchor: Arc<Value>,
    anchor_budget: ScopeBudget,
    origin: i64,
    anchor_now: i64,
    last_now: i64,
    policy_key: Value,
    pairs: BTreeMap<PairKey, PairFacts>,
    budgets: BTreeMap<(i64, i64), BudgetFact>,
    global_sequence: bool,
    /// Only identities admitted at the immutable capture can precede its account read.
    anchor_fill_ids: BTreeMap<PairKey, BTreeSet<String>>,
    bootstrap_origin: i64,
    bootstrap_observed: i64,
    boundary: Option<BoundaryFacts>,
}

/// Causal inventory and the last committed observation, without historical tape.
/// The corresponding compact Recorder is held by the native replay only.
#[derive(Clone)]
struct BoundaryFacts {
    positions: BTreeMap<PairKey, Position>,
    marks: BTreeSet<PairKey>,
    pending_unknown: bool,
    baseline: Step,
    /// Finite diagnostic vocabulary, not historical observations or tombstones.
    reasons: BTreeSet<String>,
}

/// Disposable cursor after *all* facts through the previous capture, including
/// reads that produced no Step. It never contains a preview.
#[derive(Clone)]
struct Cursor {
    // Negative filter only. Equal values never authorize reuse.
    upnl_xor: u64,
    through: i64,
    terminal: BoundaryFacts,
    exposure_fills: BTreeMap<PairKey, i64>,
}

/// Large immutable prefixes stay shared during speculative evaluation. Publish
/// these suffixes only after the last fallible check, including preview.
#[derive(Default)]
struct Append {
    prices: BTreeMap<PairKey, RetainedPrices>,
    steps: Vec<Step>,
}

#[derive(Clone, Copy)]
struct Resume<'a> {
    cursor: &'a Cursor,
    prior: &'a Ledger,
    append: &'a Append,
}

fn fills_extend(old: &[Fill], new: &[Fill], through: i64) -> bool {
    if old == new {
        return true;
    }
    // Revision arbitration precedes clipping. Even a later timestamp can
    // supersede or quarantine an earlier member of the same identity.
    if !new.iter().filter(|f| f.timestamp <= through).eq(old) {
        return false;
    }
    let prior: BTreeSet<_> = old.iter().map(|f| &f.identity).collect();
    new.iter()
        .filter(|f| f.timestamp > through)
        .all(|f| !prior.contains(&f.identity))
}

impl Ledger {
    fn policy_key(value: &Value) -> Value {
        json!([
            value["snapshot"]["mode"],
            value["snapshot"]["symbol"],
            value["snapshot"]["pside"],
            value["memory_ema_span_minutes"],
            value["drawdown_fraction_ema_span_minutes"],
            value["drawdown_threshold_fraction"],
            value["cooldown_ms"]
        ])
    }
    fn new(raw: Value, input: &Input) -> Self {
        Self {
            bootstrap_origin: input.snapshot.start,
            bootstrap_observed: input.snapshot.now,
            boundary: None,
            origin: input.snapshot.start,
            anchor_now: input.snapshot.now,
            last_now: input.snapshot.now,
            policy_key: Self::policy_key(&raw),
            anchor: Arc::new(raw),
            anchor_budget: ScopeBudget::from(input),
            pairs: BTreeMap::new(),
            budgets: BTreeMap::new(),
            global_sequence: input.snapshot.global_fill_sequence,
            anchor_fill_ids: input
                .snapshot
                .pairs
                .iter()
                .map(|pair| {
                    (
                        key(&pair.symbol, pair.position.pside),
                        hsl_snapshot::causal_fills(pair, input.snapshot.now)
                            .iter()
                            .map(|fill| fill.identity.clone())
                            .collect(),
                    )
                })
                .collect(),
        }
    }
    fn merge(
        &mut self,
        raw: &Value,
        input: &Input,
        reasons: &mut BTreeSet<String>,
        prior: Option<&Ledger>,
    ) -> Result<Option<Append>, String> {
        let new_policy = Self::policy_key(raw);
        if new_policy.as_array().unwrap()[..3] != self.policy_key.as_array().unwrap()[..3] {
            return Err("live HSL scope topology changed within one factual owner".into());
        }
        self.policy_key = new_policy;
        if input.snapshot.now < self.last_now {
            return Err("live HSL observation clock moved backwards".into());
        }
        if input.snapshot.start < self.origin {
            reasons.insert("history_before_fixed_bootstrap_origin_ignored".into());
        }
        // The compact boundary already owns every fact at its timestamp.
        // Initial bootstrap stays inclusive so its captured fill cohort can
        // distinguish executions received later at the same source clock.
        let retained_from = self.origin + i64::from(self.boundary.is_some());
        let current: BTreeMap<_, _> = hsl_snapshot::select(&input.snapshot)?
            .into_iter()
            .map(|p| (key(&p.symbol, p.position.pside), p))
            .collect();
        let mut append = prior.is_some()
            && current.keys().eq(self.pairs.keys())
            && (!self.global_sequence || input.snapshot.global_fill_sequence);
        // A canonical fill tape replaces its covered suffix. A failed fetch
        // does not alter that tape; the owner retains its existing facts.
        for (k, facts) in &mut self.pairs {
            // A targeted/partial capture says nothing about absent inventory
            // or its source tape. Only an actual position/fill proves flatness.
            if !current.contains_key(k) {
                continue;
            }
            let quarantined = current.get(k).map_or_else(BTreeSet::new, |pair| {
                hsl_snapshot::quarantined_fill_revisions(pair, input.snapshot.now)
            });
            let novel_quarantined: BTreeSet<_> = quarantined
                .iter()
                .copied()
                .filter(|revision| {
                    // Compare with the complete prior receipt, before replacing
                    // its covered suffix. An older repeated capture cannot
                    // invalidate an already admitted variant of this revision.
                    current[k]
                        .fills
                        .iter()
                        .filter(|fill| (fill.identity.as_str(), fill.revision) == *revision)
                        .any(|fill| !facts.fills.contains(fill))
                })
                .collect();
            let fill_end = current
                .get(k)
                .and_then(|pair| pair.fills_at)
                .unwrap_or(input.snapshot.now)
                .min(input.snapshot.now);
            facts.fills.retain(|f| {
                let revision = (f.identity.as_str(), f.revision);
                // A newly seen future variant quarantines its whole
                // revision, including any retained older member. A wholly
                // known repeated group keeps all members: deleting only
                // its covered member could resurrect a conflicting sibling.
                !novel_quarantined.contains(&revision)
                    && (quarantined.contains(&revision)
                        || f.timestamp < input.snapshot.start
                        || f.timestamp > fill_end)
            });
        }
        for (k, pair) in &current {
            let facts = self.pairs.entry(k.clone()).or_insert_with(|| PairFacts {
                metadata: pair.position.clone(),
                initial_mark_at: pair.mark_at,
                prices: Default::default(),
                fills: vec![],
                positions: PositionHistory::default(),
            });
            if facts.metadata.multiplier != pair.position.multiplier
                || facts.metadata.inverse != pair.position.inverse
            {
                return Err("live HSL contract metadata changed within retained history".into());
            }
            // The first supported mark is a factual birth anchor for a pair
            // discovered after bootstrap. Later quote previews cannot rebase it.
            // Both raw snapshot preparation and ledger ingestion quarantine a
            // future variant's entire revision before canonical selection.
            facts.fills.extend(
                hsl_snapshot::causal_fills(pair, input.snapshot.now)
                    .iter()
                    .filter(|f| f.timestamp >= retained_from)
                    .cloned(),
            );
            if let Some(prior) = prior.filter(|_| append) {
                append = fills_extend(&prior.pairs[k].fills, &facts.fills, self.last_now);
            }
            let inventory = Inventory {
                size: pair.position.size,
                basis: pair.position.basis,
            };
            let repeats = facts.positions.repeats_latest(inventory, pair.position_at);
            let changed = facts.positions.observe(
                input.snapshot.now,
                inventory,
                pair.position_at,
                pair.mark_at,
            );
            if changed
                && (input.snapshot.now == self.last_now
                    || (pair.position_at <= self.last_now && !repeats))
            {
                append = false;
            }
        }
        for fact in &input.budget_observations {
            let previous = self
                .budgets
                .insert((fact.timestamp, fact.order), fact.clone());
            if fact.timestamp <= self.last_now && previous.as_ref() != Some(fact) {
                append = false;
            }
        }

        // Prove the submitted overlap by exact ordered comparison, never by
        // timestamps, revision hints or grid length. An invalidation replaces
        // the covered interval, so any missing retained row forces a merge.
        if append {
            append = current.iter().all(|(k, pair)| {
                let end = self.last_now.min(pair.prices_at);
                if retained_from > end {
                    return true;
                }
                let mut incoming = pair.prices.range(retained_from..=end).peekable();
                if input.invalidated_price_symbols.contains(&k.0) {
                    // Include any submitted rows before the disputed interval.
                    let start = retained_from.max(input.snapshot.start);
                    let start = incoming.peek().map_or(start, |&(&t, _)| t.min(start));
                    return incoming
                        .map(|(&t, &p)| (t, p))
                        .eq(self.pairs[k].prices.range(start, end));
                }
                let Some(&(&start, _)) = incoming.peek() else {
                    return true;
                };
                let mut retained = self.pairs[k].prices.range(start, end);
                incoming.all(|(&t, &price)| retained.next() == Some((t, price)))
            });
        }
        let mut delta = append.then(Append::default);
        for (k, pair) in current {
            let end = input.snapshot.now.min(pair.prices_at);
            if let Some(delta) = &mut delta {
                let mut suffix = RetainedPrices::default();
                if self.last_now < end {
                    suffix.append(
                        pair.prices
                            .range(self.last_now + 1..=end)
                            .map(|(&t, &p)| (t, p)),
                    );
                }
                delta.prices.insert(k, suffix);
            } else if retained_from <= end {
                let prices = &mut self.pairs.get_mut(&k).unwrap().prices;
                let invalidate = input
                    .invalidated_price_symbols
                    .contains(&k.0)
                    .then_some((input.snapshot.start, end));
                let incoming = pair
                    .prices
                    .range(retained_from..=end)
                    .map(|(&t, &p)| (t, p));
                *prices = Arc::new(prices.merged(incoming, invalidate));
            }
        }
        self.last_now = input.snapshot.now;
        self.global_sequence &= input.snapshot.global_fill_sequence;
        Ok(delta)
    }

    fn scope_budget(
        &self,
        timestamp: i64,
        order: i64,
        reasons: &mut BTreeSet<String>,
    ) -> Result<f64, String> {
        let fact = self.budgets.range(..=(timestamp, order)).next_back();
        self.anchor_budget
            .resolve(fact.map(|(_, fact)| fact), reasons)
    }

    fn bootstrap_fill(&self, pair: &PairKey, fill: &Fill) -> bool {
        if fill.timestamp != self.anchor_now {
            return fill.timestamp < self.anchor_now;
        }
        // A later receipt may share the initializer's exchange millisecond.
        // Keep the captured fill cohort as its factual phase boundary; never
        // insert a newly observed same-clock execution before that account read.
        self.anchor_fill_ids
            .get(pair)
            .is_some_and(|ids| ids.contains(&fill.identity))
    }

    fn bootstrap(&self) -> Result<Input, String> {
        let mut raw = (*self.anchor).clone();
        let mut original: BTreeMap<_, _> = std::mem::take(
            raw["snapshot"]["pairs"]
                .as_array_mut()
                .ok_or("invalid bootstrap pairs")?,
        )
        .into_iter()
        .map(|p| {
            (
                (
                    p["symbol"].as_str().unwrap().to_owned(),
                    u8::from(p["position"]["pside"] == "short"),
                ),
                p,
            )
        })
        .collect();
        let mut pairs = vec![];
        let mut retained_pairs = vec![];
        for (k, facts) in &self.pairs {
            if !original.contains_key(k) && !facts.fills.iter().any(|f| self.bootstrap_fill(k, f)) {
                continue;
            }
            let mut pair = if let Some(p) = original.remove(k) {
                p
            } else {
                let mut position = facts.metadata.clone();
                position.size = 0.0;
                position.basis = 0.0;
                json!({"symbol":k.0,"position":position,"position_at":self.anchor_now,
                    "mark_at":self.anchor_now,"fills_started_at":null,"fills_at":null,
                    "prices_at":self.anchor_now,"prices":{},"fills":[],"revisions":[0,0,0,0],"fills_position_anchor":null})
            };
            // Improve provenance only from an independently retained identical
            // actual position read; the raw numerical initializer stays fixed.
            let source: Position =
                serde_json::from_value(pair["position"].clone()).map_err(|e| e.to_string())?;
            let oldest = self.anchor_now
                - raw["snapshot"]["max_current_age_ms"]
                    .as_i64()
                    .ok_or("invalid anchor freshness")?;
            // Multiplier and inverse are invariant within a pair (checked in merge).
            if let Some(at) = facts
                .positions
                .earliest(
                    Inventory {
                        size: source.size,
                        basis: source.basis,
                    },
                    oldest,
                )
                .filter(|&at| at <= self.anchor_now)
            {
                let initial = pair["position_at"]
                    .as_i64()
                    .ok_or("invalid anchor position clock")?;
                pair["position_at"] = json!(initial.min(at));
            }
            pair["prices"] = json!({});
            pair["fills"] = json!([]);
            pairs.push(pair);
            retained_pairs.push((k, facts));
        }
        raw["snapshot"]["pairs"] = Value::Array(pairs);
        if !raw["snapshot"]["pairs"].as_array().unwrap().is_empty() {
            raw["snapshot"].as_object_mut().unwrap().remove("flat_coin");
        }
        raw["budget_observations"] = json!([]);
        let mut input: Input = serde_json::from_value(raw).map_err(|e| e.to_string())?;
        // The ledger stores validated typed facts. Keep the original account
        // provenance above and reuse its retained inputs without a JSON round trip.
        for (pair, (key, facts)) in input.snapshot.pairs.iter_mut().zip(retained_pairs) {
            pair.prices = facts
                .prices
                .range(self.origin, self.anchor_now)
                .collect::<BTreeMap<_, _>>()
                .into();
            pair.fills = facts
                .fills
                .iter()
                .filter(|fill| self.bootstrap_fill(key, fill))
                .cloned()
                .collect();
        }
        input.budget_observations = self
            .budgets
            .range(..=(self.anchor_now, i64::MAX))
            .map(|(_, fact)| fact.clone())
            .collect();
        Ok(input)
    }
}

// Unavailable captures can update the ledger and prune history without
// committing a new fold. Keep just the timestamps of the committed events
// for cache_info, including duplicates, compressed into minute runs.
#[derive(Clone, Debug, Default, PartialEq)]
struct Committed {
    count: usize,
    runs: Vec<(i64, usize)>, // first timestamp, number of events
}

impl Committed {
    fn push(&mut self, at: i64) {
        self.count += 1;
        if let Some((start, len)) = self.runs.last_mut() {
            if start.checked_add(*len as i64 * 60_000) == Some(at) {
                *len += 1;
                return;
            }
        }
        reserve_history(&mut self.runs, 1);
        self.runs.push((at, 1));
    }

    fn extend(&mut self, steps: &[Step]) {
        for step in steps {
            self.push(step.timestamp);
        }
    }

    // A valid recorder describes the previous immutable ledger. On a cursor
    // miss, recover its exact rows only if the new prefix could still match.
    fn matches(
        &self,
        prior: &Ledger,
        cursor: Option<&Cursor>,
        steps: &[Step],
    ) -> Result<bool, String> {
        let Some(prefix) = steps.get(..self.count) else {
            return Ok(false);
        };
        if cursor.is_some_and(|c| c.upnl_xor != upnl_xor(prefix)) {
            return Ok(false);
        }
        match event_tape_to(
            prior,
            &mut BTreeSet::new(),
            None,
            &mut BTreeMap::new(),
            None,
        ) {
            Ok((old, _)) => Ok(prefix == old),
            Err(TapeError::Invalid(error)) => Err(error),
            // No proof of reuse. The validated current tape must be refolded.
            Err(TapeError::Unavailable(_)) => Ok(false),
        }
    }

    fn after_checkpoint(&self, cutoff: i64) -> Self {
        let mut kept = Self::default();
        kept.push(cutoff); // boundary baseline
        for &(start, len) in &self.runs {
            for i in 0..len {
                let at = start + i as i64 * 60_000;
                if at > cutoff {
                    kept.push(at);
                }
            }
        }
        kept
    }
}

/// A replay cache owns only retained normalized facts and a disposable Rust
/// fold. clear_derived_cache rebuilds exactly from the same factual initializer.
#[pyclass(module = "passivbot_rust")]
#[derive(Clone, Default)]
pub struct HslV9Replay {
    ledger: Option<Ledger>,
    committed: Arc<Committed>,
    cursor: Option<Cursor>,
    recorder: Recorder,
    cache_valid: bool,
    rebuilds: usize,
    advances: usize,
    boundary_recorder: Option<Recorder>,
    retention_horizon: i64,
    reconstruction: Option<&'static str>,
}

fn attach_grids(input: &mut Input, grids: Vec<PyRef<'_, HslPriceGrid>>) -> Result<(), String> {
    if grids.len() != input.snapshot.pairs.len() {
        return Err("v9 continuity price grid count mismatch".into());
    }
    for (pair, grid) in input.snapshot.pairs.iter_mut().zip(grids) {
        if grid.start != input.snapshot.start
            || grid.end != input.snapshot.now
            || pair.prices_at != grid.end
            || !pair.prices.is_empty()
        {
            return Err("v9 continuity price grid observation mismatch".into());
        }
        pair.prices = grid.prices.clone();
    }
    Ok(())
}

fn bootstrap_steps(
    ledger: &Ledger,
    reasons: &mut BTreeSet<String>,
    exposure_fills: &mut BTreeMap<PairKey, i64>,
) -> Result<(Vec<Step>, BTreeMap<PairKey, Position>), TapeError> {
    let mut input = ledger.bootstrap()?;
    normalize_admitted(&mut input.snapshot, reasons)?;
    let prepared = hsl_snapshot::prepare_admitted(&input.snapshot)?;
    reasons.extend(prepared.reasons.iter().cloned());
    let selected = hsl_snapshot::select(&input.snapshot)?;
    let keys: Vec<_> = selected
        .iter()
        .map(|p| key(&p.symbol, p.position.pside))
        .collect();
    // Reconstruction terminates at each original position source observation.
    // A later admitted fill between that source and the capture is forward
    // economics after that inventory, even though it precedes anchor_now.
    let fill_tapes: Vec<Vec<Fill>> = selected
        .iter()
        .enumerate()
        .map(|(i, pair)| {
            prepared.pairs[i]
                .history
                .events
                .iter()
                .map(|event| event.fill.clone())
                .chain(
                    hsl_history::canonical_fills(
                        &pair.fills,
                        input.snapshot.start,
                        input.snapshot.now,
                        pair.position.pside,
                        reasons,
                    )
                    .into_iter()
                    .filter(|fill| {
                        fill.timestamp > pair.position_at && ledger.bootstrap_fill(&keys[i], fill)
                    }),
                )
                .collect()
        })
        .collect();
    let has_source_tail = fill_tapes
        .iter()
        .zip(&prepared.pairs)
        .any(|(fills, pair)| fills.len() > pair.history.events.len());
    let mut positions = BTreeMap::new();
    for (i, p) in selected.iter().enumerate() {
        let mut position = p.position.clone();
        position.size = prepared.pairs[i].history.opening_size;
        position.basis = prepared.pairs[i].history.opening_basis;
        position.mark = p
            .prices
            .range(..=input.snapshot.start)
            .next_back()
            .map_or(p.position.mark, |(_, v)| *v);
        positions.insert(keys[i].clone(), position);
    }
    let mut steps = vec![];
    if held(&positions) {
        reasons.insert("unknown_prefix_current_basis_seed".into());
        reasons.insert("continuity_unknown_prefix_anchor_retained".into());
        let observed = selected
            .iter()
            .map(|p| (key(&p.symbol, p.position.pside), p.position.clone()))
            .collect();
        let b = budget(
            input.snapshot.balance,
            &input.snapshot.mode,
            input.slots,
            input.scale_budget_with_excess_allowance,
            input.exposure_budget.as_ref(),
        )?;
        push(&mut steps, input.snapshot.start, b, &observed, 0.0, true)?;
    }
    let mut timeline = Vec::<(i64, u8, i64, usize, usize)>::new();
    for (i, p) in selected.iter().enumerate() {
        for (&t, _) in p.prices.iter() {
            if t.rem_euclid(60_000) == 0 {
                timeline.push((t, 0, 0, i, 0));
            }
        }
    }
    let mut cohorts = BTreeMap::<i64, Vec<(usize, usize)>>::new();
    for (i, fills) in fill_tapes.iter().enumerate() {
        for (j, fill) in fills.iter().enumerate() {
            cohorts.entry(fill.timestamp).or_default().push((i, j));
        }
        if has_source_tail {
            // The captured inventory belongs to this original source clock,
            // before the appended execution tail. It is not a new observation
            // at the later capture and cannot borrow that capture's quote.
            timeline.push((
                selected[i].position_at.max(input.snapshot.start),
                2,
                0,
                i,
                0,
            ));
            // Only a still-unvalued unknown episode may consume this quote,
            // once both the original inventory and its actual mark are known.
            timeline.push((
                selected[i]
                    .mark_at
                    .max(selected[i].position_at)
                    .max(input.snapshot.start),
                4,
                0,
                i,
                0,
            ));
        }
    }
    for (t, cohort) in cohorts {
        let sequences: BTreeSet<_> = cohort
            .iter()
            .filter_map(|(i, j)| fill_tapes[*i][*j].sequence)
            .collect();
        let one_pair = cohort.iter().all(|(i, _)| *i == cohort[0].0);
        let exact = (one_pair || ledger.global_sequence) && sequences.len() == cohort.len();
        if cohort.len() > 1 && !exact {
            reasons.insert("ambiguous_same_time_fill_order".into());
        }
        for (i, j) in cohort {
            timeline.push((
                t,
                1,
                if exact {
                    fill_tapes[i][j].sequence.unwrap()
                } else {
                    0
                },
                i,
                j,
            ));
        }
    }
    if !selected.is_empty() {
        for fact in input
            .budget_observations
            .iter()
            .filter(|f| !f.estimated && f.timestamp >= input.snapshot.start)
        {
            timeline.push((fact.timestamp, 3, 0, 0, 0));
        }
    }
    timeline.sort();
    let mut cursor = 0;
    let mut fill_time = None;
    let mut ordinal = -1;
    let mut marks = BTreeSet::new();
    let mut source_valuation = false;
    let mut pending_unknown = false;
    while cursor < timeline.len() {
        let (t, phase, _, i, j) = timeline[cursor];
        if phase == 0 {
            let end = cursor + timeline[cursor..].partition_point(|e| e.0 == t && e.1 == 0);
            for &(_, _, _, i, _) in &timeline[cursor..end] {
                // The historical estimator can backfill an absent pair tape
                // from its capture quote. That is not causal mark support for
                // an original source inventory followed by a real execution.
                if !has_source_tail
                    || ledger.pairs[&keys[i]]
                        .prices
                        .range(i64::MIN, t)
                        .next_back()
                        .is_some()
                {
                    positions.get_mut(&keys[i]).unwrap().mark = selected[i].prices[&t];
                    marks.insert(keys[i].clone());
                }
            }
            let b = scope_budget(&input, t, -1, reasons)?;
            if source_valuation {
                if positions
                    .iter()
                    .all(|(k, p)| p.size == 0.0 || marks.contains(k))
                {
                    causal_valuation(
                        &mut steps,
                        t,
                        b,
                        &positions,
                        &marks,
                        &mut pending_unknown,
                        reasons,
                    )?;
                }
            } else {
                push(&mut steps, t, b, &positions, 0.0, false)?;
            }
            cursor = end;
        } else if phase == 2 {
            let end = cursor + timeline[cursor..].partition_point(|e| e.0 == t && e.1 == phase);
            let was_exposed = steps.last().is_some_and(|s| s.exposed);
            for &(_, _, _, i, _) in &timeline[cursor..end] {
                let p = positions.get_mut(&keys[i]).unwrap();
                let observed = &selected[i].position;
                if p.size != observed.size {
                    reasons.insert("current_quantity_reconciliation".into());
                }
                if p.size != 0.0 && p.basis != observed.basis {
                    reasons.insert("current_basis_reconciliation".into());
                }
                p.size = observed.size;
                p.basis = observed.basis;
            }
            source_valuation = true;
            pending_unknown |= !was_exposed && held(&positions);
            if positions
                .iter()
                .all(|(k, p)| p.size == 0.0 || marks.contains(k))
            {
                let b = scope_budget(&input, t, i64::MAX, reasons)?;
                causal_valuation(
                    &mut steps,
                    t,
                    b,
                    &positions,
                    &marks,
                    &mut pending_unknown,
                    reasons,
                )?;
            }
            cursor = end;
        } else if phase == 3 {
            let end = cursor + timeline[cursor..].partition_point(|e| e.0 == t && e.1 == phase);
            let b = scope_budget(&input, t, i64::MAX, reasons)?;
            if source_valuation {
                if positions
                    .iter()
                    .all(|(k, p)| p.size == 0.0 || marks.contains(k))
                {
                    causal_valuation(
                        &mut steps,
                        t,
                        b,
                        &positions,
                        &marks,
                        &mut pending_unknown,
                        reasons,
                    )?;
                }
            } else {
                push(&mut steps, t, b, &positions, 0.0, false)?;
            }
            cursor = end;
        } else if phase == 4 {
            let end = cursor + timeline[cursor..].partition_point(|e| e.0 == t && e.1 == phase);
            if pending_unknown {
                for &(_, _, _, i, _) in &timeline[cursor..end] {
                    let p = positions.get_mut(&keys[i]).unwrap();
                    if p.size != 0.0 && !marks.contains(&keys[i]) {
                        p.mark = selected[i].position.mark;
                        marks.insert(keys[i].clone());
                    }
                }
                if positions
                    .iter()
                    .all(|(k, p)| p.size == 0.0 || marks.contains(k))
                {
                    let b = scope_budget(&input, t, i64::MAX, reasons)?;
                    causal_valuation(
                        &mut steps,
                        t,
                        b,
                        &positions,
                        &marks,
                        &mut pending_unknown,
                        reasons,
                    )?;
                }
            }
            cursor = end;
        } else {
            if fill_time != Some(t) {
                fill_time = Some(t);
                ordinal = -1;
            }
            let pre = scope_budget(&input, t, ordinal, reasons)?;
            ordinal += 1;
            let post = scope_budget(&input, t, ordinal, reasons)?;
            let fill = &fill_tapes[i][j];
            if let Some(price) = fill.price.filter(|p| p.is_finite() && *p > 0.0) {
                for (k, p) in &mut positions {
                    if k.0 == keys[i].0 {
                        p.mark = price;
                        marks.insert(k.clone());
                    }
                }
            }
            if source_valuation {
                causal_valuation(
                    &mut steps,
                    t,
                    pre,
                    &positions,
                    &marks,
                    &mut pending_unknown,
                    reasons,
                )?;
            } else {
                push(&mut steps, t, pre, &positions, 0.0, false)?;
            }
            let p = positions.get_mut(&keys[i]).unwrap();
            let net = if let Some(e) = prepared.pairs[i].history.events.get(j) {
                p.size = direction(p) * e.after;
                p.basis = e.basis;
                if j + 1 == prepared.pairs[i].history.events.len() {
                    if let Some(r) = &prepared.pairs[i].history.reconciliation {
                        if r.applied_at == t && r.after == 0.0 {
                            p.size = 0.0;
                            p.basis = 0.0;
                        }
                    }
                }
                exact_upnl([e.gross_realized, e.fee])?
            } else {
                forward_fill(p, fill, reasons, &keys[i], exposure_fills)?
            };
            if !input
                .budget_observations
                .iter()
                .any(|f| f.timestamp == t && f.order == ordinal && !f.estimated)
            {
                reasons.insert("historical_fill_budget_estimate".into());
            }
            push_cashflow(&mut steps, t, post, &positions, net, reasons)?;
            cursor += 1;
        }
    }
    let before = positions.clone();
    for (i, p) in selected.iter().enumerate() {
        if fill_tapes[i].len() > prepared.pairs[i].history.events.len() {
            // This source observation predates a supported execution. Never
            // replay it again at the later capture and resurrect old inventory.
            continue;
        }
        let value = positions.get_mut(&keys[i]).unwrap();
        value.size = p.position.size;
        value.basis = p.position.basis;
    }
    let changed = positions
        .iter()
        .any(|(k, p)| before[k].size != p.size || before[k].basis != p.basis);
    if changed || steps.is_empty() {
        let b = scope_budget(&input, input.snapshot.now, i64::MAX, reasons)?;
        if !steps.last().is_some_and(|s| s.exposed) && held(&positions) {
            reasons.insert("unknown_prefix_current_basis_seed".into());
            let observed = selected
                .iter()
                .map(|p| (key(&p.symbol, p.position.pside), p.position.clone()))
                .collect();
            push(&mut steps, input.snapshot.now, b, &observed, 0.0, true)?;
        }
        push(&mut steps, input.snapshot.now, b, &positions, 0.0, false)?;
    }
    if source_valuation
        && ((pending_unknown && held(&positions))
            || positions
                .iter()
                .any(|(k, p)| p.size != 0.0 && !marks.contains(k)))
    {
        return Err(TapeError::Unavailable("causal_position_mark_unavailable"));
    }
    Ok((steps, positions))
}

fn forward_fill(
    p: &mut Position,
    fill: &Fill,
    reasons: &mut BTreeSet<String>,
    pair: &PairKey,
    exposure_fills: &mut BTreeMap<PairKey, i64>,
) -> Result<f64, String> {
    let dir = direction(p);
    let delta = fill.delta.filter(|v| v.is_finite()).unwrap_or_else(|| {
        reasons.insert("invalid_quantity".into());
        0.0
    }) * dir;
    let before = p.size.abs();
    let price = fill
        .price
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| {
            reasons.insert("estimated_fill_price".into());
            if p.basis > 0.0 {
                p.basis
            } else {
                p.mark
            }
        });
    let gross = fill.realized.filter(|v| v.is_finite()).unwrap_or_else(|| {
        reasons.insert("estimated_realized_pnl".into());
        if delta < 0.0 {
            p.pnl(dir * before.min(-delta), p.basis, price)
        } else {
            0.0
        }
    });
    let fee = fill.fee.filter(|v| v.is_finite()).unwrap_or_else(|| {
        reasons.insert("unknown_fee".into());
        0.0
    });
    let mut after = exact_upnl([before, delta])?;
    let scale = before.max(delta.abs());
    if after != 0.0
        && after.abs() <= 8.0 * f64::EPSILON * scale
        && p.quantity_step.is_none_or(|q| after.abs() < q / 2.0)
    {
        reasons.insert("quantity_roundoff".into());
        after = 0.0;
    }
    if after < 0.0 {
        reasons.insert("local_quantity_reconciliation".into());
        after = 0.0;
    }
    if delta > 0.0 {
        let total = before + delta;
        let weight = delta / total;
        p.basis = if p.inverse && before > 0.0 && p.basis > 0.0 {
            1.0 / ((1.0 - weight) / p.basis + weight / price)
        } else {
            (1.0 - weight) * p.basis + weight * price
        };
    }
    p.size = dir * after;
    if after == 0.0 {
        p.basis = 0.0;
    }
    if !p.size.is_finite() || !p.basis.is_finite() {
        return Err("nonfinite v9 forward position accounting".into());
    }
    // Only an applied canonical execution can explain a flat/held mismatch.
    // Raw crossing evidence also includes conflicting revisions.
    if (before == 0.0) != (after == 0.0) {
        exposure_fills.insert(pair.clone(), fill.timestamp);
    }
    exact_upnl([gross, fee])
}

#[derive(Debug)]
enum TapeError {
    Invalid(String),
    Unavailable(&'static str),
}
impl From<String> for TapeError {
    fn from(value: String) -> Self {
        Self::Invalid(value)
    }
}

fn causal_valuation(
    steps: &mut Vec<Step>,
    timestamp: i64,
    budget: f64,
    positions: &BTreeMap<PairKey, Position>,
    marks: &BTreeSet<PairKey>,
    pending_unknown: &mut bool,
    reasons: &mut BTreeSet<String>,
) -> Result<(), TapeError> {
    if positions
        .iter()
        .any(|(k, p)| p.size != 0.0 && !marks.contains(k))
    {
        return Err(TapeError::Unavailable("causal_position_mark_unavailable"));
    }
    if *pending_unknown && held(positions) {
        reasons.insert("unknown_prefix_causal_mark_seed".into());
        push(steps, timestamp, budget, positions, 0.0, true)?;
        *pending_unknown = false;
    } else {
        push(steps, timestamp, budget, positions, 0.0, false)?;
    }
    Ok(())
}

#[cfg(test)]
fn event_tape(
    ledger: &Ledger,
    reasons: &mut BTreeSet<String>,
    exposure_fills: &mut BTreeMap<PairKey, i64>,
) -> Result<(Vec<Step>, BTreeMap<PairKey, Position>), TapeError> {
    let (steps, facts) = event_tape_to(ledger, reasons, None, exposure_fills, None)?;
    Ok((steps, facts.positions))
}

fn event_tape_to(
    ledger: &Ledger,
    reasons: &mut BTreeSet<String>,
    through: Option<i64>,
    exposure_fills: &mut BTreeMap<PairKey, i64>,
    resume: Option<Resume<'_>>,
) -> Result<(Vec<Step>, BoundaryFacts), TapeError> {
    let boundary = resume
        .map(|r| &r.cursor.terminal)
        .or(ledger.boundary.as_ref());
    let after = resume.map_or(ledger.anchor_now, |r| r.cursor.through);
    let prices = |k: &PairKey| {
        resume.map_or_else(|| ledger.pairs[k].prices.as_ref(), |r| &r.append.prices[k])
    };
    if let Some(boundary) = boundary {
        reasons.extend(boundary.reasons.iter().cloned());
    }
    let (mut steps, mut positions, mut marks, mut pending_unknown) =
        if let Some(boundary) = boundary {
            (
                vec![boundary.baseline.clone()],
                boundary.positions.clone(),
                boundary.marks.clone(),
                boundary.pending_unknown,
            )
        } else {
            let (steps, positions) = bootstrap_steps(ledger, reasons, exposure_fills)?;
            let marks = positions.keys().cloned().collect();
            (steps, positions, marks, false)
        };
    let mut fills = BTreeMap::<PairKey, Vec<Fill>>::new();
    let mut account = BTreeMap::<PairKey, Vec<Inventory>>::new();
    // mark, pre-fill account, execution, ambiguous/post-fill account, budget,
    // first supported unknown-episode quote. Source clocks own economic time.
    let mut timeline = Vec::<(i64, u8, i64, &PairKey, usize)>::new();
    let mut cohorts = BTreeMap::<i64, Vec<(&PairKey, usize)>>::new();
    for (k, facts) in &ledger.pairs {
        positions.entry(k.clone()).or_insert_with(|| {
            let mut p = facts.metadata.clone();
            p.size = 0.0;
            p.basis = 0.0;
            p
        });
        if !marks.contains(k) {
            // A newly selected pair may already have a causal completed mark
            // at/before the immutable anchor, or share a marked instrument.
            // Its later current quote is never used for this lookup.
            let supported = facts
                .prices
                .range(i64::MIN, ledger.anchor_now)
                .next_back()
                .map(|(_, price)| price)
                .or_else(|| {
                    positions
                        .iter()
                        .find(|(pair, _)| pair.0 == k.0 && marks.contains(*pair))
                        .map(|(_, p)| p.mark)
                });
            if let Some(price) = supported {
                positions.get_mut(k).unwrap().mark = price;
                marks.insert(k.clone());
            }
        }
        // The merge proved suffix identities disjoint from the prefix.
        let suffix;
        let raw_fills = if resume.is_some() {
            suffix = facts
                .fills
                .iter()
                .filter(|f| f.timestamp > after)
                .cloned()
                .collect::<Vec<_>>();
            &suffix
        } else {
            &facts.fills
        };
        let canonical = hsl_history::canonical_fills(
            raw_fills,
            ledger.anchor_now,
            ledger.last_now,
            facts.metadata.pside,
            reasons,
        )
        .into_iter()
        .filter(|f| !ledger.bootstrap_fill(k, f))
        .collect::<Vec<_>>();
        for (i, f) in canonical.iter().enumerate() {
            if f.timestamp == ledger.anchor_now {
                reasons.insert("ambiguous_bootstrap_fill_phase".into());
            }
            cohorts.entry(f.timestamp).or_default().push((k, i));
        }
        for (t, index) in prices(k).indices(after, ledger.last_now) {
            if t > after && t.rem_euclid(60_000) == 0 {
                timeline.push((t, 0, 0, k, index));
            }
        }
        if !marks.contains(k) {
            timeline.push((facts.initial_mark_at.max(ledger.anchor_now), 5, 0, k, 0));
        }
        let initial = ledger.anchor["snapshot"]["pairs"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|p| {
                p["symbol"].as_str() == Some(k.0.as_str())
                    && u8::from(p["position"]["pside"] == "short") == k.1
            });
        let previous = initial.map_or((0.0, 0.0, ledger.anchor_now), |p| {
            (
                p["position"]["size"].as_f64().unwrap(),
                p["position"]["basis"].as_f64().unwrap(),
                p["position_at"].as_i64().unwrap(),
            )
        });
        // Even a conflicting revision excluded from canonical replay can
        // supply crossing evidence. Query again after each receipt/correction.
        let executions = facts
            .fills
            .iter()
            .filter(|f| f.delta.is_some_and(|delta| delta != 0.0))
            .map(|f| f.timestamp);
        let (start, inventory) = resume
            .and_then(|r| r.prior.pairs[k].positions.last_read())
            .filter(|(at, _)| ledger.boundary.is_none() || *at > ledger.anchor_now)
            .unwrap_or((
                previous.2,
                Inventory {
                    size: previous.0,
                    basis: previous.1,
                },
            ));
        let mut observations = vec![];
        for (source, inventory) in facts.positions.reconciliations(
            inventory,
            start.max(previous.2),
            boundary.map(|_| after),
            executions,
        ) {
            let at = source.max(ledger.anchor_now);
            let phase = if source == at
                && canonical
                    .binary_search_by_key(&at, |fill| fill.timestamp)
                    .is_ok()
            {
                reasons.insert("ambiguous_position_fill_phase".into());
                3
            } else {
                1
            };
            // Keep source ordering even where several older source clocks
            // are clamped onto the immutable initializer boundary. Indices
            // retain capture order for actual equal-source observations.
            timeline.push((at, phase, source, k, observations.len()));
            observations.push(inventory);
        }
        account.insert(k.clone(), observations);
        fills.insert(k.clone(), canonical);
    }
    let budget_key = positions.keys().next().cloned();
    if let Some(k) = &budget_key {
        for fact in ledger
            .budgets
            .range((
                std::ops::Bound::Excluded((after, i64::MAX)),
                std::ops::Bound::Unbounded,
            ))
            .map(|(_, f)| f)
            .filter(|f| !f.estimated)
        {
            if fact.observed_at.is_some()
                && fact.order == i64::MAX
                && cohorts.contains_key(&fact.timestamp)
            {
                reasons.insert("ambiguous_budget_fill_phase".into());
            }
            timeline.push((fact.timestamp, 4, 0, k, 0));
        }
    }
    for (t, cohort) in cohorts {
        let one_pair = cohort.iter().all(|(k, _)| k == &cohort[0].0);
        let sequences: BTreeSet<_> = cohort
            .iter()
            .filter_map(|(k, i)| fills[*k][*i].sequence)
            .collect();
        let exact = (one_pair || ledger.global_sequence) && sequences.len() == cohort.len();
        if cohort.len() > 1 && !exact {
            reasons.insert("ambiguous_same_time_fill_order".into());
        }
        for (k, i) in cohort {
            let sequence = if exact {
                fills[k][i].sequence.unwrap()
            } else {
                0
            };
            timeline.push((t, 2, sequence, k, i));
        }
    }
    timeline.sort();
    let mut cursor = 0;
    let mut fill_time = None;
    let mut ordinal = -1;
    while cursor < timeline.len() {
        let (t, phase, _, k, i) = timeline[cursor];
        if through.is_some_and(|cutoff| t > cutoff) {
            break;
        }
        if phase == 2 {
            if fill_time != Some(t) {
                fill_time = Some(t);
                ordinal = -1;
            }
            let pre = ledger.scope_budget(t, ordinal, reasons)?;
            ordinal += 1;
            let post = ledger.scope_budget(t, ordinal, reasons)?;
            let f = &fills[k][i];
            if let Some(price) = f.price.filter(|v| v.is_finite() && *v > 0.0) {
                for (pair, p) in &mut positions {
                    if pair.0 == k.0 {
                        p.mark = price;
                        if !marks.contains(pair) {
                            marks.insert(pair.clone());
                        }
                    }
                }
            }
            causal_valuation(
                &mut steps,
                t,
                pre,
                &positions,
                &marks,
                &mut pending_unknown,
                reasons,
            )?;
            let net = forward_fill(positions.get_mut(k).unwrap(), f, reasons, k, exposure_fills)?;
            if !ledger
                .budgets
                .get(&(t, ordinal))
                .is_some_and(|f| !f.estimated)
            {
                reasons.insert("historical_fill_budget_estimate".into());
            }
            if positions
                .iter()
                .any(|(k, p)| p.size != 0.0 && !marks.contains(k))
            {
                return Err(TapeError::Unavailable("causal_position_mark_unavailable"));
            }
            push_cashflow(&mut steps, t, post, &positions, net, reasons)?;
            cursor += 1;
        } else {
            let end = cursor + timeline[cursor..].partition_point(|e| e.0 == t && e.1 == phase);
            let core_exposed = steps.last().is_some_and(|s| s.exposed);
            let account_flattens = phase == 1
                && core_exposed
                && positions.iter().all(|(pair, position)| {
                    timeline[cursor..end]
                        .iter()
                        .rev()
                        .find(|(_, _, _, key, _)| *key == pair)
                        .map_or(position.size == 0.0, |(_, _, _, _, index)| {
                            account[pair][*index].size == 0.0
                        })
                });
            if account_flattens {
                // Assess retained gross exposure at the actual account source
                // clock before the whole cohort becomes flat. Carried minutes
                // may retire an older RED. Keep the same causal mark/budget
                // phase; later quotes and account budgets are not pre-facts.
                let b = ledger.scope_budget(t, if phase <= 1 { -1 } else { i64::MAX }, reasons)?;
                causal_valuation(
                    &mut steps,
                    t,
                    b,
                    &positions,
                    &marks,
                    &mut pending_unknown,
                    reasons,
                )?;
            }
            let mut changed = phase == 0 || phase == 4;
            for &(_, _, _, pair, index) in &timeline[cursor..end] {
                if phase == 4 {
                    continue;
                }
                let p = positions.get_mut(pair).unwrap();
                if phase == 0 {
                    p.mark = prices(pair).price(index);
                    if !marks.contains(pair) {
                        marks.insert(pair.clone());
                    }
                } else if phase == 5 {
                    // A current quote initializes an otherwise unpriceable new
                    // unknown episode at its own observation clock only.
                    if pending_unknown && !marks.contains(pair) && p.size != 0.0 {
                        p.mark = ledger.pairs[pair].metadata.mark;
                        marks.insert(pair.clone());
                        changed = true;
                    }
                } else {
                    let actual = account[pair][index];
                    if (p.size == 0.0) != (actual.size == 0.0) {
                        exposure_fills.remove(pair);
                    }
                    changed |= p.size != actual.size || p.basis != actual.basis;
                    if p.size != actual.size {
                        reasons.insert("current_quantity_reconciliation".into());
                    }
                    if p.size != 0.0 && p.basis != actual.basis {
                        reasons.insert("current_basis_reconciliation".into());
                    }
                    p.size = actual.size;
                    p.basis = actual.basis;
                }
            }
            if changed {
                let complete = positions
                    .iter()
                    .all(|(k, p)| p.size == 0.0 || marks.contains(k));
                if !core_exposed && held(&positions) {
                    pending_unknown = true;
                }
                if !complete && pending_unknown {
                    cursor = end;
                    continue;
                }
                let b = ledger.scope_budget(t, if phase <= 1 { -1 } else { i64::MAX }, reasons)?;
                causal_valuation(
                    &mut steps,
                    t,
                    b,
                    &positions,
                    &marks,
                    &mut pending_unknown,
                    reasons,
                )?;
            }
            cursor = end;
        }
    }
    if pending_unknown && through.is_none() {
        return Err(TapeError::Unavailable("causal_position_mark_unavailable"));
    }
    let baseline = steps.last().cloned().ok_or_else(|| {
        TapeError::Invalid("live HSL checkpoint has no committed observation".into())
    })?;
    Ok((
        steps,
        BoundaryFacts {
            positions,
            marks,
            pending_unknown,
            baseline,
            reasons: reasons.clone(),
        },
    ))
}

impl HslV9Replay {
    fn checkpoint(&mut self, policy: &Policy, selected: &BTreeSet<PairKey>) -> Result<(), String> {
        let ledger = self.ledger.as_ref().unwrap();
        if ledger.last_now - ledger.origin <= self.retention_horizon.saturating_mul(2) {
            return Ok(());
        }
        // Stop just before a whole-minute cohort. The current acquisition
        // window then lies strictly after the compact boundary.
        let cutoff = (ledger.last_now - self.retention_horizon).div_euclid(60_000) * 60_000 - 1;
        if cutoff < ledger.anchor_now || cutoff <= ledger.origin {
            return Ok(());
        }
        let (prefix, mut boundary) = match event_tape_to(
            ledger,
            &mut BTreeSet::new(),
            Some(cutoff),
            &mut BTreeMap::new(),
            None,
        ) {
            Ok(prefix) => prefix,
            Err(TapeError::Invalid(error)) => return Err(error),
            Err(TapeError::Unavailable(_)) => return Ok(()),
        };
        let mut recorder = self.boundary_recorder.clone().unwrap_or_default();
        for step in &prefix[usize::from(ledger.boundary.is_some())..] {
            step.apply(policy, &mut recorder)?;
        }
        // Counts and scalar lifecycle are cumulative; diagnostic event vectors
        // and historical step/grid arrays belong only to the retained suffix.
        recorder.events.clear();
        boundary.baseline.timestamp = cutoff;
        boundary.baseline.net = 0.0;
        boundary.baseline.seed = false;
        let ledger = self.ledger.as_mut().unwrap();
        for facts in ledger.pairs.values_mut() {
            let mut suffix = RetainedPrices::default();
            suffix.append(facts.prices.range(cutoff + 1, i64::MAX));
            suffix.trim();
            facts.prices = Arc::new(suffix);
            facts.fills.retain(|f| f.timestamp > cutoff);
            facts.positions.prune(cutoff);
        }
        ledger.pairs.retain(|k, facts| {
            selected.contains(k)
                || boundary.positions.get(k).is_some_and(|p| p.size != 0.0)
                || !facts.prices.is_empty()
                || !facts.fills.is_empty()
                || !facts.positions.is_empty()
        });
        boundary
            .positions
            .retain(|k, _| ledger.pairs.contains_key(k));
        boundary.marks.retain(|k| ledger.pairs.contains_key(k));
        let predecessor = ledger
            .budgets
            .range(..=(cutoff, i64::MAX))
            .next_back()
            .map(|(k, _)| *k);
        ledger
            .budgets
            .retain(|k, _| k.0 > cutoff || Some(*k) == predecessor);
        let pairs: Vec<_> = boundary
            .positions
            .iter()
            .map(|(k, position)| {
                json!({
                    "symbol":k.0,"position":position,"position_at":cutoff,"mark_at":cutoff,
                    "fills_started_at":null,"fills_at":null,"prices_at":cutoff,
                    "fills":[],"prices":{},"revisions":[0,0,0,0],"fills_position_anchor":null
                })
            })
            .collect();
        let anchor = Arc::make_mut(&mut ledger.anchor);
        anchor["snapshot"]["start"] = json!(cutoff);
        anchor["snapshot"]["now"] = json!(cutoff);
        anchor["snapshot"]["pairs"] = json!(pairs);
        anchor["budget_observations"] = json!([]);
        anchor["invalidated_price_symbols"] = json!([]);
        ledger.anchor_fill_ids.clear();
        ledger.origin = cutoff;
        ledger.anchor_now = cutoff;
        self.committed = Arc::new(self.committed.after_checkpoint(cutoff));
        self.cursor = None;
        self.recorder
            .events
            .retain(|event| event.timestamp > cutoff);
        ledger.boundary = Some(boundary);
        self.boundary_recorder = Some(recorder);
        Ok(())
    }

    fn evaluate_inner(
        &mut self,
        raw: Value,
        input: Input,
        prior: Option<&Ledger>,
        delta: &mut Option<Append>,
    ) -> Result<Output, String> {
        let policy = Policy::new(
            input.memory_ema_span_minutes,
            input.drawdown_fraction_ema_span_minutes,
            input.drawdown_threshold_fraction,
            input.cooldown_ms,
        )?;
        if input
            .snapshot
            .now
            .checked_sub(input.snapshot.start)
            .is_none_or(|v| !(0..=90 * 86_400_000).contains(&v))
        {
            return Err("invalid v9 live continuity acquisition interval".into());
        }
        self.retention_horizon = (input.snapshot.now - input.snapshot.start)
            .max(input.cooldown_ms)
            .max(60_000);
        if input
            .budget_observations
            .windows(2)
            .any(|w| (w[0].timestamp, w[0].order) >= (w[1].timestamp, w[1].order))
            || input.budget_observations.iter().any(|f| {
                f.timestamp < 0
                    || f.timestamp > input.snapshot.now
                    || f.observed_at
                        .is_some_and(|at| at < f.timestamp || at > input.snapshot.now)
            })
        {
            return Err("unordered or future v9 continuity budget observations".into());
        }
        let mut reasons = BTreeSet::new();
        let prepared = hsl_snapshot::prepare_replay(&input.snapshot)?;
        reasons.extend(prepared.reasons);
        if let Some(ledger) = &self.ledger {
            if Ledger::policy_key(&raw).as_array().unwrap()[..3]
                != ledger.policy_key.as_array().unwrap()[..3]
            {
                return Err("live HSL scope topology changed within one factual owner".into());
            }
            if input.snapshot.now < ledger.last_now {
                return Err("live HSL observation clock moved backwards".into());
            }
        }
        if matches!(input.snapshot.mode, hsl_snapshot::Mode::Coin) && input.slots == 0 {
            if hsl_snapshot::select(&input.snapshot)?
                .iter()
                .any(|pair| pair.position.size != 0.0)
            {
                return Err("held enabled HSL scope has zero configured slots".into());
            }
            reasons.insert("inactive_scope".into());
            return Ok(Output {
                continuity: None,
                unavailable_reason: None,
                decision: None,
                risk: None,
                events: vec![],
                reasons,
                observations: 0,
                episodes: 0,
            });
        }
        for f in &input.budget_observations {
            budget(
                f.balance,
                &input.snapshot.mode,
                f.slots,
                f.scale_budget_with_excess_allowance,
                f.exposure_budget.as_ref(),
            )?;
        }
        let reconstruct = self.ledger.as_ref().and_then(|ledger| {
            ledger.boundary.as_ref()?;
            if ledger.policy_key != Ledger::policy_key(&raw) {
                Some("policy_changed_beyond_retained_support")
            } else if input.snapshot.start <= ledger.origin
                && (!input.invalidated_price_symbols.is_empty()
                    || input.snapshot.pairs.iter().any(|pair| {
                        pair.prices.keys().any(|at| {
                            input.snapshot.start <= *at
                                && *at <= ledger.origin
                                && *at <= pair.prices_at
                                && *at <= input.snapshot.now
                        }) || hsl_snapshot::causal_fills(pair, input.snapshot.now)
                            .iter()
                            .any(|fill| {
                                input.snapshot.start <= fill.timestamp
                                    && fill.timestamp <= ledger.origin
                            })
                    }))
            {
                Some("request_before_retained_support")
            } else if input.budget_observations.iter().any(|fact| {
                fact.timestamp <= ledger.origin
                    && ledger
                        .budgets
                        .range(..=(ledger.origin, i64::MAX))
                        .next_back()
                        .is_some_and(|(_, prior)| {
                            fact.balance != prior.balance
                                || fact.slots != prior.slots
                                || fact.scale_budget_with_excess_allowance
                                    != prior.scale_budget_with_excess_allowance
                                || json!(fact.exposure_budget) != json!(prior.exposure_budget)
                        })
            }) {
                Some("budget_correction_before_retained_support")
            } else if input.snapshot.pairs.iter().any(|pair| {
                pair.position_at <= ledger.origin
                    && ledger
                        .boundary
                        .as_ref()
                        .unwrap()
                        .positions
                        .get(&key(&pair.symbol, pair.position.pside))
                        .map_or(pair.position.size != 0.0, |p| {
                            p.size != pair.position.size || p.basis != pair.position.basis
                        })
            }) {
                Some("position_correction_before_retained_support")
            } else {
                None
            }
        });
        if let Some(reason) = reconstruct {
            self.ledger = None;
            self.boundary_recorder = None;
            self.committed = Default::default();
            self.cache_valid = false;
            self.reconstruction = Some(reason);
        }
        let initialized = self.ledger.is_none();
        if initialized {
            self.reconstruction.get_or_insert("bounded_bootstrap");
            self.ledger = Some(Ledger::new(raw.clone(), &input));
        }
        let ledger = self.ledger.as_mut().unwrap();
        let policy_changed = ledger.policy_key != Ledger::policy_key(&raw);
        // An unmarked pair may still need the birth-quote phase. Checkpointing
        // also requires the entire ledger, including the candidate suffix.
        let cursor = self.cursor.take().filter(|c| {
            self.cache_valid
                && !policy_changed
                && c.terminal.marks.len() == ledger.pairs.len()
                && input.snapshot.now - ledger.origin <= self.retention_horizon.saturating_mul(2)
        });
        *delta = ledger.merge(&raw, &input, &mut reasons, cursor.as_ref().and(prior))?;
        let resume = match (cursor.as_ref(), prior, delta.as_ref()) {
            (Some(cursor), Some(prior), Some(append)) => Some(Resume {
                cursor,
                prior,
                append,
            }),
            _ => None,
        };
        let mut exposure_fills = resume
            .map(|r| r.cursor.exposure_fills.clone())
            .unwrap_or_default();
        // Keep current admission diagnostics out of the committed prefix.
        let mut tape_reasons = BTreeSet::new();
        let tape = event_tape_to(ledger, &mut tape_reasons, None, &mut exposure_fills, resume);
        reasons.extend(tape_reasons);
        let (steps, terminal_facts) = match tape {
            Ok(steps) => steps,
            Err(TapeError::Invalid(error)) => return Err(error),
            Err(TapeError::Unavailable(reason)) => {
                // A ready suffix can follow an unavailable current account
                // cohort. Compact its reconstructible predecessor regardless;
                // unsupported old history cannot grow without bound forever.
                let selected = hsl_snapshot::select(&input.snapshot)?
                    .into_iter()
                    .map(|p| key(&p.symbol, p.position.pside))
                    .collect();
                self.checkpoint(&policy, &selected)?;
                let ledger = self.ledger.as_ref().unwrap();
                if ledger.last_now - ledger.origin > self.retention_horizon.saturating_mul(2)
                    && ledger.anchor_now < ledger.last_now - self.retention_horizon
                {
                    self.ledger = None;
                    self.boundary_recorder = None;
                    self.committed = Default::default();
                    self.cache_valid = false;
                    self.reconstruction = Some("unavailable_prefix_reconstruction");
                    return self.evaluate_inner(raw, input, None, delta);
                }
                self.cache_valid = false;
                return Ok(Output {
                    continuity: None,
                    unavailable_reason: Some(reason.into()),
                    decision: None,
                    risk: None,
                    events: vec![],
                    reasons,
                    observations: 0,
                    episodes: 0,
                });
            }
        };
        let terminal = &terminal_facts.positions;
        let selected = hsl_snapshot::select(&input.snapshot)?;
        let current: BTreeMap<_, _> = selected
            .iter()
            .map(|p| (key(&p.symbol, p.position.pside), p.position.clone()))
            .collect();
        if terminal
            .iter()
            .any(|(k, p)| p.size != 0.0 && !current.contains_key(k))
        {
            self.checkpoint(&policy, &current.keys().cloned().collect())?;
            self.cache_valid = false;
            return Ok(Output {
                continuity: None,
                unavailable_reason: Some("causal_scope_inventory_unavailable".into()),
                decision: None,
                risk: None,
                events: vec![],
                reasons,
                observations: 0,
                episodes: 0,
            });
        }
        // A partial execution can leave both snapshots exposed while changing
        // their UPNL. A quote preview cannot apply the older account quantity
        // after the newer economic fill; that would debit the same loss twice.
        // When gross exposure changes, require a strictly later execution
        // for every pair crossing flat. Unexplained previews remain fatal.
        let exposure_changed = held(&current) != held(terminal);
        let stale_quantity = if exposure_changed {
            selected.iter().all(|pair| {
                let k = key(&pair.symbol, pair.position.pside);
                terminal.get(&k).is_some_and(|p| {
                    (p.size == 0.0) == (pair.position.size == 0.0)
                        || exposure_fills
                            .get(&k)
                            .is_some_and(|&at| pair.position_at < at)
                })
            })
        } else {
            selected.iter().any(|pair| {
                let k = key(&pair.symbol, pair.position.pside);
                terminal.get(&k).is_some_and(|p| {
                    (p.size != pair.position.size || p.basis != pair.position.basis)
                        && ledger.pairs[&k].fills.iter().any(|f| {
                            f.delta.is_some_and(|d| d != 0.0)
                                && pair.position_at < f.timestamp
                                && f.timestamp <= input.snapshot.now
                        })
                })
            })
        };
        let append = resume.is_some()
            || (self.cache_valid
                && !policy_changed
                && match prior {
                    Some(old) => self.committed.matches(old, cursor.as_ref(), &steps)?,
                    None => false,
                });
        let first = if resume.is_some() {
            1 // The cursor baseline supplies prior exposure, already folded.
        } else if append {
            self.committed.count
        } else {
            usize::from(ledger.boundary.is_some())
        };
        let preview_event = || -> Result<Event, String> {
            Ok(Event {
                timestamp_ms: input.snapshot.now,
                budget: budget(
                    input.snapshot.balance,
                    &input.snapshot.mode,
                    input.slots,
                    input.scale_budget_with_excess_allowance,
                    input.exposure_budget.as_ref(),
                )?,
                upnl: upnl(&current)?,
                net_realized_pnl: 0.0,
                exposed: held(&current),
            })
        };
        if stale_quantity {
            if exposure_changed {
                // Preserve errors in the economic fold without committing it
                // or asking preview to consume an inventory transition.
                let mut check = if append {
                    self.recorder.clone()
                } else {
                    self.boundary_recorder.clone().unwrap_or_default()
                };
                for step in &steps[first..] {
                    step.apply(&policy, &mut check)?;
                }
                // Preview would reject the inventory mismatch before narrowing
                // its inputs. Keep the same finite binary32 input contract.
                let event = preview_event()?;
                if !(event.budget as f32).is_finite() || !(event.upnl as f32).is_finite() {
                    return Err("HSL preview input is outside the finite v9 risk domain".into());
                }
            }
            self.checkpoint(&policy, &current.keys().cloned().collect())?;
            self.cache_valid = false;
            return Ok(Output {
                continuity: None,
                unavailable_reason: Some("causal_position_snapshot_precedes_fill".into()),
                decision: None,
                risk: None,
                events: vec![],
                reasons,
                observations: 0,
                episodes: 0,
            });
        }
        if !append {
            self.recorder = self.boundary_recorder.clone().unwrap_or_default();
            self.rebuilds += 1;
        }
        for step in &steps[first..] {
            step.apply(&policy, &mut self.recorder)?;
            self.advances += 1;
        }
        self.cursor = Some(Cursor {
            upnl_xor: match resume {
                Some(r) => r.cursor.upnl_xor ^ upnl_xor(&steps[1..]),
                None => upnl_xor(&steps),
            },
            through: ledger.last_now,
            terminal: terminal_facts,
            exposure_fills,
        });
        if let Some(delta) = delta {
            delta.steps = steps;
        } else {
            let mut committed = Committed::default();
            committed.extend(&steps);
            self.committed = Arc::new(committed);
            drop(steps); // A checkpoint may need its own temporary tape.
        }
        self.cache_valid = true;
        let selected_keys = current.keys().cloned().collect();
        self.checkpoint(&policy, &selected_keys)?;
        let preview = self.recorder.state.preview(&policy, preview_event()?)?;
        let mut report = self.recorder.clone();
        report.record(&preview);
        let (red_at, flat_at) = if preview.action == crate::hsl_intent::Action::Normal {
            (None, None)
        } else {
            (report.red_at, report.flat_at)
        };
        let decision = crate::hsl_intent::Decision {
            timestamp: input.snapshot.now,
            action: preview.action,
            red_at,
            flat_at,
            reason: if preview.action == crate::hsl_intent::Action::Panic {
                "drawdown"
            } else if preview.action == crate::hsl_intent::Action::Halted {
                "stop_flattened"
            } else {
                "green"
            },
            signal_raw_fraction: preview.signal_raw_fraction,
            signal_ema_fraction: preview.signal_ema_fraction,
            numeric_range_approximation: false,
        };
        Ok(Output {
            continuity: None,
            unavailable_reason: None,
            decision: Some(decision),
            risk: Some(preview),
            events: report.events,
            reasons,
            observations: report.observations,
            episodes: report.episodes,
        })
    }
    fn consume(&mut self, raw: Value, input: Input) -> Result<Output, String> {
        // Producer failures leave both facts and the derived cache untouched.
        let mut next = self.clone();
        let mut delta = None;
        let mut output = next.evaluate_inner(raw, input, self.ledger.as_ref(), &mut delta)?;
        output.continuity = Some(ContinuityStatus {
            initialized: next.ledger.is_some(),
            bootstrap_origin_ms: next.ledger.as_ref().map(|l| l.bootstrap_origin),
            bootstrap_observed_ms: next.ledger.as_ref().map(|l| l.bootstrap_observed),
            retained_from_ms: next
                .ledger
                .as_ref()
                .map(|l| l.origin + i64::from(l.boundary.is_some())),
            boundary_at_ms: next
                .ledger
                .as_ref()
                .filter(|l| l.boundary.is_some())
                .map(|l| l.origin),
            retention_horizon_ms: next.retention_horizon,
            reconstruction: next.reconstruction.unwrap_or("not_initialized"),
        });
        *self = next;
        if let Some(delta) = delta {
            let ledger = self.ledger.as_mut().unwrap();
            for (k, prices) in delta.prices {
                if !prices.is_empty() {
                    Arc::make_mut(&mut ledger.pairs.get_mut(&k).unwrap().prices)
                        .append_suffix(&prices);
                }
            }
            if delta.steps.len() > 1 {
                Arc::make_mut(&mut self.committed).extend(&delta.steps[1..]);
            }
        }
        Ok(output)
    }
}

#[pymethods]
impl HslV9Replay {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn evaluate(&mut self, input_json: &str) -> PyResult<String> {
        let raw: Value =
            serde_json::from_str(input_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let input = Input::deserialize(&raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let output = self.consume(raw, input).map_err(PyValueError::new_err)?;
        serde_json::to_string(&output).map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn evaluate_grids(
        &mut self,
        input_json: &str,
        grids: Vec<PyRef<'_, HslPriceGrid>>,
    ) -> PyResult<String> {
        let raw: Value =
            serde_json::from_str(input_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut input =
            Input::deserialize(&raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
        attach_grids(&mut input, grids).map_err(PyValueError::new_err)?;
        let output = self.consume(raw, input).map_err(PyValueError::new_err)?;
        serde_json::to_string(&output).map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn clear_derived_cache(&mut self) {
        self.cursor = None;
        self.cache_valid = false;
    }

    fn cache_info(&self) -> BTreeMap<String, usize> {
        let mut info = BTreeMap::from([
            ("initialized".into(), usize::from(self.ledger.is_some())),
            ("rebuilds".into(), self.rebuilds),
            ("advanced_events".into(), self.advances),
            ("committed_events".into(), self.committed.count),
            (
                "retained_pairs".into(),
                self.ledger.as_ref().map_or(0, |l| l.pairs.len()),
            ),
            ("retained_events".into(), self.recorder.events.len()),
        ]);
        for (name, count) in [
            (
                "retained_prices",
                self.ledger
                    .as_ref()
                    .map_or(0, |l| l.pairs.values().map(|p| p.prices.len()).sum()),
            ),
            (
                "retained_fills",
                self.ledger
                    .as_ref()
                    .map_or(0, |l| l.pairs.values().map(|p| p.fills.len()).sum()),
            ),
            (
                "retained_positions",
                self.ledger
                    .as_ref()
                    .map_or(0, |l| l.pairs.values().map(|p| p.positions.len()).sum()),
            ),
            (
                "retained_position_clocks",
                self.ledger.as_ref().map_or(0, |l| {
                    l.pairs.values().map(|p| p.positions.clock_count()).sum()
                }),
            ),
            (
                "retained_budgets",
                self.ledger.as_ref().map_or(0, |l| l.budgets.len()),
            ),
            (
                "boundary_pairs",
                self.ledger
                    .as_ref()
                    .and_then(|l| l.boundary.as_ref())
                    .map_or(0, |b| b.positions.len()),
            ),
        ] {
            info.insert(name.into(), count);
        }
        info
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hsl_intent::Action;

    fn facts(now: i64, start: i64, mark: f64) -> Value {
        json!({"snapshot":{"now":now,"start":start,"balance":1000.0,"balance_at":now,
            "config_at":now,"max_current_age_ms":60000,"mode":"coin","pside":"long","symbol":"A",
            "pairs":[{"symbol":"A","position":{"size":1.0,"basis":100.0,"mark":mark,
                "multiplier":1.0,"inverse":false,"pside":"long"},"position_at":now,"mark_at":now,
                "fills_started_at":null,"fills_at":null,"prices_at":now,"prices":{},"fills":[],
                "revisions":[0,0,0,0],"fills_position_anchor":null}]},
            "slots":1,"scale_budget_with_excess_allowance":false,"exposure_budget":null,
            "memory_ema_span_minutes":43200.0,"drawdown_fraction_ema_span_minutes":1000000.0,"drawdown_threshold_fraction":0.005,"cooldown_ms":60000,
            "budget_observations":[{"timestamp":0,"order":-1,"balance":1000.0,"slots":1,
                "scale_budget_with_excess_allowance":false,"exposure_budget":null,"estimated":true}]})
    }
    fn run(replay: &mut HslV9Replay, value: Value) -> Output {
        replay
            .consume(value.clone(), serde_json::from_value(value).unwrap())
            .unwrap()
    }
    impl HslV9Replay {
        fn rebuilt_steps(&self) -> Vec<Step> {
            let (steps, _) = event_tape(
                self.ledger.as_ref().unwrap(),
                &mut BTreeSet::new(),
                &mut BTreeMap::new(),
            )
            .unwrap();
            let mut expected = Committed::default();
            expected.extend(&steps);
            assert_eq!(*self.committed, expected);
            steps
        }
    }
    fn risk(value: &Output) -> Value {
        serde_json::to_value(&value.risk).unwrap()
    }

    #[test]
    fn budget_lookup_preserves_same_clock_fill_phases_and_estimates() {
        let mut input: Input = serde_json::from_value(facts(120_000, 0, 100.0)).unwrap();
        input.budget_observations[0].balance = 1100.0;
        let estimated = &input.budget_observations[0];
        let first = BudgetFact {
            timestamp: 60_000,
            balance: 900.0,
            estimated: false,
            ..estimated.clone()
        };
        input.budget_observations.extend([
            first.clone(),
            BudgetFact {
                order: 0,
                balance: 800.0,
                ..first.clone()
            },
            BudgetFact {
                order: i64::MAX,
                balance: 700.0,
                ..first
            },
        ]);
        let raw = input_value(&input);
        let mut ledger = Ledger::new(raw.clone(), &input);
        ledger
            .merge(&raw, &input, &mut BTreeSet::new(), None)
            .unwrap();
        let mut newer: Input = serde_json::from_value(raw).unwrap();
        newer.snapshot.balance = 1200.0;
        ledger
            .merge(&input_value(&newer), &newer, &mut BTreeSet::new(), None)
            .unwrap();
        for (timestamp, order, expected, estimated) in [
            (0, -2, 1000.0, true),
            (59_999, i64::MAX, 1100.0, true),
            (60_000, -2, 1100.0, true),
            (60_000, -1, 900.0, false),
            (60_000, 0, 800.0, false),
            (60_000, 1, 800.0, false),
            (60_000, i64::MAX, 700.0, false),
            (120_000, -1, 700.0, false),
        ] {
            let mut reasons = BTreeSet::new();
            assert_eq!(
                scope_budget(&input, timestamp, order, &mut reasons),
                Ok(expected)
            );
            assert_eq!(reasons.contains("historical_budget_estimate"), estimated);
            let mut forward_reasons = BTreeSet::new();
            assert_eq!(
                ledger.scope_budget(timestamp, order, &mut forward_reasons),
                Ok(expected)
            );
            assert_eq!(forward_reasons, reasons);
        }
    }

    fn sparse_account_facts(now: i64, size: f64, mode: &str, short: bool, slow: f64) -> Value {
        let mut value = facts(now, 0, if short { 110.0 } else { 90.0 });
        value["snapshot"]["balance"] = json!(100.0);
        value["snapshot"]["mode"] = json!(mode);
        value["snapshot"]["pside"] = if mode == "portfolio" {
            Value::Null
        } else {
            json!(if short { "short" } else { "long" })
        };
        value["snapshot"]["symbol"] = if mode == "coin" {
            json!("A")
        } else {
            Value::Null
        };
        let pair = &mut value["snapshot"]["pairs"][0];
        pair["position"]["pside"] = json!(if short { "short" } else { "long" });
        pair["position"]["size"] = json!(if short { -size } else { size });
        pair["position"]["basis"] = json!(if size == 0.0 { 0.0 } else { 100.0 });
        value["memory_ema_span_minutes"] = json!(slow);
        value["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        value["drawdown_threshold_fraction"] = json!(0.05);
        value["budget_observations"][0]["balance"] = json!(100.0);
        value
    }

    #[test]
    fn sparse_account_flatten_does_not_latch_red_before_carried_green() {
        for mode in ["coin", "pside", "portfolio"] {
            for short in [false, true] {
                let mut replay = HslV9Replay::default();
                let first = run(&mut replay, sparse_account_facts(1, 1.0, mode, short, 1.0));
                assert_eq!(first.risk.as_ref().unwrap().action, Action::Panic);
                assert_eq!(first.risk.as_ref().unwrap().drawdown_memory_usd, 10.0);
                let advances = replay.advances;
                let query = run(
                    &mut replay,
                    sparse_account_facts(60001, 1.0, mode, short, 1.0),
                );
                assert_eq!(query.risk.as_ref().unwrap().action, Action::Normal);
                assert_eq!(
                    replay.advances, advances,
                    "quote preview must remain disposable"
                );
                let flat = sparse_account_facts(120001, 0.0, mode, short, 1.0);
                let output = run(&mut replay, flat.clone());
                assert_eq!(output.risk.as_ref().unwrap().action, Action::Normal);
                assert_eq!(output.risk.as_ref().unwrap().cooldown_until, None);
                assert!(!output.risk.as_ref().unwrap().flatten_qualified);
                let expected = risk(&output);
                assert_eq!(risk(&run(&mut replay, flat.clone())), expected);
                replay.clear_derived_cache();
                assert_eq!(risk(&run(&mut replay, flat)), expected);
            }
        }
    }

    #[test]
    fn sparse_account_pre_red_post_green_keeps_one_known_cooldown() {
        for mode in ["coin", "pside", "portfolio"] {
            for short in [false, true] {
                let mut replay = HslV9Replay::default();
                run(
                    &mut replay,
                    sparse_account_facts(1, 1.0, mode, short, 43200.0),
                );
                let flat = sparse_account_facts(60001, 0.0, mode, short, 43200.0);
                let stopped = run(&mut replay, flat.clone());
                assert!(
                    !stopped.risk.as_ref().unwrap().red,
                    "post-accounting is GREEN"
                );
                assert_eq!(stopped.risk.as_ref().unwrap().action, Action::Halted);
                assert_eq!(stopped.risk.as_ref().unwrap().cooldown_until, Some(120001));
                let expected = risk(&stopped);
                assert_eq!(risk(&run(&mut replay, flat)), expected);
                replay.clear_derived_cache();
                let later = run(
                    &mut replay,
                    sparse_account_facts(90001, 0.0, mode, short, 43200.0),
                );
                assert_eq!(later.risk.as_ref().unwrap().cooldown_until, Some(120001));
                assert_eq!(later.risk.as_ref().unwrap().action, Action::Halted);
                let expired = run(
                    &mut replay,
                    sparse_account_facts(120001, 0.0, mode, short, 43200.0),
                );
                assert_eq!(expired.risk.as_ref().unwrap().cooldown_until, Some(120001));
                assert_eq!(expired.risk.as_ref().unwrap().action, Action::Normal);
            }
        }
    }

    #[test]
    fn sparse_account_pre_assessment_does_not_backdate_a_later_quote() {
        for mode in ["coin", "pside", "portfolio"] {
            for short in [false, true] {
                let mut replay = HslV9Replay::default();
                run(&mut replay, sparse_account_facts(1, 1.0, mode, short, 1.0));
                let mut flat = sparse_account_facts(60001, 0.0, mode, short, 1.0);
                flat["snapshot"]["pairs"][0]["position_at"] = json!(59999);
                flat["snapshot"]["pairs"][0]["position"]["mark"] = json!(100.0);
                // At source59999 only the retained losing mark is supported.
                // The recovered quote belongs to capture60001 and is flat-only.
                let stopped = run(&mut replay, flat);
                assert_eq!(stopped.risk.as_ref().unwrap().cooldown_until, Some(119999));
                assert_eq!(stopped.risk.as_ref().unwrap().action, Action::Halted);
            }
        }
    }

    #[test]
    fn sparse_account_pre_assessment_excludes_same_time_post_account_budget() {
        for mode in ["coin", "pside", "portfolio"] {
            for short in [false, true] {
                let mut replay = HslV9Replay::default();
                run(
                    &mut replay,
                    sparse_account_facts(1, 1.0, mode, short, 43200.0),
                );
                let mut flat = sparse_account_facts(60001, 0.0, mode, short, 43200.0);
                flat["snapshot"]["balance"] = json!(10000.0);
                flat["budget_observations"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({
                        "timestamp":60001,"observed_at":60001,"order":i64::MAX,
                        "balance":10000.0,"slots":1,"scale_budget_with_excess_allowance":false,
                        "exposure_budget":null,"estimated":false
                    }));
                // The phase1 account fact precedes this current-account budget.
                // Backdating the deposit would turn the genuine pre-RED GREEN.
                let stopped = run(&mut replay, flat);
                assert_eq!(stopped.risk.as_ref().unwrap().cooldown_until, Some(120001));
                assert_eq!(stopped.risk.as_ref().unwrap().action, Action::Halted);
            }
        }
    }

    #[test]
    fn sparse_account_pre_assessment_uses_completed_mark_before_equal_time_account() {
        for mode in ["coin", "pside", "portfolio"] {
            for short in [false, true] {
                let mut replay = HslV9Replay::default();
                run(
                    &mut replay,
                    sparse_account_facts(1, 1.0, mode, short, 43200.0),
                );
                let mut flat = sparse_account_facts(60001, 0.0, mode, short, 43200.0);
                flat["snapshot"]["pairs"][0]["position_at"] = json!(60000);
                flat["snapshot"]["pairs"][0]["prices"] = json!({"60000":100.0});
                let green = run(&mut replay, flat);
                assert_eq!(green.risk.as_ref().unwrap().cooldown_until, None);
                assert_eq!(green.risk.as_ref().unwrap().action, Action::Normal);
            }
        }
    }

    #[test]
    fn sparse_aggregate_account_cohort_requires_zero_gross_inventory() {
        for mode in ["pside", "portfolio"] {
            for short in [false, true] {
                let make = |now, first_size, second_size: f64| {
                    let mut value = sparse_account_facts(now, first_size, mode, short, 1.0);
                    let mut second = value["snapshot"]["pairs"][0].clone();
                    second["symbol"] = json!("B");
                    second["position"]["size"] =
                        json!(if short { -second_size } else { second_size });
                    second["position"]["basis"] =
                        json!(if second_size == 0.0 { 0.0 } else { 100.0 });
                    value["snapshot"]["pairs"]
                        .as_array_mut()
                        .unwrap()
                        .push(second);
                    value
                };
                let mut replay = HslV9Replay::default();
                assert_eq!(
                    run(&mut replay, make(1, 1.0, 1.0))
                        .risk
                        .unwrap()
                        .drawdown_memory_usd,
                    20.0
                );
                assert_eq!(
                    run(&mut replay, make(60001, 1.0, 1.0)).risk.unwrap().action,
                    Action::Normal
                );
                let flat = run(&mut replay, make(120001, 0.0, 0.0));
                assert!(!flat.risk.as_ref().unwrap().exposed);
                assert_eq!(flat.risk.as_ref().unwrap().cooldown_until, None);
                assert_eq!(flat.risk.as_ref().unwrap().action, Action::Normal);

                let mut partial = HslV9Replay::default();
                run(&mut partial, make(1, 1.0, 1.0));
                let remaining = run(&mut partial, make(60001, 0.0, 1.0));
                assert!(remaining.risk.as_ref().unwrap().exposed);
                assert!(!remaining.risk.as_ref().unwrap().flatten_qualified);
                assert_eq!(remaining.risk.as_ref().unwrap().cooldown_until, None);
            }
        }
    }

    #[test]
    fn sparse_phase3_partial_fill_flat_account_preserves_cooldown_before_max_deposit() {
        for mode in ["coin", "pside", "portfolio"] {
            for short in [false, true] {
                let make = |now| {
                    let mut value = sparse_account_facts(now, 0.0, mode, short, 43200.0);
                    value["snapshot"]["balance"] = json!(10000.0);
                    let mut partial = execution(
                        "partial",
                        60001,
                        Some(if short { 0.5 } else { -0.5 }),
                        -5.0,
                        0,
                    );
                    partial["price"] = json!(if short { 110.0 } else { 90.0 });
                    value["snapshot"]["pairs"][0]["fills"] = json!([partial]);
                    value["budget_observations"]
                        .as_array_mut()
                        .unwrap()
                        .extend([
                            json!({"timestamp":60001,"order":0,"balance":100.0,
                                "slots":1,"scale_budget_with_excess_allowance":false,
                                "exposure_budget":null,"estimated":false}),
                            json!({"timestamp":60001,"observed_at":60001,
                                "order":i64::MAX,"balance":10000.0,"slots":1,
                                "scale_budget_with_excess_allowance":false,
                                "exposure_budget":null,"estimated":false}),
                        ]);
                    value
                };
                let mut replay = HslV9Replay::default();
                run(
                    &mut replay,
                    sparse_account_facts(1, 1.0, mode, short, 43200.0),
                );
                // The supported partial fill leaves gross exposure and has its
                // own causal post-fill budget100. The equal-clock flat account
                // is phase3; MAX is a later current-account deposit, phase4.
                let flat = make(60001);
                let stopped = run(&mut replay, flat.clone());
                assert!(!stopped.risk.as_ref().unwrap().red);
                assert!(!stopped.risk.as_ref().unwrap().exposed);
                assert_eq!(stopped.risk.as_ref().unwrap().action, Action::Halted);
                assert_eq!(stopped.risk.as_ref().unwrap().cooldown_until, Some(120001));
                let exposed = replay
                    .rebuilt_steps()
                    .into_iter()
                    .filter(|step| step.timestamp == 60001 && step.exposed)
                    .collect::<Vec<_>>();
                assert!(!exposed.is_empty());
                assert!(exposed.iter().all(|step| step.budget == 100.0));
                let expected = risk(&stopped);
                assert_eq!(risk(&run(&mut replay, flat.clone())), expected);
                replay.clear_derived_cache();
                assert_eq!(risk(&run(&mut replay, flat)), expected);
                let later = run(&mut replay, make(90001));
                assert_eq!(later.risk.as_ref().unwrap().action, Action::Halted);
                assert_eq!(later.risk.as_ref().unwrap().cooldown_until, Some(120001));
                let expired = run(&mut replay, make(120001));
                assert_eq!(expired.risk.as_ref().unwrap().action, Action::Normal);
                assert_eq!(expired.risk.as_ref().unwrap().cooldown_until, Some(120001));
            }
        }
    }

    #[test]
    fn quotes_replace_preview_without_reseeding_or_becoming_samples() {
        let mut replay = HslV9Replay::default();
        let first = run(&mut replay, facts(60001, 0, 90.0));
        assert_eq!(first.risk.unwrap().action, crate::hsl_intent::Action::Panic);
        let before = replay.advances;
        let green = run(&mut replay, facts(60002, 0, 100.0));
        assert_eq!(
            green.risk.unwrap().action,
            crate::hsl_intent::Action::Normal
        );
        let red = run(&mut replay, facts(60003, 0, 90.0));
        assert_eq!(red.risk.unwrap().action, crate::hsl_intent::Action::Panic);
        assert_eq!(replay.advances, before);
        assert_eq!(replay.rebuilds, 1);
    }

    #[test]
    fn first_and_repeated_capture_match_the_shared_stateless_graph_exactly() {
        let mut replay = HslV9Replay::default();
        let mut input = facts(60001, 0, 90.0);
        input["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0,"60000":90.0});
        input["budget_observations"]
            .as_array_mut()
            .unwrap()
            .push(json!({"timestamp":60001,
            "order":i64::MAX,"balance":1000.0,"slots":1,"scale_budget_with_excess_allowance":false,
            "exposure_budget":null,"estimated":false}));
        let expected =
            serde_json::to_value(one_shot(serde_json::from_value(input.clone()).unwrap()).unwrap())
                .unwrap();
        let first = serde_json::to_value(run(&mut replay, input.clone())).unwrap();
        let repeated = serde_json::to_value(run(&mut replay, input)).unwrap();
        assert_eq!(first, expected);
        assert_eq!(repeated, expected);
        assert_eq!(replay.rebuilds, 1);
    }

    #[test]
    fn same_anchor_inventory_correction_commits_before_preview_and_survives_refold() {
        for size in [0.0, 2.0] {
            let mut replay = HslV9Replay::default();
            let mut first = facts(60001, 0, 90.0);
            first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            run(&mut replay, first.clone());
            let initial_steps = replay.rebuilt_steps();
            let advances = replay.advances;
            run(&mut replay, first.clone());
            assert_eq!(replay.rebuilt_steps(), initial_steps);
            assert_eq!(replay.advances, advances);
            let mut correction = first.clone();
            correction["snapshot"]["pairs"][0]["position"]["size"] = json!(size);
            if size == 0.0 {
                correction["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
            }
            let corrected = run(&mut replay, correction.clone());
            assert_eq!(corrected.risk.as_ref().unwrap().exposed, size != 0.0);
            let last = replay.rebuilt_steps().pop().unwrap();
            assert_eq!(last.timestamp, 60001);
            assert_eq!(last.exposed, size != 0.0);
            assert_eq!(last.upnl, -10.0 * size);
            let advances = replay.advances;
            let repeated = run(&mut replay, correction.clone());
            assert_eq!(risk(&repeated), risk(&corrected));
            assert_eq!(replay.advances, advances);
            replay.clear_derived_cache();
            let rebuilt = run(&mut replay, correction);
            assert_eq!(risk(&rebuilt), risk(&corrected));
            assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
        }
    }

    #[test]
    fn same_anchor_inventory_correction_follows_fill_and_its_budget() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(60001, 0, 90.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        run(&mut replay, first.clone());
        let mut corrected = first.clone();
        corrected["snapshot"]["balance"] = json!(999.0);
        corrected["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        corrected["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        corrected["snapshot"]["pairs"][0]["fills"] =
            json!([execution("fee", 60001, None, -1.0, 0)]);
        corrected["budget_observations"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "timestamp":60001,"order":0,"balance":999.0,"slots":1,
                "scale_budget_with_excess_allowance":false,"exposure_budget":null,"estimated":false
            }));
        run(&mut replay, corrected);
        let cohort: Vec<_> = replay
            .rebuilt_steps()
            .into_iter()
            .filter(|s| s.timestamp == 60001)
            .collect();
        let economic = cohort.iter().position(|s| s.net == -1.0).unwrap();
        assert!(cohort[economic].exposed);
        assert_eq!(cohort[economic].budget, 999.0);
        assert!(!cohort.last().unwrap().exposed);
        assert_eq!(cohort.last().unwrap().budget, 999.0);
        assert!(economic < cohort.len() - 1);
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
    }

    #[test]
    fn preview_history_cannot_change_next_committed_minute() {
        let mut direct = HslV9Replay::default();
        let mut queried = HslV9Replay::default();
        run(&mut direct, facts(60001, 0, 90.0));
        run(&mut queried, facts(60001, 0, 90.0));
        run(&mut queried, facts(60002, 0, 100.0));
        run(&mut queried, facts(60003, 0, 1.0));
        let mut next = facts(120001, 60000, 80.0);
        next["snapshot"]["pairs"][0]["prices"] = json!({"120000":80.0});
        let a = run(&mut direct, next.clone());
        let b = run(&mut queried, next);
        assert_eq!(risk(&a), risk(&b));
        assert_eq!(queried.rebuilds, 1);
    }

    #[test]
    fn correction_and_fold_loss_rebuild_from_the_same_factual_anchor() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(60001, 0, 90.0);
        first["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0,"60000":90.0});
        run(&mut replay, first.clone());
        let mut corrected = facts(120001, 0, 90.0);
        corrected["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0,"60000":50.0,"120000":90.0});
        let output = run(&mut replay, corrected.clone());
        assert_eq!(replay.rebuilds, 2);
        replay.clear_derived_cache();
        let rebuilt = run(&mut replay, corrected);
        assert_eq!(risk(&output), risk(&rebuilt));
        assert_eq!(replay.rebuilds, 3);
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
    }

    #[test]
    fn state_age_is_not_limited_by_each_acquisition_window() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(1, 0, 90.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        run(&mut replay, first);
        let now = 90 * 86_400_000 + 60001;
        let mut next = facts(now, 60001, 90.0);
        next["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        let output = run(&mut replay, next);
        assert!(output.continuity.unwrap().initialized);
        assert_eq!(replay.ledger.as_ref().unwrap().origin, 0);
        assert_eq!(replay.rebuilds, 1);
    }

    fn bounded_facts(minute: i64, start: i64) -> Value {
        let now = minute * 60_000 + 1;
        let mut value = facts(now, start, 90.0);
        value["memory_ema_span_minutes"] = json!(41.0);
        value["drawdown_fraction_ema_span_minutes"] = json!(7.0);
        value["cooldown_ms"] = json!(180_000);
        let prices: BTreeMap<_, _> = (0..=minute)
            .filter(|i| i * 60_000 >= start)
            .map(|i| {
                (
                    (i * 60_000).to_string(),
                    if i % 4 < 2 { 90.0 } else { 92.0 },
                )
            })
            .collect();
        value["snapshot"]["pairs"][0]["prices"] = json!(prices);
        value
    }

    /// Force full tape construction and exact prefix comparison without
    /// resetting the recorder, so the work counters must agree as well.
    fn compare_full(fast: &mut HslV9Replay, full: &mut HslV9Replay, input: Value) {
        full.cursor = None;
        let actual = run(fast, input.clone());
        let reference = run(full, input);
        assert_eq!(json!(actual), json!(reference));
        assert_eq!(fast.committed, full.committed);
        assert_eq!(fast.cache_info(), full.cache_info());
        for (k, pair) in &fast.ledger.as_ref().unwrap().pairs {
            let other = &full.ledger.as_ref().unwrap().pairs[k];
            assert_eq!(pair.prices, other.prices);
            assert_eq!(pair.fills, other.fills);
        }
    }

    #[test]
    fn equal_upnl_xor_still_requires_exact_prefix_equality() {
        let mut replay = HslV9Replay::default();
        run(&mut replay, facts(1, 0, 100.0));
        let mut input = facts(240_001, 0, 100.0);
        input["snapshot"]["pairs"][0]["prices"] =
            json!({"60000":91.0,"120000":95.0,"180000":93.0,"240000":94.0});
        run(&mut replay, input.clone());
        let old = replay.rebuilt_steps();
        let before = replay.advances;
        // An identical replacement can resume. A forced cold comparison
        // must reach the same conclusion about the committed prefix.
        let allocation = Arc::as_ptr(&replay.committed);
        input["invalidated_price_symbols"] = json!(["A"]);
        run(&mut replay, input.clone());
        assert_eq!(allocation, Arc::as_ptr(&replay.committed));
        replay.cursor = None;
        run(&mut replay, input.clone());
        assert_eq!(replay.advances, before);
        assert_eq!(replay.rebuilds, 1);
        // Permuting two prices keeps the filter identical but changes the fold.
        input["snapshot"]["pairs"][0]["prices"] =
            json!({"60000":95.0,"120000":91.0,"180000":93.0,"240000":94.0});
        let output = run(&mut replay, input.clone());
        let new = replay.rebuilt_steps();
        assert_ne!(old, new);
        assert_eq!(upnl_xor(&old), upnl_xor(&new));
        assert_eq!(replay.rebuilds, 2);
        replay.clear_derived_cache();
        assert_eq!(json!(output), json!(run(&mut replay, input)));
    }

    #[test]
    fn disputed_prices_require_both_ends_and_interior_of_the_replacement() {
        for missing in [60_000, 120_000, 180_000, 240_000, 0] {
            let mut replay = HslV9Replay::default();
            run(&mut replay, facts(1, 0, 100.0));
            let mut input = bounded_facts(4, 1);
            run(&mut replay, input.clone());
            input["invalidated_price_symbols"] = json!(["A"]);
            let rows = input["snapshot"]["pairs"][0]["prices"]
                .as_object_mut()
                .unwrap();
            if missing == 0 {
                rows.clear();
            } else {
                rows.remove(&missing.to_string()).unwrap();
            }
            let expected = rows.len();
            let output = run(&mut replay, input.clone());
            assert_eq!(replay.cache_info()["retained_prices"], expected);
            replay.clear_derived_cache();
            assert_eq!(json!(output), json!(run(&mut replay, input)));
        }
    }

    #[test]
    fn committed_counts_preserve_equal_clocks_and_gaps_at_checkpoint() {
        let mut history = Committed::default();
        let times = [1, 60_001, 60_001, 120_001, 240_000, 240_002];
        for at in times {
            history.push(at);
        }
        assert_eq!(history.count, times.len());
        assert_eq!(
            history.runs,
            [(1, 2), (60_001, 2), (240_000, 1), (240_002, 1)]
        );
        for cutoff in [0, 1, 60_000, 60_001, 120_000, 240_001, 240_002] {
            let kept = history.after_checkpoint(cutoff);
            assert_eq!(
                kept.count,
                1 + times.iter().filter(|&&t| t > cutoff).count()
            );
            assert_eq!(kept.runs[0].0, cutoff);
        }
    }

    #[test]
    fn unavailable_checkpoint_prunes_only_previously_committed_events() {
        let mut replay = HslV9Replay::default();
        for minute in 3..=6 {
            run(&mut replay, bounded_facts(minute, (minute - 3) * 60_000));
        }
        let old = replay.rebuilt_steps();
        let before = replay.advances;
        let mut stale = bounded_facts(7, 4 * 60_000);
        let pair = &mut stale["snapshot"]["pairs"][0];
        pair["position_at"] = json!(419_999);
        pair["fills"] = json!([execution("exit", 420_000, Some(-1.0), -10.0, 0)]);
        let blocked = run(&mut replay, stale.clone());
        assert_eq!(
            blocked.unavailable_reason.as_deref(),
            Some("causal_position_snapshot_precedes_fill")
        );
        let cutoff = blocked.continuity.unwrap().boundary_at_ms.unwrap();
        assert_eq!(cutoff, 239_999);
        assert_eq!(replay.advances, before);
        assert_eq!(
            replay.committed.count,
            1 + old.iter().filter(|s| s.timestamp > cutoff).count()
        );
        assert!(!replay.cache_valid);
        let pair = &mut stale["snapshot"]["pairs"][0];
        pair["position_at"] = json!(420_001);
        pair["position"]["size"] = json!(0.0);
        pair["position"]["basis"] = json!(0.0);
        let recovered = run(&mut replay, stale.clone());
        assert!(recovered.decision.is_some());
        replay.clear_derived_cache();
        assert_eq!(json!(recovered), json!(run(&mut replay, stale)));
    }

    #[test]
    fn replay_capacity_stays_close_to_retained_work_across_growth_and_pruning() {
        let mut fast = HslV9Replay::default();
        let mut full = HslV9Replay::default();
        // Just over a power of two, where default Vec growth would double.
        let window = 1025;
        let capture = |minute| bounded_facts(minute, (minute - window) * 60_000 + 1);
        compare_full(&mut fast, &mut full, capture(window));
        let n = fast.committed.count;
        assert!(fast.committed.runs.len() <= 4);
        compare_full(&mut fast, &mut full, capture(window + 1));
        assert_eq!(fast.committed.count, n + 1);
        compare_full(&mut fast, &mut full, capture(window + 2));
        assert!(fast.committed.runs.len() <= 4);
        assert_eq!(fast.advances, n + 2);
        assert_eq!(fast.rebuilds, 1);

        compare_full(&mut fast, &mut full, capture(2 * window + 1));
        let ledger = fast.ledger.as_ref().unwrap();
        assert!(ledger.boundary.is_some());
        assert!(fast.committed.runs.len() <= 4);
        let prices = &ledger.pairs[&key("A", PositionSide::Long)].prices;
        assert!(prices.len() > 1024);
        prices.assert_bounded_capacity();
    }

    #[test]
    fn moving_reads_quotes_budgets_and_equal_time_fills_extend_the_same_allocations() {
        let mut fast = HslV9Replay::default();
        let mut full = HslV9Replay::default();
        let mut input = facts(60_500, 500, 90.0);
        input["cooldown_ms"] = json!(180_000);
        input["snapshot"]["pairs"][0]["prices"] = json!({"60000":95.0});
        compare_full(&mut fast, &mut full, input.clone());
        let steps = Arc::as_ptr(&fast.committed);
        let prices = |r: &HslV9Replay| {
            Arc::as_ptr(&r.ledger.as_ref().unwrap().pairs[&key("A", PositionSide::Long)].prices)
        };
        let old_prices = prices(&fast);
        for (now, read, quote) in [
            (61_500, 60_500, 110.0),
            (62_500, 62_300, 80.0),
            (120_500, 120_000, 99.0),
            (121_500, 121_400, 91.0),
        ] {
            let s = &mut input["snapshot"];
            s["now"] = json!(now);
            s["start"] = json!(now - 60_000);
            s["balance_at"] = json!(read);
            let p = &mut s["pairs"][0];
            p["position_at"] = json!(read);
            p["prices_at"] = json!(now);
            p["mark_at"] = json!(now - 10);
            p["position"]["mark"] = json!(quote);
            if now == 120_500 {
                p["prices"] = json!({"120000":96.0});
                p["fills"] = json!([
                    execution("close", 120_000, Some(-1.0), -20.0, 0),
                    execution("open", 120_000, Some(1.0), -1.0, 1)
                ]);
                s["balance"] = json!(979.0);
                input["budget_observations"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({
                        "timestamp":120000, "order":i64::MAX, "observed_at":now,
                        "balance":979.0, "slots":1, "scale_budget_with_excess_allowance":false,
                        "exposure_budget":null, "estimated":false
                    }));
            }
            compare_full(&mut fast, &mut full, input.clone());
            assert_eq!(steps, Arc::as_ptr(&fast.committed), "capture {now}");
            assert_eq!(old_prices, prices(&fast));
        }
        assert_eq!(fast.cache_info()["retained_position_clocks"], 5);
        // A later timestamp with the same identity can revise an earlier cohort.
        let p = &mut input["snapshot"]["pairs"][0];
        p["fills"][1]["timestamp"] = json!(121_000);
        p["fills"][1]["revision"] = json!(1);
        compare_full(&mut fast, &mut full, input);
        assert_ne!(steps, Arc::as_ptr(&fast.committed));
    }

    #[test]
    fn sparse_price_overlap_repair_and_partial_invalidation_match_full_replay() {
        let mut fast = HslV9Replay::default();
        let mut full = HslV9Replay::default();
        let mut input = facts(180_001, 0, 100.0);
        input["snapshot"]["pairs"][0]["prices"] =
            json!({"60000":91.0, "60001":92.0, "180000":93.0});
        compare_full(&mut fast, &mut full, input);

        let mut next = facts(240_001, 0, 100.0);
        next["snapshot"]["pairs"][0]["prices"] = json!({"180000":93.0, "240000":94.0});
        compare_full(&mut fast, &mut full, next.clone());
        assert_eq!(fast.cache_info()["retained_prices"], 4);

        next["snapshot"]["pairs"][0]["prices"] =
            json!({"60000":91.0, "120000":95.0, "180000":96.0});
        compare_full(&mut fast, &mut full, next.clone());
        assert_eq!(fast.cache_info()["retained_prices"], 5);

        next["invalidated_price_symbols"] = json!(["A"]);
        next["snapshot"]["start"] = json!(60_001);
        next["snapshot"]["pairs"][0]["prices_at"] = json!(180_000);
        next["snapshot"]["pairs"][0]["prices"] = json!({"120000":97.0, "240000":98.0});
        compare_full(&mut fast, &mut full, next);
        let retained = &fast.ledger.as_ref().unwrap().pairs[&key("A", PositionSide::Long)].prices;
        assert_eq!(
            retained.range(0, i64::MAX).collect::<Vec<_>>(),
            [(60_000, 91.0), (120_000, 97.0), (240_000, 94.0)]
        );
    }

    #[test]
    fn preview_failure_rolls_back_staged_minute_and_read() {
        let mut fast = HslV9Replay::default();
        let mut full = HslV9Replay::default();
        compare_full(&mut fast, &mut full, bounded_facts(2, 0));
        let mut bad = bounded_facts(3, 0);
        bad["snapshot"]["balance"] = json!(1e100);
        let before = fast.cache_info();
        assert!(fast
            .consume(bad.clone(), serde_json::from_value(bad).unwrap())
            .is_err());
        assert_eq!(fast.cache_info(), before);
        assert_eq!(fast.cursor.as_ref().unwrap().through, 120_001);
        compare_full(&mut fast, &mut full, bounded_facts(3, 0));
    }

    fn compare_resumed_captures(second: Value, third: Value) {
        let (mut fast, mut full) = (HslV9Replay::default(), HslV9Replay::default());
        for capture in [facts(1, 0, 100.0), second, third] {
            compare_full(&mut fast, &mut full, capture);
        }
    }

    #[test]
    fn resume_uses_last_position_instead_of_bootstrap() {
        let mut flat = facts(100, 0, 100.0);
        flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        compare_resumed_captures(flat, facts(200, 0, 100.0));
    }

    #[test]
    fn resume_rechecks_a_revision_of_a_fill_before_the_new_window() {
        let mut first = facts(100, 0, 100.0);
        first["snapshot"]["pairs"][0]["fills"] = json!([execution("fee", 50, Some(0.0), -10.0, 0)]);
        // The original fill survives window replacement but loses revision arbitration.
        let mut later = facts(200, 60, 100.0);
        let mut revised = execution("fee", 150, Some(0.0), -20.0, 0);
        revised["revision"] = json!(1);
        later["snapshot"]["pairs"][0]["fills"] = json!([revised]);
        compare_resumed_captures(first, later);
    }

    #[test]
    fn resume_rejects_late_budget_in_the_committed_prefix() {
        let mut later = facts(200, 0, 100.0);
        let mut budget = later["budget_observations"][0].clone();
        budget["timestamp"] = json!(50);
        budget["balance"] = json!(500.0);
        budget["estimated"] = json!(false);
        later["budget_observations"]
            .as_array_mut()
            .unwrap()
            .push(budget);
        compare_resumed_captures(facts(100, 0, 100.0), later);
    }

    #[test]
    fn resume_keeps_exit_evidence_for_an_older_duplicate_read() {
        let mut flat = facts(100, 0, 100.0);
        let exit = execution("exit", 50, Some(-1.0), -10.0, 0);
        let pair = &mut flat["snapshot"]["pairs"][0];
        pair["position"]["size"] = json!(0.0);
        pair["position"]["basis"] = json!(0.0);
        pair["fills"] = json!([exit]);
        // Repeat the initializer read after the exit. It must still be classified as stale.
        let mut stale = facts(200, 0, 100.0);
        let p = &mut stale["snapshot"]["pairs"][0];
        p["position_at"] = json!(1);
        p["mark_at"] = json!(1);
        p["fills"] = json!([exit]);
        compare_resumed_captures(flat, stale);
    }

    #[test]
    fn multi_horizon_pruning_keeps_forward_risk_exact_and_storage_bounded() {
        let mut bounded = HslV9Replay::default();
        let mut complete = HslV9Replay::default();
        let mut maxima = BTreeMap::<String, usize>::new();
        for minute in 1..=80 {
            let now = minute * 60_000 + 1;
            let input = bounded_facts(minute, (now - 180_000).max(0));
            let actual = run(&mut bounded, input.clone());
            let expected = run(&mut complete, bounded_facts(minute, 0));
            assert_eq!(risk(&actual), risk(&expected), "minute {minute}");
            let status = actual.continuity.unwrap();
            assert_eq!(status.reconstruction, "bounded_bootstrap");
            assert_eq!(status.bootstrap_origin_ms, Some(0));
            let counts = bounded.cache_info();
            for name in [
                "retained_prices",
                "retained_positions",
                "retained_position_clocks",
                "committed_events",
                "retained_budgets",
            ] {
                maxima
                    .entry(name.into())
                    .and_modify(|v| *v = (*v).max(counts[name]))
                    .or_insert(counts[name]);
            }
            let before = bounded.advances;
            let repeat = run(&mut bounded, input.clone());
            assert_eq!(risk(&repeat), risk(&expected));
            assert_eq!(bounded.advances, before, "repeat consumed an event");
            if minute % 9 == 0 {
                bounded.clear_derived_cache();
                assert_eq!(risk(&run(&mut bounded, input)), risk(&expected));
            }
        }
        assert!(bounded.ledger.as_ref().unwrap().boundary.is_some());
        assert!(maxima["retained_prices"] <= 8, "{maxima:?}");
        assert!(maxima["retained_positions"] <= 8, "{maxima:?}");
        assert!(maxima["retained_position_clocks"] <= 8, "{maxima:?}");
        assert!(maxima["committed_events"] <= 20, "{maxima:?}");
        assert!(maxima["retained_budgets"] <= 1, "{maxima:?}");
        let ledger = bounded.ledger.as_ref().unwrap();
        assert!(ledger.anchor_fill_ids.is_empty());
        for pair in ledger.anchor["snapshot"]["pairs"].as_array().unwrap() {
            assert_eq!(pair["prices"], json!({}));
            assert_eq!(pair["fills"], json!([]));
        }
        assert!(bounded
            .boundary_recorder
            .as_ref()
            .unwrap()
            .events
            .is_empty());
    }

    #[test]
    fn retained_correction_replays_exactly_older_support_reconstructs_explicitly() {
        let mut bounded = HslV9Replay::default();
        let mut complete = HslV9Replay::default();
        for minute in 1..=16 {
            let now = minute * 60_000 + 1;
            run(&mut bounded, bounded_facts(minute, (now - 180_000).max(0)));
            run(&mut complete, bounded_facts(minute, 0));
        }
        let boundary = bounded.ledger.as_ref().unwrap().origin;
        let mut correction = bounded_facts(16, boundary + 1);
        let mut reference = bounded_facts(16, 0);
        let at = (boundary + 1).to_string();
        correction["snapshot"]["pairs"][0]["prices"][&at] = json!(80.0);
        reference["snapshot"]["pairs"][0]["prices"][&at] = json!(80.0);
        let corrected = run(&mut bounded, correction.clone());
        assert_eq!(risk(&corrected), risk(&run(&mut complete, reference)));
        bounded.clear_derived_cache();
        assert_eq!(risk(&run(&mut bounded, correction)), risk(&corrected));
        let boundary = bounded.ledger.as_ref().unwrap().origin;
        let mut old = bounded_facts(16, boundary - 60_000);
        old["snapshot"]["pairs"][0]["prices"][(boundary - 1).to_string()] = json!(70.0);
        let rebuilt = run(&mut bounded, old);
        let status = rebuilt.continuity.unwrap();
        assert_eq!(status.reconstruction, "request_before_retained_support");
        assert_eq!(status.bootstrap_origin_ms, Some(boundary - 60_000));
        assert_eq!(status.boundary_at_ms, None);
        assert!(rebuilt.risk.unwrap().drawdown_memory_usd > 0.0);
    }

    #[test]
    fn compact_boundary_fill_outside_requested_window_is_not_replayed() {
        let mut replay = HslV9Replay::default();
        let fill_at = 3 * 60_000 - 1;
        let fill = execution("boundary-close", fill_at, Some(-0.25), -7.0, 0);
        let mut current = Value::Null;
        for minute in 1..=7 {
            let now = minute * 60_000 + 1;
            let start = (now - 180_000).max(0);
            current = bounded_facts(minute, start);
            if now >= fill_at {
                current["snapshot"]["pairs"][0]["position"]["size"] = json!(0.75);
                if start <= fill_at {
                    current["snapshot"]["pairs"][0]["fills"] = json!([fill.clone()]);
                }
            }
            run(&mut replay, current.clone());
        }
        let ledger = replay.ledger.as_ref().unwrap();
        assert!(ledger.boundary.is_some());
        assert_eq!(ledger.origin, fill_at);
        assert!(current["snapshot"]["start"].as_i64().unwrap() > fill_at);
        let expected = run(&mut replay, current.clone());
        let before = replay.advances;

        // Native clipping accepts extra rows. This execution is already in
        // the compact prefix and is outside the authoritative request window.
        current["snapshot"]["pairs"][0]["fills"] = json!([fill]);
        let repeated = run(&mut replay, current.clone());
        assert_eq!(risk(&repeated), risk(&expected));
        assert_eq!(
            serde_json::to_value(&repeated).unwrap(),
            serde_json::to_value(&expected).unwrap()
        );
        assert_eq!(replay.advances, before);
        replay.clear_derived_cache();
        assert_eq!(
            serde_json::to_value(run(&mut replay, current.clone())).unwrap(),
            serde_json::to_value(expected).unwrap()
        );

        // An explicitly requested correction at the unsupported boundary must
        // reconstruct visibly instead of being mistaken for an extra old row.
        current["snapshot"]["start"] = json!(fill_at);
        let corrected = run(&mut replay, current);
        let status = corrected.continuity.unwrap();
        assert_eq!(status.reconstruction, "request_before_retained_support");
        assert_eq!(status.bootstrap_origin_ms, Some(fill_at));
        assert_eq!(status.boundary_at_ms, None);
    }

    #[test]
    fn malformed_reinitialization_is_transactional_and_preserves_checkpoint() {
        let mut replay = HslV9Replay::default();
        for minute in 1..=12 {
            let now = minute * 60_000 + 1;
            run(&mut replay, bounded_facts(minute, (now - 180_000).max(0)));
        }
        let input = bounded_facts(12, 12 * 60_000 + 1 - 180_000);
        let expected = run(&mut replay, input.clone());
        let counts = replay.cache_info();
        let origin = replay.ledger.as_ref().unwrap().origin;
        let mut malformed = input.clone();
        malformed["drawdown_threshold_fraction"] = json!(0.99);
        malformed["snapshot"]["pairs"][0]["position"]["basis"] = json!(-1.0);
        assert!(replay
            .consume(
                malformed.clone(),
                serde_json::from_value(malformed).unwrap()
            )
            .is_err());
        let mut malformed_budget = input.clone();
        malformed_budget["budget_observations"][0]["slots"] = json!(0);
        assert_eq!(
            replay
                .consume(
                    malformed_budget.clone(),
                    serde_json::from_value(malformed_budget).unwrap(),
                )
                .unwrap_err(),
            "inactive HSL slot budget"
        );
        assert_eq!(replay.cache_info(), counts);
        assert_eq!(replay.ledger.as_ref().unwrap().origin, origin);
        assert_eq!(risk(&run(&mut replay, input)), risk(&expected));
    }

    #[test]
    fn compact_forward_state_keeps_red_flatten_and_cooldown_expiry() {
        let mut replay = HslV9Replay::default();
        for minute in 1..=16 {
            let now = minute * 60_000 + 1;
            let mut input = bounded_facts(minute, (now - 180_000).max(0));
            input["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            run(&mut replay, input);
        }
        let mut close = bounded_facts(16, 16 * 60_000 + 1 - 180_000);
        close["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        let flattened = 16 * 60_000 + 2;
        close["snapshot"]["now"] = json!(flattened + 1);
        close["snapshot"]["balance_at"] = json!(flattened + 1);
        close["snapshot"]["config_at"] = json!(flattened + 1);
        let pair = &mut close["snapshot"]["pairs"][0];
        pair["position_at"] = json!(flattened + 1);
        pair["prices_at"] = json!(flattened + 1);
        pair["mark_at"] = json!(flattened + 1);
        pair["position"]["size"] = json!(0.0);
        pair["position"]["basis"] = json!(0.0);
        let mut fill = execution("final", flattened, Some(-1.0), -10.0, 0);
        fill["price"] = json!(90.0);
        fill["fee"] = json!(-0.1);
        pair["fills"] = json!([fill]);
        let result = run(&mut replay, close.clone());
        let deadline = flattened + 180_000;
        assert_eq!(result.risk.unwrap().cooldown_until, Some(deadline));
        let final_fill = close["snapshot"]["pairs"][0]["fills"].clone();
        for at in [deadline - 1, deadline, deadline + 1] {
            close["snapshot"]["now"] = json!(at);
            close["snapshot"]["start"] = json!(at - 180_000);
            close["snapshot"]["balance_at"] = json!(at);
            close["snapshot"]["config_at"] = json!(at);
            let pair = &mut close["snapshot"]["pairs"][0];
            pair["position_at"] = json!(at);
            pair["prices_at"] = json!(at);
            pair["mark_at"] = json!(at);
            pair["prices"] = json!({});
            // The supplied tape is authoritative over its inclusive window.
            // Emptying it while it still covers the final fill is a correction
            // deleting that execution, not ordinary acquisition-window expiry.
            pair["fills"] = if at - 180_000 <= flattened {
                final_fill.clone()
            } else {
                json!([])
            };
            let result = run(&mut replay, close.clone());
            let risk_before = risk(&result);
            assert_eq!(
                result.risk.as_ref().unwrap().action,
                if at < deadline {
                    crate::hsl_intent::Action::Halted
                } else {
                    crate::hsl_intent::Action::Normal
                }
            );
            replay.clear_derived_cache();
            assert_eq!(risk(&run(&mut replay, close.clone())), risk_before);
        }
    }

    #[test]
    fn malformed_event_does_not_mutate_facts_or_forward_cache() {
        let mut replay = HslV9Replay::default();
        run(&mut replay, facts(60001, 0, 90.0));
        let before = replay.rebuilt_steps();
        let anchor = replay.ledger.as_ref().unwrap().anchor.clone();
        let mut bad = facts(60002, 0, 90.0);
        bad["snapshot"]["pairs"][0]["position"]["basis"] = json!(-1.0);
        assert!(replay
            .consume(bad.clone(), serde_json::from_value(bad).unwrap())
            .is_err());
        assert_eq!(replay.rebuilt_steps(), before);
        assert_eq!(replay.ledger.as_ref().unwrap().anchor, anchor);
    }

    fn execution(id: &str, timestamp: i64, delta: Option<f64>, net: f64, sequence: i64) -> Value {
        json!({"identity":id,"timestamp":timestamp,"delta":delta,"price":100.0,
            "realized":net,"fee":0.0,"sequence":sequence,"revision":0})
    }

    #[test]
    fn late_and_corrected_fills_reconcile_at_the_first_real_read_inside_a_block() {
        for size in [0.0, 1.0] {
            let capture = |now| {
                let mut value = facts(now, 0, 90.0);
                let pair = &mut value["snapshot"]["pairs"][0];
                pair["position"]["size"] = json!(size);
                pair["position"]["basis"] = json!(100.0 * size);
                pair["position_at"] = json!(now - 3);
                pair["mark_at"] = json!(now - 1);
                value
            };
            let mut dense = HslV9Replay::default();
            for now in (10..=6000).step_by(10) {
                run(&mut dense, capture(now));
            }
            assert_eq!(dense.cache_info()["retained_position_clocks"], 600);
            assert_eq!(dense.cache_info()["retained_positions"], 2);

            // Replay only the initializer and the exact first read following
            // this revision. The other previews have no economic effect.
            for (revision, at, first_read) in [(0, 3011, 3017), (1, 5127, 5127), (2, 99, 107)] {
                let mut correction = capture(6100 + revision);
                let mut fill = execution("late", at, Some(0.5), -1.0, 0);
                fill["revision"] = json!(revision);
                correction["snapshot"]["pairs"][0]["fills"] = json!([fill]);
                let output = run(&mut dense, correction.clone());
                let mut sparse = HslV9Replay::default();
                run(&mut sparse, capture(10));
                run(&mut sparse, capture(first_read + 3));
                let expected = run(&mut sparse, correction.clone());
                assert_eq!(dense.rebuilt_steps(), sparse.rebuilt_steps());
                assert!(dense
                    .rebuilt_steps()
                    .iter()
                    .any(|s| s.timestamp == first_read));
                assert_eq!(
                    serde_json::to_value(&output).unwrap(),
                    serde_json::to_value(expected).unwrap()
                );
                dense.clear_derived_cache();
                assert_eq!(risk(&run(&mut dense, correction)), risk(&output));
            }
        }
    }

    #[test]
    fn forward_fills_preserve_individual_clipping_and_proven_sequence() {
        let mut first = facts(1, 0, 100.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        first["snapshot"]["pairs"][0]["fills"] = json!([execution("entry", 0, Some(1.0), 0.0, 0)]);
        let mut loss_last = HslV9Replay::default();
        let mut profit_last = HslV9Replay::default();
        run(&mut loss_last, first.clone());
        run(&mut profit_last, first);
        let mut next = facts(60001, 0, 100.0);
        next["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        next["snapshot"]["pairs"][0]["fills"] = json!([
            execution("entry", 0, Some(1.0), 0.0, 0),
            execution("profit", 60000, None, 100.0, 0),
            execution("loss", 60000, None, -50.0, 1)
        ]);
        let a = run(&mut loss_last, next.clone());
        next["snapshot"]["pairs"][0]["fills"][1]["sequence"] = json!(1);
        next["snapshot"]["pairs"][0]["fills"][2]["sequence"] = json!(0);
        let b = run(&mut profit_last, next);
        assert_eq!(a.risk.unwrap().drawdown_memory_usd, 50.0);
        assert_eq!(b.risk.unwrap().drawdown_memory_usd, 0.0);
        assert_eq!(loss_last.rebuilds, 1);
        assert_eq!(profit_last.rebuilds, 1);
    }

    #[test]
    fn unchanged_prewrite_snapshot_cannot_reopen_a_later_same_clock_fill() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(1, 0, 100.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        run(&mut replay, first.clone());
        let mut before_write = facts(60000, 0, 100.0);
        before_write["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        before_write["snapshot"]["pairs"][0]["fills"] =
            json!([execution("loss", 30000, None, -10.0, 0)]);
        before_write["snapshot"]["pairs"][0]["position_at"] = json!(59999);
        run(&mut replay, before_write.clone());
        let mut flat = facts(60001, 0, 100.0);
        flat["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        flat["snapshot"]["pairs"][0]["fills"] = json!([
            execution("loss", 30000, None, -10.0, 0),
            execution("exit", 60000, Some(-1.0), 0.0, 0)
        ]);
        let result = run(&mut replay, flat.clone());
        assert_eq!(
            result.risk.as_ref().unwrap().action,
            crate::hsl_intent::Action::Halted
        );
        assert_eq!(result.risk.as_ref().unwrap().cooldown_until, Some(120000));
        let committed = replay.rebuilt_steps();
        let exit = committed
            .iter()
            .rposition(|s| s.timestamp == 60000 && !s.exposed)
            .unwrap();
        assert!(committed[exit..].iter().all(|s| !s.exposed));
        let advances = replay.advances;
        for now in [60002, 60003] {
            flat["snapshot"]["now"] = json!(now);
            flat["snapshot"]["balance_at"] = json!(now);
            flat["snapshot"]["config_at"] = json!(now);
            for field in ["position_at", "mark_at", "prices_at"] {
                flat["snapshot"]["pairs"][0][field] = json!(now);
            }
            let repeated = run(&mut replay, flat.clone());
            assert_eq!(repeated.risk.as_ref().unwrap().cooldown_until, Some(120000));
            assert_eq!(replay.rebuilt_steps(), committed);
            assert_eq!(replay.advances, advances);
        }
        let stable = serde_json::to_value(run(&mut replay, flat.clone())).unwrap();
        replay.clear_derived_cache();
        assert_eq!(
            serde_json::to_value(run(&mut replay, flat)).unwrap(),
            stable
        );
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
    }

    #[test]
    fn unchanged_postfill_account_fact_still_reconciles_missing_inventory() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(1, 0, 100.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        run(&mut replay, first);
        let mut observed = facts(60001, 0, 90.0);
        observed["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        observed["snapshot"]["pairs"][0]["fills"] =
            json!([execution("unbalanced-entry", 59999, Some(1.0), 0.0, 0)]);
        observed["snapshot"]["pairs"][0]["prices"] = json!({"60000":90.0});
        run(&mut replay, observed.clone());
        observed["snapshot"]["now"] = json!(120001);
        observed["snapshot"]["balance_at"] = json!(120001);
        observed["snapshot"]["config_at"] = json!(120001);
        observed["snapshot"]["pairs"][0]["position_at"] = json!(120001);
        observed["snapshot"]["pairs"][0]["mark_at"] = json!(120001);
        observed["snapshot"]["pairs"][0]["prices_at"] = json!(120001);
        run(&mut replay, observed);
        assert!(replay
            .rebuilt_steps()
            .iter()
            .any(|s| s.timestamp == 60001 && s.upnl == -10.0));
    }

    #[test]
    fn unchanged_account_read_before_a_newer_execution_cannot_resurrect_inventory() {
        let mut replay = HslV9Replay::default();
        let first = facts(1, 0, 100.0);
        run(&mut replay, first.clone());
        let committed = replay.committed.clone();
        let advances = replay.advances;
        let observations = replay.recorder.observations;
        let mut stale = facts(60001, 0, 100.0);
        stale["snapshot"]["pairs"][0]["position_at"] = json!(59999);
        stale["snapshot"]["pairs"][0]["fills"] =
            json!([execution("exit", 60000, Some(-1.0), 0.0, 0)]);
        let blocked = run(&mut replay, stale.clone());
        assert_eq!(
            blocked.unavailable_reason.as_deref(),
            Some("causal_position_snapshot_precedes_fill")
        );
        assert!(blocked.risk.is_none() && blocked.decision.is_none());
        assert!(blocked.events.is_empty());
        assert_eq!((blocked.observations, blocked.episodes), (0, 0));
        assert!(blocked.continuity.as_ref().unwrap().initialized);
        replay.clear_derived_cache();
        assert_eq!(
            serde_json::to_value(run(&mut replay, stale)).unwrap(),
            serde_json::to_value(blocked).unwrap()
        );
        assert_eq!(replay.committed, committed);
        assert_eq!(replay.advances, advances);
        assert_eq!(replay.recorder.observations, observations);
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
        assert_eq!(replay.cache_info()["retained_fills"], 1);

        // A later position read can recover without a new fill receipt.
        let mut fresh = facts(60002, 0, 100.0);
        fresh["snapshot"]["pairs"][0]["fills_at"] = json!(59999);
        fresh["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        fresh["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        let recovered = run(&mut replay, fresh.clone());
        assert_eq!(recovered.unavailable_reason, None);
        assert_eq!(recovered.decision.as_ref().unwrap().action, Action::Normal);
        assert!(!recovered.risk.as_ref().unwrap().exposed);
        assert_eq!(recovered.risk.as_ref().unwrap().cooldown_until, None);
        assert!(replay
            .rebuilt_steps()
            .iter()
            .any(|s| s.timestamp == 60000 && !s.exposed));
        replay.clear_derived_cache();
        assert_eq!(
            serde_json::to_value(run(&mut replay, fresh)).unwrap(),
            serde_json::to_value(recovered).unwrap()
        );
    }

    #[test]
    fn unexplained_exposure_mismatch_is_still_an_atomic_preview_error() {
        let mut replay = HslV9Replay::default();
        let first = facts(1, 0, 100.0);
        run(&mut replay, first.clone());
        let mut flat = facts(150, 0, 100.0);
        flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        run(&mut replay, flat);
        let committed = replay.rebuilt_steps();
        let info = replay.cache_info();

        // The later account observation flattens the position. Neither raw
        // conflicting variants nor an unsupported or partial fill explains it.
        let exit = execution("exit", 100, Some(-1.0), 0.0, 0);
        for (cut, fills) in [
            (200, json!([])),
            (99, json!([exit])),
            (
                200,
                json!([exit, execution("exit", 100, Some(1.0), 0.0, 0)]),
            ),
            (
                200,
                json!([exit, execution("exit", 201, Some(-1.0), 0.0, 0)]),
            ),
            (200, json!([execution("zero", 100, Some(0.0), 0.0, 0)])),
            (200, json!([execution("partial", 100, Some(-0.5), 0.0, 0)])),
        ] {
            let mut older = facts(200, 0, 100.0);
            let pair = &mut older["snapshot"]["pairs"][0];
            pair["position_at"] = json!(50);
            pair["fills_at"] = json!(cut);
            pair["fills"] = fills;
            let error = replay
                .consume(older.clone(), serde_json::from_value(older).unwrap())
                .unwrap_err();
            assert_eq!(
                error,
                "v9 HSL preview cannot consume inventory or cashflow facts"
            );
            assert_eq!(replay.rebuilt_steps(), committed);
            assert_eq!(replay.cache_info(), info);
            assert_eq!(replay.ledger.as_ref().unwrap().last_now, 150);
            assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
        }
    }

    #[test]
    fn equal_clock_execution_does_not_prove_a_stale_position() {
        let mut replay = HslV9Replay::default();
        run(&mut replay, facts(100, 0, 100.0));
        let before = replay.cache_info();
        let mut later = facts(200, 0, 100.0);
        later["snapshot"]["pairs"][0]["position_at"] = json!(100);
        later["snapshot"]["pairs"][0]["fills"] =
            json!([execution("exit", 100, Some(-1.0), 0.0, 0)]);
        let error = replay
            .consume(later.clone(), serde_json::from_value(later).unwrap())
            .unwrap_err();
        assert_eq!(
            error,
            "v9 HSL preview cannot consume inventory or cashflow facts"
        );
        assert_eq!(replay.cache_info(), before);
    }

    #[test]
    fn stale_position_cannot_mask_invalid_fill_economics_or_budget() {
        let mut replay = HslV9Replay::default();
        run(&mut replay, facts(1, 0, 100.0));
        let before = replay.cache_info();
        let mut stale = facts(200, 0, 100.0);
        stale["snapshot"]["pairs"][0]["position_at"] = json!(50);
        stale["snapshot"]["pairs"][0]["fills"] =
            json!([execution("exit", 100, Some(-1.0), -1e100, 0)]);
        let error = replay
            .consume(
                stale.clone(),
                serde_json::from_value(stale.clone()).unwrap(),
            )
            .unwrap_err();
        assert_eq!(
            error,
            "HSL realized PnL is outside the finite v9 risk domain"
        );
        stale["snapshot"]["pairs"][0]["fills"][0]["realized"] = json!(0.0);
        stale["scale_budget_with_excess_allowance"] = json!(true);
        let error = replay
            .consume(stale.clone(), serde_json::from_value(stale).unwrap())
            .unwrap_err();
        assert_eq!(
            error,
            "HSL budget scaling requires current exposure configuration"
        );
        assert_eq!(replay.cache_info(), before);
        assert_eq!(replay.ledger.as_ref().unwrap().last_now, 1);
    }

    #[test]
    fn unchanged_snapshot_preserves_true_same_quantity_roundtrip_and_entry_fee() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(1, 0, 100.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        run(&mut replay, first);
        let mut before_write = facts(60000, 0, 100.0);
        before_write["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        run(&mut replay, before_write.clone());
        let mut after = facts(60001, 0, 100.0);
        after["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        after["snapshot"]["pairs"][0]["fills"] = json!([
            execution("exit", 60000, Some(-1.0), -10.0, 0),
            execution("entry", 60000, Some(1.0), -1.0, 1)
        ]);
        let result = run(&mut replay, after);
        assert!(result.risk.as_ref().unwrap().exposed);
        assert_eq!(result.risk.as_ref().unwrap().drawdown_memory_usd, 1.0);
        let net: Vec<_> = replay
            .rebuilt_steps()
            .iter()
            .filter(|s| s.net != 0.0)
            .map(|s| s.net)
            .collect();
        assert_eq!(net, vec![-10.0, -1.0]);
    }

    #[test]
    fn newly_discovered_fill_at_anchor_follows_immutable_account_initializer() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(60001, 0, 90.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        run(&mut replay, first.clone());
        let mut flat = facts(60002, 0, 90.0);
        flat["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        let mut exit = execution("exit", 60001, Some(-1.0), -10.0, 0);
        exit["price"] = json!(90.0);
        flat["snapshot"]["pairs"][0]["fills"] = json!([exit]);
        let result = run(&mut replay, flat);
        assert!(result.reasons.contains("ambiguous_bootstrap_fill_phase"));
        assert_eq!(
            result.risk.as_ref().unwrap().action,
            crate::hsl_intent::Action::Halted
        );
        let steps = replay.rebuilt_steps();
        let economic = steps.iter().rposition(|s| s.net == -10.0).unwrap();
        assert!(steps[economic..].iter().all(|s| !s.exposed));
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
    }

    #[test]
    fn forward_flatten_cooldown_survives_sliding_tape_and_balance_change() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(1, 0, 100.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        first["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        first["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        run(&mut replay, first);
        let mut open = facts(60001, 0, 90.0);
        open["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        open["snapshot"]["pairs"][0]["prices"] = json!({"60000":90.0});
        open["snapshot"]["pairs"][0]["fills"] =
            json!([execution("entry", 10000, Some(1.0), -1.0, 0)]);
        assert_eq!(
            run(&mut replay, open.clone()).risk.unwrap().action,
            crate::hsl_intent::Action::Panic
        );
        let mut close = facts(60003, 0, 90.0);
        close["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        close["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        close["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        let mut exit = execution("exit", 60002, Some(-1.0), -11.0, 0);
        exit["price"] = json!(90.0);
        close["snapshot"]["pairs"][0]["fills"] =
            json!([execution("entry", 10000, Some(1.0), -1.0, 0), exit]);
        let stopped = run(&mut replay, close.clone()).risk.unwrap();
        assert_eq!(stopped.action, crate::hsl_intent::Action::Halted);
        assert_eq!(stopped.cooldown_until, Some(120002));
        close["snapshot"]["now"] = json!(90000);
        close["snapshot"]["start"] = json!(70000);
        close["snapshot"]["balance"] = json!(10000.0);
        close["snapshot"]["balance_at"] = json!(90000);
        close["snapshot"]["config_at"] = json!(90000);
        let pair = &mut close["snapshot"]["pairs"][0];
        pair["fills"] = json!([]);
        pair["position_at"] = json!(90000);
        pair["mark_at"] = json!(90000);
        pair["prices_at"] = json!(90000);
        let later = run(&mut replay, close).risk.unwrap();
        assert_eq!(later.action, crate::hsl_intent::Action::Halted);
        assert_eq!(later.cooldown_until, stopped.cooldown_until);
        assert_eq!(replay.rebuilds, 1);
    }

    #[test]
    fn budget_observation_commits_retained_mark_and_next_ema_baseline() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(1, 0, 90.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(3.0);
        run(&mut replay, first);
        let mut changed = facts(60001, 0, 90.0);
        changed["drawdown_fraction_ema_span_minutes"] = json!(3.0);
        changed["snapshot"]["balance"] = json!(2000.0);
        let fact = json!({"timestamp":60001,"order":i64::MAX,"balance":2000.0,"slots":1,
            "scale_budget_with_excess_allowance":false,"exposure_budget":null,"estimated":false});
        changed["budget_observations"]
            .as_array_mut()
            .unwrap()
            .push(fact.clone());
        let observed = run(&mut replay, changed.clone());
        assert!(replay
            .rebuilt_steps()
            .iter()
            .any(|s| s.timestamp == 60001 && s.budget == 2000.0));
        assert_eq!(
            replay.recorder.state.current(60001).signal_ema_fraction,
            observed.risk.as_ref().unwrap().signal_ema_fraction
        );
        let mut reference = replay.recorder.state.clone();
        let policy = Policy::new(43200.0, 3.0, 0.005, 60000).unwrap();
        let expected = reference
            .observe(
                &policy,
                Event {
                    timestamp_ms: 120000,
                    budget: 2000.0,
                    upnl: -10.0,
                    net_realized_pnl: 0.0,
                    exposed: true,
                },
            )
            .unwrap();
        let mut next = facts(120001, 0, 90.0);
        next["drawdown_fraction_ema_span_minutes"] = json!(3.0);
        next["snapshot"]["balance"] = json!(2000.0);
        next["budget_observations"]
            .as_array_mut()
            .unwrap()
            .push(fact);
        next["snapshot"]["pairs"][0]["prices"] = json!({"120000":90.0});
        let output = run(&mut replay, next).risk.unwrap();
        assert_eq!(output.drawdown_memory_usd, expected.drawdown_memory_usd);
        assert_eq!(output.signal_ema_fraction, expected.signal_ema_fraction);
    }

    #[test]
    fn policy_change_refolds_same_initializer_and_retained_facts() {
        let mut replay = HslV9Replay::default();
        let first = facts(60001, 0, 90.0);
        assert_eq!(
            run(&mut replay, first.clone()).risk.unwrap().action,
            crate::hsl_intent::Action::Panic
        );
        let mut changed = facts(60002, 0, 90.0);
        changed["drawdown_threshold_fraction"] = json!(0.5);
        changed["drawdown_fraction_ema_span_minutes"] = json!(3.0);
        changed["memory_ema_span_minutes"] = json!(288.0);
        changed["cooldown_ms"] = json!(12345);
        let output = run(&mut replay, changed);
        assert_eq!(
            output.risk.unwrap().action,
            crate::hsl_intent::Action::Normal
        );
        assert_eq!(replay.rebuilds, 2);
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
    }

    #[test]
    fn reconciliation_seed_never_uses_a_later_quote_at_an_earlier_clock() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(60000, 0, 100.0);
        first["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        first["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        run(&mut replay, first);
        let mut observed = facts(120001, 0, 90.0);
        observed["snapshot"]["pairs"][0]["position_at"] = json!(119999);
        observed["snapshot"]["pairs"][0]["mark_at"] = json!(120001);
        run(&mut replay, observed);
        let seed = replay.rebuilt_steps().into_iter().find(|s| s.seed).unwrap();
        assert_eq!(seed.timestamp, 119999);
        // The earlier retained mark was 100. The quote at 120001 is preview
        // only and cannot change the seed or the prior minute's sample.
        assert_eq!(seed.upnl, 0.0);
        assert!(replay.rebuilt_steps().iter().all(|s| s.upnl == 0.0));
        let fact = &replay.ledger.as_ref().unwrap().pairs[&("A".into(), 0)]
            .positions
            .last
            .unwrap();
        assert_eq!(fact.now, 120001);
        assert_eq!(fact.first, 119999);
        assert_eq!(fact.mark_at, 120001);
    }

    #[test]
    fn changed_prewrite_inventory_uses_source_clock_before_later_discovered_exit() {
        for known in [false, true] {
            let mut replay = HslV9Replay::default();
            let mut first = facts(1, 0, 100.0);
            first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            let entry = execution("entry", 0, Some(1.0), 0.0, 0);
            if known {
                first["snapshot"]["pairs"][0]["fills"] = json!([entry.clone()]);
            }
            run(&mut replay, first.clone());
            let mut before = facts(60000, 0, 90.0);
            before["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            before["snapshot"]["pairs"][0]["position"]["size"] = json!(2.0);
            before["snapshot"]["pairs"][0]["position_at"] = json!(59999);
            let addition = execution("addition", 59999, Some(1.0), 0.0, 0);
            if known {
                before["snapshot"]["pairs"][0]["fills"] = json!([entry.clone(), addition.clone()]);
            }
            run(&mut replay, before.clone());
            let mut exit = execution("exit", 60000, Some(-2.0), -20.0, 0);
            exit["price"] = json!(90.0);
            let mut flat = facts(90000, 0, 90.0);
            flat["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
            flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
            flat["snapshot"]["pairs"][0]["fills"] = if known {
                json!([entry, addition, exit])
            } else {
                json!([exit])
            };
            let output = run(&mut replay, flat.clone());
            assert_eq!(output.risk.as_ref().unwrap().cooldown_until, Some(120000));
            let committed = replay.rebuilt_steps();
            let flat_step = committed
                .iter()
                .rposition(|s| s.timestamp == 60000 && !s.exposed)
                .unwrap();
            assert!(committed[flat_step..].iter().all(|s| !s.exposed));
            assert!(committed
                .iter()
                .filter(|s| s.timestamp == 59999)
                .all(|s| s.upnl == 0.0));
            for now in [90001, 90002] {
                flat["snapshot"]["now"] = json!(now);
                flat["snapshot"]["balance_at"] = json!(now);
                flat["snapshot"]["config_at"] = json!(now);
                for field in ["position_at", "mark_at", "prices_at"] {
                    flat["snapshot"]["pairs"][0][field] = json!(now);
                }
                assert_eq!(
                    run(&mut replay, flat.clone()).risk.unwrap().cooldown_until,
                    Some(120000)
                );
                assert_eq!(replay.rebuilt_steps(), committed);
            }
            let before = serde_json::to_value(run(&mut replay, flat.clone())).unwrap();
            replay.clear_derived_cache();
            assert_eq!(
                serde_json::to_value(run(&mut replay, flat)).unwrap(),
                before
            );
            assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
        }
    }

    #[test]
    fn causal_balance_before_exit_prevents_false_red_terminal_reclassification() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(1, 0, 100.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        let entry = execution("entry", 0, Some(1.0), 0.0, 0);
        first["snapshot"]["pairs"][0]["fills"] = json!([entry.clone()]);
        run(&mut replay, first.clone());
        let mut before = facts(60000, 0, 90.0);
        before["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        before["snapshot"]["balance"] = json!(10000.0);
        before["snapshot"]["balance_at"] = json!(59999);
        before["snapshot"]["pairs"][0]["position_at"] = json!(59999);
        before["snapshot"]["pairs"][0]["fills"] = json!([entry.clone()]);
        let budget = json!({"timestamp":59999,"observed_at":60000,"order":i64::MAX,
            "balance":10000.0,"slots":1,"scale_budget_with_excess_allowance":false,
            "exposure_budget":null,"estimated":false});
        before["budget_observations"]
            .as_array_mut()
            .unwrap()
            .push(budget.clone());
        assert!(!run(&mut replay, before).risk.unwrap().red);
        let mut flat = facts(90000, 0, 90.0);
        flat["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        flat["snapshot"]["balance"] = json!(10000.0);
        flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        let mut exit = execution("exit", 60000, Some(-1.0), -10.0, 0);
        exit["price"] = json!(90.0);
        flat["snapshot"]["pairs"][0]["fills"] = json!([entry, exit]);
        flat["budget_observations"]
            .as_array_mut()
            .unwrap()
            .push(budget);
        let output = run(&mut replay, flat.clone());
        assert_eq!(
            output.risk.as_ref().unwrap().action,
            crate::hsl_intent::Action::Normal
        );
        assert_eq!(output.risk.as_ref().unwrap().cooldown_until, None);
        assert!(replay
            .rebuilt_steps()
            .iter()
            .filter(|s| s.timestamp == 60000)
            .all(|s| s.budget == 10000.0));
        let stable = serde_json::to_value(output).unwrap();
        replay.clear_derived_cache();
        assert_eq!(
            serde_json::to_value(run(&mut replay, flat)).unwrap(),
            stable
        );
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
    }

    fn aggregate(mut value: Value) -> Value {
        value["snapshot"]["mode"] = json!("portfolio");
        value["snapshot"]["pside"] = Value::Null;
        value["snapshot"]["symbol"] = Value::Null;
        value
    }

    #[test]
    fn partial_capture_absence_cannot_flatten_retained_inventory() {
        let mut replay = HslV9Replay::default();
        let first = aggregate(facts(60001, 0, 90.0));
        run(&mut replay, first);
        let mut partial = aggregate(facts(60002, 0, 100.0));
        partial["snapshot"]["pairs"] = json!([]);
        let output = run(&mut replay, partial);
        assert_eq!(
            output.unavailable_reason.as_deref(),
            Some("causal_scope_inventory_unavailable")
        );
        assert!(output.risk.is_none());
        let facts = &replay.ledger.as_ref().unwrap().pairs[&("A".into(), 0)];
        assert_eq!(facts.positions.clock_count(), 1);
        assert_eq!(facts.positions.last.unwrap().inventory.size, 1.0);
        assert!(replay.recorder.state.current(60002).exposed);
    }

    #[test]
    fn empty_larger_acquisition_interval_does_not_request_discarded_fact_reconstruction() {
        let mut replay = HslV9Replay::default();
        for minute in 1..=12 {
            let now = minute * 60_000 + 1;
            run(&mut replay, bounded_facts(minute, (now - 180_000).max(0)));
        }
        let current = bounded_facts(12, 12 * 60_000 + 1 - 180_000);
        let expected = run(&mut replay, current.clone());
        let mut wider = current;
        wider["snapshot"]["start"] = json!(0);
        wider["snapshot"]["pairs"][0]["prices"] = json!({});
        let output = run(&mut replay, wider);
        assert_eq!(risk(&output), risk(&expected));
        assert_eq!(
            output.continuity.unwrap().reconstruction,
            "bounded_bootstrap"
        );
    }

    #[test]
    fn newly_discovered_unknown_episode_waits_for_its_own_supported_mark_clock() {
        let mut replay = HslV9Replay::default();
        let mut first = aggregate(facts(60000, 0, 100.0));
        first["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        first["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        run(&mut replay, first.clone());
        let mut observed = aggregate(facts(120001, 0, 90.0));
        observed["snapshot"]["pairs"][0]["symbol"] = json!("B");
        observed["snapshot"]["pairs"][0]["position_at"] = json!(119999);
        let output = run(&mut replay, observed.clone());
        assert_eq!(output.unavailable_reason, None);
        assert!(output.reasons.contains("unknown_prefix_causal_mark_seed"));
        let seed = replay.rebuilt_steps().into_iter().find(|s| s.seed).unwrap();
        assert_eq!(seed.timestamp, 120001);
        assert_eq!(seed.upnl, -10.0);
        assert_eq!(output.risk.as_ref().unwrap().drawdown_memory_usd, 10.0);
        assert!(replay
            .rebuilt_steps()
            .iter()
            .filter(|s| s.timestamp < 120001)
            .all(|s| !s.exposed));
        let stable = serde_json::to_value(output).unwrap();
        replay.clear_derived_cache();
        assert_eq!(
            serde_json::to_value(run(&mut replay, observed)).unwrap(),
            stable
        );
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
    }

    #[test]
    fn already_exposed_aggregate_cannot_consume_a_new_pairs_future_quote() {
        let mut replay = HslV9Replay::default();
        let first = aggregate(facts(60000, 0, 100.0));
        run(&mut replay, first.clone());
        let mut observed = aggregate(facts(120001, 0, 100.0));
        let mut other = observed["snapshot"]["pairs"][0].clone();
        other["symbol"] = json!("B");
        other["position"]["mark"] = json!(90.0);
        other["position_at"] = json!(119999);
        observed["snapshot"]["pairs"]
            .as_array_mut()
            .unwrap()
            .push(other);
        let unavailable = run(&mut replay, observed.clone());
        assert_eq!(
            unavailable.unavailable_reason.as_deref(),
            Some("causal_position_mark_unavailable")
        );
        assert!(unavailable.decision.is_none() && unavailable.risk.is_none());
        assert!(!replay.cache_valid);
        replay.clear_derived_cache();
        assert_eq!(
            serde_json::to_value(run(&mut replay, observed.clone())).unwrap(),
            serde_json::to_value(unavailable).unwrap()
        );
        // A factual completed mark before the inventory source clock repairs
        // the causal gap. It is not a quote copied backwards.
        observed["snapshot"]["pairs"][1]["prices"] = json!({"60000":95.0});
        let repaired = run(&mut replay, observed);
        assert_eq!(repaired.unavailable_reason, None);
        assert!(repaired.risk.unwrap().exposed);
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
    }

    #[test]
    fn equal_source_and_fill_clock_discloses_phase_ambiguity() {
        let mut replay = HslV9Replay::default();
        let first = facts(1, 0, 100.0);
        run(&mut replay, first);
        let mut changed = facts(60001, 0, 100.0);
        changed["snapshot"]["pairs"][0]["position"]["size"] = json!(2.0);
        changed["snapshot"]["pairs"][0]["position_at"] = json!(60000);
        changed["snapshot"]["pairs"][0]["fills"] =
            json!([execution("entry", 60000, Some(1.0), -1.0, 0)]);
        changed["budget_observations"].as_array_mut().unwrap().push(json!({
            "timestamp":60000,"observed_at":60001,"order":i64::MAX,"balance":2000.0,
            "slots":1,"scale_budget_with_excess_allowance":false,"exposure_budget":null,"estimated":false
        }));
        let output = run(&mut replay, changed);
        assert!(output.reasons.contains("ambiguous_position_fill_phase"));
        assert!(output.reasons.contains("ambiguous_budget_fill_phase"));
    }

    #[test]
    fn raw_conflict_crosses_account_endpoint_without_canonical_budget_tie() {
        let anchor = facts(1, 0, 100.0);
        let input: Input = serde_json::from_value(anchor.clone()).unwrap();
        let mut ledger = Ledger::new(anchor.clone(), &input);
        let mut reasons = BTreeSet::new();
        ledger.merge(&anchor, &input, &mut reasons, None).unwrap();

        let earlier = facts(50, 0, 100.0);
        let input: Input = serde_json::from_value(earlier.clone()).unwrap();
        ledger.merge(&earlier, &input, &mut reasons, None).unwrap();

        let mut later = facts(201, 0, 100.0);
        later["snapshot"]["pairs"][0]["position_at"] = json!(200);
        later["snapshot"]["pairs"][0]["fills"] = json!([
            execution("conflict", 150, Some(1.0), 0.0, 2),
            execution("at_anchor", 1, Some(1.0), 0.0, 0),
            execution("conflict", 150, Some(-1.0), 0.0, 2),
            execution("zero", 50, Some(0.0), 0.0, 1),
        ]);
        later["budget_observations"].as_array_mut().unwrap().push(json!({
            "timestamp":150,"observed_at":151,"order":i64::MAX,"balance":1000.0,
            "slots":1,"scale_budget_with_excess_allowance":false,"exposure_budget":null,"estimated":false
        }));
        let input: Input = serde_json::from_value(later.clone()).unwrap();
        ledger.merge(&later, &input, &mut reasons, None).unwrap();

        let (steps, positions) = event_tape(&ledger, &mut reasons, &mut BTreeMap::new()).unwrap();
        assert_eq!(positions.values().next().unwrap().size, 1.0);
        // The anchor fill and zero-delta fill do not cross the first source
        // endpoint. A conflicted nonzero raw fill crosses the later one.
        assert!(steps.iter().any(|step| step.timestamp == 200));
        assert!(reasons.contains("conflicting_identity"));
        assert!(reasons.contains("current_quantity_reconciliation"));
        assert!(!reasons.contains("ambiguous_position_fill_phase"));
        assert!(!reasons.contains("ambiguous_budget_fill_phase"));
    }

    #[test]
    fn held_zero_slot_scope_errors_while_flat_zero_slot_scope_is_inactive() {
        let mut replay = HslV9Replay::default();
        let mut value = facts(1, 0, 100.0);
        value["slots"] = json!(0);
        assert!(replay
            .consume(
                value.clone(),
                serde_json::from_value(value.clone()).unwrap()
            )
            .unwrap_err()
            .contains("zero configured slots"));
        assert!(replay.ledger.is_none());
        value["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        value["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        let output = run(&mut replay, value);
        assert!(output.decision.is_none() && output.unavailable_reason.is_none());
        assert!(output.reasons.contains("inactive_scope"));
    }

    #[test]
    fn stale_partial_fill_quantity_is_unavailable_without_committing_quote_or_false_red() {
        for short in [false, true] {
            for portfolio in [false, true] {
                let dir = if short { -1.0 } else { 1.0 };
                let side = if short { "short" } else { "long" };
                let make = |now, size, mark| {
                    let mut value = facts(now, 0, mark);
                    value["drawdown_fraction_ema_span_minutes"] = json!(1.0);
                    value["drawdown_threshold_fraction"] = json!(0.012);
                    value["snapshot"]["pside"] = json!(side);
                    value["snapshot"]["pairs"][0]["position"]["pside"] = json!(side);
                    value["snapshot"]["pairs"][0]["position"]["size"] = json!(dir * size);
                    if portfolio {
                        value = aggregate(value);
                        let mut other = value["snapshot"]["pairs"][0].clone();
                        other["symbol"] = json!("B");
                        other["position"]["mark"] = json!(100.0);
                        other["position"]["size"] = json!(dir);
                        value["snapshot"]["pairs"]
                            .as_array_mut()
                            .unwrap()
                            .push(other);
                    }
                    value
                };
                let mut replay = HslV9Replay::default();
                let first = make(1, 1.0, 100.0);
                run(&mut replay, first.clone());
                let before_steps = replay.committed.clone();
                let advances = replay.advances;
                let mark = if short { 110.0 } else { 90.0 };
                let mut stale = make(60001, 1.0, mark);
                stale["snapshot"]["pairs"][0]["position_at"] = json!(59999);
                let mut exit = execution("partial", 60000, Some(-dir * 0.5), -5.0, 0);
                exit["price"] = json!(mark);
                stale["snapshot"]["pairs"][0]["fills"] = json!([exit.clone()]);
                let unavailable = run(&mut replay, stale.clone());
                assert_eq!(
                    unavailable.unavailable_reason.as_deref(),
                    Some("causal_position_snapshot_precedes_fill")
                );
                assert!(unavailable.risk.is_none() && unavailable.decision.is_none());
                assert_eq!(replay.advances, advances);
                assert_eq!(replay.committed, before_steps);
                replay.clear_derived_cache();
                assert_eq!(
                    serde_json::to_value(run(&mut replay, stale)).unwrap(),
                    serde_json::to_value(unavailable).unwrap()
                );
                let mut recovered = make(60002, 0.5, mark);
                recovered["snapshot"]["pairs"][0]["fills"] = json!([exit]);
                let output = run(&mut replay, recovered.clone());
                assert_eq!(output.unavailable_reason, None);
                assert_eq!(output.risk.as_ref().unwrap().drawdown_memory_usd, 10.0);
                assert_eq!(
                    output.risk.as_ref().unwrap().action,
                    crate::hsl_intent::Action::Normal
                );
                let stable = serde_json::to_value(output).unwrap();
                replay.clear_derived_cache();
                assert_eq!(
                    serde_json::to_value(run(&mut replay, recovered)).unwrap(),
                    stable
                );
                assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
            }
        }
    }

    #[test]
    fn actual_same_value_source_endpoints_preserve_postfill_reconciliation_and_cooldown() {
        for reverse in [false, true] {
            let mut replay = HslV9Replay::default();
            let mut first = facts(1, 0, 100.0);
            first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            first["drawdown_threshold_fraction"] = json!(0.012);
            run(&mut replay, first.clone());
            let mut account = facts(60001, 0, 90.0);
            account["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            account["drawdown_threshold_fraction"] = json!(0.012);
            let mut partial = execution("partial", 60000, Some(-0.5), -5.0, 0);
            partial["price"] = json!(90.0);
            account["snapshot"]["pairs"][0]["fills"] = json!([partial.clone()]);
            let sources = if reverse {
                [60001, 59999]
            } else {
                [59999, 60001]
            };
            for (i, source) in sources.into_iter().enumerate() {
                account["snapshot"]["pairs"][0]["position_at"] = json!(source);
                let output = run(&mut replay, account.clone());
                if !reverse && i == 0 {
                    assert_eq!(
                        output.unavailable_reason.as_deref(),
                        Some("causal_position_snapshot_precedes_fill")
                    );
                } else {
                    assert_eq!(output.unavailable_reason, None);
                    assert_eq!(output.risk.unwrap().drawdown_memory_usd, 15.0);
                }
            }
            let reconciliation = replay
                .rebuilt_steps()
                .into_iter()
                .find(|s| s.timestamp == 60001)
                .unwrap();
            assert_eq!(reconciliation.upnl, -10.0);
            let fact = &replay.ledger.as_ref().unwrap().pairs[&("A".into(), 0)]
                .positions
                .last
                .unwrap();
            assert_eq!(fact.now, 60001);
            assert_eq!(fact.first, 59999);
            assert_eq!(fact.latest, 60001);
            let committed = replay.rebuilt_steps();
            let advances = replay.advances;
            run(&mut replay, account.clone());
            assert_eq!(replay.rebuilt_steps(), committed);
            assert_eq!(replay.advances, advances);
            let stable = serde_json::to_value(run(&mut replay, account.clone())).unwrap();
            replay.clear_derived_cache();
            assert_eq!(
                serde_json::to_value(run(&mut replay, account)).unwrap(),
                stable
            );
            let mut flat = facts(60002, 0, 90.0);
            flat["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            flat["drawdown_threshold_fraction"] = json!(0.012);
            flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
            flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
            let mut exit = execution("rebated_exit", 60002, Some(-1.0), 0.0, 0);
            exit["price"] = json!(90.0);
            flat["snapshot"]["pairs"][0]["fills"] = json!([partial, exit]);
            let terminal = run(&mut replay, flat.clone());
            assert_eq!(terminal.risk.as_ref().unwrap().cooldown_until, Some(120002));
            assert_eq!(terminal.risk.as_ref().unwrap().drawdown_memory_usd, 5.0);
            let stable = serde_json::to_value(terminal).unwrap();
            replay.clear_derived_cache();
            assert_eq!(
                serde_json::to_value(run(&mut replay, flat)).unwrap(),
                stable
            );
            assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
        }
    }

    #[test]
    fn corrected_position_sources_are_sorted_before_no_op_detection() {
        let mut ordered = HslV9Replay::default();
        let mut corrected = HslV9Replay::default();
        let mut first = facts(1, 0, 100.0);
        first["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        first["drawdown_threshold_fraction"] = json!(0.012);
        run(&mut ordered, first.clone());
        run(&mut corrected, first.clone());
        for (replay, readings) in [
            (&mut ordered, [(40000, 1.0), (50000, 2.0), (60000, 1.0)]),
            (&mut corrected, [(50000, 2.0), (40000, 1.0), (60000, 1.0)]),
        ] {
            for (i, (source, size)) in readings.into_iter().enumerate() {
                let mut account = facts(60001 + i as i64 * 10000, 0, 90.0);
                account["drawdown_fraction_ema_span_minutes"] = json!(1.0);
                account["drawdown_threshold_fraction"] = json!(0.012);
                account["snapshot"]["pairs"][0]["position_at"] = json!(source);
                account["snapshot"]["pairs"][0]["position"]["size"] = json!(size);
                run(replay, account);
            }
        }
        assert_eq!(corrected.rebuilt_steps(), ordered.rebuilt_steps());
        assert_eq!(*corrected.ledger.as_ref().unwrap().anchor, first);
        let mut flat = facts(90001, 0, 90.0);
        flat["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        flat["drawdown_threshold_fraction"] = json!(0.012);
        flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        let mut exit = execution("exit", 90000, Some(-1.0), -10.0, 0);
        exit["price"] = json!(90.0);
        flat["snapshot"]["pairs"][0]["fills"] = json!([exit]);
        let terminal = run(&mut corrected, flat.clone());
        let expected = run(&mut ordered, flat.clone());
        assert_eq!(risk(&terminal), risk(&expected));
        assert_eq!(
            terminal.risk.as_ref().unwrap().action,
            crate::hsl_intent::Action::Normal
        );
        assert_eq!(terminal.risk.as_ref().unwrap().cooldown_until, None);
        corrected.clear_derived_cache();
        assert_eq!(
            serde_json::to_value(run(&mut corrected, flat)).unwrap(),
            serde_json::to_value(terminal).unwrap()
        );
    }

    #[test]
    fn flat_cashflow_keeps_diagnostic_without_inventing_an_episode() {
        let mut replay = HslV9Replay::default();
        let mut input = facts(60001, 0, 100.0);
        input["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        input["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        input["snapshot"]["pairs"][0]["fills"] =
            json!([execution("cashflow", 60000, Some(0.0), -100.0, 0)]);
        let output = run(&mut replay, input);
        assert!(output.reasons.contains("flat_cashflow_without_exposure"));
        assert_eq!(output.episodes, 0);
        assert!(!output.risk.unwrap().exposed);
    }

    #[test]
    fn supported_earlier_identical_position_read_improves_provenance_only() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(60001, 0, 90.0);
        first["snapshot"]["pairs"][0]["fills_started_at"] = json!(59900);
        first["snapshot"]["pairs"][0]["fills_at"] = json!(59950);
        let initial = run(&mut replay, first.clone());
        assert!(initial.reasons.contains("fills_before_position"));
        let mut corrected = first.clone();
        corrected["snapshot"]["pairs"][0]["position_at"] = json!(59800);
        let output = run(&mut replay, corrected);
        assert!(!output.reasons.contains("fills_before_position"));
        assert_eq!(risk(&output), risk(&initial));
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
    }

    #[test]
    fn forward_fill_capture_cut_advances_once_and_matches_causal_reference() {
        let mut replay = HslV9Replay::default();
        let mut reference = HslV9Replay::default();
        run(&mut replay, facts(1, 0, 100.0));
        run(&mut reference, facts(1, 0, 100.0));
        let mut captured = facts(200, 0, 100.0);
        captured["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        captured["snapshot"]["pairs"][0]["fills_at"] = json!(100);
        captured["snapshot"]["pairs"][0]["fills"] =
            json!([execution("outside_capture", 110, Some(0.0), -100.0, 0)]);
        let mut causal = captured.clone();
        causal["snapshot"]["pairs"][0]["fills"] = json!([]);
        let excluded = run(&mut replay, captured.clone());
        assert_eq!(risk(&excluded), risk(&run(&mut reference, causal)));
        assert!(excluded.reasons.contains("post_capture_fill"));
        assert_eq!(excluded.risk.unwrap().drawdown_memory_usd, 0.0);
        captured["snapshot"]["pairs"][0]["fills_at"] = json!(200);
        let included = run(&mut replay, captured.clone());
        assert_eq!(included.risk.as_ref().unwrap().drawdown_memory_usd, 100.0);
        let committed = replay.rebuilt_steps();
        assert_eq!(risk(&run(&mut replay, captured.clone())), risk(&included));
        assert_eq!(replay.rebuilt_steps(), committed);
        replay.clear_derived_cache();
        assert_eq!(
            serde_json::to_value(run(&mut replay, captured)).unwrap(),
            serde_json::to_value(included).unwrap()
        );
    }

    #[test]
    fn quarantined_revision_cannot_resurrect_its_retained_member_outside_new_window() {
        let mut replay = HslV9Replay::default();
        run(&mut replay, facts(1, 0, 100.0));
        let mut earlier = facts(100, 0, 100.0);
        earlier["snapshot"]["pairs"][0]["fills"] =
            json!([execution("revision", 50, Some(0.0), -10.0, 0)]);
        assert_eq!(
            run(&mut replay, earlier).risk.unwrap().drawdown_memory_usd,
            10.0
        );
        let mut later = facts(200, 60, 100.0);
        later["snapshot"]["pairs"][0]["fills_at"] = json!(100);
        later["snapshot"]["pairs"][0]["fills"] =
            json!([execution("revision", 150, Some(0.0), -100.0, 0)]);
        let quarantined = run(&mut replay, later.clone());
        assert_eq!(quarantined.risk.as_ref().unwrap().drawdown_memory_usd, 0.0);
        assert!(replay
            .ledger
            .as_ref()
            .unwrap()
            .pairs
            .values()
            .all(|p| p.fills.is_empty()));
        replay.clear_derived_cache();
        assert_eq!(risk(&run(&mut replay, later)), risk(&quarantined));
    }

    #[test]
    fn future_higher_revision_does_not_replace_causal_revision_until_its_cut() {
        let mut replay = HslV9Replay::default();
        run(&mut replay, facts(1, 0, 100.0));
        let old = execution("revision", 50, Some(0.0), -10.0, 0);
        let mut corrected = execution("revision", 150, Some(0.0), -20.0, 0);
        corrected["revision"] = json!(1);
        let mut input = facts(200, 0, 100.0);
        input["snapshot"]["pairs"][0]["fills_at"] = json!(100);
        input["snapshot"]["pairs"][0]["fills"] = json!([old, corrected]);
        assert_eq!(
            run(&mut replay, input.clone())
                .risk
                .unwrap()
                .drawdown_memory_usd,
            10.0
        );
        input["snapshot"]["pairs"][0]["fills_at"] = json!(200);
        assert_eq!(
            run(&mut replay, input).risk.unwrap().drawdown_memory_usd,
            20.0
        );
    }

    #[test]
    fn deferred_equal_anchor_fill_is_not_in_the_immutable_admitted_cohort() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(100, 0, 100.0);
        first["snapshot"]["pairs"][0]["fills_at"] = json!(90);
        first["snapshot"]["pairs"][0]["fills"] =
            json!([execution("not_captured", 100, Some(0.0), -100.0, 0)]);
        assert_eq!(
            run(&mut replay, first.clone())
                .risk
                .unwrap()
                .drawdown_memory_usd,
            0.0
        );
        let mut admitted = facts(200, 0, 100.0);
        admitted["snapshot"]["pairs"][0]["fills"] = first["snapshot"]["pairs"][0]["fills"].clone();
        admitted["snapshot"]["pairs"][0]["fills_at"] = json!(200);
        let output = run(&mut replay, admitted.clone());
        assert_eq!(output.risk.as_ref().unwrap().drawdown_memory_usd, 100.0);
        assert!(output.reasons.contains("ambiguous_bootstrap_fill_phase"));
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
        replay.clear_derived_cache();
        assert_eq!(risk(&run(&mut replay, admitted)), risk(&output));
    }

    #[test]
    fn later_receipts_repair_the_prefix_without_forging_anchor_capture_clocks() {
        let mut replay = HslV9Replay::default();
        let mut first = facts(100, 0, 100.0);
        first["snapshot"]["pairs"][0]["fills_at"] = json!(90);
        first["snapshot"]["pairs"][0]["prices_at"] = json!(90);
        run(&mut replay, first.clone());
        let mut later = facts(200, 0, 100.0);
        later["snapshot"]["pairs"][0]["fills_at"] = json!(200);
        later["snapshot"]["pairs"][0]["fills"] = json!([execution(
            "later_historical_receipt",
            95,
            Some(0.0),
            -100.0,
            0
        )]);
        let repaired = run(&mut replay, later.clone());
        assert_eq!(repaired.risk.as_ref().unwrap().drawdown_memory_usd, 100.0);
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, first);
        assert_eq!(
            replay
                .ledger
                .as_ref()
                .unwrap()
                .bootstrap()
                .unwrap()
                .snapshot
                .pairs[0]
                .fills_at,
            Some(90)
        );
        replay.clear_derived_cache();
        assert_eq!(risk(&run(&mut replay, later)), risk(&repaired));

        let mut prices = HslV9Replay::default();
        let mut initial = facts(60001, 0, 100.0);
        initial["snapshot"]["pairs"][0]["prices_at"] = json!(59999);
        run(&mut prices, initial.clone());
        let mut later = facts(120001, 0, 100.0);
        later["snapshot"]["pairs"][0]["prices"] = json!({"60000":150.0});
        assert_eq!(
            run(&mut prices, later).risk.unwrap().drawdown_memory_usd,
            50.0
        );
        assert_eq!(*prices.ledger.as_ref().unwrap().anchor, initial);
    }

    #[test]
    fn post_position_pre_capture_exit_keeps_its_actual_execution_cooldown() {
        let entry = execution("entry", 0, Some(1.0), 0.0, 0);
        let mut exit = execution("exit", 95, Some(-1.0), -10.0, 1);
        exit["price"] = json!(90.0);
        let mut initial = facts(100, 0, 100.0);
        initial["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        initial["snapshot"]["pairs"][0]["position_at"] = json!(90);
        initial["snapshot"]["pairs"][0]["fills_at"] = json!(90);
        initial["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0});
        initial["snapshot"]["pairs"][0]["fills"] = json!([entry.clone()]);
        let mut replay = HslV9Replay::default();
        run(&mut replay, initial.clone());
        let mut flat = facts(200, 0, 90.0);
        flat["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
        flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
        flat["snapshot"]["pairs"][0]["fills"] = json!([entry, exit]);
        flat["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0});
        let stopped = run(&mut replay, flat.clone());
        assert_eq!(stopped.risk.as_ref().unwrap().drawdown_memory_usd, 10.0);
        assert_eq!(stopped.risk.as_ref().unwrap().cooldown_until, Some(60095));
        assert_eq!(stopped.decision.as_ref().unwrap().flat_at, Some(95));
        assert!(!replay
            .rebuilt_steps()
            .iter()
            .any(|step| step.timestamp == 100));
        assert_eq!(
            risk(&stopped),
            risk(&run(&mut HslV9Replay::default(), flat.clone()))
        );
        assert_eq!(*replay.ledger.as_ref().unwrap().anchor, initial);
        replay.clear_derived_cache();
        assert_eq!(risk(&run(&mut replay, flat)), risk(&stopped));
    }

    #[test]
    fn post_position_pre_capture_partial_fill_blocks_a_stale_preview_until_fresh() {
        let mut initial = facts(100, 0, 100.0);
        initial["snapshot"]["pairs"][0]["position_at"] = json!(90);
        initial["snapshot"]["pairs"][0]["fills_at"] = json!(90);
        initial["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0});
        let mut replay = HslV9Replay::default();
        run(&mut replay, initial);
        let mut partial = facts(200, 0, 90.0);
        partial["snapshot"]["pairs"][0]["position_at"] = json!(90);
        partial["snapshot"]["pairs"][0]["fills"] =
            json!([execution("partial", 95, Some(-0.5), -5.0, 0)]);
        partial["snapshot"]["pairs"][0]["fills"][0]["price"] = json!(90.0);
        let blocked = run(&mut replay, partial.clone());
        assert_eq!(
            blocked.unavailable_reason.as_deref(),
            Some("causal_position_snapshot_precedes_fill")
        );
        assert!(blocked.risk.is_none());
        partial["snapshot"]["pairs"][0]["position_at"] = json!(200);
        partial["snapshot"]["pairs"][0]["position"]["size"] = json!(0.5);
        let recovered = run(&mut replay, partial.clone());
        assert_eq!(recovered.risk.as_ref().unwrap().drawdown_memory_usd, 10.0);
        replay.clear_derived_cache();
        assert_eq!(risk(&run(&mut replay, partial)), risk(&recovered));
    }

    #[test]
    fn unknown_source_inventory_precedes_its_exit_and_waits_for_a_causal_mark() {
        for earlier_mark in [false, true] {
            let mut initial = facts(100, 0, 100.0);
            initial["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            initial["snapshot"]["pairs"][0]["position_at"] = json!(90);
            initial["snapshot"]["pairs"][0]["fills_at"] = json!(90);
            if earlier_mark {
                initial["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0});
            }
            let mut replay = HslV9Replay::default();
            run(&mut replay, initial.clone());
            let mut flat = facts(200, 0, 90.0);
            flat["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            flat["snapshot"]["pairs"][0]["position"]["size"] = json!(0.0);
            flat["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
            let mut exit = execution("unknown_exit", 95, Some(-1.0), -10.0, 0);
            exit["price"] = json!(90.0);
            flat["snapshot"]["pairs"][0]["fills"] = json!([exit]);
            if earlier_mark {
                flat["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0});
            }
            let result = run(&mut replay, flat.clone());
            assert_eq!(result.risk.as_ref().unwrap().drawdown_memory_usd, 10.0);
            assert_eq!(result.risk.as_ref().unwrap().cooldown_until, Some(60095));
            assert_eq!(result.decision.as_ref().unwrap().flat_at, Some(95));
            assert!(!replay.rebuilt_steps().iter().any(|s| s.timestamp == 100));
            let seed = replay.rebuilt_steps().into_iter().find(|s| s.seed).unwrap();
            assert_eq!(seed.timestamp, if earlier_mark { 90 } else { 95 });
            assert_eq!(seed.upnl, if earlier_mark { 0.0 } else { -10.0 });
            assert_eq!(*replay.ledger.as_ref().unwrap().anchor, initial);
            replay.clear_derived_cache();
            assert_eq!(risk(&run(&mut replay, flat)), risk(&result));
        }
    }

    #[test]
    fn bootstrap_source_tail_does_not_borrow_another_held_pairs_capture_quote() {
        let mut initial = aggregate(facts(100, 0, 100.0));
        initial["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        initial["snapshot"]["pairs"][0]["position_at"] = json!(90);
        initial["snapshot"]["pairs"][0]["fills_at"] = json!(90);
        let mut other = initial["snapshot"]["pairs"][0].clone();
        other["symbol"] = json!("B");
        initial["snapshot"]["pairs"]
            .as_array_mut()
            .unwrap()
            .push(other);
        initial["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0});
        let mut replay = HslV9Replay::default();
        run(&mut replay, initial);
        let mut later = aggregate(facts(200, 0, 90.0));
        later["drawdown_fraction_ema_span_minutes"] = json!(1.0);
        later["snapshot"]["pairs"][0]["position"]["size"] = json!(0.5);
        later["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0});
        let mut exit = execution("partial", 95, Some(-0.5), -5.0, 0);
        exit["price"] = json!(90.0);
        later["snapshot"]["pairs"][0]["fills"] = json!([exit]);
        let mut other = facts(200, 0, 80.0)["snapshot"]["pairs"][0].clone();
        other["symbol"] = json!("B");
        later["snapshot"]["pairs"]
            .as_array_mut()
            .unwrap()
            .push(other);
        let unavailable = run(&mut replay, later.clone());
        assert_eq!(
            unavailable.unavailable_reason.as_deref(),
            Some("causal_position_mark_unavailable")
        );
        assert!(unavailable.risk.is_none());
        later["snapshot"]["pairs"][1]["prices"] = json!({"0":100.0});
        let recovered = run(&mut replay, later.clone());
        assert_eq!(recovered.risk.as_ref().unwrap().drawdown_memory_usd, 30.0);
        replay.clear_derived_cache();
        assert_eq!(risk(&run(&mut replay, later)), risk(&recovered));
    }

    #[test]
    fn bootstrap_terminal_unknown_episode_uses_only_its_own_supported_quote_clock() {
        for partial in [false, true] {
            let mut initial = aggregate(facts(100, 0, 100.0));
            initial["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            initial["snapshot"]["pairs"][0]["position_at"] = json!(90);
            initial["snapshot"]["pairs"][0]["fills_at"] = json!(90);
            let mut other = initial["snapshot"]["pairs"][0].clone();
            other["symbol"] = json!("B");
            other["position_at"] = json!(100);
            initial["snapshot"]["pairs"]
                .as_array_mut()
                .unwrap()
                .push(other);
            initial["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0});
            let mut replay = HslV9Replay::default();
            run(&mut replay, initial.clone());
            let mut later = aggregate(facts(200, 0, 90.0));
            later["drawdown_fraction_ema_span_minutes"] = json!(1.0);
            later["snapshot"]["pairs"][0]["position"]["size"] =
                json!(if partial { 0.5 } else { 0.0 });
            if !partial {
                later["snapshot"]["pairs"][0]["position"]["basis"] = json!(0.0);
            }
            later["snapshot"]["pairs"][0]["prices"] = json!({"0":100.0});
            let mut exit = execution(
                "exit",
                95,
                Some(if partial { -0.5 } else { -1.0 }),
                if partial { -5.0 } else { -10.0 },
                0,
            );
            exit["price"] = json!(90.0);
            later["snapshot"]["pairs"][0]["fills"] = json!([exit]);
            let mut other = facts(200, 0, 80.0)["snapshot"]["pairs"][0].clone();
            other["symbol"] = json!("B");
            later["snapshot"]["pairs"]
                .as_array_mut()
                .unwrap()
                .push(other);
            let result = run(&mut replay, later.clone());
            if partial {
                assert_eq!(
                    result.unavailable_reason.as_deref(),
                    Some("causal_position_mark_unavailable")
                );
                assert!(result.risk.is_none());
            } else {
                assert_eq!(result.risk.as_ref().unwrap().drawdown_memory_usd, 20.0);
                let seed = replay
                    .rebuilt_steps()
                    .into_iter()
                    .find(|s| s.timestamp == 100 && s.seed)
                    .unwrap();
                assert_eq!(seed.upnl, 0.0);
                assert!(replay
                    .rebuilt_steps()
                    .iter()
                    .any(|s| s.timestamp == 95 && !s.exposed));
            }
            assert_eq!(*replay.ledger.as_ref().unwrap().anchor, initial);
            replay.clear_derived_cache();
            assert_eq!(
                serde_json::to_value(run(&mut replay, later)).unwrap(),
                serde_json::to_value(result).unwrap()
            );
        }
    }

    #[test]
    fn scalar_price_capture_cut_excludes_future_peak_then_admits_it() {
        let mut replay = HslV9Replay::default();
        let mut reference = HslV9Replay::default();
        run(&mut replay, facts(1, 0, 100.0));
        run(&mut reference, facts(1, 0, 100.0));
        let mut input = facts(120001, 0, 100.0);
        input["snapshot"]["pairs"][0]["prices_at"] = json!(59999);
        input["snapshot"]["pairs"][0]["prices"] = json!({"60000":150.0});
        let mut causal = input.clone();
        causal["snapshot"]["pairs"][0]["prices"] = json!({});
        let excluded = run(&mut replay, input.clone());
        assert_eq!(risk(&excluded), risk(&run(&mut reference, causal)));
        assert!(excluded.reasons.contains("post_capture_price"));
        input["snapshot"]["pairs"][0]["prices_at"] = json!(120001);
        let included = run(&mut replay, input.clone());
        assert_eq!(included.risk.as_ref().unwrap().drawdown_memory_usd, 50.0);
        replay.clear_derived_cache();
        assert_eq!(risk(&run(&mut replay, input)), risk(&included));
    }

    #[test]
    fn regressed_source_cuts_retain_independently_supported_later_facts() {
        let mut replay = HslV9Replay::default();
        run(&mut replay, facts(1, 0, 100.0));
        let mut supported = facts(200, 0, 100.0);
        supported["snapshot"]["pairs"][0]["fills_at"] = json!(200);
        supported["snapshot"]["pairs"][0]["fills"] =
            json!([execution("supported", 150, Some(0.0), -20.0, 0)]);
        run(&mut replay, supported);
        let mut older = facts(300, 0, 100.0);
        older["snapshot"]["pairs"][0]["fills_at"] = json!(100);
        let retained = run(&mut replay, older.clone());
        assert_eq!(retained.risk.as_ref().unwrap().drawdown_memory_usd, 20.0);
        older["snapshot"]["pairs"][0]["fills"] =
            json!([execution("supported", 150, Some(0.0), -20.0, 0)]);
        assert_eq!(
            run(&mut replay, older.clone())
                .risk
                .unwrap()
                .drawdown_memory_usd,
            20.0
        );
        replay.clear_derived_cache();
        assert_eq!(risk(&run(&mut replay, older)), risk(&retained));

        let mut prices = HslV9Replay::default();
        run(&mut prices, facts(1, 0, 100.0));
        let mut supported = facts(60001, 0, 100.0);
        supported["snapshot"]["pairs"][0]["prices"] = json!({"60000":150.0});
        run(&mut prices, supported);
        let mut older = facts(120001, 0, 100.0);
        older["invalidated_price_symbols"] = json!(["A"]);
        older["snapshot"]["pairs"][0]["prices_at"] = json!(59999);
        older["snapshot"]["pairs"][0]["prices"] = json!({"60000":50.0});
        assert_eq!(
            run(&mut prices, older).risk.unwrap().drawdown_memory_usd,
            50.0
        );
    }

    #[test]
    fn regressed_cut_keeps_a_wholly_known_conflicting_revision_group_intact() {
        let mut replay = HslV9Replay::default();
        run(&mut replay, facts(1, 0, 100.0));
        let variants = json!([
            execution("conflict", 95, Some(0.0), -10.0, 0),
            execution("conflict", 150, Some(0.0), -20.0, 0)
        ]);
        let mut supported = facts(200, 0, 100.0);
        supported["snapshot"]["pairs"][0]["fills_at"] = json!(200);
        supported["snapshot"]["pairs"][0]["fills"] = variants.clone();
        let conflict = run(&mut replay, supported);
        assert!(conflict.reasons.contains("conflicting_identity"));
        assert_eq!(conflict.risk.unwrap().drawdown_memory_usd, 0.0);

        let mut older = facts(300, 0, 100.0);
        older["snapshot"]["pairs"][0]["fills_at"] = json!(100);
        older["snapshot"]["pairs"][0]["fills"] = variants;
        let repeated = run(&mut replay, older.clone());
        assert!(repeated.reasons.contains("conflicting_identity"));
        assert_eq!(repeated.risk.as_ref().unwrap().drawdown_memory_usd, 0.0);
        assert_eq!(
            replay
                .ledger
                .as_ref()
                .unwrap()
                .pairs
                .values()
                .next()
                .unwrap()
                .fills
                .len(),
            2
        );
        replay.clear_derived_cache();
        let refolded = run(&mut replay, older);
        assert!(refolded.reasons.contains("conflicting_identity"));
        assert_eq!(risk(&refolded), risk(&repeated));
    }
}
