//! Bounded live fact reconstruction for the forward v9 core. No previous
//! permission, order tag, terminal flag or persisted decision is an input.
use crate::hsl_decay::{self, Event, Policy, ScopeState};
use crate::hsl_intent::{Action, Decision, LifecycleEvent};
use crate::hsl_snapshot::Input as Snapshot;
use crate::hsl_support::{budget, ExposureBudget};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[path = "hsl_v9_continuity.rs"]
mod continuity;
pub use continuity::HslV9Replay;

fn exact_upnl(values: impl IntoIterator<Item = f64>) -> Result<f64, String> {
    let mut sum = crate::hsl_sum::CurrencySum::new();
    for value in values {
        if !value.is_finite() {
            return Err("nonfinite scoped v9 UPNL constituent".into());
        }
        sum.add(value);
    }
    let value = sum.value(&mut BTreeSet::new());
    if !value.is_finite() {
        return Err("nonfinite scoped v9 UPNL".into());
    }
    Ok(value)
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BudgetFact {
    pub timestamp: i64,
    /// Capture provenance; timestamp is the coherent budget source clock.
    #[serde(default)]
    pub observed_at: Option<i64>,
    /// -1 before the first fill; n after zero-based fill n in that timestamp's
    /// canonical cohort; i64::MAX for a later current-account observation.
    pub order: i64,
    pub balance: f64,
    pub slots: u64,
    pub scale_budget_with_excess_allowance: bool,
    pub exposure_budget: Option<ExposureBudget>,
    pub estimated: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub snapshot: Snapshot,
    pub slots: u64,
    pub scale_budget_with_excess_allowance: bool,
    pub exposure_budget: Option<ExposureBudget>,
    pub memory_ema_span_minutes: f64,
    pub drawdown_fraction_ema_span_minutes: f64,
    pub drawdown_threshold_fraction: f64,
    pub cooldown_ms: i64,
    pub budget_observations: Vec<BudgetFact>,
    /// Previously supported prices explicitly disputed by corrected source facts.
    #[serde(default)]
    pub invalidated_price_symbols: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct ContinuityStatus {
    pub initialized: bool,
    pub bootstrap_origin_ms: Option<i64>,
    pub bootstrap_observed_ms: Option<i64>,
    pub retained_from_ms: Option<i64>,
    pub boundary_at_ms: Option<i64>,
    pub retention_horizon_ms: i64,
    pub reconstruction: &'static str,
}

#[derive(Debug, Serialize)]
pub struct Output {
    pub continuity: Option<ContinuityStatus>,
    pub unavailable_reason: Option<String>,
    pub decision: Option<Decision>,
    pub risk: Option<hsl_decay::Decision>,
    pub events: Vec<LifecycleEvent>,
    pub reasons: BTreeSet<String>,
    pub observations: usize,
    pub episodes: usize,
}

#[derive(Clone, Default)]
struct Recorder {
    state: ScopeState,
    red_at: Option<i64>,
    flat_at: Option<i64>,
    events: Vec<LifecycleEvent>,
    observations: usize,
    episodes: usize,
    exposed: bool,
}

impl Recorder {
    fn record(&mut self, d: &hsl_decay::Decision) {
        self.observations += 1;
        if d.exposed && !self.exposed {
            self.episodes += 1;
            self.red_at = None;
            self.flat_at = None;
        }
        if d.exposed && d.red && self.red_at.is_none() {
            self.red_at = Some(d.timestamp_ms);
            self.events.push(LifecycleEvent {
                timestamp: d.timestamp_ms,
                kind: "red",
                red_at: d.timestamp_ms,
                flat_at: None,
                reason: "drawdown",
                signal_raw_fraction: Some(d.signal_raw_fraction),
                signal_ema_fraction: Some(d.signal_ema_fraction),
            });
        }
        if d.flatten_qualified {
            let red = self.red_at.unwrap_or(d.timestamp_ms);
            self.red_at = Some(red);
            self.flat_at = Some(d.timestamp_ms);
            self.events.push(LifecycleEvent {
                timestamp: d.timestamp_ms,
                kind: "flat",
                red_at: red,
                flat_at: self.flat_at,
                reason: "stop_flattened",
                signal_raw_fraction: Some(d.signal_raw_fraction),
                signal_ema_fraction: Some(d.signal_ema_fraction),
            });
        } else if (d.exposed && !d.red) || (!d.exposed && d.action == Action::Normal) {
            if let (Some(red), Some(flat)) = (self.red_at, self.flat_at) {
                self.events.push(LifecycleEvent {
                    timestamp: d.timestamp_ms,
                    kind: "restart",
                    red_at: red,
                    flat_at: Some(flat),
                    reason: "cooldown_complete",
                    signal_raw_fraction: None,
                    signal_ema_fraction: None,
                });
            }
            self.red_at = None;
            self.flat_at = None;
        }
        self.exposed = d.exposed;
    }

    fn observe(&mut self, policy: &Policy, event: Event) -> Result<(), String> {
        let d = self.state.observe(policy, event)?;
        self.record(&d);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ScopeBudget {
    mode: crate::hsl_snapshot::Mode,
    balance: f64,
    slots: u64,
    scale_budget_with_excess_allowance: bool,
    exposure_budget: Option<ExposureBudget>,
}

impl From<&Input> for ScopeBudget {
    fn from(input: &Input) -> Self {
        Self {
            mode: input.snapshot.mode,
            balance: input.snapshot.balance,
            slots: input.slots,
            scale_budget_with_excess_allowance: input.scale_budget_with_excess_allowance,
            exposure_budget: input.exposure_budget,
        }
    }
}

impl ScopeBudget {
    fn resolve(
        &self,
        fact: Option<&BudgetFact>,
        reasons: &mut BTreeSet<String>,
    ) -> Result<f64, String> {
        if fact.is_none_or(|fact| fact.estimated) {
            reasons.insert("historical_budget_estimate".into());
        }
        let (balance, slots, scale, exposure) = match fact {
            Some(fact) => (
                fact.balance,
                fact.slots,
                fact.scale_budget_with_excess_allowance,
                fact.exposure_budget.as_ref(),
            ),
            None => (
                self.balance,
                self.slots,
                self.scale_budget_with_excess_allowance,
                self.exposure_budget.as_ref(),
            ),
        };
        budget(balance, &self.mode, slots, scale, exposure)
    }
}

fn scope_budget(
    input: &Input,
    timestamp: i64,
    order: i64,
    reasons: &mut BTreeSet<String>,
) -> Result<f64, String> {
    // Continuity validates this ordering before replay. Keep fill phases at
    // the same clock even when selecting the retained predecessor.
    let end = input
        .budget_observations
        .partition_point(|f| (f.timestamp, f.order) <= (timestamp, order));
    ScopeBudget::from(input).resolve(input.budget_observations[..end].last(), reasons)
}

pub fn evaluate(input: Input) -> Result<Output, String> {
    continuity::one_shot(input)
}

#[pyfunction]
pub fn hsl_v9_evaluate(input_json: &str) -> PyResult<String> {
    let input =
        serde_json::from_str(input_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let output = evaluate(input).map_err(PyValueError::new_err)?;
    serde_json::to_string(&output).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
pub fn hsl_v9_evaluate_grids(
    input_json: &str,
    grids: Vec<PyRef<'_, crate::hsl_prices::HslPriceGrid>>,
) -> PyResult<String> {
    let mut input: Input =
        serde_json::from_str(input_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if grids.len() != input.snapshot.pairs.len() {
        return Err(PyValueError::new_err("v9 price grid count mismatch"));
    }
    for (pair, grid) in input.snapshot.pairs.iter_mut().zip(grids) {
        if grid.start != input.snapshot.start
            || grid.end != input.snapshot.now
            || pair.prices_at != grid.end
            || !pair.prices.is_empty()
        {
            return Err(PyValueError::new_err("v9 price grid observation mismatch"));
        }
        pair.prices = grid.prices.clone();
    }
    let output = evaluate(input).map_err(PyValueError::new_err)?;
    serde_json::to_string(&output).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RealizedFill {
    identity: String,
    timestamp: i64,
    net: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RealizedInput {
    memory_ema_span_minutes: f64,
    start: i64,
    now: i64,
    known_origin: bool,
    fills: Vec<RealizedFill>,
}

/// A validated canonical prefix, frozen at the final fill, never at a query.
/// A late fill can precede the previous query clock without requiring an inverse EMA.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct RealizedMemoryReplay {
    memory: hsl_decay::RealizedMemory,
    identities: std::collections::HashSet<String>,
    last_fill: Option<i64>,
    same_time: bool,
    start: i64,
    span: f64,
    known_origin: bool,
}

impl RealizedMemoryReplay {
    fn build(input: RealizedInput) -> Result<Self, String> {
        let mut replay = Self {
            memory: hsl_decay::RealizedMemory::new(input.memory_ema_span_minutes, input.start)?,
            identities: std::collections::HashSet::with_capacity(input.fills.len()),
            last_fill: None,
            same_time: false,
            start: input.start,
            span: input.memory_ema_span_minutes,
            known_origin: input.known_origin,
        };
        replay.consume(input.fills, input.now)?;
        Ok(replay)
    }

    fn consume(&mut self, fills: Vec<RealizedFill>, now: i64) -> Result<(), String> {
        if self.last_fill.unwrap_or(self.start) > now {
            return Err("invalid v9 realized-memory interval".into());
        }
        for fill in fills {
            if fill.timestamp < self.last_fill.unwrap_or(self.start)
                || fill.timestamp > now
                || fill.identity.is_empty()
                || !self.identities.insert(fill.identity)
                || !fill.net.is_finite()
            {
                return Err("unordered, duplicate, nonfinite or future v9 realized fill".into());
            }
            self.same_time |= self.last_fill == Some(fill.timestamp);
            self.memory.fill(fill.timestamp, fill.net)?;
            self.last_fill = Some(fill.timestamp);
        }
        Ok(())
    }

    fn output(&self, now: i64) -> Result<String, String> {
        let policy = Policy::new(self.span, 1.0, 1.0, 0)?;
        let mut memory = self.memory.clone();
        memory.advance_to(now)?;
        let minutes = now.div_euclid(60_000) - self.start.div_euclid(60_000);
        // Diagnostic attenuation only, not the state-update arithmetic graph.
        let attenuation = (policy.slow_beta as f64).powf(minutes as f64);
        Ok(serde_json::json!({
            "drawdown": memory.drawdown(), "start": self.start, "now": now,
            "span_minutes": self.span,
            "fills": self.identities.len(), "unknown_prefix": !self.known_origin,
            "initial_drawdown": 0.0,
            "initialization": if self.known_origin { "known_zero_origin" } else { "unknown_prefix_zero" },
            "prefix_attenuation": attenuation, "same_time_order_from_canonical_manager": self.same_time,
        }).to_string())
    }
}

#[pymethods]
impl RealizedMemoryReplay {
    #[new]
    fn new(input_json: &str) -> PyResult<Self> {
        let input: RealizedInput =
            serde_json::from_str(input_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::build(input).map_err(PyValueError::new_err)
    }

    /// Return None when canonicalization must consider the complete cohort or
    /// compare repeated evidence across the prefix boundary.
    fn extend_later(&self, fills_json: &str, now: i64) -> PyResult<Option<Self>> {
        let fills: Vec<RealizedFill> =
            serde_json::from_str(fills_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if fills.iter().any(|fill| {
            self.last_fill.is_some_and(|last| fill.timestamp <= last)
                || self.identities.contains(&fill.identity)
        }) {
            return Ok(None);
        }
        let mut next = self.clone();
        next.consume(fills, now).map_err(PyValueError::new_err)?;
        Ok(Some(next))
    }

    fn at(&self, now: i64) -> PyResult<String> {
        self.output(now).map_err(PyValueError::new_err)
    }
}

/// Evaluate a single continuous realized-loss filter over canonical ordered facts.
/// Same-time cashflows remain individual events, never a netted cohort.
#[pyfunction]
pub fn realized_memory_v9(input_json: &str) -> PyResult<String> {
    let input: RealizedInput =
        serde_json::from_str(input_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let now = input.now;
    RealizedMemoryReplay::build(input)
        .map_err(PyValueError::new_err)?
        .at(now)
}

#[pyfunction]
pub fn calc_auto_unstuck_allowance_v9(
    balance: f64,
    loss_allowance_fraction: f64,
    twel: f64,
    drawdown: f64,
) -> PyResult<f64> {
    hsl_decay::allowance_for(balance, loss_allowance_fraction, twel, drawdown).map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn fixture() -> Value {
        json!({
            "snapshot": { "now":120000,"start":0,"balance":500.0,
                "balance_at":120000,"config_at":120000,"max_current_age_ms":1,
                "mode":"coin","pside":"long","symbol":"A",
                "global_fill_sequence":true,"fills_before_same_time_price":false,
                "pairs":[{"symbol":"A","position":{"size":0.0,"basis":0.0,
                    "mark":90.0,"multiplier":1.0,"inverse":false,"pside":"long"},
                    "position_at":120000,"mark_at":120000,"prices_at":120000,
                    "fills_started_at":120000,"fills_at":120000,"revisions":[0,0,0,0],
                    "prices":{"0":100.0,"60000":90.0,"120000":90.0},
                    "fills":[{"identity":"entry","timestamp":1,"delta":1.0,"price":100.0,
                        "realized":0.0,"fee":0.0,"sequence":0,"revision":0},
                        {"identity":"manual-close","timestamp":60001,"delta":-1.0,"price":90.0,
                        "realized":-10.0,"fee":1.0,"sequence":1,"revision":0}]}]},
            "slots":1,"scale_budget_with_excess_allowance":false,"exposure_budget":null,
            "memory_ema_span_minutes":3.0,"drawdown_fraction_ema_span_minutes":1.0,"drawdown_threshold_fraction":0.095,"cooldown_ms":120000,
            "budget_observations":[
                {"timestamp":0,"order":-1,"balance":100.0,"slots":1,"scale_budget_with_excess_allowance":false,"exposure_budget":null,"estimated":false},
                {"timestamp":1,"order":0,"balance":100.0,"slots":1,"scale_budget_with_excess_allowance":false,"exposure_budget":null,"estimated":false},
                {"timestamp":60001,"order":0,"balance":91.0,"slots":1,"scale_budget_with_excess_allowance":false,"exposure_budget":null,"estimated":false},
                {"timestamp":120000,"order":9223372036854775807i64,"balance":500.0,"slots":1,"scale_budget_with_excess_allowance":false,"exposure_budget":null,"estimated":false}]
        })
    }

    #[test]
    fn final_rebate_green_keeps_pre_red_cooldown_and_event_budget_after_deposit() {
        let output = evaluate(serde_json::from_value(fixture()).unwrap()).unwrap();
        let risk = output.risk.unwrap();
        assert_eq!(risk.action, Action::Halted);
        assert!(!risk.red);
        assert_eq!(risk.cooldown_until, Some(180001));
        assert_eq!(risk.drawdown_memory_usd, 9.0);
        assert!(risk.signal_raw_fraction < 0.095);
        let decision = output.decision.unwrap();
        assert_eq!(decision.flat_at, Some(60001));
        assert_eq!(decision.red_at, Some(60000));
        assert!(!output.reasons.contains("historical_budget_estimate"));
    }

    #[test]
    fn repeated_reconstruction_and_new_current_budget_do_not_reclassify_terminal() {
        let first = evaluate(serde_json::from_value(fixture()).unwrap()).unwrap();
        let mut changed = fixture();
        changed["snapshot"]["balance"] = json!(1000.0);
        changed["budget_observations"][3]["balance"] = json!(1000.0);
        let next = evaluate(serde_json::from_value(changed).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(first.decision).unwrap(),
            serde_json::to_value(next.decision).unwrap()
        );
    }

    #[test]
    fn old_restart_selector_and_ambiguous_budget_order_are_rejected() {
        let mut old = fixture();
        old["restart"] = json!("never");
        assert!(serde_json::from_value::<Input>(old).is_err());
        let mut bad = fixture();
        bad["budget_observations"][2] = bad["budget_observations"][1].clone();
        assert!(evaluate(serde_json::from_value(bad).unwrap()).is_err());
    }

    #[test]
    fn no_candle_or_fill_history_still_assesses_known_current_exposure() {
        let mut value = fixture();
        let pair = &mut value["snapshot"]["pairs"][0];
        pair["fills"] = json!([]);
        pair["prices"] = json!({});
        pair["position"]["size"] = json!(10.0);
        pair["position"]["basis"] = json!(100.0);
        value["drawdown_fraction_ema_span_minutes"] = json!(1000000.0);
        let output = evaluate(serde_json::from_value(value).unwrap()).unwrap();
        assert_eq!(output.decision.unwrap().action, Action::Panic);
        let risk = output.risk.unwrap();
        assert_eq!(risk.drawdown_memory_usd, 100.0);
        assert_eq!(risk.signal_raw_fraction, risk.signal_ema_fraction);
        assert!(output.reasons.contains("unknown_prefix_current_basis_seed"));
    }

    #[test]
    fn guessed_historical_basis_cannot_hide_observed_loss_with_new_fast_warmup() {
        let mut value = fixture();
        let pair = &mut value["snapshot"]["pairs"][0];
        pair["prices"] = json!({});
        pair["position"]["size"] = json!(10.0);
        pair["position"]["basis"] = json!(100.0);
        pair["fills"] = json!([{"identity":"damaged-quantity","timestamp":60000,
            "delta":null,"price":90.0,"realized":-200.0,"fee":-1.0,
            "sequence":0,"revision":0}]);
        value["drawdown_fraction_ema_span_minutes"] = json!(1000000.0);
        let output = evaluate(serde_json::from_value(value).unwrap()).unwrap();
        let risk = output.risk.unwrap();
        assert_eq!(risk.action, Action::Panic);
        assert!(risk.signal_ema_fraction > 0.19);
        // Seed loss100 is repaid by the estimated historical UPNL transition;
        // known netloss201 then one decay and current UPNL loss100 are separate.
        assert_eq!(risk.drawdown_memory_usd, 200.5);
        assert_eq!(risk.signal_raw_fraction, (200.5_f32 / 600.5_f32) as f64);
    }

    #[test]
    fn realized_checkpoint_stays_at_the_last_fill_across_clock_changes() {
        let input = json!({"start":0,"now":240000,"known_origin":true,
            "memory_ema_span_minutes":3.0,
            "fills":[{"identity":"loss","timestamp":1000,"net":-20.0}]});
        let prefix = RealizedMemoryReplay::new(&input.to_string()).unwrap();
        let at = |r: &RealizedMemoryReplay, now| -> Value {
            serde_json::from_str(&r.at(now).unwrap()).unwrap()
        };
        assert_eq!(at(&prefix, 240000)["drawdown"], json!(1.25));
        assert_eq!(at(&prefix, 60000)["drawdown"], json!(10.0));
        assert!(prefix.at(999).is_err());
        let next = prefix
            .extend_later(
                r#"[{"identity":"gain","timestamp":60000,"net":7},
                    {"identity":"fee","timestamp":60000,"net":-1}]"#,
                240000,
            )
            .unwrap()
            .unwrap();
        assert_eq!(at(&next, 240000)["drawdown"], json!(0.5));
        assert_eq!(at(&next, 240000)["fills"], json!(3));
        assert_eq!(at(&next, 240000)["same_time_order_from_canonical_manager"], json!(true));
        assert_eq!(at(&prefix, 240000)["drawdown"], json!(1.25));
        for tail in [
            r#"[{"identity":"late","timestamp":1000,"net":1}]"#,
            r#"[{"identity":"backfill","timestamp":999,"net":1}]"#,
            r#"[{"identity":"loss","timestamp":2000,"net":1}]"#,
        ] {
            assert!(prefix.extend_later(tail, 240000).unwrap().is_none());
        }
        for tail in [
            r#"[{"identity":"future","timestamp":240001,"net":1}]"#,
            r#"[{"identity":"a","timestamp":2000,"net":1},{"identity":"a","timestamp":3000,"net":1}]"#,
            r#"[{"identity":"a","timestamp":3000,"net":1},{"identity":"b","timestamp":2000,"net":1}]"#,
            r#"[{"identity":"a","timestamp":3000,"net":1e100}]"#,
        ] {
            assert!(prefix.extend_later(tail, 240000).is_err());
            assert_eq!(at(&prefix, 240000)["drawdown"], json!(1.25));
        }
    }

    #[test]
    fn realized_memory_clips_each_ordered_fill_and_queries_do_not_net_cohorts() {
        let input = json!({"memory_ema_span_minutes":3,"start":0,"now":60000,"known_origin":true,
            "fills":[{"identity":"profit","timestamp":0,"net":10},
                     {"identity":"loss","timestamp":0,"net":-15}]})
        .to_string();
        let output: Value = serde_json::from_str(&realized_memory_v9(&input).unwrap()).unwrap();
        assert_eq!(output["drawdown"], json!(7.5));
        assert_eq!(output["unknown_prefix"], json!(false));
        assert_eq!(output["initialization"], json!("known_zero_origin"));
        assert_eq!(output["initial_drawdown"], json!(0.0));
    }

    #[test]
    fn realized_memory_unknown_prefix_declares_initializer_without_claiming_tail_recovery() {
        let suffix = json!({"memory_ema_span_minutes":3,"start":60000,"now":120000,
            "known_origin":false,"fills":[]})
        .to_string();
        let result: Value = serde_json::from_str(&realized_memory_v9(&suffix).unwrap()).unwrap();
        assert_eq!(result["drawdown"], json!(0.0));
        assert_eq!(result["unknown_prefix"], json!(true));
        assert_eq!(result["initialization"], json!("unknown_prefix_zero"));
        assert_eq!(result["initial_drawdown"], json!(0.0));
        assert_eq!(result["prefix_attenuation"], json!(0.5));

        // The same empty suffix with an actual preceding loss has nonzero
        // memory. Attenuation alone cannot bound unknown economic loss.
        let complete = json!({"memory_ema_span_minutes":3,"start":0,"now":120000,
        "known_origin":true,"fills":[
            {"identity":"prior-loss","timestamp":0,"net":-40.0}
        ]})
        .to_string();
        let exact: Value = serde_json::from_str(&realized_memory_v9(&complete).unwrap()).unwrap();
        assert_eq!(exact["drawdown"], json!(10.0));
    }

    #[test]
    fn shared_realized_memory_replays_each_observed_fill_once() {
        let mut input = json!({"start":0,"now":120000,"known_origin":true,
            "memory_ema_span_minutes":3.0,
            "fills":[{"identity":"entry_fee","timestamp":0,"net":-2},
                     {"identity":"long_loss","timestamp":0,"net":-38},
                     {"identity":"short_profit","timestamp":60000,"net":10},
                     {"identity":"maker_rebate","timestamp":60000,"net":1},
                     {"identity":"panic_loss","timestamp":120000,"net":-5}]});
        let output = realized_memory_v9(&input.to_string()).unwrap();
        let observation: Value = serde_json::from_str(&output).unwrap();
        assert_eq!(observation["drawdown"], json!(9.5));
        assert_eq!(observation["fills"], json!(5));
        assert_eq!(realized_memory_v9(&input.to_string()).unwrap(), output);

        input["fills"][1]["identity"] = json!("entry_fee");
        assert!(realized_memory_v9(&input.to_string()).is_err());
    }
}
