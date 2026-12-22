#[path = "backtest_core_metrics.rs"]
mod core_metric_observer;
pub(crate) use core_metric_observer::CoreMetricsSetupError;
#[path = "backtest_hsl_report.rs"]
mod hsl_report;
#[path = "backtest_hsl_runtime.rs"]
pub(crate) mod hsl_runtime;
/// Deterministic partial-execution venue. Compiled for tests only, so no
/// production, optimizer or GPU caller can select or mislabel such a run.
#[cfg(test)]
#[path = "backtest_scripted_execution.rs"]
mod scripted_execution;

use crate::constants::{CLOSE, HIGH, LONG, LOW, SHORT, VOLUME};
use crate::entries::{
    calc_min_entry_qty, effective_we_excess_allowance_fraction,
    wallet_exposure_limit_ratio_with_allowance_from_base,
};
use crate::orchestrator;
use crate::orchestrator::{
    EmaBundle as OrchestratorEmaBundle, EmaTimeframeBundle as OrchestratorEmaTimeframeBundle,
    EntryPeekHints, ForagerHysteresisState,
};
use crate::strategies::{
    parse_strategy_params, strategy_price_ema_spans_minutes, strategy_log_range_ema_span_1h_candles,
    strategy_has_trailing, strategy_initial_qty_fraction, strategy_needs_log_range_1h,
    strategy_needs_log_range_1m, strategy_log_range_ema_span_minutes, StrategyParams,
};
use crate::trailing::{reset_trailing_bundle, update_trailing_bundle_with_candle};
use crate::types::{
    BacktestParams, Balance, BotParams, BotParamsPair, Equities, ExchangeParams, Fill,
    Order, OrderBook, OrderType, Position, RuntimeBudgetState, RuntimeBudgetStatePair,
    StrategyParamsPairValue, TrailingPriceBundle,
};
use crate::utils::{
    calc_new_psize_pprice, calc_pnl_long, calc_pnl_short, calc_wallet_exposure, hysteresis,
    qty_to_cost, round_, round_dn, round_up,
};
use serde::Serialize;
use std::collections::HashSet;

// Orchestrator-only: legacy backtest order-generation path removed in this branch.
const DEBUG_DUMP_ORDERS: bool = false;
const DEBUG_TRACE_BALANCE: bool = false;
// Runtime profiler for the orchestrator path. Enable by setting env var `PASSIVBOT_ORCH_PROFILE=1`.
const ORCH_PROFILE_ENV: &str = "PASSIVBOT_ORCH_PROFILE";
// Limit debug snapshots to a narrow window in the backtest.
const DEBUG_MAX_STEPS: usize = 0;
// Optional extra window to capture debug orders beyond DEBUG_MAX_STEPS (inclusive bounds).
// Set to None to disable.
const DEBUG_EXTRA_WINDOW: Option<(usize, usize)> = None;
// Optional coin filter for debug dumps (by coin name, e.g. Some("LINK")); None dumps all coins.
const DEBUG_COIN_FILTER: Option<&str> = None;
// Optional window for balance trace debug (inclusive bounds). Set to None to disable.
const DEBUG_TRACE_WINDOW: Option<(usize, usize)> = None;
// Optional coin filter for balance trace debug (by coin name, e.g. Some("SOL")); None dumps all.
const DEBUG_TRACE_COIN_FILTER: Option<&str> = None;
/// Bars between cancellation polls in `Backtest::run_with_interrupt`. A poll is
/// a cheap flag check; this keeps Ctrl-C responsive even when bars are slow.
pub const INTERRUPT_CHECK_BARS: usize = 1024;
/// Error returned when the interrupt callback stops a run before completion.
pub const BACKTEST_INTERRUPTED: &str = "backtest interrupted";

/// An all-NaN benchmark means unavailable BTC denomination for a USD-only wallet.
/// Partial/nonpositive prices are never an acceptable conversion series.
pub(crate) fn validate_btc_prices(prices: ArrayView1<'_, f64>, collateral: f64) -> Result<(), String> {
    if !prices.is_empty() && prices.iter().all(|p| p.is_finite() && *p > 0.0) {
        return Ok(());
    }
    if collateral <= 0.0 && !prices.is_empty() && prices.iter().all(|p| p.is_nan()) {
        return Ok(());
    }
    Err("BTC/USD prices must be finite and positive; only USD-only wallets may omit the entire benchmark (all NaN)".into())
}

use ndarray::{ArrayView1, ArrayView3};
use serde_json;
use std::fs::{create_dir_all, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

fn calc_effective_min_cost(price: f64, exchange: &ExchangeParams) -> f64 {
    qty_to_cost(calc_min_entry_qty(price, exchange), price, exchange.c_mult)
}

#[derive(Clone, Default, Copy, Debug)]
pub struct EmaAlphas {
    pub long: Alphas,
    pub short: Alphas,
    pub unstuck_long: Alphas,
    pub unstuck_short: Alphas,
    pub vol_alpha_long: f64,
    pub vol_alpha_short: f64,
    pub log_range_alpha_long: f64,
    pub log_range_alpha_short: f64,
    pub log_range_ema_1m_alpha_long: f64,
    pub log_range_ema_1m_alpha_short: f64,
    pub log_range_ema_1h_alpha_long: f64,
    pub log_range_ema_1h_alpha_short: f64,
}

#[derive(Clone, Default, Copy, Debug)]
pub struct Alphas {
    pub alphas: [f64; 3],
}

#[derive(Debug)]
pub struct EMAs {
    pub unstuck_long: [f64; 3],
    pub unstuck_long_num: [f64; 3],
    pub unstuck_long_den: [f64; 3],
    pub unstuck_short: [f64; 3],
    pub unstuck_short_num: [f64; 3],
    pub unstuck_short_den: [f64; 3],
    pub long: [f64; 3],
    pub long_num: [f64; 3],
    pub long_den: [f64; 3],
    pub short: [f64; 3],
    pub short_num: [f64; 3],
    pub short_den: [f64; 3],
    pub vol_long: f64,
    pub vol_long_num: f64,
    pub vol_long_den: f64,
    pub vol_short: f64,
    pub vol_short_num: f64,
    pub vol_short_den: f64,
    pub log_range_long: f64,
    pub log_range_long_num: f64,
    pub log_range_long_den: f64,
    pub log_range_short: f64,
    pub log_range_short_num: f64,
    pub log_range_short_den: f64,
    pub log_range_ema_1m_long: f64,
    pub log_range_ema_1m_long_num: f64,
    pub log_range_ema_1m_long_den: f64,
    pub log_range_ema_1m_short: f64,
    pub log_range_ema_1m_short_num: f64,
    pub log_range_ema_1m_short_den: f64,
    pub log_range_ema_1h_long: f64,
    pub log_range_ema_1h_long_num: f64,
    pub log_range_ema_1h_long_den: f64,
    pub log_range_ema_1h_short: f64,
    pub log_range_ema_1h_short_num: f64,
    pub log_range_ema_1h_short_den: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct HourBucket {
    pub high: f64,
    pub low: f64,
}

impl Default for HourBucket {
    fn default() -> Self {
        HourBucket {
            high: 0.0,
            low: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EffectiveNPositions {
    pub long: usize,
    pub short: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct StrategyParamsPair {
    long: StrategyParams,
    short: StrategyParams,
}

#[derive(Debug, Clone, Copy)]
struct MaintainedEmas {
    volume: [bool; 2],
    forager_log_range: [bool; 2],
    strategy_log_range_m1: [bool; 2],
    strategy_log_range_h1: [bool; 2],
}

#[derive(Debug, Clone, Copy)]
struct OrchestratorEmaSlots {
    volume: [Option<usize>; 2],
    forager_log_range: [Option<usize>; 2],
    strategy_log_range_m1: [Option<usize>; 2],
}

fn make_orchestrator_ema_slots(
    strategies: &StrategyParamsPair,
    maintained: MaintainedEmas,
) -> OrchestratorEmaSlots {
    fn next_slot(next: &mut usize, maintained: bool) -> Option<usize> {
        if !maintained {
            return None;
        }
        let slot = *next;
        *next += 1;
        Some(slot)
    }

    // Span lookup returns the first match. An idle accumulator could shadow a
    // maintained EMA after their initially equal bootstrap values diverge.
    let mut next_volume = 0;
    let mut next_log_range = 0;
    OrchestratorEmaSlots {
        volume: maintained
            .volume
            .map(|needed| next_slot(&mut next_volume, needed)),
        forager_log_range: maintained
            .forager_log_range
            .map(|needed| next_slot(&mut next_log_range, needed)),
        strategy_log_range_m1: [LONG, SHORT].map(|side| {
            let strategy = [&strategies.long, &strategies.short][side];
            let has_span =
                strategy_log_range_ema_span_minutes(strategy).is_some_and(|span| span > 0.0);
            next_slot(
                &mut next_log_range,
                maintained.strategy_log_range_m1[side] && has_span,
            )
        }),
    }
}

fn update_ema_slot(values: &mut [(f64, f64)], slot: Option<usize>, value: f64) {
    if let Some(slot) = slot {
        values[slot].1 = value;
    }
}

fn refresh_orchestrator_hourly_log_ranges(
    values: &mut Vec<(f64, f64)>,
    strategies: &StrategyParamsPair,
    emas: &EMAs,
    maintained: [bool; 2],
) {
    // An idle EMA or an EMA without an observed hour cannot satisfy a lookup.
    // Rebuild the vector because either side can gain an observation later.
    values.clear();
    for (strategy, value, denominator, maintained) in [
        (
            &strategies.long,
            emas.log_range_ema_1h_long,
            emas.log_range_ema_1h_long_den,
            maintained[LONG],
        ),
        (
            &strategies.short,
            emas.log_range_ema_1h_short,
            emas.log_range_ema_1h_short_den,
            maintained[SHORT],
        ),
    ] {
        if !maintained {
            continue;
        }
        if let Some(span) = strategy_log_range_ema_span_1h_candles(strategy) {
            if span > 0.0 && denominator > 0.0 && value.is_finite() {
                values.push((span, value));
            }
        }
    }
}

#[inline(always)]
fn update_adjusted_ema(value: f64, alpha: f64, numerator: &mut f64, denominator: &mut f64) -> f64 {
    if !value.is_finite() {
        return if *denominator > 0.0 {
            *numerator / *denominator
        } else {
            value
        };
    }
    if alpha <= 0.0 || !alpha.is_finite() {
        return if *denominator > 0.0 {
            *numerator / *denominator
        } else {
            value
        };
    }
    if *denominator <= 0.0 {
        *numerator = value;
        *denominator = 1.0;
        return value;
    }
    let one_minus_alpha = 1.0 - alpha;
    let new_num = alpha * value + one_minus_alpha * *numerator;
    let new_den = alpha + one_minus_alpha * *denominator;
    if !new_den.is_finite() || new_den <= f64::MIN_POSITIVE {
        *numerator = alpha * value;
        *denominator = alpha;
        return value;
    }
    *numerator = new_num;
    *denominator = new_den;
    new_num / new_den
}

#[derive(Debug)]
pub struct OpenOrders {
    pub long: Vec<OpenOrderBundle>,
    pub short: Vec<OpenOrderBundle>,
}

#[derive(Debug, Default)]
pub struct OpenOrderBundle {
    pub entries: Vec<BacktestOrder>,
    pub closes: Vec<BacktestOrder>,
}

#[derive(Debug, Clone)]
pub struct BacktestOrder {
    pub order: Order,
    pub execution_type: orchestrator::ExecutionType,
    pub(crate) hsl_origin: Option<hsl_report::ExecutionOrigin>,
}

#[derive(Default, Debug)]
pub struct TrailingPrices {
    pub long: Vec<TrailingPriceBundle>,
    pub short: Vec<TrailingPriceBundle>,
}

#[derive(Debug)]
pub struct Positions {
    pub long: Vec<Position>,
    pub short: Vec<Position>,
}

impl OpenOrders {
    fn new(n_coins: usize) -> Self {
        Self {
            long: (0..n_coins).map(|_| OpenOrderBundle::default()).collect(),
            short: (0..n_coins).map(|_| OpenOrderBundle::default()).collect(),
        }
    }

    fn clear_all(&mut self) {
        for bundle in self.long.iter_mut() {
            bundle.entries.clear();
            bundle.closes.clear();
        }
        for bundle in self.short.iter_mut() {
            bundle.entries.clear();
            bundle.closes.clear();
        }
    }
}

impl TrailingPrices {
    fn new(n_coins: usize) -> Self {
        Self {
            long: vec![TrailingPriceBundle::default(); n_coins],
            short: vec![TrailingPriceBundle::default(); n_coins],
        }
    }
}

impl Positions {
    fn new(n_coins: usize) -> Self {
        Self {
            long: vec![Position::default(); n_coins],
            short: vec![Position::default(); n_coins],
        }
    }
}

pub struct TrailingEnabled {
    long: bool,
    short: bool,
}

#[derive(Debug)]
pub struct TradingEnabled {
    long: bool,
    short: bool,
}

#[derive(Debug, Clone, Copy)]
struct OrderFillExecution {
    /// Forced delisting is a bar-close event; ordinary fills precede that close.
    at_bar_close: bool,
    price: f64,
    fee_fraction: f64,
    liquidity: &'static str,
    hsl_origin: Option<hsl_report::ExecutionOrigin>,
}

// RollingSum (SMA) removed — volume & log range are now tracked via EMAs in `EMAs`.

#[cfg(test)]
pub type Backtest<'a> = BacktestEngine<'a, false>;

pub struct BacktestEngine<'a, const ORGANILLO: bool> {
    pub eligibility: Option<ndarray::ArrayView2<'a, u8>>,
    pub eligibility_rows: Option<ArrayView1<'a, i32>>,
    hlcvs: ArrayView3<'a, f64>,
    btc_usd_prices: ArrayView1<'a, f64>, // Change to ArrayView1 (1D view)
    active_coin_indices: Vec<usize>,
    interval_ms: u64,
    bot_params_master: BotParamsPair,
    bot_params: Vec<BotParamsPair>,
    bot_params_original: Vec<BotParamsPair>,
    strategy_params: Vec<StrategyParamsPair>,
    strategy_kind: crate::strategies::StrategyKind,
    runtime_budget: Vec<RuntimeBudgetStatePair>,
    configured_n_positions: EffectiveNPositions,
    effective_n_positions: EffectiveNPositions,
    exchange_params_list: Vec<ExchangeParams>,
    backtest_params: BacktestParams,
    pub balance: Balance,
    n_coins: usize,
    ema_alphas: Vec<EmaAlphas>,
    emas: Vec<EMAs>,
    ordinary_ema_bootstrapped: Vec<bool>,
    rms_directionality: Vec<Vec<(f64, crate::rms_directionality::RollingRms)>>,
    rms_directionality_step: Option<usize>,
    orchestrator_ema_slots: Vec<OrchestratorEmaSlots>,
    maintained_emas: MaintainedEmas,
    coin_first_valid_idx: Vec<usize>,
    coin_last_valid_idx: Vec<usize>,
    coin_trade_start_idx: Vec<usize>,
    trade_activation_logged: Vec<bool>,
    // Wall-clock timestamp (ms) of the first candle; assumes 1m spacing
    first_timestamp_ms: u64,
    // Latest computed hourly boundary (aligned to whole hours)
    last_hour_boundary_ms: u64,
    // Latest 1h bucket per coin (overwritten each new hour)
    latest_hour: Vec<HourBucket>,
    warmup_bars: usize,
    current_step: usize,
    positions: Positions,
    open_orders: OpenOrders,
    trailing_prices: TrailingPrices,
    pnl_cumsum_running: f64,
    pnl_cumsum_max: f64,
    pnl_cumsum_running_net: f64,
    pnl_cumsum_running_net_pside: [f64; 2],
    fills: Vec<Fill>,
    trading_enabled: TradingEnabled,
    trailing_enabled: Vec<TrailingEnabled>,
    any_trailing_long: bool,
    any_trailing_short: bool,
    equities: Equities,
    last_valid_timestamps: Vec<Option<usize>>,
    did_fill_long: Vec<bool>,
    did_fill_short: Vec<bool>,
    last_increase_fill_timestamp_long: Vec<Option<u64>>,
    last_increase_fill_timestamp_short: Vec<Option<u64>>,
    // removed rolling_volume_sum & buffer — replaced by per-coin EMAs in `emas`
    equity_tracking_active: bool,
    debug_writer: Option<DebugOrderWriter>,
    debug_balance_writer: Option<DebugBalanceWriter>,
    orchestrator_input_cache: Option<orchestrator::OrchestratorInput>,
    orchestrator_workspace: orchestrator::OrchestratorWorkspace,
    orch_profile: Option<OrchProfile>,
    max_tradable_coins_seen: EffectiveNPositions,
    hsl_scopes: Vec<hsl_runtime::Scope>,
    hsl_scope_indices: Vec<[Option<usize>; 2]>,
    hsl_initialized: bool,
    hsl_marks: Vec<f64>,
    realized_loss_memory: crate::hsl_decay::RealizedMemory,
    realized_loss_memory_enabled: bool,
    pub(crate) strategy_input_unavailable_count: u64,
    hsl_report: hsl_report::Report,
    btc_collateral_initialized: bool,
    strategy_equity_series: Vec<f64>,
    liquidated: bool,
    core_request: Option<crate::core_metrics::MetricRequest>,
    core_observer: Option<crate::core_metrics::CoreMetrics>,
    core_window: Option<crate::core_metrics::EvaluationWindow>,
    core_half_life_days: f64,
    final_core_metrics: Option<crate::core_metrics::CoreMetricsResult>,
    core_side_start: [f64; 2],
    core_marks: Vec<f64>,
    last_fill_index: Option<usize>,
    last_raw_account_equity: Option<f64>,
    core_actual_end_timestamp_ms: Option<u64>,
    #[cfg(test)]
    scripted: Option<Box<scripted_execution::Venue>>,
}

#[derive(Debug, Serialize)]
struct DebugOrder {
    qty: f64,
    price: f64,
    order_type_id: u16,
    reduce_only: bool,
}

#[derive(Debug, Serialize)]
struct DebugOrderSnapshot {
    step: usize,
    side: &'static str,
    idx: usize,
    coin: String,
    stage: &'static str,
    pos_size: f64,
    pos_price: f64,
    close_price: f64,
    entries: Vec<DebugOrder>,
    closes: Vec<DebugOrder>,
}

struct DebugOrderWriter {
    writer: BufWriter<File>,
    has_entries: bool,
    closed: bool,
}

impl DebugOrderWriter {
    fn new_for_mode() -> Option<Self> {
        Self::new("debug_orders_orchestrator.json")
    }

    fn new(fname: &str) -> Option<Self> {
        let mut writer = BufWriter::new(File::create(fname).ok()?);
        writer.write_all(b"[").ok()?;
        Some(Self {
            writer,
            has_entries: false,
            closed: false,
        })
    }

    fn write_snapshot(&mut self, snapshot: &DebugOrderSnapshot) {
        if self.closed {
            return;
        }
        if self.has_entries {
            let _ = self.writer.write_all(b",");
        }
        if serde_json::to_writer(&mut self.writer, snapshot).is_ok() {
            let _ = self.writer.write_all(b"\n");
            self.has_entries = true;
        }
    }

    fn finish(&mut self) {
        if self.closed {
            return;
        }
        let _ = self.writer.write_all(b"]");
        let _ = self.writer.flush();
        self.closed = true;
    }
}

impl Drop for DebugOrderWriter {
    fn drop(&mut self) {
        self.finish();
    }
}

#[derive(Debug, Clone, Copy)]
struct BalanceSnapshot {
    usd_cash_wallet: f64,
    usd_total_balance: f64,
    usd_total_balance_rounded: f64,
    btc_cash_wallet: f64,
    btc_total_balance: f64,
}

#[derive(Debug, Serialize)]
struct DebugBalanceTraceRecord {
    step: usize,
    timestamp_ms: u64,
    coin: String,
    event: &'static str,
    order_type_id: u16,
    fill_qty: f64,
    fill_price: f64,
    pnl: f64,
    fee_paid: f64,
    btc_price: f64,
    usd_cash_wallet_before: f64,
    usd_cash_wallet_after: f64,
    usd_total_balance_before: f64,
    usd_total_balance_after: f64,
    usd_total_balance_rounded_before: f64,
    usd_total_balance_rounded_after: f64,
    btc_cash_wallet_before: f64,
    btc_cash_wallet_after: f64,
    btc_total_balance_before: f64,
    btc_total_balance_after: f64,
}

struct DebugBalanceWriter {
    writer: BufWriter<File>,
}

impl DebugBalanceWriter {
    fn new_for_mode() -> Option<Self> {
        Self::new("debug_balance_orchestrator.jsonl")
    }

    fn new(fname: &str) -> Option<Self> {
        Some(Self {
            writer: BufWriter::new(File::create(fname).ok()?),
        })
    }

    fn write_record(&mut self, record: &DebugBalanceTraceRecord) {
        if serde_json::to_writer(&mut self.writer, record).is_ok() {
            let _ = self.writer.write_all(b"\n");
        }
    }

    fn finish(&mut self) {
        let _ = self.writer.flush();
    }
}

impl Drop for DebugBalanceWriter {
    fn drop(&mut self) {
        self.finish();
    }
}

#[derive(Debug, Default, Serialize)]
struct OrchProfile {
    mode: &'static str,
    steps: u64,
    total_ns: u64,
    clear_orders_ns: u64,
    peek_hints_ns: u64,
    input_update_ns: u64,
    compute_ns: u64,
    distribute_ns: u64,
    sort_bundles_ns: u64,
}

impl OrchProfile {
    #[inline]
    fn add_ns(field: &mut u64, elapsed: std::time::Duration) {
        *field = field.saturating_add(elapsed.as_nanos() as u64);
    }

    fn write_to_path<P: AsRef<Path>>(&self, path: P) {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if create_dir_all(parent).is_err() {
                return;
            }
        }
        if let Ok(file) = File::create(path) {
            let mut w = BufWriter::new(file);
            let _ = serde_json::to_writer_pretty(&mut w, self);
            let _ = w.flush();
        }
    }

    fn write_to_file(&self) {
        self.write_to_path("measurements/orch_profile_orchestrator.json");
    }
}

fn configured_wallet_exposure_limit_ratio(params: &BotParams) -> f64 {
    if params.wallet_exposure_limit_ratio > 0.0 {
        params.wallet_exposure_limit_ratio
    } else if params.n_positions > 0 {
        params.total_wallet_exposure_limit_ratio / params.n_positions as f64
    } else {
        0.0
    }
}

fn make_runtime_budget_state(
    params: &BotParams,
    effective_n_positions: usize,
) -> RuntimeBudgetState {
    let configured_wallet_exposure_limit_ratio = configured_wallet_exposure_limit_ratio(params);
    RuntimeBudgetState {
        configured_wallet_exposure_limit_ratio,
        effective_wallet_exposure_limit_ratio: configured_wallet_exposure_limit_ratio,
        configured_n_positions: params.n_positions,
        effective_n_positions,
    }
}

fn parse_strategy_params_pair(
    strategy_kind: crate::strategies::StrategyKind,
    raw: &StrategyParamsPairValue,
    bot_params: &BotParamsPair,
) -> Result<StrategyParamsPair, String> {
    use crate::strategies::StrategySide;

    let parse_side = |side| {
        let (value, bot) = match side {
            StrategySide::Long => (&raw.long, &bot_params.long),
            StrategySide::Short => (&raw.short, &bot_params.short),
        };
        let params = parse_strategy_params(strategy_kind, side, Some(value), bot).map_err(|err| {
            // Serde reports the enum variants without the field name.
            match value.pointer("/entry/ema_gate_mode") {
                Some(mode) => format!("{err} (entry.ema_gate_mode={mode})"),
                None => err,
            }
        })?;
        // Both sides are bootstrapped and published, even when entries are disabled.
        let (a, b) = strategy_price_ema_spans_minutes(&params);
        for (index, span) in [a, b].into_iter().enumerate() {
            if !span.is_finite() || span <= 0.0 {
                return Err(format!(
                    "ema_span_{index}_minutes must be finite and positive, got {span}"
                ));
            }
        }
        let middle = (a * b).sqrt();
        if !middle.is_finite() || middle <= 0.0 {
            return Err(
                "geometric mean of ema_span_0_minutes and ema_span_1_minutes must be finite and positive"
                    .to_string(),
            );
        }
        Ok(params)
    };
    Ok(StrategyParamsPair {
        long: parse_side(StrategySide::Long).map_err(|err| format!("long: {err}"))?,
        short: parse_side(StrategySide::Short).map_err(|err| format!("short: {err}"))?,
    })
}

fn price_spans(strategy: &StrategyParams) -> [f64; 3] {
    let (a, b) = strategy_price_ema_spans_minutes(strategy);
    let mut spans = [a, b, (a * b).sqrt()];
    spans.sort_by(f64::total_cmp);
    spans
}

#[cfg(test)]
fn test_trailing_martingale_params_value_from_flat(bot_params: &BotParams) -> serde_json::Value {
    // Flat unit-test fixtures leave unused strategy pairs at BotParams::default().
    // Give those fixtures an explicit one-minute band in their native test packet.
    let (ema_span_0_minutes, ema_span_1_minutes) = match (
        bot_params.ema_span_0_minutes,
        bot_params.ema_span_1_minutes,
    ) {
        (0.0, 0.0) => (1.0, 1.0),
        spans => spans,
    };
    crate::strategies::TrailingMartingaleParams {
        log_range_ema_span_1h_candles: bot_params.entry_log_range_ema_span_1h_candles,
        log_range_ema_span_minutes: bot_params.entry_log_range_ema_span_minutes,
        entry: crate::strategies::TrailingMartingaleEntryParams {
            ema_span_0_minutes,
            ema_span_1_minutes,
            reentry_qty_multiplier: bot_params.entry_grid_reentry_qty_multiplier,
            ema_gate_mode: crate::strategies::EmaGateMode::Initial,
            initial_ema_distance_fraction: bot_params.entry_initial_ema_distance_fraction,
            initial_qty_fraction: bot_params.entry_initial_qty_fraction,
            threshold_base: bot_params.entry_grid_threshold_base,
            threshold_exposure_ratio_slope: bot_params.entry_exposure_ratio_slope,
            threshold_log_range_1h_slope: bot_params.entry_log_range_1h_slope,
            threshold_log_range_1m_slope: bot_params.entry_log_range_1m_slope,
            retracement_base: bot_params.entry_trailing_retracement_base,
            retracement_exposure_ratio_slope: bot_params.entry_exposure_ratio_slope,
            retracement_log_range_1h_slope: bot_params.entry_log_range_1h_slope,
            retracement_log_range_1m_slope: bot_params.entry_log_range_1m_slope,
        },
        close: crate::strategies::TrailingMartingaleCloseParams {
            qty_fraction: bot_params.close_grid_qty_fraction,
            threshold_base: bot_params.close_trailing_threshold_base,
            threshold_log_range_1h_slope: bot_params.close_log_range_1h_slope,
            threshold_log_range_1m_slope: bot_params.close_log_range_1m_slope,
            retracement_base: bot_params.close_trailing_retracement_base,
            retracement_log_range_1h_slope: bot_params.close_log_range_1h_slope,
            retracement_log_range_1m_slope: bot_params.close_log_range_1m_slope,
            ..Default::default()
        },
    }
    .to_value()
}

#[cfg(test)]
fn test_strategy_params_pair_value_from_flat(
    bot_params: &BotParamsPair,
) -> StrategyParamsPairValue {
    StrategyParamsPairValue {
        long: test_trailing_martingale_params_value_from_flat(&bot_params.long),
        short: test_trailing_martingale_params_value_from_flat(&bot_params.short),
    }
}

impl<'a, const ORGANILLO: bool> BacktestEngine<'a, ORGANILLO> {
    #[inline]
    fn snapshot_balance(&self) -> BalanceSnapshot {
        BalanceSnapshot {
            usd_cash_wallet: self.balance.usd_cash_wallet,
            usd_total_balance: self.balance.usd_total_balance,
            usd_total_balance_rounded: self.balance.usd_total_balance_rounded,
            btc_cash_wallet: self.balance.btc_cash_wallet,
            btc_total_balance: self.balance.btc_total_balance,
        }
    }

    #[cfg(test)]
    fn unstuck_allowance_for_position(&self, idx: usize, side: usize) -> Result<f64, String> {
        let bp = self.bp(idx, side);
        if !bp.unstuck_enabled
            || bp.unstuck_loss_allowance_fraction <= 0.0
            || bp.total_wallet_exposure_limit_ratio <= 0.0
        {
            return Ok(0.0);
        }
        crate::hsl_decay::allowance_for(
            self.balance.usd_total_balance,
            bp.unstuck_loss_allowance_fraction,
            bp.total_wallet_exposure_limit_ratio,
            self.realized_loss_memory.drawdown(),
        )
    }

    fn record_balance_trace(
        &mut self,
        k: usize,
        idx: usize,
        event: &'static str,
        order: &Order,
        fill_qty: f64,
        fill_price: f64,
        pnl: f64,
        fee_paid: f64,
        btc_price: f64,
        before: BalanceSnapshot,
        after: BalanceSnapshot,
    ) {
        if !DEBUG_TRACE_BALANCE {
            return;
        }
        if DEBUG_TRACE_WINDOW
            .map(|(start, end)| k < start || k > end)
            .unwrap_or(false)
        {
            return;
        }

        let coin = self
            .backtest_params
            .coins
            .get(idx)
            .cloned()
            .unwrap_or_else(|| format!("idx_{idx}"));
        if let Some(want) = DEBUG_TRACE_COIN_FILTER {
            if coin != want {
                return;
            }
        }

        let Some(writer) = self.debug_balance_writer.as_mut() else {
            return;
        };

        let timestamp_ms = self.first_timestamp_ms + (k as u64) * self.interval_ms;
        let record = DebugBalanceTraceRecord {
            step: k,
            timestamp_ms,
            coin,
            event,
            order_type_id: order.order_type.id(),
            fill_qty,
            fill_price,
            pnl,
            fee_paid,
            btc_price,
            usd_cash_wallet_before: before.usd_cash_wallet,
            usd_cash_wallet_after: after.usd_cash_wallet,
            usd_total_balance_before: before.usd_total_balance,
            usd_total_balance_after: after.usd_total_balance,
            usd_total_balance_rounded_before: before.usd_total_balance_rounded,
            usd_total_balance_rounded_after: after.usd_total_balance_rounded,
            btc_cash_wallet_before: before.btc_cash_wallet,
            btc_cash_wallet_after: after.btc_cash_wallet,
            btc_total_balance_before: before.btc_total_balance,
            btc_total_balance_after: after.btc_total_balance,
        };
        writer.write_record(&record);
    }

    fn configured_mode(&self, idx: usize, pside: usize) -> Option<orchestrator::TradingMode> {
        let side = match pside {
            LONG => &self.bot_params[idx].long,
            SHORT => &self.bot_params[idx].short,
            _ => return None,
        };
        if !side.entry_eligible {
            Some(orchestrator::TradingMode::GracefulStop)
        } else if side.is_forced_active {
            Some(orchestrator::TradingMode::Normal)
        } else {
            None
        }
    }

    fn build_orchestrator_input_iter<I>(
        &mut self,
        k: usize,
        peek_hints: Option<EntryPeekHints>,
        forager_hysteresis: Option<ForagerHysteresisState>,
        indices: I,
    ) -> orchestrator::OrchestratorInput
    where
        I: IntoIterator<Item = usize>,
    {
        let balance = self.balance.usd_total_balance_rounded;
        let balance_raw = self.balance.usd_total_balance;

        let long_allowance = self.unstuck_allowance_diagnostic(LONG);
        let short_allowance = self.unstuck_allowance_diagnostic(SHORT);

        let symbols: Vec<orchestrator::SymbolInput> = indices
            .into_iter()
            .map(|idx| {
                let (start, end) = self.coin_valid_range(idx).unwrap_or((0, 0));
                let price_idx = k.clamp(start, end);
                let close_price = self.hlcvs_value(price_idx, idx, CLOSE).max(f64::EPSILON);

                let order_book = OrderBook {
                    bid: close_price,
                    ask: close_price,
                };
                let exchange = self.exchange_params_list[idx].clone();
                let effective_min_cost = calc_effective_min_cost(close_price, &exchange);

                let tradable = self.coin_is_tradeable_at(idx, k);
                let next_candle = if k + 1 < self.hlcvs.shape()[0] {
                    let tradable_next = self.coin_is_tradeable_at(idx, k + 1);
                    let (low, high) = if tradable_next {
                        (
                            self.hlcvs_value(k + 1, idx, LOW),
                            self.hlcvs_value(k + 1, idx, HIGH),
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    Some(orchestrator::NextCandle {
                        limit_order_fill_buffer_fraction: self
                            .backtest_params
                            .limit_order_fill_buffer_fraction,
                        low,
                        high,
                        tradable: tradable_next,
                    })
                } else {
                    None
                };
                let within_valid_range_now = self.coin_is_within_valid_range_at(idx, k);

                let pos_long = self.positions.long[idx];
                let pos_short = self.positions.short[idx];

                let mut mode_long: Option<orchestrator::TradingMode> =
                    self.configured_mode(idx, LONG);
                let mut mode_short: Option<orchestrator::TradingMode> =
                    self.configured_mode(idx, SHORT);

                if let Some(delist_timestamp) = self.last_valid_timestamps[idx] {
                    if k >= delist_timestamp {
                        if pos_long.size != 0.0 {
                            mode_long = Some(orchestrator::TradingMode::Panic);
                        }
                        if pos_short.size != 0.0 {
                            mode_short = Some(orchestrator::TradingMode::Panic);
                        }
                    }
                } else {
                    if !within_valid_range_now && pos_long.size != 0.0 {
                        mode_long = Some(orchestrator::TradingMode::Panic);
                    }
                    if !within_valid_range_now && pos_short.size != 0.0 {
                        mode_short = Some(orchestrator::TradingMode::Panic);
                    }
                }

                self.apply_organillo_modes(idx, k, &mut mode_long, &mut mode_short);
                {
                    if !self.coin_passes_min_effective_cost(idx, LONG) && pos_long.size == 0.0 {
                        mode_long = Some(orchestrator::TradingMode::GracefulStop);
                    }
                    if !self.coin_passes_min_effective_cost(idx, SHORT) && pos_short.size == 0.0 {
                        mode_short = Some(orchestrator::TradingMode::GracefulStop);
                    }
                }
                self.apply_hard_stop_mode_overrides(
                    idx,
                    &mut mode_long,
                    &mut mode_short,
                    pos_long,
                    pos_short,
                );

                let mut m1 = OrchestratorEmaTimeframeBundle::default();
                let mut h1 = OrchestratorEmaTimeframeBundle::default();

                {
                    let strategy = &self.strategy_params[idx].long;
                    let spans = price_spans(strategy);
                    for (span, value) in spans.into_iter().zip(self.emas[idx].long.into_iter()) {
                        m1.close.push((span, value));
                    }
                }
                {
                    let strategy = &self.strategy_params[idx].short;
                    let spans = price_spans(strategy);
                    for (span, value) in spans.into_iter().zip(self.emas[idx].short.into_iter()) {
                        m1.close.push((span, value));
                    }
                }

                for (bot, values) in [
                    (&self.bot_params[idx].long, self.emas[idx].unstuck_long),
                    (&self.bot_params[idx].short, self.emas[idx].unstuck_short),
                ] {
                    if bot.unstuck_enabled && bot.unstuck_ema_gating_enabled {
                        for (span, value) in unstuck_spans(bot).into_iter().zip(values) {
                            if !m1.close.iter().any(|(existing, _)| *existing == span) {
                                m1.close.push((span, value));
                            }
                        }
                    }
                }
                let vol_span_long = self.bot_params_master.long.forager_volume_ema_span_minutes as f64;
                let vol_span_short = self.bot_params_master.short.forager_volume_ema_span_minutes as f64;
                let lr_span_long = self.bot_params_master.long.forager_log_range_ema_span_minutes as f64;
                let lr_span_short =
                    self.bot_params_master.short.forager_log_range_ema_span_minutes as f64;

                debug_assert_eq!(
                    self.bot_params[idx].long.forager_volume_ema_span_minutes as f64, vol_span_long,
                    "coin {} long forager_volume_ema_span_minutes differs from master",
                    idx
                );
                debug_assert_eq!(
                    self.bot_params[idx].short.forager_volume_ema_span_minutes as f64, vol_span_short,
                    "coin {} short forager_volume_ema_span_minutes differs from master",
                    idx
                );
                debug_assert_eq!(
                    self.bot_params[idx].long.forager_log_range_ema_span_minutes as f64, lr_span_long,
                    "coin {} long forager_log_range_ema_span_minutes differs from master",
                    idx
                );
                debug_assert_eq!(
                    self.bot_params[idx].short.forager_log_range_ema_span_minutes as f64, lr_span_short,
                    "coin {} short forager_log_range_ema_span_minutes differs from master",
                    idx
                );

                m1.signed_rms_directionality = self.rms_directionality_at(idx, k);
                // Append in the same order as the slots used to refresh the cache.
                let slots = self.orchestrator_ema_slots[idx];
                let ema = &self.emas[idx];
                for (slot, entry) in slots.volume.into_iter().zip([
                    (vol_span_long, ema.vol_long),
                    (vol_span_short, ema.vol_short),
                ]) {
                    if slot.is_some() {
                        m1.volume.push(entry);
                    }
                }
                for (slot, entry) in slots.forager_log_range.into_iter().zip([
                    (lr_span_long, ema.log_range_long),
                    (lr_span_short, ema.log_range_short),
                ]) {
                    if slot.is_some() {
                        m1.log_range.push(entry);
                    }
                }
                for (slot, (strategy, value)) in slots.strategy_log_range_m1.into_iter().zip([
                    (&self.strategy_params[idx].long, ema.log_range_ema_1m_long),
                    (&self.strategy_params[idx].short, ema.log_range_ema_1m_short),
                ]) {
                    if slot.is_some() {
                        let span = strategy_log_range_ema_span_minutes(strategy)
                            .expect("published strategy log-range EMA has a span");
                        m1.log_range.push((span, value));
                    }
                }

                refresh_orchestrator_hourly_log_ranges(
                    &mut h1.log_range,
                    &self.strategy_params[idx],
                    ema,
                    self.maintained_emas.strategy_log_range_h1,
                );

                let emas = OrchestratorEmaBundle { m1, h1 };

                let trailing_long = self.trailing_prices.long[idx].clone();
                let trailing_short = self.trailing_prices.short[idx].clone();

                orchestrator::SymbolInput {
                    inception_timestamp_ms: self
                        .backtest_params
                        .inception_timestamps_ms
                        .get(idx)
                        .copied()
                        .flatten(),
                    symbol_idx: idx,
                    symbol: self.backtest_params.coins[idx].clone(),
                    order_book,
                    exchange,
                    tradable,
                    allow_missing_strategy_inputs: false,
                    rms_directionality_warmup_spans: self.rms_directionality_warmup_spans(idx, k),
                    rms_directionality_unavailable: Default::default(),
                    next_candle,
                    effective_min_cost,
                    emas,
                    forager_m1: None,
                    long: orchestrator::SymbolSideInput {
                        minimum_coin_age_days: self.backtest_params.minimum_coin_age_days[LONG],
                        mode: mode_long,
                        position: pos_long,
                        trailing: trailing_long,
                        trailing_available: true,
                        cooldown_history_start_ms: None,
                        last_increase_fill_timestamp_ms: self.last_increase_fill_timestamp_long
                            [idx],
                        bot_params: self.hsl_order_params(LONG, idx),
                        strategy_params: None,
                        parsed_strategy_params: Some(self.strategy_params[idx].long),
                        runtime_budget: Some(self.runtime_budget[idx].long.clone()),
                    },
                    short: orchestrator::SymbolSideInput {
                        minimum_coin_age_days: self.backtest_params.minimum_coin_age_days[SHORT],
                        mode: mode_short,
                        position: pos_short,
                        trailing: trailing_short,
                        trailing_available: true,
                        cooldown_history_start_ms: None,
                        last_increase_fill_timestamp_ms: self.last_increase_fill_timestamp_short
                            [idx],
                        bot_params: self.hsl_order_params(SHORT, idx),
                        strategy_params: None,
                        parsed_strategy_params: Some(self.strategy_params[idx].short),
                        runtime_budget: Some(self.runtime_budget[idx].short.clone()),
                    },
                }
            })
            .collect();

        orchestrator::OrchestratorInput {
            timestamp_ms: self.first_timestamp_ms + (k as u64) * self.interval_ms,
            balance,
            balance_raw,
            global: orchestrator::OrchestratorGlobal {
                side_activation: self.backtest_params.side_activation,
                forager_score_hysteresis: self.backtest_params.forager_score_hysteresis,
                filter_by_min_effective_cost: self.backtest_params.filter_by_min_effective_cost,
                market_orders_allowed: self.backtest_params.market_orders_allowed,
                market_order_near_touch_fraction: self
                    .backtest_params
                    .market_order_near_touch_fraction,
                market_order_slippage_fraction: self.backtest_params.market_order_slippage_fraction,
                panic_close_market: false,
                auto_unstuck_allowed: Some(true),
                unstuck_allowance_long: long_allowance,
                unstuck_allowance_short: short_allowance,
                loss_gate_enabled: self.backtest_params.loss_gate_enabled,
                limit_orders_post_only: true,
                loss_gate_max_drawdown_fraction: self
                    .backtest_params
                    .loss_gate_max_drawdown_fraction,
                realized_pnl_drawdown: self.realized_loss_memory.drawdown(),
                sort_global: false,
                global_bot_params: self.bot_params_master.clone(),
                hedge_mode: self.backtest_params.hedge_mode,
                strategy_kind: self.strategy_kind,
            },
            symbols,
            // Ordinary backtest limits fill completely or not at all.
            partial_fills: Vec::new(),
            peek_hints,
            forager_hysteresis,
            forager_ranking_ready: Default::default(),
        }
    }

    fn get_orchestrator_input_cached(
        &mut self,
        k: usize,
        peek_hints: Option<EntryPeekHints>,
        forager_hysteresis: Option<ForagerHysteresisState>,
    ) -> orchestrator::OrchestratorInput {
        // Take ownership temporarily to avoid borrow conflicts while we also read from `self`.
        let mut input = self.orchestrator_input_cache.take().unwrap_or_else(|| {
            self.build_orchestrator_input_iter(k, None, forager_hysteresis.clone(), 0..self.n_coins)
        });

        input.balance = self.balance.usd_total_balance_rounded;
        input.balance_raw = self.balance.usd_total_balance;
        input.timestamp_ms = self.first_timestamp_ms + (k as u64) * self.interval_ms;
        input.global.side_activation = self.backtest_params.side_activation;

        input.global.unstuck_allowance_long = self.unstuck_allowance_diagnostic(LONG);
        input.global.unstuck_allowance_short = self.unstuck_allowance_diagnostic(SHORT);
        input.global.loss_gate_enabled = self.backtest_params.loss_gate_enabled;
        input.global.loss_gate_max_drawdown_fraction =
            self.backtest_params.loss_gate_max_drawdown_fraction;
        input.global.realized_pnl_drawdown = self.realized_loss_memory.drawdown();

        input.peek_hints = peek_hints;
        input.forager_hysteresis = forager_hysteresis;

        for sym in input.symbols.iter_mut() {
            let idx = sym.symbol_idx;
            let (start, end) = self.coin_valid_range(idx).unwrap_or((0, 0));
            let price_idx = k.clamp(start, end);
            let close_price = self.hlcvs_value(price_idx, idx, CLOSE).max(f64::EPSILON);

            sym.order_book.bid = close_price;
            sym.order_book.ask = close_price;
            sym.tradable = self.coin_is_tradeable_at(idx, k);
            sym.next_candle = if k + 1 < self.hlcvs.shape()[0] {
                let tradable_next = self.coin_is_tradeable_at(idx, k + 1);
                let (low, high) = if tradable_next {
                    (
                        self.hlcvs_value(k + 1, idx, LOW),
                        self.hlcvs_value(k + 1, idx, HIGH),
                    )
                } else {
                    (0.0, 0.0)
                };
                Some(orchestrator::NextCandle {
                    limit_order_fill_buffer_fraction: self
                        .backtest_params
                        .limit_order_fill_buffer_fraction,
                    low,
                    high,
                    tradable: tradable_next,
                })
            } else {
                None
            };

            let exchange = &sym.exchange;
            sym.effective_min_cost = calc_effective_min_cost(close_price, exchange);

            let pos_long = self.positions.long[idx];
            let pos_short = self.positions.short[idx];
            sym.long.position = pos_long;
            sym.short.position = pos_short;

            sym.long.trailing = self.trailing_prices.long[idx].clone();
            sym.short.trailing = self.trailing_prices.short[idx].clone();
            sym.long.last_increase_fill_timestamp_ms = self.last_increase_fill_timestamp_long[idx];
            sym.short.last_increase_fill_timestamp_ms =
                self.last_increase_fill_timestamp_short[idx];

            sym.long.runtime_budget = Some(self.runtime_budget[idx].long.clone());
            sym.short.runtime_budget = Some(self.runtime_budget[idx].short.clone());

            let within_valid_range_now = self.coin_is_within_valid_range_at(idx, k);
            let mut mode_long: Option<orchestrator::TradingMode> = self.configured_mode(idx, LONG);
            let mut mode_short: Option<orchestrator::TradingMode> =
                self.configured_mode(idx, SHORT);

            if let Some(delist_timestamp) = self.last_valid_timestamps[idx] {
                if k >= delist_timestamp {
                    if pos_long.size != 0.0 {
                        mode_long = Some(orchestrator::TradingMode::Panic);
                    }
                    if pos_short.size != 0.0 {
                        mode_short = Some(orchestrator::TradingMode::Panic);
                    }
                }
            } else {
                if !within_valid_range_now && pos_long.size != 0.0 {
                    mode_long = Some(orchestrator::TradingMode::Panic);
                }
                if !within_valid_range_now && pos_short.size != 0.0 {
                    mode_short = Some(orchestrator::TradingMode::Panic);
                }
            }

            self.apply_organillo_modes(idx, k, &mut mode_long, &mut mode_short);
            {
                if !self.coin_passes_min_effective_cost(idx, LONG) && pos_long.size == 0.0 {
                    mode_long = Some(orchestrator::TradingMode::GracefulStop);
                }
                if !self.coin_passes_min_effective_cost(idx, SHORT) && pos_short.size == 0.0 {
                    mode_short = Some(orchestrator::TradingMode::GracefulStop);
                }
            }
            self.apply_hard_stop_mode_overrides(
                idx,
                &mut mode_long,
                &mut mode_short,
                pos_long,
                pos_short,
            );

            sym.long.mode = mode_long;
            sym.short.mode = mode_short;

            sym.emas.m1.signed_rms_directionality = self.rms_directionality_at(idx, k);
            sym.rms_directionality_warmup_spans = self.rms_directionality_warmup_spans(idx, k);
            // Update EMA values (spans are stable; we overwrite only values).
            // m1.close: 3 long then 3 short.
            if sym.emas.m1.close.len() >= 6 {
                for (i, v) in self.emas[idx].long.iter().copied().enumerate() {
                    sym.emas.m1.close[i].1 = v;
                }
                for (i, v) in self.emas[idx].short.iter().copied().enumerate() {
                    sym.emas.m1.close[i + 3].1 = v;
                }
            }
            for (bot, values) in [
                (&self.bot_params[idx].long, self.emas[idx].unstuck_long),
                (&self.bot_params[idx].short, self.emas[idx].unstuck_short),
            ] {
                for (span, value) in unstuck_spans(bot).into_iter().zip(values) {
                    for (stored_span, stored_value) in sym.emas.m1.close.iter_mut().skip(6) {
                        if *stored_span == span {
                            *stored_value = value;
                        }
                    }
                }
            }
            let slots = self.orchestrator_ema_slots[idx];
            let ema = &self.emas[idx];
            let minute = &mut sym.emas.m1;
            update_ema_slot(&mut minute.volume, slots.volume[LONG], ema.vol_long);
            update_ema_slot(&mut minute.volume, slots.volume[SHORT], ema.vol_short);
            update_ema_slot(
                &mut minute.log_range,
                slots.forager_log_range[LONG],
                ema.log_range_long,
            );
            update_ema_slot(
                &mut minute.log_range,
                slots.forager_log_range[SHORT],
                ema.log_range_short,
            );
            update_ema_slot(
                &mut minute.log_range,
                slots.strategy_log_range_m1[LONG],
                ema.log_range_ema_1m_long,
            );
            update_ema_slot(
                &mut minute.log_range,
                slots.strategy_log_range_m1[SHORT],
                ema.log_range_ema_1m_short,
            );
            refresh_orchestrator_hourly_log_ranges(
                &mut sym.emas.h1.log_range,
                &self.strategy_params[idx],
                ema,
                self.maintained_emas.strategy_log_range_h1,
            );
        }

        input
    }
    #[inline(always)]
    fn col(&self, idx: usize) -> usize {
        self.active_coin_indices[idx]
    }

    #[inline(always)]
    fn hlcvs_value(&self, row: usize, coin_idx: usize, feature: usize) -> f64 {
        let col = self.col(coin_idx);
        self.hlcvs[[row, col, feature]]
    }

    #[cfg(test)]
    pub fn new(
        hlcvs: ArrayView3<'a, f64>,
        btc_usd_prices: ArrayView1<'a, f64>,
        bot_params: Vec<BotParamsPair>,
        exchange_params_list: Vec<ExchangeParams>,
        backtest_params: &BacktestParams,
    ) -> Self {
        let strategy_params = bot_params
            .iter()
            .map(test_strategy_params_pair_value_from_flat)
            .collect();
        Self::new_with_strategy_params(
            hlcvs,
            btc_usd_prices,
            crate::strategies::StrategyKind::TrailingMartingale,
            bot_params,
            strategy_params,
            exchange_params_list,
            backtest_params,
        )
        .expect("valid test strategy parameters")
    }

    pub fn new_with_strategy_params(
        hlcvs: ArrayView3<'a, f64>,
        btc_usd_prices: ArrayView1<'a, f64>,
        strategy_kind: crate::strategies::StrategyKind,
        bot_params: Vec<BotParamsPair>,
        strategy_params: Vec<StrategyParamsPairValue>,
        exchange_params_list: Vec<ExchangeParams>,
        backtest_params: &BacktestParams,
    ) -> Result<Self, String> {
        assert!(
            backtest_params.maker_fee_fraction.is_finite(),
            "backtest maker_fee_fraction must be finite"
        );
        assert!(
            backtest_params.taker_fee_fraction.is_finite(),
            "backtest taker_fee_fraction must be finite"
        );
        crate::limit_fills::validate_buffer(backtest_params.limit_order_fill_buffer_fraction)
            .expect("invalid backtest fill buffer");
        for days in backtest_params.minimum_coin_age_days {
            crate::age_admission::validate_minimum_days(days).expect("invalid minimum coin age");
        }
        assert!(
            backtest_params.inception_timestamps_ms.is_empty()
                || backtest_params.inception_timestamps_ms.len() == bot_params.len(),
            "inception timestamps must match the active coin count"
        );
        let mut balance = Balance::default();
        balance.btc_collateral_target_ratio = backtest_params.btc_collateral_target_ratio.max(0.0);
        balance.max_usd_debt_to_wallet_value_ratio =
            backtest_params.max_usd_debt_to_wallet_value_ratio;
        balance.use_btc_collateral = balance.btc_collateral_target_ratio > 0.0;

        let starting_balance = backtest_params.starting_balance;
        let initial_btc_price = btc_usd_prices[0];
        assert!(
            !balance.use_btc_collateral || (initial_btc_price.is_finite() && initial_btc_price > 0.0),
            "BTC collateral requires a valid BTC/USD conversion"
        );

        balance.usd_cash_wallet = starting_balance;
        balance.btc_cash_wallet = 0.0;
        // No BTC is held yet. Do not let an absent optional benchmark (0 * NaN)
        // contaminate the authoritative USD wallet or invent a conversion rate.
        balance.usd_total_balance = starting_balance;
        balance.btc_total_balance = starting_balance / initial_btc_price;
        balance.usd_total_balance_rounded = balance.usd_total_balance;

        let n_timesteps = hlcvs.shape()[0];
        let total_cols = hlcvs.shape()[1];
        let mut active_coin_indices = backtest_params
            .active_coin_indices
            .clone()
            .unwrap_or_else(|| (0..bot_params.len()).collect());
        if active_coin_indices.len() != bot_params.len() {
            active_coin_indices = (0..bot_params.len()).collect();
        }
        for &col in &active_coin_indices {
            assert!(
                col < total_cols,
                "active coin index {} exceeds available columns {}",
                col,
                total_cols
            );
        }
        let n_coins = active_coin_indices.len();
        assert_eq!(
            bot_params.len(),
            n_coins,
            "bot params length ({}) does not match active coin indices ({})",
            bot_params.len(),
            n_coins
        );
        assert_eq!(
            strategy_params.len(),
            n_coins,
            "strategy params length ({}) does not match active coin indices ({})",
            strategy_params.len(),
            n_coins
        );
        let mut first_valid_idx = backtest_params.first_valid_indices.clone();
        if first_valid_idx.len() != n_coins {
            first_valid_idx = vec![0usize; n_coins];
        }
        let mut last_valid_idx = backtest_params.last_valid_indices.clone();
        if last_valid_idx.len() != n_coins {
            last_valid_idx = vec![n_timesteps.saturating_sub(1); n_coins];
        }
        let warmup_minutes = if backtest_params.warmup_minutes.len() == n_coins {
            backtest_params.warmup_minutes.clone()
        } else {
            vec![0usize; n_coins]
        };
        let mut trade_start_idx = if backtest_params.trade_start_indices.len() == n_coins {
            backtest_params.trade_start_indices.clone()
        } else {
            vec![0usize; n_coins]
        };
        let mut trade_activation_logged = vec![false; n_coins];

        for i in 0..n_coins {
            let mut first = first_valid_idx[i];
            if first >= n_timesteps {
                first = n_timesteps.saturating_sub(1);
            }
            let mut last = last_valid_idx[i];
            if last >= n_timesteps {
                last = n_timesteps.saturating_sub(1);
            }
            if last < first {
                last = first;
            }
            first_valid_idx[i] = first;
            last_valid_idx[i] = last;
            let warm = warmup_minutes.get(i).copied().unwrap_or(0);
            let interval = backtest_params.candle_interval_minutes.max(1) as usize;
            let warm_bars = if interval > 1 {
                (warm + interval - 1) / interval
            } else {
                warm
            };
            let provided_trade_idx = trade_start_idx[i];
            let trade_idx = first
                .saturating_add(warm_bars)
                .min(last)
                .max(provided_trade_idx);
            // RMS readiness is scoped to its consuming side/order branch.
            trade_start_idx[i] = trade_idx;

            let expected_trade_idx = first.saturating_add(warm_bars).min(last);
            debug_assert!(
                trade_idx >= expected_trade_idx,
                "trade start index mismatch for coin {}: expected at least {} but got {}",
                i,
                expected_trade_idx,
                trade_idx
            );
            trade_activation_logged[i] = false;
        }

        let initial_emas = (0..n_coins)
            .map(|i| {
                let start_idx = first_valid_idx
                    .get(i)
                    .copied()
                    .unwrap_or(0)
                    .min(n_timesteps.saturating_sub(1));
                let col = active_coin_indices[i];
                let close_price = hlcvs[[start_idx, col, CLOSE]];
                let base_close = if close_price.is_finite() {
                    close_price
                } else {
                    0.0
                };
                let volume = hlcvs[[start_idx, col, VOLUME]];
                let base_volume = if volume.is_finite() {
                    volume.max(0.0)
                } else {
                    0.0
                };
                // Convert base volume to quote volume using typical price
                // This matches live bot's get_latest_ema_quote_volume() calculation
                let high = hlcvs[[start_idx, col, HIGH]];
                let low = hlcvs[[start_idx, col, LOW]];
                let typical_price = if high.is_finite() && low.is_finite() && base_close > 0.0 {
                    (high + low + base_close) / 3.0
                } else {
                    base_close.max(1.0) // Fallback to close price or 1.0
                };
                let quote_volume = base_volume * typical_price;
                EMAs {
                    unstuck_long: [base_close; 3],
                    unstuck_long_num: [base_close; 3],
                    unstuck_long_den: [1.0; 3],
                    unstuck_short: [base_close; 3],
                    unstuck_short_num: [base_close; 3],
                    unstuck_short_den: [1.0; 3],
                    long: [base_close; 3],
                    long_num: [base_close; 3],
                    long_den: [1.0; 3],
                    short: [base_close; 3],
                    short_num: [base_close; 3],
                    short_den: [1.0; 3],
                    vol_long: quote_volume,
                    vol_long_num: quote_volume,
                    vol_long_den: 1.0,
                    vol_short: quote_volume,
                    vol_short_num: quote_volume,
                    vol_short_den: 1.0,
                    log_range_long: 0.0,
                    log_range_long_num: 0.0,
                    log_range_long_den: 1.0,
                    log_range_short: 0.0,
                    log_range_short_num: 0.0,
                    log_range_short_den: 1.0,
                    log_range_ema_1m_long: 0.0,
                    log_range_ema_1m_long_num: 0.0,
                    log_range_ema_1m_long_den: 0.0,
                    log_range_ema_1m_short: 0.0,
                    log_range_ema_1m_short_num: 0.0,
                    log_range_ema_1m_short_den: 0.0,
                    log_range_ema_1h_long: 0.0,
                    log_range_ema_1h_long_num: 0.0,
                    log_range_ema_1h_long_den: 0.0,
                    log_range_ema_1h_short: 0.0,
                    log_range_ema_1h_short_num: 0.0,
                    log_range_ema_1h_short_den: 0.0,
                }
            })
            .collect();
        let equities = Equities::default();

        // Normalize per-position WELs the same way the Python config path does:
        // zero means "derive from TWEL / n_positions", negative means dynamic.
        let mut bot_params = bot_params;
        let bot_params_original = bot_params.clone();
        for bp in bot_params.iter_mut() {
            if bp.long.wallet_exposure_limit_ratio == 0.0 && bp.long.n_positions > 0 {
                bp.long.wallet_exposure_limit_ratio =
                    bp.long.total_wallet_exposure_limit_ratio / bp.long.n_positions as f64;
            }
            if bp.short.wallet_exposure_limit_ratio == 0.0 && bp.short.n_positions > 0 {
                bp.short.wallet_exposure_limit_ratio =
                    bp.short.total_wallet_exposure_limit_ratio / bp.short.n_positions as f64;
            }
        }
        let strategy_params_parsed: Vec<StrategyParamsPair> = strategy_params
            .iter()
            .zip(bot_params.iter())
            .enumerate()
            .map(|(idx, (raw, bp))| {
                parse_strategy_params_pair(strategy_kind, raw, bp)
                    .map_err(|err| format!("strategy_params[{idx}].{err}"))
            })
            .collect::<Result<_, _>>()?;

        // init bot params
        let configured_n_positions = EffectiveNPositions {
            long: bot_params[0].long.n_positions,
            short: bot_params[0].short.n_positions,
        };
        let mut bot_params_master = bot_params[0].clone();
        bot_params_master.long.n_positions = n_coins.min(bot_params_master.long.n_positions);
        bot_params_master.short.n_positions = n_coins.min(bot_params_master.short.n_positions);

        let effective_n_positions = configured_n_positions.clone();
        let runtime_budget = bot_params
            .iter()
            .map(|bp| RuntimeBudgetStatePair {
                long: make_runtime_budget_state(&bp.long, configured_n_positions.long),
                short: make_runtime_budget_state(&bp.short, configured_n_positions.short),
            })
            .collect();
        // Calculate EMA alphas for each coin, adjusted for candle interval
        let interval = backtest_params.candle_interval_minutes;
        let ema_alphas: Vec<EmaAlphas> = bot_params
            .iter()
            .zip(strategy_params_parsed.iter())
            .map(|(bp, sp)| calc_ema_alphas(bp, sp, interval))
            .collect();
        let mut warmup_bars = backtest_params.global_warmup_bars;
        if warmup_bars == 0 {
            // Zero is the legacy automatic non-RMS warmup sentinel, including
            // direct callers. RMS readiness remains separately consumer-scoped.
            warmup_bars = calc_warmup_bars(&bot_params, &strategy_params_parsed);
        }

        let trailing_enabled: Vec<TrailingEnabled> = strategy_params_parsed
            .iter()
            .map(|sp| TrailingEnabled {
                long: strategy_has_trailing(&sp.long),
                short: strategy_has_trailing(&sp.short),
            })
            .collect();
        let any_trailing_long = trailing_enabled.iter().any(|te| te.long);
        let any_trailing_short = trailing_enabled.iter().any(|te| te.short);
        let strategy_log_range_m1 = [
            strategy_params_parsed
                .iter()
                .any(|sp| strategy_needs_log_range_1m(&sp.long)),
            strategy_params_parsed
                .iter()
                .any(|sp| strategy_needs_log_range_1m(&sp.short)),
        ];
        let maintained_emas = MaintainedEmas {
            volume: [
                bot_params
                    .iter()
                    .any(|bp| bp.long.forager_score_weights.volume != 0.0),
                bot_params
                    .iter()
                    .any(|bp| bp.short.forager_score_weights.volume != 0.0),
            ],
            forager_log_range: [
                strategy_log_range_m1[LONG]
                    || bot_params
                        .iter()
                        .any(|bp| bp.long.forager_score_weights.log_range != 0.0),
                strategy_log_range_m1[SHORT]
                    || bot_params
                        .iter()
                        .any(|bp| bp.short.forager_score_weights.log_range != 0.0),
            ],
            strategy_log_range_m1,
            strategy_log_range_h1: [
                strategy_params_parsed
                    .iter()
                    .any(|sp| strategy_needs_log_range_1h(&sp.long)),
                strategy_params_parsed
                    .iter()
                    .any(|sp| strategy_needs_log_range_1h(&sp.short)),
            ],
        };
        let orchestrator_ema_slots = strategy_params_parsed
            .iter()
            .map(|sp| make_orchestrator_ema_slots(sp, maintained_emas))
            .collect();
        let btc_collateral_initialized = !balance.use_btc_collateral;

        let rms_enabled = crate::rms_directionality::backtest_enabled_sides(
            &bot_params,
            backtest_params.dynamic_wel_by_tradability,
            backtest_params.side_activation,
        );
        Ok(BacktestEngine {
            eligibility: None,
            eligibility_rows: None,
            hlcvs,
            btc_usd_prices,
            active_coin_indices,
            interval_ms: backtest_params.candle_interval_minutes * 60_000,
            bot_params_master: bot_params_master.clone(),
            bot_params: bot_params.clone(),
            bot_params_original,
            strategy_params: strategy_params_parsed,
            strategy_kind,
            runtime_budget,
            configured_n_positions,
            effective_n_positions,
            exchange_params_list,
            backtest_params: backtest_params.clone(),
            balance,
            n_coins,
            ema_alphas,
            emas: initial_emas,
            ordinary_ema_bootstrapped: vec![false; n_coins],
            rms_directionality: bot_params
                .iter()
                .zip(rms_enabled.iter())
                .map(|(pair, enabled)| {
                    let mut trackers = Vec::new();
                    for (bp, enabled) in [&pair.long, &pair.short].iter().zip(enabled) {
                        if *enabled
                            && !trackers
                                .iter()
                                .any(|(span, _)| *span == bp.rms_directionality_ema_span_minutes)
                        {
                            trackers.push((
                                bp.rms_directionality_ema_span_minutes,
                                crate::rms_directionality::RollingRms::new(
                                    bp.rms_directionality_ema_span_minutes,
                                )
                                .expect("validated RMS directionality span"),
                            ));
                        }
                    }
                    trackers
                })
                .collect(),
            rms_directionality_step: None,
            orchestrator_ema_slots,
            maintained_emas,
            coin_first_valid_idx: first_valid_idx,
            coin_last_valid_idx: last_valid_idx,
            coin_trade_start_idx: trade_start_idx,
            trade_activation_logged,
            positions: Positions::new(n_coins),
            first_timestamp_ms: backtest_params.first_timestamp_ms,
            last_hour_boundary_ms: (backtest_params.first_timestamp_ms / 3_600_000) * 3_600_000,
            latest_hour: vec![HourBucket::default(); n_coins],
            warmup_bars,
            current_step: 0,
            open_orders: OpenOrders::new(n_coins),
            trailing_prices: TrailingPrices::new(n_coins),
            pnl_cumsum_running: 0.0,
            pnl_cumsum_max: 0.0,
            pnl_cumsum_running_net: 0.0,
            pnl_cumsum_running_net_pside: [0.0, 0.0],
            fills: Vec::new(),
            trading_enabled: TradingEnabled {
                long: bot_params
                    .iter()
                    .any(|bp| bp.long.entry_eligible && bp.long.wallet_exposure_limit_ratio != 0.0)
                    && bot_params_master.long.n_positions > 0,
                short: bot_params
                    .iter()
                    .any(|bp| bp.short.entry_eligible && bp.short.wallet_exposure_limit_ratio != 0.0)
                    && bot_params_master.short.n_positions > 0,
            },
            trailing_enabled,
            any_trailing_long,
            any_trailing_short,
            equities: equities,
            last_valid_timestamps: vec![None; n_coins],
            did_fill_long: vec![false; n_coins],
            did_fill_short: vec![false; n_coins],
            last_increase_fill_timestamp_long: vec![None; n_coins],
            last_increase_fill_timestamp_short: vec![None; n_coins],
            equity_tracking_active: false,
            debug_writer: if DEBUG_DUMP_ORDERS {
                DebugOrderWriter::new_for_mode()
            } else {
                None
            },
            debug_balance_writer: if DEBUG_TRACE_BALANCE {
                DebugBalanceWriter::new_for_mode()
            } else {
                None
            },
            orchestrator_input_cache: None,
            orchestrator_workspace: orchestrator::OrchestratorWorkspace::default(),
            orch_profile: std::env::var(ORCH_PROFILE_ENV)
                .ok()
                .as_deref()
                .filter(|v| *v == "1")
                .map(|_| OrchProfile {
                    mode: "orchestrator",
                    ..OrchProfile::default()
                }),
            max_tradable_coins_seen: EffectiveNPositions { long: 0, short: 0 },
            hsl_scopes: Vec::new(),
            hsl_scope_indices: Vec::new(),
            hsl_initialized: false,
            hsl_marks: vec![f64::NAN; n_coins],
            realized_loss_memory_enabled: backtest_params.loss_gate_enabled || bot_params.iter().any(|pair| {
                [&pair.long, &pair.short].iter().any(|p| {
                    p.unstuck_enabled
                        && p.unstuck_loss_allowance_fraction > 0.0
                        && p.unstuck_exposure_trigger_ratio > 0.0
                        && p.total_wallet_exposure_limit_ratio > 0.0
                })
            }),
            realized_loss_memory: crate::hsl_decay::RealizedMemory::new(
                backtest_params.realized_loss_memory_ema_span_minutes,
                i64::try_from(backtest_params.first_timestamp_ms)
                    .expect("risk timestamp exceeds i64"),
            )
            .expect("invalid realized-loss memory span"),
            strategy_input_unavailable_count: 0,
            hsl_report: hsl_report::Report::new(
                backtest_params.hsl_detailed_report && !backtest_params.metrics_only,
                !backtest_params.metrics_only,
            ),
            btc_collateral_initialized,
            strategy_equity_series: Vec::new(),
            liquidated: false,
            core_request: None,
            core_observer: None,
            core_window: None,
            core_half_life_days: crate::core_metrics::DEFAULT_EW_HALF_LIFE_DAYS,
            final_core_metrics: None,
            core_side_start: [0.0; 2],
            core_marks: vec![f64::NAN; n_coins],
            last_fill_index: None,
            last_raw_account_equity: None,
            core_actual_end_timestamp_ms: None,
            #[cfg(test)]
            scripted: None,
            // EMAs already initialized in `emas`; no rolling buffers needed
        })
    }

    pub fn liquidated(&self) -> bool {
        self.liquidated
    }

    fn validate_candle_coverage(&self) -> Result<(), String> {
        let n_timesteps = self.hlcvs.shape()[0];
        for idx in 0..self.n_coins {
            // Empty declared ranges represent symbols absent for this dataset.
            if let (Some(&first), Some(&last)) = (
                self.backtest_params.first_valid_indices.get(idx),
                self.backtest_params.last_valid_indices.get(idx),
            ) {
                if first >= n_timesteps || last < first {
                    continue;
                }
            }
            if let Some((first, last)) = self.coin_valid_range(idx) {
                let requires_rms = !self.rms_directionality[idx].is_empty();
                for k in first..=last {
                    if requires_rms && self.hlcvs_value(k, idx, CLOSE) <= 0.0 {
                        return Err(format!(
                            "backtest RMS requires positive closes: coin {} index {} candle {}",
                            self.backtest_params.coins[idx], idx, k,
                        ));
                    }
                    for field in [HIGH, LOW, CLOSE] {
                        if !self.hlcvs_value(k, idx, field).is_finite() {
                            return Err(format!(
                                    "backtest requires contiguous finite H/L/C within each valid range: coin {} index {} candle {} field {}",
                                    self.backtest_params.coins[idx], idx, k, field,
                                ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn tail_indicates_delisting(end: usize, n_timesteps: usize, interval_minutes: u64) -> bool {
        const DELIST_TAIL_MINUTES: usize = 24 * 60;
        n_timesteps.saturating_sub(1).saturating_sub(end)
            > DELIST_TAIL_MINUTES / interval_minutes.max(1) as usize
    }

    fn validate_held_position_valuation(&self, k: usize) -> Result<(), String> {
        for idx in 0..self.n_coins {
            if self.positions.long[idx].size == 0.0 && self.positions.short[idx].size == 0.0 {
                continue;
            }
            if !self.coin_is_valid_at(idx, k) || !self.hlcvs_value(k, idx, CLOSE).is_finite() {
                return Err(format!(
                    "missing held-position valuation candle: coin {} index {} candle {}",
                    self.backtest_params.coins[idx], idx, k,
                ));
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn run(&mut self) -> Result<(Vec<Fill>, Equities), String> {
        self.run_with_interrupt(|| false)
    }

    /// Run the simulation, polling `interrupted` every `INTERRUPT_CHECK_BARS`
    /// bars. A true result stops before the next bar and returns
    /// `BACKTEST_INTERRUPTED`; callers that own the Python GIL use this to
    /// deliver pending signals such as Ctrl-C during long native runs.
    pub fn run_with_interrupt(
        &mut self,
        mut interrupted: impl FnMut() -> bool,
    ) -> Result<(Vec<Fill>, Equities), String> {
        self.validate_candle_coverage()?;
        self.initialize_hsl()?;
        self.update_rms_directionality(0)?;
        let n_timesteps = self.hlcvs.shape()[0];

        // --- register first & last valid candle for every coin ---
        for idx in 0..self.n_coins {
            if let Some((_start, end)) = self.coin_valid_range(idx) {
                if Self::tail_indicates_delisting(
                    end, n_timesteps, self.backtest_params.candle_interval_minutes,
                ) {
                    // A tail more than one day before the dataset ends indicates a delisting.
                    self.last_valid_timestamps[idx] = Some(end);
                }
            }
        }

        let warmup_bars = self.warmup_bars.max(1);
        let guard_timestamp_ms = self
            .backtest_params
            .requested_start_timestamp_ms
            .max(self.first_timestamp_ms);
        for k in 1..(n_timesteps - 1) {
            if k % INTERRUPT_CHECK_BARS == 0 && interrupted() {
                return Err(BACKTEST_INTERRUPTED.into());
            }
            self.current_step = k;
            self.begin_core_metrics_if_due(k)?;
            self.validate_held_position_valuation(k)?;
            self.update_rms_directionality(k)?;
            for idx in 0..self.n_coins {
                if !self.trade_activation_logged[idx] && self.coin_is_tradeable_at(idx, k) {
                    self.trade_activation_logged[idx] = true;
                }
                if k < self.coin_trade_start_idx[idx] && self.coin_is_valid_at(idx, k) {
                    debug_assert!(
                        !self.coin_is_tradeable_at(idx, k),
                        "coin {} flagged tradeable too early at k {} (trade_start {})",
                        idx,
                        k,
                        self.coin_trade_start_idx[idx]
                    );
                }
            }
            self.check_for_fills(k)?;
            let depleted_at_fill = self.balance.usd_total_balance <= 0.0;
            let risk_close_timestamp =
                i64::try_from(self.first_timestamp_ms + (k as u64 + 1) * self.interval_ms)
                    .map_err(|_| "risk close timestamp overflow")?;
            if self.realized_loss_memory_enabled {
                self.realized_loss_memory.advance_to(risk_close_timestamp)?;
            }
            self.update_emas(k);
            self.update_rounded_balance(k);
            self.update_trailing_prices(k);
            if self.equity_tracking_active
                && self.balance.usd_total_balance.is_finite()
                && (self.balance.usd_total_balance <= 0.0
                    || ((self.last_fill_index == Some(k)
                        || self.fills.last().is_some_and(|fill| fill.index == k))
                        && self.hsl_fill_is_terminal(k)))
            {
                if !depleted_at_fill {
                    // A terminal close valuation can only be known
                    // after this bar completes. Retain that final economic
                    // observation before recording metrics and stopping.
                    self.update_hsl(k)?;
                }
                self.update_equities(k);
                if !self.check_and_apply_liquidation(k) {
                    return Err(format!(
                        "depleted balance did not trigger liquidation at k {}: {}",
                        k, self.balance.usd_total_balance
                    ));
                }
                self.record_core_observation(k, depleted_at_fill)?;
                break;
            }
            let current_ts = self.first_timestamp_ms + (k as u64) * self.interval_ms;
            if k > warmup_bars && current_ts >= guard_timestamp_ms {
                self.bootstrap_ordinary_emas(k);
                if self.update_n_positions_and_wallet_exposure_limit_ratios(k) {
                    self.equity_tracking_active = true;
                }
                self.initialize_btc_collateral_if_needed(k);
                self.update_hsl(k)?;
                self.update_open_orders_all(k)?;
            }
            self.force_close_delisted_positions(k)?;
            if self.equity_tracking_active {
                self.update_equities(k);
                if self.check_and_apply_liquidation(k) {
                    self.record_core_observation(k, false)?;
                    break;
                }
            }
            self.record_core_observation(k, false)?;
        }
        if let Some(mut writer) = self.debug_writer.take() {
            writer.finish();
        }
        if let Some(mut writer) = self.debug_balance_writer.take() {
            writer.finish();
        }
        if let Some(profile) = self.orch_profile.take() {
            profile.write_to_file();
        }
        if self.core_request.is_some() {
            self.finish_core_metrics()?;
        }
        let fills = std::mem::take(&mut self.fills);
        let equities = std::mem::take(&mut self.equities);
        Ok((fills, equities))
    }

    #[inline(always)]
    fn liquidation_equity_floor_usd(&self) -> f64 {
        let threshold = self.backtest_params.equity_floor_fraction.max(0.0);
        self.backtest_params.starting_balance.max(0.0) * threshold
    }

    fn check_and_apply_liquidation(&mut self, _k: usize) -> bool {
        let Some(equity_usd) = self
            .last_raw_account_equity
            .or_else(|| self.equities.usd_total_equity.last().copied())
        else {
            return false;
        };
        let floor_usd = self.liquidation_equity_floor_usd();
        let raw_balance_depleted =
            self.balance.usd_total_balance.is_finite() && self.balance.usd_total_balance <= 0.0;
        let liquidated = raw_balance_depleted
            || if floor_usd > 0.0 {
                equity_usd <= floor_usd
            } else {
                equity_usd <= 0.0
            };
        if !liquidated {
            return false;
        }
        self.liquidated = true;

        true
    }

    #[inline(always)]
    fn organillo_allowed(&self, idx: usize, k: usize) -> bool {
        if ORGANILLO {
            self.eligibility.unwrap()[[
                self.eligibility_rows.unwrap()[k] as usize,
                self.active_coin_indices[idx],
            ]] != 0
        } else {
            true
        }
    }

    fn apply_organillo_modes(
        &self,
        idx: usize,
        k: usize,
        long: &mut Option<orchestrator::TradingMode>,
        short: &mut Option<orchestrator::TradingMode>,
    ) {
        if ORGANILLO && !self.organillo_allowed(idx, k) {
            for mode in [long, short] {
                if matches!(*mode, None | Some(orchestrator::TradingMode::Normal)) {
                    *mode = Some(orchestrator::TradingMode::GracefulStop);
                }
            }
        }
    }

    fn update_n_positions_and_wallet_exposure_limit_ratios(&mut self, k: usize) -> bool {
        let eligible: Vec<usize> = (0..self.n_coins)
            .filter(|&idx| self.coin_is_tradeable_at(idx, k))
            .collect();

        if eligible.is_empty() {
            return false; // nothing tradable right now
        }

        let eligible_long: Vec<usize> = eligible
            .iter()
            .copied()
            .filter(|&idx| {
                self.bot_params_original[idx].long.entry_eligible
                    && self.bot_params_original[idx].long.wallet_exposure_limit_ratio != 0.0
                    && (self.positions.long[idx].size != 0.0
                        || crate::age_admission::eligible(
                            self.first_timestamp_ms + k as u64 * self.interval_ms,
                            self.backtest_params
                                .inception_timestamps_ms
                                .get(idx)
                                .copied()
                                .flatten(),
                            self.backtest_params.minimum_coin_age_days[LONG],
                        ))
            })
            .collect();
        let eligible_short: Vec<usize> = eligible
            .iter()
            .copied()
            .filter(|&idx| {
                self.bot_params_original[idx].short.entry_eligible
                    && self.bot_params_original[idx].short.wallet_exposure_limit_ratio != 0.0
                    && (self.positions.short[idx].size != 0.0
                        || crate::age_admission::eligible(
                            self.first_timestamp_ms + k as u64 * self.interval_ms,
                            self.backtest_params
                                .inception_timestamps_ms
                                .get(idx)
                                .copied()
                                .flatten(),
                            self.backtest_params.minimum_coin_age_days[SHORT],
                        ))
            })
            .collect();

        let tradable_long_now = if ORGANILLO {
            eligible_long
                .iter()
                .filter(|&&i| self.organillo_allowed(i, k))
                .count()
        } else {
            eligible_long.len()
        };
        let tradable_short_now = if ORGANILLO {
            eligible_short
                .iter()
                .filter(|&&i| self.organillo_allowed(i, k))
                .count()
        } else {
            eligible_short.len()
        };
        let tradable_long_for_denom = if self.backtest_params.dynamic_wel_by_tradability {
            // Grow-only tradable universe: once a coin has been tradable, later delistings
            // do not reduce the denominator.
            self.max_tradable_coins_seen.long =
                self.max_tradable_coins_seen.long.max(tradable_long_now);
            self.max_tradable_coins_seen.long
        } else {
            tradable_long_now
        };
        let tradable_short_for_denom = if self.backtest_params.dynamic_wel_by_tradability {
            self.max_tradable_coins_seen.short =
                self.max_tradable_coins_seen.short.max(tradable_short_now);
            self.max_tradable_coins_seen.short
        } else {
            tradable_short_now
        };

        // ---------- 2. denominator/effective position counts ----------
        self.effective_n_positions.long = if self.backtest_params.dynamic_wel_by_tradability {
            self.configured_n_positions
                .long
                .min(tradable_long_for_denom)
        } else {
            self.configured_n_positions.long
        };
        self.effective_n_positions.short = if self.backtest_params.dynamic_wel_by_tradability {
            self.configured_n_positions
                .short
                .min(tradable_short_for_denom)
        } else {
            self.configured_n_positions.short
        };

        // A zero eligibility mask pauses entries, not the accounting clock.
        // Preserve ordinary no-capacity behavior when the mask is not the cause.
        if self.effective_n_positions.long == 0 && self.effective_n_positions.short == 0 {
            if !ORGANILLO
                || ((self.configured_n_positions.long == 0 || eligible_long.is_empty())
                    && (self.configured_n_positions.short == 0 || eligible_short.is_empty()))
            {
                return false;
            }
        }

        // ---------- 3. dynamic WELs ----------
        let dyn_wel_long_base = if self.effective_n_positions.long > 0 {
            self.bot_params_master.long.total_wallet_exposure_limit_ratio
                / self.effective_n_positions.long as f64
        } else {
            0.0
        };
        let dyn_wel_short_base = if self.effective_n_positions.short > 0 {
            self.bot_params_master.short.total_wallet_exposure_limit_ratio
                / self.effective_n_positions.short as f64
        } else {
            0.0
        };

        // ---------- 4. apply runtime budgets without mutating config ----------
        for runtime_budget in self.runtime_budget.iter_mut() {
            runtime_budget.long.effective_n_positions = self.effective_n_positions.long;
            runtime_budget.short.effective_n_positions = self.effective_n_positions.short;
        }
        for &idx in &eligible_long {
            if self.bot_params_original[idx].long.wallet_exposure_limit_ratio < 0.0 {
                self.runtime_budget[idx]
                    .long
                    .effective_wallet_exposure_limit_ratio = dyn_wel_long_base;
            }
        }
        for &idx in &eligible_short {
            if self.bot_params_original[idx].short.wallet_exposure_limit_ratio < 0.0 {
                self.runtime_budget[idx]
                    .short
                    .effective_wallet_exposure_limit_ratio = dyn_wel_short_base;
            }
        }
        true
    }

    #[inline(always)]
    fn update_rounded_balance(&mut self, k: usize) {
        if self.balance.use_btc_collateral {
            // 1. raw, unrounded totals
            self.balance.usd_total_balance = (self.balance.btc_cash_wallet
                * self.btc_usd_prices[k])
                + self.balance.usd_cash_wallet;
            self.balance.btc_total_balance =
                self.balance.usd_total_balance / self.btc_usd_prices[k];

            // 2. apply hysteresis rounding
            self.balance.usd_total_balance_rounded = hysteresis(
                self.balance.usd_total_balance,
                self.balance.usd_total_balance_rounded,
                0.02,
            );
        }
    }

    fn initialize_btc_collateral_if_needed(&mut self, k: usize) {
        if self.btc_collateral_initialized || !self.balance.use_btc_collateral {
            return;
        }

        let btc_price = self.btc_usd_prices[k].max(f64::EPSILON);
        let total_wallet_value_usd = self.balance.usd_total_balance;
        let btc_collateral_value_usd =
            self.balance.btc_collateral_target_ratio * total_wallet_value_usd;
        self.balance.btc_cash_wallet = btc_collateral_value_usd / btc_price;
        self.balance.usd_cash_wallet = total_wallet_value_usd - btc_collateral_value_usd;
        self.balance.usd_total_balance =
            (self.balance.btc_cash_wallet * btc_price) + self.balance.usd_cash_wallet;
        self.balance.btc_total_balance = self.balance.usd_total_balance / btc_price;
        self.balance.usd_total_balance_rounded = self.balance.usd_total_balance;
        self.btc_collateral_initialized = true;
    }

    #[inline(always)]
    fn bp(&self, coin_idx: usize, pside: usize) -> &BotParams {
        match pside {
            0 => &self.bot_params[coin_idx].long,
            1 => &self.bot_params[coin_idx].short,
            _ => unreachable!("invalid pside"),
        }
    }

    #[inline(always)]
    fn runtime_budget(&self, coin_idx: usize, pside: usize) -> &RuntimeBudgetState {
        match pside {
            0 => &self.runtime_budget[coin_idx].long,
            1 => &self.runtime_budget[coin_idx].short,
            _ => unreachable!("invalid pside"),
        }
    }

    #[inline(always)]
    fn coin_valid_range(&self, idx: usize) -> Option<(usize, usize)> {
        if idx >= self.coin_first_valid_idx.len() {
            return None;
        }
        let start = self.coin_first_valid_idx[idx];
        let end = self.coin_last_valid_idx[idx];
        if start > end {
            None
        } else {
            Some((start, end))
        }
    }

    #[inline(always)]
    fn coin_is_within_valid_range_at(&self, idx: usize, k: usize) -> bool {
        self.coin_valid_range(idx)
            .map(|(start, end)| k >= start && k <= end)
            .unwrap_or(false)
    }

    #[inline(always)]
    fn coin_is_valid_at(&self, idx: usize, k: usize) -> bool {
        if !self.coin_is_within_valid_range_at(idx, k) {
            return false;
        }
        let high = self.hlcvs_value(k, idx, HIGH);
        let low = self.hlcvs_value(k, idx, LOW);
        let close = self.hlcvs_value(k, idx, CLOSE);
        !(high.is_nan() && low.is_nan() && close.is_nan())
    }

    #[inline(always)]
    fn coin_is_tradeable_at(&self, idx: usize, k: usize) -> bool {
        if idx >= self.coin_trade_start_idx.len() {
            return false;
        }
        let trade_start = self.coin_trade_start_idx[idx];
        self.coin_is_valid_at(idx, k) && k >= trade_start
    }

    fn coin_passes_min_effective_cost(&self, idx: usize, pside: usize) -> bool {
        if !self
            .backtest_params
            .filter_by_min_effective_cost
            .for_side(pside)
        {
            return true;
        }
        if idx >= self.exchange_params_list.len() {
            return false;
        }
        let price_idx = self
            .current_step
            .min(self.hlcvs.shape()[0].saturating_sub(1));
        let price = self.hlcvs_value(price_idx, idx, CLOSE);
        if !price.is_finite() || price <= 0.0 {
            return false;
        }
        let exchange = &self.exchange_params_list[idx];
        let min_cost = calc_effective_min_cost(price, exchange);
        let bot = self.bp(idx, pside);
        let strategy = match pside {
            LONG => &self.strategy_params[idx].long,
            SHORT => &self.strategy_params[idx].short,
            _ => return false,
        };
        let entry_initial_qty_fraction = strategy_initial_qty_fraction(strategy);
        if entry_initial_qty_fraction <= 0.0 {
            return false;
        }
        let base_limit = self
            .runtime_budget(idx, pside)
            .effective_wallet_exposure_limit_ratio;
        if base_limit <= 0.0 {
            return false;
        }
        let effective_limit = wallet_exposure_limit_ratio_with_allowance_from_base(bot, base_limit);
        let projected_cost =
            self.balance.usd_total_balance * effective_limit * entry_initial_qty_fraction;
        projected_cost >= min_cost
    }

    fn apply_hard_stop_mode_overrides(
        &mut self,
        idx: usize,
        mode_long: &mut Option<orchestrator::TradingMode>,
        mode_short: &mut Option<orchestrator::TradingMode>,
        _pos_long: Position,
        _pos_short: Position,
    ) {
        self.apply_hsl_modes(idx, mode_long, mode_short);
    }

    fn update_balance(&mut self, btc_price: f64, pnl: f64, fee_paid: f64) {
        const CONVERSION_FEE_RATE: f64 = 0.001;

        // Apply fees immediately to the USD balance
        self.balance.usd_cash_wallet += fee_paid;

        self.balance.usd_cash_wallet += pnl;

        if self.balance.use_btc_collateral {
            let btc_collateral_value_usd = self.balance.btc_cash_wallet * btc_price;
            let total_wallet_value_usd = btc_collateral_value_usd + self.balance.usd_cash_wallet;

            if total_wallet_value_usd > 0.0 {
                let btc_collateral_ratio = btc_collateral_value_usd / total_wallet_value_usd;
                let btc_collateral_target_ratio = self.balance.btc_collateral_target_ratio.max(0.0);
                let usd_debt = if self.balance.usd_cash_wallet < 0.0 {
                    -self.balance.usd_cash_wallet
                } else {
                    0.0
                };
                let usd_debt_to_wallet_value_ratio = usd_debt / total_wallet_value_usd;

                if btc_collateral_target_ratio > 0.0
                    && btc_collateral_ratio + 1e-12 < btc_collateral_target_ratio
                {
                    let debt_ratio_allows = match self.balance.max_usd_debt_to_wallet_value_ratio {
                        Some(max_usd_debt_to_wallet_value_ratio)
                            if max_usd_debt_to_wallet_value_ratio.is_finite()
                                && max_usd_debt_to_wallet_value_ratio > 0.0 =>
                        {
                            usd_debt_to_wallet_value_ratio + 1e-12
                                < max_usd_debt_to_wallet_value_ratio
                        }
                        _ => true,
                    };

                    if debt_ratio_allows {
                        let mut usd_to_spend = (btc_collateral_target_ratio - btc_collateral_ratio)
                            * total_wallet_value_usd;

                        if let Some(max_usd_debt_to_wallet_value_ratio) =
                            self.balance.max_usd_debt_to_wallet_value_ratio
                        {
                            if max_usd_debt_to_wallet_value_ratio.is_finite()
                                && max_usd_debt_to_wallet_value_ratio > 0.0
                            {
                                let max_usd_debt =
                                    max_usd_debt_to_wallet_value_ratio * total_wallet_value_usd;
                                let allowable_extra_usd_debt = (max_usd_debt - usd_debt).max(0.0);
                                if usd_to_spend > allowable_extra_usd_debt {
                                    usd_to_spend = allowable_extra_usd_debt;
                                }
                            }
                        }

                        if usd_to_spend > 0.0 {
                            self.balance.usd_cash_wallet -= usd_to_spend;
                            let usd_after_fee = usd_to_spend * (1.0 - CONVERSION_FEE_RATE);
                            self.balance.btc_cash_wallet += usd_after_fee / btc_price;
                        }
                    }
                }
            } else {
                // Account is effectively depleted; reset BTC balance
                self.balance.btc_cash_wallet = 0.0;
            }
        } else {
            self.balance.usd_total_balance = self.balance.usd_cash_wallet;
            self.balance.usd_total_balance_rounded = self.balance.usd_cash_wallet;
            self.balance.btc_total_balance = self.balance.usd_total_balance / btc_price;
            return;
        }

        // Update total balances based on latest BTC amount and USD balance
        let new_btc_value = self.balance.btc_cash_wallet * btc_price;
        self.balance.usd_total_balance = new_btc_value + self.balance.usd_cash_wallet;
        self.balance.btc_total_balance = self.balance.usd_total_balance / btc_price;
        self.balance.usd_total_balance_rounded = hysteresis(
            self.balance.usd_total_balance,
            self.balance.usd_total_balance_rounded,
            0.02,
        );
    }

    fn current_usd_equity_at(&self, k: usize) -> f64 {
        let mut equity_usd = self.balance.usd_total_balance;

        for (idx, position) in self.positions.long.iter().enumerate() {
            if position.size == 0.0 || !self.coin_is_valid_at(idx, k) {
                continue;
            }
            let current_price = self.hlcvs_value(k, idx, CLOSE);
            if !current_price.is_finite() {
                continue;
            }
            let upnl = calc_pnl_long(
                position.price,
                current_price,
                position.size,
                self.exchange_params_list[idx].c_mult,
            );
            equity_usd += upnl;
        }

        for (idx, position) in self.positions.short.iter().enumerate() {
            if position.size == 0.0 || !self.coin_is_valid_at(idx, k) {
                continue;
            }
            let current_price = self.hlcvs_value(k, idx, CLOSE);
            if !current_price.is_finite() {
                continue;
            }
            let upnl = calc_pnl_short(
                position.price,
                current_price,
                position.size,
                self.exchange_params_list[idx].c_mult,
            );
            equity_usd += upnl;
        }

        equity_usd
    }

    fn record_hard_stop_panic_close_loss(
        &mut self,
        pside: usize,
        idx: usize,
        origin: Option<hsl_report::ExecutionOrigin>,
        net_pnl: f64,
        pre_fill_balance: f64,
    ) {
        let key = self.hsl_report_key(pside, idx);
        // Share the fill's raw causal balance, before any trading wallet update.
        self.hsl_report.panic_fill(key, origin, net_pnl, pre_fill_balance);
    }

    fn update_equities(&mut self, k: usize) {
        let equity_usd = self.current_usd_equity_at(k);
        self.last_raw_account_equity = Some(equity_usd);
        if self.core_request.is_some() {
            return;
        }
        let btc_price = self.btc_usd_prices[k];
        let equity_btc = equity_usd / btc_price;

        // Finally push the results into the Equities struct
        let timestamp_ms = self.first_timestamp_ms + (k as u64) * self.interval_ms;
        self.equities.usd_total_equity.push(equity_usd);
        self.equities.btc_total_equity.push(equity_btc);
        self.equities.timestamps_ms.push(timestamp_ms);
    }

    fn compute_twe_components(&self) -> (f64, f64, f64) {
        let mut twe_long = 0.0;
        let mut twe_short = 0.0;
        for (idx, position) in self.positions.long.iter().enumerate() {
            if position.size != 0.0 {
                twe_long += calc_wallet_exposure(
                    self.exchange_params_list[idx].c_mult,
                    self.balance.usd_total_balance,
                    position.size.abs(),
                    position.price,
                );
            }
        }
        for (idx, position) in self.positions.short.iter().enumerate() {
            if position.size != 0.0 {
                twe_short -= calc_wallet_exposure(
                    self.exchange_params_list[idx].c_mult,
                    self.balance.usd_total_balance,
                    position.size.abs(),
                    position.price,
                );
            }
        }
        let twe_net = twe_long + twe_short;
        (twe_long, twe_short, twe_net)
    }

    fn check_for_fills(&mut self, k: usize) -> Result<(), String> {
        self.did_fill_long.fill(false);
        self.did_fill_short.fill(false);
        #[cfg(test)]
        if self.scripted.is_some() {
            return self.scripted_fills(k);
        }
        if self.trading_enabled.long || self.positions.long.iter().any(|p| p.size != 0.0) {
            for idx in 0..self.n_coins {
                // Process close fills long
                if !self.open_orders.long[idx].closes.is_empty() {
                    let mut closes_to_process = Vec::new();
                    {
                        for close_order in &self.open_orders.long[idx].closes {
                            if let Some(exec) = self.order_fill_execution(k, idx, close_order) {
                                closes_to_process.push((close_order.order, exec));
                            }
                        }
                    }
                    for (order, exec) in closes_to_process {
                        if self.positions.long[idx].size != 0.0 {
                            self.did_fill_long[idx] = true;
                            self.process_close_fill_long(k, idx, &order, exec)?;
                        }
                    }
                }
                // Process entry fills long
                if self.backtest_params.side_activation.long
                    && self.trading_enabled.long
                    && !self.open_orders.long[idx].entries.is_empty()
                {
                    let mut entries_to_process = Vec::new();
                    {
                        for entry_order in &self.open_orders.long[idx].entries {
                            if let Some(exec) = self.order_fill_execution(k, idx, entry_order) {
                                entries_to_process.push((entry_order.order, exec));
                            }
                        }
                    }
                    for (order, exec) in entries_to_process {
                        if ORGANILLO
                            && !self.organillo_allowed(idx, k)
                            && self.positions.long[idx].size == 0.0
                        {
                            continue;
                        }
                        if self.hsl_enabled()
                            && self.hsl_action(LONG, idx) != crate::hsl_intent::Action::Normal
                        {
                            continue;
                        }
                        self.did_fill_long[idx] = true;
                        self.last_increase_fill_timestamp_long[idx] =
                            Some(self.first_timestamp_ms + (k as u64) * self.interval_ms);
                        self.process_entry_fill_long(k, idx, &order, exec)?;
                    }
                }
            }
        }
        if self.trading_enabled.short || self.positions.short.iter().any(|p| p.size != 0.0) {
            for idx in 0..self.n_coins {
                // Process close fills short
                if !self.open_orders.short[idx].closes.is_empty() {
                    let mut closes_to_process = Vec::new();
                    {
                        for close_order in &self.open_orders.short[idx].closes {
                            if let Some(exec) = self.order_fill_execution(k, idx, close_order) {
                                closes_to_process.push((close_order.order, exec));
                            }
                        }
                    }
                    for (order, exec) in closes_to_process {
                        if self.positions.short[idx].size != 0.0 {
                            self.did_fill_short[idx] = true;
                            self.process_close_fill_short(k, idx, &order, exec)?;
                        }
                    }
                }
                // Process entry fills short
                if self.backtest_params.side_activation.short
                    && self.trading_enabled.short
                    && !self.open_orders.short[idx].entries.is_empty()
                {
                    let mut entries_to_process = Vec::new();
                    {
                        for entry_order in &self.open_orders.short[idx].entries {
                            if let Some(exec) = self.order_fill_execution(k, idx, entry_order) {
                                entries_to_process.push((entry_order.order, exec));
                            }
                        }
                    }
                    for (order, exec) in entries_to_process {
                        if ORGANILLO
                            && !self.organillo_allowed(idx, k)
                            && self.positions.short[idx].size == 0.0
                        {
                            continue;
                        }
                        if self.hsl_enabled()
                            && self.hsl_action(SHORT, idx) != crate::hsl_intent::Action::Normal
                        {
                            continue;
                        }
                        self.did_fill_short[idx] = true;
                        self.last_increase_fill_timestamp_short[idx] =
                            Some(self.first_timestamp_ms + (k as u64) * self.interval_ms);
                        self.process_entry_fill_short(k, idx, &order, exec)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// BTC inputs are candle closes. At the opening/fill boundary only the
    /// preceding close is complete; a completed-bar observation admits close k.
    fn completed_btc_price(&self, k: usize, at_bar_close: bool) -> Result<f64, String> {
        let completed_index = if at_bar_close {
            k
        } else {
            k.checked_sub(1)
                .ok_or("opening observation has no completed BTC close")?
        };
        Ok(self.btc_usd_prices[completed_index])
    }

    fn fill_timestamp_ms(&self, k: usize, exec: OrderFillExecution) -> Result<u64, String> {
        let index = (k as u64)
            .checked_add(u64::from(exec.at_bar_close))
            .ok_or("fill index overflow")?;
        self.first_timestamp_ms
            .checked_add(
                index
                    .checked_mul(self.interval_ms)
                    .ok_or("fill timestamp overflow")?,
            )
            .ok_or_else(|| "fill timestamp overflow".into())
    }

    fn unstuck_allowance_diagnostic(&self, side: usize) -> f64 {
        let p = if side == LONG {
            &self.bot_params_master.long
        } else {
            &self.bot_params_master.short
        };
        if !p.unstuck_enabled
            || p.unstuck_loss_allowance_fraction <= 0.0
            || p.total_wallet_exposure_limit_ratio <= 0.0
        {
            return 0.0;
        }
        // A malformed diagnostic remains explicitly invalid; orchestrator input
        // validation rejects it before any order construction.
        crate::hsl_decay::allowance_for(
            self.balance.usd_total_balance,
            p.unstuck_loss_allowance_fraction,
            p.total_wallet_exposure_limit_ratio,
            self.realized_loss_memory.drawdown(),
        )
        .unwrap_or(f64::NAN)
    }

    fn process_close_fill_long(
        &mut self,
        k: usize,
        idx: usize,
        close_fill: &Order,
        exec: OrderFillExecution,
    ) -> Result<(), String> {
        let btc_price = self.completed_btc_price(k, exec.at_bar_close)?;
        self.hsl_before_fill(k, idx, exec)?;
        let core_pre_fill_balance = self.core_raw_account_balance(k, exec.at_bar_close)?;
        let current_position = self.positions.long[idx];
        let mut new_psize = round_(
            current_position.size + close_fill.qty,
            self.exchange_params_list[idx].qty_step,
        );
        let mut adjusted_close_qty = close_fill.qty;
        if new_psize < 0.0 {
            println!("warning: close qty greater than psize long");
            println!("coin: {}", self.backtest_params.coins[idx]);
            println!("new_psize: {}", new_psize);
            println!("close order: {:?}", close_fill);
            println!("bot config: {:?}", self.bp(idx, LONG));
            new_psize = 0.0;
            adjusted_close_qty = -current_position.size;
        }
        let fee_paid = -qty_to_cost(
            adjusted_close_qty,
            exec.price,
            self.exchange_params_list[idx].c_mult,
        ) * exec.fee_fraction;
        let pnl = calc_pnl_long(
            current_position.price,
            exec.price,
            adjusted_close_qty,
            self.exchange_params_list[idx].c_mult,
        );
        self.pnl_cumsum_running += pnl;
        self.pnl_cumsum_max = self.pnl_cumsum_max.max(self.pnl_cumsum_running);
        self.pnl_cumsum_running_net += pnl + fee_paid;
        self.pnl_cumsum_running_net_pside[LONG] += pnl + fee_paid;
        // Forced delisting shares the panic order label but is not an HSL execution.
        if !exec.at_bar_close
            && matches!(close_fill.order_type, OrderType::ClosePanicLong)
        {
            self.record_hard_stop_panic_close_loss(
                LONG,
                idx,
                exec.hsl_origin,
                pnl + fee_paid,
                core_pre_fill_balance,
            );
        }
        let balance_before = self.snapshot_balance();
        self.update_balance(btc_price, pnl, fee_paid);
        let balance_after = self.snapshot_balance();
        self.record_balance_trace(
            k,
            idx,
            "close_long",
            close_fill,
            adjusted_close_qty,
            exec.price,
            pnl,
            fee_paid,
            btc_price,
            balance_before,
            balance_after,
        );

        let current_pprice = current_position.price;
        if new_psize == 0.0 {
            self.positions.long[idx] = Position::default();
        } else {
            self.positions.long[idx].size = new_psize;
        }
        let timestamp_ms = self.fill_timestamp_ms(k, exec)?;
        self.record_core_fill(
            k,
            idx,
            LONG,
            exec,
            current_position.size,
            new_psize,
            adjusted_close_qty,
            core_pre_fill_balance,
            pnl + fee_paid,
        )?;
        if self.core_request.is_none() || !self.backtest_params.metrics_only {
        let wallet_exposure = if new_psize != 0.0 {
            calc_wallet_exposure(
                self.exchange_params_list[idx].c_mult,
                self.balance.usd_total_balance,
                new_psize.abs(),
                current_pprice,
            ) * new_psize.signum()
        } else {
            0.0
        };
        let (twe_long, twe_short, twe_net) = self.compute_twe_components();
        self.fills.push(Fill {
            index: k, // index minute
            timestamp_ms,
            coin: self.backtest_params.coins[idx].clone(), // coin
            pnl,                                           // realized pnl
            fee_paid,                                      // fee paid
            usd_total_balance: self.balance.usd_total_balance,
            btc_cash_wallet: self.balance.btc_cash_wallet,
            usd_cash_wallet: self.balance.usd_cash_wallet,
            btc_price,
            fill_qty: adjusted_close_qty,              // fill qty
            fill_price: exec.price,                    // fill price
            position_size: new_psize,                  // psize after fill
            position_price: current_pprice,            // pprice after fill
            order_type: close_fill.order_type.clone(), // fill type
            liquidity: exec.liquidity.to_string(),
            wallet_exposure,
            twe_long,
            twe_short,
            twe_net,
        });
        }
        self.hsl_after_fill(k, idx, LONG, exec, pnl + fee_paid)?;
        Ok(())
    }

    fn process_close_fill_short(
        &mut self,
        k: usize,
        idx: usize,
        order: &Order,
        exec: OrderFillExecution,
    ) -> Result<(), String> {
        let btc_price = self.completed_btc_price(k, exec.at_bar_close)?;
        self.hsl_before_fill(k, idx, exec)?;
        let core_pre_fill_balance = self.core_raw_account_balance(k, exec.at_bar_close)?;
        let current_position = self.positions.short[idx];
        let mut new_psize = round_(
            current_position.size + order.qty,
            self.exchange_params_list[idx].qty_step,
        );
        let mut adjusted_close_qty = order.qty;
        if new_psize > 0.0 {
            println!("warning: close qty greater than psize short");
            println!("coin: {}", self.backtest_params.coins[idx]);
            println!("new_psize: {}", new_psize);
            println!("close order: {:?}", order);
            new_psize = 0.0;
            adjusted_close_qty = current_position.size.abs();
        }
        let fee_paid = -qty_to_cost(
            adjusted_close_qty,
            exec.price,
            self.exchange_params_list[idx].c_mult,
        ) * exec.fee_fraction;
        let pnl = calc_pnl_short(
            current_position.price,
            exec.price,
            adjusted_close_qty,
            self.exchange_params_list[idx].c_mult,
        );
        self.pnl_cumsum_running += pnl;
        self.pnl_cumsum_max = self.pnl_cumsum_max.max(self.pnl_cumsum_running);
        self.pnl_cumsum_running_net += pnl + fee_paid;
        self.pnl_cumsum_running_net_pside[SHORT] += pnl + fee_paid;
        // Forced delisting shares the panic order label but is not an HSL execution.
        if !exec.at_bar_close
            && matches!(order.order_type, OrderType::ClosePanicShort)
        {
            self.record_hard_stop_panic_close_loss(
                SHORT,
                idx,
                exec.hsl_origin,
                pnl + fee_paid,
                core_pre_fill_balance,
            );
        }
        let balance_before = self.snapshot_balance();
        self.update_balance(btc_price, pnl, fee_paid);
        let balance_after = self.snapshot_balance();
        self.record_balance_trace(
            k,
            idx,
            "close_short",
            order,
            adjusted_close_qty,
            exec.price,
            pnl,
            fee_paid,
            btc_price,
            balance_before,
            balance_after,
        );

        let current_pprice = current_position.price;
        if new_psize == 0.0 {
            self.positions.short[idx] = Position::default();
        } else {
            self.positions.short[idx].size = new_psize;
        }
        let timestamp_ms = self.fill_timestamp_ms(k, exec)?;
        self.record_core_fill(
            k,
            idx,
            SHORT,
            exec,
            current_position.size,
            new_psize,
            adjusted_close_qty,
            core_pre_fill_balance,
            pnl + fee_paid,
        )?;
        if self.core_request.is_none() || !self.backtest_params.metrics_only {
        let wallet_exposure = if new_psize != 0.0 {
            calc_wallet_exposure(
                self.exchange_params_list[idx].c_mult,
                self.balance.usd_total_balance,
                new_psize.abs(),
                current_pprice,
            ) * new_psize.signum()
        } else {
            0.0
        };
        let (twe_long, twe_short, twe_net) = self.compute_twe_components();
        self.fills.push(Fill {
            index: k, // index minute
            timestamp_ms,
            coin: self.backtest_params.coins[idx].clone(), // coin
            pnl,                                           // realized pnl
            fee_paid,                                      // fee paid
            usd_total_balance: self.balance.usd_total_balance,
            btc_cash_wallet: self.balance.btc_cash_wallet,
            usd_cash_wallet: self.balance.usd_cash_wallet,
            btc_price,
            fill_qty: adjusted_close_qty,
            fill_price: exec.price,
            position_size: new_psize,
            position_price: current_pprice,
            order_type: order.order_type.clone(),
            liquidity: exec.liquidity.to_string(),
            wallet_exposure,
            twe_long,
            twe_short,
            twe_net,
        });
        }
        self.hsl_after_fill(k, idx, SHORT, exec, pnl + fee_paid)?;
        Ok(())
    }

    fn process_entry_fill_long(
        &mut self,
        k: usize,
        idx: usize,
        order: &Order,
        exec: OrderFillExecution,
    ) -> Result<(), String> {
        let btc_price = self.completed_btc_price(k, exec.at_bar_close)?;
        self.hsl_before_fill(k, idx, exec)?;
        let core_pre_fill_balance = self.core_raw_account_balance(k, exec.at_bar_close)?;
        let position_size_before = self.positions.long[idx].size;
        // long entry fill
        let fee_paid = -qty_to_cost(order.qty, exec.price, self.exchange_params_list[idx].c_mult)
            * exec.fee_fraction;
        self.pnl_cumsum_running_net += fee_paid;
        self.pnl_cumsum_running_net_pside[LONG] += fee_paid;
        let balance_before = self.snapshot_balance();
        self.update_balance(btc_price, 0.0, fee_paid);
        let balance_after = self.snapshot_balance();
        self.record_balance_trace(
            k,
            idx,
            "entry_long",
            order,
            order.qty,
            exec.price,
            0.0,
            fee_paid,
            btc_price,
            balance_before,
            balance_after,
        );

        let (new_psize, new_pprice) = calc_new_psize_pprice(
            self.positions.long[idx].size,
            self.positions.long[idx].price,
            order.qty,
            exec.price,
            self.exchange_params_list[idx].qty_step,
        );
        self.positions.long[idx].size = new_psize;
        self.positions.long[idx].price = new_pprice;
        let timestamp_ms = self.fill_timestamp_ms(k, exec)?;
        self.record_core_fill(
            k,
            idx,
            LONG,
            exec,
            position_size_before,
            new_psize,
            order.qty,
            core_pre_fill_balance,
            fee_paid,
        )?;
        if self.core_request.is_none() || !self.backtest_params.metrics_only {
        let wallet_exposure = if new_psize != 0.0 {
            calc_wallet_exposure(
                self.exchange_params_list[idx].c_mult,
                self.balance.usd_total_balance,
                new_psize.abs(),
                new_pprice,
            ) * new_psize.signum()
        } else {
            0.0
        };
        let (twe_long, twe_short, twe_net) = self.compute_twe_components();
        self.fills.push(Fill {
            index: k,
            timestamp_ms,
            coin: self.backtest_params.coins[idx].clone(),
            pnl: 0.0,
            fee_paid,
            usd_total_balance: self.balance.usd_total_balance,
            btc_cash_wallet: self.balance.btc_cash_wallet,
            usd_cash_wallet: self.balance.usd_cash_wallet,
            btc_price,
            fill_qty: order.qty,
            fill_price: exec.price,
            position_size: self.positions.long[idx].size,
            position_price: self.positions.long[idx].price,
            order_type: order.order_type.clone(),
            liquidity: exec.liquidity.to_string(),
            wallet_exposure,
            twe_long,
            twe_short,
            twe_net,
        });
        }
        self.hsl_after_fill(k, idx, LONG, exec, fee_paid)?;
        Ok(())
    }

    fn process_entry_fill_short(
        &mut self,
        k: usize,
        idx: usize,
        order: &Order,
        exec: OrderFillExecution,
    ) -> Result<(), String> {
        let btc_price = self.completed_btc_price(k, exec.at_bar_close)?;
        self.hsl_before_fill(k, idx, exec)?;
        let core_pre_fill_balance = self.core_raw_account_balance(k, exec.at_bar_close)?;
        let position_size_before = self.positions.short[idx].size;
        // short entry fill
        let fee_paid = -qty_to_cost(order.qty, exec.price, self.exchange_params_list[idx].c_mult)
            * exec.fee_fraction;
        self.pnl_cumsum_running_net += fee_paid;
        self.pnl_cumsum_running_net_pside[SHORT] += fee_paid;
        let balance_before = self.snapshot_balance();
        self.update_balance(btc_price, 0.0, fee_paid);
        let balance_after = self.snapshot_balance();
        self.record_balance_trace(
            k,
            idx,
            "entry_short",
            order,
            order.qty,
            exec.price,
            0.0,
            fee_paid,
            btc_price,
            balance_before,
            balance_after,
        );
        let (new_psize, new_pprice) = calc_new_psize_pprice(
            self.positions.short[idx].size,
            self.positions.short[idx].price,
            order.qty,
            exec.price,
            self.exchange_params_list[idx].qty_step,
        );
        self.positions.short[idx].size = new_psize;
        self.positions.short[idx].price = new_pprice;
        self.record_core_fill(
            k,
            idx,
            SHORT,
            exec,
            position_size_before,
            new_psize,
            order.qty,
            core_pre_fill_balance,
            fee_paid,
        )?;
        if self.core_request.is_none() || !self.backtest_params.metrics_only {
        let wallet_exposure = if new_psize != 0.0 {
            calc_wallet_exposure(
                self.exchange_params_list[idx].c_mult,
                self.balance.usd_total_balance,
                new_psize.abs(),
                new_pprice,
            ) * new_psize.signum()
        } else {
            0.0
        };
        let (twe_long, twe_short, twe_net) = self.compute_twe_components();
        self.fills.push(Fill {
            index: k,
            timestamp_ms: self.fill_timestamp_ms(k, exec)?,
            coin: self.backtest_params.coins[idx].clone(),
            pnl: 0.0,
            fee_paid,
            usd_total_balance: self.balance.usd_total_balance,
            btc_cash_wallet: self.balance.btc_cash_wallet,
            usd_cash_wallet: self.balance.usd_cash_wallet,
            btc_price,
            fill_qty: order.qty,
            fill_price: exec.price,
            position_size: self.positions.short[idx].size,
            position_price: self.positions.short[idx].price,
            order_type: order.order_type.clone(),
            liquidity: exec.liquidity.to_string(),
            wallet_exposure,
            twe_long,
            twe_short,
            twe_net,
        });
        }
        self.hsl_after_fill(k, idx, SHORT, exec, fee_paid)?;
        Ok(())
    }

    fn update_trailing_prices(&mut self, k: usize) {
        // ----- LONG side -----
        if self.any_trailing_long {
            for (idx, position) in self.positions.long.iter().enumerate() {
                if position.size == 0.0 {
                    continue;
                }
                if !self.trailing_enabled[idx].long {
                    continue;
                }
                if !self.coin_is_valid_at(idx, k) {
                    continue;
                }
                let fill_long = self.did_fill_long[idx];
                let col = self.active_coin_indices[idx];
                let low = self.hlcvs[[k, col, LOW]];
                let high = self.hlcvs[[k, col, HIGH]];
                let close = self.hlcvs[[k, col, CLOSE]];
                let bundle = &mut self.trailing_prices.long[idx];
                if fill_long {
                    reset_trailing_bundle(bundle);
                } else {
                    update_trailing_bundle_with_candle(bundle, high, low, close);
                }
            }
        }

        // ----- SHORT side -----
        if self.any_trailing_short {
            for (idx, position) in self.positions.short.iter().enumerate() {
                if position.size == 0.0 {
                    continue;
                }
                if !self.trailing_enabled[idx].short {
                    continue;
                }
                if !self.coin_is_valid_at(idx, k) {
                    continue;
                }
                let fill_short = self.did_fill_short[idx];
                let col = self.col(idx);
                let low = self.hlcvs[[k, col, LOW]];
                let high = self.hlcvs[[k, col, HIGH]];
                let close = self.hlcvs[[k, col, CLOSE]];
                let bundle = &mut self.trailing_prices.short[idx];
                if fill_short {
                    reset_trailing_bundle(bundle);
                } else {
                    update_trailing_bundle_with_candle(bundle, high, low, close);
                }
            }
        }
    }

    fn order_can_fill(&self, k: usize, idx: usize, order: &Order) -> bool {
        if self.hsl_enabled()
            && matches!(
                order.order_type,
                OrderType::ClosePanicLong | OrderType::ClosePanicShort
            )
        {
            // Protective closes require a real current candle, not entry warmup.
            self.coin_is_valid_at(idx, k)
        } else {
            self.coin_is_tradeable_at(idx, k)
        }
    }

    fn order_filled(&self, k: usize, idx: usize, order: &Order) -> bool {
        if !self.order_can_fill(k, idx, order) {
            return false;
        }
        // check if filled in current candle (pass k+1 to check if will fill in next candle)
        crate::limit_fills::crosses_limit(
            self.hlcvs_value(k, idx, LOW),
            self.hlcvs_value(k, idx, HIGH),
            order.qty,
            order.price,
            self.backtest_params.limit_order_fill_buffer_fraction,
        )
    }

    fn force_close_delisted_positions(&mut self, k: usize) -> Result<(), String> {
        for idx in 0..self.n_coins {
            if self.last_valid_timestamps.get(idx).copied().flatten() != Some(k) {
                continue;
            }
            if !self.coin_is_valid_at(idx, k) {
                continue;
            }

            let mut closed_any = false;
            let long_size = self.positions.long[idx].size;
            if long_size > 0.0 {
                let close_qty = -long_size;
                if let Some(price) = self.market_fill_price_for_qty(k, idx, close_qty) {
                    let order = Order {
                        qty: close_qty,
                        price,
                        order_type: OrderType::ClosePanicLong,
                    };
                    let exec = OrderFillExecution {
                        at_bar_close: true,
                        hsl_origin: None,
                        price,
                        fee_fraction: self.exchange_params_list[idx].taker_fee_fraction,
                        liquidity: "taker",
                    };
                    self.did_fill_long[idx] = true;
                    self.process_close_fill_long(k, idx, &order, exec)?;
                    closed_any = true;
                }
            }

            let short_size = self.positions.short[idx].size;
            if short_size < 0.0 {
                let close_qty = -short_size;
                if let Some(price) = self.market_fill_price_for_qty(k, idx, close_qty) {
                    let order = Order {
                        qty: close_qty,
                        price,
                        order_type: OrderType::ClosePanicShort,
                    };
                    let exec = OrderFillExecution {
                        at_bar_close: true,
                        hsl_origin: None,
                        price,
                        fee_fraction: self.exchange_params_list[idx].taker_fee_fraction,
                        liquidity: "taker",
                    };
                    self.did_fill_short[idx] = true;
                    self.process_close_fill_short(k, idx, &order, exec)?;
                    closed_any = true;
                }
            }

            if closed_any {
                #[cfg(test)]
                self.scripted_forced_close(k, idx, long_size, short_size);
                self.open_orders.long[idx] = OpenOrderBundle::default();
                self.open_orders.short[idx] = OpenOrderBundle::default();
            }
        }
        Ok(())
    }

    fn hard_stop_coin_slot_n_positions(&self, pside: usize) -> usize {
        if self.backtest_params.dynamic_wel_by_tradability {
            match pside {
                LONG => self.effective_n_positions.long,
                SHORT => self.effective_n_positions.short,
                _ => 0,
            }
        } else {
            match pside {
                LONG => self.configured_n_positions.long,
                SHORT => self.configured_n_positions.short,
                _ => 0,
            }
        }
    }

    fn unrealized_pnl_pside(&self, pside: usize, k: usize) -> f64 {
        let mut upnl = 0.0;
        match pside {
            LONG => {
                for (idx, position) in self.positions.long.iter().enumerate() {
                    if position.size == 0.0 {
                        continue;
                    }
                    if !self.coin_is_valid_at(idx, k) {
                        continue;
                    }
                    let current_price = self.hlcvs_value(k, idx, CLOSE);
                    if !current_price.is_finite() {
                        continue;
                    }
                    upnl += calc_pnl_long(
                        position.price,
                        current_price,
                        position.size,
                        self.exchange_params_list[idx].c_mult,
                    );
                }
            }
            SHORT => {
                for (idx, position) in self.positions.short.iter().enumerate() {
                    if position.size == 0.0 {
                        continue;
                    }
                    if !self.coin_is_valid_at(idx, k) {
                        continue;
                    }
                    let current_price = self.hlcvs_value(k, idx, CLOSE);
                    if !current_price.is_finite() {
                        continue;
                    }
                    upnl += calc_pnl_short(
                        position.price,
                        current_price,
                        position.size,
                        self.exchange_params_list[idx].c_mult,
                    );
                }
            }
            _ => unreachable!("invalid pside"),
        }
        upnl
    }

    fn market_fill_price_for_qty(&self, k: usize, idx: usize, qty: f64) -> Option<f64> {
        let close_price = self.hlcvs_value(k, idx, CLOSE).max(f64::EPSILON);
        let price_step = self.exchange_params_list[idx].price_step.max(f64::EPSILON);
        let slippage_fraction = self.backtest_params.market_order_slippage_fraction.max(0.0);
        if qty > 0.0 {
            let slipped = close_price * (1.0 + slippage_fraction);
            Some(round_up(slipped, price_step).max(price_step))
        } else if qty < 0.0 {
            let slipped = close_price * (1.0 - slippage_fraction);
            Some(round_dn(slipped, price_step).max(price_step))
        } else {
            None
        }
    }

    fn market_fill_price(&self, k: usize, idx: usize, order: &Order) -> Option<f64> {
        if !self.order_can_fill(k, idx, order) {
            return None;
        }
        self.market_fill_price_for_qty(k, idx, order.qty)
    }

    fn order_uses_market_execution(&self, _idx: usize, order: &BacktestOrder) -> bool {
        order.execution_type == orchestrator::ExecutionType::Market
    }

    fn order_fill_execution(
        &self,
        k: usize,
        idx: usize,
        order: &BacktestOrder,
    ) -> Option<OrderFillExecution> {
        if self.order_uses_market_execution(idx, order) {
            return self
                .market_fill_price(k, idx, &order.order)
                .map(|price| OrderFillExecution {
                    at_bar_close: false,
                    hsl_origin: order.hsl_origin,
                    price,
                    fee_fraction: self.exchange_params_list[idx].taker_fee_fraction,
                    liquidity: "taker",
                });
        }
        if self.order_filled(k, idx, &order.order) {
            return Some(OrderFillExecution {
                at_bar_close: false,
                hsl_origin: order.hsl_origin,
                price: order.order.price,
                fee_fraction: self.exchange_params_list[idx].maker_fee_fraction,
                liquidity: "maker",
            });
        }
        None
    }

    fn update_open_orders_all(&mut self, k: usize) -> Result<(), String> {
        #[cfg(test)]
        if self.scripted.is_some() {
            return self.scripted_decision(k);
        }
        self.update_open_orders_all_orchestrator(k)
    }

    fn forager_hysteresis_state_from_open_orders(&self) -> ForagerHysteresisState {
        let mut incumbent_long: HashSet<usize> = HashSet::new();
        let mut incumbent_short: HashSet<usize> = HashSet::new();
        for (idx, bundle) in self.open_orders.long.iter().enumerate() {
            let flat = self
                .positions
                .long
                .get(idx)
                .map(|pos| pos.size == 0.0)
                .unwrap_or(true);
            if flat && !bundle.entries.is_empty() {
                incumbent_long.insert(idx);
            }
        }
        for (idx, bundle) in self.open_orders.short.iter().enumerate() {
            let flat = self
                .positions
                .short
                .get(idx)
                .map(|pos| pos.size == 0.0)
                .unwrap_or(true);
            if flat && !bundle.entries.is_empty() {
                incumbent_short.insert(idx);
            }
        }
        ForagerHysteresisState {
            incumbent_long,
            incumbent_short,
        }
    }

    fn compute_ideal_orders(
        &mut self,
        k: usize,
        input: &orchestrator::OrchestratorInput,
    ) -> Result<orchestrator::OrchestratorOutput, String> {
        let mut res = orchestrator::compute_ideal_orders_with_workspace(
            input,
            &mut self.orchestrator_workspace,
        )
        .map_err(|e| format!("orchestrator error at k {}: {:?}", k, e))?;
        if self.hsl_enabled() {
            res.orders.retain(|order| {
                let side = if order.pside == orchestrator::PositionSide::Long {
                    LONG
                } else {
                    SHORT
                };
                self.hsl_action(side, order.symbol_idx) == crate::hsl_intent::Action::Normal
            });
            res.orders.extend(self.hsl_protective_orders(k)?);
        }
        Ok(res)
    }

    #[inline]
    fn backtest_order(&self, o: &orchestrator::ExecutableOrder) -> BacktestOrder {
        let order = Order {
            qty: o.qty,
            price: o.price,
            order_type: o.order_type,
        };
        let side = if o.pside == orchestrator::PositionSide::Long { LONG } else { SHORT };
        let hsl_origin = if matches!(
            order.order_type, OrderType::ClosePanicLong | OrderType::ClosePanicShort
        ) && self.hsl_action(side, o.symbol_idx) == crate::hsl_intent::Action::Panic {
            Some(self.hsl_report.execution_origin(self.hsl_report_key(side, o.symbol_idx))
                .expect("HSL protective order requires its causal origin"))
        } else {
            None
        };
        BacktestOrder {
            order,
            execution_type: o.execution_type,
            hsl_origin,
        }
    }

    fn update_open_orders_all_orchestrator(&mut self, k: usize) -> Result<(), String> {
        let profiling = self.orch_profile.is_some();
        let total_t0 = profiling.then(Instant::now);
        if let Some(p) = self.orch_profile.as_mut() {
            p.steps = p.steps.saturating_add(1);
        }

        let t0 = profiling.then(Instant::now);
        let forager_hysteresis = self.forager_hysteresis_state_from_open_orders();
        self.open_orders.clear_all();
        if let (Some(p), Some(started)) = (self.orch_profile.as_mut(), t0) {
            OrchProfile::add_ns(&mut p.clear_orders_ns, started.elapsed());
        }

        // Backtest-only peek: if next order will fill next candle, expand the full grid.
        // The orchestrator can do this internally when provided `next_candle` in the input.
        let t0 = profiling.then(Instant::now);
        let peek_hints: Option<EntryPeekHints> = None;
        if let (Some(p), Some(started)) = (self.orch_profile.as_mut(), t0) {
            OrchProfile::add_ns(&mut p.peek_hints_ns, started.elapsed());
        }

        let (res, input_update_elapsed, compute_elapsed) = {
            let t0 = profiling.then(Instant::now);
            let input = self.get_orchestrator_input_cached(k, peek_hints, Some(forager_hysteresis));
            let input_update_elapsed = t0.map(|started| started.elapsed());

            let t1 = profiling.then(Instant::now);
            let res = self.compute_ideal_orders(k, &input)?;
            let compute_elapsed = t1.map(|started| started.elapsed());
            self.orchestrator_input_cache = Some(input);
            (res, input_update_elapsed, compute_elapsed)
        };
        if let (Some(p), Some(input_update_elapsed), Some(compute_elapsed)) = (
            self.orch_profile.as_mut(),
            input_update_elapsed,
            compute_elapsed,
        ) {
            OrchProfile::add_ns(&mut p.input_update_ns, input_update_elapsed);
            OrchProfile::add_ns(&mut p.compute_ns, compute_elapsed);
        }

        let t0 = profiling.then(Instant::now);
        self.strategy_input_unavailable_count += res
            .diagnostics
            .warnings
            .iter()
            .filter(|warning| {
                matches!(
                    warning,
                    orchestrator::OrchestratorWarning::StrategyInputUnavailable { .. }
                )
            })
            .count() as u64;
        for o in res.orders {
            let bt_order = self.backtest_order(&o);
            let order = bt_order.order;
            match o.pside {
                orchestrator::PositionSide::Long => {
                    let bundle = &mut self.open_orders.long[o.symbol_idx];
                    if orchestrator::is_close_order_type(order.order_type) {
                        bundle.closes.push(bt_order);
                    } else {
                        bundle.entries.push(bt_order);
                    }
                }
                orchestrator::PositionSide::Short => {
                    let bundle = &mut self.open_orders.short[o.symbol_idx];
                    if orchestrator::is_close_order_type(order.order_type) {
                        bundle.closes.push(bt_order);
                    } else {
                        bundle.entries.push(bt_order);
                    }
                }
            }
        }
        if let (Some(p), Some(started)) = (self.orch_profile.as_mut(), t0) {
            OrchProfile::add_ns(&mut p.distribute_ns, started.elapsed());
        }

        // The orchestrator guarantees deterministic per-symbol entry/close ordering; we preserve
        // insertion order here to avoid any extra per-step sort pass in the backtester.

        self.record_debug_orders_stage(k, "orch_final");

        if let (Some(p), Some(started)) = (self.orch_profile.as_mut(), total_t0) {
            OrchProfile::add_ns(&mut p.total_ns, started.elapsed());
        }
        Ok(())
    }

    fn record_debug_orders_stage(&mut self, k: usize, stage: &'static str) {
        if !DEBUG_DUMP_ORDERS
            || (k > DEBUG_MAX_STEPS
                && DEBUG_EXTRA_WINDOW
                    .map(|(start, end)| k < start || k > end)
                    .unwrap_or(true))
        {
            return;
        }
        if self.debug_writer.is_none() {
            return;
        };

        let want_coin = DEBUG_COIN_FILTER;
        let mut snapshots: Vec<DebugOrderSnapshot> = Vec::new();

        for (idx, bundle) in self.open_orders.long.iter().enumerate() {
            if bundle.entries.is_empty() && bundle.closes.is_empty() {
                continue;
            }
            let coin = self
                .backtest_params
                .coins
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("idx_{idx}"));
            if let Some(w) = want_coin {
                if coin != w {
                    continue;
                }
            }
            let position = self.positions.long[idx];
            let close_price = self.hlcvs_value(k, idx, CLOSE);
            let mut entries = Vec::with_capacity(bundle.entries.len());
            for o in &bundle.entries {
                entries.push(DebugOrder {
                    qty: o.order.qty,
                    price: o.order.price,
                    order_type_id: o.order.order_type.id(),
                    reduce_only: false,
                });
            }
            let mut closes = Vec::with_capacity(bundle.closes.len());
            for o in &bundle.closes {
                closes.push(DebugOrder {
                    qty: o.order.qty,
                    price: o.order.price,
                    order_type_id: o.order.order_type.id(),
                    reduce_only: true,
                });
            }
            let snapshot = DebugOrderSnapshot {
                step: k,
                side: "long",
                idx,
                coin,
                stage,
                pos_size: position.size,
                pos_price: position.price,
                close_price,
                entries,
                closes,
            };
            snapshots.push(snapshot);
        }
        for (idx, bundle) in self.open_orders.short.iter().enumerate() {
            if bundle.entries.is_empty() && bundle.closes.is_empty() {
                continue;
            }
            let coin = self
                .backtest_params
                .coins
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("idx_{idx}"));
            if let Some(w) = want_coin {
                if coin != w {
                    continue;
                }
            }
            let position = self.positions.short[idx];
            let close_price = self.hlcvs_value(k, idx, CLOSE);
            let mut entries = Vec::with_capacity(bundle.entries.len());
            for o in &bundle.entries {
                entries.push(DebugOrder {
                    qty: o.order.qty,
                    price: o.order.price,
                    order_type_id: o.order.order_type.id(),
                    reduce_only: false,
                });
            }
            let mut closes = Vec::with_capacity(bundle.closes.len());
            for o in &bundle.closes {
                closes.push(DebugOrder {
                    qty: o.order.qty,
                    price: o.order.price,
                    order_type_id: o.order.order_type.id(),
                    reduce_only: true,
                });
            }
            let snapshot = DebugOrderSnapshot {
                step: k,
                side: "short",
                idx,
                coin,
                stage,
                pos_size: position.size,
                pos_price: position.price,
                close_price,
                entries,
                closes,
            };
            snapshots.push(snapshot);
        }

        let Some(writer) = self.debug_writer.as_mut() else {
            return;
        };
        for s in &snapshots {
            writer.write_snapshot(s);
        }
    }

    fn rms_directionality_warmup_spans(&self, idx: usize, k: usize) -> Vec<f64> {
        let Some((start, end)) = self.coin_valid_range(idx) else {
            return Vec::new();
        };
        self.rms_directionality[idx]
            .iter()
            .filter(|(span, _)| {
                k <= end
                    && k < start.saturating_add(
                        crate::rms_directionality::warmup_returns(*span)
                            .expect("validated RMS directionality span"),
                    )
            })
            .map(|(span, _)| *span)
            .collect()
    }

    fn update_rms_directionality(&mut self, k: usize) -> Result<(), String> {
        for idx in 0..self.n_coins {
            if self.rms_directionality[idx].is_empty() || !self.coin_is_valid_at(idx, k) {
                continue;
            }
            let close = self.hlcvs_value(k, idx, CLOSE);
            for (_, tracker) in &mut self.rms_directionality[idx] {
                tracker.push_close(close)?;
            }
        }
        self.rms_directionality_step = Some(k);
        Ok(())
    }

    #[inline]
    fn rms_directionality_at(&self, idx: usize, k: usize) -> Vec<(f64, f64)> {
        if self.rms_directionality_step == Some(k) {
            if !self.coin_is_valid_at(idx, k) {
                return Vec::new();
            }
            return self.rms_directionality[idx]
                .iter()
                .filter_map(|(span, tracker)| tracker.score().map(|value| (*span, value)))
                .collect();
        }
        // Standalone snapshots may request another index. Replay that window
        // rather than use a cached score from a different candle.
        let mut out = Vec::new();
        for (span, _) in &self.rms_directionality[idx] {
            let span = *span;
            let n =
                crate::rms_directionality::warmup_returns(span).expect("validated RMS directionality span");
            let (start, end) = self.coin_valid_range(idx).unwrap_or((0, 0));
            if k < start.saturating_add(n) || k > end {
                continue;
            }
            let closes: Vec<f64> = (k - n..=k)
                .map(|j| self.hlcvs_value(j, idx, CLOSE))
                .collect();
            let score = crate::rms_directionality::signed_rms(&closes, span)
                .expect("validated rms_directionality candle window");
            out.push((span, score));
        }
        out
    }

    fn bootstrap_market_ema(
        &self,
        coin: usize,
        k: usize,
        alpha: f64,
        metric: usize,
        span_samples: f64,
    ) -> f64 {
        if alpha <= 0.0 {
            return 0.0;
        }
        crate::utils::ema_bootstrap_f64(
            self.market_ema_samples(coin, k, metric, span_samples),
            alpha,
        )
    }

    fn market_ema_samples(
        &self,
        coin: usize,
        k: usize,
        metric: usize,
        span_samples: f64,
    ) -> impl Iterator<Item = f64> + use<'_, 'a, ORGANILLO> {
        let count = crate::utils::ema_bootstrap_count(span_samples, usize::MAX as u64) as usize;
        let first = self.coin_first_valid_idx[coin];
        let start = k.saturating_add(1).saturating_sub(count).max(first);
        (start..=k).map(move |j| {
            let close = self.hlcvs_value(j, coin, CLOSE);
            let high = self.hlcvs_value(j, coin, HIGH);
            let low = self.hlcvs_value(j, coin, LOW);
            if !(close.is_finite() && high.is_finite() && low.is_finite()) {
                return f64::NAN;
            }
            match metric {
                0 => close,
                1 => self.hlcvs_value(j, coin, VOLUME).max(0.0) * (high + low + close) / 3.0,
                _ if high > 0.0 && low > 0.0 && high >= low => (high / low).ln(),
                _ => f64::NAN,
            }
        })
    }

    fn bootstrap_hour_ema(
        &self,
        coin: usize,
        k: usize,
        alpha: f64,
        span_hours: f64,
    ) -> (f64, f64, f64) {
        if alpha <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        // Replay update_emas's observed hour boundaries, not nominal buckets:
        // floor-based windows overlap crossing candles, the first one-candle
        // window is skipped, and an empty segment retains the latest bucket.
        // Jump directly between boundary observations and keep no sample series.
        let ranges = || {
            let mut last_boundary = self.first_timestamp_ms / 3_600_000 * 3_600_000;
            let mut latest = HourBucket::default();
            std::iter::from_fn(move || loop {
                let next_boundary = last_boundary.checked_add(3_600_000)?;
                let boundary_k =
                    (next_boundary - self.first_timestamp_ms).div_ceil(self.interval_ms) as usize;
                if boundary_k > k {
                    return None;
                }
                let current_ts = self.first_timestamp_ms + boundary_k as u64 * self.interval_ms;
                let window_start = self.first_timestamp_ms.max(last_boundary);
                last_boundary = current_ts / 3_600_000 * 3_600_000;
                let (coin_start, coin_end) = self.coin_valid_range(coin)?;
                if current_ts > window_start + self.interval_ms {
                    let start =
                        ((window_start - self.first_timestamp_ms) / self.interval_ms) as usize;
                    let start = start.max(coin_start);
                    let end = (boundary_k - 1).min(coin_end);
                    if start <= end {
                        let mut high = f64::MIN;
                        let mut low = f64::MAX;
                        let mut seen = false;
                        for j in start..=end {
                            let h = self.hlcvs_value(j, coin, HIGH);
                            let l = self.hlcvs_value(j, coin, LOW);
                            if h.is_finite() && l.is_finite() {
                                high = high.max(h);
                                low = low.min(l);
                                seen = true;
                            }
                        }
                        if seen {
                            latest = HourBucket { high, low };
                        }
                    }
                }
                if latest.high > 0.0 && latest.low > 0.0 {
                    let value = (latest.high / latest.low).ln();
                    if value.is_finite() {
                        return Some(value);
                    }
                }
            })
        };
        // The first pass preserves a latest bucket originating before the
        // retained suffix. The second folds only the bounded observed samples.
        let available = ranges().count();
        let count = crate::utils::ema_bootstrap_count(span_hours, available as u64) as usize;
        crate::utils::ema_bootstrap_bias_corrected_f64(ranges().skip(available - count), alpha)
    }

    /// The first usable planning boundary owns bootstrap. Warmup never reads future bars.
    fn bootstrap_ordinary_emas(&mut self, k: usize) {
        for i in 0..self.n_coins {
            if self.ordinary_ema_bootstrapped[i] || !self.coin_is_tradeable_at(i, k) {
                continue;
            }
            let alphas = self.ema_alphas[i];
            let interval = self.backtest_params.candle_interval_minutes as f64;
            let strategies = &self.strategy_params[i];
            let bots = &self.bot_params[i];
            let band = |rates: [f64; 3], spans: [f64; 3]| {
                std::array::from_fn(|z| {
                    self.bootstrap_market_ema(i, k, rates[z], 0, spans[z] / interval)
                })
            };
            let long = band(alphas.long.alphas, price_spans(&strategies.long));
            let short = band(alphas.short.alphas, price_spans(&strategies.short));
            let unstuck_long = band(alphas.unstuck_long.alphas, unstuck_spans(&bots.long));
            let unstuck_short = band(alphas.unstuck_short.alphas, unstuck_spans(&bots.short));
            let scalars = [
                self.bootstrap_market_ema(
                    i,
                    k,
                    alphas.vol_alpha_long,
                    1,
                    bots.long.forager_volume_ema_span_minutes / interval,
                ),
                self.bootstrap_market_ema(
                    i,
                    k,
                    alphas.vol_alpha_short,
                    1,
                    bots.short.forager_volume_ema_span_minutes / interval,
                ),
                self.bootstrap_market_ema(
                    i,
                    k,
                    alphas.log_range_alpha_long,
                    2,
                    bots.long.forager_log_range_ema_span_minutes / interval,
                ),
                self.bootstrap_market_ema(
                    i,
                    k,
                    alphas.log_range_alpha_short,
                    2,
                    bots.short.forager_log_range_ema_span_minutes / interval,
                ),
            ];
            let minute_state = |params: &StrategyParams, alpha| {
                let span = strategy_log_range_ema_span_minutes(params).unwrap_or(0.0) / interval;
                crate::utils::ema_bootstrap_bias_corrected_f64(
                    self.market_ema_samples(i, k, 2, span),
                    alpha,
                )
            };
            let ranges = [
                minute_state(&strategies.long, alphas.log_range_ema_1m_alpha_long),
                minute_state(&strategies.short, alphas.log_range_ema_1m_alpha_short),
                self.bootstrap_hour_ema(
                    i,
                    k,
                    alphas.log_range_ema_1h_alpha_long,
                    strategy_log_range_ema_span_1h_candles(&strategies.long).unwrap_or(0.0),
                ),
                self.bootstrap_hour_ema(
                    i,
                    k,
                    alphas.log_range_ema_1h_alpha_short,
                    strategy_log_range_ema_span_1h_candles(&strategies.short).unwrap_or(0.0),
                ),
            ];
            let ema = &mut self.emas[i];
            macro_rules! band {
                ($field:ident, $num:ident, $den:ident, $value:expr) => {
                    ema.$field = $value;
                    ema.$num = $value;
                    ema.$den = [1.0; 3];
                };
            }
            band!(long, long_num, long_den, long);
            band!(short, short_num, short_den, short);
            band!(
                unstuck_long,
                unstuck_long_num,
                unstuck_long_den,
                unstuck_long
            );
            band!(
                unstuck_short,
                unstuck_short_num,
                unstuck_short_den,
                unstuck_short
            );
            macro_rules! scalar {
                ($field:ident, $num:ident, $den:ident, $index:expr) => {
                    if scalars[$index].is_finite() {
                        ema.$field = scalars[$index];
                        ema.$num = scalars[$index];
                        ema.$den = 1.0;
                    } else {
                        ema.$den = 0.0;
                    }
                };
            }
            scalar!(vol_long, vol_long_num, vol_long_den, 0);
            scalar!(vol_short, vol_short_num, vol_short_den, 1);
            scalar!(log_range_long, log_range_long_num, log_range_long_den, 2);
            scalar!(log_range_short, log_range_short_num, log_range_short_den, 3);
            (
                ema.log_range_ema_1m_long,
                ema.log_range_ema_1m_long_num,
                ema.log_range_ema_1m_long_den,
            ) = ranges[0];
            (
                ema.log_range_ema_1m_short,
                ema.log_range_ema_1m_short_num,
                ema.log_range_ema_1m_short_den,
            ) = ranges[1];
            (
                ema.log_range_ema_1h_long,
                ema.log_range_ema_1h_long_num,
                ema.log_range_ema_1h_long_den,
            ) = ranges[2];
            (
                ema.log_range_ema_1h_short,
                ema.log_range_ema_1h_short_num,
                ema.log_range_ema_1h_short_den,
            ) = ranges[3];
            self.ordinary_ema_bootstrapped[i] = true;
        }
    }

    fn update_emas(&mut self, k: usize) {
        // Compute/refresh latest 1h bucket on whole-hour boundaries
        let current_ts = self.first_timestamp_ms + (k as u64) * self.interval_ms;
        let hour_boundary = (current_ts / 3_600_000u64) * 3_600_000u64;
        if hour_boundary > self.last_hour_boundary_ms {
            // window is from max(first_ts, last_boundary) to previous minute
            let window_start_ms = self.first_timestamp_ms.max(self.last_hour_boundary_ms);
            if current_ts > window_start_ms + self.interval_ms {
                let start_idx =
                    ((window_start_ms - self.first_timestamp_ms) / self.interval_ms) as usize;
                let end_idx = if k == 0 { 0usize } else { k - 1 };
                if end_idx >= start_idx {
                    for i in 0..self.n_coins {
                        if let Some((coin_start, coin_end)) = self.coin_valid_range(i) {
                            let start = start_idx.max(coin_start);
                            let end = end_idx.min(coin_end);
                            if start > end {
                                continue;
                            }
                            let mut h = f64::MIN;
                            let mut l = f64::MAX;
                            let mut seen = false;
                            for j in start..=end {
                                let high = self.hlcvs_value(j, i, HIGH);
                                let low = self.hlcvs_value(j, i, LOW);
                                if !(high.is_finite() && low.is_finite()) {
                                    continue;
                                }
                                if high > h {
                                    h = high;
                                }
                                if low < l {
                                    l = low;
                                }
                                seen = true;
                            }
                            if !seen {
                                continue;
                            }
                            self.latest_hour[i] = HourBucket { high: h, low: l };
                        }
                    }
                }
            }
            self.last_hour_boundary_ms = hour_boundary;

            // Update hourly log-range EMAs for entry volatility adjustments
            if self.maintained_emas.strategy_log_range_h1[LONG]
                || self.maintained_emas.strategy_log_range_h1[SHORT]
            {
                for i in 0..self.n_coins {
                    if self.coin_valid_range(i).is_none() {
                        continue;
                    }
                    let bucket = &self.latest_hour[i];
                    if bucket.high <= 0.0
                        || bucket.low <= 0.0
                        || !bucket.high.is_finite()
                        || !bucket.low.is_finite()
                    {
                        continue;
                    }
                    let hour_log_range = (bucket.high / bucket.low).ln();
                    let alpha_long = self.ema_alphas[i].log_range_ema_1h_alpha_long;
                    let alpha_short = self.ema_alphas[i].log_range_ema_1h_alpha_short;
                    let emas = &mut self.emas[i];
                    if self.maintained_emas.strategy_log_range_h1[LONG] && alpha_long > 0.0 {
                        emas.log_range_ema_1h_long = crate::utils::update_bias_corrected_ema(
                            hour_log_range,
                            alpha_long,
                            &mut emas.log_range_ema_1h_long_num,
                            &mut emas.log_range_ema_1h_long_den,
                        );
                    }
                    if self.maintained_emas.strategy_log_range_h1[SHORT] && alpha_short > 0.0 {
                        emas.log_range_ema_1h_short = crate::utils::update_bias_corrected_ema(
                            hour_log_range,
                            alpha_short,
                            &mut emas.log_range_ema_1h_short_num,
                            &mut emas.log_range_ema_1h_short_den,
                        );
                    }
                }
            }
        }
        for i in 0..self.n_coins {
            if !self.coin_is_valid_at(i, k) {
                continue;
            }
            let close_price = self.hlcvs_value(k, i, CLOSE);
            if !close_price.is_finite() {
                continue;
            }
            let vol_raw = self.hlcvs_value(k, i, VOLUME);
            let vol_base = if vol_raw.is_finite() {
                f64::max(0.0, vol_raw)
            } else {
                0.0
            };
            let high = self.hlcvs_value(k, i, HIGH);
            let low = self.hlcvs_value(k, i, LOW);
            if !high.is_finite() || !low.is_finite() {
                continue;
            }
            // Convert base volume to quote volume using typical price
            // This matches live bot's get_latest_ema_quote_volume() calculation
            let typical_price = (high + low + close_price) / 3.0;
            let vol = vol_base * typical_price;

            let long_alphas = &self.ema_alphas[i].long.alphas;
            let short_alphas = &self.ema_alphas[i].short.alphas;

            let emas = &mut self.emas[i];

            // price EMAs (3 levels)
            for z in 0..3 {
                emas.unstuck_long[z] = update_adjusted_ema(
                    close_price,
                    self.ema_alphas[i].unstuck_long.alphas[z],
                    &mut emas.unstuck_long_num[z],
                    &mut emas.unstuck_long_den[z],
                );
                emas.unstuck_short[z] = update_adjusted_ema(
                    close_price,
                    self.ema_alphas[i].unstuck_short.alphas[z],
                    &mut emas.unstuck_short_num[z],
                    &mut emas.unstuck_short_den[z],
                );
                emas.long[z] = update_adjusted_ema(
                    close_price,
                    long_alphas[z],
                    &mut emas.long_num[z],
                    &mut emas.long_den[z],
                );
                emas.short[z] = update_adjusted_ema(
                    close_price,
                    short_alphas[z],
                    &mut emas.short_num[z],
                    &mut emas.short_den[z],
                );
            }

            // volume EMAs (single value per pside)
            if self.maintained_emas.volume[LONG] || self.maintained_emas.volume[SHORT] {
                if self.maintained_emas.volume[LONG] {
                    let vol_alpha_long = self.ema_alphas[i].vol_alpha_long;
                    emas.vol_long = update_adjusted_ema(
                        vol,
                        vol_alpha_long,
                        &mut emas.vol_long_num,
                        &mut emas.vol_long_den,
                    );
                }
                if self.maintained_emas.volume[SHORT] {
                    let vol_alpha_short = self.ema_alphas[i].vol_alpha_short;
                    emas.vol_short = update_adjusted_ema(
                        vol,
                        vol_alpha_short,
                        &mut emas.vol_short_num,
                        &mut emas.vol_short_den,
                    );
                }
            }

            // log range metric: ln(high / low)
            if self.maintained_emas.forager_log_range[LONG]
                || self.maintained_emas.forager_log_range[SHORT]
                || self.maintained_emas.strategy_log_range_m1[LONG]
                || self.maintained_emas.strategy_log_range_m1[SHORT]
            {
                let log_range = if high > 0.0 && low > 0.0 {
                    (high / low).ln()
                } else {
                    0.0
                };
                if self.maintained_emas.forager_log_range[LONG] {
                    emas.log_range_long = update_adjusted_ema(
                        log_range,
                        self.ema_alphas[i].log_range_alpha_long,
                        &mut emas.log_range_long_num,
                        &mut emas.log_range_long_den,
                    );
                }
                if self.maintained_emas.forager_log_range[SHORT] {
                    emas.log_range_short = update_adjusted_ema(
                        log_range,
                        self.ema_alphas[i].log_range_alpha_short,
                        &mut emas.log_range_short_num,
                        &mut emas.log_range_short_den,
                    );
                }
                let valid_strategy_range =
                    high.is_finite() && low.is_finite() && high > 0.0 && low > 0.0 && high >= low;
                if valid_strategy_range && self.maintained_emas.strategy_log_range_m1[LONG] {
                    let alpha = self.ema_alphas[i].log_range_ema_1m_alpha_long;
                    if alpha > 0.0 {
                        emas.log_range_ema_1m_long = crate::utils::update_bias_corrected_ema(
                            log_range,
                            alpha,
                            &mut emas.log_range_ema_1m_long_num,
                            &mut emas.log_range_ema_1m_long_den,
                        );
                    }
                }
                if valid_strategy_range && self.maintained_emas.strategy_log_range_m1[SHORT] {
                    let alpha = self.ema_alphas[i].log_range_ema_1m_alpha_short;
                    if alpha > 0.0 {
                        emas.log_range_ema_1m_short = crate::utils::update_bias_corrected_ema(
                            log_range,
                            alpha,
                            &mut emas.log_range_ema_1m_short_num,
                            &mut emas.log_range_ema_1m_short_den,
                        );
                    }
                }
            }
        }
    }

    pub fn strategy_equity_series_for_artifacts(&self) -> &[f64] {
        &self.strategy_equity_series
    }

}

fn unstuck_spans(bot: &BotParams) -> [f64; 3] {
    let mut spans = [
        bot.unstuck_ema_span_0_minutes,
        bot.unstuck_ema_span_1_minutes,
        (bot.unstuck_ema_span_0_minutes * bot.unstuck_ema_span_1_minutes).sqrt(),
    ];
    spans.sort_by(f64::total_cmp);
    spans
}

fn calc_ema_alphas(
    bot_params_pair: &BotParamsPair,
    strategy_params_pair: &StrategyParamsPair,
    interval: u64,
) -> EmaAlphas {
    let interval_f = interval as f64;
    let clamp_alpha = |alpha: f64| {
        if !alpha.is_finite() {
            0.0
        } else if alpha < 0.0 {
            0.0
        } else if alpha > 1.0 {
            1.0
        } else {
            alpha
        }
    };

    // EMA spans are in minutes. Divide by interval to get number of candle periods.
    let ema_spans_long = price_spans(&strategy_params_pair.long);
    let ema_spans_short = price_spans(&strategy_params_pair.short);

    // Price EMAs - spans are in minutes, convert to candle periods
    let ema_alphas_long = ema_spans_long.map(|x| clamp_alpha(2.0 / (x / interval_f + 1.0)));
    let ema_alphas_short = ema_spans_short.map(|x| clamp_alpha(2.0 / (x / interval_f + 1.0)));

    EmaAlphas {
        long: Alphas {
            alphas: ema_alphas_long,
        },
        short: Alphas {
            alphas: ema_alphas_short,
        },
        unstuck_long: Alphas {
            alphas: unstuck_spans(&bot_params_pair.long)
                .map(|x| clamp_alpha(2.0 / (x / interval_f + 1.0))),
        },
        unstuck_short: Alphas {
            alphas: unstuck_spans(&bot_params_pair.short)
                .map(|x| clamp_alpha(2.0 / (x / interval_f + 1.0))),
        },
        // EMA spans for the volume/log range filters (alphas precomputed from spans)
        vol_alpha_long: clamp_alpha(
            2.0 / (bot_params_pair.long.forager_volume_ema_span_minutes as f64 / interval_f + 1.0),
        ),
        vol_alpha_short: clamp_alpha(
            2.0 / (bot_params_pair.short.forager_volume_ema_span_minutes as f64 / interval_f + 1.0),
        ),
        log_range_alpha_long: clamp_alpha(
            2.0 / (bot_params_pair.long.forager_log_range_ema_span_minutes as f64 / interval_f + 1.0),
        ),
        log_range_alpha_short: clamp_alpha(
            2.0 / (bot_params_pair.short.forager_log_range_ema_span_minutes as f64 / interval_f + 1.0),
        ),
        log_range_ema_1m_alpha_long: {
            let span =
                strategy_log_range_ema_span_minutes(&strategy_params_pair.long).unwrap_or(0.0);
            if span > 0.0 {
                clamp_alpha(2.0 / (span / interval_f + 1.0))
            } else {
                0.0
            }
        },
        log_range_ema_1m_alpha_short: {
            let span =
                strategy_log_range_ema_span_minutes(&strategy_params_pair.short).unwrap_or(0.0);
            if span > 0.0 {
                clamp_alpha(2.0 / (span / interval_f + 1.0))
            } else {
                0.0
            }
        },
        // Note: entry_volatility spans are in HOURS and computed from hourly buckets,
        // so they do NOT need interval adjustment (hourly buckets are calendar-based)
        log_range_ema_1h_alpha_long: {
            let span =
                strategy_log_range_ema_span_1h_candles(&strategy_params_pair.long).unwrap_or(0.0);
            if span > 0.0 {
                2.0 / (span.max(1.0) + 1.0)
            } else {
                0.0
            }
        },
        log_range_ema_1h_alpha_short: {
            let span =
                strategy_log_range_ema_span_1h_candles(&strategy_params_pair.short).unwrap_or(0.0);
            if span > 0.0 {
                2.0 / (span.max(1.0) + 1.0)
            } else {
                0.0
            }
        },
    }
}

#[cfg(test)]
mod tests {
    include!("backtest_activation_tests.rs");
    use super::*;
    use crate::strategies::{
        TrailingMartingaleCloseParams, TrailingMartingaleEntryParams, TrailingMartingaleParams,
    };
    use crate::types::EquityHardStopLossConfig;
    use ndarray::{Array1, Array3};
    use std::fs;

    #[test]
    fn optional_btc_requires_a_wholly_absent_benchmark_and_a_usd_wallet() {
        let missing = Array1::from_vec(vec![f64::NAN; 3]);
        assert!(validate_btc_prices(missing.view(), 0.0).is_ok());
        assert!(validate_btc_prices(missing.view(), -0.5).is_ok());
        assert!(validate_btc_prices(missing.view(), 0.5).is_err());
        assert!(validate_btc_prices(missing.view(), f64::NAN).is_err());
        for values in [vec![1.0, f64::NAN, 2.0], vec![0.0; 3], vec![f64::INFINITY; 3], vec![]] {
            assert!(validate_btc_prices(Array1::from_vec(values).view(), 0.0).is_err());
        }
        assert!(validate_btc_prices(Array1::from_vec(vec![1.0, 2.0, 3.0]).view(), 0.5).is_ok());
    }

    fn tm_params_for_ema_tests(bot_params: &BotParams) -> TrailingMartingaleParams {
        TrailingMartingaleParams {
            log_range_ema_span_1h_candles: bot_params.entry_log_range_ema_span_1h_candles,
            log_range_ema_span_minutes: bot_params.entry_log_range_ema_span_minutes,
            entry: TrailingMartingaleEntryParams {
                ema_span_0_minutes: bot_params.ema_span_0_minutes,
                ema_span_1_minutes: bot_params.ema_span_1_minutes,
                reentry_qty_multiplier: bot_params.entry_grid_reentry_qty_multiplier,
                ema_gate_mode: crate::strategies::EmaGateMode::Initial,
                initial_ema_distance_fraction: bot_params.entry_initial_ema_distance_fraction,
                initial_qty_fraction: bot_params.entry_initial_qty_fraction,
                threshold_base: bot_params.entry_grid_threshold_base,
                threshold_exposure_ratio_slope: bot_params.entry_exposure_ratio_slope,
                threshold_log_range_1h_slope: bot_params.entry_log_range_1h_slope,
                threshold_log_range_1m_slope: bot_params.entry_log_range_1m_slope,
                retracement_base: bot_params.entry_trailing_retracement_base,
                retracement_exposure_ratio_slope: bot_params.entry_exposure_ratio_slope,
                retracement_log_range_1h_slope: bot_params.entry_log_range_1h_slope,
                retracement_log_range_1m_slope: bot_params.entry_log_range_1m_slope,
            },
            close: TrailingMartingaleCloseParams {
                qty_fraction: bot_params.close_grid_qty_fraction,
                threshold_base: bot_params.close_trailing_threshold_base,
                threshold_log_range_1h_slope: bot_params.close_log_range_1h_slope,
                threshold_log_range_1m_slope: bot_params.close_log_range_1m_slope,
                retracement_base: bot_params.close_trailing_retracement_base,
                retracement_log_range_1h_slope: bot_params.close_log_range_1h_slope,
                retracement_log_range_1m_slope: bot_params.close_log_range_1m_slope,
                ..Default::default()
            },
        }
    }

    fn strategy_pair_for_ema_tests(bot_params: &BotParamsPair) -> StrategyParamsPair {
        StrategyParamsPair {
            long: StrategyParams::TrailingMartingale(tm_params_for_ema_tests(&bot_params.long)),
            short: StrategyParams::TrailingMartingale(tm_params_for_ema_tests(&bot_params.short)),
        }
    }

    pub(super) fn ordinary_ema_fixture_params(n: usize, interval: u64) -> BacktestParams {
        BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![n - 1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 1,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            candle_interval_minutes: interval,
        }
    }

    #[test]
    fn strategy_initialization_rejects_invalid_price_bands_before_sorting() {
        let bot = BotParamsPair::default();
        let mut raw = test_strategy_params_pair_value_from_flat(&bot);
        for (a, b, field) in [
            (0.0, 0.0, "ema_span_0_minutes"),
            (-1.0, -2.0, "ema_span_0_minutes"),
            (1.25, -2.0, "ema_span_1_minutes"),
            (1e300, 1e300, "geometric mean"),
            (1e-300, 1e-300, "geometric mean"),
        ] {
            raw.short["entry"]["ema_span_0_minutes"] = serde_json::json!(a);
            raw.short["entry"]["ema_span_1_minutes"] = serde_json::json!(b);
            let err = parse_strategy_params_pair(
                crate::strategies::StrategyKind::TrailingMartingale,
                &raw,
                &bot,
            )
            .unwrap_err();
            assert!(err.contains("short") && err.contains(field), "{err}");
        }
    }

    #[test]
    fn ordinary_ema_bootstrap_is_causal_then_consumes_each_suffix_once() {
        let mut data = Array3::from_elem((4, 1, 4), 1.0);
        for (k, close) in [2.0, 4.0, 8.0, 999.0].into_iter().enumerate() {
            for metric in [HIGH, LOW, CLOSE] {
                data[[k, 0, metric]] = close;
            }
        }
        let btc = Array1::from_elem(4, 20_000.0);
        let mut pair = BotParamsPair::default();
        pair.long.ema_span_0_minutes = 3.0;
        pair.long.ema_span_1_minutes = 3.0;
        pair.long.unstuck_ema_span_0_minutes = 3.0;
        pair.long.unstuck_ema_span_1_minutes = 3.0;
        let params = ordinary_ema_fixture_params(4, 1);
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![pair.clone()],
            vec![ExchangeParams::default()],
            &params,
        );
        bt.bootstrap_ordinary_emas(1);
        assert!((bt.emas[0].long[0] - 10.0 / 3.0).abs() < 1e-12);
        assert_eq!(bt.emas[0].long, bt.emas[0].unstuck_long);
        bt.update_emas(2);
        assert!((bt.emas[0].long[0] - 17.0 / 3.0).abs() < 1e-12);
        bt.bootstrap_ordinary_emas(2);
        assert!((bt.emas[0].long[0] - 17.0 / 3.0).abs() < 1e-12);
        let mut run = Backtest::new(
            data.view(),
            btc.view(),
            vec![pair],
            vec![ExchangeParams::default()],
            &params,
        );
        run.run().unwrap();
        // The normal first planning boundary is k=2. It uses the three
        // completed samples and cannot see the future 999-valued candle.
        assert!(run.ordinary_ema_bootstrapped[0]);
        assert!((run.emas[0].long[0] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn flat_strategy_range_records_deferral_and_preserves_hsl_panic_close() {
        let n = 6;
        let mut data = Array3::from_elem((n, 1, 4), 100.0);
        // Flat candles can gap between minutes, triggering HSL with zero minute range.
        for column in [HIGH, LOW, CLOSE] {
            data[[2, 0, column]] = 10.0;
        }
        let btc = Array1::from_elem(n, 20_000.0);
        let mut pair = BotParamsPair::default();
        for bp in [&mut pair.long, &mut pair.short] {
            bp.n_positions = 1;
            bp.total_wallet_exposure_limit_ratio = 1.0;
            bp.ema_span_0_minutes = 1.0;
            bp.ema_span_1_minutes = 2.0;
            bp.entry_log_range_ema_span_minutes = 3.0;
            bp.entry_log_range_1m_slope = 1.0;
        }
        let mut params = ordinary_ema_fixture_params(n, 1);
        params.equity_hard_stop_loss.hsl.as_mut().unwrap().sides[LONG] = hsl_runtime::Policy {
            enabled: true,
            drawdown_threshold_fraction: 0.005,
            memory_ema_span_minutes: 3.0,
            drawdown_fraction_ema_span_minutes: 1.0,
            ..Default::default()
        };
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![pair],
            vec![ExchangeParams::default()],
            &params,
        );
        bt.bootstrap_ordinary_emas(1);
        let order = Order {
            qty: 1.0,
            price: 100.0,
            order_type: OrderType::EntryInitialNormalLong,
        };
        let execution = OrderFillExecution {
            hsl_origin: None,
            at_bar_close: false,
            price: 100.0,
            fee_fraction: 0.0,
            liquidity: "maker",
        };
        bt.process_entry_fill_long(1, 0, &order, execution).unwrap();
        bt.update_hsl(1).unwrap();
        bt.update_open_orders_all_orchestrator(1).unwrap();
        assert!(bt.strategy_input_unavailable_count > 0);
        bt.update_emas(2);
        assert_eq!(bt.emas[0].log_range_ema_1m_long, 0.0);
        bt.update_hsl(2).unwrap();
        bt.update_open_orders_all_orchestrator(2).unwrap();
        assert!(bt.open_orders.long[0]
            .closes
            .iter()
            .any(|o| o.order.order_type == OrderType::ClosePanicLong));
    }

    #[test]
    fn minute_strategy_range_retains_bias_correction_across_bootstrap() {
        let mut data = Array3::from_elem((4, 1, 4), 1.0);
        data[[1, 0, HIGH]] = 2.0;
        data[[2, 0, HIGH]] = 4.0;
        let btc = Array1::from_elem(4, 20_000.0);
        let mut pair = BotParamsPair::default();
        pair.long.entry_log_range_ema_span_minutes = 3.0;
        pair.long.entry_log_range_1m_slope = 1.0;
        let params = ordinary_ema_fixture_params(4, 1);
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![pair],
            vec![ExchangeParams::default()],
            &params,
        );
        bt.bootstrap_ordinary_emas(1);
        assert_eq!(bt.emas[0].log_range_ema_1m_long_den, 0.75);
        assert!((bt.emas[0].log_range_ema_1m_long - 2.0_f64.ln() / 1.5).abs() < 1e-12);
        bt.update_emas(2);
        assert!((bt.emas[0].log_range_ema_1m_long - 10.0 / 7.0 * 2.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn ordinary_hour_ema_bootstrap_preserves_completed_bucket_cadence() {
        let n = 182;
        let mut data = Array3::from_elem((n, 1, 4), 1.0);
        for k in 0..n {
            data[[k, 0, HIGH]] = if k < 60 {
                2.0
            } else if k < 120 {
                4.0
            } else if k < 180 {
                128.0
            } else {
                256.0
            };
        }
        let btc = Array1::from_elem(n, 20_000.0);
        let params = ordinary_ema_fixture_params(n, 1);
        let mut pair = BotParamsPair::default();
        pair.long.entry_log_range_ema_span_1h_candles = 3.0;
        pair.long.entry_log_range_1h_slope = 1.0;
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![pair],
            vec![ExchangeParams::default()],
            &params,
        );
        for k in 1..=120 {
            bt.update_emas(k);
        }
        bt.bootstrap_ordinary_emas(120);
        let seed = 5.0 / 3.0 * 2.0_f64.ln();
        assert!((bt.emas[0].log_range_ema_1h_long - seed).abs() < 1e-12);
        for k in 121..180 {
            bt.update_emas(k);
        }
        assert_eq!(bt.emas[0].log_range_ema_1h_long, seed);
        bt.update_emas(180);
        // Three completed buckets carry normalized weights 1:2:4.
        assert!((bt.emas[0].log_range_ema_1h_long - 33.0 / 7.0 * 2.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn ordinary_hour_bootstrap_preserves_crossing_candle_overlap_and_cutoff() {
        let n = 20;
        let mut data = Array3::from_elem((n, 1, 4), 1.0);
        for j in 0..n {
            data[[j, 0, HIGH]] = 101.0;
            data[[j, 0, LOW]] = 99.0;
        }
        // The 00:56 candle belongs to both native observation windows ending
        // at 01:03 and 02:06; aggregated candles cannot be split at 01:00.
        data[[8, 0, HIGH]] = 200.0;
        data[[8, 0, LOW]] = 50.0;
        // Neither the current boundary candle nor a future candle is hourly input.
        data[[18, 0, HIGH]] = 1.0e8;
        data[[19, 0, HIGH]] = 1.0e12;
        let btc = Array1::from_elem(n, 20_000.0);
        let params = ordinary_ema_fixture_params(n, 7);
        let mut pair = BotParamsPair::default();
        pair.long.entry_log_range_ema_span_1h_candles = 1.0;
        pair.long.entry_log_range_1h_slope = 1.0;
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![pair],
            vec![ExchangeParams::default()],
            &params,
        );
        for j in 1..=18 {
            bt.update_emas(j);
        }
        assert_eq!(bt.latest_hour[0].high, 200.0);
        assert_eq!(bt.latest_hour[0].low, 50.0);
        assert!((bt.emas[0].log_range_ema_1h_long - 4.0_f64.ln()).abs() < 1e-12);
        assert!((bt.bootstrap_hour_ema(0, 18, 0.5, 3.0).0 - 4.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn ordinary_hour_bootstrap_preserves_initial_single_candle_skip() {
        for (interval, first_timestamp_ms, k) in [(1, 59 * 60_000, 2), (60, 0, 3)] {
            let n = k + 2;
            let mut data = Array3::from_elem((n, 1, 4), 1.0);
            for j in 0..n {
                data[[j, 0, HIGH]] = 110.0;
                data[[j, 0, LOW]] = 90.0;
            }
            let btc = Array1::from_elem(n, 20_000.0);
            let mut params = ordinary_ema_fixture_params(n, interval);
            params.first_timestamp_ms = first_timestamp_ms;
            let mut pair = BotParamsPair::default();
            pair.long.entry_log_range_ema_span_1h_candles = 3.0;
            pair.long.entry_log_range_1h_slope = 1.0;
            let mut bt = Backtest::new(
                data.view(),
                btc.view(),
                vec![pair],
                vec![ExchangeParams::default()],
                &params,
            );
            for j in 1..=k {
                bt.update_emas(j);
            }
            assert_eq!(bt.latest_hour[0].high, 0.0);
            assert!(bt.bootstrap_hour_ema(0, k, 0.5, 3.0).0.is_nan());
        }
    }

    fn hour_basis_fixture_pair() -> BotParamsPair {
        let mut pair = BotParamsPair::default();
        pair.long.n_positions = 1;
        pair.long.total_wallet_exposure_limit_ratio = 1.0;
        pair.long.wallet_exposure_limit_ratio = 1.0;
        pair.long.ema_span_0_minutes = 1.0;
        pair.long.ema_span_1_minutes = 1.0;
        pair.long.entry_initial_qty_fraction = 0.1;
        pair.long.entry_grid_threshold_base = 0.02;
        pair.long.entry_log_range_ema_span_1h_candles = 3.0;
        pair.long.entry_log_range_1h_slope = 1.0;
        pair.long.close_grid_qty_fraction = 1.0;
        pair.long.close_trailing_threshold_base = 0.01;
        pair
    }

    fn hour_basis_fixture_data(n: usize) -> Array3<f64> {
        let mut data = Array3::from_elem((n, 1, 4), 1.0);
        for k in 0..n {
            data[[k, 0, HIGH]] = 110.0;
            data[[k, 0, LOW]] = 90.0;
            data[[k, 0, CLOSE]] = 100.0;
        }
        data
    }

    #[test]
    fn ordinary_hour_basis_missing_reaches_planner_in_both_snapshot_paths() {
        let n = 6;
        let data = hour_basis_fixture_data(n);
        let btc = Array1::from_elem(n, 20_000.0);
        let params = ordinary_ema_fixture_params(n, 60);
        for cached in [false, true] {
            let mut bt = Backtest::new(
                data.view(),
                btc.view(),
                vec![hour_basis_fixture_pair()],
                vec![ExchangeParams::default()],
                &params,
            );
            // Exercise a previously populated cache as well as the fresh builder.
            if cached {
                bt.orchestrator_input_cache =
                    Some(bt.build_orchestrator_input_iter(0, None, None, 0..1));
            }
            for k in 1..=3 {
                bt.update_emas(k);
            }
            bt.bootstrap_ordinary_emas(3);
            assert_eq!(bt.emas[0].log_range_ema_1h_long_den, 0.0);
            let input = if cached {
                bt.get_orchestrator_input_cached(3, None, None)
            } else {
                bt.build_orchestrator_input_iter(3, None, None, 0..1)
            };
            assert!(
                matches!(
                    orchestrator::compute_ideal_orders(&input),
                    Err(orchestrator::OrchestratorError::MissingEma { symbol_idx: 0 })
                ),
                "cached={cached}: an unobserved hourly range must not become a zero-valued input"
            );
            assert!(input.symbols[0].emas.h1.log_range.is_empty());
        }
    }

    #[test]
    fn ordinary_hour_basis_aligned_hour_candles_fail_at_actual_planning_boundary() {
        let n = 6;
        let data = hour_basis_fixture_data(n);
        let btc = Array1::from_elem(n, 20_000.0);
        let params = ordinary_ema_fixture_params(n, 60);
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![hour_basis_fixture_pair()],
            vec![ExchangeParams::default()],
            &params,
        );
        let error = bt
            .run()
            .err()
            .expect("no native hourly bucket can be observed at this cadence");
        assert!(error.contains("MissingEma"), "{error}");
    }

    #[test]
    fn ordinary_hour_basis_recovers_after_real_bucket_in_both_snapshot_paths() {
        let n = 64;
        let data = hour_basis_fixture_data(n);
        let btc = Array1::from_elem(n, 20_000.0);
        let mut params = ordinary_ema_fixture_params(n, 1);
        params.first_timestamp_ms = 59 * 60_000;
        let mut pair = hour_basis_fixture_pair();
        // Equal spans must keep their established lookup ordering on cache refresh.
        pair.short = pair.long.clone();
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![pair],
            vec![ExchangeParams::default()],
            &params,
        );
        for k in 1..=2 {
            bt.update_emas(k);
        }
        bt.bootstrap_ordinary_emas(2);
        let first = bt.get_orchestrator_input_cached(2, None, None);
        assert!(matches!(
            orchestrator::compute_ideal_orders(&first),
            Err(orchestrator::OrchestratorError::MissingEma { symbol_idx: 0 })
        ));
        assert!(first.symbols[0].emas.h1.log_range.is_empty());
        bt.orchestrator_input_cache = Some(first);
        for k in 3..=61 {
            bt.update_emas(k);
        }
        let expected = (110.0_f64 / 90.0).ln();
        assert!(bt.emas[0].log_range_ema_1h_long_den > 0.0);
        let fresh = bt.build_orchestrator_input_iter(61, None, None, 0..1);
        let cached = bt.get_orchestrator_input_cached(61, None, None);
        for input in [&fresh, &cached] {
            let hourly = &input.symbols[0].emas.h1.log_range;
            assert_eq!(hourly.len(), 2);
            assert_eq!(hourly[0].0, 3.0);
            assert_eq!(hourly[1].0, 3.0);
            assert!((hourly[0].1 - expected).abs() < 1e-12);
            assert!((hourly[1].1 - expected).abs() < 1e-12);
            assert!(!orchestrator::compute_ideal_orders(input)
                .unwrap()
                .orders
                .is_empty());
        }
        assert_eq!(
            fresh.symbols[0].emas.h1.log_range,
            cached.symbols[0].emas.h1.log_range
        );
        bt.orchestrator_input_cache = Some(cached);
        let repeat = bt.get_orchestrator_input_cached(61, None, None);
        assert_eq!(
            repeat.symbols[0].emas.h1.log_range,
            fresh.symbols[0].emas.h1.log_range
        );
    }

    #[test]
    fn orchestrator_uses_maintained_emas_when_spans_match_idle_accumulators() {
        let n = 121;
        let mut data = Array3::zeros((n, 1, 4));
        for k in 0..n {
            let spread = if k < 60 { 1.0 } else { 5.0 };
            data[[k, 0, HIGH]] = 100.0 + spread;
            data[[k, 0, LOW]] = 100.0 - spread;
            data[[k, 0, CLOSE]] = 100.0;
            data[[k, 0, VOLUME]] = 100.0 + k as f64;
        }
        let btc = Array1::from_elem(n, 20_000.0);
        let params = ordinary_ema_fixture_params(n, 1);
        let mut pair = hour_basis_fixture_pair();
        pair.short = pair.long.clone();
        pair.long.forager_volume_ema_span_minutes = 10.0;
        pair.short.forager_volume_ema_span_minutes = 10.0;
        pair.long.forager_score_weights.volume = 0.0;
        pair.short.forager_score_weights.volume = 1.0;
        pair.long.forager_score_weights.log_range = 0.0;
        pair.short.forager_score_weights.log_range = 0.0;
        pair.long.forager_log_range_ema_span_minutes = 20.0;
        pair.short.forager_log_range_ema_span_minutes = 10.0;
        pair.long.entry_log_range_ema_span_minutes = 10.0;
        pair.long.entry_log_range_1m_slope = 1.0;
        pair.long.entry_log_range_1h_slope = 0.0;

        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![pair],
            vec![ExchangeParams::default()],
            &params,
        );
        // Bootstrap also seeds the idle accumulators. Only the maintained
        // ones follow later candles, so the values diverge after this boundary.
        bt.bootstrap_ordinary_emas(60);
        bt.orchestrator_input_cache = Some(bt.build_orchestrator_input_iter(60, None, None, 0..1));
        for k in 61..n {
            bt.update_emas(k);
        }

        let fresh = bt.build_orchestrator_input_iter(120, None, None, 0..1);
        let cached = bt.get_orchestrator_input_cached(120, None, None);
        let ema = &bt.emas[0];
        let first_by_span = |values: &[(f64, f64)], span: f64| {
            values
                .iter()
                .find(|(key, _)| *key == span)
                .map(|(_, value)| *value)
        };
        let hourly_span = bt.bot_params[0].short.entry_log_range_ema_span_1h_candles;
        for input in [&fresh, &cached] {
            let emas = &input.symbols[0].emas;
            assert_eq!(
                [
                    first_by_span(&emas.m1.volume, 10.0),
                    first_by_span(&emas.m1.log_range, 10.0),
                    first_by_span(&emas.h1.log_range, hourly_span),
                ],
                [
                    Some(ema.vol_short),
                    Some(ema.log_range_ema_1m_long),
                    Some(ema.log_range_ema_1h_short),
                ],
                "first volume, minute log-range, and hourly log-range values by span"
            );
        }
    }

    #[test]
    fn ordinary_hour_basis_cache_keeps_spans_when_only_one_side_has_known_state() {
        let n = 62;
        // A measured zero range is valid and must remain distinct from no basis.
        let data = Array3::from_elem((n, 1, 4), 100.0);
        let btc = Array1::from_elem(n, 20_000.0);
        let params = ordinary_ema_fixture_params(n, 1);
        let mut pair = hour_basis_fixture_pair();
        pair.short = pair.long.clone();
        pair.short.entry_log_range_ema_span_1h_candles = 5.0;
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![pair],
            vec![ExchangeParams::default()],
            &params,
        );
        for k in 1..=60 {
            bt.update_emas(k);
        }
        bt.bootstrap_ordinary_emas(60);
        let known_denominator = bt.emas[0].log_range_ema_1h_long_den;
        assert!(known_denominator > 0.0);
        assert_eq!(bt.emas[0].log_range_ema_1h_long, 0.0);
        let initial = bt.get_orchestrator_input_cached(60, None, None);
        assert_eq!(
            initial.symbols[0].emas.h1.log_range,
            vec![(3.0, 0.0), (5.0, 0.0)]
        );
        bt.orchestrator_input_cache = Some(initial);
        // The transport must not attach the short value to the long span when
        // one state is unavailable, or leave stale tuples in an existing cache.
        for (denominator, value, known) in [
            (0.0, 0.0, false),
            (known_denominator, 0.0, true),
            (known_denominator, f64::NAN, false),
        ] {
            bt.emas[0].log_range_ema_1h_long_den = denominator;
            bt.emas[0].log_range_ema_1h_long = value;
            let fresh = bt.build_orchestrator_input_iter(60, None, None, 0..1);
            let cached = bt.get_orchestrator_input_cached(60, None, None);
            let expected = if known {
                vec![(3.0, 0.0), (5.0, 0.0)]
            } else {
                vec![(5.0, 0.0)]
            };
            for input in [&fresh, &cached] {
                assert_eq!(input.symbols[0].emas.h1.log_range, expected);
                let result = orchestrator::compute_ideal_orders(input);
                if known {
                    assert!(!result.unwrap().orders.is_empty());
                } else {
                    assert!(matches!(
                        result,
                        Err(orchestrator::OrchestratorError::MissingEma { symbol_idx: 0 })
                    ));
                }
            }
            bt.orchestrator_input_cache = Some(cached);
        }
    }

    #[test]
    fn ordinary_hour_basis_absence_preserves_unconsumed_close_and_disabled_side() {
        let n = 6;
        let data = hour_basis_fixture_data(n);
        let btc = Array1::from_elem(n, 20_000.0);
        let params = ordinary_ema_fixture_params(n, 60);
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![hour_basis_fixture_pair()],
            vec![ExchangeParams::default()],
            &params,
        );
        for k in 1..=3 {
            bt.update_emas(k);
        }
        bt.bootstrap_ordinary_emas(3);
        for cached in [false, true] {
            let mut input = if cached {
                bt.get_orchestrator_input_cached(3, None, None)
            } else {
                bt.build_orchestrator_input_iter(3, None, None, 0..1)
            };
            input.symbols[0].long.mode = Some(orchestrator::TradingMode::Manual);
            assert!(orchestrator::compute_ideal_orders(&input)
                .unwrap()
                .orders
                .is_empty());
            input.symbols[0].long.mode = Some(orchestrator::TradingMode::TpOnly);
            input.symbols[0].long.position = Position {
                size: 1.0,
                price: 100.0,
            };
            let output = orchestrator::compute_ideal_orders(&input).unwrap();
            assert!(output.orders.iter().any(|order| order.qty < 0.0));
            bt.orchestrator_input_cache = Some(input);
        }
    }

    #[test]
    fn ordinary_hour_bootstrap_retains_latest_across_missing_discarded_prefix() {
        let n = 242;
        let mut data = Array3::from_elem((n, 1, 4), f64::NAN);
        for j in 0..60 {
            data[[j, 0, HIGH]] = 8.0;
            data[[j, 0, LOW]] = 1.0;
        }
        let btc = Array1::from_elem(n, 20_000.0);
        let params = ordinary_ema_fixture_params(n, 1);
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![BotParamsPair::default()],
            vec![ExchangeParams::default()],
            &params,
        );
        // Three retained observations all carry the bucket from before that suffix.
        for j in 1..=240 {
            bt.update_emas(j);
        }
        assert_eq!(bt.latest_hour[0].high, 8.0);
        assert!((bt.bootstrap_hour_ema(0, 240, 0.8, 1.5).0 - 8.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn ordinary_hour_bootstrap_respects_coin_range_and_available_observations() {
        let n = 182;
        let mut data = Array3::from_elem((n, 1, 4), 1.0);
        for j in 0..n {
            data[[j, 0, HIGH]] = if j < 70 || j > 89 { 1.0e6 } else { 4.0 };
        }
        let btc = Array1::from_elem(n, 20_000.0);
        let mut params = ordinary_ema_fixture_params(n, 1);
        params.first_valid_indices[0] = 70;
        params.last_valid_indices[0] = 89;
        let mut bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![BotParamsPair::default()],
            vec![ExchangeParams::default()],
            &params,
        );
        assert!(bt.bootstrap_hour_ema(0, 60, 0.5, 3.0).0.is_nan());
        for j in 1..=180 {
            bt.update_emas(j);
        }
        assert_eq!(bt.latest_hour[0].high, 4.0);
        assert!((bt.bootstrap_hour_ema(0, 180, 0.5, 3.0).0 - 4.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn ordinary_hour_bootstrap_bounds_suffix_from_original_float_span() {
        let n = 542;
        let mut data = Array3::from_elem((n, 1, 4), 1.0);
        for j in 0..n {
            data[[j, 0, HIGH]] = if j < 120 {
                1.0e6
            } else if j < 180 {
                1024.0
            } else {
                2.0
            };
        }
        let btc = Array1::from_elem(n, 20_000.0);
        let params = ordinary_ema_fixture_params(n, 1);
        let bt = Backtest::new(
            data.view(),
            btc.view(),
            vec![BotParamsPair::default()],
            vec![ExchangeParams::default()],
            &params,
        );
        // Nine completed observations exist. Span 3 retains six buckets with
        // range ln(2); the next float also retains the seventh bucket ln(1024).
        assert!((bt.bootstrap_hour_ema(0, 540, 0.5, 3.0).0 - 2.0_f64.ln()).abs() < 1e-12);
        let span = f64::from_bits(3.0_f64.to_bits() + 1);
        let alpha = 2.0 / (span + 1.0);
        let expected = 136.0 / 127.0 * 2.0_f64.ln();
        assert!((bt.bootstrap_hour_ema(0, 540, alpha, span).0 - expected).abs() < 1e-12);
    }

    #[test]
    fn effective_min_cost_uses_executable_min_qty() {
        let exchange = ExchangeParams {
            qty_step: 1.0,
            min_qty: 0.0,
            min_cost: 0.1,
            c_mult: 1.0,
            ..Default::default()
        };
        let price = 88.165;
        let effective_min_cost = calc_effective_min_cost(price, &exchange);
        assert!((effective_min_cost - price).abs() < 1e-12);
    }

    #[test]
    fn btc_collateral_initializes_at_trade_start_price() {
        let hlcvs = Array3::from_shape_vec((3, 1, 4), vec![1.0; 3 * 1 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![100.0, 200.0, 300.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.ema_span_0_minutes = 1.0;
        bp_pair.long.ema_span_1_minutes = 1.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 60_000,
            first_valid_indices: vec![0],
            last_valid_indices: vec![2],
            warmup_minutes: vec![1],
            trade_start_indices: vec![1],
            global_warmup_bars: 1,
            btc_collateral_target_ratio: 0.9,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );

        assert!(bt.balance.use_btc_collateral);
        assert!(!bt.btc_collateral_initialized);
        assert_eq!(bt.balance.usd_cash_wallet, 1000.0);
        assert_eq!(bt.balance.btc_cash_wallet, 0.0);
        assert_eq!(bt.balance.usd_total_balance, 1000.0);

        bt.initialize_btc_collateral_if_needed(1);
        assert!(bt.btc_collateral_initialized);
        assert!((bt.balance.btc_cash_wallet - 4.5).abs() < 1e-12);
        assert!((bt.balance.usd_cash_wallet - 100.0).abs() < 1e-12);
        assert!((bt.balance.usd_total_balance - 1000.0).abs() < 1e-12);

        bt.initialize_btc_collateral_if_needed(2);
        assert!((bt.balance.btc_cash_wallet - 4.5).abs() < 1e-12);
        assert!((bt.balance.usd_cash_wallet - 100.0).abs() < 1e-12);
    }

    #[test]
    fn forced_active_coin_sets_orchestrator_normal_mode() {
        let hlcvs = Array3::from_shape_vec((2, 1, 4), vec![1.0; 2 * 1 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;
        bp_pair.long.is_forced_active = true;
        bp_pair.short.n_positions = 1;
        bp_pair.short.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.short.wallet_exposure_limit_ratio = 1.0;
        bp_pair.short.ema_span_0_minutes = 10.0;
        bp_pair.short.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );

        let input = bt.get_orchestrator_input_cached(1, None, None);
        assert_eq!(
            input.symbols[0].long.mode,
            Some(orchestrator::TradingMode::Normal)
        );
        assert_eq!(input.symbols[0].short.mode, None);
    }

    #[test]
    fn missing_candles_reject_held_valuation_and_preserve_unheld_boundaries() {
        let mut values = vec![1.0; 3 * 4];
        values[4] = f64::NAN;
        values[5] = f64::NAN;
        values[6] = f64::NAN;
        values[7] = f64::NAN;
        let hlcvs = Array3::from_shape_vec((3, 1, 4), values).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; 3]);
        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;
        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![2],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            candle_interval_minutes: 1,
        };
        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );

        assert!(bt.coin_is_valid_at(0, 0));
        assert!(!bt.coin_is_valid_at(0, 1));
        assert!(!bt.coin_is_tradeable_at(0, 1));
        assert!(bt.coin_is_valid_at(0, 2));

        bt.positions.long[0] = Position {
            size: 100.0,
            price: 2.0,
        };
        assert_eq!(bt.current_usd_equity_at(0), 900.0);
        assert_eq!(bt.current_usd_equity_at(2), 900.0);
        let error = bt.run().err().expect("missing candle must reject backtest");
        assert!(error.contains("contiguous finite H/L/C"), "{error}");
        assert!(error.contains("candle 1"), "{error}");
        assert!(bt.equities.timestamps_ms.is_empty());
        assert!(bt.validate_held_position_valuation(1).is_err());

        let input = bt.build_orchestrator_input_iter(1, None, None, 0..1);
        assert!(!input.symbols[0].tradable);
        assert_ne!(
            input.symbols[0].long.mode,
            Some(orchestrator::TradingMode::Panic),
            "an internal data gap must not be mistaken for a delist"
        );
        // Missing rows outside the declared listing window are permitted while flat.
        bt.positions.long[0] = Position::default();
        bt.coin_first_valid_idx[0] = 2;
        bt.coin_last_valid_idx[0] = 2;
        assert!(bt.validate_candle_coverage().is_ok());
        assert!(bt.validate_held_position_valuation(1).is_ok());
        bt.coin_first_valid_idx[0] = 0;
        bt.coin_last_valid_idx[0] = 0;
        assert!(bt.validate_candle_coverage().is_ok());
        assert!(bt.validate_held_position_valuation(1).is_ok());
        bt.positions.short[0] = Position {
            size: -100.0,
            price: 2.0,
        };
        assert!(bt.validate_held_position_valuation(1).is_err());
    }

    #[test]
    fn panic_market_close_fills_next_bar_as_taker() {
        let hlcvs = Array3::from_shape_vec(
            (2, 1, 4),
            vec![
                101.0, 99.0, 100.0, 1.0, //
                101.0, 99.0, 100.0, 1.0,
            ],
        )
        .unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let hs = EquityHardStopLossConfig::default();

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0002,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: hs,
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.5,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );
        bt.positions.long[0] = Position {
            size: 1.0,
            price: 100.0,
        };
        bt.open_orders.long[0].closes.push(BacktestOrder {
            order: Order {
                qty: -1.0,
                price: 200.0,
                order_type: OrderType::ClosePanicLong,
            },
            execution_type: orchestrator::ExecutionType::Market,
            hsl_origin: None,
        });

        bt.check_for_fills(1).unwrap();

        assert_eq!(bt.positions.long[0].size, 0.0);
        assert_eq!(bt.fills.len(), 1);
        assert_eq!(bt.fills[0].order_type, OrderType::ClosePanicLong);
        assert!((bt.fills[0].fill_price - 99.95).abs() < 1e-12);
        assert!(bt.fills[0].fee_paid < 0.0);
    }

    #[test]
    fn panic_limit_close_still_requires_cross() {
        let hlcvs = Array3::from_shape_vec(
            (2, 1, 4),
            vec![
                101.0, 99.0, 100.0, 1.0, //
                101.0, 99.0, 100.0, 1.0,
            ],
        )
        .unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let hs = EquityHardStopLossConfig::default();

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0002,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: hs,
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );
        bt.positions.long[0] = Position {
            size: 1.0,
            price: 100.0,
        };
        bt.open_orders.long[0].closes.push(BacktestOrder {
            order: Order {
                qty: -1.0,
                price: 200.0,
                order_type: OrderType::ClosePanicLong,
            },
            execution_type: orchestrator::ExecutionType::Limit,
            hsl_origin: None,
        });

        bt.check_for_fills(1).unwrap();

        assert_ne!(bt.positions.long[0].size, 0.0);
        assert!(bt.fills.is_empty());
    }

    #[test]
    fn delisting_tail_uses_elapsed_minutes_and_requires_more_than_one_day() {
        for (interval_minutes, one_day_bars) in [(1, 1440), (5, 288)] {
            let last_valid = 100;
            let n_timesteps = last_valid + 1 + one_day_bars;
            assert!(!Backtest::tail_indicates_delisting(last_valid, n_timesteps, interval_minutes));
            assert!(Backtest::tail_indicates_delisting(last_valid, n_timesteps + 1, interval_minutes));
        }
    }

    #[test]
    fn run_polls_interrupt_between_bars_and_stops_early() {
        let n_timesteps = 3 * INTERRUPT_CHECK_BARS + 10;
        let mut hlcvs = Array3::<f64>::zeros((n_timesteps, 1, 4));
        for k in 0..n_timesteps {
            hlcvs[[k, 0, HIGH]] = 90.0;
            hlcvs[[k, 0, LOW]] = 90.0;
            hlcvs[[k, 0, CLOSE]] = 90.0;
            hlcvs[[k, 0, VOLUME]] = 1.0;
        }
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; n_timesteps]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;
        bp_pair.short.n_positions = 1;
        bp_pair.short.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.short.wallet_exposure_limit_ratio = 1.0;
        bp_pair.short.ema_span_0_minutes = 10.0;
        bp_pair.short.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.001,
            coins: vec!["COIN".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![n_timesteps - 1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let new_bt = || {
            Backtest::new(
                hlcvs.view(),
                btc_usd_prices.view(),
                vec![bp_pair.clone()],
                vec![ExchangeParams::default()],
                &backtest_params,
            )
        };

        let mut polls = 0;
        let mut bt = new_bt();
        let error = bt
            .run_with_interrupt(|| {
                polls += 1;
                polls == 2
            })
            .err()
            .expect("interrupt must stop the run");
        assert_eq!(error, BACKTEST_INTERRUPTED);
        assert_eq!(polls, 2);
        assert_eq!(bt.current_step, 2 * INTERRUPT_CHECK_BARS - 1);

        let mut polls = 0;
        let mut bt = new_bt();
        bt.run_with_interrupt(|| {
            polls += 1;
            false
        })
        .expect("uninterrupted run must complete");
        assert_eq!(polls, (n_timesteps - 2) / INTERRUPT_CHECK_BARS);
    }

    #[test]
    fn delisted_open_positions_are_realized_on_last_valid_candle() {
        let n_timesteps = 1_505;
        let mut hlcvs = Array3::<f64>::zeros((n_timesteps, 1, 4));
        for k in 0..n_timesteps {
            hlcvs[[k, 0, HIGH]] = 90.0;
            hlcvs[[k, 0, LOW]] = 90.0;
            hlcvs[[k, 0, CLOSE]] = 90.0;
            hlcvs[[k, 0, VOLUME]] = 1.0;
        }
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; n_timesteps]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;
        bp_pair.short.n_positions = 1;
        bp_pair.short.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.short.wallet_exposure_limit_ratio = 1.0;
        bp_pair.short.ema_span_0_minutes = 10.0;
        bp_pair.short.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.001,
            coins: vec!["DELIST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![30],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );
        bt.positions.long[0] = Position {
            size: 1.0,
            price: 100.0,
        };
        bt.positions.short[0] = Position {
            size: -1.0,
            price: 100.0,
        };

        let (fills, _) = bt.run().unwrap();

        assert_eq!(bt.positions.long[0].size, 0.0);
        assert_eq!(bt.positions.short[0].size, 0.0);
        let close_long = fills
            .iter()
            .find(|fill| fill.order_type == OrderType::ClosePanicLong)
            .expect("expected delisting panic close fill");
        assert_eq!(close_long.index, 30);
        assert_eq!(close_long.fill_qty, -1.0);
        assert_eq!(close_long.fill_price, 90.0);
        assert!(close_long.pnl < 0.0);
        assert!(close_long.fee_paid < 0.0);

        let close_short = fills
            .iter()
            .find(|fill| fill.order_type == OrderType::ClosePanicShort)
            .expect("expected delisting panic short close fill");
        assert_eq!(close_short.index, 30);
        assert_eq!(close_short.fill_qty, 1.0);
        assert_eq!(close_short.fill_price, 90.0);
        assert!(close_short.pnl > 0.0);
        assert!(close_short.fee_paid < 0.0);
    }

    #[test]
    fn non_panic_market_entry_uses_slippage_exchange_taker_fee_fraction_and_liquidity_tag() {
        let hlcvs = Array3::from_shape_vec(
            (2, 1, 4),
            vec![
                101.0, 99.0, 100.0, 1.0, //
                101.0, 99.0, 100.0, 1.0,
            ],
        )
        .unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0002,
            taker_fee_fraction: 0.00099,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: true,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams {
                taker_fee_fraction: 0.00055,
                ..Default::default()
            }],
            &backtest_params,
        );
        bt.open_orders.long[0].entries.push(BacktestOrder {
            order: Order {
                qty: 1.0,
                price: 100.0,
                order_type: OrderType::EntryGridNormalLong,
            },
            execution_type: orchestrator::ExecutionType::Market,
            hsl_origin: None,
        });

        bt.check_for_fills(1).unwrap();

        assert_ne!(bt.positions.long[0].size, 0.0);
        assert_eq!(bt.fills.len(), 1);
        assert_eq!(bt.fills[0].order_type, OrderType::EntryGridNormalLong);
        assert_eq!(bt.fills[0].liquidity, "taker");
        assert!((bt.fills[0].fill_price - 100.05).abs() < 1e-12);
        assert!((bt.fills[0].fee_paid + 100.05 * 0.00055).abs() < 1e-12);
    }

    #[test]
    fn limit_entry_uses_exchange_maker_fee_fraction_and_liquidity_tag() {
        let hlcvs = Array3::from_shape_vec(
            (2, 1, 4),
            vec![
                101.0, 99.0, 100.0, 1.0, //
                101.0, 99.0, 100.0, 1.0,
            ],
        )
        .unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.00099,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: true,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams {
                maker_fee_fraction: 0.0002,
                ..Default::default()
            }],
            &backtest_params,
        );
        bt.open_orders.long[0].entries.push(BacktestOrder {
            order: Order {
                qty: 1.0,
                price: 100.0,
                order_type: OrderType::EntryGridNormalLong,
            },
            execution_type: orchestrator::ExecutionType::Limit,
            hsl_origin: None,
        });

        bt.check_for_fills(1).unwrap();

        assert_ne!(bt.positions.long[0].size, 0.0);
        assert_eq!(bt.fills.len(), 1);
        assert_eq!(bt.fills[0].order_type, OrderType::EntryGridNormalLong);
        assert_eq!(bt.fills[0].liquidity, "maker");
        assert_eq!(bt.fills[0].fill_price, 100.0);
        assert!((bt.fills[0].fee_paid + 100.0 * 0.0002).abs() < 1e-12);
    }

    #[test]
    fn limit_fill_buffer_covers_entries_closes_market_bypass_and_peek_cache() {
        let hlcvs = Array3::from_shape_vec(
            (3, 1, 4),
            vec![
                100.005,
                99.995,
                100.0,
                1.0,
                100.0 * (1.0 + 0.0001),
                100.0 * (1.0 - 0.0001),
                100.0,
                1.0,
                100.02,
                99.98,
                100.0,
                1.0,
            ],
        )
        .unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; 3]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        bp_pair.long.hsl_panic_close_order_type = "limit".to_string();
        bp_pair.short.hsl_panic_close_order_type = "limit".to_string();
        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.00099,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![2],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: true,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0001,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams {
                maker_fee_fraction: 0.0002,
                ..Default::default()
            }],
            &backtest_params,
        );
        for (qty, order_type) in [
            (1.0, OrderType::EntryGridNormalLong),
            (-1.0, OrderType::EntryGridNormalShort),
            (-1.0, OrderType::CloseGridLong),
            (1.0, OrderType::CloseGridShort),
            (-1.0, OrderType::ClosePanicLong),
            (1.0, OrderType::ClosePanicShort),
        ] {
            let order = BacktestOrder {
                order: Order {
                    qty,
                    price: 100.0,
                    order_type,
                },
                execution_type: orchestrator::ExecutionType::Limit,
                hsl_origin: None,
            };
            assert!(bt.order_fill_execution(0, 0, &order).is_none());
            assert!(bt.order_fill_execution(1, 0, &order).is_none());
            let fill = bt.order_fill_execution(2, 0, &order).unwrap();
            assert_eq!(fill.price, 100.0);
            assert_eq!(fill.fee_fraction, 0.0002);
            assert_eq!(fill.liquidity, "maker");
            if !matches!(
                order_type,
                OrderType::ClosePanicLong | OrderType::ClosePanicShort
            ) {
                let market = BacktestOrder {
                    execution_type: orchestrator::ExecutionType::Market,
                    ..order
                };
                let fill = bt.order_fill_execution(0, 0, &market).unwrap();
                assert_eq!(fill.liquidity, "taker");
            }
        }
        // The initial and cached next-candle hints must carry the same buffer.
        let input = bt.get_orchestrator_input_cached(0, None, None);
        assert_eq!(
            input.symbols[0]
                .next_candle
                .as_ref()
                .unwrap()
                .limit_order_fill_buffer_fraction,
            0.0001
        );
        bt.orchestrator_input_cache = Some(input);
        let input = bt.get_orchestrator_input_cached(1, None, None);
        assert_eq!(
            input.symbols[0]
                .next_candle
                .as_ref()
                .unwrap()
                .limit_order_fill_buffer_fraction,
            0.0001
        );
    }

    #[test]
    fn equity_floor_fraction_preserves_factual_equity_and_stops() {
        let hlcvs = Array3::from_shape_vec((2, 1, 4), vec![1.0; 2 * 1 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );

        bt.equities.timestamps_ms.push(0);
        bt.equities.usd_total_equity.push(-10.0);
        bt.equities.btc_total_equity.push(-0.001);
        assert!(bt.check_and_apply_liquidation(0));
        assert_eq!(bt.equities.usd_total_equity[0], -10.0);
        assert!(bt.liquidated());
        assert_eq!(bt.equities.btc_total_equity[0], -0.001);
    }

    #[test]
    fn nonpositive_raw_balance_liquidates_even_when_equity_is_above_floor() {
        for raw_balance in [0.0, -1.0] {
            let hlcvs = Array3::from_shape_vec((2, 1, 4), vec![1.0; 2 * 1 * 4]).unwrap();
            let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

            let mut bp_pair = BotParamsPair::default();
            bp_pair.long.n_positions = 1;
            bp_pair.long.ema_span_0_minutes = 10.0;
            bp_pair.long.ema_span_1_minutes = 20.0;

            let backtest_params = BacktestParams {
                side_activation: crate::types::SideActivation::uniform(true),
                minimum_coin_age_days: [0.0; 2],
                inception_timestamps_ms: vec![],
                starting_balance: 1000.0,
                maker_fee_fraction: 0.0,
                taker_fee_fraction: 0.00055,
                coins: vec!["TEST".to_string()],
                active_coin_indices: None,
                first_timestamp_ms: 0,
                requested_start_timestamp_ms: 0,
                first_valid_indices: vec![0],
                last_valid_indices: vec![1],
                warmup_minutes: vec![0],
                trade_start_indices: vec![0],
                global_warmup_bars: 0,
                btc_collateral_target_ratio: 0.0,
                max_usd_debt_to_wallet_value_ratio: None,
                metrics_only: true,
                ew_half_life_days: None,
                median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
                hsl_detailed_report: false,
                filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                dynamic_wel_by_tradability: true,
                hedge_mode: true,
                loss_gate_enabled: false,
                loss_gate_max_drawdown_fraction: None,
                realized_loss_memory_ema_span_minutes: 43_200.0,
                equity_floor_fraction: 0.05,
                equity_hard_stop_loss: EquityHardStopLossConfig::default(),
                market_orders_allowed: false,
                market_order_near_touch_fraction: 0.001,
                market_order_slippage_fraction: 0.0005,
                limit_order_fill_buffer_fraction: 0.0,
                forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                candle_interval_minutes: 1,
            };

            let mut bt = Backtest::new(
                hlcvs.view(),
                btc_usd_prices.view(),
                vec![bp_pair],
                vec![ExchangeParams::default()],
                &backtest_params,
            );

            bt.balance.usd_total_balance = raw_balance;
            bt.equities.timestamps_ms.push(0);
            bt.equities.usd_total_equity.push(100.0);
            bt.equities.btc_total_equity.push(0.005);

            assert!(bt.check_and_apply_liquidation(0));
            assert!(bt.liquidated());
            assert_eq!(bt.equities.usd_total_equity[0], 100.0);
            assert_eq!(bt.equities.btc_total_equity[0], 0.005);
        }
    }

    #[test]
    fn depleted_raw_balance_preempts_coin_hsl_slot_budget_error() {
        let hlcvs = Array3::from_shape_vec((2, 1, 4), vec![100.0; 2 * 1 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.5;
        bp_pair.long.wallet_exposure_limit_ratio = 1.5;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;
        bp_pair.long.hsl_enabled = true;

        let hs = EquityHardStopLossConfig::default();

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 100.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: hs,
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );

        bt.balance.usd_total_balance = -1.0;
        bt.equities.timestamps_ms.push(0);
        bt.equities.usd_total_equity.push(100.0);
        bt.equities.btc_total_equity.push(0.005);

        assert!(bt.check_and_apply_liquidation(0));
        assert!(bt.liquidated());
        assert!(bt.hsl_scopes.is_empty());
    }

    #[test]
    fn post_fill_depleted_balance_liquidates_before_orchestrator() {
        let hlcvs = Array3::from_shape_vec(
            (4, 1, 4),
            vec![
                101.0, 99.0, 100.0, 1.0, //
                101.0, 99.0, 100.0, 1.0, //
                2.0, 1.0, 1.0, 1.0, //
                2.0, 1.0, 1.0, 1.0,
            ],
        )
        .unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; 4]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 5.0;
        bp_pair.long.wallet_exposure_limit_ratio = 5.0;
        bp_pair.long.ema_span_0_minutes = 1.0;
        bp_pair.long.ema_span_1_minutes = 1.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 100.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.0,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![3],
            warmup_minutes: vec![0],
            trade_start_indices: vec![2],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams {
                maker_fee_fraction: 0.0,
                taker_fee_fraction: 0.0,
                ..Default::default()
            }],
            &backtest_params,
        );
        bt.positions.long[0] = Position {
            size: 2.0,
            price: 100.0,
        };
        bt.open_orders.long[0].closes.push(BacktestOrder {
            order: Order {
                qty: -2.0,
                price: 1.0,
                order_type: OrderType::CloseGridLong,
            },
            execution_type: orchestrator::ExecutionType::Limit,
            hsl_origin: None,
        });
        bt.equity_tracking_active = true;

        let (fills, equities) = bt.run().expect("depleted balance should liquidate");

        assert!(bt.liquidated());
        assert_eq!(fills.len(), 1);
        assert!(fills[0].usd_total_balance < 0.0);
        assert_eq!(equities.timestamps_ms, vec![60_000, 120_000]);
        // Two contracts closed from 100 at execution price 1 realize -198.
        assert_eq!(equities.usd_total_equity, vec![100.0, -98.0]);
        assert!((equities.btc_total_equity[1] + 0.0049).abs() < 1e-12);
    }

    #[test]
    fn cached_orchestrator_input_updates_dynamic_wallet_exposure_limit_ratio() {
        let hlcvs = Array3::from_shape_vec((2, 1, 4), vec![1.0; 2 * 1 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.wallet_exposure_limit_ratio = 0.1;
        bp_pair.long.entry_initial_qty_fraction = 0.1;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );

        let input = bt.get_orchestrator_input_cached(1, None, None);
        let runtime_budget = input.symbols[0]
            .long
            .runtime_budget
            .as_ref()
            .expect("expected long runtime budget");
        assert!(
            (runtime_budget.effective_wallet_exposure_limit_ratio - 0.1).abs() < 1e-12,
            "expected cached input WEL to match initial runtime budget"
        );
        bt.orchestrator_input_cache = Some(input);

        bt.runtime_budget[0].long.effective_wallet_exposure_limit_ratio = 0.2;

        let input = bt.get_orchestrator_input_cached(1, None, None);
        let runtime_budget = input.symbols[0]
            .long
            .runtime_budget
            .as_ref()
            .expect("expected refreshed long runtime budget");
        assert!(
            (runtime_budget.effective_wallet_exposure_limit_ratio - 0.2).abs() < 1e-12,
            "expected cached input WEL to update after runtime budget change"
        );
        bt.orchestrator_input_cache = Some(input);
    }

    #[test]
    fn orchestrator_input_routes_snapped_and_raw_balances_correctly() {
        let hlcvs = Array3::from_shape_vec((2, 1, 4), vec![1.0; 2 * 1 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 0.5;
        bp_pair.long.unstuck_loss_allowance_fraction = 0.2;
        bp_pair.long.unstuck_enabled = true;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );

        bt.balance.usd_total_balance = 200.0;
        bt.balance.usd_total_balance_rounded = 100.0;
        bt.pnl_cumsum_max = 10.0;
        bt.pnl_cumsum_running = 0.0;
        bt.pnl_cumsum_running_net = 0.0;
        bt.realized_loss_memory.fill(0, -10.0).unwrap();

        let input = bt.get_orchestrator_input_cached(1, None, None);
        assert!(
            (input.balance - 100.0).abs() < 1e-12,
            "expected snapped balance to route to input.balance"
        );
        assert!(
            (input.balance_raw - 200.0).abs() < 1e-12,
            "expected raw balance to route to input.balance_raw"
        );

        let expected_from_raw =
            crate::hsl_decay::allowance_for(200.0, 0.2, 0.5, bt.realized_loss_memory.drawdown()).unwrap();
        let expected_from_snapped =
            crate::hsl_decay::allowance_for(100.0, 0.2, 0.5, bt.realized_loss_memory.drawdown()).unwrap();
        assert!(
            (input.global.unstuck_allowance_long - expected_from_raw).abs() < 1e-12,
            "expected unstuck allowance to use raw balance"
        );
        assert!(
            (input.global.unstuck_allowance_long - expected_from_snapped).abs() > 1e-9,
            "allowance should differ from snapped-balance path in this scenario"
        );

        // Debug allowance must use effective coin settings and continuous D,
        // independently of side-master settings.
        bt.bot_params[0].long.unstuck_loss_allowance_fraction = 0.125;
        bt.bot_params[0].long.total_wallet_exposure_limit_ratio = 2.0;
        assert_eq!(bt.unstuck_allowance_for_position(0, LONG).unwrap(), 42.5);
        assert_ne!(bt.unstuck_allowance_diagnostic(LONG), 42.5);
        bt.bot_params[0].long.unstuck_loss_allowance_fraction = f64::NAN;
        assert!(bt.unstuck_allowance_for_position(0, LONG).is_err());
        bt.bot_params[0].long.unstuck_enabled = false;
        assert_eq!(bt.unstuck_allowance_for_position(0, LONG).unwrap(), 0.0);
    }

    #[test]
    fn backtest_balance_raw_refreshed_on_each_cached_call() {
        // Verify that balance_raw is updated from self.balance.usd_total_balance
        // on each call to get_orchestrator_input_cached, even when the cache is reused.
        let hlcvs = Array3::from_shape_vec((2, 1, 4), vec![1.0; 2 * 1 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 0.5;
        bp_pair.long.unstuck_loss_allowance_fraction = 0.2;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );

        // Step 1: initial balance
        bt.balance.usd_total_balance = 1000.0;
        bt.balance.usd_total_balance_rounded = 1000.0;
        bt.pnl_cumsum_max = 0.0;
        bt.pnl_cumsum_running = 0.0;
        bt.pnl_cumsum_running_net = 0.0;

        let input1 = bt.get_orchestrator_input_cached(1, None, None);
        assert!(
            (input1.balance_raw - 1000.0).abs() < 1e-12,
            "first call: balance_raw should be 1000"
        );
        assert!(
            (input1.balance - 1000.0).abs() < 1e-12,
            "first call: balance should be 1000"
        );
        // Return the input to the cache
        bt.orchestrator_input_cache = Some(input1);

        // Step 2: simulate a fill that changes raw balance but snapped stays
        bt.balance.usd_total_balance = 1050.0; // raw changed (profit fill)
        bt.balance.usd_total_balance_rounded = 1000.0; // snapped stays (hysteresis)
        bt.pnl_cumsum_max = 50.0;
        bt.pnl_cumsum_running = 50.0;
        bt.pnl_cumsum_running_net = 50.0;

        let input2 = bt.get_orchestrator_input_cached(1, None, None);
        assert!(
            (input2.balance_raw - 1050.0).abs() < 1e-12,
            "second call: balance_raw should have updated to 1050"
        );
        assert!(
            (input2.balance - 1000.0).abs() < 1e-12,
            "second call: snapped balance should still be 1000"
        );

        // Verify the unstuck allowance used the new raw balance, not the old one
        let expected_allowance =
            crate::hsl_decay::allowance_for(1050.0, 0.2, 0.5, bt.realized_loss_memory.drawdown())
                .unwrap();
        assert!(
            (input2.global.unstuck_allowance_long - expected_allowance).abs() < 1e-12,
            "unstuck allowance should use updated raw balance (1050), got {}",
            input2.global.unstuck_allowance_long
        );
    }

    #[test]
    fn organillo_rotation_counts_peaks_modes_and_retired_budgets() {
        let hlcvs = Array3::from_shape_vec((6, 4, 4), vec![1.0; 6 * 4 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; 6]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 4;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.2;
        bp_pair.long.wallet_exposure_limit_ratio = -1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;
        bp_pair.short.n_positions = 4;
        bp_pair.short.total_wallet_exposure_limit_ratio = 2.0;
        bp_pair.short.wallet_exposure_limit_ratio = -1.0;
        bp_pair.short.ema_span_0_minutes = 10.0;
        bp_pair.short.ema_span_1_minutes = 20.0;

        bp_pair.long.wallet_exposure_limit_ratio = 0.2;
        let mut short_only = bp_pair.clone();
        short_only.long.entry_eligible = false;
        short_only.long.n_positions = 0;
        short_only.long.total_wallet_exposure_limit_ratio = 0.0;
        short_only.long.wallet_exposure_limit_ratio = 0.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec![
                "A".to_string(),
                "B".to_string(),
                "C".to_string(),
                "D".to_string(),
            ],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0, 0, 0, 0],
            last_valid_indices: vec![5, 5, 5, 5],
            warmup_minutes: vec![0, 0, 0, 0],
            trade_start_indices: vec![0, 0, 0, 0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            candle_interval_minutes: 1,
        };

        let eligibility = ndarray::array![
            [1u8, 0, 0, 0],
            [0, 1, 0, 0],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 1, 1]
        ];
        let rows = Array1::from_vec(vec![0i32, 1, 2, 3, 4, 5]);
        let mut bt = BacktestEngine::<true>::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair.clone(), bp_pair.clone(), bp_pair, short_only],
            vec![
                ExchangeParams::default(),
                ExchangeParams::default(),
                ExchangeParams::default(),
                ExchangeParams::default(),
            ],
            &backtest_params,
        );

        let initial_zero = ndarray::Array2::<u8>::zeros((6, 4));
        bt.eligibility = Some(initial_zero.view());
        bt.eligibility_rows = Some(rows.view());
        assert!(bt.update_n_positions_and_wallet_exposure_limit_ratios(0));
        assert_eq!(bt.effective_n_positions.long, 0);
        assert_eq!(bt.effective_n_positions.short, 0);
        assert_eq!(
            bt.runtime_budget[1].short.effective_wallet_exposure_limit_ratio,
            0.0
        );
        assert_eq!(
            bt.runtime_budget[0].long.effective_wallet_exposure_limit_ratio,
            0.2
        );
        let configured = (
            bt.configured_n_positions.long,
            bt.configured_n_positions.short,
        );
        bt.configured_n_positions.long = 0;
        bt.configured_n_positions.short = 0;
        assert!(!bt.update_n_positions_and_wallet_exposure_limit_ratios(0));
        (
            bt.configured_n_positions.long,
            bt.configured_n_positions.short,
        ) = configured;
        bt.coin_trade_start_idx.fill(2);
        assert!(!bt.update_n_positions_and_wallet_exposure_limit_ratios(0));
        bt.coin_trade_start_idx.fill(0);

        bt.eligibility = Some(eligibility.view());
        for (k, long, short) in [(0, 1, 1), (1, 1, 1), (2, 3, 4), (3, 3, 4), (4, 3, 4)] {
            bt.update_n_positions_and_wallet_exposure_limit_ratios(k);
            assert_eq!(bt.effective_n_positions.long, long);
            assert_eq!(bt.effective_n_positions.short, short);
            // An explicit per-coin WEL remains authoritative when retired.
            assert_eq!(
                bt.runtime_budget[0].long.effective_wallet_exposure_limit_ratio,
                0.2
            );
            assert!(
                (bt.runtime_budget[1].short.effective_wallet_exposure_limit_ratio - 2.0 / short as f64)
                    .abs()
                    < 1e-12
            );
        }
        let initial = bt.get_orchestrator_input_cached(0, None, None);
        assert_eq!(initial.symbols[0].long.mode, None);
        assert_eq!(
            initial.symbols[1].long.mode,
            Some(orchestrator::TradingMode::GracefulStop)
        );
        bt.orchestrator_input_cache = Some(initial);
        let rotated = bt.get_orchestrator_input_cached(1, None, None);
        assert_eq!(
            rotated.symbols[0].long.mode,
            Some(orchestrator::TradingMode::GracefulStop)
        );
        assert_eq!(rotated.symbols[1].long.mode, None);
        let mut long = Some(orchestrator::TradingMode::Panic);
        let mut short = Some(orchestrator::TradingMode::Normal);
        bt.apply_organillo_modes(0, 1, &mut long, &mut short);
        assert_eq!(long, Some(orchestrator::TradingMode::Panic));
        assert_eq!(short, Some(orchestrator::TradingMode::GracefulStop));
    }

    #[test]
    fn organillo_execution_candle_blocks_flat_but_manages_held_on_both_sides() {
        let hlcvs = Array3::from_shape_vec(
            (3, 1, 4),
            vec![
                100.005,
                99.995,
                100.0,
                1.0,
                100.0 * (1.0 + 0.0001),
                100.0 * (1.0 - 0.0001),
                100.0,
                1.0,
                100.02,
                99.98,
                100.0,
                1.0,
            ],
        )
        .unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; 3]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        bp_pair.short = bp_pair.long.clone();
        bp_pair.long.hsl_panic_close_order_type = "limit".to_string();
        bp_pair.short.hsl_panic_close_order_type = "limit".to_string();
        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.00099,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![2],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: true,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0001,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let eligibility = ndarray::array![[1u8], [0], [1]];
        let rows = Array1::from_vec(vec![0i32, 1, 2]);
        let mut bt = BacktestEngine::<true>::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams {
                maker_fee_fraction: 0.0002,
                ..Default::default()
            }],
            &backtest_params,
        );
        bt.eligibility = Some(eligibility.view());
        bt.eligibility_rows = Some(rows.view());
        let order = |qty, order_type| BacktestOrder {
            order: Order {
                qty,
                price: 100.0,
                order_type,
            },
            execution_type: orchestrator::ExecutionType::Market,
            hsl_origin: None,
        };
        bt.open_orders.long[0]
            .entries
            .push(order(1.0, OrderType::EntryGridNormalLong));
        bt.open_orders.short[0]
            .entries
            .push(order(-1.0, OrderType::EntryGridNormalShort));
        // These orders were admitted at k=0 but execute on a newly ineligible candle.
        bt.check_for_fills(1).unwrap();
        assert_eq!(bt.positions.long[0].size, 0.0);
        assert_eq!(bt.positions.short[0].size, 0.0);
        // Held coins can still increase (configured DCA) while ineligible.
        bt.positions.long[0] = Position {
            size: 1.0,
            price: 100.0,
        };
        bt.positions.short[0] = Position {
            size: -1.0,
            price: 100.0,
        };
        bt.check_for_fills(1).unwrap();
        assert_eq!(bt.positions.long[0].size, 2.0);
        assert_eq!(bt.positions.short[0].size, -2.0);
        bt.open_orders.long[0]
            .closes
            .push(order(-2.0, OrderType::CloseGridLong));
        bt.open_orders.short[0]
            .closes
            .push(order(2.0, OrderType::CloseGridShort));
        // Closes execute first; stale entries cannot reopen in the same candle.
        bt.check_for_fills(1).unwrap();
        assert_eq!(bt.positions.long[0].size, 0.0);
        assert_eq!(bt.positions.short[0].size, 0.0);
        bt.check_for_fills(2).unwrap();
        assert_eq!(bt.positions.long[0].size, 1.0);
        assert_eq!(bt.positions.short[0].size, -1.0);
    }

    #[test]
    fn dynamic_wel_by_tradability_uses_non_shrinking_tradable_count() {
        let hlcvs = Array3::from_shape_vec((6, 3, 4), vec![1.0; 6 * 3 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; 6]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 3;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.5;
        bp_pair.long.wallet_exposure_limit_ratio = -1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["A".to_string(), "B".to_string(), "C".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0, 0, 0],
            last_valid_indices: vec![5, 2, 5],
            warmup_minutes: vec![0, 0, 1],
            trade_start_indices: vec![0, 0, 1],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair.clone(), bp_pair.clone(), bp_pair],
            vec![
                ExchangeParams::default(),
                ExchangeParams::default(),
                ExchangeParams::default(),
            ],
            &backtest_params,
        );

        assert!(bt.update_n_positions_and_wallet_exposure_limit_ratios(0));
        assert!(
            (bt.runtime_budget[0].long.effective_wallet_exposure_limit_ratio - 0.75).abs() < 1e-12,
            "k=0 expected wel 1.5/2"
        );
        assert!(
            (bt.bot_params[0].long.wallet_exposure_limit_ratio + 1.0).abs() < 1e-12,
            "configured bot params must remain unchanged"
        );
        assert_eq!(bt.effective_n_positions.long, 2);

        assert!(bt.update_n_positions_and_wallet_exposure_limit_ratios(1));
        assert!(
            (bt.runtime_budget[0].long.effective_wallet_exposure_limit_ratio - 0.5).abs() < 1e-12,
            "k=1 expected wel 1.5/3 after third coin becomes tradable"
        );
        assert_eq!(bt.effective_n_positions.long, 3);

        assert!(bt.update_n_positions_and_wallet_exposure_limit_ratios(4));
        assert!(
            (bt.runtime_budget[0].long.effective_wallet_exposure_limit_ratio - 0.5).abs() < 1e-12,
            "k=4 expected wel to remain 1.5/3 after B delists"
        );
        assert_eq!(bt.effective_n_positions.long, 3);

        // Exposure diagnostics read the retained runtime budget for a held,
        // nontradable coin, independently of cached order-generation inputs.
        bt.runtime_budget[1].long.effective_wallet_exposure_limit_ratio = 0.75;
        bt.positions.long[1] = Position {
            size: 5.0,
            price: 100.0,
        };
        assert!(bt.update_n_positions_and_wallet_exposure_limit_ratios(4));
        // The preceding assertions test runtime budgets directly. Give this
        // independent six-candle observer fixture an explicit short warmup.
        bt.warmup_bars = 0;
        let metric = crate::core_metrics::Metric::PositionUtilizationLong;
        bt.configure_core_metrics(
            crate::core_metrics::MetricRequest::from_metrics([metric]),
            crate::core_metrics::DEFAULT_EW_HALF_LIFE_DAYS,
        )
        .unwrap();
        bt.begin_core_metrics_if_due(2).unwrap();
        bt.record_core_observation(2, false).unwrap();
        bt.finish_core_metrics().unwrap();
        let value = bt.core_metrics_result().unwrap().metrics[metric.definition().name]
            .value
            .unwrap();
        assert!((value - (0.25_f64 / (1.5 * 0.75)).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn dynamic_wel_by_tradability_uses_side_specific_eligible_counts() {
        let hlcvs = Array3::from_shape_vec((6, 4, 4), vec![1.0; 6 * 4 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; 6]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 4;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.2;
        bp_pair.long.wallet_exposure_limit_ratio = -1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;
        bp_pair.short.n_positions = 4;
        bp_pair.short.total_wallet_exposure_limit_ratio = 2.0;
        bp_pair.short.wallet_exposure_limit_ratio = -1.0;
        bp_pair.short.ema_span_0_minutes = 10.0;
        bp_pair.short.ema_span_1_minutes = 20.0;

        let mut short_only = bp_pair.clone();
        short_only.long.entry_eligible = false;
        short_only.long.n_positions = 0;
        short_only.long.total_wallet_exposure_limit_ratio = 0.0;
        short_only.long.wallet_exposure_limit_ratio = 0.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec![
                "A".to_string(),
                "B".to_string(),
                "C".to_string(),
                "D".to_string(),
            ],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0, 0, 0, 0],
            last_valid_indices: vec![5, 5, 5, 5],
            warmup_minutes: vec![0, 0, 0, 0],
            trade_start_indices: vec![0, 0, 0, 0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair.clone(), bp_pair.clone(), bp_pair, short_only],
            vec![
                ExchangeParams::default(),
                ExchangeParams::default(),
                ExchangeParams::default(),
                ExchangeParams::default(),
            ],
            &backtest_params,
        );

        assert!(bt.update_n_positions_and_wallet_exposure_limit_ratios(0));
        assert_eq!(bt.effective_n_positions.long, 3);
        assert_eq!(bt.effective_n_positions.short, 4);
        assert!((bt.runtime_budget[0].long.effective_wallet_exposure_limit_ratio - 0.4).abs() < 1e-12);
        assert!((bt.runtime_budget[0].short.effective_wallet_exposure_limit_ratio - 0.5).abs() < 1e-12);
        assert_eq!(
            bt.runtime_budget[3].long.effective_wallet_exposure_limit_ratio,
            0.0
        );
        let input = bt.build_orchestrator_input_iter(0, None, None, 0..4);
        assert_eq!(
            input.symbols[3].long.mode,
            Some(orchestrator::TradingMode::GracefulStop)
        );
        assert_eq!(input.symbols[3].short.mode, None);
    }

    #[test]
    fn fixed_backtest_wel_uses_configured_n_positions() {
        let hlcvs = Array3::from_shape_vec((6, 2, 4), vec![1.0; 6 * 2 * 4]).unwrap();
        let btc_usd_prices = Array1::from_vec(vec![20_000.0; 6]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 4;
        bp_pair.long.total_wallet_exposure_limit_ratio = 2.0;
        bp_pair.long.wallet_exposure_limit_ratio = -1.0;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["A".to_string(), "B".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0, 0],
            last_valid_indices: vec![5, 1],
            warmup_minutes: vec![0, 0],
            trade_start_indices: vec![0, 0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: false,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair.clone(), bp_pair],
            vec![ExchangeParams::default(), ExchangeParams::default()],
            &backtest_params,
        );

        assert!(bt.update_n_positions_and_wallet_exposure_limit_ratios(0));
        assert!(
            (bt.runtime_budget[0].long.effective_wallet_exposure_limit_ratio - 0.5).abs() < 1e-12,
            "k=0 expected fixed wel 2.0/4"
        );
        assert!(
            (bt.bot_params[0].long.wallet_exposure_limit_ratio + 1.0).abs() < 1e-12,
            "configured bot params must remain unchanged"
        );
        assert_eq!(bt.effective_n_positions.long, 4);

        assert!(bt.update_n_positions_and_wallet_exposure_limit_ratios(4));
        assert!(
            (bt.runtime_budget[0].long.effective_wallet_exposure_limit_ratio - 0.5).abs() < 1e-12,
            "k=4 expected fixed wel to stay 2.0/4 despite fewer tradable coins"
        );
        assert_eq!(bt.effective_n_positions.long, 4);
    }

    #[test]
    fn independent_unstuck_emas_refresh_in_cached_orchestrator_input() {
        let mut hlcvs = Array3::from_shape_vec((2, 1, 4), vec![1.0; 2 * 1 * 4]).unwrap();
        hlcvs[[1, 0, CLOSE]] = 1.5;
        let btc_usd_prices = Array1::from_vec(vec![20_000.0, 20_000.0]);

        let mut bp_pair = BotParamsPair::default();
        bp_pair.long.n_positions = 1;
        bp_pair.long.total_wallet_exposure_limit_ratio = 1.0;
        bp_pair.long.wallet_exposure_limit_ratio = 0.1;
        bp_pair.long.entry_initial_qty_fraction = 0.1;
        bp_pair.long.ema_span_0_minutes = 10.0;
        bp_pair.long.ema_span_1_minutes = 20.0;

        bp_pair.long.unstuck_ema_span_0_minutes = 7.5;
        bp_pair.long.unstuck_ema_span_1_minutes = 31.25;
        bp_pair.short.unstuck_ema_span_0_minutes = 10.0;
        bp_pair.short.unstuck_ema_span_1_minutes = 20.0;
        let backtest_params = BacktestParams {
            side_activation: crate::types::SideActivation::uniform(true),
            minimum_coin_age_days: [0.0; 2],
            inception_timestamps_ms: vec![],
            starting_balance: 1000.0,
            maker_fee_fraction: 0.0,
            taker_fee_fraction: 0.00055,
            coins: vec!["TEST".to_string()],
            active_coin_indices: None,
            first_timestamp_ms: 0,
            requested_start_timestamp_ms: 0,
            first_valid_indices: vec![0],
            last_valid_indices: vec![1],
            warmup_minutes: vec![0],
            trade_start_indices: vec![0],
            global_warmup_bars: 0,
            btc_collateral_target_ratio: 0.0,
            max_usd_debt_to_wallet_value_ratio: None,
            metrics_only: true,
            ew_half_life_days: None,
            median_window_days: crate::core_metrics::DEFAULT_MEDIAN_WINDOW_DAYS,
            hsl_detailed_report: false,
            filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
            dynamic_wel_by_tradability: true,
            hedge_mode: true,
            loss_gate_enabled: false,
            loss_gate_max_drawdown_fraction: None,
            realized_loss_memory_ema_span_minutes: 43_200.0,
            equity_floor_fraction: 0.05,
            equity_hard_stop_loss: EquityHardStopLossConfig::default(),
            market_orders_allowed: false,
            market_order_near_touch_fraction: 0.001,
            market_order_slippage_fraction: 0.0005,
            limit_order_fill_buffer_fraction: 0.0,
            forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
            candle_interval_minutes: 1,
        };

        let mut bt = Backtest::new(
            hlcvs.view(),
            btc_usd_prices.view(),
            vec![bp_pair],
            vec![ExchangeParams::default()],
            &backtest_params,
        );

        let first = bt.get_orchestrator_input_cached(0, None, None);
        assert_eq!(first.symbols[0].emas.m1.close.len(), 9);
        bt.orchestrator_input_cache = Some(first);
        bt.update_emas(1);
        let refreshed = bt.get_orchestrator_input_cached(1, None, None);
        let fresh = bt.build_orchestrator_input_iter(1, None, None, 0..1);
        assert_eq!(
            refreshed.symbols[0].emas.m1.close,
            fresh.symbols[0].emas.m1.close
        );
        for (span, value) in unstuck_spans(&bt.bot_params[0].long)
            .into_iter()
            .zip(bt.emas[0].unstuck_long)
        {
            let alpha = 2.0 / (span + 1.0);
            let expected = alpha * 1.5 + (1.0 - alpha);
            assert!((value - expected).abs() < 1e-12);
            assert!(refreshed.symbols[0].emas.m1.close.contains(&(span, value)));
        }
        // A migrated pair uses exactly the existing strategy EMA arithmetic.
        assert_eq!(bt.emas[0].unstuck_short, bt.emas[0].long);
    }

    #[test]
    fn disabled_unstuck_gate_does_not_extend_warmup() {
        let mut bp = BotParamsPair::default();
        let strategies = strategy_pair_for_ema_tests(&bp);
        let baseline = calc_warmup_bars(&[bp.clone()], &[strategies.clone()]);
        bp.long.unstuck_loss_allowance_fraction = 0.01;
        bp.long.unstuck_exposure_trigger_ratio = 0.9;
        bp.long.total_wallet_exposure_limit_ratio = 1.0;
        bp.long.n_positions = 1;
        bp.long.unstuck_ema_span_0_minutes = 400_000.25;
        bp.long.unstuck_ema_span_1_minutes = 500_000.25;
        bp.long.unstuck_enabled = false;
        assert_eq!(
            calc_warmup_bars(&[bp.clone()], &[strategies.clone()]),
            baseline
        );
        bp.long.unstuck_enabled = true;
        bp.long.unstuck_ema_gating_enabled = false;
        assert_eq!(
            calc_warmup_bars(&[bp.clone()], &[strategies.clone()]),
            baseline
        );
        bp.long.unstuck_ema_gating_enabled = true;
        assert_eq!(
            calc_warmup_bars(&[bp.clone()], &[strategies.clone()]),
            500_001
        );
        for control in 0..5 {
            let mut inactive = bp.clone();
            match control {
                0 => inactive.long.unstuck_loss_allowance_fraction = 0.0,
                1 => inactive.long.unstuck_exposure_trigger_ratio = 0.0,
                2 => inactive.long.unstuck_exposure_trigger_ratio = 0.0,
                3 => inactive.long.total_wallet_exposure_limit_ratio = 0.0,
                _ => inactive.long.n_positions = 0,
            }
            assert_eq!(
                calc_warmup_bars(&[inactive], &[strategies.clone()]),
                baseline
            );
        }
    }

    #[test]
    fn independent_unstuck_alphas_preserve_fractional_minutes_at_every_interval() {
        let mut bp = BotParamsPair::default();
        bp.long.unstuck_ema_span_0_minutes = 17.25;
        bp.long.unstuck_ema_span_1_minutes = 211.75;
        let strategies = strategy_pair_for_ema_tests(&bp);
        for interval in [1, 5, 15] {
            let alphas = calc_ema_alphas(&bp, &strategies, interval);
            for (span, alpha) in unstuck_spans(&bp.long)
                .into_iter()
                .zip(alphas.unstuck_long.alphas)
            {
                assert!((alpha - (2.0 / (span / interval as f64 + 1.0)).min(1.0)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_ema_alpha_interval_1_matches_original_formula() {
        // With interval=1, alpha should equal 2/(span+1) (the original formula)
        let mut bp = BotParamsPair::default();
        bp.long.ema_span_0_minutes = 100.0;
        bp.long.ema_span_1_minutes = 200.0;
        bp.short.ema_span_0_minutes = 50.0;
        bp.short.ema_span_1_minutes = 150.0;
        bp.long.forager_volume_ema_span_minutes = 300.0;
        bp.short.forager_volume_ema_span_minutes = 400.0;
        bp.long.forager_log_range_ema_span_minutes = 500.0;
        bp.short.forager_log_range_ema_span_minutes = 600.0;
        let strategy_pair = strategy_pair_for_ema_tests(&bp);

        let alphas = calc_ema_alphas(&bp, &strategy_pair, 1);

        // span2 = sqrt(100*200) = 141.42..., sorted: [100, 141.42, 200]
        let span2_long = (100.0f64 * 200.0).sqrt();
        let expected_long = [
            2.0 / (100.0 + 1.0),
            2.0 / (span2_long + 1.0),
            2.0 / (200.0 + 1.0),
        ];
        for (i, &expected) in expected_long.iter().enumerate() {
            assert!(
                (alphas.long.alphas[i] - expected).abs() < 1e-12,
                "long alpha[{}]: expected {}, got {}",
                i,
                expected,
                alphas.long.alphas[i]
            );
        }

        assert!((alphas.vol_alpha_long - 2.0 / 301.0).abs() < 1e-12);
        assert!((alphas.vol_alpha_short - 2.0 / 401.0).abs() < 1e-12);
        assert!((alphas.log_range_alpha_long - 2.0 / 501.0).abs() < 1e-12);
        assert!((alphas.log_range_alpha_short - 2.0 / 601.0).abs() < 1e-12);
    }

    #[test]
    fn test_ema_alpha_interval_5_adjusts_correctly() {
        // With interval=5, a 60-minute span becomes 12 candle periods
        // alpha = 2 / (60/5 + 1) = 2/13
        let mut bp = BotParamsPair::default();
        bp.long.ema_span_0_minutes = 60.0;
        bp.long.ema_span_1_minutes = 60.0; // same so span2=60 too
        bp.short.ema_span_0_minutes = 60.0;
        bp.short.ema_span_1_minutes = 60.0;
        let strategy_pair = strategy_pair_for_ema_tests(&bp);

        let alphas = calc_ema_alphas(&bp, &strategy_pair, 5);

        let expected = 2.0 / (60.0 / 5.0 + 1.0); // 2/13
        for i in 0..3 {
            assert!(
                (alphas.long.alphas[i] - expected).abs() < 1e-12,
                "long alpha[{}]: expected {}, got {}",
                i,
                expected,
                alphas.long.alphas[i]
            );
        }
    }

    #[test]
    fn test_make_orchestrator_ema_slots_assigns_compact_m1_positions() {
        let strategy_pair = StrategyParamsPair {
            long: StrategyParams::EmaAnchor(crate::strategies::EmaAnchorParams {
                offset_log_range_ema_span_minutes: 30.0,
                offset_log_range_1m_slope: 2.0,
                offset_log_range_ema_span_1h_candles: 12.0,
                offset_log_range_1h_slope: 1.0,
                ..Default::default()
            }),
            short: StrategyParams::EmaAnchor(crate::strategies::EmaAnchorParams {
                offset_log_range_ema_span_minutes: 45.0,
                offset_log_range_1m_slope: 3.0,
                offset_log_range_ema_span_1h_candles: 18.0,
                offset_log_range_1h_slope: 0.5,
                ..Default::default()
            }),
        };

        let maintained = MaintainedEmas {
            volume: [true; 2],
            forager_log_range: [true; 2],
            strategy_log_range_m1: [true; 2],
            strategy_log_range_h1: [true; 2],
        };
        let slots = make_orchestrator_ema_slots(&strategy_pair, maintained);
        assert_eq!(slots.volume, [Some(0), Some(1)]);
        assert_eq!(slots.forager_log_range, [Some(0), Some(1)]);
        assert_eq!(slots.strategy_log_range_m1, [Some(2), Some(3)]);

        let slots = make_orchestrator_ema_slots(
            &strategy_pair,
            MaintainedEmas {
                volume: [false, true],
                forager_log_range: [false, true],
                strategy_log_range_m1: [true, false],
                ..maintained
            },
        );
        assert_eq!(slots.volume, [None, Some(0)]);
        assert_eq!(slots.forager_log_range, [None, Some(0)]);
        assert_eq!(slots.strategy_log_range_m1, [Some(1), None]);
    }

    #[test]
    fn test_orch_profile_write_to_path_creates_parent_directory() {
        let base = std::env::temp_dir().join(format!(
            "passivbot-orch-profile-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let out_path = base
            .join("measurements")
            .join("orch_profile_orchestrator.json");
        let profile = OrchProfile {
            mode: "test",
            steps: 1,
            total_ns: 2,
            clear_orders_ns: 3,
            peek_hints_ns: 4,
            input_update_ns: 5,
            compute_ns: 6,
            distribute_ns: 7,
            sort_bundles_ns: 8,
        };

        profile.write_to_path(&out_path);

        let contents = fs::read_to_string(&out_path).expect("profile file should be written");
        assert!(contents.contains("\"mode\": \"test\""));

        let _ = fs::remove_file(&out_path);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn test_ema_alpha_hourly_volatility_not_adjusted() {
        // entry_volatility spans are in hours and calendar-based; should NOT change with interval
        let mut bp = BotParamsPair::default();
        bp.long.entry_log_range_ema_span_1h_candles = 24.0;
        bp.short.entry_log_range_ema_span_1h_candles = 48.0;
        let strategy_pair = strategy_pair_for_ema_tests(&bp);

        let alphas_1 = calc_ema_alphas(&bp, &strategy_pair, 1);
        let alphas_5 = calc_ema_alphas(&bp, &strategy_pair, 5);

        assert!(
            (alphas_1.log_range_ema_1h_alpha_long - alphas_5.log_range_ema_1h_alpha_long).abs()
                < 1e-12,
            "hourly volatility alpha should not change with interval"
        );
        assert!(
            (alphas_1.log_range_ema_1h_alpha_short - alphas_5.log_range_ema_1h_alpha_short).abs()
                < 1e-12,
            "hourly volatility alpha should not change with interval"
        );
    }

    #[test]
    fn test_hourly_volatility_span_below_one_hour_floors_alpha_to_one() {
        let strategy_pair = StrategyParamsPair {
            long: StrategyParams::TrailingMartingale(TrailingMartingaleParams {
                log_range_ema_span_1h_candles: 0.75,
                ..Default::default()
            }),
            short: StrategyParams::TrailingMartingale(TrailingMartingaleParams {
                log_range_ema_span_1h_candles: 0.25,
                ..Default::default()
            }),
        };

        let alphas = calc_ema_alphas(&BotParamsPair::default(), &strategy_pair, 1);

        assert_eq!(alphas.log_range_ema_1h_alpha_long, 1.0);
        assert_eq!(alphas.log_range_ema_1h_alpha_short, 1.0);
    }
}

fn calc_warmup_bars(bot_params: &[BotParamsPair], strategy_params: &[StrategyParamsPair]) -> usize {
    let mut max_span_minutes = 0.0f64;

    for (pair, strategy_pair) in bot_params.iter().zip(strategy_params.iter()) {
        let (long_span_0, long_span_1) = strategy_price_ema_spans_minutes(&strategy_pair.long);
        let (short_span_0, short_span_1) = strategy_price_ema_spans_minutes(&strategy_pair.short);
        let spans_long = [
            long_span_0,
            long_span_1,
            if pair.long.unstuck_enabled
                && pair.long.unstuck_ema_gating_enabled
                && pair.long.unstuck_loss_allowance_fraction > 0.0
                && pair.long.unstuck_exposure_trigger_ratio > 0.0
                && pair.long.total_wallet_exposure_limit_ratio > 0.0
                && pair.long.n_positions > 0
            {
                pair.long.unstuck_ema_span_0_minutes
            } else {
                0.0
            },
            if pair.long.unstuck_enabled
                && pair.long.unstuck_ema_gating_enabled
                && pair.long.unstuck_loss_allowance_fraction > 0.0
                && pair.long.unstuck_exposure_trigger_ratio > 0.0
                && pair.long.total_wallet_exposure_limit_ratio > 0.0
                && pair.long.n_positions > 0
            {
                pair.long.unstuck_ema_span_1_minutes
            } else {
                0.0
            },
            pair.long.forager_volume_ema_span_minutes as f64,
            pair.long.forager_log_range_ema_span_minutes as f64,
            strategy_log_range_ema_span_1h_candles(&strategy_pair.long).unwrap_or(0.0) * 60.0,
        ];
        let spans_short = [
            short_span_0,
            short_span_1,
            if pair.short.unstuck_enabled
                && pair.short.unstuck_ema_gating_enabled
                && pair.short.unstuck_loss_allowance_fraction > 0.0
                && pair.short.unstuck_exposure_trigger_ratio > 0.0
                && pair.short.total_wallet_exposure_limit_ratio > 0.0
                && pair.short.n_positions > 0
            {
                pair.short.unstuck_ema_span_0_minutes
            } else {
                0.0
            },
            if pair.short.unstuck_enabled
                && pair.short.unstuck_ema_gating_enabled
                && pair.short.unstuck_loss_allowance_fraction > 0.0
                && pair.short.unstuck_exposure_trigger_ratio > 0.0
                && pair.short.total_wallet_exposure_limit_ratio > 0.0
                && pair.short.n_positions > 0
            {
                pair.short.unstuck_ema_span_1_minutes
            } else {
                0.0
            },
            pair.short.forager_volume_ema_span_minutes as f64,
            pair.short.forager_log_range_ema_span_minutes as f64,
            strategy_log_range_ema_span_1h_candles(&strategy_pair.short).unwrap_or(0.0) * 60.0,
        ];
        for span in spans_long.iter().chain(spans_short.iter()) {
            if span.is_finite() {
                max_span_minutes = max_span_minutes.max(*span);
            }
        }
    }

    max_span_minutes.ceil() as usize
}
