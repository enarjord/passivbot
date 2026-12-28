//! Single-source order orchestration.
//!
//! This module centralises the sequencing currently duplicated between backtester and live bot.
//! It computes the complete set of desired orders for all symbols/sides given a deterministic
//! snapshot of state and configuration. No defaults, no silent fallbacks: callers must provide
//! fully-populated inputs.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Order-expansion hint: allow next-only vs full-grid expansion on a per-symbol basis.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntryPeekHints {
    pub expand_grid_long: HashSet<usize>,
    pub expand_grid_short: HashSet<usize>,
    pub expand_close_long: HashSet<usize>,
    pub expand_close_short: HashSet<usize>,
}

/// Stateless forager hysteresis input derived from current open entry orders.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForagerHysteresisState {
    pub incumbent_long: HashSet<usize>,
    pub incumbent_short: HashSet<usize>,
}

mod core {
    mod partial_fills {
        include!("partial_fills.rs");
    }
    pub use partial_fills::PartialFillGroup;
    #[cfg(test)]
    pub use partial_fills::PartialFillOrder;

    use crate::close_risk::{active_gate_cap, close_fill_priority, compare_close_fill_priority, project_close, size_to_loss_budget, CloseProjection};
    use crate::closes::{
        calc_close_threshold_fraction, calc_wel_auto_reduce_long, calc_wel_auto_reduce_short,
    };
    use crate::coin_selection::{
        select_eligible_forager_candidates, ForagerCandidate,
        ForagerPositionSide, ForagerSelectionConfig, ForagerSelectionError, ForagerSelectionResult,
    };
    use crate::constants::{LONG, SHORT};
    use crate::entries::{
        calc_initial_entry_qty, calc_min_entry_qty, effective_we_excess_allowance_fraction,
        wallet_exposure_limit_ratio_with_allowance_from_base,
    };
    use crate::entry_cooldown::{AddAction, CooldownDecision};
    use crate::risk::{
        calc_twel_enforcer_actions, unstuck_proposals, GateEntriesPosition, TwelEnforcerInputPosition,
        UnstuckDiagnostic, UnstuckPositionInput, UnstuckProposal,
    };
    use crate::strategies::{
        generate_orders as generate_strategy_orders, parse_strategy_params, strategy_price_ema_spans_minutes,
        strategy_log_range_ema_span_1h_candles, strategy_initial_entry_offset_fraction,
        strategy_initial_qty_fraction, strategy_needs_log_range_1h,
        strategy_needs_log_range_1h_for_request, strategy_needs_log_range_1m,
        strategy_needs_log_range_1m_for_request, strategy_needs_trailing_for_request,
        strategy_log_range_ema_span_minutes, strategy_requires_sequential_entry_staging,
        EmaGateMode, NextStepHint, PeekBehavior, StrategyKind, StrategyParams, StrategyRequest,
        StrategySide,
    };
    use crate::types::{
        BotParams, BotParamsPair, EMABands, ExchangeParams, OrderBook, OrderType, Position,
        RuntimeBudgetState, RuntimeOrderContext, StateParams, TrailingPriceBundle,
        TwelEnforcerPolicy,
    };
    use crate::utils::{
        calc_ask_order_price_gap_fraction, calc_bid_order_price_gap_fraction, calc_new_psize_pprice,
        calc_wallet_exposure,
        classify_close_wave_remainder, close_qty_absorbing_proven_remainder, round_,
        round_dn, tolerant_round_dn_preserve_step, tolerant_round_up_preserve_step,
        CloseWaveRemainder,
    };
    use serde::{Deserialize, Serialize};
    use serde_json::Value;
    use std::collections::{HashMap, HashSet};

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum PositionSide {
        Long,
        Short,
    }

    impl PositionSide {
        #[inline]
        pub const fn to_pside_int(self) -> usize {
            match self {
                PositionSide::Long => LONG,
                PositionSide::Short => SHORT,
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum TradingMode {
        Normal,
        Panic,
        GracefulStop,
        TpOnly,
        Manual,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ExecutionType {
        Limit,
        Market,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ExecutionPriority {
        Ordinary,
        RiskCritical,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum StrategyInputScope {
        ForagerSelection,
        OneWayArbitration,
        StrategyOrders,
        Unstuck,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct IdealOrder {
        #[serde(skip)]
        passive_only: bool,
        /// Index into this branch's verified working partials. Rechecked after allocation.
        #[serde(skip)]
        resting_slice: Option<partial_fills::RestingSlice>,
        pub symbol_idx: usize,
        pub pside: PositionSide,
        /// Signed: buy qty > 0, sell qty < 0
        pub qty: f64,
        pub price: f64,
        pub order_type: OrderType,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct ExecutableOrder {
        /// Exact live order identity. This row can never authorize a new submission.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub keep_order_ref: Option<String>,
        /// Repriced, independently admissible residual. No keep-only privileges.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub residual_order_ref: Option<String>,
        pub symbol_idx: usize,
        pub pside: PositionSide,
        pub qty: f64,
        pub price: f64,
        pub order_type: OrderType,
        pub execution_type: ExecutionType,
        pub execution_priority: ExecutionPriority,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    pub enum OrchestratorWarning {
        DisabledPsideHasPosition {
            symbol_idx: usize,
            pside: PositionSide,
        },
        NonTradableHasPosition {
            symbol_idx: usize,
            pside: PositionSide,
        },
        StrategyInputUnavailable {
            symbol_idx: usize,
            pside: PositionSide,
            scope: StrategyInputScope,
        },
        PartialFillUnavailable {
            symbol_idx: usize,
            pside: PositionSide,
            is_entry: bool,
            reason: String,
        },
        TwelRepairBlockedByLossGate {
            pside: PositionSide,
            current_twe: f64,
            twel_repair_target: f64,
            policy: TwelEnforcerPolicy,
            candidate_count: usize,
            blocked_order_count: usize,
            projected_twe_after_allowed_reductions: f64,
        },
    }

    /// Entry evaluation before close availability, cooldown and portfolio gates.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum EntryBranchStatus {
        NotRequested,
        Evaluated,
        InputUnavailable,
        RmsUnavailable,
    }

    /// Outcome of one held position side's ordinary strategy close branch.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum CloseAvailabilityStatus {
        EvaluatedWithOrders,
        EvaluatedNone,
        CloseUnavailable,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct CloseAvailabilityDiagnostic {
        pub symbol_idx: usize,
        pub pside: PositionSide,
        pub status: CloseAvailabilityStatus,
        pub entry_status: EntryBranchStatus,
        /// Trailing extrema were unavailable, so the close branch used the
        /// passive threshold-only fallback anchored to the authoritative entry price.
        pub degraded_threshold_only: bool,
        /// Entry intent was requested but suppressed because the close branch
        /// is unavailable.
        pub entries_suppressed: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct LossGateBlock {
        pub symbol_idx: usize,
        pub pside: PositionSide,
        pub order_type: OrderType,
        pub qty: f64,
        pub price: f64,
        pub projected_pnl: f64,
        pub balance_before: f64,
        pub projected_balance_after: f64,
        pub balance_peak: f64,
        pub balance_floor: f64,
        pub loss_gate_enabled: bool,
        pub loss_gate_max_drawdown_fraction: f64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct CloseAllocationDiagnostic {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub keep_order_ref: Option<String>,
        pub symbol_idx: usize,
        pub pside: PositionSide,
        pub order_type: OrderType,
        pub execution_type: ExecutionType,
        pub execution_price: f64,
        pub proposed_qty: f64,
        pub final_qty: f64,
        pub price: f64,
        pub estimated_loss: f64,
        pub proposed_loss: f64,
        pub headroom_before: Option<f64>,
        pub headroom_after: Option<f64>,
        pub overshoot: f64,
        pub binding_cap: Option<String>,
        pub reason: String,
        pub outcome: String,
        pub loss_gate_enabled: bool,
        pub loss_gate_max_drawdown_fraction: Option<f64>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct MinEffectiveCostBlock {
        pub symbol_idx: usize,
        pub pside: PositionSide,
        pub balance: f64,
        pub effective_limit: f64,
        pub entry_initial_qty_fraction: f64,
        pub projected_initial_cost: f64,
        pub effective_min_cost: f64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct ForagerScoredCandidateDiagnostic {
        pub symbol_idx: usize,
        pub rank: usize,
        pub score: f64,
        pub volume_component: f64,
        pub ema_readiness_component: f64,
        pub log_range_component: f64,
        pub rms_directionality_component: f64,
        pub selected: bool,
        pub incumbent: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct ForagerHysteresisEventDiagnostic {
        pub incumbent_symbol_idx: usize,
        pub incumbent_score: f64,
        pub challenger_symbol_idx: usize,
        pub challenger_score: f64,
        pub score_gap: f64,
        pub kept_incumbent: bool,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ForagerRankingFeature {
        Volume,
        LogRange,
        EmaBands,
        RmsDirectionality,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ForagerExclusionReason {
        MissingVolume,
        MissingLogRange,
        MissingEmaBands,
        InvalidEmaBands,
        InvalidEntryOffset,
        MissingRms,
        RmsWarmup,
    }

    impl ForagerExclusionReason {
        fn feature(self) -> ForagerRankingFeature {
            match self {
                Self::MissingVolume => ForagerRankingFeature::Volume,
                Self::MissingLogRange => ForagerRankingFeature::LogRange,
                Self::MissingEmaBands | Self::InvalidEmaBands | Self::InvalidEntryOffset => {
                    ForagerRankingFeature::EmaBands
                }
                Self::MissingRms | Self::RmsWarmup => ForagerRankingFeature::RmsDirectionality,
            }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct ForagerExclusionDiagnostic {
        pub symbol_idx: usize,
        pub feature: ForagerRankingFeature,
        pub reason: ForagerExclusionReason,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ForagerRankingDeferralReason {
        StartupRefreshPending,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct ForagerSelectionDiagnostic {
        pub pside: PositionSide,
        pub slots_to_fill: usize,
        pub ranking_required: bool,
        pub candidate_count: usize,
        pub eligible_count: usize,
        pub excluded_candidates: Vec<ForagerExclusionDiagnostic>,
        pub deferral_reason: Option<ForagerRankingDeferralReason>,
        pub score_hysteresis_margin: f64,
        pub selected_symbol_indices: Vec<usize>,
        pub incumbent_symbol_indices: Vec<usize>,
        pub top_scores: Vec<ForagerScoredCandidateDiagnostic>,
        pub hysteresis_events: Vec<ForagerHysteresisEventDiagnostic>,
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    pub enum OrchestratorError {
        InvalidOrderBook {
            symbol_idx: usize,
        },
        /// `symbols` must be indexed by `symbol_idx` (i.e. `symbols[i].symbol_idx == i`).
        NonContiguousSymbolIdx {
            pos: usize,
            symbol_idx: usize,
        },
        NonFiniteInput {
            field: &'static str,
            symbol_idx: Option<usize>,
        },
        InvalidExchangeParams {
            symbol_idx: usize,
            details: String,
        },
        InvalidNextCandle {
            symbol_idx: usize,
            details: String,
        },
        InvalidStrategyParams {
            symbol_idx: usize,
            details: String,
        },
        RmsDirectionalityUnavailable {
            symbol_idx: usize,
        },
        ZeroVolatilityDistance {
            symbol_idx: usize,
            field: &'static str,
        },
        MissingEma {
            symbol_idx: usize,
        },
        MissingTrailing {
            symbol_idx: usize,
        },
    }

    #[derive(Debug, Default, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct OrchestratorDiagnostics {
        pub warnings: Vec<OrchestratorWarning>,
        #[serde(default)]
        pub loss_gate_blocks: Vec<LossGateBlock>,
        #[serde(default)]
        pub close_allocations: Vec<CloseAllocationDiagnostic>,
        #[serde(default)]
        pub symbol_states: Vec<SymbolStateDiagnostic>,
        #[serde(default)]
        pub min_effective_cost_blocks: Vec<MinEffectiveCostBlock>,
        #[serde(default)]
        pub forager_selections: Vec<ForagerSelectionDiagnostic>,
        #[serde(default)]
        pub unstuck: Vec<UnstuckDiagnostic>,
        /// Live-only per held position side close-branch availability.
        #[serde(default)]
        pub close_availability: Vec<CloseAvailabilityDiagnostic>,
    }

    #[derive(Debug, Default, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct OrchestratorOutput {
        pub orders: Vec<ExecutableOrder>,
        pub diagnostics: OrchestratorDiagnostics,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct SymbolSideStateDiagnostic {
        pub input_mode: Option<TradingMode>,
        pub effective_mode: TradingMode,
        pub active: bool,
        pub allow_initial: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct SymbolStateDiagnostic {
        pub symbol_idx: usize,
        pub long: SymbolSideStateDiagnostic,
        pub short: SymbolSideStateDiagnostic,
    }

    /// EMA values keyed by span (same numeric spans as used in config/bot params).
    ///
    /// Kept as a small vector to avoid float keys requiring `Ord`.
    pub type EmaBySpan = Vec<(f64, f64)>;

    #[derive(Debug, Clone, Default, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct EmaTimeframeBundle {
        pub close: EmaBySpan,
        pub log_range: EmaBySpan,
        pub volume: EmaBySpan,
        #[serde(default)]
        pub signed_rms_directionality: EmaBySpan,
    }

    #[derive(Debug, Clone, Default, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct EmaBundle {
        pub m1: EmaTimeframeBundle,
        pub h1: EmaTimeframeBundle,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct OrchestratorGlobal {
        pub side_activation: crate::types::SideActivation,
        pub forager_score_hysteresis: crate::types::ForagerScoreHysteresis,
        pub filter_by_min_effective_cost: crate::types::MinimumCostFilter,
        #[serde(default)]
        pub market_orders_allowed: bool,
        #[serde(default = "default_market_order_near_touch_fraction")]
        pub market_order_near_touch_fraction: f64,
        /// Synthetic backtest-only market fill slippage used for projected close PnL.
        /// Live callers intentionally omit this field and use the serde default of 0.0;
        /// live execution uses current bid/ask plus exchange-side market order behavior.
        #[serde(default)]
        pub market_order_slippage_fraction: f64,
        #[serde(default)]
        pub panic_close_market: bool,
        #[serde(default)]
        pub auto_unstuck_allowed: Option<bool>,
        /// Legacy/diagnostic only: the unstuck decision derives its allowance
        /// internally from realized_pnl_drawdown. These values
        /// are consumed solely as the fallback for `auto_unstuck_allowed` when
        /// that flag is absent; explicit-flag callers may omit them.
        #[serde(default)]
        pub unstuck_allowance_long: f64,
        #[serde(default)]
        pub unstuck_allowance_short: f64,
        pub loss_gate_enabled: bool,
        #[serde(deserialize_with = "crate::close_risk::required_optional")]
        pub loss_gate_max_drawdown_fraction: Option<f64>,
        /// Account-wide realized drawdown shared by the gate and unstuck.
        pub realized_pnl_drawdown: f64,
        /// CPU replay models resting limit orders with maker fills.
        #[serde(default)]
        pub limit_orders_post_only: bool,
        /// If true, output orders are globally sorted by the canonical (live-bot) distance metric.
        /// Backtest does not require this global ordering and may disable it for performance.
        pub sort_global: bool,
        /// Global bot params (not modifiable by per-coin overrides).
        pub global_bot_params: BotParamsPair,
        /// If false (one-way mode), only one position side can exist per coin at a time.
        /// When no position exists on either side, the side closer to its EMA entry band wins.
        #[serde(default = "default_hedge_mode")]
        pub hedge_mode: bool,
        #[serde(default)]
        pub strategy_kind: StrategyKind,
    }

    fn default_hedge_mode() -> bool {
        true
    }

    fn default_trailing_available() -> bool {
        true
    }

    fn default_market_order_near_touch_fraction() -> f64 {
        0.001
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct SymbolSideInput {
        pub minimum_coin_age_days: f64,
        /// `None` means “forager-eligible default”.
        /// `Some(Normal)` means “forced Normal” (always selected).
        pub mode: Option<TradingMode>,
        pub position: Position,
        pub trailing: TrailingPriceBundle,
        /// Explicit live availability for this side's trailing extrema. The
        /// structurally required bundle is ignored by consuming strategy
        /// branches while this is false.
        #[serde(default = "default_trailing_available")]
        pub trailing_available: bool,
        #[serde(default)]
        pub last_increase_fill_timestamp_ms: Option<u64>,
        /// Start of confirmed fill coverage through the decision, independent of
        /// whether an increase was found. Missing coverage proves nothing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub cooldown_history_start_ms: Option<u64>,
        /// Per-symbol/per-pside params after applying coin_overrides.
        pub bot_params: BotParams,
        #[serde(default)]
        pub strategy_params: Option<Value>,
        #[serde(skip)]
        pub parsed_strategy_params: Option<crate::strategies::StrategyParams>,
        #[serde(default)]
        pub runtime_budget: Option<RuntimeBudgetState>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct NextCandle {
        /// Simulation-only distance beyond the limit required for a fill.
        #[serde(default)]
        pub limit_order_fill_buffer_fraction: f64,
        pub low: f64,
        pub high: f64,
        pub tradable: bool,
    }

    /// Explicit live transport unavailability, scoped to the span and consumer.
    #[derive(Debug, Default, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct RmsDirectionalityUnavailable {
        #[serde(default)]
        pub current: Vec<f64>,
        #[serde(default)]
        pub forager: Vec<f64>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct SymbolInput {
        /// Authoritative market inception; absent/zero never proves a positive age.
        #[serde(default)]
        pub inception_timestamp_ms: Option<u64>,
        pub symbol_idx: usize,
        /// Canonical market identity for ties that must survive index permutations.
        #[serde(default)]
        pub symbol: String,
        pub order_book: OrderBook, // must have bid>0 and ask>0
        pub exchange: ExchangeParams,
        pub tradable: bool,
        /// Live-only authorization to scope absent EMA inputs to the strategy
        /// actions that consume them. Defaults to strict for backtests and all
        /// callers that do not explicitly establish live data unavailability.
        #[serde(default)]
        pub allow_missing_strategy_inputs: bool,
        /// CPU backtest RMS replay windows still warming from known listing
        /// history. Only missing RMS inputs at these spans may be deferred;
        /// unrelated inputs and non-finite scores remain strict.
        #[serde(default)]
        pub rms_directionality_warmup_spans: Vec<f64>,
        #[serde(default)]
        pub rms_directionality_unavailable: RmsDirectionalityUnavailable,
        /// Backtest-only hint: next candle range for "peek fill" decisions.
        /// `None` => unknown (live mode), default to full-grid expansion.
        pub next_candle: Option<NextCandle>,
        pub effective_min_cost: f64,
        pub emas: EmaBundle,
        /// Optional completed-candle-only metrics for forager ranking. Live
        /// supplies this when strategy EMAs may include an open-tail
        /// projection; backtest and older callers fall back to `emas.m1`.
        #[serde(default)]
        pub forager_m1: Option<EmaTimeframeBundle>,
        pub long: SymbolSideInput,
        pub short: SymbolSideInput,
    }

    #[derive(Debug, Clone, Copy, Serialize, Deserialize)]
    #[serde(default, deny_unknown_fields)]
    pub struct ForagerRankingReadiness {
        pub long: bool,
        pub short: bool,
    }

    impl Default for ForagerRankingReadiness {
        fn default() -> Self {
            Self {
                long: true,
                short: true,
            }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct OrchestratorInput {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub partial_fills: Vec<PartialFillGroup>,
        #[serde(default)]
        pub timestamp_ms: u64,
        /// Hysteresis-snapped balance used for sizing/order-shaping logic.
        pub balance: f64,
        /// True/raw balance used for risk/accounting gates. This required
        /// account fact cannot be replaced by the snapped sizing balance.
        pub balance_raw: f64,
        pub global: OrchestratorGlobal,
        pub symbols: Vec<SymbolInput>,
        /// Optional order-expansion hint. Live uses this to avoid full flat entry grids; backtest
        /// normally leaves it absent and uses `next_candle` lookahead instead.
        pub peek_hints: Option<super::EntryPeekHints>,
        /// Optional forager hysteresis input reconstructed from current open entry orders.
        #[serde(default)]
        pub forager_hysteresis: Option<super::ForagerHysteresisState>,
        /// Live startup defers ranking while the first candidate sweep is incomplete.
        #[serde(default)]
        pub forager_ranking_ready: ForagerRankingReadiness,
    }

    fn input_balance_raw(input: &OrchestratorInput) -> f64 {
        input.balance_raw
    }

    fn validate_account_risk_inputs(input: &OrchestratorInput) -> Result<(), OrchestratorError> {
        for (margin, field) in [
            (
                input.global.forager_score_hysteresis.long,
                "global.forager_score_hysteresis.long",
            ),
            (
                input.global.forager_score_hysteresis.short,
                "global.forager_score_hysteresis.short",
            ),
        ] {
            if !margin.is_finite() || margin < 0.0 {
                return Err(OrchestratorError::NonFiniteInput {
                    field,
                    symbol_idx: None,
                });
            }
        }
        if !(input.balance.is_finite() && input.balance > 0.0) {
            return Err(OrchestratorError::NonFiniteInput {
                field: "balance",
                symbol_idx: None,
            });
        }
        let balance_raw = input_balance_raw(input);
        if !(balance_raw.is_finite() && balance_raw > 0.0) {
            return Err(OrchestratorError::NonFiniteInput {
                field: "balance_raw",
                symbol_idx: None,
            });
        }
        if active_gate_cap(input.global.loss_gate_enabled, input.global.loss_gate_max_drawdown_fraction)
            .is_err()
        {
            return Err(OrchestratorError::NonFiniteInput {
                field: "global.loss_gate_max_drawdown_fraction",
                symbol_idx: None,
            });
        }
        let drawdown = input.global.realized_pnl_drawdown;
        if !drawdown.is_finite() || drawdown < 0.0 || !(drawdown as f32).is_finite() {
            return Err(OrchestratorError::NonFiniteInput {
                field: "global.realized_pnl_drawdown",
                symbol_idx: None,
            });
        }
        if !(input.global.unstuck_allowance_long.is_finite()
            && input.global.unstuck_allowance_long >= 0.0)
        {
            return Err(OrchestratorError::NonFiniteInput {
                field: "global.unstuck_allowance_long",
                symbol_idx: None,
            });
        }
        if !(input.global.unstuck_allowance_short.is_finite()
            && input.global.unstuck_allowance_short >= 0.0)
        {
            return Err(OrchestratorError::NonFiniteInput {
                field: "global.unstuck_allowance_short",
                symbol_idx: None,
            });
        }
        Ok(())
    }

    fn order_increases_position(pside: PositionSide, qty: f64) -> bool {
        match pside {
            PositionSide::Long => qty > 0.0,
            PositionSide::Short => qty < 0.0,
        }
    }

    fn keep_only_first_add_order(orders: &mut Vec<IdealOrder>, pside: PositionSide) {
        let mut seen_add_order = false;
        orders.retain(|order| {
            if !order_increases_position(pside, order.qty) {
                return true;
            }
            if seen_add_order {
                false
            } else {
                seen_add_order = true;
                true
            }
        });
    }

    fn single_add_strategy(params: &StrategyParams) -> bool {
        matches!(params, StrategyParams::EmaAnchor(_))
            || strategy_requires_sequential_entry_staging(params)
    }

    pub fn is_close_order_type(order_type: OrderType) -> bool {
        use OrderType::*;
        matches!(
            order_type,
            CloseGridLong
                | CloseTrailingLong
                | CloseUnstuckLong
                | CloseAutoReduceTwelLong
                | ClosePanicLong
                | CloseAutoReduceWelLong
                | CloseEmaAnchorLong
                | CloseGridShort
                | CloseTrailingShort
                | CloseUnstuckShort
                | CloseAutoReduceTwelShort
                | ClosePanicShort
                | CloseAutoReduceWelShort
                | CloseEmaAnchorShort
        )
    }

    fn is_panic_close_order_type(order_type: OrderType) -> bool {
        matches!(
            order_type,
            OrderType::ClosePanicLong | OrderType::ClosePanicShort
        )
    }

    fn is_twel_close_order_type(order_type: OrderType, pside: PositionSide) -> bool {
        matches!(
            (pside, order_type),
            (PositionSide::Long, OrderType::CloseAutoReduceTwelLong)
                | (PositionSide::Short, OrderType::CloseAutoReduceTwelShort)
        )
    }

    fn close_reducer_reachability_cmp(
        a: &IdealOrder,
        b: &IdealOrder,
        ob: &OrderBook,
    ) -> std::cmp::Ordering {
        let da = order_price_diff_strict(a, ob);
        let db = order_price_diff_strict(b, ob);
        da.partial_cmp(&db)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.order_type.id().cmp(&b.order_type.id()))
            .then_with(|| {
                a.price
                    .partial_cmp(&b.price)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                a.qty
                    .partial_cmp(&b.qty)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    }

    fn is_protective_close_reducer(order_type: OrderType, pside: PositionSide) -> bool {
        matches!(
            (pside, order_type),
            (PositionSide::Long, OrderType::ClosePanicLong)
                | (PositionSide::Long, OrderType::CloseAutoReduceTwelLong)
                | (PositionSide::Long, OrderType::CloseAutoReduceWelLong)
                | (PositionSide::Long, OrderType::CloseUnstuckLong)
                | (PositionSide::Short, OrderType::ClosePanicShort)
                | (PositionSide::Short, OrderType::CloseAutoReduceTwelShort)
                | (PositionSide::Short, OrderType::CloseAutoReduceWelShort)
                | (PositionSide::Short, OrderType::CloseUnstuckShort)
        )
    }

    fn close_reducer_preference_cmp(
        a: &IdealOrder,
        b: &IdealOrder,
        ob: &OrderBook,
    ) -> std::cmp::Ordering {
        // Larger reductions win. Reachability and stable order fields only break equal-size ties.
        b.qty
            .abs()
            .total_cmp(&a.qty.abs())
            .then_with(|| {
                is_panic_close_order_type(b.order_type)
                    .cmp(&is_panic_close_order_type(a.order_type))
            })
            .then_with(|| close_reducer_reachability_cmp(a, b, ob))
    }

    #[cfg(test)]
    fn prune_competing_close_reducers(
        orders: &mut Vec<IdealOrder>,
        pside: PositionSide,
        ob: &OrderBook,
    ) {
        let selected_reducer = orders
            .iter()
            .filter(|order| is_protective_close_reducer(order.order_type, pside))
            .min_by(|a, b| close_reducer_preference_cmp(a, b, ob))
            .cloned();
        if let Some(reducer) = selected_reducer {
            if is_panic_close_order_type(reducer.order_type) {
                orders.clear();
            } else {
                orders.retain(|order| !is_protective_close_reducer(order.order_type, pside));
            }
            orders.push(reducer);
        }
    }

    #[derive(Clone, Copy)]
    struct RealizedLossGateState {
        max_drawdown_fraction: f64,
        balance_peak: f64,
        balance_floor: f64,
        remaining: f64,
    }

    fn current_market_price(order_book: &OrderBook) -> f64 {
        if order_book.bid.is_finite()
            && order_book.ask.is_finite()
            && order_book.bid > 0.0
            && order_book.ask > 0.0
        {
            (order_book.bid + order_book.ask) * 0.5
        } else {
            order_book.bid.max(order_book.ask)
        }
    }

    fn should_use_market_execution(
        order: &IdealOrder,
        global: &OrchestratorGlobal,
        order_book: &OrderBook,
        symbol_bot_params: Option<&BotParams>,
    ) -> bool {
        if is_panic_close_order_type(order.order_type) {
            let params = symbol_bot_params.unwrap_or(match order.pside {
                PositionSide::Long => &global.global_bot_params.long,
                PositionSide::Short => &global.global_bot_params.short,
            });
            let pside_market = params.hsl_enabled && params.hsl_panic_close_order_type == "market";
            return pside_market || global.panic_close_market;
        }
        if order.passive_only || !global.market_orders_allowed {
            return false;
        }
        let market_price = current_market_price(order_book);
        if !market_price.is_finite() || market_price <= 0.0 {
            return false;
        }
        if order.qty > 0.0 && order.price >= market_price {
            return true;
        }
        if order.qty < 0.0 && order.price <= market_price {
            return true;
        }
        let diff = if order.qty > 0.0 {
            calc_bid_order_price_gap_fraction(order.price, market_price).abs()
        } else {
            calc_ask_order_price_gap_fraction(order.price, market_price).abs()
        };
        diff <= global.market_order_near_touch_fraction.max(0.0)
    }

    fn size_market_close_at_executable_touch(
        order: &mut IdealOrder,
        global: &OrchestratorGlobal,
        order_book: &OrderBook,
        exchange: &ExchangeParams,
        position: &Position,
        bot_params: &BotParams,
    ) {
        if !order.order_type.is_close()
            || !should_use_market_execution(order, global, order_book, Some(bot_params))
        {
            return;
        }

        let executable_touch = executable_touch_for_order_side(order_book, order.qty);
        let minimum_qty = calc_min_entry_qty(executable_touch, exchange);
        let position_abs = position.size.abs();
        let quantity_abs = order.qty.abs();
        let tolerance = f64::EPSILON * quantity_abs.max(minimum_qty) * 4.0;
        if quantity_abs + tolerance >= minimum_qty || position_abs <= quantity_abs {
            return;
        }

        let mut resized_abs = minimum_qty.min(position_abs);
        let remainder = position_abs - resized_abs;
        if remainder > 0.0 && remainder + tolerance < minimum_qty {
            resized_abs = position_abs;
        }
        order.qty = if order.qty.is_sign_negative() {
            -resized_abs
        } else {
            resized_abs
        };
    }

    fn size_short_market_entry_at_executable_touch(
        order: &mut IdealOrder,
        global: &OrchestratorGlobal,
        order_book: &OrderBook,
        exchange: &ExchangeParams,
        bot_params: &BotParams,
    ) {
        if order.pside != PositionSide::Short
            || !order.order_type.is_entry()
            || order.qty >= 0.0
            || !should_use_market_execution(order, global, order_book, Some(bot_params))
        {
            return;
        }

        let minimum_qty = calc_min_entry_qty(order_book.bid, exchange);
        let quantity_abs = order.qty.abs();
        let tolerance = f64::EPSILON * quantity_abs.max(minimum_qty) * 4.0;
        if quantity_abs + tolerance < minimum_qty {
            order.qty = -minimum_qty;
        }
    }

    fn retain_short_market_entries_at_executable_minimum(
        entries: &mut Vec<IdealOrder>,
        global: &OrchestratorGlobal,
        symbols: &[SymbolInput],
    ) {
        entries.retain(|order| {
            if order.pside != PositionSide::Short
                || !order.order_type.is_entry()
                || order.qty >= 0.0
            {
                return true;
            }
            let Some(symbol) = symbols.get(order.symbol_idx) else {
                return false;
            };
            if !should_use_market_execution(
                order,
                global,
                &symbol.order_book,
                Some(&symbol.short.bot_params),
            ) {
                return true;
            }
            let minimum_qty = calc_min_entry_qty(symbol.order_book.bid, &symbol.exchange);
            let quantity_abs = order.qty.abs();
            let tolerance = f64::EPSILON * quantity_abs.max(minimum_qty) * 4.0;
            quantity_abs + tolerance >= minimum_qty
        });
    }

    fn to_executable_order(
        order: IdealOrder,
        global: &OrchestratorGlobal,
        order_book: &OrderBook,
        mode: TradingMode,
        bot_params: &BotParams,
    ) -> ExecutableOrder {
        let execution_type =
            if should_use_market_execution(&order, global, order_book, Some(bot_params)) {
                ExecutionType::Market
            } else {
                ExecutionType::Limit
            };
        let execution_priority = if is_protective_close_reducer(order.order_type, order.pside)
            || (mode == TradingMode::GracefulStop && order.order_type.is_close())
        {
            ExecutionPriority::RiskCritical
        } else {
            ExecutionPriority::Ordinary
        };
        ExecutableOrder {
            keep_order_ref: None,
            residual_order_ref: None,
            symbol_idx: order.symbol_idx,
            pside: order.pside,
            qty: order.qty,
            price: order.price,
            order_type: order.order_type,
            execution_type,
            execution_priority,
        }
    }

    fn is_pside_enabled(global: &BotParamsPair, pside: PositionSide) -> bool {
        let bp = match pside {
            PositionSide::Long => &global.long,
            PositionSide::Short => &global.short,
        };
        bp.total_wallet_exposure_limit_ratio > 0.0 && bp.n_positions > 0
    }

    fn symbol_side_input(s: &SymbolInput, pside: PositionSide) -> &SymbolSideInput {
        match pside {
            PositionSide::Long => &s.long,
            PositionSide::Short => &s.short,
        }
    }

    fn symbol_side_eligible(s: &SymbolInput, pside: PositionSide, now_ms: u64) -> bool {
        let side = symbol_side_input(s, pside);
        s.tradable
            && side.bot_params.wallet_exposure_limit_ratio != 0.0
            && (side.position.size != 0.0
                || crate::age_admission::eligible(
                    now_ms,
                    s.inception_timestamp_ms,
                    side.minimum_coin_age_days,
                ))
    }

    fn ema_lookup(map: &EmaBySpan, span: f64) -> Option<f64> {
        ema_lookup_iter(map.iter(), span)
    }

    fn ema_lookup_iter<'a>(
        samples: impl Iterator<Item = &'a (f64, f64)>,
        span: f64,
    ) -> Option<f64> {
        if !span.is_finite() {
            return None;
        }
        for &(k, v) in samples {
            let diff = (k - span).abs();
            let allowed = 1e-9_f64.max(span.abs() * 1e-12);
            if diff <= allowed {
                return Some(v);
            }
        }
        None
    }

    fn derive_ema_bands(
        symbol_idx: usize,
        emas: &EmaBundle,
        strategy_params: &crate::strategies::StrategyParams,
    ) -> Result<EMABands, OrchestratorError> {
        let (ema_span_0_minutes, ema_span_1_minutes) = strategy_price_ema_spans_minutes(strategy_params);
        derive_ema_bands_for_spans(symbol_idx, emas, ema_span_0_minutes, ema_span_1_minutes)
    }

    fn derive_ema_bands_for_spans(
        symbol_idx: usize,
        emas: &EmaBundle,
        ema_span_0_minutes: f64,
        ema_span_1_minutes: f64,
    ) -> Result<EMABands, OrchestratorError> {
        if !ema_span_0_minutes.is_finite()
            || ema_span_0_minutes <= 0.0
            || !ema_span_1_minutes.is_finite()
            || ema_span_1_minutes <= 0.0
        {
            return Err(OrchestratorError::NonFiniteInput {
                field: "ema_spans",
                symbol_idx: Some(symbol_idx),
            });
        }
        let ema0 = ema_lookup(&emas.m1.close, ema_span_0_minutes)
            .ok_or(OrchestratorError::MissingEma { symbol_idx })?;
        let ema1 = ema_lookup(&emas.m1.close, ema_span_1_minutes)
            .ok_or(OrchestratorError::MissingEma { symbol_idx })?;
        let ema2_span = (ema_span_0_minutes * ema_span_1_minutes).sqrt();
        let ema2 = ema_lookup(&emas.m1.close, ema2_span)
            .ok_or(OrchestratorError::MissingEma { symbol_idx })?;
        let lower = ema0.min(ema1).min(ema2);
        let upper = ema0.max(ema1).max(ema2);
        if !(lower.is_finite() && upper.is_finite() && lower > 0.0 && upper > 0.0) {
            return Err(OrchestratorError::NonFiniteInput {
                field: "ema_bands",
                symbol_idx: Some(symbol_idx),
            });
        }
        Ok(EMABands { upper, lower })
    }

    fn derive_log_range_ema_1h(
        symbol_idx: usize,
        emas: &EmaBundle,
        strategy_params: &crate::strategies::StrategyParams,
    ) -> Result<f64, OrchestratorError> {
        if !strategy_needs_log_range_1h(strategy_params) {
            return Ok(0.0);
        }
        let Some(span) = strategy_log_range_ema_span_1h_candles(strategy_params) else {
            return Ok(0.0);
        };
        if span <= 0.0 {
            return Ok(0.0);
        }
        let v = ema_lookup(&emas.h1.log_range, span)
            .ok_or(OrchestratorError::MissingEma { symbol_idx })?;
        if !(v.is_finite() && v >= 0.0) {
            return Err(OrchestratorError::NonFiniteInput {
                field: "log_range_ema_1h",
                symbol_idx: Some(symbol_idx),
            });
        }
        Ok(v)
    }

    fn derive_log_range_ema_1m(
        symbol_idx: usize,
        emas: &EmaBundle,
        strategy_params: &crate::strategies::StrategyParams,
    ) -> Result<f64, OrchestratorError> {
        if !strategy_needs_log_range_1m(strategy_params) {
            return Ok(0.0);
        }
        let Some(span) = strategy_log_range_ema_span_minutes(strategy_params) else {
            return Ok(0.0);
        };
        if span <= 0.0 {
            return Ok(0.0);
        }
        // Backtests append strategy ranges after forager ranges, which have different seed state.
        let v = ema_lookup_iter(emas.m1.log_range.iter().rev(), span)
            .ok_or(OrchestratorError::MissingEma { symbol_idx })?;
        if !(v.is_finite() && v >= 0.0) {
            return Err(OrchestratorError::NonFiniteInput {
                field: "log_range_ema_1m",
                symbol_idx: Some(symbol_idx),
            });
        }
        Ok(v)
    }

    fn map_forager_selection_error(err: ForagerSelectionError) -> OrchestratorError {
        match err {
            ForagerSelectionError::InvalidPositionSide(_) => OrchestratorError::NonFiniteInput {
                field: "forager_position_side",
                symbol_idx: None,
            },
            ForagerSelectionError::NonFiniteInput { field, index } => {
                OrchestratorError::NonFiniteInput {
                    field,
                    symbol_idx: Some(index),
                }
            }
            ForagerSelectionError::InvalidConfig { field, .. } => {
                OrchestratorError::NonFiniteInput {
                    field,
                    symbol_idx: None,
                }
            }
        }
    }

    fn record_forager_selection_diagnostic(
        diagnostics: &mut OrchestratorDiagnostics,
        pside: PositionSide,
        cfg: &ForagerSelectionConfig,
        result: &ForagerSelectionResult,
        candidate_count: usize,
        eligible_count: usize,
        excluded_candidates: Vec<ForagerExclusionDiagnostic>,
        deferral_reason: Option<ForagerRankingDeferralReason>,
    ) {
        const TOP_SCORE_LIMIT: usize = 12;
        let mut incumbent_symbol_indices: Vec<usize> =
            cfg.incumbent_indices.iter().copied().collect();
        incumbent_symbol_indices.sort_unstable();
        diagnostics
            .forager_selections
            .push(ForagerSelectionDiagnostic {
                pside,
                slots_to_fill: cfg.slots_to_fill,
                ranking_required: cfg.require_forager,
                candidate_count,
                eligible_count,
                excluded_candidates,
                deferral_reason,
                score_hysteresis_margin: cfg.score_hysteresis_margin,
                selected_symbol_indices: result.selected_indices.clone(),
                incumbent_symbol_indices,
                top_scores: result
                    .scored
                    .iter()
                    .take(TOP_SCORE_LIMIT)
                    .map(|item| ForagerScoredCandidateDiagnostic {
                        symbol_idx: item.index,
                        rank: item.rank,
                        score: item.score,
                        volume_component: item.volume_component,
                        ema_readiness_component: item.ema_readiness_component,
                        log_range_component: item.log_range_component,
                        rms_directionality_component: item.rms_directionality_component,
                        selected: item.selected,
                        incumbent: item.incumbent,
                    })
                    .collect(),
                hysteresis_events: result
                    .hysteresis_events
                    .iter()
                    .map(|event| ForagerHysteresisEventDiagnostic {
                        incumbent_symbol_idx: event.incumbent_index,
                        incumbent_score: event.incumbent_score,
                        challenger_symbol_idx: event.challenger_index,
                        challenger_score: event.challenger_score,
                        score_gap: event.score_gap,
                        kept_incumbent: event.kept_incumbent,
                    })
                    .collect(),
            });
    }

    fn require_forager_input(
        symbol_idx: usize,
        field: &'static str,
        value: f64,
    ) -> Result<f64, OrchestratorError> {
        if !value.is_finite() {
            return Err(OrchestratorError::NonFiniteInput {
                field,
                symbol_idx: Some(symbol_idx),
            });
        }
        Ok(value)
    }

    fn fallback_configured_wallet_exposure_limit_ratio(bot: &BotParams) -> f64 {
        if bot.wallet_exposure_limit_ratio > 0.0 {
            bot.wallet_exposure_limit_ratio
        } else if bot.n_positions > 0 {
            bot.total_wallet_exposure_limit_ratio / bot.n_positions as f64
        } else {
            0.0
        }
    }

    fn resolve_runtime_budget(
        side: &SymbolSideInput,
        effective_n_positions: usize,
    ) -> RuntimeBudgetState {
        if let Some(runtime_budget) = side.runtime_budget {
            return runtime_budget;
        }
        let configured_wallet_exposure_limit_ratio =
            fallback_configured_wallet_exposure_limit_ratio(&side.bot_params);
        RuntimeBudgetState {
            configured_wallet_exposure_limit_ratio,
            effective_wallet_exposure_limit_ratio: configured_wallet_exposure_limit_ratio,
            configured_n_positions: side.bot_params.n_positions,
            effective_n_positions,
        }
    }

    fn populate_runtime_budget_cache(
        symbols: &[SymbolInput],
        effective_n_positions: usize,
        pside: PositionSide,
        out: &mut Vec<RuntimeBudgetState>,
    ) {
        out.clear();
        out.reserve(symbols.len());
        for symbol in symbols {
            let side = match pside {
                PositionSide::Long => &symbol.long,
                PositionSide::Short => &symbol.short,
            };
            out.push(resolve_runtime_budget(side, effective_n_positions));
        }
    }

    fn cached_strategy_params_for_symbol_side(
        cache: &mut [CachedSideDerived],
        symbol_idx: usize,
        strategy_kind: StrategyKind,
        strategy_side: StrategySide,
        side: &SymbolSideInput,
    ) -> Result<crate::strategies::StrategyParams, OrchestratorError> {
        if let Some(params) = cache[symbol_idx].strategy_params {
            return Ok(params);
        }
        let params = symbol_strategy_params(symbol_idx, strategy_kind, strategy_side, side)?;
        cache[symbol_idx].strategy_params = Some(params);
        Ok(params)
    }

    fn symbol_strategy_params(
        symbol_idx: usize,
        strategy_kind: StrategyKind,
        strategy_side: StrategySide,
        side: &SymbolSideInput,
    ) -> Result<StrategyParams, OrchestratorError> {
        if let Some(params) = side.parsed_strategy_params {
            return Ok(params);
        }
        parse_strategy_params(
            strategy_kind,
            strategy_side,
            side.strategy_params.as_ref(),
            &side.bot_params,
        )
        .map_err(|details| OrchestratorError::InvalidStrategyParams {
            symbol_idx,
            details,
        })
    }

    fn cached_ema_bands(
        cache: &mut [CachedSideDerived],
        symbol_idx: usize,
        emas: &EmaBundle,
        strategy_params: &crate::strategies::StrategyParams,
    ) -> Result<EMABands, OrchestratorError> {
        if let Some(ema_bands) = cache[symbol_idx].ema_bands {
            return Ok(ema_bands);
        }
        let ema_bands = derive_ema_bands(symbol_idx, emas, strategy_params)?;
        cache[symbol_idx].ema_bands = Some(ema_bands);
        Ok(ema_bands)
    }

    fn cached_initial_entry_basis(
        cache: &mut [CachedSideDerived],
        symbol_idx: usize,
        emas: &EmaBundle,
        params: &StrategyParams,
    ) -> Result<(EMABands, f64), OrchestratorError> {
        let bands = cached_ema_bands(cache, symbol_idx, emas, params)?;
        let (hour, minute) = if matches!(params, StrategyParams::EmaAnchor(_)) {
            (
                cached_log_range_ema_1h(cache, symbol_idx, emas, params)?,
                cached_log_range_ema_1m(cache, symbol_idx, emas, params)?,
            )
        } else {
            (0.0, 0.0)
        };
        let offset = strategy_initial_entry_offset_fraction(params, hour, minute);
        if matches!(params, StrategyParams::EmaAnchor(ea) if ea.offset_deferred(offset, hour, minute))
        {
            return Err(OrchestratorError::ZeroVolatilityDistance {
                symbol_idx,
                field: "offset",
            });
        }
        Ok((bands, offset))
    }

    fn cached_log_range_ema_1h(
        cache: &mut [CachedSideDerived],
        symbol_idx: usize,
        emas: &EmaBundle,
        strategy_params: &crate::strategies::StrategyParams,
    ) -> Result<f64, OrchestratorError> {
        if let Some(v) = cache[symbol_idx].log_range_ema_1h {
            return Ok(v);
        }
        let v = derive_log_range_ema_1h(symbol_idx, emas, strategy_params)?;
        cache[symbol_idx].log_range_ema_1h = Some(v);
        Ok(v)
    }

    fn cached_log_range_ema_1m(
        cache: &mut [CachedSideDerived],
        symbol_idx: usize,
        emas: &EmaBundle,
        strategy_params: &crate::strategies::StrategyParams,
    ) -> Result<f64, OrchestratorError> {
        if let Some(v) = cache[symbol_idx].log_range_ema_1m {
            return Ok(v);
        }
        let v = derive_log_range_ema_1m(symbol_idx, emas, strategy_params)?;
        cache[symbol_idx].log_range_ema_1m = Some(v);
        Ok(v)
    }

    fn effective_min_cost_is_low_enough(
        balance: f64,
        filter_enabled: bool,
        effective_min_cost: f64,
        bot: &BotParams,
        runtime_budget: &RuntimeBudgetState,
        entry_initial_qty_fraction: f64,
    ) -> bool {
        if !filter_enabled {
            return true;
        }
        if let Some((_effective_limit, req)) = min_effective_cost_projection(
            balance,
            filter_enabled,
            effective_min_cost,
            bot,
            runtime_budget,
            entry_initial_qty_fraction,
        ) {
            req >= effective_min_cost
        } else {
            false
        }
    }

    fn min_effective_cost_projection(
        balance: f64,
        filter_enabled: bool,
        effective_min_cost: f64,
        bot: &BotParams,
        runtime_budget: &RuntimeBudgetState,
        entry_initial_qty_fraction: f64,
    ) -> Option<(f64, f64)> {
        if !filter_enabled {
            return None;
        }
        if !(balance.is_finite()
            && balance > 0.0
            && effective_min_cost.is_finite()
            && effective_min_cost > 0.0)
        {
            return None;
        }
        let base_limit = runtime_budget.effective_wallet_exposure_limit_ratio;
        let effective_limit = wallet_exposure_limit_ratio_with_allowance_from_base(bot, base_limit);
        if !(effective_limit.is_finite() && effective_limit > 0.0) {
            return None;
        }
        let req = balance * effective_limit * entry_initial_qty_fraction;
        if !(req.is_finite() && req > 0.0) {
            return None;
        }
        Some((effective_limit, req))
    }

    fn maybe_record_min_effective_cost_block(
        diagnostics: &mut OrchestratorDiagnostics,
        symbol_idx: usize,
        pside: PositionSide,
        balance: f64,
        effective_min_cost: f64,
        filter_enabled: bool,
        bot: &BotParams,
        runtime_budget: &RuntimeBudgetState,
        entry_initial_qty_fraction: f64,
    ) {
        if let Some((effective_limit, projected_initial_cost)) = min_effective_cost_projection(
            balance,
            filter_enabled,
            effective_min_cost,
            bot,
            runtime_budget,
            entry_initial_qty_fraction,
        ) {
            if projected_initial_cost + 1e-12 < effective_min_cost {
                diagnostics
                    .min_effective_cost_blocks
                    .push(MinEffectiveCostBlock {
                        symbol_idx,
                        pside,
                        balance,
                        effective_limit,
                        entry_initial_qty_fraction,
                        projected_initial_cost,
                        effective_min_cost,
                    });
            }
        }
    }

    fn market_price_for_order_side(ob: &OrderBook, qty: f64) -> f64 {
        if qty >= 0.0 {
            ob.bid
        } else {
            ob.ask
        }
    }

    fn executable_touch_for_order_side(ob: &OrderBook, qty: f64) -> f64 {
        if qty > 0.0 {
            ob.ask
        } else {
            ob.bid
        }
    }

    fn order_price_diff_strict(order: &IdealOrder, ob: &OrderBook) -> f64 {
        let market_price = market_price_for_order_side(ob, order.qty);
        if order.qty >= 0.0 {
            calc_bid_order_price_gap_fraction(order.price, market_price)
        } else {
            calc_ask_order_price_gap_fraction(order.price, market_price)
        }
    }

    fn canonical_sort_key(
        order: &IdealOrder,
        ob: &OrderBook,
    ) -> (f64, usize, u8, u8, u16, f64, f64) {
        let diff = order_price_diff_strict(order, ob);
        let pside_rank = match order.pside {
            PositionSide::Long => 0u8,
            PositionSide::Short => 1u8,
        };
        let is_close_rank = if is_close_order_type(order.order_type) {
            0u8
        } else {
            1u8
        };
        (
            diff,
            order.symbol_idx,
            pside_rank,
            is_close_rank,
            order.order_type.id(),
            order.price,
            order.qty,
        )
    }

    #[cfg(test)]
    fn trim_closes_to_position(
        pside: PositionSide,
        closes: &mut Vec<IdealOrder>,
        pos_size: f64,
        ob: &OrderBook,
        exchange: &ExchangeParams,
        global: Option<&OrchestratorGlobal>,
        bot_params: Option<&BotParams>,
    ) {
        trim_closes_to_position_reserving(pside, closes, pos_size, ob, exchange, global, bot_params, false);
    }

    fn trim_closes_to_position_reserving(
        pside: PositionSide,
        closes: &mut Vec<IdealOrder>,
        pos_size: f64,
        ob: &OrderBook,
        exchange: &ExchangeParams,
        global: Option<&OrchestratorGlobal>,
        bot_params: Option<&BotParams>,
        preserve_reducer_qty: bool,
    ) {
        const EPS: f64 = 1e-12;
        if closes.is_empty() {
            return;
        }
        let pos_abs = pos_size.abs();
        if pos_abs <= EPS {
            closes.clear();
            return;
        }
        // Close orders must respect effective min qty/min cost (via `calc_min_entry_qty`),
        // except when the position itself is smaller than effective min qty, in which case we
        // allow closing the full position size.
        // Limit-close minimums are price-specific. Use the exact-remaining-position exception only
        // when the authoritative position is below every candidate's effective minimum. In a mixed
        // ladder, drop each below-min leg before the remaining close wave is trimmed.
        let minimum_price = |order: &IdealOrder| {
            if global
                .is_some_and(|policy| should_use_market_execution(order, policy, ob, bot_params))
            {
                executable_touch_for_order_side(ob, order.qty)
            } else {
                order.price
            }
        };
        let allow_below_min = closes.iter().all(|o| o.resting_at_limit().is_none()) && closes
            .iter()
            .all(|order| pos_abs + EPS < calc_min_entry_qty(minimum_price(order), exchange));

        // If the position itself is below effective min qty, collapse to a single close which
        // closes the entire position.
        if allow_below_min && !preserve_reducer_qty {
            // Preserve a protective reducer when one is present. Otherwise pick the
            // closest-to-fill ordinary close.
            closes.sort_by(|a, b| {
                let a_reducer = is_protective_close_reducer(a.order_type, pside);
                let b_reducer = is_protective_close_reducer(b.order_type, pside);
                b_reducer
                    .cmp(&a_reducer)
                    .then_with(|| close_reducer_reachability_cmp(a, b, ob))
            });
            let mut keep = closes[0].clone();
            keep.qty = match pside {
                PositionSide::Long => -pos_abs,
                PositionSide::Short => pos_abs,
            };
            closes.clear();
            closes.push(keep);
            return;
        }

        closes.retain(|order| {
            let minimum_qty = calc_min_entry_qty(minimum_price(order), exchange);
            order.resting_at_limit().is_some() || order.qty.abs() + EPS >= minimum_qty
                || (preserve_reducer_qty && allow_below_min
                    && is_protective_close_reducer(order.order_type, pside)
                    && order.qty.abs() == pos_abs)
        });
        if closes.is_empty() {
            return;
        }

        let enforce_no_dust_remainder = |closes: &mut Vec<IdealOrder>| {
            if closes.is_empty() || (preserve_reducer_qty && closes.len() == 1
                && is_protective_close_reducer(closes[0].order_type, pside)) {
                return;
            }
            // Compute remainder after all closes; if remainder is non-zero but smaller than the
            // effective min qty at all close prices, absorb it into the furthest-from-fill close.
            let mut min_req = f64::INFINITY;
            for o in closes.iter() {
                let qa = o.qty.abs();
                if qa <= EPS {
                    continue;
                }
                let req = calc_min_entry_qty(minimum_price(o), exchange);
                if req.is_finite() && req > 0.0 {
                    min_req = min_req.min(req);
                }
            }
            if !min_req.is_finite() {
                return;
            }
            let proven_remaining_steps = match classify_close_wave_remainder(
                pos_abs,
                closes.iter().map(|order| order.qty.abs()),
                min_req,
                exchange.qty_step,
            ) {
                CloseWaveRemainder::BelowMinimum { proven_steps } => proven_steps,
                _ => return,
            };
            // Absorb into furthest-from-fill close (largest diff).
            //
            // Rationale: when we have a tiny remainder after filtering/trimming (smaller than
            // effective min qty), we must not strand an uncloseable dust position. Absorbing the
            // remainder into the least-likely-to-fill close matches the existing “trim furthest
            // first” heuristic and aligns legacy/orchestrator distribution.
            closes.sort_by(|a, b| {
                let a_reducer = is_protective_close_reducer(a.order_type, pside);
                let b_reducer = is_protective_close_reducer(b.order_type, pside);
                b_reducer
                    .cmp(&a_reducer)
                    .then_with(|| close_reducer_reachability_cmp(a, b, ob))
            });
            if closes.is_empty() {
                return;
            }
            // Set the selected close to close exactly the remaining position after other closes.
            // A protective reducer sorts first, so an ordinary close absorbs the remainder when
            // one exists; otherwise the furthest reducer is used.
            let mut sum_other = 0.0_f64;
            if closes.len() > 1 {
                for o in closes.iter().take(closes.len() - 1) {
                    sum_other += o.qty.abs();
                }
            }
            let needed = (pos_abs - sum_other).max(0.0);
            let i = closes.len().saturating_sub(1);
            // A resting fragment cannot absorb dust without becoming a new order.
            if closes[i].resting_at_limit().is_some() {
                return;
            }
            // Preserve a proven integer budget through allocation. Subtracting
            // sum_other again can lose whole steps even after dust was proven.
            let needed_q = proven_remaining_steps
                .and_then(|steps| {
                    close_qty_absorbing_proven_remainder(
                        closes[i].qty.abs(),
                        steps,
                        exchange.qty_step,
                    )
                })
                .unwrap_or_else(|| {
                    round_(needed, exchange.qty_step).min(round_(pos_abs, exchange.qty_step))
                });
            closes[i].qty = match pside {
                PositionSide::Long => -needed_q,
                PositionSide::Short => needed_q,
            };
        };

        // Compute total close abs qty; validate sign consistency.
        let mut total = 0.0_f64;
        for o in closes.iter() {
            match pside {
                PositionSide::Long => {
                    if o.qty >= 0.0 {
                        continue;
                    }
                    total += o.qty.abs();
                }
                PositionSide::Short => {
                    if o.qty <= 0.0 {
                        continue;
                    }
                    total += o.qty.abs();
                }
            }
        }
        let aggregate_tolerance = f64::EPSILON * total.abs().max(pos_abs) * 4.0;
        if total <= pos_abs + aggregate_tolerance {
            enforce_no_dust_remainder(closes);
            return;
        }

        // Trim ordinary closes before a protective reducer. Within each class,
        // trim furthest-from-fill first.
        closes.sort_by(|a, b| {
            let a_reducer = is_protective_close_reducer(a.order_type, pside);
            let b_reducer = is_protective_close_reducer(b.order_type, pside);
            let da = order_price_diff_strict(a, ob);
            let db = order_price_diff_strict(b, ob);
            match a_reducer
                .cmp(&b_reducer)
                .then_with(|| db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal))
            {
                std::cmp::Ordering::Equal => a
                    .order_type
                    .id()
                    .cmp(&b.order_type.id())
                    .then_with(|| {
                        a.price
                            .partial_cmp(&b.price)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| {
                        a.qty
                            .partial_cmp(&b.qty)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    }),
                other => other,
            }
        });

        let mut excess = total - pos_abs;
        let mut trimmed: Vec<IdealOrder> = Vec::with_capacity(closes.len());
        for mut o in closes.drain(..) {
            let excess_tolerance = f64::EPSILON * total.abs().max(pos_abs) * 4.0;
            if excess <= excess_tolerance {
                trimmed.push(o);
                continue;
            }
            let qty_abs = o.qty.abs();
            if qty_abs <= EPS {
                excess = (excess - qty_abs).max(0.0);
                continue;
            }
            let comparison_tolerance = f64::EPSILON * qty_abs.abs().max(excess.abs()) * 4.0;
            if qty_abs <= excess + comparison_tolerance {
                // drop whole order
                excess -= qty_abs;
                continue;
            }
            let mut new_abs = qty_abs - excess;
            // `qty_abs` and `excess` are intended to be `qty_step`-snapped; using nearest rounding
            // avoids occasional one-step under-trims due to float representation noise.
            new_abs = round_(new_abs, exchange.qty_step);
            if new_abs <= EPS {
                excess = 0.0;
                continue;
            }
            let minimum_qty = calc_min_entry_qty(minimum_price(&o), exchange);
            if new_abs + EPS < minimum_qty {
                // Drop; we prefer removing furthest rather than keeping dust.
                excess = 0.0;
                continue;
            }
            o.qty = if o.qty.is_sign_negative() {
                -new_abs
            } else {
                new_abs
            };
            excess = 0.0;
            trimmed.push(o);
        }
        *closes = trimmed;
        enforce_no_dust_remainder(closes);
    }

    fn close_projection(
        order: &IdealOrder,
        pos: &Position,
        symbol: &SymbolInput,
        global: &OrchestratorGlobal,
    ) -> Result<(ExecutionType, CloseProjection), OrchestratorError> {
        let bot = &symbol_side_input(symbol, order.pside).bot_params;
        let execution_type = if should_use_market_execution(order, global, &symbol.order_book, Some(bot)) {
            ExecutionType::Market
        } else {
            ExecutionType::Limit
        };
        let projection = project_close(
            order.pside,
            order.qty,
            order.price,
            execution_type,
            global.limit_orders_post_only,
            pos,
            &symbol.order_book,
            &symbol.exchange,
            global.market_order_slippage_fraction,
        )
        .ok_or(OrchestratorError::NonFiniteInput {
            field: "close_loss_projection",
            symbol_idx: Some(order.symbol_idx),
        })?;
        Ok((execution_type, projection))
    }

    fn realized_loss_gate_state(
        input: &OrchestratorInput,
    ) -> Result<Option<RealizedLossGateState>, OrchestratorError> {
        let field = |field| OrchestratorError::NonFiniteInput { field, symbol_idx: None };
        let active_cap = active_gate_cap(
            input.global.loss_gate_enabled,
            input.global.loss_gate_max_drawdown_fraction,
        )
        .map_err(|_| field("global.loss_gate_max_drawdown_fraction"))?;
        let Some(max_drawdown_fraction) = active_cap else {
            return Ok(None);
        };
        let balance_raw = input_balance_raw(input);
        let drawdown = input.global.realized_pnl_drawdown;
        let allowance = crate::hsl_decay::allowance(balance_raw, max_drawdown_fraction, drawdown)
            .map_err(|_| field("global.realized_loss_allowance"))?;
        let balance_peak = ((balance_raw as f32) + (drawdown as f32)) as f64;
        Ok(Some(RealizedLossGateState {
            max_drawdown_fraction,
            balance_peak,
            balance_floor: balance_raw - allowance,
            remaining: allowance,
        }))
    }

    fn finalized_closes_with_reducer(
        closes: &[IdealOrder],
        reducer: Option<IdealOrder>,
        pside: PositionSide,
        position: &Position,
        symbol: &SymbolInput,
        global: &OrchestratorGlobal,
        preserve_reducer_qty: bool,
    ) -> Vec<IdealOrder> {
        let mut finalized: Vec<_> = if reducer
            .as_ref()
            .is_some_and(|order| is_panic_close_order_type(order.order_type))
        {
            Vec::new()
        } else {
            closes
                .iter()
                .filter(|order| !is_protective_close_reducer(order.order_type, pside))
                .cloned()
                .collect()
        };
        if let Some(order) = reducer {
            finalized.push(order);
        }
        trim_closes_to_position_reserving(
            pside,
            &mut finalized,
            position.size,
            &symbol.order_book,
            &symbol.exchange,
            Some(global),
            Some(&symbol_side_input(symbol, pside).bot_params),
            preserve_reducer_qty,
        );
        finalized
    }

    struct CloseCandidate {
        order: IdealOrder,
        execution_type: ExecutionType,
        projection: CloseProjection,
        unstuck: Option<UnstuckProposal>,
    }

    impl CloseCandidate {
        fn new(
            order: IdealOrder,
            position: &Position,
            input: &OrchestratorInput,
            unstuck: Option<UnstuckProposal>,
        ) -> Result<Self, OrchestratorError> {
            let symbol = &input.symbols[order.symbol_idx];
            let (execution_type, projection) = close_projection(&order, position, symbol, &input.global)?;
            Ok(Self { order, execution_type, projection, unstuck })
        }

        fn cmp_priority(&self, other: &Self, input: &OrchestratorInput) -> std::cmp::Ordering {
            let key = |candidate: &Self| {
                let order = &candidate.order;
                let symbol = &input.symbols[order.symbol_idx];
                close_fill_priority(
                    order.pside, order.price, symbol_side_input(symbol, order.pside).position.price,
                    &symbol.order_book, candidate.projection.immediately_executable,
                )
            };
            let a = &self.order;
            let b = &other.order;
            compare_close_fill_priority(key(self), key(other))
                .then_with(|| input.symbols[a.symbol_idx].symbol.cmp(&input.symbols[b.symbol_idx].symbol))
                .then_with(|| a.pside.to_pside_int().cmp(&b.pside.to_pside_int()))
                .then_with(|| a.order_type.id().cmp(&b.order_type.id()))
                .then_with(|| a.price.total_cmp(&b.price))
                .then_with(|| a.qty.total_cmp(&b.qty))
                .then_with(|| a.symbol_idx.cmp(&b.symbol_idx))
        }

        fn size(&self, input: &OrchestratorInput, gate: Option<&RealizedLossGateState>) -> Option<f64> {
            let symbol = &input.symbols[self.order.symbol_idx];
            let step = symbol.exchange.qty_step;
            let qty = self.order.qty.abs();
            let headroom = gate.map(|state| state.remaining);
            if let Some(slice) = self.order.resting_at_limit() {
                let source = partial_fills::source(
                    input, self.order.symbol_idx, self.order.pside, false, slice,
                )?;
                if source.remaining_qty < self.projection.minimum_qty {
                    // A resting fragment may satisfy a loss allocation smaller
                    // than the minimum *new* order. Apply the same one-lot
                    // rounding policy, but never submit the exception anew.
                    let mut resting = self.projection;
                    resting.minimum_qty = step;
                    let position = symbol_side_input(symbol, self.order.pside).position.size.abs();
                    let approved = size_to_loss_budget(qty, position, step, resting, headroom, true);
                    if approved == Some(source.remaining_qty) {
                        return approved;
                    }
                    if qty < self.projection.minimum_qty && qty != position {
                        return None;
                    }
                }
            }
            if let Some(unstuck) = self.unstuck {
                unstuck.size(qty, step, self.projection, headroom)
            } else {
                size_to_loss_budget(
                    qty, symbol_side_input(symbol, self.order.pside).position.size.abs(),
                    step, self.projection, headroom, true,
                )
            }
        }

        fn commit(
            &self,
            input: &OrchestratorInput,
            gate: &mut Option<RealizedLossGateState>,
            qty: f64,
            diagnostics: &mut OrchestratorDiagnostics,
        ) -> IdealOrder {
            let mut order = self.order.clone();
            order.qty = qty.copysign(order.qty);
            let loss = self.projection.loss(qty);
            let reason = if qty < self.order.qty.abs() { "sized_to_allowance" } else { "within_bounds" };
            self.observe(input, gate.as_ref(), qty, reason, true, diagnostics);
            if let Some(state) = gate {
                state.remaining = (state.remaining - loss).max(0.0);
            }
            order
        }

        fn observe(
            &self,
            input: &OrchestratorInput,
            gate: Option<&RealizedLossGateState>,
            qty: f64,
            reason: &'static str,
            selected: bool,
            diagnostics: &mut OrchestratorDiagnostics,
        ) {
            let order = &self.order;
            let binding = match (gate, self.unstuck) {
                (Some(state), Some(unstuck)) if unstuck.allowance < state.remaining =>
                    Some(("unstuck", unstuck.allowance)),
                (Some(state), _) => Some(("loss_gate", state.remaining)),
                (None, Some(unstuck)) => Some(("unstuck", unstuck.allowance)),
                _ => None,
            };
            let before = binding.map(|(_, remaining)| remaining);
            // The blocked lot still respects the unstuck allowance and venue minimum.
            // Keep it separate from both the raw proposal and the zero allocation.
            let gate_blocked = reason == "loss_gate_exhausted";
            let reported_qty = if selected || gate_blocked { qty.copysign(order.qty) } else { order.qty };
            let projected_pnl = self.projection.pnl(reported_qty);
            let final_qty = if selected { qty } else { 0.0 };
            let loss = if selected { (-projected_pnl).max(0.0) } else { 0.0 };
            let outcome = if !selected { "blocked" } else if qty < order.qty.abs() { "trimmed" } else { "admitted" };
            if let Some(state) = gate.filter(|_| gate_blocked) {
                let balance_before = state.balance_floor + state.remaining;
                diagnostics.loss_gate_blocks.push(LossGateBlock {
                    symbol_idx: order.symbol_idx,
                    pside: order.pside,
                    order_type: order.order_type,
                    qty: reported_qty,
                    price: order.price,
                    projected_pnl,
                    balance_before,
                    projected_balance_after: balance_before + projected_pnl,
                    balance_peak: state.balance_peak,
                    balance_floor: state.balance_floor,
                    loss_gate_enabled: true,
                    loss_gate_max_drawdown_fraction: state.max_drawdown_fraction,
                });
            }
            if let Some(row) = self.unstuck.and_then(|_| diagnostics.unstuck.iter_mut().find(|row| {
                row.symbol_idx == order.symbol_idx && row.pside == match order.pside {
                    PositionSide::Long => "long", PositionSide::Short => "short",
                }
            })) {
                row.reason = if selected { "selected" } else if gate_blocked {
                    "loss_gate_blocked"
                } else { reason }.to_string();
                row.proposed = true;
                row.selected = selected;
                row.qty = Some(if gate_blocked { reported_qty } else { final_qty.copysign(order.qty) });
                row.price = Some(order.price);
                row.estimated_pnl = Some(projected_pnl);
                row.projected_exposure_ratio = self.unstuck.and_then(|unstuck| {
                    selected.then(|| unstuck.exposure.ratio(qty, projected_pnl)).flatten()
                });
            }
            if input.global.sort_global || !diagnostics.unstuck.is_empty()
                || (is_twel_close_order_type(order.order_type, order.pside)
                    && gate.is_some() && outcome == "trimmed")
            {
                diagnostics.close_allocations.push(CloseAllocationDiagnostic {
                    keep_order_ref: order.resting_at_limit().and_then(|index| {
                        let source = partial_fills::source(input, order.symbol_idx, order.pside, false, index)?;
                        (selected && self.execution_type == ExecutionType::Limit &&
                            source.price == order.price && source.order_type == order.order_type &&
                            source.remaining_qty == qty).then(|| source.order_ref.clone())
                    }),
                    symbol_idx: order.symbol_idx,
                    pside: order.pside,
                    order_type: order.order_type,
                    execution_type: self.execution_type,
                    execution_price: self.projection.execution_price,
                    proposed_qty: order.qty,
                    final_qty: final_qty.copysign(order.qty),
                    price: order.price,
                    estimated_loss: loss,
                    proposed_loss: self.projection.loss(order.qty),
                    headroom_before: before,
                    headroom_after: before.map(|remaining| (remaining - loss).max(0.0)),
                    overshoot: before.map_or(0.0, |remaining| (loss - remaining).max(0.0)),
                    binding_cap: binding.map(|(bind, _)| bind.to_string()),
                    reason: reason.to_string(),
                    outcome: outcome.to_string(),
                    loss_gate_enabled: input.global.loss_gate_enabled,
                    loss_gate_max_drawdown_fraction: input.global.loss_gate_max_drawdown_fraction,
                });
            }
        }

        fn gate_blocked_qty(
            &self,
            input: &OrchestratorInput,
            gate: Option<&RealizedLossGateState>,
        ) -> Option<f64> {
            gate.filter(|state| state.remaining <= 0.0)?;
            // Near break-even, fee rounding can erase the loss on a smaller lot.
            // Only a lot with a projected loss can be reported as a gate block.
            self.size(input, None).filter(|&qty| self.projection.loss(qty) > 0.0)
        }
    }

    struct ClosePosition {
        pside: PositionSide,
        slot: usize,
        reducers: Vec<CloseCandidate>,
        blocked_by_loss_gate: Vec<(CloseCandidate, f64)>,
    }

    fn collect_close_positions(
        input: &OrchestratorInput,
        per_side: &mut [Option<PerSymbolOrders>],
        pside: PositionSide,
        unstuck: &HashMap<(usize, PositionSide), UnstuckProposal>,
        positions: &mut Vec<ClosePosition>,
        diagnostics: &mut OrchestratorDiagnostics,
    ) -> Result<(), OrchestratorError> {
        for (slot, s) in per_side.iter_mut().enumerate().filter_map(|(idx, value)| value.as_mut().map(|s| (idx, s))) {
            let symbol = &input.symbols[s.symbol_idx];
            let finalize = |candidate, preserve| finalized_closes_with_reducer(
                &s.closes, candidate, pside, &s.pos, symbol, &input.global, preserve,
            );
            let mut candidates = s.closes.iter().filter(|order| {
                is_protective_close_reducer(order.order_type, pside)
            });
            if let Some(panic) = candidates.clone().filter(|order| is_panic_close_order_type(order.order_type))
                .min_by(|a, b| close_reducer_preference_cmp(a, b, &symbol.order_book))
            {
                s.closes = finalize(Some(panic.clone()), false);
                continue;
            }

            let mut reducers = Vec::new();
            for proposal in candidates.by_ref() {
                if let Some(order) = finalize(Some(proposal.clone()), false)
                    .into_iter()
                    .find(|order| is_protective_close_reducer(order.order_type, pside))
                {
                    reducers.push(CloseCandidate::new(order, &s.pos, input, None)?);
                }
            }
            if let Some(unstuck) = unstuck.get(&(s.symbol_idx, pside)).copied() {
                let order = IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: s.symbol_idx, pside, qty: unstuck.order.qty,
                    price: unstuck.order.price, order_type: unstuck.order.order_type,
                };
                let mut candidate = CloseCandidate::new(order, &s.pos, input, Some(unstuck))?;
                let step = symbol.exchange.qty_step;
                if let Some(cap) = unstuck.exposure.upper_qty(step, candidate.projection) {
                    candidate.order.qty = cap.copysign(candidate.order.qty);
                    reducers.push(candidate);
                } else {
                    candidate.observe(input, None, 0.0, "no_valid_lot", false, diagnostics);
                }
            }
            if reducers.is_empty() {
                s.closes = finalize(None, false);
            } else {
                positions.push(ClosePosition {
                    pside,
                    slot,
                    reducers,
                    blocked_by_loss_gate: Vec::new(),
                });
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn gate_lossy_closes_by_peak_balance(
        input: &OrchestratorInput,
        per_long: &mut [Option<PerSymbolOrders>],
        per_short: &mut [Option<PerSymbolOrders>],
        diagnostics: &mut OrchestratorDiagnostics,
    ) -> Result<(), OrchestratorError> {
        allocate_close_budget(input, per_long, per_short, &HashMap::new(), diagnostics)
    }

    fn allocate_close_budget(
        input: &OrchestratorInput,
        per_long: &mut [Option<PerSymbolOrders>],
        per_short: &mut [Option<PerSymbolOrders>],
        unstuck: &HashMap<(usize, PositionSide), UnstuckProposal>,
        diagnostics: &mut OrchestratorDiagnostics,
    ) -> Result<(), OrchestratorError> {
        let mut gate = realized_loss_gate_state(input)?;
        let mut positions = Vec::new();
        collect_close_positions(input, per_long, PositionSide::Long, unstuck, &mut positions, diagnostics)?;
        collect_close_positions(input, per_short, PositionSide::Short, unstuck, &mut positions, diagnostics)?;
        let mut picked_unstuck = false;
        while !positions.is_empty() {
            // Preview each position's admissible alternatives against the same
            // remaining headroom. Only the global winner commits a reservation.
            let mut nominees = Vec::with_capacity(positions.len());
            for (i, position) in positions.iter_mut().enumerate() {
                let mut remaining = Vec::with_capacity(position.reducers.len());
                for candidate in position.reducers.drain(..) {
                    if picked_unstuck && candidate.unstuck.is_some() {
                        candidate.observe(
                            input,
                            gate.as_ref(),
                            0.0,
                            "unstuck_already_selected",
                            false,
                            diagnostics,
                        );
                    } else if candidate.size(input, gate.as_ref()).is_none() {
                        if let Some(qty) = candidate.gate_blocked_qty(input, gate.as_ref()) {
                            // Defer observing loss-gate-blocked reducers until this
                            // position resolves so at most one preferred reducer is
                            // marked loss_gate_exhausted when no reducer fits.
                            position.blocked_by_loss_gate.push((candidate, qty));
                        } else {
                            candidate.observe(input, gate.as_ref(), 0.0, "no_valid_lot", false, diagnostics);
                        }
                    } else {
                        remaining.push(candidate);
                    }
                }
                position.reducers = remaining;
                let selected = position.reducers.iter().enumerate().filter_map(|(j, candidate)| {
                    candidate.size(input, gate.as_ref()).map(|qty| (j, qty))
                }).min_by(|&(a, a_qty), &(b, b_qty)| {
                    b_qty.total_cmp(&a_qty)
                        .then_with(|| position.reducers[a].cmp_priority(&position.reducers[b], input))
                });
                if let Some((j, qty)) = selected {
                    position.reducers.swap(0, j);
                    nominees.push((i, 0, qty));
                }
            }
            let best = nominees.into_iter().min_by(|&(i, j, _), &(k, l, _)| {
                positions[i].reducers[j].cmp_priority(&positions[k].reducers[l], input)
            });

            let (idx, selected) = match best {
                Some((idx, j, qty)) => (idx, Some((j, qty))),
                None => (positions.len() - 1, None),
            };
            let position = positions.swap_remove(idx);
            let per_side = if position.pside == PositionSide::Long { &mut *per_long } else { &mut *per_short };
            let s = per_side[position.slot].as_mut().expect("close position remains allocated");
            let symbol = &input.symbols[s.symbol_idx];
            let selected_order = selected.map(|(j, qty)| {
                let mut order = position.reducers[j].order.clone();
                order.qty = qty.copysign(order.qty);
                order
            });
            let finalized = finalized_closes_with_reducer(
                &s.closes, selected_order.clone(), position.pside, &s.pos, symbol,
                &input.global, selected.is_some(),
            );
            if let (Some((j, qty)), Some(selected_order)) = (selected, selected_order) {
                // Dust and aggregate capacity may reshape ordinary closes. A
                // resized reducer is only valid if normalization preserved its
                // exact reservation quantity and execution route.
                if !finalized.iter().any(|order| {
                    order.order_type == selected_order.order_type
                        && order.price == selected_order.price
                        && order.qty == selected_order.qty
                }) {
                    return Err(OrchestratorError::NonFiniteInput {
                        field: "finalized_reducer_quantity",
                        symbol_idx: Some(s.symbol_idx),
                    });
                }
                for (blocked, qty) in &position.blocked_by_loss_gate {
                    let reason = if picked_unstuck && blocked.unstuck.is_some() {
                        "unstuck_already_selected"
                    } else {
                        "loss_gate_exhausted"
                    };
                    blocked.observe(input, gate.as_ref(), *qty, reason, false, diagnostics);
                }
                let candidate = &position.reducers[j];
                for other in position.reducers.iter().skip(1) {
                    other.observe(input, gate.as_ref(), 0.0, "superseded", false, diagnostics);
                }
                picked_unstuck |= candidate.unstuck.is_some();
                candidate.commit(input, &mut gate, qty, diagnostics);
            } else if !position.blocked_by_loss_gate.is_empty() {
                // Match the exact single-reducer precedence used when headroom is available:
                // largest unconstrained executable quantity first, then cmp_priority.
                let preferred = position
                    .blocked_by_loss_gate
                    .iter()
                    .enumerate()
                    .filter(|(_, (candidate, _))| !(picked_unstuck && candidate.unstuck.is_some()))
                    .min_by(|(_, (a, a_qty)), (_, (b, b_qty))| {
                        b_qty.total_cmp(a_qty).then_with(|| a.cmp_priority(b, input))
                    })
                    .map(|(k, _)| k);
                for (k, (blocked, qty)) in position.blocked_by_loss_gate.iter().enumerate() {
                    let reason = if picked_unstuck && blocked.unstuck.is_some() {
                        "unstuck_already_selected"
                    } else if preferred == Some(k) {
                        "loss_gate_exhausted"
                    } else {
                        "superseded"
                    };
                    blocked.observe(input, gate.as_ref(), *qty, reason, false, diagnostics);
                }
            }
            s.closes = finalized;
        }

        if gate.is_none() {
            return Ok(());
        }
        let mut ordinary = Vec::new();
        for (pside, per_side) in [(PositionSide::Long, &mut *per_long), (PositionSide::Short, &mut *per_short)] {
            for (slot, s) in per_side.iter_mut().enumerate().filter_map(|(slot, state)| {
                state.as_mut().map(|state| (slot, state))
            }) {
                let mut reducers = Vec::new();
                for order in s.closes.drain(..) {
                    if is_protective_close_reducer(order.order_type, pside) {
                        reducers.push(order);
                    } else {
                        ordinary.push((slot, CloseCandidate::new(order, &s.pos, input, None)?));
                    }
                }
                s.closes = reducers;
            }
        }
        ordinary.sort_by(|(_, a), (_, b)| a.cmp_priority(b, input));
        for (slot, candidate) in ordinary {
            if let Some(qty) = candidate.size(input, gate.as_ref()) {
                let order = candidate.commit(input, &mut gate, qty, diagnostics);
                let per_side = if order.pside == PositionSide::Long { &mut *per_long } else { &mut *per_short };
                per_side[slot].as_mut().expect("close position remains allocated").closes.push(order);
            } else if let Some(qty) = candidate.gate_blocked_qty(input, gate.as_ref()) {
                candidate.observe(input, gate.as_ref(), qty, "loss_gate_exhausted", false, diagnostics);
            } else {
                candidate.observe(input, gate.as_ref(), 0.0, "no_valid_lot", false, diagnostics);
            }
        }
        Ok(())
    }

    fn twel_repair_target(bot: &BotParams) -> Option<f64> {
        let raw_twel = bot.total_wallet_exposure_limit_ratio;
        let threshold = bot.risk_twel_enforcer_threshold_ratio;
        let target = raw_twel * threshold;
        if raw_twel > 0.0 && threshold > 0.0 && target.is_finite() {
            Some(target)
        } else {
            None
        }
    }

    fn side_twe_after_remaining_twel_closes(
        input: &OrchestratorInput,
        per_side: &[Option<PerSymbolOrders>],
        pside: PositionSide,
        balance: f64,
        apply_remaining_twel_closes: bool,
    ) -> f64 {
        if !balance.is_finite() || balance <= 0.0 {
            return 0.0;
        }
        let mut twe = 0.0;
        for s in per_side.iter().filter_map(|v| v.as_ref()) {
            if s.pos.size == 0.0 {
                continue;
            }
            let Some(sym) = input.symbols.get(s.symbol_idx) else {
                continue;
            };
            let mut abs_size = s.pos.size.abs();
            if apply_remaining_twel_closes {
                let close_qty: f64 = s
                    .closes
                    .iter()
                    .filter(|o| is_twel_close_order_type(o.order_type, pside))
                    .map(|o| o.qty.abs())
                    .sum();
                abs_size = (abs_size - close_qty).max(0.0);
            }
            let exposure =
                calc_wallet_exposure(sym.exchange.c_mult, balance, abs_size, s.pos.price);
            if exposure.is_finite() {
                twe += exposure;
            }
        }
        twe
    }

    fn push_twel_loss_gate_warning_for_side(
        input: &OrchestratorInput,
        per_side: &[Option<PerSymbolOrders>],
        pside: PositionSide,
        candidate_count: usize,
        diagnostics: &mut OrchestratorDiagnostics,
    ) {
        if candidate_count == 0 {
            return;
        }
        let blocked_order_count = diagnostics.loss_gate_blocks.iter()
            .filter(|b| is_twel_close_order_type(b.order_type, pside))
            .count()
            + diagnostics.close_allocations.iter()
                .filter(|row| row.outcome == "trimmed"
                    && row.binding_cap.as_deref() == Some("loss_gate")
                    && is_twel_close_order_type(row.order_type, pside))
                .count();
        if blocked_order_count == 0 {
            return;
        }
        let bot = match pside {
            PositionSide::Long => &input.global.global_bot_params.long,
            PositionSide::Short => &input.global.global_bot_params.short,
        };
        let Some(target) = twel_repair_target(bot) else {
            return;
        };
        let balance_raw = input_balance_raw(input);
        let current_twe =
            side_twe_after_remaining_twel_closes(input, per_side, pside, balance_raw, false);
        let projected_twe_after_allowed_reductions =
            side_twe_after_remaining_twel_closes(input, per_side, pside, balance_raw, true);
        if current_twe <= target + 1e-9 || projected_twe_after_allowed_reductions <= target + 1e-9 {
            return;
        }
        log::warn!(
            "TWEL repair blocked by realized-loss gate: pside={:?} current_twe={:.6} target={:.6} policy={:?} candidates={} blocked={} projected_twe={:.6}",
            pside,
            current_twe,
            target,
            bot.risk_twel_enforcer_policy,
            candidate_count,
            blocked_order_count,
            projected_twe_after_allowed_reductions,
        );
        diagnostics
            .warnings
            .push(OrchestratorWarning::TwelRepairBlockedByLossGate {
                pside,
                current_twe,
                twel_repair_target: target,
                policy: bot.risk_twel_enforcer_policy,
                candidate_count,
                blocked_order_count,
                projected_twe_after_allowed_reductions,
            });
    }

    fn push_twel_loss_gate_warnings(
        input: &OrchestratorInput,
        per_long: &[Option<PerSymbolOrders>],
        per_short: &[Option<PerSymbolOrders>],
        twel_candidate_count_long: usize,
        twel_candidate_count_short: usize,
        diagnostics: &mut OrchestratorDiagnostics,
    ) {
        push_twel_loss_gate_warning_for_side(
            input,
            per_long,
            PositionSide::Long,
            twel_candidate_count_long,
            diagnostics,
        );
        push_twel_loss_gate_warning_for_side(
            input,
            per_short,
            PositionSide::Short,
            twel_candidate_count_short,
            diagnostics,
        );
    }

    fn compute_effective_n_positions(
        n_positions_cfg: usize,
        eligible_len: usize,
        forced_normals_len: usize,
    ) -> usize {
        let base = n_positions_cfg.min(eligible_len);
        base.max(forced_normals_len)
    }

    fn twel_repair_effective_n_positions(
        effective_n_positions: usize,
        open_position_count: usize,
    ) -> usize {
        if effective_n_positions > 0 {
            effective_n_positions
        } else {
            open_position_count
        }
    }

    fn fill_forced_normal_indices(
        symbols: &[SymbolInput],
        pside: PositionSide,
        now_ms: u64,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        for s in symbols {
            if symbol_side_eligible(s, pside, now_ms)
                && symbol_side_input(s, pside).mode == Some(TradingMode::Normal)
            {
                out.push(s.symbol_idx);
            }
        }
    }

    fn one_way_allows_initial_slot(
        symbols: &[SymbolInput],
        symbol_idx: usize,
        pside: PositionSide,
        hedge_mode: bool,
    ) -> bool {
        if hedge_mode {
            return true;
        }
        let s = &symbols[symbol_idx];
        match pside {
            PositionSide::Long => s.short.position.size == 0.0,
            PositionSide::Short => s.long.position.size == 0.0,
        }
    }

    fn unavailable_forager_candidate(
        index: usize,
        reason: ForagerExclusionReason,
        exclusions: &mut Option<&mut Vec<ForagerExclusionDiagnostic>>,
    ) -> ForagerCandidate {
        if let Some(exclusions) = exclusions {
            exclusions.push(ForagerExclusionDiagnostic {
                symbol_idx: index,
                feature: reason.feature(),
                reason,
            });
        }
        ForagerCandidate {
            index,
            enabled: false,
            volume_ema: 0.0,
            log_range_ema: 0.0,
            rms_directionality_score: 0.0,
            bid: 0.0,
            ask: 0.0,
            ema_lower: 0.0,
            ema_upper: 0.0,
            entry_initial_ema_distance_fraction: 0.0,
        }
    }

    fn collect_enabled_forager_candidate_indices_into(
        symbols: &[SymbolInput],
        pside: PositionSide,
        now_ms: u64,
        strategy_kind: StrategyKind,
        hedge_mode: bool,
        filter_enabled: bool,
        balance: f64,
        runtime_budgets: &[RuntimeBudgetState],
        active_flags: Option<&[bool]>,
        derived_cache: &mut [CachedSideDerived],
        out: &mut Vec<usize>,
        diagnostics: &mut OrchestratorDiagnostics,
    ) -> Result<(), OrchestratorError> {
        out.clear();
        out.reserve(symbols.len());
        for s in symbols {
            let side = match pside {
                PositionSide::Long => &s.long,
                PositionSide::Short => &s.short,
            };
            let strategy_params = cached_strategy_params_for_symbol_side(
                derived_cache,
                s.symbol_idx,
                strategy_kind,
                match pside {
                    PositionSide::Long => StrategySide::Long,
                    PositionSide::Short => StrategySide::Short,
                },
                side,
            )?;
            let already_active = active_flags
                .and_then(|flags| flags.get(s.symbol_idx))
                .copied()
                .unwrap_or(false);
            let can_open_initial =
                should_generate_entries(effective_mode(side.mode, false), false, true);
            let min_cost_ok = effective_min_cost_is_low_enough(
                balance,
                filter_enabled,
                s.effective_min_cost,
                &side.bot_params,
                &runtime_budgets[s.symbol_idx],
                strategy_initial_qty_fraction(&strategy_params),
            );
            let eligible_without_min_cost = symbol_side_eligible(s, pside, now_ms)
                && !already_active
                && one_way_allows_initial_slot(symbols, s.symbol_idx, pside, hedge_mode)
                && can_open_initial;
            if eligible_without_min_cost && min_cost_ok {
                out.push(s.symbol_idx);
            } else if eligible_without_min_cost {
                maybe_record_min_effective_cost_block(
                    diagnostics,
                    s.symbol_idx,
                    pside,
                    balance,
                    s.effective_min_cost,
                    filter_enabled,
                    &side.bot_params,
                    &runtime_budgets[s.symbol_idx],
                    strategy_initial_qty_fraction(&strategy_params),
                );
            }
        }
        Ok(())
    }

    fn build_forager_candidates_into(
        symbols: &[SymbolInput],
        candidate_indices: &[usize],
        pside: PositionSide,
        strategy_kind: StrategyKind,
        cfg: &ForagerSelectionConfig,
        derived_cache: &mut [CachedSideDerived],
        out: &mut Vec<ForagerCandidate>,
        diagnostics: &mut OrchestratorDiagnostics,
        mut exclusions: Option<&mut Vec<ForagerExclusionDiagnostic>>,
    ) -> Result<(), OrchestratorError> {
        let normalized_weights =
            cfg.weights
                .canonicalize()
                .map_err(|_| OrchestratorError::NonFiniteInput {
                    field: "forager_score_weights",
                    symbol_idx: None,
                })?;
        let volume_required = cfg.require_forager && normalized_weights.volume != 0.0;
        let log_range_required = cfg.require_forager && normalized_weights.log_range != 0.0;
        let ema_readiness_required = cfg.require_forager && normalized_weights.ema_readiness != 0.0;
        out.clear();
        out.reserve(candidate_indices.len());
        for &symbol_idx in candidate_indices {
            let s = &symbols[symbol_idx];
            let forager_m1 = s.forager_m1.as_ref().unwrap_or(&s.emas.m1);
            let side = match pside {
                PositionSide::Long => &s.long,
                PositionSide::Short => &s.short,
            };
            let strategy_params = cached_strategy_params_for_symbol_side(
                derived_cache,
                s.symbol_idx,
                strategy_kind,
                match pside {
                    PositionSide::Long => StrategySide::Long,
                    PositionSide::Short => StrategySide::Short,
                },
                side,
            )?;
            let volume_ema = if volume_required {
                let value = match ema_lookup(
                    &forager_m1.volume,
                    side.bot_params.forager_volume_ema_span_minutes,
                ) {
                    Some(value) => value,
                    None => {
                        handle_strategy_input_error(
                            OrchestratorError::MissingEma {
                                symbol_idx: s.symbol_idx,
                            },
                            s,
                            pside,
                            StrategyInputScope::ForagerSelection,
                            diagnostics,
                        )?;
                        out.push(unavailable_forager_candidate(
                            s.symbol_idx,
                            ForagerExclusionReason::MissingVolume,
                            &mut exclusions,
                        ));
                        continue;
                    }
                };
                require_forager_input(s.symbol_idx, "forager_volume_ema", value)?
            } else {
                0.0
            };
            let log_range_ema = if log_range_required {
                let value = match ema_lookup(
                    &forager_m1.log_range,
                    side.bot_params.forager_log_range_ema_span_minutes,
                ) {
                    Some(value) => value,
                    None => {
                        handle_strategy_input_error(
                            OrchestratorError::MissingEma {
                                symbol_idx: s.symbol_idx,
                            },
                            s,
                            pside,
                            StrategyInputScope::ForagerSelection,
                            diagnostics,
                        )?;
                        out.push(unavailable_forager_candidate(
                            s.symbol_idx,
                            ForagerExclusionReason::MissingLogRange,
                            &mut exclusions,
                        ));
                        continue;
                    }
                };
                require_forager_input(s.symbol_idx, "forager_log_range_ema", value)?
            } else {
                0.0
            };
            let (bid, ask, ema_lower, ema_upper, entry_initial_ema_distance_fraction) =
                if ema_readiness_required {
                    let (ema_bands, entry_initial_ema_distance_fraction) =
                        match cached_initial_entry_basis(
                            derived_cache,
                            s.symbol_idx,
                            &s.emas,
                            &strategy_params,
                        ) {
                            Ok(v) => v,
                            Err(err @ OrchestratorError::ZeroVolatilityDistance { .. }) => {
                                handle_strategy_input_error(
                                    err,
                                    s,
                                    pside,
                                    StrategyInputScope::ForagerSelection,
                                    diagnostics,
                                )?;
                                out.push(unavailable_forager_candidate(
                                    s.symbol_idx,
                                    ForagerExclusionReason::InvalidEntryOffset,
                                    &mut exclusions,
                                ));
                                continue;
                            }
                            Err(OrchestratorError::MissingEma { .. }) => {
                                out.push(unavailable_forager_candidate(
                                    s.symbol_idx,
                                    ForagerExclusionReason::MissingEmaBands,
                                    &mut exclusions,
                                ));
                                continue;
                            }
                            Err(OrchestratorError::NonFiniteInput {
                                field: "ema_bands",
                                ..
                            }) => {
                                out.push(unavailable_forager_candidate(
                                    s.symbol_idx,
                                    ForagerExclusionReason::InvalidEmaBands,
                                    &mut exclusions,
                                ));
                                continue;
                            }
                            Err(err) => return Err(err),
                        };
                    let entry_initial_ema_distance_fraction = match require_forager_input(
                        s.symbol_idx,
                        "entry_initial_ema_distance_fraction",
                        entry_initial_ema_distance_fraction,
                    ) {
                        Ok(v) => v,
                        Err(_) => {
                            out.push(unavailable_forager_candidate(
                                s.symbol_idx,
                                ForagerExclusionReason::InvalidEntryOffset,
                                &mut exclusions,
                            ));
                            continue;
                        }
                    };
                    (
                        require_forager_input(
                            s.symbol_idx,
                            "forager_market_bid",
                            s.order_book.bid,
                        )?,
                        require_forager_input(
                            s.symbol_idx,
                            "forager_market_ask",
                            s.order_book.ask,
                        )?,
                        ema_bands.lower,
                        ema_bands.upper,
                        entry_initial_ema_distance_fraction,
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                };
            out.push(ForagerCandidate {
                index: s.symbol_idx,
                enabled: true,
                volume_ema,
                log_range_ema,
                // Filled below for every candidate with the other required features.
                rms_directionality_score: 0.0,
                bid,
                ask,
                ema_lower,
                ema_upper,
                entry_initial_ema_distance_fraction,
            });
        }
        if cfg.require_forager && normalized_weights.rms_directionality > 0.0 {
            for candidate in out.iter_mut().filter(|candidate| candidate.enabled) {
                let s = &symbols[candidate.index];
                let side = symbol_side_input(s, pside);
                match signed_rms_directionality(s, &side.bot_params, true) {
                    Ok(value) => candidate.rms_directionality_score = value.abs(),
                    Err(err @ OrchestratorError::RmsDirectionalityUnavailable { .. }) => {
                        handle_strategy_input_error(
                            err,
                            s,
                            pside,
                            StrategyInputScope::ForagerSelection,
                            diagnostics,
                        )?;
                        let reason = if s
                            .rms_directionality_warmup_spans
                            .contains(&side.bot_params.rms_directionality_ema_span_minutes)
                        {
                            ForagerExclusionReason::RmsWarmup
                        } else {
                            ForagerExclusionReason::MissingRms
                        };
                        *candidate =
                            unavailable_forager_candidate(s.symbol_idx, reason, &mut exclusions);
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(())
    }

    fn select_forager_for_side(
        input: &OrchestratorInput,
        candidate_indices: &[usize],
        pside: PositionSide,
        slots_to_fill: usize,
        derived_cache: &mut [CachedSideDerived],
        features: &mut Vec<ForagerCandidate>,
        diagnostics: &mut OrchestratorDiagnostics,
        collect_live_diagnostics: bool,
    ) -> Result<Vec<usize>, OrchestratorError> {
        let global = &input.global;
        let (weights, position_side, score_hysteresis_margin, ranking_ready, incumbents) =
            match pside {
                PositionSide::Long => (
                    &global.global_bot_params.long.forager_score_weights,
                    ForagerPositionSide::Long,
                    global.forager_score_hysteresis.long,
                    input.forager_ranking_ready.long,
                    input.forager_hysteresis.as_ref().map(|h| &h.incumbent_long),
                ),
                PositionSide::Short => (
                    &global.global_bot_params.short.forager_score_weights,
                    ForagerPositionSide::Short,
                    global.forager_score_hysteresis.short,
                    input.forager_ranking_ready.short,
                    input.forager_hysteresis.as_ref().map(|h| &h.incumbent_short),
                ),
            };
        let candidate_count = candidate_indices.len();
        let cfg = ForagerSelectionConfig {
            slots_to_fill,
            weights: weights.clone(),
            require_forager: candidate_count > slots_to_fill,
            position_side,
            score_hysteresis_margin,
            incumbent_indices: incumbents.cloned().unwrap_or_default(),
        };
        let deferred = !ranking_ready && candidate_count != 0;
        let mut exclusions = Vec::new();
        // Even when the startup gate defers admission, validate submitted inputs
        // that would be required for ranking this cohort.
        build_forager_candidates_into(
            &input.symbols,
            candidate_indices,
            pside,
            global.strategy_kind,
            &cfg,
            derived_cache,
            features,
            diagnostics,
            (collect_live_diagnostics && !deferred).then_some(&mut exclusions),
        )?;
        let (selection, eligible_count, deferral_reason) = if deferred {
            (
                ForagerSelectionResult::default(),
                0,
                Some(ForagerRankingDeferralReason::StartupRefreshPending),
            )
        } else {
            let selection = select_eligible_forager_candidates(features, &cfg)
                .map_err(map_forager_selection_error)?;
            (selection, candidate_count - exclusions.len(), None)
        };
        if collect_live_diagnostics {
            record_forager_selection_diagnostic(
                diagnostics,
                pside,
                &cfg,
                &selection,
                candidate_count,
                eligible_count,
                exclusions,
                deferral_reason,
            );
        }
        Ok(selection.selected_indices)
    }

    /// Minimal contract for a committed full-position protective exit. No account
    /// balance, historical equity, entry strategy, or position cost basis is consumed.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct ProtectiveCloseInput {
        pub symbol_idx: usize,
        pub pside: PositionSide,
        pub position_size: f64,
        pub order_book: OrderBook,
        pub price_step: f64,
        pub execution_type: ExecutionType,
    }

    pub fn compute_protective_closes(
        inputs: &[ProtectiveCloseInput],
    ) -> Result<Vec<ExecutableOrder>, &'static str> {
        let mut seen = HashSet::new();
        let mut orders = Vec::new();
        for input in inputs {
            if !seen.insert((input.symbol_idx, input.pside)) {
                return Err("duplicate protective close scope");
            }
            if !input.position_size.is_finite()
                || (input.pside == PositionSide::Long && input.position_size < 0.0)
                || (input.pside == PositionSide::Short && input.position_size > 0.0)
                || !input.price_step.is_finite()
                || input.price_step <= 0.0
                || !input.order_book.bid.is_finite()
                || input.order_book.bid <= 0.0
                || !input.order_book.ask.is_finite()
                || input.order_book.ask < input.order_book.bid
            {
                return Err("invalid protective close input");
            }
            if input.position_size == 0.0 {
                continue;
            }
            let order = panic_close_order(
                input.symbol_idx,
                input.pside,
                input.position_size,
                &input.order_book,
                input.price_step,
            )
            .ok_or("invalid protective close result")?;
            orders.push(ExecutableOrder {
                keep_order_ref: None,
                residual_order_ref: None,
                symbol_idx: order.symbol_idx,
                pside: order.pside,
                qty: order.qty,
                price: order.price,
                order_type: order.order_type,
                execution_type: input.execution_type,
                execution_priority: ExecutionPriority::RiskCritical,
            });
        }
        Ok(orders)
    }

    fn calc_panic_close(
        symbol_idx: usize,
        pside: PositionSide,
        pos: &Position,
        ob: &OrderBook,
        exchange: &ExchangeParams,
    ) -> Option<IdealOrder> {
        panic_close_order(symbol_idx, pside, pos.size, ob, exchange.price_step)
    }

    fn panic_close_order(
        symbol_idx: usize,
        pside: PositionSide,
        position_size: f64,
        ob: &OrderBook,
        price_step: f64,
    ) -> Option<IdealOrder> {
        if position_size == 0.0 {
            return None;
        }
        let qty = match pside {
            PositionSide::Long => -position_size.abs(),
            PositionSide::Short => position_size.abs(),
        };
        let price = panic_limit_price(pside, ob, price_step);
        if !(price.is_finite() && price > 0.0 && qty.is_finite() && qty != 0.0) {
            return None;
        }
        Some(IdealOrder {
            resting_slice: None,
            passive_only: false,
            symbol_idx,
            pside,
            qty,
            price,
            order_type: match pside {
                PositionSide::Long => OrderType::ClosePanicLong,
                PositionSide::Short => OrderType::ClosePanicShort,
            },
        })
    }

    pub(crate) fn panic_limit_price(pside: PositionSide, ob: &OrderBook, price_step: f64) -> f64 {
        match pside {
            PositionSide::Long => {
                let touch = tolerant_round_dn_preserve_step(ob.ask, price_step);
                tolerant_round_dn_preserve_step(touch - price_step, price_step).max(price_step)
            }
            PositionSide::Short => {
                let touch = tolerant_round_up_preserve_step(ob.bid, price_step);
                tolerant_round_up_preserve_step(touch + price_step, price_step)
            }
        }
    }

    fn should_generate_entries(mode: TradingMode, has_pos: bool, allow_initial: bool) -> bool {
        match mode {
            TradingMode::Manual => false,
            TradingMode::Panic => false,
            TradingMode::TpOnly => false,
            TradingMode::GracefulStop => has_pos, // only blocks initial entries
            TradingMode::Normal => has_pos || allow_initial,
        }
    }

    fn should_generate_closes(mode: TradingMode, has_pos: bool) -> bool {
        match mode {
            TradingMode::Manual => false,
            TradingMode::GracefulStop => has_pos,
            TradingMode::TpOnly => has_pos,
            TradingMode::Panic => has_pos,
            TradingMode::Normal => has_pos,
        }
    }

    fn handle_strategy_input_error(
        err: OrchestratorError,
        symbol: &SymbolInput,
        pside: PositionSide,
        scope: StrategyInputScope,
        diagnostics: &mut OrchestratorDiagnostics,
    ) -> Result<(), OrchestratorError> {
        let explicitly_unavailable = match &err {
            OrchestratorError::MissingEma { .. } => symbol.allow_missing_strategy_inputs,
            OrchestratorError::RmsDirectionalityUnavailable { .. }
            | OrchestratorError::ZeroVolatilityDistance { .. } => true,
            OrchestratorError::MissingTrailing { .. } => {
                !symbol_side_input(symbol, pside).trailing_available
            }
            _ => false,
        };
        if explicitly_unavailable {
            let warning = OrchestratorWarning::StrategyInputUnavailable {
                symbol_idx: symbol.symbol_idx,
                pside,
                scope,
            };
            if !diagnostics.warnings.contains(&warning) {
                diagnostics.warnings.push(warning);
            }
            Ok(())
        } else {
            Err(err)
        }
    }

    fn strategy_order_generation_needs_ema_for_symbol_side(
        params: &StrategyParams,
        pside: PositionSide,
        wants_entries: bool,
        wants_closes: bool,
        position: &Position,
        exchange: &ExchangeParams,
        order_book: &OrderBook,
        bot_params: &BotParams,
        runtime_budget: RuntimeBudgetState,
        balance: f64,
    ) -> bool {
        match params {
            StrategyParams::TrailingMartingale(params) => {
                if !wants_entries {
                    return false;
                }
                match params.entry.ema_gate_mode {
                    EmaGateMode::Disabled => false,
                    EmaGateMode::All => true,
                    EmaGateMode::Initial => true,
                    EmaGateMode::Reentry => {
                        if position.size == 0.0 {
                            return false;
                        }
                        let initial_price = match pside {
                            PositionSide::Long => order_book.bid,
                            PositionSide::Short => order_book.ask,
                        };
                        if !initial_price.is_finite() || initial_price <= exchange.price_step {
                            return false;
                        }
                        let runtime_context = RuntimeOrderContext {
                            effective_wallet_exposure_limit_ratio: runtime_budget
                                .effective_wallet_exposure_limit_ratio,
                        };
                        let initial_qty = calc_initial_entry_qty(
                            exchange,
                            bot_params,
                            &runtime_context,
                            &params.entry,
                            balance,
                            initial_price,
                        )
                        .abs();
                        !initial_qty.is_finite()
                            || initial_qty <= 0.0
                            || position.size.abs() >= initial_qty * 0.8
                    }
                }
            }
            StrategyParams::EmaAnchor(_) => wants_entries || wants_closes,
        }
    }

    fn effective_mode(mode: Option<TradingMode>, has_pos: bool) -> TradingMode {
        match mode {
            Some(TradingMode::GracefulStop) if has_pos => TradingMode::Normal,
            Some(m) => m,
            None => TradingMode::Normal,
        }
    }

    fn strategy_kind_for_symbol_side(global: &OrchestratorGlobal) -> StrategyKind {
        global.strategy_kind
    }

    fn append_strategy_orders_as_ideal(
        target: &mut Vec<IdealOrder>,
        orders: Vec<crate::types::Order>,
        symbol_idx: usize,
        pside: PositionSide,
    ) {
        for order in orders {
            target.push(IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx,
                pside,
                qty: order.qty,
                price: order.price,
                order_type: order.order_type,
            });
        }
    }

    fn calc_independent_wel_ideal_order(
        input: &OrchestratorInput,
        symbol: &SymbolInput,
        pside: PositionSide,
        runtime_budget: RuntimeBudgetState,
    ) -> Option<IdealOrder> {
        if !matches!(input.global.strategy_kind, StrategyKind::TrailingMartingale) {
            return None;
        }
        let side = match pside {
            PositionSide::Long => &symbol.long,
            PositionSide::Short => &symbol.short,
        };
        if side.position.size == 0.0 {
            return None;
        }
        let state = StateParams {
            balance: input.balance,
            order_book: symbol.order_book,
            ..Default::default()
        };
        let runtime_context = RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: runtime_budget.effective_wallet_exposure_limit_ratio,
        };
        let wallet_exposure = calc_wallet_exposure(
            symbol.exchange.c_mult,
            input.balance,
            side.position.size.abs(),
            side.position.price,
        );
        let order = match pside {
            PositionSide::Long => calc_wel_auto_reduce_long(
                &symbol.exchange,
                &state,
                &side.bot_params,
                &runtime_context,
                &side.position,
                wallet_exposure,
            ),
            PositionSide::Short => calc_wel_auto_reduce_short(
                &symbol.exchange,
                &state,
                &side.bot_params,
                &runtime_context,
                &side.position,
                wallet_exposure,
            ),
        }?;
        Some(IdealOrder {
            resting_slice: None,
            passive_only: false,
            symbol_idx: symbol.symbol_idx,
            pside,
            qty: order.qty,
            price: order.price,
            order_type: order.order_type,
        })
    }

    fn signed_rms_directionality(
        symbol: &SymbolInput,
        bp: &BotParams,
        forager: bool,
    ) -> Result<f64, OrchestratorError> {
        let bundle = if forager {
            symbol.forager_m1.as_ref().unwrap_or(&symbol.emas.m1)
        } else {
            &symbol.emas.m1
        };
        let value = ema_lookup(&bundle.signed_rms_directionality, bp.rms_directionality_ema_span_minutes)
            .ok_or_else(|| {
                let unavailable = if forager {
                    &symbol.rms_directionality_unavailable.forager
                } else {
                    &symbol.rms_directionality_unavailable.current
                };
                if symbol
                    .rms_directionality_warmup_spans
                    .contains(&bp.rms_directionality_ema_span_minutes)
                    || unavailable.contains(&bp.rms_directionality_ema_span_minutes)
                {
                    OrchestratorError::RmsDirectionalityUnavailable {
                        symbol_idx: symbol.symbol_idx,
                    }
                } else {
                    OrchestratorError::MissingEma {
                        symbol_idx: symbol.symbol_idx,
                    }
                }
            })?;
        if !value.is_finite() || value.abs() > 1.0 {
            return Err(OrchestratorError::NonFiniteInput {
                symbol_idx: Some(symbol.symbol_idx),
                field: "signed_rms_directionality",
            });
        }
        Ok(value)
    }

    fn unavailable_rms_decision(
        input: &OrchestratorInput,
        symbol: &SymbolInput,
        pside: PositionSide,
        exposure: Option<f64>,
        strategy: Option<&StrategyParams>,
    ) -> Result<CooldownDecision, OrchestratorError> {
        let side = symbol_side_input(symbol, pside);
        let bp = &side.bot_params;
        let span = bp.rms_directionality_ema_span_minutes;
        let unavailable = OrchestratorError::RmsDirectionalityUnavailable {
            symbol_idx: symbol.symbol_idx,
        };
        match side.last_increase_fill_timestamp_ms {
            Some(last) if last > 0 && last <= input.timestamp_ms => {}
            None => {
                // A restart loses the position-delta guard. An empty, confirmed
                // lookback proves expiry without inventing a last fill.
                let Some(start) = side.cooldown_history_start_ms else {
                    return Err(unavailable);
                };
                let Some(ceiling) = bp.entry_cooldown_max_duration_minutes else {
                    return Err(unavailable);
                };
                if start > input.timestamp_ms
                    || crate::entry_cooldown::EntryCooldown::new(ceiling)
                        .is_active(input.timestamp_ms, Some(start))
                {
                    return Err(unavailable);
                }
            }
            _ => return Err(unavailable),
        }
        // A partial reference can have an independent fill clock.
        if !symbol
            .rms_directionality_unavailable
            .current
            .contains(&span)
            || symbol.rms_directionality_warmup_spans.contains(&span)
            || !order_increases_position(pside, side.position.size)
            || !input.global.side_activation.for_side(pside.to_pside_int())
            || !is_pside_enabled(&input.global.global_bot_params, pside)
            || !should_generate_entries(effective_mode(side.mode, true), true, false)
            || input
                .partial_fills
                .iter()
                .any(|group| group.symbol_idx == symbol.symbol_idx && group.pside == pside)
        {
            return Err(unavailable);
        }
        // The validator has the submitted input, not the planner's cache.
        let single = match strategy {
            Some(params) => single_add_strategy(params),
            None => {
                let strategy_side = match pside {
                    PositionSide::Long => StrategySide::Long,
                    PositionSide::Short => StrategySide::Short,
                };
                single_add_strategy(&symbol_strategy_params(
                    symbol.symbol_idx,
                    input.global.strategy_kind,
                    strategy_side,
                    side,
                )?)
            }
        };
        crate::entry_cooldown::invariant_action(
            bp,
            exposure,
            input.timestamp_ms,
            side.last_increase_fill_timestamp_ms,
            single,
        )
        .map_err(|_| OrchestratorError::NonFiniteInput {
            symbol_idx: Some(symbol.symbol_idx),
            field: "entry_cooldown",
        })?
        .map(CooldownDecision::Invariant)
        .ok_or(unavailable)
    }

    fn effective_cooldown(
        input: &OrchestratorInput,
        symbol: &SymbolInput,
        pside: PositionSide,
        runtime_budget: RuntimeBudgetState,
        strategy: Option<&StrategyParams>,
    ) -> Result<CooldownDecision, OrchestratorError> {
        let side = symbol_side_input(symbol, pside);
        let bp = &side.bot_params;
        crate::entry_cooldown::validate(bp).map_err(|_| OrchestratorError::NonFiniteInput {
            symbol_idx: Some(symbol.symbol_idx),
            field: "entry_cooldown",
        })?;
        if let Some(minutes) = crate::entry_cooldown::constant_duration(bp) {
            return Ok(CooldownDecision::Minutes(minutes));
        }
        // A held position with no remaining allocation is beyond any finite ratio.
        // Saturate the bounded duration without dividing by zero.
        if bp.entry_cooldown_weights_minutes.exposure_ratio > 0.0
            && side.position.size != 0.0
            && runtime_budget.effective_wallet_exposure_limit_ratio == 0.0
        {
            let ceiling = bp
                .entry_cooldown_max_duration_minutes
                .expect("validated modifier ceiling");
            return Ok(CooldownDecision::Minutes(ceiling));
        }
        let exposure = if bp.entry_cooldown_weights_minutes.exposure_ratio > 0.0 {
            let limit = runtime_budget.effective_wallet_exposure_limit_ratio;
            Some(if side.position.size == 0.0 {
                0.0
            } else if limit > 0.0 {
                calc_wallet_exposure(
                    symbol.exchange.c_mult,
                    input.balance,
                    side.position.size.abs(),
                    side.position.price,
                ) / limit
            } else {
                return Err(OrchestratorError::NonFiniteInput {
                    symbol_idx: Some(symbol.symbol_idx),
                    field: "entry_cooldown_exposure_limit",
                });
            })
        } else {
            None
        };
        let adverse = if bp.entry_cooldown_weights_minutes.adverse_directionality > 0.0 {
            let signed = match signed_rms_directionality(symbol, bp, false) {
                Ok(value) => value,
                Err(OrchestratorError::RmsDirectionalityUnavailable { .. }) => {
                    return unavailable_rms_decision(input, symbol, pside, exposure, strategy);
                }
                Err(err) => return Err(err),
            };
            Some(
                (if pside == PositionSide::Long {
                    -signed
                } else {
                    signed
                })
                .max(0.0),
            )
        } else {
            None
        };
        crate::entry_cooldown::effective_duration(bp, exposure, adverse)
            .map(CooldownDecision::Minutes)
            .map_err(|_| OrchestratorError::NonFiniteInput {
                symbol_idx: Some(symbol.symbol_idx),
                field: "entry_cooldown",
            })
    }

    pub fn entry_cooldown_durations_json(
        raw: &str,
        include_invariant_actions: bool,
    ) -> Result<String, String> {
        let input: OrchestratorInput = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let mut result = std::collections::BTreeMap::new();
        for symbol in &input.symbols {
            for (name, pside) in [("long", PositionSide::Long), ("short", PositionSide::Short)] {
                let side = symbol_side_input(symbol, pside);
                let value = match effective_cooldown(
                    &input,
                    symbol,
                    pside,
                    resolve_runtime_budget(side, side.bot_params.n_positions),
                    None,
                ) {
                    Ok(value) if include_invariant_actions || value.minutes().is_some() => {
                        Some(value)
                    }
                    Ok(_) => None,
                    Err(
                        OrchestratorError::MissingEma { .. }
                        | OrchestratorError::RmsDirectionalityUnavailable { .. },
                    ) => None,
                    Err(err) => return Err(format!("{err:?}")),
                };
                result.insert(format!("{}:{name}", symbol.symbol_idx), value);
            }
        }
        serde_json::to_string(&result).map_err(|e| e.to_string())
    }

    fn generate_strategy_ideal_orders(
        input: &OrchestratorInput,
        symbol: &SymbolInput,
        pside: PositionSide,
        cache: &mut [CachedSideDerived],
        runtime_budget: RuntimeBudgetState,
        wants_entries: bool,
        wants_closes: bool,
        // Reference branches reuse the factual cooldown and expand without peek hints.
        reference_cooldown: Option<f64>,
    ) -> Result<(Vec<IdealOrder>, Vec<IdealOrder>, CooldownDecision), OrchestratorError> {
        let (strategy_side, side) = match pside {
            PositionSide::Long => (StrategySide::Long, &symbol.long),
            PositionSide::Short => (StrategySide::Short, &symbol.short),
        };
        let strategy_params = cached_strategy_params_for_symbol_side(
            cache,
            symbol.symbol_idx,
            input.global.strategy_kind,
            strategy_side,
            side,
        )?;
        if !side.trailing_available
            && strategy_needs_trailing_for_request(&strategy_params, wants_entries, wants_closes)
        {
            return Err(OrchestratorError::MissingTrailing {
                symbol_idx: symbol.symbol_idx,
            });
        }
        let ema_bands = if strategy_order_generation_needs_ema_for_symbol_side(
            &strategy_params,
            pside,
            wants_entries,
            wants_closes,
            &side.position,
            &symbol.exchange,
            &symbol.order_book,
            &side.bot_params,
            runtime_budget,
            input.balance,
        ) {
            cached_ema_bands(cache, symbol.symbol_idx, &symbol.emas, &strategy_params)?
        } else {
            EMABands::default()
        };
        let log_range_ema_1h = if strategy_needs_log_range_1h_for_request(
            &strategy_params,
            wants_entries,
            wants_closes,
        ) {
            cached_log_range_ema_1h(cache, symbol.symbol_idx, &symbol.emas, &strategy_params)?
        } else {
            0.0
        };
        let log_range_ema_1m = if strategy_needs_log_range_1m_for_request(
            &strategy_params,
            wants_entries,
            wants_closes,
        ) {
            cached_log_range_ema_1m(cache, symbol.symbol_idx, &symbol.emas, &strategy_params)?
        } else {
            0.0
        };
        let state = StateParams {
            balance: input.balance,
            order_book: symbol.order_book,
            ema_bands,
            log_range_ema_1m,
            log_range_ema_1h,
        };
        let deferred = match &strategy_params {
            StrategyParams::TrailingMartingale(tm)
                if side.position.size != 0.0 && tm.can_defer_volatility_distance() =>
            {
                let close = tm.close_params();
                if wants_closes
                    && crate::closes::close_retracement_deferred(
                        &state,
                        &close,
                        crate::closes::calc_close_retracement_fraction(&state, &close),
                    )
                {
                    Some("close.retracement")
                } else if wants_entries {
                    let limit = wallet_exposure_limit_ratio_with_allowance_from_base(
                        &side.bot_params,
                        runtime_budget.effective_wallet_exposure_limit_ratio,
                    );
                    crate::entries::entry_branch_distances(
                        &symbol.exchange,
                        &state,
                        &tm.entry_params(),
                        &side.position,
                        limit,
                    )
                    .1
                } else {
                    None
                }
            }
            StrategyParams::EmaAnchor(ea)
                if ea.offset_deferred(
                    strategy_initial_entry_offset_fraction(
                        &strategy_params,
                        log_range_ema_1h,
                        log_range_ema_1m,
                    ),
                    log_range_ema_1h,
                    log_range_ema_1m,
                ) =>
            {
                Some("offset")
            }
            _ => None,
        };
        if let Some(field) = deferred {
            return Err(OrchestratorError::ZeroVolatilityDistance {
                symbol_idx: symbol.symbol_idx,
                field,
            });
        }
        let cooldown = if let Some(actual) = reference_cooldown {
            CooldownDecision::Minutes(actual)
        } else if wants_entries {
            effective_cooldown(input, symbol, pside, runtime_budget, Some(&strategy_params))?
        } else {
            CooldownDecision::Minutes(0.0)
        };
        let generated = generate_strategy_orders(
            strategy_kind_for_symbol_side(&input.global),
            strategy_side,
            StrategyRequest {
                wants_entries,
                wants_closes,
                exchange: &symbol.exchange,
                state: &state,
                bot_params: &side.bot_params,
                strategy_params: &strategy_params,
                runtime_budget,
                position: &side.position,
                trailing: &side.trailing,
                close_grid_from_current_snapshot: input.global.loss_gate_enabled
                    || (input.global.auto_unstuck_allowed == Some(true)
                        && side.bot_params.unstuck_enabled),
                next_candle: symbol.next_candle.as_ref().filter(|_| reference_cooldown.is_none()).map(|candle| NextStepHint {
                    limit_order_fill_buffer_fraction: candle.limit_order_fill_buffer_fraction,
                    low: candle.low,
                    high: candle.high,
                    tradable: candle.tradable,
                }),
                peek: input.peek_hints.as_ref().filter(|_| reference_cooldown.is_none()).map(|hints| PeekBehavior {
                    expand_entries: match pside {
                        PositionSide::Long => hints.expand_grid_long.contains(&symbol.symbol_idx),
                        PositionSide::Short => hints.expand_grid_short.contains(&symbol.symbol_idx),
                    },
                    expand_closes: match pside {
                        PositionSide::Long => hints.expand_close_long.contains(&symbol.symbol_idx),
                        PositionSide::Short => {
                            hints.expand_close_short.contains(&symbol.symbol_idx)
                        }
                    },
                }),
            },
        );
        let mut entries = Vec::new();
        append_strategy_orders_as_ideal(&mut entries, generated.entries, symbol.symbol_idx, pside);
        match cooldown.action(
            input.timestamp_ms,
            side.last_increase_fill_timestamp_ms,
            single_add_strategy(&strategy_params),
        ) {
            AddAction::Blocked => {
                entries.retain(|order| !order_increases_position(pside, order.qty))
            }
            AddAction::Single => keep_only_first_add_order(&mut entries, pside),
            AddAction::Ladder => {}
        }
        let mut closes = Vec::new();
        append_strategy_orders_as_ideal(&mut closes, generated.closes, symbol.symbol_idx, pside);
        Ok((entries, closes, cooldown))
    }

    /// Live degraded close fallback for a held side whose trailing extrema are
    /// explicitly unavailable. Returns `Ok(None)` when no safe close can be
    /// evaluated: the strategy has no threshold-only form, or the effective
    /// close threshold is not strictly positive at the current exposure.
    fn generate_degraded_threshold_closes(
        input: &OrchestratorInput,
        symbol: &SymbolInput,
        pside: PositionSide,
        cache: &mut [CachedSideDerived],
        runtime_budget: RuntimeBudgetState,
    ) -> Result<Option<Vec<IdealOrder>>, OrchestratorError> {
        let (strategy_side, side) = match pside {
            PositionSide::Long => (StrategySide::Long, &symbol.long),
            PositionSide::Short => (StrategySide::Short, &symbol.short),
        };
        if side.position.size == 0.0 {
            return Ok(None);
        }
        let degraded = match cached_strategy_params_for_symbol_side(
            cache,
            symbol.symbol_idx,
            input.global.strategy_kind,
            strategy_side,
            side,
        )? {
            StrategyParams::TrailingMartingale(tm) => tm.without_close_retracement(),
            StrategyParams::EmaAnchor(_) => return Ok(None),
        };
        let degraded_params = StrategyParams::TrailingMartingale(degraded);
        let log_range_ema_1h =
            if strategy_needs_log_range_1h_for_request(&degraded_params, false, true) {
                cached_log_range_ema_1h(cache, symbol.symbol_idx, &symbol.emas, &degraded_params)?
            } else {
                0.0
            };
        let log_range_ema_1m =
            if strategy_needs_log_range_1m_for_request(&degraded_params, false, true) {
                cached_log_range_ema_1m(cache, symbol.symbol_idx, &symbol.emas, &degraded_params)?
            } else {
                0.0
            };
        let state = StateParams {
            balance: input.balance,
            order_book: symbol.order_book,
            ema_bands: EMABands::default(),
            log_range_ema_1m,
            log_range_ema_1h,
        };
        let runtime_context = RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: runtime_budget
                .effective_wallet_exposure_limit_ratio,
        };
        let close = degraded.close_params();
        let threshold = calc_close_threshold_fraction(
            &symbol.exchange,
            &state,
            &side.bot_params,
            &runtime_context,
            &close,
            &side.position,
        );
        if !threshold.is_finite() || threshold <= 0.0 {
            return Ok(None);
        }
        // Stage only the next close. Later exposure-dependent thresholds must
        // be evaluated against the actual remaining exchange position.
        let grid_close = match pside {
            PositionSide::Long => crate::closes::calc_grid_close_long,
            PositionSide::Short => crate::closes::calc_grid_close_short,
        };
        let mut order = grid_close(
            &symbol.exchange,
            &state,
            &side.bot_params,
            &runtime_context,
            &close,
            &side.position,
        );
        let mut closes = Vec::new();
        if order.qty != 0.0 {
            order.price = match pside {
                PositionSide::Long => order.price.max(tolerant_round_up_preserve_step(
                    symbol.order_book.ask, symbol.exchange.price_step,
                )),
                PositionSide::Short => order.price.min(tolerant_round_dn_preserve_step(
                    symbol.order_book.bid, symbol.exchange.price_step,
                )),
            };
            if !order.price.is_finite() || order.price <= 0.0 {
                return Ok(None);
            }
            closes.push(IdealOrder {
                resting_slice: None,
                passive_only: true,
                symbol_idx: symbol.symbol_idx,
                pside,
                qty: order.qty,
                price: order.price,
                order_type: order.order_type,
            });
        }
        Ok(Some(closes))
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum CloseBranchOutcome {
        NotRequested,
        Evaluated,
        DegradedThresholdOnly,
        Deferred,
        Unavailable,
    }

    impl CloseBranchOutcome {
        /// Only normal strategy generation checks WEL while calculating its close.
        fn needs_independent_wel(self) -> bool {
            matches!(self, Self::DegradedThresholdOnly | Self::Deferred | Self::Unavailable)
        }
    }

    fn generate_available_strategy_ideal_orders(
        input: &OrchestratorInput,
        symbol: &SymbolInput,
        pside: PositionSide,
        cache: &mut [CachedSideDerived],
        runtime_budget: RuntimeBudgetState,
        wants_entries: bool,
        wants_closes: bool,
        allow_initial: bool,
        diagnostics: &mut OrchestratorDiagnostics,
    ) -> Result<
        (Vec<IdealOrder>, Vec<IdealOrder>, EntryBranchStatus, CloseBranchOutcome),
        OrchestratorError,
    > {
        let side = symbol_side_input(symbol, pside);
        let rms_warming = crate::entry_cooldown::uses_adverse_rms(&side.bot_params)
            && (symbol
                .rms_directionality_warmup_spans
                .contains(&side.bot_params.rms_directionality_ema_span_minutes)
                || symbol
                    .rms_directionality_unavailable
                    .current
                    .contains(&side.bot_params.rms_directionality_ema_span_minutes));
        let flat_range_can_defer = if wants_entries && wants_closes {
            let strategy_side = match pside {
                PositionSide::Long => StrategySide::Long,
                PositionSide::Short => StrategySide::Short,
            };
            match cached_strategy_params_for_symbol_side(
                cache,
                symbol.symbol_idx,
                input.global.strategy_kind,
                strategy_side,
                side,
            )? {
                StrategyParams::TrailingMartingale(tm) => tm.can_defer_volatility_distance(),
                StrategyParams::EmaAnchor(ea) => ea.volatility_dependent_offset(),
            }
        } else {
            false
        };
        let requests = if (symbol.allow_missing_strategy_inputs
            || !side.trailing_available
            || rms_warming
            || flat_range_can_defer)
            && wants_entries
            && wants_closes
        {
            [(true, false), (false, true)]
        } else {
            [(wants_entries, wants_closes), (false, false)]
        };
        let mut entries = Vec::new();
        let mut closes = Vec::new();
        let mut entry_status = if wants_entries {
            EntryBranchStatus::Evaluated
        } else {
            EntryBranchStatus::NotRequested
        };
        let mut close_outcome = if wants_closes {
            CloseBranchOutcome::Evaluated
        } else {
            CloseBranchOutcome::NotRequested
        };
        for (request_entries, request_closes) in requests {
            if !request_entries && !request_closes {
                continue;
            }
            match generate_strategy_ideal_orders(
                input,
                symbol,
                pside,
                cache,
                runtime_budget,
                request_entries,
                request_closes,
                None,
            ) {
                Ok((mut generated_entries, mut generated_closes, cooldown)) => {
                    if !input.partial_fills.is_empty() {
                        for group in input.partial_fills.iter().filter(|group| {
                            group.symbol_idx == symbol.symbol_idx && group.pside == pside
                        }) {
                            let branch = if group.orders[0].order_type.is_entry() {
                                if !request_entries { continue; }
                                // Its own execution does not turn a flat initial into
                                // an authorized averaging order after a mode change.
                                if group.position_before.size == 0.0 && !allow_initial {
                                    generated_entries.clear();
                                    continue;
                                }
                                &mut generated_entries
                            } else {
                                if !request_closes { continue; }
                                &mut generated_closes
                            };
                            partial_fills::select(
                                input,
                                symbol,
                                cache,
                                runtime_budget,
                                cooldown
                                    .minutes()
                                    .expect("partial references require exact timing"),
                                group,
                                branch,
                                diagnostics,
                            )?;
                        }
                    }
                    entries.extend(generated_entries);
                    closes.extend(generated_closes);
                }
                Err(err) => {
                    if request_entries {
                        entry_status = match err {
                            OrchestratorError::RmsDirectionalityUnavailable { .. } => {
                                EntryBranchStatus::RmsUnavailable
                            }
                            _ => EntryBranchStatus::InputUnavailable,
                        };
                    }
                    let missing_trailing = matches!(err, OrchestratorError::MissingTrailing { .. });
                    let missing_input = missing_trailing
                        || matches!(err, OrchestratorError::MissingEma { .. });
                    handle_strategy_input_error(
                        err,
                        symbol,
                        pside,
                        StrategyInputScope::StrategyOrders,
                        diagnostics,
                    )?;
                    if !request_closes {
                        continue;
                    }
                    close_outcome = if !missing_input {
                        CloseBranchOutcome::Deferred
                    } else if !missing_trailing {
                        CloseBranchOutcome::Unavailable
                    } else {
                        let degraded = match generate_degraded_threshold_closes(
                            input,
                            symbol,
                            pside,
                            cache,
                            runtime_budget,
                        ) {
                            Ok(value) => value,
                            // The fallback is optional: a missing threshold
                            // EMA fails closed to `Unavailable` rather than
                            // escalating the already-scoped trailing absence.
                            Err(OrchestratorError::MissingEma { .. }) => None,
                            Err(err) => return Err(err),
                        };
                        match degraded {
                            Some(degraded_closes) => {
                                closes.extend(degraded_closes);
                                CloseBranchOutcome::DegradedThresholdOnly
                            }
                            None => CloseBranchOutcome::Unavailable,
                        }
                    };
                }
            }
        }
        Ok((entries, closes, entry_status, close_outcome))
    }

    /// Apply the close-branch availability contract to one held side's
    /// ordinary strategy intent: an unavailable close branch suppresses new
    /// entries/DCA on that side only, and the independent WEL reducer covers
    /// an absent close branch.
    fn finish_close_branch(
        input: &OrchestratorInput,
        symbol: &SymbolInput,
        pside: PositionSide,
        runtime_budget: RuntimeBudgetState,
        outcome: CloseBranchOutcome,
        entry_status: EntryBranchStatus,
        entries: &mut Vec<IdealOrder>,
        closes: &mut Vec<IdealOrder>,
        collect_live_diagnostics: bool,
        diagnostics: &mut OrchestratorDiagnostics,
    ) {
        let unavailable = outcome == CloseBranchOutcome::Unavailable;
        if unavailable {
            entries.clear();
        }
        if outcome.needs_independent_wel() {
            if let Some(order) =
                calc_independent_wel_ideal_order(input, symbol, pside, runtime_budget)
            {
                closes.push(order);
            }
        }
        if !collect_live_diagnostics || outcome == CloseBranchOutcome::NotRequested {
            return;
        }
        let status = match outcome {
            CloseBranchOutcome::Unavailable => CloseAvailabilityStatus::CloseUnavailable,
            CloseBranchOutcome::Deferred => CloseAvailabilityStatus::EvaluatedNone,
            _ if closes.is_empty() => CloseAvailabilityStatus::EvaluatedNone,
            _ => CloseAvailabilityStatus::EvaluatedWithOrders,
        };
        diagnostics
            .close_availability
            .push(CloseAvailabilityDiagnostic {
                symbol_idx: symbol.symbol_idx,
                pside,
                status,
                degraded_threshold_only: outcome == CloseBranchOutcome::DegradedThresholdOnly,
                entry_status,
                entries_suppressed: unavailable && entry_status != EntryBranchStatus::NotRequested,
            });
    }

    #[derive(Clone)]
    struct PerSymbolOrders {
        symbol_idx: usize,
        entries: Vec<IdealOrder>,
        closes: Vec<IdealOrder>,
        pos: Position,
        mode: TradingMode,
    }

    #[derive(Default, Clone)]
    struct CachedSideDerived {
        strategy_params: Option<crate::strategies::StrategyParams>,
        ema_bands: Option<EMABands>,
        log_range_ema_1h: Option<f64>,
        log_range_ema_1m: Option<f64>,
    }

    /// Reusable buffers for performance-critical backtest loops.
    ///
    /// Callers must ensure outputs don't depend on previous contents; `compute_ideal_orders_with_workspace`
    /// fully overwrites the relevant buffers each call.
    #[derive(Default)]
    pub struct OrchestratorWorkspace {
        actives_long: Vec<bool>,
        actives_short: Vec<bool>,
        per_long: Vec<Option<PerSymbolOrders>>,
        per_short: Vec<Option<PerSymbolOrders>>,
        forced_long: Vec<usize>,
        forced_short: Vec<usize>,
        eligible_forager_indices: Vec<usize>,
        features: Vec<ForagerCandidate>,
        gate_positions_long: Vec<GateEntriesPosition>,
        gate_positions_short: Vec<GateEntriesPosition>,
        twel_positions: Vec<TwelEnforcerInputPosition>,
        unstuck_inputs: Vec<UnstuckPositionInput>,
        all_entries: Vec<IdealOrder>,
        gate_current_positions: Vec<Option<(f64, f64, f64)>>,
        gate_scratch: Vec<Option<(f64, f64, f64, f64)>>,
        gate_keep: Vec<u8>,
        gate_qty_by_order_idx: Vec<f64>,
        gate_out: Vec<IdealOrder>,
        /// One-way mode: per-symbol flags to block initial entries
        one_way_block_initial_long: Vec<bool>,
        one_way_block_initial_short: Vec<bool>,
        runtime_budget_long: Vec<RuntimeBudgetState>,
        runtime_budget_short: Vec<RuntimeBudgetState>,
        derived_long: Vec<CachedSideDerived>,
        derived_short: Vec<CachedSideDerived>,
    }

    fn gate_entries_by_twel_deterministic(
        pside: PositionSide,
        balance: f64,
        total_wallet_exposure_limit_ratio: f64,
        global: &OrchestratorGlobal,
        positions: &[GateEntriesPosition],
        entries: &mut Vec<IdealOrder>,
        symbols: &[SymbolInput],
        current_positions: &mut Vec<Option<(f64, f64, f64)>>,
        scratch: &mut Vec<Option<(f64, f64, f64, f64)>>,
        keep: &mut Vec<u8>,
        qty_by_order_idx: &mut Vec<f64>,
        out: &mut Vec<IdealOrder>,
    ) {
        const QTY_EPS: f64 = 1e-12;
        const EXP_EPS: f64 = 1e-12;
        if balance <= 0.0 || total_wallet_exposure_limit_ratio <= 0.0 || entries.is_empty() {
            entries.clear();
            return;
        }

        #[derive(Clone)]
        struct Candidate {
            order_idx: usize,
            symbol_idx: usize,
            qty: f64,
            price: f64,
            fill_price: f64,
            qty_step: f64,
            c_mult: f64,
            order_type: OrderType,
            distance: f64,
            effective_min_qty: f64,
        }

        current_positions.resize(symbols.len(), None);
        current_positions.fill(None);
        let mut current_twe = 0.0_f64;
        for pos in positions {
            if !pos.position_price.is_finite()
                || pos.position_price <= 0.0
                || !pos.position_size.is_finite()
            {
                continue;
            }
            let abs_psize = pos.position_size.abs();
            let exposure = calc_wallet_exposure(pos.c_mult, balance, abs_psize, pos.position_price);
            if exposure.is_finite() {
                current_twe += exposure;
            }
            if pos.idx < current_positions.len() {
                current_positions[pos.idx] = Some((abs_psize, pos.position_price, pos.c_mult));
            }
        }
        if current_twe >= total_wallet_exposure_limit_ratio - EXP_EPS {
            entries.clear();
            return;
        }

        let mut candidates: Vec<Candidate> = Vec::with_capacity(entries.len());
        for (order_idx, o) in entries.iter().enumerate() {
            if !o.price.is_finite() || o.price <= 0.0 || !o.qty.is_finite() {
                continue;
            }
            let qty_abs = o.qty.abs();
            if qty_abs <= QTY_EPS {
                continue;
            }
            let sym = match symbols.get(o.symbol_idx) {
                Some(v) => v,
                None => continue,
            };
            let ob = &sym.order_book;
            let exch = &sym.exchange;
            let fill_price = if should_use_market_execution(
                o,
                global,
                ob,
                Some(&symbol_side_input(sym, o.pside).bot_params),
            ) {
                executable_touch_for_order_side(ob, o.qty)
            } else {
                o.price
            };
            let effective_min_qty = calc_min_entry_qty(fill_price, exch);
            if o.resting_at_limit().is_none() && effective_min_qty.is_finite()
                && effective_min_qty > QTY_EPS
                && qty_abs + QTY_EPS < effective_min_qty
            {
                // Never include dust entries.
                continue;
            }
            let market_price = match pside {
                PositionSide::Long => ob.bid,
                PositionSide::Short => ob.ask,
            };
            if !(market_price.is_finite() && market_price > 0.0) {
                continue;
            }
            let distance = match pside {
                PositionSide::Long => calc_bid_order_price_gap_fraction(o.price, market_price),
                PositionSide::Short => calc_ask_order_price_gap_fraction(o.price, market_price),
            };
            candidates.push(Candidate {
                order_idx,
                symbol_idx: o.symbol_idx,
                qty: qty_abs,
                price: o.price,
                fill_price,
                qty_step: exch.qty_step,
                c_mult: exch.c_mult,
                order_type: o.order_type,
                distance,
                effective_min_qty,
            });
        }
        if candidates.is_empty() {
            entries.clear();
            return;
        }

        // Compute TWEL if all `selection` entries were filled, using a scratch vec (O(1) by idx)
        // to avoid hashing and repeated allocation in hot loops.
        scratch.resize(symbols.len(), None);
        let mut compute_twe_if_filled = |selection: &[(usize, f64)]| -> f64 {
            scratch.fill(None);
            let mut twe = current_twe;
            for (cand_idx, qty) in selection {
                let candidate = &candidates[*cand_idx];
                let qty = qty.max(0.0);
                if qty <= QTY_EPS {
                    continue;
                }
                let sym_idx = candidate.symbol_idx;
                if sym_idx >= scratch.len() {
                    continue;
                }

                let (psize, pprice, c_mult, exposure) = if let Some(v) = scratch[sym_idx] {
                    v
                } else if let Some((psize, pprice, c_mult)) = current_positions[sym_idx] {
                    let exp = calc_wallet_exposure(c_mult, balance, psize, pprice);
                    (psize, pprice, c_mult, exp)
                } else {
                    (0.0, candidate.fill_price, candidate.c_mult, 0.0)
                };

                let old_exp = if exposure.is_finite() { exposure } else { 0.0 };
                let (new_psize, new_pprice) = calc_new_psize_pprice(
                    psize,
                    pprice,
                    qty,
                    candidate.fill_price,
                    candidate.qty_step,
                );
                let new_psize = new_psize.abs();
                let new_exp =
                    if new_psize <= QTY_EPS || !(new_pprice.is_finite() && new_pprice > 0.0) {
                        0.0
                    } else {
                        let exp = calc_wallet_exposure(c_mult, balance, new_psize, new_pprice);
                        if exp.is_finite() {
                            exp
                        } else {
                            0.0
                        }
                    };

                twe += new_exp - old_exp;
                scratch[sym_idx] = Some((new_psize, new_pprice, c_mult, new_exp));
            }
            twe
        };

        // `included` preserves candidate iteration order (ascending `cand_idx`) for determinism.
        // Keep it as a plain vec of (cand_idx, qty) during the removal phase, matching the
        // old behavior exactly.
        let mut included: Vec<(usize, f64)> = candidates
            .iter()
            .enumerate()
            .map(|(i, c)| (i, c.qty))
            .collect();
        let mut twe_if_filled = compute_twe_if_filled(&included);
        if twe_if_filled < total_wallet_exposure_limit_ratio - EXP_EPS {
            // keep all
            return;
        }

        let mut removal_order: Vec<usize> = (0..candidates.len()).collect();
        removal_order.sort_by(|a, b| {
            let ca = &candidates[*a];
            let cb = &candidates[*b];
            cb.distance
                .partial_cmp(&ca.distance)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| ca.symbol_idx.cmp(&cb.symbol_idx))
                .then_with(|| ca.order_type.id().cmp(&cb.order_type.id()))
                .then_with(|| {
                    ca.price
                        .partial_cmp(&cb.price)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| {
                    ca.qty
                        .partial_cmp(&cb.qty)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| ca.order_idx.cmp(&cb.order_idx))
        });

        let mut removed_stack: Vec<(usize, f64)> = Vec::new();
        for cand_idx in removal_order {
            if twe_if_filled < total_wallet_exposure_limit_ratio - EXP_EPS {
                break;
            }
            // `cand_idx` exists at most once in `included`; avoid the O(n) search by tracking it
            // as we remove (included is always in ascending order).
            if let Ok(pos) = included.binary_search_by_key(&cand_idx, |(idx, _)| *idx) {
                let entry = included.remove(pos);
                twe_if_filled = compute_twe_if_filled(&included);
                removed_stack.push(entry);
            }
        }

        if twe_if_filled >= total_wallet_exposure_limit_ratio - EXP_EPS {
            entries.clear();
            return;
        }

        if let Some((cand_idx, original_qty)) = removed_stack.pop() {
            // binary search qty for last removed (closest among removed)
            let mut lo = 0.0_f64;
            let mut hi = original_qty;
            for _ in 0..50 {
                let mid = (lo + hi) / 2.0;
                // Important: preserve legacy behavior where the trial candidate is processed last
                // (it was appended to the end of `included`).
                included.push((cand_idx, mid));
                let twe = compute_twe_if_filled(&included);
                included.pop();
                if twe >= total_wallet_exposure_limit_ratio - EXP_EPS {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let candidate = &candidates[cand_idx];
            let final_qty = round_dn(lo, candidate.qty_step);
            if final_qty > QTY_EPS
                && (entries[candidate.order_idx].resting_at_limit().is_some()
                    || !candidate.effective_min_qty.is_finite()
                    || candidate.effective_min_qty <= QTY_EPS
                    || final_qty + QTY_EPS >= candidate.effective_min_qty)
            {
                included.push((cand_idx, final_qty));
            }
        }

        // Apply included decisions back into entries.
        keep.resize(entries.len(), 0);
        keep.fill(0);
        qty_by_order_idx.resize(entries.len(), f64::NAN);
        qty_by_order_idx.fill(f64::NAN);
        for (cand_idx, qty) in included {
            let c = &candidates[cand_idx];
            keep[c.order_idx] = 1;
            qty_by_order_idx[c.order_idx] = qty;
        }
        out.clear();
        out.reserve(entries.len());
        for (order_idx, mut o) in entries.drain(..).enumerate() {
            if keep[order_idx] == 0 {
                continue;
            }
            let qty_abs = qty_by_order_idx[order_idx];
            if qty_abs.is_finite() {
                o.qty = match pside {
                    PositionSide::Long => qty_abs.abs(),
                    PositionSide::Short => -qty_abs.abs(),
                };
            }
            // Final dust guard (e.g. binary-search partial could still end up below effective min qty).
            let sym = match symbols.get(o.symbol_idx) {
                Some(v) => v,
                None => continue,
            };
            let minimum_price = if should_use_market_execution(
                &o,
                global,
                &sym.order_book,
                Some(&symbol_side_input(sym, o.pside).bot_params),
            ) {
                executable_touch_for_order_side(&sym.order_book, o.qty)
            } else {
                o.price
            };
            let min_qty = calc_min_entry_qty(minimum_price, &sym.exchange);
            if o.resting_at_limit().is_none() && min_qty.is_finite() && min_qty > QTY_EPS && o.qty.abs() + QTY_EPS < min_qty {
                continue;
            }
            out.push(o);
        }
        std::mem::swap(entries, out);
    }

    pub fn compute_ideal_orders(
        input: &OrchestratorInput,
    ) -> Result<OrchestratorOutput, OrchestratorError> {
        let mut workspace = OrchestratorWorkspace::default();
        compute_ideal_orders_observed(input, &mut workspace, true)
    }

    /// Repeated replay path: omit live-only observations and their allocations.
    pub fn compute_ideal_orders_with_workspace(
        input: &OrchestratorInput,
        workspace: &mut OrchestratorWorkspace,
    ) -> Result<OrchestratorOutput, OrchestratorError> {
        compute_ideal_orders_observed(input, workspace, false)
    }

    fn compute_ideal_orders_observed(
        input: &OrchestratorInput,
        workspace: &mut OrchestratorWorkspace,
        collect_live_diagnostics: bool,
    ) -> Result<OrchestratorOutput, OrchestratorError> {
        validate_account_risk_inputs(input)?;
        let mut diagnostics = OrchestratorDiagnostics::default();

        // Validate invariants:
        // - order books must be present and non-zero (no silent fallbacks)
        // - symbols must be indexed by `symbol_idx` for O(1) access in hot loops
        let n_symbols = input.symbols.len();
        for (pos, s) in input.symbols.iter().enumerate() {
            for side in [&s.long, &s.short] {
                crate::age_admission::validate_minimum_days(side.minimum_coin_age_days).map_err(
                    |_| OrchestratorError::NonFiniteInput {
                        field: "minimum_coin_age_days",
                        symbol_idx: Some(s.symbol_idx),
                    },
                )?;
            }
            if let Some(candle) = &s.next_candle {
                crate::limit_fills::validate_buffer(candle.limit_order_fill_buffer_fraction).map_err(
                    |details| OrchestratorError::InvalidNextCandle {
                        symbol_idx: s.symbol_idx,
                        details: details.to_string(),
                    },
                )?;
            }
            if !(s.order_book.bid.is_finite()
                && s.order_book.ask.is_finite()
                && s.order_book.bid > 0.0
                && s.order_book.ask > 0.0)
            {
                return Err(OrchestratorError::InvalidOrderBook {
                    symbol_idx: s.symbol_idx,
                });
            }
            if s.symbol_idx != pos {
                return Err(OrchestratorError::NonContiguousSymbolIdx {
                    pos,
                    symbol_idx: s.symbol_idx,
                });
            }
            if let Err(details) = s.exchange.validate_required() {
                return Err(OrchestratorError::InvalidExchangeParams {
                    symbol_idx: s.symbol_idx,
                    details,
                });
            }
        }

        if !input.partial_fills.is_empty() {
            partial_fills::validate(input)?;
        }

        // Compute selection sets and effective n_positions per pside.
        let enabled_long = input.global.side_activation.long
            && is_pside_enabled(&input.global.global_bot_params, PositionSide::Long);
        let enabled_short = input.global.side_activation.short
            && is_pside_enabled(&input.global.global_bot_params, PositionSide::Short);

        fill_forced_normal_indices(
            &input.symbols,
            PositionSide::Long,
            input.timestamp_ms,
            &mut workspace.forced_long,
        );
        fill_forced_normal_indices(
            &input.symbols,
            PositionSide::Short,
            input.timestamp_ms,
            &mut workspace.forced_short,
        );

        let eligible_long = input
            .symbols
            .iter()
            .filter(|s| symbol_side_eligible(s, PositionSide::Long, input.timestamp_ms))
            .count();
        let eligible_short = input
            .symbols
            .iter()
            .filter(|s| symbol_side_eligible(s, PositionSide::Short, input.timestamp_ms))
            .count();

        let enp_long = compute_effective_n_positions(
            input.global.global_bot_params.long.n_positions,
            eligible_long,
            workspace.forced_long.len(),
        );
        let enp_short = compute_effective_n_positions(
            input.global.global_bot_params.short.n_positions,
            eligible_short,
            workspace.forced_short.len(),
        );

        populate_runtime_budget_cache(
            &input.symbols,
            enp_long,
            PositionSide::Long,
            &mut workspace.runtime_budget_long,
        );
        populate_runtime_budget_cache(
            &input.symbols,
            enp_short,
            PositionSide::Short,
            &mut workspace.runtime_budget_short,
        );
        workspace
            .derived_long
            .resize_with(n_symbols, CachedSideDerived::default);
        workspace
            .derived_short
            .resize_with(n_symbols, CachedSideDerived::default);
        for derived in workspace.derived_long.iter_mut() {
            *derived = CachedSideDerived::default();
        }
        for derived in workspace.derived_short.iter_mut() {
            *derived = CachedSideDerived::default();
        }

        // Active sets per pside:
        // - Always include all bot-managed current positions (even if > n_positions), so we keep
        //   managing them.
        // - Manual positions are outside bot scope and must not consume active slots.
        // - Only when there are open slots (`positions < effective_n_positions`), add forced normals
        //   then preferred coins until reaching the cap.
        workspace.actives_long.resize(n_symbols, false);
        workspace.actives_short.resize(n_symbols, false);
        for v in workspace.actives_long.iter_mut() {
            *v = false;
        }
        for v in workspace.actives_short.iter_mut() {
            *v = false;
        }

        let actives_long = &mut workspace.actives_long;
        let mut actives_long_count: usize = 0;
        for s in input.symbols.iter().filter(|s| {
            s.long.position.size != 0.0
                && !matches!(effective_mode(s.long.mode, true), TradingMode::Manual)
        }) {
            if !actives_long[s.symbol_idx] {
                actives_long[s.symbol_idx] = true;
                actives_long_count += 1;
            }
        }
        if enabled_long && actives_long_count < enp_long {
            for idx in &workspace.forced_long {
                if actives_long_count >= enp_long {
                    break;
                }
                if !actives_long[*idx]
                    && one_way_allows_initial_slot(
                        &input.symbols,
                        *idx,
                        PositionSide::Long,
                        input.global.hedge_mode,
                    )
                {
                    actives_long[*idx] = true;
                    actives_long_count += 1;
                }
            }
            if actives_long_count < enp_long {
                let slots_to_fill = enp_long.saturating_sub(actives_long_count);
                collect_enabled_forager_candidate_indices_into(
                    &input.symbols,
                    PositionSide::Long,
                    input.timestamp_ms,
                    input.global.strategy_kind,
                    input.global.hedge_mode,
                    input.global.filter_by_min_effective_cost.long,
                    input.balance,
                    &workspace.runtime_budget_long,
                    Some(actives_long),
                    &mut workspace.derived_long,
                    &mut workspace.eligible_forager_indices,
                    &mut diagnostics,
                )?;
                let selected_indices = select_forager_for_side(
                    input,
                    &workspace.eligible_forager_indices,
                    PositionSide::Long,
                    slots_to_fill,
                    &mut workspace.derived_long,
                    &mut workspace.features,
                    &mut diagnostics,
                    collect_live_diagnostics,
                )?;
                for idx in selected_indices {
                    if actives_long_count >= enp_long {
                        break;
                    }
                    if !actives_long[idx] {
                        actives_long[idx] = true;
                        actives_long_count += 1;
                    }
                }
            }
        }

        let actives_short = &mut workspace.actives_short;
        let mut actives_short_count: usize = 0;
        for s in input.symbols.iter().filter(|s| {
            s.short.position.size != 0.0
                && !matches!(effective_mode(s.short.mode, true), TradingMode::Manual)
        }) {
            if !actives_short[s.symbol_idx] {
                actives_short[s.symbol_idx] = true;
                actives_short_count += 1;
            }
        }
        if enabled_short && actives_short_count < enp_short {
            for idx in &workspace.forced_short {
                if actives_short_count >= enp_short {
                    break;
                }
                if !actives_short[*idx]
                    && one_way_allows_initial_slot(
                        &input.symbols,
                        *idx,
                        PositionSide::Short,
                        input.global.hedge_mode,
                    )
                {
                    actives_short[*idx] = true;
                    actives_short_count += 1;
                }
            }
            if actives_short_count < enp_short {
                let slots_to_fill = enp_short.saturating_sub(actives_short_count);
                collect_enabled_forager_candidate_indices_into(
                    &input.symbols,
                    PositionSide::Short,
                    input.timestamp_ms,
                    input.global.strategy_kind,
                    input.global.hedge_mode,
                    input.global.filter_by_min_effective_cost.short,
                    input.balance,
                    &workspace.runtime_budget_short,
                    Some(actives_short),
                    &mut workspace.derived_short,
                    &mut workspace.eligible_forager_indices,
                    &mut diagnostics,
                )?;
                let selected_indices = select_forager_for_side(
                    input,
                    &workspace.eligible_forager_indices,
                    PositionSide::Short,
                    slots_to_fill,
                    &mut workspace.derived_short,
                    &mut workspace.features,
                    &mut diagnostics,
                    collect_live_diagnostics,
                )?;
                for idx in selected_indices {
                    if actives_short_count >= enp_short {
                        break;
                    }
                    if !actives_short[idx] {
                        actives_short[idx] = true;
                        actives_short_count += 1;
                    }
                }
            }
        }

        // One-way mode: compute per-symbol initial entry blocking
        workspace
            .one_way_block_initial_long
            .resize(n_symbols, false);
        workspace
            .one_way_block_initial_short
            .resize(n_symbols, false);
        for v in workspace.one_way_block_initial_long.iter_mut() {
            *v = false;
        }
        for v in workspace.one_way_block_initial_short.iter_mut() {
            *v = false;
        }
        if !input.global.hedge_mode {
            for s in &input.symbols {
                let has_long = s.long.position.size != 0.0;
                let has_short = s.short.position.size != 0.0;
                let idx = s.symbol_idx;

                if has_long && !has_short {
                    // Long position exists - block short initial entries
                    workspace.one_way_block_initial_short[idx] = true;
                } else if has_short && !has_long {
                    // Short position exists - block long initial entries
                    workspace.one_way_block_initial_long[idx] = true;
                } else if has_long && has_short {
                    // Both positions exist - violation of one-way mode; block both initial entries.
                    workspace.one_way_block_initial_long[idx] = true;
                    workspace.one_way_block_initial_short[idx] = true;
                } else {
                    // No position on either side - decide based on eligibility and EMA band distance
                    let long_enabled = enabled_long
                        && symbol_side_eligible(s, PositionSide::Long, input.timestamp_ms)
                        && should_generate_entries(effective_mode(s.long.mode, false), false, true);
                    let short_enabled = enabled_short
                        && symbol_side_eligible(s, PositionSide::Short, input.timestamp_ms)
                        && should_generate_entries(
                            effective_mode(s.short.mode, false),
                            false,
                            true,
                        );

                    // Admission must precede one-way arbitration: an ineligible side
                    // must not win the EMA tie and suppress the eligible opposite side.
                    let long_enabled = long_enabled
                        && effective_min_cost_is_low_enough(
                            input.balance,
                            input.global.filter_by_min_effective_cost.long,
                            s.effective_min_cost,
                            &s.long.bot_params,
                            &workspace.runtime_budget_long[idx],
                            strategy_initial_qty_fraction(&cached_strategy_params_for_symbol_side(
                                &mut workspace.derived_long,
                                idx,
                                input.global.strategy_kind,
                                StrategySide::Long,
                                &s.long,
                            )?),
                        );
                    let short_enabled = short_enabled
                        && effective_min_cost_is_low_enough(
                            input.balance,
                            input.global.filter_by_min_effective_cost.short,
                            s.effective_min_cost,
                            &s.short.bot_params,
                            &workspace.runtime_budget_short[idx],
                            strategy_initial_qty_fraction(&cached_strategy_params_for_symbol_side(
                                &mut workspace.derived_short,
                                idx,
                                input.global.strategy_kind,
                                StrategySide::Short,
                                &s.short,
                            )?),
                        );
                    if long_enabled && !short_enabled {
                        workspace.one_way_block_initial_short[idx] = true;
                        continue;
                    }
                    if short_enabled && !long_enabled {
                        workspace.one_way_block_initial_long[idx] = true;
                        continue;
                    }
                    if !long_enabled && !short_enabled {
                        workspace.one_way_block_initial_long[idx] = true;
                        workspace.one_way_block_initial_short[idx] = true;
                        continue;
                    }

                    // Both sides are eligible - choose based on EMA band distance.
                    let strategy_params_long = cached_strategy_params_for_symbol_side(
                        &mut workspace.derived_long,
                        idx,
                        input.global.strategy_kind,
                        StrategySide::Long,
                        &s.long,
                    );
                    let strategy_params_short = cached_strategy_params_for_symbol_side(
                        &mut workspace.derived_short,
                        idx,
                        input.global.strategy_kind,
                        StrategySide::Short,
                        &s.short,
                    );
                    let params_long = strategy_params_long?;
                    let params_short = strategy_params_short?;
                    let (bands_long, offset_long) = match cached_initial_entry_basis(
                        &mut workspace.derived_long,
                        idx,
                        &s.emas,
                        &params_long,
                    ) {
                        Ok(value) => value,
                        Err(err) => {
                            let zero_distance =
                                matches!(err, OrchestratorError::ZeroVolatilityDistance { .. });
                            handle_strategy_input_error(
                                err,
                                s,
                                PositionSide::Long,
                                StrategyInputScope::OneWayArbitration,
                                &mut diagnostics,
                            )?;
                            workspace.one_way_block_initial_long[idx] = true;
                            workspace.one_way_block_initial_short[idx] = !zero_distance;
                            continue;
                        }
                    };
                    let (bands_short, offset_short) = match cached_initial_entry_basis(
                        &mut workspace.derived_short,
                        idx,
                        &s.emas,
                        &params_short,
                    ) {
                        Ok(value) => value,
                        Err(err) => {
                            let zero_distance =
                                matches!(err, OrchestratorError::ZeroVolatilityDistance { .. });
                            handle_strategy_input_error(
                                err,
                                s,
                                PositionSide::Short,
                                StrategyInputScope::OneWayArbitration,
                                &mut diagnostics,
                            )?;
                            workspace.one_way_block_initial_long[idx] = !zero_distance;
                            workspace.one_way_block_initial_short[idx] = true;
                            continue;
                        }
                    };

                    let entry_threshold_long = bands_long.lower * (1.0 - offset_long);
                    let entry_threshold_short = bands_short.upper * (1.0 + offset_short);

                    let dist_long = entry_threshold_long / s.order_book.bid - 1.0;
                    let dist_short = 1.0 - entry_threshold_short / s.order_book.ask;

                    // Block the side that's farther from triggering (smaller distance).
                    // Tie-break: favor long.
                    if dist_long >= dist_short {
                        workspace.one_way_block_initial_short[idx] = true;
                    } else {
                        workspace.one_way_block_initial_long[idx] = true;
                    }
                }
            }
        }

        // Per-symbol order generation
        workspace.per_long.resize_with(n_symbols, || None);
        workspace.per_short.resize_with(n_symbols, || None);
        for v in workspace.per_long.iter_mut() {
            *v = None;
        }
        for v in workspace.per_short.iter_mut() {
            *v = None;
        }
        let per_long = &mut workspace.per_long;
        let per_short = &mut workspace.per_short;

        for s in &input.symbols {
            // LONG
            {
                let has_pos = s.long.position.size != 0.0;
                if !enabled_long && has_pos {
                    diagnostics
                        .warnings
                        .push(OrchestratorWarning::DisabledPsideHasPosition {
                            symbol_idx: s.symbol_idx,
                            pside: PositionSide::Long,
                        });
                }
                if !s.tradable && has_pos {
                    diagnostics
                        .warnings
                        .push(OrchestratorWarning::NonTradableHasPosition {
                            symbol_idx: s.symbol_idx,
                            pside: PositionSide::Long,
                        });
                }
                let mode = effective_mode(s.long.mode, has_pos);
                let strategy_params_for_min_cost = cached_strategy_params_for_symbol_side(
                    &mut workspace.derived_long,
                    s.symbol_idx,
                    input.global.strategy_kind,
                    StrategySide::Long,
                    &s.long,
                )?;

                let allow_initial = enabled_long
                    && symbol_side_eligible(s, PositionSide::Long, input.timestamp_ms)
                    && actives_long[s.symbol_idx]
                    && !workspace.one_way_block_initial_long[s.symbol_idx]
                    && effective_min_cost_is_low_enough(
                        input.balance,
                        input.global.filter_by_min_effective_cost.long,
                        s.effective_min_cost,
                        &s.long.bot_params,
                        &workspace.runtime_budget_long[s.symbol_idx],
                        strategy_initial_qty_fraction(&strategy_params_for_min_cost),
                    );

                let mut entries: Vec<IdealOrder> = Vec::new();
                let mut closes: Vec<IdealOrder> = Vec::new();

                if mode == TradingMode::Panic {
                    if let Some(p) = calc_panic_close(
                        s.symbol_idx,
                        PositionSide::Long,
                        &s.long.position,
                        &s.order_book,
                        &s.exchange,
                    ) {
                        closes.push(p);
                    }
                } else {
                    let wants_entries =
                        enabled_long && should_generate_entries(mode, has_pos, allow_initial);
                    let wants_closes = should_generate_closes(mode, has_pos);
                    if wants_entries || wants_closes {
                        let (generated_entries, generated_closes, entry_status, close_outcome) =
                            generate_available_strategy_ideal_orders(
                                input,
                                s,
                                PositionSide::Long,
                                &mut workspace.derived_long,
                                workspace.runtime_budget_long[s.symbol_idx],
                                wants_entries,
                                wants_closes,
                                allow_initial,
                                &mut diagnostics,
                            )?;
                        (entries, closes) = (generated_entries, generated_closes);
                        finish_close_branch(
                            input,
                            s,
                            PositionSide::Long,
                            workspace.runtime_budget_long[s.symbol_idx],
                            close_outcome,
                            entry_status,
                            &mut entries,
                            &mut closes,
                            collect_live_diagnostics,
                            &mut diagnostics,
                        );
                    }
                }

                per_long[s.symbol_idx] = Some(PerSymbolOrders {
                    symbol_idx: s.symbol_idx,
                    entries,
                    closes,
                    pos: s.long.position,
                    mode,
                });
            }

            // SHORT
            {
                let has_pos = s.short.position.size != 0.0;
                if !enabled_short && has_pos {
                    diagnostics
                        .warnings
                        .push(OrchestratorWarning::DisabledPsideHasPosition {
                            symbol_idx: s.symbol_idx,
                            pside: PositionSide::Short,
                        });
                }
                if !s.tradable && has_pos {
                    diagnostics
                        .warnings
                        .push(OrchestratorWarning::NonTradableHasPosition {
                            symbol_idx: s.symbol_idx,
                            pside: PositionSide::Short,
                        });
                }
                let mode = effective_mode(s.short.mode, has_pos);
                let strategy_params_for_min_cost = cached_strategy_params_for_symbol_side(
                    &mut workspace.derived_short,
                    s.symbol_idx,
                    input.global.strategy_kind,
                    StrategySide::Short,
                    &s.short,
                )?;

                let allow_initial = enabled_short
                    && symbol_side_eligible(s, PositionSide::Short, input.timestamp_ms)
                    && actives_short[s.symbol_idx]
                    && !workspace.one_way_block_initial_short[s.symbol_idx]
                    && effective_min_cost_is_low_enough(
                        input.balance,
                        input.global.filter_by_min_effective_cost.short,
                        s.effective_min_cost,
                        &s.short.bot_params,
                        &workspace.runtime_budget_short[s.symbol_idx],
                        strategy_initial_qty_fraction(&strategy_params_for_min_cost),
                    );

                let mut entries: Vec<IdealOrder> = Vec::new();
                let mut closes: Vec<IdealOrder> = Vec::new();

                if mode == TradingMode::Panic {
                    if let Some(p) = calc_panic_close(
                        s.symbol_idx,
                        PositionSide::Short,
                        &s.short.position,
                        &s.order_book,
                        &s.exchange,
                    ) {
                        closes.push(p);
                    }
                } else {
                    let wants_entries =
                        enabled_short && should_generate_entries(mode, has_pos, allow_initial);
                    let wants_closes = should_generate_closes(mode, has_pos);
                    if wants_entries || wants_closes {
                        let (generated_entries, generated_closes, entry_status, close_outcome) =
                            generate_available_strategy_ideal_orders(
                                input,
                                s,
                                PositionSide::Short,
                                &mut workspace.derived_short,
                                workspace.runtime_budget_short[s.symbol_idx],
                                wants_entries,
                                wants_closes,
                                allow_initial,
                                &mut diagnostics,
                            )?;
                        (entries, closes) = (generated_entries, generated_closes);
                        finish_close_branch(
                            input,
                            s,
                            PositionSide::Short,
                            workspace.runtime_budget_short[s.symbol_idx],
                            close_outcome,
                            entry_status,
                            &mut entries,
                            &mut closes,
                            collect_live_diagnostics,
                            &mut diagnostics,
                        );
                    }
                }

                per_short[s.symbol_idx] = Some(PerSymbolOrders {
                    symbol_idx: s.symbol_idx,
                    entries,
                    closes,
                    pos: s.short.position,
                    mode,
                });
            }
        }

        let auto_unstuck_allowed = input.global.auto_unstuck_allowed.unwrap_or(
            input.global.unstuck_allowance_long > 0.0 || input.global.unstuck_allowance_short > 0.0,
        );
        // Unstuck: select one global unstuck close and add it (do not replace).
        workspace.unstuck_inputs.clear();
        for s in per_long.iter().filter_map(|v| v.as_ref()) {
            if s.pos.size == 0.0 {
                continue;
            }
            if matches!(s.mode, TradingMode::Manual | TradingMode::Panic) {
                if collect_live_diagnostics {
                    diagnostics.unstuck.push(UnstuckDiagnostic::new(
                        s.symbol_idx,
                        LONG,
                        "mode_blocked",
                    ));
                }
                continue;
            }
            let sym = &input.symbols[s.symbol_idx];
            let bot = &sym.long.bot_params;
            let runtime_budget = workspace.runtime_budget_long[s.symbol_idx];
            let enabled = bot.unstuck_enabled
                && bot.unstuck_loss_allowance_fraction > 0.0
                && bot.unstuck_exposure_trigger_ratio > 0.0
                && bot.total_wallet_exposure_limit_ratio > 0.0;
            if !enabled {
                if collect_live_diagnostics {
                    diagnostics.unstuck.push(UnstuckDiagnostic::new(
                        s.symbol_idx,
                        LONG,
                        "disabled",
                    ));
                }
                continue;
            }
            let ema_bands = if bot.unstuck_ema_gating_enabled {
                match derive_ema_bands_for_spans(
                    s.symbol_idx,
                    &sym.emas,
                    bot.unstuck_ema_span_0_minutes,
                    bot.unstuck_ema_span_1_minutes,
                ) {
                    Ok(value) => value,
                    Err(err) => {
                        handle_strategy_input_error(
                            err,
                            sym,
                            PositionSide::Long,
                            StrategyInputScope::Unstuck,
                            &mut diagnostics,
                        )?;
                        if collect_live_diagnostics {
                            let mut row =
                                UnstuckDiagnostic::new(s.symbol_idx, LONG, "inputs_unavailable");
                            if auto_unstuck_allowed {
                                // Budget availability is independent of the missing EMA. Diagnostic
                                // failure stays absent and never changes the original scoped defer.
                                row.allowance = crate::hsl_decay::allowance_for(
                                    input_balance_raw(input),
                                    bot.unstuck_loss_allowance_fraction,
                                    bot.total_wallet_exposure_limit_ratio,
                                    input.global.realized_pnl_drawdown,
                                )
                                .ok();
                            }
                            diagnostics.unstuck.push(row);
                        }
                        continue;
                    }
                }
            } else {
                EMABands::default()
            };
            workspace.unstuck_inputs.push(UnstuckPositionInput {
                idx: s.symbol_idx,
                side: LONG,
                position_size: s.pos.size,
                position_price: s.pos.price,
                wallet_exposure_limit_ratio: runtime_budget.effective_wallet_exposure_limit_ratio,
                effective_we_excess_allowance_fraction: effective_we_excess_allowance_fraction(
                    bot,
                    runtime_budget.effective_wallet_exposure_limit_ratio,
                ),
                unstuck_exposure_trigger_ratio: bot.unstuck_exposure_trigger_ratio,
                unstuck_ema_gating_enabled: bot.unstuck_ema_gating_enabled,
                unstuck_ema_distance_fraction: bot.unstuck_ema_distance_fraction,
                unstuck_loss_allowance_fraction: bot.unstuck_loss_allowance_fraction,
                total_wallet_exposure_limit_ratio: bot.total_wallet_exposure_limit_ratio,
                ema_band_upper: ema_bands.upper,
                ema_band_lower: ema_bands.lower,
                current_price: sym.order_book.ask,
                price_step: sym.exchange.price_step,
                c_mult: sym.exchange.c_mult,
            });
        }
        for s in per_short.iter().filter_map(|v| v.as_ref()) {
            if s.pos.size == 0.0 {
                continue;
            }
            if matches!(s.mode, TradingMode::Manual | TradingMode::Panic) {
                if collect_live_diagnostics {
                    diagnostics.unstuck.push(UnstuckDiagnostic::new(
                        s.symbol_idx,
                        SHORT,
                        "mode_blocked",
                    ));
                }
                continue;
            }
            let sym = &input.symbols[s.symbol_idx];
            let bot = &sym.short.bot_params;
            let runtime_budget = workspace.runtime_budget_short[s.symbol_idx];
            let enabled = bot.unstuck_enabled
                && bot.unstuck_loss_allowance_fraction > 0.0
                && bot.unstuck_exposure_trigger_ratio > 0.0
                && bot.total_wallet_exposure_limit_ratio > 0.0;
            if !enabled {
                if collect_live_diagnostics {
                    diagnostics.unstuck.push(UnstuckDiagnostic::new(
                        s.symbol_idx,
                        SHORT,
                        "disabled",
                    ));
                }
                continue;
            }
            let ema_bands = if bot.unstuck_ema_gating_enabled {
                match derive_ema_bands_for_spans(
                    s.symbol_idx,
                    &sym.emas,
                    bot.unstuck_ema_span_0_minutes,
                    bot.unstuck_ema_span_1_minutes,
                ) {
                    Ok(value) => value,
                    Err(err) => {
                        handle_strategy_input_error(
                            err,
                            sym,
                            PositionSide::Short,
                            StrategyInputScope::Unstuck,
                            &mut diagnostics,
                        )?;
                        if collect_live_diagnostics {
                            let mut row =
                                UnstuckDiagnostic::new(s.symbol_idx, SHORT, "inputs_unavailable");
                            if auto_unstuck_allowed {
                                // Budget availability is independent of the missing EMA. Diagnostic
                                // failure stays absent and never changes the original scoped defer.
                                row.allowance = crate::hsl_decay::allowance_for(
                                    input_balance_raw(input),
                                    bot.unstuck_loss_allowance_fraction,
                                    bot.total_wallet_exposure_limit_ratio,
                                    input.global.realized_pnl_drawdown,
                                )
                                .ok();
                            }
                            diagnostics.unstuck.push(row);
                        }
                        continue;
                    }
                }
            } else {
                EMABands::default()
            };
            workspace.unstuck_inputs.push(UnstuckPositionInput {
                idx: s.symbol_idx,
                side: SHORT,
                position_size: s.pos.size,
                position_price: s.pos.price,
                wallet_exposure_limit_ratio: runtime_budget.effective_wallet_exposure_limit_ratio,
                effective_we_excess_allowance_fraction: effective_we_excess_allowance_fraction(
                    bot,
                    runtime_budget.effective_wallet_exposure_limit_ratio,
                ),
                unstuck_exposure_trigger_ratio: bot.unstuck_exposure_trigger_ratio,
                unstuck_ema_gating_enabled: bot.unstuck_ema_gating_enabled,
                unstuck_ema_distance_fraction: bot.unstuck_ema_distance_fraction,
                unstuck_loss_allowance_fraction: bot.unstuck_loss_allowance_fraction,
                total_wallet_exposure_limit_ratio: bot.total_wallet_exposure_limit_ratio,
                ema_band_upper: ema_bands.upper,
                ema_band_lower: ema_bands.lower,
                current_price: sym.order_book.bid,
                price_step: sym.exchange.price_step,
                c_mult: sym.exchange.c_mult,
            });
        }
        let mut unstuck = HashMap::new();
        if auto_unstuck_allowed {
            for proposal in unstuck_proposals(
                input_balance_raw(input),
                input.global.realized_pnl_drawdown,
                &workspace.unstuck_inputs,
                collect_live_diagnostics.then_some(&mut diagnostics.unstuck),
            ).map_err(|_| OrchestratorError::NonFiniteInput {
                field: "global.realized_pnl_drawdown_or_allowance",
                symbol_idx: None,
            })? {
                let pside = if proposal.side == LONG { PositionSide::Long } else { PositionSide::Short };
                unstuck.insert((proposal.idx, pside), proposal);
            }
        }
        if collect_live_diagnostics && !auto_unstuck_allowed {
            for candidate in &workspace.unstuck_inputs {
                diagnostics.unstuck.push(UnstuckDiagnostic::new(
                    candidate.idx,
                    candidate.side,
                    "planning_disabled",
                ));
            }
        }

        // TWEL enforcer: add auto-reduce closes in addition to normal closes.
        let mut twel_selected_long: HashSet<usize> = HashSet::new();
        let mut twel_selected_short: HashSet<usize> = HashSet::new();
        if input
            .global
            .global_bot_params
            .long
            .risk_twel_enforcer_enabled
        {
            workspace.twel_positions.clear();
            for s in per_long.iter().filter_map(|v| v.as_ref()) {
                if s.pos.size == 0.0 {
                    continue;
                }
                let sym = &input.symbols[s.symbol_idx];
                workspace.twel_positions.push(TwelEnforcerInputPosition {
                    idx: s.symbol_idx,
                    position_size: s.pos.size,
                    position_price: s.pos.price,
                    market_price: sym.order_book.bid,
                    is_managed_candidate: !matches!(
                        s.mode,
                        TradingMode::Manual | TradingMode::Panic
                    ),
                    c_mult: sym.exchange.c_mult,
                    qty_step: sym.exchange.qty_step,
                    price_step: sym.exchange.price_step,
                    min_qty: sym.exchange.min_qty,
                    min_cost: sym.exchange.min_cost,
                });
            }
            let twel_effective_n_positions =
                twel_repair_effective_n_positions(enp_long, workspace.twel_positions.len());
            let actions = calc_twel_enforcer_actions(
                LONG,
                input
                    .global
                    .global_bot_params
                    .long
                    .risk_twel_enforcer_threshold_ratio,
                input
                    .global
                    .global_bot_params
                    .long
                    .total_wallet_exposure_limit_ratio,
                twel_effective_n_positions,
                input_balance_raw(input),
                &workspace.twel_positions,
                input
                    .global
                    .global_bot_params
                    .long
                    .risk_twel_enforcer_policy,
                None,
            );
            for (idx, order) in actions {
                if let Some(s) = per_long.get_mut(idx).and_then(|v| v.as_mut()) {
                    s.closes.push(IdealOrder {
                        resting_slice: None,
                        passive_only: false,
                        symbol_idx: idx,
                        pside: PositionSide::Long,
                        qty: order.qty,
                        price: order.price,
                        order_type: order.order_type,
                    });
                    twel_selected_long.insert(idx);
                }
            }
        }
        if input
            .global
            .global_bot_params
            .short
            .risk_twel_enforcer_enabled
        {
            workspace.twel_positions.clear();
            for s in per_short.iter().filter_map(|v| v.as_ref()) {
                if s.pos.size == 0.0 {
                    continue;
                }
                let sym = &input.symbols[s.symbol_idx];
                workspace.twel_positions.push(TwelEnforcerInputPosition {
                    idx: s.symbol_idx,
                    position_size: s.pos.size,
                    position_price: s.pos.price,
                    market_price: sym.order_book.ask,
                    is_managed_candidate: !matches!(
                        s.mode,
                        TradingMode::Manual | TradingMode::Panic
                    ),
                    c_mult: sym.exchange.c_mult,
                    qty_step: sym.exchange.qty_step,
                    price_step: sym.exchange.price_step,
                    min_qty: sym.exchange.min_qty,
                    min_cost: sym.exchange.min_cost,
                });
            }
            let twel_effective_n_positions =
                twel_repair_effective_n_positions(enp_short, workspace.twel_positions.len());
            let actions = calc_twel_enforcer_actions(
                SHORT,
                input
                    .global
                    .global_bot_params
                    .short
                    .risk_twel_enforcer_threshold_ratio,
                input
                    .global
                    .global_bot_params
                    .short
                    .total_wallet_exposure_limit_ratio,
                twel_effective_n_positions,
                input_balance_raw(input),
                &workspace.twel_positions,
                input
                    .global
                    .global_bot_params
                    .short
                    .risk_twel_enforcer_policy,
                None,
            );
            for (idx, order) in actions {
                if let Some(s) = per_short.get_mut(idx).and_then(|v| v.as_mut()) {
                    s.closes.push(IdealOrder {
                        resting_slice: None,
                        passive_only: false,
                        symbol_idx: idx,
                        pside: PositionSide::Short,
                        qty: order.qty,
                        price: order.price,
                        order_type: order.order_type,
                    });
                    twel_selected_short.insert(idx);
                }
            }
        }

        let twel_candidate_count_long = twel_selected_long.len();
        let twel_candidate_count_short = twel_selected_short.len();

        // Strategy and risk paths size passive closes at their quoted limit prices. If execution
        // policy promotes a quote to market, resize from the submitted executable touch before
        // the aggregate close and realized-loss gates consume the final quantity.
        for side in per_long.iter_mut().filter_map(|value| value.as_mut()) {
            let symbol = &input.symbols[side.symbol_idx];
            for close in &mut side.closes {
                size_market_close_at_executable_touch(
                    close,
                    &input.global,
                    &symbol.order_book,
                    &symbol.exchange,
                    &side.pos,
                    &symbol.long.bot_params,
                );
            }
        }
        for side in per_short.iter_mut().filter_map(|value| value.as_mut()) {
            let symbol = &input.symbols[side.symbol_idx];
            for entry in &mut side.entries {
                size_short_market_entry_at_executable_touch(
                    entry,
                    &input.global,
                    &symbol.order_book,
                    &symbol.exchange,
                    &symbol.short.bot_params,
                );
            }
            for close in &mut side.closes {
                size_market_close_at_executable_touch(
                    close,
                    &input.global,
                    &symbol.order_book,
                    &symbol.exchange,
                    &side.pos,
                    &symbol.short.bot_params,
                );
            }
        }

        // Reducers reserve position capacity and realized-loss headroom before
        // ordinary closes are allocated. All symbols and both sides share it.
        allocate_close_budget(input, per_long, per_short, &unstuck, &mut diagnostics)?;
        push_twel_loss_gate_warnings(
            input,
            per_long,
            per_short,
            twel_candidate_count_long,
            twel_candidate_count_short,
            &mut diagnostics,
        );

        // Portfolio TWEL gating of entries per pside (reuse workspace buffers).
        workspace.gate_positions_long.clear();
        workspace.gate_positions_short.clear();
        for s in per_long.iter().filter_map(|v| v.as_ref()) {
            if s.pos.size != 0.0 {
                let sym = &input.symbols[s.symbol_idx];
                workspace.gate_positions_long.push(GateEntriesPosition {
                    idx: s.symbol_idx,
                    position_size: s.pos.size,
                    position_price: s.pos.price,
                    c_mult: sym.exchange.c_mult,
                });
            }
        }
        for s in per_short.iter().filter_map(|v| v.as_ref()) {
            if s.pos.size != 0.0 {
                let sym = &input.symbols[s.symbol_idx];
                workspace.gate_positions_short.push(GateEntriesPosition {
                    idx: s.symbol_idx,
                    position_size: s.pos.size,
                    position_price: s.pos.price,
                    c_mult: sym.exchange.c_mult,
                });
            }
        }

        if enabled_long {
            workspace.all_entries.clear();
            for s in per_long.iter_mut().filter_map(|v| v.as_mut()) {
                workspace.all_entries.append(&mut s.entries);
            }
            let raw_twel = input
                .global
                .global_bot_params
                .long
                .total_wallet_exposure_limit_ratio
                .max(0.0);
            let threshold = input
                .global
                .global_bot_params
                .long
                .risk_twel_enforcer_threshold_ratio;
            let twel_entry_cap = if threshold.is_finite() && threshold > 0.0 {
                raw_twel.min(raw_twel * threshold)
            } else {
                raw_twel
            };
            gate_entries_by_twel_deterministic(
                PositionSide::Long,
                input.balance,
                twel_entry_cap,
                &input.global,
                &workspace.gate_positions_long,
                &mut workspace.all_entries,
                &input.symbols,
                &mut workspace.gate_current_positions,
                &mut workspace.gate_scratch,
                &mut workspace.gate_keep,
                &mut workspace.gate_qty_by_order_idx,
                &mut workspace.gate_out,
            );
            for e in workspace.all_entries.drain(..) {
                if let Some(s) = per_long.get_mut(e.symbol_idx).and_then(|v| v.as_mut()) {
                    s.entries.push(e);
                }
            }
        } else if !enabled_long {
            for s in per_long.iter_mut().filter_map(|v| v.as_mut()) {
                s.entries.clear();
            }
        }

        if enabled_short {
            workspace.all_entries.clear();
            for s in per_short.iter_mut().filter_map(|v| v.as_mut()) {
                workspace.all_entries.append(&mut s.entries);
            }
            let raw_twel = input
                .global
                .global_bot_params
                .short
                .total_wallet_exposure_limit_ratio
                .max(0.0);
            let threshold = input
                .global
                .global_bot_params
                .short
                .risk_twel_enforcer_threshold_ratio;
            let twel_entry_cap = if threshold.is_finite() && threshold > 0.0 {
                raw_twel.min(raw_twel * threshold)
            } else {
                raw_twel
            };
            gate_entries_by_twel_deterministic(
                PositionSide::Short,
                input.balance,
                twel_entry_cap,
                &input.global,
                &workspace.gate_positions_short,
                &mut workspace.all_entries,
                &input.symbols,
                &mut workspace.gate_current_positions,
                &mut workspace.gate_scratch,
                &mut workspace.gate_keep,
                &mut workspace.gate_qty_by_order_idx,
                &mut workspace.gate_out,
            );
            retain_short_market_entries_at_executable_minimum(
                &mut workspace.all_entries,
                &input.global,
                &input.symbols,
            );
            for e in workspace.all_entries.drain(..) {
                if let Some(s) = per_short.get_mut(e.symbol_idx).and_then(|v| v.as_mut()) {
                    s.entries.push(e);
                }
            }
        } else if !enabled_short {
            for s in per_short.iter_mut().filter_map(|v| v.as_mut()) {
                s.entries.clear();
            }
        }

        // If global output sorting is disabled (backtest), we still need deterministic per-symbol
        // ordering for fill-priority. Sort per-symbol entries/closes by the canonical key.
        if !input.global.sort_global {
            for s in per_long.iter_mut().filter_map(|v| v.as_mut()) {
                let ob = &input.symbols[s.symbol_idx].order_book;
                s.closes.sort_by(|a, b| {
                    let ka = canonical_sort_key(a, ob);
                    let kb = canonical_sort_key(b, ob);
                    ka.0.partial_cmp(&kb.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| ka.4.cmp(&kb.4))
                        .then_with(|| ka.5.partial_cmp(&kb.5).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| ka.6.partial_cmp(&kb.6).unwrap_or(std::cmp::Ordering::Equal))
                });
                s.entries.sort_by(|a, b| {
                    let ka = canonical_sort_key(a, ob);
                    let kb = canonical_sort_key(b, ob);
                    ka.0.partial_cmp(&kb.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| ka.4.cmp(&kb.4))
                        .then_with(|| ka.5.partial_cmp(&kb.5).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| ka.6.partial_cmp(&kb.6).unwrap_or(std::cmp::Ordering::Equal))
                });
            }
            for s in per_short.iter_mut().filter_map(|v| v.as_mut()) {
                let ob = &input.symbols[s.symbol_idx].order_book;
                s.closes.sort_by(|a, b| {
                    let ka = canonical_sort_key(a, ob);
                    let kb = canonical_sort_key(b, ob);
                    ka.0.partial_cmp(&kb.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| ka.4.cmp(&kb.4))
                        .then_with(|| ka.5.partial_cmp(&kb.5).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| ka.6.partial_cmp(&kb.6).unwrap_or(std::cmp::Ordering::Equal))
                });
                s.entries.sort_by(|a, b| {
                    let ka = canonical_sort_key(a, ob);
                    let kb = canonical_sort_key(b, ob);
                    ka.0.partial_cmp(&kb.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| ka.4.cmp(&kb.4))
                        .then_with(|| ka.5.partial_cmp(&kb.5).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| ka.6.partial_cmp(&kb.6).unwrap_or(std::cmp::Ordering::Equal))
                });
            }
        }

        // Collect and (optionally) globally sort.
        let mut total_orders: usize = 0;
        for s in per_long.iter().filter_map(|v| v.as_ref()) {
            total_orders += s.closes.len() + s.entries.len();
        }
        for s in per_short.iter().filter_map(|v| v.as_ref()) {
            total_orders += s.closes.len() + s.entries.len();
        }
        let mut orders: Vec<IdealOrder> = Vec::with_capacity(total_orders);
        for s in per_long.iter_mut().filter_map(|v| v.as_mut()) {
            orders.append(&mut s.closes);
            orders.append(&mut s.entries);
        }
        for s in per_short.iter_mut().filter_map(|v| v.as_mut()) {
            orders.append(&mut s.closes);
            orders.append(&mut s.entries);
        }

        if input.global.sort_global {
            orders.sort_by(|a, b| {
                let oba = &input.symbols[a.symbol_idx].order_book;
                let obb = &input.symbols[b.symbol_idx].order_book;
                let ka = canonical_sort_key(a, oba);
                let kb = canonical_sort_key(b, obb);
                ka.0.partial_cmp(&kb.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| ka.1.cmp(&kb.1))
                    .then_with(|| ka.2.cmp(&kb.2))
                    .then_with(|| ka.3.cmp(&kb.3))
                    .then_with(|| ka.4.cmp(&kb.4))
                    .then_with(|| ka.5.partial_cmp(&kb.5).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| ka.6.partial_cmp(&kb.6).unwrap_or(std::cmp::Ordering::Equal))
            });
        }

        let orders: Vec<ExecutableOrder> = orders
            .into_iter()
            .filter_map(|order| {
                let symbol = &input.symbols[order.symbol_idx];
                let side = symbol_side_input(symbol, order.pside);
                // Use the configured mode here, not generation's effective mode. In
                // graceful-stop with a position, generation intentionally behaves like
                // normal so it can emit closes, but those closes remain risk-critical
                // for live execution priority.
                let mode = side.mode.unwrap_or(TradingMode::Normal);
                let slice = order.resting_slice;
                let executable = to_executable_order(
                    order,
                    &input.global,
                    &symbol.order_book,
                    mode,
                    &side.bot_params,
                );
                match slice {
                    None => Some(executable),
                    Some(idx) => partial_fills::bind(input, executable, idx),
                }
            })
            .collect();

        // A held position omitted from ordinary generation still has an explicit unavailable observation.
        if collect_live_diagnostics {
            for symbol in &input.symbols {
                for (side, pside, position) in [
                    (LONG, "long", symbol.long.position),
                    (SHORT, "short", symbol.short.position),
                ] {
                    if position.size != 0.0
                        && !diagnostics
                            .unstuck
                            .iter()
                            .any(|row| row.symbol_idx == symbol.symbol_idx && row.pside == pside)
                    {
                        diagnostics.unstuck.push(UnstuckDiagnostic::new(
                            symbol.symbol_idx,
                            side,
                            "inputs_unavailable",
                        ));
                    }
                }
            }
        }

        diagnostics.symbol_states = input
            .symbols
            .iter()
            .map(|s| {
                let long_mode = per_long[s.symbol_idx]
                    .as_ref()
                    .map(|state| state.mode)
                    .unwrap_or_else(|| effective_mode(s.long.mode, s.long.position.size != 0.0));
                let short_mode = per_short[s.symbol_idx]
                    .as_ref()
                    .map(|state| state.mode)
                    .unwrap_or_else(|| effective_mode(s.short.mode, s.short.position.size != 0.0));
                let long_allow_initial = enabled_long
                    && symbol_side_eligible(s, PositionSide::Long, input.timestamp_ms)
                    && workspace.actives_long[s.symbol_idx]
                    && !workspace.one_way_block_initial_long[s.symbol_idx]
                    && effective_min_cost_is_low_enough(
                        input.balance,
                        input.global.filter_by_min_effective_cost.long,
                        s.effective_min_cost,
                        &s.long.bot_params,
                        &workspace.runtime_budget_long[s.symbol_idx],
                        workspace.derived_long[s.symbol_idx]
                            .strategy_params
                            .map(|params| strategy_initial_qty_fraction(&params))
                            .unwrap_or(s.long.bot_params.entry_initial_qty_fraction),
                    );
                if symbol_side_eligible(s, PositionSide::Long, input.timestamp_ms)
                    && workspace.actives_long[s.symbol_idx]
                    && !workspace.one_way_block_initial_long[s.symbol_idx]
                    && s.long.position.size == 0.0
                    && !long_allow_initial
                {
                    maybe_record_min_effective_cost_block(
                        &mut diagnostics,
                        s.symbol_idx,
                        PositionSide::Long,
                        input.balance,
                        s.effective_min_cost,
                        input.global.filter_by_min_effective_cost.long,
                        &s.long.bot_params,
                        &workspace.runtime_budget_long[s.symbol_idx],
                        workspace.derived_long[s.symbol_idx]
                            .strategy_params
                            .map(|params| strategy_initial_qty_fraction(&params))
                            .unwrap_or(s.long.bot_params.entry_initial_qty_fraction),
                    );
                }
                let short_allow_initial = enabled_short
                    && symbol_side_eligible(s, PositionSide::Short, input.timestamp_ms)
                    && workspace.actives_short[s.symbol_idx]
                    && !workspace.one_way_block_initial_short[s.symbol_idx]
                    && effective_min_cost_is_low_enough(
                        input.balance,
                        input.global.filter_by_min_effective_cost.short,
                        s.effective_min_cost,
                        &s.short.bot_params,
                        &workspace.runtime_budget_short[s.symbol_idx],
                        workspace.derived_short[s.symbol_idx]
                            .strategy_params
                            .map(|params| strategy_initial_qty_fraction(&params))
                            .unwrap_or(s.short.bot_params.entry_initial_qty_fraction),
                    );
                if symbol_side_eligible(s, PositionSide::Short, input.timestamp_ms)
                    && workspace.actives_short[s.symbol_idx]
                    && !workspace.one_way_block_initial_short[s.symbol_idx]
                    && s.short.position.size == 0.0
                    && !short_allow_initial
                {
                    maybe_record_min_effective_cost_block(
                        &mut diagnostics,
                        s.symbol_idx,
                        PositionSide::Short,
                        input.balance,
                        s.effective_min_cost,
                        input.global.filter_by_min_effective_cost.short,
                        &s.short.bot_params,
                        &workspace.runtime_budget_short[s.symbol_idx],
                        workspace.derived_short[s.symbol_idx]
                            .strategy_params
                            .map(|params| strategy_initial_qty_fraction(&params))
                            .unwrap_or(s.short.bot_params.entry_initial_qty_fraction),
                    );
                }
                SymbolStateDiagnostic {
                    symbol_idx: s.symbol_idx,
                    long: SymbolSideStateDiagnostic {
                        input_mode: s.long.mode,
                        effective_mode: long_mode,
                        active: symbol_side_eligible(s, PositionSide::Long, input.timestamp_ms)
                            && workspace.actives_long[s.symbol_idx],
                        allow_initial: long_allow_initial,
                    },
                    short: SymbolSideStateDiagnostic {
                        input_mode: s.short.mode,
                        effective_mode: short_mode,
                        active: symbol_side_eligible(s, PositionSide::Short, input.timestamp_ms)
                            && workspace.actives_short[s.symbol_idx],
                        allow_initial: short_allow_initial,
                    },
                }
            })
            .collect();

        Ok(OrchestratorOutput {
            orders,
            diagnostics,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::orchestrator::EntryPeekHints;
        use std::collections::HashSet;
        use crate::utils::{calc_pnl_long, qty_to_cost};

        include!("orchestrator_activation_tests.rs");
        include!("partial_fill_tests.rs");

        fn tm_params_for_test(
            bot_params: &BotParams,
        ) -> crate::strategies::TrailingMartingaleParams {
            crate::strategies::TrailingMartingaleParams {
                log_range_ema_span_1h_candles: bot_params.entry_log_range_ema_span_1h_candles,
                log_range_ema_span_minutes: bot_params.entry_log_range_ema_span_minutes,
                entry: crate::strategies::TrailingMartingaleEntryParams {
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
        }

        fn make_basic_symbol(idx: usize) -> SymbolInput {
            let mut emas = EmaBundle::default();
            emas.m1.close.push((10.0_f64, 100.0));
            emas.m1.close.push((20.0_f64, 100.0));
            emas.m1.close.push(((10.0_f64 * 20.0_f64).sqrt(), 100.0));
            emas.m1.volume.push((10.0_f64, 1.0));
            emas.m1.volume.push((60.0_f64, 1.0));
            emas.m1.log_range.push((10.0_f64, 1.0));
            emas.m1.log_range.push((60.0_f64, 1.0));
            emas.h1.log_range.push((1.0_f64, 1.0));

            let mut bp = BotParams::default();
            bp.ema_span_0_minutes = 10.0;
            bp.ema_span_1_minutes = 20.0;
            bp.entry_log_range_ema_span_1h_candles = 1.0;
            bp.forager_volume_ema_span_minutes = 10.0;
            bp.forager_log_range_ema_span_minutes = 10.0;
            bp.total_wallet_exposure_limit_ratio = 1.0;
            bp.n_positions = 1;
            bp.wallet_exposure_limit_ratio = 1.0;
            bp.entry_initial_qty_fraction = 1.0;

            SymbolInput {
                inception_timestamp_ms: None,
                symbol_idx: idx,
                symbol: format!("symbol_{idx}"),
                order_book: OrderBook {
                    bid: 100.0,
                    ask: 100.0,
                },
                exchange: ExchangeParams {
                    qty_step: 0.1,
                    price_step: 0.1,
                    min_qty: 0.0,
                    min_cost: 0.0,
                    c_mult: 1.0,
                    ..Default::default()
                },
                tradable: true,
                allow_missing_strategy_inputs: false,
                rms_directionality_warmup_spans: Vec::new(),
                rms_directionality_unavailable: Default::default(),
                next_candle: None,
                effective_min_cost: 0.0,
                emas,
                forager_m1: None,
                long: SymbolSideInput {
                    minimum_coin_age_days: 0.0,
                    mode: None,
                    position: Position::default(),
                    trailing: TrailingPriceBundle::default(),
                    trailing_available: true,
                    bot_params: bp.clone(),
                    strategy_params: None,
                    parsed_strategy_params: None,
                    last_increase_fill_timestamp_ms: None,
                    cooldown_history_start_ms: None,
                    runtime_budget: None,
                },
                short: SymbolSideInput {
                    minimum_coin_age_days: 0.0,
                    mode: None,
                    position: Position::default(),
                    trailing: TrailingPriceBundle::default(),
                    trailing_available: true,
                    bot_params: bp,
                    strategy_params: None,
                    parsed_strategy_params: None,
                    last_increase_fill_timestamp_ms: None,
                    cooldown_history_start_ms: None,
                    runtime_budget: None,
                },
            }
        }

        fn sync_trailing_martingale_strategy_params(symbol: &mut SymbolInput) {
            let long_params = tm_params_for_test(&symbol.long.bot_params);
            symbol.long.strategy_params = Some(long_params.to_value());
            symbol.long.parsed_strategy_params = Some(
                crate::strategies::StrategyParams::TrailingMartingale(long_params),
            );

            let short_params = tm_params_for_test(&symbol.short.bot_params);
            symbol.short.strategy_params = Some(short_params.to_value());
            symbol.short.parsed_strategy_params = Some(
                crate::strategies::StrategyParams::TrailingMartingale(short_params),
            );
        }

        fn compute_ideal_orders_for_test(
            input: &OrchestratorInput,
        ) -> Result<OrchestratorOutput, OrchestratorError> {
            let mut synced = input.clone();
            for symbol in &mut synced.symbols {
                sync_trailing_martingale_strategy_params(symbol);
            }
            super::compute_ideal_orders(&synced)
        }

        fn normalize_twel_gate_orders(orders: &[IdealOrder]) -> Vec<(usize, i64, i64, u16)> {
            orders
                .iter()
                .map(|o| {
                    (
                        o.symbol_idx,
                        (o.qty * 1_000_000.0).round() as i64,
                        (o.price * 1_000_000.0).round() as i64,
                        o.order_type.id(),
                    )
                })
                .collect()
        }

        fn production_twel_gate_for_test(
            pside: PositionSide,
            balance: f64,
            total_wallet_exposure_limit_ratio: f64,
            positions: &[GateEntriesPosition],
            entries: &[IdealOrder],
            symbols: &[SymbolInput],
        ) -> Vec<(usize, i64, i64, u16)> {
            let mut entries = entries.to_vec();
            let mut current_positions: Vec<Option<(f64, f64, f64)>> = Vec::new();
            let mut scratch: Vec<Option<(f64, f64, f64, f64)>> = Vec::new();
            let mut keep: Vec<u8> = Vec::new();
            let mut qty_by_order_idx: Vec<f64> = Vec::new();
            let mut out: Vec<IdealOrder> = Vec::new();
            gate_entries_by_twel_deterministic(
                pside,
                balance,
                total_wallet_exposure_limit_ratio,
                &make_basic_global(),
                positions,
                &mut entries,
                symbols,
                &mut current_positions,
                &mut scratch,
                &mut keep,
                &mut qty_by_order_idx,
                &mut out,
            );
            normalize_twel_gate_orders(&entries)
        }

        fn reference_twel_gate_for_test(
            pside: PositionSide,
            balance: f64,
            total_wallet_exposure_limit_ratio: f64,
            positions: &[GateEntriesPosition],
            entries: &[IdealOrder],
            symbols: &[SymbolInput],
        ) -> Vec<(usize, i64, i64, u16)> {
            let candidates: Vec<crate::risk::GateEntriesCandidate> = entries
                .iter()
                .map(|entry| {
                    let symbol = &symbols[entry.symbol_idx];
                    crate::risk::GateEntriesCandidate {
                        idx: entry.symbol_idx,
                        qty: entry.qty.abs(),
                        price: entry.price,
                        qty_step: symbol.exchange.qty_step,
                        min_qty: symbol.exchange.min_qty,
                        min_cost: symbol.exchange.min_cost,
                        c_mult: symbol.exchange.c_mult,
                        market_price: match pside {
                            PositionSide::Long => symbol.order_book.bid,
                            PositionSide::Short => symbol.order_book.ask,
                        },
                        order_type: entry.order_type,
                    }
                })
                .collect();
            let signed_orders: Vec<IdealOrder> = crate::risk::gate_entries_by_twel(
                pside.to_pside_int(),
                balance,
                total_wallet_exposure_limit_ratio,
                positions,
                &candidates,
            )
            .into_iter()
            .map(|decision| IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: decision.idx,
                pside,
                qty: match pside {
                    PositionSide::Long => decision.qty.abs(),
                    PositionSide::Short => -decision.qty.abs(),
                },
                price: decision.price,
                order_type: decision.order_type,
            })
            .collect();
            normalize_twel_gate_orders(&signed_orders)
        }

        fn assert_twel_gate_matches_reference(
            pside: PositionSide,
            balance: f64,
            total_wallet_exposure_limit_ratio: f64,
            positions: &[GateEntriesPosition],
            entries: &[IdealOrder],
            symbols: &[SymbolInput],
        ) {
            let production = production_twel_gate_for_test(
                pside,
                balance,
                total_wallet_exposure_limit_ratio,
                positions,
                entries,
                symbols,
            );
            let reference = reference_twel_gate_for_test(
                pside,
                balance,
                total_wallet_exposure_limit_ratio,
                positions,
                entries,
                symbols,
            );
            assert_eq!(
                production, reference,
                "production TWEL gate drifted from the exposed reference helper"
            );
        }

        fn make_basic_global() -> OrchestratorGlobal {
            OrchestratorGlobal {
                side_activation: crate::types::SideActivation::uniform(true),
                forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                market_orders_allowed: false,
                market_order_near_touch_fraction: 0.001,
                market_order_slippage_fraction: 0.0,
                panic_close_market: false,
                auto_unstuck_allowed: Some(true),
                unstuck_allowance_long: 0.0,
                unstuck_allowance_short: 0.0,
                loss_gate_enabled: false,
                loss_gate_max_drawdown_fraction: None,
                realized_pnl_drawdown: 0.0,
                limit_orders_post_only: false,
                sort_global: true,
                global_bot_params: BotParamsPair::default(),
                hedge_mode: true,
                strategy_kind: StrategyKind::TrailingMartingale,
            }
        }

        fn unstuck_diagnostic_test_input() -> OrchestratorInput {
            let mut global = make_basic_global();
            global
                .global_bot_params
                .long
                .total_wallet_exposure_limit_ratio = 1.0;
            global.global_bot_params.long.n_positions = 1;
            let mut symbol = make_basic_symbol(0);
            symbol.long.position = Position {
                size: 10.0,
                price: 110.0,
            };
            symbol.long.bot_params.unstuck_enabled = true;
            symbol.long.bot_params.unstuck_loss_allowance_fraction = 0.1;
            symbol.long.bot_params.unstuck_exposure_trigger_ratio = 0.5;
            symbol.long.bot_params.unstuck_ema_gating_enabled = false;
            symbol.long.bot_params.risk_wel_enforcer_threshold_ratio = 0.0;
            symbol.long.bot_params.risk_twel_enforcer_threshold_ratio = 0.0;
            OrchestratorInput {
                balance: 1_000.0,
                balance_raw: 1_000.0,
                timestamp_ms: 0,
                global,
                symbols: vec![symbol],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            }
        }

        #[test]
        fn flat_volatility_defers_only_dependent_intents_and_recovers() {
            let mut input = unstuck_diagnostic_test_input();
            input.global.side_activation.short = false;
            let symbol = &mut input.symbols[0];
            symbol.long.position.size = 2.0;
            symbol.long.bot_params.entry_initial_qty_fraction = 0.01;
            symbol.long.bot_params.entry_grid_reentry_qty_multiplier = 1.0;
            symbol
                .long
                .bot_params
                .close_trailing_threshold_base = 0.01;
            sync_trailing_martingale_strategy_params(symbol);
            let mut tm = tm_params_for_test(&symbol.long.bot_params);
            tm.entry.threshold_log_range_1h_slope = 1.0;
            tm.entry.threshold_base = 0.0;
            symbol.long.parsed_strategy_params = Some(StrategyParams::TrailingMartingale(tm));
            symbol.emas.h1.log_range = vec![(1.0, 0.0)];
            let warning = OrchestratorWarning::StrategyInputUnavailable {
                symbol_idx: 0,
                pside: PositionSide::Long,
                scope: StrategyInputScope::StrategyOrders,
            };
            let flat = compute_ideal_orders(&input).unwrap();
            assert!(flat.diagnostics.warnings.contains(&warning));
            assert_eq!(
                close_row(&flat, 0, PositionSide::Long).entry_status,
                EntryBranchStatus::InputUnavailable
            );
            assert!(flat
                .orders
                .iter()
                .all(|o| is_close_order_type(o.order_type)));
            assert!(flat
                .orders
                .iter()
                .any(|o| o.order_type == OrderType::CloseGridLong));
            input.symbols[0].emas.h1.log_range[0].1 = 0.02;
            let ready = compute_ideal_orders(&input).unwrap();
            assert!(!ready.diagnostics.warnings.contains(&warning));
            assert!(ready
                .orders
                .iter()
                .any(|o| !is_close_order_type(o.order_type)));

            tm.entry.threshold_log_range_1h_slope = 0.0;
            tm.entry.threshold_base = 0.01;
            tm.log_range_ema_span_minutes = 10.0;
            tm.close.retracement_log_range_1m_slope = 1.0;
            input.symbols[0].long.parsed_strategy_params =
                Some(StrategyParams::TrailingMartingale(tm));
            input.symbols[0].emas.m1.log_range = vec![(10.0, 0.0)];
            let close_deferred = compute_ideal_orders(&input).unwrap();
            assert!(close_deferred.diagnostics.warnings.contains(&warning));
            assert_eq!(
                close_row(&close_deferred, 0, PositionSide::Long).entry_status,
                EntryBranchStatus::Evaluated
            );
            assert!(close_deferred
                .orders
                .iter()
                .any(|o| !is_close_order_type(o.order_type)));
            assert!(!close_deferred
                .orders
                .iter()
                .any(|o| o.order_type == OrderType::CloseGridLong));

            input.symbols[0].long.position.size = 10.0;
            let unstuck = compute_ideal_orders(&input).unwrap();
            assert!(unstuck
                .orders
                .iter()
                .any(|o| o.order_type == OrderType::CloseUnstuckLong));
            input.symbols[0].long.bot_params.wallet_exposure_limit_ratio = 0.5;
            input.symbols[0].long.bot_params.unstuck_enabled = false;
            input.symbols[0]
                .long
                .bot_params
                .risk_wel_enforcer_threshold_ratio = 1.0;
            let wel = compute_ideal_orders(&input).unwrap();
            assert!(wel
                .orders
                .iter()
                .any(|o| o.order_type == OrderType::CloseAutoReduceWelLong));

            // Signed slopes that cancel a positive log-range EMA on a moving market
            // must NOT trigger flat-series deferral; TM retracement takes the grid branch.
            tm.entry.threshold_base = 0.01;
            tm.entry.threshold_log_range_1h_slope = 0.0;
            tm.entry.threshold_log_range_1m_slope = 0.0;
            tm.entry.retracement_base = 0.0;
            tm.entry.retracement_log_range_1h_slope = 1.0;
            tm.entry.retracement_log_range_1m_slope = -2.0;
            tm.close.retracement_log_range_1m_slope = 0.0;
            tm.log_range_ema_span_1h_candles = 1.0;
            tm.log_range_ema_span_minutes = 10.0;
            input.symbols[0].long.position.size = 2.0;
            input.symbols[0].long.bot_params.wallet_exposure_limit_ratio = 1.0;
            input.symbols[0].long.bot_params.risk_wel_enforcer_threshold_ratio = 0.0;
            input.symbols[0].long.parsed_strategy_params =
                Some(StrategyParams::TrailingMartingale(tm));
            input.symbols[0].emas.h1.log_range = vec![(1.0, 0.01)];
            input.symbols[0].emas.m1.log_range = vec![(10.0, 0.01)];
            let cancelled = compute_ideal_orders(&input).unwrap();
            assert!(!cancelled.diagnostics.warnings.contains(&warning));
            assert!(cancelled
                .orders
                .iter()
                .any(|o| o.order_type == OrderType::EntryGridNormalLong));
        }

        #[test]
        fn ema_anchor_volatility_offset_selects_forager_symbol_and_one_way_side() {
            let mut input = forager_rms_input(&[0.0, 0.0]);
            input.global.strategy_kind = StrategyKind::EmaAnchor;
            let weights = &mut input.global.global_bot_params.long.forager_score_weights;
            weights.rms_directionality = 0.0;
            weights.ema_readiness = 1.0;
            let ea = crate::strategies::EmaAnchorParams {
                ema_span_0_minutes: 10.0,
                ema_span_1_minutes: 20.0,
                offset_base: 0.001,
                offset_log_range_ema_span_minutes: 10.0,
                offset_log_range_1m_slope: 1.0,
                base_qty_fraction: 0.1,
                ..Default::default()
            };
            for symbol in &mut input.symbols {
                symbol.long.parsed_strategy_params = Some(StrategyParams::EmaAnchor(ea));
                symbol.short.parsed_strategy_params = Some(StrategyParams::EmaAnchor(ea));
                symbol.emas.m1.log_range =
                    vec![(10.0, if symbol.symbol_idx == 0 { 0.1 } else { 0.01 })];
            }
            let ranked = compute_ideal_orders(&input).unwrap();
            assert!(ranked
                .orders
                .iter()
                .any(|o| o.symbol_idx == 1 && o.order_type == OrderType::EntryEmaAnchorLong));
            input.symbols.truncate(1);
            input.global.hedge_mode = false;
            input.global.side_activation.short = true;
            input.global.global_bot_params.short = input.global.global_bot_params.long.clone();
            input.symbols[0].short.parsed_strategy_params = Some(StrategyParams::EmaAnchor(
                crate::strategies::EmaAnchorParams {
                    offset_log_range_1m_slope: 0.0,
                    ..ea
                },
            ));
            let one_way = compute_ideal_orders(&input).unwrap();
            assert!(one_way
                .orders
                .iter()
                .any(|o| o.order_type == OrderType::EntryEmaAnchorShort));

            // Negative or non-finite strategy log-range EMA must fail loudly in Forager EA
            // readiness rather than being masked as InvalidEmaBands.
            let mut invalid_forager = forager_rms_input(&[0.0, 0.0]);
            invalid_forager.global.strategy_kind = StrategyKind::EmaAnchor;
            let fw = &mut invalid_forager.global.global_bot_params.long.forager_score_weights;
            fw.rms_directionality = 0.0;
            fw.ema_readiness = 1.0;
            for symbol in &mut invalid_forager.symbols {
                symbol.long.parsed_strategy_params = Some(StrategyParams::EmaAnchor(ea));
                symbol.short.parsed_strategy_params = Some(StrategyParams::EmaAnchor(ea));
                symbol.emas.m1.log_range =
                    vec![(10.0, if symbol.symbol_idx == 0 { -0.01 } else { 0.01 })];
            }
            let err = compute_ideal_orders(&invalid_forager).unwrap_err();
            assert!(matches!(
                err,
                OrchestratorError::NonFiniteInput {
                    field: "log_range_ema_1m",
                    ..
                }
            ));
            assert!(!one_way
                .orders
                .iter()
                .any(|o| o.order_type == OrderType::EntryEmaAnchorLong));
        }

        #[test]
        fn ema_anchor_flat_offset_defers_and_recovers() {
            let mut input = forager_rms_input(&[0.0]);
            input.global.strategy_kind = StrategyKind::EmaAnchor;
            let ea = crate::strategies::EmaAnchorParams {
                ema_span_0_minutes: 10.0,
                ema_span_1_minutes: 20.0,
                offset_base: 0.0,
                offset_log_range_ema_span_minutes: 10.0,
                offset_log_range_1m_slope: 1.0,
                base_qty_fraction: 0.1,
                ..Default::default()
            };
            input.symbols[0].long.parsed_strategy_params = Some(StrategyParams::EmaAnchor(ea));
            input.symbols[0].short.parsed_strategy_params = Some(StrategyParams::EmaAnchor(ea));
            input.symbols[0].emas.m1.log_range = vec![(10.0, 0.0)];
            let flat = compute_ideal_orders(&input).unwrap();
            assert!(flat.orders.is_empty());
            assert!(flat.diagnostics.warnings.contains(
                &OrchestratorWarning::StrategyInputUnavailable {
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    scope: StrategyInputScope::StrategyOrders,
                }
            ));
            input.symbols[0].emas.m1.log_range = vec![(10.0, 0.001), (10.0, 0.02)];
            let recovered = compute_ideal_orders(&input).unwrap();
            let entry = recovered
                .orders
                .iter()
                .find(|o| o.order_type == OrderType::EntryEmaAnchorLong)
                .unwrap();
            // The first tuple holds the independently seeded forager EMA.
            assert_eq!(entry.price, 98.0);
        }

        #[test]
        fn unstuck_diagnostics_report_disabled_mode_and_planning_gates() {
            for expected in [
                "disabled",
                "mode_blocked",
                "planning_disabled",
                "inputs_unavailable",
            ] {
                let mut input = unstuck_diagnostic_test_input();
                match expected {
                    "disabled" => input.symbols[0].long.bot_params.unstuck_enabled = false,
                    "mode_blocked" => input.symbols[0].long.mode = Some(TradingMode::Manual),
                    "planning_disabled" => input.global.auto_unstuck_allowed = Some(false),
                    _ => {
                        input.symbols[0].allow_missing_strategy_inputs = true;
                        input.symbols[0].long.bot_params.unstuck_ema_gating_enabled = true;
                        input.symbols[0].long.bot_params.unstuck_ema_span_0_minutes = 100.0;
                        input.symbols[0].long.bot_params.unstuck_ema_span_1_minutes = 200.0;
                    }
                }
                let output = compute_ideal_orders_for_test(&input).unwrap();
                assert_eq!(output.diagnostics.unstuck.len(), 1);
                assert_eq!(output.diagnostics.unstuck[0].reason, expected);
                assert!(!output.diagnostics.unstuck[0].proposed);
                if expected == "inputs_unavailable" {
                    assert_eq!(output.diagnostics.unstuck[0].allowance, Some(100.0));
                }
            }
        }

        #[test]
        fn blocked_unstuck_reports_the_quantity_allowed_without_the_gate() {
            let mut input = unstuck_diagnostic_test_input();
            input.symbols[0].long.bot_params.unstuck_loss_allowance_fraction = 0.012;
            input.symbols[0].exchange.taker_fee_fraction = 0.001;
            let ungated = compute_ideal_orders_for_test(&input).unwrap();
            let selected = &ungated.diagnostics.unstuck[0];
            assert!(selected.selected);

            input.global.loss_gate_enabled = true;
            input.global.loss_gate_max_drawdown_fraction = Some(0.0);
            let gated = compute_ideal_orders_for_test(&input).unwrap();
            let diagnostics = &gated.diagnostics;
            let unstuck = &diagnostics.unstuck[0];
            let block = diagnostics.loss_gate_blocks.iter()
                .find(|b| b.order_type == OrderType::CloseUnstuckLong).unwrap();
            let allocation = diagnostics.close_allocations.iter()
                .find(|a| a.order_type == block.order_type).unwrap();

            assert!(allocation.proposed_qty.abs() > selected.qty.unwrap().abs());
            assert_eq!(Some(block.qty), selected.qty);
            assert_eq!(Some(block.projected_pnl), selected.estimated_pnl);
            assert_eq!(block.projected_balance_after, block.balance_before + block.projected_pnl);
            assert_eq!(unstuck.reason, "loss_gate_blocked");
            assert_eq!(unstuck.qty, selected.qty);
            assert_eq!(unstuck.estimated_pnl, selected.estimated_pnl);
            assert!(allocation.proposed_loss > -block.projected_pnl);
            assert_eq!(allocation.final_qty, 0.0);
            assert_eq!(allocation.estimated_loss, 0.0);
            assert!(!gated.orders.iter().any(|o| o.order_type == block.order_type));
        }

        #[test]
        fn exhausted_gate_blocks_unstuck_only_if_a_valid_lot_exists() {
            for (minimum, reason) in [(0.1, "loss_gate_blocked"), (0.5, "no_valid_lot")] {
                let mut input = unstuck_diagnostic_test_input();
                input.global.loss_gate_enabled = true;
                input.global.loss_gate_max_drawdown_fraction = Some(0.0);
                let symbol = &mut input.symbols[0];
                symbol.long.position.price = 100.0;
                symbol.long.bot_params.unstuck_exposure_trigger_ratio = 0.99;
                symbol.order_book = OrderBook { bid: 99.0, ask: 99.0 };
                symbol.exchange.min_qty = minimum;

                let output = compute_ideal_orders_for_test(&input).unwrap();
                let allocation = output
                    .diagnostics
                    .close_allocations
                    .iter()
                    .find(|row| row.order_type == OrderType::CloseUnstuckLong)
                    .unwrap();
                assert_eq!(allocation.proposed_qty, -0.1);
                assert_eq!(allocation.outcome, "blocked");
                assert_eq!(output.diagnostics.unstuck[0].reason, reason);
                assert_eq!(
                    output.diagnostics.loss_gate_blocks.iter().any(|block| {
                        block.order_type == OrderType::CloseUnstuckLong
                    }),
                    minimum == 0.1,
                );
            }
        }

        #[test]
        fn unstuck_diagnostics_distinguish_selected_blocked_and_superseded_intents() {
            for expected in ["selected", "loss_gate_blocked", "superseded"] {
                let mut input = unstuck_diagnostic_test_input();
                match expected {
                    "loss_gate_blocked" => {
                        input.global.loss_gate_enabled = true;
                        input.global.loss_gate_max_drawdown_fraction = Some(0.0);
                    }
                    "superseded" => {
                        input.symbols[0].long.bot_params.wallet_exposure_limit_ratio = 0.5;
                        input.symbols[0].long.bot_params.unstuck_exposure_trigger_ratio = 2.0;
                        input.symbols[0]
                            .long
                            .bot_params
                            .risk_wel_enforcer_threshold_ratio = 1.0;
                    }
                    _ => {}
                }
                let output = compute_ideal_orders_for_test(&input).unwrap();
                assert_eq!(output.diagnostics.unstuck.len(), 1);
                let row = &output.diagnostics.unstuck[0];
                assert!(row.proposed);
                assert_eq!(row.reason, expected);
                let selected = output
                    .orders
                    .iter()
                    .find(|order| order.order_type == OrderType::CloseUnstuckLong);
                assert_eq!(selected.is_some(), expected == "selected");
                if let Some(order) = selected {
                    assert_eq!(row.qty, Some(order.qty));
                    assert_eq!(row.price, Some(order.price));
                    let fee = qty_to_cost(order.qty.abs(), order.price, 1.0)
                        * input.symbols[0].exchange.taker_fee_fraction;
                    assert_eq!(
                        row.estimated_pnl,
                        Some(calc_pnl_long(110.0, order.price, order.qty, 1.0) - fee)
                    );
                }
            }
        }

        #[test]
        fn observed_and_replay_paths_have_identical_orders() {
            for case in 0..6 {
                let mut input = unstuck_diagnostic_test_input();
                match case {
                    0 => input.global.market_orders_allowed = true,
                    1 => input.global.realized_pnl_drawdown = 1_000.0,
                    2 => { input.global.loss_gate_enabled = true; input.global.loss_gate_max_drawdown_fraction = Some(0.001); }
                    3 => input.symbols[0].long.mode = Some(TradingMode::Manual),
                    4 => input.global.auto_unstuck_allowed = Some(false),
                    _ => input.symbols[0].long.bot_params.unstuck_enabled = false,
                }
                for symbol in &mut input.symbols {
                    sync_trailing_martingale_strategy_params(symbol);
                }
                let mut observed = super::compute_ideal_orders(&input).unwrap();
                let mut workspace = OrchestratorWorkspace::default();
                let replay =
                    super::compute_ideal_orders_with_workspace(&input, &mut workspace).unwrap();
                assert!(replay.diagnostics.unstuck.is_empty());
                assert!(replay.diagnostics.forager_selections.is_empty());
                assert!(replay.diagnostics.close_availability.is_empty());
                assert_eq!(observed.diagnostics.unstuck.len(), 1);
                observed.diagnostics.unstuck.clear();
                observed.diagnostics.forager_selections.clear();
                observed.diagnostics.close_availability.clear();
                assert_eq!(
                    serde_json::to_value(observed).unwrap(),
                    serde_json::to_value(replay).unwrap()
                );
            }
        }

        #[test]
        fn unstuck_diagnostics_project_market_slippage_and_net_fees() {
            let mut input = unstuck_diagnostic_test_input();
            input.global.market_orders_allowed = true;
            input.global.market_order_slippage_fraction = 0.01;
            input.symbols[0].exchange.taker_fee_fraction = 0.001;
            let output = compute_ideal_orders_for_test(&input).unwrap();
            let row = &output.diagnostics.unstuck[0];
            assert_eq!(row.reason, "selected");
            let order = output
                .orders
                .iter()
                .find(|order| order.order_type == OrderType::CloseUnstuckLong)
                .unwrap();
            assert_eq!(order.execution_type, ExecutionType::Market);
            assert_eq!(
                row.estimated_pnl,
                Some(
                    calc_pnl_long(110.0, 99.0, order.qty, 1.0)
                        - qty_to_cost(order.qty.abs(), 99.0, 1.0) * 0.001
                )
            );
        }

        #[test]
        fn market_execution_uses_near_touch_fraction() {
            let mut global = make_basic_global();
            global.market_orders_allowed = true;
            global.market_order_near_touch_fraction = 0.001;
            let order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let order = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: -1.0,
                price: 100.05,
                order_type: OrderType::CloseGridLong,
            };
            assert!(should_use_market_execution(
                &order,
                &global,
                &order_book,
                Some(&global.global_bot_params.long),
            ));
            let executable = to_executable_order(
                order,
                &global,
                &order_book,
                TradingMode::Normal,
                &global.global_bot_params.long,
            );
            assert_eq!(executable.execution_type, ExecutionType::Market);
        }

        #[test]
        fn promoted_market_closes_use_executable_touch_minimum() {
            let mut global = make_basic_global();
            global.market_orders_allowed = true;
            global.market_order_near_touch_fraction = 0.001;
            let order_book = OrderBook {
                bid: 99.95,
                ask: 100.05,
            };
            let exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.0,
                min_cost: 100.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let position = Position {
                size: 10.0,
                price: 100.0,
            };
            for order_type in [
                OrderType::CloseGridLong,
                OrderType::CloseTrailingLong,
                OrderType::CloseUnstuckLong,
                OrderType::CloseAutoReduceTwelLong,
                OrderType::CloseAutoReduceWelLong,
                OrderType::CloseEmaAnchorLong,
            ] {
                let mut order = IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -1.0,
                    price: 100.05,
                    order_type,
                };

                size_market_close_at_executable_touch(
                    &mut order,
                    &global,
                    &order_book,
                    &exchange,
                    &position,
                    &global.global_bot_params.long,
                );

                assert!((order.qty + 1.001).abs() <= f64::EPSILON * 8.0);
            }
        }

        #[test]
        fn short_market_entry_uses_executable_touch_minimum() {
            let mut global = make_basic_global();
            global.market_orders_allowed = true;
            global.market_order_near_touch_fraction = 0.001;
            let order_book = OrderBook {
                bid: 99.95,
                ask: 100.05,
            };
            let exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.0,
                min_cost: 100.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let mut order = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Short,
                qty: -1.0,
                price: 100.05,
                order_type: OrderType::EntryInitialNormalShort,
            };

            size_short_market_entry_at_executable_touch(
                &mut order,
                &global,
                &order_book,
                &exchange,
                &global.global_bot_params.short,
            );

            assert!((order.qty + 1.001).abs() <= f64::EPSILON * 8.0);
        }

        #[test]
        fn minimal_protective_close_matches_canonical_panic_and_preserves_dust() {
            for pside in [PositionSide::Long, PositionSide::Short] {
                for size in [0.0, 0.000003, 1.0] {
                    for execution_type in [ExecutionType::Limit, ExecutionType::Market] {
                        let signed_size = if pside == PositionSide::Long {
                            size
                        } else {
                            -size
                        };
                        let input = ProtectiveCloseInput {
                            symbol_idx: 7,
                            pside,
                            position_size: signed_size,
                            order_book: OrderBook {
                                bid: 99.97,
                                ask: 100.03,
                            },
                            price_step: 0.1,
                            execution_type,
                        };
                        let orders = compute_protective_closes(&[input.clone()]).unwrap();
                        if size == 0.0 {
                            assert!(orders.is_empty());
                            continue;
                        }
                        let old = calc_panic_close(
                            7,
                            pside,
                            &Position {
                                size: signed_size,
                                price: 123.0,
                            },
                            &input.order_book,
                            &ExchangeParams {
                                price_step: 0.1,
                                ..Default::default()
                            },
                        )
                        .unwrap();
                        assert_eq!(orders.len(), 1);
                        assert_eq!(orders[0].qty, old.qty);
                        assert_eq!(orders[0].price, old.price);
                        assert_eq!(orders[0].order_type, old.order_type);
                        assert_eq!(orders[0].execution_type, execution_type);
                        assert_eq!(
                            orders[0].execution_priority,
                            ExecutionPriority::RiskCritical
                        );
                    }
                }
            }
        }

        #[test]
        fn minimal_protective_close_rejects_whole_invalid_batch() {
            let good = ProtectiveCloseInput {
                symbol_idx: 0,
                pside: PositionSide::Long,
                position_size: 1.0,
                order_book: OrderBook {
                    bid: 99.0,
                    ask: 100.0,
                },
                price_step: 0.1,
                execution_type: ExecutionType::Market,
            };
            assert!(compute_protective_closes(&[good.clone(), good.clone()]).is_err());
            for bad in [f64::NAN, f64::INFINITY, -1.0] {
                let mut input = good.clone();
                input.symbol_idx = 1;
                input.position_size = bad;
                assert!(compute_protective_closes(&[good.clone(), input]).is_err());
            }
        }

        #[test]
        fn panic_close_quantizes_off_tick_book_prices() {
            let exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.001,
                min_cost: 1.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let order_book = OrderBook {
                bid: 100.003,
                ask: 100.007,
            };
            let long = calc_panic_close(
                0,
                PositionSide::Long,
                &Position {
                    size: 1.0,
                    price: 100.0,
                },
                &order_book,
                &exchange,
            )
            .unwrap();
            let short = calc_panic_close(
                0,
                PositionSide::Short,
                &Position {
                    size: -1.0,
                    price: 100.0,
                },
                &order_book,
                &exchange,
            )
            .unwrap();

            assert_eq!(long.price, 99.99);
            assert_eq!(short.price, 100.02);
        }

        #[test]
        fn panic_close_does_not_skip_ticks_from_float_noise() {
            let exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.1,
                min_qty: 0.001,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let order_book = OrderBook { bid: 0.2, ask: 0.3 };

            let long = calc_panic_close(
                0,
                PositionSide::Long,
                &Position {
                    size: 1.0,
                    price: 0.4,
                },
                &order_book,
                &exchange,
            )
            .unwrap();
            let short = calc_panic_close(
                0,
                PositionSide::Short,
                &Position {
                    size: -1.0,
                    price: 0.1,
                },
                &order_book,
                &exchange,
            )
            .unwrap();

            assert_eq!(long.price, 0.2);
            assert_eq!(short.price, 0.3);

            let genuinely_above_tick_book = OrderBook {
                bid: 0.1000000005,
                ask: 0.2,
            };
            let genuinely_above_tick_short = calc_panic_close(
                0,
                PositionSide::Short,
                &Position {
                    size: -1.0,
                    price: 0.1,
                },
                &genuinely_above_tick_book,
                &exchange,
            )
            .unwrap();
            assert_eq!(genuinely_above_tick_short.price, 0.3);
        }

        #[test]
        fn panic_close_keeps_low_off_tick_long_price_positive() {
            let exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.001,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let order_book = OrderBook {
                bid: 0.01,
                ask: 0.015,
            };

            let long = calc_panic_close(
                0,
                PositionSide::Long,
                &Position {
                    size: 1.0,
                    price: 0.02,
                },
                &order_book,
                &exchange,
            )
            .unwrap();

            assert_eq!(long.price, 0.01);
        }

        #[test]
        fn panic_close_keeps_minimum_tick_long_price_positive() {
            let exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.001,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let order_book = OrderBook {
                bid: 0.01,
                ask: 0.01,
            };

            let long = calc_panic_close(
                0,
                PositionSide::Long,
                &Position {
                    size: 1.0,
                    price: 0.02,
                },
                &order_book,
                &exchange,
            )
            .unwrap();

            assert_eq!(long.price, 0.01);
        }

        #[test]
        fn panic_close_preserves_tiny_tick_short_price() {
            for price_step in [1e-12, 1e-16] {
                let exchange = ExchangeParams {
                    qty_step: 1e-12,
                    price_step,
                    min_qty: 1e-12,
                    min_cost: 0.0,
                    c_mult: 1.0,
                    ..Default::default()
                };
                let order_book = OrderBook {
                    bid: price_step,
                    ask: price_step,
                };

                let short = calc_panic_close(
                    0,
                    PositionSide::Short,
                    &Position {
                        size: -1e-12,
                        price: price_step,
                    },
                    &order_book,
                    &exchange,
                )
                .unwrap();

                assert_eq!(short.price, 2.0 * price_step);
            }
        }

        #[test]
        fn execution_priority_is_explicit_for_every_risk_family() {
            let global = make_basic_global();
            let order_book = OrderBook {
                bid: 100.0,
                ask: 101.0,
            };
            let make = |order_type, qty| IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty,
                price: 100.5,
                order_type,
            };
            for order_type in [
                OrderType::ClosePanicLong,
                OrderType::CloseAutoReduceTwelLong,
                OrderType::CloseAutoReduceWelLong,
                OrderType::CloseUnstuckLong,
            ] {
                assert_eq!(
                    to_executable_order(
                        make(order_type, -1.0),
                        &global,
                        &order_book,
                        TradingMode::Normal,
                        &global.global_bot_params.long,
                    )
                    .execution_priority,
                    ExecutionPriority::RiskCritical,
                    "{order_type:?} must remain ahead of ordinary creates"
                );
            }
            assert_eq!(
                to_executable_order(
                    make(OrderType::CloseGridLong, -1.0),
                    &global,
                    &order_book,
                    TradingMode::GracefulStop,
                    &global.global_bot_params.long,
                )
                .execution_priority,
                ExecutionPriority::RiskCritical
            );
            for order in [
                make(OrderType::CloseGridLong, -1.0),
                make(OrderType::EntryGridNormalLong, 1.0),
            ] {
                assert_eq!(
                    to_executable_order(
                        order,
                        &global,
                        &order_book,
                        TradingMode::Normal,
                        &global.global_bot_params.long,
                    )
                    .execution_priority,
                    ExecutionPriority::Ordinary
                );
            }
        }

        #[test]
        fn min_effective_cost_block_diagnostic_emitted_for_forager_candidates() {
            let mut sym = make_basic_symbol(0);
            sym.effective_min_cost = 10.1;
            sym.long.bot_params.wallet_exposure_limit_ratio = 1.5;
            sym.long.bot_params.entry_initial_qty_fraction = 0.0192;

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 51.154957,
                balance_raw: 51.154957,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(true),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: {
                        let mut pair = BotParamsPair::default();
                        pair.long.n_positions = 1;
                        pair.long.total_wallet_exposure_limit_ratio = 1.5;
                        pair
                    },
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            assert_eq!(out.orders.len(), 0);
            assert_eq!(out.diagnostics.min_effective_cost_blocks.len(), 1);
            let block = &out.diagnostics.min_effective_cost_blocks[0];
            assert_eq!(block.symbol_idx, 0);
            assert_eq!(block.pside, PositionSide::Long);
            assert!((block.effective_limit - 1.5).abs() < 1e-12);
            assert!((block.projected_initial_cost - 1.4732627616).abs() < 1e-9);
            assert!((block.effective_min_cost - 10.1).abs() < 1e-12);
        }

        #[test]
        fn single_eligible_coin_skips_forager_feature_requirements() {
            let mut symbol = make_basic_symbol(0);
            symbol.forager_m1 = Some(EmaTimeframeBundle::default());

            let mut global = make_basic_global();
            global.global_bot_params.long.n_positions = 1;
            global.global_bot_params.long.total_wallet_exposure_limit_ratio = 1.0;
            global.global_bot_params.long.forager_score_weights =
                crate::types::ForagerScoreWeights {
                    rms_directionality: 0.0,
                    volume: 1.0,
                    ema_readiness: 1.0,
                    log_range: 1.0,
                };
            global.global_bot_params.short.n_positions = 0;
            global.global_bot_params.short.total_wallet_exposure_limit_ratio = 0.0;

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1_000.0,
                balance_raw: 1_000.0,
                global,
                symbols: vec![symbol],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            assert!(out.orders.iter().any(|order| {
                order.symbol_idx == 0 && order.pside == PositionSide::Long && order.qty > 0.0
            }));
            let selection = out
                .diagnostics
                .forager_selections
                .iter()
                .find(|selection| selection.pside == PositionSide::Long)
                .unwrap();
            assert_eq!(selection.selected_symbol_indices, vec![0]);
            assert!(!selection.ranking_required);
            assert!(selection.top_scores.is_empty());
        }

        fn forager_rms_input(scores: &[f64]) -> OrchestratorInput {
            let mut global = make_basic_global();
            global.global_bot_params.long.n_positions = 1;
            global.global_bot_params.long.total_wallet_exposure_limit_ratio = 1.0;
            global.global_bot_params.long.forager_score_weights = crate::types::ForagerScoreWeights {
                volume: 0.0,
                ema_readiness: 0.0,
                log_range: 0.0,
                rms_directionality: 1.0,
            };
            global.side_activation.short = false;
            let symbols = scores
                .iter()
                .enumerate()
                .map(|(i, &score)| {
                    let mut symbol = make_basic_symbol(i);
                    symbol.long.bot_params.rms_directionality_ema_span_minutes = 1.0;
                    symbol.emas.m1.signed_rms_directionality = vec![(1.0, score)];
                    sync_trailing_martingale_strategy_params(&mut symbol);
                    symbol
                })
                .collect();
            OrchestratorInput {
                timestamp_ms: 60_000,
                balance: 1_000.0,
                balance_raw: 1_000.0,
                global,
                symbols,
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            }
        }

        #[test]
        fn forager_rms_exclusions_are_individual_and_recomputed_at_each_cutoff() {
            let mut input = forager_rms_input(&[0.2, 0.1, 0.5, -0.4]);
            let mut workspace = OrchestratorWorkspace::default();
            let before = compute_ideal_orders_observed(&input, &mut workspace, true).unwrap();
            assert_eq!(before.diagnostics.forager_selections[0].selected_symbol_indices, [1]);

            input.symbols[0].emas.m1.signed_rms_directionality.clear();
            input.symbols[0].rms_directionality_warmup_spans.push(1.0);
            input.symbols[1].emas.m1.signed_rms_directionality.clear();
            input.symbols[1].rms_directionality_unavailable.forager.push(1.0);

            let ongoing = compute_ideal_orders_observed(&input, &mut workspace, true).unwrap();
            let restarted = super::compute_ideal_orders(&input).unwrap();
            let selection = &ongoing.diagnostics.forager_selections[0];
            assert_eq!(selection.selected_symbol_indices, [3]);
            assert_eq!(selection.candidate_count, 4);
            assert_eq!(selection.eligible_count, 2);
            assert!(selection.ranking_required);
            assert_eq!(selection.top_scores.len(), 2);
            assert_eq!(
                selection.excluded_candidates.iter().map(|x| (x.symbol_idx, x.reason))
                    .collect::<Vec<_>>(),
                [(0, ForagerExclusionReason::RmsWarmup), (1, ForagerExclusionReason::MissingRms)],
            );
            assert_eq!(
                serde_json::to_value(selection).unwrap(),
                serde_json::to_value(&restarted.diagnostics.forager_selections[0]).unwrap(),
            );
            assert!(ongoing.orders.iter().any(|order| order.symbol_idx == 3 && order.qty > 0.0));

            input.symbols[1].rms_directionality_unavailable.forager.clear();
            input.symbols[1].emas.m1.signed_rms_directionality = vec![(1.0, 0.05)];
            let after = compute_ideal_orders_observed(&input, &mut workspace, true).unwrap();
            assert_eq!(after.diagnostics.forager_selections[0].selected_symbol_indices, [1]);
        }

        #[test]
        fn forager_rms_exclusion_with_survivors_fitting_slots_still_validates_inputs() {
            let mut input = forager_rms_input(&[0.1, 0.2, 0.3]);
            input.global.global_bot_params.long.n_positions = 2;
            input.symbols[0].emas.m1.signed_rms_directionality.clear();
            input.symbols[0].rms_directionality_unavailable.forager.push(1.0);

            let output = super::compute_ideal_orders(&input).unwrap();
            let selection = &output.diagnostics.forager_selections[0];
            assert_eq!(selection.selected_symbol_indices, [1, 2]);
            assert!(selection.ranking_required);
            assert!(selection.top_scores.is_empty());

            // A short survivor list or pending startup still requires valid ranking inputs.
            for ranking_ready in [true, false] {
                input.forager_ranking_ready.long = ranking_ready;
                for score in [f64::NAN, 1.5] {
                    input.symbols[2].emas.m1.signed_rms_directionality = vec![(1.0, score)];
                    assert_eq!(
                        super::compute_ideal_orders(&input).unwrap_err(),
                        OrchestratorError::NonFiniteInput {
                            field: "signed_rms_directionality",
                            symbol_idx: Some(2),
                        },
                    );
                }
                input.symbols[2].emas.m1.signed_rms_directionality.clear();
                input.symbols[2].allow_missing_strategy_inputs = true;
                assert_eq!(
                    super::compute_ideal_orders(&input).unwrap_err(),
                    OrchestratorError::MissingEma { symbol_idx: 2 },
                );
            }
        }

        #[test]
        fn forager_startup_defers_ranking_while_held_and_forced_orders_continue() {
            let mut input = forager_rms_input(&[0.1, 0.2, 0.3, 0.4]);
            input.global.global_bot_params.long.n_positions = 3;
            input.global.global_bot_params.long.total_wallet_exposure_limit_ratio = 3.0;
            input.symbols[0].long.position = Position { size: 1.0, price: 100.0 };
            input.symbols[0].long.mode = Some(TradingMode::Panic);
            input.symbols[1].long.mode = Some(TradingMode::Normal);
            input.forager_ranking_ready.long = false;

            let output = super::compute_ideal_orders(&input).unwrap();
            let selection = &output.diagnostics.forager_selections[0];
            assert_eq!(selection.candidate_count, 2);
            assert_eq!(selection.eligible_count, 0);
            assert_eq!(
                selection.deferral_reason,
                Some(ForagerRankingDeferralReason::StartupRefreshPending),
            );
            assert!(selection.selected_symbol_indices.is_empty());
            assert!(output.orders.iter().all(|order| order.symbol_idx < 2));
            assert!(output.orders.iter().any(|order| order.symbol_idx == 0 && order.qty < 0.0));
            assert!(output.orders.iter().any(|order| order.symbol_idx == 1 && order.qty > 0.0));

            // Startup must not let the first available subset take the slot.
            input.symbols.pop();
            let output = super::compute_ideal_orders(&input).unwrap();
            let selection = &output.diagnostics.forager_selections[0];
            assert!(!selection.ranking_required);
            assert!(selection.deferral_reason.is_some());
            assert!(selection.selected_symbol_indices.is_empty());

            input.forager_ranking_ready.long = true;
            let output = super::compute_ideal_orders(&input).unwrap();
            let selection = &output.diagnostics.forager_selections[0];
            assert_eq!(selection.deferral_reason, None);
            assert_eq!(selection.selected_symbol_indices, [2]);
        }

        #[test]
        fn market_execution_uses_crossing_rules_for_buys_and_sells() {
            let mut global = make_basic_global();
            global.market_orders_allowed = true;
            global.market_order_near_touch_fraction = 0.0;
            let order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let buy = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: 1.0,
                price: 100.0,
                order_type: OrderType::EntryGridNormalLong,
            };
            let sell = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: -1.0,
                price: 100.0,
                order_type: OrderType::CloseGridLong,
            };
            assert!(should_use_market_execution(
                &buy,
                &global,
                &order_book,
                Some(&global.global_bot_params.long),
            ));
            assert!(should_use_market_execution(
                &sell,
                &global,
                &order_book,
                Some(&global.global_bot_params.long),
            ));
            assert_eq!(
                to_executable_order(
                    buy,
                    &global,
                    &order_book,
                    TradingMode::Normal,
                    &global.global_bot_params.long,
                )
                .execution_type,
                ExecutionType::Market
            );
            assert_eq!(
                to_executable_order(
                    sell,
                    &global,
                    &order_book,
                    TradingMode::Normal,
                    &global.global_bot_params.long,
                )
                .execution_type,
                ExecutionType::Market
            );
        }

        #[test]
        fn market_execution_disabled_keeps_non_panic_orders_limit() {
            let global = make_basic_global();
            let order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let order = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: -1.0,
                price: 100.0,
                order_type: OrderType::CloseGridLong,
            };
            assert!(!should_use_market_execution(
                &order,
                &global,
                &order_book,
                Some(&global.global_bot_params.long),
            ));
            assert_eq!(
                to_executable_order(
                    order,
                    &global,
                    &order_book,
                    TradingMode::Normal,
                    &global.global_bot_params.long,
                )
                .execution_type,
                ExecutionType::Limit
            );
        }

        #[test]
        fn close_reducer_selection_keeps_largest_reducer_and_ordinary_close() {
            let order_book = OrderBook {
                bid: 100.0,
                ask: 101.0,
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -0.01,
                    price: 100.9,
                    order_type: OrderType::CloseAutoReduceWelLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -0.81,
                    price: 102.0,
                    order_type: OrderType::CloseUnstuckLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -0.2,
                    price: 101.5,
                    order_type: OrderType::CloseGridLong,
                },
            ];

            prune_competing_close_reducers(&mut closes, PositionSide::Long, &order_book);

            assert_eq!(closes.len(), 2);
            assert!(closes.iter().any(|order| {
                order.order_type == OrderType::CloseUnstuckLong && (order.qty + 0.81).abs() < 1e-12
            }));
            assert!(closes
                .iter()
                .any(|order| order.order_type == OrderType::CloseGridLong));
        }

        #[test]
        fn close_pruning_prefers_reachable_long_reducer_with_equal_size() {
            let order_book = OrderBook {
                bid: 100.0,
                ask: 101.0,
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -0.3,
                    price: 101.1,
                    order_type: OrderType::CloseAutoReduceTwelLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -0.3,
                    price: 100.9,
                    order_type: OrderType::CloseAutoReduceWelLong,
                },
            ];

            prune_competing_close_reducers(&mut closes, PositionSide::Long, &order_book);

            assert_eq!(closes.len(), 1);
            assert_eq!(closes[0].order_type, OrderType::CloseAutoReduceWelLong);
            assert!((closes[0].price - 100.9).abs() < 1e-12);
        }

        #[test]
        fn close_pruning_prefers_reachable_short_reducer_with_equal_size() {
            let order_book = OrderBook {
                bid: 100.0,
                ask: 101.0,
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Short,
                    qty: 0.3,
                    price: 99.9,
                    order_type: OrderType::CloseAutoReduceTwelShort,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Short,
                    qty: 0.3,
                    price: 100.1,
                    order_type: OrderType::CloseAutoReduceWelShort,
                },
            ];

            prune_competing_close_reducers(&mut closes, PositionSide::Short, &order_book);

            assert_eq!(closes.len(), 1);
            assert_eq!(closes[0].order_type, OrderType::CloseAutoReduceWelShort);
            assert!((closes[0].price - 100.1).abs() < 1e-12);
        }

        #[test]
        fn close_pruning_preserves_ordinary_close_ladder() {
            let order_book = OrderBook {
                bid: 100.0,
                ask: 101.0,
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -0.3,
                    price: 102.0,
                    order_type: OrderType::CloseGridLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -0.3,
                    price: 101.1,
                    order_type: OrderType::CloseGridLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -0.3,
                    price: 101.5,
                    order_type: OrderType::CloseGridLong,
                },
            ];

            prune_competing_close_reducers(&mut closes, PositionSide::Long, &order_book);

            assert_eq!(closes.len(), 3);
        }

        #[test]
        fn close_reducer_selection_preserves_ordinary_closes_with_unstuck() {
            let order_book = OrderBook {
                bid: 100.0,
                ask: 101.0,
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -1.95,
                    price: 100.0,
                    order_type: OrderType::CloseUnstuckLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -26.24,
                    price: 100.5,
                    order_type: OrderType::CloseTrailingLong,
                },
            ];

            prune_competing_close_reducers(&mut closes, PositionSide::Long, &order_book);

            assert_eq!(closes.len(), 2);
            assert!(closes
                .iter()
                .any(|order| order.order_type == OrderType::CloseUnstuckLong));
            assert!(closes
                .iter()
                .any(|order| order.order_type == OrderType::CloseTrailingLong));
        }

        #[test]
        fn close_reducer_selection_keeps_panic_exclusive() {
            let order_book = OrderBook {
                bid: 100.0,
                ask: 101.0,
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -10.0,
                    price: 100.0,
                    order_type: OrderType::ClosePanicLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -1.0,
                    price: 101.0,
                    order_type: OrderType::CloseUnstuckLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -2.0,
                    price: 102.0,
                    order_type: OrderType::CloseTrailingLong,
                },
            ];

            prune_competing_close_reducers(&mut closes, PositionSide::Long, &order_book);

            assert_eq!(closes.len(), 1);
            assert_eq!(closes[0].order_type, OrderType::ClosePanicLong);
        }

        #[test]
        fn panic_close_respects_symbol_side_hsl_order_type() {
            let mut global = make_basic_global();
            global.global_bot_params.long.hsl_enabled = false;
            global.global_bot_params.long.hsl_panic_close_order_type = "limit".to_string();
            global.global_bot_params.short.hsl_enabled = true;
            global.global_bot_params.short.hsl_panic_close_order_type = "market".to_string();
            let mut symbol_long = global.global_bot_params.long.clone();
            symbol_long.hsl_enabled = true;
            symbol_long.hsl_panic_close_order_type = "market".to_string();
            let mut symbol_short = global.global_bot_params.short.clone();
            symbol_short.hsl_panic_close_order_type = "limit".to_string();
            let order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let long_order = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: -1.0,
                price: 50.0,
                order_type: OrderType::ClosePanicLong,
            };
            let short_order = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Short,
                qty: 1.0,
                price: 150.0,
                order_type: OrderType::ClosePanicShort,
            };
            assert_eq!(
                to_executable_order(
                    long_order.clone(),
                    &global,
                    &order_book,
                    TradingMode::Normal,
                    &symbol_long,
                )
                .execution_type,
                ExecutionType::Market
            );
            assert_eq!(
                to_executable_order(
                    short_order.clone(),
                    &global,
                    &order_book,
                    TradingMode::Normal,
                    &symbol_short,
                )
                .execution_type,
                ExecutionType::Limit
            );
            global.panic_close_market = true;
            assert_eq!(
                to_executable_order(
                    short_order,
                    &global,
                    &order_book,
                    TradingMode::Normal,
                    &symbol_short,
                )
                .execution_type,
                ExecutionType::Market
            );
        }

        #[test]
        fn next_candle_peek_expands_only_when_next_would_fill() {
            let mut sym = make_basic_symbol(0);
            sym.long.bot_params.entry_grid_threshold_base = 0.01;
            sym.long.bot_params.entry_grid_reentry_qty_multiplier = 1.2;
            sym.long.bot_params.entry_initial_qty_fraction = 0.01;
            sym.long.bot_params.wallet_exposure_limit_ratio = 100.0;
            sym.long.position = Position {
                size: 100.0,
                price: 100.0,
            };
            sym.next_candle = Some(NextCandle {
                limit_order_fill_buffer_fraction: 0.0,
                low: 1e9,
                high: 1e9,
                tradable: true,
            });

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: {
                        let mut pair = BotParamsPair::default();
                        pair.long.total_wallet_exposure_limit_ratio = 1000.0;
                        pair.long.n_positions = 1;
                        pair
                    },
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym.clone()],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            // Typed Rust callers must reject invalid hints too, including non-finite
            // values that JSON cannot represent.
            for buffer in [-0.001, 1.0, 2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut invalid = input.clone();
                invalid.symbols[0]
                    .next_candle
                    .as_mut()
                    .unwrap()
                    .limit_order_fill_buffer_fraction = buffer;
                assert!(matches!(
                    compute_ideal_orders_for_test(&invalid),
                    Err(OrchestratorError::InvalidNextCandle { symbol_idx: 0, .. })
                ));
            }

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let n_entries_no_fill = out
                .orders
                .iter()
                .filter(|o| o.pside == PositionSide::Long && !is_close_order_type(o.order_type))
                .count();
            assert_eq!(n_entries_no_fill, 1);

            let mut sym_fill = sym;
            sym_fill.next_candle = Some(NextCandle {
                limit_order_fill_buffer_fraction: 0.0,
                low: 0.0,
                high: 0.0,
                tradable: true,
            });
            let input_fill = OrchestratorInput {
                symbols: vec![sym_fill],
                ..input
            };
            let out_fill = compute_ideal_orders_for_test(&input_fill).unwrap();
            let n_entries_fill = out_fill
                .orders
                .iter()
                .filter(|o| o.pside == PositionSide::Long && !is_close_order_type(o.order_type))
                .count();
            assert!(n_entries_fill > 1);
        }

        #[test]
        fn adaptive_grid_long_entry_output_regression() {
            let mut sym = make_basic_symbol(0);
            sym.long.bot_params.entry_initial_ema_distance_fraction = -0.01;
            sym.long.bot_params.entry_initial_qty_fraction = 0.1;
            sym.long.bot_params.entry_grid_threshold_base = 0.02;
            sym.long.bot_params.entry_grid_reentry_qty_multiplier = 1.0;
            sym.short.bot_params.total_wallet_exposure_limit_ratio = 0.0;
            sym.short.bot_params.n_positions = 0;

            let mut global = make_basic_global();
            global.global_bot_params.long.total_wallet_exposure_limit_ratio = 1.0;
            global.global_bot_params.long.n_positions = 1;
            global.global_bot_params.short.total_wallet_exposure_limit_ratio = 0.0;
            global.global_bot_params.short.n_positions = 0;

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1000.0,
                balance_raw: 1000.0,
                global,
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let actual: Vec<(PositionSide, f64, f64, OrderType)> = out
                .orders
                .iter()
                .map(|o| (o.pside, o.qty, o.price, o.order_type))
                .collect();
            let expected = vec![
                (
                    PositionSide::Long,
                    1.0,
                    100.0,
                    OrderType::EntryInitialNormalLong,
                ),
                (
                    PositionSide::Long,
                    1.0,
                    98.0,
                    OrderType::EntryGridNormalLong,
                ),
                (
                    PositionSide::Long,
                    2.0,
                    97.0,
                    OrderType::EntryGridNormalLong,
                ),
                (
                    PositionSide::Long,
                    4.0,
                    96.0,
                    OrderType::EntryGridNormalLong,
                ),
                (
                    PositionSide::Long,
                    2.3,
                    95.0,
                    OrderType::EntryGridCroppedLong,
                ),
            ];
            assert_eq!(actual, expected);
        }

        #[test]
        fn adaptive_grid_short_entry_output_regression() {
            let mut sym = make_basic_symbol(0);
            sym.long.bot_params.total_wallet_exposure_limit_ratio = 0.0;
            sym.long.bot_params.n_positions = 0;
            sym.short.bot_params.total_wallet_exposure_limit_ratio = 1.0;
            sym.short.bot_params.n_positions = 1;
            sym.short.bot_params.entry_initial_ema_distance_fraction = 0.01;
            sym.short.bot_params.entry_initial_qty_fraction = 0.1;
            sym.short.bot_params.entry_grid_threshold_base = 0.02;
            sym.short.bot_params.entry_grid_reentry_qty_multiplier = 1.0;

            let mut global = make_basic_global();
            global.global_bot_params.long.total_wallet_exposure_limit_ratio = 0.0;
            global.global_bot_params.long.n_positions = 0;
            global.global_bot_params.short.total_wallet_exposure_limit_ratio = 1.0;
            global.global_bot_params.short.n_positions = 1;

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1000.0,
                balance_raw: 1000.0,
                global,
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let actual: Vec<(PositionSide, f64, f64, OrderType)> = out
                .orders
                .iter()
                .map(|o| (o.pside, o.qty, o.price, o.order_type))
                .collect();
            let expected = vec![
                (
                    PositionSide::Short,
                    -1.0,
                    101.0,
                    OrderType::EntryInitialNormalShort,
                ),
                (
                    PositionSide::Short,
                    -1.0,
                    103.1,
                    OrderType::EntryGridNormalShort,
                ),
                (
                    PositionSide::Short,
                    -2.0,
                    104.1,
                    OrderType::EntryGridNormalShort,
                ),
                (
                    PositionSide::Short,
                    -4.0,
                    105.2,
                    OrderType::EntryGridNormalShort,
                ),
                (
                    PositionSide::Short,
                    -1.5,
                    106.3,
                    OrderType::EntryGridCroppedShort,
                ),
            ];
            assert_eq!(actual, expected);
        }

        #[test]
        fn live_peek_hints_keep_flat_entries_next_only_until_position_exists() {
            let mut sym = make_basic_symbol(0);
            sym.long.bot_params.entry_grid_threshold_base = 0.01;
            sym.long.bot_params.entry_grid_reentry_qty_multiplier = 1.2;
            sym.long.bot_params.entry_initial_qty_fraction = 0.01;
            sym.long.bot_params.wallet_exposure_limit_ratio = 100.0;

            let mut global = make_basic_global();
            global.global_bot_params.long.total_wallet_exposure_limit_ratio = 1000.0;
            global.global_bot_params.long.n_positions = 1;

            let input_flat = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                global: global.clone(),
                symbols: vec![sym.clone()],
                peek_hints: Some(EntryPeekHints::default()),
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
                timestamp_ms: 0,
            };
            let out_flat = compute_ideal_orders_for_test(&input_flat).unwrap();
            let n_entries_flat = out_flat
                .orders
                .iter()
                .filter(|o| o.pside == PositionSide::Long && !is_close_order_type(o.order_type))
                .count();
            assert_eq!(n_entries_flat, 1);

            sym.long.position = Position {
                size: 100.0,
                price: 100.0,
            };
            let input_positioned = OrchestratorInput {
                symbols: vec![sym],
                peek_hints: Some(EntryPeekHints {
                    expand_grid_long: HashSet::from([0]),
                    expand_close_long: HashSet::from([0]),
                    ..Default::default()
                }),
                ..input_flat
            };
            let out_positioned = compute_ideal_orders_for_test(&input_positioned).unwrap();
            let n_entries_positioned = out_positioned
                .orders
                .iter()
                .filter(|o| o.pside == PositionSide::Long && !is_close_order_type(o.order_type))
                .count();
            assert!(n_entries_positioned > 1);
        }

        #[test]
        fn non_tradable_forced_normal_flat_symbol_does_not_require_emas() {
            let mut sym = make_basic_symbol(0);
            sym.tradable = false;
            sym.emas = EmaBundle::default();
            sym.long.mode = Some(TradingMode::Normal);
            sym.long.position = Position::default();
            sym.long.bot_params.n_positions = 1;
            sym.long.bot_params.total_wallet_exposure_limit_ratio = 1.0;
            sym.long.bot_params.wallet_exposure_limit_ratio = 1.0;
            sym.long.bot_params.entry_initial_qty_fraction = 1.0;

            let mut global = make_basic_global();
            global.global_bot_params.long.n_positions = 1;
            global.global_bot_params.long.total_wallet_exposure_limit_ratio = 1.0;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                global,
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
                timestamp_ms: 0,
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            assert!(out.orders.is_empty());
            assert_eq!(out.diagnostics.symbol_states.len(), 1);
            assert!(!out.diagnostics.symbol_states[0].long.active);
            assert!(!out.diagnostics.symbol_states[0].long.allow_initial);
        }

        #[test]
        fn canonical_sort_close_before_entry_on_ties() {
            let ob = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let close = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: -1.0,
                price: 100.0,
                order_type: OrderType::CloseGridLong,
            };
            let entry = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: 1.0,
                price: 100.0,
                order_type: OrderType::EntryGridNormalLong,
            };
            let kc = canonical_sort_key(&close, &ob);
            let ke = canonical_sort_key(&entry, &ob);
            assert!(kc.3 < ke.3);
        }

        #[test]
        fn graceful_stop_blocks_only_initial_entries() {
            let mut sym = make_basic_symbol(0);
            sym.long.mode = Some(TradingMode::GracefulStop);
            sym.long.position = Position {
                size: 0.0,
                price: 0.0,
            };

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let out = compute_ideal_orders_for_test(&input).unwrap();
            // With no position and GracefulStop, we should not emit any entries.
            assert!(out.orders.iter().all(|o| is_close_order_type(o.order_type)));
        }

        #[test]
        fn age_admission_is_directional_before_one_way_and_forced_selection() {
            const DAY: u64 = 86_400_000;
            for hedge_mode in [false, true] {
                for forced in [false, true] {
                    for young_side in [PositionSide::Long, PositionSide::Short] {
                        let mut sym = make_basic_symbol(0);
                        sym.inception_timestamp_ms = Some(DAY);
                        sym.long.minimum_coin_age_days = if young_side == PositionSide::Long {
                            7.0
                        } else {
                            60.0
                        };
                        sym.short.minimum_coin_age_days = if young_side == PositionSide::Short {
                            7.0
                        } else {
                            60.0
                        };
                        if forced {
                            sym.long.mode = Some(TradingMode::Normal);
                            sym.short.mode = Some(TradingMode::Normal);
                        }
                        let mut pair = BotParamsPair::default();
                        pair.long = sym.long.bot_params.clone();
                        pair.short = sym.short.bot_params.clone();
                        let input = OrchestratorInput {
                            balance: 1000.0,
                            balance_raw: 1000.0,
                            timestamp_ms: 11 * DAY,
                            global: OrchestratorGlobal {
                                side_activation: crate::types::SideActivation::uniform(true),
                                forager_score_hysteresis:
                                    crate::types::ForagerScoreHysteresis::uniform(0.0),
                                filter_by_min_effective_cost:
                                    crate::types::MinimumCostFilter::uniform(false),
                                market_orders_allowed: false,
                                market_order_near_touch_fraction: 0.001,
                                market_order_slippage_fraction: 0.0,
                                panic_close_market: false,
                                auto_unstuck_allowed: Some(true),
                                unstuck_allowance_long: 0.0,
                                unstuck_allowance_short: 0.0,
                                loss_gate_enabled: false,
                                loss_gate_max_drawdown_fraction: None,
                                realized_pnl_drawdown: 0.0,
                                limit_orders_post_only: false,
                                sort_global: true,
                                global_bot_params: pair,
                                hedge_mode,
                                strategy_kind: StrategyKind::TrailingMartingale,
                            },
                            symbols: vec![sym],
                            peek_hints: None,
                            partial_fills: Vec::new(),
                            forager_hysteresis: None,
                            forager_ranking_ready: Default::default(),
                        };
                        let out = compute_ideal_orders_for_test(&input).unwrap();
                        let entries: Vec<_> = out
                            .orders
                            .iter()
                            .filter(|o| !is_close_order_type(o.order_type))
                            .collect();
                        assert!(
                            !entries.is_empty(),
                            "eligible side must receive initial orders"
                        );
                        assert!(entries.iter().all(|o| o.pside == young_side));
                    }
                }
            }
        }

        #[test]
        fn unknown_age_never_blocks_held_side_dca_or_closes() {
            let mut sym = make_basic_symbol(0);
            sym.long.minimum_coin_age_days = 60.0;
            sym.short.minimum_coin_age_days = 60.0;
            sym.long.position = Position {
                size: 1.0,
                price: 100.0,
            };
            // Age is not a mode transition; normal held DCA and protective close construction remain available.
            assert!(symbol_side_eligible(&sym, PositionSide::Long, 123_000));
            assert!(!symbol_side_eligible(&sym, PositionSide::Short, 123_000));
            sym.long.mode = Some(TradingMode::GracefulStop);
            assert!(should_generate_entries(
                effective_mode(sym.long.mode, true),
                true,
                false
            ));
            assert!(symbol_side_eligible(&sym, PositionSide::Long, 123_000));
        }

        #[test]
        fn one_way_blocks_disabled_long_allows_short_initials() {
            let sym = make_basic_symbol(0);

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 0.0;
            global_bp.long.n_positions = 1;
            global_bp.short.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.short.n_positions = 1;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: false,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let has_long_entries = out
                .orders
                .iter()
                .any(|o| o.pside == PositionSide::Long && !is_close_order_type(o.order_type));
            let has_short_entries = out
                .orders
                .iter()
                .any(|o| o.pside == PositionSide::Short && !is_close_order_type(o.order_type));
            assert!(!has_long_entries);
            assert!(has_short_entries);
        }

        #[test]
        fn one_way_blocks_disabled_short_allows_long_initials() {
            let sym = make_basic_symbol(0);

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;
            global_bp.short.total_wallet_exposure_limit_ratio = 0.0;
            global_bp.short.n_positions = 1;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: false,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let has_long_entries = out
                .orders
                .iter()
                .any(|o| o.pside == PositionSide::Long && !is_close_order_type(o.order_type));
            let has_short_entries = out
                .orders
                .iter()
                .any(|o| o.pside == PositionSide::Short && !is_close_order_type(o.order_type));
            assert!(has_long_entries);
            assert!(!has_short_entries);
        }

        #[test]
        fn one_way_short_forager_skips_coin_already_held_long() {
            let mut sym0 = make_basic_symbol(0);
            let mut sym1 = make_basic_symbol(1);

            sym0.long.position = Position {
                size: 1.0,
                price: 100.0,
            };
            sym0.emas.m1.volume = vec![(10.0, 10.0)];
            sym0.emas.m1.log_range = vec![(10.0, 10.0)];
            sym1.emas.m1.volume = vec![(10.0, 5.0)];
            sym1.emas.m1.log_range = vec![(10.0, 5.0)];

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 0.0;
            global_bp.long.n_positions = 1;
            global_bp.short.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.short.n_positions = 1;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: false,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0, sym1],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let short_entry_symbol_idxs: Vec<usize> = out
                .orders
                .iter()
                .filter(|o| o.pside == PositionSide::Short && !is_close_order_type(o.order_type))
                .map(|o| o.symbol_idx)
                .collect();
            assert_eq!(short_entry_symbol_idxs, vec![1]);
        }

        #[test]
        fn one_way_long_forager_skips_coin_already_held_short() {
            let mut sym0 = make_basic_symbol(0);
            let mut sym1 = make_basic_symbol(1);

            sym0.short.position = Position {
                size: -1.0,
                price: 100.0,
            };
            sym0.emas.m1.volume = vec![(10.0, 10.0)];
            sym0.emas.m1.log_range = vec![(10.0, 10.0)];
            sym1.emas.m1.volume = vec![(10.0, 5.0)];
            sym1.emas.m1.log_range = vec![(10.0, 5.0)];

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;
            global_bp.short.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.short.n_positions = 1;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: false,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0, sym1],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let long_entry_symbol_idxs: Vec<usize> = out
                .orders
                .iter()
                .filter(|o| o.pside == PositionSide::Long && !is_close_order_type(o.order_type))
                .map(|o| o.symbol_idx)
                .collect();
            assert_eq!(long_entry_symbol_idxs, vec![1]);
        }

        #[test]
        fn forager_readiness_invalid_candidate_is_skipped_instead_of_panicking() {
            let mut sym0 = make_basic_symbol(0);
            let mut sym1 = make_basic_symbol(1);

            sym0.emas.m1.close = vec![(10.0, 0.0), (14.142135623730951, 0.0), (20.0, 0.0)];
            sym0.emas.m1.volume = vec![(10.0, 10.0)];
            sym0.emas.m1.log_range = vec![(10.0, 1.0)];

            sym1.emas.m1.close = vec![(10.0, 100.0), (14.142135623730951, 100.0), (20.0, 100.0)];
            sym1.emas.m1.volume = vec![(10.0, 9.0)];
            sym1.emas.m1.log_range = vec![(10.0, 1.0)];

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;
            global_bp.long.forager_score_weights.ema_readiness = 1.0;
            global_bp.long.forager_score_weights.volume = 0.0;
            global_bp.long.forager_score_weights.log_range = 0.0;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0, sym1],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let long_entry_symbol_idxs: Vec<usize> = out
                .orders
                .iter()
                .filter(|o| o.pside == PositionSide::Long && !is_close_order_type(o.order_type))
                .map(|o| o.symbol_idx)
                .collect();
            assert_eq!(long_entry_symbol_idxs, vec![1]);
        }

        #[test]
        fn zero_forager_weights_fall_back_to_ema_readiness_ranking() {
            let sym0 = make_basic_symbol(0);
            let mut sym1 = make_basic_symbol(1);

            sym1.emas.m1.close = vec![(10.0, 90.0), (14.142135623730951, 90.0), (20.0, 90.0)];

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;
            global_bp.long.forager_score_weights.volume = 0.0;
            global_bp.long.forager_score_weights.ema_readiness = 0.0;
            global_bp.long.forager_score_weights.log_range = 0.0;

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1000.0,
                balance_raw: 1000.0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0, sym1],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let long_entry_symbol_idxs: Vec<usize> = out
                .orders
                .iter()
                .filter(|o| o.pside == PositionSide::Long && !is_close_order_type(o.order_type))
                .map(|o| o.symbol_idx)
                .collect();
            assert_eq!(long_entry_symbol_idxs, vec![0]);
        }

        #[test]
        fn non_contiguous_symbol_idx_is_rejected() {
            let sym0 = make_basic_symbol(0);
            let mut sym1 = make_basic_symbol(0);
            sym1.order_book = OrderBook {
                bid: 101.0,
                ask: 101.0,
            };

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;
            global_bp.short.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.short.n_positions = 1;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0, sym1],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let err = compute_ideal_orders_for_test(&input).unwrap_err();
            assert_eq!(
                err,
                OrchestratorError::NonContiguousSymbolIdx {
                    pos: 1,
                    symbol_idx: 0
                }
            );
        }

        #[test]
        fn trim_closes_prefers_keeping_closer_orders_long() {
            let ob = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let exchange = ExchangeParams {
                qty_step: 0.1,
                price_step: 0.1,
                min_qty: 0.0,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -1.0,
                    price: 101.0,
                    order_type: OrderType::CloseGridLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -1.0,
                    price: 100.5,
                    order_type: OrderType::CloseGridLong,
                },
            ];
            trim_closes_to_position(
                PositionSide::Long,
                &mut closes,
                1.5,
                &ob,
                &exchange,
                None,
                None,
            );
            let total: f64 = closes.iter().map(|o| o.qty.abs()).sum();
            assert!(total <= 1.5 + 1e-9);
            assert_eq!(closes.len(), 2);
            // The furthest close (101.0) should be trimmed first.
            let trimmed = closes
                .iter()
                .find(|o| (o.price - 101.0).abs() < 1e-9)
                .unwrap();
            assert!(
                (trimmed.qty + 0.5).abs() < 1e-9,
                "expected -0.5, got {}",
                trimmed.qty
            );
        }

        #[test]
        fn trim_closes_caps_tiny_aggregate_without_absolute_slack() {
            let ob = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let exchange = ExchangeParams {
                qty_step: 1e-12,
                price_step: 0.1,
                min_qty: 1e-12,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -1e-12,
                    price: 101.0,
                    order_type: OrderType::CloseGridLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -1e-12,
                    price: 102.0,
                    order_type: OrderType::CloseGridLong,
                },
            ];

            trim_closes_to_position(
                PositionSide::Long,
                &mut closes,
                1.1e-12,
                &ob,
                &exchange,
                None,
                None,
            );

            let total: f64 = closes.iter().map(|order| order.qty.abs()).sum();
            assert!(total <= 1.1e-12);
            assert_eq!(closes.len(), 1);
        }

        #[test]
        fn trim_closes_reserves_protective_reducer_before_ordinary_close() {
            let ob = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let exchange = ExchangeParams {
                qty_step: 0.1,
                price_step: 0.1,
                min_qty: 0.0,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -1.0,
                    price: 100.5,
                    order_type: OrderType::CloseTrailingLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -1.0,
                    price: 102.0,
                    order_type: OrderType::CloseUnstuckLong,
                },
            ];

            trim_closes_to_position(
                PositionSide::Long,
                &mut closes,
                1.5,
                &ob,
                &exchange,
                None,
                None,
            );

            let reducer = closes
                .iter()
                .find(|order| order.order_type == OrderType::CloseUnstuckLong)
                .unwrap();
            let ordinary = closes
                .iter()
                .find(|order| order.order_type == OrderType::CloseTrailingLong)
                .unwrap();
            assert!((reducer.qty + 1.0).abs() < 1e-9);
            assert!((ordinary.qty + 0.5).abs() < 1e-9);
            assert!((closes.iter().map(|order| order.qty.abs()).sum::<f64>() - 1.5).abs() < 1e-9);
        }

        #[test]
        fn forager_uses_explicit_completed_candle_metrics() {
            let mut sym0 = make_basic_symbol(0);
            let mut sym1 = make_basic_symbol(1);
            // Strategy maps may contain projected open-tail values.
            sym0.emas.m1.log_range = vec![(10.0, 100.0)];
            sym1.emas.m1.log_range = vec![(10.0, 1.0)];
            // Ranking must instead use completed-candle-only values.
            sym0.forager_m1 = Some(EmaTimeframeBundle {
                log_range: vec![(10.0, 1.0)],
                volume: vec![(10.0, 1.0)],
                ..Default::default()
            });
            sym1.forager_m1 = Some(EmaTimeframeBundle {
                log_range: vec![(10.0, 10.0)],
                volume: vec![(10.0, 1.0)],
                ..Default::default()
            });

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1000.0;
            global_bp.long.n_positions = 1;
            global_bp.long.forager_score_weights.volume = 0.0;
            global_bp.long.forager_score_weights.ema_readiness = 0.0;
            global_bp.long.forager_score_weights.log_range = 1.0;
            global_bp.short.total_wallet_exposure_limit_ratio = 0.0;
            global_bp.short.n_positions = 0;

            let input = OrchestratorInput {
                balance: 1_000_000.0,
                balance_raw: 1_000_000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0, sym1],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let selection = out
                .diagnostics
                .forager_selections
                .iter()
                .find(|selection| selection.pside == PositionSide::Long)
                .unwrap();
            assert_eq!(selection.selected_symbol_indices, vec![1]);
        }

        #[test]
        fn slot_accounting_blocks_extra_initial_entries() {
            // Regression: only allow opening initial positions on empty slots.
            // If `n_positions=4` and we already have 2 positions, we must allow at most 2
            // additional initial-entry coins, even if selection would pick 4 candidates.
            let mut syms: Vec<SymbolInput> = (0..6).map(make_basic_symbol).collect();

            // Existing long positions occupy slots.
            syms[0].long.position = Position {
                size: 1.0,
                price: 100.0,
            };
            syms[1].long.position = Position {
                size: 1.0,
                price: 100.0,
            };

            // Make non-position coins appear more volatile so selection prefers them.
            for idx in 0..6 {
                let v = if idx >= 2 { 10.0 } else { 1.0 };
                syms[idx].emas.m1.log_range.clear();
                syms[idx].emas.m1.log_range.push((10.0_f64, v));
            }

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1000.0;
            global_bp.long.n_positions = 4;
            global_bp.long.forager_volume_ema_span_minutes = 10.0;
            global_bp.long.forager_log_range_ema_span_minutes = 10.0;
            // disable short for this test
            global_bp.short.total_wallet_exposure_limit_ratio = 0.0;
            global_bp.short.n_positions = 0;

            let input = OrchestratorInput {
                balance: 1_000_000.0,
                balance_raw: 1_000_000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: syms,
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let mut entry_syms: HashSet<usize> = HashSet::new();
            for o in out.orders {
                if o.pside == PositionSide::Long && o.qty > 0.0 && o.symbol_idx >= 2 {
                    entry_syms.insert(o.symbol_idx);
                }
            }
            assert_eq!(entry_syms.len(), 2, "should only fill remaining 2 slots");
            assert!(entry_syms.contains(&2));
            assert!(entry_syms.contains(&3));
        }

        #[test]
        fn side_zero_wel_excludes_only_that_side_from_active_slots() {
            let mut syms: Vec<SymbolInput> = (0..4).map(make_basic_symbol).collect();
            syms[3].long.bot_params.wallet_exposure_limit_ratio = 0.0;

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1000.0;
            global_bp.long.n_positions = 4;
            global_bp.long.forager_volume_ema_span_minutes = 10.0;
            global_bp.long.forager_log_range_ema_span_minutes = 10.0;
            global_bp.short.total_wallet_exposure_limit_ratio = 1000.0;
            global_bp.short.n_positions = 4;
            global_bp.short.forager_volume_ema_span_minutes = 10.0;
            global_bp.short.forager_log_range_ema_span_minutes = 10.0;

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1_000_000.0,
                balance_raw: 1_000_000.0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: syms,
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            let long_active = out
                .diagnostics
                .symbol_states
                .iter()
                .filter(|state| state.long.active)
                .count();
            let short_active = out
                .diagnostics
                .symbol_states
                .iter()
                .filter(|state| state.short.active)
                .count();

            assert_eq!(long_active, 3);
            assert_eq!(short_active, 4);
            assert!(!out.diagnostics.symbol_states[3].long.active);
            assert!(out.diagnostics.symbol_states[3].short.active);
        }

        #[test]
        fn twel_gating_removes_furthest_entry_first() {
            let balance = 1000.0;
            let total_wel = 0.015; // $15
            let ob = OrderBook {
                bid: 20.0,
                ask: 20.0,
            };
            let exchange = ExchangeParams {
                qty_step: 0.1,
                price_step: 0.1,
                min_qty: 0.0,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let mut sym = make_basic_symbol(0);
            sym.order_book = ob;
            sym.exchange = exchange;
            let symbols = vec![sym];

            let positions: Vec<GateEntriesPosition> = Vec::new();
            let mut entries = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: 1.0,
                    price: 10.0, // further from fill
                    order_type: OrderType::EntryGridNormalLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: 1.0,
                    price: 20.0, // closest to fill
                    order_type: OrderType::EntryGridNormalLong,
                },
            ];

            let mut current_positions: Vec<Option<(f64, f64, f64)>> = Vec::new();
            let mut scratch: Vec<Option<(f64, f64, f64, f64)>> = Vec::new();
            let mut keep: Vec<u8> = Vec::new();
            let mut qty_by_order_idx: Vec<f64> = Vec::new();
            let mut out: Vec<IdealOrder> = Vec::new();
            gate_entries_by_twel_deterministic(
                PositionSide::Long,
                balance,
                total_wel,
                &make_basic_global(),
                &positions,
                &mut entries,
                &symbols,
                &mut current_positions,
                &mut scratch,
                &mut keep,
                &mut qty_by_order_idx,
                &mut out,
            );

            assert_eq!(entries.len(), 1);
            assert!((entries[0].price - 20.0).abs() < 1e-9);
            // $15 / $20 = 0.75, rounded down to qty_step 0.1 => 0.7
            assert!(
                (entries[0].qty - 0.7).abs() < 1e-9,
                "qty {}",
                entries[0].qty
            );
        }

        #[test]
        fn twel_gating_equal_distance_retains_higher_symbol_first() {
            let balance = 1000.0;
            let total_wel = 0.0105; // $10.50: room for one $10 entry, not two
            let exchange = ExchangeParams {
                qty_step: 0.1,
                price_step: 0.1,
                min_qty: 0.0,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let symbols = (0..2)
                .map(|idx| {
                    let mut symbol = make_basic_symbol(idx);
                    symbol.order_book = OrderBook {
                        bid: 20.0,
                        ask: 20.0,
                    };
                    symbol.exchange = exchange.clone();
                    symbol
                })
                .collect::<Vec<_>>();
            let positions: Vec<GateEntriesPosition> = Vec::new();
            let mut entries = (0..2)
                .map(|symbol_idx| IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx,
                    pside: PositionSide::Long,
                    qty: 1.0,
                    price: 10.0,
                    order_type: OrderType::EntryGridNormalLong,
                })
                .collect::<Vec<_>>();
            let mut current_positions = Vec::new();
            let mut scratch = Vec::new();
            let mut keep = Vec::new();
            let mut qty_by_order_idx = Vec::new();
            let mut out = Vec::new();

            gate_entries_by_twel_deterministic(
                PositionSide::Long,
                balance,
                total_wel,
                &make_basic_global(),
                &positions,
                &mut entries,
                &symbols,
                &mut current_positions,
                &mut scratch,
                &mut keep,
                &mut qty_by_order_idx,
                &mut out,
            );

            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].symbol_idx, 1);
            assert!((entries[0].qty - 1.0).abs() < 1e-12);
        }

        #[test]
        fn twel_gating_prices_promoted_market_long_entries_at_executable_ask() {
            let balance = 100.0;
            let total_wel = 0.995;
            let mut sym = make_basic_symbol(0);
            sym.order_book = OrderBook {
                bid: 100.0,
                ask: 101.0,
            };
            sym.exchange = ExchangeParams {
                qty_step: 0.01,
                price_step: 0.01,
                min_qty: 0.0,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let symbols = vec![sym];
            let positions: Vec<GateEntriesPosition> = Vec::new();
            let mut entries = vec![IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: 0.99,
                price: 100.0,
                order_type: OrderType::EntryGridNormalLong,
            }];
            let mut global = make_basic_global();
            global.market_orders_allowed = true;
            global.market_order_near_touch_fraction = 0.01;
            let mut current_positions = Vec::new();
            let mut scratch = Vec::new();
            let mut keep = Vec::new();
            let mut qty_by_order_idx = Vec::new();
            let mut out = Vec::new();

            gate_entries_by_twel_deterministic(
                PositionSide::Long,
                balance,
                total_wel,
                &global,
                &positions,
                &mut entries,
                &symbols,
                &mut current_positions,
                &mut scratch,
                &mut keep,
                &mut qty_by_order_idx,
                &mut out,
            );

            assert_eq!(entries.len(), 1);
            assert!((entries[0].qty - 0.98).abs() < 1e-9);
            assert!(entries[0].qty * symbols[0].order_book.ask / balance < total_wel);
        }

        #[test]
        fn twel_gating_final_dust_guard_uses_promoted_market_long_ask() {
            let balance = 100.0;
            let total_wel = 1.001;
            let mut sym = make_basic_symbol(0);
            sym.order_book = OrderBook {
                bid: 99.95,
                ask: 100.05,
            };
            sym.exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.0,
                min_cost: 100.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let symbols = vec![sym];
            let positions: Vec<GateEntriesPosition> = Vec::new();
            let mut entries = vec![IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: 2.0,
                price: 99.95,
                order_type: OrderType::EntryGridNormalLong,
            }];
            let mut global = make_basic_global();
            global.market_orders_allowed = true;
            global.market_order_near_touch_fraction = 0.001;
            let mut current_positions = Vec::new();
            let mut scratch = Vec::new();
            let mut keep = Vec::new();
            let mut qty_by_order_idx = Vec::new();
            let mut out = Vec::new();

            gate_entries_by_twel_deterministic(
                PositionSide::Long,
                balance,
                total_wel,
                &global,
                &positions,
                &mut entries,
                &symbols,
                &mut current_positions,
                &mut scratch,
                &mut keep,
                &mut qty_by_order_idx,
                &mut out,
            );

            assert_eq!(entries.len(), 1);
            assert!((entries[0].qty - 1.0).abs() < 1e-12);
            assert!(entries[0].qty * symbols[0].order_book.ask / balance < total_wel);
        }

        #[test]
        fn twel_entry_gate_matches_reference_helper_on_core_scenarios() {
            let balance = 1000.0;

            let mut sym = make_basic_symbol(0);
            sym.order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            sym.exchange = ExchangeParams {
                qty_step: 0.01,
                price_step: 0.01,
                min_qty: 0.0,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let symbols = vec![sym.clone()];

            let positions = vec![GateEntriesPosition {
                idx: 0,
                position_size: 1.0,
                position_price: 100.0,
                c_mult: 1.0,
            }];
            let entries = vec![IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: 150.0,
                price: 100.0,
                order_type: OrderType::EntryGridNormalLong,
            }];
            assert_twel_gate_matches_reference(
                PositionSide::Long,
                balance,
                1.0,
                &positions,
                &entries,
                &symbols,
            );

            let mut far_first_sym = make_basic_symbol(0);
            far_first_sym.order_book = OrderBook {
                bid: 20.0,
                ask: 20.0,
            };
            far_first_sym.exchange = ExchangeParams {
                qty_step: 0.1,
                price_step: 0.1,
                min_qty: 0.0,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let far_first_symbols = vec![far_first_sym];
            let far_first_entries = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: 1.0,
                    price: 10.0,
                    order_type: OrderType::EntryGridNormalLong,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: 1.0,
                    price: 20.0,
                    order_type: OrderType::EntryGridNormalLong,
                },
            ];
            assert_twel_gate_matches_reference(
                PositionSide::Long,
                balance,
                0.015,
                &[],
                &far_first_entries,
                &far_first_symbols,
            );

            let short_positions = vec![GateEntriesPosition {
                idx: 0,
                position_size: -1.0,
                position_price: 100.0,
                c_mult: 1.0,
            }];
            let short_entries = vec![IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Short,
                qty: -150.0,
                price: 100.0,
                order_type: OrderType::EntryGridNormalShort,
            }];
            assert_twel_gate_matches_reference(
                PositionSide::Short,
                balance,
                1.0,
                &short_positions,
                &short_entries,
                &symbols,
            );
        }

        #[test]
        fn twel_gating_drops_dust_partial_entry() {
            // One large entry would exceed TWEL; partial re-add would land below effective min qty,
            // and must therefore be dropped (no dust orders).
            let symbol_idx = 0usize;
            let balance = 1000.0;
            let total_wel = 0.1; // allow only qty < 1.0 at price 100

            let ob = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let exchange = ExchangeParams {
                qty_step: 1.0,
                price_step: 0.1,
                min_qty: 10.0,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let mut sym = make_basic_symbol(symbol_idx);
            sym.order_book = ob;
            sym.exchange = exchange;
            let symbols = vec![sym];

            let positions: Vec<GateEntriesPosition> = Vec::new();
            let mut entries = vec![IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx,
                pside: PositionSide::Long,
                qty: 100.0,
                price: 100.0,
                order_type: OrderType::EntryTrailingNormalLong,
            }];

            let mut current_positions: Vec<Option<(f64, f64, f64)>> = Vec::new();
            let mut scratch: Vec<Option<(f64, f64, f64, f64)>> = Vec::new();
            let mut keep: Vec<u8> = Vec::new();
            let mut qty_by_order_idx: Vec<f64> = Vec::new();
            let mut out: Vec<IdealOrder> = Vec::new();
            gate_entries_by_twel_deterministic(
                PositionSide::Long,
                balance,
                total_wel,
                &make_basic_global(),
                &positions,
                &mut entries,
                &symbols,
                &mut current_positions,
                &mut scratch,
                &mut keep,
                &mut qty_by_order_idx,
                &mut out,
            );

            assert!(entries.is_empty(), "expected dust entry to be dropped");
        }

        #[test]
        fn post_twel_short_market_entry_must_retain_executable_bid_minimum() {
            let mut symbol = make_basic_symbol(0);
            symbol.order_book = OrderBook {
                bid: 99.95,
                ask: 100.05,
            };
            symbol.exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.0,
                min_cost: 100.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let global = OrchestratorGlobal {
                side_activation: crate::types::SideActivation::uniform(true),
                forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                market_orders_allowed: true,
                market_order_near_touch_fraction: 0.001,
                market_order_slippage_fraction: 0.0,
                panic_close_market: false,
                auto_unstuck_allowed: Some(true),
                unstuck_allowance_long: 0.0,
                unstuck_allowance_short: 0.0,
                loss_gate_enabled: false,
                loss_gate_max_drawdown_fraction: None,
                realized_pnl_drawdown: 0.0,
                limit_orders_post_only: false,
                sort_global: true,
                global_bot_params: BotParamsPair::default(),
                hedge_mode: true,
                strategy_kind: StrategyKind::TrailingMartingale,
            };
            let symbols = vec![symbol];
            let make_entry = |qty| IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Short,
                qty,
                price: 100.05,
                order_type: OrderType::EntryTrailingNormalShort,
            };

            let mut below_minimum = vec![make_entry(-1.0)];
            retain_short_market_entries_at_executable_minimum(
                &mut below_minimum,
                &global,
                &symbols,
            );
            assert!(below_minimum.is_empty());

            let mut at_minimum = vec![make_entry(-1.001)];
            retain_short_market_entries_at_executable_minimum(&mut at_minimum, &global, &symbols);
            assert_eq!(at_minimum.len(), 1);
        }

        #[test]
        fn closes_respect_effective_min_qty_except_tiny_position() {
            let ob = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let exchange = ExchangeParams {
                qty_step: 1.0,
                price_step: 0.1,
                min_qty: 10.0,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };

            // pos larger than effective min => drop dust close
            let mut closes = vec![IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: -1.0,
                price: 101.0,
                order_type: OrderType::CloseGridLong,
            }];
            trim_closes_to_position(
                PositionSide::Long,
                &mut closes,
                100.0,
                &ob,
                &exchange,
                None,
                None,
            );
            assert!(closes.is_empty());

            // pos smaller than effective min => allow full close of tiny pos
            let mut closes = vec![IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: -1.0,
                price: 101.0,
                order_type: OrderType::CloseGridLong,
            }];
            trim_closes_to_position(
                PositionSide::Long,
                &mut closes,
                5.0,
                &ob,
                &exchange,
                None,
                None,
            );
            assert_eq!(closes.len(), 1);
            assert!((closes[0].qty + 5.0).abs() < 1e-9);
        }

        #[test]
        fn close_minimum_uses_emitted_limit_price_and_preserves_exact_position() {
            let ob = OrderBook {
                bid: 1.50,
                ask: 1.51,
            };
            let exchange = ExchangeParams {
                qty_step: 0.03,
                price_step: 0.01,
                min_qty: 0.0,
                min_cost: 1.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let mut closes = vec![IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Short,
                qty: 0.99,
                price: 0.99,
                order_type: OrderType::CloseGridShort,
            }];

            trim_closes_to_position(
                PositionSide::Short,
                &mut closes,
                -1.0,
                &ob,
                &exchange,
                None,
                None,
            );

            assert_eq!(closes.len(), 1);
            assert!((closes[0].qty - 1.0).abs() < 1e-12);
            assert!((closes[0].price - 0.99).abs() < 1e-12);
        }

        #[test]
        fn close_finalization_preserves_countable_minimum_remainders() {
            let ob = OrderBook { bid: 1.0, ask: 1.0 };
            let exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.009,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            for pside in [PositionSide::Long, PositionSide::Short] {
                let sign = if pside == PositionSide::Long {
                    -1.0
                } else {
                    1.0
                };
                for (position, expected_total) in [(32768.0, 32767.991), (32767.999, 32767.999)] {
                    // Finalization must preserve the valid remainder even when
                    // it is computed after summing a multi-order close wave.
                    let mut closes: Vec<IdealOrder> = [16000.0, 16767.991]
                        .iter()
                        .map(|qty| IdealOrder {
                            resting_slice: None,
                            passive_only: false,
                            symbol_idx: 0,
                            pside,
                            qty: sign * qty,
                            price: 1.0,
                            order_type: if pside == PositionSide::Long {
                                OrderType::CloseGridLong
                            } else {
                                OrderType::CloseGridShort
                            },
                        })
                        .collect();
                    trim_closes_to_position(
                        pside,
                        &mut closes,
                        -sign * position,
                        &ob,
                        &exchange,
                        None,
                        None,
                    );
                    assert_eq!(closes.len(), 2);
                    let total = closes.iter().map(|order| order.qty.abs()).sum::<f64>();
                    assert!((total - expected_total).abs() < exchange.qty_step * 1e-6);
                }
            }
        }

        #[test]
        fn close_finalization_absorbs_real_dust_below_fixed_epsilon() {
            let ob = OrderBook { bid: 1.0, ask: 1.0 };
            let position = 8192.0_f64;
            let clip = f64::from_bits(position.to_bits() - 1);
            for pside in [PositionSide::Long, PositionSide::Short] {
                let sign = if pside == PositionSide::Long {
                    -1.0
                } else {
                    1.0
                };
                for (min_qty, expected) in [(1e-12, clip), (2e-12, position)] {
                    let exchange = ExchangeParams {
                        qty_step: 1e-12,
                        price_step: 0.01,
                        min_qty,
                        min_cost: 0.0,
                        c_mult: 1.0,
                        ..Default::default()
                    };
                    let mut closes = vec![IdealOrder {
                        resting_slice: None,
                        passive_only: false,
                        symbol_idx: 0,
                        pside,
                        qty: sign * clip,
                        price: 1.0,
                        order_type: if pside == PositionSide::Long {
                            OrderType::CloseGridLong
                        } else {
                            OrderType::CloseGridShort
                        },
                    }];
                    trim_closes_to_position(
                        pside,
                        &mut closes,
                        -sign * position,
                        &ob,
                        &exchange,
                        None,
                        None,
                    );
                    assert_eq!(closes.len(), 1);
                    assert_eq!(closes[0].qty, sign * expected);
                }
            }
        }

        #[test]
        fn close_finalization_sums_per_leg_counts_before_accepting_minimum() {
            let ob = OrderBook { bid: 1.0, ask: 1.0 };
            let mut exchange = ExchangeParams {
                qty_step: 1e-8,
                price_step: 0.01,
                min_qty: 3e-8,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let total_steps = 3_848_506_900_388_679_u64;
            for minimum_steps in [3_u64, 100] {
                exchange.min_qty = minimum_steps as f64 * exchange.qty_step;
                for (case_index, quantities) in [
                    [
                        2955942.72954005,
                        10226164.90640897,
                        21518605.19847049,
                        1889206.4590048,
                        444062.744128,
                        1451086.96633448,
                    ],
                    // This wave's float sum equals the one-step-larger position:
                    // proof must precede even the raw-remainder <= 0 shortcut.
                    [
                        789959.79469003,
                        3449598.67137739,
                        3907667.36773612,
                        26616281.28933064,
                        2243315.25791717,
                        1478246.62283544,
                    ],
                ]
                .into_iter()
                .enumerate()
                {
                    for pside in [PositionSide::Long, PositionSide::Short] {
                        let sign = if pside == PositionSide::Long {
                            -1.0
                        } else {
                            1.0
                        };
                        for remainder_steps in [1_u64, minimum_steps] {
                            let position_steps = total_steps + remainder_steps;
                            let position = position_steps as f64 / 100_000_000.0;
                            let mut closes: Vec<IdealOrder> = quantities
                                .iter()
                                .map(|qty| IdealOrder {
                                    resting_slice: None,
                                    passive_only: false,
                                    symbol_idx: 0,
                                    pside,
                                    qty: sign * qty,
                                    price: 1.0,
                                    order_type: if pside == PositionSide::Long {
                                        OrderType::CloseGridLong
                                    } else {
                                        OrderType::CloseGridShort
                                    },
                                })
                                .collect();
                            if case_index == 1 && remainder_steps == 1 {
                                let raw_total =
                                    closes.iter().fold(0.0, |sum, order| sum + order.qty.abs());
                                assert_eq!(raw_total, position);
                            }
                            let original: Vec<f64> = closes.iter().map(|order| order.qty).collect();
                            trim_closes_to_position(
                                pside,
                                &mut closes,
                                -sign * position,
                                &ob,
                                &exchange,
                                None,
                                None,
                            );
                            // Count the decimal quantities actually emitted, rather
                            // than inferring one count from a rounded float sum.
                            let final_steps: u64 = closes
                                .iter()
                                .map(|order| {
                                    format!("{:.8}", order.qty.abs())
                                        .replace('.', "")
                                        .parse::<u64>()
                                        .unwrap()
                                })
                                .sum();
                            if remainder_steps == minimum_steps {
                                assert_eq!(
                                    closes.iter().map(|order| order.qty).collect::<Vec<_>>(),
                                    original
                                );
                                assert_eq!(final_steps, total_steps);
                            } else {
                                assert_eq!(final_steps, position_steps);
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn close_finalization_prefers_canonical_counts_to_aliasing_raw_products() {
            let ob = OrderBook { bid: 1.0, ask: 1.0 };
            let exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.003,
                min_cost: 0.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let total_steps = 8_000_000_000_000_014_u64;
            let quantities = [
                483726586779.299,
                3032248018172.914,
                2064195906022.849,
                983370306480.099,
                875635300100.231,
                560823882444.622,
            ];
            for pside in [PositionSide::Long, PositionSide::Short] {
                let sign = if pside == PositionSide::Long {
                    -1.0
                } else {
                    1.0
                };
                for remainder_steps in [1_u64, 3] {
                    let position_steps = total_steps + remainder_steps;
                    let position = position_steps as f64 / 1000.0;
                    let mut closes: Vec<IdealOrder> = quantities
                        .iter()
                        .map(|qty| IdealOrder {
                            resting_slice: None,
                            passive_only: false,
                            symbol_idx: 0,
                            pside,
                            qty: sign * qty,
                            price: 1.0,
                            order_type: if pside == PositionSide::Long {
                                OrderType::CloseGridLong
                            } else {
                                OrderType::CloseGridShort
                            },
                        })
                        .collect();
                    let original: Vec<f64> = closes.iter().map(|order| order.qty).collect();
                    if remainder_steps == 1 {
                        assert_eq!(
                            closes.iter().fold(0.0, |sum, order| sum + order.qty.abs()),
                            position
                        );
                        assert_eq!(total_steps as f64 * exchange.qty_step, position);
                    }
                    trim_closes_to_position(
                        pside,
                        &mut closes,
                        -sign * position,
                        &ob,
                        &exchange,
                        None,
                        None,
                    );
                    let final_steps: u64 = closes
                        .iter()
                        .map(|order| {
                            format!("{:.3}", order.qty.abs())
                                .replace('.', "")
                                .parse::<u64>()
                                .unwrap()
                        })
                        .sum();
                    if remainder_steps == 3 {
                        assert_eq!(
                            closes.iter().map(|order| order.qty).collect::<Vec<_>>(),
                            original
                        );
                        assert_eq!(final_steps, total_steps);
                    } else {
                        assert_eq!(final_steps, position_steps);
                    }
                }
            }
        }

        #[test]
        fn mixed_close_ladder_drops_below_min_leg_and_absorbs_dust() {
            let ob = OrderBook {
                bid: 25.0,
                ask: 25.0,
            };
            let exchange = ExchangeParams {
                qty_step: 1.0,
                price_step: 1.0,
                min_qty: 0.0,
                min_cost: 100.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let mut closes = vec![
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Short,
                    qty: 4.0,
                    price: 25.0,
                    order_type: OrderType::CloseGridShort,
                },
                IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Short,
                    qty: 1.0,
                    price: 10.0,
                    order_type: OrderType::CloseGridShort,
                },
            ];

            trim_closes_to_position(
                PositionSide::Short,
                &mut closes,
                -5.0,
                &ob,
                &exchange,
                None,
                None,
            );

            assert_eq!(closes.len(), 1);
            assert!((closes[0].qty - 5.0).abs() < 1e-12);
            assert!((closes[0].price - 25.0).abs() < 1e-12);
        }

        #[test]
        fn promoted_market_buy_close_uses_ask_minimum_when_trimming() {
            let ob = OrderBook {
                bid: 99.95,
                ask: 100.05,
            };
            let exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.01,
                min_qty: 0.0,
                min_cost: 100.0,
                c_mult: 1.0,
                ..Default::default()
            };
            let mut global = make_basic_global();
            global.market_orders_allowed = true;
            global.market_order_near_touch_fraction = 0.001;
            let mut closes = vec![IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Short,
                qty: 1.0,
                price: 100.05,
                order_type: OrderType::CloseGridShort,
            }];

            trim_closes_to_position(
                PositionSide::Short,
                &mut closes,
                -10.0,
                &ob,
                &exchange,
                Some(&global),
                Some(&global.global_bot_params.short),
            );

            assert_eq!(closes.len(), 1);
            assert!((closes[0].qty - 1.0).abs() < 1e-12);
        }

        #[test]
        fn realized_loss_gate_uses_shared_drawdown_without_twel_scaling() {
            let mut input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: make_basic_global(),
                symbols: vec![],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            input.global.loss_gate_enabled = true;
            input.global.loss_gate_max_drawdown_fraction = Some(0.05);
            input.global.realized_pnl_drawdown = 40.0;
            let expected = 0.05_f32.mul_add(1040.0, -40.0) as f64;
            for twel in [0.0, 0.5, 2.0, 100.0] {
                input
                    .global
                    .global_bot_params
                    .long
                    .total_wallet_exposure_limit_ratio = twel;
                input
                    .global
                    .global_bot_params
                    .short
                    .total_wallet_exposure_limit_ratio = twel;
                let gate = realized_loss_gate_state(&input).unwrap().unwrap();
                assert_eq!(gate.balance_peak, 1040.0);
                assert_eq!(gate.balance_floor, 1000.0 - expected);
                assert_eq!(gate.remaining, expected);
            }
            // Enablement must not be rounded to f32 alongside the percentage.
            input.global.loss_gate_enabled = true;
            input.global.loss_gate_max_drawdown_fraction = Some(1.0 - f64::EPSILON);
            assert!(realized_loss_gate_state(&input).unwrap().is_some());
            input.global.loss_gate_enabled = true;
            input.global.loss_gate_max_drawdown_fraction = Some(0.0);
            let zero = realized_loss_gate_state(&input).unwrap().unwrap();
            assert_eq!(zero.balance_floor, 1000.0);
        }

        #[test]
        fn realized_loss_gate_active_overflow_is_fatal_and_disabled_bypasses() {
            let mut input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 2e38,
                timestamp_ms: 0,
                global: make_basic_global(),
                symbols: vec![],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            input.global.loss_gate_enabled = true;
            input.global.loss_gate_max_drawdown_fraction = Some(0.5);
            input.global.realized_pnl_drawdown = 2e38;
            assert_eq!(
                compute_ideal_orders_for_test(&input).unwrap_err(),
                OrchestratorError::NonFiniteInput {
                    field: "global.realized_loss_allowance",
                    symbol_idx: None,
                }
            );
            for cap in [None, Some(0.5)] {
                input.global.loss_gate_enabled = false;
                input.global.loss_gate_max_drawdown_fraction = cap;
                assert!(realized_loss_gate_state(&input).unwrap().is_none());
            }
        }

        #[test]
        fn realized_loss_gate_schema_rejects_retired_cumsum_authority() {
            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: make_basic_global(),
                symbols: vec![],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            for retired in ["realized_pnl_cumsum_max", "realized_pnl_cumsum_last"] {
                let mut payload = serde_json::to_value(&input).unwrap();
                payload["global"][retired] = serde_json::json!(0.0);
                assert!(serde_json::from_value::<OrchestratorInput>(payload).is_err());
            }
        }

        #[test]
        fn realized_loss_gate_sizes_auto_reduce_orders() {
            let mut sym = make_basic_symbol(0);
            sym.long.position = Position {
                size: 10.0,
                price: 100.0,
            };
            sym.order_book = OrderBook {
                bid: 80.0,
                ask: 80.0,
            };
            sym.long.bot_params.wallet_exposure_limit_ratio = 0.5;
            sym.long.bot_params.risk_wel_enforcer_threshold_ratio = 1.0;
            sym.long.bot_params.total_wallet_exposure_limit_ratio = 1.0;
            sym.long.bot_params.n_positions = 1;

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;

            let input_open = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp.clone(),
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym.clone()],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let out_open = compute_ideal_orders_for_test(&input_open).unwrap();
            assert!(
                out_open
                    .orders
                    .iter()
                    .any(|o| o.order_type == OrderType::CloseAutoReduceWelLong),
                "expected WEL auto-reduce order when gate is disabled"
            );

            let mut input_sized = input_open.clone();
            input_sized.global.loss_gate_enabled = true;
            input_sized.global.loss_gate_max_drawdown_fraction = Some(0.01);
            let sized = compute_ideal_orders_for_test(&input_sized).unwrap();
            let reduction = sized.orders.iter()
                .find(|order| order.order_type == OrderType::CloseAutoReduceWelLong)
                .unwrap();
            assert_eq!(reduction.qty, -0.5);
            let allocation = sized.diagnostics.close_allocations.iter()
                .find(|row| row.order_type == OrderType::CloseAutoReduceWelLong)
                .unwrap();
            assert_eq!(allocation.outcome, "trimmed");
            assert_eq!(allocation.headroom_after, Some(0.0));
            assert!(allocation.overshoot > 0.0);

            // Identical intent and gate percentage: only the common realized D
            // changes whether the final reducer fits the batch loss budget.
            let mut with_memory = input_open.clone();
            with_memory.global.loss_gate_enabled = true;
            with_memory.global.loss_gate_max_drawdown_fraction = Some(0.15);
            let before_loss = compute_ideal_orders_for_test(&with_memory).unwrap();
            assert!(before_loss
                .orders
                .iter()
                .any(|o| { o.order_type == OrderType::CloseAutoReduceWelLong }));
            with_memory.global.realized_pnl_drawdown = 200.0;
            let after_loss = compute_ideal_orders_for_test(&with_memory).unwrap();
            assert!(after_loss
                .orders
                .iter()
                .all(|o| { o.order_type != OrderType::CloseAutoReduceWelLong }));
        }

        #[test]
        fn realized_loss_gate_includes_projected_close_fee() {
            let mut sym = make_basic_symbol(0);
            sym.long.position = Position {
                size: 10.0,
                price: 100.0,
            };
            sym.order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            sym.exchange.maker_fee_fraction = 0.0002;
            sym.exchange.taker_fee_fraction = 0.00055;
            sym.long.bot_params.wallet_exposure_limit_ratio = 0.5;
            sym.long.bot_params.risk_wel_enforcer_threshold_ratio = 1.0;
            sym.long.bot_params.total_wallet_exposure_limit_ratio = 1.0;
            sym.long.bot_params.n_positions = 1;

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1000.0,
                balance_raw: 1000.0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: true,
                    loss_gate_max_drawdown_fraction: Some(0.0),
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };

            let out = compute_ideal_orders_for_test(&input).unwrap();
            assert!(
                out.orders
                    .iter()
                    .all(|o| !is_close_order_type(o.order_type)),
                "break-even gross close should be blocked when maker fee makes net PnL negative"
            );
            let block = out
                .diagnostics
                .loss_gate_blocks
                .iter()
                .find(|b| b.order_type == OrderType::CloseAutoReduceWelLong)
                .expect("expected loss-gate diagnostic for fee-inclusive close");
            assert!(block.projected_pnl < 0.0);
            assert!(block.projected_balance_after < block.balance_floor);
        }

        #[test]
        fn realized_loss_gate_accumulates_accepted_batch_losses_globally() {
            let mut sym0 = make_basic_symbol(0);
            sym0.order_book = OrderBook {
                bid: 94.0,
                ask: 94.0,
            };
            sym0.exchange.maker_fee_fraction = 0.0;
            sym0.exchange.taker_fee_fraction = 0.0;
            sym0.long.position = Position {
                size: 10.0,
                price: 100.0,
            };

            let mut sym1 = make_basic_symbol(1);
            sym1.order_book = sym0.order_book.clone();
            sym1.exchange.maker_fee_fraction = 0.0;
            sym1.exchange.taker_fee_fraction = 0.0;
            sym1.long.position = sym0.long.position;

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1000.0,
                balance_raw: 1000.0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: true,
                    loss_gate_max_drawdown_fraction: Some(0.1),
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: BotParamsPair::default(),
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0.clone(), sym1.clone()],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let mut per_long = vec![
                Some(PerSymbolOrders {
                    symbol_idx: 0,
                    entries: vec![],
                    closes: vec![IdealOrder {
                        resting_slice: None,
                        passive_only: false,
                        symbol_idx: 0,
                        pside: PositionSide::Long,
                        qty: -10.0,
                        price: 94.0,
                        order_type: OrderType::CloseGridLong,
                    }],
                    pos: sym0.long.position,
                    mode: TradingMode::Normal,
                }),
                Some(PerSymbolOrders {
                    symbol_idx: 1,
                    entries: vec![],
                    closes: vec![IdealOrder {
                        resting_slice: None,
                        passive_only: false,
                        symbol_idx: 1,
                        pside: PositionSide::Long,
                        qty: -10.0,
                        price: 94.0,
                        order_type: OrderType::CloseGridLong,
                    }],
                    pos: sym1.long.position,
                    mode: TradingMode::Normal,
                }),
            ];
            let mut per_short: Vec<Option<PerSymbolOrders>> = vec![None, None];
            let mut diagnostics = OrchestratorDiagnostics::default();

            gate_lossy_closes_by_peak_balance(
                &input,
                &mut per_long,
                &mut per_short,
                &mut diagnostics,
            )
            .unwrap();

            assert_eq!(per_long[0].as_ref().unwrap().closes[0].qty, -10.0);
            assert_eq!(per_long[1].as_ref().unwrap().closes[0].qty, -6.7);
            assert!(diagnostics.loss_gate_blocks.is_empty());
            assert_eq!(diagnostics.close_allocations[0].headroom_after, Some(40.0));
            assert_eq!(diagnostics.close_allocations[1].headroom_after, Some(0.0));
            assert!((diagnostics.close_allocations[1].overshoot - 0.2).abs() < 1e-12);
        }

        #[test]
        fn realized_loss_gate_prioritizes_reducers_across_symbols() {
            let mut sym0 = make_basic_symbol(0);
            sym0.order_book = OrderBook {
                bid: 94.0,
                ask: 94.0,
            };
            sym0.exchange.maker_fee_fraction = 0.0;
            sym0.exchange.taker_fee_fraction = 0.0;
            sym0.long.position = Position {
                size: 10.0,
                price: 100.0,
            };

            let mut sym1 = make_basic_symbol(1);
            sym1.order_book = sym0.order_book.clone();
            sym1.exchange.maker_fee_fraction = 0.0;
            sym1.exchange.taker_fee_fraction = 0.0;
            sym1.long.position = sym0.long.position;

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1000.0,
                balance_raw: 1000.0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: true,
                    loss_gate_max_drawdown_fraction: Some(0.1),
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: BotParamsPair::default(),
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0.clone(), sym1.clone()],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let mut per_long = vec![
                Some(PerSymbolOrders {
                    symbol_idx: 0,
                    entries: vec![],
                    closes: vec![IdealOrder {
                        resting_slice: None,
                        passive_only: false,
                        symbol_idx: 0,
                        pside: PositionSide::Long,
                        qty: -10.0,
                        price: 94.0,
                        order_type: OrderType::CloseGridLong,
                    }],
                    pos: sym0.long.position,
                    mode: TradingMode::Normal,
                }),
                Some(PerSymbolOrders {
                    symbol_idx: 1,
                    entries: vec![],
                    closes: vec![IdealOrder {
                        resting_slice: None,
                        passive_only: false,
                        symbol_idx: 1,
                        pside: PositionSide::Long,
                        qty: -10.0,
                        price: 94.0,
                        order_type: OrderType::CloseAutoReduceWelLong,
                    }],
                    pos: sym1.long.position,
                    mode: TradingMode::Normal,
                }),
            ];
            let mut per_short: Vec<Option<PerSymbolOrders>> = vec![None, None];
            let mut diagnostics = OrchestratorDiagnostics::default();

            gate_lossy_closes_by_peak_balance(
                &input,
                &mut per_long,
                &mut per_short,
                &mut diagnostics,
            )
            .unwrap();

            assert_eq!(per_long[1].as_ref().unwrap().closes[0].qty, -10.0);
            assert_eq!(per_long[0].as_ref().unwrap().closes[0].qty, -6.7);
            assert_eq!(diagnostics.close_allocations[0].order_type, OrderType::CloseAutoReduceWelLong);
            assert_eq!(diagnostics.close_allocations[1].order_type, OrderType::CloseGridLong);
        }

        #[test]
        fn nominally_smaller_reducer_can_be_larger_after_budget_sizing() {
            let mut sym = make_basic_symbol(0);
            sym.order_book = OrderBook {
                bid: 90.0,
                ask: 90.0,
            };
            sym.exchange.maker_fee_fraction = 0.0;
            sym.exchange.taker_fee_fraction = 0.0;
            sym.long.position = Position {
                size: 10.0,
                price: 100.0,
            };

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1000.0,
                balance_raw: 1000.0,
                global: OrchestratorGlobal {
                    loss_gate_enabled: true,
                    loss_gate_max_drawdown_fraction: Some(0.03),
                    ..make_basic_global()
                },
                symbols: vec![sym.clone()],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let mut per_long = vec![Some(PerSymbolOrders {
                symbol_idx: 0,
                entries: vec![],
                closes: vec![
                    IdealOrder {
                        resting_slice: None,
                        passive_only: false,
                        symbol_idx: 0,
                        pside: PositionSide::Long,
                        qty: -6.0,
                        price: 90.0,
                        order_type: OrderType::CloseAutoReduceWelLong,
                    },
                    IdealOrder {
                        resting_slice: None,
                        passive_only: false,
                        symbol_idx: 0,
                        pside: PositionSide::Long,
                        qty: -4.0,
                        price: 95.0,
                        order_type: OrderType::CloseAutoReduceTwelLong,
                    },
                ],
                pos: sym.long.position,
                mode: TradingMode::Normal,
            })];
            let mut per_short = vec![None];
            let mut diagnostics = OrchestratorDiagnostics::default();

            gate_lossy_closes_by_peak_balance(
                &input,
                &mut per_long,
                &mut per_short,
                &mut diagnostics,
            )
            .unwrap();

            let closes = &per_long[0].as_ref().unwrap().closes;
            assert_eq!(closes.len(), 1);
            assert_eq!(closes[0].order_type, OrderType::CloseAutoReduceTwelLong);
            assert_eq!(closes[0].qty, -4.0);
            assert_eq!(diagnostics.close_allocations[0].reason, "superseded");
            assert_eq!(diagnostics.close_allocations[1].headroom_after, Some(10.0));
        }

        #[test]
        fn zero_cap_loss_gate_marks_only_single_preferred_reducer_exhausted() {
            for (wel_qty, twel_qty, expected_winner, expected_loser) in [
                (
                    -2.01,
                    -1.0,
                    OrderType::CloseAutoReduceWelLong,
                    OrderType::CloseAutoReduceTwelLong,
                ),
                (
                    -1.0,
                    -2.5,
                    OrderType::CloseAutoReduceTwelLong,
                    OrderType::CloseAutoReduceWelLong,
                ),
            ] {
                let mut sym = make_basic_symbol(0);
                sym.order_book = OrderBook {
                    bid: 90.0,
                    ask: 90.0,
                };
                sym.exchange.qty_step = 0.01;
                sym.exchange.maker_fee_fraction = 0.0;
                sym.exchange.taker_fee_fraction = 0.0;
                sym.long.position = Position {
                    size: 6.0,
                    price: 100.0,
                };

                let make_per_long = || {
                    vec![Some(PerSymbolOrders {
                        symbol_idx: 0,
                        entries: vec![],
                        closes: vec![
                            IdealOrder {
                                resting_slice: None,
                                passive_only: false,
                                symbol_idx: 0,
                                pside: PositionSide::Long,
                                qty: wel_qty,
                                price: 90.0,
                                order_type: OrderType::CloseAutoReduceWelLong,
                            },
                            IdealOrder {
                                resting_slice: None,
                                passive_only: false,
                                symbol_idx: 0,
                                pside: PositionSide::Long,
                                qty: twel_qty,
                                price: 90.0,
                                order_type: OrderType::CloseAutoReduceTwelLong,
                            },
                        ],
                        pos: sym.long.position,
                        mode: TradingMode::Normal,
                    })]
                };

                // Zero-cap run: only the preferred reducer is loss_gate_exhausted; the other is superseded.
                let zero_cap_input = OrchestratorInput {
                    timestamp_ms: 0,
                    balance: 1000.0,
                    balance_raw: 1000.0,
                    global: OrchestratorGlobal {
                        loss_gate_enabled: true,
                        loss_gate_max_drawdown_fraction: Some(0.0),
                        ..make_basic_global()
                    },
                    symbols: vec![sym.clone()],
                    peek_hints: None,
                    partial_fills: Vec::new(),
                    forager_hysteresis: None,
                    forager_ranking_ready: Default::default(),
                };
                let mut zero_long = make_per_long();
                let mut zero_short = vec![None];
                let mut zero_diag = OrchestratorDiagnostics::default();
                gate_lossy_closes_by_peak_balance(
                    &zero_cap_input,
                    &mut zero_long,
                    &mut zero_short,
                    &mut zero_diag,
                )
                .unwrap();

                assert!(zero_long[0].as_ref().unwrap().closes.is_empty());
                let exhausted: Vec<_> = zero_diag
                    .close_allocations
                    .iter()
                    .filter(|row| row.outcome == "blocked" && row.reason == "loss_gate_exhausted")
                    .collect();
                let superseded: Vec<_> = zero_diag
                    .close_allocations
                    .iter()
                    .filter(|row| row.outcome == "blocked" && row.reason == "superseded")
                    .collect();
                assert_eq!(exhausted.len(), 1);
                assert_eq!(exhausted[0].order_type, expected_winner);
                assert_eq!(superseded.len(), 1);
                assert_eq!(superseded[0].order_type, expected_loser);
                assert_eq!(zero_diag.loss_gate_blocks.len(), 1);
                assert_eq!(zero_diag.loss_gate_blocks[0].order_type, expected_winner);

                // Sufficient headroom run: selects the exact same winner and supersedes the same loser.
                let headroom_input = OrchestratorInput {
                    global: OrchestratorGlobal {
                        loss_gate_enabled: true,
                        loss_gate_max_drawdown_fraction: Some(0.5),
                        ..make_basic_global()
                    },
                    ..zero_cap_input
                };
                let mut head_long = make_per_long();
                let mut head_short = vec![None];
                let mut head_diag = OrchestratorDiagnostics::default();
                gate_lossy_closes_by_peak_balance(
                    &headroom_input,
                    &mut head_long,
                    &mut head_short,
                    &mut head_diag,
                )
                .unwrap();

                let closes = &head_long[0].as_ref().unwrap().closes;
                assert_eq!(closes.len(), 1);
                assert_eq!(closes[0].order_type, expected_winner);
                assert!(head_diag
                    .close_allocations
                    .iter()
                    .any(|row| row.order_type == expected_loser && row.reason == "superseded"));
            }
        }

        #[test]
        fn realized_loss_gate_checks_reducer_after_dust_is_absorbed() {
            let mut sym = make_basic_symbol(0);
            sym.order_book = OrderBook {
                bid: 90.0,
                ask: 90.0,
            };
            sym.exchange.qty_step = 1.0;
            sym.exchange.min_qty = 10.0;
            sym.exchange.min_cost = 0.0;
            sym.exchange.maker_fee_fraction = 0.0;
            sym.exchange.taker_fee_fraction = 0.0;
            sym.long.position = Position {
                size: 11.0,
                price: 100.0,
            };

            let input = OrchestratorInput {
                timestamp_ms: 0,
                balance: 1000.0,
                balance_raw: 1000.0,
                global: OrchestratorGlobal {
                    loss_gate_enabled: true,
                    loss_gate_max_drawdown_fraction: Some(0.105),
                    ..make_basic_global()
                },
                symbols: vec![sym.clone()],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let mut per_long = vec![Some(PerSymbolOrders {
                symbol_idx: 0,
                entries: vec![],
                closes: vec![IdealOrder {
                    resting_slice: None,
                    passive_only: false,
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    qty: -10.0,
                    price: 90.0,
                    order_type: OrderType::CloseAutoReduceWelLong,
                }],
                pos: sym.long.position,
                mode: TradingMode::Normal,
            })];
            let mut per_short = vec![None];
            let mut diagnostics = OrchestratorDiagnostics::default();

            gate_lossy_closes_by_peak_balance(
                &input,
                &mut per_long,
                &mut per_short,
                &mut diagnostics,
            )
            .unwrap();

            assert_eq!(per_long[0].as_ref().unwrap().closes[0].qty, -11.0);
            assert!(diagnostics.loss_gate_blocks.is_empty());
            let row = &diagnostics.close_allocations[0];
            assert_eq!(row.proposed_qty, -11.0);
            assert_eq!(row.final_qty, -11.0);
            assert_eq!(row.estimated_loss, 110.0);
            assert!((row.overshoot - 5.0).abs() < 1e-5);
        }

        #[test]
        fn reducer_selection_uses_reachability_after_final_sizing() {
            for (loss_gate_enabled, loss_gate_max_drawdown_fraction) in [(true, Some(0.5)), (false, None), (false, Some(0.5))] {
                let mut sym = make_basic_symbol(0);
                sym.order_book = OrderBook {
                    bid: 100.0,
                    ask: 100.0,
                };
                sym.exchange.qty_step = 0.5;
                sym.exchange.min_qty = 9.0;
                sym.exchange.min_cost = 0.0;
                sym.exchange.maker_fee_fraction = 0.0;
                sym.long.position = Position {
                    size: 10.5,
                    price: 100.0,
                };

                let input = OrchestratorInput {
                    timestamp_ms: 0,
                    balance: 1000.0,
                    balance_raw: 1000.0,
                    global: OrchestratorGlobal {
                        loss_gate_enabled,
                        loss_gate_max_drawdown_fraction,
                        ..make_basic_global()
                    },
                    symbols: vec![sym.clone()],
                    peek_hints: None,
                    partial_fills: Vec::new(),
                    forager_hysteresis: None,
                    forager_ranking_ready: Default::default(),
                };
                let mut per_long = vec![Some(PerSymbolOrders {
                    symbol_idx: 0,
                    entries: vec![],
                    closes: vec![
                        IdealOrder {
                            resting_slice: None,
                            passive_only: false,
                            symbol_idx: 0,
                            pside: PositionSide::Long,
                            qty: -10.0,
                            price: 110.0,
                            order_type: OrderType::CloseAutoReduceWelLong,
                        },
                        IdealOrder {
                            resting_slice: None,
                            passive_only: false,
                            symbol_idx: 0,
                            pside: PositionSide::Long,
                            qty: -9.5,
                            price: 101.0,
                            order_type: OrderType::CloseUnstuckLong,
                        },
                    ],
                    pos: sym.long.position,
                    mode: TradingMode::Normal,
                })];
                let mut per_short = vec![None];
                let mut diagnostics = OrchestratorDiagnostics::default();

                gate_lossy_closes_by_peak_balance(
                    &input,
                    &mut per_long,
                    &mut per_short,
                    &mut diagnostics,
                )
                .unwrap();

                let closes = &per_long[0].as_ref().unwrap().closes;
                assert_eq!(closes.len(), 1);
                assert_eq!(closes[0].order_type, OrderType::CloseUnstuckLong);
                assert!((closes[0].qty + 10.5).abs() < 1e-12);
                assert!((closes[0].price - 101.0).abs() < 1e-12);
                assert!(diagnostics.loss_gate_blocks.is_empty());
            }
        }

        #[test]
        fn account_priority_uses_fillability_and_survives_symbol_permutations() {
            let cases = [
                // Both executable, so -7% wins.
                (false, [(93.0, 94.0, 93.0), (89.0, 90.0, 90.0)], "a"),
                // Only -10% can cross the touch.
                (false, [(92.0, 93.0, 93.0), (89.0, 90.0, 90.0)], "b"),
                // The post-only crossing quote cannot take. B sits at its own touch.
                (true, [(93.0, 94.0, 93.0), (90.0, 91.0, 90.0)], "b"),
                // Equal signed distances and normalized resting gaps use name.
                (true, [(87.5, 87.5, 87.5), (90.0, 90.0, 90.0)], "a"),
                // Both are down 15%. A binary rounding artifact must not favor the short.
                (true, [(85.0, 85.0, 85.0), (92.0, 92.0, 92.0)], "a"),
                (false, [(85.0, 85.0, 85.0), (92.0, 92.0, 92.0)], "a"),
            ];
            for (post_only, quotes, winner) in cases {
                for permutation in [[0, 1], [1, 0]] {
                    for protective in [true, false] {
                        let mut symbols = Vec::new();
                        let mut long = vec![None, None];
                        let mut short = vec![None, None];
                        for (idx, original) in permutation.into_iter().enumerate() {
                            let (bid, ask, price) = quotes[original];
                            let mut s = make_basic_symbol(idx);
                            s.symbol = ["a", "b"][original].into();
                            s.exchange.qty_step = 1.0;
                            s.exchange.min_qty = 1.0;
                            s.exchange.maker_fee_fraction = 0.0;
                            s.exchange.taker_fee_fraction = 0.0;
                            s.order_book = OrderBook { bid, ask };
                            let (pside, pos, order_type, slots) = if original == 0 {
                                s.long.position = Position { size: 10.0, price: 100.0 };
                                let kind = if protective { OrderType::CloseAutoReduceWelLong } else { OrderType::CloseGridLong };
                                (PositionSide::Long, s.long.position, kind, &mut long)
                            } else {
                                s.short.position = Position { size: -10.0, price: 80.0 };
                                let kind = if protective { OrderType::CloseAutoReduceWelShort } else { OrderType::CloseGridShort };
                                (PositionSide::Short, s.short.position, kind, &mut short)
                            };
                            slots[idx] = Some(PerSymbolOrders {
                                symbol_idx: idx, entries: vec![],
                                closes: vec![IdealOrder {
                                    resting_slice: None,
                                    passive_only: false,
                                    symbol_idx: idx, pside, qty: -pos.size, price, order_type,
                                }],
                                pos, mode: TradingMode::Normal,
                            });
                            symbols.push(s);
                        }
                        // Both sides have a positive single-lot loss above $1.
                        let input = OrchestratorInput {
                            timestamp_ms: 0, balance: 1000.0, balance_raw: 1000.0,
                            global: OrchestratorGlobal {
                                loss_gate_enabled: true,
                                loss_gate_max_drawdown_fraction: Some(0.001),
                                limit_orders_post_only: post_only,
                                ..make_basic_global()
                            },
                            symbols, peek_hints: None, forager_hysteresis: None,
                            partial_fills: Vec::new(),
                            forager_ranking_ready: Default::default(),
                        };
                        let mut diagnostics = OrchestratorDiagnostics::default();
                        gate_lossy_closes_by_peak_balance(&input, &mut long, &mut short, &mut diagnostics).unwrap();
                        let accepted: Vec<_> = long.iter().chain(&short)
                            .filter_map(|slot| slot.as_ref()).flat_map(|s| &s.closes).collect();
                        assert_eq!(accepted.len(), 1);
                        assert_eq!(input.symbols[accepted[0].symbol_idx].symbol, winner);
                        assert_eq!(accepted[0].qty.abs(), 1.0);
                        assert_eq!(diagnostics.loss_gate_blocks.len(), 1);
                    }
                }
            }
        }

        #[test]
        fn projected_close_pnl_uses_market_touch_price_and_backtest_slippage() {
            let order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            let mut exchange = ExchangeParams {
                qty_step: 0.001,
                price_step: 0.1,
                min_qty: 0.0,
                min_cost: 0.0,
                c_mult: 1.0,
                maker_fee_fraction: 0.0,
                taker_fee_fraction: 0.0,
                ..Default::default()
            };
            exchange.price_step = 0.1;
            let mut global = make_basic_global();
            global.market_orders_allowed = true;
            global.market_order_near_touch_fraction = 0.0;
            global.market_order_slippage_fraction = 0.01;
            let order = IdealOrder {
                resting_slice: None,
                passive_only: false,
                symbol_idx: 0,
                pside: PositionSide::Long,
                qty: -1.0,
                price: 100.0,
                order_type: OrderType::CloseGridLong,
            };
            let pos = Position {
                size: 1.0,
                price: 101.0,
            };

            let projected = project_close(
                order.pside, order.qty, order.price, ExecutionType::Market, false,
                &pos, &order_book, &exchange, global.market_order_slippage_fraction,
            ).unwrap();
            assert_eq!(projected.pnl(order.qty), -2.0);
        }

        #[test]
        fn full_orchestrator_requires_raw_balance_even_when_sizing_balance_is_valid() {
            let mut input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 900.0,
                timestamp_ms: 0,
                global: make_basic_global(),
                symbols: vec![make_basic_symbol(0)],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            validate_account_risk_inputs(&input).unwrap();
            assert_eq!(input_balance_raw(&input), 900.0);
            let mut payload = serde_json::to_value(&input).unwrap();
            payload.as_object_mut().unwrap().remove("balance_raw");
            let error = serde_json::from_value::<OrchestratorInput>(payload).unwrap_err();
            assert!(error.to_string().contains("missing field `balance_raw`"));
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                input.balance_raw = invalid;
                assert_eq!(
                    compute_ideal_orders_for_test(&input).unwrap_err(),
                    OrchestratorError::NonFiniteInput {
                        field: "balance_raw",
                        symbol_idx: None
                    },
                );
            }
        }

        #[test]
        fn account_risk_validation_rejects_non_positive_balance_raw() {
            for raw_balance in [0.0, -1.0] {
                let mut sym = make_basic_symbol(0);
                sym.long.position = Position {
                    size: 10.0,
                    price: 100.0,
                };
                sym.order_book = OrderBook {
                    bid: 80.0,
                    ask: 80.0,
                };
                sym.long.bot_params.wallet_exposure_limit_ratio = 0.5;
                sym.long.bot_params.risk_wel_enforcer_threshold_ratio = 1.0;
                sym.long.bot_params.total_wallet_exposure_limit_ratio = 1.0;
                sym.long.bot_params.n_positions = 1;

                let mut global_bp = BotParamsPair::default();
                global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
                global_bp.long.n_positions = 1;

                let input = OrchestratorInput {
                    balance: 1000.0,
                    balance_raw: raw_balance,
                    timestamp_ms: 0,
                    global: OrchestratorGlobal {
                        side_activation: crate::types::SideActivation::uniform(true),
                        forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(
                            0.0,
                        ),
                        filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(
                            false,
                        ),
                        market_orders_allowed: false,
                        market_order_near_touch_fraction: 0.001,
                        market_order_slippage_fraction: 0.0,
                        panic_close_market: false,
                        auto_unstuck_allowed: Some(true),
                        unstuck_allowance_long: 0.0,
                        unstuck_allowance_short: 0.0,
                        loss_gate_enabled: true,
                        loss_gate_max_drawdown_fraction: Some(0.01),
                        realized_pnl_drawdown: 0.0,
                        limit_orders_post_only: false,
                        sort_global: true,
                        global_bot_params: global_bp,
                        hedge_mode: true,
                        strategy_kind: StrategyKind::TrailingMartingale,
                    },
                    symbols: vec![sym],
                    peek_hints: None,
                    partial_fills: Vec::new(),
                    forager_hysteresis: None,
                    forager_ranking_ready: Default::default(),
                };
                assert_eq!(
                    compute_ideal_orders_for_test(&input).unwrap_err(),
                    OrchestratorError::NonFiniteInput {
                        field: "balance_raw",
                        symbol_idx: None,
                    }
                );
            }
        }

        #[test]
        fn account_risk_validation_rejects_invalid_independent_realized_drawdowns() {
            for drawdown in [-1.0, f64::NAN, f64::INFINITY, f64::MAX] {
                for unstuck in [false, true] {
                    let mut input = OrchestratorInput {
                        balance: 1000.0,
                        balance_raw: 1000.0,
                        timestamp_ms: 0,
                        global: make_basic_global(),
                        symbols: vec![make_basic_symbol(0)],
                        peek_hints: None,
                        partial_fills: Vec::new(),
                        forager_hysteresis: None,
                        forager_ranking_ready: Default::default(),
                    };
                    let field = if unstuck {
                        input.global.realized_pnl_drawdown = drawdown;
                        "global.realized_pnl_drawdown"
                    } else {
                        input.global.realized_pnl_drawdown = drawdown;
                        "global.realized_pnl_drawdown"
                    };
                    assert_eq!(
                        compute_ideal_orders_for_test(&input).unwrap_err(),
                        OrchestratorError::NonFiniteInput {
                            field,
                            symbol_idx: None
                        },
                    );
                }
            }
        }

        #[test]
        fn twel_enforcer_uses_balance_raw_not_snapped() {
            // Scenario: position has 500 cost, snapped balance = 1000 (WE = 0.5),
            // raw balance = 800 (WE = 0.625). TWEL = 0.6, threshold = 1.0.
            // With snapped: WE(0.5) < limit(0.6) → no auto-reduce.
            // With raw:     WE(0.625) > limit(0.6) → triggers auto-reduce.
            let mut sym = make_basic_symbol(0);
            sym.long.position = Position {
                size: 5.0,
                price: 100.0,
            };
            sym.order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            // Keep WEL reducer inactive while leaving enough reducible size for TWEL reducer.
            sym.long.bot_params.wallet_exposure_limit_ratio = 0.4;
            sym.long.bot_params.risk_wel_enforcer_threshold_ratio = 2.0;
            sym.long.bot_params.total_wallet_exposure_limit_ratio = 0.6;
            sym.long.bot_params.n_positions = 1;

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 0.6;
            global_bp.long.risk_twel_enforcer_threshold_ratio = 1.0;
            global_bp.long.n_positions = 1;

            let input = OrchestratorInput {
                balance: 1000.0,    // snapped: WE = 500/1000 = 0.5 (under limit)
                balance_raw: 800.0, // raw: WE = 500/800 = 0.625 (over limit)
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let out = compute_ideal_orders_for_test(&input).unwrap();
            assert!(
                out.orders
                    .iter()
                    .any(|o| o.order_type == OrderType::CloseAutoReduceTwelLong),
                "TWEL enforcer should trigger using raw balance (WE=0.625 > 0.6), \
                 not snapped balance (WE=0.5 < 0.6). Orders: {:?}",
                out.orders.iter().map(|o| &o.order_type).collect::<Vec<_>>()
            );
        }

        #[test]
        fn twel_reduce_overweight_uses_effective_tradable_slots() {
            // Configured n_positions=4 but only two symbols are currently eligible.
            // TWEL target is 0.50, so the dynamic overweight floor is 0.25.
            // idx0 is exactly at the dynamic floor and less adverse; using the old
            // configured floor 0.125 would wrongly select idx0 first.
            let mut sym0 = make_basic_symbol(0);
            sym0.long.position = Position {
                size: 2.5,
                price: 100.0,
            };
            sym0.order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            sym0.long.bot_params.wallet_exposure_limit_ratio = 0.4;
            sym0.long.bot_params.risk_wel_enforcer_threshold_ratio = 2.0;

            let mut sym1 = make_basic_symbol(1);
            sym1.long.position = Position {
                size: 2.6,
                price: 100.0,
            };
            sym1.order_book = OrderBook {
                bid: 95.0,
                ask: 95.0,
            };
            sym1.long.bot_params.wallet_exposure_limit_ratio = 0.4;
            sym1.long.bot_params.risk_wel_enforcer_threshold_ratio = 2.0;

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 0.5;
            global_bp.long.risk_twel_enforcer_threshold_ratio = 1.0;
            global_bp.long.risk_twel_enforcer_policy = TwelEnforcerPolicy::ReduceOverweight;
            global_bp.long.n_positions = 4;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0, sym1],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let out = compute_ideal_orders_for_test(&input).unwrap();
            let twel_closes = out
                .orders
                .iter()
                .filter(|o| o.order_type == OrderType::CloseAutoReduceTwelLong)
                .collect::<Vec<_>>();
            assert!(
                !twel_closes.is_empty(),
                "TWEL reduce-overweight should still repair total exposure"
            );
            assert!(
                twel_closes.iter().all(|o| o.symbol_idx == 1),
                "dynamic floor should leave idx0 at WE=0.25 untouched; orders: {:?}",
                twel_closes
            );
        }

        #[test]
        fn twel_reduce_overweight_repairs_when_no_symbols_eligible() {
            // No symbols are eligible for new entries, but held positions still need
            // protective TWEL repair. The enforcer should fall back to the current
            // open-position count instead of no-oping on effective_n_positions=0.
            let mut sym0 = make_basic_symbol(0);
            sym0.tradable = false;
            sym0.long.position = Position {
                size: 2.6,
                price: 100.0,
            };
            sym0.order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            sym0.long.bot_params.wallet_exposure_limit_ratio = 0.4;
            sym0.long.bot_params.risk_wel_enforcer_threshold_ratio = 2.0;

            let mut sym1 = make_basic_symbol(1);
            sym1.tradable = false;
            sym1.long.position = Position {
                size: 2.6,
                price: 100.0,
            };
            sym1.order_book = OrderBook {
                bid: 95.0,
                ask: 95.0,
            };
            sym1.long.bot_params.wallet_exposure_limit_ratio = 0.4;
            sym1.long.bot_params.risk_wel_enforcer_threshold_ratio = 2.0;

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 0.5;
            global_bp.long.risk_twel_enforcer_threshold_ratio = 1.0;
            global_bp.long.risk_twel_enforcer_policy = TwelEnforcerPolicy::ReduceOverweight;
            global_bp.long.n_positions = 4;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym0, sym1],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let out = compute_ideal_orders_for_test(&input).unwrap();
            let twel_closes = out
                .orders
                .iter()
                .filter(|o| o.order_type == OrderType::CloseAutoReduceTwelLong)
                .collect::<Vec<_>>();
            assert!(
                !twel_closes.is_empty(),
                "TWEL reduce-overweight should still repair held positions when eligibility is zero"
            );
        }

        #[test]
        fn twel_entry_gate_uses_snapped_balance_not_raw() {
            // Scenario: no position, TWEL = 0.01 ($10 budget), entry qty*price = $20.
            // With snapped balance = 1000: budget = $10, entry $20 gets trimmed/gated.
            // With raw balance = 500: budget would be only $5 if raw balance were used.
            // Verify entry gating uses the snapped balance by checking the resulting entry cost.
            let mut sym = make_basic_symbol(0);
            sym.order_book = OrderBook {
                bid: 100.0,
                ask: 100.0,
            };
            sym.long.bot_params.wallet_exposure_limit_ratio = 1.0;
            sym.long.bot_params.total_wallet_exposure_limit_ratio = 0.01;
            sym.long.bot_params.n_positions = 1;
            sym.long.bot_params.entry_initial_qty_fraction = 1.0;
            sym.exchange.qty_step = 0.001;
            sym.exchange.min_qty = 0.001;

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 0.01;
            global_bp.long.n_positions = 1;

            // With raw balance 500: TWEL budget = 500*0.01 = $5, so max qty = 5/100 = 0.05
            // With snapped balance 1000: TWEL budget = 1000*0.01 = $10, so max qty = 10/100 = 0.1
            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 500.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let out = compute_ideal_orders_for_test(&input).unwrap();
            let entry_orders: Vec<_> = out
                .orders
                .iter()
                .filter(|o| {
                    matches!(
                        o.order_type,
                        OrderType::EntryGridNormalLong
                            | OrderType::EntryInitialNormalLong
                            | OrderType::EntryInitialPartialLong
                    )
                })
                .collect();
            assert!(
                !entry_orders.is_empty(),
                "snapped balance budget should permit a partial entry"
            );
            let total_cost: f64 = entry_orders.iter().map(|o| o.qty * o.price).sum();
            assert!(
                total_cost > 500.0 * 0.01 + 1e-6,
                "entry cost {:.4} should exceed the raw balance budget (500*0.01=5)",
                total_cost
            );
            assert!(
                total_cost <= 1000.0 * 0.01 + 1e-6,
                "entry cost {:.4} should fit within the snapped balance budget (1000*0.01=10)",
                total_cost
            );
        }

        #[test]
        fn realized_loss_gate_does_not_block_panic_orders() {
            let mut sym = make_basic_symbol(0);
            sym.long.mode = Some(TradingMode::Panic);
            sym.long.position = Position {
                size: 2.0,
                price: 100.0,
            };
            sym.order_book = OrderBook {
                bid: 50.0,
                ask: 50.0,
            };

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 0.0,
                    unstuck_allowance_short: 0.0,
                    loss_gate_enabled: true,
                    loss_gate_max_drawdown_fraction: Some(0.0),
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let out = compute_ideal_orders_for_test(&input).unwrap();
            assert_eq!(out.orders.len(), 1);
            assert_eq!(out.orders[0].order_type, OrderType::ClosePanicLong);
            assert!(
                out.diagnostics.loss_gate_blocks.is_empty(),
                "panic orders should bypass realized-loss gate"
            );
        }

        #[test]
        fn panic_emits_single_close_only() {
            let mut sym = make_basic_symbol(0);
            sym.long.mode = Some(TradingMode::Panic);
            sym.long.position = Position {
                size: 1.0,
                price: 100.0,
            };
            sym.order_book = OrderBook {
                bid: 100.0,
                ask: 101.0,
            };

            let mut global_bp = BotParamsPair::default();
            global_bp.long.total_wallet_exposure_limit_ratio = 1.0;
            global_bp.long.n_positions = 1;

            let input = OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global: OrchestratorGlobal {
                    side_activation: crate::types::SideActivation::uniform(true),
                    forager_score_hysteresis: crate::types::ForagerScoreHysteresis::uniform(0.0),
                    filter_by_min_effective_cost: crate::types::MinimumCostFilter::uniform(false),
                    market_orders_allowed: false,
                    market_order_near_touch_fraction: 0.001,
                    market_order_slippage_fraction: 0.0,
                    panic_close_market: false,
                    auto_unstuck_allowed: Some(true),
                    unstuck_allowance_long: 1000.0,
                    unstuck_allowance_short: 1000.0,
                    loss_gate_enabled: false,
                    loss_gate_max_drawdown_fraction: None,
                    realized_pnl_drawdown: 0.0,
                    limit_orders_post_only: false,
                    sort_global: true,
                    global_bot_params: global_bp,
                    hedge_mode: true,
                    strategy_kind: StrategyKind::TrailingMartingale,
                },
                symbols: vec![sym],
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            };
            let out = compute_ideal_orders_for_test(&input).unwrap();
            assert_eq!(out.orders.len(), 1);
            assert_eq!(out.orders[0].order_type, OrderType::ClosePanicLong);
        }

        // ---- Degraded threshold-only close fallback and close availability ----

        fn degraded_close_symbol(
            idx: usize,
            configure: impl Fn(&mut crate::strategies::TrailingMartingaleParams),
        ) -> SymbolInput {
            let mut symbol = make_basic_symbol(idx);
            for side in [&mut symbol.long, &mut symbol.short] {
                side.bot_params.risk_wel_enforcer_threshold_ratio = 0.0;
                side.bot_params.risk_twel_enforcer_threshold_ratio = 0.0;
                side.bot_params.unstuck_enabled = false;
                let mut params = tm_params_for_test(&side.bot_params);
                params.entry.retracement_base = 0.0;
                params.entry.retracement_exposure_ratio_slope = 0.0;
                params.entry.retracement_log_range_1h_slope = 0.0;
                params.entry.retracement_log_range_1m_slope = 0.0;
                params.entry.threshold_base = 0.01;
                params.entry.reentry_qty_multiplier = 1.0;
                params.close.qty_fraction = 1.0;
                params.close.threshold_base = 0.02;
                params.close.retracement_base = 0.01;
                configure(&mut params);
                side.strategy_params = Some(params.to_value());
                side.parsed_strategy_params =
                    Some(crate::strategies::StrategyParams::TrailingMartingale(params));
            }
            symbol.long.position = Position {
                size: 1.0,
                price: 100.0,
            };
            symbol.short.position = Position {
                size: -1.0,
                price: 100.0,
            };
            symbol
        }

        fn degraded_close_input(symbols: Vec<SymbolInput>) -> OrchestratorInput {
            let mut global = make_basic_global();
            for side in [&mut global.global_bot_params.long, &mut global.global_bot_params.short] {
                side.total_wallet_exposure_limit_ratio = 2.0;
                side.n_positions = symbols.len();
                side.risk_twel_enforcer_threshold_ratio = 0.0;
            }
            OrchestratorInput {
                balance: 1000.0,
                balance_raw: 1000.0,
                timestamp_ms: 0,
                global,
                symbols,
                peek_hints: None,
                partial_fills: Vec::new(),
                forager_hysteresis: None,
                forager_ranking_ready: Default::default(),
            }
        }

        fn side_orders(
            out: &OrchestratorOutput,
            symbol_idx: usize,
            pside: PositionSide,
        ) -> (Vec<ExecutableOrder>, Vec<ExecutableOrder>) {
            let (closes, entries) = out
                .orders
                .iter()
                .filter(|o| o.symbol_idx == symbol_idx && o.pside == pside)
                .cloned()
                .partition(|o| is_close_order_type(o.order_type));
            (closes, entries)
        }

        fn close_row(
            out: &OrchestratorOutput,
            symbol_idx: usize,
            pside: PositionSide,
        ) -> CloseAvailabilityDiagnostic {
            let rows: Vec<_> = out
                .diagnostics
                .close_availability
                .iter()
                .filter(|row| row.symbol_idx == symbol_idx && row.pside == pside)
                .cloned()
                .collect();
            assert_eq!(rows.len(), 1, "expected one close_availability row: {rows:?}");
            rows[0].clone()
        }

        #[test]
        fn degraded_close_floors_long_and_short_at_threshold_when_trailing_unavailable() {
            let mut symbol = degraded_close_symbol(0, |_| {});
            symbol.long.trailing_available = false;
            symbol.short.trailing_available = false;
            let out = super::compute_ideal_orders(&degraded_close_input(vec![symbol])).unwrap();

            for (pside, order_type, price, qty) in [
                (PositionSide::Long, OrderType::CloseGridLong, 102.0, -1.0),
                (PositionSide::Short, OrderType::CloseGridShort, 98.0, 1.0),
            ] {
                let (closes, entries) = side_orders(&out, 0, pside);
                assert_eq!(closes.len(), 1, "{pside:?} closes: {closes:?}");
                assert_eq!(closes[0].order_type, order_type);
                assert!((closes[0].price - price).abs() < 1e-9, "{closes:?}");
                assert!((closes[0].qty - qty).abs() < 1e-9, "{closes:?}");
                assert!(!entries.is_empty(), "degraded closes keep {pside:?} entries");
                let row = close_row(&out, 0, pside);
                assert_eq!(row.status, CloseAvailabilityStatus::EvaluatedWithOrders);
                assert!(row.degraded_threshold_only);
                assert!(!row.entries_suppressed);
            }
            assert!(out.diagnostics.warnings.contains(
                &OrchestratorWarning::StrategyInputUnavailable {
                    symbol_idx: 0,
                    pside: PositionSide::Long,
                    scope: StrategyInputScope::StrategyOrders,
                }
            ));
        }

        #[test]
        fn underwater_wel_reduction_is_separate_from_degraded_take_profit() {
            let mut symbol = degraded_close_symbol(0, |_| {});
            symbol.long.trailing_available = false;
            symbol.long.position.size = 6.0;
            symbol.long.bot_params.wallet_exposure_limit_ratio = 0.4;
            symbol.long.bot_params.risk_wel_enforcer_threshold_ratio = 1.0;
            symbol.order_book = OrderBook { bid: 94.0, ask: 95.0 };
            let output = super::compute_ideal_orders(&degraded_close_input(vec![symbol])).unwrap();
            let (closes, _) = side_orders(&output, 0, PositionSide::Long);
            assert!(close_row(&output, 0, PositionSide::Long).degraded_threshold_only);
            assert!(closes.iter().any(|o| o.order_type == OrderType::CloseGridLong
                && o.price == 102.0 && o.execution_type == ExecutionType::Limit), "{closes:?}");
            assert!(closes.iter().any(|o| o.order_type == OrderType::CloseAutoReduceWelLong
                && o.price < 100.0), "{closes:?}");
            assert!(closes.iter().map(|o| o.qty.abs()).sum::<f64>() <= 6.0);
        }

        #[test]
        fn degraded_close_never_crosses_the_touch() {
            let mut symbol = degraded_close_symbol(0, |_| {});
            symbol.long.trailing_available = false;
            symbol.order_book = OrderBook {
                bid: 104.9,
                ask: 105.0,
            };
            let mut input = degraded_close_input(vec![symbol]);
            input.global.market_orders_allowed = true;
            input.global.market_order_near_touch_fraction = 0.5;
            let out = super::compute_ideal_orders(&input).unwrap();
            let (closes, _) = side_orders(&out, 0, PositionSide::Long);
            assert_eq!(closes.len(), 1, "{closes:?}");
            assert_eq!(closes[0].execution_type, ExecutionType::Limit);
            assert_eq!(closes[0].order_type, OrderType::CloseGridLong);
            assert!((closes[0].price - 105.0).abs() < 1e-9, "{closes:?}");

            let mut symbol = degraded_close_symbol(0, |_| {});
            symbol.short.trailing_available = false;
            symbol.order_book = OrderBook {
                bid: 95.0,
                ask: 95.1,
            };
            let mut input = degraded_close_input(vec![symbol]);
            input.global.market_orders_allowed = true;
            input.global.market_order_near_touch_fraction = 0.5;
            let out = super::compute_ideal_orders(&input).unwrap();
            let (closes, _) = side_orders(&out, 0, PositionSide::Short);
            assert_eq!(closes.len(), 1, "{closes:?}");
            assert_eq!(closes[0].execution_type, ExecutionType::Limit);
            assert_eq!(closes[0].order_type, OrderType::CloseGridShort);
            assert!((closes[0].price - 95.0).abs() < 1e-9, "{closes:?}");
        }

        #[test]
        fn nonpositive_threshold_marks_close_unavailable_and_suppresses_only_that_side() {
            for threshold_base in [0.0, -0.01] {
                let mut target = degraded_close_symbol(0, |params| {
                    params.close.threshold_base = threshold_base;
                });
                target.long.trailing_available = false;
                let control = degraded_close_symbol(1, |params| {
                    params.close.threshold_base = threshold_base;
                });
                let out = super::compute_ideal_orders(&degraded_close_input(vec![target, control]))
                    .unwrap();

                let (closes, entries) = side_orders(&out, 0, PositionSide::Long);
                assert!(closes.is_empty(), "{closes:?}");
                assert!(entries.is_empty(), "entries must be suppressed: {entries:?}");
                let row = close_row(&out, 0, PositionSide::Long);
                assert_eq!(row.status, CloseAvailabilityStatus::CloseUnavailable);
                assert!(!row.degraded_threshold_only);
                assert!(row.entries_suppressed);

                // Opposite side and the other symbol keep their ordinary intent.
                for (symbol_idx, pside) in [
                    (0, PositionSide::Short),
                    (1, PositionSide::Long),
                    (1, PositionSide::Short),
                ] {
                    let (_, entries) = side_orders(&out, symbol_idx, pside);
                    assert!(!entries.is_empty(), "{symbol_idx} {pside:?} lost entries");
                    let row = close_row(&out, symbol_idx, pside);
                    assert_ne!(row.status, CloseAvailabilityStatus::CloseUnavailable);
                    assert!(!row.entries_suppressed);
                }
            }
        }

        #[test]
        fn degraded_close_uses_the_current_held_exposure() {
            // A nonpositive base can still yield a positive current threshold.
            let mut symbol = degraded_close_symbol(0, |params| {
                params.close.threshold_base = -0.01;
                params.close.threshold_exposure_ratio_slope = 1.0;
            });
            symbol.long.trailing_available = false;
            symbol.long.position.size = 5.0;
            let out = super::compute_ideal_orders(&degraded_close_input(vec![symbol])).unwrap();
            let (closes, _) = side_orders(&out, 0, PositionSide::Long);
            assert_eq!(closes.len(), 1);
            assert!(closes[0].price > 100.0);
            assert!(close_row(&out, 0, PositionSide::Long).degraded_threshold_only);
        }

        #[test]
        fn missing_close_ema_marks_close_unavailable_and_suppresses_entries() {
            // Close threshold consumes a 1m log-range EMA span the bundle lacks.
            let mut symbol = degraded_close_symbol(0, |params| {
                params.log_range_ema_span_minutes = 30.0;
                params.close.retracement_base = 0.0;
                params.close.threshold_log_range_1m_slope = 0.5;
            });
            symbol.allow_missing_strategy_inputs = true;
            let out = super::compute_ideal_orders(&degraded_close_input(vec![symbol])).unwrap();
            for pside in [PositionSide::Long, PositionSide::Short] {
                let (closes, entries) = side_orders(&out, 0, pside);
                assert!(closes.is_empty(), "{pside:?}: {closes:?}");
                assert!(entries.is_empty(), "{pside:?}: {entries:?}");
                let row = close_row(&out, 0, pside);
                assert_eq!(row.status, CloseAvailabilityStatus::CloseUnavailable);
                assert!(row.entries_suppressed);
            }

            // The degraded fallback also fails closed when its threshold EMA is missing.
            let mut symbol = degraded_close_symbol(0, |params| {
                params.log_range_ema_span_minutes = 30.0;
                params.close.threshold_log_range_1m_slope = 0.5;
            });
            symbol.allow_missing_strategy_inputs = true;
            symbol.long.trailing_available = false;
            let out = super::compute_ideal_orders(&degraded_close_input(vec![symbol])).unwrap();
            let (closes, entries) = side_orders(&out, 0, PositionSide::Long);
            assert!(closes.is_empty() && entries.is_empty(), "{:?}", out.orders);
            assert_eq!(
                close_row(&out, 0, PositionSide::Long).status,
                CloseAvailabilityStatus::CloseUnavailable
            );
        }

        #[test]
        fn missing_ema_anchor_close_ema_marks_close_unavailable() {
            let mut symbol = make_basic_symbol(0);
            let ea = crate::strategies::EmaAnchorParams {
                ema_span_0_minutes: 10.0,
                ema_span_1_minutes: 20.0,
                offset_base: 0.001,
                base_qty_fraction: 0.1,
                ..Default::default()
            };
            symbol.long.parsed_strategy_params = Some(StrategyParams::EmaAnchor(ea));
            symbol.short.parsed_strategy_params = Some(StrategyParams::EmaAnchor(ea));
            symbol.emas.m1.close.clear();
            symbol.allow_missing_strategy_inputs = true;
            symbol.long.position = Position {
                size: 1.0,
                price: 100.0,
            };
            let mut input = degraded_close_input(vec![symbol]);
            input.global.strategy_kind = StrategyKind::EmaAnchor;
            let out = super::compute_ideal_orders(&input).unwrap();
            let (closes, entries) = side_orders(&out, 0, PositionSide::Long);
            assert!(entries.is_empty(), "{entries:?}");
            assert!(
                closes.iter().all(|o| o.order_type != OrderType::CloseEmaAnchorLong),
                "{closes:?}"
            );
            let row = close_row(&out, 0, PositionSide::Long);
            assert_eq!(row.status, CloseAvailabilityStatus::CloseUnavailable);
        }

        #[test]
        fn available_trailing_output_is_unchanged_by_the_degraded_contract() {
            let mut symbol = degraded_close_symbol(0, |_| {});
            symbol.long.trailing = TrailingPriceBundle {
                min_since_open: 100.0,
                max_since_min: 104.0,
                max_since_open: 104.0,
                min_since_max: 101.0,
            };
            let input = degraded_close_input(vec![symbol.clone()]);
            let out = super::compute_ideal_orders(&input).unwrap();
            let (closes, entries) = side_orders(&out, 0, PositionSide::Long);
            assert_eq!(closes.len(), 1, "{closes:?}");
            assert_eq!(closes[0].order_type, OrderType::CloseTrailingLong);
            assert!(!entries.is_empty());
            let row = close_row(&out, 0, PositionSide::Long);
            assert_eq!(row.status, CloseAvailabilityStatus::EvaluatedWithOrders);
            assert!(!row.degraded_threshold_only && !row.entries_suppressed);

            // The replay path emits identical orders and no live-only rows.
            let mut workspace = OrchestratorWorkspace::default();
            let replay =
                super::compute_ideal_orders_with_workspace(&input, &mut workspace).unwrap();
            assert!(replay.diagnostics.close_availability.is_empty());
            assert_eq!(
                serde_json::to_value(&replay.orders).unwrap(),
                serde_json::to_value(&out.orders).unwrap()
            );

            // Unmet trailing retracement: no close, but the branch was evaluated.
            symbol.long.trailing.min_since_max = 104.0;
            let out = super::compute_ideal_orders(&degraded_close_input(vec![symbol])).unwrap();
            let (closes, entries) = side_orders(&out, 0, PositionSide::Long);
            assert!(closes.is_empty(), "{closes:?}");
            assert!(!entries.is_empty());
            assert_eq!(
                close_row(&out, 0, PositionSide::Long).status,
                CloseAvailabilityStatus::EvaluatedNone
            );
        }
    }
}

pub use core::*;
