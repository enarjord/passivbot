//! Compact GPU observations, finalized by the ordinary Rust core metric owner.
//!
//! The packet adds midnight closes only for an exact median. Order and shader writes
//! are generated here; Python must not duplicate its layout or metric formulas.

use crate::core_metrics::{
    CoreMetrics, CoreMetricsResult, CoreMetricsSummary, DailySummary, EquitySummary,
    EvaluationWindow, ExposureSummary, FillSummary, Finalization, HoldingSummary, HslSummary,
    Metric, MetricRequest, CORE_METRIC_DEFINITION_VERSION, DAY_MS, METRIC_CATALOG, MINUTE_MS,
};

// One table supplies the shader ABI, host indices, and names used in errors.
macro_rules! observation_fields {
    ($($index:ident = $offset:literal => $name:literal,)+) => {
        $(const $index: usize = $offset;)+
        pub const OBSERVATION_FIELDS: &[&str] = &[$($name,)+];

        #[cfg(test)]
        #[test]
        fn observation_field_indices_match_packet_order() {
            $(assert_eq!(OBSERVATION_FIELDS[$index], $name);)+
        }
    };
}

observation_fields! {
    START_STEP = 0 => "start_step",
    END_STEP = 1 => "end_step",
    INITIAL_EQUITY = 2 => "initial_equity",
    LAST_EQUITY = 3 => "last_equity",
    MINUTE_COUNT = 4 => "minute_count",
    CLOCK_INVALID = 5 => "clock_invalid",
    EQUITY_INVALID = 6 => "equity_invalid",
    EQUITY_NONPOSITIVE = 7 => "equity_nonpositive",
    DRAWDOWN_SUM = 8 => "drawdown_sum",
    DRAWDOWN_SQUARES = 9 => "drawdown_squares",
    DRAWDOWN_MAX = 10 => "drawdown_max",
    RECOVERY_MAX_STEPS = 11 => "recovery_max_steps",
    EW_LOG_SUM = 12 => "ew_log_sum",
    EW_DAYS_SUM = 13 => "ew_days_sum",
    EW_INVALID = 14 => "ew_invalid",
    DAILY_FIRST_STEP = 15 => "daily_first_step",
    DAILY_LAST_STEP = 16 => "daily_last_step",
    DAILY_COUNT = 17 => "daily_count",
    DAILY_MEAN = 18 => "daily_mean",
    DAILY_M2 = 19 => "daily_m2",
    DAILY_DOWNSIDE_SQUARES = 20 => "daily_downside_squares",
    DAILY_GAINS = 21 => "daily_gains",
    DAILY_LOSSES = 22 => "daily_losses",
    DAILY_INVALID = 23 => "daily_invalid",
    FILL_COUNT = 24 => "fill_count",
    LAST_FILL_STEP = 25 => "last_fill_step",
    FILL_GAP_MAX_STEPS = 26 => "fill_gap_max_steps",
    FILL_GAP_HOURS_SQUARED_SUM = 27 => "fill_gap_hours_squared_sum",
    FILL_INVALID = 28 => "fill_invalid",
    TURNOVER_SUM = 29 => "turnover_sum",
    TURNOVER_INVALID = 30 => "turnover_invalid",
    REALIZED_PROFIT = 31 => "realized_profit",
    REALIZED_LOSS = 32 => "realized_loss",
    REALIZED_INVALID = 33 => "realized_invalid",
    HOLDING_COUNT = 34 => "holding_count",
    HOLDING_SUM_HOURS = 35 => "holding_sum_hours",
    HOLDING_SUM_SQUARES = 36 => "holding_sum_squares",
    HOLDING_MAX_HOURS = 37 => "holding_max_hours",
    HOLDING_INVALID = 38 => "holding_invalid",
    EXPOSURE_COUNT = 39 => "exposure_count",
    GROSS_SQUARES = 40 => "gross_squares",
    GROSS_MAX = 41 => "gross_max",
    GROSS_INVALID = 42 => "gross_invalid",
    UTILIZATION_LONG_SUM = 43 => "utilization_long_sum",
    UTILIZATION_SHORT_SUM = 44 => "utilization_short_sum",
    UTILIZATION_LONG_INVALID = 45 => "utilization_long_invalid",
    UTILIZATION_SHORT_INVALID = 46 => "utilization_short_invalid",
    NET_PROFIT_LONG = 47 => "net_profit_long",
    NET_PROFIT_SHORT = 48 => "net_profit_short",
    HSL_ENABLED = 49 => "hsl_enabled",
    HSL_TRIGGER_COUNT = 50 => "hsl_trigger_count",
    HSL_EPISODE_COUNT = 51 => "hsl_episode_count",
    HSL_EPISODE_SUM = 52 => "hsl_episode_sum",
    HSL_EPISODE_MAX = 53 => "hsl_episode_max",
    HSL_EPISODE_INVALID = 54 => "hsl_episode_invalid",
    HSL_RED_STEPS = 55 => "hsl_red_steps",
    HSL_OBSERVED_STEPS = 56 => "hsl_observed_steps",
    HSL_INVALID = 57 => "hsl_invalid",
    LIQUIDATED = 58 => "liquidated",
    PEAK_RECOVERY_TAIL_CENSORED = 59 => "peak_recovery_tail_censored",
}

pub fn observation_catalog() -> serde_json::Value {
    let bits = METRIC_CATALOG
        .iter()
        .map(|entry| (entry.name, 1u32 << entry.metric as u8))
        .collect::<std::collections::BTreeMap<_, _>>();
    serde_json::json!({"definition_version": CORE_METRIC_DEFINITION_VERSION,
        "fields": OBSERVATION_FIELDS, "metric_bits": bits})
}

/// One tail slot per block of 1440 observations covers any UTC origin.
pub fn packet_columns(median: bool, bars: usize) -> usize {
    OBSERVATION_FIELDS.len()
        + if median {
            bars.div_ceil((DAY_MS / MINUTE_MS) as usize)
        } else {
            0
        }
}

pub fn shader_source() -> String {
    let fields = OBSERVATION_FIELDS
        .iter()
        .map(|name| format!("    float {name};\n"))
        .collect::<String>();
    let initialize = OBSERVATION_FIELDS
        .iter()
        .map(|name| format!("    s.{name} = 0.0f;\n"))
        .collect::<String>();
    let writes = OBSERVATION_FIELDS
        .iter()
        .enumerate()
        .map(|(index, name)| format!("    output[offset + {index}] = s.{name};\n"))
        .collect::<String>();
    let ids = [
        ("CAGR", Metric::Cagr),
        ("VOLATILITY", Metric::Volatility),
        ("SHARPE", Metric::Sharpe),
        ("SORTINO", Metric::Sortino),
        ("OMEGA", Metric::Omega),
        ("DRAWDOWN", Metric::DrawdownMax),
        ("ULCER", Metric::Ulcer),
        ("PAIN", Metric::Pain),
        ("EW", Metric::CagrEw),
        ("MEDIAN", Metric::CagrMedian),
        ("RECOVERY", Metric::PeakRecoveryMax),
        ("TURNOVER", Metric::Turnover),
        ("FILL_GAP_MEAN", Metric::FillGapTimeWeightedMean),
        ("LOSS_PROFIT", Metric::LossProfit),
        ("GROSS_RMS", Metric::GrossExposureRms),
        ("GROSS_MAX", Metric::GrossExposureMax),
        ("UTIL_LONG", Metric::PositionUtilizationLong),
        ("UTIL_SHORT", Metric::PositionUtilizationShort),
        ("HOLD_MAX", Metric::HoldingMax),
        ("HOLD_MEAN", Metric::HoldingTimeWeightedMean),
    ]
    .into_iter()
    .map(|(name, metric)| format!("#define CORE_ID_{name} {}\n", metric as u8))
    .collect::<String>();
    format!(
        "{ids}\n#define CORE_GPU_PACKET_COLS {}\n{}",
        OBSERVATION_FIELDS.len(),
        include_str!("gpu/mps_core_metrics.metal")
            .replace("// CORE_OBSERVATION_FIELDS", &fields)
            .replace("// CORE_INITIALIZE_FIELDS", &initialize)
            .replace("// CORE_WRITE_FIELDS", &writes)
    )
}

struct Packet<'a>(&'a [f32]);
impl Packet<'_> {
    fn get(&self, index: usize) -> f64 {
        self.0[index] as f64
    }
    fn count(&self, index: usize) -> Result<u64, String> {
        let value = self.get(index);
        if value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value <= (1u64 << 24) as f64
        {
            Ok(value as u64)
        } else {
            Err(format!(
                "invalid GPU integer observation {}",
                OBSERVATION_FIELDS[index]
            ))
        }
    }
    fn flag(&self, index: usize) -> Result<bool, String> {
        match self.get(index) {
            0.0 => Ok(false),
            1.0 => Ok(true),
            _ => Err(format!("invalid GPU flag {}", OBSERVATION_FIELDS[index])),
        }
    }
    fn timestamp(&self, index: usize, origin: u64, interval: u64) -> Result<u64, String> {
        self.count(index)?
            .checked_mul(interval)
            .and_then(|x| origin.checked_add(x))
            .ok_or_else(|| format!("GPU clock overflow for {}", OBSERVATION_FIELDS[index]))
    }
    fn optional_timestamp(
        &self,
        index: usize,
        origin: u64,
        interval: u64,
    ) -> Result<Option<u64>, String> {
        if self.get(index) == -1.0 {
            Ok(None)
        } else {
            self.timestamp(index, origin, interval).map(Some)
        }
    }
    fn duration(&self, index: usize, interval: u64) -> Result<u64, String> {
        self.count(index)?
            .checked_mul(interval)
            .ok_or_else(|| format!("GPU duration overflow for {}", OBSERVATION_FIELDS[index]))
    }
}

/// Each row is an immutable, completed packet from one actual GPU replay.
/// Returns the parsed metric request and typed core results; the Python boundary only flattens their values
/// and status metadata, without changing arithmetic or unavailability policy.
pub fn finalize_observations(
    values: &[f32],
    batch_size: usize,
    packet_width: usize,
    metric_names: &[String],
    origin_timestamp_ms: u64,
    observation_interval_ms: u64,
    intended_end_timestamp_ms: u64,
    ew_half_life_days: Option<f64>,
    median_window_days: usize,
    hsl_effective_policy_enabled: Option<&[bool]>,
) -> Result<(MetricRequest, Vec<(CoreMetricsResult, bool)>), String> {
    if observation_interval_ms != MINUTE_MS {
        return Err("core GPU metric observations currently require 1m replay".into());
    }
    let request = MetricRequest::from_names(metric_names.iter().map(String::as_str))?;
    let median = request.contains(Metric::CagrMedian);
    let expected_width = if median {
        let span = intended_end_timestamp_ms
            .checked_sub(origin_timestamp_ms)
            .ok_or("GPU end precedes origin")?;
        if origin_timestamp_ms % MINUTE_MS != 0 || span % MINUTE_MS != 0 {
            return Err("GPU median observations require UTC minute boundaries".into());
        }
        packet_columns(true, (span / MINUTE_MS + 1) as usize)
    } else {
        OBSERVATION_FIELDS.len()
    };
    if packet_width != expected_width {
        return Err("GPU core observation packet width mismatch".into());
    }
    if values.len()
        != batch_size
            .checked_mul(packet_width)
            .ok_or("GPU observation shape overflow")?
    {
        return Err("invalid GPU core observation packet shape".into());
    }
    if hsl_effective_policy_enabled.is_some_and(|flags| flags.len() != batch_size) {
        return Err("GPU effective HSL policy flag count differs from candidate count".into());
    }
    let results = values
        .chunks_exact(packet_width)
        .enumerate()
        .map(|(index, row)| {
            let p = Packet(row);
            let start = p.timestamp(START_STEP, origin_timestamp_ms, observation_interval_ms)?;
            let end = p.timestamp(END_STEP, origin_timestamp_ms, observation_interval_ms)?;
            // Slot zero is the first UTC midnight at or after the data origin.
            // Ignore warmup and the unevaluated tail of early-terminated replays.
            let mut median_closes = Vec::new();
            if median && start <= end && end <= intended_end_timestamp_ms {
                let origin_day = origin_timestamp_ms.div_ceil(DAY_MS);
                let first = (start.div_ceil(DAY_MS) - origin_day) as usize;
                let limit = (end / DAY_MS + 1 - origin_day) as usize;
                median_closes.extend(
                    row[OBSERVATION_FIELDS.len()..][first..limit]
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            let summary = CoreMetricsSummary {
                median_closes,
                equity: EquitySummary {
                    end_timestamp_ms: end,
                    final_strategy_equity: p.get(LAST_EQUITY),
                    observation_count: p.count(MINUTE_COUNT)?,
                    clock_valid: !p.flag(CLOCK_INVALID)?,
                    all_equity_finite: !p.flag(EQUITY_INVALID)?,
                    all_equity_positive: !p.flag(EQUITY_NONPOSITIVE)?,
                    drawdown_sum: p.get(DRAWDOWN_SUM),
                    drawdown_squares: p.get(DRAWDOWN_SQUARES),
                    drawdown_max: p.get(DRAWDOWN_MAX),
                    recovery_max_ms: p.duration(RECOVERY_MAX_STEPS, observation_interval_ms)?,
                    peak_recovery_tail_censored: Some(p.flag(PEAK_RECOVERY_TAIL_CENSORED)?),
                    ew_log_sum: p.get(EW_LOG_SUM),
                    ew_days_sum: p.get(EW_DAYS_SUM),
                    ew_valid: !p.flag(EW_INVALID)?,
                },
                daily: DailySummary {
                    first_close_timestamp_ms: p.optional_timestamp(
                        DAILY_FIRST_STEP,
                        origin_timestamp_ms,
                        observation_interval_ms,
                    )?,
                    last_close_timestamp_ms: p.optional_timestamp(
                        DAILY_LAST_STEP,
                        origin_timestamp_ms,
                        observation_interval_ms,
                    )?,
                    return_count: p.count(DAILY_COUNT)?,
                    mean: p.get(DAILY_MEAN),
                    m2: p.get(DAILY_M2),
                    downside_squares: p.get(DAILY_DOWNSIDE_SQUARES),
                    gains: p.get(DAILY_GAINS),
                    losses: p.get(DAILY_LOSSES),
                    valid: !p.flag(DAILY_INVALID)?,
                },
                fills: FillSummary {
                    count: p.count(FILL_COUNT)?,
                    last_timestamp_ms: p.timestamp(
                        LAST_FILL_STEP,
                        origin_timestamp_ms,
                        observation_interval_ms,
                    )?,
                    max_gap_ms: p.duration(FILL_GAP_MAX_STEPS, observation_interval_ms)?,
                    gap_hours_squared_sum: p.get(FILL_GAP_HOURS_SQUARED_SUM),
                    turnover_sum: p.get(TURNOVER_SUM),
                    realized_profit: p.get(REALIZED_PROFIT),
                    realized_loss: p.get(REALIZED_LOSS),
                    clock_valid: !p.flag(FILL_INVALID)?,
                    turnover_valid: !p.flag(TURNOVER_INVALID)?,
                    realized_valid: !p.flag(REALIZED_INVALID)?,
                },
                holding: HoldingSummary {
                    count: p.count(HOLDING_COUNT)?,
                    sum_hours: p.get(HOLDING_SUM_HOURS),
                    sum_squares: p.get(HOLDING_SUM_SQUARES),
                    max_hours: p.get(HOLDING_MAX_HOURS),
                    valid: !p.flag(HOLDING_INVALID)?,
                },
                exposure: ExposureSummary {
                    first_timestamp_ms: Some(start),
                    last_timestamp_ms: Some(end),
                    observation_count: p.count(EXPOSURE_COUNT)?,
                    gross_squares: p.get(GROSS_SQUARES),
                    gross_max: p.get(GROSS_MAX),
                    utilization_sums: [p.get(UTILIZATION_LONG_SUM), p.get(UTILIZATION_SHORT_SUM)],
                    clock_valid: !p.flag(CLOCK_INVALID)?,
                    gross_valid: !p.flag(GROSS_INVALID)?,
                    utilization_valid: [
                        !p.flag(UTILIZATION_LONG_INVALID)?,
                        !p.flag(UTILIZATION_SHORT_INVALID)?,
                    ],
                },
            };
            let state = CoreMetrics::from_summary(
                request,
                EvaluationWindow {
                    start_timestamp_ms: start,
                    intended_end_timestamp_ms,
                },
                p.get(INITIAL_EQUITY),
                ew_half_life_days,
                median_window_days,
                observation_interval_ms,
                summary,
            )?;
            // Producer arithmetic overflow is an unavailable selected quantity, not
            // a reason to discard unrelated metrics from the same factual replay.
            let triggers = p.count(HSL_TRIGGER_COUNT).ok();
            let episodes = p.count(HSL_EPISODE_COUNT).ok();
            let controller_enabled = p.flag(HSL_ENABLED)?;
            let policy_enabled =
                hsl_effective_policy_enabled.map_or(controller_enabled, |flags| flags[index]);
            if controller_enabled && !policy_enabled {
                return Err(
                    "GPU active HSL controller contradicts effective policy metadata".into(),
                );
            }
            let mut observed_duration = p.duration(HSL_OBSERVED_STEPS, observation_interval_ms)?;
            if policy_enabled && !controller_enabled {
                // Effective enabled zero-slot scopes are known inactive for this
                // flat-start replay. Metric coverage follows the verified NAV
                // clock independently of the packed trading controller bit.
                if triggers != Some(0)
                    || episodes != Some(0)
                    || p.get(HSL_RED_STEPS) != 0.0
                    || observed_duration != 0
                {
                    return Err("GPU inactive HSL scopes contain controller activity".into());
                }
                observed_duration = end
                    .checked_sub(start)
                    .ok_or("GPU HSL clock precedes baseline")?;
            }
            let finalization = Finalization {
                actual_end_timestamp_ms: end,
                net_side_profit_usd: [p.get(NET_PROFIT_LONG), p.get(NET_PROFIT_SHORT)],
                hsl: HslSummary {
                    enabled: policy_enabled,
                    trigger_count: triggers.unwrap_or(0),
                    execution_episode_count: episodes.unwrap_or(0),
                    execution_episode_count_valid: episodes.is_some(),
                    episode_loss_fraction_sum: p.get(HSL_EPISODE_SUM),
                    episode_loss_fraction_max: p.get(HSL_EPISODE_MAX),
                    episode_loss_valid: episodes.is_some() && !p.flag(HSL_EPISODE_INVALID)?,
                    red_duration_ms: p.duration(HSL_RED_STEPS, observation_interval_ms)?,
                    observed_duration_ms: observed_duration,
                    observation_valid: triggers.is_some() && !p.flag(HSL_INVALID)?,
                },
            };
            Ok((state.finish(finalization), p.flag(LIQUIDATED)?))
        })
        .collect::<Result<_, String>>()?;
    Ok((request, results))
}
