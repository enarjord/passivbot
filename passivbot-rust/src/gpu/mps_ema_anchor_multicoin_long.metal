#include <metal_stdlib>
using namespace metal;

#ifndef PASSIVBOT_EXPOSURE_RMS_ENABLED
#define PASSIVBOT_EXPOSURE_RMS_ENABLED 0
#endif

// CUDA may place each candidate's mutable side state in block-owned storage.
// Metal and non-temporal replays retain their ordinary thread-local value.
#ifndef PASSIVBOT_GPU_SIDE_STATE
#define PASSIVBOT_GPU_SIDE_STATE(TYPE, NAME, SLOT) TYPE NAME
#endif

constant int MAX_COINS = 64;
constant int PARAM_COLS = 48;
constant int COIN_COLS = 15;
constant int OVERRIDE_COLS = 34;
constant int UNSTUCK_EMA_OVERRIDE_START = 28;
constant int ADAPTIVE_OVERRIDE_START = 30;
constant int HSL_OVERRIDE_START = 19;
constant int FORCED_ACTIVE_OVERRIDE_COL = 27;
constant int DAILY_COLS = 9 + 4 * 0 + 2 * 0;
constant int SCALAR_COLS = 62;
constant int FUSED_SCALAR_COLS = 67;

// PASSIVBOT_ADAPTIVE_TIMING

// PASSIVBOT_UNSTUCK_EMA_COMMON

// PASSIVBOT_HSL_COMMON

// PASSIVBOT_MULTICOIN_COMMON

inline float calc_ea_effective_offset(float base, float s1h, float s1m, float vol1h, float vol1m) {
    return base + fmax(0.0f, vol1h * s1h + vol1m * s1m);
}

inline float finalized_reducer_qty_with_ordinary(
    float psize, float ordinary_qty, float ordinary_price,
    float reducer_qty, float reducer_price,
    float qty_step, float min_qty, float min_cost, float c_mult
) {
    if (!(psize > 0.0f && reducer_qty > 0.0f && reducer_price > 0.0f)) {
        return 0.0f;
    }
    reducer_qty = fmin(psize, reducer_qty);
    float reducer_min = min_entry_qty(
        reducer_price, qty_step, min_qty, min_cost, c_mult
    );
    float kept_ordinary = ordinary_qty;
    if (kept_ordinary > 0.0f && ordinary_price > 0.0f) {
        float ordinary_min = min_entry_qty(
            ordinary_price, qty_step, min_qty, min_cost, c_mult
        );
        if (kept_ordinary + reducer_qty > psize) {
            kept_ordinary = fmax(
                round_step(psize - reducer_qty, qty_step), 0.0f
            );
        }
        if (kept_ordinary < ordinary_min) kept_ordinary = 0.0f;
    } else {
        kept_ordinary = 0.0f;
    }
    if (!(kept_ordinary > 0.0f)) {
        float remainder = fmax(
            round_step(psize - reducer_qty, qty_step), 0.0f
        );
        if (remainder > 0.0f && remainder < reducer_min) reducer_qty = psize;
    }
    return reducer_qty;
}

// One complete directional EMA portfolio. Keeping the mutable per-coin state
// behind one thread-local value lets a future fused kernel own long and short
// portfolios concurrently without changing the proven one-side candle loop.
struct EmaMulticoinSideState {
#if PASSIVBOT_UNSTUCK_EMA_ENABLED
    UnstuckEmaBand unstuck_ema[MAX_COINS];
#endif
    HslState hsl;
#if PASSIVBOT_HSL_COIN_SCOPES
    HslState coin_hsl[MAX_COINS];
#else
    HslState coin_hsl[1]; // Never indexed in aggregate-only or HSL-off replays.
#if !PASSIVBOT_HSL_DISABLED
    HslCoinRisk coin_risk[MAX_COINS];
#endif
#endif

    bool market_ema_bootstrapped[MAX_COINS];
    bool hourly_ema_bootstrapped[MAX_COINS];
    float ema0[MAX_COINS];
    float ema1[MAX_COINS];
    float ema2[MAX_COINS];
    float ema_residual[3][MAX_COINS];
    float volatility_1m[MAX_COINS];
    float volatility_1m_num[MAX_COINS];
    float volatility_1m_den[MAX_COINS];
    float volatility_1h[MAX_COINS];
    float volatility_1h_num[MAX_COINS];
    float volatility_1h_den[MAX_COINS];
    AdaptiveTiming adaptive[MAX_COINS];
    float effective_cooldown[MAX_COINS];
    float forager_volume_ema[MAX_COINS];
    float forager_log_range_ema[MAX_COINS];
    float psize[MAX_COINS];
    float pprice[MAX_COINS];
    float last_increase_k[MAX_COINS];
    float entry_qty[MAX_COINS];
    float close_qty[MAX_COINS];
    float secondary_close_qty[MAX_COINS];
    float twel_close_qty[MAX_COINS];
#if PASSIVBOT_UNSTUCK_ENABLED
    float unstuck_close_qty[MAX_COINS];
    float unstuck_close_allowance[MAX_COINS];
    float unstuck_close_wel[MAX_COINS];
    float unstuck_close_trigger[MAX_COINS];
#endif
    float position_open_k[MAX_COINS];
    float position_last_fill_k[MAX_COINS];
    float score[MAX_COINS];
    float contribution[MAX_COINS];
    float minimum_entry[MAX_COINS];
    int entry_tick[MAX_COINS];
    int close_tick[MAX_COINS];
    int secondary_close_tick[MAX_COINS];
    int twel_close_tick[MAX_COINS];
#if PASSIVBOT_UNSTUCK_ENABLED
    int unstuck_close_tick[MAX_COINS];
#endif
    bool entry_market[MAX_COINS];
    bool close_market[MAX_COINS];
    bool secondary_close_market[MAX_COINS];
    bool close_is_protective_reducer[MAX_COINS];
    bool close_is_unstuck_reducer[MAX_COINS];
    bool close_is_hsl_panic[MAX_COINS];
    uint close_hsl_origin[MAX_COINS];
    bool selected[MAX_COINS];
    bool incumbent[MAX_COINS];
    bool survivor[MAX_COINS];
    bool entry_candidate[MAX_COINS];
    int max_tradable_seen;
    float alpha0_coin[MAX_COINS];
    float alpha1_coin[MAX_COINS];
    float alpha2_coin[MAX_COINS];
    float alpha_1h_coin[MAX_COINS];
    float alpha_1m_coin[MAX_COINS];
#if PASSIVBOT_HSL_COIN_SCOPES
    float coin_realized_pnl[MAX_COINS];
#else
    float coin_realized_pnl[1];
#endif
};

struct EmaMulticoinSideConfig {
    float unstuck_span0;
    float unstuck_span1;
    float base_qty_fraction;
    float ema_span_0_candles;
    float ema_span_1_candles;
    float alpha0;
    float alpha1;
    float alpha2;
    float entry_qty_exposure_coefficient;
    float offset_base;
    float inventory_offset_exposure_coefficient;
    float offset_log_range_1h_slope;
    float offset_log_range_1m_slope;
    float offset_log_range_ema_span_1h_candles;
    float offset_log_range_ema_span_candles;
    float alpha_1h;
    float alpha_1m;
    AdaptiveTiming adaptive;
    float cooldown_min;
    float twel;
    float forager_volume_ema_span_candles;
    float forager_log_range_ema_span_candles;
    float w_volume;
    float w_ready;
    float w_log_range;
    int n_positions;
    float allowance_fraction;
    bool scale_hsl_budget;
    bool twel_entry_gate_enabled;
    float twel_threshold;
    bool twel_enforcer_enabled;
    bool twel_enforcer_reduce_portfolio;
    bool unstuck_enabled;
    bool unstuck_ema_gating_enabled;
    float unstuck_ema_distance_fraction;
    float unstuck_loss_allowance_fraction;
    float unstuck_exposure_trigger_ratio;
    float alpha_forager_volume;
    float alpha_forager_log_range;
    HslState hsl_template;
    bool coin_hsl_mode;
};

// Shared fill accounting is separate from strategy-side state so a fused
// long+short kernel can apply both directional fill passes to one account and
// one chronology without reconstructing totals from directional summaries.
struct EmaMulticoinFillState {

    float fill_count;
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
    int hsl_fill_sequence;
#endif
    float fill_count_entry;
    float fill_count_long;

};

inline EmaMulticoinFillState init_ema_multicoin_fill_state() {
    EmaMulticoinFillState fills;

    fills.fill_count = 0.0f;
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
    fills.hsl_fill_sequence = 0;
#endif
    fills.fill_count_entry = 0.0f;
    fills.fill_count_long = 0.0f;

    return fills;
}

inline void record_ema_multicoin_volume(
    thread EmaMulticoinFillState& fills, thread JointPortfolioAccount& account,
    thread EmaMulticoinSideState& side, int coin, int step,
    float qty, float price, float balance, float c_mult
) {
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    core_record_notional(account.core, fabs(qty) * price * c_mult);
    account.core.fill_mark_price[coin] = price;
    account.core.fill_mark_step[coin] = float(step);
#endif
}


inline void record_ema_multicoin_close_fill(
    thread EmaMulticoinSideState& side,
    thread JointPortfolioAccount& account,
    thread EmaMulticoinFillState& fills,
    device float* coin_fill_counts,
    int candidate_index,
    int coin_count,
    int coin,
    int k,
    float gross_pnl,
    float net_pnl,
    float qty,
    float fill_price,
    float fill_fee,
    float actual_size_after,
    float position_price,
    bool short_side,
    bool is_hsl_panic,
    bool collect_coin_fill_counts,
    thread HslState* opposite_hsl = nullptr,
    bool opposite_has_position = false,
    bool at_bar_close = false
) {
    const int event_minute = k + (at_bar_close ? 1 : 0);
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    if (actual_size_after == 0.0f && side.position_open_k[coin] >= 0.0f)
        core_complete_holding(account.core, side.position_open_k[coin], float(event_minute));
#endif
#if !PASSIVBOT_HSL_DISABLED
    hsl_before_fill(side.hsl, account.balance, fill_price, event_minute, coin);
#endif

#if !PASSIVBOT_HSL_DISABLED
    const bool coin_hsl_mode = PASSIVBOT_HSL_COIN_SCOPES
        && side.hsl.signal_mode == HSL_SIGNAL_COIN;
    // Delist closes share a panic order label but are not controller executions.
    if (is_hsl_panic && !at_bar_close) {
        if (coin_hsl_mode) {
            record_hsl_panic_fill(
                side.coin_hsl[coin], net_pnl, account.balance, side.close_hsl_origin[coin]
            );
        } else if (side.hsl.signal_mode == HSL_SIGNAL_UNIFIED
                   && opposite_hsl != nullptr && !side.hsl.hsl_owner) {
            record_hsl_panic_fill(
                *opposite_hsl, net_pnl, account.balance, side.close_hsl_origin[coin]
            );
        } else {
            record_hsl_panic_fill(
                side.hsl, net_pnl, account.balance, side.close_hsl_origin[coin]
            );
        }
    }
#endif
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
    HslPairFact fact;
    fact.delta = short_side ? qty : -qty;
    fact.price = fill_price;
    fact.realized = gross_pnl;
    fact.fee = -fill_fee;
    hsl_pair_ring_capture(side.coin_hsl[coin].facts, fact, k,
        fills.hsl_fill_sequence++, short_side ? -actual_size_after : actual_size_after,
        actual_size_after == 0.0f ? 0.0f : position_price, short_side);
#endif
    record_realized_net(
        net_pnl, account,
        fills.fill_count,
        fills.fill_count_entry, fills.fill_count_long,
        float(event_minute), false, !short_side
    );
    if (collect_coin_fill_counts) {
        coin_fill_counts[candidate_index * coin_count + coin] += 1.0f;
    }
#if !PASSIVBOT_HSL_DISABLED
#if PASSIVBOT_HSL_COIN_SCOPES
    side.coin_realized_pnl[coin] += net_pnl;
#endif
    hsl_after_fill(side.hsl, account.balance, net_pnl, actual_size_after,
        position_price, fill_price, event_minute, coin);
    // The caller applies the position reduction immediately after accounting.
    // Test the pre-fill size so a complete close ends the episode before reentry.
    if (qty >= side.psize[coin]) {
        bool scope_has_position = false;
        if (!coin_hsl_mode) {
            for (int other_coin = 0; other_coin < coin_count; ++other_coin) {
                if (other_coin != coin && side.psize[other_coin] > 0.0f) {
                    scope_has_position = true;
                }
            }
        }
        thread HslState& controller = coin_hsl_mode ? side.coin_hsl[coin] : side.hsl;
        float realized_scope = coin_hsl_mode ? side.coin_realized_pnl[coin]
            : (short_side ? account.realized_pnl_short : account.realized_pnl_long);
        finish_hsl_scoped_episode_at_flat(
            controller, opposite_hsl, scope_has_position, opposite_has_position,
            account.balance, account.balance - account.realized_pnl_total,
            account.realized_pnl_total, realized_scope, float(k), 0.0f
        );
    }
#endif
}

inline EmaMulticoinSideConfig load_ema_multicoin_side_config(
    constant float* params,
    int po
) {
    EmaMulticoinSideConfig config;
    config.unstuck_span0 = params[po + 37];
    config.unstuck_span1 = params[po + 38];
    config.base_qty_fraction = params[po + 0];
    config.ema_span_0_candles = params[po + 1];
    config.ema_span_1_candles = params[po + 2];
    float span_c = sqrt(fmax(config.ema_span_0_candles * config.ema_span_1_candles, 1.0f));
    float span_lo = fmin(config.ema_span_0_candles, fmin(config.ema_span_1_candles, span_c));
    float span_hi = fmax(config.ema_span_0_candles, fmax(config.ema_span_1_candles, span_c));
    float span_mid = config.ema_span_0_candles + config.ema_span_1_candles + span_c - span_lo - span_hi;
    config.alpha0 = clamp(2.0f / (span_lo + 1.0f), 0.0f, 1.0f);
    config.alpha1 = clamp(2.0f / (span_mid + 1.0f), 0.0f, 1.0f);
    config.alpha2 = clamp(2.0f / (span_hi + 1.0f), 0.0f, 1.0f);
    config.entry_qty_exposure_coefficient = params[po + 3];
    config.offset_base = params[po + 4];
    config.inventory_offset_exposure_coefficient = params[po + 5];
    config.offset_log_range_1h_slope = params[po + 6];
    config.offset_log_range_1m_slope = params[po + 7];
    config.offset_log_range_ema_span_1h_candles = params[po + 8];
    config.offset_log_range_ema_span_candles = params[po + 9];
    config.alpha_1h = config.offset_log_range_ema_span_1h_candles > 0.0f
        ? 2.0f / (fmax(config.offset_log_range_ema_span_1h_candles, 1.0f) + 1.0f) : 0.0f;
    config.alpha_1m = config.offset_log_range_ema_span_candles > 0.0f
        ? clamp(2.0f / (config.offset_log_range_ema_span_candles + 1.0f), 0.0f, 1.0f) : 0.0f;
    config.cooldown_min = params[po + 10];
    config.adaptive = load_adaptive_timing(params, po + 39);
    config.twel = params[po + 11];
    config.forager_volume_ema_span_candles = params[po + 12];
    config.forager_log_range_ema_span_candles = params[po + 13];
    config.w_volume = params[po + 14];
    config.w_ready = params[po + 15];
    config.w_log_range = params[po + 16];
    float weight_sum = config.w_volume + config.w_ready + config.w_log_range + config.adaptive.score_weight;
    if (weight_sum > 0.0f) {
        config.w_volume /= weight_sum;
        config.w_ready /= weight_sum;
        config.w_log_range /= weight_sum;
        config.adaptive.score_weight /= weight_sum;
    } else {
        config.w_volume = 0.0f;
        config.w_ready = 1.0f;
        config.w_log_range = 0.0f;
    }
    config.n_positions = max(1, int(rint(params[po + 17])));
    config.allowance_fraction = params[po + 18];
    config.scale_hsl_budget = params[po + 19] > 0.5f;
    config.twel_entry_gate_enabled = params[po + 20] > 0.5f;
    config.twel_threshold = params[po + 21];
    config.twel_enforcer_enabled = params[po + 22] > 0.5f;
    config.twel_enforcer_reduce_portfolio = params[po + 23] > 0.5f;
    config.unstuck_enabled = params[po + 24] > 0.5f;
    config.unstuck_ema_gating_enabled = params[po + 25] > 0.5f;
    config.unstuck_ema_distance_fraction = params[po + 27];
    config.unstuck_loss_allowance_fraction = params[po + 28];
    config.unstuck_exposure_trigger_ratio = params[po + 29];
    config.alpha_forager_volume = config.forager_volume_ema_span_candles > 0.0f
        ? clamp(2.0f / (config.forager_volume_ema_span_candles + 1.0f), 0.0f, 1.0f)
        : 0.0f;
    config.alpha_forager_log_range = config.forager_log_range_ema_span_candles > 0.0f
        ? clamp(2.0f / (config.forager_log_range_ema_span_candles + 1.0f), 0.0f, 1.0f)
        : 0.0f;
    config.hsl_template = load_hsl(params, po, 30);
    config.hsl_template.slot_count = float(config.n_positions);
#if PASSIVBOT_HSL_DISABLED
    config.hsl_template.enabled = false;
#endif
    config.coin_hsl_mode = PASSIVBOT_HSL_COIN_SCOPES
        && config.hsl_template.signal_mode == HSL_SIGNAL_COIN;
    return config;
}

inline void init_ema_multicoin_side_state(
    thread EmaMulticoinSideState& side,
    thread const EmaMulticoinSideConfig& config,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    int coin_count
) {
    side.hsl = config.hsl_template;

    side.max_tradable_seen = 0;
    for (int c = 0; c < MAX_COINS; ++c) {
        float seed_close = c < coin_count ? coin_settings[c * COIN_COLS + 9] : 0.0f;
        float seed_volume = c < coin_count ? coin_settings[c * COIN_COLS + 10] : 0.0f;
#if PASSIVBOT_UNSTUCK_EMA_ENABLED
        side.unstuck_ema[c] = init_unstuck_ema_band(
            c < coin_count ? coin_override_or(coin_overrides, c, UNSTUCK_EMA_OVERRIDE_START, config.unstuck_span0) : config.unstuck_span0,
            c < coin_count ? coin_override_or(coin_overrides, c, UNSTUCK_EMA_OVERRIDE_START + 1, config.unstuck_span1) : config.unstuck_span1,
            seed_close
        );
#endif
        side.market_ema_bootstrapped[c] = false;
        side.hourly_ema_bootstrapped[c] = false;
        side.ema0[c] = seed_close;
        side.ema1[c] = seed_close;
        side.ema2[c] = seed_close;
        side.ema_residual[0][c] = 0.0f;
        side.ema_residual[1][c] = 0.0f;
        side.ema_residual[2][c] = 0.0f;
        side.volatility_1m[c] = 0.0f;
        side.volatility_1m_num[c] = 0.0f;
        side.volatility_1m_den[c] = 0.0f;
        side.volatility_1h[c] = 0.0f;
        side.volatility_1h_num[c] = 0.0f;
        side.volatility_1h_den[c] = 0.0f;
        side.forager_volume_ema[c] = seed_volume;
        side.forager_log_range_ema[c] = 0.0f;
        side.adaptive[c] = config.adaptive;
        side.effective_cooldown[c] = 0.0f;
        if (c < coin_count) {
            side.adaptive[c].minimum = coin_override_or(coin_overrides, c, ADAPTIVE_OVERRIDE_START, config.adaptive.minimum);
            side.adaptive[c].maximum = coin_override_or(coin_overrides, c, ADAPTIVE_OVERRIDE_START + 1, config.adaptive.maximum);
            side.adaptive[c].exposure_weight = coin_override_or(coin_overrides, c, ADAPTIVE_OVERRIDE_START + 2, config.adaptive.exposure_weight);
            side.adaptive[c].adverse_weight = coin_override_or(coin_overrides, c, ADAPTIVE_OVERRIDE_START + 3, config.adaptive.adverse_weight);
        }
        side.psize[c] = 0.0f;
        side.pprice[c] = 0.0f;
        side.last_increase_k[c] = -1.0e20f;
        side.entry_qty[c] = 0.0f;
        side.close_qty[c] = 0.0f;
        side.secondary_close_qty[c] = 0.0f;
        side.twel_close_qty[c] = 0.0f;
#if PASSIVBOT_UNSTUCK_ENABLED
        side.unstuck_close_qty[c] = 0.0f;
        side.unstuck_close_allowance[c] = 0.0f;
        side.unstuck_close_wel[c] = 0.0f;
        side.unstuck_close_trigger[c] = 0.0f;
#endif
        side.position_open_k[c] = -1.0f;
        side.position_last_fill_k[c] = -1.0f;
        side.score[c] = -INFINITY;
        side.contribution[c] = 0.0f;
        side.minimum_entry[c] = 0.0f;
        side.entry_tick[c] = 0;
        side.close_tick[c] = 0;
        side.secondary_close_tick[c] = 0;
        side.twel_close_tick[c] = 0;
#if PASSIVBOT_UNSTUCK_ENABLED
        side.unstuck_close_tick[c] = 0;
#endif
        side.entry_market[c] = false;
        side.close_market[c] = false;
        side.secondary_close_market[c] = false;
        side.close_is_protective_reducer[c] = false;
        side.close_is_unstuck_reducer[c] = false;
        side.close_is_hsl_panic[c] = false;
        side.close_hsl_origin[c] = 0u;
#if PASSIVBOT_HSL_COIN_SCOPES
        side.coin_realized_pnl[c] = 0.0f;
        side.coin_hsl[c] = config.hsl_template;
        if (config.coin_hsl_mode && c < coin_count) {
            apply_coin_hsl_overrides(
                side.coin_hsl[c], coin_overrides, c,
                OVERRIDE_COLS, HSL_OVERRIDE_START
            );
        } else {
            side.coin_hsl[c].enabled = false;
        }
#elif !PASSIVBOT_HSL_DISABLED
        side.coin_risk[c] = HslCoinRisk{0.0f, 0.0f, 0.0f, 1.0f};
#endif
        side.selected[c] = false;
        side.incumbent[c] = false;
        side.survivor[c] = false;
        side.entry_candidate[c] = false;
        if (c < coin_count) {
            float coin_span_a = coin_override_or(
                coin_overrides, c, 1, config.ema_span_0_candles
            );
            float coin_span_b = coin_override_or(
                coin_overrides, c, 2, config.ema_span_1_candles
            );
            float coin_span_c = sqrt(fmax(coin_span_a * coin_span_b, 1.0f));
            float coin_span_lo = fmin(coin_span_a, fmin(coin_span_b, coin_span_c));
            float coin_span_hi = fmax(coin_span_a, fmax(coin_span_b, coin_span_c));
            float coin_span_mid = coin_span_a + coin_span_b + coin_span_c
                - coin_span_lo - coin_span_hi;
            side.alpha0_coin[c] = clamp(
                2.0f / (coin_span_lo + 1.0f), 0.0f, 1.0f
            );
            side.alpha1_coin[c] = clamp(
                2.0f / (coin_span_mid + 1.0f), 0.0f, 1.0f
            );
            side.alpha2_coin[c] = clamp(
                2.0f / (coin_span_hi + 1.0f), 0.0f, 1.0f
            );
            float coin_span_1h = coin_override_or(
                coin_overrides, c, 8, config.offset_log_range_ema_span_1h_candles
            );
            float coin_span_1m = coin_override_or(
                coin_overrides, c, 9, config.offset_log_range_ema_span_candles
            );
            side.alpha_1h_coin[c] = coin_span_1h > 0.0f
                ? 2.0f / (fmax(coin_span_1h, 1.0f) + 1.0f) : 0.0f;
            side.alpha_1m_coin[c] = coin_span_1m > 0.0f
                ? clamp(2.0f / (coin_span_1m + 1.0f), 0.0f, 1.0f) : 0.0f;
        } else {
            side.alpha0_coin[c] = config.alpha0;
            side.alpha1_coin[c] = config.alpha1;
            side.alpha2_coin[c] = config.alpha2;
            side.alpha_1h_coin[c] = config.alpha_1h;
            side.alpha_1m_coin[c] = config.alpha_1m;
        }
    }
}

inline float accumulate_ema_multicoin_side_unrealized_pnl(
    thread const EmaMulticoinSideState& side,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    int k,
    int coin_count,
    bool short_side,
    float accumulator
) {
    for (int c = 0; c < coin_count; ++c) {
        int coin_offset = c * COIN_COLS;
        int bar_offset = (k * coin_count + c) * 4;
        float close = bars[bar_offset + 2];
        bool valid = k >= int(coin_settings[coin_offset + 6])
            && k <= int(coin_settings[coin_offset + 7])
            && isfinite(close);
        if (side.psize[c] > 0.0f && valid) {
            accumulator += side.psize[c]
                * coin_settings[coin_offset + 4]
                * (short_side
                    ? side.pprice[c] - close
                    : close - side.pprice[c]);
        }
    }
    return accumulator;
}

inline void update_ema_multicoin_side_indicators(
    thread EmaMulticoinSideState& side,
    thread const EmaMulticoinSideConfig& config,
    constant float* bars,
    constant float* hour_log_ranges,
    constant float* coin_settings ORGANILLO_ARGS,
    int k,
    int coin_count,
    constant float* coin_overrides,
    constant int* bootstrap_counts,
    bool planning_ready
) {
    for (int c = 0; c < coin_count; ++c) {
        const int coin_offset = c * COIN_COLS;
        const int bar_offset = (k * coin_count + c) * 4;
        const float high = bars[bar_offset + 0];
        const float low = bars[bar_offset + 1];
        const float close = bars[bar_offset + 2];
        const float volume = bars[bar_offset + 3];
        const int first_valid = int(coin_settings[coin_offset + 6]);
        const int last_valid = int(coin_settings[coin_offset + 7]);
        const bool valid = k >= first_valid && k <= last_valid
            && finite_positive(high) && finite_positive(low)
            && finite_positive(close);
        const float hour_range = hour_log_ranges[k * coin_count + c];
        if (hour_range >= 0.0f && side.alpha_1h_coin[c] > 0.0f) {
            side.volatility_1h[c] = update_bias_corrected_ema(
                hour_range, side.alpha_1h_coin[c], side.volatility_1h_num[c], side.volatility_1h_den[c]);
        }
        if (!valid) continue;
        update_adaptive_rms(side.adaptive[c], bars, k, first_valid, coin_count * 4, c * 4 + 2);
        float log_range = side.alpha_1m_coin[c] > 0.0f || config.alpha_forager_log_range > 0.0f
            ? log(high / low) : 0.0f;
#if PASSIVBOT_UNSTUCK_EMA_ENABLED
        update_unstuck_ema_band(side.unstuck_ema[c], close);
#endif
        advance_price_ema(
            side.ema0[c], side.ema_residual[0][c], close, side.alpha0_coin[c]
        );
        advance_price_ema(
            side.ema1[c], side.ema_residual[1][c], close, side.alpha1_coin[c]
        );
        advance_price_ema(
            side.ema2[c], side.ema_residual[2][c], close, side.alpha2_coin[c]
        );
        if (side.alpha_1m_coin[c] > 0.0f && high >= low) {
            side.volatility_1m[c] = update_bias_corrected_ema(
                log_range, side.alpha_1m_coin[c], side.volatility_1m_num[c], side.volatility_1m_den[c]);
        }
        if (config.alpha_forager_log_range > 0.0f) {
            side.forager_log_range_ema[c] = fma(
                config.alpha_forager_log_range,
                log_range - side.forager_log_range_ema[c],
                side.forager_log_range_ema[c]
            );
        }
        if (config.alpha_forager_volume > 0.0f) {
            float typical = (high + low + close) / 3.0f;
            float quote_volume = fmax(volume, 0.0f) * typical;
            side.forager_volume_ema[c] = fma(
                config.alpha_forager_volume,
                quote_volume - side.forager_volume_ema[c],
                side.forager_volume_ema[c]
            );
        }
        const bool can_bootstrap = planning_ready && k >= int(coin_settings[coin_offset + 8]);
        if (can_bootstrap && !side.hourly_ema_bootstrapped[c] && side.alpha_1h_coin[c] > 0.0f) {
            bool observed;
            side.volatility_1h[c] = bootstrap_bias_corrected_ema(
                bars, hour_log_ranges, k, first_valid, c, coin_count,
                coin_override_or(coin_overrides, c, 8, config.offset_log_range_ema_span_1h_candles), bootstrap_counts[c * 10 + 7], 3,
                side.volatility_1h_num[c], side.volatility_1h_den[c], observed);
            side.hourly_ema_bootstrapped[c] = observed;
        }
        if (can_bootstrap && !side.market_ema_bootstrapped[c]) {
            bool observed;
            side.ema0[c] = bootstrap_price_ema(
                bars, k, first_valid, c, coin_count, side.alpha0_coin[c],
                bootstrap_counts[c * 10 + 0], side.ema_residual[0][c]);
            side.ema1[c] = bootstrap_price_ema(
                bars, k, first_valid, c, coin_count, side.alpha1_coin[c],
                bootstrap_counts[c * 10 + 1], side.ema_residual[1][c]);
            side.ema2[c] = bootstrap_price_ema(
                bars, k, first_valid, c, coin_count, side.alpha2_coin[c],
                bootstrap_counts[c * 10 + 2], side.ema_residual[2][c]);
            if (side.alpha_1m_coin[c] > 0.0f)
                side.volatility_1m[c] = bootstrap_bias_corrected_ema(bars, hour_log_ranges, k, first_valid, c, coin_count,
                    coin_override_or(coin_overrides, c, 9, config.offset_log_range_ema_span_candles), bootstrap_counts[c * 10 + 6], 1,
                side.volatility_1m_num[c], side.volatility_1m_den[c], observed);
            if (config.alpha_forager_log_range > 0.0f)
                side.forager_log_range_ema[c] = bootstrap_market_ema(bars, hour_log_ranges, k, first_valid, c, coin_count,
                    config.forager_log_range_ema_span_candles, bootstrap_counts[c * 10 + 9], 1, observed);
            if (config.alpha_forager_volume > 0.0f)
                side.forager_volume_ema[c] = bootstrap_market_ema(bars, hour_log_ranges, k, first_valid, c, coin_count,
                    config.forager_volume_ema_span_candles, bootstrap_counts[c * 10 + 8], 2, observed);
#if PASSIVBOT_UNSTUCK_EMA_ENABLED
            const float u0 = coin_override_or(coin_overrides, c, UNSTUCK_EMA_OVERRIDE_START, config.unstuck_span0);
            const float u1 = coin_override_or(coin_overrides, c, UNSTUCK_EMA_OVERRIDE_START + 1, config.unstuck_span1);
            side.unstuck_ema[c].values.x = bootstrap_market_ema(bars, hour_log_ranges, k, first_valid, c, coin_count, u0, bootstrap_counts[c * 10 + 3], 0, observed);
            side.unstuck_ema[c].values.y = bootstrap_market_ema(bars, hour_log_ranges, k, first_valid, c, coin_count, u1, bootstrap_counts[c * 10 + 4], 0, observed);
            side.unstuck_ema[c].values.z = bootstrap_market_ema(bars, hour_log_ranges, k, first_valid, c, coin_count,
                sqrt(u0) * sqrt(u1), bootstrap_counts[c * 10 + 5], 0, observed);
#endif
            side.market_ema_bootstrapped[c] = true;
        }

    }
}

inline int count_ema_multicoin_tradable_coins(
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    int k,
    int coin_count,
    bool short_side,
    thread const float* psize
#ifdef PASSIVBOT_ORGANILLO
    , bool apply_eligibility = true
#endif
) {
    int tradable_count = 0;
    for (int c = 0; c < coin_count; ++c) {
        int coin_offset = c * COIN_COLS;
        int bar_offset = (k * coin_count + c) * 4;
        float close = bars[bar_offset + 2];
        float coin_wel = coin_override_or(coin_overrides, c, 11, -1.0f);
        if (k >= int(coin_settings[coin_offset + 8])
            && k <= int(coin_settings[coin_offset + 7])
            && finite_positive(close) && coin_wel != 0.0f
            && (psize[c] > 0.0f || passes_multicoin_age(coin_settings, coin_offset, k, short_side))

#ifdef PASSIVBOT_ORGANILLO
            && (!apply_eligibility || ORGANILLO_ALLOWED(k, c, coin_count))
#endif
        ) {
            tradable_count += 1;
        }
    }
    return tradable_count;
}

inline bool ema_multicoin_side_has_position(
    thread const EmaMulticoinSideState& side,
    int coin_count
) {
    for (int c = 0; c < coin_count; ++c) {
        if (side.psize[c] > 0.0f) return true;
    }
    return false;
}

inline bool ema_multicoin_side_held_marks_are_valid(
    thread const EmaMulticoinSideState& side,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    int k,
    int coin_count
) {
    for (int c = 0; c < coin_count; ++c) {
        if (!(side.psize[c] > 0.0f)) continue;
        int coin_offset = c * COIN_COLS;
        int bar_offset = (k * coin_count + c) * 4;
        if (!finite_positive(side.pprice[c])
            || !finite_positive(coin_settings[coin_offset + 4])) {
            return false;
        }
        if (k > int(coin_settings[coin_offset + 7])) continue;
        if (!isfinite(bars[bar_offset + 2])) return false;
    }
    return true;
}

inline bool ema_multicoin_side_has_blocking_orders(
    thread EmaMulticoinSideState& side,
    thread const EmaMulticoinSideConfig& config,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    int k,
    int coin_count
) {
    bool side_has_position = (PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode)
        ? false : ema_multicoin_side_has_position(side, coin_count);
    int side_mode = (PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode)
        ? 0 : hsl_mode(side.hsl, side_has_position);
    for (int c = 0; c < coin_count; ++c) {
        int coin_offset = c * COIN_COLS;
        int bar_offset = (k * coin_count + c) * 4;
        bool valid = k >= int(coin_settings[coin_offset + 6])
            && k <= int(coin_settings[coin_offset + 7])
            && finite_positive(bars[bar_offset + 2]);
        if (!valid) continue;
        int mode = (PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode)
            ? hsl_mode(side.coin_hsl[c], side.psize[c] > 0.0f)
            : side_mode;
        if (mode != 3 && (
                side.entry_qty[c] > 0.0f
                    || side.close_qty[c] > 0.0f
                    || side.secondary_close_qty[c] > 0.0f
            )) {
            return true;
        }
    }
    return false;
}

// Advance the complete dual-side HSL topology after both directional fill
// phases and before either side constructs the next orders. Unified and pside
// modes use the shared account controller; coin mode has one per coin/pside.
// Mixed signal modes fail closed. Reporting is sampled separately after delisting.
inline bool update_ema_multicoin_dual_side_hsl(
    thread EmaMulticoinSideState& long_side,
    thread const EmaMulticoinSideConfig& long_config,
    int long_effective_n_positions,
    thread EmaMulticoinSideState& short_side,
    thread const EmaMulticoinSideConfig& short_config,
    int short_effective_n_positions,
    thread const JointPortfolioAccount& account,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* long_coin_overrides,
    constant float* short_coin_overrides,
    int k,
    int coin_count,
    float starting_balance,
    float interval_ms
) {
    if (long_side.hsl.signal_mode != short_side.hsl.signal_mode) return false;
    if (long_config.coin_hsl_mode != short_config.coin_hsl_mode) return false;
    if (!ema_multicoin_side_held_marks_are_valid(
            long_side, bars, coin_settings ORGANILLO_PASS, k, coin_count
        ) || !ema_multicoin_side_held_marks_are_valid(
            short_side, bars, coin_settings ORGANILLO_PASS, k, coin_count
        )) {
        return false;
    }

    float long_unrealized = accumulate_ema_multicoin_side_unrealized_pnl(
        long_side, bars, coin_settings ORGANILLO_PASS, k, coin_count, false, 0.0f
    );
    float short_unrealized = accumulate_ema_multicoin_side_unrealized_pnl(
        short_side, bars, coin_settings ORGANILLO_PASS, k, coin_count, true, 0.0f
    );
    bool long_has_position = ema_multicoin_side_has_position(
        long_side, coin_count
    );
    bool short_has_position = ema_multicoin_side_has_position(
        short_side, coin_count
    );
    bool long_has_blocking_orders = ema_multicoin_side_has_blocking_orders(
        long_side, long_config, bars, coin_settings ORGANILLO_PASS, k, coin_count
    );
    bool short_has_blocking_orders = ema_multicoin_side_has_blocking_orders(
        short_side, short_config, bars, coin_settings ORGANILLO_PASS, k, coin_count
    );

    if (PASSIVBOT_HSL_COIN_SCOPES && long_config.coin_hsl_mode) {
        const bool long_active = long_effective_n_positions > 0;
        const bool short_active = short_effective_n_positions > 0;
        if (long_active || short_active) hsl_completed_marks(*long_side.hsl.replay, k);
        for (int c = 0; c < coin_count; ++c) {
            int coin_offset = c * COIN_COLS;
            int bar_offset = (k * coin_count + c) * 4;
            float close = bars[bar_offset + 2];
            float c_mult = coin_settings[coin_offset + 4];
            bool valid = k >= int(coin_settings[coin_offset + 6])
                && k <= int(coin_settings[coin_offset + 7])
                && finite_positive(close);
            float long_coin_unrealized = long_side.psize[c] > 0.0f
                    && valid
                ? long_side.psize[c] * c_mult
                    * (close - long_side.pprice[c])
                : 0.0f;
            float short_coin_unrealized = short_side.psize[c] > 0.0f
                    && valid
                ? short_side.psize[c] * c_mult
                    * (short_side.pprice[c] - close)
                : 0.0f;
            int long_mode = hsl_mode(
                long_side.coin_hsl[c], long_side.psize[c] > 0.0f
            );
            int short_mode = hsl_mode(
                short_side.coin_hsl[c], short_side.psize[c] > 0.0f
            );
            bool long_coin_has_blocking_orders = valid && long_mode != 3 && (
                long_side.entry_qty[c] > 0.0f
                    || long_side.close_qty[c] > 0.0f
                    || long_side.secondary_close_qty[c] > 0.0f
            );
            bool short_coin_has_blocking_orders = valid && short_mode != 3 && (
                short_side.entry_qty[c] > 0.0f
                    || short_side.close_qty[c] > 0.0f
                    || short_side.secondary_close_qty[c] > 0.0f
            );
            if (long_active) {
                long_side.coin_hsl[c].slot_count = float(
                    long_effective_n_positions
                );
                long_side.coin_hsl[c].budget_multiplier = coin_hsl_budget_multiplier(
                    long_config.scale_hsl_budget, long_config.twel,
                    long_effective_n_positions, long_coin_overrides, c,
                    11, 12, long_config.allowance_fraction
                );
                observe_hsl_event(
                    long_side.coin_hsl[c], account.balance, 0.0f, long_coin_unrealized,
                    long_side.psize[c] > 0.0f, k + 1, false
                );
            }
            if (short_active) {
                short_side.coin_hsl[c].slot_count = float(
                    short_effective_n_positions
                );
                short_side.coin_hsl[c].budget_multiplier = coin_hsl_budget_multiplier(
                    short_config.scale_hsl_budget, short_config.twel,
                    short_effective_n_positions, short_coin_overrides, c,
                    11, 12, short_config.allowance_fraction
                );
                observe_hsl_event(
                    short_side.coin_hsl[c], account.balance, 0.0f, short_coin_unrealized,
                    short_side.psize[c] > 0.0f, k + 1, false
                );
            }
        }
        return valid_hsl_multicoin_hsl(long_side.hsl, long_side.coin_hsl, coin_count)
            && valid_hsl_multicoin_hsl(short_side.hsl, short_side.coin_hsl, coin_count);
    }

    if (!update_joint_pside_hsl(
            long_side.hsl, short_side.hsl, account, starting_balance,
            long_unrealized, short_unrealized,
            long_has_position, short_has_position,
            long_has_blocking_orders, short_has_blocking_orders,
            float(k), interval_ms
        )) {
        return false;
    }
    return valid_hsl_multicoin_hsl(long_side.hsl, long_side.coin_hsl, coin_count)
        && valid_hsl_multicoin_hsl(short_side.hsl, short_side.coin_hsl, coin_count);
}

struct EmaQuoteOffset {
    float distance;
    bool deferred;
};

inline EmaQuoteOffset ea_coin_quote_offset(
    thread const EmaMulticoinSideState& side, thread const EmaMulticoinSideConfig& config,
    constant float* coin_overrides, int c
) {
    float base = coin_override_or(coin_overrides, c, 4, config.offset_base);
    float hour = coin_override_or(coin_overrides, c, 6, config.offset_log_range_1h_slope);
    float minute = coin_override_or(coin_overrides, c, 7, config.offset_log_range_1m_slope);
    float distance = calc_ea_effective_offset(base, hour, minute, side.volatility_1h[c], side.volatility_1m[c]);
    const bool pos_1h = side.alpha_1h_coin[c] > 0.0f && hour > 0.0f;
    const bool pos_1m = side.alpha_1m_coin[c] > 0.0f && minute > 0.0f;
    bool deferred = base <= 0.0f && distance <= 0.0f
        && (pos_1h || pos_1m)
        && (!pos_1h || side.volatility_1h[c] <= 0.0f)
        && (!pos_1m || side.volatility_1m[c] <= 0.0f);
    return EmaQuoteOffset{distance, deferred};
}

// Round one EMA band to a passive tick. Multiplying at price magnitude first
// would round near-boundary quotes onto the integer, and floor/ceil would then
// choose the adverse neighbor. Keep the integer count apart from its remainder
// so the EMA residual and quote offset are added at tick magnitude instead.
#pragma STDC FP_CONTRACT OFF
inline int ema_anchor_quote_tick(
    thread const EmaMulticoinSideState& side, int c, bool upper, float shift,
    float close, int touch_down, int touch_up, float price_step
) {
    // A nonpositive target cannot open a long. Avoid subtracting two
    // nearly equal packed prices to decide whether there is an order.
    if (shift <= -1.0f) return 0;
    float ema = side.ema0[c];
    float residual = side.ema_residual[0][c];
    for (int band = 1; band < 3; ++band) {
        const float value = band == 1 ? side.ema1[c] : side.ema2[c];
        const float error = side.ema_residual[band][c];
        const bool outer = value == ema ? (upper ? error > residual : error < residual)
                                        : (upper ? value > ema : value < ema);
        if (outer) { ema = value; residual = error; }
    }
    // Decimal steps such as 0.01 are inexact in f32 but usually have an integer
    // reciprocal. Accepting only one that encodes to this same step adds no more
    // than the step's own rounding. Other steps keep their packed value.
    const float per_unit = rint(1.0f / price_step);
    const bool reciprocal = per_unit < 0x1p24f
        && fabs(fma(per_unit, price_step, -1.0f)) <= 0x1p-24f;
    float count = rint(reciprocal ? ema * per_unit : ema / price_step);
    float remainder = reciprocal ? fma(ema, per_unit, -count)
                                 : fma(-count, price_step, ema) / price_step;
    if (ema == close && touch_down == touch_up && residual == 0.0f) {
        // A positive int32 tick can have seven more significant bits than
        // f32. Split those bits before converting the prepared count.
        const int low = touch_down > (1 << 24) ? (touch_down & 127) : 0;
        count = float(touch_down - low);
        remainder = float(low);
    } else {
        remainder += reciprocal ? residual * per_unit : residual / price_step;
    }
    // A large inventory shift can itself lose a fractional tick. Recover
    // the product residual before combining either integer with the fraction.
    const float whole_shift = rint(count * shift);
    const float fraction = fma(count, shift, -whole_shift);
    remainder = fma(remainder, shift, remainder) + fraction;
    // Allow for packed decimal offsets without snapping material fractions.
    const float nearest = rint(remainder);
    const float tolerance = clamp(0x1p-22f * fabs(whole_shift), 1.0e-6f, 1.0e-4f);
    if (fabs(remainder - nearest) <= tolerance) remainder = nearest;
    return int(count) + int(whole_shift) + int(upper ? ceil(remainder) : floor(remainder));
}
#pragma STDC FP_CONTRACT ON

inline bool update_ema_multicoin_side_selection(
    thread EmaMulticoinSideState& side,
    thread const EmaMulticoinSideConfig& config,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    int k,
    int coin_count,
    bool short_side,
    bool any_fill,
    int effective_n_positions,
    float score_hysteresis,
    ulong one_way_initial_blocked_mask,
    bool filter_by_min_effective_cost,
    float balance
) {
    thread HslState* coin_hsl = side.coin_hsl;
    ulong coin_hsl_entry_blocked_mask = 0ul;
    thread float* ema0 = side.ema0;
    thread float* ema1 = side.ema1;
    thread float* ema2 = side.ema2;
    thread float* forager_volume_ema = side.forager_volume_ema;
    thread float* forager_log_range_ema = side.forager_log_range_ema;
    thread float* psize = side.psize;
    thread float* score = side.score;
    thread bool* selected = side.selected;
    thread bool* incumbent = side.incumbent;
    thread bool* survivor = side.survivor;

    // Current ranking inputs and outstanding entries determine flat selection
    // on every bar. Held positions remain selected regardless of their score.
    if (PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode) {
        for (int c = 0; c < coin_count; ++c) {
            if (hsl_mode(coin_hsl[c], false) != 0) {
                coin_hsl_entry_blocked_mask |= 1ul << ulong(c);
            }
        }
    }
    // Rust's active-set cap counts Organillo-disallowed symbols, which run
    // in GracefulStop rather than leaving the tradable universe.
    int current_tradable_count = 0;
    for (int c = 0; c < coin_count; ++c) {
        int coin_offset = c * COIN_COLS;
        int bar_offset = (k * coin_count + c) * 4;
        if (k >= int(coin_settings[coin_offset + 8])
            && k <= int(coin_settings[coin_offset + 7])
            && finite_positive(bars[bar_offset + 2])
            && coin_override_or(coin_overrides, c, 11, -1.0f) != 0.0f
            && (psize[c] > 0.0f || passes_multicoin_age(coin_settings, coin_offset, k, short_side))
        ) {
            current_tradable_count += 1;
        }
    }

    int active_count = 0;
    for (int c = 0; c < coin_count; ++c) {
        incumbent[c] = side.entry_qty[c] > 0.0f && psize[c] <= 0.0f;
        selected[c] = psize[c] > 0.0f;
        if (selected[c]) active_count += 1;
        survivor[c] = false;
    }
    int enabled_count = 0;
    int forced_normal_count = 0;
    for (int c = 0; c < coin_count; ++c) {
        int coin_offset = c * COIN_COLS;
        int bar_offset = (k * coin_count + c) * 4;
        float coin_wel = coin_override_or(coin_overrides, c, 11, -1.0f);
        float base_limit = coin_wel >= 0.0f
            ? coin_wel : config.twel / fmax(float(effective_n_positions), 1.0f);
        float allowance_fraction = coin_override_or(
            coin_overrides, c, 12, config.allowance_fraction
        );
        float allowed_wel = allowed_wallet_exposure_limit_ratio(
            base_limit, config.twel, allowance_fraction);
        float initial_qty_fraction = coin_override_or(
            coin_overrides, c, 0, config.base_qty_fraction
        );
        bool min_cost_eligible = passes_multicoin_min_effective_cost(
            filter_by_min_effective_cost, balance,
            allowed_wel, initial_qty_fraction, bars[(k * coin_count + c) * 4 + 2], coin_settings ORGANILLO_PASS, coin_offset
        );
        bool base_eligible =
#ifdef PASSIVBOT_ORGANILLO
            ORGANILLO_ALLOWED(k, c, coin_count) &&
#endif
            k >= int(coin_settings[coin_offset + 8])
            && k <= int(coin_settings[coin_offset + 7])
            && finite_positive(bars[bar_offset + 2])
            && coin_wel != 0.0f
            && (psize[c] > 0.0f || passes_multicoin_age(coin_settings, coin_offset, k, short_side))
            && (psize[c] > 0.0f || min_cost_eligible)
            && (!(PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode) || (
                coin_hsl_entry_blocked_mask & (1ul << ulong(c))
            ) == 0ul);
        bool forced_normal = coin_override_or(
            coin_overrides, c, FORCED_ACTIVE_OVERRIDE_COL, 0.0f
        ) > 0.5f;
        if (base_eligible && forced_normal) forced_normal_count += 1;
        bool enabled = !selected[c]
            && base_eligible
            && (one_way_initial_blocked_mask & (1ul << ulong(c))) == 0ul;
        survivor[c] = enabled;
        if (enabled) enabled_count += 1;
    }
    // Exact Rust expands the active-set cap to fit eligible forced-normal
    // symbols but retains the separate dynamic-WEL denominator.
    int selection_n_positions = max(
        min(config.n_positions, current_tradable_count), forced_normal_count
    );
    int slots = max(selection_n_positions - active_count, 0);
    for (int c = 0; c < coin_count && slots > 0; ++c) {
        bool forced_normal = coin_override_or(
            coin_overrides, c, FORCED_ACTIVE_OVERRIDE_COL, 0.0f
        ) > 0.5f;
        if (!survivor[c] || !forced_normal) continue;
        selected[c] = true;
        survivor[c] = false;
        enabled_count -= 1;
        slots -= 1;
    }
    if (enabled_count > slots && config.adaptive.score_weight > 0.0f) {
        for (int c = 0; c < coin_count; ++c) {
            if (!survivor[c]) continue;
            int first_valid = int(coin_settings[c * COIN_COLS + 6]);
            // Only an incomplete window is expected unavailability.
            if (k - first_valid < side.adaptive[c].window) {
                survivor[c] = false;
                enabled_count -= 1;
            } else if (!isfinite(side.adaptive[c].score)) {
                return false;
            }
        }
    }
    if (enabled_count <= slots) {
        for (int c = 0; c < coin_count; ++c) {
            if (survivor[c]) selected[c] = true;
        }
        return true;
    }
    float rms_directionality_min = INFINITY;
    float rms_directionality_max = -INFINITY;
    float volume_min = INFINITY;
    float volume_max = -INFINITY;
    float ready_min = INFINITY;
    float ready_max = -INFINITY;
    float log_range_min = INFINITY;
    float log_range_max = -INFINITY;
    for (int c = 0; c < coin_count; ++c) {
        if (!survivor[c]) continue;
        int bar_offset = (k * coin_count + c) * 4;
        float close = bars[bar_offset + 2];
        float lower = fmin(ema0[c], fmin(ema1[c], ema2[c]));
        float upper = fmax(ema0[c], fmax(ema1[c], ema2[c]));
        EmaQuoteOffset offset = ea_coin_quote_offset(side, config, coin_overrides, c);
        if (offset.deferred && config.w_ready != 0.0f) {
            survivor[c] = false;
            continue;
        }
        float coin_offset_pct = offset.distance;
        float threshold = short_side
            ? upper * (1.0f + coin_offset_pct)
            : lower * (1.0f - coin_offset_pct);
        float readiness = threshold > 0.0f
            ? (short_side
                ? 1.0f - close / threshold
                : close / threshold - 1.0f)
            : INFINITY;
        if (config.adaptive.score_weight > 0.0f) {
            rms_directionality_min = fmin(rms_directionality_min, fabs(side.adaptive[c].score));
            rms_directionality_max = fmax(rms_directionality_max, fabs(side.adaptive[c].score));
        }
        volume_min = fmin(volume_min, forager_volume_ema[c]);
        volume_max = fmax(volume_max, forager_volume_ema[c]);
        ready_min = fmin(ready_min, readiness);
        ready_max = fmax(ready_max, readiness);
        log_range_min = fmin(log_range_min, forager_log_range_ema[c]);
        log_range_max = fmax(log_range_max, forager_log_range_ema[c]);
    }
    for (int c = 0; c < coin_count; ++c) {
        score[c] = -INFINITY;
        if (!survivor[c]) continue;
        int bar_offset = (k * coin_count + c) * 4;
        float close = bars[bar_offset + 2];
        float lower = fmin(ema0[c], fmin(ema1[c], ema2[c]));
        float upper = fmax(ema0[c], fmax(ema1[c], ema2[c]));
        float coin_offset_pct = ea_coin_quote_offset(side, config, coin_overrides, c).distance;
        float threshold = short_side
            ? upper * (1.0f + coin_offset_pct)
            : lower * (1.0f - coin_offset_pct);
        float readiness = threshold > 0.0f
            ? (short_side
                ? 1.0f - close / threshold
                : close / threshold - 1.0f)
            : INFINITY;
        float volume_component = volume_max > volume_min
            ? (forager_volume_ema[c] - volume_min) / (volume_max - volume_min)
            : 1.0f;
        float ready_component = ready_max > ready_min
            ? (ready_max - readiness) / (ready_max - ready_min)
            : 1.0f;
        float log_range_component = log_range_max > log_range_min
            ? (forager_log_range_ema[c] - log_range_min)
                / (log_range_max - log_range_min)
            : 1.0f;
        float rms_directionality_component = 0.0f;
        if (config.adaptive.score_weight > 0.0f) {
            rms_directionality_component = rms_directionality_max > rms_directionality_min
                ? (rms_directionality_max - fabs(side.adaptive[c].score)) / (rms_directionality_max - rms_directionality_min)
                : 1.0f;
        }
        score[c] = config.w_volume * volume_component
            + config.w_ready * ready_component
            + config.w_log_range * log_range_component
            + config.adaptive.score_weight * rms_directionality_component;
    }
    for (int pick = 0; pick < slots; ++pick) {
        int best = -1;
        for (int c = 0; c < coin_count; ++c) {
            if (!survivor[c] || selected[c]) continue;
            if (best < 0 || score[c] > score[best]
                || (score[c] == score[best] && c < best)) {
                best = c;
            }
        }
        if (best >= 0) selected[best] = true;
    }
    if (score_hysteresis > 0.0f) {
        // Match Rust's score hysteresis: consider incumbent flat candidates
        // from best to worst, then displace only the weakest selected
        // non-incumbent challenger within the configured gap.
        for (int rank = 0; rank < coin_count; ++rank) {
            int incumbent_coin = -1;
            for (int c = 0; c < coin_count; ++c) {
                if (!survivor[c] || !incumbent[c] || selected[c]) continue;
                if (incumbent_coin < 0 || score[c] > score[incumbent_coin]
                    || (score[c] == score[incumbent_coin]
                        && c < incumbent_coin)) {
                    incumbent_coin = c;
                }
            }
            if (incumbent_coin < 0) break;

            int challenger = -1;
            for (int c = 0; c < coin_count; ++c) {
                if (!selected[c] || incumbent[c] || !survivor[c]) continue;
                if (challenger < 0 || score[c] < score[challenger]
                    || (score[c] == score[challenger] && c > challenger)) {
                    challenger = c;
                }
            }
            if (challenger < 0) break;
            if (score[challenger] - score[incumbent_coin]
                <= score_hysteresis) {
                selected[challenger] = false;
                selected[incumbent_coin] = true;
            } else {
                break;
            }
        }
    }
    return true;
}

inline void generate_ema_multicoin_side_orders(
    thread EmaMulticoinSideState& side,
    thread const EmaMulticoinSideConfig& config,
    thread JointPortfolioAccount& account,
    constant float* bars,
    constant int* touch_ticks,
    constant int* market_execution_ticks,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    int k,
    int coin_count,
    bool short_side,
    bool entries_enabled,
    int tradable_count,
    int effective_n_positions,
    int current_hsl_mode,
    bool market_orders_allowed,
    float market_order_near_touch_fraction,
    ulong one_way_initial_blocked_mask
) {
    const int C = coin_count;
    const float base_qty_fraction = config.base_qty_fraction;
    const float entry_qty_exposure_coefficient = config.entry_qty_exposure_coefficient;
    const float inventory_offset_exposure_coefficient = config.inventory_offset_exposure_coefficient;
    const float cooldown_min = config.cooldown_min;
    const float twel = config.twel;
    const int n_positions = config.n_positions;
    const float allowance_fraction = config.allowance_fraction;
    const bool twel_entry_gate_enabled = config.twel_entry_gate_enabled;
    const float twel_threshold = config.twel_threshold;
    const bool twel_enforcer_enabled = config.twel_enforcer_enabled;
    const bool twel_enforcer_reduce_portfolio =
        config.twel_enforcer_reduce_portfolio;
    const bool unstuck_enabled = config.unstuck_enabled;
    const bool unstuck_ema_gating_enabled =
        config.unstuck_ema_gating_enabled;
    const float unstuck_ema_distance_fraction = config.unstuck_ema_distance_fraction;
    const float unstuck_loss_allowance_fraction =
        config.unstuck_loss_allowance_fraction;
    const float unstuck_exposure_trigger_ratio = config.unstuck_exposure_trigger_ratio;
    const bool coin_hsl_mode = PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode;
    thread HslState* coin_hsl = side.coin_hsl;
    thread float* volatility_1m = side.volatility_1m;
    thread float* volatility_1h = side.volatility_1h;
    thread float* psize = side.psize;
    thread float* pprice = side.pprice;
    thread float* last_increase_k = side.last_increase_k;
    thread float* entry_qty = side.entry_qty;
    thread float* close_qty = side.close_qty;
    thread float* secondary_close_qty = side.secondary_close_qty;
    thread float* twel_close_qty = side.twel_close_qty;
#if PASSIVBOT_UNSTUCK_ENABLED
    thread float* unstuck_close_qty = side.unstuck_close_qty;
#endif
    thread float* contribution = side.contribution;
    thread float* minimum_entry = side.minimum_entry;
    thread int* entry_tick = side.entry_tick;
    thread int* close_tick = side.close_tick;
    thread int* secondary_close_tick = side.secondary_close_tick;
    thread int* twel_close_tick = side.twel_close_tick;
#if PASSIVBOT_UNSTUCK_ENABLED
    thread int* unstuck_close_tick = side.unstuck_close_tick;
#endif
    thread bool* entry_market = side.entry_market;
    thread bool* close_market = side.close_market;
    thread bool* secondary_close_market = side.secondary_close_market;
    thread bool* close_is_unstuck_reducer =
        side.close_is_unstuck_reducer;
    thread bool* close_is_hsl_panic = side.close_is_hsl_panic;
    thread bool* selected = side.selected;
    thread bool* entry_candidate = side.entry_candidate;
    thread float& balance = account.balance;

    const float effective_wel = twel / fmax(float(effective_n_positions), 1.0f);
    float current_twe = 0.0f;
    int open_position_count = 0;
    for (int c = 0; c < C; ++c) {
        int coin_offset = c * COIN_COLS;
        if (psize[c] > 0.0f && balance > 0.0f) {
            current_twe += psize[c] * pprice[c]
                * coin_settings[coin_offset + 4] / balance;
            open_position_count += 1;
        }
        twel_close_qty[c] = 0.0f;
        twel_close_tick[c] = 0;
    }

    // Match calc_twel_enforcer_actions: every open position contributes
    // to total exposure. Reducible positions are ranked by least
    // adverse projected loss per exposure, then symbol index.
    float twel_repair_target = twel * twel_threshold;
    if (twel_enforcer_enabled && twel_threshold > 0.0f
        && twel_repair_target > 0.0f && balance > 0.0f
        && current_twe > twel_repair_target + 1.0e-9f
        && open_position_count > 0) {
        // Reduce-overweight follows the configured denominator mode using
        // the current eligible count as dynamic mode's observation.
        int current_effective_n_positions =
            wallet_exposure_denominator_n_positions(
                n_positions, tradable_count
            );
        int repair_n_positions = current_effective_n_positions > 0
            ? current_effective_n_positions : open_position_count;
        float overweight_target = twel_repair_target
            / fmax(float(repair_n_positions), 1.0f);
        bool processed[MAX_COINS];
        for (int c = 0; c < MAX_COINS; ++c) processed[c] = false;
        float running_twe = current_twe;
        for (int rank = 0; rank < C; ++rank) {
            if (running_twe <= twel_repair_target + 1.0e-9f) break;
            int best = -1;
            float best_adverse = INFINITY;
            for (int c = 0; c < C; ++c) {
                if (processed[c] || psize[c] <= 0.0f
                    || pprice[c] <= 0.0f) continue;
                int coin_offset = c * COIN_COLS;
                int bar_offset = (k * C + c) * 4;
                bool managed_candidate =
                    k >= int(coin_settings[coin_offset + 6])
                    && k <= int(coin_settings[coin_offset + 7]);
                if (!managed_candidate) continue;
                float c_mult = coin_settings[coin_offset + 4];
                float exposure = psize[c] * pprice[c] * c_mult
                    / balance;
                if (!(exposure > 1.0e-9f)) continue;
                if (!twel_enforcer_reduce_portfolio
                    && !(exposure > overweight_target + 1.0e-9f)) {
                    continue;
                }
                float market_price = clamped_market_price(
                    bars, coin_settings ORGANILLO_PASS, k, c, C
                );
                float projected_loss = psize[c] * c_mult * fmax(
                    short_side
                        ? market_price - pprice[c]
                        : pprice[c] - market_price,
                    0.0f
                );
                float adverse = projected_loss / exposure;
                if (best < 0 || adverse < best_adverse
                    || (adverse == best_adverse && c < best)) {
                    best = c;
                    best_adverse = adverse;
                }
            }
            if (best < 0) break;
            processed[best] = true;
            int coin_offset = best * COIN_COLS;
            float qty_step = coin_settings[coin_offset + 0];
            float price_step = coin_settings[coin_offset + 1];
            float min_qty = coin_settings[coin_offset + 2];
            float min_cost = coin_settings[coin_offset + 3];
            float c_mult = coin_settings[coin_offset + 4];
            float exposure = psize[best] * pprice[best] * c_mult
                / balance;
            float exposure_to_cut = fmin(
                fmax(running_twe - twel_repair_target, 0.0f),
                exposure
            );
            float market_price = clamped_market_price(
                bars, coin_settings ORGANILLO_PASS, k, best, C
            );
            int reducer_tick = short_side
                ? int(ceil(
                    market_price * 1.0005f / price_step - 1.0e-6f
                ))
                : int(floor(
                    market_price * 0.9995f / price_step + 1.0e-6f
                ));
            reducer_tick = max(reducer_tick, 1);
            float reducer_price = float(reducer_tick) * price_step;
            float requested_qty = ceil_step(
                exposure_to_cut * balance
                    / fmax(pprice[best] * c_mult, 1.0e-12f),
                qty_step
            );
            float reducer_min = min_entry_qty(
                reducer_price, qty_step, min_qty, min_cost, c_mult
            );
            float reducer_qty = fmin(
                psize[best], fmax(reducer_min, requested_qty)
            );
            reducer_qty = fmin(
                psize[best], ceil_step(reducer_qty, qty_step)
            );
            if (reducer_qty <= 1.0e-9f) continue;
            twel_close_qty[best] = reducer_qty;
            twel_close_tick[best] = reducer_tick;
            running_twe -= fmax(
                exposure - fmax(
                    round_step(psize[best] - reducer_qty, qty_step),
                    0.0f
                ) * pprice[best] * c_mult / balance,
                0.0f
            );
        }
    }

    // Form every eligible unstuck proposal. The account allocator chooses
    // at most one after previewing against the current shared headroom.
    for (int c = 0; c < C; ++c) {
#if PASSIVBOT_UNSTUCK_ENABLED
        unstuck_close_qty[c] = 0.0f;
        unstuck_close_tick[c] = 0;
#endif
        side.close_is_protective_reducer[c] = false;
        close_is_unstuck_reducer[c] = false;
    }
#if PASSIVBOT_UNSTUCK_ENABLED
    for (int c = 0; c < C; ++c) {
        int coin_offset = c * COIN_COLS;
        int bar_offset = (k * C + c) * 4;
        int tick_offset = (k * C + c) * 2;
        float price_now = bars[bar_offset + 2];
        if (k < int(coin_settings[coin_offset + 6])
            || k > int(coin_settings[coin_offset + 7])
            || !finite_positive(price_now)
            || !(psize[c] > 0.0f && pprice[c] > 0.0f && balance > 0.0f)) {
            continue;
        }
        bool coin_enabled = coin_override_or(
            coin_overrides, c, 13, unstuck_enabled ? 1.0f : 0.0f
        ) > 0.5f;
        float loss_fraction = coin_override_or(
            coin_overrides, c, 17, unstuck_loss_allowance_fraction
        );
        float trigger = coin_override_or(
            coin_overrides, c, 18, unstuck_exposure_trigger_ratio
        );
        float coin_wel = coin_override_or(coin_overrides, c, 11, -1.0f);
        if (coin_wel < 0.0f) coin_wel = effective_wel;
        float allowed_wel = allowed_wallet_exposure_limit_ratio(
            coin_wel, twel,
            coin_override_or(coin_overrides, c, 12, allowance_fraction)
        );
        if (!(coin_enabled && loss_fraction > 0.0f && trigger > 0.0f && allowed_wel > 0.0f)) continue;

        float qty_step = coin_settings[coin_offset + 0];
        float price_step = coin_settings[coin_offset + 1];
        float c_mult = coin_settings[coin_offset + 4];
        float allowance;
        if (!hsl_decay_auto_allowance(
                balance, account.realized_memory.drawdown, loss_fraction, twel, allowance)) {
            account.realized_decay_valid = false;
            return;
        }
        if (!(allowance > 0.0f)) continue;
#if PASSIVBOT_UNSTUCK_EMA_ENABLED
        bool coin_ema_gate = coin_override_or(
            coin_overrides, c, 14, unstuck_ema_gating_enabled ? 1.0f : 0.0f
        ) > 0.5f;
        if (coin_ema_gate) {
            float band = short_side
                ? unstuck_ema_lower(side.unstuck_ema[c]) : unstuck_ema_upper(side.unstuck_ema[c]);
            if (!finite_positive(band)) continue;
            float distance = coin_override_or(
                coin_overrides, c, 16, unstuck_ema_distance_fraction
            );
            int trigger_tick = short_side
                ? int(floor(band * (1.0f - distance) / price_step + 1.0e-6f))
                : int(ceil(band * (1.0f + distance) / price_step - 1.0e-6f));
            bool triggered = short_side
                ? touch_ticks[tick_offset + 1] <= trigger_tick
                : touch_ticks[tick_offset + 0] >= trigger_tick;
            if (!triggered) continue;
        }
#endif
        int tick = max(short_side ? touch_ticks[tick_offset] : touch_ticks[tick_offset + 1], 1);
        bool market = should_use_ordinary_market_execution(
            tick, short_side, price_now, price_step,
            market_orders_allowed, market_order_near_touch_fraction
        );
        ReplayCloseProjection projection;
        if (!project_replay_close(
                !short_side, pprice[c], float(tick) * price_step, price_now, market,
                clamped_market_execution_tick(market_execution_ticks, coin_settings, k, c, C, short_side),
                price_step, qty_step, coin_settings[coin_offset + 2],
                coin_settings[coin_offset + 3], c_mult, coin_settings[coin_offset + 5],
                coin_settings[coin_offset + 11], projection)) continue;
        float exposure_cap;
        if (upper_replay_unstuck_qty(
                psize[c], qty_step, projection, balance, allowed_wel, trigger, exposure_cap)) {
            unstuck_close_qty[c] = exposure_cap;
            unstuck_close_tick[c] = tick;
            side.unstuck_close_allowance[c] = allowance;
            side.unstuck_close_wel[c] = allowed_wel;
            side.unstuck_close_trigger[c] = trigger;
        }
    }
#endif
    for (int c = 0; c < C; ++c) {
        entry_qty[c] = 0.0f;
        close_qty[c] = 0.0f;
        secondary_close_qty[c] = 0.0f;
        secondary_close_tick[c] = 0;
        entry_market[c] = false;
        close_market[c] = false;
        secondary_close_market[c] = false;
        close_is_hsl_panic[c] = false;
        side.close_hsl_origin[c] = 0u;
        contribution[c] = 0.0f;
        entry_candidate[c] = false;
        int coin_offset = c * COIN_COLS;
        int bar_offset = (k * C + c) * 4;
        int tick_offset = (k * C + c) * 2;
        float price_now = bars[bar_offset + 2];
        float fixed_coin_wel = coin_override_or(
            coin_overrides, c, 11, -1.0f
        );
        float coin_wel = fixed_coin_wel >= 0.0f
            ? fixed_coin_wel : effective_wel;
        float coin_allowance_fraction = coin_override_or(
            coin_overrides, c, 12, allowance_fraction
        );
        float allowed_coin_wel = allowed_wallet_exposure_limit_ratio(
            coin_wel, twel, coin_allowance_fraction);
        bool tradable = k >= int(coin_settings[coin_offset + 8])
            && k <= int(coin_settings[coin_offset + 7])
            && finite_positive(price_now) && (psize[c] > 0.0f || allowed_coin_wel > 0.0f);
        if (!tradable) continue;
        float qty_step = coin_settings[coin_offset + 0];
        float price_step = coin_settings[coin_offset + 1];
        float min_qty = coin_settings[coin_offset + 2];
        float min_cost = coin_settings[coin_offset + 3];
        float c_mult = coin_settings[coin_offset + 4];
        float wallet_ratio = psize[c] > 0.0f && balance > 0.0f
            ? (psize[c] * price_now * c_mult / balance)
                / fmax(coin_wel, 1.0e-12f) : 0.0f;
        float signed_wallet_ratio = short_side ? -wallet_ratio : wallet_ratio;
        float coin_psize_weight = coin_override_or(
            coin_overrides, c, 5, inventory_offset_exposure_coefficient
        );
        EmaQuoteOffset offset = ea_coin_quote_offset(side, config, coin_overrides, c);
        float inventory_shift = signed_wallet_ratio * coin_psize_weight;
        const int touch_down = touch_ticks[tick_offset + 0];
        const int touch_up = touch_ticks[tick_offset + 1];
        int bid_tick = min(ema_anchor_quote_tick(
            side, c, false, -offset.distance - inventory_shift,
            price_now, touch_down, touch_up, price_step), touch_down);
        int ask_tick = max(ema_anchor_quote_tick(
            side, c, true, offset.distance - inventory_shift,
            price_now, touch_down, touch_up, price_step), touch_up);
        float bid_price = float(bid_tick) * price_step;
        float ask_price = float(ask_tick) * price_step;
        int candidate_entry_tick = short_side ? ask_tick : bid_tick;
        int candidate_close_tick = short_side ? bid_tick : ask_tick;
        float entry_price = short_side ? ask_price : bid_price;
        float close_price = short_side ? bid_price : ask_price;
        bool candidate_entry_market = should_use_ordinary_market_execution(
            candidate_entry_tick, !short_side, price_now, price_step,
            market_orders_allowed, market_order_near_touch_fraction
        );
        float entry_exposure_price = candidate_entry_market
            ? price_now : entry_price;
        float minimum = min_entry_qty(
            entry_price, qty_step, min_qty, min_cost, c_mult
        );
        float market_entry_minimum = candidate_entry_market
            ? min_entry_qty(
                price_now, qty_step, min_qty, min_cost, c_mult
            ) : minimum;
        float effective_entry_minimum = short_side && candidate_entry_market
            ? market_entry_minimum : minimum;
        minimum_entry[c] = effective_entry_minimum;
        float coin_cooldown_min = adaptive_duration(
            side.adaptive[c], coin_override_or(coin_overrides, c, 10, cooldown_min),
            psize[c] > 0.0f && balance > 0.0f
                ? psize[c] * pprice[c] * c_mult / balance / fmax(coin_wel, 1.0e-12f) : 0.0f,
            short_side);
        side.effective_cooldown[c] = coin_cooldown_min;
        bool cooldown = !isfinite(coin_cooldown_min) || coin_cooldown_min > 0.0f && last_increase_k[c] > -1.0e19f
            && float(k) < last_increase_k[c] + coin_cooldown_min;
        float coin_base_qty_fraction = coin_override_or(
            coin_overrides, c, 0, base_qty_fraction
        );
        float coin_ddf = coin_override_or(coin_overrides, c, 3, entry_qty_exposure_coefficient);
        bool initial_entry_allowed = psize[c] > 0.0f
            || (passes_multicoin_age(coin_settings, coin_offset, k, short_side)
                && (one_way_initial_blocked_mask & (1ul << ulong(c))) == 0ul);
        if (!offset.deferred && entries_enabled && selected[c] && initial_entry_allowed
            && !cooldown && entry_price > 0.0f && balance > 0.0f
            && coin_base_qty_fraction > 0.0f) {
            float base_qty = fmax(minimum, round_step(
                balance * allowed_coin_wel * coin_base_qty_fraction
                    / fmax(entry_price * c_mult, 1.0e-12f),
                qty_step
            ));
            float quantity = round_step(
                base_qty * fmax(1.0f + fmax(wallet_ratio, 0.0f) * coin_ddf, 1.0f),
                qty_step
            );
            if (short_side && candidate_entry_market
                && quantity < market_entry_minimum) {
                quantity = market_entry_minimum;
            }
            // Rust EMA clips use WEL for sizing and inventory shift. Entry
            // admission belongs to the portfolio TWEL gate below; there is
            // no separate per-coin headroom clamp in this strategy.
            entry_qty[c] = quantity;
            entry_tick[c] = candidate_entry_tick;
            entry_market[c] = candidate_entry_market && quantity > 0.0f;
            entry_candidate[c] = quantity > 0.0f;
            contribution[c] = quantity * entry_exposure_price * c_mult
                / balance;
        }
        if (!offset.deferred && psize[c] > 0.0f && close_price > 0.0f) {
            float minimum_close_steps;
            float minimum_close = min_entry_qty(
                close_price, qty_step, min_qty, min_cost, c_mult, &minimum_close_steps
            );
            float clip = fmin(psize[c], fmax(minimum_close, round_step(
                balance * allowed_coin_wel * coin_base_qty_fraction
                    / fmax(close_price * c_mult, 1.0e-12f),
                qty_step
            )));
            // Recover aligned venue counts before subtracting: e.g. f32
            // 1.51 - 1.50 is below 0.01 despite leaving one valid step.
            // Unproven/off-grid operands retain the physical comparison;
            // directional rounding must not promote real dust to a full step.
            bool remainder_is_dust = psize[c] - clip < minimum_close;
            float remainder_steps;
            // Compare counts, not count*step against a packed decimal minimum:
            // f32 5*0.01 can be smaller than packed 0.05.
            // A minimum-sized clip also carries that selected count. Prove the
            // position separately instead of demanding a raw-product clip.
            bool minimum_clip = clip == minimum_close;
            if (minimum_close_steps >= 0.0f && minimum_close_steps < 0x1p24f
                && nextafter(minimum_close, INFINITY) - minimum_close <= qty_step
                && try_aligned_qty_difference_steps(
                    psize[c], minimum_clip ? 0.0f : clip, qty_step, remainder_steps)) {
                if (minimum_clip) remainder_steps = fmax(remainder_steps - minimum_close_steps, 0.0f);
                remainder_is_dust = remainder_steps < minimum_close_steps;
            }
            close_qty[c] = psize[c] <= minimum_close
                    || remainder_is_dust
                ? psize[c] : clip;
            close_tick[c] = candidate_close_tick;
            close_market[c] = should_use_ordinary_market_execution(
                candidate_close_tick, short_side, price_now, price_step,
                market_orders_allowed, market_order_near_touch_fraction
            );
            if (close_market[c]) {
                close_qty[c] = resize_market_close_qty(
                    close_qty[c], psize[c], price_now,
                    qty_step, min_qty, min_cost, c_mult
                );
            }
        }

        // Protective reducers are finalized after both sides have generated.
        // That coordinator classifies market intent, compares finalized
        // quantities globally, spends one shared realized-loss allowance, and
        // only then allocates the ordinary close remainder.
    }

    float gated_twel = twel;
    if (isfinite(twel_threshold) && twel_threshold > 0.0f) {
        gated_twel = fmin(twel, twel * twel_threshold);
    }
    float total_cap = twel_entry_gate_enabled
        ? gated_twel - 1.0e-7f : INFINITY;
    float proposed_twe = current_twe;
    for (int c = 0; c < C; ++c) {
        if (entry_candidate[c]) proposed_twe += contribution[c];
    }
    if (current_twe >= total_cap) {
        for (int c = 0; c < C; ++c) entry_qty[c] = 0.0f;
    } else if (proposed_twe >= total_cap) {
        bool processed[MAX_COINS];
        for (int c = 0; c < MAX_COINS; ++c) processed[c] = false;
        float running_twe = current_twe;
        for (int rank = 0; rank < C; ++rank) {
            int best = -1;
            float best_distance = INFINITY;
            for (int c = 0; c < C; ++c) {
                if (!entry_candidate[c] || processed[c]) continue;
                int bar_offset = (k * C + c) * 4;
                int coin_offset = c * COIN_COLS;
                float price_now = bars[bar_offset + 2];
                float price_step = coin_settings[coin_offset + 1];
                float entry_price = float(entry_tick[c]) * price_step;
                float distance = (short_side
                    ? entry_price - price_now
                    : price_now - entry_price) / fmax(price_now, 1.0e-12f);
                // Exact Rust removes equal-distance entries in ascending
                // symbol order, so the retained order is descending.
                if (best < 0 || distance < best_distance
                    || (distance == best_distance && c > best)) {
                    best = c;
                    best_distance = distance;
                }
            }
            if (best < 0) break;
            processed[best] = true;
            if (running_twe + contribution[best] < total_cap) {
                running_twe += contribution[best];
                continue;
            }
            int coin_offset = best * COIN_COLS;
            float qty_step = coin_settings[coin_offset + 0];
            float price_step = coin_settings[coin_offset + 1];
            float c_mult = coin_settings[coin_offset + 4];
            float price = entry_market[best]
                ? clamped_market_price(
                    bars, coin_settings ORGANILLO_PASS, k, best, C
                )
                : float(entry_tick[best]) * price_step;
            float room_cost = fmax((total_cap - running_twe) * balance, 0.0f);
            float partial = floor_step(
                room_cost / fmax(price * c_mult, 1.0e-12f), qty_step
            );
            entry_qty[best] = partial + 1.0e-6f >= minimum_entry[best]
                ? partial : 0.0f;
            for (int c = 0; c < C; ++c) {
                if (entry_candidate[c] && !processed[c]) entry_qty[c] = 0.0f;
            }
            break;
        }
    }
    for (int c = 0; c < C; ++c) {
#if !PASSIVBOT_HSL_DISABLED
        int coin_mode = coin_hsl_mode
            ? hsl_mode(coin_hsl[c], psize[c] > 0.0f)
            : current_hsl_mode;
        if (coin_mode >= 2
            || (coin_mode != 0 && psize[c] <= 0.0f)) {
            entry_qty[c] = 0.0f;
        }
        if (coin_mode == 3 && psize[c] > 0.0f) {
            int tick_offset = (k * C + c) * 2;
            close_qty[c] = psize[c];
            close_tick[c] = max(
                short_side
                    ? touch_ticks[tick_offset + 1] + 1
                    : touch_ticks[tick_offset + 0] - 1,
                1
            );
            secondary_close_qty[c] = 0.0f;
            secondary_close_tick[c] = 0;
            close_market[c] = false;
            secondary_close_market[c] = false;
            side.close_is_protective_reducer[c] = false;
            close_is_unstuck_reducer[c] = false;
            close_is_hsl_panic[c] = true;
            side.close_hsl_origin[c] = hsl_panic_order_origin(side.hsl, side.coin_hsl, c);
        }
#endif
        if (!(entry_qty[c] > 0.0f)) entry_market[c] = false;
        if (!(close_qty[c] > 0.0f)) close_market[c] = false;
        if (!(secondary_close_qty[c] > 0.0f)) {
            secondary_close_market[c] = false;
        }
    }
}

struct EmaMulticoinReducerCandidate {
    bool valid;
    float qty;
    int tick;
    bool market;
    bool is_unstuck;
    float net_pnl;
    ReplayClosePriority priority;
};

inline EmaMulticoinReducerCandidate empty_ema_multicoin_reducer_candidate() {
    EmaMulticoinReducerCandidate candidate = {};
    candidate.valid = false;
    candidate.qty = 0.0f;
    candidate.tick = 0;
    candidate.market = false;
    candidate.is_unstuck = false;
    return candidate;
}

inline EmaMulticoinReducerCandidate make_ema_multicoin_reducer_candidate(
    float psize,
    float ordinary_qty,
    int ordinary_tick,
    bool ordinary_market,
    float requested_qty,
    int requested_tick,
    bool is_unstuck,
    bool short_side,
    float market_price,
    float qty_step,
    float price_step,
    float min_qty,
    float min_cost,
    float c_mult,
    bool market_orders_allowed,
    float market_order_near_touch_fraction
) {
    EmaMulticoinReducerCandidate candidate =
        empty_ema_multicoin_reducer_candidate();
    if (!(psize > 0.0f && requested_qty > 0.0f
        && requested_tick > 0 && market_price > 0.0f)) {
        return candidate;
    }
    candidate.market = should_use_ordinary_market_execution(
        requested_tick, short_side, market_price, price_step,
        market_orders_allowed, market_order_near_touch_fraction
    );
    float executable_qty = requested_qty;
    if (candidate.market) {
        executable_qty = resize_market_close_qty(
            executable_qty, psize, market_price,
            qty_step, min_qty, min_cost, c_mult
        );
    }
    float ordinary_price = ordinary_market
        ? market_price : float(ordinary_tick) * price_step;
    float reducer_price = candidate.market
        ? market_price : float(requested_tick) * price_step;
    candidate.qty = finalized_reducer_qty_with_ordinary(
        psize, ordinary_qty, ordinary_price,
        executable_qty, reducer_price,
        qty_step, min_qty, min_cost, c_mult
    );
    candidate.tick = requested_tick;
    candidate.is_unstuck = is_unstuck;
    candidate.valid = candidate.qty > 0.0f;
    return candidate;
}

inline void apply_ema_multicoin_reducer_candidate(
    thread EmaMulticoinSideState& side,
    int coin,
    EmaMulticoinReducerCandidate candidate,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    int k,
    int coin_count
) {
    if (!candidate.valid) return;
    int coin_offset = coin * COIN_COLS;
    float market_price = clamped_market_price(
        bars, coin_settings ORGANILLO_PASS, k, coin, coin_count
    );
    float qty_step = coin_settings[coin_offset + 0];
    float price_step = coin_settings[coin_offset + 1];
    float min_qty = coin_settings[coin_offset + 2];
    float min_cost = coin_settings[coin_offset + 3];
    float c_mult = coin_settings[coin_offset + 4];
    float reducer_price = candidate.market
        ? market_price : float(candidate.tick) * price_step;
    float reducer_min = min_entry_qty(
        reducer_price, qty_step, min_qty, min_cost, c_mult
    );
    float ordinary_qty = side.close_qty[coin];
    int ordinary_tick = side.close_tick[coin];
    bool ordinary_market = side.close_market[coin];
    side.secondary_close_qty[coin] = 0.0f;
    side.secondary_close_tick[coin] = 0;
    side.secondary_close_market[coin] = false;
    if (ordinary_qty > 0.0f) {
        float ordinary_price = ordinary_market
            ? market_price : float(ordinary_tick) * price_step;
        float ordinary_min = min_entry_qty(
            ordinary_price, qty_step, min_qty, min_cost, c_mult
        );
        if (ordinary_qty + candidate.qty > side.psize[coin]) {
            ordinary_qty = fmax(
                round_step(side.psize[coin] - candidate.qty, qty_step),
                0.0f
            );
        }
        if (ordinary_qty >= ordinary_min) {
            float remainder = fmax(
                round_step(
                    side.psize[coin] - candidate.qty - ordinary_qty,
                    qty_step
                ),
                0.0f
            );
            float minimum_any = fmin(ordinary_min, reducer_min);
            if (remainder > 0.0f && remainder < minimum_any) {
                ordinary_qty = fmin(
                    side.psize[coin] - candidate.qty,
                    round_step(ordinary_qty + remainder, qty_step)
                );
            }
            side.secondary_close_qty[coin] = ordinary_qty;
            side.secondary_close_tick[coin] = ordinary_tick;
            side.secondary_close_market[coin] = ordinary_market;
        }
    }
    side.close_qty[coin] = candidate.qty;
    side.close_tick[coin] = candidate.tick;
    side.close_market[coin] = candidate.market;
    side.close_is_protective_reducer[coin] = true;
    side.close_is_unstuck_reducer[coin] = candidate.is_unstuck;
}

inline EmaMulticoinReducerCandidate size_ema_multicoin_close(
    EmaMulticoinReducerCandidate candidate,
    thread const EmaMulticoinSideState& side,
    constant int* market_execution_ticks,
    constant int* touch_ticks,
    constant float* coin_settings,
    int k, int coin_count, int coin, bool short_side, bool reducer,
    float touch, float balance, bool gate_enabled, float headroom
) {
    if (!candidate.valid) return candidate;
    int offset = coin * COIN_COLS;
    float price_step = coin_settings[offset + 1];
    float qty_step = coin_settings[offset + 0];
    float quote = float(candidate.tick) * price_step;
    ReplayCloseProjection projection;
    if (!project_replay_close(
            !short_side, side.pprice[coin], quote, touch, candidate.market,
            clamped_market_execution_tick(
                market_execution_ticks, coin_settings, k, coin, coin_count, short_side),
            price_step, qty_step, coin_settings[offset + 2], coin_settings[offset + 3],
            coin_settings[offset + 4], coin_settings[offset + 5], coin_settings[offset + 11],
            projection)) return empty_ema_multicoin_reducer_candidate();
    // Rust OrderType IDs break otherwise equal economic priorities.
    int order_type = candidate.is_unstuck ? (short_side ? 20 : 9)
        : reducer ? (short_side ? 21 : 10) : (short_side ? 29 : 27);
    float priority_touch = touch;
    // Streamed tick buffers cover the current window. A clamped tail mark
    // may lie outside it and has no staged touch proof for this decision.
    if (k >= int(coin_settings[offset + 6]) && k <= int(coin_settings[offset + 7])) {
        int touch_offset = (k * coin_count + coin) * 2;
        priority_touch = replay_close_priority_touch(
            touch, touch_ticks[touch_offset], touch_ticks[touch_offset + 1], price_step
        );
    }
    candidate.priority = replay_close_priority(
        projection, quote, priority_touch, coin, order_type, candidate.qty
    );
    float qty;
#if PASSIVBOT_UNSTUCK_ENABLED
    if (candidate.is_unstuck) {
        candidate.valid = size_capped_replay_unstuck(
            candidate.qty, side.psize[coin], qty_step, projection, balance,
            side.unstuck_close_wel[coin], side.unstuck_close_trigger[coin],
            side.unstuck_close_allowance[coin], gate_enabled, headroom, qty
        );
    } else
#endif
    {
        candidate.valid = size_replay_close(
            candidate.qty, side.psize[coin], qty_step, projection, gate_enabled,
            headroom, true, qty
        );
    }
    if (candidate.valid) {
        candidate.qty = qty;
        candidate.net_pnl = replay_close_net_pnl(projection, qty);
    }
    return candidate;
}

inline EmaMulticoinReducerCandidate preview_ema_multicoin_reducer(
    thread EmaMulticoinSideState& side,
    constant int* market_execution_ticks,
    constant int* touch_ticks,
    constant float* coin_settings,
    int k, int coin_count, int coin, bool short_side,
    float touch, float balance, bool gate_enabled, float headroom,
    bool picked_unstuck, bool market_orders_allowed, float near_touch_fraction
) {
    int offset = coin * COIN_COLS;
    float price_step = coin_settings[offset + 1];
    EmaMulticoinReducerCandidate nominee = make_ema_multicoin_reducer_candidate(
        side.psize[coin], side.close_qty[coin], side.close_tick[coin],
        side.close_market[coin], side.twel_close_qty[coin], side.twel_close_tick[coin],
        false, short_side, touch, coin_settings[offset], price_step,
        coin_settings[offset + 2], coin_settings[offset + 3], coin_settings[offset + 4],
        market_orders_allowed, near_touch_fraction
    );
    if (!gate_enabled && !PASSIVBOT_UNSTUCK_ENABLED) return nominee;
    nominee = size_ema_multicoin_close(
        nominee, side, market_execution_ticks, touch_ticks, coin_settings, k, coin_count, coin,
        short_side, true, touch, balance, gate_enabled, headroom
    );
#if PASSIVBOT_UNSTUCK_ENABLED
    if (!picked_unstuck && side.unstuck_close_qty[coin] > 0.0f) {
        EmaMulticoinReducerCandidate unstuck = empty_ema_multicoin_reducer_candidate();
        unstuck.valid = true;
        unstuck.is_unstuck = true;
        unstuck.qty = side.unstuck_close_qty[coin];
        unstuck.tick = side.unstuck_close_tick[coin];
        unstuck.market = should_use_ordinary_market_execution(
            unstuck.tick, short_side, touch, price_step, market_orders_allowed, near_touch_fraction
        );
        unstuck = size_ema_multicoin_close(
            unstuck, side, market_execution_ticks, touch_ticks, coin_settings, k, coin_count, coin,
            short_side, true, touch, balance, gate_enabled, headroom
        );
        if (unstuck.valid && (!nominee.valid || unstuck.qty > nominee.qty
            || (unstuck.qty == nominee.qty
                && replay_close_preferred(unstuck.priority, nominee.priority)))) return unstuck;
    }
#endif
    return nominee;
}

inline void set_ema_multicoin_ordinary_close_qty(
    thread EmaMulticoinSideState& side, int coin, float qty
) {
    if (side.close_is_protective_reducer[coin]) {
        side.secondary_close_qty[coin] = qty;
        if (qty == 0.0f) side.secondary_close_market[coin] = false;
    } else {
        side.close_qty[coin] = qty;
        if (qty == 0.0f) side.close_market[coin] = false;
    }
}

inline void finalize_ema_multicoin_closes(
    constant int* market_execution_ticks,
    constant int* touch_ticks,
    thread EmaMulticoinSideState* long_side,
    thread EmaMulticoinSideState* short_side,
    thread JointPortfolioAccount& account,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    int k, int coin_count, bool market_orders_allowed, float near_touch_fraction,
    float loss_gate_max_drawdown_fraction, bool gate_enabled
) {
    ReplayLossBudget budget = {};
    if (gate_enabled && !joint_realized_loss_allowance(
            account, loss_gate_max_drawdown_fraction, budget.remaining)) return;
    thread EmaMulticoinSideState* sides[2] = {long_side, short_side};
    bool picked_unstuck = false;
    // Resolve protective reducers before reading the resulting ordinary proposals.
    for (int tier = 0; tier < (gate_enabled ? 2 : 1); ++tier) {
        bool reducer = tier == 0;
        bool processed[2][MAX_COINS] = {};
        for (int rank = 0; rank < 2 * coin_count; ++rank) {
            float headroom = replay_loss_headroom(budget);
            int best_side = -1;
            int best_coin = -1;
            EmaMulticoinReducerCandidate winner = empty_ema_multicoin_reducer_candidate();
            for (int s = 0; s < 2; ++s) {
                if (sides[s] == nullptr) continue;
                thread EmaMulticoinSideState& side = *sides[s];
                for (int c = 0; c < coin_count; ++c) {
                    if (processed[s][c] || !(side.psize[c] > 0.0f) || side.close_is_hsl_panic[c]) continue;
                    float touch = clamped_market_price(
                        bars, coin_settings ORGANILLO_PASS, k, c, coin_count
                    );
                    EmaMulticoinReducerCandidate candidate = empty_ema_multicoin_reducer_candidate();
                    if (reducer) {
                        candidate = preview_ema_multicoin_reducer(
                            side, market_execution_ticks, touch_ticks, coin_settings, k, coin_count, c, s != 0,
                            touch, account.balance, gate_enabled, headroom, picked_unstuck,
                            market_orders_allowed, near_touch_fraction
                        );
                        if (!gate_enabled && !PASSIVBOT_UNSTUCK_ENABLED) {
                            apply_ema_multicoin_reducer_candidate(
                                side, c, candidate, bars, coin_settings ORGANILLO_PASS, k, coin_count
                            );
                            continue;
                        }
                    } else {
                        bool secondary = side.close_is_protective_reducer[c];
                        candidate.qty = secondary ? side.secondary_close_qty[c] : side.close_qty[c];
                        candidate.tick = secondary ? side.secondary_close_tick[c] : side.close_tick[c];
                        candidate.market = secondary ? side.secondary_close_market[c] : side.close_market[c];
                        candidate.valid = candidate.qty > 0.0f;
                        if (!candidate.valid) continue;
                        candidate = size_ema_multicoin_close(
                            candidate, side, market_execution_ticks, touch_ticks, coin_settings, k, coin_count,
                            c, s != 0, false, touch, account.balance, true, headroom
                        );
                        if (!candidate.valid) set_ema_multicoin_ordinary_close_qty(side, c, 0.0f);
                    }
                    if (!candidate.valid) {
                        processed[s][c] = true;
                    } else if (!winner.valid || replay_close_preferred(candidate.priority, winner.priority)) {
                        best_side = s;
                        best_coin = c;
                        winner = candidate;
                    }
                }
            }
            if (!winner.valid) break;
            processed[best_side][best_coin] = true;
            if (reducer) {
                apply_ema_multicoin_reducer_candidate(
                    *sides[best_side], best_coin, winner,
                    bars, coin_settings ORGANILLO_PASS, k, coin_count
                );
                picked_unstuck = picked_unstuck || winner.is_unstuck;
            } else {
                set_ema_multicoin_ordinary_close_qty(*sides[best_side], best_coin, winner.qty);
            }
            if (gate_enabled) spend_replay_loss_budget(budget, winner.net_pnl);
        }
    }
}

inline void finalize_ema_multicoin_reducers_one_side(
    constant int* market_execution_ticks,
    constant int* touch_ticks,
    thread EmaMulticoinSideState& side,
    thread JointPortfolioAccount& account,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    int k, int coin_count, bool short_side, bool market_orders_allowed,
    float near_touch_fraction, float loss_gate_max_drawdown_fraction, bool loss_gate_enabled
) {
    finalize_ema_multicoin_closes(
        market_execution_ticks, touch_ticks, short_side ? nullptr : &side, short_side ? &side : nullptr,
        account, bars, coin_settings ORGANILLO_PASS, k, coin_count, market_orders_allowed,
        near_touch_fraction, loss_gate_max_drawdown_fraction, loss_gate_enabled
    );
}

inline void finalize_ema_multicoin_reducers_fused(
    constant int* market_execution_ticks,
    constant int* touch_ticks,
    thread EmaMulticoinSideState& long_side,
    thread EmaMulticoinSideState& short_side,
    thread JointPortfolioAccount& account,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    int k, int coin_count, bool long_enabled, bool short_enabled, bool market_orders_allowed,
    float near_touch_fraction, float loss_gate_max_drawdown_fraction, bool loss_gate_enabled
) {
    finalize_ema_multicoin_closes(
        market_execution_ticks, touch_ticks, long_enabled ? &long_side : nullptr,
        short_enabled ? &short_side : nullptr, account, bars, coin_settings ORGANILLO_PASS,
        k, coin_count, market_orders_allowed, near_touch_fraction,
        loss_gate_max_drawdown_fraction, loss_gate_enabled
    );
}

inline bool process_ema_multicoin_side_fills(
    constant int* market_execution_ticks,
    thread EmaMulticoinSideState& side,
    thread JointPortfolioAccount& account,
    thread EmaMulticoinFillState& fills,
    constant float* bars,
    constant int* fill_ticks,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    device float* coin_fill_counts,
    int candidate_index,
    int k,
    int coin_count,
    bool short_side,
    bool alive,
    bool collect_coin_fill_counts,
    float market_order_slippage_fraction,
    bool hsl_panic_market,
    thread HslState* opposite_hsl = nullptr,
    bool opposite_has_position = false
) {
#if !PASSIVBOT_HSL_DISABLED
    thread HslState& hsl = side.hsl;
    thread HslState* coin_hsl = side.coin_hsl;
    const bool coin_hsl_mode = PASSIVBOT_HSL_COIN_SCOPES
        && hsl.signal_mode == HSL_SIGNAL_COIN;
#endif
    thread float* psize = side.psize;
    thread float* pprice = side.pprice;
    thread float* last_increase_k = side.last_increase_k;
    thread float* entry_qty = side.entry_qty;
    thread float* close_qty = side.close_qty;
    thread float* secondary_close_qty = side.secondary_close_qty;
    thread float* position_open_k = side.position_open_k;
    thread float* position_last_fill_k = side.position_last_fill_k;
    thread int* entry_tick = side.entry_tick;
    thread int* close_tick = side.close_tick;
    thread int* secondary_close_tick = side.secondary_close_tick;
    thread bool* entry_market = side.entry_market;
    thread bool* close_market = side.close_market;
    thread bool* secondary_close_market = side.secondary_close_market;
    thread bool* close_is_protective_reducer =
        side.close_is_protective_reducer;
    thread bool* close_is_unstuck_reducer = side.close_is_unstuck_reducer;
    thread bool* close_is_hsl_panic = side.close_is_hsl_panic;
#if PASSIVBOT_HSL_COIN_SCOPES
    thread float* coin_realized_pnl = side.coin_realized_pnl;
#endif
    thread float& balance = account.balance;

    bool any_fill = false;
    for (int c = 0; c < coin_count; ++c) {
        const int coin_offset = c * COIN_COLS;
        const int bar_offset = (k * coin_count + c) * 4;
        const int tick_offset = (k * coin_count + c) * 2;
        const float high = bars[bar_offset + 0];
        const float low = bars[bar_offset + 1];
        const float close = bars[bar_offset + 2];
        const int first_valid = int(coin_settings[coin_offset + 6]);
        const int last_valid = int(coin_settings[coin_offset + 7]);
        const bool valid = k >= first_valid && k <= last_valid
            && finite_positive(high) && finite_positive(low)
            && finite_positive(close);
        if (!valid || !alive) continue;
        const float qty_step = coin_settings[coin_offset + 0];
        const float price_step = coin_settings[coin_offset + 1];
        const float c_mult = coin_settings[coin_offset + 4];
        const float maker_fee_fraction = coin_settings[coin_offset + 5];
        const float taker_fee_fraction = coin_settings[coin_offset + 11];

#if PASSIVBOT_HSL_DISABLED
        bool primary_market_panic = false;
        bool primary_ordinary_market = close_market[c];
#else
        bool coin_hsl_panic_market = coin_hsl_mode
            ? coin_override_or(
                coin_overrides, c, HSL_OVERRIDE_START + 5,
                hsl_panic_market ? 1.0f : 0.0f
            ) > 0.5f
            : hsl_panic_market;
        bool primary_market_panic = close_is_hsl_panic[c]
            && coin_hsl_panic_market;
        bool primary_ordinary_market = !close_is_hsl_panic[c]
            && close_market[c];
#endif
        bool filled_close = close_qty[c] > 0.0f && psize[c] > 0.0f
            && (primary_market_panic || primary_ordinary_market || (short_side
                ? close_tick[c] > fill_ticks[tick_offset + 1]
                : close_tick[c] <= fill_ticks[tick_offset + 0]));
        bool filled_secondary_close = secondary_close_qty[c] > 0.0f
            && psize[c] > 0.0f
            && (secondary_close_market[c] || (short_side
                ? secondary_close_tick[c] > fill_ticks[tick_offset + 1]
                : secondary_close_tick[c] <= fill_ticks[tick_offset + 0]));
        bool secondary_first = filled_secondary_close
            && (!filled_close || (short_side
                ? secondary_close_tick[c] > close_tick[c]
                : secondary_close_tick[c] < close_tick[c]));
        bool executed_close = false;
        for (int close_rank = 0; close_rank < 2; ++close_rank) {
            bool use_secondary = secondary_first
                ? close_rank == 0 : close_rank == 1;
            bool reachable = use_secondary
                ? filled_secondary_close : filled_close;
            if (!reachable || psize[c] <= 0.0f) continue;
            int executed_tick = use_secondary
                ? secondary_close_tick[c] : close_tick[c];
            float requested_qty = use_secondary
                ? secondary_close_qty[c] : close_qty[c];
#if PASSIVBOT_HSL_DISABLED
            bool market_panic = false;
#else
            bool market_panic = !use_secondary && primary_market_panic;
#endif
            bool market_execution = market_panic || (use_secondary
                ? secondary_close_market[c] : primary_ordinary_market);
            float fill_price = market_execution
                ? ordinary_market_fill_price(
                    market_execution_tick_at(market_execution_ticks, k, c, coin_count, short_side), price_step
                )
                : float(executed_tick) * price_step;
            float adjusted = fmin(
                round_step(requested_qty, qty_step), psize[c]
            );
            if (!(adjusted > 0.0f)) continue;
            float pnl = adjusted * c_mult * (short_side
                ? pprice[c] - fill_price
                : fill_price - pprice[c]);
            float net_pnl = pnl
                - adjusted * fill_price * c_mult
                    * (market_execution ? taker_fee_fraction : maker_fee_fraction);
#if PASSIVBOT_HSL_DISABLED
            bool is_hsl_panic = false;
#else
            bool is_hsl_panic = !use_secondary
                && close_is_hsl_panic[c];
#endif
            record_ema_multicoin_close_fill(
                side, account, fills, coin_fill_counts,
                candidate_index, coin_count, c, k, pnl, net_pnl,
                adjusted, fill_price, adjusted * fill_price * c_mult
                    * (market_execution ? taker_fee_fraction : maker_fee_fraction),
                fmax(round_step(psize[c] - adjusted, qty_step), 0.0f),
                pprice[c], short_side,
                is_hsl_panic, collect_coin_fill_counts,
                opposite_hsl, opposite_has_position
            );
            float new_size = fmax(
                round_step(psize[c] - adjusted, qty_step), 0.0f
            );
            bool went_flat = new_size <= 0.0f;
            psize[c] = new_size;
            if (went_flat) {
                pprice[c] = 0.0f;
                position_open_k[c] = -1.0f;
            }
            record_ema_multicoin_volume(fills, account, side, c, k, adjusted, fill_price, balance, c_mult);
            if (use_secondary) {
                secondary_close_qty[c] = 0.0f;
                secondary_close_market[c] = false;
            } else {
                close_qty[c] = 0.0f;
                close_market[c] = false;
                close_is_protective_reducer[c] = false;
                close_is_unstuck_reducer[c] = false;
                close_is_hsl_panic[c] = false;
                side.close_hsl_origin[c] = 0u;
            }
            executed_close = true;
        }
        if (executed_close) any_fill = true;

#ifdef PASSIVBOT_ORGANILLO
        if (!ORGANILLO_ALLOWED(k, c, coin_count) && psize[c] <= 0.0f) entry_qty[c] = 0.0f;
#endif
#if !PASSIVBOT_HSL_DISABLED
        if (!hsl_entry_allowed(side.hsl, c)) {
            entry_qty[c] = 0.0f;
            entry_market[c] = false;
        }
#endif
        bool was_flat = psize[c] <= 0.0f;
        bool filled_entry = entry_qty[c] > 0.0f
            && (entry_market[c] || (short_side
                ? entry_tick[c] <= fill_ticks[tick_offset + 0]
                : entry_tick[c] > fill_ticks[tick_offset + 1]));
        if (filled_entry) {
            float fill_price = entry_market[c]
                ? ordinary_market_fill_price(
                    market_execution_tick_at(market_execution_ticks, k, c, coin_count, !short_side), price_step
                )
                : float(entry_tick[c]) * price_step;
            float adjusted = round_step(entry_qty[c], qty_step);
            float fee = adjusted * fill_price * c_mult
                * (entry_market[c] ? taker_fee_fraction : maker_fee_fraction);
#if !PASSIVBOT_HSL_DISABLED
            hsl_before_fill(side.hsl, account.balance, fill_price, k, c);
#endif
            record_realized_net(
                -fee, account,
                fills.fill_count,
                fills.fill_count_entry, fills.fill_count_long,
                float(k),
                true, !short_side
            );
#if PASSIVBOT_HSL_COIN_SCOPES
            coin_realized_pnl[c] -= fee;
#endif
            if (collect_coin_fill_counts) {
                coin_fill_counts[candidate_index * coin_count + c] += 1.0f;
            }
            float new_size = round_step(psize[c] + adjusted, qty_step);
            float new_price = was_flat ? fill_price
                : pprice[c] * (psize[c] / fmax(new_size, 1.0e-12f))
                    + fill_price * (adjusted / fmax(new_size, 1.0e-12f));
            if (was_flat) position_open_k[c] = float(k);
            psize[c] = new_size;
            pprice[c] = new_price;
#if !PASSIVBOT_HSL_DISABLED
            hsl_after_fill(side.hsl, account.balance, -fee,
                new_size, new_price, fill_price, k, c);
#endif
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
            HslPairFact fact;
            fact.delta = short_side ? -adjusted : adjusted;
            fact.price = fill_price;
            fact.realized = 0.0f;
            fact.fee = -fee;
            hsl_pair_ring_capture(side.coin_hsl[c].facts, fact, k,
                fills.hsl_fill_sequence++, short_side ? -new_size : new_size,
                new_price, short_side);
#endif
            last_increase_k[c] = float(k);
            record_ema_multicoin_volume(fills, account, side, c, k, adjusted, fill_price, balance, c_mult);
            entry_qty[c] = 0.0f;
            entry_market[c] = false;
            any_fill = true;
        }
        if (executed_close || filled_entry) {
            position_last_fill_k[c] = psize[c] > 0.0f ? float(k) : -1.0f;
        }
    }
    return any_fill;
}

inline void clear_ema_multicoin_coin_orders(
    thread EmaMulticoinSideState& side,
    int coin
) {
    side.entry_qty[coin] = 0.0f;
    side.close_qty[coin] = 0.0f;
    side.secondary_close_qty[coin] = 0.0f;
    side.twel_close_qty[coin] = 0.0f;
#if PASSIVBOT_UNSTUCK_ENABLED
    side.unstuck_close_qty[coin] = 0.0f;
#endif
    side.entry_tick[coin] = 0;
    side.close_tick[coin] = 0;
    side.secondary_close_tick[coin] = 0;
    side.twel_close_tick[coin] = 0;
#if PASSIVBOT_UNSTUCK_ENABLED
    side.unstuck_close_tick[coin] = 0;
#endif
    side.entry_market[coin] = false;
    side.close_market[coin] = false;
    side.secondary_close_market[coin] = false;
    side.close_is_protective_reducer[coin] = false;
    side.close_is_unstuck_reducer[coin] = false;
    side.close_is_hsl_panic[coin] = false;
    side.close_hsl_origin[coin] = 0u;
}

inline bool force_close_ema_multicoin_delisted_position(
    constant int* market_execution_ticks,
    thread EmaMulticoinSideState& side,
    thread JointPortfolioAccount& account,
    thread EmaMulticoinFillState& fills,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    device float* coin_fill_counts,
    int candidate_index,
    int k,
    int coin_count,
    int coin,
    bool short_side,
    bool collect_coin_fill_counts,
    float market_order_slippage_fraction,
    thread HslState* opposite_hsl = nullptr,
    bool opposite_has_position = false
) {
    if (!(side.psize[coin] > 0.0f && side.pprice[coin] > 0.0f)) {
        return false;
    }
    const int coin_offset = coin * COIN_COLS;
    const int bar_offset = (k * coin_count + coin) * 4;
    const float close = bars[bar_offset + 2];
    if (!finite_positive(close)) return false;
    const float price_step = coin_settings[coin_offset + 1];
    const float c_mult = coin_settings[coin_offset + 4];
    const float taker_fee_fraction = coin_settings[coin_offset + 11];
    const float close_price = ordinary_market_fill_price(
                    market_execution_tick_at(market_execution_ticks, k, coin, coin_count, short_side), price_step
                );
    const float close_qty = side.psize[coin];
    const float position_price = side.pprice[coin];
    const float pnl = close_qty * c_mult * (
        short_side
            ? position_price - close_price
            : close_price - position_price
    );
    const float net_pnl = pnl
        - close_qty * close_price * c_mult * taker_fee_fraction;
    record_ema_multicoin_close_fill(
        side, account, fills, coin_fill_counts,
        candidate_index, coin_count, coin, k, pnl, net_pnl,
        close_qty, close_price, close_qty * close_price * c_mult * taker_fee_fraction,
        0.0f, position_price, short_side,
        true, collect_coin_fill_counts,
        opposite_hsl, opposite_has_position, true
    );
    side.psize[coin] = 0.0f;
    side.pprice[coin] = 0.0f;
    side.position_open_k[coin] = -1.0f;
    record_ema_multicoin_volume(fills, account, side, coin, k + 1, close_qty, close_price, account.balance, c_mult);
    side.position_last_fill_k[coin] = -1.0f;
    return true;
}

inline bool force_close_ema_multicoin_delisted_one_side(
    constant int* market_execution_ticks,
    thread EmaMulticoinSideState& side,
    thread JointPortfolioAccount& account,
    thread EmaMulticoinFillState& fills,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    device float* coin_fill_counts,
    int candidate_index,
    int k,
    int timestep_count,
    float interval_ms,
    int coin_count,
    bool short_side,
    bool collect_coin_fill_counts,
    float market_order_slippage_fraction
) {
    bool any_close = false;
    for (int c = 0; c < coin_count; ++c) {
        const int last_valid = int(coin_settings[c * COIN_COLS + 7]);
        if (k != last_valid || !multicoin_tail_indicates_delisting(last_valid, timestep_count, interval_ms)) continue;
        const bool closed = force_close_ema_multicoin_delisted_position(
            market_execution_ticks,
            side, account, fills, bars, coin_settings ORGANILLO_PASS, coin_fill_counts,
            candidate_index, k, coin_count, c, short_side,
            collect_coin_fill_counts, market_order_slippage_fraction
        );
        if (closed) clear_ema_multicoin_coin_orders(side, c);
        any_close = any_close || closed;
    }
    return any_close;
}

inline bool force_close_ema_multicoin_delisted_fused(
    constant int* market_execution_ticks,
    thread EmaMulticoinSideState& long_side,
    thread EmaMulticoinSideState& short_side,
    thread JointPortfolioAccount& account,
    thread EmaMulticoinFillState& fills,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    device float* coin_fill_counts,
    int candidate_index,
    int k,
    int timestep_count,
    float interval_ms,
    int coin_count,
    bool collect_coin_fill_counts,
    float market_order_slippage_fraction
) {
    bool any_close = false;
    for (int c = 0; c < coin_count; ++c) {
        const int last_valid = int(coin_settings[c * COIN_COLS + 7]);
        if (k != last_valid || !multicoin_tail_indicates_delisting(last_valid, timestep_count, interval_ms)) continue;
        bool short_has_position = false;
        for (int other_coin = 0; other_coin < coin_count; ++other_coin) {
            short_has_position = short_has_position || short_side.psize[other_coin] > 0.0f;
        }
        const bool long_closed = force_close_ema_multicoin_delisted_position(
            market_execution_ticks,
            long_side, account, fills, bars, coin_settings ORGANILLO_PASS, coin_fill_counts,
            candidate_index, k, coin_count, c, false,
            collect_coin_fill_counts, market_order_slippage_fraction,
            &short_side.hsl, short_has_position
        );
        bool long_has_position = false;
        for (int other_coin = 0; other_coin < coin_count; ++other_coin) {
            long_has_position = long_has_position || long_side.psize[other_coin] > 0.0f;
        }
        const bool short_closed = force_close_ema_multicoin_delisted_position(
            market_execution_ticks,
            short_side, account, fills, bars, coin_settings ORGANILLO_PASS, coin_fill_counts,
            candidate_index, k, coin_count, c, true,
            collect_coin_fill_counts, market_order_slippage_fraction,
            &long_side.hsl, long_has_position
        );
        if (long_closed || short_closed) {
            clear_ema_multicoin_coin_orders(long_side, c);
            clear_ema_multicoin_coin_orders(short_side, c);
        }
        any_close = any_close || long_closed || short_closed;
    }
    return any_close;
}

// A temporal dispatch boundary preserves the entire candidate replay. Output
// finalization runs only at its actual end step; partial chunks never become scores.
#if PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE && (!PASSIVBOT_EMA_MULTICOIN_CHUNKED || !PASSIVBOT_HSL_FACTUAL_ONLY)
#error CUDA global replay state requires factual temporal EMA Anchor replay
#endif
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
struct EmaMulticoinReplayState {
    EmaMulticoinSideState side;
    JointPortfolioAccount account;
    EmaMulticoinFillState fills;

    bool alive;
    bool equity_started;

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
    ExposureRmsState exposure_rms;
#endif
    float first_fill_k;
    float last_fill_k;

    float first_eq_k;
    float last_eq_k;
    int liquidation_day;
#if !PASSIVBOT_HSL_DISABLED
    HslTimeObservation hsl_time;
#endif

};
kernel void passivbot_ema_multicoin_replay_state_bytes(device uint* result) {
    result[0] = sizeof(EmaMulticoinReplayState);
}
struct EmaMulticoinFusedReplayState {
    EmaMulticoinReplayState common;
    EmaMulticoinSideState short_side;
};
kernel void passivbot_ema_multicoin_fused_replay_state_bytes(device uint* result) {
    result[0] = sizeof(EmaMulticoinFusedReplayState);
}

#endif

inline void passivbot_ema_anchor_multicoin_impl(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant float* hour_log_ranges,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    constant float* params,
    constant int* bootstrap_counts,
    constant float* run_settings,
    constant int* sizes,
    constant int* end_steps,
#if PASSIVBOT_BTC_PRICES_ENABLED
    constant float* btc_prices,
#endif
    device float* daily,
    device float* scalars,
    device float* coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    device float* core_output,
#endif
    device HslNode* hsl_trees,
    device int* hsl_rows,
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    device EmaMulticoinReplayState* replay_states,
    constant int* replay_range,
#endif
    uint b,
    bool short_side
) {
    const int B = sizes[0];
    const int T = sizes[1];
    const int C = sizes[2];
    const int requested_start_k = sizes[4];
    const int global_warmup = sizes[5];
    const int start_day_minute = sizes[6];
    if (b >= uint(B)) return;
    const int stop_k = clamp(end_steps[b], 1, T - 1);
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    const int begin_k = replay_range[0];
    const int chunk_stop_k = min(replay_range[1], stop_k);
    if (begin_k >= stop_k && begin_k > 1) return;
    if (begin_k > 1 && scalars[int(b) * SCALAR_COLS + 9] < -1.0f) return;
#else
    const int begin_k = 1;
    const int chunk_stop_k = stop_k;
#endif
    const bool collect_coin_fill_counts = run_settings[6] > 0.5f;
    if (collect_coin_fill_counts && begin_k == 1) {
        for (int c = 0; c < C; ++c) {
            coin_fill_counts[int(b) * C + c] = 0.0f;
        }
    }

    const int po = int(b) * PARAM_COLS;
    const EmaMulticoinSideConfig config = load_ema_multicoin_side_config(params, po);
    const float base_qty_fraction = config.base_qty_fraction;
    const float twel = config.twel;
    const int n_positions = config.n_positions;
    const float allowance_fraction = config.allowance_fraction;
#if PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE
    // CUDA keeps each candidate's side state in its existing temporal row.
    // HSL binds the current chunk's transient context before it is used.
    device EmaMulticoinSideState& side = replay_states[b].side;
    const bool init_side_state = begin_k == 1;
#else
    PASSIVBOT_GPU_SIDE_STATE(EmaMulticoinSideState, side, 0);
    const bool init_side_state = begin_k <= 1;
#endif
    if (init_side_state) {
        init_ema_multicoin_side_state(
            side, config, coin_settings ORGANILLO_PASS, coin_overrides, C
        );
    }
    thread HslState& hsl = side.hsl;
    const bool coin_hsl_mode = PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode;
    thread HslState* coin_hsl = side.coin_hsl;

    const float starting_balance = run_settings[0];
    const float liquidation_floor = run_settings[1];
    const float interval_ms = run_settings[2];
    const float score_hysteresis = fmax(run_settings[4], 0.0f);
    const float loss_gate_max_drawdown_fraction = params[po + 47];
    const bool loss_gate_enabled = run_settings[14] > 0.5f;
    const float market_order_slippage_fraction = fmax(run_settings[7], 0.0f);
    const bool hsl_panic_market = run_settings[8] > 0.5f;
    const bool market_orders_allowed = run_settings[9] > 0.5f;
    const float market_order_near_touch_fraction = fmax(
        run_settings[10], 0.0f
    );
    const bool filter_by_min_effective_cost = run_settings[11] > 0.5f;
    const bool side_activation = run_settings[15] > 0.5f;

    thread float* psize = side.psize;
    thread float* pprice = side.pprice;
    thread float* entry_qty = side.entry_qty;
    thread float* close_qty = side.close_qty;
    thread float* secondary_close_qty = side.secondary_close_qty;
    thread float* position_open_k = side.position_open_k;
    thread float* position_last_fill_k = side.position_last_fill_k;
#if !PASSIVBOT_HSL_DISABLED
    thread float* coin_realized_pnl = side.coin_realized_pnl;
#endif

    JointPortfolioAccount account = init_joint_portfolio_account(starting_balance);
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    account.core = init_core_gpu(starting_balance, max(max(global_warmup, 1) + 1, requested_start_k));
#endif
    thread float& balance = account.balance;
    thread float& realized_pnl_cumsum_last = account.realized_pnl_total;
    EmaMulticoinFillState fills = init_ema_multicoin_fill_state();

    thread float& fill_count = fills.fill_count;
    thread float& fill_count_entry = fills.fill_count_entry;
    thread float& fill_count_long = fills.fill_count_long;

    bool alive = true;
    bool equity_started = false;

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
    ExposureRmsState exposure_rms = init_exposure_rms();
#endif

    float first_fill_k = -1.0f;
    float last_fill_k = -1.0f;

    float first_eq_k = -1.0f;
    float last_eq_k = -1.0f;
    int liquidation_day = -1;
    HslTimeObservation hsl_time = init_hsl_time_observation();
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    hsl_time.last_step = account.core.start_step - 1.0f;
#endif



#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    if (begin_k > 1) {
#if !PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE
        side = replay_states[b].side;
#endif
        account = replay_states[b].account;
        fills = replay_states[b].fills;

        alive = replay_states[b].alive;
        equity_started = replay_states[b].equity_started;

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        exposure_rms = replay_states[b].exposure_rms;
#endif
        first_fill_k = replay_states[b].first_fill_k;
        last_fill_k = replay_states[b].last_fill_k;

        first_eq_k = replay_states[b].first_eq_k;
        last_eq_k = replay_states[b].last_eq_k;
        liquidation_day = replay_states[b].liquidation_day;
#if !PASSIVBOT_HSL_DISABLED
        hsl_time = replay_states[b].hsl_time;
#endif

    }
#endif

#if !PASSIVBOT_HSL_DISABLED
    bind_hsl_multicoin_hsl(side.hsl, side.coin_hsl,
        hsl_trees, hsl_rows, int(b) * (C + 1), C, begin_k <= 1, true
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
        , int(run_settings[12])
#endif
    );
    HslReplayContext factual_context = hsl_replay_context(
        bars, coin_settings, C, COIN_COLS, run_settings[13] > 0.5f);
#if PASSIVBOT_HSL_COIN_SCOPES
    attach_hsl_replay_side(factual_context, side.hsl, side.coin_hsl, 0, short_side);
#else
    attach_hsl_replay_side(factual_context, side.hsl, side.coin_risk, 0, short_side);
#endif
#endif
    configure_joint_realized_memory(account, params[po + 46],
        PASSIVBOT_UNSTUCK_ENABLED || loss_gate_enabled, multicoin_interval_minutes(interval_ms));
    for (int k = begin_k; k < chunk_stop_k; ++k) {
        if (alive && (held_positions_have_missing_prices(side.psize, bars, coin_settings ORGANILLO_PASS, k, C))) {
            // The decoder rejects -2 as unavailable held-position valuation.
            scalars[int(b) * SCALAR_COLS + 9] = -2.0f;
            return;
        }

        const int day_index = multicoin_utc_day_index(
            start_day_minute, k, interval_ms
        );

        prepare_coin_hsl_budgets(
            side.coin_hsl, (PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode), config.scale_hsl_budget,
            config.twel, wallet_exposure_denominator_n_positions(
                config.n_positions, side.max_tradable_seen),
            coin_overrides, C, 11, 12, config.allowance_fraction
        );
        bool any_fill = process_ema_multicoin_side_fills(
            market_execution_ticks,
            side, account, fills,
            bars, fill_ticks, coin_settings ORGANILLO_PASS, coin_overrides,
            coin_fill_counts, int(b), k, C, short_side, alive,
            collect_coin_fill_counts, market_order_slippage_fraction,
            hsl_panic_market
        );
        update_ema_multicoin_side_indicators(
            side, config, bars, hour_log_ranges,
            coin_settings ORGANILLO_PASS, k, C, coin_overrides,
            bootstrap_counts + int(b) * C * 10,
            k > max(global_warmup, 1) && k >= requested_start_k
        );

        int tradable_count = count_ema_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, coin_overrides, k, C, short_side, side.psize
        );
#ifdef PASSIVBOT_ORGANILLO
        // Rust's TWEL repair denominator counts GracefulStop symbols.
        const int twel_tradable_count = count_ema_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, coin_overrides, k, C, short_side, side.psize, false
        );
#else
        const int twel_tradable_count = tradable_count;
#endif
        const bool post_fill_balance_depleted = isfinite(balance) && balance <= 0.0f;
        const bool past_activation_guard =
            k > max(global_warmup, 1) && k >= requested_start_k;
        if (alive && !post_fill_balance_depleted && past_activation_guard) {
            side.max_tradable_seen = max(
                side.max_tradable_seen, tradable_count
            );
        }
        const int effective_n_positions =
            wallet_exposure_denominator_n_positions(
                n_positions, side.max_tradable_seen
            );
        const bool entry_capacity = effective_n_positions > 0
            && side.max_tradable_seen > 0 && twel > 0.0f;
        const bool entries_enabled = side_activation && entry_capacity;
        const bool can_generate = alive && past_activation_guard
            && (entry_capacity || ema_multicoin_side_has_position(side, C));
        equity_started = equity_started || can_generate;
#ifdef PASSIVBOT_ORGANILLO
        // Account for flat ineligible days once the ordinary side is ready.
        // The sticky clock avoids rescanning after its first ready candle.
        if (!equity_started && alive && past_activation_guard && n_positions > 0) {
            equity_started = count_ema_multicoin_tradable_coins(
                bars, coin_settings ORGANILLO_PASS, coin_overrides, k, C, short_side, side.psize, false) > 0;
        }
#endif
#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        if (alive && !post_fill_balance_depleted && past_activation_guard)
            update_exposure_rms_budgets(exposure_rms, bars, coin_settings, coin_overrides,
                k, C, effective_n_positions, short_side, twel, 11);
#endif
        // Refresh HSL after fills, before forager selection and next orders.
#if !PASSIVBOT_HSL_DISABLED
        const float hsl_unrealized = accumulate_ema_multicoin_side_unrealized_pnl(
            side, bars, coin_settings ORGANILLO_PASS, k, C, short_side, 0.0f
        );
        // Only a depleted fill terminates at start(k). A positive-balance
        // liquidation caused by this completed close still samples end(k).
        const bool hsl_report_at_fill_boundary = post_fill_balance_depleted;
        if (any_fill && !hsl_report_at_fill_boundary) {
            HslFillTimeReport fill_report = observed_multicoin_hsl_fill_time(
                side.hsl, side.coin_hsl, C, effective_n_positions, k);
            if (fill_report.observed)
                record_hsl_time_observation(hsl_time, float(k - 1), fill_report.tier);
        }
        const bool has_hsl_position = ema_multicoin_side_has_position(side, C);
        const bool hsl_has_blocking_orders = ema_multicoin_side_has_blocking_orders(
            side, config, bars, coin_settings ORGANILLO_PASS, k, C
        );
#endif
        // Held positions have valid valuation candles; unavailable tails are unheld.
        // Missing held-position prices were rejected before this bar's fills.
#if !PASSIVBOT_HSL_DISABLED
        if (ORGANILLO_ACCOUNTING_GATE(can_generate, (equity_started && past_activation_guard))
            && alive && balance > 0.0f
            && (balance + hsl_unrealized > liquidation_floor
                || hsl_mark_terminal_observation_eligible(
                    balance, balance + hsl_unrealized, liquidation_floor,
                    hsl_report_at_fill_boundary))) {
            if (coin_hsl_mode) {
                if (effective_n_positions > 0) hsl_completed_marks(factual_context, k);
                for (int c = 0; c < C; ++c) {
                    if (!hsl_coin_scope_active(coin_hsl[c], effective_n_positions,
                            psize[c] != 0.0f)) continue;
                    int coin_offset = c * COIN_COLS;
                    int bar_offset = (k * C + c) * 4;
                    float close = bars[bar_offset + 2];
                    bool valid = k >= int(coin_settings[coin_offset + 6])
                        && k <= int(coin_settings[coin_offset + 7])
                        && finite_positive(close);
                    bool mark_valid = k >= int(coin_settings[coin_offset + 6])
                        && k <= int(coin_settings[coin_offset + 7])
                        && isfinite(close);
                    float coin_hsl_unrealized = psize[c] > 0.0f
                        && mark_valid
                        ? psize[c] * coin_settings[coin_offset + 4]
                            * (short_side ? pprice[c] - close : close - pprice[c])
                        : 0.0f;
                    int coin_mode = hsl_mode(coin_hsl[c], psize[c] > 0.0f);
                    bool coin_hsl_has_blocking_orders = valid && coin_mode != 3 && (
                        entry_qty[c] > 0.0f || close_qty[c] > 0.0f
                            || secondary_close_qty[c] > 0.0f
                    );
                    coin_hsl[c].slot_count = float(effective_n_positions);
                    coin_hsl[c].budget_multiplier = coin_hsl_budget_multiplier(
                        config.scale_hsl_budget, config.twel, effective_n_positions,
                        coin_overrides, c, 11, 12, config.allowance_fraction
                    );
                    observe_hsl_event(
                        coin_hsl[c], balance, 0.0f, coin_hsl_unrealized,
                        psize[c] > 0.0f, k + 1, false
                    );
                }
            } else {
                update_hsl(
                    hsl, balance, starting_balance,
                    realized_pnl_cumsum_last, hsl_unrealized,
                    has_hsl_position, hsl_has_blocking_orders,
                    float(k), interval_ms
                );
            }

        }
#endif
#if !PASSIVBOT_HSL_DISABLED
        if (!valid_hsl_multicoin_hsl(hsl, coin_hsl, C)) {
            scalars[int(b) * SCALAR_COLS + 9] = hsl_multicoin_failure_status(side.hsl, side.coin_hsl, C);
            return;
        }
#endif
#if PASSIVBOT_HSL_DISABLED
        int current_hsl_mode = 0;
#else
        int current_hsl_mode = coin_hsl_mode
            ? 0 : hsl_mode(hsl, has_hsl_position);
#endif

        advance_joint_realized_memory(account, k + 1);
        if (!account.realized_decay_valid) {
            scalars[int(b) * SCALAR_COLS + 9] = -8.0f;
            return;
        }
        if (can_generate) {
            if (entries_enabled) {
                if (!update_ema_multicoin_side_selection(
                    side, config, bars, coin_settings ORGANILLO_PASS, coin_overrides,
                    k, C, short_side,
                    any_fill,
                    effective_n_positions,
                    score_hysteresis, 0ul,
                    filter_by_min_effective_cost, account.balance
                )) {
                    scalars[int(b) * SCALAR_COLS + 9] = -9.0f;
                    return;
                }
            }
            generate_ema_multicoin_side_orders(
                side, config, account,
                bars, touch_ticks, market_execution_ticks, coin_settings ORGANILLO_PASS, coin_overrides,
                k, C, short_side, entries_enabled, twel_tradable_count, effective_n_positions,
                current_hsl_mode, market_orders_allowed,
                market_order_near_touch_fraction, 0ul
            );
            if (!account.realized_decay_valid) {
                scalars[int(b) * SCALAR_COLS + 9] = -8.0f;
                return;
            }
            finalize_ema_multicoin_reducers_one_side(
                market_execution_ticks, touch_ticks,
                side, account, bars, coin_settings ORGANILLO_PASS, k, C, short_side,
                market_orders_allowed, market_order_near_touch_fraction,
                loss_gate_max_drawdown_fraction, loss_gate_enabled
            );
            if (!account.realized_decay_valid) {
                scalars[int(b) * SCALAR_COLS + 9] = -8.0f;
                return;
            }
        }

        bool forced_delist_fill = false;
        if (alive && balance > 0.0f) {
            forced_delist_fill = force_close_ema_multicoin_delisted_one_side(
                market_execution_ticks,
                side, account, fills, bars, coin_settings ORGANILLO_PASS,
                coin_fill_counts, int(b), k, T, interval_ms, C, short_side,
                collect_coin_fill_counts, market_order_slippage_fraction
            );
        }
        any_fill = any_fill || forced_delist_fill;
        if (any_fill) {
            if (last_fill_k >= 0.0f) {

            }
            if (first_fill_k < 0.0f) first_fill_k = float(k);
            last_fill_k = float(k);
        }

#if PASSIVBOT_CORE_REQUEST_MASK != 0
        float core_gross_notional = 0.0f;
        float core_unrealized_long = 0.0f;
        float core_unrealized_short = 0.0f;
#endif
        float unrealized = 0.0f;
#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        float rms_position[2] = {0.0f, 0.0f};
#endif
        for (int c = 0; c < C; ++c) {
            int coin_offset = c * COIN_COLS;
            int bar_offset = (k * C + c) * 4;
            float close = bars[bar_offset + 2];
            bool mark_valid = k >= int(coin_settings[coin_offset + 6])
                && k <= int(coin_settings[coin_offset + 7])
                && isfinite(close);
            if (psize[c] > 0.0f) {
#if PASSIVBOT_CORE_REQUEST_MASK != 0
                // A fill-boundary terminal sees completed marks and actual executions only.
                const float core_price = post_fill_balance_depleted
                    ? (account.core.fill_mark_step[c] == float(k)
                        ? account.core.fill_mark_price[c] : bars[((k - 1) * C + c) * 4 + 2])
                    : close;
                core_gross_notional += fabs(psize[c] * core_price * coin_settings[coin_offset + 4]);
                const float core_upnl = psize[c] * coin_settings[coin_offset + 4]
                    * (short_side ? pprice[c] - core_price : core_price - pprice[c]);
                if (short_side) core_unrealized_short += core_upnl;
                else core_unrealized_long += core_upnl;
#endif

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
                const float e = psize[c] * pprice[c] * coin_settings[coin_offset + 4] / balance;

                rms_position[int(short_side)] += exposure_rms_position_moment(e,
                    exposure_rms.base_wel[int(short_side) * MAX_COINS + c], twel);
#endif
                if (mark_valid) {
                    unrealized += psize[c] * coin_settings[coin_offset + 4]
                        * (short_side ? pprice[c] - close : close - pprice[c]);
                }
            }
        }
        float equity = balance + unrealized;
#if !PASSIVBOT_HSL_DISABLED
        if (ORGANILLO_ACCOUNTING_GATE(can_generate, (equity_started && past_activation_guard))
            && alive && balance > 0.0f
            && (equity > liquidation_floor || hsl_mark_terminal_observation_eligible(
                balance, equity, liquidation_floor, hsl_report_at_fill_boundary))) {

            const int sampled_tier = record_multicoin_hsl_report(hsl, coin_hsl, C, effective_n_positions);
            if (sampled_tier >= 0) {
                record_hsl_time_observation(hsl_time, float(k), sampled_tier);
            }
        }
#endif
#if PASSIVBOT_CORE_REQUEST_MASK != 0
        if (alive && float(k) >= account.core.start_step) {
            account.core.net_profit_long = short_side ? 0.0f : account.core.realized_long + core_unrealized_long;
            account.core.net_profit_short = short_side ? account.core.realized_short + core_unrealized_short : 0.0f;
            const float core_equity = post_fill_balance_depleted
                ? account.balance + core_unrealized_long + core_unrealized_short : equity;
            const bool core_liquidated = account.balance <= 0.0f || equity <= liquidation_floor;
            const int core_step = k + (core_liquidated && post_fill_balance_depleted ? 0 : 1);
#if PASSIVBOT_EXPOSURE_RMS_ENABLED
            const float core_util_long = rms_position[0];
            const float core_util_short = rms_position[1];
#else
            const float core_util_long = 0.0f;
            const float core_util_short = 0.0f;
            if (CORE_WANTS(UTIL_LONG)) account.core.utilization_long_invalid = 1.0f;
            if (CORE_WANTS(UTIL_SHORT)) account.core.utilization_short_invalid = 1.0f;
#endif
            core_observe_equity(account.core, core_equity, core_step, start_day_minute,
                core_gross_notional, core_util_long, core_util_short,
                core_liquidated && post_fill_balance_depleted, core_output, core_row_offset(int(b), T));
            account.core.liquidated = core_liquidated ? 1.0f : 0.0f;
        }
#endif
        bool active = equity_started && alive;
        if (active) {
            // Ordinary side-equity statistics share the factual equity clock,
            // independent of HSL mode, permission and protection specialization.
            if (first_eq_k < 0.0f) first_eq_k = float(k);
            last_eq_k = float(k);
            bool liquidated = balance <= 0.0f || equity <= liquidation_floor;


            if (liquidated) {
#if !PASSIVBOT_HSL_DISABLED
                // Normal bar reports are at k+1 in CPU time; a terminal fill
                // is at k. Our relative clock therefore uses k or k-1.
                advance_hsl_time_observation(
                    hsl_time, float(k) - (hsl_report_at_fill_boundary ? 1.0f : 0.0f));
#endif
                alive = false;
                liquidation_day = day_index;
            }
        }
        if (!(valid_hsl_multicoin_hsl(side.hsl, side.coin_hsl, C))) {
            scalars[int(b) * SCALAR_COLS + 9] = hsl_multicoin_failure_status(side.hsl, side.coin_hsl, C);
            return;
        }
}

#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    if (chunk_stop_k < stop_k) {
#if !PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE
        replay_states[b].side = side;
#endif
        replay_states[b].account = account;
        replay_states[b].fills = fills;

        replay_states[b].alive = alive;
        replay_states[b].equity_started = equity_started;

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        replay_states[b].exposure_rms = exposure_rms;
#endif
        replay_states[b].first_fill_k = first_fill_k;
        replay_states[b].last_fill_k = last_fill_k;

        replay_states[b].first_eq_k = first_eq_k;
        replay_states[b].last_eq_k = last_eq_k;
        replay_states[b].liquidation_day = liquidation_day;
#if !PASSIVBOT_HSL_DISABLED
        replay_states[b].hsl_time = hsl_time;
#endif

        return;
    }
#endif


    float total_size = 0.0f;
    float total_cost = 0.0f;
    int open_positions = 0;
    for (int c = 0; c < C; ++c) {
        if (psize[c] <= 0.0f) continue;
        total_size += psize[c];
        total_cost += psize[c] * pprice[c] * coin_settings[c * COIN_COLS + 4];
        open_positions += 1;
    }

    int scalar_offset = int(b) * SCALAR_COLS;

    scalars[scalar_offset + 3] = first_fill_k >= 0.0f
        ? first_fill_k * interval_ms : -1.0f;
    scalars[scalar_offset + 4] = last_fill_k >= 0.0f
        ? last_fill_k * interval_ms : -1.0f;

    // Both indices are exact within the admitted native replay length.
    scalars[scalar_offset + 7] = first_eq_k;
    scalars[scalar_offset + 8] = last_eq_k;
    scalars[scalar_offset + 9] = float(liquidation_day);
    scalars[scalar_offset + 10] = balance;
    scalars[scalar_offset + 11] = short_side ? 0.0f : total_size;
    scalars[scalar_offset + 12] = short_side ? 0.0f : total_cost;
    scalars[scalar_offset + 13] = alive ? 1.0f : 0.0f;
    scalars[scalar_offset + 14] = float(open_positions);
    scalars[scalar_offset + 15] = short_side ? total_size : 0.0f;
    scalars[scalar_offset + 16] = short_side ? total_cost : 0.0f;

    scalars[scalar_offset + 24] = fill_count;
    scalars[scalar_offset + 25] = fill_count_entry;
    scalars[scalar_offset + 26] = fill_count_long;

#if PASSIVBOT_HSL_DISABLED
    write_one_side_hsl_outputs(
        hsl, short_side,
        0.0f, 0.0f,
        last_eq_k, scalars, scalar_offset + 32
    );
#else
    if (coin_hsl_mode) {
        write_one_side_coin_hsl_outputs(
            coin_hsl, C, short_side,
            hsl_time.observed_steps,
            hsl_time.red_steps,
            hsl_report_end_step(hsl_time),
            scalars,
            scalar_offset + 32
        );
    } else {
        write_one_side_hsl_outputs(
            hsl, short_side,
            hsl_time.observed_steps,
            hsl_time.red_steps,
            hsl_report_end_step(hsl_time),
            scalars,
            scalar_offset + 32
        );
    }
#endif
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    {
        CoreGpuState core_result = account.core;
        for (int c = 0; c < C; ++c) {
            if (side.psize[c] > 0.0f && side.position_open_k[c] >= 0.0f)
                core_complete_holding(core_result, side.position_open_k[c], core_result.pending_step);
        }
        core_result.hsl_enabled = scalars[scalar_offset + 32] > 0.0f || scalars[scalar_offset + 33] > 0.0f ? 1.0f : 0.0f;
        core_result.hsl_trigger_count = scalars[scalar_offset + 34] <= 16777216.0f - scalars[scalar_offset + 35]
            ? scalars[scalar_offset + 34] + scalars[scalar_offset + 35] : NAN;
        core_result.hsl_episode_sum = scalars[scalar_offset + 52];
        core_result.hsl_episode_max = scalars[scalar_offset + 53];
        core_result.hsl_episode_count = scalars[scalar_offset + 54];
        HslTimeObservation core_time = hsl_time;
        advance_hsl_time_observation(core_time, core_result.pending_step - 1.0f);
        core_result.hsl_observed_steps = core_result.hsl_enabled > 0.0f ? core_time.observed_steps : 0.0f;
        core_result.hsl_red_steps = core_result.hsl_enabled > 0.0f ? core_time.red_steps : 0.0f;
        write_core_gpu(core_result, core_output, core_row_offset(int(b), T), start_day_minute);
    }
#endif
}

// Match exact Rust's per-symbol one-way eligibility before Forager selection
// and side-wide entry-cap allocation. Opposite-held coins are excluded from
// selection; flat/flat arbitration losers retain their selected slot but emit
// no order. Reentries and closes remain unblocked.
inline void compute_ema_multicoin_one_way_initial_blocks(
    thread EmaMulticoinSideState& long_side,
    thread const EmaMulticoinSideConfig& long_config,
    constant float* long_coin_overrides,
    thread EmaMulticoinSideState& short_side,
    thread const EmaMulticoinSideConfig& short_config,
    constant float* short_coin_overrides,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    int k,
    int coin_count,
    int long_hsl_mode,
    int short_hsl_mode,
    int long_effective_n_positions,
    int short_effective_n_positions,
    bool long_can_generate,
    bool short_can_generate,
    bool filter_by_min_effective_cost_long,
    bool filter_by_min_effective_cost_short,
    float balance,
    thread ulong& long_selection_blocked_mask,
    thread ulong& short_selection_blocked_mask,
    thread ulong& long_order_blocked_mask,
    thread ulong& short_order_blocked_mask
) {
    long_selection_blocked_mask = 0ul;
    short_selection_blocked_mask = 0ul;
    long_order_blocked_mask = 0ul;
    short_order_blocked_mask = 0ul;
    for (int c = 0; c < coin_count; ++c) {
        const ulong bit = 1ul << ulong(c);
        const bool has_long = long_side.psize[c] > 0.0f;
        const bool has_short = short_side.psize[c] > 0.0f;
        if (has_long && !has_short) {
            short_selection_blocked_mask |= bit;
            short_order_blocked_mask |= bit;
            continue;
        }
        if (has_short && !has_long) {
            long_selection_blocked_mask |= bit;
            long_order_blocked_mask |= bit;
            continue;
        }
        if (has_long && has_short) {
            long_selection_blocked_mask |= bit;
            short_selection_blocked_mask |= bit;
            long_order_blocked_mask |= bit;
            short_order_blocked_mask |= bit;
            continue;
        }

        const int coin_offset = c * COIN_COLS;
        const float close = bars[(k * coin_count + c) * 4 + 2];
        const float long_wel = coin_override_or(
            long_coin_overrides, c, 11, -1.0f
        );
        const float short_wel = coin_override_or(
            short_coin_overrides, c, 11, -1.0f
        );
        const float long_base_limit = long_wel >= 0.0f
            ? long_wel : long_config.twel
                / fmax(float(long_effective_n_positions), 1.0f);
        const float short_base_limit = short_wel >= 0.0f
            ? short_wel : short_config.twel
                / fmax(float(short_effective_n_positions), 1.0f);
        const float long_allowed_wel = allowed_wallet_exposure_limit_ratio(
            long_base_limit, long_config.twel,
            coin_override_or(
                long_coin_overrides, c, 12, long_config.allowance_fraction
            ));
        const float short_allowed_wel = allowed_wallet_exposure_limit_ratio(
            short_base_limit, short_config.twel,
            coin_override_or(
                short_coin_overrides, c, 12, short_config.allowance_fraction
            ));
        const bool long_min_cost_eligible =
            passes_multicoin_min_effective_cost(
                filter_by_min_effective_cost_long, balance,
                long_allowed_wel,
                coin_override_or(
                    long_coin_overrides, c, 0, long_config.base_qty_fraction
                ),
                bars[(k * coin_count + c) * 4 + 2], coin_settings ORGANILLO_PASS, coin_offset
            );
        const bool short_min_cost_eligible =
            passes_multicoin_min_effective_cost(
                filter_by_min_effective_cost_short, balance,
                short_allowed_wel,
                coin_override_or(
                    short_coin_overrides, c, 0, short_config.base_qty_fraction
                ),
                bars[(k * coin_count + c) * 4 + 2], coin_settings ORGANILLO_PASS, coin_offset
            );
        const int long_coin_mode = (PASSIVBOT_HSL_COIN_SCOPES && long_config.coin_hsl_mode)
            ? hsl_mode(long_side.coin_hsl[c], false) : long_hsl_mode;
        const int short_coin_mode = (PASSIVBOT_HSL_COIN_SCOPES && short_config.coin_hsl_mode)
            ? hsl_mode(short_side.coin_hsl[c], false) : short_hsl_mode;
        const bool coin_tradable =
#ifdef PASSIVBOT_ORGANILLO
            ORGANILLO_ALLOWED(k, c, coin_count) &&
#endif
            k >= int(coin_settings[coin_offset + 8])
            && k <= int(coin_settings[coin_offset + 7])
            && finite_positive(close);
        const bool long_eligible = long_can_generate && coin_tradable
            && passes_multicoin_age(coin_settings, coin_offset, k, false)
            && long_wel != 0.0f
            && long_min_cost_eligible
            && long_coin_mode == 0;
        const bool short_eligible = short_can_generate && coin_tradable
            && passes_multicoin_age(coin_settings, coin_offset, k, true)
            && short_wel != 0.0f
            && short_min_cost_eligible
            && short_coin_mode == 0;
        if (long_eligible && !short_eligible) {
            short_order_blocked_mask |= bit;
            continue;
        }
        if (short_eligible && !long_eligible) {
            long_order_blocked_mask |= bit;
            continue;
        }
        if (!long_eligible && !short_eligible) {
            long_order_blocked_mask |= bit;
            short_order_blocked_mask |= bit;
            continue;
        }
        const float long_lower = fmin(
            long_side.ema0[c], fmin(long_side.ema1[c], long_side.ema2[c])
        );
        const float short_upper = fmax(
            short_side.ema0[c], fmax(short_side.ema1[c], short_side.ema2[c])
        );
        const EmaQuoteOffset long_offset = ea_coin_quote_offset(long_side, long_config, long_coin_overrides, c);
        const EmaQuoteOffset short_offset = ea_coin_quote_offset(short_side, short_config, short_coin_overrides, c);
        if (long_offset.deferred) {
            long_order_blocked_mask |= bit;
            continue;
        }
        if (short_offset.deferred) {
            short_order_blocked_mask |= bit;
            continue;
        }
        const float dist_long = long_lower * (1.0f - long_offset.distance)
            / close - 1.0f;
        const float dist_short = 1.0f
            - short_upper * (1.0f + short_offset.distance) / close;
        // Exact Rust blocks the side farther from triggering; stable ties
        // favor long.
        if (dist_long >= dist_short) {
            short_order_blocked_mask |= bit;
        } else {
            long_order_blocked_mask |= bit;
        }
    }
}

inline void passivbot_ema_anchor_multicoin_fused_impl(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant float* hour_log_ranges,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* long_coin_overrides,
    constant float* short_coin_overrides,
    constant float* params,
    constant int* bootstrap_counts,
    constant float* run_settings,
    constant int* sizes,
    constant int* end_steps,
#if PASSIVBOT_BTC_PRICES_ENABLED
    constant float* btc_prices,
#endif
    device float* daily,
    device float* scalars,
    device float* coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    device float* core_output,
#endif
    device HslNode* hsl_trees,
    device int* hsl_rows,
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    device EmaMulticoinFusedReplayState* replay_states,
    constant int* replay_range,
#endif
    uint b
) {
    const int B = sizes[0];
    const int T = sizes[1];
    const int C = sizes[2];
    const int requested_start_k = sizes[4];
    const int global_warmup = sizes[5];
    const int start_day_minute = sizes[6];
    if (b >= uint(B)) return;
    const int stop_k = clamp(end_steps[b], 1, T - 1);
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    const int begin_k = replay_range[0];
    const int chunk_stop_k = min(replay_range[1], stop_k);
    if (begin_k >= stop_k && begin_k > 1) return;
    if (begin_k > 1 && scalars[int(b) * FUSED_SCALAR_COLS + 9] < -1.0f) return;
#else
    const int begin_k = 1;
    const int chunk_stop_k = stop_k;
#endif
    const int scalar_offset = int(b) * FUSED_SCALAR_COLS;
    for (int j = 0; begin_k == 1 && j < FUSED_SCALAR_COLS; ++j) {
        scalars[scalar_offset + j] = 0.0f;
    }
    if (C < 1 || C > MAX_COINS) {
        scalars[scalar_offset + 9] = 0.0f;
        scalars[scalar_offset + 13] = 0.0f;
        return;
    }
    const bool collect_coin_fill_counts = run_settings[6] > 0.5f;
    if (collect_coin_fill_counts && begin_k == 1) {
        for (int c = 0; c < C; ++c) {
            coin_fill_counts[int(b) * C + c] = 0.0f;
        }
    }

    const int po = int(b) * PARAM_COLS * 2;
    const EmaMulticoinSideConfig long_config =
        load_ema_multicoin_side_config(params, po);
    const EmaMulticoinSideConfig short_config =
        load_ema_multicoin_side_config(params, po + PARAM_COLS);
    const int hsl_signal_mode = long_config.hsl_template.signal_mode;
    const bool topology_valid = hsl_signal_mode >= HSL_SIGNAL_UNIFIED
        && hsl_signal_mode <= HSL_SIGNAL_COIN
        && long_config.hsl_template.signal_mode
            == short_config.hsl_template.signal_mode
        && long_config.coin_hsl_mode == short_config.coin_hsl_mode;
    if (!topology_valid) {
        scalars[scalar_offset + 9] = 0.0f;
        scalars[scalar_offset + 13] = 0.0f;
        return;
    }

#if PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE
    device EmaMulticoinSideState& long_side = replay_states[b].common.side;
    device EmaMulticoinSideState& short_side = replay_states[b].short_side;
    const bool init_side_state = begin_k == 1;
#else
    PASSIVBOT_GPU_SIDE_STATE(EmaMulticoinSideState, long_side, 0);
    PASSIVBOT_GPU_SIDE_STATE(EmaMulticoinSideState, short_side, 1);
    const bool init_side_state = begin_k <= 1;
#endif
    if (init_side_state) {
        init_ema_multicoin_side_state(
            long_side, long_config, coin_settings ORGANILLO_PASS,
            long_coin_overrides, C
        );
        init_ema_multicoin_side_state(
            short_side, short_config, coin_settings ORGANILLO_PASS,
            short_coin_overrides, C
        );
    }

    const float starting_balance = run_settings[0];
    const float liquidation_floor = run_settings[1];
    const float interval_ms = run_settings[2];
    const float long_score_hysteresis = fmax(run_settings[4], 0.0f);
    const float short_score_hysteresis = fmax(run_settings[20], 0.0f);
    const float loss_gate_max_drawdown_fraction = params[po + 47];
    const bool loss_gate_enabled = run_settings[16] > 0.5f;
    const float market_order_slippage_fraction = fmax(run_settings[7], 0.0f);
    const bool long_hsl_panic_market = run_settings[8] > 0.5f;
    const bool short_hsl_panic_market = run_settings[9] > 0.5f;
    const bool hedge_mode = run_settings[10] > 0.5f;
    const bool market_orders_allowed = run_settings[11] > 0.5f;
    const float market_order_near_touch_fraction = fmax(
        run_settings[12], 0.0f
    );
    const bool filter_by_min_effective_cost_long = run_settings[13] > 0.5f;
    const bool filter_by_min_effective_cost_short = run_settings[17] > 0.5f;
    const bool long_activation = run_settings[18] > 0.5f;
    const bool short_activation = run_settings[19] > 0.5f;

    JointPortfolioAccount account = init_joint_portfolio_account(
        starting_balance
    );
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    account.core = init_core_gpu(starting_balance, max(max(global_warmup, 1) + 1, requested_start_k));
#endif
    EmaMulticoinFillState fills = init_ema_multicoin_fill_state();
    bool alive = true;
    bool equity_started = false;

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
    ExposureRmsState exposure_rms = init_exposure_rms();
#endif
    float first_fill_k = -1.0f;
    float last_fill_k = -1.0f;

    float first_eq_k = -1.0f;
    float last_eq_k = -1.0f;
    int liquidation_day = -1;
    HslTimeObservation hsl_time = init_hsl_time_observation();
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    hsl_time.last_step = account.core.start_step - 1.0f;
#endif



#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    if (begin_k > 1) {
#if !PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE
        long_side = replay_states[b].common.side;
        short_side = replay_states[b].short_side;
#endif
        account = replay_states[b].common.account;
        fills = replay_states[b].common.fills;

        alive = replay_states[b].common.alive;
        equity_started = replay_states[b].common.equity_started;

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        exposure_rms = replay_states[b].common.exposure_rms;
#endif
        first_fill_k = replay_states[b].common.first_fill_k;
        last_fill_k = replay_states[b].common.last_fill_k;

        first_eq_k = replay_states[b].common.first_eq_k;
        last_eq_k = replay_states[b].common.last_eq_k;
        liquidation_day = replay_states[b].common.liquidation_day;
#if !PASSIVBOT_HSL_DISABLED
        hsl_time = replay_states[b].common.hsl_time;
#endif

    }
#endif

#if !PASSIVBOT_HSL_DISABLED
    const bool hsl_long_owner = long_config.twel > 0.0f && long_config.n_positions > 0;
    const bool hsl_unified = long_side.hsl.signal_mode == HSL_SIGNAL_UNIFIED;
    bind_hsl_multicoin_hsl(long_side.hsl, long_side.coin_hsl,
        hsl_trees, hsl_rows, int(b) * 2 * (C + 1), C, begin_k <= 1,
        !hsl_unified || hsl_long_owner
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
        , int(run_settings[14])
#endif
    );
    bind_hsl_multicoin_hsl(short_side.hsl, short_side.coin_hsl,
        hsl_trees, hsl_rows, int(b) * 2 * (C + 1) + C + 1, C, begin_k <= 1,
        !hsl_unified || !hsl_long_owner
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
        , int(run_settings[14])
#endif
    );
    HslReplayContext factual_context = hsl_replay_context(
        bars, coin_settings, C, COIN_COLS, run_settings[15] > 0.5f);
#if PASSIVBOT_HSL_COIN_SCOPES
    attach_hsl_replay_side(factual_context, long_side.hsl, long_side.coin_hsl, 0, false);
    attach_hsl_replay_side(factual_context, short_side.hsl, short_side.coin_hsl, 1, true);
#else
    attach_hsl_replay_side(factual_context, long_side.hsl, long_side.coin_risk, 0, false);
    attach_hsl_replay_side(factual_context, short_side.hsl, short_side.coin_risk, 1, true);
#endif
#endif
    configure_joint_realized_memory(account, params[po + 46],
        PASSIVBOT_UNSTUCK_ENABLED || loss_gate_enabled, multicoin_interval_minutes(interval_ms));
    for (int k = begin_k; k < chunk_stop_k; ++k) {
        if (alive && (held_positions_have_missing_prices(long_side.psize, bars, coin_settings ORGANILLO_PASS, k, C)
            || held_positions_have_missing_prices(short_side.psize, bars, coin_settings ORGANILLO_PASS, k, C))) {
            // The decoder rejects -2 as unavailable held-position valuation.
            scalars[int(b) * FUSED_SCALAR_COLS + 9] = -2.0f;
            return;
        }

        const int day_index = multicoin_utc_day_index(
            start_day_minute, k, interval_ms
        );

        prepare_coin_hsl_budgets(
            long_side.coin_hsl, (PASSIVBOT_HSL_COIN_SCOPES && long_config.coin_hsl_mode),
            long_config.scale_hsl_budget, long_config.twel,
            wallet_exposure_denominator_n_positions(
                long_config.n_positions, long_side.max_tradable_seen),
            long_coin_overrides, C, 11, 12, long_config.allowance_fraction
        );
        prepare_coin_hsl_budgets(
            short_side.coin_hsl, (PASSIVBOT_HSL_COIN_SCOPES && short_config.coin_hsl_mode),
            short_config.scale_hsl_budget, short_config.twel,
            wallet_exposure_denominator_n_positions(
                short_config.n_positions, short_side.max_tradable_seen),
            short_coin_overrides, C, 11, 12, short_config.allowance_fraction
        );
        bool long_fill = process_ema_multicoin_side_fills(
            market_execution_ticks,
            long_side, account, fills,
            bars, fill_ticks, coin_settings ORGANILLO_PASS, long_coin_overrides,
            coin_fill_counts, int(b), k, C, false, alive,
            collect_coin_fill_counts, market_order_slippage_fraction,
            long_hsl_panic_market,
            &short_side.hsl, ema_multicoin_side_has_position(short_side, C)
        );
        bool short_fill = process_ema_multicoin_side_fills(
            market_execution_ticks,
            short_side, account, fills,
            bars, fill_ticks, coin_settings ORGANILLO_PASS, short_coin_overrides,
            coin_fill_counts, int(b), k, C, true, alive,
            collect_coin_fill_counts, market_order_slippage_fraction,
            short_hsl_panic_market,
            &long_side.hsl, ema_multicoin_side_has_position(long_side, C)
        );
        bool any_fill = long_fill || short_fill;

        update_ema_multicoin_side_indicators(
            long_side, long_config, bars, hour_log_ranges,
            coin_settings ORGANILLO_PASS, k, C, long_coin_overrides,
            bootstrap_counts + int(b) * 2 * C * 10,
            k > max(global_warmup, 1) && k >= requested_start_k
        );
        update_ema_multicoin_side_indicators(
            short_side, short_config, bars, hour_log_ranges,
            coin_settings ORGANILLO_PASS, k, C, short_coin_overrides,
            bootstrap_counts + (int(b) * 2 + 1) * C * 10,
            k > max(global_warmup, 1) && k >= requested_start_k
        );
        int long_tradable_count = count_ema_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, long_coin_overrides, k, C, false, long_side.psize
        );
        int short_tradable_count = count_ema_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, short_coin_overrides, k, C, true, short_side.psize
        );
#ifdef PASSIVBOT_ORGANILLO
        // Rust's TWEL repair denominator counts GracefulStop symbols.
        const int long_twel_tradable_count = count_ema_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, long_coin_overrides, k, C, false, long_side.psize, false
        );
        const int short_twel_tradable_count = count_ema_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, short_coin_overrides, k, C, true, short_side.psize, false
        );
#else
        const int long_twel_tradable_count = long_tradable_count;
        const int short_twel_tradable_count = short_tradable_count;
#endif
        const bool post_fill_balance_depleted =
            isfinite(account.balance) && account.balance <= 0.0f;
        const bool past_activation_guard =
            k > max(global_warmup, 1) && k >= requested_start_k;
        if (alive && !post_fill_balance_depleted && past_activation_guard) {
            long_side.max_tradable_seen = max(
                long_side.max_tradable_seen, long_tradable_count
            );
            short_side.max_tradable_seen = max(
                short_side.max_tradable_seen, short_tradable_count
            );
        }
        const int long_effective_n_positions =
            wallet_exposure_denominator_n_positions(
                long_config.n_positions, long_side.max_tradable_seen
            );
        const int short_effective_n_positions =
            wallet_exposure_denominator_n_positions(
                short_config.n_positions, short_side.max_tradable_seen
            );
        const bool long_entry_capacity = long_config.twel > 0.0f
            && long_effective_n_positions > 0 && long_side.max_tradable_seen > 0;
        const bool long_entries_enabled = long_activation && long_entry_capacity;
        const bool long_can_generate = alive && past_activation_guard
            && (long_entry_capacity || ema_multicoin_side_has_position(long_side, C));
        const bool short_entry_capacity = short_config.twel > 0.0f
            && short_effective_n_positions > 0 && short_side.max_tradable_seen > 0;
        const bool short_entries_enabled = short_activation && short_entry_capacity;
        const bool short_can_generate = alive && past_activation_guard
            && (short_entry_capacity || ema_multicoin_side_has_position(short_side, C));
        equity_started = equity_started
            || long_can_generate || short_can_generate;
#ifdef PASSIVBOT_ORGANILLO
        if (!equity_started && alive && past_activation_guard) {
            equity_started = (long_config.n_positions > 0
                && count_ema_multicoin_tradable_coins(
                    bars, coin_settings ORGANILLO_PASS, long_coin_overrides, k, C, false, long_side.psize, false) > 0)
                || (short_config.n_positions > 0
                && count_ema_multicoin_tradable_coins(
                    bars, coin_settings ORGANILLO_PASS, short_coin_overrides, k, C, true, short_side.psize, false) > 0);
        }
#endif
#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        if (alive && !post_fill_balance_depleted && past_activation_guard) {
            update_exposure_rms_budgets(exposure_rms, bars, coin_settings, long_coin_overrides,
                k, C, long_effective_n_positions, false, long_config.twel, 11);
            update_exposure_rms_budgets(exposure_rms, bars, coin_settings, short_coin_overrides,
                k, C, short_effective_n_positions, true, short_config.twel, 11);
        }
#endif

        // Observe current HSL before its consumers construct the next orders.
#if !PASSIVBOT_HSL_DISABLED
        const float hsl_equity = joint_portfolio_equity(
            account,
            accumulate_ema_multicoin_side_unrealized_pnl(
                long_side, bars, coin_settings ORGANILLO_PASS, k, C, false, 0.0f),
            accumulate_ema_multicoin_side_unrealized_pnl(
                short_side, bars, coin_settings ORGANILLO_PASS, k, C, true, 0.0f)
        );
        const bool hsl_report_at_fill_boundary = post_fill_balance_depleted;
        if (any_fill && !hsl_report_at_fill_boundary) {
            HslFillTimeReport long_fill_report = observed_multicoin_hsl_fill_time(
                long_side.hsl, long_side.coin_hsl, C, long_effective_n_positions, k);
            HslFillTimeReport short_fill_report = observed_multicoin_hsl_fill_time(
                short_side.hsl, short_side.coin_hsl, C, short_effective_n_positions, k);
            if (long_fill_report.observed || short_fill_report.observed)
                record_hsl_time_observation(hsl_time, float(k - 1),
                    max(long_fill_report.tier, short_fill_report.tier));
        }
        // Held positions have valid valuation candles; unavailable tails are unheld.
        // Missing held-position prices were rejected before this bar's fills.
        bool can_sample_hsl = ORGANILLO_ACCOUNTING_GATE(
            (long_can_generate || short_can_generate), (equity_started && past_activation_guard))
            && alive && (joint_portfolio_can_generate(
                account, hsl_equity, liquidation_floor)
                || hsl_mark_terminal_observation_eligible(
                    account.balance, hsl_equity, liquidation_floor,
                    hsl_report_at_fill_boundary));
        if (can_sample_hsl) {
            bool hsl_valid = update_ema_multicoin_dual_side_hsl(
                long_side, long_config, long_effective_n_positions,
                short_side, short_config, short_effective_n_positions,
                account, bars, coin_settings ORGANILLO_PASS,
                long_coin_overrides, short_coin_overrides, k, C,
                starting_balance, interval_ms
            );
            if (!hsl_valid) {
                scalars[int(b) * FUSED_SCALAR_COLS + 9] = fmin(
                    hsl_multicoin_failure_status(long_side.hsl, long_side.coin_hsl, C),
                    hsl_multicoin_failure_status(short_side.hsl, short_side.coin_hsl, C));
                return;
            }
        }

#endif

#if PASSIVBOT_HSL_DISABLED
        const int long_hsl_mode = 0;
        const int short_hsl_mode = 0;
#else
        const bool long_has_position =
            ema_multicoin_side_has_position(long_side, C);
        const bool short_has_position =
            ema_multicoin_side_has_position(short_side, C);
        int long_hsl_mode = (PASSIVBOT_HSL_COIN_SCOPES && long_config.coin_hsl_mode) ? 0
            : hsl_mode(
                long_side.hsl,
                long_has_position
            );
        int short_hsl_mode = (PASSIVBOT_HSL_COIN_SCOPES && short_config.coin_hsl_mode) ? 0
            : hsl_mode(
                short_side.hsl,
                short_has_position
            );
#endif
        ulong long_one_way_selection_blocked_mask = 0ul;
        ulong short_one_way_selection_blocked_mask = 0ul;
        ulong long_one_way_order_blocked_mask = 0ul;
        ulong short_one_way_order_blocked_mask = 0ul;
        if (!hedge_mode) {
            compute_ema_multicoin_one_way_initial_blocks(
                long_side, long_config, long_coin_overrides,
                short_side, short_config, short_coin_overrides,
                bars, coin_settings ORGANILLO_PASS, k, C,
                long_hsl_mode, short_hsl_mode,
                long_effective_n_positions,
                short_effective_n_positions,
                long_can_generate && long_entries_enabled, short_can_generate && short_entries_enabled,
                filter_by_min_effective_cost_long, filter_by_min_effective_cost_short, account.balance,
                long_one_way_selection_blocked_mask,
                short_one_way_selection_blocked_mask,
                long_one_way_order_blocked_mask,
                short_one_way_order_blocked_mask
            );
        }
        advance_joint_realized_memory(account, k + 1);
        if (!account.realized_decay_valid) {
            scalars[int(b) * FUSED_SCALAR_COLS + 9] = -8.0f;
            return;
        }
        if (long_can_generate) {
            if (long_entries_enabled) {
                if (!update_ema_multicoin_side_selection(
                    long_side, long_config, bars, coin_settings ORGANILLO_PASS,
                    long_coin_overrides, k, C, false,
                    any_fill,
                    long_effective_n_positions, long_score_hysteresis,
                    long_one_way_selection_blocked_mask,
                    filter_by_min_effective_cost_long, account.balance
                )) {
                    scalars[int(b) * FUSED_SCALAR_COLS + 9] = -9.0f;
                    return;
                }
            }
            generate_ema_multicoin_side_orders(
                long_side, long_config, account,
                bars, touch_ticks, market_execution_ticks, coin_settings ORGANILLO_PASS, long_coin_overrides,
                k, C, false, long_entries_enabled, long_twel_tradable_count,
                long_effective_n_positions, long_hsl_mode,
                market_orders_allowed, market_order_near_touch_fraction,
                long_one_way_order_blocked_mask
            );
        }
        if (short_can_generate) {
            if (short_entries_enabled) {
                if (!update_ema_multicoin_side_selection(
                    short_side, short_config, bars, coin_settings ORGANILLO_PASS,
                    short_coin_overrides, k, C, true,
                    any_fill,
                    short_effective_n_positions, short_score_hysteresis,
                    short_one_way_selection_blocked_mask,
                    filter_by_min_effective_cost_short, account.balance
                )) {
                    scalars[int(b) * FUSED_SCALAR_COLS + 9] = -9.0f;
                    return;
                }
            }
            generate_ema_multicoin_side_orders(
                short_side, short_config, account,
                bars, touch_ticks, market_execution_ticks, coin_settings ORGANILLO_PASS, short_coin_overrides,
                k, C, true, short_entries_enabled, short_twel_tradable_count,
                short_effective_n_positions, short_hsl_mode,
                market_orders_allowed, market_order_near_touch_fraction,
                short_one_way_order_blocked_mask
            );
        }
        if (!account.realized_decay_valid) {
            scalars[int(b) * FUSED_SCALAR_COLS + 9] = -8.0f;
            return;
        }
        if (long_can_generate || short_can_generate) {
            finalize_ema_multicoin_reducers_fused(
                market_execution_ticks, touch_ticks,
                long_side, short_side, account,
                bars, coin_settings ORGANILLO_PASS, k, C,
                long_can_generate, short_can_generate,
                market_orders_allowed, market_order_near_touch_fraction,
                loss_gate_max_drawdown_fraction, loss_gate_enabled
            );
            if (!account.realized_decay_valid) {
                scalars[int(b) * FUSED_SCALAR_COLS + 9] = -8.0f;
                return;
            }
        }

        bool forced_delist_fill = false;
        if (alive && account.balance > 0.0f) {
            forced_delist_fill = force_close_ema_multicoin_delisted_fused(
                market_execution_ticks,
                long_side, short_side, account, fills,
                bars, coin_settings ORGANILLO_PASS, coin_fill_counts,
                int(b), k, T, interval_ms, C, collect_coin_fill_counts,
                market_order_slippage_fraction
            );
        }
        any_fill = any_fill || forced_delist_fill;
        if (any_fill) {
            if (last_fill_k >= 0.0f) {

            }
            if (first_fill_k < 0.0f) first_fill_k = float(k);
            last_fill_k = float(k);
        }

#if PASSIVBOT_CORE_REQUEST_MASK != 0
        float core_gross_notional = 0.0f;
        float core_unrealized_long = 0.0f;
        float core_unrealized_short = 0.0f;
#endif
        float long_unrealized = 0.0f;
        float short_unrealized = 0.0f;
#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        float rms_position[2] = {0.0f, 0.0f};
#endif
        for (int c = 0; c < C; ++c) {
            int coin_offset = c * COIN_COLS;
            int bar_offset = (k * C + c) * 4;
            float close = bars[bar_offset + 2];
            bool valid = k >= int(coin_settings[coin_offset + 6])
                && k <= int(coin_settings[coin_offset + 7])
                && finite_positive(close);
            bool mark_valid = k >= int(coin_settings[coin_offset + 6])
                && k <= int(coin_settings[coin_offset + 7])
                && isfinite(close);
            float c_mult = coin_settings[coin_offset + 4];
            if (long_side.psize[c] > 0.0f) {
#if PASSIVBOT_CORE_REQUEST_MASK != 0
                // A fill-boundary terminal sees completed marks and actual executions only.
                const float core_price = post_fill_balance_depleted
                    ? (account.core.fill_mark_step[c] == float(k)
                        ? account.core.fill_mark_price[c] : bars[((k - 1) * C + c) * 4 + 2])
                    : close;
                core_gross_notional += fabs(long_side.psize[c] * core_price * coin_settings[coin_offset + 4]);
                const float core_upnl = long_side.psize[c] * coin_settings[coin_offset + 4]
                    * (false ? long_side.pprice[c] - core_price : core_price - long_side.pprice[c]);
                core_unrealized_long += core_upnl;
#endif

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
                const float e = long_side.psize[c] * long_side.pprice[c] * c_mult / account.balance;

                rms_position[0] += exposure_rms_position_moment(e,
                    exposure_rms.base_wel[0 * MAX_COINS + c], long_config.twel);
#endif
                if (mark_valid) {
                    long_unrealized += long_side.psize[c] * c_mult
                        * (close - long_side.pprice[c]);
                }
            }
            if (short_side.psize[c] > 0.0f) {
#if PASSIVBOT_CORE_REQUEST_MASK != 0
                // A fill-boundary terminal sees completed marks and actual executions only.
                const float core_price = post_fill_balance_depleted
                    ? (account.core.fill_mark_step[c] == float(k)
                        ? account.core.fill_mark_price[c] : bars[((k - 1) * C + c) * 4 + 2])
                    : close;
                core_gross_notional += fabs(short_side.psize[c] * core_price * coin_settings[coin_offset + 4]);
                const float core_upnl = short_side.psize[c] * coin_settings[coin_offset + 4]
                    * (true ? short_side.pprice[c] - core_price : core_price - short_side.pprice[c]);
                core_unrealized_short += core_upnl;
#endif

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
                const float e = short_side.psize[c] * short_side.pprice[c] * c_mult / account.balance;

                rms_position[1] += exposure_rms_position_moment(e,
                    exposure_rms.base_wel[1 * MAX_COINS + c], short_config.twel);
#endif
                if (mark_valid) {
                    short_unrealized += short_side.psize[c] * c_mult
                        * (short_side.pprice[c] - close);
                }
            }
        }
        float equity = joint_portfolio_equity(
            account, long_unrealized, short_unrealized
        );
#if !PASSIVBOT_HSL_DISABLED
        if (can_sample_hsl && (joint_portfolio_can_generate(
                account, equity, liquidation_floor) || hsl_mark_terminal_observation_eligible(
                    account.balance, equity, liquidation_floor, hsl_report_at_fill_boundary))) {

            const int long_tier = record_multicoin_hsl_report(long_side.hsl, long_side.coin_hsl, C, long_effective_n_positions);
            const int short_tier = record_multicoin_hsl_report(short_side.hsl, short_side.coin_hsl, C, short_effective_n_positions);
            if (long_tier >= 0 || short_tier >= 0) {
                record_hsl_time_observation(hsl_time, float(k), max(long_tier, short_tier));
            }
        }
#endif
#if PASSIVBOT_CORE_REQUEST_MASK != 0
        if (alive && float(k) >= account.core.start_step) {
            account.core.net_profit_long = account.core.realized_long + core_unrealized_long;
            account.core.net_profit_short = account.core.realized_short + core_unrealized_short;
            const float core_equity = post_fill_balance_depleted
                ? account.balance + core_unrealized_long + core_unrealized_short : equity;
            const bool core_liquidated = account.balance <= 0.0f || equity <= liquidation_floor;
            const int core_step = k + (core_liquidated && post_fill_balance_depleted ? 0 : 1);
#if PASSIVBOT_EXPOSURE_RMS_ENABLED
            const float core_util_long = rms_position[0];
            const float core_util_short = rms_position[1];
#else
            const float core_util_long = 0.0f;
            const float core_util_short = 0.0f;
            if (CORE_WANTS(UTIL_LONG)) account.core.utilization_long_invalid = 1.0f;
            if (CORE_WANTS(UTIL_SHORT)) account.core.utilization_short_invalid = 1.0f;
#endif
            core_observe_equity(account.core, core_equity, core_step, start_day_minute,
                core_gross_notional, core_util_long, core_util_short,
                core_liquidated && post_fill_balance_depleted, core_output, core_row_offset(int(b), T));
            account.core.liquidated = core_liquidated ? 1.0f : 0.0f;
        }
#endif
        bool active = equity_started && alive;
        if (active) {
            if (first_eq_k < 0.0f) first_eq_k = float(k);
            last_eq_k = float(k);
            bool liquidated = account.balance <= 0.0f
                || equity <= liquidation_floor;


            if (liquidated) {
#if !PASSIVBOT_HSL_DISABLED
                // Normal bar reports are at k+1 in CPU time; a terminal fill
                // is at k. Our relative clock therefore uses k or k-1.
                advance_hsl_time_observation(
                    hsl_time, float(k) - (hsl_report_at_fill_boundary ? 1.0f : 0.0f));
#endif
                alive = false;
                liquidation_day = day_index;
            }
        }
        if (!(valid_hsl_multicoin_hsl(long_side.hsl, long_side.coin_hsl, C) && valid_hsl_multicoin_hsl(short_side.hsl, short_side.coin_hsl, C))) {
            scalars[int(b) * FUSED_SCALAR_COLS + 9] = fmin(
                    hsl_multicoin_failure_status(long_side.hsl, long_side.coin_hsl, C),
                    hsl_multicoin_failure_status(short_side.hsl, short_side.coin_hsl, C));
            return;
        }
}

#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    if (chunk_stop_k < stop_k) {
#if !PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE
        replay_states[b].common.side = long_side;
        replay_states[b].short_side = short_side;
#endif
        replay_states[b].common.account = account;
        replay_states[b].common.fills = fills;

        replay_states[b].common.alive = alive;
        replay_states[b].common.equity_started = equity_started;

#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        replay_states[b].common.exposure_rms = exposure_rms;
#endif
        replay_states[b].common.first_fill_k = first_fill_k;
        replay_states[b].common.last_fill_k = last_fill_k;

        replay_states[b].common.first_eq_k = first_eq_k;
        replay_states[b].common.last_eq_k = last_eq_k;
        replay_states[b].common.liquidation_day = liquidation_day;
#if !PASSIVBOT_HSL_DISABLED
        replay_states[b].common.hsl_time = hsl_time;
#endif

        return;
    }
#endif


    float long_total_size = 0.0f;
    float long_total_cost = 0.0f;
    float short_total_size = 0.0f;
    float short_total_cost = 0.0f;
    int open_positions = 0;
    for (int c = 0; c < C; ++c) {
        float c_mult = coin_settings[c * COIN_COLS + 4];
        if (long_side.psize[c] > 0.0f) {
            long_total_size += long_side.psize[c];
            long_total_cost += long_side.psize[c]
                * long_side.pprice[c] * c_mult;
            open_positions += 1;
        }
        if (short_side.psize[c] > 0.0f) {
            short_total_size += short_side.psize[c];
            short_total_cost += short_side.psize[c]
                * short_side.pprice[c] * c_mult;
            open_positions += 1;
        }
    }

    scalars[scalar_offset + 3] = first_fill_k >= 0.0f
        ? first_fill_k * interval_ms : -1.0f;
    scalars[scalar_offset + 4] = last_fill_k >= 0.0f
        ? last_fill_k * interval_ms : -1.0f;

    // Both indices are exact within the admitted native replay length.
    scalars[scalar_offset + 7] = first_eq_k;
    scalars[scalar_offset + 8] = last_eq_k;
    scalars[scalar_offset + 9] = float(liquidation_day);
    scalars[scalar_offset + 10] = account.balance;
    scalars[scalar_offset + 11] = long_total_size;
    scalars[scalar_offset + 12] = long_total_cost;
    scalars[scalar_offset + 13] = alive ? 1.0f : 0.0f;
    scalars[scalar_offset + 14] = float(open_positions);
    scalars[scalar_offset + 15] = short_total_size;
    scalars[scalar_offset + 16] = short_total_cost;

    scalars[scalar_offset + 24] = fills.fill_count;
    scalars[scalar_offset + 25] = fills.fill_count_entry;
    scalars[scalar_offset + 26] = fills.fill_count_long;

    if (PASSIVBOT_HSL_COIN_SCOPES && long_config.coin_hsl_mode) {
        write_dual_side_coin_hsl_outputs(
            long_side.coin_hsl, short_side.coin_hsl, C,
            hsl_time.observed_steps,
            hsl_time.red_steps,
            hsl_report_end_step(hsl_time), scalars, scalar_offset + 32
        );
    } else {
        write_dual_side_hsl_outputs(
            long_side.hsl, short_side.hsl,
            hsl_time.observed_steps,
            hsl_time.red_steps,
            hsl_report_end_step(hsl_time), scalars, scalar_offset + 32
        );
    }

#if PASSIVBOT_CORE_REQUEST_MASK != 0
    {
        CoreGpuState core_result = account.core;
        for (int c = 0; c < C; ++c) {
            if (long_side.psize[c] > 0.0f && long_side.position_open_k[c] >= 0.0f)
                core_complete_holding(core_result, long_side.position_open_k[c], core_result.pending_step);
        }
        for (int c = 0; c < C; ++c) {
            if (short_side.psize[c] > 0.0f && short_side.position_open_k[c] >= 0.0f)
                core_complete_holding(core_result, short_side.position_open_k[c], core_result.pending_step);
        }
        core_result.hsl_enabled = scalars[scalar_offset + 32] > 0.0f || scalars[scalar_offset + 33] > 0.0f ? 1.0f : 0.0f;
        core_result.hsl_trigger_count = scalars[scalar_offset + 34] <= 16777216.0f - scalars[scalar_offset + 35]
            ? scalars[scalar_offset + 34] + scalars[scalar_offset + 35] : NAN;
        core_result.hsl_episode_sum = scalars[scalar_offset + 52];
        core_result.hsl_episode_max = scalars[scalar_offset + 53];
        core_result.hsl_episode_count = scalars[scalar_offset + 54];
        HslTimeObservation core_time = hsl_time;
        advance_hsl_time_observation(core_time, core_result.pending_step - 1.0f);
        core_result.hsl_observed_steps = core_result.hsl_enabled > 0.0f ? core_time.observed_steps : 0.0f;
        core_result.hsl_red_steps = core_result.hsl_enabled > 0.0f ? core_time.red_steps : 0.0f;
        write_core_gpu(core_result, core_output, core_row_offset(int(b), T), start_day_minute);
    }
#endif
}

kernel void passivbot_ema_anchor_multicoin_fused(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant float* hour_log_ranges,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* long_coin_overrides,
    constant float* short_coin_overrides,
    constant float* params,
    constant int* bootstrap_counts,
    constant float* run_settings,
    constant int* sizes,
#if PASSIVBOT_BTC_PRICES_ENABLED
    constant float* btc_prices,
#endif
    device float* daily,
    device float* scalars,
    device float* coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    device float* core_output,
#endif
    device HslNode* hsl_trees,
    device int* hsl_rows,
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    device char* replay_state_bytes,
    constant int* replay_range,
#endif
    uint b [[thread_position_in_grid]]
) {
    constant int* end_steps = sizes + 8;
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    // Metal kernel buffers cannot expose structs containing thread pointers.
    // Rebind transient HSL context pointers after loading each temporal chunk.
    device EmaMulticoinFusedReplayState* replay_states = reinterpret_cast<device EmaMulticoinFusedReplayState*>(replay_state_bytes);
#endif
    passivbot_ema_anchor_multicoin_fused_impl(
        market_execution_ticks,
        bars, fill_ticks, touch_ticks, hour_log_ranges, coin_settings ORGANILLO_PASS,
        long_coin_overrides, short_coin_overrides,
        params, bootstrap_counts, run_settings, sizes, end_steps,
#if PASSIVBOT_BTC_PRICES_ENABLED
        btc_prices,
#endif
        daily, scalars, coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
        core_output,
#endif
        hsl_trees, hsl_rows,
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
        replay_states, replay_range,
#endif
        b
    );
}

kernel void passivbot_ema_anchor_multicoin(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant float* hour_log_ranges,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    constant float* params,
    constant int* bootstrap_counts,
    constant float* run_settings,
    constant int* sizes,
#if PASSIVBOT_BTC_PRICES_ENABLED
    constant float* btc_prices,
#endif
    device float* daily,
    device float* scalars,
    device float* coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    device float* core_output,
#endif
    device HslNode* hsl_trees,
    device int* hsl_rows,
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    device char* replay_state_bytes,
    constant int* replay_range,
#endif
    uint b [[thread_position_in_grid]]
) {
    constant int* end_steps = sizes + 8;
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    // Metal kernel buffers cannot expose structs containing thread pointers.
    // Rebind transient HSL context pointers after loading each temporal chunk.
    device EmaMulticoinReplayState* replay_states = reinterpret_cast<device EmaMulticoinReplayState*>(replay_state_bytes);
#endif
#ifdef PASSIVBOT_MULTICOIN_SHORT_SIDE
    const bool short_side = PASSIVBOT_MULTICOIN_SHORT_SIDE != 0;
#else
    const bool short_side = run_settings[3] > 0.5f;
#endif
    passivbot_ema_anchor_multicoin_impl(
        market_execution_ticks,
        bars, fill_ticks, touch_ticks, hour_log_ranges,
        coin_settings ORGANILLO_PASS, coin_overrides, params, bootstrap_counts, run_settings,
        sizes, end_steps,
#if PASSIVBOT_BTC_PRICES_ENABLED
        btc_prices,
#endif
        daily, scalars, coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
        core_output,
#endif
        hsl_trees, hsl_rows,
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
        replay_states, replay_range,
#endif
        b, short_side
    );
}

kernel void passivbot_ema_anchor_multicoin_long(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant float* hour_log_ranges,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    constant float* params,
    constant int* bootstrap_counts,
    constant float* run_settings,
    constant int* sizes,
#if PASSIVBOT_BTC_PRICES_ENABLED
    constant float* btc_prices,
#endif
    device float* daily,
    device float* scalars,
    device float* coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    device float* core_output,
#endif
    device HslNode* hsl_trees,
    device int* hsl_rows,
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    device char* replay_state_bytes,
    constant int* replay_range,
#endif
    uint b [[thread_position_in_grid]]
) {
    constant int* end_steps = sizes + 8;
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
    // Metal kernel buffers cannot expose structs containing thread pointers.
    // Rebind transient HSL context pointers after loading each temporal chunk.
    device EmaMulticoinReplayState* replay_states = reinterpret_cast<device EmaMulticoinReplayState*>(replay_state_bytes);
#endif
    passivbot_ema_anchor_multicoin_impl(
        market_execution_ticks,
        bars, fill_ticks, touch_ticks, hour_log_ranges,
        coin_settings ORGANILLO_PASS, coin_overrides, params, bootstrap_counts, run_settings,
        sizes, end_steps,
#if PASSIVBOT_BTC_PRICES_ENABLED
        btc_prices,
#endif
        daily, scalars, coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
        core_output,
#endif
        hsl_trees, hsl_rows,
#if PASSIVBOT_EMA_MULTICOIN_CHUNKED
        replay_states, replay_range,
#endif
        b, false
    );
}
