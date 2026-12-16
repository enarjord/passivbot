#include <metal_stdlib>
using namespace metal;

#ifndef PASSIVBOT_TM_LOSS_GATE_DISABLED
#define PASSIVBOT_TM_LOSS_GATE_DISABLED 0
#endif

#define PASSIVBOT_TM_CLOSE_ADMISSION (!PASSIVBOT_TM_LOSS_GATE_DISABLED || PASSIVBOT_UNSTUCK_ENABLED)

#ifndef PASSIVBOT_EXPOSURE_RMS_ENABLED
#define PASSIVBOT_EXPOSURE_RMS_ENABLED 0
#endif

// CUDA may place each candidate's mutable side state in block-owned storage.
// Metal and non-temporal replays retain their ordinary thread-local value.
#ifndef PASSIVBOT_GPU_SIDE_STATE
#define PASSIVBOT_GPU_SIDE_STATE(TYPE, NAME, SLOT) TYPE NAME
#endif

#if PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE && (!PASSIVBOT_TM_MULTICOIN_CHUNKED || !PASSIVBOT_HSL_FACTUAL_ONLY || PASSIVBOT_HSL_FACTS_ENABLED || PASSIVBOT_HSL_NATIVE_CACHE_ENABLED || PASSIVBOT_HSL_NATIVE_COIN_CACHE_ENABLED)
#error CUDA global side state requires temporal forward-risk replay without retained histories
#endif

constant int MAX_COINS = 64;
constant int PARAM_COLS = 89;
constant int OVERRIDE_COLS = 75;
constant int UNSTUCK_EMA_OVERRIDE_START = 45;
constant int ADAPTIVE_OVERRIDE_START = 47;
constant int HSL_OVERRIDE_START = 34;
constant int GATE_INITIAL_OVERRIDE_COL = 42;
constant int GATE_REENTRY_OVERRIDE_COL = 43;
constant int FORCED_ACTIVE_OVERRIDE_COL = 44;
constant int COIN_COLS = 15;
constant int DAILY_COLS = 9 + 4 * 0 + 2 * 0;
constant int SCALAR_COLS = 62;
constant int FUSED_SCALAR_COLS = 67;

// PASSIVBOT_ADAPTIVE_TIMING

// PASSIVBOT_UNSTUCK_EMA_COMMON

// PASSIVBOT_HSL_COMMON

// PASSIVBOT_MULTICOIN_COMMON

inline float calc_close_qty(
    float psize, float pprice, float balance, float twel,
    float minimum_close, int minimum_close_relation, float close_pct,
    float qty_step, float c_mult
) {
    float full_size = balance * twel / fmax(pprice * c_mult, 1.0e-12f);
    float quantity = fmin(
        round_step(psize, qty_step),
        fmax(
            minimum_close,
            ceil_step(
                full_size * close_pct + fmax(psize - full_size, 0.0f),
                qty_step
            )
        )
    );
    float remainder = psize - quantity;
    bool remainder_below_minimum = remainder < minimum_close
        || (remainder == minimum_close && minimum_close_relation > 0);
    if (quantity > 0.0f && quantity < psize && remainder_below_minimum) {
        quantity = psize;
    }
    if (psize < minimum_close * (1.0f - 1.0e-6f) && quantity > 0.0f) {
        quantity = psize;
    } else if (quantity > 0.0f
        && quantity * (1.0f + 1.0e-6f) < minimum_close) {
        quantity = 0.0f;
    }
    return quantity;
}

inline float exposure_reducer_qty(
    float psize, float pprice, float balance, float target_exposure,
    float reducer_price, float qty_step, float min_qty, float min_cost,
    float c_mult
) {
    if (!(balance > 0.0f && psize > 0.0f && pprice > 0.0f
        && target_exposure > 0.0f && reducer_price > 0.0f)) {
        return 0.0f;
    }
    float current_exposure = psize * pprice * c_mult / balance;
    if (!(current_exposure > target_exposure)) return 0.0f;
    float reducer_min = min_entry_qty(
        reducer_price, qty_step, min_qty, min_cost, c_mult
    );
    float target_psize = target_exposure * balance
        / fmax(pprice * c_mult, 1.0e-12f);
    float reduce_qty = fmax(psize - target_psize, 0.0f);
    if (reduce_qty <= 2.220446e-16f) reduce_qty = qty_step;
    float reducer_qty = 0.0f;
    for (int steps = 0; steps <= 10000; ++steps) {
        reducer_qty = fmin(
            psize, fmax(reducer_min, ceil_step(reduce_qty, qty_step))
        );
        float new_psize = fmax(
            round_step(psize - reducer_qty, qty_step), 0.0f
        );
        if (new_psize < target_psize || new_psize <= 2.220446e-16f) {
            break;
        }
        reduce_qty += qty_step;
    }
    return reducer_qty;
}

inline float finalized_reducer_qty(
    float psize, float reducer_qty, float reducer_price,
    float qty_step, float min_qty, float min_cost, float c_mult
) {
    if (reducer_qty <= 0.0f || reducer_price <= 0.0f) return 0.0f;
    float remainder = fmax(
        round_step(psize - reducer_qty, qty_step), 0.0f
    );
    float reducer_min = min_entry_qty(
        reducer_price, qty_step, min_qty, min_cost, c_mult
    );
    // Match finalized_reducer_candidates for the reducer-only strategy close
    // set: absorb an uncloseable residual before protective reducers compete.
    return remainder > 0.0f && remainder < reducer_min
        ? psize : reducer_qty;
}

inline float finalized_reducer_qty_with_ordinary(
    float psize,
    float reducer_qty,
    float reducer_price,
    float ordinary_qty,
    float ordinary_min,
    int ordinary_min_relation,
    float qty_step,
    float min_qty,
    float min_cost,
    float c_mult
) {
    if (reducer_qty <= 0.0f || reducer_price <= 0.0f) return 0.0f;
    reducer_qty = fmin(psize, reducer_qty);
    float reducer_min = min_entry_qty(
        reducer_price, qty_step, min_qty, min_cost, c_mult
    );
    if (ordinary_qty > 0.0f) {
        if (ordinary_qty + reducer_qty > psize) {
            ordinary_qty = fmax(
                round_step(psize - reducer_qty, qty_step), 0.0f
            );
        }
        bool ordinary_below_minimum = ordinary_qty < ordinary_min
            || (ordinary_qty == ordinary_min && ordinary_min_relation > 0);
        if (!ordinary_below_minimum) {
            float remainder = fmax(
                round_step(psize - reducer_qty - ordinary_qty, qty_step),
                0.0f
            );
            float minimum_any = fmin(ordinary_min, reducer_min);
            if (remainder > 0.0f && remainder < minimum_any) {
                ordinary_qty = fmin(
                    psize - reducer_qty,
                    round_step(ordinary_qty + remainder, qty_step)
                );
            }
            if (ordinary_qty > 0.0f) return reducer_qty;
        }
    }
    float remainder = fmax(
        round_step(psize - reducer_qty, qty_step), 0.0f
    );
    return remainder > 0.0f && remainder < reducer_min
        ? psize : reducer_qty;
}

struct CloseGroup {
    int ticks;
    float price;
    float qty;
    bool market;
};

// Immutable recursive-close inputs shared by selection and streaming admission.
// The iterator merges duplicate ticks in one pass without materializing 500 orders.
struct TmCloseGridContext {
    bool short_side;
    float psize;
    float pprice;
    float generation_balance;
    float allowed_wel;
    int touch_down;
    int touch_up;
    int touch_nearest;
    float touch_min_qty;
    int touch_min_qty_relation;
    float close_qty_fraction;
    float close_threshold_base;
    float close_threshold_exposure_ratio_slope;
    float close_threshold_log_range_1h_slope;
    float close_threshold_log_range_1m_slope;
    float volatility_1h;
    float volatility_1m;
    float qty_step;
    float price_step;
    float min_qty;
    float min_cost;
    float c_mult;
    int prefix_merge_tick;
    float prefix_merge_qty;
    int max_rungs;
    float generation_market_price;
    bool market_orders_allowed;
    float market_order_near_touch_fraction;
    float market_resize_psize;
    int proven_target_tick;
};

struct TmCloseGridIterator {
    float sim_psize;
    int rung;
    int group_index;
    bool prefix_checked;
    bool have_group;
    CloseGroup pending;
};

inline TmCloseGridIterator tm_close_grid_iterator(
    thread const TmCloseGridContext& context
) {
    return {context.psize, 0, 0, false, false, {0, 0.0f, 0.0f, false}};
}

inline bool next_tm_close_grid_group_raw(
    thread const TmCloseGridContext& context,
    thread TmCloseGridIterator& iterator,
    thread CloseGroup& group
) {
    while (iterator.rung < context.max_rungs && iterator.sim_psize > 0.0f) {
        ++iterator.rung;
        float we = iterator.sim_psize * context.pprice * context.c_mult
            / fmax(context.generation_balance, 1.0e-9f);
        float wer = we / fmax(context.allowed_wel, 1.0e-12f);
        float threshold = context.close_threshold_base
            + wer * context.close_threshold_exposure_ratio_slope
            + context.volatility_1h * context.close_threshold_log_range_1h_slope
            + context.volatility_1m * context.close_threshold_log_range_1m_slope;
        float target = fma(context.pprice,
            context.short_side ? -threshold : threshold, context.pprice);
        int target_tick = context.short_side
            ? int(floor(target / context.price_step + 1.0e-6f))
            : int(ceil(target / context.price_step - 1.0e-6f));
        if (context.proven_target_tick > 0) target_tick = context.proven_target_tick;
        int close_touch = context.short_side ? context.touch_down : context.touch_up;
        bool touch_controls = context.short_side
            ? close_touch < target_tick
            : close_touch > target_tick;
        int order_tick = touch_controls ? context.touch_nearest : target_tick;
        float order_price = float(order_tick) * context.price_step;
        float minimum_close = touch_controls
            ? context.touch_min_qty
            : min_entry_qty(
                order_price, context.qty_step, context.min_qty, context.min_cost, context.c_mult
            );
        int minimum_relation = touch_controls
            ? context.touch_min_qty_relation : 0;
        float close_pct = context.close_threshold_exposure_ratio_slope == 0.0f
            ? 1.0f : context.close_qty_fraction;
        float order_qty = calc_close_qty(
            iterator.sim_psize, context.pprice, context.generation_balance, context.allowed_wel,
            minimum_close, minimum_relation, close_pct,
            context.qty_step, context.c_mult
        );

        order_qty = round_step(order_qty, context.qty_step);
        if (order_qty <= 0.0f || order_tick <= 0) {
            iterator.rung = context.max_rungs;
            break;
        }
        order_qty = fmin(order_qty, iterator.sim_psize);
        bool emit = iterator.have_group && order_tick != iterator.pending.ticks;
        if (emit) group = iterator.pending;
        if (!iterator.have_group || emit) {
            iterator.pending = {order_tick, order_price, order_qty, false};
            iterator.have_group = true;
        } else {
            iterator.pending.qty = round_step(
                iterator.pending.qty + order_qty, context.qty_step
            );
        }
        iterator.sim_psize = fmax(
            round_step(iterator.sim_psize - order_qty, context.qty_step), 0.0f
        );
        if (emit) {
            return true;
        }
    }
    if (!iterator.have_group) return false;
    group = iterator.pending;
    iterator.have_group = false;
    return true;
}

inline bool merged_tm_wel_prefix_group(
    thread const TmCloseGridContext& context,
    thread CloseGroup& merged_wel
) {
    if (context.prefix_merge_tick <= 0 || !(context.prefix_merge_qty > 0.0f)) {
        return false;
    }
    TmCloseGridIterator iterator = tm_close_grid_iterator(context);
    CloseGroup first;
    if (!next_tm_close_grid_group_raw(context, iterator, first)
        || first.ticks != context.prefix_merge_tick) {
        return false;
    }
    merged_wel = first;
    merged_wel.qty = round_step(
        first.qty + context.prefix_merge_qty, context.qty_step
    );
    return true;
}

inline bool next_tm_close_grid_group(
    thread const TmCloseGridContext& context,
    thread TmCloseGridIterator& iterator,
    thread CloseGroup& group
) {
    while (next_tm_close_grid_group_raw(context, iterator, group)) {
        bool is_first = !iterator.prefix_checked;
        iterator.prefix_checked = true;
        if (is_first && group.ticks == context.prefix_merge_tick) {
            // Same-tick merge preserves CloseAutoReduceWel* as the protective
            // WEL reducer, so this prefix is not emitted as an ordinary close.
            continue;
        }
        ++iterator.group_index;
        return true;
    }
    return false;
}

inline bool tm_close_ladder_would_expand_next_bar(
    thread const TmCloseGridContext& context,
    int wel_ticks,
    float wel_qty,
    bool has_next_fill_tick,
    int next_fill_tick
) {
    if (!has_next_fill_tick) {
        return false;
    }
    if (wel_qty > 0.0f && (context.short_side
            ? wel_ticks > next_fill_tick
            : wel_ticks <= next_fill_tick)) {
        return true;
    }
    TmCloseGridIterator iterator = tm_close_grid_iterator(context);
    CloseGroup group;
    while (next_tm_close_grid_group(context, iterator, group)) {
        if (context.short_side
                ? group.ticks > next_fill_tick
                : group.ticks <= next_fill_tick) {
            return true;
        }
    }
    return false;
}

inline void finalize_tm_close_grid_group(
    thread const TmCloseGridContext& context,
    thread CloseGroup& group
) {
    if (!(group.qty > 0.0f && group.ticks > 0)) return;
    group.market = should_use_ordinary_market_execution(
        group.ticks, context.short_side, context.generation_market_price,
        context.price_step, context.market_orders_allowed,
        context.market_order_near_touch_fraction
    );
    if (group.market) {
        group.qty = resize_market_close_qty(
            group.qty, context.market_resize_psize,
            context.generation_market_price, context.qty_step,
            context.min_qty, context.min_cost, context.c_mult
        );
    }
}

// Select a generated-order group without changing its arithmetic or fill ordering.
// Counting callers consume the full ladder. Selection-only callers stop at their group.
inline int recursive_grid_close_groups_after_reducer(
    thread const TmCloseGridContext& context,
    int wanted_group,
    thread CloseGroup& selected,
    bool count_all_groups = true
) {
    selected = {0, 0.0f, 0.0f, false};
    TmCloseGridIterator iterator = tm_close_grid_iterator(context);
    CloseGroup group;
    int group_count = 0;
    while (next_tm_close_grid_group(context, iterator, group)) {
        if (group_count == wanted_group) {
            selected = group;
            if (!count_all_groups) {
                finalize_tm_close_grid_group(context, selected);
                return group_count + 1;
            }
        }
        ++group_count;
    }
    finalize_tm_close_grid_group(context, selected);
    return group_count;
}

// Exact Rust decides whether to expose a recursive close suffix from the
// immutable passive strategy ladder. Market promotion is intentionally absent
// here: a market-only next close must fill by itself and must not reveal later
// recursive rungs.
inline bool recursive_grid_close_would_expand(
    bool short_side,
    float psize,
    float pprice,
    float generation_balance,
    float allowed_wel,
    int touch_down,
    int touch_up,
    int touch_nearest,
    float touch_min_qty,
    int touch_min_qty_relation,
    float close_qty_fraction,
    float close_threshold_base,
    float close_threshold_exposure_ratio_slope,
    float close_threshold_log_range_1h_slope,
    float close_threshold_log_range_1m_slope,
    float volatility_1h,
    float volatility_1m,
    float qty_step,
    float price_step,
    float min_qty,
    float min_cost,
    float c_mult,
    int max_rungs,
    int high_fill_max_tick,
    int low_nonfill_max_tick,
    int proven_target_tick
) {
    float sim_psize = psize;
    for (int rung = 0; rung < max_rungs && sim_psize > 0.0f; ++rung) {
        float we = sim_psize * pprice * c_mult
            / fmax(generation_balance, 1.0e-9f);
        float wer = we / fmax(allowed_wel, 1.0e-12f);
        float threshold = close_threshold_base
            + wer * close_threshold_exposure_ratio_slope
            + volatility_1h * close_threshold_log_range_1h_slope
            + volatility_1m * close_threshold_log_range_1m_slope;
        float target = fma(pprice, short_side ? -threshold : threshold, pprice);
        int target_tick = short_side
            ? int(floor(target / price_step + 1.0e-6f))
            : int(ceil(target / price_step - 1.0e-6f));
        if (proven_target_tick > 0) target_tick = proven_target_tick;
        int close_touch = short_side ? touch_down : touch_up;
        bool touch_controls = short_side
            ? close_touch < target_tick : close_touch > target_tick;
        int order_tick = touch_controls ? touch_nearest : target_tick;
        float order_price = float(order_tick) * price_step;
        float minimum_close = touch_controls
            ? touch_min_qty
            : min_entry_qty(
                order_price, qty_step, min_qty, min_cost, c_mult
            );
        int minimum_relation = touch_controls ? touch_min_qty_relation : 0;
        float close_pct = close_threshold_exposure_ratio_slope == 0.0f
            ? 1.0f : close_qty_fraction;
        float order_qty = round_step(
            calc_close_qty(
                sim_psize, pprice, generation_balance, allowed_wel,
                minimum_close, minimum_relation, close_pct,
                qty_step, c_mult
            ),
            qty_step
        );
        if (order_qty <= 0.0f || order_tick <= 0) break;
        bool reachable = short_side
            ? order_tick > low_nonfill_max_tick
            : order_tick <= high_fill_max_tick;
        if (reachable) return true;
        sim_psize = fmax(
            round_step(sim_psize - fmin(order_qty, sim_psize), qty_step),
            0.0f
        );
    }
    return false;
}

#if PASSIVBOT_TM_CLOSE_ADMISSION
// Persist only one immutable strategy snapshot and compact admitted intent.
// Full finalized order vectors are temporary, shared across coins and alternatives.
struct TmCloseAdmission {
    TmCloseGridContext context;
    CloseGroup ordinary;
    CloseGroup reducers[3]; // WEL, TWEL, auto-unstuck.
    float finalized_reducer_qty[3];
    float unstuck_trigger;
    float unstuck_allowance;
    uint admitted_groups[16];
    // At most one aggregate trim, one dust adjustment and one loss resize.
    int quantity_group[3];
    float quantity_override[3];
    int quantity_count;
    int selected_reducer;
    bool valid;
    bool trailing;
    bool defer_ordinary;
    bool unstuck_policy_enabled;
    bool expanded;
};

struct TmFinalizedClose {
    CloseGroup order;
    float original_qty;
    int group_index; // >=0: immutable grid group; -1: singleton; -2: reducer.
};
#endif

#if PASSIVBOT_TM_PRECISE_TWEL
// Carry passive costs through directional CUDA fills. Widening an already
// rounded average price or balance at the cap cannot recover a missing step.
struct TmExposure {
    double limit;
    double cost[MAX_COINS];
    int units[MAX_COINS];
    bool valid;
};

inline double tm_double(constant float* words) {
    return as_type<double>(ulong(as_type<uint>(words[0]))
        | (ulong(as_type<uint>(words[1])) << 32));
}

inline int tm_units(float qty, float step) {
    float count = rint(qty / step);
    if (!(count >= 0.0f && count < 0x1p24f && count * step == qty
          && (count + 1.0f) * step > qty && (count - 1.0f) * step < qty)) return -1;
    return int(count);
}

inline double tm_exposure_fill(
    thread TmExposure& exposure, constant float* settings, int C, int c,
    int ticks, float qty, float size_after, bool entry, bool short_side, float fallback
) {
    if (!exposure.valid || ticks <= 0 || settings == nullptr) {
        exposure.valid = false;
        return fallback;
    }
    float step = settings[c * COIN_COLS];
    int units = tm_units(qty, step);
    int prior = exposure.units[c];
    int after = prior + (entry ? units : -units);
    // A market-only exit or ambiguous units break the passive cost history.
    // The ordinary float gate remains available for the rest of the replay.
    if (units <= 0 || after < 0 || tm_units(size_after, step) != after) {
        exposure.valid = false;
        return fallback;
    }
    constant float* terms = settings + C * COIN_COLS + c * 4;
    double value = double(units) * double(ticks) * tm_double(terms);
    double fee = value * tm_double(terms + 2);
    double net = -fee;
    if (entry) {
        exposure.cost[c] += value;
    } else {
        double removed = exposure.cost[c] * (double(units) / double(prior));
        exposure.cost[c] = after == 0 ? 0.0 : exposure.cost[c] - removed;
        net += short_side ? removed - value : value - removed;
    }
    exposure.units[c] = after;
    exposure.valid = isfinite(net) && isfinite(exposure.cost[c]);
    return exposure.valid ? net : fallback;
}
#endif

// One complete directional Trailing Martingale portfolio. Keeping the mutable
// per-coin state behind one thread-local value lets a future fused kernel own
// long and short portfolios concurrently without changing the proven one-side
// candle loop.
struct TrailingMartingaleMulticoinSideState {
#if PASSIVBOT_TM_PRECISE_TWEL
    TmExposure exposure;
#endif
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
    int pprice_tick[MAX_COINS];
    int entry_gen_pprice_tick[MAX_COINS];
    float last_increase_k[MAX_COINS];
    float entry_qty[MAX_COINS];
    float entry_strategy_qty[MAX_COINS];
    float entry_gen_balance[MAX_COINS];
    float entry_gen_allowed_wel[MAX_COINS];
    float entry_gen_market_price[MAX_COINS];
    float entry_gen_psize[MAX_COINS];
    float entry_gen_pprice[MAX_COINS];
    float entry_gate_suffix_partial_qty[MAX_COINS];
    float close_qty[MAX_COINS];
    float secondary_close_qty[MAX_COINS];
    float twel_close_qty[MAX_COINS];
    float close_gen_balance[MAX_COINS];
    float close_gen_allowed_wel[MAX_COINS];
    float close_gen_market_price[MAX_COINS];
    float close_grid_gen_psize[MAX_COINS];
    float close_grid_prefix_qty[MAX_COINS];
    float position_open_k[MAX_COINS];
    float position_last_fill_k[MAX_COINS];
    float score[MAX_COINS];
    float contribution[MAX_COINS];
    float minimum_entry[MAX_COINS];
    float min_since_open[MAX_COINS];
    float max_since_min[MAX_COINS];
    float max_since_open[MAX_COINS];
    float min_since_max[MAX_COINS];
    int entry_tick[MAX_COINS];
    float entry_gen_initial_price[MAX_COINS];
    int entry_gen_touch_tick[MAX_COINS];
    int entry_order_type[MAX_COINS];
    int entry_gate_suffix_keep_count[MAX_COINS];
    int entry_gate_suffix_partial_rank[MAX_COINS];
    int close_tick[MAX_COINS];
    int secondary_close_tick[MAX_COINS];
    int twel_close_tick[MAX_COINS];
    int close_grid_max_rungs[MAX_COINS];
    int close_grid_prefix_tick[MAX_COINS];
    int close_grid_proven_target_tick[MAX_COINS];
    bool selected[MAX_COINS];
    bool incumbent[MAX_COINS];
    bool survivor[MAX_COINS];
    bool entry_candidate[MAX_COINS];
    bool sequential_entries[MAX_COINS];
    bool track_trailing_extrema[MAX_COINS];
    bool entry_recursive_mode[MAX_COINS];
    bool close_reconstruct_after_reducer[MAX_COINS];
    bool close_recursive_mode[MAX_COINS];
    bool filled_coin[MAX_COINS];
    bool entry_market[MAX_COINS];
    bool close_market[MAX_COINS];
    bool secondary_close_market[MAX_COINS];
    bool close_is_exposure_reducer[MAX_COINS];
    bool close_is_unstuck_reducer[MAX_COINS];
    bool close_is_hsl_panic[MAX_COINS];
    uint close_hsl_origin[MAX_COINS];
    bool entry_deferred_twel_gate;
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
#if PASSIVBOT_TM_CLOSE_ADMISSION
    TmCloseAdmission close_admission[MAX_COINS];
#endif
};

#if PASSIVBOT_TM_CLOSE_ADMISSION
inline int tm_reducer_order_type(int candidate, bool short_side) {
    return candidate == 0 ? (short_side ? 25 : 24)
        : candidate == 1 ? (short_side ? 21 : 10) : (short_side ? 20 : 9);
}

inline float tm_close_minimum(
    thread const TmCloseGridContext& context, thread const CloseGroup& order
) {
    return min_entry_qty(
        order.market ? context.generation_market_price : order.price,
        context.qty_step, context.min_qty, context.min_cost, context.c_mult
    );
}

inline float tm_close_total_quantity(
    thread const TmCloseGridContext& context,
    thread TmFinalizedClose* orders, int count
) {
    float units = 0.0f;
    for (int i = 0; i < count; ++i) {
        units += rint(orders[i].order.qty / context.qty_step);
    }
    return round_step(units * context.qty_step, context.qty_step);
}

inline void reverse_tm_ordinary_closes(thread TmFinalizedClose* orders, int count) {
    for (int i = 0; i < count / 2; ++i) {
        TmFinalizedClose tmp = orders[i];
        orders[i] = orders[count - i - 1];
        orders[count - i - 1] = tmp;
    }
}

// Build one candidate's executable vector, then match Rust's minimum, aggregate
// and dust finalization. The returned order is also Rust's loss-admission order;
// it can differ from the closest-first order used later by fills.
inline int finalize_tm_admission_closes(
    thread const TmCloseAdmission& source, int reducer_candidate,
    thread TmFinalizedClose* orders, float reserved_reducer_qty = 0.0f
) {
    thread const TmCloseGridContext& context = source.context;
    float position_size = context.market_resize_psize;
    int count = 0;
    if (source.expanded) {
        TmCloseGridIterator iterator = tm_close_grid_iterator(context);
        CloseGroup group;
        while (next_tm_close_grid_group(context, iterator, group)) {
            int index = iterator.group_index - 1;
            finalize_tm_close_grid_group(context, group);
            if (group.qty > 0.0f) orders[count++] = {group, group.qty, index};
        }
        if (context.close_threshold_exposure_ratio_slope > 0.0f) {
            reverse_tm_ordinary_closes(orders, count);
        }
    } else if (source.ordinary.qty > 0.0f) {
        orders[count++] = {source.ordinary, source.ordinary.qty, -1};
    }
    if (reducer_candidate >= 0) {
        CloseGroup reducer = source.reducers[reducer_candidate];
        if (reserved_reducer_qty > 0.0f) reducer.qty = reserved_reducer_qty;
        if (reducer.qty > 0.0f) orders[count++] = {reducer, reducer.qty, -2};
    }
    if (count == 0 || !(position_size > 0.0f)) return 0;
    bool all_below_minimum = true;
    for (int i = 0; i < count; ++i) {
        all_below_minimum = all_below_minimum
            && position_size * (1.0f + 1.0e-6f)
                < tm_close_minimum(context, orders[i].order);
    }
    if (all_below_minimum && reserved_reducer_qty <= 0.0f) {
        int keep = orders[count - 1].group_index == -2 ? count - 1 : 0;
        orders[0] = orders[keep];
        orders[0].order.qty = position_size;
        return 1;
    }
    int kept = 0;
    for (int i = 0; i < count; ++i) {
        if (orders[i].order.qty * (1.0f + 1.0e-6f)
            >= tm_close_minimum(context, orders[i].order)
            || (all_below_minimum && orders[i].group_index == -2
                && reserved_reducer_qty == position_size)) {
            orders[kept++] = orders[i];
        }
    }
    count = kept;
    if (count == 0) return 0;
    float total = tm_close_total_quantity(context, orders, count);
    bool far_first = false;
    if (total > position_size + 4.76837158e-7f * fmax(total, position_size)) {
        int ordinary_count = count - (orders[count - 1].group_index == -2 ? 1 : 0);
        reverse_tm_ordinary_closes(orders, ordinary_count);
        far_first = true;
        float excess = round_step(total - position_size, context.qty_step);
        kept = 0;
        for (int i = 0; i < count; ++i) {
            TmFinalizedClose item = orders[i];
            if (excess > 0.0f) {
                if (item.order.qty <= excess
                    + 4.76837158e-7f * fmax(item.order.qty, excess)) {
                    excess = fmax(round_step(excess - item.order.qty, context.qty_step), 0.0f);
                    continue;
                }
                item.order.qty = round_step(item.order.qty - excess, context.qty_step);
                excess = 0.0f;
                if (!(item.order.qty > 0.0f)
                    || item.order.qty * (1.0f + 1.0e-6f)
                        < tm_close_minimum(context, item.order)) continue;
            }
            orders[kept++] = item;
        }
        count = kept;
    }
    if (count == 0) return 0;
    total = tm_close_total_quantity(context, orders, count);
    float remainder = fmax(round_step(position_size - total, context.qty_step), 0.0f);
    float minimum = INFINITY;
    for (int i = 0; i < count; ++i) {
        minimum = fmin(minimum, tm_close_minimum(context, orders[i].order));
    }
    if (remainder > 0.0f && remainder < minimum
        && !(reserved_reducer_qty > 0.0f && count == 1 && orders[0].group_index == -2)) {
        int ordinary_count = count - (orders[count - 1].group_index == -2 ? 1 : 0);
        if (far_first) reverse_tm_ordinary_closes(orders, ordinary_count);
        if (ordinary_count < count) {
            // Rust sorts a protective reducer first, then ordinary closes by
            // reachability. The furthest ordinary close receives the dust.
            TmFinalizedClose reducer = orders[count - 1];
            for (int i = count - 1; i > 0; --i) orders[i] = orders[i - 1];
            orders[0] = reducer;
        }
        orders[count - 1].order.qty = round_step(
            orders[count - 1].order.qty + remainder, context.qty_step
        );
    }
    return count;
}

inline void prepare_tm_close_admission(
    thread TmCloseAdmission& source,
    constant float* bars, constant int* fill_ticks, constant float* coin_settings ORGANILLO_ARGS,
    int k, int T, int C, int coin, bool gate_enabled
) {
    thread TmCloseGridContext& context = source.context;
    // Risk policy needs the entire current intent, including orders that
    // cannot fill next bar. Only inactive positions may use the fill hint.
    source.expanded = !source.defer_ordinary && !source.trailing && (gate_enabled || source.unstuck_policy_enabled);
    if (!source.defer_ordinary && !source.expanded && !source.trailing) {
        bool has_next_fill_tick = k + 1 < T
            && k + 1 >= int(coin_settings[coin * COIN_COLS + 8])
            && k + 1 <= int(coin_settings[coin * COIN_COLS + 7]);
        int next_fill_tick = 0;
        if (has_next_fill_tick) {
            int offset = ((k + 1) * C + coin) * 4;
            has_next_fill_tick = finite_positive(bars[offset])
                && finite_positive(bars[offset + 1])
                && finite_positive(bars[offset + 2]);
            if (has_next_fill_tick) {
                int ticks = ((k + 1) * C + coin) * 2;
                next_fill_tick = context.short_side
                    ? fill_ticks[ticks + 1]
                    : fill_ticks[ticks];
            }
        }
        source.expanded = tm_close_ladder_would_expand_next_bar(
            context, source.reducers[0].ticks, source.reducers[0].qty,
            has_next_fill_tick, next_fill_tick
        );
    }
    if (source.expanded) {
        CloseGroup merged_wel;
        if (merged_tm_wel_prefix_group(context, merged_wel)) {
            // Same-tick merge preserves CloseAutoReduceWel* with the combined quantity.
            source.reducers[0].qty = merged_wel.qty;
        }
    } else if (source.reducers[0].qty > 0.0f) {
        // Without expansion the strategy exposes its WEL next-close alone.
        source.ordinary.qty = 0.0f;
    }
    if (source.trailing && source.reducers[0].qty > 0.0f) source.ordinary.qty = 0.0f;
    for (int candidate = 0; candidate < 3; ++candidate) {
        thread CloseGroup& order = source.reducers[candidate];
        if (candidate != 2 && order.qty > 0.0f && order.market) {
            order.qty = resize_market_close_qty(
                order.qty, context.market_resize_psize, context.generation_market_price,
                context.qty_step, context.min_qty, context.min_cost, context.c_mult
            );
        }
        source.finalized_reducer_qty[candidate] = 0.0f;
    }
    source.selected_reducer = -2;
}

inline bool project_tm_close(
    thread const TmCloseGridContext& context, thread const CloseGroup& order,
    constant float* coin_settings ORGANILLO_ARGS, int coin, int market_execution_tick,
    thread ReplayCloseProjection& projection
) {
    int coin_offset = coin * COIN_COLS;
    return project_replay_close(
        !context.short_side, context.pprice, order.price, context.generation_market_price,
        order.market, market_execution_tick, context.price_step, context.qty_step,
        context.min_qty, context.min_cost, context.c_mult,
        coin_settings[coin_offset + 5], coin_settings[coin_offset + 11], projection
    );
}

inline int tm_ordinary_order_type(thread const TmCloseAdmission& source) {
    if (source.context.short_side) return source.trailing ? 19 : 18;
    return source.trailing ? 8 : 7;
}

inline bool remember_tm_group_quantity(
    thread TmCloseAdmission& source, int group, float qty, float original_qty
) {
    for (int i = 0; i < source.quantity_count; ++i) {
        if (source.quantity_group[i] == group) {
            source.quantity_override[i] = qty;
            return true;
        }
    }
    if (qty == original_qty) return true;
    if (source.quantity_count >= 3) return false;
    int index = source.quantity_count++;
    source.quantity_group[index] = group;
    source.quantity_override[index] = qty;
    return true;
}

inline bool store_tm_admitted_close(
    thread TrailingMartingaleMulticoinSideState& side, int coin, TmFinalizedClose item
) {
    thread TmCloseAdmission& source = side.close_admission[coin];
    bool reducer = item.group_index == -2;
    if (item.group_index >= 0) {
        int group = item.group_index;
        source.admitted_groups[group / 32] |= 1u << uint(group % 32);
        return remember_tm_group_quantity(source, group, item.order.qty, item.original_qty);
    }
    if (reducer || source.selected_reducer < 0) {
        side.close_qty[coin] = item.order.qty;
        side.close_tick[coin] = item.order.ticks;
        side.close_market[coin] = item.order.market;
        side.close_is_exposure_reducer[coin] = reducer;
        side.close_is_unstuck_reducer[coin] = reducer && source.selected_reducer == 2;
    } else {
        side.secondary_close_qty[coin] = item.order.qty;
        side.secondary_close_tick[coin] = item.order.ticks;
        side.secondary_close_market[coin] = item.order.market;
    }
    return true;
}

// Winning reducers change quantities in the ordinary snapshot. Keep only the
// compact losing subset and its next-ranked item for the joint allocation pass.
struct TmOrdinaryRiskCursor {
    uint pending_groups[16];
    bool have_nominee;
    TmFinalizedClose nominee;
    ReplayClosePriority priority;
};

inline bool nominate_tm_losing_close(
    thread TmOrdinaryRiskCursor& cursor, thread const TmCloseAdmission& source,
    TmFinalizedClose item, int coin, int market_execution_tick,
    constant float* coin_settings ORGANILLO_ARGS
) {
    ReplayCloseProjection projection;
    if (!project_tm_close(source.context, item.order, coin_settings ORGANILLO_PASS,
            coin, market_execution_tick, projection)) return false;
    thread const TmCloseGridContext& context = source.context;
    float priority_touch = replay_close_priority_touch(
        context.generation_market_price, context.touch_down, context.touch_up, context.price_step
    );
    ReplayClosePriority priority = replay_close_priority(
        projection, item.order.price, priority_touch,
        coin, tm_ordinary_order_type(source), item.order.qty
    );
    if (!cursor.have_nominee || replay_close_preferred(priority, cursor.priority)) {
        cursor.have_nominee = true;
        cursor.nominee = item;
        cursor.priority = priority;
    }
    return true;
}

inline bool advance_tm_losing_close(
    thread TmOrdinaryRiskCursor& cursor, thread const TmCloseAdmission& source,
    int coin, int market_execution_tick, constant float* coin_settings ORGANILLO_ARGS
) {
    cursor.have_nominee = false;
    if (!source.expanded) return true;
    bool any_pending = false;
    for (int word = 0; word < 16; ++word) any_pending = any_pending || cursor.pending_groups[word] != 0u;
    if (!any_pending) return true;
    TmCloseGridIterator iterator = tm_close_grid_iterator(source.context);
    CloseGroup group;
    while (next_tm_close_grid_group(source.context, iterator, group)) {
        int index = iterator.group_index - 1;
        if ((cursor.pending_groups[index / 32] & (1u << uint(index % 32))) == 0u) continue;
        finalize_tm_close_grid_group(source.context, group);
        const float original_qty = group.qty;
        for (int i = 0; i < source.quantity_count; ++i)
            if (source.quantity_group[i] == index) group.qty = source.quantity_override[i];
        if (!nominate_tm_losing_close(cursor, source, {group, original_qty, index},
                coin, market_execution_tick, coin_settings ORGANILLO_PASS)) return false;
    }
    return true;
}

inline bool apply_tm_multicoin_close_admission(
    constant int* market_execution_ticks,
    thread TrailingMartingaleMulticoinSideState* long_side,
    thread TrailingMartingaleMulticoinSideState* short_side,
    thread JointPortfolioAccount& account,
    constant float* bars, constant int* fill_ticks, constant float* coin_settings ORGANILLO_ARGS,
    int k, int T, int C, bool gate_enabled, float max_loss_pct
) {
    TmFinalizedClose orders[501];
    ReplayLossBudget budget = {0.0f, 0.0f};
    if (gate_enabled && !joint_realized_loss_allowance(account, max_loss_pct, budget.remaining))
        return false;
    for (int rank = 0; rank < 2; ++rank) {
        thread TrailingMartingaleMulticoinSideState* side = rank == 0 ? long_side : short_side;
        if (side == nullptr) continue;
        for (int c = 0; c < C; ++c) {
            thread TmCloseAdmission& source = side->close_admission[c];
            if (!source.valid || side->close_is_hsl_panic[c]) continue;
            prepare_tm_close_admission(source, bars, fill_ticks, coin_settings ORGANILLO_PASS, k, T, C, c, gate_enabled);
            for (int candidate = 0; candidate < 2; ++candidate) {
                if (!(source.reducers[candidate].qty > 0.0f)) continue;
                int count = finalize_tm_admission_closes(source, candidate, orders);
                for (int i = 0; i < count; ++i)
                    if (orders[i].group_index == -2) source.finalized_reducer_qty[candidate] = orders[i].order.qty;
            }
#if PASSIVBOT_UNSTUCK_ENABLED
            thread const CloseGroup& unstuck = source.reducers[2];
            if (unstuck.qty > 0.0f) {
                thread const TmCloseGridContext& context = source.context;
                int tick = market_execution_tick_at(market_execution_ticks, k, c, C, context.short_side);
                ReplayCloseProjection projection;
                if (!project_tm_close(context, unstuck, coin_settings ORGANILLO_PASS, c, tick, projection))
                    return false;
                upper_replay_unstuck_qty(
                    context.market_resize_psize, context.qty_step, projection,
                    context.generation_balance, context.allowed_wel, source.unstuck_trigger,
                    source.finalized_reducer_qty[2]
                );
            }
#endif
        }
    }
    bool picked_unstuck = false;
    for (int attempt = 0; attempt < C * 2; ++attempt) {
        const float remaining = replay_loss_headroom(budget);
        int best_coin = -1, best_side = -1, best_candidate = -1;
        float best_qty = 0.0f, best_pnl = 0.0f;
        ReplayClosePriority best_priority;
        for (int rank = 0; rank < 2; ++rank) {
            thread TrailingMartingaleMulticoinSideState* side = rank == 0 ? long_side : short_side;
            if (side == nullptr) continue;
            for (int c = 0; c < C; ++c) {
                thread TmCloseAdmission& source = side->close_admission[c];
                if (!source.valid || side->close_is_hsl_panic[c] || source.selected_reducer != -2) continue;
                thread const TmCloseGridContext& context = source.context;
                int tick = market_execution_tick_at(market_execution_ticks, k, c, C, context.short_side);
                float priority_touch = replay_close_priority_touch(
                    context.generation_market_price, context.touch_down, context.touch_up, context.price_step
                );
                int nominee = -1;
                float nominee_qty = 0.0f, nominee_pnl = 0.0f;
                ReplayClosePriority nominee_priority;
                for (int candidate = 0; candidate < 3; ++candidate) {
                    float proposed = source.finalized_reducer_qty[candidate];
                    if (!(proposed > 0.0f) || (candidate == 2 && picked_unstuck)) continue;
                    thread const CloseGroup& reducer = source.reducers[candidate];
                    ReplayCloseProjection projection;
                    if (!project_tm_close(context, reducer, coin_settings ORGANILLO_PASS, c, tick, projection))
                        return false;
                    if (!isfinite(replay_close_net_pnl(projection, proposed))) return false;
                    float qty;
                    bool sized = candidate == 2
                        ? size_capped_replay_unstuck(
                            proposed, context.market_resize_psize, context.qty_step, projection,
                            context.generation_balance, context.allowed_wel, source.unstuck_trigger,
                            source.unstuck_allowance, gate_enabled, remaining, qty)
                        : size_replay_close(
                            proposed, context.market_resize_psize, context.qty_step, projection,
                            gate_enabled, remaining, true, qty);
                    if (!sized) continue;
                    ReplayClosePriority priority = replay_close_priority(
                        projection, reducer.price, priority_touch, c,
                        tm_reducer_order_type(candidate, context.short_side), proposed
                    );
                    if (nominee < 0 || qty > nominee_qty
                        || (qty == nominee_qty && replay_close_preferred(priority, nominee_priority))) {
                        nominee = candidate;
                        nominee_qty = qty;
                        nominee_pnl = replay_close_net_pnl(projection, qty);
                        nominee_priority = priority;
                    }
                }
                if (nominee < 0) {
                    source.selected_reducer = -1;
                } else if (best_coin < 0 || replay_close_preferred(nominee_priority, best_priority)) {
                    best_coin = c;
                    best_side = rank;
                    best_candidate = nominee;
                    best_qty = nominee_qty;
                    best_pnl = nominee_pnl;
                    best_priority = nominee_priority;
                }
            }
        }
        if (best_coin < 0) break;
        thread TrailingMartingaleMulticoinSideState* side = best_side == 0 ? long_side : short_side;
        thread TmCloseAdmission& source = side->close_admission[best_coin];
        source.selected_reducer = best_candidate;
        source.finalized_reducer_qty[best_candidate] = best_qty;
        picked_unstuck = picked_unstuck || best_candidate == 2;
        if (gate_enabled) spend_replay_loss_budget(budget, best_pnl);
    }

    const bool have_loss_headroom = replay_loss_headroom(budget) > 0.0f;
    TmOrdinaryRiskCursor cursors[2][MAX_COINS];
    for (int rank = 0; rank < 2; ++rank) {
        thread TrailingMartingaleMulticoinSideState* side = rank == 0 ? long_side : short_side;
        if (side == nullptr) continue;
        for (int c = 0; c < C; ++c) {
            thread TmOrdinaryRiskCursor& cursor = cursors[rank][c];
            cursor.have_nominee = false;
            thread TmCloseAdmission& source = side->close_admission[c];
            if (!source.valid || side->close_is_hsl_panic[c]) continue;
            if (source.selected_reducer == -2) source.selected_reducer = -1;
            float reserved = source.selected_reducer < 0
                ? 0.0f : source.finalized_reducer_qty[source.selected_reducer];
            int count = finalize_tm_admission_closes(source, source.selected_reducer, orders, reserved);
            bool kept_reservation = reserved <= 0.0f;
            for (int word = 0; word < 16; ++word) {
                source.admitted_groups[word] = 0u;
                cursor.pending_groups[word] = 0u;
            }
            source.quantity_count = 0;
            side->close_qty[c] = side->secondary_close_qty[c] = 0.0f;
            side->close_market[c] = side->secondary_close_market[c] = false;
            side->close_is_exposure_reducer[c] = side->close_is_unstuck_reducer[c] = false;
            side->close_reconstruct_after_reducer[c] = source.expanded;
            side->close_recursive_mode[c] = source.expanded;
            side->close_gen_balance[c] = source.context.generation_balance;
            side->close_gen_allowed_wel[c] = source.context.allowed_wel;
            side->close_gen_market_price[c] = source.context.generation_market_price;
            side->close_grid_gen_psize[c] = source.context.psize;
            side->close_grid_prefix_qty[c] = source.context.prefix_merge_qty;
            side->close_grid_prefix_tick[c] = source.context.prefix_merge_tick;
            side->close_grid_max_rungs[c] = source.context.max_rungs;

            thread const TmCloseGridContext& context = source.context;
            int tick = market_execution_tick_at(market_execution_ticks, k, c, C, context.short_side);
            for (int i = 0; i < count; ++i) {
                TmFinalizedClose item = orders[i];
                if (item.group_index == -2) {
                    kept_reservation = item.order.qty == reserved;
                    if (!store_tm_admitted_close(*side, c, item)) return false;
                    continue;
                }
                if (gate_enabled) {
                    ReplayCloseProjection projection;
                    if (!project_tm_close(context, item.order, coin_settings ORGANILLO_PASS,
                            c, tick, projection)) return false;
                    if (!isfinite(replay_close_net_pnl(projection, item.order.qty))) return false;
                    float legal_qty;
                    if (!size_replay_close(
                            item.order.qty, context.market_resize_psize, context.qty_step,
                            projection, false, 0.0f, true, legal_qty)) continue;
                    if (replay_close_net_pnl(projection, legal_qty) < 0.0f) {
                        if (!have_loss_headroom) continue;
                        int group = item.group_index;
                        if (group >= 0) {
                            cursor.pending_groups[group / 32] |= 1u << uint(group % 32);
                            if (!remember_tm_group_quantity(source, group, item.order.qty, item.original_qty))
                                return false;
                        }
                        if (!nominate_tm_losing_close(cursor, source, item, c, tick,
                                coin_settings ORGANILLO_PASS)) return false;
                        continue;
                    }
                    item.order.qty = legal_qty;
                }
                if (!store_tm_admitted_close(*side, c, item)) return false;
            }
            if (!kept_reservation) return false;
        }
    }

    // Non-losing ordinary orders do not affect headroom. Advance only the
    // position whose next losing order was selected, until the shared gate
    // has spent its final legal lot.
    while (gate_enabled) {
        const float remaining = replay_loss_headroom(budget);
        if (!(remaining > 0.0f)) break;
        int best_coin = -1, best_side = -1;
        for (int rank = 0; rank < 2; ++rank) {
            if ((rank == 0 ? long_side : short_side) == nullptr) continue;
            for (int c = 0; c < C; ++c) {
                thread const TmOrdinaryRiskCursor& cursor = cursors[rank][c];
                if (!cursor.have_nominee) continue;
                if (best_coin < 0 || replay_close_preferred(
                        cursor.priority, cursors[best_side][best_coin].priority)) {
                    best_coin = c;
                    best_side = rank;
                }
            }
        }
        if (best_coin < 0) break;
        thread TrailingMartingaleMulticoinSideState* side = best_side == 0 ? long_side : short_side;
        thread TmCloseAdmission& source = side->close_admission[best_coin];
        thread TmOrdinaryRiskCursor& cursor = cursors[best_side][best_coin];
        TmFinalizedClose item = cursor.nominee;
        thread const TmCloseGridContext& context = source.context;
        int tick = market_execution_tick_at(market_execution_ticks, k, best_coin, C, context.short_side);
        ReplayCloseProjection projection;
        if (!project_tm_close(context, item.order, coin_settings ORGANILLO_PASS,
                best_coin, tick, projection)) return false;
        float qty;
        if (size_replay_close(item.order.qty, context.market_resize_psize, context.qty_step,
                projection, true, remaining, true, qty)) {
            item.order.qty = qty;
            spend_replay_loss_budget(budget, replay_close_net_pnl(projection, qty));
            if (!store_tm_admitted_close(*side, best_coin, item)) return false;
        }
        int group = item.group_index;
        if (group >= 0) cursor.pending_groups[group / 32] &= ~(1u << uint(group % 32));
        if (replay_loss_headroom(budget) > 0.0f
            && !advance_tm_losing_close(cursor, source, best_coin, tick,
                coin_settings ORGANILLO_PASS)) return false;
    }
    return true;
}
#endif

// Immutable decoded parameters for one directional TM portfolio. A fused
// kernel can load this twice from adjacent parameter rows while sharing only
// the explicit account state.
struct TrailingMartingaleMulticoinSideConfig {
    float unstuck_span0;
    float unstuck_span1;
    float entry_ema_span_0_candles;
    float entry_ema_span_1_candles;
    float log_range_ema_span_1h_candles;
    float log_range_ema_span_candles;
    GpuDecimal decimals[5];
    uint decimal_entry_modifiers, decimal_entry_retracement_modifiers;
    uint decimal_close_modifiers, decimal_close_retracement_modifiers;
    float reentry_qty_multiplier;
    float initial_ema_distance_fraction;
    float initial_qty_fraction;
    float entry_threshold_base;
    float entry_threshold_exposure_ratio_slope;
    float entry_threshold_log_range_1h_slope;
    float entry_threshold_log_range_1m_slope;
    float entry_retracement_base;
    float entry_retracement_exposure_ratio_slope;
    float entry_retracement_log_range_1h_slope;
    float entry_retracement_log_range_1m_slope;
    float close_qty_fraction;
    float close_threshold_base;
    float close_threshold_exposure_ratio_slope;
    float close_threshold_log_range_1h_slope;
    float close_threshold_log_range_1m_slope;
    float close_retracement_base;
    float close_retracement_log_range_1h_slope;
    float close_retracement_log_range_1m_slope;
    AdaptiveTiming adaptive;
    float cooldown_min;
    float twel;
    bool gate_initial;
    bool gate_reentry;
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
    bool wel_enforcer_enabled;
    float wel_enforcer_threshold_ratio;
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

// A finite pin replaces the matching global modifier, including an explicit
// zero. Preserve original-precision nonzero bits separately from public floats.
inline bool tm_static_decimal_distance(uint global_mask, constant float* overrides,
                                      int coin, int group) {
#if PASSIVBOT_COIN_OVERRIDES_ABSENT
    return global_mask == 0;
#else
    uint encoded = uint(overrides[coin * OVERRIDE_COLS + 71 + group]);
    uint present = encoded & 7u, nonzero = encoded >> 3;
    return ((global_mask & ~present) | nonzero) == 0;
#endif
}

inline GpuDecimal tm_decimal_override(constant float* overrides, int coin,
    int column, int operand, GpuDecimal fallback) {
#if PASSIVBOT_COIN_OVERRIDES_ABSENT
    return fallback;
#else
    return isfinite(overrides[coin * OVERRIDE_COLS + column])
        ? load_gpu_decimal(overrides, coin * OVERRIDE_COLS + 51 + operand * 4) : fallback;
#endif
}

struct RecursiveEntryCandidate {
    int ticks;
    int order_type;
    float price;
    float strategy_qty;
    float executable_qty;
    bool market;
};

// Rebuild one recursive grid reentry from an immutable generation snapshot.
// Portfolio TWEL gating is handled by the caller. Immutable rung settings
// can be shared across its admission and fill loops without changing arithmetic.
// Generation-time indicators and policy stay fixed across one recursive ladder.
// Resolve overrides and EMA gate ticks once rather than at every rung.
inline bool tm_has_volatility_slope(float slope_1h, float slope_1m, float alpha_1h, float alpha_1m) {
    return (slope_1h > 0.0f && alpha_1h > 0.0f) || (slope_1m > 0.0f && alpha_1m > 0.0f);
}

inline bool tm_distance_deferred(float base, float distance, float slope_1h, float slope_1m,
                                 float alpha_1h, float alpha_1m, float vol_1h, float vol_1m) {
    const bool pos_1h = slope_1h > 0.0f && alpha_1h > 0.0f;
    const bool pos_1m = slope_1m > 0.0f && alpha_1m > 0.0f;
    return base <= 0.0f && distance <= 0.0f
        && (pos_1h || pos_1m)
        && (!pos_1h || vol_1h <= 0.0f)
        && (!pos_1m || vol_1m <= 0.0f);
}

struct RecursiveEntryContext {
    float initial_qty_fraction;
    float threshold_base;
    float threshold_we;
    float threshold_v1h;
    float threshold_v1m;
    float reentry_qty_multiplier;
    int band_tick;
    bool coin_gate_reentry;
};
inline RecursiveEntryContext recursive_entry_context(
    thread const TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
    constant float* coin_overrides, int coin, bool short_side, float price_step
) {
    float initial_ema_distance_fraction = coin_override_or(
        coin_overrides, coin, 5, config.initial_ema_distance_fraction
    );
    float initial_qty_fraction = coin_override_or(
        coin_overrides, coin, 6, config.initial_qty_fraction
    );
    float threshold_base = coin_override_or(
        coin_overrides, coin, 7, config.entry_threshold_base
    );
    float threshold_we = coin_override_or(
        coin_overrides, coin, 8, config.entry_threshold_exposure_ratio_slope
    );
    float threshold_v1h = coin_override_or(
        coin_overrides, coin, 9, config.entry_threshold_log_range_1h_slope
    );
    float threshold_v1m = coin_override_or(
        coin_overrides, coin, 10, config.entry_threshold_log_range_1m_slope
    );
    float reentry_qty_multiplier = coin_override_or(coin_overrides, coin, 4, config.reentry_qty_multiplier);
    float band = short_side
        ? fmax(side.ema0[coin], fmax(side.ema1[coin], side.ema2[coin]))
        : fmin(side.ema0[coin], fmin(side.ema1[coin], side.ema2[coin]));
    int band_tick = short_side
        ? int(ceil(
            band * (1.0f + initial_ema_distance_fraction) / price_step - 1.0e-6f
        ))
        : int(floor(
            band * (1.0f - initial_ema_distance_fraction) / price_step + 1.0e-6f
        ));
    bool coin_gate_reentry = coin_override_or(
        coin_overrides, coin, GATE_REENTRY_OVERRIDE_COL,
        config.gate_reentry ? 1.0f : 0.0f
    ) > 0.5f;

    RecursiveEntryContext out;
    out.initial_qty_fraction = initial_qty_fraction;
    out.threshold_base = threshold_base;
    out.threshold_we = threshold_we;
    out.threshold_v1h = threshold_v1h;
    out.threshold_v1m = threshold_v1m;
    out.reentry_qty_multiplier = reentry_qty_multiplier;
    out.band_tick = band_tick;
    out.coin_gate_reentry = coin_gate_reentry;
    return out;
}
inline RecursiveEntryCandidate next_recursive_grid_entry(
    thread const TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
    constant float* coin_overrides,
    int coin,
    bool short_side,
    float sim_psize,
    float sim_pprice,
    int sim_pprice_tick,
    float generation_balance,
    float allowed_wel,
    float generation_initial_price,
    int generation_touch_tick,
    float generation_market_price,
    float qty_step,
    float price_step,
    float min_qty,
    float min_cost,
    float c_mult,
    bool market_orders_allowed,
    float market_order_near_touch_fraction,
    thread const RecursiveEntryContext* cached_context = nullptr
) {
    RecursiveEntryCandidate out;
    out.ticks = 0;
    out.order_type = short_side ? 15 : 4;
    out.price = 0.0f;
    out.strategy_qty = 0.0f;
    out.executable_qty = 0.0f;
    out.market = false;
    if (!(sim_psize > 0.0f && sim_pprice > 0.0f
        && generation_balance > 0.0f && allowed_wel > 0.0f)) return out;

    RecursiveEntryContext context = cached_context != nullptr ? *cached_context
        : recursive_entry_context(side, config, coin_overrides, coin, short_side, price_step);
    float initial_qty_fraction = context.initial_qty_fraction;
    float threshold_base = context.threshold_base;
    float threshold_we = context.threshold_we;
    float threshold_v1h = context.threshold_v1h;
    float threshold_v1m = context.threshold_v1m;
    float reentry_qty_multiplier = context.reentry_qty_multiplier;
    int band_tick = context.band_tick;
    bool coin_gate_reentry = context.coin_gate_reentry;
    // Rust's recursive ladder advances the simulated book after each rung.
    // Reprice its initial-quantity floor at that touch while keeping the
    // original raw sizing price when it still controls (including EMA gating).
    float touch_price = float(generation_touch_tick) * price_step;
    float initial_price = short_side
        ? fmax(generation_initial_price, touch_price)
        : fmin(generation_initial_price, touch_price);
    float min_iq = min_entry_qty(
        initial_price, qty_step, min_qty, min_cost, c_mult
    );
    float iq = fmax(min_iq, round_step(
        generation_balance * allowed_wel * initial_qty_fraction
            / fmax(initial_price * c_mult, 1.0e-12f),
        qty_step
    ));
    float iq_effective = sim_psize < iq
        ? fmax(round_step(sim_psize, qty_step), min_iq) : iq;
    float we = sim_psize * sim_pprice * c_mult / generation_balance;
    if (we >= allowed_wel * 0.999f) return out;
    float wer = we / fmax(allowed_wel, 1.0e-12f);
    float threshold = threshold_base + fmax(0.0f,
        side.volatility_1h[coin] * threshold_v1h + side.volatility_1m[coin] * threshold_v1m
            + wer * threshold_we);
    if (tm_distance_deferred(threshold_base, threshold, threshold_v1h, threshold_v1m,
            side.alpha_1h_coin[coin], side.alpha_1m_coin[coin],
            side.volatility_1h[coin], side.volatility_1m[coin])) return out;
    float target = fma(sim_pprice, short_side ? threshold : -threshold, sim_pprice);
    int raw_tick = short_side
        ? int(ceil(target / price_step - 1.0e-6f))
        : int(floor(target / price_step + 1.0e-6f));
    if (tm_static_decimal_distance(config.decimal_entry_modifiers, coin_overrides, coin, 0)
        && threshold_we == 0.0f && threshold_v1h == 0.0f && threshold_v1m == 0.0f) {
        int proven = canonical_gpu_relative_ticks(sim_pprice_tick,
            tm_decimal_override(coin_overrides, coin, 7, 1, config.decimals[1]),
            invalid_gpu_decimal(), !short_side, false, short_side);
        if (proven >= 0) raw_tick = proven;
    }
    bool touch_controls = short_side
        ? generation_touch_tick >= raw_tick
        : generation_touch_tick <= raw_tick;
    int entry_tick = touch_controls ? generation_touch_tick : raw_tick;
    if (coin_gate_reentry) {
        bool band_controls = short_side
            ? band_tick >= entry_tick : band_tick <= entry_tick;
        if (band_controls) entry_tick = band_tick;
    }
    if (entry_tick <= 1) return out;
    float entry_price = float(entry_tick) * price_step;
    float min_rq = min_entry_qty(
        entry_price, qty_step, min_qty, min_cost, c_mult
    );
    float rq = fmax(iq_effective, fmax(min_rq, round_step(
        fmax(
            rounded_gpu_reentry_product(sim_psize, reentry_qty_multiplier, qty_step,
                tm_decimal_override(coin_overrides, coin, 4, 0, config.decimals[0])),
            generation_balance * allowed_wel * initial_qty_fraction
                / fmax(entry_price * c_mult, 1.0e-12f)
        ),
        qty_step
    )));
    float uncropped_rq = rq;
    float we_if = (sim_psize * sim_pprice + rq * entry_price)
        * c_mult / fmax(generation_balance, 1.0e-9f);
    float crop_fraction = (allowed_wel - we)
        / fmax(we_if - we, 1.0e-12f);
    float rq_crop = fmax(
        round_step(rq * crop_fraction, qty_step), min_rq
    );
    if (we_if > allowed_wel * 1.01f && rq_crop < rq) rq = rq_crop;
    float headroom = (
        allowed_wel * generation_balance - sim_psize * sim_pprice * c_mult
    ) / fmax(entry_price * c_mult, 1.0e-12f);
    if ((sim_psize * sim_pprice + rq * entry_price) * c_mult
        / fmax(generation_balance, 1.0e-9f) > allowed_wel * 1.01f) {
        rq = fmin(rq, fmax(floor_step(headroom, qty_step), 0.0f));
    }
    if (rq * (1.0f + 1.0e-6f) < min_rq) return out;

    out.ticks = entry_tick;
    bool cropped = rq < uncropped_rq;
    out.order_type = short_side
        ? (cropped ? 16 : 15) : (cropped ? 5 : 4);
    out.price = entry_price;
    out.strategy_qty = rq;
    out.executable_qty = rq;
    out.market = should_use_ordinary_market_execution(
        entry_tick, !short_side, generation_market_price, price_step,
        market_orders_allowed, market_order_near_touch_fraction
    );
    if (short_side && out.market) {
        out.executable_qty = fmax(
            out.executable_qty,
            min_entry_qty(
                generation_market_price, qty_step, min_qty, min_cost, c_mult
            )
        );
    }
    return out;
}

inline bool recursive_entry_gate_candidate_preferred(
    thread const RecursiveEntryCandidate& candidate,
    int coin,
    float market_price,
    thread const RecursiveEntryCandidate& incumbent,
    int incumbent_coin,
    float incumbent_market_price,
    bool short_side
) {
    if (incumbent_coin < 0) return true;
    float distance = short_side
        ? candidate.price / fmax(market_price, 1.0e-12f) - 1.0f
        : 1.0f - candidate.price / fmax(market_price, 1.0e-12f);
    float incumbent_distance = short_side
        ? incumbent.price / fmax(incumbent_market_price, 1.0e-12f) - 1.0f
        : 1.0f - incumbent.price
            / fmax(incumbent_market_price, 1.0e-12f);
    if (distance != incumbent_distance) return distance < incumbent_distance;
    if (coin != incumbent_coin) return coin > incumbent_coin;
    if (candidate.order_type != incumbent.order_type) {
        return candidate.order_type > incumbent.order_type;
    }
    if (candidate.price != incumbent.price) {
        return candidate.price > incumbent.price;
    }
    return candidate.executable_qty > incumbent.executable_qty;
}

// Exact Rust flattens every per-symbol entry ladder, removes globally farthest
// entries first, and may retain one partial boundary.  Rung zero may be out of
// distance order relative to its recursive suffix, so model it as a singleton
// alongside one monotonic suffix stream per coin.  A closest-first k-way merge
// is the reverse of Rust's deterministic removal order and needs only bounded
// per-coin private state instead of a 500 * MAX_COINS candidate array.
inline void apply_tm_multicoin_recursive_entry_twel_gate(
    thread TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
    constant float* bars,
    constant int* fill_ticks,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    int k,
    int C,
    bool short_side,
    bool market_orders_allowed,
    float market_order_near_touch_fraction
) {
    if (!side.entry_deferred_twel_gate) return;

    RecursiveEntryContext entry_contexts[MAX_COINS];
    RecursiveEntryCandidate first[MAX_COINS];
    RecursiveEntryCandidate suffix[MAX_COINS];
    float sim_psize[MAX_COINS];
    float sim_pprice[MAX_COINS];
    int sim_pprice_tick[MAX_COINS];
    int sim_touch_tick[MAX_COINS];
    int previous_tick[MAX_COINS];
    int suffix_rank[MAX_COINS];
    bool first_pending[MAX_COINS];
    bool suffix_valid[MAX_COINS];
    float generation_balance = 0.0f;
    float current_cost = 0.0f;

    for (int c = 0; c < C; ++c) {
        int coin_offset = c * COIN_COLS;
        float c_mult = coin_settings[coin_offset + 4];
        current_cost += side.psize[c] * side.pprice[c] * c_mult;
        if (!(generation_balance > 0.0f)
            && side.entry_gen_balance[c] > 0.0f) {
            generation_balance = side.entry_gen_balance[c];
        }
        first[c].ticks = side.entry_tick[c];
        first[c].order_type = side.entry_order_type[c];
        first[c].price = float(side.entry_tick[c])
            * coin_settings[coin_offset + 1];
        first[c].strategy_qty = side.entry_strategy_qty[c];
        first[c].executable_qty = side.entry_qty[c];
        first[c].market = side.entry_market[c];
        first_pending[c] = first[c].ticks > 1
            && first[c].strategy_qty > 0.0f
            && first[c].executable_qty > 0.0f;
        side.entry_qty[c] = 0.0f;
        side.entry_gate_suffix_keep_count[c] = 0;
        side.entry_gate_suffix_partial_rank[c] = -1;
        side.entry_gate_suffix_partial_qty[c] = 0.0f;
        suffix_valid[c] = false;
        suffix_rank[c] = 0;
        sim_psize[c] = side.entry_gen_psize[c];
        sim_pprice[c] = side.entry_gen_pprice[c];
        sim_pprice_tick[c] = side.entry_gen_pprice_tick[c];
        sim_touch_tick[c] = side.entry_gen_touch_tick[c];
        previous_tick[c] = first[c].ticks;
        if (!first_pending[c] || !side.entry_recursive_mode[c]) {
            continue;
        }
        // Exact Rust retains the already generated next entry in the global
        // TWEL gate, but NextCandle.tradable=false prevents recursively
        // expanding its market-fill suffix outside this coin's valid window.
        const int first_valid = int(coin_settings[coin_offset + 6]);
        const int last_valid = int(coin_settings[coin_offset + 7]);
        if (k < first_valid || k > last_valid) continue;
        const int bar_offset = (k * C + c) * 4;
        if (!finite_positive(bars[bar_offset + 0])
            || !finite_positive(bars[bar_offset + 1])
            || !finite_positive(bars[bar_offset + 2])) continue;
        int tick_offset = (k * C + c) * 2;
        bool first_passive_reachable = short_side
            ? first[c].ticks <= fill_ticks[tick_offset + 0]
            : first[c].ticks > fill_ticks[tick_offset + 1];
        float cooldown = side.effective_cooldown[c];
        if (!first_passive_reachable || cooldown != 0.0f) continue;

        float new_psize = round_step(
            sim_psize[c] + first[c].strategy_qty,
            coin_settings[coin_offset + 0]
        );
        sim_pprice[c] = sim_psize[c] <= 0.0f
            ? first[c].price
            : sim_pprice[c] * (
                sim_psize[c] / fmax(new_psize, 1.0e-12f)
            ) + first[c].price * (
                first[c].strategy_qty / fmax(new_psize, 1.0e-12f)
            );
        sim_pprice_tick[c] = sim_psize[c] <= 0.0f ? first[c].ticks : -1;
        sim_psize[c] = new_psize;
        sim_touch_tick[c] = short_side
            ? max(sim_touch_tick[c], first[c].ticks)
            : min(sim_touch_tick[c], first[c].ticks);
        entry_contexts[c] = recursive_entry_context(side, config, coin_overrides, c, short_side, coin_settings[coin_offset + 1]);
        suffix[c] = next_recursive_grid_entry(
            side, config, coin_overrides, c, short_side,
            sim_psize[c], sim_pprice[c], sim_pprice_tick[c], side.entry_gen_balance[c],
            side.entry_gen_allowed_wel[c], side.entry_gen_initial_price[c],
            sim_touch_tick[c], side.entry_gen_market_price[c],
            coin_settings[coin_offset + 0],
            coin_settings[coin_offset + 1],
            coin_settings[coin_offset + 2],
            coin_settings[coin_offset + 3], c_mult, market_orders_allowed,
            market_order_near_touch_fraction,
            &entry_contexts[c]
        );
        suffix_valid[c] = suffix[c].ticks > 1
            && suffix[c].ticks != previous_tick[c]
            && suffix[c].strategy_qty > 0.0f
            && suffix[c].executable_qty > 0.0f;
    }

    float gated_twel = config.twel;
    if (isfinite(config.twel_threshold) && config.twel_threshold > 0.0f) {
        gated_twel = fmin(gated_twel, gated_twel * config.twel_threshold);
    }
    float strict_cap = fmax(gated_twel - 1.0e-7f, 0.0f);
    float cap_cost = strict_cap * generation_balance;
    if (!(generation_balance > 0.0f && cap_cost > current_cost)) return;
    float retained_cost = current_cost;

    for (int selection_rank = 0;
         selection_rank < MAX_COINS * 500;
         ++selection_rank) {
        int best_coin = -1;
        int best_kind = -1;
        RecursiveEntryCandidate best;
        best.ticks = 0;
        best.order_type = 0;
        best.price = 0.0f;
        best.strategy_qty = 0.0f;
        best.executable_qty = 0.0f;
        best.market = false;
        for (int c = 0; c < C; ++c) {
            float market_price = side.entry_gen_market_price[c];
            if (first_pending[c]
                && recursive_entry_gate_candidate_preferred(
                    first[c], c, market_price, best, best_coin,
                    best_coin >= 0
                        ? side.entry_gen_market_price[best_coin] : 0.0f,
                    short_side
                )) {
                best = first[c];
                best_coin = c;
                best_kind = 0;
            }
            if (suffix_valid[c]
                && recursive_entry_gate_candidate_preferred(
                    suffix[c], c, market_price, best, best_coin,
                    best_coin >= 0
                        ? side.entry_gen_market_price[best_coin] : 0.0f,
                    short_side
                )) {
                best = suffix[c];
                best_coin = c;
                best_kind = 1;
            }
        }
        if (best_coin < 0) break;

        int coin_offset = best_coin * COIN_COLS;
        float qty_step = coin_settings[coin_offset + 0];
        float min_qty = coin_settings[coin_offset + 2];
        float min_cost = coin_settings[coin_offset + 3];
        float c_mult = coin_settings[coin_offset + 4];
        float gate_price = best.market
            ? side.entry_gen_market_price[best_coin] : best.price;
        float full_cost = best.executable_qty * gate_price * c_mult;
        bool keep_full = retained_cost + full_cost < cap_cost;
        float kept_qty = best.executable_qty;
        bool boundary = !keep_full;
        if (boundary) {
            float room_cost = fmax(cap_cost - retained_cost, 0.0f);
            kept_qty = floor_step(
                room_cost / fmax(gate_price * c_mult, 1.0e-12f),
                qty_step
            );
            kept_qty = strict_cap_quantity(
                kept_qty, qty_step, retained_cost, cap_cost, gate_price, c_mult
            );
            float executable_min = min_entry_qty(
                gate_price, qty_step, min_qty, min_cost, c_mult
            );
            if (kept_qty * (1.0f + 1.0e-6f) < executable_min) {
                kept_qty = 0.0f;
            }
        }

        if (best_kind == 0) {
            side.entry_qty[best_coin] = kept_qty;
            first_pending[best_coin] = false;
        } else if (kept_qty > 0.0f) {
            int kept_rank = side.entry_gate_suffix_keep_count[best_coin];
            if (boundary) {
                side.entry_gate_suffix_partial_rank[best_coin] = kept_rank;
                side.entry_gate_suffix_partial_qty[best_coin] = kept_qty;
            }
            side.entry_gate_suffix_keep_count[best_coin] = kept_rank + 1;
        }
        if (kept_qty > 0.0f) {
            retained_cost += kept_qty * gate_price * c_mult;
        }
        if (boundary) break;
        if (best_kind == 0) continue;

        float new_psize = round_step(
            sim_psize[best_coin] + best.strategy_qty, qty_step
        );
        sim_pprice[best_coin] = sim_psize[best_coin] <= 0.0f
            ? best.price
            : sim_pprice[best_coin] * (
                sim_psize[best_coin] / fmax(new_psize, 1.0e-12f)
            ) + best.price * (
                best.strategy_qty / fmax(new_psize, 1.0e-12f)
            );
        sim_pprice_tick[best_coin] = sim_psize[best_coin] <= 0.0f ? best.ticks : -1;
        sim_psize[best_coin] = new_psize;
        sim_touch_tick[best_coin] = short_side
            ? max(sim_touch_tick[best_coin], best.ticks)
            : min(sim_touch_tick[best_coin], best.ticks);
        previous_tick[best_coin] = best.ticks;
        ++suffix_rank[best_coin];
        if (suffix_rank[best_coin] >= 499) {
            suffix_valid[best_coin] = false;
            continue;
        }
        suffix[best_coin] = next_recursive_grid_entry(
            side, config, coin_overrides, best_coin, short_side,
            sim_psize[best_coin], sim_pprice[best_coin], sim_pprice_tick[best_coin],
            side.entry_gen_balance[best_coin],
            side.entry_gen_allowed_wel[best_coin],
            side.entry_gen_initial_price[best_coin],
            sim_touch_tick[best_coin],
            side.entry_gen_market_price[best_coin],
            qty_step, coin_settings[coin_offset + 1], min_qty, min_cost,
            c_mult, market_orders_allowed, market_order_near_touch_fraction,
            &entry_contexts[best_coin]
        );
        suffix_valid[best_coin] = suffix[best_coin].ticks > 1
            && suffix[best_coin].ticks != previous_tick[best_coin]
            && suffix[best_coin].strategy_qty > 0.0f
            && suffix[best_coin].executable_qty > 0.0f;
    }
}

// Shared fill accounting is separate from strategy-side state so a fused
// long+short kernel can apply both directional fill passes to one account and
// one chronology without reconstructing totals from directional summaries.
struct TrailingMartingaleMulticoinFillState {

    float fill_count;
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
    int hsl_fill_sequence;
#endif
    float fill_count_entry;
    float fill_count_long;

};

inline TrailingMartingaleMulticoinFillState
init_trailing_martingale_multicoin_fill_state() {
    TrailingMartingaleMulticoinFillState fills;

    fills.fill_count = 0.0f;
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
    fills.hsl_fill_sequence = 0;
#endif
    fills.fill_count_entry = 0.0f;
    fills.fill_count_long = 0.0f;

    return fills;
}

inline void record_tm_multicoin_volume(
    thread TrailingMartingaleMulticoinFillState& fills, thread JointPortfolioAccount& account,
    thread TrailingMartingaleMulticoinSideState& side, int coin, int step,
    float qty, float price, float balance, float c_mult
) {
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    core_record_notional(account.core, fabs(qty) * price * c_mult);
    account.core.fill_mark_price[coin] = price;
    account.core.fill_mark_step[coin] = float(step);
#endif
}


inline void record_tm_multicoin_close_fill(
    thread TrailingMartingaleMulticoinSideState& side,
    thread JointPortfolioAccount& account,
    thread TrailingMartingaleMulticoinFillState& fills,
    device float* coin_fill_counts,
    int candidate_index,
    int coin_count,
    int coin,
    int k,
    float gross_pnl,
    ReplayCashflow net_pnl,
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
    bool at_bar_close = false,
    constant float* settings = nullptr,
    int passive_tick = -1
) {
#if PASSIVBOT_TM_PRECISE_TWEL
    net_pnl = tm_exposure_fill(side.exposure, settings, coin_count, coin,
        passive_tick, qty, actual_size_after, false, short_side, float(net_pnl));
#endif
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
#if PASSIVBOT_HSL_COIN_SCOPES
    side.coin_realized_pnl[coin] += net_pnl;
#endif
#if !PASSIVBOT_HSL_DISABLED
    hsl_after_fill(side.hsl, account.balance, net_pnl, actual_size_after,
        position_price, fill_price, event_minute, coin);
#endif
    if (collect_coin_fill_counts) {
        coin_fill_counts[candidate_index * coin_count + coin] += 1.0f;
    }

#if !PASSIVBOT_HSL_DISABLED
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

inline void record_tm_multicoin_entry_fill(
    thread TrailingMartingaleMulticoinSideState& side,
    thread JointPortfolioAccount& account,
    thread TrailingMartingaleMulticoinFillState& fills,
    device float* coin_fill_counts,
    int candidate_index,
    int coin_count,
    int coin,
    int k,
    ReplayCashflow fee,
    float fill_price,
    bool short_side,
    bool collect_coin_fill_counts,
    constant float* settings = nullptr,
    int passive_tick = -1,
    float qty = 0.0f
) {
#if PASSIVBOT_TM_PRECISE_TWEL
    float size_after = settings == nullptr ? 0.0f
        : round_step(side.psize[coin] + qty, settings[coin * COIN_COLS]);
    fee = -tm_exposure_fill(side.exposure, settings, coin_count, coin,
        passive_tick, qty, size_after, true, short_side, -float(fee));
#endif
#if !PASSIVBOT_HSL_DISABLED
    hsl_before_fill(side.hsl, account.balance, fill_price, k, coin);
#endif
    record_realized_net(
        -fee, account,
        fills.fill_count,
        fills.fill_count_entry, fills.fill_count_long,
        float(k), true, !short_side
    );
#if PASSIVBOT_HSL_COIN_SCOPES
    side.coin_realized_pnl[coin] -= fee;
#endif
    if (collect_coin_fill_counts) {
        coin_fill_counts[candidate_index * coin_count + coin] += 1.0f;
    }
}

inline void finalize_tm_multicoin_close_position(
    thread TrailingMartingaleMulticoinSideState& side,
    thread TrailingMartingaleMulticoinFillState& fills,
    int coin,
    int k
) {
    if (side.psize[coin] <= 0.0f) {
        side.pprice[coin] = 0.0f;
        side.pprice_tick[coin] = -1;
        side.position_open_k[coin] = -1.0f;
    }
    side.close_qty[coin] = 0.0f;
    side.secondary_close_qty[coin] = 0.0f;
    side.close_market[coin] = false;
    side.secondary_close_market[coin] = false;
    side.close_reconstruct_after_reducer[coin] = false;
    side.close_recursive_mode[coin] = false;
    side.close_grid_prefix_qty[coin] = 0.0f;
    side.close_grid_prefix_tick[coin] = 0;
    side.close_is_exposure_reducer[coin] = false;
    side.close_is_unstuck_reducer[coin] = false;
    side.close_is_hsl_panic[coin] = false;
    side.close_hsl_origin[coin] = 0u;
    side.filled_coin[coin] = true;
}

inline void apply_tm_multicoin_entry_position(
    thread TrailingMartingaleMulticoinSideState& side,
    thread TrailingMartingaleMulticoinFillState& fills,
    thread JointPortfolioAccount& account,
    int coin,
    int k,
    float qty,
    float fill_price,
    float qty_step,
    float c_mult,
    float balance,
    float fee,
    bool short_side,
    int passive_tick
) {
    bool was_flat = side.psize[coin] <= 0.0f;
    float new_size = round_step(side.psize[coin] + qty, qty_step);
    float new_price = was_flat ? fill_price
        : side.pprice[coin]
            * (side.psize[coin] / fmax(new_size, 1.0e-12f))
            + fill_price * (qty / fmax(new_size, 1.0e-12f));
    if (was_flat) side.position_open_k[coin] = float(k);
    side.psize[coin] = new_size;
    side.pprice[coin] = new_price;
    side.pprice_tick[coin] = was_flat ? passive_tick : -1;
#if !PASSIVBOT_HSL_DISABLED
    hsl_after_fill(side.hsl, balance, -fee, new_size, new_price, fill_price, k, coin);
#endif
#if PASSIVBOT_HSL_FACTS_ENABLED > 0
    HslPairFact fact;
    fact.delta = short_side ? -qty : qty;
    fact.price = fill_price;
    fact.realized = 0.0f;
    fact.fee = -fee;
    hsl_pair_ring_capture(side.coin_hsl[coin].facts, fact, k,
        fills.hsl_fill_sequence++, short_side ? -new_size : new_size, new_price, short_side);
#endif
    side.last_increase_k[coin] = float(k);
    record_tm_multicoin_volume(fills, account, side, coin, k, qty, fill_price, balance, c_mult);
    side.entry_qty[coin] = 0.0f;
    side.entry_market[coin] = false;
    side.filled_coin[coin] = true;
}

inline void update_tm_multicoin_position_fill_timestamp(
    thread TrailingMartingaleMulticoinSideState& side,
    thread TrailingMartingaleMulticoinFillState& fills,
    int coin,
    int k
) {
    side.position_last_fill_k[coin] =
        side.psize[coin] > 0.0f ? float(k) : -1.0f;
}

inline void clear_tm_multicoin_coin_orders(
    thread TrailingMartingaleMulticoinSideState& side,
    int coin
) {
    side.entry_qty[coin] = 0.0f;
    side.entry_strategy_qty[coin] = 0.0f;
    side.entry_gen_balance[coin] = 0.0f;
    side.entry_gen_allowed_wel[coin] = 0.0f;
    side.entry_gen_market_price[coin] = 0.0f;
    side.entry_gen_psize[coin] = 0.0f;
    side.entry_gen_pprice[coin] = 0.0f;
    side.entry_gen_pprice_tick[coin] = -1;
    side.entry_gate_suffix_partial_qty[coin] = 0.0f;
    side.entry_gate_suffix_keep_count[coin] = 0;
    side.entry_gate_suffix_partial_rank[coin] = -1;
    side.entry_tick[coin] = 0;
    side.entry_gen_initial_price[coin] = 0;
    side.entry_gen_touch_tick[coin] = 0;
    side.entry_order_type[coin] = 0;
    side.entry_recursive_mode[coin] = false;
    side.entry_market[coin] = false;
    side.close_qty[coin] = 0.0f;
    side.secondary_close_qty[coin] = 0.0f;
    side.twel_close_qty[coin] = 0.0f;
    side.close_gen_balance[coin] = 0.0f;
    side.close_gen_allowed_wel[coin] = 0.0f;
    side.close_gen_market_price[coin] = 0.0f;
    side.close_grid_gen_psize[coin] = 0.0f;
    side.close_grid_prefix_qty[coin] = 0.0f;
    side.close_tick[coin] = 0;
    side.secondary_close_tick[coin] = 0;
    side.twel_close_tick[coin] = 0;
    side.close_grid_max_rungs[coin] = 500;
    side.close_grid_prefix_tick[coin] = 0;
    side.close_reconstruct_after_reducer[coin] = false;
    side.close_recursive_mode[coin] = false;
    side.close_market[coin] = false;
    side.secondary_close_market[coin] = false;
    side.close_is_exposure_reducer[coin] = false;
    side.close_is_unstuck_reducer[coin] = false;
    side.close_is_hsl_panic[coin] = false;
    side.close_hsl_origin[coin] = 0u;
}

inline bool force_close_tm_multicoin_delisted_position(
    constant int* market_execution_ticks,
    thread TrailingMartingaleMulticoinSideState& side,
    thread JointPortfolioAccount& account,
    thread TrailingMartingaleMulticoinFillState& fills,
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
    record_tm_multicoin_close_fill(
        side, account, fills, coin_fill_counts,
        candidate_index, coin_count, coin, k, pnl, net_pnl,
        close_qty, close_price, close_qty * close_price * c_mult * taker_fee_fraction,
        0.0f, position_price, short_side,
        true, collect_coin_fill_counts,
        opposite_hsl, opposite_has_position, true
    );
    side.psize[coin] = 0.0f;
    record_tm_multicoin_volume(fills, account, side, coin, k + 1, close_qty, close_price, account.balance, c_mult);
    finalize_tm_multicoin_close_position(side, fills, coin, k);
    update_tm_multicoin_position_fill_timestamp(side, fills, coin, k);
    return true;
}

inline bool force_close_tm_multicoin_delisted_one_side(
    constant int* market_execution_ticks,
    thread TrailingMartingaleMulticoinSideState& side,
    thread JointPortfolioAccount& account,
    thread TrailingMartingaleMulticoinFillState& fills,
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
        const bool closed = force_close_tm_multicoin_delisted_position(
            market_execution_ticks,
            side, account, fills, bars, coin_settings ORGANILLO_PASS, coin_fill_counts,
            candidate_index, k, coin_count, c, short_side,
            collect_coin_fill_counts, market_order_slippage_fraction
        );
        if (closed) clear_tm_multicoin_coin_orders(side, c);
        any_close = any_close || closed;
    }
    return any_close;
}

inline bool force_close_tm_multicoin_delisted_fused(
    constant int* market_execution_ticks,
    thread TrailingMartingaleMulticoinSideState& long_side,
    thread TrailingMartingaleMulticoinSideState& short_side,
    thread JointPortfolioAccount& account,
    thread TrailingMartingaleMulticoinFillState& fills,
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
        const bool long_closed = force_close_tm_multicoin_delisted_position(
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
        const bool short_closed = force_close_tm_multicoin_delisted_position(
            market_execution_ticks,
            short_side, account, fills, bars, coin_settings ORGANILLO_PASS, coin_fill_counts,
            candidate_index, k, coin_count, c, true,
            collect_coin_fill_counts, market_order_slippage_fraction,
            &long_side.hsl, long_has_position
        );
        if (long_closed || short_closed) {
            clear_tm_multicoin_coin_orders(long_side, c);
            clear_tm_multicoin_coin_orders(short_side, c);
        }
        any_close = any_close || long_closed || short_closed;
    }
    return any_close;
}

inline bool process_tm_multicoin_side_fills(
    constant int* market_execution_ticks,
    thread TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
    thread JointPortfolioAccount& account,
    thread TrailingMartingaleMulticoinFillState& fills,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant int* touch_nearest_ticks,
    constant int* touch_min_qty_bits,
    constant int* touch_min_qty_relation,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    device float* coin_fill_counts,
    int b,
    int k,
    int C,
    bool short_side,
    bool alive,
    bool collect_coin_fill_counts,
    bool close_admission_enabled,
    bool market_orders_allowed,
    float market_order_slippage_fraction,
    float market_order_near_touch_fraction,
    bool hsl_panic_market,
    thread HslState* opposite_hsl = nullptr,
    bool opposite_has_position = false
) {
    const bool coin_hsl_mode = PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode;
    const float close_qty_fraction = config.close_qty_fraction;
    const float close_threshold_base = config.close_threshold_base;
    const float close_threshold_exposure_ratio_slope = config.close_threshold_exposure_ratio_slope;
    const float close_threshold_log_range_1h_slope = config.close_threshold_log_range_1h_slope;
    const float close_threshold_log_range_1m_slope = config.close_threshold_log_range_1m_slope;
    thread float* volatility_1m = side.volatility_1m;
    thread float* volatility_1h = side.volatility_1h;
    thread float* psize = side.psize;
    thread float* pprice = side.pprice;
    thread float* entry_qty = side.entry_qty;
    thread float* entry_strategy_qty = side.entry_strategy_qty;
    thread float* entry_gen_balance = side.entry_gen_balance;
    thread float* entry_gen_allowed_wel = side.entry_gen_allowed_wel;
    thread float* entry_gen_market_price = side.entry_gen_market_price;
    thread float* entry_gen_psize = side.entry_gen_psize;
    thread float* entry_gen_pprice = side.entry_gen_pprice;
    thread float* close_qty = side.close_qty;
    thread float* secondary_close_qty = side.secondary_close_qty;
    thread float* close_gen_balance = side.close_gen_balance;
    thread float* close_gen_allowed_wel = side.close_gen_allowed_wel;
    thread float* close_gen_market_price = side.close_gen_market_price;
    thread float* close_grid_gen_psize = side.close_grid_gen_psize;
    thread float* close_grid_prefix_qty = side.close_grid_prefix_qty;
    thread int* entry_tick = side.entry_tick;
    thread float* entry_gen_initial_price = side.entry_gen_initial_price;
    thread int* entry_gen_touch_tick = side.entry_gen_touch_tick;
    thread int* close_tick = side.close_tick;
    thread int* secondary_close_tick = side.secondary_close_tick;
    thread int* close_grid_max_rungs = side.close_grid_max_rungs;
    thread int* close_grid_prefix_tick = side.close_grid_prefix_tick;
    thread bool* close_reconstruct_after_reducer =
        side.close_reconstruct_after_reducer;
    thread bool* close_recursive_mode =
        side.close_recursive_mode;
    thread bool* filled_coin = side.filled_coin;
    thread bool* entry_recursive_mode =
        side.entry_recursive_mode;
    thread bool* entry_market = side.entry_market;
    thread bool* close_market = side.close_market;
    thread bool* secondary_close_market = side.secondary_close_market;
    thread bool* close_is_exposure_reducer =
        side.close_is_exposure_reducer;
    thread bool* close_is_unstuck_reducer =
        side.close_is_unstuck_reducer;
    thread bool* close_is_hsl_panic = side.close_is_hsl_panic;
    thread float& balance = account.balance;
    bool any_fill = false;
    for (int c = 0; c < C; ++c) filled_coin[c] = false;
    apply_tm_multicoin_recursive_entry_twel_gate(
        side, config, bars, fill_ticks, coin_settings ORGANILLO_PASS, coin_overrides,
        k, C, short_side, market_orders_allowed,
        market_order_near_touch_fraction
    );
    for (int c = 0; c < C; ++c) {
        const int coin_offset = c * COIN_COLS;
        const int bar_offset = (k * C + c) * 4;
        const int tick_offset = (k * C + c) * 2;
        const float high = bars[bar_offset + 0];
        const float low = bars[bar_offset + 1];
        const float close = bars[bar_offset + 2];
        const int first_valid = int(coin_settings[coin_offset + 6]);
        const int last_valid = int(coin_settings[coin_offset + 7]);
        const bool valid = k >= first_valid && k <= last_valid
            && finite_positive(high) && finite_positive(low) && finite_positive(close);
        if (!valid || !alive) continue;
        const float qty_step = coin_settings[coin_offset + 0];
        const float price_step = coin_settings[coin_offset + 1];
        const float min_qty = coin_settings[coin_offset + 2];
        const float min_cost = coin_settings[coin_offset + 3];
        const float c_mult = coin_settings[coin_offset + 4];
        const float maker_fee_fraction = coin_settings[coin_offset + 5];
        const float taker_fee_fraction = coin_settings[coin_offset + 11];

        bool close_ready = close_qty[c] > 0.0f && psize[c] > 0.0f;
#if PASSIVBOT_HSL_DISABLED
        const bool primary_market_panic = false;
#else
        bool coin_hsl_panic_market = coin_hsl_mode
            ? coin_override_or(
                coin_overrides, c, HSL_OVERRIDE_START + 5,
                hsl_panic_market ? 1.0f : 0.0f
            ) > 0.5f
            : hsl_panic_market;
        bool primary_market_panic = close_is_hsl_panic[c]
            && coin_hsl_panic_market;
#endif
        bool primary_market = primary_market_panic || close_market[c];
        bool filled_close = close_ready
            && (primary_market || (short_side
                ? close_tick[c] > fill_ticks[tick_offset + 1]
                : close_tick[c] <= fill_ticks[tick_offset + 0]));
        bool filled_secondary_close = secondary_close_qty[c] > 0.0f
            && psize[c] > 0.0f
            && (secondary_close_market[c] || (short_side
                ? secondary_close_tick[c] > fill_ticks[tick_offset + 1]
                : secondary_close_tick[c] <= fill_ticks[tick_offset + 0]));
#if PASSIVBOT_TM_CLOSE_ADMISSION
        const bool have_admission = close_admission_enabled && side.close_admission[c].valid;
        bool recursive_expand = have_admission
            ? side.close_admission[c].expanded
            : psize[c] > 0.0f
#else
        const bool have_admission = false;
        bool recursive_expand = psize[c] > 0.0f
#endif
            && close_recursive_mode[c]
            && !close_is_hsl_panic[c]
            && recursive_grid_close_would_expand(
                short_side,
                close_grid_gen_psize[c],
                pprice[c],
                close_gen_balance[c],
                close_gen_allowed_wel[c],
                touch_ticks[((k - 1) * C + c) * 2 + 0],
                touch_ticks[((k - 1) * C + c) * 2 + 1],
                touch_nearest_ticks[(k - 1) * C + c],
                as_type<float>(touch_min_qty_bits[(k - 1) * C + c]),
                touch_min_qty_relation[(k - 1) * C + c],
                coin_override_or(coin_overrides, c, 15, close_qty_fraction),
                coin_override_or(
                    coin_overrides, c, 16, close_threshold_base
                ),
                coin_override_or(coin_overrides, c, 17, close_threshold_exposure_ratio_slope),
                coin_override_or(
                    coin_overrides, c, 18, close_threshold_log_range_1h_slope
                ),
                coin_override_or(
                    coin_overrides, c, 19, close_threshold_log_range_1m_slope
                ),
                volatility_1h[c],
                volatility_1m[c],
                qty_step,
                price_step,
                min_qty,
                min_cost,
                c_mult,
                close_grid_max_rungs[c],
                fill_ticks[tick_offset + 0],
                fill_ticks[tick_offset + 1],
                side.close_grid_proven_target_tick[c]
            );
        bool rebuild_grid = psize[c] > 0.0f
            && close_reconstruct_after_reducer[c]
            && (!close_recursive_mode[c] || recursive_expand)
            && !close_is_hsl_panic[c];
        if (recursive_expand && !close_is_exposure_reducer[c]) {
            filled_close = false;
        }
        if (filled_close || filled_secondary_close || rebuild_grid) {
            float fill_price = primary_market
                ? ordinary_market_fill_price(
                    market_execution_tick_at(market_execution_ticks, k, c, C, short_side), price_step
                )
                : float(close_tick[c]) * price_step;
            float reducer_qty = rebuild_grid
                    && close_recursive_mode[c]
                    && !close_is_exposure_reducer[c]
                ? 0.0f
                : fmin(round_step(close_qty[c], qty_step), psize[c]);
            float grid_gen_psize = close_grid_gen_psize[c];
            int gen_tick_offset = 0;
            float coin_close_qty_fraction = 0.0f;
            float coin_close_threshold_base = 0.0f;
            float coin_close_threshold_we = 0.0f;
            float coin_close_threshold_v1h = 0.0f;
            float coin_close_threshold_v1m = 0.0f;
            CloseGroup group;
            TmCloseGridContext grid_context;
            int group_count = 0;
            bool reverse = false;
            bool reducer_executed = false;
            bool executed_close = false;

            if (rebuild_grid && grid_gen_psize > 0.0f) {
                gen_tick_offset = ((k - 1) * C + c) * 2;
                coin_close_qty_fraction = coin_override_or(
                    coin_overrides, c, 15, close_qty_fraction
                );
                coin_close_threshold_base = coin_override_or(
                    coin_overrides, c, 16, close_threshold_base
                );
                coin_close_threshold_we = coin_override_or(
                    coin_overrides, c, 17, close_threshold_exposure_ratio_slope
                );
                coin_close_threshold_v1h = coin_override_or(
                    coin_overrides, c, 18, close_threshold_log_range_1h_slope
                );
                coin_close_threshold_v1m = coin_override_or(
                    coin_overrides, c, 19, close_threshold_log_range_1m_slope
                );
                grid_context =
#if PASSIVBOT_TM_CLOSE_ADMISSION
                    have_admission ? side.close_admission[c].context :
#endif
                    TmCloseGridContext{
                    short_side,
                    grid_gen_psize,
                    pprice[c],
                    close_gen_balance[c],
                    close_gen_allowed_wel[c],
                    touch_ticks[gen_tick_offset + 0],
                    touch_ticks[gen_tick_offset + 1],
                    touch_nearest_ticks[(k - 1) * C + c],
                    as_type<float>(touch_min_qty_bits[(k - 1) * C + c]),
                    touch_min_qty_relation[(k - 1) * C + c],
                    coin_close_qty_fraction,
                    coin_close_threshold_base,
                    coin_close_threshold_we,
                    coin_close_threshold_v1h,
                    coin_close_threshold_v1m,
                    volatility_1h[c],
                    volatility_1m[c],
                    qty_step,
                    price_step,
                    min_qty,
                    min_cost,
                    c_mult,
                    close_grid_prefix_tick[c],
                    close_grid_prefix_qty[c],
                    close_grid_max_rungs[c],
                    close_gen_market_price[c],
                    market_orders_allowed,
                    market_order_near_touch_fraction,
                    grid_gen_psize, side.close_grid_proven_target_tick[c]
                };
                group_count = recursive_grid_close_groups_after_reducer(grid_context, -1, group);
                reverse = coin_close_threshold_we > 0.0f;
            }

            float ordinary_budget = fmax(
                round_step(psize[c] - reducer_qty, qty_step), 0.0f
            );
            float remaining_budget = ordinary_budget;
            float kept_ordinary = 0.0f;
            // A market reducer was sized and admitted against the executable
            // touch captured when the order was generated.  Keep that same
            // minimum for recursive-ladder dust allocation; the next
            // candle's slipped fill price may change realized PnL, but must
            // not rewrite an already emitted quantity.
            float reducer_allocation_price = primary_market
                    && close_is_exposure_reducer[c]
                ? close_gen_market_price[c] : fill_price;
            float minimum_any = min_entry_qty(
                reducer_allocation_price,
                qty_step, min_qty, min_cost, c_mult
            );
            int last_kept_rank = -1;
            bool all_groups_below_min = close_recursive_mode[c]
                && group_count > 0;
            int collapse_ordinary_rank = -1;
            float dust_remainder = 0.0f;
            if (!have_admission) {
                for (int trim_rank = 0; trim_rank < group_count; ++trim_rank) {
                    int wanted = reverse
                        ? group_count - trim_rank - 1 : trim_rank;
                    recursive_grid_close_groups_after_reducer(grid_context, wanted, group, false);
                    float trimmed_qty = fmin(group.qty, remaining_budget);
                    float group_min = min_entry_qty(
                        group.market ? close_gen_market_price[c] : group.price,
                        qty_step, min_qty, min_cost, c_mult
                    );
                    all_groups_below_min = all_groups_below_min
                        && psize[c] * (1.0f + 1.0e-6f) < group_min;
                    bool partial_trim = trimmed_qty * (1.0f + 1.0e-6f)
                        < group.qty;
                    if (trimmed_qty * (1.0f + 1.0e-6f) < group_min) {
                        trimmed_qty = 0.0f;
                        if (partial_trim) remaining_budget = 0.0f;
                    }
                    if (trimmed_qty > 0.0f) {
                        kept_ordinary += trimmed_qty;
                        remaining_budget = fmax(
                            round_step(
                                remaining_budget - trimmed_qty, qty_step
                            ),
                            0.0f
                        );
                        minimum_any = fmin(minimum_any, group_min);
                        last_kept_rank = trim_rank;
                    }
                }
                if (all_groups_below_min && reducer_qty <= 0.0f) {
                    // Rust preserves one closest-to-fill close at the full
                    // remaining position when every recursive group is below
                    // the executable minimum. This includes market-promoted
                    // groups whose resize already retained that exception.
                    collapse_ordinary_rank = 0;
                    kept_ordinary = psize[c];
                    last_kept_rank = 0;
                }
                dust_remainder = fmax(
                    round_step(
                        psize[c] - reducer_qty - kept_ordinary, qty_step
                    ),
                    0.0f
                );
                if (dust_remainder > 0.0f && dust_remainder < minimum_any
                    && last_kept_rank < 0) {
                    reducer_qty = fmin(
                        psize[c],
                        round_step(reducer_qty + dust_remainder, qty_step)
                    );
                    dust_remainder = 0.0f;
                }

            }

            remaining_budget = ordinary_budget;
            for (int rank = 0; rank < group_count; ++rank) {
                int wanted = reverse ? group_count - rank - 1 : rank;
                recursive_grid_close_groups_after_reducer(grid_context, wanted, group, false);
                if (group.qty <= 0.0f) break;
                float group_min = min_entry_qty(
                    group.market ? close_gen_market_price[c] : group.price,
                    qty_step, min_qty, min_cost, c_mult
                );
                float trimmed_group_qty = 0.0f;
#if PASSIVBOT_TM_CLOSE_ADMISSION
                if (have_admission) {
                    thread const TmCloseAdmission& source = side.close_admission[c];
                    bool admitted = (source.admitted_groups[wanted / 32]
                        & (1u << uint(wanted % 32))) != 0u;
                    if (admitted) {
                        trimmed_group_qty = group.qty;
                        for (int adjustment = 0; adjustment < source.quantity_count; ++adjustment) {
                            if (source.quantity_group[adjustment] == wanted) {
                                trimmed_group_qty = source.quantity_override[adjustment];
                            }
                        }
                    }
                } else
#endif
                {
                    if (collapse_ordinary_rank >= 0) {
                        trimmed_group_qty = rank == collapse_ordinary_rank
                            ? ordinary_budget : 0.0f;
                    } else {
                        trimmed_group_qty = fmin(group.qty, remaining_budget);
                        bool partial_trim = trimmed_group_qty
                            * (1.0f + 1.0e-6f) < group.qty;
                        if (trimmed_group_qty * (1.0f + 1.0e-6f)
                            < group_min) {
                            trimmed_group_qty = 0.0f;
                            if (partial_trim) remaining_budget = 0.0f;
                        }
                        if (trimmed_group_qty > 0.0f) {
                            remaining_budget = fmax(
                                round_step(
                                    remaining_budget - trimmed_group_qty,
                                    qty_step
                                ),
                                0.0f
                            );
                            if (rank == last_kept_rank
                                && dust_remainder > 0.0f
                                && dust_remainder < minimum_any) {
                                trimmed_group_qty = round_step(
                                    trimmed_group_qty + dust_remainder, qty_step
                                );
                            }
                        }
                    }
                }
                bool reducer_before_group = filled_close
                    && !reducer_executed
                    && (short_side
                        ? close_tick[c] > group.ticks
                        : close_tick[c] < group.ticks);
                if (reducer_before_group) {
                    float qty = fmin(reducer_qty, psize[c]);
                    float reducer_fee_fraction = primary_market
                        ? taker_fee_fraction : maker_fee_fraction;
                    float pnl = qty * c_mult * (short_side
                        ? pprice[c] - fill_price
                        : fill_price - pprice[c]);
                    float net_pnl = pnl
                        - qty * fill_price * c_mult * reducer_fee_fraction;
                    record_tm_multicoin_close_fill(
                        side, account, fills, coin_fill_counts,
                        int(b), C, c, k, pnl, net_pnl, qty,
                        fill_price, qty * fill_price * c_mult * reducer_fee_fraction,
                        fmax(round_step(psize[c] - qty, qty_step), 0.0f),
                        pprice[c], short_side,
                        false, collect_coin_fill_counts,
                        opposite_hsl, opposite_has_position, false, coin_settings,
                        primary_market ? -1 : close_tick[c]
                    );
                    psize[c] = fmax(
                        round_step(psize[c] - qty, qty_step), 0.0f
                    );
                    record_tm_multicoin_volume(fills, account, side, c, k, qty, fill_price, balance, c_mult);
                    reducer_executed = true;
                    executed_close = true;
                }
                bool reachable = group.market || (short_side
                    ? group.ticks > fill_ticks[tick_offset + 1]
                    : group.ticks <= fill_ticks[tick_offset + 0]);
                if (!reachable) break;
                float group_qty = trimmed_group_qty;
                if (group_qty <= 0.0f) continue;
                float grid_qty = fmin(
                    round_step(group_qty, qty_step), psize[c]
                );
                float group_fill_price = group.market
                    ? ordinary_market_fill_price(
                    market_execution_tick_at(market_execution_ticks, k, c, C, short_side), price_step
                )
                    : group.price;
                float group_fee_fraction = group.market ? taker_fee_fraction : maker_fee_fraction;
                float grid_pnl = grid_qty * c_mult * (short_side
                    ? pprice[c] - group_fill_price
                    : group_fill_price - pprice[c]);

                float grid_net_pnl = grid_pnl
                    - grid_qty * group_fill_price * c_mult * group_fee_fraction;
                record_tm_multicoin_close_fill(
                    side, account, fills, coin_fill_counts,
                    int(b), C, c, k, grid_pnl, grid_net_pnl,
                    grid_qty, group_fill_price, grid_qty * group_fill_price * c_mult * group_fee_fraction,
                    fmax(round_step(psize[c] - grid_qty, qty_step), 0.0f),
                    pprice[c], short_side,
                    false, collect_coin_fill_counts,
                    opposite_hsl, opposite_has_position, false, coin_settings,
                    group.market ? -1 : group.ticks
                );
                psize[c] = fmax(
                    round_step(psize[c] - grid_qty, qty_step), 0.0f
                );
                record_tm_multicoin_volume(fills, account, side, c, k, grid_qty, group_fill_price, balance, c_mult);
                executed_close = true;
                if (psize[c] <= 0.0f) break;
            }

            float secondary_price = secondary_close_market[c]
                ? ordinary_market_fill_price(
                    market_execution_tick_at(market_execution_ticks, k, c, C, short_side), price_step
                )
                : float(secondary_close_tick[c]) * price_step;
            bool secondary_first = filled_secondary_close
                && (!(filled_close && !reducer_executed)
                    || (short_side
                        ? secondary_close_tick[c] >= close_tick[c]
                        : secondary_close_tick[c] <= close_tick[c]));
            for (int close_rank = 0; close_rank < 2; ++close_rank) {
                bool use_secondary = secondary_first
                    ? close_rank == 0 : close_rank == 1;
                bool reachable = use_secondary
                    ? filled_secondary_close
                    : filled_close && !reducer_executed;
                if (!reachable || psize[c] <= 0.0f) continue;
                float price = use_secondary
                    ? secondary_price : fill_price;
                float requested_qty = use_secondary
                    ? secondary_close_qty[c] : reducer_qty;
                float qty = fmin(
                    round_step(requested_qty, qty_step), psize[c]
                );
                float pnl = qty * c_mult * (short_side
                    ? pprice[c] - price : price - pprice[c]);
                bool is_unstuck = !use_secondary
                    && close_is_unstuck_reducer[c];
                bool is_hsl_panic = !use_secondary
                    && close_is_hsl_panic[c];
                bool market_execution = use_secondary
                    ? secondary_close_market[c] : primary_market;
                float fee_fraction = market_execution ? taker_fee_fraction : maker_fee_fraction;

                float net_pnl = pnl - qty * price * c_mult * fee_fraction;
                record_tm_multicoin_close_fill(
                    side, account, fills, coin_fill_counts,
                    int(b), C, c, k, pnl, net_pnl, qty,
                    price, qty * price * c_mult * fee_fraction,
                    fmax(round_step(psize[c] - qty, qty_step), 0.0f),
                    pprice[c], short_side,
                    is_hsl_panic, collect_coin_fill_counts,
                    opposite_hsl, opposite_has_position, false, coin_settings,
                    market_execution ? -1 : (use_secondary ? secondary_close_tick[c] : close_tick[c])
                );
                psize[c] = fmax(
                    round_step(psize[c] - qty, qty_step), 0.0f
                );
                record_tm_multicoin_volume(fills, account, side, c, k, qty, price, balance, c_mult);
                if (!use_secondary) reducer_executed = true;
                executed_close = true;
            }

            if (executed_close) {
                finalize_tm_multicoin_close_position(
                    side, fills, c, k
                );
                any_fill = true;
            }
        }

#ifdef PASSIVBOT_ORGANILLO
        if (!ORGANILLO_ALLOWED(k, c, C) && psize[c] <= 0.0f) {
            entry_qty[c] = 0.0f;
            side.entry_gate_suffix_keep_count[c] = 0;
        }
#endif
#if !PASSIVBOT_HSL_DISABLED
        if (!hsl_entry_allowed(side.hsl, c)) {
            entry_qty[c] = 0.0f;
            entry_market[c] = false;
            side.entry_gate_suffix_keep_count[c] = 0;
        }
#endif
        bool first_entry_passive_reachable = entry_qty[c] > 0.0f
            && (short_side
                ? entry_tick[c] <= fill_ticks[tick_offset + 0]
                : entry_tick[c] > fill_ticks[tick_offset + 1]);
        bool filled_entry = entry_qty[c] > 0.0f
            && (entry_market[c] || first_entry_passive_reachable);
        bool gated_recursive_plan = side.entry_deferred_twel_gate
            && entry_recursive_mode[c]
            && (entry_qty[c] > 0.0f
                || side.entry_gate_suffix_keep_count[c] > 0);
        RecursiveEntryContext entry_context;
        if (gated_recursive_plan || (filled_entry && entry_recursive_mode[c]))
            entry_context = recursive_entry_context(side, config, coin_overrides, c, short_side, price_step);
        if (gated_recursive_plan) {
            float sim_psize = entry_gen_psize[c];
            float sim_pprice = entry_gen_pprice[c];
            int sim_pprice_tick = side.entry_gen_pprice_tick[c];
            int sim_touch_tick = entry_gen_touch_tick[c];
            int previous_ticks = 0;
            int suffix_keep_count = side.entry_gate_suffix_keep_count[c];
            int suffix_partial_rank =
                side.entry_gate_suffix_partial_rank[c];
            float suffix_partial_qty =
                side.entry_gate_suffix_partial_qty[c];
            for (int rung = 0; rung <= suffix_keep_count; ++rung) {
#if !PASSIVBOT_HSL_DISABLED
                if (!hsl_entry_allowed(side.hsl, c)) break;
#endif
                RecursiveEntryCandidate candidate;
                if (rung == 0) {
                    candidate.ticks = entry_tick[c];
                    candidate.order_type = side.entry_order_type[c];
                    candidate.price = float(entry_tick[c]) * price_step;
                    candidate.strategy_qty = entry_strategy_qty[c];
                    candidate.executable_qty = entry_qty[c];
                    candidate.market = entry_market[c];
                } else {
                    candidate = next_recursive_grid_entry(
                        side, config, coin_overrides, c, short_side,
                        sim_psize, sim_pprice, sim_pprice_tick, entry_gen_balance[c],
                        entry_gen_allowed_wel[c], entry_gen_initial_price[c],
                        sim_touch_tick, entry_gen_market_price[c],
                        qty_step, price_step, min_qty, min_cost, c_mult,
                        market_orders_allowed, market_order_near_touch_fraction,
                        &entry_context
                    );
                    int suffix_index = rung - 1;
                    if (suffix_index == suffix_partial_rank) {
                        candidate.executable_qty = suffix_partial_qty;
                    }
                }
                if (!(candidate.strategy_qty > 0.0f
                    && candidate.ticks > 1)) break;
                if (rung > 0 && candidate.ticks == previous_ticks) break;
                bool passive_reachable = short_side
                    ? candidate.ticks <= fill_ticks[tick_offset + 0]
                    : candidate.ticks > fill_ticks[tick_offset + 1];
                bool selected = candidate.executable_qty > 0.0f;
                if (selected && (candidate.market || passive_reachable)) {
                    float fill_price = candidate.market
                        ? ordinary_market_fill_price(
                    market_execution_tick_at(market_execution_ticks, k, c, C, !short_side), price_step
                )
                        : candidate.price;
                    float adjusted = round_step(
                        candidate.executable_qty, qty_step
                    );
                    float fee = adjusted * fill_price * c_mult
                        * (candidate.market ? taker_fee_fraction : maker_fee_fraction);
                    record_tm_multicoin_entry_fill(
                        side, account, fills, coin_fill_counts,
                        int(b), C, c, k, fee, fill_price, short_side,
                        collect_coin_fill_counts,
                        coin_settings, candidate.market ? -1 : candidate.ticks, adjusted
                    );
                    apply_tm_multicoin_entry_position(
                        side, fills, account, c, k, adjusted, fill_price,
                        qty_step, c_mult, balance, fee, short_side, candidate.market ? -1 : candidate.ticks
                    );
                    any_fill = true;
                } else if (rung > 0 && selected) {
                    break;
                }

                float new_sim_psize = round_step(
                    sim_psize + candidate.strategy_qty, qty_step
                );
                sim_pprice = sim_psize <= 0.0f
                    ? candidate.price
                    : sim_pprice * (
                        sim_psize / fmax(new_sim_psize, 1.0e-12f)
                    ) + candidate.price * (
                        candidate.strategy_qty
                            / fmax(new_sim_psize, 1.0e-12f)
                    );
                sim_pprice_tick = sim_psize <= 0.0f ? candidate.ticks : -1;
                sim_psize = new_sim_psize;
                previous_ticks = candidate.ticks;
                sim_touch_tick = short_side
                    ? max(sim_touch_tick, candidate.ticks)
                    : min(sim_touch_tick, candidate.ticks);
            }
            // An unfilled first entry remains an outstanding order for the
            // next forager hysteresis decision, as in the Rust order bundle.
            // Actual fills already retire their entry through position update.
            if (filled_entry) entry_qty[c] = 0.0f;
        } else if (filled_entry && entry_recursive_mode[c]) {
            float sim_psize = entry_gen_psize[c];
            float sim_pprice = entry_gen_pprice[c];
            int sim_pprice_tick = side.entry_gen_pprice_tick[c];
            int sim_touch_tick = entry_gen_touch_tick[c];
            int previous_ticks = 0;
            for (int rung = 0; rung < 500; ++rung) {
#if !PASSIVBOT_HSL_DISABLED
                if (!hsl_entry_allowed(side.hsl, c)) break;
#endif
                RecursiveEntryCandidate candidate;
                if (rung == 0) {
                    candidate.ticks = entry_tick[c];
                    candidate.order_type = side.entry_order_type[c];
                    candidate.price = float(entry_tick[c]) * price_step;
                    candidate.strategy_qty = entry_strategy_qty[c];
                    candidate.executable_qty = entry_qty[c];
                    candidate.market = entry_market[c];
                } else {
                    candidate = next_recursive_grid_entry(
                        side, config, coin_overrides, c, short_side,
                        sim_psize, sim_pprice, sim_pprice_tick, entry_gen_balance[c],
                        entry_gen_allowed_wel[c], entry_gen_initial_price[c],
                        sim_touch_tick, entry_gen_market_price[c],
                        qty_step, price_step, min_qty, min_cost, c_mult,
                        market_orders_allowed, market_order_near_touch_fraction,
                        &entry_context
                    );
                }
                if (!(candidate.strategy_qty > 0.0f
                    && candidate.executable_qty > 0.0f
                    && candidate.ticks > 1)) break;
                if (rung > 0 && candidate.ticks == previous_ticks) break;
                bool passive_reachable = short_side
                    ? candidate.ticks <= fill_ticks[tick_offset + 0]
                    : candidate.ticks > fill_ticks[tick_offset + 1];
                if (!candidate.market && !passive_reachable) break;
                float fill_price = candidate.market
                    ? ordinary_market_fill_price(
                    market_execution_tick_at(market_execution_ticks, k, c, C, !short_side), price_step
                )
                    : candidate.price;
                float adjusted = round_step(
                    candidate.executable_qty, qty_step
                );
                float fee = adjusted * fill_price * c_mult
                    * (candidate.market ? taker_fee_fraction : maker_fee_fraction);
                record_tm_multicoin_entry_fill(
                    side, account, fills, coin_fill_counts,
                    int(b), C, c, k, fee, fill_price, short_side, collect_coin_fill_counts,
                    coin_settings, candidate.market ? -1 : candidate.ticks, adjusted
                );
                apply_tm_multicoin_entry_position(
                    side, fills, account, c, k, adjusted, fill_price,
                    qty_step, c_mult, balance, fee, short_side, candidate.market ? -1 : candidate.ticks
                );
                any_fill = true;

                float new_sim_psize = round_step(
                    sim_psize + candidate.strategy_qty, qty_step
                );
                sim_pprice = sim_psize <= 0.0f
                    ? candidate.price
                    : sim_pprice * (
                        sim_psize / fmax(new_sim_psize, 1.0e-12f)
                    ) + candidate.price * (
                        candidate.strategy_qty
                            / fmax(new_sim_psize, 1.0e-12f)
                    );
                sim_pprice_tick = sim_psize <= 0.0f ? candidate.ticks : -1;
                sim_psize = new_sim_psize;
                previous_ticks = candidate.ticks;
                sim_touch_tick = short_side
                    ? max(sim_touch_tick, candidate.ticks)
                    : min(sim_touch_tick, candidate.ticks);
                if (rung == 0 && !first_entry_passive_reachable) break;
                if (side.effective_cooldown[c] != 0.0f) break;
            }
            entry_qty[c] = 0.0f;
        } else if (filled_entry) {
            float fill_price = entry_market[c]
                ? ordinary_market_fill_price(
                    market_execution_tick_at(market_execution_ticks, k, c, C, !short_side), price_step
                )
                : float(entry_tick[c]) * price_step;
            float adjusted = round_step(entry_qty[c], qty_step);
            float fee = adjusted * fill_price * c_mult
                * (entry_market[c] ? taker_fee_fraction : maker_fee_fraction);
            record_tm_multicoin_entry_fill(
                side, account, fills, coin_fill_counts,
                int(b), C, c, k, fee, fill_price, short_side, collect_coin_fill_counts,
                coin_settings, entry_market[c] ? -1 : entry_tick[c], adjusted
            );
            apply_tm_multicoin_entry_position(
                side, fills, account, c, k, adjusted, fill_price,
                qty_step, c_mult, balance, fee, short_side, entry_market[c] ? -1 : entry_tick[c]
            );
            any_fill = true;
        }
        if (filled_coin[c]) {
            update_tm_multicoin_position_fill_timestamp(
                side, fills, c, k
            );
        }
    }
    return any_fill;
}

inline TrailingMartingaleMulticoinSideConfig
load_trailing_martingale_multicoin_side_config(
    constant float* params,
    int po
) {
    TrailingMartingaleMulticoinSideConfig config;
    config.unstuck_span0 = params[po + 54];
    config.unstuck_span1 = params[po + 55];
    config.entry_ema_span_0_candles = params[po + 0];
    config.entry_ema_span_1_candles = params[po + 1];
    config.log_range_ema_span_1h_candles = params[po + 2];
    config.log_range_ema_span_candles = params[po + 3];
    for (int i = 0; i < 5; ++i) config.decimals[i] = load_gpu_decimal(params, po + 65 + i * 4);
    config.decimal_entry_modifiers = uint(params[po + 85]);
    config.decimal_entry_retracement_modifiers = uint(params[po + 86]);
    config.decimal_close_modifiers = uint(params[po + 87]);
    config.decimal_close_retracement_modifiers = uint(params[po + 88]);
    config.reentry_qty_multiplier = params[po + 4];
    config.initial_ema_distance_fraction = params[po + 5];
    config.initial_qty_fraction = params[po + 6];
    config.entry_threshold_base = params[po + 7];
    config.entry_threshold_exposure_ratio_slope = params[po + 8];
    config.entry_threshold_log_range_1h_slope = params[po + 9];
    config.entry_threshold_log_range_1m_slope = params[po + 10];
    config.entry_retracement_base = params[po + 11];
    config.entry_retracement_exposure_ratio_slope = params[po + 12];
    config.entry_retracement_log_range_1h_slope = params[po + 13];
    config.entry_retracement_log_range_1m_slope = params[po + 14];
    config.close_qty_fraction = params[po + 15];
    config.close_threshold_base = params[po + 16];
    config.close_threshold_exposure_ratio_slope = params[po + 17];
    config.close_threshold_log_range_1h_slope = params[po + 18];
    config.close_threshold_log_range_1m_slope = params[po + 19];
    config.close_retracement_base = params[po + 20];
    config.close_retracement_log_range_1h_slope = params[po + 21];
    config.close_retracement_log_range_1m_slope = params[po + 22];
    config.cooldown_min = params[po + 23];
    config.adaptive = load_adaptive_timing(params, po + 56);
    config.twel = params[po + 24];
    config.gate_initial = params[po + 25] > 0.5f;
    config.gate_reentry = params[po + 26] > 0.5f;
    config.forager_volume_ema_span_candles = params[po + 27];
    config.forager_log_range_ema_span_candles = params[po + 28];
    config.w_volume = params[po + 29];
    config.w_ready = params[po + 30];
    config.w_log_range = params[po + 31];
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
    config.n_positions = max(0, int(rint(params[po + 32])));
    config.allowance_fraction = params[po + 33];
    config.scale_hsl_budget = params[po + 34] > 0.5f;
    config.twel_entry_gate_enabled = params[po + 35] > 0.5f;
    config.twel_threshold = params[po + 36];
    config.wel_enforcer_enabled = params[po + 37] > 0.5f;
    config.wel_enforcer_threshold_ratio = params[po + 38];
    config.twel_enforcer_enabled = params[po + 39] > 0.5f;
    config.twel_enforcer_reduce_portfolio = params[po + 40] > 0.5f;
    config.unstuck_enabled = params[po + 41] > 0.5f;
    config.unstuck_ema_gating_enabled = params[po + 42] > 0.5f;
    config.unstuck_ema_distance_fraction = params[po + 44];
    config.unstuck_loss_allowance_fraction = params[po + 45];
    config.unstuck_exposure_trigger_ratio = params[po + 46];
    config.alpha_forager_volume = config.forager_volume_ema_span_candles > 0.0f
        ? clamp(2.0f / (config.forager_volume_ema_span_candles + 1.0f), 0.0f, 1.0f)
        : 0.0f;
    config.alpha_forager_log_range = config.forager_log_range_ema_span_candles > 0.0f
        ? clamp(2.0f / (config.forager_log_range_ema_span_candles + 1.0f), 0.0f, 1.0f)
        : 0.0f;
    config.hsl_template = load_hsl(params, po, 47);
    config.hsl_template.slot_count = float(max(config.n_positions, 1));
#if PASSIVBOT_HSL_DISABLED
    config.hsl_template.enabled = false;
#endif
    config.coin_hsl_mode = PASSIVBOT_HSL_COIN_SCOPES
        && config.hsl_template.signal_mode == HSL_SIGNAL_COIN;
    return config;
}

inline void init_trailing_martingale_multicoin_side_state(
    thread TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    int coin_count
) {
    side.hsl = config.hsl_template;

    side.entry_deferred_twel_gate = false;
    side.max_tradable_seen = 0;
    for (int c = 0; c < MAX_COINS; ++c) {
        float seed_close = c < coin_count
            ? coin_settings[c * COIN_COLS + 9] : 0.0f;
        float seed_volume = c < coin_count
            ? coin_settings[c * COIN_COLS + 10] : 0.0f;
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
        side.pprice_tick[c] = side.entry_gen_pprice_tick[c] = -1;
        side.last_increase_k[c] = -1.0e20f;
        side.entry_qty[c] = 0.0f;
        side.entry_strategy_qty[c] = 0.0f;
        side.entry_gen_balance[c] = 0.0f;
        side.entry_gen_allowed_wel[c] = 0.0f;
        side.entry_gen_market_price[c] = 0.0f;
        side.entry_gen_psize[c] = 0.0f;
        side.entry_gen_pprice[c] = 0.0f;
        side.entry_gate_suffix_partial_qty[c] = 0.0f;
#if PASSIVBOT_TM_CLOSE_ADMISSION
        side.close_admission[c].valid = false;
        side.close_admission[c].expanded = false;
#endif
        side.close_qty[c] = 0.0f;
        side.secondary_close_qty[c] = 0.0f;
        side.twel_close_qty[c] = 0.0f;
        side.close_gen_balance[c] = 0.0f;
        side.close_gen_allowed_wel[c] = 0.0f;
        side.close_gen_market_price[c] = 0.0f;
        side.close_grid_gen_psize[c] = 0.0f;
        side.close_grid_prefix_qty[c] = 0.0f;
        side.position_open_k[c] = -1.0f;
        side.position_last_fill_k[c] = -1.0f;
        side.score[c] = -INFINITY;
        side.contribution[c] = 0.0f;
        side.minimum_entry[c] = 0.0f;
        side.min_since_open[c] = INFINITY;
        side.max_since_min[c] = 0.0f;
        side.max_since_open[c] = 0.0f;
        side.min_since_max[c] = INFINITY;
        side.entry_tick[c] = 0;
        side.entry_gen_initial_price[c] = 0;
        side.entry_gen_touch_tick[c] = 0;
        side.entry_order_type[c] = 0;
        side.entry_gate_suffix_keep_count[c] = 0;
        side.entry_gate_suffix_partial_rank[c] = -1;
        side.close_tick[c] = 0;
        side.secondary_close_tick[c] = 0;
        side.twel_close_tick[c] = 0;
        side.close_grid_max_rungs[c] = 500;
        side.close_grid_prefix_tick[c] = 0;
        side.selected[c] = false;
        side.incumbent[c] = false;
        side.survivor[c] = false;
        side.entry_candidate[c] = false;
        side.entry_recursive_mode[c] = false;
        side.close_reconstruct_after_reducer[c] = false;
        side.close_recursive_mode[c] = false;
        side.filled_coin[c] = false;
        side.entry_market[c] = false;
        side.close_market[c] = false;
        side.secondary_close_market[c] = false;
        side.close_is_exposure_reducer[c] = false;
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
        float coin_span_a = c < coin_count
            ? coin_override_or(coin_overrides, c, 0, config.entry_ema_span_0_candles)
            : config.entry_ema_span_0_candles;
        float coin_span_b = c < coin_count
            ? coin_override_or(coin_overrides, c, 1, config.entry_ema_span_1_candles)
            : config.entry_ema_span_1_candles;
        float coin_span_c = sqrt(fmax(coin_span_a * coin_span_b, 1.0f));
        float coin_span_lo = fmin(
            coin_span_a, fmin(coin_span_b, coin_span_c)
        );
        float coin_span_hi = fmax(
            coin_span_a, fmax(coin_span_b, coin_span_c)
        );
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
        float coin_span_1h = c < coin_count
            ? coin_override_or(coin_overrides, c, 2, config.log_range_ema_span_1h_candles)
            : config.log_range_ema_span_1h_candles;
        float coin_span_1m = c < coin_count
            ? coin_override_or(coin_overrides, c, 3, config.log_range_ema_span_candles)
            : config.log_range_ema_span_candles;
        side.alpha_1h_coin[c] = coin_span_1h > 0.0f
            ? 2.0f / (fmax(coin_span_1h, 1.0f) + 1.0f) : 0.0f;
        side.alpha_1m_coin[c] = coin_span_1m > 0.0f
            ? clamp(2.0f / (coin_span_1m + 1.0f), 0.0f, 1.0f) : 0.0f;
        if (c < coin_count) {
            side.sequential_entries[c] =
                coin_override_or(coin_overrides, c, 11, config.entry_retracement_base) > 0.0f
                || coin_override_or(coin_overrides, c, 12, config.entry_retracement_exposure_ratio_slope) > 0.0f
                || tm_has_volatility_slope(
                    coin_override_or(coin_overrides, c, 13, config.entry_retracement_log_range_1h_slope),
                    coin_override_or(coin_overrides, c, 14, config.entry_retracement_log_range_1m_slope),
                    side.alpha_1h_coin[c], side.alpha_1m_coin[c]);
            side.track_trailing_extrema[c] = side.sequential_entries[c]
                || coin_override_or(coin_overrides, c, 20, config.close_retracement_base) > 0.0f
                || tm_has_volatility_slope(
                    coin_override_or(coin_overrides, c, 21, config.close_retracement_log_range_1h_slope),
                    coin_override_or(coin_overrides, c, 22, config.close_retracement_log_range_1m_slope),
                    side.alpha_1h_coin[c], side.alpha_1m_coin[c]);
        }
    }
}

inline float accumulate_tm_multicoin_side_unrealized_pnl(
    thread const TrailingMartingaleMulticoinSideState& side,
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

// Retain the discarded part of each FP32 update. Its influence decays at the
// same rate as the scalar EMA, including when an update is below one price ULP.
inline void advance_tm_entry_ema(
    thread float& ema, thread float& residual, float close, float alpha
) {
    const float increment = fma(alpha, close - ema, (1.0f - alpha) * residual);
    const float next = ema + increment;
    residual = increment - (next - ema);
    ema = next;
}

// The normalized mean gains (sample - mean) / mass at each warmup
// observation, where mass = (1 - alpha) * mass + 1. Updating the mean
// directly keeps constant prices constant even for very long spans.
inline float bootstrap_tm_entry_ema(
    constant float* bars, int k, int first_valid, int coin, int coin_count,
    float alpha, int requested_count, thread float& residual
) {
    float ema = 0.0f;
    float mass = 0.0f;
    residual = 0.0f;
    for (int j = max(first_valid, k + 1 - requested_count); j <= k; ++j) {
        mass += fma(-alpha, mass, 1.0f);
        advance_tm_entry_ema(ema, residual, bars[(j * coin_count + coin) * 4 + 2], 1.0f / mass);
    }
    return ema;
}

inline void update_tm_multicoin_side_indicators(
    thread TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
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
        advance_tm_entry_ema(
            side.ema0[c], side.ema_residual[0][c], close, side.alpha0_coin[c]
        );
        advance_tm_entry_ema(
            side.ema1[c], side.ema_residual[1][c], close, side.alpha1_coin[c]
        );
        advance_tm_entry_ema(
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
                coin_override_or(coin_overrides, c, 2, config.log_range_ema_span_1h_candles), bootstrap_counts[c * 10 + 7], 3,
                side.volatility_1h_num[c], side.volatility_1h_den[c], observed);
            side.hourly_ema_bootstrapped[c] = observed;
        }
        if (can_bootstrap && !side.market_ema_bootstrapped[c]) {
            bool observed;
            side.ema0[c] = bootstrap_tm_entry_ema(
                bars, k, first_valid, c, coin_count, side.alpha0_coin[c],
                bootstrap_counts[c * 10 + 0], side.ema_residual[0][c]);
            side.ema1[c] = bootstrap_tm_entry_ema(
                bars, k, first_valid, c, coin_count, side.alpha1_coin[c],
                bootstrap_counts[c * 10 + 1], side.ema_residual[1][c]);
            side.ema2[c] = bootstrap_tm_entry_ema(
                bars, k, first_valid, c, coin_count, side.alpha2_coin[c],
                bootstrap_counts[c * 10 + 2], side.ema_residual[2][c]);
            if (side.alpha_1m_coin[c] > 0.0f)
                side.volatility_1m[c] = bootstrap_bias_corrected_ema(bars, hour_log_ranges, k, first_valid, c, coin_count,
                    coin_override_or(coin_overrides, c, 3, config.log_range_ema_span_candles), bootstrap_counts[c * 10 + 6], 1,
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
        if (side.psize[c] > 0.0f && side.track_trailing_extrema[c]) {
            if (side.filled_coin[c]) {
                side.min_since_open[c] = INFINITY;
                side.max_since_min[c] = 0.0f;
                side.max_since_open[c] = 0.0f;
                side.min_since_max[c] = INFINITY;
            } else {
                if (low < side.min_since_open[c]) {
                    side.min_since_open[c] = low;
                    side.max_since_min[c] = close;
                } else {
                    side.max_since_min[c] = fmax(
                        side.max_since_min[c], high
                    );
                }
                if (high > side.max_since_open[c]) {
                    side.max_since_open[c] = high;
                    side.min_since_max[c] = close;
                } else {
                    side.min_since_max[c] = fmin(
                        side.min_since_max[c], low
                    );
                }
            }
        }
    }
}

inline int count_tm_multicoin_tradable_coins(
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
        float coin_wel = coin_override_or(coin_overrides, c, 24, -1.0f);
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

inline bool tm_multicoin_side_has_position(
    thread const TrailingMartingaleMulticoinSideState& side,
    int coin_count
) {
    for (int c = 0; c < coin_count; ++c) {
        if (side.psize[c] > 0.0f) return true;
    }
    return false;
}

inline bool tm_multicoin_side_held_marks_are_valid(
    thread const TrailingMartingaleMulticoinSideState& side,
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

inline bool tm_multicoin_side_has_blocking_orders(
    thread TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
    constant float* bars,
    constant float* coin_settings ORGANILLO_ARGS,
    int k,
    int coin_count
) {
    bool side_has_position = (PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode)
        ? false : tm_multicoin_side_has_position(side, coin_count);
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
inline bool update_tm_multicoin_dual_side_hsl(
    thread TrailingMartingaleMulticoinSideState& long_side,
    thread const TrailingMartingaleMulticoinSideConfig& long_config,
    int long_effective_n_positions,
    thread TrailingMartingaleMulticoinSideState& short_side,
    thread const TrailingMartingaleMulticoinSideConfig& short_config,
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
    if (!tm_multicoin_side_held_marks_are_valid(
            long_side, bars, coin_settings ORGANILLO_PASS, k, coin_count
        ) || !tm_multicoin_side_held_marks_are_valid(
            short_side, bars, coin_settings ORGANILLO_PASS, k, coin_count
        )) {
        return false;
    }

    float long_unrealized = accumulate_tm_multicoin_side_unrealized_pnl(
        long_side, bars, coin_settings ORGANILLO_PASS, k, coin_count, false, 0.0f
    );
    float short_unrealized = accumulate_tm_multicoin_side_unrealized_pnl(
        short_side, bars, coin_settings ORGANILLO_PASS, k, coin_count, true, 0.0f
    );
    bool long_has_position = tm_multicoin_side_has_position(
        long_side, coin_count
    );
    bool short_has_position = tm_multicoin_side_has_position(
        short_side, coin_count
    );
    bool long_has_blocking_orders = tm_multicoin_side_has_blocking_orders(
        long_side, long_config, bars, coin_settings ORGANILLO_PASS, k, coin_count
    );
    bool short_has_blocking_orders = tm_multicoin_side_has_blocking_orders(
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
                    24, 25, long_config.allowance_fraction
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
                    24, 25, short_config.allowance_fraction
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

inline bool update_tm_multicoin_side_selection(
    thread TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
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

    // Rankings and incumbent hysteresis evolve every minute, even without a
    // fill. Refresh flat candidates just as exact Rust does; held positions
    // remain selected below.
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
            && coin_override_or(coin_overrides, c, 24, -1.0f) != 0.0f
            && (psize[c] > 0.0f || passes_multicoin_age(coin_settings, coin_offset, k, short_side))
        ) {
            current_tradable_count += 1;
        }
    }

    int active_count = 0;
    for (int c = 0; c < coin_count; ++c) {
        // Rust grants hysteresis to flat coins with an existing entry order,
        // not every previously selected coin (including just-closed positions).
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
        float coin_wel = coin_override_or(coin_overrides, c, 24, -1.0f);
        float base_limit = coin_wel >= 0.0f
            ? coin_wel : config.twel / fmax(float(effective_n_positions), 1.0f);
        float allowance_fraction = coin_override_or(
            coin_overrides, c, 25, config.allowance_fraction
        );
        float allowed_wel = allowed_wallet_exposure_limit_ratio(
            base_limit, config.twel, allowance_fraction);
        float initial_qty_fraction = coin_override_or(
            coin_overrides, c, 6, config.initial_qty_fraction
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
        float coin_initial_ema_distance_fraction = coin_override_or(
            coin_overrides, c, 5, config.initial_ema_distance_fraction
        );
        float threshold = short_side
            ? upper * (1.0f + coin_initial_ema_distance_fraction)
            : lower * (1.0f - coin_initial_ema_distance_fraction);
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
        float coin_initial_ema_distance_fraction = coin_override_or(
            coin_overrides, c, 5, config.initial_ema_distance_fraction
        );
        float threshold = short_side
            ? upper * (1.0f + coin_initial_ema_distance_fraction)
            : lower * (1.0f - coin_initial_ema_distance_fraction);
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

inline bool tm_unstuck_policy_active(
    thread const TrailingMartingaleMulticoinSideConfig& config,
    constant float* coin_overrides,
    int coin_count
) {
#if PASSIVBOT_UNSTUCK_ENABLED
    for (int c = 0; c < coin_count; ++c) {
        if (coin_override_or(coin_overrides, c, 28, config.unstuck_enabled ? 1.0f : 0.0f) > 0.5f)
            return true;
    }
#endif
    return false;
}

#if PASSIVBOT_UNSTUCK_ENABLED
inline bool propose_tm_unstuck_close(
    thread TmCloseAdmission& source,
    thread const TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
    thread const JointPortfolioAccount& account,
    constant float* coin_overrides, int coin
) {
    thread const TmCloseGridContext& context = source.context;
    float allowance_fraction = coin_override_or(
        coin_overrides, coin, 32, config.unstuck_loss_allowance_fraction);
    float trigger = coin_override_or(coin_overrides, coin, 33, config.unstuck_exposure_trigger_ratio);
    if (!(allowance_fraction > 0.0f && trigger > 0.0f && account.balance > 0.0f
            && context.market_resize_psize * context.pprice * context.c_mult
                / (account.balance * context.allowed_wel) > trigger)) return true;

#if PASSIVBOT_UNSTUCK_EMA_ENABLED
    if (coin_override_or(coin_overrides, coin, 29, config.unstuck_ema_gating_enabled ? 1.0f : 0.0f)
            > 0.5f) {
        float ema_distance = coin_override_or(coin_overrides, coin, 31, config.unstuck_ema_distance_fraction);
        float band = context.short_side
            ? unstuck_ema_lower(side.unstuck_ema[coin]) : unstuck_ema_upper(side.unstuck_ema[coin]);
        if (!finite_positive(band)) return true;
        int trigger_tick = context.short_side
            ? int(floor(band * (1.0f - ema_distance) / context.price_step + 1.0e-6f))
            : int(ceil(band * (1.0f + ema_distance) / context.price_step - 1.0e-6f));
        if (context.short_side ? context.touch_up > trigger_tick : context.touch_down < trigger_tick)
            return true;
    }
#endif
    float allowance;
    if (!hsl_decay_auto_allowance(account.balance, account.realized_memory.drawdown,
            allowance_fraction, config.twel, allowance)) return false;
    if (!(allowance > 0.0f)) return true;
    int ticks = max(context.short_side ? context.touch_down : context.touch_up, 1);
    bool market = should_use_ordinary_market_execution(
        ticks, context.short_side, context.generation_market_price, context.price_step,
        context.market_orders_allowed, context.market_order_near_touch_fraction
    );
    source.unstuck_trigger = trigger;
    source.unstuck_allowance = allowance;
    source.reducers[2] = {ticks, float(ticks) * context.price_step, context.market_resize_psize, market};
    return true;
}
#endif

// Match exact Rust's per-symbol one-way eligibility before Forager selection
// and side-wide entry-cap allocation. Opposite-held coins are excluded from
// selection; flat/flat arbitration losers retain their selected slot but emit
// no order. Reentries and closes remain unblocked.
inline void compute_tm_multicoin_one_way_initial_blocks(
    thread TrailingMartingaleMulticoinSideState& long_side,
    thread const TrailingMartingaleMulticoinSideConfig& long_config,
    constant float* long_coin_overrides,
    thread TrailingMartingaleMulticoinSideState& short_side,
    thread const TrailingMartingaleMulticoinSideConfig& short_config,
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
            long_coin_overrides, c, 24, -1.0f
        );
        const float short_wel = coin_override_or(
            short_coin_overrides, c, 24, -1.0f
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
                long_coin_overrides, c, 25, long_config.allowance_fraction
            ));
        const float short_allowed_wel = allowed_wallet_exposure_limit_ratio(
            short_base_limit, short_config.twel,
            coin_override_or(
                short_coin_overrides, c, 25, short_config.allowance_fraction
            ));
        const bool long_min_cost_eligible =
            passes_multicoin_min_effective_cost(
                filter_by_min_effective_cost_long, balance,
                long_allowed_wel,
                coin_override_or(
                    long_coin_overrides, c, 6, long_config.initial_qty_fraction
                ),
                bars[(k * coin_count + c) * 4 + 2], coin_settings ORGANILLO_PASS, coin_offset
            );
        const bool short_min_cost_eligible =
            passes_multicoin_min_effective_cost(
                filter_by_min_effective_cost_short, balance,
                short_allowed_wel,
                coin_override_or(
                    short_coin_overrides, c, 6, short_config.initial_qty_fraction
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
        const float long_dist = coin_override_or(
            long_coin_overrides, c, 5, long_config.initial_ema_distance_fraction
        );
        const float short_dist = coin_override_or(
            short_coin_overrides, c, 5, short_config.initial_ema_distance_fraction
        );
        const float dist_long = long_lower * (1.0f - long_dist)
            / close - 1.0f;
        const float dist_short = 1.0f
            - short_upper * (1.0f + short_dist) / close;
        if (dist_long >= dist_short) {
            short_order_blocked_mask |= bit;
        } else {
            long_order_blocked_mask |= bit;
        }
    }
}

inline void generate_tm_multicoin_side_orders(
    thread TrailingMartingaleMulticoinSideState& side,
    thread const TrailingMartingaleMulticoinSideConfig& config,
    thread JointPortfolioAccount& account,
    constant float* bars,
    constant int* touch_ticks,
    constant int* touch_nearest_ticks,
    constant int* touch_min_qty_bits,
    constant int* touch_min_qty_relation,
    constant float* coin_settings ORGANILLO_ARGS,
    constant float* coin_overrides,
    int k,
    int coin_count,
    bool short_side,
    bool entries_enabled,
    int tradable_count,
    int effective_n_positions,
    int current_hsl_mode,
    bool close_admission_enabled,
    bool market_orders_allowed,
    float market_order_near_touch_fraction,
    ulong one_way_initial_blocked_mask,
    thread const int* next_fill_ticks = nullptr,
    ulong next_fill_valid_mask = 0ul
) {
    const int C = coin_count;
    const float reentry_qty_multiplier = config.reentry_qty_multiplier;
    const float initial_ema_distance_fraction = config.initial_ema_distance_fraction;
    const float initial_qty_fraction = config.initial_qty_fraction;
    const float entry_threshold_base = config.entry_threshold_base;
    const float entry_threshold_exposure_ratio_slope = config.entry_threshold_exposure_ratio_slope;
    const float entry_threshold_log_range_1h_slope = config.entry_threshold_log_range_1h_slope;
    const float entry_threshold_log_range_1m_slope = config.entry_threshold_log_range_1m_slope;
    const float entry_retracement_base = config.entry_retracement_base;
    const float entry_retracement_exposure_ratio_slope = config.entry_retracement_exposure_ratio_slope;
    const float entry_retracement_log_range_1h_slope = config.entry_retracement_log_range_1h_slope;
    const float entry_retracement_log_range_1m_slope = config.entry_retracement_log_range_1m_slope;
    const float close_qty_fraction = config.close_qty_fraction;
    const float close_threshold_base = config.close_threshold_base;
    const float close_threshold_exposure_ratio_slope = config.close_threshold_exposure_ratio_slope;
    const float close_threshold_log_range_1h_slope = config.close_threshold_log_range_1h_slope;
    const float close_threshold_log_range_1m_slope = config.close_threshold_log_range_1m_slope;
    const float close_retracement_base = config.close_retracement_base;
    const float close_retracement_log_range_1h_slope = config.close_retracement_log_range_1h_slope;
    const float close_retracement_log_range_1m_slope = config.close_retracement_log_range_1m_slope;
    const float cooldown_min = config.cooldown_min;
    const float twel = config.twel;
    const bool gate_initial = config.gate_initial;
    const bool gate_reentry = config.gate_reentry;
    const int n_positions = config.n_positions;
    const float allowance_fraction = config.allowance_fraction;
    const bool twel_entry_gate_enabled = config.twel_entry_gate_enabled;
    const float twel_threshold = config.twel_threshold;
    const bool wel_enforcer_enabled = config.wel_enforcer_enabled;
    const float wel_enforcer_threshold_ratio = config.wel_enforcer_threshold_ratio;
    const bool twel_enforcer_enabled = config.twel_enforcer_enabled;
    const bool twel_enforcer_reduce_portfolio =
        config.twel_enforcer_reduce_portfolio;
    const bool coin_hsl_mode = PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode;
    thread HslState* coin_hsl = side.coin_hsl;
    thread float* ema0 = side.ema0;
    thread float* ema1 = side.ema1;
    thread float* ema2 = side.ema2;
    thread float* volatility_1m = side.volatility_1m;
    thread float* volatility_1h = side.volatility_1h;
    thread float* psize = side.psize;
    thread float* pprice = side.pprice;
    thread float* last_increase_k = side.last_increase_k;
    thread float* entry_qty = side.entry_qty;
    thread float* entry_strategy_qty = side.entry_strategy_qty;
    thread float* entry_gen_balance = side.entry_gen_balance;
    thread float* entry_gen_allowed_wel = side.entry_gen_allowed_wel;
    thread float* entry_gen_market_price = side.entry_gen_market_price;
    thread float* entry_gen_psize = side.entry_gen_psize;
    thread float* entry_gen_pprice = side.entry_gen_pprice;
    thread float* close_qty = side.close_qty;
    thread float* secondary_close_qty = side.secondary_close_qty;
    thread float* twel_close_qty = side.twel_close_qty;
    thread float* close_gen_balance = side.close_gen_balance;
    thread float* close_gen_allowed_wel = side.close_gen_allowed_wel;
    thread float* close_gen_market_price = side.close_gen_market_price;
    thread float* close_grid_gen_psize = side.close_grid_gen_psize;
    thread float* close_grid_prefix_qty = side.close_grid_prefix_qty;
    thread float* position_open_k = side.position_open_k;
    thread float* position_last_fill_k = side.position_last_fill_k;
    thread float* contribution = side.contribution;
    thread float* minimum_entry = side.minimum_entry;
    thread float* min_since_open = side.min_since_open;
    thread float* max_since_min = side.max_since_min;
    thread float* max_since_open = side.max_since_open;
    thread float* min_since_max = side.min_since_max;
    thread int* entry_tick = side.entry_tick;
    thread float* entry_gen_initial_price = side.entry_gen_initial_price;
    thread int* entry_gen_touch_tick = side.entry_gen_touch_tick;
    thread int* entry_order_type = side.entry_order_type;
    thread int* close_tick = side.close_tick;
    thread int* secondary_close_tick = side.secondary_close_tick;
    thread int* twel_close_tick = side.twel_close_tick;
    thread int* close_grid_max_rungs = side.close_grid_max_rungs;
    thread int* close_grid_prefix_tick = side.close_grid_prefix_tick;
    thread bool* selected = side.selected;
    thread bool* entry_candidate = side.entry_candidate;
    thread bool* entry_recursive_mode =
        side.entry_recursive_mode;
    thread bool* close_reconstruct_after_reducer =
        side.close_reconstruct_after_reducer;
    thread bool* close_recursive_mode =
        side.close_recursive_mode;
    thread bool* entry_market = side.entry_market;
    thread bool* close_market = side.close_market;
    thread bool* secondary_close_market = side.secondary_close_market;
    thread bool* close_is_exposure_reducer =
        side.close_is_exposure_reducer;
    thread bool* close_is_unstuck_reducer =
        side.close_is_unstuck_reducer;
    thread bool* close_is_hsl_panic = side.close_is_hsl_panic;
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

    // Match calc_twel_enforcer_actions: account for every open
    // position, rank reducible positions by least adverse projected
    // loss per exposure (then symbol index), and allocate only the
    // exposure needed to cross the side-wide target.
    float twel_repair_target = twel * twel_threshold;
    if (twel_enforcer_enabled && twel_threshold > 0.0f
        && twel_repair_target > 0.0f && balance > 0.0f
        && current_twe > twel_repair_target + 1.0e-9f
        && open_position_count > 0) {
        // TWEL reduce_overweight follows the configured denominator mode
        // using the current eligible count as dynamic mode's observation.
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
            // Match exact Rust's two-stage contract: TWEL chooses and
            // accounts for its action set before the realized-loss
            // gate filters those actions.  A filtered reducer must
            // not be reallocated to another symbol.
            running_twe -= fmax(
                exposure - fmax(
                    round_step(psize[best] - reducer_qty, qty_step),
                    0.0f
                ) * pprice[best] * c_mult / balance,
                0.0f
            );
        }
    }

    for (int c = 0; c < C; ++c) {
        entry_qty[c] = 0.0f;
        entry_strategy_qty[c] = 0.0f;
        entry_recursive_mode[c] = false;
        entry_gen_balance[c] = 0.0f;
        entry_gen_allowed_wel[c] = 0.0f;
        entry_gen_market_price[c] = 0.0f;
        entry_gen_psize[c] = 0.0f;
        entry_gen_pprice[c] = 0.0f;
        entry_gen_initial_price[c] = 0;
        entry_gen_touch_tick[c] = 0;
        entry_order_type[c] = 0;
        side.entry_gate_suffix_keep_count[c] = 0;
        side.entry_gate_suffix_partial_rank[c] = -1;
        side.entry_gate_suffix_partial_qty[c] = 0.0f;
#if PASSIVBOT_TM_CLOSE_ADMISSION
        side.close_admission[c].valid = false;
        side.close_admission[c].expanded = false;
#endif
        close_qty[c] = 0.0f;
        secondary_close_qty[c] = 0.0f;
        entry_market[c] = false;
        close_market[c] = false;
        secondary_close_market[c] = false;
        close_is_exposure_reducer[c] = false;
        close_is_unstuck_reducer[c] = false;
        secondary_close_tick[c] = 0;
        close_reconstruct_after_reducer[c] = false;
        close_recursive_mode[c] = false;
        close_is_hsl_panic[c] = false;
        side.close_hsl_origin[c] = 0u;
        close_grid_gen_psize[c] = 0.0f;
        close_grid_prefix_qty[c] = 0.0f;
        close_gen_market_price[c] = 0.0f;
        close_grid_max_rungs[c] = 500;
        close_grid_prefix_tick[c] = 0;
        contribution[c] = 0.0f;
        entry_candidate[c] = false;
        int coin_offset = c * COIN_COLS;
        int bar_offset = (k * C + c) * 4;
        int tick_offset = (k * C + c) * 2;
        float price_now = bars[bar_offset + 2];
        float fixed_coin_wel = coin_override_or(
            coin_overrides, c, 24, -1.0f
        );
        float coin_wel = fixed_coin_wel >= 0.0f
            ? fixed_coin_wel : effective_wel;
        float coin_allowance_fraction = coin_override_or(
            coin_overrides, c, 25, allowance_fraction
        );
        bool coin_wel_enforcer_enabled = coin_override_or(
            coin_overrides, c, 26,
            wel_enforcer_enabled ? 1.0f : 0.0f
        ) > 0.5f;
        float coin_wel_enforcer_threshold_ratio = coin_override_or(
            coin_overrides, c, 27, wel_enforcer_threshold_ratio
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
        float lower = fmin(ema0[c], fmin(ema1[c], ema2[c]));
        float upper = fmax(ema0[c], fmax(ema1[c], ema2[c]));
        float coin_ddf = coin_override_or(
            coin_overrides, c, 4, reentry_qty_multiplier
        );
        float coin_initial_ema_distance_fraction = coin_override_or(
            coin_overrides, c, 5, initial_ema_distance_fraction
        );
        float coin_initial_qty_fraction = coin_override_or(
            coin_overrides, c, 6, initial_qty_fraction
        );
        float coin_entry_threshold_base = coin_override_or(
            coin_overrides, c, 7, entry_threshold_base
        );
        float coin_entry_threshold_we = coin_override_or(
            coin_overrides, c, 8, entry_threshold_exposure_ratio_slope
        );
        float coin_entry_threshold_v1h = coin_override_or(
            coin_overrides, c, 9, entry_threshold_log_range_1h_slope
        );
        float coin_entry_threshold_v1m = coin_override_or(
            coin_overrides, c, 10, entry_threshold_log_range_1m_slope
        );
        float coin_entry_retracement_base = coin_override_or(
            coin_overrides, c, 11, entry_retracement_base
        );
        float coin_entry_retracement_we = coin_override_or(
            coin_overrides, c, 12, entry_retracement_exposure_ratio_slope
        );
        float coin_entry_retracement_v1h = coin_override_or(
            coin_overrides, c, 13, entry_retracement_log_range_1h_slope
        );
        float coin_entry_retracement_v1m = coin_override_or(
            coin_overrides, c, 14, entry_retracement_log_range_1m_slope
        );
        float coin_close_qty_fraction = coin_override_or(
            coin_overrides, c, 15, close_qty_fraction
        );
        float coin_close_threshold_base = coin_override_or(
            coin_overrides, c, 16, close_threshold_base
        );
        float coin_close_threshold_we = coin_override_or(
            coin_overrides, c, 17, close_threshold_exposure_ratio_slope
        );
        float coin_close_threshold_v1h = coin_override_or(
            coin_overrides, c, 18, close_threshold_log_range_1h_slope
        );
        float coin_close_threshold_v1m = coin_override_or(
            coin_overrides, c, 19, close_threshold_log_range_1m_slope
        );
        float coin_close_retracement_base = coin_override_or(
            coin_overrides, c, 20, close_retracement_base
        );
        float coin_close_retracement_v1h = coin_override_or(
            coin_overrides, c, 21, close_retracement_log_range_1h_slope
        );
        float coin_close_retracement_v1m = coin_override_or(
            coin_overrides, c, 22, close_retracement_log_range_1m_slope
        );
        float coin_cooldown_min = adaptive_duration(
            side.adaptive[c], coin_override_or(coin_overrides, c, 23, cooldown_min),
            psize[c] > 0.0f && balance > 0.0f
                ? psize[c] * pprice[c] * c_mult / balance / fmax(coin_wel, 1.0e-12f) : 0.0f,
            short_side);
        side.effective_cooldown[c] = coin_cooldown_min;
        // Old orders were cleared above. A flat unselected coin has no entry
        // intent or protective close; keep its cooldown current for future picks.
        if (!selected[c] && psize[c] <= 0.0f) continue;
        int touch_down = touch_ticks[tick_offset + 0];
        int touch_up = touch_ticks[tick_offset + 1];
        int entry_touch = short_side ? touch_up : touch_down;
        int band_tick = short_side
            ? int(ceil(upper * (1.0f + coin_initial_ema_distance_fraction)
                / price_step - 1.0e-6f))
            : int(floor(lower * (1.0f - coin_initial_ema_distance_fraction)
                / price_step + 1.0e-6f));
        bool coin_gate_initial = coin_override_or(
            coin_overrides, c, GATE_INITIAL_OVERRIDE_COL,
            gate_initial ? 1.0f : 0.0f
        ) > 0.5f;
        bool coin_gate_reentry = coin_override_or(
            coin_overrides, c, GATE_REENTRY_OVERRIDE_COL,
            gate_reentry ? 1.0f : 0.0f
        ) > 0.5f;
        bool initial_touch_controls = !coin_gate_initial || (short_side
            ? touch_down >= band_tick : touch_up <= band_tick);
        int initial_tick = initial_touch_controls ? entry_touch : band_tick;
        float initial_price = float(initial_tick) * price_step;
        // Rust sizes at the selected raw touch, then finalizes the entry tick.
        float initial_sizing_price = initial_touch_controls ? price_now : initial_price;
        float min_iq = initial_touch_controls
            ? as_type<float>(touch_min_qty_bits[k * C + c])
            : min_entry_qty(initial_price, qty_step, min_qty, min_cost, c_mult);
        float iq = fmax(min_iq, round_step(
            balance * allowed_coin_wel * coin_initial_qty_fraction
                / fmax(initial_sizing_price * c_mult, 1.0e-12f),
            qty_step
        ));
        bool flat = psize[c] <= 0.0f;
        bool partial = !flat && psize[c] < iq * 0.8f;
        float iq_partial = partial ? fmax(
            min_iq, aligned_qty_difference(iq, psize[c], qty_step)
        ) : 0.0f;
        float iq_effective = !flat && psize[c] < iq
            ? fmax(round_step(psize[c], qty_step), min_iq) : iq;
        float we = !flat && balance > 0.0f
            ? psize[c] * pprice[c] * c_mult / balance : 0.0f;
        float wer = we / fmax(allowed_coin_wel, 1.0e-12f);
        float entry_threshold = coin_entry_threshold_base + fmax(0.0f,
            volatility_1h[c] * coin_entry_threshold_v1h + volatility_1m[c] * coin_entry_threshold_v1m
                + wer * coin_entry_threshold_we);
        float entry_retracement = coin_entry_retracement_base + fmax(0.0f,
            volatility_1h[c] * coin_entry_retracement_v1h + volatility_1m[c] * coin_entry_retracement_v1m
                + wer * coin_entry_retracement_we);
        bool trailing_entry = entry_retracement > 0.0f;
        bool defer_entry = !flat && (
            tm_distance_deferred(coin_entry_threshold_base, entry_threshold, coin_entry_threshold_v1h,
                coin_entry_threshold_v1m, side.alpha_1h_coin[c], side.alpha_1m_coin[c],
                volatility_1h[c], volatility_1m[c])
            || tm_distance_deferred(coin_entry_retracement_base, entry_retracement, coin_entry_retracement_v1h,
                coin_entry_retracement_v1m, side.alpha_1h_coin[c], side.alpha_1m_coin[c],
                volatility_1h[c], volatility_1m[c]));
        bool retraced_entry = short_side
            ? min_since_max[c] < max_since_open[c]
                * (1.0f - entry_retracement)
            : max_since_min[c] > min_since_open[c]
                * (1.0f + entry_retracement);
        bool crossed_entry = short_side
            ? max_since_open[c] > pprice[c] * (1.0f + entry_threshold)
            : min_since_open[c] < pprice[c] * (1.0f - entry_threshold);
        bool entry_triggered = true;
        float reentry_target = fma(pprice[c], short_side ? entry_threshold : -entry_threshold, pprice[c]);
        if (trailing_entry) {
            if (entry_threshold <= 0.0f) {
                entry_triggered = entry_retracement > 0.0f
                    && retraced_entry;
                reentry_target = price_now;
            } else if (entry_retracement > 0.0f) {
                entry_triggered = crossed_entry && retraced_entry;
                reentry_target = fma(pprice[c], short_side
                    ? entry_threshold - entry_retracement
                    : -entry_threshold + entry_retracement, pprice[c]);
            }
        }
        bool reentry_is_touch = trailing_entry
            && entry_threshold <= 0.0f;
        int raw_reentry_tick = reentry_is_touch ? entry_touch
            : (short_side
                ? int(ceil(reentry_target / price_step - 1.0e-6f))
                : int(floor(reentry_target / price_step + 1.0e-6f)));
        if (!reentry_is_touch && tm_static_decimal_distance(config.decimal_entry_modifiers, coin_overrides, c, 0) && coin_entry_threshold_we == 0.0f
            && coin_entry_threshold_v1h == 0.0f && coin_entry_threshold_v1m == 0.0f
            && (!trailing_entry
                || tm_static_decimal_distance(config.decimal_entry_retracement_modifiers, coin_overrides, c, 1))) {
            int proven = canonical_gpu_relative_ticks(side.pprice_tick[c],
                tm_decimal_override(coin_overrides, c, 7, 1, config.decimals[1]),
                tm_decimal_override(coin_overrides, c, 11, 2, config.decimals[2]),
                !short_side, trailing_entry, short_side);
            if (proven >= 0) raw_reentry_tick = proven;
        }
        bool reentry_touch_controls = reentry_is_touch || (short_side
            ? touch_down >= raw_reentry_tick
            : touch_up <= raw_reentry_tick);
        int reentry_tick = reentry_touch_controls
            ? entry_touch : raw_reentry_tick;
        float reentry_sizing_price = reentry_touch_controls
            ? price_now : float(reentry_tick) * price_step;
        if (coin_gate_reentry) {
            bool band_controls = short_side
                ? band_tick >= reentry_tick : band_tick <= reentry_tick;
            if (band_controls) {
                reentry_tick = band_tick;
                reentry_sizing_price = float(band_tick) * price_step;
                reentry_touch_controls = false;
            }
        }
        float min_rq = reentry_touch_controls
            ? as_type<float>(touch_min_qty_bits[k * C + c])
            : min_entry_qty(reentry_sizing_price, qty_step, min_qty, min_cost, c_mult);
        float rq = fmax(iq_effective, fmax(min_rq, round_step(
            fmax(
                rounded_gpu_reentry_product(psize[c], coin_ddf, qty_step,
                    tm_decimal_override(coin_overrides, c, 4, 0, config.decimals[0])),
                balance * allowed_coin_wel * coin_initial_qty_fraction
                    / fmax(reentry_sizing_price * c_mult, 1.0e-12f)
            ),
            qty_step
        )));
        float uncropped_rq = rq;
        float we_if = (psize[c] * pprice[c] + rq * reentry_sizing_price)
            * c_mult / fmax(balance, 1.0e-9f);
        float crop_fraction = (allowed_coin_wel - we)
            / fmax(we_if - we, 1.0e-12f);
        float rq_crop = fmax(
            round_step(rq * crop_fraction, qty_step), min_rq
        );
        if (we_if > allowed_coin_wel * 1.01f && rq_crop < rq) rq = rq_crop;
        bool cap_hit = trailing_entry
            ? we > allowed_coin_wel * 0.999f
            : we >= allowed_coin_wel * 0.999f;
        bool reentry_ok = !flat && !partial && !cap_hit
            && reentry_tick > 1
            && (!trailing_entry || entry_triggered);
        float quantity = flat ? iq
            : (partial ? iq_partial : (reentry_ok ? rq : 0.0f));
        int candidate_entry_tick = flat || partial
            ? initial_tick : reentry_tick;
        float entry_price = float(candidate_entry_tick) * price_step;
        bool cooldown = !isfinite(coin_cooldown_min) || coin_cooldown_min > 0.0f
            && last_increase_k[c] > -1.0e19f
            && float(k) < last_increase_k[c] + coin_cooldown_min;
        bool initial_entry_allowed = !flat
            || (passes_multicoin_age(coin_settings, coin_offset, k, short_side)
                && (one_way_initial_blocked_mask & (1ul << ulong(c))) == 0ul);
        if (defer_entry || !entries_enabled || !selected[c] || !initial_entry_allowed
            || cooldown || balance <= 0.0f
            || coin_initial_qty_fraction <= 0.0f || candidate_entry_tick <= 1) {
            quantity = 0.0f;
        }
        // finalize_next_entry crops and enforces the minimum again at the
        // executable price, after strategy sizing at the raw touch.
        if (quantity > 0.0f) {
            float final_min = min_entry_qty(
                entry_price, qty_step, min_qty, min_cost, c_mult
            );
            if ((psize[c] * pprice[c] + quantity * entry_price) * c_mult
                / fmax(balance, 1.0e-9f) > allowed_coin_wel * 1.01f) {
                float headroom = (
                    allowed_coin_wel * balance - psize[c] * pprice[c] * c_mult
                ) / fmax(entry_price * c_mult, 1.0e-12f);
                quantity = round_step(headroom, qty_step);
            }
            quantity = fmax(quantity, final_min);
        }
        float strategy_quantity = quantity;
        bool reentry_cropped = strategy_quantity < uncropped_rq;
        int candidate_order_type = flat
            ? (short_side ? 11 : 0)
            : (partial
                ? (short_side ? 12 : 1)
                : (trailing_entry
                    ? (short_side
                        ? (reentry_cropped ? 14 : 13)
                        : (reentry_cropped ? 3 : 2))
                    : (short_side
                        ? (reentry_cropped ? 16 : 15)
                        : (reentry_cropped ? 5 : 4))));
        bool candidate_entry_market = quantity > 0.0f
            && should_use_ordinary_market_execution(
                candidate_entry_tick, !short_side, price_now, price_step,
                market_orders_allowed, market_order_near_touch_fraction
            );
        float executable_entry_price = candidate_entry_market
            ? price_now : entry_price;
        float executable_entry_min = min_entry_qty(
            executable_entry_price,
            qty_step, min_qty, min_cost, c_mult
        );
        // Exact Rust sizes the immutable strategy order first. Promotion to a
        // short market entry may require a larger executable-touch minimum.
        if (short_side && candidate_entry_market && quantity > 0.0f
            && quantity < executable_entry_min) {
            quantity = executable_entry_min;
        }
        entry_qty[c] = quantity;
        entry_strategy_qty[c] = strategy_quantity;
        entry_tick[c] = candidate_entry_tick;
        entry_order_type[c] = candidate_order_type;
        entry_market[c] = candidate_entry_market && quantity > 0.0f;
        if (quantity > 0.0f) {
            entry_gen_balance[c] = balance;
            entry_gen_allowed_wel[c] = allowed_coin_wel;
            entry_gen_market_price[c] = price_now;
            entry_gen_psize[c] = psize[c];
            entry_gen_pprice[c] = pprice[c];
            side.entry_gen_pprice_tick[c] = side.pprice_tick[c];
            entry_gen_initial_price[c] = initial_sizing_price;
            entry_gen_touch_tick[c] = entry_touch;
        }
        if (!side.sequential_entries[c] && quantity > 0.0f) {
            entry_recursive_mode[c] = true;
        }
        minimum_entry[c] = executable_entry_min;
        entry_candidate[c] = quantity > 0.0f;
        contribution[c] = quantity > 0.0f
            ? quantity * executable_entry_price * c_mult / balance : 0.0f;

        // Exact Rust keeps only the largest protective reducer for a
        // position before allocating its ordinary close ladder.
        float raw_twel_reducer_qty = twel_close_qty[c];
        int twel_reducer_tick = twel_close_tick[c];
        float twel_reducer_price = float(twel_reducer_tick) * price_step;
        bool twel_reducer_market = raw_twel_reducer_qty > 0.0f
            && should_use_ordinary_market_execution(
                twel_reducer_tick, short_side, price_now, price_step,
                market_orders_allowed, market_order_near_touch_fraction
            );
        if (twel_reducer_market) {
            raw_twel_reducer_qty = resize_market_close_qty(
                raw_twel_reducer_qty, psize[c], price_now,
                qty_step, min_qty, min_cost, c_mult
            );
        }
        float twel_reducer_exec_price = twel_reducer_market
            ? price_now : twel_reducer_price;
        float wel_reducer_qty = 0.0f;
        int wel_reducer_tick = 0;
        float wel_target = allowed_coin_wel
            * coin_wel_enforcer_threshold_ratio;
        if (coin_wel_enforcer_enabled
            && coin_wel_enforcer_threshold_ratio > 0.0f
            && balance > 0.0f && psize[c] > 0.0f && pprice[c] > 0.0f
            && wel_target > 0.0f && we > wel_target) {
            wel_reducer_tick = short_side ? touch_down : touch_up;
            float wel_reducer_price = float(wel_reducer_tick) * price_step;
            wel_reducer_qty = exposure_reducer_qty(
                psize[c], pprice[c], balance, wel_target,
                wel_reducer_price, qty_step, min_qty, min_cost, c_mult
            );
        }
        // Recursive strategy generation reserves the original passive WEL
        // request.  Market execution may enlarge the emitted candidate to an
        // executable-touch minimum, but that policy sizing must not alter the
        // immutable strategy ladder reconstructed from the remaining size.
        float strategy_wel_reducer_qty = wel_reducer_qty;
        bool wel_reducer_market = wel_reducer_qty > 0.0f
            && should_use_ordinary_market_execution(
                wel_reducer_tick, short_side, price_now, price_step,
                market_orders_allowed, market_order_near_touch_fraction
            );
        float wel_reducer_exec_price = float(wel_reducer_tick) * price_step;
        float close_threshold = coin_close_threshold_base
            + wer * coin_close_threshold_we
            + volatility_1h[c] * coin_close_threshold_v1h
            + volatility_1m[c] * coin_close_threshold_v1m;
        float close_retracement = coin_close_retracement_base + fmax(0.0f,
            volatility_1h[c] * coin_close_retracement_v1h + volatility_1m[c] * coin_close_retracement_v1m);
        bool trailing_close = close_retracement > 0.0f;
        bool defer_close = tm_distance_deferred(coin_close_retracement_base, close_retracement,
            coin_close_retracement_v1h, coin_close_retracement_v1m, side.alpha_1h_coin[c], side.alpha_1m_coin[c],
            volatility_1h[c], volatility_1m[c]);
        bool retraced_close = short_side
            ? max_since_min[c] > min_since_open[c]
                * (1.0f + close_retracement)
            : min_since_max[c] < max_since_open[c]
                * (1.0f - close_retracement);
        bool crossed_close = short_side
            ? min_since_open[c] < pprice[c]
                * (1.0f - close_threshold)
            : max_since_open[c] > pprice[c]
                * (1.0f + close_threshold);
        bool close_triggered = true;
        float close_target = fma(pprice[c],
            short_side ? -close_threshold : close_threshold, pprice[c]);
        if (trailing_close) {
            if (close_threshold <= 0.0f) {
                close_triggered = close_retracement > 0.0f
                    && retraced_close;
                close_target = price_now;
            } else if (close_retracement > 0.0f) {
                close_triggered = crossed_close && retraced_close;
                close_target = fma(pprice[c], short_side
                    ? -close_threshold + close_retracement
                    : close_threshold - close_retracement, pprice[c]);
            }
        }
        int close_touch = short_side ? touch_down : touch_up;
        int target_close_tick = short_side
            ? int(floor(close_target / price_step + 1.0e-6f))
            : int(ceil(close_target / price_step - 1.0e-6f));
        side.close_grid_proven_target_tick[c] = 0;
        if (!(trailing_close && close_threshold <= 0.0f)
            && tm_static_decimal_distance(config.decimal_close_modifiers, coin_overrides, c, 2)
            && coin_close_threshold_we == 0.0f && coin_close_threshold_v1h == 0.0f
            && coin_close_threshold_v1m == 0.0f
            && (!trailing_close
                || tm_static_decimal_distance(config.decimal_close_retracement_modifiers, coin_overrides, c, 3))) {
            int proven = canonical_gpu_relative_ticks(side.pprice_tick[c],
                tm_decimal_override(coin_overrides, c, 16, 3, config.decimals[3]),
                tm_decimal_override(coin_overrides, c, 20, 4, config.decimals[4]),
                short_side, trailing_close, !short_side);
            if (proven >= 0) {
                target_close_tick = proven;
                // A static grid keeps the same target as each rung reduces size.
                side.close_grid_proven_target_tick[c] = proven;
            }
        }
        bool close_touch_controls = (trailing_close
            && close_threshold <= 0.0f) || (short_side
                ? close_touch < target_close_tick
                : close_touch > target_close_tick);
        int candidate_close_tick = close_touch_controls
            ? touch_nearest_ticks[k * C + c] : target_close_tick;
        float close_price = float(candidate_close_tick) * price_step;
        float minimum_close = close_touch_controls
            ? as_type<float>(touch_min_qty_bits[k * C + c])
            : min_entry_qty(
                close_price, qty_step, min_qty, min_cost, c_mult
            );
        int minimum_close_relation = close_touch_controls
            ? touch_min_qty_relation[k * C + c] : 0;
        float close_pct = trailing_close ? coin_close_qty_fraction
            : (coin_close_threshold_we == 0.0f
                ? 1.0f : coin_close_qty_fraction);
        float clip = calc_close_qty(
            psize[c], pprice[c], balance, allowed_coin_wel,
            minimum_close, minimum_close_relation, close_pct,
            qty_step, c_mult
        );
        close_qty[c] = psize[c] > 0.0f && close_price > 0.0f
                && !defer_close && (!trailing_close || close_triggered)
            ? clip : 0.0f;
        close_tick[c] = candidate_close_tick;
        if (!trailing_close && close_qty[c] > 0.0f) {
            // Preserve the passive recursive strategy snapshot. On the next
            // candle it alone decides whether the full suffix is emitted;
            // ordinary market promotion is applied only after that decision.
            close_reconstruct_after_reducer[c] = true;
            close_recursive_mode[c] = true;
            close_gen_balance[c] = balance;
            close_gen_allowed_wel[c] = allowed_coin_wel;
            close_gen_market_price[c] = price_now;
            close_grid_gen_psize[c] = psize[c];
            close_grid_max_rungs[c] = 500;
        }
        close_market[c] = close_qty[c] > 0.0f
            && should_use_ordinary_market_execution(
                candidate_close_tick, short_side, price_now, price_step,
                market_orders_allowed, market_order_near_touch_fraction
            );
        if (close_market[c]) {
            close_qty[c] = resize_market_close_qty(
                close_qty[c], psize[c], price_now,
                qty_step, min_qty, min_cost, c_mult
            );
            minimum_close = min_entry_qty(
                price_now, qty_step, min_qty, min_cost, c_mult
            );
            minimum_close_relation = 0;
        }
#if PASSIVBOT_TM_CLOSE_ADMISSION
        if (close_admission_enabled) {
            thread TmCloseAdmission& source = side.close_admission[c];
            source.valid = psize[c] > 0.0f;
            source.trailing = trailing_close;
            source.defer_ordinary = defer_close;
            source.expanded = false;
            source.context = TmCloseGridContext{
                short_side,
                fmax(round_step(psize[c] - strategy_wel_reducer_qty, qty_step), 0.0f),
                pprice[c], balance, allowed_coin_wel,
                touch_down, touch_up, touch_nearest_ticks[k * C + c],
                as_type<float>(touch_min_qty_bits[k * C + c]),
                touch_min_qty_relation[k * C + c],
                coin_close_qty_fraction, coin_close_threshold_base, coin_close_threshold_we,
                coin_close_threshold_v1h, coin_close_threshold_v1m,
                volatility_1h[c], volatility_1m[c],
                qty_step, price_step, min_qty, min_cost, c_mult,
                strategy_wel_reducer_qty > 0.0f ? wel_reducer_tick : 0,
                strategy_wel_reducer_qty, strategy_wel_reducer_qty > 0.0f ? 499 : 500,
                price_now, market_orders_allowed, market_order_near_touch_fraction, psize[c],
                side.close_grid_proven_target_tick[c]
            };
            source.ordinary = {close_tick[c], float(close_tick[c]) * price_step,
                close_qty[c], close_market[c]};
            source.reducers[0] = {wel_reducer_tick, float(wel_reducer_tick) * price_step,
                strategy_wel_reducer_qty, wel_reducer_market};
            source.reducers[1] = {twel_reducer_tick, twel_reducer_price,
                raw_twel_reducer_qty, twel_reducer_market};
            source.reducers[2] = {0, 0.0f, 0.0f, false};
            source.unstuck_policy_enabled = false;
#if PASSIVBOT_UNSTUCK_ENABLED
            source.unstuck_policy_enabled = coin_override_or(
                coin_overrides, c, 28, config.unstuck_enabled ? 1.0f : 0.0f) > 0.5f;
            if (source.valid && source.unstuck_policy_enabled && twel > 0.0f && allowed_coin_wel > 0.0f) {
                if (!propose_tm_unstuck_close(source, side, config, account, coin_overrides, c)) {
                    account.realized_decay_valid = false;
                    return;
                }
            }
#endif
            // The account-wide stage owns priority, selection and sizing.
            continue;
        }
#endif

        // calc_closes_long/short generates WEL as the first strategy close,
        // then merges the following recursive group when both quantize to
        // the same tick.  Preserve that passive prefix until the completed
        // group is known; ordinary market sizing is a later policy step and
        // must see the merged quantity once, not resize WEL independently.
        float strategy_grid_psize = fmax(
            round_step(psize[c] - strategy_wel_reducer_qty, qty_step),
            0.0f
        );
        close_grid_prefix_qty[c] = strategy_wel_reducer_qty;
        close_grid_prefix_tick[c] = strategy_wel_reducer_qty > 0.0f
            ? wel_reducer_tick : 0;
        int strategy_grid_rung_limit = strategy_wel_reducer_qty > 0.0f
            ? 499 : 500;
        CloseGroup merged_wel;
        bool strategy_wel_merged = false;
        if (!defer_close && !trailing_close
            && strategy_wel_reducer_qty > 0.0f
            && strategy_grid_psize > 0.0f) {
            TmCloseGridContext wel_grid_context = TmCloseGridContext{
                short_side,
                strategy_grid_psize,
                pprice[c],
                balance,
                allowed_coin_wel,
                touch_down,
                touch_up,
                touch_nearest_ticks[k * C + c],
                as_type<float>(touch_min_qty_bits[k * C + c]),
                touch_min_qty_relation[k * C + c],
                coin_close_qty_fraction,
                coin_close_threshold_base,
                coin_close_threshold_we,
                coin_close_threshold_v1h,
                coin_close_threshold_v1m,
                volatility_1h[c],
                volatility_1m[c],
                qty_step,
                price_step,
                min_qty,
                min_cost,
                c_mult,
                wel_reducer_tick,
                strategy_wel_reducer_qty,
                strategy_grid_rung_limit,
                price_now,
                market_orders_allowed,
                market_order_near_touch_fraction,
                psize[c], side.close_grid_proven_target_tick[c]
            };
            bool has_next_fill_tick = next_fill_ticks != nullptr
                && (next_fill_valid_mask & (1ul << ulong(c))) != 0ul;
            int next_fill_tick = has_next_fill_tick ? next_fill_ticks[c] : 0;
            bool strategy_closes_expanded = tm_close_ladder_would_expand_next_bar(
                wel_grid_context, wel_reducer_tick, strategy_wel_reducer_qty,
                has_next_fill_tick, next_fill_tick
            );
            strategy_wel_merged = strategy_closes_expanded
                && merged_tm_wel_prefix_group(wel_grid_context, merged_wel);
        }
        if (strategy_wel_merged) {
            // Same-tick merge preserves CloseAutoReduceWel* with the combined
            // quantity; the remaining ordinary ladder skips the merged prefix.
            wel_reducer_qty = merged_wel.qty;
        }
        if (wel_reducer_market && wel_reducer_qty > 0.0f) {
            wel_reducer_qty = resize_market_close_qty(
                wel_reducer_qty, psize[c], price_now,
                qty_step, min_qty, min_cost, c_mult
            );
            wel_reducer_exec_price = price_now;
        }

        // Exact Rust finalizes protective reducers after reserving an
        // independently valid ordinary trailing close.  That can
        // change the winning reducer at min-quantity/dust boundaries.
        bool ordinary_can_accompany_reducer = wel_reducer_qty <= 0.0f
            && trailing_close && close_qty[c] > 0.0f;
        float finalized_wel_reducer_qty = finalized_reducer_qty(
            psize[c], wel_reducer_qty,
            wel_reducer_exec_price,
            qty_step, min_qty, min_cost, c_mult
        );
        float finalized_twel_reducer_qty = ordinary_can_accompany_reducer
            ? finalized_reducer_qty_with_ordinary(
                psize[c], raw_twel_reducer_qty, twel_reducer_exec_price,
                close_qty[c], minimum_close, minimum_close_relation,
                qty_step, min_qty, min_cost, c_mult
            )
            : finalized_reducer_qty(
                psize[c], raw_twel_reducer_qty, twel_reducer_exec_price,
                qty_step, min_qty, min_cost, c_mult
            );
        bool use_twel = finalized_twel_reducer_qty
            > finalized_wel_reducer_qty;
        float exposure_reducer_qty = use_twel
            ? raw_twel_reducer_qty : wel_reducer_qty;
        int exposure_reducer_tick = use_twel
            ? twel_reducer_tick : wel_reducer_tick;
        float reducer_qty = exposure_reducer_qty;
        int reducer_tick = exposure_reducer_tick;
        bool reducer_market = use_twel ? twel_reducer_market : wel_reducer_market;
        if (reducer_qty > 0.0f && reducer_tick > 0) {
            float reducer_price = float(reducer_tick) * price_step;
            float reducer_exec_price = reducer_market
                ? price_now : reducer_price;
            float reducer_min = min_entry_qty(
                reducer_exec_price, qty_step, min_qty, min_cost, c_mult
            );
            if (use_twel && wel_reducer_qty <= 0.0f
                && trailing_close && close_qty[c] > 0.0f) {
                float ordinary_qty = close_qty[c];
                if (ordinary_qty + reducer_qty > psize[c]) {
                    ordinary_qty = fmax(
                        round_step(psize[c] - reducer_qty, qty_step),
                        0.0f
                    );
                }
                bool ordinary_below_minimum = ordinary_qty
                        < minimum_close
                    || (ordinary_qty == minimum_close
                        && minimum_close_relation > 0);
                if (!ordinary_below_minimum) {
                    float remainder = fmax(
                        round_step(
                            psize[c] - reducer_qty - ordinary_qty,
                            qty_step
                        ),
                        0.0f
                    );
                    float minimum_any = fmin(
                        minimum_close, reducer_min
                    );
                    if (remainder > 0.0f
                        && remainder < minimum_any) {
                        ordinary_qty = fmin(
                            psize[c] - reducer_qty,
                            round_step(
                                ordinary_qty + remainder, qty_step
                            )
                        );
                    }
                    secondary_close_qty[c] = ordinary_qty;
                    secondary_close_tick[c] = close_tick[c];
                    secondary_close_market[c] = close_market[c];
                }
            } else if (!defer_close && !trailing_close) {
                // Preserve the immutable ordinary ladder around the selected
                // external reducer, reserving only its strategy WEL prefix.
                float reserved_grid_qty = strategy_wel_reducer_qty;
                close_reconstruct_after_reducer[c] = true;
                close_gen_balance[c] = balance;
                close_gen_allowed_wel[c] = allowed_coin_wel;
                close_grid_gen_psize[c] = fmax(
                    round_step(
                        psize[c] - reserved_grid_qty, qty_step
                    ),
                    0.0f
                );
                close_grid_max_rungs[c] = reserved_grid_qty > 0.0f
                    ? 499 : 500;
            }
            if (secondary_close_qty[c] <= 0.0f) {
                float remainder = fmax(
                    round_step(psize[c] - reducer_qty, qty_step),
                    0.0f
                );
                if (remainder > 0.0f && remainder < reducer_min) {
                    reducer_qty = psize[c];
                }
            }
            close_qty[c] = reducer_qty;
            close_tick[c] = reducer_tick;
            close_market[c] = reducer_market;
            if (reducer_market) {
                // Generation-time executable-touch sizing remains
                // authoritative for both trailing and recursive protective
                // closes. Recursive ordinary generation already captures
                // this snapshot above; trailing reducers need it persisted
                // here before next-candle dust allocation as well.
                close_gen_market_price[c] = price_now;
            }
            // This flag identifies any protective reducer to the recursive
            // fill/reconstruction path; unstuck has its own orthogonal flag
            // for realized-loss allowance semantics.
            close_is_exposure_reducer[c] = true;
        }
    }
    side.entry_deferred_twel_gate = false;
    if (twel_entry_gate_enabled) {
        for (int c = 0; c < C; ++c) {
            if (entry_candidate[c] && entry_recursive_mode[c]) {
                side.entry_deferred_twel_gate = true;
                break;
            }
        }
    }

    if (!side.entry_deferred_twel_gate) {
        float gated_twel = twel;
        if (isfinite(twel_threshold) && twel_threshold > 0.0f) {
            gated_twel = fmin(twel, twel * twel_threshold);
        }
        float total_cap = twel_entry_gate_enabled
            ? gated_twel - 1.0e-7f : INFINITY;
        float proposed_twe = current_twe;
        bool has_entry = false;
        for (int c = 0; c < C; ++c) {
            if (entry_candidate[c]) {
                has_entry = true;
                proposed_twe += contribution[c];
            }
        }
        bool already_full = current_twe >= total_cap;
        bool needs_trim = proposed_twe >= total_cap;
#if PASSIVBOT_TM_PRECISE_TWEL
        // Match gate_entries_by_twel_deterministic's strict exposure check.
        // Never mix a widened cap with float position costs or vice versa.
        bool precise = has_entry && twel_entry_gate_enabled && side.exposure.valid
            && account.precise_balance > 0.0;
        double used = 0.0;
        double proposed = 0.0;
        double cap = (side.exposure.limit - 1.0e-12) * account.precise_balance;
        for (int c = 0; precise && c < C; ++c) {
            used += side.exposure.cost[c];
            if (!entry_candidate[c]) continue;
            int units = tm_units(entry_qty[c], coin_settings[c * COIN_COLS]);
            if (entry_market[c] || units <= 0) {
                precise = false;
                break;
            }
            proposed += double(units) * double(entry_tick[c])
                * tm_double(coin_settings + C * COIN_COLS + c * 4);
        }
        if (precise) {
            already_full = used >= cap;
            needs_trim = used + proposed >= cap;
        }
#endif
        if (already_full) {
            for (int c = 0; c < C; ++c) entry_qty[c] = 0.0f;
        } else if (needs_trim) {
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
                        : price_now - entry_price)
                        / fmax(price_now, 1.0e-12f);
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
#if PASSIVBOT_TM_PRECISE_TWEL
                if (precise) {
                    float step = coin_settings[best * COIN_COLS];
                    double unit_cost = double(entry_tick[best])
                        * tm_double(coin_settings + C * COIN_COLS + best * 4);
                    int units = tm_units(entry_qty[best], step);
                    if (used + double(units) * unit_cost < cap) {
                        used += double(units) * unit_cost;
                        continue;
                    }
                    // Search whole venue units. Equality is never admissible.
                    int lo = 0, hi = units;
                    while (hi - lo > 1) {
                        int mid = lo + (hi - lo) / 2;
                        if (used + double(mid) * unit_cost < cap) lo = mid;
                        else hi = mid;
                    }
                    // The configured minimum can be one ULP above its step
                    // product. Compare the selected counts for this one trim.
                    int offset = best * COIN_COLS;
                    float minimum_steps;
                    min_entry_qty(
                        float(entry_tick[best]) * coin_settings[offset + 1], step,
                        coin_settings[offset + 2], coin_settings[offset + 3],
                        coin_settings[offset + 4], &minimum_steps
                    );
                    float partial = float(lo) * step;
                    entry_qty[best] = float(lo) >= minimum_steps
                        && tm_units(partial, step) == lo ? partial : 0.0f;
                } else
#endif
                {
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
                    float room_cost = fmax(
                        (total_cap - running_twe) * balance, 0.0f
                    );
                    float partial = floor_step(
                        room_cost / fmax(price * c_mult, 1.0e-12f), qty_step
                    );
                    entry_qty[best] = partial + 1.0e-6f >= minimum_entry[best]
                        ? partial : 0.0f;
                }
                for (int c = 0; c < C; ++c) {
                    if (entry_candidate[c] && !processed[c]) {
                        entry_qty[c] = 0.0f;
                    }
                }
                break;
            }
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
            close_is_exposure_reducer[c] = false;
            close_reconstruct_after_reducer[c] = false;
            close_recursive_mode[c] = false;
            close_grid_gen_psize[c] = 0.0f;
            close_grid_prefix_qty[c] = 0.0f;
            close_gen_market_price[c] = 0.0f;
            close_grid_prefix_tick[c] = 0;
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

// A temporal dispatch boundary preserves the entire candidate replay. Output
// finalization runs only at its actual end step; partial chunks never become scores.
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
struct TrailingMartingaleMulticoinReplayState {
    TrailingMartingaleMulticoinSideState side;
    JointPortfolioAccount account;
    TrailingMartingaleMulticoinFillState fills;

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
kernel void passivbot_tm_multicoin_replay_state_bytes(device uint* result) {
    result[0] = sizeof(TrailingMartingaleMulticoinReplayState);
}
struct TrailingMartingaleMulticoinFusedReplayState {
    TrailingMartingaleMulticoinReplayState common;
    TrailingMartingaleMulticoinSideState short_side;
};
kernel void passivbot_tm_multicoin_fused_replay_state_bytes(device uint* result) {
    result[0] = sizeof(TrailingMartingaleMulticoinFusedReplayState);
}

#endif

inline void passivbot_trailing_martingale_multicoin_fused_impl(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant int* touch_nearest_ticks,
    constant int* touch_min_qty_bits,
    constant int* touch_min_qty_relation,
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
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
    device TrailingMartingaleMulticoinFusedReplayState* replay_states,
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
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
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
    const TrailingMartingaleMulticoinSideConfig long_config =
        load_trailing_martingale_multicoin_side_config(params, po);
    const TrailingMartingaleMulticoinSideConfig short_config =
        load_trailing_martingale_multicoin_side_config(
            params, po + PARAM_COLS
        );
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
    device TrailingMartingaleMulticoinSideState& long_side = replay_states[b].common.side;
    device TrailingMartingaleMulticoinSideState& short_side = replay_states[b].short_side;
    const bool init_side_state = begin_k == 1;
#else
    PASSIVBOT_GPU_SIDE_STATE(TrailingMartingaleMulticoinSideState, long_side, 0);
    PASSIVBOT_GPU_SIDE_STATE(TrailingMartingaleMulticoinSideState, short_side, 1);
    const bool init_side_state = begin_k <= 1;
#endif
    if (init_side_state) {
        init_trailing_martingale_multicoin_side_state(
            long_side, long_config, coin_settings ORGANILLO_PASS,
            long_coin_overrides, C
        );
        init_trailing_martingale_multicoin_side_state(
            short_side, short_config, coin_settings ORGANILLO_PASS,
            short_coin_overrides, C
        );
    }

    const float starting_balance = run_settings[0];
    const float liquidation_floor = run_settings[1];
    const float interval_ms = run_settings[2];
    const float long_score_hysteresis = fmax(run_settings[4], 0.0f);
    const float short_score_hysteresis = fmax(run_settings[20], 0.0f);
    const bool loss_gate_enabled = !PASSIVBOT_TM_LOSS_GATE_DISABLED
        && run_settings[16] > 0.5f;
    const float loss_gate_max_drawdown_fraction = params[po + 64];
    const float market_order_slippage_fraction = fmax(run_settings[7], 0.0f);
    const bool long_hsl_panic_market = run_settings[8] > 0.5f;
    const bool short_hsl_panic_market = run_settings[9] > 0.5f;
    const bool hedge_mode = run_settings[10] > 0.5f;
    const bool market_orders_allowed = run_settings[11] > 0.5f;
    const float market_order_near_touch_fraction =
        fmax(run_settings[12], 0.0f);
    const bool filter_by_min_effective_cost_long = run_settings[13] > 0.5f;
    const bool filter_by_min_effective_cost_short = run_settings[17] > 0.5f;
    const bool close_admission_enabled = loss_gate_enabled
        || tm_unstuck_policy_active(long_config, long_coin_overrides, C)
        || tm_unstuck_policy_active(short_config, short_coin_overrides, C);
    const bool long_activation = run_settings[18] > 0.5f;
    const bool short_activation = run_settings[19] > 0.5f;

    JointPortfolioAccount account = init_joint_portfolio_account(
        starting_balance
    );
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    account.core = init_core_gpu(starting_balance, max(max(global_warmup, 1) + 1, requested_start_k));
#endif
    TrailingMartingaleMulticoinFillState fills =
        init_trailing_martingale_multicoin_fill_state();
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



#if PASSIVBOT_TM_MULTICOIN_CHUNKED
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
    configure_joint_realized_memory(account, params[po + 63],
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
            long_coin_overrides, C, 24, 25, long_config.allowance_fraction
        );
        prepare_coin_hsl_budgets(
            short_side.coin_hsl, (PASSIVBOT_HSL_COIN_SCOPES && short_config.coin_hsl_mode),
            short_config.scale_hsl_budget, short_config.twel,
            wallet_exposure_denominator_n_positions(
                short_config.n_positions, short_side.max_tradable_seen),
            short_coin_overrides, C, 24, 25, short_config.allowance_fraction
        );
        bool long_fill = process_tm_multicoin_side_fills(
            market_execution_ticks,
            long_side, long_config, account, fills,
            bars, fill_ticks, touch_ticks, touch_nearest_ticks,
            touch_min_qty_bits, touch_min_qty_relation,
            coin_settings ORGANILLO_PASS, long_coin_overrides,
            coin_fill_counts,
            int(b), k, C, false, alive,
            collect_coin_fill_counts, close_admission_enabled, market_orders_allowed,
            market_order_slippage_fraction,
            market_order_near_touch_fraction,
            long_hsl_panic_market,
            &short_side.hsl, tm_multicoin_side_has_position(short_side, C)
        );
        bool short_fill = process_tm_multicoin_side_fills(
            market_execution_ticks,
            short_side, short_config, account, fills,
            bars, fill_ticks, touch_ticks, touch_nearest_ticks,
            touch_min_qty_bits, touch_min_qty_relation,
            coin_settings ORGANILLO_PASS, short_coin_overrides,
            coin_fill_counts,
            int(b), k, C, true, alive,
            collect_coin_fill_counts, close_admission_enabled, market_orders_allowed,
            market_order_slippage_fraction,
            market_order_near_touch_fraction,
            short_hsl_panic_market,
            &long_side.hsl, tm_multicoin_side_has_position(long_side, C)
        );
        bool any_fill = long_fill || short_fill;

        update_tm_multicoin_side_indicators(
            long_side, long_config, bars, hour_log_ranges,
            coin_settings ORGANILLO_PASS, k, C, long_coin_overrides,
            bootstrap_counts + int(b) * 2 * C * 10,
            k > max(global_warmup, 1) && k >= requested_start_k
        );
        update_tm_multicoin_side_indicators(
            short_side, short_config, bars, hour_log_ranges,
            coin_settings ORGANILLO_PASS, k, C, short_coin_overrides,
            bootstrap_counts + (int(b) * 2 + 1) * C * 10,
            k > max(global_warmup, 1) && k >= requested_start_k
        );
        int long_tradable_count = count_tm_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, long_coin_overrides, k, C, false, long_side.psize
        );
        int short_tradable_count = count_tm_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, short_coin_overrides, k, C, true, short_side.psize
        );
#ifdef PASSIVBOT_ORGANILLO
        // Rust's TWEL repair denominator counts GracefulStop symbols.
        const int long_twel_tradable_count = count_tm_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, long_coin_overrides, k, C, false, long_side.psize, false
        );
        const int short_twel_tradable_count = count_tm_multicoin_tradable_coins(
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
            && (long_entry_capacity || tm_multicoin_side_has_position(long_side, C));
        const bool short_entry_capacity = short_config.twel > 0.0f
            && short_effective_n_positions > 0 && short_side.max_tradable_seen > 0;
        const bool short_entries_enabled = short_activation && short_entry_capacity;
        const bool short_can_generate = alive && past_activation_guard
            && (short_entry_capacity || tm_multicoin_side_has_position(short_side, C));
        equity_started = equity_started
            || long_can_generate || short_can_generate;
#ifdef PASSIVBOT_ORGANILLO
        if (!equity_started && alive && past_activation_guard) {
            equity_started = (long_config.n_positions > 0 && long_config.twel > 0.0f
                && count_tm_multicoin_tradable_coins(
                    bars, coin_settings ORGANILLO_PASS, long_coin_overrides, k, C, false, long_side.psize, false) > 0)
                || (short_config.n_positions > 0 && short_config.twel > 0.0f
                && count_tm_multicoin_tradable_coins(
                    bars, coin_settings ORGANILLO_PASS, short_coin_overrides, k, C, true, short_side.psize, false) > 0);
        }
#endif
#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        if (alive && !post_fill_balance_depleted && past_activation_guard) {
            update_exposure_rms_budgets(exposure_rms, bars, coin_settings, long_coin_overrides,
                k, C, long_effective_n_positions, false, long_config.twel, 24);
            update_exposure_rms_budgets(exposure_rms, bars, coin_settings, short_coin_overrides,
                k, C, short_effective_n_positions, true, short_config.twel, 24);
        }
#endif

        // Observe current HSL before its consumers construct the next orders.
#if !PASSIVBOT_HSL_DISABLED
        const float hsl_equity = joint_portfolio_equity(
            account,
            accumulate_tm_multicoin_side_unrealized_pnl(
                long_side, bars, coin_settings ORGANILLO_PASS, k, C, false, 0.0f),
            accumulate_tm_multicoin_side_unrealized_pnl(
                short_side, bars, coin_settings ORGANILLO_PASS, k, C, true, 0.0f)
        );
        // Completed-close liquidation remains an end(k) observation even
        // when an earlier start(k) fill occurred in this candle.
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
            bool hsl_valid = update_tm_multicoin_dual_side_hsl(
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
            tm_multicoin_side_has_position(long_side, C);
        const bool short_has_position =
            tm_multicoin_side_has_position(short_side, C);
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
            compute_tm_multicoin_one_way_initial_blocks(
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
                if (!update_tm_multicoin_side_selection(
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
            int long_next_fill_ticks[MAX_COINS];
            ulong long_next_fill_valid_mask = 0ul;
            if (!close_admission_enabled && k + 1 < T) {
                for (int c = 0; c < C; ++c) {
                    if (long_side.psize[c] <= 0.0f
                        || k + 1 < int(coin_settings[c * COIN_COLS + 8])
                        || k + 1 > int(coin_settings[c * COIN_COLS + 7])) {
                        continue;
                    }
                    int offset = ((k + 1) * C + c) * 4;
                    if (finite_positive(bars[offset])
                        && finite_positive(bars[offset + 1])
                        && finite_positive(bars[offset + 2])) {
                        int ticks = ((k + 1) * C + c) * 2;
                        long_next_fill_ticks[c] = fill_ticks[ticks];
                        long_next_fill_valid_mask |= (1ul << ulong(c));
                    }
                }
            }
            generate_tm_multicoin_side_orders(
                long_side, long_config, account,
                bars, touch_ticks, touch_nearest_ticks,
                touch_min_qty_bits, touch_min_qty_relation,
                coin_settings ORGANILLO_PASS, long_coin_overrides,
                k, C, false, long_entries_enabled, long_twel_tradable_count,
                long_effective_n_positions, long_hsl_mode,
                close_admission_enabled, market_orders_allowed,
                market_order_near_touch_fraction, long_one_way_order_blocked_mask,
                long_next_fill_ticks, long_next_fill_valid_mask
            );
        }
        if (short_can_generate) {
            if (short_entries_enabled) {
                if (!update_tm_multicoin_side_selection(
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
            int short_next_fill_ticks[MAX_COINS];
            ulong short_next_fill_valid_mask = 0ul;
            if (!close_admission_enabled && k + 1 < T) {
                for (int c = 0; c < C; ++c) {
                    if (short_side.psize[c] <= 0.0f
                        || k + 1 < int(coin_settings[c * COIN_COLS + 8])
                        || k + 1 > int(coin_settings[c * COIN_COLS + 7])) {
                        continue;
                    }
                    int offset = ((k + 1) * C + c) * 4;
                    if (finite_positive(bars[offset])
                        && finite_positive(bars[offset + 1])
                        && finite_positive(bars[offset + 2])) {
                        int ticks = ((k + 1) * C + c) * 2;
                        short_next_fill_ticks[c] = fill_ticks[ticks + 1];
                        short_next_fill_valid_mask |= (1ul << ulong(c));
                    }
                }
            }
            generate_tm_multicoin_side_orders(
                short_side, short_config, account,
                bars, touch_ticks, touch_nearest_ticks,
                touch_min_qty_bits, touch_min_qty_relation,
                coin_settings ORGANILLO_PASS, short_coin_overrides,
                k, C, true, short_entries_enabled, short_twel_tradable_count,
                short_effective_n_positions, short_hsl_mode,
                close_admission_enabled, market_orders_allowed,
                market_order_near_touch_fraction, short_one_way_order_blocked_mask,
                short_next_fill_ticks, short_next_fill_valid_mask
            );
        }

        if (!account.realized_decay_valid) {
            scalars[int(b) * FUSED_SCALAR_COLS + 9] = -8.0f;
            return;
        }
#if PASSIVBOT_TM_CLOSE_ADMISSION
        if (close_admission_enabled && (long_can_generate || short_can_generate)
            && !apply_tm_multicoin_close_admission(
                market_execution_ticks,
                long_can_generate ? &long_side : nullptr,
                short_can_generate ? &short_side : nullptr,
                account, bars, fill_ticks, coin_settings ORGANILLO_PASS,
                k, T, C, loss_gate_enabled, loss_gate_max_drawdown_fraction)) {
            scalars[int(b) * FUSED_SCALAR_COLS + 9] = account.realized_decay_valid ? -5.0f : -8.0f;
            return;
        }
#endif

        bool forced_delist_fill = false;
        if (alive && account.balance > 0.0f) {
            forced_delist_fill = force_close_tm_multicoin_delisted_fused(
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

#if PASSIVBOT_TM_MULTICOIN_CHUNKED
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

kernel void passivbot_trailing_martingale_multicoin_fused(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant int* touch_nearest_ticks,
    constant int* touch_min_qty_bits,
    constant int* touch_min_qty_relation,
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
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
    device char* replay_state_bytes,
    constant int* replay_range,
#endif
    uint b [[thread_position_in_grid]]
) {
    constant int* end_steps = sizes + 8;
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
    // Metal kernel buffers cannot expose structs containing thread pointers.
    // Rebind transient HSL context pointers after loading each temporal chunk.
    device TrailingMartingaleMulticoinFusedReplayState* replay_states = reinterpret_cast<device TrailingMartingaleMulticoinFusedReplayState*>(replay_state_bytes);
#endif
    passivbot_trailing_martingale_multicoin_fused_impl(
        market_execution_ticks,
        bars, fill_ticks, touch_ticks, touch_nearest_ticks,
        touch_min_qty_bits, touch_min_qty_relation,
        hour_log_ranges, coin_settings ORGANILLO_PASS,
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
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
        replay_states, replay_range,
#endif
        b
    );
}

inline void passivbot_trailing_martingale_multicoin_impl(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant int* touch_nearest_ticks,
    constant int* touch_min_qty_bits,
    constant int* touch_min_qty_relation,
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
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
    device TrailingMartingaleMulticoinReplayState* replay_states,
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
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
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

#if PASSIVBOT_TM_PRECISE_TWEL
    const int po = int(b) * (PARAM_COLS + 4);
#else
    const int po = int(b) * PARAM_COLS;
#endif
    const TrailingMartingaleMulticoinSideConfig config =
        load_trailing_martingale_multicoin_side_config(params, po);
    const float initial_qty_fraction = config.initial_qty_fraction;
    const float twel = config.twel;
    const int n_positions = config.n_positions;
    const float allowance_fraction = config.allowance_fraction;
#if PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE
    device TrailingMartingaleMulticoinSideState& side = replay_states[b].side;
    const bool init_side_state = begin_k == 1;
#else
    PASSIVBOT_GPU_SIDE_STATE(TrailingMartingaleMulticoinSideState, side, 0);
    const bool init_side_state = begin_k <= 1;
#endif
    if (init_side_state) {
        init_trailing_martingale_multicoin_side_state(
            side, config, coin_settings ORGANILLO_PASS, coin_overrides, C
        );
#if PASSIVBOT_TM_PRECISE_TWEL
        double limit = tm_double(params + po + PARAM_COLS);
        double threshold = tm_double(params + po + PARAM_COLS + 2);
        side.exposure.limit = isfinite(threshold) && threshold > 0.0
            ? fmin(limit, limit * threshold) : limit;
        side.exposure.valid = isfinite(limit);
        for (int c = 0; c < C; ++c) {
            side.exposure.cost[c] = 0.0;
            side.exposure.units[c] = 0;
        }
#endif
    }
    thread HslState& hsl = side.hsl;
    const bool coin_hsl_mode = PASSIVBOT_HSL_COIN_SCOPES && config.coin_hsl_mode;
    thread HslState* coin_hsl = side.coin_hsl;
    const float starting_balance = run_settings[0];
    const float liquidation_floor = run_settings[1];
    const float interval_ms = run_settings[2];
    const float score_hysteresis = fmax(run_settings[4], 0.0f);
    const bool loss_gate_enabled = !PASSIVBOT_TM_LOSS_GATE_DISABLED
        && run_settings[14] > 0.5f;
    const float loss_gate_max_drawdown_fraction = params[po + 64];
    const float market_order_slippage_fraction = fmax(run_settings[7], 0.0f);
    const bool hsl_panic_market = run_settings[8] > 0.5f;
    const bool market_orders_allowed = run_settings[9] > 0.5f;
    const float market_order_near_touch_fraction =
        fmax(run_settings[10], 0.0f);
    const bool filter_by_min_effective_cost = run_settings[11] > 0.5f;
    const bool close_admission_enabled = loss_gate_enabled
        || tm_unstuck_policy_active(config, coin_overrides, C);
    const bool side_activation = run_settings[15] > 0.5f;

    thread float* psize = side.psize;
    thread float* pprice = side.pprice;
    thread float* entry_qty = side.entry_qty;
    thread float* close_qty = side.close_qty;
    thread float* secondary_close_qty = side.secondary_close_qty;
    thread float* position_open_k = side.position_open_k;
    thread float* position_last_fill_k = side.position_last_fill_k;
    thread float* coin_realized_pnl = side.coin_realized_pnl;

    JointPortfolioAccount account = init_joint_portfolio_account(starting_balance);
#if PASSIVBOT_TM_PRECISE_TWEL
    account.precise_balance = tm_double(coin_settings + C * COIN_COLS + C * 4);
#endif
#if PASSIVBOT_CORE_REQUEST_MASK != 0
    account.core = init_core_gpu(starting_balance, max(max(global_warmup, 1) + 1, requested_start_k));
#endif
    thread float& balance = account.balance;
    thread float& realized_pnl_cumsum_last = account.realized_pnl_total;
    TrailingMartingaleMulticoinFillState fills =
        init_trailing_martingale_multicoin_fill_state();

    thread float& fill_count = fills.fill_count;
    thread float& fill_count_entry = fills.fill_count_entry;
    thread float& fill_count_long = fills.fill_count_long;

    bool alive = true;
    bool equity_started = false;
    thread int& max_tradable_seen = side.max_tradable_seen;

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



#if PASSIVBOT_TM_MULTICOIN_CHUNKED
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
    configure_joint_realized_memory(account, params[po + 63],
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
            coin_overrides, C, 24, 25, config.allowance_fraction
        );
        bool any_fill = process_tm_multicoin_side_fills(
            market_execution_ticks,
            side, config, account, fills,
            bars, fill_ticks, touch_ticks, touch_nearest_ticks,
            touch_min_qty_bits, touch_min_qty_relation,
            coin_settings ORGANILLO_PASS, coin_overrides, coin_fill_counts,
            int(b), k, C, short_side, alive,
            collect_coin_fill_counts, close_admission_enabled, market_orders_allowed,
            market_order_slippage_fraction,
            market_order_near_touch_fraction,
            hsl_panic_market
        );
        update_tm_multicoin_side_indicators(
            side, config, bars, hour_log_ranges, coin_settings ORGANILLO_PASS, k, C, coin_overrides,
            bootstrap_counts + int(b) * C * 10,
            k > max(global_warmup, 1) && k >= requested_start_k
        );

        int tradable_count = count_tm_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, coin_overrides, k, C, short_side, side.psize
        );
#ifdef PASSIVBOT_ORGANILLO
        // Rust's TWEL repair denominator counts GracefulStop symbols.
        const int twel_tradable_count = count_tm_multicoin_tradable_coins(
            bars, coin_settings ORGANILLO_PASS, coin_overrides, k, C, short_side, side.psize, false
        );
#else
        const int twel_tradable_count = tradable_count;
#endif
        const bool post_fill_balance_depleted = isfinite(balance) && balance <= 0.0f;
        const bool past_activation_guard =
            k > max(global_warmup, 1) && k >= requested_start_k;
        if (alive && !post_fill_balance_depleted && past_activation_guard) {
            max_tradable_seen = max(max_tradable_seen, tradable_count);
        }
        const int effective_n_positions =
            wallet_exposure_denominator_n_positions(
                n_positions, max_tradable_seen
            );
        const bool entry_capacity = effective_n_positions > 0
            && max_tradable_seen > 0 && twel > 0.0f;
        const bool entries_enabled = side_activation && entry_capacity;
        const bool can_generate = alive && past_activation_guard
            && (entry_capacity || tm_multicoin_side_has_position(side, C));
        equity_started = equity_started || can_generate;
#ifdef PASSIVBOT_ORGANILLO
        // Account for flat ineligible days once the ordinary side is ready.
        // The sticky clock avoids rescanning after its first ready candle.
        if (!equity_started && alive && past_activation_guard && n_positions > 0) {
            equity_started = count_tm_multicoin_tradable_coins(
                bars, coin_settings ORGANILLO_PASS, coin_overrides, k, C, short_side, side.psize, false) > 0;
        }
#endif
#if PASSIVBOT_EXPOSURE_RMS_ENABLED
        if (alive && !post_fill_balance_depleted && past_activation_guard)
            update_exposure_rms_budgets(exposure_rms, bars, coin_settings, coin_overrides,
                k, C, effective_n_positions, short_side, twel, 24);
#endif
        // Refresh HSL after fills, before forager selection and next orders.
#if !PASSIVBOT_HSL_DISABLED
        const float hsl_unrealized = accumulate_tm_multicoin_side_unrealized_pnl(
            side, bars, coin_settings ORGANILLO_PASS, k, C, short_side, 0.0f
        );
        const bool hsl_report_at_fill_boundary = post_fill_balance_depleted;
        if (any_fill && !hsl_report_at_fill_boundary) {
            HslFillTimeReport fill_report = observed_multicoin_hsl_fill_time(
                side.hsl, side.coin_hsl, C, effective_n_positions, k);
            if (fill_report.observed)
                record_hsl_time_observation(hsl_time, float(k - 1), fill_report.tier);
        }
        const bool has_hsl_position = tm_multicoin_side_has_position(side, C);
        const bool hsl_has_blocking_orders = tm_multicoin_side_has_blocking_orders(
            side, config, bars, coin_settings ORGANILLO_PASS, k, C
        );
#endif
#if !PASSIVBOT_HSL_DISABLED
        // Held positions have valid valuation candles; unavailable tails are unheld.
        // Missing held-position prices were rejected before this bar's fills.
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
                        coin_overrides, c, 24, 25, config.allowance_fraction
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
                if (!update_tm_multicoin_side_selection(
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

            int next_fill_ticks[MAX_COINS];
            ulong next_fill_valid_mask = 0ul;
            if (!close_admission_enabled && k + 1 < T) {
                for (int c = 0; c < C; ++c) {
                    if (side.psize[c] <= 0.0f
                        || k + 1 < int(coin_settings[c * COIN_COLS + 8])
                        || k + 1 > int(coin_settings[c * COIN_COLS + 7])) {
                        continue;
                    }
                    int offset = ((k + 1) * C + c) * 4;
                    if (finite_positive(bars[offset])
                        && finite_positive(bars[offset + 1])
                        && finite_positive(bars[offset + 2])) {
                        int ticks = ((k + 1) * C + c) * 2;
                        next_fill_ticks[c] = short_side
                            ? fill_ticks[ticks + 1]
                            : fill_ticks[ticks];
                        next_fill_valid_mask |= (1ul << ulong(c));
                    }
                }
            }

            generate_tm_multicoin_side_orders(
                side, config, account,
                bars, touch_ticks, touch_nearest_ticks,
                touch_min_qty_bits, touch_min_qty_relation,
                coin_settings ORGANILLO_PASS, coin_overrides,
                k, C, short_side, entries_enabled, twel_tradable_count,
                effective_n_positions, current_hsl_mode,
                close_admission_enabled, market_orders_allowed,
                market_order_near_touch_fraction, 0ul,
                next_fill_ticks, next_fill_valid_mask
            );
        }

        if (!account.realized_decay_valid) {
            scalars[int(b) * SCALAR_COLS + 9] = -8.0f;
            return;
        }
#if PASSIVBOT_TM_CLOSE_ADMISSION
        if (close_admission_enabled && can_generate && !apply_tm_multicoin_close_admission(
                market_execution_ticks,
                short_side ? nullptr : &side, short_side ? &side : nullptr,
                account, bars, fill_ticks, coin_settings ORGANILLO_PASS,
                k, T, C, loss_gate_enabled, loss_gate_max_drawdown_fraction)) {
            scalars[int(b) * SCALAR_COLS + 9] = account.realized_decay_valid ? -5.0f : -8.0f;
            return;
        }
#endif

        bool forced_delist_fill = false;
        if (alive && balance > 0.0f) {
            forced_delist_fill = force_close_tm_multicoin_delisted_one_side(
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

#if PASSIVBOT_TM_MULTICOIN_CHUNKED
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

kernel void passivbot_trailing_martingale_multicoin(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant int* touch_nearest_ticks,
    constant int* touch_min_qty_bits,
    constant int* touch_min_qty_relation,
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
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
    device char* replay_state_bytes,
    constant int* replay_range,
#endif
    uint b [[thread_position_in_grid]]
) {
    constant int* end_steps = sizes + 8;
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
    // Metal kernel buffers cannot expose structs containing thread pointers.
    // Rebind transient HSL context pointers after loading each temporal chunk.
    device TrailingMartingaleMulticoinReplayState* replay_states = reinterpret_cast<device TrailingMartingaleMulticoinReplayState*>(replay_state_bytes);
#endif
#ifdef PASSIVBOT_MULTICOIN_SHORT_SIDE
    const bool short_side = PASSIVBOT_MULTICOIN_SHORT_SIDE != 0;
#else
    const bool short_side = run_settings[3] > 0.5f;
#endif
    passivbot_trailing_martingale_multicoin_impl(
        market_execution_ticks,
        bars, fill_ticks, touch_ticks, touch_nearest_ticks,
        touch_min_qty_bits, touch_min_qty_relation,
        hour_log_ranges, coin_settings ORGANILLO_PASS,
        coin_overrides, params, bootstrap_counts, run_settings,
        sizes, end_steps,
#if PASSIVBOT_BTC_PRICES_ENABLED
        btc_prices,
#endif
        daily, scalars, coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
        core_output,
#endif
        hsl_trees, hsl_rows,
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
        replay_states, replay_range,
#endif
        b, short_side
    );
}

kernel void passivbot_trailing_martingale_multicoin_long(
    constant int* market_execution_ticks,
    constant float* bars,
    constant int* fill_ticks,
    constant int* touch_ticks,
    constant int* touch_nearest_ticks,
    constant int* touch_min_qty_bits,
    constant int* touch_min_qty_relation,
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
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
    device char* replay_state_bytes,
    constant int* replay_range,
#endif
    uint b [[thread_position_in_grid]]
) {
    constant int* end_steps = sizes + 8;
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
    // Metal kernel buffers cannot expose structs containing thread pointers.
    // Rebind transient HSL context pointers after loading each temporal chunk.
    device TrailingMartingaleMulticoinReplayState* replay_states = reinterpret_cast<device TrailingMartingaleMulticoinReplayState*>(replay_state_bytes);
#endif
    passivbot_trailing_martingale_multicoin_impl(
        market_execution_ticks,
        bars, fill_ticks, touch_ticks, touch_nearest_ticks,
        touch_min_qty_bits, touch_min_qty_relation,
        hour_log_ranges, coin_settings ORGANILLO_PASS,
        coin_overrides, params, bootstrap_counts, run_settings,
        sizes, end_steps,
#if PASSIVBOT_BTC_PRICES_ENABLED
        btc_prices,
#endif
        daily, scalars, coin_fill_counts,
#if PASSIVBOT_CORE_REQUEST_MASK != 0
        core_output,
#endif
        hsl_trees, hsl_rows,
#if PASSIVBOT_TM_MULTICOIN_CHUNKED
        replay_states, replay_range,
#endif
        b, false
    );
}
