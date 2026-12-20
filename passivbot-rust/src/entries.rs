use crate::dynamic::{calc_dynamic_distance, DynamicDistanceInputs};
use crate::strategies::TrailingMartingaleEntryParams;
use crate::types::{
    BotParams, ExchangeParams, Order, OrderType, Position, RuntimeOrderContext, StateParams,
    TrailingPriceBundle,
};
use crate::utils::{
    calc_ema_price_ask, calc_ema_price_bid, calc_new_psize_pprice, calc_wallet_exposure,
    calc_wallet_exposure_if_filled, canonical_qty_units, cost_to_qty, floor_qty_difference,
    interpolate, quantize_price, quantize_qty, round_, round_compound_price_distance,
    round_price_distance, round_qty_unit_product, RoundingMode,
};

pub fn wallet_exposure_limit_ratio_with_allowance(
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
) -> f64 {
    wallet_exposure_limit_ratio_with_allowance_from_base(
        bot_params,
        runtime_context.effective_wallet_exposure_limit_ratio,
    )
}

pub fn effective_we_excess_allowance_fraction(bot_params: &BotParams, base_limit: f64) -> f64 {
    let raw = bot_params.risk_we_excess_allowance_fraction.max(0.0);
    if !(base_limit.is_finite()
        && base_limit > 0.0
        && bot_params.total_wallet_exposure_limit_ratio.is_finite()
        && bot_params.total_wallet_exposure_limit_ratio > 0.0)
    {
        return 0.0;
    }
    let max_effective = (bot_params.total_wallet_exposure_limit_ratio / base_limit - 1.0).max(0.0);
    raw.min(max_effective)
}

pub fn wallet_exposure_limit_ratio_with_allowance_from_base(
    bot_params: &BotParams,
    base_limit: f64,
) -> f64 {
    let base = base_limit;
    if !(base.is_finite() && base > 0.0) {
        0.0
    } else {
        base * (1.0 + effective_we_excess_allowance_fraction(bot_params, base))
    }
}

pub fn calc_initial_entry_qty(
    exchange_params: &ExchangeParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    balance: f64,
    entry_price: f64,
) -> f64 {
    f64::max(
        calc_min_entry_qty(entry_price, &exchange_params),
        round_(
            cost_to_qty(
                balance
                    * wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context)
                    * entry_params.initial_qty_fraction,
                entry_price,
                exchange_params.c_mult,
            ),
            exchange_params.qty_step,
        ),
    )
}

pub fn calc_min_entry_qty(entry_price: f64, exchange_params: &ExchangeParams) -> f64 {
    let raw_min = f64::max(
        exchange_params.min_qty,
        cost_to_qty(
            exchange_params.min_cost,
            entry_price,
            exchange_params.c_mult,
        ),
    );
    let raw_min_steps = raw_min / exchange_params.qty_step;
    let nearest_step_count = raw_min_steps.round();
    let nearest_step = nearest_step_count * exchange_params.qty_step;
    let representation_tolerance = f64::EPSILON * raw_min.abs().max(nearest_step.abs()) * 4.0;
    if raw_min == 0.0 {
        0.0
    } else if nearest_step_count > 0.0
        && (raw_min_steps - nearest_step_count).abs() <= 1e-8
        && (nearest_step >= raw_min || raw_min - nearest_step <= representation_tolerance)
    {
        nearest_step.max(raw_min)
    } else {
        raw_min_steps.ceil() * exchange_params.qty_step
    }
}

pub(crate) fn finalize_next_entry(
    mut entry: Order,
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    position: &Position,
    price_rounding: RoundingMode,
    context: &str,
) -> Order {
    if entry.qty == 0.0 {
        return entry;
    }
    let original_qty_abs = entry.qty.abs();
    entry.price = quantize_price(
        entry.price,
        exchange_params.price_step,
        price_rounding,
        context,
    );
    let wallet_exposure = calc_wallet_exposure(
        exchange_params.c_mult,
        state_params.balance,
        position.size.abs(),
        position.price,
    );
    let (_, cropped_qty) = calc_cropped_reentry_qty(
        exchange_params,
        bot_params,
        runtime_context,
        position,
        wallet_exposure,
        state_params.balance,
        entry.qty.abs(),
        entry.price,
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
    );
    if cropped_qty < original_qty_abs {
        entry.order_type = match entry.order_type {
            OrderType::EntryTrailingNormalLong => OrderType::EntryTrailingCroppedLong,
            OrderType::EntryTrailingNormalShort => OrderType::EntryTrailingCroppedShort,
            OrderType::EntryGridNormalLong | OrderType::EntryGridInflatedLong => {
                OrderType::EntryGridCroppedLong
            }
            OrderType::EntryGridNormalShort | OrderType::EntryGridInflatedShort => {
                OrderType::EntryGridCroppedShort
            }
            other => other,
        };
    }
    entry.qty = entry.qty.signum() * cropped_qty;
    entry.qty = quantize_qty(
        entry.qty,
        exchange_params.qty_step,
        RoundingMode::Nearest,
        context,
    );
    entry
}

pub(crate) fn calc_entry_threshold_fraction(
    wallet_exposure: f64,
    effective_wallet_exposure_limit_ratio: f64,
    entry_params: &TrailingMartingaleEntryParams,
    log_range_ema_1h: f64,
    log_range_ema_1m: f64,
) -> f64 {
    let wallet_exposure_ratio = if effective_wallet_exposure_limit_ratio > 0.0 {
        wallet_exposure / effective_wallet_exposure_limit_ratio
    } else {
        0.0
    };
    calc_dynamic_distance(DynamicDistanceInputs {
        log_range_ema_1m,
        log_range_ema_1h,
        log_range_1m_slope: entry_params.threshold_log_range_1m_slope,
        log_range_1h_slope: entry_params.threshold_log_range_1h_slope,
        wallet_exposure_ratio,
        exposure_ratio_slope: entry_params.threshold_exposure_ratio_slope,
        base: entry_params.threshold_base,
    })
}

pub(crate) fn calc_entry_retracement_fraction(
    wallet_exposure: f64,
    effective_wallet_exposure_limit_ratio: f64,
    entry_params: &TrailingMartingaleEntryParams,
    log_range_ema_1h: f64,
    log_range_ema_1m: f64,
) -> f64 {
    let wallet_exposure_ratio = if effective_wallet_exposure_limit_ratio > 0.0 {
        wallet_exposure / effective_wallet_exposure_limit_ratio
    } else {
        0.0
    };
    calc_dynamic_distance(DynamicDistanceInputs {
        log_range_ema_1m,
        log_range_ema_1h,
        log_range_1m_slope: entry_params.retracement_log_range_1m_slope,
        log_range_1h_slope: entry_params.retracement_log_range_1h_slope,
        wallet_exposure_ratio,
        exposure_ratio_slope: entry_params.retracement_exposure_ratio_slope,
        base: entry_params.retracement_base,
    })
}

/// Entry parameters passed to the kernel have inactive volatility slopes zeroed.
pub(crate) fn entry_branch_distances(
    exchange: &ExchangeParams,
    state: &StateParams,
    params: &TrailingMartingaleEntryParams,
    position: &Position,
    limit: f64,
) -> (f64, Option<&'static str>) {
    if position.size == 0.0 {
        return (0.0, None);
    }
    let exposure = calc_wallet_exposure(
        exchange.c_mult,
        state.balance,
        position.size.abs(),
        position.price,
    );
    let retracement = calc_entry_retracement_fraction(
        exposure,
        limit,
        params,
        state.log_range_ema_1h,
        state.log_range_ema_1m,
    );
    let threshold = calc_entry_threshold_fraction(
        exposure,
        limit,
        params,
        state.log_range_ema_1h,
        state.log_range_ema_1m,
    );
    let deferred = if crate::dynamic::is_flat_volatility_zero_distance(
        params.threshold_base,
        threshold,
        params.threshold_log_range_1h_slope,
        params.threshold_log_range_1m_slope,
        state.log_range_ema_1h,
        state.log_range_ema_1m,
    ) {
        Some("entry.threshold")
    } else if crate::dynamic::is_flat_volatility_zero_distance(
        params.retracement_base,
        retracement,
        params.retracement_log_range_1h_slope,
        params.retracement_log_range_1m_slope,
        state.log_range_ema_1h,
        state.log_range_ema_1m,
    ) {
        Some("entry.retracement")
    } else {
        None
    };
    (retracement, deferred)
}

fn calc_initial_entry_price_bid(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    entry_params: &TrailingMartingaleEntryParams,
) -> f64 {
    if entry_params.ema_gate_mode.gates_initial() {
        calc_ema_price_bid(
            exchange_params.price_step,
            state_params.order_book.bid,
            state_params.ema_bands.lower,
            entry_params.initial_ema_distance_fraction,
        )
    } else {
        state_params.order_book.bid
    }
}

fn calc_initial_entry_price_ask(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    entry_params: &TrailingMartingaleEntryParams,
) -> f64 {
    if entry_params.ema_gate_mode.gates_initial() {
        calc_ema_price_ask(
            exchange_params.price_step,
            state_params.order_book.ask,
            state_params.ema_bands.upper,
            entry_params.initial_ema_distance_fraction,
        )
    } else {
        state_params.order_book.ask
    }
}

fn gate_reentry_price_bid(
    price: f64,
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    entry_params: &TrailingMartingaleEntryParams,
) -> f64 {
    if entry_params.ema_gate_mode.gates_reentry() {
        price.min(calc_ema_price_bid(
            exchange_params.price_step,
            state_params.order_book.bid,
            state_params.ema_bands.lower,
            entry_params.initial_ema_distance_fraction,
        ))
    } else {
        price
    }
}

fn gate_reentry_price_ask(
    price: f64,
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    entry_params: &TrailingMartingaleEntryParams,
) -> f64 {
    if entry_params.ema_gate_mode.gates_reentry() {
        price.max(calc_ema_price_ask(
            exchange_params.price_step,
            state_params.order_book.ask,
            state_params.ema_bands.upper,
            entry_params.initial_ema_distance_fraction,
        ))
    } else {
        price
    }
}

/// Reentries crop to the exposure target only above this threshold.
pub(crate) const REENTRY_CROP_TRIGGER_RATIO: f64 = 1.01;

pub fn calc_cropped_reentry_qty(
    exchange_params: &ExchangeParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    position: &Position,
    wallet_exposure: f64,
    balance: f64,
    entry_qty: f64,
    entry_price: f64,
    wallet_exposure_limit_ratio_cap: f64,
) -> (f64, f64) {
    let effective_wallet_exposure_limit_ratio = f64::min(
        wallet_exposure_limit_ratio_cap,
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
    );
    let position_size_abs = position.size.abs();
    let entry_qty_abs = entry_qty.abs();
    let wallet_exposure_if_filled = calc_wallet_exposure_if_filled(
        balance,
        position_size_abs,
        position.price,
        entry_qty_abs,
        entry_price,
        &exchange_params,
    );
    let min_entry_qty = calc_min_entry_qty(entry_price, &exchange_params);
    if wallet_exposure_if_filled > effective_wallet_exposure_limit_ratio * REENTRY_CROP_TRIGGER_RATIO {
        // reentry too big. Crop current reentry qty.
        let entry_qty_abs = interpolate(
            effective_wallet_exposure_limit_ratio,
            &[wallet_exposure, wallet_exposure_if_filled],
            &[position_size_abs, position_size_abs + entry_qty_abs],
        ) - position_size_abs;
        (
            wallet_exposure_if_filled,
            f64::max(
                round_(entry_qty_abs, exchange_params.qty_step),
                min_entry_qty,
            ),
        )
    } else {
        (
            wallet_exposure_if_filled,
            f64::max(entry_qty_abs, min_entry_qty),
        )
    }
}

// Multiplication can cross a half-step or land on it after rounding.
// Resolve boundary products from canonical decimal operands in venue units;
// preserve physical-unit behavior when that proof is unavailable.
fn rounded_position_reentry_qty(position_size: f64, factor: f64, step: f64) -> f64 {
    if let Some(aligned) = canonical_qty_units(position_size.abs(), step) {
        let product = aligned * factor;
        let half_step = product.floor() + 0.5;
        // Multiplication can land on either side of a half-step, or on it.
        // The bound selects proof candidates; decimal operands decide rounding.
        if (half_step - product).abs() <= f64::EPSILON * product.abs() * 4.0 {
            return round_qty_unit_product(aligned, factor, step)
                .unwrap_or_else(|| position_size.abs() * factor);
        }
        product.round() * step
    } else {
        position_size.abs() * factor
    }
}

pub fn calc_reentry_qty(
    entry_price: f64,
    balance: f64,
    position_size: f64,
    reentry_qty_multiplier: f64,
    exchange_params: &ExchangeParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    wallet_exposure_limit_ratio_cap: f64,
) -> f64 {
    let effective_wallet_exposure_limit_ratio = f64::min(
        wallet_exposure_limit_ratio_cap,
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
    );
    f64::max(
        calc_min_entry_qty(entry_price, &exchange_params),
        round_(
            f64::max(
                rounded_position_reentry_qty(
                    position_size,
                    reentry_qty_multiplier,
                    exchange_params.qty_step,
                ),
                cost_to_qty(balance, entry_price, exchange_params.c_mult)
                    * effective_wallet_exposure_limit_ratio
                    * entry_params.initial_qty_fraction,
            ),
            exchange_params.qty_step,
        ),
    )
}

fn calc_reentry_price_bid(
    position_price: f64,
    wallet_exposure: f64,
    order_book_bid: f64,
    exchange_params: &ExchangeParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    log_range_ema_1h: f64,
    log_range_ema_1m: f64,
    wallet_exposure_limit_ratio_cap: f64,
) -> f64 {
    let effective_wallet_exposure_limit_ratio = f64::min(
        wallet_exposure_limit_ratio_cap,
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
    );
    let spacing_fraction = calc_entry_threshold_fraction(
        wallet_exposure,
        effective_wallet_exposure_limit_ratio,
        entry_params,
        log_range_ema_1h,
        log_range_ema_1m,
    );
    let reentry_price = f64::min(
        round_price_distance(
            position_price,
            -spacing_fraction,
            exchange_params.price_step,
            RoundingMode::Floor,
        ),
        order_book_bid,
    );
    if reentry_price <= exchange_params.price_step {
        0.0
    } else {
        reentry_price
    }
}

fn calc_reentry_price_ask(
    position_price: f64,
    wallet_exposure: f64,
    order_book_ask: f64,
    exchange_params: &ExchangeParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    log_range_ema_1h: f64,
    log_range_ema_1m: f64,
    wallet_exposure_limit_ratio_cap: f64,
) -> f64 {
    let effective_wallet_exposure_limit_ratio = f64::min(
        wallet_exposure_limit_ratio_cap,
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
    );
    let spacing_fraction = calc_entry_threshold_fraction(
        wallet_exposure,
        effective_wallet_exposure_limit_ratio,
        entry_params,
        log_range_ema_1h,
        log_range_ema_1m,
    );
    let reentry_price = f64::max(
        round_price_distance(
            position_price,
            spacing_fraction,
            exchange_params.price_step,
            RoundingMode::Ceil,
        ),
        order_book_ask,
    );
    if reentry_price <= exchange_params.price_step {
        0.0
    } else {
        reentry_price
    }
}

pub fn calc_grid_entry_long(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    position: &Position,
    wallet_exposure_limit_ratio_cap: f64,
) -> Order {
    if wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context) == 0.0
        || state_params.balance <= 0.0
    {
        return Order::default();
    }
    let initial_entry_price =
        calc_initial_entry_price_bid(exchange_params, state_params, entry_params);
    if initial_entry_price <= exchange_params.price_step {
        return Order::default();
    }
    let mut initial_entry_qty = calc_initial_entry_qty(
        exchange_params,
        bot_params,
        runtime_context,
        entry_params,
        state_params.balance,
        initial_entry_price,
    );
    if position.size == 0.0 {
        return Order {
            qty: initial_entry_qty,
            price: initial_entry_price,
            order_type: OrderType::EntryInitialNormalLong,
        };
    } else if position.size < initial_entry_qty * 0.8 {
        return Order {
            qty: f64::max(
                calc_min_entry_qty(initial_entry_price, &exchange_params),
                floor_qty_difference(
                    initial_entry_qty,
                    position.size,
                    exchange_params.qty_step,
                ),
            ),
            price: initial_entry_price,
            order_type: OrderType::EntryInitialPartialLong,
        };
    } else if position.size < initial_entry_qty {
        initial_entry_qty = round_(position.size, exchange_params.qty_step)
            .max(calc_min_entry_qty(initial_entry_price, &exchange_params));
    }
    let wallet_exposure = calc_wallet_exposure(
        exchange_params.c_mult,
        state_params.balance,
        position.size,
        position.price,
    );
    let effective_wallet_exposure_limit_ratio = f64::min(
        wallet_exposure_limit_ratio_cap,
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
    );
    if wallet_exposure >= effective_wallet_exposure_limit_ratio * 0.999 {
        return Order::default();
    }

    // normal re-entry
    let reentry_price = calc_reentry_price_bid(
        position.price,
        wallet_exposure,
        state_params.order_book.bid,
        exchange_params,
        bot_params,
        runtime_context,
        entry_params,
        state_params.log_range_ema_1h,
        state_params.log_range_ema_1m,
        effective_wallet_exposure_limit_ratio,
    );
    let reentry_price =
        gate_reentry_price_bid(reentry_price, exchange_params, state_params, entry_params);
    if reentry_price <= exchange_params.price_step {
        return Order::default();
    }
    let reentry_qty = f64::max(
        calc_reentry_qty(
            reentry_price,
            state_params.balance,
            position.size,
            entry_params.reentry_qty_multiplier,
            exchange_params,
            bot_params,
            runtime_context,
            entry_params,
            effective_wallet_exposure_limit_ratio,
        ),
        initial_entry_qty,
    );
    let (_wallet_exposure_if_filled, reentry_qty_cropped) = calc_cropped_reentry_qty(
        exchange_params,
        bot_params,
        runtime_context,
        position,
        wallet_exposure,
        state_params.balance,
        reentry_qty,
        reentry_price,
        effective_wallet_exposure_limit_ratio,
    );
    if reentry_qty_cropped < reentry_qty {
        return Order {
            qty: reentry_qty_cropped,
            price: reentry_price,
            order_type: OrderType::EntryGridCroppedLong,
        };
    }
    Order {
        qty: reentry_qty,
        price: reentry_price,
        order_type: OrderType::EntryGridNormalLong,
    }
}

pub fn calc_next_entry_long(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Order {
    if wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context) == 0.0
        || state_params.balance <= 0.0
    {
        return Order::default();
    }
    let allowed_wallet_exposure_limit_ratio =
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context);
    let (retracement, deferred) = entry_branch_distances(
        exchange_params,
        state_params,
        entry_params,
        position,
        allowed_wallet_exposure_limit_ratio,
    );
    if deferred.is_some() {
        return Order::default();
    }
    let entry = if retracement > 0.0 {
        calc_trailing_entry_long(
            exchange_params,
            state_params,
            bot_params,
            runtime_context,
            entry_params,
            position,
            trailing_price_bundle,
            allowed_wallet_exposure_limit_ratio,
        )
    } else {
        calc_grid_entry_long(
            exchange_params,
            state_params,
            bot_params,
            runtime_context,
            entry_params,
            position,
            allowed_wallet_exposure_limit_ratio,
        )
    };
    finalize_next_entry(
        entry,
        exchange_params,
        state_params,
        bot_params,
        runtime_context,
        position,
        RoundingMode::Floor,
        "calc_next_entry_long",
    )
}

pub fn calc_trailing_entry_long(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
    wallet_exposure_limit_ratio_cap: f64,
) -> Order {
    let initial_entry_price =
        calc_initial_entry_price_bid(exchange_params, state_params, entry_params);
    if initial_entry_price <= exchange_params.price_step {
        return Order::default();
    }
    let mut initial_entry_qty = calc_initial_entry_qty(
        exchange_params,
        bot_params,
        runtime_context,
        entry_params,
        state_params.balance,
        initial_entry_price,
    );
    if position.size == 0.0 {
        // normal initial entry
        return Order {
            qty: initial_entry_qty,
            price: initial_entry_price,
            order_type: OrderType::EntryInitialNormalLong,
        };
    } else if position.size < initial_entry_qty * 0.8 {
        return Order {
            qty: f64::max(
                calc_min_entry_qty(initial_entry_price, &exchange_params),
                floor_qty_difference(
                    initial_entry_qty,
                    position.size,
                    exchange_params.qty_step,
                ),
            ),
            price: initial_entry_price,
            order_type: OrderType::EntryInitialPartialLong,
        };
    } else if position.size < initial_entry_qty {
        initial_entry_qty = round_(position.size, exchange_params.qty_step)
            .max(calc_min_entry_qty(initial_entry_price, &exchange_params));
    }
    let wallet_exposure = calc_wallet_exposure(
        exchange_params.c_mult,
        state_params.balance,
        position.size,
        position.price,
    );
    let effective_wallet_exposure_limit_ratio = f64::min(
        wallet_exposure_limit_ratio_cap,
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
    );
    if wallet_exposure > effective_wallet_exposure_limit_ratio * 0.999 {
        return Order::default();
    }
    let threshold_fraction = calc_entry_threshold_fraction(
        wallet_exposure,
        effective_wallet_exposure_limit_ratio,
        entry_params,
        state_params.log_range_ema_1h,
        state_params.log_range_ema_1m,
    );
    let retracement_fraction = calc_entry_retracement_fraction(
        wallet_exposure,
        effective_wallet_exposure_limit_ratio,
        entry_params,
        state_params.log_range_ema_1h,
        state_params.log_range_ema_1m,
    );
    let mut entry_triggered = false;
    let mut reentry_price = 0.0;
    if threshold_fraction <= 0.0 {
        // means trailing entry immediately from pos change
        if retracement_fraction > 0.0
            && trailing_price_bundle.max_since_min
                > trailing_price_bundle.min_since_open * (1.0 + retracement_fraction)
        {
            entry_triggered = true;
            reentry_price = state_params.order_book.bid;
        }
    } else {
        // means trailing entry will activate only after a threshold
        if retracement_fraction <= 0.0 {
            // close at threshold
            entry_triggered = true;
            reentry_price = f64::min(
                state_params.order_book.bid,
                round_price_distance(
                    position.price,
                    -threshold_fraction,
                    exchange_params.price_step,
                    RoundingMode::Floor,
                ),
            );
        } else {
            // enter if both conditions are met
            if trailing_price_bundle.min_since_open < position.price * (1.0 - threshold_fraction)
                && trailing_price_bundle.max_since_min
                    > trailing_price_bundle.min_since_open * (1.0 + retracement_fraction)
            {
                entry_triggered = true;
                reentry_price = f64::min(
                    state_params.order_book.bid,
                    round_compound_price_distance(
                        position.price,
                        -threshold_fraction,
                        retracement_fraction,
                        exchange_params.price_step,
                        RoundingMode::Floor,
                    ),
                );
            }
        }
    }
    if !entry_triggered {
        return Order {
            qty: 0.0,
            price: 0.0,
            order_type: OrderType::EntryTrailingNormalLong,
        };
    }
    reentry_price =
        gate_reentry_price_bid(reentry_price, exchange_params, state_params, entry_params);
    if reentry_price <= exchange_params.price_step {
        return Order::default();
    }
    let reentry_qty = f64::max(
        calc_reentry_qty(
            reentry_price,
            state_params.balance,
            position.size,
            entry_params.reentry_qty_multiplier,
            &exchange_params,
            &bot_params,
            runtime_context,
            entry_params,
            effective_wallet_exposure_limit_ratio,
        ),
        initial_entry_qty,
    );
    let (_wallet_exposure_if_filled, reentry_qty_cropped) = calc_cropped_reentry_qty(
        exchange_params,
        bot_params,
        runtime_context,
        position,
        wallet_exposure,
        state_params.balance,
        reentry_qty,
        reentry_price,
        effective_wallet_exposure_limit_ratio,
    );
    if reentry_qty_cropped < reentry_qty {
        Order {
            qty: reentry_qty_cropped,
            price: reentry_price,
            order_type: OrderType::EntryTrailingCroppedLong,
        }
    } else {
        Order {
            qty: reentry_qty,
            price: reentry_price,
            order_type: OrderType::EntryTrailingNormalLong,
        }
    }
}

pub fn calc_grid_entry_short(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    position: &Position,
    wallet_exposure_limit_ratio_cap: f64,
) -> Order {
    if wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context) == 0.0
        || state_params.balance <= 0.0
    {
        return Order::default();
    }
    let initial_entry_price =
        calc_initial_entry_price_ask(exchange_params, state_params, entry_params);
    if initial_entry_price <= exchange_params.price_step {
        return Order::default();
    }
    let mut initial_entry_qty = calc_initial_entry_qty(
        exchange_params,
        bot_params,
        runtime_context,
        entry_params,
        state_params.balance,
        initial_entry_price,
    );
    let position_size_abs = position.size.abs();
    if position_size_abs == 0.0 {
        return Order {
            qty: -initial_entry_qty,
            price: initial_entry_price,
            order_type: OrderType::EntryInitialNormalShort,
        };
    } else if position_size_abs < initial_entry_qty * 0.8 {
        return Order {
            qty: -f64::max(
                calc_min_entry_qty(initial_entry_price, &exchange_params),
                floor_qty_difference(
                    initial_entry_qty,
                    position_size_abs,
                    exchange_params.qty_step,
                ),
            ),
            price: initial_entry_price,
            order_type: OrderType::EntryInitialPartialShort,
        };
    } else if position_size_abs < initial_entry_qty {
        initial_entry_qty = round_(position_size_abs, exchange_params.qty_step)
            .max(calc_min_entry_qty(initial_entry_price, &exchange_params));
    }
    let wallet_exposure = calc_wallet_exposure(
        exchange_params.c_mult,
        state_params.balance,
        position_size_abs,
        position.price,
    );
    let effective_wallet_exposure_limit_ratio = f64::min(
        wallet_exposure_limit_ratio_cap,
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
    );
    if wallet_exposure >= effective_wallet_exposure_limit_ratio * 0.999 {
        return Order::default();
    }

    // normal re-entry
    let reentry_price = calc_reentry_price_ask(
        position.price,
        wallet_exposure,
        state_params.order_book.ask,
        exchange_params,
        bot_params,
        runtime_context,
        entry_params,
        state_params.log_range_ema_1h,
        state_params.log_range_ema_1m,
        effective_wallet_exposure_limit_ratio,
    );
    let reentry_price =
        gate_reentry_price_ask(reentry_price, exchange_params, state_params, entry_params);
    if reentry_price <= exchange_params.price_step {
        return Order::default();
    }
    let reentry_qty = f64::max(
        calc_reentry_qty(
            reentry_price,
            state_params.balance,
            position_size_abs,
            entry_params.reentry_qty_multiplier,
            exchange_params,
            bot_params,
            runtime_context,
            entry_params,
            effective_wallet_exposure_limit_ratio,
        ),
        initial_entry_qty,
    );
    let (_wallet_exposure_if_filled, reentry_qty_cropped) = calc_cropped_reentry_qty(
        exchange_params,
        bot_params,
        runtime_context,
        position,
        wallet_exposure,
        state_params.balance,
        reentry_qty,
        reentry_price,
        effective_wallet_exposure_limit_ratio,
    );
    if reentry_qty_cropped < reentry_qty {
        return Order {
            qty: -reentry_qty_cropped,
            price: reentry_price,
            order_type: OrderType::EntryGridCroppedShort,
        };
    }
    Order {
        qty: -reentry_qty,
        price: reentry_price,
        order_type: OrderType::EntryGridNormalShort,
    }
}

pub fn calc_trailing_entry_short(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
    wallet_exposure_limit_ratio_cap: f64,
) -> Order {
    let initial_entry_price =
        calc_initial_entry_price_ask(exchange_params, state_params, entry_params);
    if initial_entry_price <= exchange_params.price_step {
        return Order::default();
    }
    let mut initial_entry_qty = calc_initial_entry_qty(
        exchange_params,
        bot_params,
        runtime_context,
        entry_params,
        state_params.balance,
        initial_entry_price,
    );
    let position_size_abs = position.size.abs();
    if position_size_abs == 0.0 {
        // normal initial entry
        return Order {
            qty: -initial_entry_qty,
            price: initial_entry_price,
            order_type: OrderType::EntryInitialNormalShort,
        };
    } else if position_size_abs < initial_entry_qty * 0.8 {
        return Order {
            qty: -f64::max(
                calc_min_entry_qty(initial_entry_price, &exchange_params),
                floor_qty_difference(
                    initial_entry_qty,
                    position_size_abs,
                    exchange_params.qty_step,
                ),
            ),
            price: initial_entry_price,
            order_type: OrderType::EntryInitialPartialShort,
        };
    } else if position_size_abs < initial_entry_qty {
        initial_entry_qty = round_(position_size_abs, exchange_params.qty_step)
            .max(calc_min_entry_qty(initial_entry_price, &exchange_params));
    }
    let wallet_exposure = calc_wallet_exposure(
        exchange_params.c_mult,
        state_params.balance,
        position_size_abs,
        position.price,
    );
    let effective_wallet_exposure_limit_ratio = f64::min(
        wallet_exposure_limit_ratio_cap,
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
    );
    if wallet_exposure > effective_wallet_exposure_limit_ratio * 0.999 {
        return Order::default();
    }
    let threshold_fraction = calc_entry_threshold_fraction(
        wallet_exposure,
        effective_wallet_exposure_limit_ratio,
        entry_params,
        state_params.log_range_ema_1h,
        state_params.log_range_ema_1m,
    );
    let retracement_fraction = calc_entry_retracement_fraction(
        wallet_exposure,
        effective_wallet_exposure_limit_ratio,
        entry_params,
        state_params.log_range_ema_1h,
        state_params.log_range_ema_1m,
    );
    let mut entry_triggered = false;
    let mut reentry_price = 0.0;
    if threshold_fraction <= 0.0 {
        // means trailing entry immediately from pos change
        if retracement_fraction > 0.0
            && trailing_price_bundle.min_since_max
                < trailing_price_bundle.max_since_open * (1.0 - retracement_fraction)
        {
            entry_triggered = true;
            reentry_price = state_params.order_book.ask;
        }
    } else {
        // means trailing entry will activate only after a threshold
        if retracement_fraction <= 0.0 {
            // enter at threshold
            entry_triggered = true;
            reentry_price = f64::max(
                state_params.order_book.ask,
                round_price_distance(
                    position.price,
                    threshold_fraction,
                    exchange_params.price_step,
                    RoundingMode::Ceil,
                ),
            );
        } else {
            // enter if both conditions are met
            if trailing_price_bundle.max_since_open > position.price * (1.0 + threshold_fraction)
                && trailing_price_bundle.min_since_max
                    < trailing_price_bundle.max_since_open * (1.0 - retracement_fraction)
            {
                entry_triggered = true;
                reentry_price = f64::max(
                    state_params.order_book.ask,
                    round_compound_price_distance(
                        position.price,
                        threshold_fraction,
                        -retracement_fraction,
                        exchange_params.price_step,
                        RoundingMode::Ceil,
                    ),
                );
            }
        }
    }
    if !entry_triggered {
        return Order {
            qty: 0.0,
            price: 0.0,
            order_type: OrderType::EntryTrailingNormalShort,
        };
    }
    reentry_price =
        gate_reentry_price_ask(reentry_price, exchange_params, state_params, entry_params);
    if reentry_price <= exchange_params.price_step {
        return Order::default();
    }
    let reentry_qty = f64::max(
        calc_reentry_qty(
            reentry_price,
            state_params.balance,
            position_size_abs,
            entry_params.reentry_qty_multiplier,
            &exchange_params,
            &bot_params,
            runtime_context,
            entry_params,
            effective_wallet_exposure_limit_ratio,
        ),
        initial_entry_qty,
    );
    let (_wallet_exposure_if_filled, reentry_qty_cropped) = calc_cropped_reentry_qty(
        exchange_params,
        bot_params,
        runtime_context,
        position,
        wallet_exposure,
        state_params.balance,
        reentry_qty,
        reentry_price,
        effective_wallet_exposure_limit_ratio,
    );
    if reentry_qty_cropped < reentry_qty {
        Order {
            qty: -reentry_qty_cropped,
            price: reentry_price,
            order_type: OrderType::EntryTrailingCroppedShort,
        }
    } else {
        Order {
            qty: -reentry_qty,
            price: reentry_price,
            order_type: OrderType::EntryTrailingNormalShort,
        }
    }
}

pub fn calc_next_entry_short(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Order {
    if wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context) == 0.0
        || state_params.balance <= 0.0
    {
        return Order::default();
    }
    let allowed_wallet_exposure_limit_ratio =
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context);
    let (retracement, deferred) = entry_branch_distances(
        exchange_params,
        state_params,
        entry_params,
        position,
        allowed_wallet_exposure_limit_ratio,
    );
    if deferred.is_some() {
        return Order::default();
    }
    let entry = if retracement > 0.0 {
        calc_trailing_entry_short(
            exchange_params,
            state_params,
            bot_params,
            runtime_context,
            entry_params,
            position,
            trailing_price_bundle,
            allowed_wallet_exposure_limit_ratio,
        )
    } else {
        calc_grid_entry_short(
            exchange_params,
            state_params,
            bot_params,
            runtime_context,
            entry_params,
            position,
            allowed_wallet_exposure_limit_ratio,
        )
    };
    finalize_next_entry(
        entry,
        exchange_params,
        state_params,
        bot_params,
        runtime_context,
        position,
        RoundingMode::Ceil,
        "calc_next_entry_short",
    )
}

pub fn calc_entries_long(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Vec<Order> {
    let mut entries = Vec::<Order>::new();
    let mut psize = position.size;
    let mut pprice = position.price;
    let mut bid = state_params.order_book.bid;
    for _ in 0..500 {
        let position_mod = Position {
            size: psize,
            price: pprice,
        };
        let mut state_params_mod = state_params.clone();
        state_params_mod.order_book.bid = bid;
        let mut entry = calc_next_entry_long(
            exchange_params,
            &state_params_mod,
            bot_params,
            runtime_context,
            entry_params,
            &position_mod,
            &trailing_price_bundle,
        );
        entry.price = quantize_price(
            entry.price,
            exchange_params.price_step,
            RoundingMode::Floor,
            "calc_entries_long::price",
        );
        if entry.qty != 0.0 {
            entry.qty = entry.qty.signum()
                * entry
                    .qty
                    .abs()
                    .max(calc_min_entry_qty(entry.price, exchange_params));
        }
        entry.qty = quantize_qty(
            entry.qty,
            exchange_params.qty_step,
            RoundingMode::Nearest,
            "calc_entries_long::qty",
        );
        if entry.qty == 0.0 {
            break;
        }
        if !entries.is_empty() {
            if entry.order_type == OrderType::EntryTrailingNormalLong
                || entry.order_type == OrderType::EntryTrailingCroppedLong
            {
                break;
            }
            if entries[entries.len() - 1].price == entry.price {
                break;
            }
        }
        (psize, pprice) = calc_new_psize_pprice(
            psize,
            pprice,
            entry.qty,
            entry.price,
            exchange_params.qty_step,
        );
        bid = bid.min(entry.price);
        entries.push(entry);
    }
    entries
}

pub fn calc_entries_short(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    entry_params: &TrailingMartingaleEntryParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Vec<Order> {
    let mut entries = Vec::<Order>::new();
    let mut psize = position.size;
    let mut pprice = position.price;
    let mut ask = state_params.order_book.ask;
    for _ in 0..500 {
        let position_mod = Position {
            size: psize,
            price: pprice,
        };
        let mut state_params_mod = state_params.clone();
        state_params_mod.order_book.ask = ask;
        let mut entry = calc_next_entry_short(
            exchange_params,
            &state_params_mod,
            bot_params,
            runtime_context,
            entry_params,
            &position_mod,
            &trailing_price_bundle,
        );
        entry.price = quantize_price(
            entry.price,
            exchange_params.price_step,
            RoundingMode::Ceil,
            "calc_entries_short::price",
        );
        if entry.qty != 0.0 {
            entry.qty = entry.qty.signum()
                * entry
                    .qty
                    .abs()
                    .max(calc_min_entry_qty(entry.price, exchange_params));
        }
        entry.qty = quantize_qty(
            entry.qty,
            exchange_params.qty_step,
            RoundingMode::Nearest,
            "calc_entries_short::qty",
        );
        if entry.qty == 0.0 {
            break;
        }
        if !entries.is_empty() {
            if entry.order_type == OrderType::EntryTrailingNormalShort
                || entry.order_type == OrderType::EntryTrailingCroppedShort
            {
                break;
            }
            if entries[entries.len() - 1].price == entry.price {
                break;
            }
        }
        (psize, pprice) = calc_new_psize_pprice(
            psize,
            pprice,
            entry.qty,
            entry.price,
            exchange_params.qty_step,
        );
        ask = ask.max(entry.price);
        entries.push(entry);
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategies::EmaGateMode;
    use crate::types::OrderBook;

    fn make_runtime_context() -> RuntimeOrderContext {
        RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: 1.0,
        }
    }

    #[test]
    fn partial_initial_entries_preserve_aligned_difference_without_rounding_up() {
        let exchange = ExchangeParams {
            qty_step: 0.001,
            price_step: 0.01,
            min_qty: 0.001,
            min_cost: 1.0,
            c_mult: 1.0,
            ..Default::default()
        };
        let state = StateParams {
            balance: 1102.0,
            order_book: OrderBook {
                bid: 70.62,
                ask: 70.62,
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 0.5,
            total_wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let runtime = RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: 0.5,
        };
        for retracement in [0.0, 0.001] {
            let entry = TrailingMartingaleEntryParams {
                initial_qty_fraction: 0.012,
                ema_gate_mode: EmaGateMode::Disabled,
                retracement_base: retracement,
                ..Default::default()
            };
            assert_eq!(
                calc_initial_entry_qty(&exchange, &bot, &runtime, &entry, state.balance, 70.62),
                0.094
            );
            // The aligned difference is 28 steps. A genuinely fractional
            // remaining quantity must still be rounded down to 27 steps.
            for (size, expected) in [
                (0.066, 0.028),
                (0.066_f64.next_up(), 0.027),
                (0.066000001, 0.027),
            ] {
                for short in [false, true] {
                    let position = Position {
                        size: if short { -size } else { size },
                        price: 99.85,
                    };
                    let order = if short {
                        calc_next_entry_short(
                            &exchange,
                            &state,
                            &bot,
                            &runtime,
                            &entry,
                            &position,
                            &TrailingPriceBundle::default(),
                        )
                    } else {
                        calc_next_entry_long(
                            &exchange,
                            &state,
                            &bot,
                            &runtime,
                            &entry,
                            &position,
                            &TrailingPriceBundle::default(),
                        )
                    };
                    assert_eq!(
                        order.qty,
                        if short { -expected } else { expected },
                        "short={short}, retracement={retracement}, size={size}"
                    );
                    assert_eq!(
                        order.order_type,
                        if short {
                            OrderType::EntryInitialPartialShort
                        } else {
                            OrderType::EntryInitialPartialLong
                        }
                    );
                    assert_eq!(order.price, 70.62);
                }
            }
        }
    }

    #[test]
    fn test_min_entry_qty_quantizes_without_overshooting_aligned_minimum() {
        let exchange = ExchangeParams {
            qty_step: 0.01,
            min_qty: 0.015,
            min_cost: 0.0,
            c_mult: 1.0,
            ..Default::default()
        };

        assert_eq!(calc_min_entry_qty(100.0, &exchange), 0.02);

        let aligned_exchange = ExchangeParams {
            min_qty: 0.07,
            ..exchange
        };
        assert_eq!(calc_min_entry_qty(100.0, &aligned_exchange), 0.07);

        let multiplication_rounds_down_exchange = ExchangeParams {
            qty_step: 0.03,
            min_qty: 0.33,
            ..exchange
        };
        assert_eq!(
            calc_min_entry_qty(100.0, &multiplication_rounds_down_exchange),
            0.33
        );

        let sub_step_exchange = ExchangeParams {
            qty_step: 1.0,
            min_qty: 0.0,
            min_cost: 1.0,
            c_mult: 1.0,
            ..Default::default()
        };
        assert_eq!(calc_min_entry_qty(1e9, &sub_step_exchange), 1.0);

        let tiny_aligned_exchange = ExchangeParams {
            qty_step: 1e-12,
            min_qty: 1e-12,
            min_cost: 0.0,
            c_mult: 1.0,
            ..Default::default()
        };
        assert_eq!(calc_min_entry_qty(100.0, &tiny_aligned_exchange), 1e-12);

        let genuinely_above_step_exchange = ExchangeParams {
            qty_step: 0.001,
            min_qty: 0.0,
            min_cost: 5.0,
            c_mult: 1.0,
            ..Default::default()
        };
        assert_eq!(
            calc_min_entry_qty(4999.999975, &genuinely_above_step_exchange),
            0.002
        );
    }

    #[test]
    fn next_entry_price_quantization_recomputes_minimum_cost_quantity() {
        let exchange = ExchangeParams {
            qty_step: 0.001,
            price_step: 0.01,
            min_qty: 0.0,
            min_cost: 5.0,
            c_mult: 1.0,
            ..Default::default()
        };
        let state = StateParams {
            balance: 100.0,
            order_book: OrderBook {
                bid: 3.003,
                ask: 3.01,
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            total_wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let entry = TrailingMartingaleEntryParams {
            ema_gate_mode: EmaGateMode::Disabled,
            initial_qty_fraction: 0.0,
            ..Default::default()
        };

        let order = calc_next_entry_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &entry,
            &Position::default(),
            &TrailingPriceBundle::default(),
        );

        assert_eq!(order.price, 3.0);
        assert!((order.qty - 1.667).abs() < 1e-12);
        assert!(order.qty * order.price >= exchange.min_cost);
    }

    #[test]
    fn next_entry_price_quantization_remains_passive_for_both_sides() {
        let exchange = ExchangeParams {
            qty_step: 0.001,
            price_step: 0.01,
            min_qty: 0.001,
            min_cost: 0.0,
            c_mult: 1.0,
            ..Default::default()
        };
        let state = StateParams {
            balance: 100.0,
            order_book: OrderBook {
                bid: 100.006,
                ask: 100.014,
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            total_wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let entry = TrailingMartingaleEntryParams {
            ema_gate_mode: EmaGateMode::Disabled,
            initial_qty_fraction: 0.01,
            ..Default::default()
        };

        let long_order = calc_next_entry_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &entry,
            &Position::default(),
            &TrailingPriceBundle::default(),
        );
        let short_order = calc_next_entry_short(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &entry,
            &Position::default(),
            &TrailingPriceBundle::default(),
        );

        assert_eq!(long_order.price, 100.0);
        assert!(long_order.price <= state.order_book.bid);
        assert_eq!(short_order.price, 100.02);
        assert!(short_order.price >= state.order_book.ask);
    }

    #[test]
    fn test_effective_we_excess_allowance_is_capped_by_total_limit() {
        let mut bot = BotParams {
            total_wallet_exposure_limit_ratio: 1.0,
            risk_we_excess_allowance_fraction: 1.5,
            ..Default::default()
        };

        assert_eq!(effective_we_excess_allowance_fraction(&bot, 1.0), 0.0);
        assert_eq!(
            wallet_exposure_limit_ratio_with_allowance_from_base(&bot, 1.0),
            1.0
        );

        assert_eq!(effective_we_excess_allowance_fraction(&bot, 0.5), 1.0);
        assert_eq!(
            wallet_exposure_limit_ratio_with_allowance_from_base(&bot, 0.5),
            1.0
        );

        bot.risk_we_excess_allowance_fraction = 0.5;
        assert_eq!(effective_we_excess_allowance_fraction(&bot, 0.5), 0.5);
        assert_eq!(
            wallet_exposure_limit_ratio_with_allowance_from_base(&bot, 0.5),
            0.75
        );
    }

    #[test]
    fn test_bounded_we_excess_invalid_budget_returns_zero_not_raw() {
        let mut bot = BotParams {
            total_wallet_exposure_limit_ratio: 1.0,
            risk_we_excess_allowance_fraction: 1.5,
            ..Default::default()
        };

        assert_eq!(effective_we_excess_allowance_fraction(&bot, 0.0), 0.0);
        assert_eq!(
            wallet_exposure_limit_ratio_with_allowance_from_base(&bot, 0.0),
            0.0
        );
        assert_eq!(effective_we_excess_allowance_fraction(&bot, f64::NAN), 0.0);
        assert_eq!(
            wallet_exposure_limit_ratio_with_allowance_from_base(&bot, f64::NAN),
            0.0
        );

        bot.total_wallet_exposure_limit_ratio = 0.0;
        assert_eq!(effective_we_excess_allowance_fraction(&bot, 0.5), 0.0);
        assert_eq!(
            wallet_exposure_limit_ratio_with_allowance_from_base(&bot, 0.5),
            0.5
        );
    }

    fn make_exchange_params() -> ExchangeParams {
        ExchangeParams {
            qty_step: 0.001,
            price_step: 0.1,
            min_qty: 0.0,
            min_cost: 0.0,
            c_mult: 1.0,
            ..Default::default()
        }
    }

    #[test]
    fn reentry_targets_preserve_aligned_ticks_despite_binary_noise() {
        let mut exchange = make_exchange_params();
        exchange.price_step = 0.01;
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            total_wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let runtime = RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: 1.0,
        };
        let mut entry = make_entry_params();
        entry.threshold_exposure_ratio_slope = 0.0;
        entry.threshold_log_range_1h_slope = 0.0;
        entry.threshold_log_range_1m_slope = 0.0;
        entry.threshold_base = 0.0016;
        // 131.25 * (1 - 0.0016) = 131.04 exactly in decimal arithmetic.
        // The ordinary binary multiplication lands just below that valid tick.
        assert_eq!(
            calc_reentry_price_bid(
                131.25, 0.1, 200.0, &exchange, &bot, &runtime, &entry, 0.0, 0.0, 1.0
            ),
            131.04
        );
        assert_eq!(
            calc_reentry_price_bid(
                131.25 - 1e-8,
                0.1,
                200.0,
                &exchange,
                &bot,
                &runtime,
                &entry,
                0.0,
                0.0,
                1.0
            ),
            131.03
        );
        entry.threshold_base = 0.0011;
        // 100 * (1 + 0.0011) = 100.11; binary noise must not add a tick.
        assert_eq!(
            calc_reentry_price_ask(
                100.0, 0.1, 1.0, &exchange, &bot, &runtime, &entry, 0.0, 0.0, 1.0
            ),
            100.11
        );
        assert_eq!(
            calc_reentry_price_ask(
                100.0 + 1e-8,
                0.1,
                1.0,
                &exchange,
                &bot,
                &runtime,
                &entry,
                0.0,
                0.0,
                1.0
            ),
            100.12
        );
    }

    #[test]
    fn partial_initial_quantity_uses_inward_spacing() {
        let exchange = ExchangeParams {
            qty_step: 1e-12,
            price_step: 0.01,
            min_qty: 1e-12,
            min_cost: 0.0,
            c_mult: 1.0,
            ..Default::default()
        };
        let state = StateParams {
            balance: 819200.0,
            order_book: OrderBook {
                bid: 100.0,
                ask: 100.0,
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            total_wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let runtime = make_runtime_context();
        for retracement in [0.0, 0.001] {
            let params = TrailingMartingaleEntryParams {
                initial_qty_fraction: 1.0,
                ema_gate_mode: EmaGateMode::Disabled,
                threshold_base: 0.5,
                retracement_base: retracement,
                ..Default::default()
            };
            for short in [false, true] {
                let position = Position {
                    size: if short {
                        -4217.878608603804
                    } else {
                        4217.878608603804
                    },
                    price: 100.0,
                };
                let order = if short {
                    calc_next_entry_short(
                        &exchange,
                        &state,
                        &bot,
                        &runtime,
                        &params,
                        &position,
                        &TrailingPriceBundle::default(),
                    )
                } else {
                    calc_next_entry_long(
                        &exchange,
                        &state,
                        &bot,
                        &runtime,
                        &params,
                        &position,
                        &TrailingPriceBundle::default(),
                    )
                };
                assert_eq!(
                    order.qty,
                    if short {
                        -3974.121391396196
                    } else {
                        3974.121391396196
                    }
                );
                assert_eq!(order.price, 100.0);
            }
        }
    }

    #[test]
    fn reentry_product_rounded_onto_half_preserves_which_side_it_came_from() {
        let exchange = ExchangeParams {
            qty_step: 1e-8,
            price_step: 0.01,
            min_qty: 1e-8,
            min_cost: 0.0,
            c_mult: 1.0,
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            total_wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let runtime = make_runtime_context();
        let params = TrailingMartingaleEntryParams {
            initial_qty_fraction: 1e-8,
            ..Default::default()
        };
        for (factor, expected) in [
            (0.12345674999999999, 0.01234567),
            (0.12345675, 0.01234568),
            (0.12345675000000001, 0.01234568),
        ] {
            for sign in [-1.0, 1.0] {
                assert_eq!(
                    calc_reentry_qty(
                        100.0,
                        1000.0,
                        sign * 0.1,
                        factor,
                        &exchange,
                        &bot,
                        &runtime,
                        &params,
                        1.0
                    ),
                    expected
                );
            }
        }
    }

    #[test]
    fn reentry_quantity_does_not_infer_adjacent_large_count() {
        let exchange = ExchangeParams {
            qty_step: 3e-12,
            price_step: 0.01,
            min_qty: 3e-12,
            min_cost: 1.0,
            c_mult: 1.0,
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            total_wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let runtime = make_runtime_context();
        let params = TrailingMartingaleEntryParams {
            initial_qty_fraction: 1e-6,
            ..Default::default()
        };
        for sign in [-1.0, 1.0] {
            assert_eq!(
                calc_reentry_qty(
                    100.0,
                    1e7,
                    sign * 9045.269825510173,
                    0.5,
                    &exchange,
                    &bot,
                    &runtime,
                    &params,
                    1.0
                ),
                4522.634912755086
            );
        }
    }

    #[test]
    fn reentry_unit_recovery_preserves_genuine_off_grid_sizes() {
        for sign in [-1.0, 1.0] {
            let size = sign * 0.477_f64.next_down();
            assert_eq!(
                round_(rounded_position_reentry_qty(size, 0.5, 0.001), 0.001),
                0.238
            );
        }
        // Preserve a distinct, authored factor immediately below 1.15.
        assert_eq!(
            round_(
                rounded_position_reentry_qty(5.0, 1.15_f64.next_down(), 0.1),
                0.1
            ),
            5.7
        );
    }

    #[test]
    fn large_reentry_products_preserve_resolvable_sub_half_units() {
        // Independent decimal reference: 10,000,000,003,871 * 1.19
        // = 11,900,000,004,606.49 venue units, which must round down.
        for sign in [-1.0, 1.0] {
            assert_eq!(
                round_(
                    rounded_position_reentry_qty(sign * 100_000.00003871, 1.19, 1e-8),
                    1e-8
                ),
                119_000.00004606
            );
        }
    }

    #[test]
    fn aligned_reentry_product_recovers_binary_half_step_noise() {
        for sign in [-1.0, 1.0] {
            let quantity = rounded_position_reentry_qty(sign * 5.0, 1.15, 0.1);
            assert!((quantity - 5.8).abs() < 1e-14);
            let below = rounded_position_reentry_qty(sign * 5.0, 1.15 - 1e-10, 0.1);
            assert!((below - 5.7).abs() < 1e-14);
            let above = rounded_position_reentry_qty(sign * 5.0, 1.15 + 1e-10, 0.1);
            assert!((above - 5.8).abs() < 1e-14);
        }
        // Large counts do not justify snapping a resolvable quarter-step.
        assert_eq!(
            rounded_position_reentry_qty(1.0, 1.0 + 2.5e-15, 1e-14),
            (100_000_000_000_000.0_f64 * (1.0 + 2.5e-15)).round() * 1e-14
        );
    }

    #[test]
    fn trailing_reentry_prices_preserve_aligned_targets_and_directional_rounding() {
        let exchange = ExchangeParams {
            qty_step: 0.001,
            price_step: 0.01,
            min_qty: 0.001,
            min_cost: 0.0,
            c_mult: 1.0,
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            total_wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let runtime = RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: 1.0,
        };
        for short in [false, true] {
            for retracement in [0.0, 0.001] {
                for offset in [0.0, 1e-8] {
                    let entry = TrailingMartingaleEntryParams {
                        ema_gate_mode: EmaGateMode::Disabled,
                        threshold_base: if short { 0.0011 } else { 0.0016 } + retracement,
                        retracement_base: retracement,
                        initial_qty_fraction: 0.0001,
                        reentry_qty_multiplier: 0.2,
                        ..Default::default()
                    };
                    let position = Position {
                        size: if short { -1.0 } else { 1.0 },
                        price: if short {
                            100.0 + offset
                        } else {
                            131.25 - offset
                        },
                    };
                    let state = StateParams {
                        balance: 1000.0,
                        order_book: OrderBook {
                            bid: 140.0,
                            ask: 90.0,
                        },
                        ..Default::default()
                    };
                    let trailing = TrailingPriceBundle {
                        min_since_open: 120.0,
                        max_since_min: 130.0,
                        max_since_open: 110.0,
                        min_since_max: 100.0,
                    };
                    let order = if short {
                        calc_trailing_entry_short(
                            &exchange, &state, &bot, &runtime, &entry, &position, &trailing, 1.0,
                        )
                    } else {
                        calc_trailing_entry_long(
                            &exchange, &state, &bot, &runtime, &entry, &position, &trailing, 1.0,
                        )
                    };
                    assert!(order.qty.abs() > 0.0);
                    let expected = match (short, offset == 0.0) {
                        (false, true) => 131.04,
                        (false, false) => 131.03,
                        (true, true) => 100.11,
                        (true, false) => 100.12,
                    };
                    assert!(
                        (order.price - expected).abs() < 1e-12,
                        "short={short}, retracement={retracement}, offset={offset}, price={}",
                        order.price
                    );
                }
            }
        }
    }

    #[test]
    fn aligned_reentry_quantity_half_steps_round_in_venue_units() {
        let mut exchange = make_exchange_params();
        exchange.qty_step = 0.001;
        exchange.min_qty = 0.0;
        exchange.min_cost = 0.0;
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            total_wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let runtime = RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: 1.0,
        };
        let mut entry = make_entry_params();
        entry.initial_qty_fraction = 0.0001;
        let calculate = |size, factor| {
            calc_reentry_qty(
                100.0, 1.0, size, factor, &exchange, &bot, &runtime, &entry, 1.0,
            )
        };
        // Decimal references: 0.477 * 0.5 = 0.2385; 0.85 * 1.19 = 1.0115.
        assert_eq!(calculate(0.477, 0.5), 0.239);
        assert_eq!(calculate(-0.477, 0.5), 0.239);
        assert_eq!(calculate(0.85, 1.19), 1.012);
        // Genuine differences on either side of a half-step remain distinct.
        assert_eq!(calculate(0.477, 0.5 - 1e-12), 0.238);
        assert_eq!(calculate(0.477, 0.5 + 1e-12), 0.239);
        assert_eq!(calculate(0.477 - 1e-8, 0.5), 0.238);
        assert_eq!(calculate(0.477 + 1e-8, 0.5), 0.239);
    }

    fn make_entry_params() -> TrailingMartingaleEntryParams {
        TrailingMartingaleEntryParams {
            ema_span_0_minutes: 0.0,
            ema_span_1_minutes: 0.0,
            reentry_qty_multiplier: 1.0,
            ema_gate_mode: EmaGateMode::Initial,
            threshold_base: 0.01,
            initial_ema_distance_fraction: 0.0,
            initial_qty_fraction: 0.01,
            retracement_base: 0.0,
            threshold_log_range_1h_slope: 0.25,
            threshold_log_range_1m_slope: 0.15,
            threshold_exposure_ratio_slope: 0.02,
            retracement_exposure_ratio_slope: 0.0,
            retracement_log_range_1h_slope: 0.0,
            retracement_log_range_1m_slope: 0.0,
        }
    }

    #[test]
    fn test_grid_entry_long_widens_spacing_with_volatility_and_wallet_exposure() {
        let exchange = make_exchange_params();
        let state = StateParams {
            balance: 100_000.0,
            order_book: crate::types::OrderBook {
                ask: 100.0,
                bid: 100.0,
                ..Default::default()
            },
            ema_bands: crate::types::EMABands {
                upper: 100.0,
                lower: 100.0,
            },
            log_range_ema_1h: 0.004,
            log_range_ema_1m: 0.002,
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            risk_we_excess_allowance_fraction: 0.0,
            ..Default::default()
        };
        let position = Position {
            size: 20.0,
            price: 100.0,
        };

        let order = calc_grid_entry_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &make_entry_params(),
            &position,
            1.0,
        );

        assert_eq!(order.order_type, OrderType::EntryGridNormalLong);
        assert_eq!(order.price, 98.8);
        assert_eq!(order.qty, 20.0);
    }
}
