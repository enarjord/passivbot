use crate::dynamic::{calc_dynamic_distance, checked_dynamic_distance, DynamicDistanceInputs};
use crate::entries::{calc_min_entry_qty, wallet_exposure_limit_ratio_with_allowance};
use crate::strategies::{StrategySide, TrailingMartingaleCloseParams};
use crate::types::{
    BotParams, ExchangeParams, Order, OrderType, Position, RuntimeOrderContext, StateParams,
    TrailingPriceBundle,
};
use crate::utils::{
    calc_wallet_exposure, cost_to_qty, quantize_price, quantize_qty, round_,
    round_compound_price_distance, round_price_distance, round_up, tolerant_round_dn_preserve_step,
    tolerant_round_up_preserve_step, RoundingMode,
};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct TrailingMartingaleCloseThresholdTerms {
    pub base: f64,
    pub wallet_exposure: f64,
    pub log_range_ema_1m: f64,
    pub log_range_ema_1h: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrailingMartingaleCloseDiagnostic {
    pub kind: &'static str,
    pub pside: &'static str,
    pub selected_mode: &'static str,
    pub order_type: String,
    pub qty: f64,
    pub price: f64,
    pub triggered: bool,
    pub status: &'static str,
    pub threshold_fraction: f64,
    pub threshold_met: bool,
    pub threshold_terms: TrailingMartingaleCloseThresholdTerms,
    pub retracement_fraction: f64,
    pub retracement_met: bool,
    pub wallet_exposure: f64,
    pub effective_wallet_exposure_limit_ratio: f64,
    pub wallet_exposure_ratio: f64,
    pub log_range_ema_1m: f64,
    pub log_range_ema_1h: f64,
    pub extrema: TrailingPriceBundle,
}

pub(crate) fn sort_closes_by_price(closes: &mut [Order], descending: bool, context: &str) {
    for order in closes.iter() {
        assert!(
            order.price.is_finite(),
            "{context}: non-finite close price {} for order_type {:?}",
            order.price,
            order.order_type
        );
    }
    if descending {
        closes.sort_by(|a, b| b.price.total_cmp(&a.price));
    } else {
        closes.sort_by(|a, b| a.price.total_cmp(&b.price));
    }
}

pub fn calc_close_qty(
    exchange_params: &ExchangeParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    position: &Position,
    close_qty_fraction: f64,
    balance: f64,
    close_price: f64,
) -> f64 {
    let full_psize = cost_to_qty(
        balance * wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context),
        position.price,
        exchange_params.c_mult,
    );
    let position_size_abs = position.size.abs();
    let leftover = f64::max(0.0, position_size_abs - full_psize);
    let min_entry_qty = calc_min_entry_qty(close_price, &exchange_params);
    let close_qty = f64::min(
        round_(position_size_abs, exchange_params.qty_step),
        f64::max(
            min_entry_qty,
            round_up(
                full_psize * close_qty_fraction + leftover,
                exchange_params.qty_step,
            ),
        ),
    );
    if close_qty > 0.0
        && close_qty < position_size_abs
        && position_size_abs - close_qty < min_entry_qty
    {
        position_size_abs
    } else {
        close_qty
    }
}

pub(crate) fn calc_wel_auto_reduce_long(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    position: &Position,
    wallet_exposure: f64,
) -> Option<Order> {
    if !bot_params.risk_wel_enforcer_enabled || bot_params.risk_wel_enforcer_threshold_ratio <= 0.0
    {
        return None;
    }
    if state_params.balance <= 0.0 || position.price <= 0.0 {
        return None;
    }
    let allowed_limit = wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context);
    if allowed_limit <= 0.0 {
        return None;
    }
    // Strict target: must enforce WE < target_exposure
    let target_exposure = allowed_limit * bot_params.risk_wel_enforcer_threshold_ratio;
    if wallet_exposure <= target_exposure {
        return None;
    }
    let position_size_abs = position.size.abs();
    if position_size_abs <= f64::EPSILON {
        return None;
    }
    // Compute strict reduction: ensure WE(new) < target_exposure after rounding/min constraints
    let target_psize_strict =
        (target_exposure * state_params.balance) / (position.price * exchange_params.c_mult);
    let market_price = if state_params.order_book.ask > 0.0 {
        state_params.order_book.ask
    } else {
        position.price
    };
    if market_price <= 0.0 {
        return None;
    }
    let close_price = tolerant_round_up_preserve_step(market_price, exchange_params.price_step)
        .max(exchange_params.price_step);
    let min_qty = calc_min_entry_qty(close_price, exchange_params);
    // Iteratively increase reduction until resulting WE is strictly below target or pos is fully closed
    let mut close_qty;
    let mut steps = 0usize;
    let max_steps = 10_000usize;
    let mut reduce_qty = (position_size_abs - target_psize_strict).max(0.0);
    if reduce_qty <= f64::EPSILON {
        // Already at or below target size: emit dust if exposure still over due to rounding
        reduce_qty = exchange_params.qty_step;
    }
    loop {
        let rq = round_up(reduce_qty, exchange_params.qty_step);
        close_qty = f64::min(
            position_size_abs,
            f64::max(min_qty, rq.min(position_size_abs)),
        );
        if close_qty <= f64::EPSILON {
            return None;
        }
        let new_abs_psize = (position_size_abs - close_qty).max(0.0);
        let new_exposure = calc_wallet_exposure(
            exchange_params.c_mult,
            state_params.balance,
            new_abs_psize,
            position.price,
        );
        if new_exposure < target_exposure - 1e-12 {
            break;
        }
        if new_abs_psize <= f64::EPSILON {
            break;
        }
        reduce_qty += exchange_params.qty_step;
        steps += 1;
        if steps > max_steps {
            // safeguard: break to avoid infinite loop
            break;
        }
    }
    Some(Order {
        qty: -close_qty,
        price: close_price,
        order_type: OrderType::CloseAutoReduceWelLong,
    })
}

pub(crate) fn calc_wel_auto_reduce_short(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    position: &Position,
    wallet_exposure: f64,
) -> Option<Order> {
    if !bot_params.risk_wel_enforcer_enabled || bot_params.risk_wel_enforcer_threshold_ratio <= 0.0
    {
        return None;
    }
    if state_params.balance <= 0.0 || position.price <= 0.0 {
        return None;
    }
    let allowed_limit = wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context);
    if allowed_limit <= 0.0 {
        return None;
    }
    // Strict target: must enforce WE < target_exposure
    let target_exposure = allowed_limit * bot_params.risk_wel_enforcer_threshold_ratio;
    if wallet_exposure <= target_exposure {
        return None;
    }
    let position_size_abs = position.size.abs();
    if position_size_abs <= f64::EPSILON {
        return None;
    }
    // Compute strict reduction: ensure WE(new) < target_exposure after rounding/min constraints
    let target_psize_strict =
        (target_exposure * state_params.balance) / (position.price * exchange_params.c_mult);
    let market_price = if state_params.order_book.bid > 0.0 {
        state_params.order_book.bid
    } else {
        position.price
    };
    if market_price <= 0.0 {
        return None;
    }
    let close_price = tolerant_round_dn_preserve_step(market_price, exchange_params.price_step)
        .max(exchange_params.price_step);
    let min_qty = calc_min_entry_qty(close_price, exchange_params);
    // Iteratively increase reduction until resulting WE is strictly below target or pos is fully closed
    let mut close_qty;
    let mut steps = 0usize;
    let max_steps = 10_000usize;
    let mut reduce_qty = (position_size_abs - target_psize_strict).max(0.0);
    if reduce_qty <= f64::EPSILON {
        reduce_qty = exchange_params.qty_step;
    }
    loop {
        let rq = round_up(reduce_qty, exchange_params.qty_step);
        close_qty = f64::min(
            position_size_abs,
            f64::max(min_qty, rq.min(position_size_abs)),
        );
        if close_qty <= f64::EPSILON {
            return None;
        }
        let new_abs_psize = (position_size_abs - close_qty).max(0.0);
        let new_exposure = calc_wallet_exposure(
            exchange_params.c_mult,
            state_params.balance,
            new_abs_psize,
            position.price,
        );
        if new_exposure < target_exposure - 1e-12 {
            break;
        }
        if new_abs_psize <= f64::EPSILON {
            break;
        }
        reduce_qty += exchange_params.qty_step;
        steps += 1;
        if steps > max_steps {
            break;
        }
    }
    Some(Order {
        qty: close_qty,
        price: close_price,
        order_type: OrderType::CloseAutoReduceWelShort,
    })
}

pub(crate) fn calc_close_retracement_fraction(
    state_params: &StateParams,
    close_params: &TrailingMartingaleCloseParams,
) -> f64 {
    calc_dynamic_distance(close_retracement_inputs(state_params, close_params))
}

fn close_retracement_inputs(
    state_params: &StateParams,
    close_params: &TrailingMartingaleCloseParams,
) -> DynamicDistanceInputs {
    DynamicDistanceInputs {
        log_range_ema_1m: state_params.log_range_ema_1m,
        log_range_ema_1h: state_params.log_range_ema_1h,
        log_range_1m_slope: close_params.retracement_log_range_1m_slope,
        log_range_1h_slope: close_params.retracement_log_range_1h_slope,
        wallet_exposure_ratio: 0.0,
        exposure_ratio_slope: 0.0,
        base: close_params.retracement_base_fraction,
    }
}

pub(crate) fn close_retracement_deferred(
    state_params: &StateParams,
    params: &TrailingMartingaleCloseParams,
    distance: f64,
) -> bool {
    crate::dynamic::is_flat_volatility_zero_distance(
        params.retracement_base_fraction,
        distance,
        params.retracement_log_range_1h_slope,
        params.retracement_log_range_1m_slope,
        state_params.log_range_ema_1h,
        state_params.log_range_ema_1m,
    )
}

pub(crate) fn calc_close_threshold_fraction(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
) -> f64 {
    let wallet_exposure_limit_ratio =
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context);
    let wallet_exposure_ratio = if wallet_exposure_limit_ratio > 0.0 {
        calc_wallet_exposure(
            exchange_params.c_mult,
            state_params.balance,
            position.size.abs(),
            position.price,
        ) / wallet_exposure_limit_ratio
    } else {
        0.0
    };
    close_params.threshold_base_fraction
        + wallet_exposure_ratio * close_params.threshold_exposure_ratio_slope
        + state_params.log_range_ema_1m * close_params.threshold_log_range_1m_slope
        + state_params.log_range_ema_1h * close_params.threshold_log_range_1h_slope
}

pub fn calc_grid_close_long(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
) -> Order {
    if position.size <= 0.0 {
        return Order::default();
    }
    let threshold_fraction = calc_close_threshold_fraction(
        exchange_params,
        state_params,
        bot_params,
        runtime_context,
        close_params,
        position,
    );
    let close_price = f64::max(
        state_params.order_book.ask,
        round_price_distance(
            position.price,
            threshold_fraction,
            exchange_params.price_step,
            RoundingMode::Ceil,
        ),
    );
    let qty_fraction = if close_params.threshold_exposure_ratio_slope == 0.0 {
        1.0
    } else {
        close_params.qty_fraction
    };
    let close_qty = -calc_close_qty(
        &exchange_params,
        &bot_params,
        runtime_context,
        &position,
        qty_fraction,
        state_params.balance,
        close_price,
    );
    Order {
        qty: close_qty,
        price: close_price,
        order_type: OrderType::CloseGridLong,
    }
}

pub fn calc_trailing_close_long(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Order {
    if position.size == 0.0 {
        return Order::default();
    }
    let close_trailing_threshold_fraction = calc_close_threshold_fraction(
        exchange_params,
        state_params,
        bot_params,
        runtime_context,
        close_params,
        position,
    );
    let close_trailing_retracement_fraction =
        calc_close_retracement_fraction(state_params, close_params);
    if close_trailing_threshold_fraction <= 0.0 {
        // means trailing close immediately from pos open
        if close_trailing_retracement_fraction > 0.0
            && trailing_price_bundle.min_since_max
                < trailing_price_bundle.max_since_open * (1.0 - close_trailing_retracement_fraction)
        {
            Order {
                qty: -calc_close_qty(
                    &exchange_params,
                    &bot_params,
                    runtime_context,
                    &position,
                    close_params.qty_fraction,
                    state_params.balance,
                    state_params.order_book.ask,
                ),
                price: state_params.order_book.ask,
                order_type: OrderType::CloseTrailingLong,
            }
        } else {
            Order {
                qty: 0.0,
                price: 0.0,
                order_type: OrderType::CloseTrailingLong,
            }
        }
    } else {
        // means trailing close will activate only after a threshold
        if close_trailing_retracement_fraction <= 0.0 {
            // close at threshold
            let close_price = f64::max(
                state_params.order_book.ask,
                round_price_distance(
                    position.price,
                    close_trailing_threshold_fraction,
                    exchange_params.price_step,
                    RoundingMode::Ceil,
                ),
            );
            Order {
                qty: -calc_close_qty(
                    &exchange_params,
                    &bot_params,
                    runtime_context,
                    &position,
                    close_params.qty_fraction,
                    state_params.balance,
                    close_price,
                ),
                price: close_price,
                order_type: OrderType::CloseTrailingLong,
            }
        } else {
            // close if both conditions are met
            if trailing_price_bundle.max_since_open
                > position.price * (1.0 + close_trailing_threshold_fraction)
                && trailing_price_bundle.min_since_max
                    < trailing_price_bundle.max_since_open
                        * (1.0 - close_trailing_retracement_fraction)
            {
                let close_price = f64::max(
                    state_params.order_book.ask,
                    round_compound_price_distance(
                        position.price,
                        close_trailing_threshold_fraction,
                        -close_trailing_retracement_fraction,
                        exchange_params.price_step,
                        RoundingMode::Ceil,
                    ),
                );
                Order {
                    qty: -calc_close_qty(
                        &exchange_params,
                        &bot_params,
                        runtime_context,
                        &position,
                        close_params.qty_fraction,
                        state_params.balance,
                        close_price,
                    ),
                    price: close_price,
                    order_type: OrderType::CloseTrailingLong,
                }
            } else {
                Order {
                    qty: 0.0,
                    price: 0.0,
                    order_type: OrderType::CloseTrailingLong,
                }
            }
        }
    }
}

// Size against the selected raw price first, then normalize executable intent.
// Single-order backtest peeks must use the same price as expanded close bundles.
fn quantize_close_price(mut order: Order, exchange_params: &ExchangeParams) -> Order {
    order.price = quantize_price(
        order.price,
        exchange_params.price_step,
        RoundingMode::Nearest,
        "calc_next_close::price",
    );
    order
}

pub fn calc_next_close_long(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Order {
    if position.size == 0.0 {
        // no position
        return Order::default();
    }
    let wallet_exposure = calc_wallet_exposure(
        exchange_params.c_mult,
        state_params.balance,
        position.size,
        position.price,
    );
    if let Some(order) = calc_wel_auto_reduce_long(
        exchange_params,
        state_params,
        bot_params,
        runtime_context,
        position,
        wallet_exposure,
    ) {
        return quantize_close_price(order, exchange_params);
    }
    let retracement = calc_close_retracement_fraction(state_params, close_params);
    if close_retracement_deferred(state_params, close_params, retracement) {
        return Order::default();
    }
    let order = if retracement > 0.0 {
        calc_trailing_close_long(
            exchange_params,
            state_params,
            bot_params,
            runtime_context,
            close_params,
            position,
            trailing_price_bundle,
        )
    } else {
        calc_grid_close_long(
            exchange_params,
            state_params,
            bot_params,
            runtime_context,
            close_params,
            position,
        )
    };
    quantize_close_price(order, exchange_params)
}

pub fn calc_grid_close_short(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
) -> Order {
    let position_size_abs = position.size.abs();
    if position_size_abs == 0.0 {
        return Order::default();
    }
    let threshold_fraction = calc_close_threshold_fraction(
        exchange_params,
        state_params,
        bot_params,
        runtime_context,
        close_params,
        position,
    );
    let close_price = f64::min(
        state_params.order_book.bid,
        round_price_distance(
            position.price,
            -threshold_fraction,
            exchange_params.price_step,
            RoundingMode::Floor,
        ),
    );
    let qty_fraction = if close_params.threshold_exposure_ratio_slope == 0.0 {
        1.0
    } else {
        close_params.qty_fraction
    };
    let close_qty = calc_close_qty(
        &exchange_params,
        &bot_params,
        runtime_context,
        &position,
        qty_fraction,
        state_params.balance,
        close_price,
    );
    Order {
        qty: close_qty,
        price: close_price,
        order_type: OrderType::CloseGridShort,
    }
}

pub fn calc_trailing_close_short(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Order {
    let position_size_abs = position.size.abs();
    if position_size_abs == 0.0 {
        return Order::default();
    }
    let close_trailing_threshold_fraction = calc_close_threshold_fraction(
        exchange_params,
        state_params,
        bot_params,
        runtime_context,
        close_params,
        position,
    );
    let close_trailing_retracement_fraction =
        calc_close_retracement_fraction(state_params, close_params);
    if close_trailing_threshold_fraction <= 0.0 {
        // means trailing stop immediately from pos open
        if close_trailing_retracement_fraction > 0.0
            && trailing_price_bundle.max_since_min
                > trailing_price_bundle.min_since_open * (1.0 + close_trailing_retracement_fraction)
        {
            Order {
                qty: calc_close_qty(
                    &exchange_params,
                    &bot_params,
                    runtime_context,
                    &position,
                    close_params.qty_fraction,
                    state_params.balance,
                    state_params.order_book.bid,
                ),
                price: state_params.order_book.bid,
                order_type: OrderType::CloseTrailingShort,
            }
        } else {
            Order {
                qty: 0.0,
                price: 0.0,
                order_type: OrderType::CloseTrailingShort,
            }
        }
    } else {
        // means trailing stop will activate only after a threshold
        if close_trailing_retracement_fraction <= 0.0 {
            // close at threshold
            let close_price = f64::min(
                state_params.order_book.bid,
                round_price_distance(
                    position.price,
                    -close_trailing_threshold_fraction,
                    exchange_params.price_step,
                    RoundingMode::Floor,
                ),
            );
            Order {
                qty: calc_close_qty(
                    &exchange_params,
                    &bot_params,
                    runtime_context,
                    &position,
                    close_params.qty_fraction,
                    state_params.balance,
                    close_price,
                ),
                price: close_price,
                order_type: OrderType::CloseTrailingShort,
            }
        } else {
            if trailing_price_bundle.min_since_open
                < position.price * (1.0 - close_trailing_threshold_fraction)
                && trailing_price_bundle.max_since_min
                    > trailing_price_bundle.min_since_open
                        * (1.0 + close_trailing_retracement_fraction)
            {
                let close_price = f64::min(
                    state_params.order_book.bid,
                    round_compound_price_distance(
                        position.price,
                        -close_trailing_threshold_fraction,
                        close_trailing_retracement_fraction,
                        exchange_params.price_step,
                        RoundingMode::Floor,
                    ),
                );
                Order {
                    qty: calc_close_qty(
                        &exchange_params,
                        &bot_params,
                        runtime_context,
                        &position,
                        close_params.qty_fraction,
                        state_params.balance,
                        close_price,
                    ),
                    price: close_price,
                    order_type: OrderType::CloseTrailingShort,
                }
            } else {
                Order {
                    qty: 0.0,
                    price: 0.0,
                    order_type: OrderType::CloseTrailingShort,
                }
            }
        }
    }
}

pub fn calc_next_close_short(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Order {
    let position_size_abs = position.size.abs();
    if position_size_abs == 0.0 {
        // no position
        return Order::default();
    }
    let wallet_exposure = calc_wallet_exposure(
        exchange_params.c_mult,
        state_params.balance,
        position_size_abs,
        position.price,
    );
    if let Some(order) = calc_wel_auto_reduce_short(
        exchange_params,
        state_params,
        bot_params,
        runtime_context,
        position,
        wallet_exposure,
    ) {
        return quantize_close_price(order, exchange_params);
    }
    let retracement = calc_close_retracement_fraction(state_params, close_params);
    if close_retracement_deferred(state_params, close_params, retracement) {
        return Order::default();
    }
    let order = if retracement > 0.0 {
        calc_trailing_close_short(
            exchange_params,
            state_params,
            bot_params,
            runtime_context,
            close_params,
            position,
            trailing_price_bundle,
        )
    } else {
        calc_grid_close_short(
            exchange_params,
            state_params,
            bot_params,
            runtime_context,
            close_params,
            position,
        )
    };
    quantize_close_price(order, exchange_params)
}

pub fn calc_trailing_martingale_close_diagnostic(
    side: StrategySide,
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> TrailingMartingaleCloseDiagnostic {
    let effective_wallet_exposure_limit_ratio =
        wallet_exposure_limit_ratio_with_allowance(bot_params, runtime_context);
    let wallet_exposure = calc_wallet_exposure(
        exchange_params.c_mult,
        state_params.balance,
        position.size,
        position.price,
    );
    let wallet_exposure_ratio = if effective_wallet_exposure_limit_ratio > 0.0 {
        wallet_exposure / effective_wallet_exposure_limit_ratio
    } else {
        0.0
    };
    let threshold_fraction = calc_close_threshold_fraction(
        exchange_params,
        state_params,
        bot_params,
        runtime_context,
        close_params,
        position,
    );
    // Serde emits an unavailable projection as null. Skip order evaluation
    // when an overflowing distance cannot produce a meaningful diagnostic.
    let retracement_fraction =
        checked_dynamic_distance(close_retracement_inputs(state_params, close_params))
            .unwrap_or(f64::NAN);

    let (pside, threshold_met, retracement_met, order) = match side {
        _ if !threshold_fraction.is_finite() || !retracement_fraction.is_finite() => (
            match side {
                StrategySide::Long => "long",
                StrategySide::Short => "short",
            },
            false,
            false,
            Order::default(),
        ),
        StrategySide::Long => (
            "long",
            threshold_fraction <= 0.0
                || trailing_price_bundle.max_since_open
                    > position.price * (1.0 + threshold_fraction),
            retracement_fraction <= 0.0
                || trailing_price_bundle.min_since_max
                    < trailing_price_bundle.max_since_open * (1.0 - retracement_fraction),
            calc_next_close_long(
                exchange_params,
                state_params,
                bot_params,
                runtime_context,
                close_params,
                position,
                trailing_price_bundle,
            ),
        ),
        StrategySide::Short => (
            "short",
            threshold_fraction <= 0.0
                || trailing_price_bundle.min_since_open
                    < position.price * (1.0 - threshold_fraction),
            retracement_fraction <= 0.0
                || trailing_price_bundle.max_since_min
                    > trailing_price_bundle.min_since_open * (1.0 + retracement_fraction),
            calc_next_close_short(
                exchange_params,
                state_params,
                bot_params,
                runtime_context,
                close_params,
                position,
                trailing_price_bundle,
            ),
        ),
    };
    let triggered = order.qty != 0.0
        && matches!(
            order.order_type,
            OrderType::CloseTrailingLong | OrderType::CloseTrailingShort
        );
    let selected_mode = match order.order_type {
        OrderType::CloseTrailingLong | OrderType::CloseTrailingShort => "trailing",
        OrderType::CloseGridLong | OrderType::CloseGridShort => "grid",
        OrderType::CloseUnstuckLong | OrderType::CloseUnstuckShort => "unstuck",
        OrderType::CloseAutoReduceWelLong | OrderType::CloseAutoReduceWelShort => "auto_reduce",
        OrderType::ClosePanicLong | OrderType::ClosePanicShort => "panic",
        OrderType::Empty => "none",
        _ => "other",
    };
    let status = if !threshold_fraction.is_finite() || !retracement_fraction.is_finite() {
        "unavailable"
    } else if triggered {
        "triggered"
    } else if !threshold_met {
        "waiting_threshold"
    } else if !retracement_met {
        "waiting_retracement"
    } else {
        "armed"
    };

    TrailingMartingaleCloseDiagnostic {
        kind: "close",
        pside,
        selected_mode,
        order_type: order.order_type.to_string(),
        qty: order.qty,
        price: order.price,
        triggered,
        status,
        threshold_fraction,
        threshold_met,
        threshold_terms: TrailingMartingaleCloseThresholdTerms {
            base: close_params.threshold_base_fraction,
            wallet_exposure: wallet_exposure_ratio * close_params.threshold_exposure_ratio_slope,
            log_range_ema_1m: state_params.log_range_ema_1m
                * close_params.threshold_log_range_1m_slope,
            log_range_ema_1h: state_params.log_range_ema_1h
                * close_params.threshold_log_range_1h_slope,
        },
        retracement_fraction,
        retracement_met,
        wallet_exposure,
        effective_wallet_exposure_limit_ratio,
        wallet_exposure_ratio,
        log_range_ema_1m: state_params.log_range_ema_1m,
        log_range_ema_1h: state_params.log_range_ema_1h,
        extrema: trailing_price_bundle.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_runtime_context() -> RuntimeOrderContext {
        RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: 1.0,
        }
    }

    fn make_exchange_params() -> ExchangeParams {
        ExchangeParams {
            qty_step: 0.01,
            price_step: 0.01,
            min_qty: 0.0,
            min_cost: 0.0,
            c_mult: 1.0,
            ..Default::default()
        }
    }

    fn make_close_params() -> TrailingMartingaleCloseParams {
        TrailingMartingaleCloseParams {
            qty_fraction: 1.0,
            threshold_base_fraction: 0.01,
            threshold_exposure_ratio_slope: 0.0,
            threshold_log_range_1h_slope: 0.0,
            threshold_log_range_1m_slope: 0.0,
            retracement_base_fraction: 0.0,
            retracement_log_range_1h_slope: 0.0,
            retracement_log_range_1m_slope: 0.0,
        }
    }

    #[test]
    fn signed_threshold_switches_between_grid_and_immediate_trailing_at_positive_range() {
        let exchange = make_exchange_params();
        let bot = make_recursive_close_bot();
        let mut state = make_recursive_close_state();
        state.order_book.ask = 90.0;
        state.log_range_ema_1m = 0.02;
        let position = Position {
            size: 2.0,
            price: 100.0,
        };
        let trailing = TrailingPriceBundle {
            max_since_open: 95.0,
            min_since_max: 90.0,
            ..Default::default()
        };
        let mut close = make_close_params();
        close.qty_fraction = 0.01;
        close.threshold_base_fraction = -0.02;
        let order = |params| {
            calc_next_close_long(
                &exchange,
                &state,
                &bot,
                &make_runtime_context(),
                &params,
                &position,
                &trailing,
            )
        };
        let grid = order(close);
        assert_eq!(
            (grid.order_type, grid.price, grid.qty),
            (OrderType::CloseGridLong, 98.0, -2.0)
        );
        close.retracement_log_range_1m_slope = 0.5;
        let retraced = order(close);
        assert_eq!(retraced.order_type, OrderType::CloseTrailingLong);
        assert!(retraced.qty < 0.0);
        assert_eq!(retraced.price, state.order_book.ask);
    }

    #[test]
    fn test_wel_strict_reduce_long_minimal() {
        let exchange = make_exchange_params();
        // Balance 1000, price 100, psize 10.001 -> WE = 1.0001; target = 1.0
        let state = StateParams {
            balance: 1000.0,
            order_book: crate::types::OrderBook {
                ask: 100.009,
                bid: 100.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0, // WEL_base
            risk_we_excess_allowance_fraction: 0.0,
            risk_wel_enforcer_threshold_ratio: 1.0,
            ..Default::default()
        };
        let pos = Position {
            size: 10.001,
            price: 100.0,
        };
        let we = calc_wallet_exposure(exchange.c_mult, state.balance, pos.size, pos.price);
        assert!(we > 1.0);
        let order = super::calc_wel_auto_reduce_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &pos,
            we,
        )
        .expect("should emit strict reduce order");
        assert!(order.qty < 0.0);
        assert_eq!(order.price, 100.01);
        assert!(order.price >= state.order_book.ask);
        let new_psize = (pos.size - order.qty.abs()).max(0.0);
        let new_we = calc_wallet_exposure(exchange.c_mult, state.balance, new_psize, pos.price);
        assert!(new_we < 1.0, "new_we={} not strictly below target", new_we);
    }

    #[test]
    fn test_wel_enforcer_caps_excess_at_total_limit_for_single_position() {
        let exchange = make_exchange_params();
        let state = StateParams {
            balance: 1000.0,
            order_book: crate::types::OrderBook {
                ask: 100.0,
                bid: 100.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            total_wallet_exposure_limit_ratio: 1.0,
            n_positions: 1,
            risk_we_excess_allowance_fraction: 1.5,
            risk_wel_enforcer_threshold_ratio: 1.0,
            ..Default::default()
        };
        let pos = Position {
            size: 12.0,
            price: 100.0,
        };
        let we = calc_wallet_exposure(exchange.c_mult, state.balance, pos.size, pos.price);
        assert!(we > 1.0);
        let order = super::calc_wel_auto_reduce_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &pos,
            we,
        )
        .expect("single-position excess must be capped by TWEL");
        let new_psize = (pos.size - order.qty.abs()).max(0.0);
        let new_we = calc_wallet_exposure(exchange.c_mult, state.balance, new_psize, pos.price);
        assert!(new_we < 1.0, "new_we={} not strictly below target", new_we);
    }

    #[test]
    fn test_wel_enforcer_disabled_suppresses_reduce() {
        let exchange = make_exchange_params();
        let state = StateParams {
            balance: 1000.0,
            order_book: crate::types::OrderBook {
                ask: 100.0,
                bid: 100.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            risk_wel_enforcer_enabled: false,
            risk_wel_enforcer_threshold_ratio: 1.0,
            ..Default::default()
        };
        let pos = Position {
            size: 11.0,
            price: 100.0,
        };
        let we = calc_wallet_exposure(exchange.c_mult, state.balance, pos.size, pos.price);
        assert!(we > 1.0);
        assert!(super::calc_wel_auto_reduce_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &pos,
            we,
        )
        .is_none());
    }

    #[test]
    fn test_wel_long_recomputes_minimum_from_quantized_limit_price() {
        let exchange = ExchangeParams {
            qty_step: 0.001,
            price_step: 0.01,
            min_qty: 0.0,
            min_cost: 5.0,
            c_mult: 1.0,
            ..Default::default()
        };
        let state = StateParams {
            balance: 1000.0,
            order_book: crate::types::OrderBook {
                ask: 3.003,
                bid: 3.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            risk_wel_enforcer_threshold_ratio: 1.0,
            ..Default::default()
        };
        let pos = Position {
            size: 10.001,
            price: 100.0,
        };
        let we = calc_wallet_exposure(exchange.c_mult, state.balance, pos.size, pos.price);

        let order = super::calc_wel_auto_reduce_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &pos,
            we,
        )
        .expect("should emit WEL reducer");

        assert_eq!(order.price, 3.01);
        assert!((order.qty - -1.662).abs() < 1e-12);
        assert!(order.price >= state.order_book.ask);
        assert!(order.qty.abs() * order.price * exchange.c_mult >= exchange.min_cost);
    }

    #[test]
    fn test_wel_strict_reduce_short_with_rounding() {
        let exchange = ExchangeParams {
            qty_step: 0.5,
            price_step: 0.5,
            min_qty: 0.0,
            min_cost: 0.0,
            c_mult: 1.0,
            ..Default::default()
        };
        let state = StateParams {
            balance: 500.0,
            order_book: crate::types::OrderBook {
                ask: 50.0,
                bid: 49.991,
                ..Default::default()
            },
            ..Default::default()
        };
        // price 50, psize 10.1 -> WE = (10.1*50)/500 = 1.01; target=1.0
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            risk_we_excess_allowance_fraction: 0.0,
            risk_wel_enforcer_threshold_ratio: 1.0,
            ..Default::default()
        };
        let pos = Position {
            size: -10.1,
            price: 50.0,
        };
        let we = calc_wallet_exposure(exchange.c_mult, state.balance, pos.size.abs(), pos.price);
        assert!(we > 1.0);
        let order = super::calc_wel_auto_reduce_short(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &pos,
            we,
        )
        .expect("should emit strict reduce order");
        assert!(order.qty > 0.0);
        assert_eq!(order.price, 49.5);
        assert!(order.price <= state.order_book.bid);
        let new_psize = (pos.size.abs() - order.qty.abs()).max(0.0);
        let new_we = calc_wallet_exposure(exchange.c_mult, state.balance, new_psize, pos.price);
        assert!(new_we < 1.0, "new_we={} not strictly below target", new_we);
    }

    #[test]
    fn tiny_price_steps_preserve_resolvable_off_tick_close_targets() {
        let mut exchange = make_exchange_params();
        exchange.price_step = 1e-8;
        let state = StateParams {
            balance: 1e9,
            order_book: crate::types::OrderBook {
                ask: 1.0,
                bid: 200_000.0,
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let runtime = make_runtime_context();
        let close = TrailingMartingaleCloseParams {
            threshold_base_fraction: 0.0,
            threshold_exposure_ratio_slope: 0.0,
            threshold_log_range_1h_slope: 0.0,
            threshold_log_range_1m_slope: 0.0,
            retracement_base_fraction: 0.0,
            ..make_close_params()
        };
        for ulps in 1..=8 {
            let long_price = f64::from_bits(100_000.0_f64.to_bits() + ulps);
            let short_price = f64::from_bits(100_000.00000001_f64.to_bits() - ulps);
            let long = calc_grid_close_long(
                &exchange,
                &state,
                &bot,
                &runtime,
                &close,
                &Position {
                    size: 1.0,
                    price: long_price,
                },
            );
            let short = calc_grid_close_short(
                &exchange,
                &state,
                &bot,
                &runtime,
                &close,
                &Position {
                    size: -1.0,
                    price: short_price,
                },
            );
            assert_eq!(long.price, 100_000.00000001, "long offset {ulps} ULP");
            assert_eq!(short.price, 100_000.0, "short offset {ulps} ULP");
        }
    }

    #[test]
    fn close_prices_preserve_aligned_ticks_and_genuine_off_tick_distances() {
        let mut exchange = make_exchange_params();
        exchange.price_step = 0.01;
        let state = StateParams {
            balance: 10_000.0,
            order_book: crate::types::OrderBook {
                ask: 1.0,
                bid: 200.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            ..Default::default()
        };
        let runtime = make_runtime_context();
        let mut close = TrailingMartingaleCloseParams {
            threshold_base_fraction: 0.0,
            threshold_exposure_ratio_slope: 0.0,
            threshold_log_range_1h_slope: 0.0,
            threshold_log_range_1m_slope: 0.0,
            retracement_base_fraction: 0.0,
            ..make_close_params()
        };
        let grid_long = |price, params: &TrailingMartingaleCloseParams| {
            calc_grid_close_long(
                &exchange,
                &state,
                &bot,
                &runtime,
                params,
                &Position { size: 1.0, price },
            )
            .price
        };
        let grid_short = |price, params: &TrailingMartingaleCloseParams| {
            calc_grid_close_short(
                &exchange,
                &state,
                &bot,
                &runtime,
                params,
                &Position { size: -1.0, price },
            )
            .price
        };
        // A zero threshold must not manufacture a profitable extra tick.
        assert_eq!(grid_long(130.08, &close), 130.08);
        assert_eq!(grid_short(131.04, &close), 131.04);
        assert_eq!(grid_long(130.08 + 1e-8, &close), 130.09);
        assert_eq!(grid_short(131.04 - 1e-8, &close), 131.03);
        // Decimal reference: 100 * 1.0011 = 100.11.
        close.threshold_base_fraction = 0.0011;
        assert_eq!(grid_long(100.0, &close), 100.11);
        assert_eq!(
            calc_trailing_close_long(
                &exchange,
                &state,
                &bot,
                &runtime,
                &close,
                &Position {
                    size: 1.0,
                    price: 100.0
                },
                &TrailingPriceBundle::default()
            )
            .price,
            100.11
        );
        // Decimal reference: 131.25 * (1 - 0.0016) = 131.04.
        close.threshold_base_fraction = 0.0016;
        assert_eq!(grid_short(131.25, &close), 131.04);
        assert_eq!(
            calc_trailing_close_short(
                &exchange,
                &state,
                &bot,
                &runtime,
                &close,
                &Position {
                    size: -1.0,
                    price: 131.25
                },
                &TrailingPriceBundle::default()
            )
            .price,
            131.04
        );
        // The threshold/retracement branch uses the same directional contract.
        close.threshold_base_fraction = 0.0013;
        close.retracement_base_fraction = 0.0002;
        close.retracement_log_range_1h_slope = 0.0;
        close.retracement_log_range_1m_slope = 0.0;
        let trail = TrailingPriceBundle {
            max_since_open: 101.0,
            min_since_max: 100.5,
            min_since_open: 130.0,
            max_since_min: 130.5,
        };
        assert_eq!(
            calc_trailing_close_long(
                &exchange,
                &state,
                &bot,
                &runtime,
                &close,
                &Position {
                    size: 1.0,
                    price: 100.0
                },
                &trail
            )
            .price,
            100.11
        );
        close.threshold_base_fraction = 0.0018;
        assert_eq!(
            calc_trailing_close_short(
                &exchange,
                &state,
                &bot,
                &runtime,
                &close,
                &Position {
                    size: -1.0,
                    price: 131.25
                },
                &trail
            )
            .price,
            131.04
        );
    }

    #[test]
    fn test_grid_close_long_adds_volatility_and_wallet_exposure_threshold() {
        let exchange = make_exchange_params();
        let state = StateParams {
            balance: 10_000.0,
            order_book: crate::types::OrderBook {
                ask: 100.0,
                bid: 100.0,
                ..Default::default()
            },
            log_range_ema_1h: 0.004,
            log_range_ema_1m: 0.002,
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 1.0,
            risk_we_excess_allowance_fraction: 0.0,
            ..Default::default()
        };
        let close = TrailingMartingaleCloseParams {
            threshold_base_fraction: 0.008,
            threshold_exposure_ratio_slope: -0.002,
            threshold_log_range_1h_slope: 0.25,
            threshold_log_range_1m_slope: 0.15,
            qty_fraction: 0.1,
            ..make_close_params()
        };
        let pos = Position {
            size: 50.0,
            price: 100.0,
        };

        let order = calc_grid_close_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &close,
            &pos,
        );

        assert_eq!(order.order_type, OrderType::CloseGridLong);
        assert_eq!(order.price, 100.83);
        assert_eq!(order.qty, -10.0);
    }

    fn make_recursive_close_state() -> StateParams {
        StateParams {
            balance: 10_000.0,
            order_book: crate::types::OrderBook {
                ask: 100.0,
                bid: 100.0,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn make_recursive_close_bot() -> BotParams {
        BotParams {
            wallet_exposure_limit_ratio: 1.0,
            risk_we_excess_allowance_fraction: 0.0,
            risk_wel_enforcer_enabled: false,
            risk_wel_enforcer_threshold_ratio: 0.0,
            ..Default::default()
        }
    }

    #[test]
    fn test_recursive_grid_close_long_negative_we_weight_ascends_as_exposure_falls() {
        let exchange = make_exchange_params();
        let state = make_recursive_close_state();
        let bot = make_recursive_close_bot();
        let close = TrailingMartingaleCloseParams {
            qty_fraction: 0.1,
            threshold_base_fraction: 0.02,
            threshold_exposure_ratio_slope: -0.01,
            ..make_close_params()
        };
        let pos = Position {
            size: 100.0,
            price: 100.0,
        };

        let closes = calc_closes_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &close,
            &pos,
            &TrailingPriceBundle::default(),
        );

        assert_eq!(closes.len(), 10);
        assert!(closes
            .iter()
            .all(|order| order.order_type == OrderType::CloseGridLong));
        for (idx, order) in closes.iter().enumerate() {
            let expected_price = 101.0 + idx as f64 * 0.1;
            assert!(
                (order.price - expected_price).abs() < 1e-12,
                "idx={} price={} expected={}",
                idx,
                order.price,
                expected_price
            );
            assert!((order.qty + 10.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_recursive_grid_close_long_positive_we_weight_sorts_returned_orders() {
        let exchange = make_exchange_params();
        let state = make_recursive_close_state();
        let bot = make_recursive_close_bot();
        let close = TrailingMartingaleCloseParams {
            qty_fraction: 0.1,
            threshold_base_fraction: 0.01,
            threshold_exposure_ratio_slope: 0.01,
            ..make_close_params()
        };
        let pos = Position {
            size: 100.0,
            price: 100.0,
        };

        let closes = calc_closes_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &close,
            &pos,
            &TrailingPriceBundle::default(),
        );

        assert_eq!(closes.len(), 10);
        assert!(closes
            .iter()
            .all(|order| order.order_type == OrderType::CloseGridLong));
        // Recursive generation produces 102.0, 101.9, ..., 101.1 as exposure falls; the public
        // close list is sorted ascending before returning.
        for (idx, order) in closes.iter().enumerate() {
            let expected_price = 101.1 + idx as f64 * 0.1;
            assert!(
                (order.price - expected_price).abs() < 1e-12,
                "idx={} price={} expected={}",
                idx,
                order.price,
                expected_price
            );
            assert!((order.qty + 10.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_grid_close_long_zero_we_weight_ignores_qty_pct_and_closes_full_position() {
        let exchange = make_exchange_params();
        let state = make_recursive_close_state();
        let bot = make_recursive_close_bot();
        let close = TrailingMartingaleCloseParams {
            qty_fraction: 0.1,
            threshold_base_fraction: 0.01,
            threshold_exposure_ratio_slope: 0.0,
            ..make_close_params()
        };
        let pos = Position {
            size: 100.0,
            price: 100.0,
        };

        let closes = calc_closes_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &close,
            &pos,
            &TrailingPriceBundle::default(),
        );

        assert_eq!(closes.len(), 1);
        assert_eq!(closes[0].order_type, OrderType::CloseGridLong);
        assert_eq!(closes[0].price, 101.0);
        assert_eq!(closes[0].qty, -100.0);
    }

    #[test]
    fn test_trailing_close_long_returns_single_order_not_recursive_grid() {
        let exchange = make_exchange_params();
        let state = make_recursive_close_state();
        let bot = make_recursive_close_bot();
        let close = TrailingMartingaleCloseParams {
            qty_fraction: 0.1,
            threshold_base_fraction: 0.01,
            threshold_exposure_ratio_slope: -0.005,
            retracement_base_fraction: 0.002,
            ..make_close_params()
        };
        let pos = Position {
            size: 100.0,
            price: 100.0,
        };
        let trailing = TrailingPriceBundle {
            max_since_open: 102.0,
            min_since_max: 101.0,
            ..Default::default()
        };

        let closes = calc_closes_long(
            &exchange,
            &state,
            &bot,
            &make_runtime_context(),
            &close,
            &pos,
            &trailing,
        );

        assert_eq!(closes.len(), 1);
        assert_eq!(closes[0].order_type, OrderType::CloseTrailingLong);
        assert_eq!(closes[0].price, 100.3);
        assert_eq!(closes[0].qty, -10.0);
    }

    #[test]
    #[should_panic(expected = "calc_closes_long: non-finite close price")]
    fn test_sort_closes_by_price_rejects_non_finite_price() {
        let mut closes = vec![Order {
            qty: -1.0,
            price: f64::NAN,
            order_type: OrderType::CloseGridLong,
        }];
        sort_closes_by_price(&mut closes, false, "calc_closes_long");
    }

    #[test]
    fn test_calc_closes_long_same_price_merge_preserves_wel_auto_reduce_order_type() {
        let exchange = make_exchange_params();
        let state = StateParams {
            balance: 1000.0,
            order_book: crate::types::OrderBook {
                bid: 100.0,
                ask: 100.0,
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 0.5,
            risk_we_excess_allowance_fraction: 0.0,
            risk_wel_enforcer_enabled: true,
            risk_wel_enforcer_threshold_ratio: 1.0,
            ..Default::default()
        };
        let runtime_context = RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: 0.5,
        };
        let pos = Position {
            size: 10.0,
            price: 100.0,
        };

        // Case 1: full position merges at the same price as WEL auto-reduce.
        let full_merge_close = TrailingMartingaleCloseParams {
            qty_fraction: 0.5,
            threshold_base_fraction: 0.0,
            threshold_exposure_ratio_slope: 0.0,
            ..make_close_params()
        };
        let full_closes = calc_closes_long(
            &exchange,
            &state,
            &bot,
            &runtime_context,
            &full_merge_close,
            &pos,
            &TrailingPriceBundle::default(),
        );
        assert_eq!(full_closes.len(), 1);
        assert_eq!(full_closes[0].order_type, OrderType::CloseAutoReduceWelLong);
        assert_eq!(full_closes[0].price, 100.0);
        assert_eq!(full_closes[0].qty, -10.0);

        // Case 2: first grid rung merges with WEL at ask, later grid rung at higher price stays CloseGridLong.
        let partial_state = StateParams {
            balance: 1000.0,
            order_book: crate::types::OrderBook {
                bid: 101.0,
                ask: 101.0,
            },
            ..Default::default()
        };
        let partial_merge_close = TrailingMartingaleCloseParams {
            qty_fraction: 0.5,
            threshold_base_fraction: 0.015,
            threshold_exposure_ratio_slope: -0.01,
            ..make_close_params()
        };
        let partial_closes = calc_closes_long(
            &exchange,
            &partial_state,
            &bot,
            &runtime_context,
            &partial_merge_close,
            &pos,
            &TrailingPriceBundle::default(),
        );
        assert!(
            partial_closes.len() >= 2,
            "expected merged WEL close plus higher grid close, got {:?}",
            partial_closes
        );
        assert_eq!(
            partial_closes[0].order_type,
            OrderType::CloseAutoReduceWelLong
        );
        assert_eq!(partial_closes[0].price, 101.0);
        assert!(
            partial_closes[0].qty < -5.1,
            "expected WEL close (-5.1) merged with same-price grid close, got {}",
            partial_closes[0].qty
        );
        assert!(partial_closes[1..]
            .iter()
            .all(|order| order.order_type == OrderType::CloseGridLong && order.price > 101.0));
        let total_qty: f64 = partial_closes.iter().map(|o| o.qty).sum();
        assert!((total_qty + 10.0).abs() < 1e-9);
    }

    #[test]
    fn test_calc_closes_short_same_price_merge_preserves_wel_auto_reduce_order_type() {
        let exchange = make_exchange_params();
        let state = StateParams {
            balance: 1000.0,
            order_book: crate::types::OrderBook {
                bid: 100.0,
                ask: 100.0,
            },
            ..Default::default()
        };
        let bot = BotParams {
            wallet_exposure_limit_ratio: 0.5,
            risk_we_excess_allowance_fraction: 0.0,
            risk_wel_enforcer_enabled: true,
            risk_wel_enforcer_threshold_ratio: 1.0,
            ..Default::default()
        };
        let runtime_context = RuntimeOrderContext {
            effective_wallet_exposure_limit_ratio: 0.5,
        };
        let pos = Position {
            size: -10.0,
            price: 100.0,
        };

        // Case 1: full position merges at the same price as WEL auto-reduce.
        let full_merge_close = TrailingMartingaleCloseParams {
            qty_fraction: 0.5,
            threshold_base_fraction: 0.0,
            threshold_exposure_ratio_slope: 0.0,
            ..make_close_params()
        };
        let full_closes = calc_closes_short(
            &exchange,
            &state,
            &bot,
            &runtime_context,
            &full_merge_close,
            &pos,
            &TrailingPriceBundle::default(),
        );
        assert_eq!(full_closes.len(), 1);
        assert_eq!(
            full_closes[0].order_type,
            OrderType::CloseAutoReduceWelShort
        );
        assert_eq!(full_closes[0].price, 100.0);
        assert_eq!(full_closes[0].qty, 10.0);

        // Case 2: first grid rung merges with WEL at bid, later grid rung at lower price stays CloseGridShort.
        let partial_state = StateParams {
            balance: 1000.0,
            order_book: crate::types::OrderBook {
                bid: 99.0,
                ask: 99.0,
            },
            ..Default::default()
        };
        let partial_merge_close = TrailingMartingaleCloseParams {
            qty_fraction: 0.5,
            threshold_base_fraction: 0.015,
            threshold_exposure_ratio_slope: -0.01,
            ..make_close_params()
        };
        let partial_closes = calc_closes_short(
            &exchange,
            &partial_state,
            &bot,
            &runtime_context,
            &partial_merge_close,
            &pos,
            &TrailingPriceBundle::default(),
        );
        assert!(
            partial_closes.len() >= 2,
            "expected merged WEL close plus lower grid close, got {:?}",
            partial_closes
        );
        assert_eq!(
            partial_closes[0].order_type,
            OrderType::CloseAutoReduceWelShort
        );
        assert_eq!(partial_closes[0].price, 99.0);
        assert!(
            partial_closes[0].qty > 5.1,
            "expected WEL close (5.1) merged with same-price grid close, got {}",
            partial_closes[0].qty
        );
        assert!(partial_closes[1..]
            .iter()
            .all(|order| order.order_type == OrderType::CloseGridShort && order.price < 99.0));
        let total_qty: f64 = partial_closes.iter().map(|o| o.qty).sum();
        assert!((total_qty - 10.0).abs() < 1e-9);
    }
}

pub fn calc_closes_long(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Vec<Order> {
    let mut closes = Vec::<Order>::new();
    let mut psize = position.size;
    for _ in 0..500 {
        let position_mod = Position {
            size: psize,
            price: position.price,
        };
        let mut close = calc_next_close_long(
            exchange_params,
            &state_params,
            bot_params,
            runtime_context,
            close_params,
            &position_mod,
            &trailing_price_bundle,
        );
        close.price = quantize_price(
            close.price,
            exchange_params.price_step,
            RoundingMode::Nearest,
            "calc_closes_long::price",
        );
        close.qty = quantize_qty(
            close.qty,
            exchange_params.qty_step,
            RoundingMode::Nearest,
            "calc_closes_long::qty",
        );
        if close.qty == 0.0 {
            break;
        }
        psize = round_(psize + close.qty, exchange_params.qty_step);
        if !closes.is_empty() {
            if close.order_type == OrderType::CloseTrailingLong {
                break;
            }
            if closes[closes.len() - 1].price == close.price {
                let previous_close = closes
                    .pop()
                    .expect("calc_closes_long merge requires existing close");
                let merged_order_type = if previous_close.order_type
                    == OrderType::CloseAutoReduceWelLong
                    || close.order_type == OrderType::CloseAutoReduceWelLong
                {
                    OrderType::CloseAutoReduceWelLong
                } else {
                    close.order_type
                };
                let merged_close = Order {
                    qty: round_(previous_close.qty + close.qty, exchange_params.qty_step),
                    price: close.price,
                    order_type: merged_order_type,
                };
                let mut merged_close = merged_close;
                merged_close.price = quantize_price(
                    merged_close.price,
                    exchange_params.price_step,
                    RoundingMode::Nearest,
                    "calc_closes_long::merged_price",
                );
                merged_close.qty = quantize_qty(
                    merged_close.qty,
                    exchange_params.qty_step,
                    RoundingMode::Nearest,
                    "calc_closes_long::merged_qty",
                );
                closes.push(merged_close);
                continue;
            }
        }
        closes.push(close);
    }
    sort_closes_by_price(&mut closes, false, "calc_closes_long");
    closes
}

pub fn calc_closes_short(
    exchange_params: &ExchangeParams,
    state_params: &StateParams,
    bot_params: &BotParams,
    runtime_context: &RuntimeOrderContext,
    close_params: &TrailingMartingaleCloseParams,
    position: &Position,
    trailing_price_bundle: &TrailingPriceBundle,
) -> Vec<Order> {
    let mut closes = Vec::<Order>::new();
    let mut psize = position.size;
    for _ in 0..500 {
        let position_mod = Position {
            size: psize,
            price: position.price,
        };
        let mut close = calc_next_close_short(
            exchange_params,
            &state_params,
            bot_params,
            runtime_context,
            close_params,
            &position_mod,
            &trailing_price_bundle,
        );
        close.price = quantize_price(
            close.price,
            exchange_params.price_step,
            RoundingMode::Nearest,
            "calc_closes_short::price",
        )
        .max(exchange_params.price_step);
        close.qty = quantize_qty(
            close.qty,
            exchange_params.qty_step,
            RoundingMode::Nearest,
            "calc_closes_short::qty",
        );
        if close.qty == 0.0 {
            break;
        }
        psize = round_(psize + close.qty, exchange_params.qty_step);
        if !closes.is_empty() {
            if close.order_type == OrderType::CloseTrailingShort {
                break;
            }
            if closes[closes.len() - 1].price == close.price {
                let previous_close = closes
                    .pop()
                    .expect("calc_closes_short merge requires existing close");
                let merged_order_type = if previous_close.order_type
                    == OrderType::CloseAutoReduceWelShort
                    || close.order_type == OrderType::CloseAutoReduceWelShort
                {
                    OrderType::CloseAutoReduceWelShort
                } else {
                    close.order_type
                };
                let merged_close = Order {
                    qty: round_(previous_close.qty + close.qty, exchange_params.qty_step),
                    price: close.price,
                    order_type: merged_order_type,
                };
                let mut merged_close = merged_close;
                merged_close.price = quantize_price(
                    merged_close.price,
                    exchange_params.price_step,
                    RoundingMode::Nearest,
                    "calc_closes_short::merged_price",
                )
                .max(exchange_params.price_step);
                merged_close.qty = quantize_qty(
                    merged_close.qty,
                    exchange_params.qty_step,
                    RoundingMode::Nearest,
                    "calc_closes_short::merged_qty",
                );
                closes.push(merged_close);
                continue;
            }
        }
        closes.push(close);
    }
    sort_closes_by_price(&mut closes, true, "calc_closes_short");
    closes
}
