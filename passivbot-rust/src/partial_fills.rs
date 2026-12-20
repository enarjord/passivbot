// One snapshot, two views of a strategy branch. Never rewrite the account,
// portfolio selection, loss ledger or protective reducers to undo a fill.
use super::*;
use crate::utils::{canonical_qty_units, round_qty_unit_product};
use std::num::NonZeroU32;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialFillGroup {
    pub symbol_idx: usize,
    pub pside: PositionSide,
    pub position_before: Position,
    pub trailing_before: TrailingPriceBundle,
    pub last_increase_before_ms: Option<u64>,
    /// Optional venue limit-price ladder: decimal places, significant figures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_precision: Option<(u32, i32)>,
    pub orders: Vec<PartialFillOrder>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialFillOrder {
    pub order_ref: String,
    pub order_type: OrderType,
    pub price: f64,
    pub original_qty: f64,
    pub filled_qty: f64,
    pub remaining_qty: f64,
    /// Execution VWAP. Required for additions to verify and restore the basis.
    #[serde(default)]
    pub fill_price: Option<f64>,
    #[serde(default)]
    pub created_ms: Option<u64>,
    #[serde(default)]
    pub last_fill_ms: Option<u64>,
}

impl PartialFillGroup {
    // Reductions preserve basis. Additions must reconcile using their actual
    // execution VWAP, never the limit or an inverted rounded basis.
    pub(crate) fn basis_matches(&self, actual: Position, tick: f64) -> bool {
        let before = self.position_before;
        let expected = if self.orders[0].order_type.is_entry() {
            let Some(cost) = self
                .orders
                .iter()
                .try_fold(before.size.abs() * before.price, |cost, order| {
                    Some(cost + order.filled_qty * order.fill_price?)
                })
            else {
                return false;
            };
            cost / actual.size.abs()
        } else {
            before.price
        };
        let tolerance = tick + 8.0 * f64::EPSILON * actual.price;
        expected.is_finite() && (expected - actual.price).abs() <= tolerance
    }
}

/// Provisional attribution through allocation. A candidate is a keep only
/// if its final approved terms still match the physical order.
#[derive(Clone, Copy, Debug)]
pub(super) struct RestingSlice {
    index: NonZeroU32,
    keep_only: bool,
    repriced: bool,
}

impl IdealOrder {
    // A repriced residual is a new order for every risk and minimum check.
    // Its source is useful only for downstream price-tolerance matching.
    pub(super) fn resting_at_limit(&self) -> Option<RestingSlice> {
        self.resting_slice.filter(|s| !s.repriced)
    }
}

// Working facts must be unambiguous in integer venue units. In particular,
// rounding an off-step execution to the nearest lot could grant a false keep.
fn units(value: f64, step: f64) -> Option<u64> {
    let count = canonical_qty_units(value, step)?;
    (value.is_finite() && value >= 0.0 && count < (1u64 << 53) as f64).then_some(count as u64)
}

pub(super) fn validate(input: &OrchestratorInput) -> Result<(), OrchestratorError> {
    let mut branches = HashSet::new();
    let mut seen = HashSet::new();
    for group in &input.partial_fills {
        let idx = group.symbol_idx;
        let invalid = || OrchestratorError::InvalidStrategyParams {
            symbol_idx: idx,
            details: "invalid or duplicate working partial facts".into(),
        };
        let symbol = input.symbols.get(idx).ok_or_else(invalid)?;
        let step = symbol.exchange.qty_step;
        let entry = group
            .orders
            .first()
            .ok_or_else(invalid)?
            .order_type
            .is_entry();
        if !branches.insert((idx, group.pside, entry))
            || group.orders.len() > u32::MAX as usize
            || group
                .price_precision
                .is_some_and(|(places, figures)| places > 15 || !(1..=15).contains(&figures))
        {
            return Err(invalid());
        }
        let trailing = &group.trailing_before;
        if ![
            trailing.min_since_open,
            trailing.max_since_open,
            trailing.min_since_max,
            trailing.max_since_min,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err(invalid());
        }
        let mut filled = 0u64;
        for order in &group.orders {
            let ty = order.order_type;
            if order.order_ref.trim().is_empty()
                || !seen.insert((idx, group.pside, &order.order_ref))
                || matches!(
                    ty,
                    OrderType::Empty
                        | OrderType::EntryGridInflatedLong
                        | OrderType::EntryGridInflatedShort
                )
                || ty.is_long() != (group.pside == PositionSide::Long)
                || ty.is_entry() != entry
                || is_protective_close_reducer(ty, group.pside)
                || units(order.price, symbol.exchange.price_step).unwrap_or_default() == 0
                || order
                    .fill_price
                    .is_some_and(|price| !price.is_finite() || price <= 0.0)
            {
                return Err(invalid());
            }
            let executed = units(order.filled_qty, step).ok_or_else(invalid)?;
            let leaves = units(order.remaining_qty, step).ok_or_else(invalid)?;
            if executed == 0
                || leaves == 0
                || units(order.original_qty, step) != Some(executed + leaves)
            {
                return Err(invalid());
            }
            filled = filled.checked_add(executed).ok_or_else(invalid)?;
        }
        let before = group.position_before;
        let actual = symbol_side_input(symbol, group.pside).position;
        let signed_units = |position: Position| {
            if !position.price.is_finite()
                || (position.size != 0.0
                    && (position.price <= 0.0
                        || position.size.is_sign_positive() != (group.pside == PositionSide::Long)))
            {
                return None;
            }
            units(position.size.abs(), step)
        };
        let basis = signed_units(before).ok_or_else(invalid)?;
        let held = signed_units(actual).ok_or_else(invalid)?;
        if held == 0
            || (if entry {
                basis.checked_add(filled)
            } else {
                basis.checked_sub(filled)
            }) != Some(held)
        {
            return Err(invalid());
        }
        if !group.basis_matches(actual, symbol.exchange.price_step) {
            return Err(invalid());
        }
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
enum Objective {
    GridEntry,
    GridClose,
    TrailingEntry,
    Single(OrderType),
}

fn objective(ty: OrderType) -> Objective {
    use OrderType::*;
    match ty {
        EntryGridNormalLong
        | EntryGridNormalShort
        | EntryGridCroppedLong
        | EntryGridCroppedShort => Objective::GridEntry,
        CloseGridLong | CloseGridShort => Objective::GridClose,
        EntryTrailingNormalLong
        | EntryTrailingNormalShort
        | EntryTrailingCroppedLong
        | EntryTrailingCroppedShort => Objective::TrailingEntry,
        _ => Objective::Single(ty),
    }
}

// Equivalent to the venue adapter's decimal round followed by directional
// significant-figure rounding. Use the exchange price for identity and keeps,
// leaving normal unbound submissions to the adapter's existing finalization.
fn venue_price(order: &IdealOrder, group: &PartialFillGroup, price_step: f64) -> Option<f64> {
    let Some((places, figures)) = group.price_precision else {
        return Some(order.price);
    };
    // Decimal formatting rounds ties to even directly from the binary value,
    // like Python round(x, places), without first multiplying by 10^places.
    let price = format!("{:.*}", places as usize, order.price)
        .parse::<f64>()
        .ok()?;
    let directed = if order.qty < 0.0 {
        crate::utils::round_dynamic_up(price, figures)
    } else {
        crate::utils::round_dynamic_dn(price, figures)
    };
    let price = round_(directed, price_step);
    (price.is_finite() && price > 0.0).then_some(price)
}

fn compatible(desired: &IdealOrder, price: f64, working: &PartialFillOrder) -> bool {
    let family = objective(working.order_type);
    family == objective(desired.order_type)
        && (!matches!(family, Objective::GridEntry | Objective::GridClose)
            || price == working.price)
}

// Reintroducing a released member also restores its independent cooldown.
// A filtered trailing anchor cannot be reconstructed this way, so only grids
// may release a subset without falling back to the factual branch.
fn restore_grid_member(
    branch: &mut SymbolSideInput,
    order: &PartialFillOrder,
    step: f64,
) -> Option<()> {
    let pos = &mut branch.position;
    let qty = if order.order_type.is_long() {
        order.filled_qty
    } else {
        -order.filled_qty
    };
    if order.order_type.is_entry() {
        (pos.size, pos.price) =
            calc_new_psize_pprice(pos.size, pos.price, qty, order.fill_price?, step);
        branch.last_increase_fill_timestamp_ms = branch
            .last_increase_fill_timestamp_ms
            .max(order.last_fill_ms);
    } else {
        pos.size = round_(pos.size - qty, step);
    }
    Some(())
}

pub(super) fn select(
    input: &OrchestratorInput,
    symbol: &SymbolInput,
    cache: &mut [CachedSideDerived],
    budget: RuntimeBudgetState,
    minutes: f64,
    group: &PartialFillGroup,
    actual: &mut Vec<IdealOrder>,
    diagnostics: &mut OrchestratorDiagnostics,
) -> Result<(), OrchestratorError> {
    let pside = group.pside;
    let entry = group.orders[0].order_type.is_entry();
    let mut unavailable = |reason: &str| {
        diagnostics
            .warnings
            .push(OrchestratorWarning::PartialFillUnavailable {
                symbol_idx: symbol.symbol_idx,
                pside,
                is_entry: entry,
                reason: reason.into(),
            });
        Ok(())
    };
    let side = symbol_side_input(symbol, pside);
    // A close grid can follow the factual WEL reduction. Preserve that
    // reduction exactly, and evaluate only the grid against the remaining
    // position. The strategy never stages a trailing close behind a reducer.
    let reducer = actual
        .iter()
        .find(|order| is_protective_close_reducer(order.order_type, pside));
    if let Some(reducer) = reducer {
        if !matches!(
            reducer.order_type,
            OrderType::CloseAutoReduceWelLong | OrderType::CloseAutoReduceWelShort
        ) || reducer.qty.abs() >= side.position.size.abs()
            || group
                .orders
                .iter()
                .any(|o| objective(o.order_type) != Objective::GridClose)
        {
            return Ok(());
        }
    }
    let timing = crate::entry_cooldown::EntryCooldown::new(minutes);
    let cooldown =
        entry && timing.is_active(input.timestamp_ms, side.last_increase_fill_timestamp_ms);
    let mut reference = symbol.clone();
    let branch = match pside {
        PositionSide::Long => &mut reference.long,
        PositionSide::Short => &mut reference.short,
    };
    branch.position = group.position_before;
    if let Some(reducer) = reducer {
        branch.position.size = round_(branch.position.size + reducer.qty, symbol.exchange.qty_step);
    }
    branch.trailing = group.trailing_before.clone();
    branch.last_increase_fill_timestamp_ms = group.last_increase_before_ms;
    // The ordinary branch above owns any WEL reducer. A hypothetical position
    // must never request one or suppress a currently eligible strategy close.
    branch.bot_params.risk_wel_enforcer_enabled = false;
    if entry
        && branch.position.size == 0.0
        && (branch.mode == Some(TradingMode::GracefulStop)
            || !symbol_side_eligible(&reference, pside, input.timestamp_ms))
    {
        actual.clear();
        return Ok(());
    }

    let mut active: Vec<usize> = (0..group.orders.len()).collect();
    active.sort_by_key(|&i| (group.orders[i].created_ms, &group.orders[i].order_ref));
    let step = symbol.exchange.qty_step;
    if cooldown
        && active.len() == 1
        && !timing.is_active(input.timestamp_ms, group.orders[0].last_fill_ms)
    {
        return unavailable("unproven_own_cooldown");
    }
    if cooldown && active.len() > 1 {
        if group
            .orders
            .iter()
            .any(|o| o.last_fill_ms.is_none() || objective(o.order_type) != Objective::GridEntry)
        {
            return unavailable("unproven_independent_cooldown");
        }
        let mut recent = active
            .iter()
            .copied()
            .filter(|&i| timing.is_active(input.timestamp_ms, group.orders[i].last_fill_ms));
        let Some(candidate) = recent.next() else {
            return unavailable("unproven_own_cooldown");
        };
        if recent.next().is_some() {
            return unavailable("independent_entry_cooldown");
        }
        let branch = match pside {
            PositionSide::Long => &mut reference.long,
            PositionSide::Short => &mut reference.short,
        };
        for &idx in &active {
            if idx != candidate && restore_grid_member(branch, &group.orders[idx], step).is_none() {
                return unavailable("missing_execution_basis");
            }
        }
        active.retain(|&idx| idx == candidate);
    }
    loop {
        let desired = match generate_strategy_ideal_orders(
            input,
            &reference,
            pside,
            cache,
            budget,
            entry,
            !entry,
            Some(minutes),
        ) {
            Ok((entries, closes, _)) => {
                if entry {
                    entries
                } else {
                    closes
                }
            }
            Err(
                OrchestratorError::MissingEma { .. }
                | OrchestratorError::MissingTrailing { .. }
                | OrchestratorError::ZeroVolatilityDistance { .. },
            ) => return unavailable("reference_input_unavailable"),
            Err(err) => return Err(err),
        };
        let Some(prices) = desired
            .iter()
            .map(|order| venue_price(order, group, symbol.exchange.price_step))
            .collect::<Option<Vec<_>>>()
        else {
            return unavailable("invalid_executable_price");
        };
        let mut matches = vec![Vec::new(); desired.len()];
        let mut released = Vec::new();
        for &idx in &active {
            let mut candidates = desired
                .iter()
                .enumerate()
                .filter(|(index, target)| compatible(target, prices[*index], &group.orders[idx]));
            if let Some((j, _)) = candidates.next() {
                if candidates.next().is_some() {
                    return unavailable("ambiguous_objective");
                }
                matches[j].push(idx);
            } else {
                released.push(idx);
            }
        }
        if released.len() == active.len() {
            // Disappearance is distinct from a surviving objective with zero residual.
            return Ok(());
        }
        if released.is_empty() {
            let Some(mut selected) =
                debit(input, symbol, group, desired, prices, matches, cooldown)
            else {
                return unavailable("ambiguous_allocation");
            };
            if entry {
                // A positive effective duration still stages a single entry
                // after the wait expires. A sequential or initial strategy
                // objective must not expand into multiple physical entries.
                if selected.len() > 1
                    && (minutes > 0.0
                        || selected.iter().any(|o| {
                            o.resting_slice.is_some()
                                && objective(o.order_type) != Objective::GridEntry
                        }) && selected
                            .iter()
                            .filter(|o| o.resting_slice.is_some())
                            .count()
                            > 1)
                {
                    return unavailable("ambiguous_allocation");
                }
                enforce_headroom(input, symbol, pside, budget, &mut selected);
            } else if let Some(reducer) = reducer {
                // A same-tick WEL/grid merge is inseparable in the native
                // strategy. Never split the protective quantity by guesswork.
                if selected.iter().any(|order| order.price == reducer.price) {
                    return unavailable("merged_wel_level");
                }
                selected.insert(0, reducer.clone());
            }
            *actual = selected;
            return Ok(());
        }
        // Re-evaluate the *whole* ladder, restoring all disappeared levels
        // simultaneously. Never re-admit a released fill on a subsequent pass.
        if active.iter().any(|&i| {
            !matches!(
                objective(group.orders[i].order_type),
                Objective::GridEntry | Objective::GridClose
            )
        }) {
            return unavailable("mixed_objectives");
        }
        let branch = match pside {
            PositionSide::Long => &mut reference.long,
            PositionSide::Short => &mut reference.short,
        };
        for &idx in &released {
            if restore_grid_member(branch, &group.orders[idx], step).is_none() {
                return unavailable("missing_execution_basis");
            }
        }
        active.retain(|i| !released.contains(i));
    }
}

// Use the current market, true held cost and current WEL. A favorable execution
// can change the reference ladder's cost even with exactly the same total qty.
fn enforce_headroom(
    input: &OrchestratorInput,
    symbol: &SymbolInput,
    pside: PositionSide,
    budget: RuntimeBudgetState,
    entries: &mut Vec<IdealOrder>,
) {
    let side = symbol_side_input(symbol, pside);
    let params = &side.bot_params;
    let limit = wallet_exposure_limit_ratio_with_allowance_from_base(
        params,
        budget.effective_wallet_exposure_limit_ratio,
    );
    let capacity = limit * input.balance / symbol.exchange.c_mult;
    let mut used = side.position.size.abs() * side.position.price;
    entries.retain_mut(|order| {
        let price = if should_use_market_execution(
            order,
            &input.global,
            &symbol.order_book,
            Some(params),
        ) {
            executable_touch_for_order_side(&symbol.order_book, order.qty)
        } else {
            order.price
        };
        let cap = tolerant_round_dn_preserve_step(
            (capacity - used).max(0.0) / price,
            symbol.exchange.qty_step,
        );
        // Keep the existing reentry sizing tolerance, but never expand a
        // cropped quantity or apply that tolerance to a different strategy.
        let within_reentry_tolerance = matches!(
            objective(order.order_type),
            Objective::GridEntry | Objective::TrailingEntry
        ) && used + order.qty.abs() * price
            <= capacity * crate::entries::REENTRY_CROP_TRIGGER_RATIO;
        if order.qty.abs() > cap && !within_reentry_tolerance {
            // Strategy sizing already admits minimum/rounded lots and EMA
            // Anchor clips. A stricter per-lot check here must not invalidate
            // that same resting intent. Only a *new* order needs this cap.
            let leaves = order
                .resting_at_limit()
                .and_then(|slice| source(input, order.symbol_idx, pside, true, slice))
                .map(|o| o.remaining_qty);
            if leaves.is_some_and(|qty| qty > cap) {
                // TWEL may still resize a provisional candidate to its exact
                // leaves. It must not be used to create an over-cap order.
                if let Some(slice) = order.resting_slice.as_mut() {
                    slice.keep_only = true;
                }
            } else {
                if cap < calc_min_entry_qty(price, &symbol.exchange) {
                    // TWEL can still crop this provisional WEL cap to a
                    // smaller exact remainder. Never create either dust lot.
                    let Some(slice) = order.resting_slice.as_mut().filter(|s| !s.repriced) else {
                        return false;
                    };
                    slice.keep_only = true;
                }
                order.qty = cap.copysign(order.qty);
            }
        }
        used += order.qty.abs() * price;
        order.qty != 0.0
    });
}

// A keep-only slice is never a template for placing a new order. An unbound
// residual may be created only through ordinary admission and cancellation.
fn debit(
    input: &OrchestratorInput,
    symbol: &SymbolInput,
    group: &PartialFillGroup,
    desired: Vec<IdealOrder>,
    prices: Vec<f64>,
    matches: Vec<Vec<usize>>,
    cooldown: bool,
) -> Option<Vec<IdealOrder>> {
    let step = symbol.exchange.qty_step;
    let side = symbol_side_input(symbol, group.pside);
    let mut result = Vec::with_capacity(desired.len());
    for ((mut target, price), bucket) in desired.into_iter().zip(prices).zip(matches) {
        if bucket.is_empty() {
            if !cooldown {
                // A deeper level may have filled before the initial order.
                // Only an exact keep may retain a flat-only role on a held side.
                target.order_type = replacement_type(target.order_type);
                result.push(target);
            }
            continue;
        }
        let mut remaining = units(target.qty.abs(), step)?;

        for &i in &bucket {
            let order = &group.orders[i];
            if bucket.len() > 1 && order.price != price {
                return None;
            }
            remaining = remaining.saturating_sub(units(order.filled_qty, step)?);
        }
        let market = should_use_market_execution(
            &target,
            &input.global,
            &symbol.order_book,
            Some(&side.bot_params),
        );
        if !market {
            for &i in &bucket {
                let order = &group.orders[i];
                let leaves = units(order.remaining_qty, step)?;
                if order.price == price && leaves <= remaining {
                    // A single objective may have been sized down by TWEL or
                    // the realized-loss gate before it was first submitted.
                    // Defer final equality until those same gates run again.
                    let allocated = if bucket.len() == 1 { remaining } else { leaves };
                    let mut candidate = target.clone();
                    candidate.price = price;
                    candidate.qty =
                        round_qty_unit_product(allocated as f64, 1.0, step)?.copysign(target.qty);
                    candidate.resting_slice = Some(RestingSlice {
                        index: NonZeroU32::new((i + 1) as u32)?,
                        keep_only: cooldown,
                        repriced: false,
                    });
                    result.push(candidate);
                    remaining -= allocated;
                }
            }
        }
        // Don't authorize extra writes against unresolved equal-tick slices.
        if remaining == 0 || cooldown || (!market && bucket.len() > 1) {
            continue;
        }
        target.qty = round_qty_unit_product(remaining as f64, 1.0, step)?.copysign(target.qty);
        target.order_type = replacement_type(target.order_type);
        let minimum_price = if market {
            executable_touch_for_order_side(&symbol.order_book, target.qty)
        } else {
            target.price
        };
        if target.qty.abs() >= calc_min_entry_qty(minimum_price, &symbol.exchange)
            || (target.order_type.is_close() && target.qty.abs() == side.position.size.abs())
        {
            if !market && bucket.len() == 1 {
                let i = bucket[0];
                let order = &group.orders[i];
                if price != order.price && target.order_type == order.order_type {
                    target.resting_slice = Some(RestingSlice {
                        index: NonZeroU32::new((i + 1) as u32)?,
                        keep_only: false,
                        repriced: true,
                    });
                }
            }
            result.push(target);
        }
    }
    Some(result)
}

pub(super) fn source(
    input: &OrchestratorInput,
    symbol_idx: usize,
    pside: PositionSide,
    entry: bool,
    slice: RestingSlice,
) -> Option<&PartialFillOrder> {
    let group = input.partial_fills.iter().find(|g| {
        g.symbol_idx == symbol_idx && g.pside == pside && g.orders[0].order_type.is_entry() == entry
    })?;
    group.orders.get(slice.index.get() as usize - 1)
}

pub(super) fn bind(
    input: &OrchestratorInput,
    mut order: ExecutableOrder,
    slice: RestingSlice,
) -> Option<ExecutableOrder> {
    let source = source(
        input,
        order.symbol_idx,
        order.pside,
        order.order_type.is_entry(),
        slice,
    )?;
    if slice.repriced {
        if order.execution_type == ExecutionType::Limit
            && order.qty.abs() == source.remaining_qty
            && order.order_type == source.order_type
        {
            order.residual_order_ref = Some(source.order_ref.clone());
        }
        return Some(order);
    }
    if order.execution_type == ExecutionType::Limit
        && order.price == source.price
        && order.qty.abs() == source.remaining_qty
        && objective(order.order_type) == objective(source.order_type)
    {
        order.order_type = source.order_type;
        order.keep_order_ref = Some(source.order_ref.clone());
        return Some(order);
    }
    // An amendment is a new submission. It cannot inherit the cooldown
    // exception, a subminimum lot, or a flat-position initial role.
    let symbol = &input.symbols[order.symbol_idx];
    if slice.keep_only
        || (order.qty.abs() < calc_min_entry_qty(order.price, &symbol.exchange)
            && !(order.order_type.is_close()
                && order.qty.abs() == symbol_side_input(symbol, order.pside).position.size.abs()))
    {
        return None;
    }
    order.order_type = replacement_type(order.order_type);
    Some(order)
}

fn replacement_type(ty: OrderType) -> OrderType {
    match ty {
        OrderType::EntryInitialNormalLong => OrderType::EntryInitialPartialLong,
        OrderType::EntryInitialNormalShort => OrderType::EntryInitialPartialShort,
        ty => ty,
    }
}
