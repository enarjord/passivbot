fn partial_side(input: &mut OrchestratorInput, pside: PositionSide) -> &mut SymbolSideInput {
    match pside {
        PositionSide::Long => &mut input.symbols[0].long,
        PositionSide::Short => &mut input.symbols[0].short,
    }
}

fn partial_branch(
    input: &OrchestratorInput,
    pside: PositionSide,
    entry: bool,
) -> Vec<ExecutableOrder> {
    let output = compute_ideal_orders(input).unwrap();
    let (closes, entries) = side_orders(&output, 0, pside);
    if entry {
        entries
    } else {
        closes
    }
}

fn partial_trailing(pside: PositionSide) -> OrchestratorInput {
    let mut input = degraded_close_input(vec![degraded_close_symbol(0, |_| {})]);
    partial_side(&mut input, pside).trailing = TrailingPriceBundle {
        min_since_open: 96.0,
        max_since_min: 99.0,
        max_since_open: 104.0,
        min_since_max: 101.0,
    };
    input
}

// Apply actual executions to the fixture. The strategy never sees the old
// factual bundle except through the supplied branch-specific reference.
fn partial_snapshot(input: &mut OrchestratorInput, executions: &[(&ExecutableOrder, f64)]) {
    let pside = executions[0].0.pside;
    let step = input.symbols[0].exchange.qty_step;
    let timestamp = input.timestamp_ms;
    let side = partial_side(input, pside);
    let mut group = PartialFillGroup {
        symbol_idx: 0,
        pside,
        position_before: side.position,
        trailing_before: side.trailing.clone(),
        last_increase_before_ms: side.last_increase_fill_timestamp_ms,
        price_precision: None,
        orders: Vec::new(),
    };
    for (idx, &(order, filled)) in executions.iter().enumerate() {
        assert!(filled > 0.0 && order.qty.abs() > filled, "{order:?}");
        let qty = filled.copysign(order.qty);
        if order.order_type.is_entry() {
            (side.position.size, side.position.price) = calc_new_psize_pprice(
                side.position.size,
                side.position.price,
                qty,
                order.price,
                step,
            );
            side.last_increase_fill_timestamp_ms = Some(timestamp);
        } else {
            side.position.size = round_(side.position.size + qty, step);
        }
        group.orders.push(PartialFillOrder {
            order_ref: format!("slice-{idx}"),
            order_type: order.order_type,
            original_qty: order.qty.abs(),
            filled_qty: filled,
            remaining_qty: round_(order.qty.abs() - filled, step),
            price: order.price,
            fill_price: Some(order.price),
            created_ms: Some(idx as u64),
            last_fill_ms: Some(timestamp),
        });
    }
    side.trailing = TrailingPriceBundle::default();
    input.partial_fills.push(group);
}

#[test]
fn partial_fill_trailing_closes_require_the_earlier_anchor_and_current_signal() {
    for pside in [PositionSide::Long, PositionSide::Short] {
        let mut input = partial_trailing(pside);
        let target = &partial_branch(&input, pside, false)[0];
        assert!(matches!(
            target.order_type,
            OrderType::CloseTrailingShort | OrderType::CloseTrailingLong
        ));
        partial_snapshot(&mut input, &[(target, 0.3)]);
        let mut ordinary = input.clone();
        ordinary.partial_fills.clear();
        assert!(partial_branch(&ordinary, pside, false).is_empty());
        input.timestamp_ms = 9_000_000_000;
        let kept = partial_branch(&input, pside, false);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].qty, 0.7f64.copysign(target.qty));
        assert_eq!(kept[0].price, target.price);
        assert_eq!(kept[0].keep_order_ref.as_deref(), Some("slice-0"));
        let actual_entries = partial_branch(&ordinary, pside, true);
        let selected_entries = partial_branch(&input, pside, true);
        assert_eq!(
            serde_json::to_value(actual_entries).unwrap(),
            serde_json::to_value(selected_entries).unwrap()
        );
        // A more recent extreme with no retracement releases the close.
        input.partial_fills[0].trailing_before.min_since_max = 104.0;
        input.partial_fills[0].trailing_before.max_since_min = 96.0;
        assert!(partial_branch(&input, pside, false).is_empty());
    }
}

#[test]
fn partial_fill_reprices_without_promoting_a_limit_and_obeys_market_panic_and_modes() {
    let pside = PositionSide::Long;
    let mut input = partial_trailing(pside);
    let target = &partial_branch(&input, pside, false)[0];
    partial_snapshot(&mut input, &[(target, 0.3)]);
    input.symbols[0].order_book = OrderBook {
        bid: 102.0,
        ask: 102.1,
    };
    let repriced = partial_branch(&input, pside, false);
    assert_eq!((repriced[0].price, repriced[0].qty), (102.1, -0.7));
    assert!(repriced[0].keep_order_ref.is_none());
    assert_eq!(repriced[0].residual_order_ref.as_deref(), Some("slice-0"));
    assert_eq!(repriced[0].execution_type, ExecutionType::Limit);
    input.global.market_orders_allowed = true;
    let market = partial_branch(&input, pside, false);
    assert_eq!(market[0].execution_type, ExecutionType::Market);
    assert!(market[0].keep_order_ref.is_none());
    assert!(market[0].residual_order_ref.is_none());
    input.symbols[0].long.mode = Some(TradingMode::Panic);
    let panic = partial_branch(&input, pside, false);
    assert_eq!(
        (panic[0].order_type, panic[0].qty),
        (OrderType::ClosePanicLong, -0.7)
    );
    assert!(panic[0].keep_order_ref.is_none());
    input.symbols[0].long.mode = Some(TradingMode::Manual);
    assert!(partial_branch(&input, pside, false).is_empty());
}

#[test]
fn partial_fill_initial_own_cooldown_is_exact_keep_only() {
    for pside in [PositionSide::Long, PositionSide::Short] {
        let mut input = activation_input(StrategyKind::TrailingMartingale, pside, false);
        partial_side(&mut input, pside)
            .bot_params
            .risk_entry_cooldown_minutes = 2.0;
        let target = &partial_branch(&input, pside, true)[0];
        partial_snapshot(&mut input, &[(target, 0.9)]);
        input.symbols[0].exchange.min_qty = 0.5;
        let kept = partial_branch(&input, pside, true);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].keep_order_ref.as_deref(), Some("slice-0"));
        assert_eq!(kept[0].qty.abs(), 0.1);
        assert_eq!(kept[0].order_type, target.order_type);
        for case in 0..7 {
            let mut changed = input.clone();
            match case {
                0 => {
                    changed.partial_fills[0].last_increase_before_ms = Some(input.timestamp_ms - 1)
                }
                1 => changed.partial_fills[0].orders[0].price = 98.0,
                2 => changed.balance = 2000.0,
                3 => changed.global.market_orders_allowed = true,
                4 => partial_side(&mut changed, pside).mode = Some(TradingMode::GracefulStop),
                5 => changed.partial_fills.clear(),
                _ => disable_activation(&mut changed),
            }
            assert!(
                partial_branch(&changed, pside, true).is_empty(),
                "{case}: {pside:?}"
            );
        }
    }
}

#[test]
fn partial_fill_recomputes_total_then_debits_each_execution_exactly_once() {
    let pside = PositionSide::Long;
    let mut input = activation_input(StrategyKind::TrailingMartingale, pside, false);
    let target = &partial_branch(&input, pside, true)[0];
    partial_snapshot(&mut input, &[(target, 0.4)]);
    // Do not mistake a satisfied objective for a disappeared objective.
    for (balance, expected) in [(1000.0, 0.6), (800.0, 0.4), (1500.0, 1.1), (300.0, 0.0)] {
        input.balance = balance;
        let entries = partial_branch(&input, pside, true);
        let initial: Vec<_> = entries
            .iter()
            .filter(|o| {
                matches!(
                    o.order_type,
                    OrderType::EntryInitialNormalLong | OrderType::EntryInitialPartialLong
                )
            })
            .collect();
        if expected == 0.0 {
            assert!(initial.is_empty());
        } else {
            assert_eq!(initial.len(), 1);
            assert_eq!(initial[0].qty, expected);
            assert_eq!(initial[0].keep_order_ref.is_some(), balance == 1000.0);
            if balance != 1000.0 {
                assert_eq!(initial[0].order_type, OrderType::EntryInitialPartialLong);
            }
        }
    }
}

#[test]
fn partial_fill_grid_uses_one_unpruned_ladder_with_per_level_debits() {
    for pside in [PositionSide::Long, PositionSide::Short] {
        let mut input = activation_input(StrategyKind::TrailingMartingale, pside, true);
        let entries = partial_branch(&input, pside, true);
        assert!(entries.len() >= 2, "{entries:?}");
        partial_snapshot(&mut input, &[(&entries[0], 0.1), (&entries[1], 0.3)]);
        input.peek_hints = Some(EntryPeekHints::default());
        input.symbols[0].next_candle = Some(NextCandle {
            low: 100.0,
            high: 100.0,
            tradable: true,
            limit_order_fill_buffer_fraction: 0.0,
        });
        let result = partial_branch(&input, pside, true);
        assert_eq!(result.len(), entries.len(), "{result:?}");
        for (i, fill) in [0.1, 0.3].into_iter().enumerate() {
            let keep = result
                .iter()
                .find(|row| row.price == entries[i].price)
                .unwrap();
            assert_eq!(keep.qty.abs(), round_(entries[i].qty.abs() - fill, 0.1));
            assert_eq!(keep.keep_order_ref.as_ref(), Some(&format!("slice-{i}")));
        }
        input.partial_fills[0].orders.reverse();
        assert_eq!(
            serde_json::to_value(result).unwrap(),
            serde_json::to_value(partial_branch(&input, pside, true)).unwrap()
        );
    }
}

#[test]
fn partial_fill_initial_and_grid_are_distinct_but_initial_cannot_split() {
    for pside in [PositionSide::Long, PositionSide::Short] {
        let baseline = activation_input(StrategyKind::TrailingMartingale, pside, false);
        let entries = partial_branch(&baseline, pside, true);
        let mut input = baseline.clone();
        partial_snapshot(&mut input, &[(&entries[1], 0.3), (&entries[0], 0.2)]);
        let orders = partial_branch(&input, pside, true);
        assert_eq!(orders.len(), entries.len());
        for (i, qty) in [(0, 0.2), (1, 0.3)] {
            let level = orders.iter().find(|o| o.price == entries[i].price).unwrap();
            assert_eq!(level.qty.abs(), round_(entries[i].qty.abs() - qty, 0.1));
            assert_eq!(level.keep_order_ref.as_ref(), Some(&format!("slice-{}", 1 - i)));
        }

        // Two independent fills cannot both use the own-cooldown exception.
        partial_side(&mut input, pside).bot_params.risk_entry_cooldown_minutes = 2.0;
        assert!(partial_branch(&input, pside, true).is_empty());

        let mut split = baseline;
        let mut half = entries[0].clone();
        half.qty *= 0.5;
        partial_snapshot(&mut split, &[(&half, 0.1), (&half, 0.1)]);
        let result = partial_branch(&split, pside, true);
        assert!(result.iter().all(|o| o.keep_order_ref.is_none()));
    }
}

#[test]
fn partial_fill_equal_tick_closes_are_physical_slices_even_when_quantities_tie() {
    let pside = PositionSide::Short;
    for (qty_a, qty_b) in [(0.5, 0.5), (0.6, 0.4)] {
        let mut input = activation_input(StrategyKind::TrailingMartingale, pside, true);
        input.global.loss_gate_enabled = true;
        input.global.loss_gate_max_drawdown_fraction = Some(0.1);
        let mut a = partial_branch(&input, pside, false).remove(0);
        let mut b = a.clone();
        a.qty = qty_a;
        b.qty = qty_b;
        partial_snapshot(&mut input, &[(&a, 0.1), (&b, 0.1)]);
        input.partial_fills[0].orders.reverse();
        let out = compute_ideal_orders(&input).unwrap();
        let (closes, _) = side_orders(&out, 0, pside);
        assert_eq!(closes.len(), 2, "{closes:?}");
        assert_eq!(closes.iter().map(|o| o.qty).sum::<f64>(), 0.8);
        for i in 0..2 {
            let id = format!("slice-{i}");
            assert_eq!(
                closes
                    .iter()
                    .filter(|o| o.keep_order_ref.as_ref() == Some(&id))
                    .count(),
                1
            );
            assert_eq!(
                out.diagnostics
                    .close_allocations
                    .iter()
                    .filter(|o| o.keep_order_ref.as_ref() == Some(&id))
                    .count(),
                1
            );
        }
    }
}

#[test]
fn partial_fill_rejects_incoherent_evidence_before_generation() {
    let mut input = partial_trailing(PositionSide::Long);
    let target = &partial_branch(&input, PositionSide::Long, false)[0];
    partial_snapshot(&mut input, &[(target, 0.3)]);
    for case in 0..12 {
        let mut invalid = input.clone();
        let group = &mut invalid.partial_fills[0];
        match case {
            0 => group.orders[0].original_qty = 1.1,
            1 => group.orders[0].filled_qty = 0.0,
            2 => group.orders[0].remaining_qty = 0.69,
            3 => group.orders[0].price = 100.001,
            4 => group.orders[0].order_type = OrderType::CloseAutoReduceWelLong,
            5 => group.orders[0].order_type = OrderType::CloseTrailingShort,
            6 => group.orders[0].order_ref.clear(),
            7 => group.orders.push(group.orders[0].clone()),
            8 => group.position_before.size = 0.8,
            9 => group.position_before.price = 101.0,
            10 => group.trailing_before.min_since_max = f64::NAN,
            _ => group.orders.clear(),
        }
        assert!(compute_ideal_orders(&invalid).is_err(), "case {case}");
    }
}

#[test]
fn partial_fill_ema_anchor_both_branches_are_independent() {
    for pside in [PositionSide::Long, PositionSide::Short] {
        for entry in [false, true] {
            let mut input = activation_input(StrategyKind::EmaAnchor, pside, true);
            let order = &partial_branch(&input, pside, entry)[0];
            partial_snapshot(&mut input, &[(order, 0.1)]);
            let kept = partial_branch(&input, pside, entry);
            assert_eq!(kept.len(), 1);
            assert_eq!(
                kept[0].keep_order_ref.as_deref(),
                Some("slice-0"),
                "{kept:?}"
            );
            assert_eq!(kept[0].qty.abs(), round_(order.qty.abs() - 0.1, 0.1));
            let opposite = partial_branch(&input, pside, !entry);
            input.partial_fills.clear();
            assert_eq!(
                serde_json::to_value(opposite).unwrap(),
                serde_json::to_value(partial_branch(&input, pside, !entry)).unwrap()
            );
        }
    }
}

#[test]
fn partial_fill_trailing_entry_extrema_cover_the_original_position_change() {
    for pside in [PositionSide::Long, PositionSide::Short] {
        let mut input = activation_input(StrategyKind::TrailingMartingale, pside, true);
        let side = partial_side(&mut input, pside);
        let mut params = tm_params_for_test(&side.bot_params);
        params.entry.retracement_base = 0.01;
        side.parsed_strategy_params = Some(StrategyParams::TrailingMartingale(params));
        side.trailing = TrailingPriceBundle {
            min_since_open: 95.0,
            max_since_min: 99.0,
            max_since_open: 105.0,
            min_since_max: 101.0,
        };
        let order = &partial_branch(&input, pside, true)[0];
        assert!(matches!(
            order.order_type,
            OrderType::EntryTrailingNormalLong | OrderType::EntryTrailingNormalShort
        ));
        partial_snapshot(&mut input, &[(order, 0.3)]);
        let kept = partial_branch(&input, pside, true);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].keep_order_ref.as_deref(), Some("slice-0"));
        input.partial_fills.clear();
        assert!(partial_branch(&input, pside, true).is_empty());
    }
}

#[test]
fn partial_fill_subminimum_close_can_only_rest_whole() {
    let pside = PositionSide::Long;
    let mut input = partial_trailing(pside);
    let order = &partial_branch(&input, pside, false)[0];
    partial_snapshot(&mut input, &[(order, 0.9)]);
    input.symbols[0].exchange.min_qty = 0.4;
    input.global.loss_gate_enabled = true;
    input.global.loss_gate_max_drawdown_fraction = Some(0.1);
    let kept = partial_branch(&input, pside, false);
    assert_eq!(kept[0].keep_order_ref.as_deref(), Some("slice-0"));
    assert_eq!(kept[0].qty, -0.1);
    // A changed target requiring a subminimum *new* close on a larger
    // position cannot be inflated up to the minimum.
    input.symbols[0].long.position.size = 0.6;
    input.partial_fills[0].orders[0].remaining_qty = 0.6;
    input.partial_fills[0].orders[0].filled_qty = 0.4;
    let replacement = degraded_close_symbol(0, |params| params.close.qty_fraction = 0.05);
    input.symbols[0].long.parsed_strategy_params = replacement.long.parsed_strategy_params;
    assert!(partial_branch(&input, pside, false).is_empty());
}

#[test]
fn partial_fill_changed_venue_level_uses_factual_planning() {
    let pside = PositionSide::Long;
    let mut input = activation_input(StrategyKind::TrailingMartingale, pside, true);
    let order = &partial_branch(&input, pside, true)[0];
    partial_snapshot(&mut input, &[(order, 0.3)]);
    input.partial_fills[0].orders[0].price = 50.0;
    let changed = partial_branch(&input, pside, true);
    input.partial_fills.clear();
    assert_eq!(
        serde_json::to_value(changed).unwrap(),
        serde_json::to_value(partial_branch(&input, pside, true)).unwrap()
    );
}

#[test]
fn partial_fill_grid_releases_missing_levels_before_recomputing_the_survivor() {
    let pside = PositionSide::Long;
    let mut input = activation_input(StrategyKind::TrailingMartingale, pside, true);
    let order = &partial_branch(&input, pside, false)[0];
    let mut missing = order.clone();
    missing.price = 130.0;
    missing.qty = -0.3;
    let mut survivor = order.clone();
    survivor.qty = -0.9;
    partial_snapshot(&mut input, &[(&survivor, 0.2), (&missing, 0.1)]);
    let result = partial_branch(&input, pside, false);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].keep_order_ref.as_deref(), Some("slice-0"));
    assert_eq!(result[0].qty, -0.7);
}

#[test]
fn partial_fill_current_wel_and_twel_remain_authoritative() {
    let pside = PositionSide::Long;
    let mut input = activation_input(StrategyKind::TrailingMartingale, pside, false);
    input.symbols[0].long.bot_params.risk_entry_cooldown_minutes = 2.0;
    let target = &partial_branch(&input, pside, true)[0];
    partial_snapshot(&mut input, &[(target, 0.3)]);
    assert_eq!(partial_branch(&input, pside, true).len(), 1);
    let mut reduced = input.clone();
    reduced
        .global
        .global_bot_params
        .long
        .total_wallet_exposure_limit_ratio = 0.08;
    assert!(partial_branch(&reduced, pside, true).is_empty());
    input.symbols[0].long.bot_params.wallet_exposure_limit_ratio = 0.08;
    assert!(partial_branch(&input, pside, true).is_empty());
}

#[test]
fn partial_fill_significant_figure_ladder_matches_the_executable_tick_only() {
    for pside in [PositionSide::Long, PositionSide::Short] {
        let mut input = activation_input(StrategyKind::TrailingMartingale, pside, true);
        input.symbols[0].exchange.price_step = 0.000001;
        let params = &mut partial_side(&mut input, pside).parsed_strategy_params;
        let Some(StrategyParams::TrailingMartingale(params)) = params else {
            unreachable!()
        };
        params.entry.threshold_base = 0.012345;
        let mut target = partial_branch(&input, pside, true).remove(0);
        let venue_price = if pside == PositionSide::Long {
            98.765
        } else {
            101.24
        };
        assert_ne!(target.price, venue_price);
        target.price = venue_price;
        partial_snapshot(&mut input, &[(&target, 0.2)]);
        input.partial_fills[0].price_precision = Some((6, 5));
        let result = partial_branch(&input, pside, true);
        assert!(
            result
                .iter()
                .any(|o| o.keep_order_ref.is_some() && o.price == venue_price),
            "{target:?} {result:?}"
        );
        input.partial_fills[0].price_precision = None;
        assert!(partial_branch(&input, pside, true)
            .iter()
            .all(|o| o.keep_order_ref.is_none()));
    }
}

#[test]
fn partial_fill_subsequent_fragments_are_cumulative_and_never_renew_the_target() {
    let pside = PositionSide::Long;
    for executed in 1..10 {
        let mut input = partial_trailing(pside);
        let order = &partial_branch(&input, pside, false)[0];
        let qty = executed as f64 / 10.0;
        partial_snapshot(&mut input, &[(order, qty)]);
        let result = partial_branch(&input, pside, false);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].qty, -((10 - executed) as f64 / 10.0));
        assert_eq!(result[0].keep_order_ref.as_deref(), Some("slice-0"));
    }
}

#[test]
fn partial_fill_cooldown_excludes_only_the_exact_member_not_the_whole_group() {
    for pside in [PositionSide::Long, PositionSide::Short] {
        let mut input = activation_input(StrategyKind::TrailingMartingale, pside, true);
        let side = partial_side(&mut input, pside);
        side.bot_params.risk_entry_cooldown_minutes = 2.0;
        let target = &partial_branch(&input, pside, true)[0];
        let mut older = target.clone();
        older.price = 100.0;
        // The earlier order's execution brings the reference up from 0.9 to
        // 1.0, so preserving the whole group would use a different reentry.
        partial_side(&mut input, pside).position.size = 0.9f64.copysign(target.qty);
        partial_snapshot(&mut input, &[(&older, 0.1), (target, 0.2)]);
        let cutoff = input.timestamp_ms - 120_000;
        for previous in [None, Some(cutoff + 1), Some(cutoff), Some(cutoff - 1)] {
            input.partial_fills[0].orders[0].last_fill_ms = previous;
            let entries = partial_branch(&input, pside, true);
            if previous.is_some_and(|t| t <= cutoff) {
                assert_eq!(entries.len(), 1);
                assert_eq!(entries[0].keep_order_ref.as_deref(), Some("slice-1"));
                assert_eq!(entries[0].qty.abs(), round_(target.qty.abs() - 0.2, 0.1));
            } else {
                assert!(entries.is_empty());
            }
        }
        input.partial_fills[0].last_increase_before_ms = Some(cutoff + 1);
        assert!(partial_branch(&input, pside, true).is_empty());
    }
}

#[test]
fn partial_fill_native_wel_rounding_minimum_and_ema_clip_survive() {
    let pside = PositionSide::Long;
    for (kind, balance, limit, minimum, held, quantity, filled) in [
        (StrategyKind::EmaAnchor, 1000.0, 1.0, 0.0, 9.5, 1.0, 0.5),
        (
            StrategyKind::TrailingMartingale,
            517.3,
            1.0,
            0.0,
            0.0,
            5.2,
            0.1,
        ),
        (
            StrategyKind::TrailingMartingale,
            100.0,
            0.5,
            0.6,
            0.0,
            0.6,
            0.2,
        ),
    ] {
        for minutes in [0.0, 5.0] {
            let mut input = activation_input(kind, pside, held != 0.0);
            input
                .global
                .global_bot_params
                .long
                .total_wallet_exposure_limit_ratio = 3.0;
            input.balance = balance;
            input.balance_raw = balance;
            input.symbols[0].exchange.min_qty = minimum;
            let side = partial_side(&mut input, pside);
            side.position.size = held;
            side.bot_params.risk_entry_cooldown_minutes = minutes;
            side.bot_params.wallet_exposure_limit_ratio = limit;
            if let Some(StrategyParams::TrailingMartingale(tm)) = &mut side.parsed_strategy_params {
                tm.entry.initial_qty_fraction = 1.0;
            }
            let order = &partial_branch(&input, pside, true)[0];
            assert_eq!(order.qty, quantity);
            assert!(held * 100.0 + order.qty * order.price > balance * limit);
            partial_snapshot(&mut input, &[(order, filled)]);
            let entries = partial_branch(&input, pside, true);
            assert_eq!(entries.len(), 1, "{order:?} {entries:?}");
            assert_eq!(entries[0].qty, round_(quantity - filled, 0.1));
            assert_eq!(entries[0].keep_order_ref.as_deref(), Some("slice-0"));
            // The portfolio ceiling must still be checked on the current position.
            input
                .global
                .global_bot_params
                .long
                .total_wallet_exposure_limit_ratio = 0.01;
            assert!(partial_branch(&input, pside, true).is_empty());
        }
    }
}

#[test]
fn partial_fill_twel_cropped_entry_binds_only_after_portfolio_sizing() {
    let pside = PositionSide::Long;
    for minutes in [0.0, 5.0] {
        for (step, minimum, filled) in [(0.01, 0.01, 0.3), (0.001, 0.005, 0.509)] {
            let mut input = activation_input(StrategyKind::TrailingMartingale, pside, true);
            input
                .global
                .global_bot_params
                .long
                .total_wallet_exposure_limit_ratio = 0.95;
            input.symbols[0].exchange.qty_step = step;
            input.symbols[0].exchange.min_qty = minimum;
            let side = partial_side(&mut input, pside);
            side.position.size = 9.0;
            side.bot_params.risk_entry_cooldown_minutes = minutes;
            let Some(StrategyParams::TrailingMartingale(tm)) = &mut side.parsed_strategy_params
            else {
                unreachable!()
            };
            tm.entry.threshold_base = 0.02;
            let target = &partial_branch(&input, pside, true)[0];
            assert_eq!((target.qty, target.price), (0.51, 98.0));
            partial_snapshot(&mut input, &[(target, filled)]);
            let entries = partial_branch(&input, pside, true);
            assert_eq!(
                entries.len(),
                1,
                "{target:?} {filled} {minutes} {entries:?}"
            );
            assert_eq!(entries[0].qty, round_(target.qty - filled, step));
            assert_eq!(entries[0].keep_order_ref.as_deref(), Some("slice-0"));
            input
                .global
                .global_bot_params
                .long
                .total_wallet_exposure_limit_ratio = 0.94;
            let changed = partial_branch(&input, pside, true);
            assert!(changed
                .iter()
                .all(|e| e.keep_order_ref.is_none() && e.qty >= minimum));
            if minutes > 0.0 || filled > 0.5 {
                assert!(changed.is_empty());
            } else {
                assert_eq!(changed.len(), 1);
            }
        }
    }
}

#[test]
fn partial_fill_loss_gate_cropped_close_binds_only_after_allocation() {
    let pside = PositionSide::Long;
    for minimum in [0.1, 0.4] {
        let mut input = activation_input(StrategyKind::EmaAnchor, pside, true);
        input.global.loss_gate_enabled = true;
        input.global.loss_gate_max_drawdown_fraction = Some(0.0045);
        input.symbols[0].exchange.min_qty = minimum;
        input.symbols[0].long.position = Position {
            size: 2.0,
            price: 110.0,
        };
        let target = &partial_branch(&input, pside, false)[0];
        assert_eq!(target.qty, -0.5);
        partial_snapshot(&mut input, &[(target, 0.3)]);
        input.global.loss_gate_max_drawdown_fraction = Some(0.0015);
        let output = compute_ideal_orders(&input).unwrap();
        let closes = side_orders(&output, 0, pside).0;
        assert_eq!(closes.len(), 1);
        assert_eq!(closes[0].qty, -0.2);
        assert_eq!(closes[0].keep_order_ref.as_deref(), Some("slice-0"));
        let selected = &output.diagnostics.close_allocations[0];
        assert_eq!(selected.keep_order_ref, closes[0].keep_order_ref);
        assert_eq!(selected.final_qty, closes[0].qty);
        input.global.realized_pnl_drawdown = 10.0;
        assert!(partial_branch(&input, pside, false).is_empty());
    }
}

#[test]
fn partial_fill_grid_behind_wel_uses_only_the_actual_reduction() {
    let pside = PositionSide::Long;
    let mut input = activation_input(StrategyKind::TrailingMartingale, pside, true);
    let side = partial_side(&mut input, pside);
    side.position.size = 9.0;
    side.bot_params.risk_wel_enforcer_enabled = true;
    side.bot_params.risk_wel_enforcer_threshold_ratio = 0.5;
    let Some(StrategyParams::TrailingMartingale(tm)) = &mut side.parsed_strategy_params else {
        unreachable!()
    };
    tm.close.threshold_base = 0.03;
    tm.close.threshold_exposure_ratio_slope = -0.005;
    tm.close.qty_fraction = 0.2;
    let initial = partial_branch(&input, pside, false);
    let reducer = |orders: &[ExecutableOrder]| {
        orders
            .iter()
            .find(|o| o.order_type == OrderType::CloseAutoReduceWelLong)
            .unwrap()
            .qty
    };
    let target = initial
        .iter()
        .find(|o| o.order_type == OrderType::CloseGridLong)
        .unwrap();
    partial_snapshot(&mut input, &[(target, 0.1)]);
    let mut factual = input.clone();
    factual.partial_fills.clear();
    let actual = partial_branch(&factual, pside, false);
    let result = partial_branch(&input, pside, false);
    assert_ne!(reducer(&initial), reducer(&actual));
    assert_eq!(reducer(&result), reducer(&actual));
    assert!(
        result
            .iter()
            .any(|o| o.keep_order_ref.as_deref() == Some("slice-0")
                && o.qty == round_(target.qty + 0.1, 0.1)),
        "{initial:?} {result:?}"
    );
    assert!(result.iter().map(|o| o.qty.abs()).sum::<f64>() <= 8.9 + 1e-12);
}

#[test]
fn partial_fill_ema_subminimum_headroom_defers_exact_match_until_twel() {
    let pside = PositionSide::Short;
    for minutes in [0.0, 5.0] {
        let mut input = activation_input(StrategyKind::EmaAnchor, pside, true);
        let symbol = &mut input.symbols[0];
        symbol.exchange.qty_step = 0.01;
        symbol.exchange.min_qty = 0.05;
        symbol.short.position.size = -9.91;
        symbol.short.bot_params.wallet_exposure_limit_ratio = 1.0001;
        symbol.short.bot_params.risk_entry_cooldown_minutes = minutes;
        let target = &partial_branch(&input, pside, true)[0];
        assert_eq!((target.qty, target.price), (-0.08, 100.2));
        partial_snapshot(&mut input, &[(target, 0.06)]);
        // WEL permits 0.03, below the new-order minimum. TWEL then trims
        // that provisional quantity to the precise live remainder of 0.02.
        let result = partial_branch(&input, pside, true);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].qty, -0.02);
        assert_eq!(result[0].keep_order_ref.as_deref(), Some("slice-0"));
        for twel in [0.999, 1.01] {
            // Neither a smaller 0.01 nor a larger 0.03 may become a new order.
            input
                .global
                .global_bot_params
                .short
                .total_wallet_exposure_limit_ratio = twel;
            assert!(partial_branch(&input, pside, true).is_empty());
        }
    }
}
