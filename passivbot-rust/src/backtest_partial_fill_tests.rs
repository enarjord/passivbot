use super::super::tests::ordinary_ema_fixture_params;
use super::*;
use crate::backtest::hsl_runtime::{Config, Policy};
use crate::strategies::{
    EmaAnchorParams, EmaGateMode, StrategyKind, TrailingMartingaleCloseParams,
    TrailingMartingaleEntryParams, TrailingMartingaleParams,
};
use ndarray::{Array1, Array3};

const SIDES: [usize; 2] = [LONG, SHORT];
const PRICE: f64 = 100.0;

fn sign(side: usize) -> f64 {
    if side == LONG { 1.0 } else { -1.0 }
}

/// Price at a favorable distance from 100 for a close, or adverse for an entry.
fn away(side: usize, is_close: bool, distance: f64) -> f64 {
    let direction = if is_close { sign(side) } else { -sign(side) };
    ((PRICE + direction * distance) * 10.0).round() / 10.0
}

fn typed(side: usize, long: OrderType, short: OrderType) -> OrderType {
    if side == LONG { long } else { short }
}

/// One coin held at 100 on both candle closes and EMAs. Fixtures add wicks.
struct Case {
    side: usize,
    kind: StrategyKind,
    tm: TrailingMartingaleParams,
    ema: EmaAnchorParams,
    bot: BotParams,
    /// Magnitude and price.
    held: (f64, f64),
    bars: usize,
    maker_fee: f64,
    hsl: bool,
    full_ladder: bool,
}

impl Case {
    fn new(side: usize) -> Self {
        Self {
            side,
            kind: StrategyKind::TrailingMartingale,
            tm: TrailingMartingaleParams {
                entry: TrailingMartingaleEntryParams {
                    ema_span_0_minutes: 10.0,
                    ema_span_1_minutes: 20.0,
                    reentry_qty_multiplier: 0.4,
                    ema_gate_mode: EmaGateMode::Initial,
                    initial_ema_distance_fraction: 0.01,
                    initial_qty_fraction: 0.1,
                    threshold_base: 0.02,
                    ..Default::default()
                },
                close: TrailingMartingaleCloseParams {
                    // USD wallets size from unsnapped balance, so stay off lot and
                    // tick boundaries that a small realized PnL would cross.
                    qty_fraction: 0.295,
                    threshold_base: 0.0537,
                    ..Default::default()
                },
                ..Default::default()
            },
            ema: EmaAnchorParams {
                base_qty_fraction: 0.2,
                ema_span_0_minutes: 10.0,
                ema_span_1_minutes: 20.0,
                offset_base: 0.01,
                entry_qty_exposure_coefficient: 4.0,
                inventory_offset_exposure_coefficient: 0.1,
                ..EmaAnchorParams::default()
            },
            bot: BotParams {
                n_positions: 1,
                total_wallet_exposure_limit_ratio: 1.0,
                wallet_exposure_limit_ratio: -1.0,
                unstuck_enabled: false,
                ..BotParams::default()
            },
            held: (0.0, 0.0),
            bars: 10,
            maker_fee: 0.0,
            hsl: false,
            full_ladder: true,
        }
    }

    fn run<T>(
        &self,
        candles: impl Fn(&mut Array3<f64>),
        setup: impl FnOnce(&mut Backtest),
        inspect: impl FnOnce(&Backtest, &[Fill]) -> T,
    ) -> T {
        self.try_run(candles, setup, inspect).unwrap()
    }

    fn try_run<T>(
        &self,
        candles: impl Fn(&mut Array3<f64>),
        setup: impl FnOnce(&mut Backtest),
        inspect: impl FnOnce(&Backtest, &[Fill]) -> T,
    ) -> Result<T, String> {
        self.execute(candles, |bt| {
            bt.enable_scripted_execution(self.full_ladder);
            setup(bt);
        }, |bt, fills| {
            assert!(bt.venue().script.is_empty(), "unplayed script {:?}", bt.venue().script);
            inspect(bt, fills)
        })
    }

    fn execute<T>(
        &self,
        candles: impl Fn(&mut Array3<f64>),
        setup: impl FnOnce(&mut Backtest),
        inspect: impl FnOnce(&Backtest, &[Fill]) -> T,
    ) -> Result<T, String> {
        let mut data = Array3::from_elem((self.bars, 1, 4), PRICE);
        candles(&mut data);
        let btc = Array1::from_elem(self.bars, 20_000.0);
        let mut params = ordinary_ema_fixture_params(self.bars, 1);
        params.maker_fee_fraction = self.maker_fee;
        params.equity_hard_stop_loss.hsl = self.hsl.then(|| {
            let policy = Policy {
                enabled: true,
                drawdown_threshold_fraction: 0.1,
                memory_ema_span_minutes: 10_000.0,
                drawdown_fraction_ema_span_minutes: 1.0,
                cooldown_minutes_after_red: 10_000.0,
                ..Policy::default()
            };
            Config {
                mode: "portfolio".into(),
                sides: [policy.clone(), policy.clone()],
                portfolio: Some(policy),
                coins: Default::default(),
            }
        });
        let off = BotParams { unstuck_enabled: false, ..BotParams::default() };
        let mut pair = BotParamsPair { long: off.clone(), short: off };
        let mut bot = self.bot.clone();
        bot.hsl_enabled = self.hsl;
        bot.hsl_panic_close_order_type = "limit".into();
        if self.side == LONG { pair.long = bot } else { pair.short = bot }
        let strategy = match self.kind {
            StrategyKind::TrailingMartingale => self.tm.to_value(),
            StrategyKind::EmaAnchor => serde_json::to_value(self.ema).unwrap(),
        };
        let mut bt = Backtest::new_with_strategy_params(
            data.view(),
            btc.view(),
            self.kind,
            vec![pair],
            vec![StrategyParamsPairValue { long: strategy.clone(), short: strategy }],
            vec![ExchangeParams {
                qty_step: 0.1,
                price_step: 0.1,
                min_qty: 0.1,
                min_cost: 1.0,
                c_mult: 1.0,
                maker_fee_fraction: self.maker_fee,
                taker_fee_fraction: 0.00055,
            }],
            &params,
        )?;
        if self.held.0 != 0.0 {
            let position = Position { size: sign(self.side) * self.held.0, price: self.held.1 };
            if self.side == LONG {
                bt.positions.long[0] = position
            } else {
                bt.positions.short[0] = position
            }
        }
        setup(&mut bt);
        let (fills, _) = bt.run()?;
        Ok(inspect(&bt, &fills))
    }
}

fn venue<'b>(bt: &'b mut Backtest) -> &'b mut Venue {
    bt.scripted.as_deref_mut().unwrap()
}

/// Let one bar trade just through `price` on the side that fills the order.
fn reach(data: &mut Array3<f64>, bar: usize, side: usize, is_close: bool, price: f64) {
    if (side == LONG) != is_close {
        data[[bar, 0, LOW]] = data[[bar, 0, LOW]].min(price - 0.05);
    } else {
        data[[bar, 0, HIGH]] = data[[bar, 0, HIGH]].max(price + 0.05);
    }
}

fn standing(v: &Venue, is_close: bool) -> Vec<&VenueOrder> {
    v.facts.orders.iter().filter(|o| o.standing() && o.is_close() == is_close).collect()
}

/// Ids written for one role strictly after `bar`.
fn role_writes(v: &Venue, bar: usize, is_close: bool) -> Vec<String> {
    v.decisions.iter()
        .filter(|d| d.bar > bar)
        .flat_map(|d| d.canceled.iter().chain(&d.created))
        .filter(|id| v.order(id).is_close() == is_close)
        .cloned()
        .collect()
}

struct Family {
    name: &'static str,
    case: Case,
    order_type: OrderType,
    /// Bar whose candle arms a trailing order, before the first fill.
    arm: Option<(bool, f64)>,
}

/// Every strategy family this engine can originate, on one side.
fn strategy_families(side: usize) -> Vec<Family> {
    use OrderType::*;
    let t = |long, short| typed(side, long, short);
    let mut families = Vec::new();
    let mut add = |name, order_type, arm, edit: &dyn Fn(&mut Case)| {
        let mut case = Case::new(side);
        edit(&mut case);
        families.push(Family { name, case, order_type, arm });
    };
    add("initial", t(EntryInitialNormalLong, EntryInitialNormalShort), None, &|c| {
        c.tm.entry.initial_qty_fraction = 0.5;
    });
    add("initial top-up", t(EntryInitialPartialLong, EntryInitialPartialShort), None, &|c| {
        c.tm.entry.initial_qty_fraction = 0.5;
        c.held = (1.0, PRICE);
    });
    add("grid entry", t(EntryGridNormalLong, EntryGridNormalShort), None, &|c| {
        c.held = (5.0, PRICE);
    });
    add("cropped grid entry", t(EntryGridCroppedLong, EntryGridCroppedShort), None, &|c| {
        c.held = (8.0, PRICE);
        c.tm.entry.reentry_qty_multiplier = 1.0;
    });
    add("trailing entry", t(EntryTrailingNormalLong, EntryTrailingNormalShort),
        Some((false, 3.0)), &|c| {
            c.held = (5.0, PRICE);
            c.tm.entry.retracement_base = 0.01;
        });
    add("cropped trailing entry", t(EntryTrailingCroppedLong, EntryTrailingCroppedShort),
        Some((false, 3.0)), &|c| {
            c.held = (8.0, PRICE);
            c.tm.entry.reentry_qty_multiplier = 1.0;
            c.tm.entry.retracement_base = 0.01;
        });
    add("grid close", t(CloseGridLong, CloseGridShort), None, &|c| {
        c.held = (5.0, PRICE);
    });
    add("grid close ladder", t(CloseGridLong, CloseGridShort), None, &|c| {
        c.held = (9.0, PRICE);
        c.tm.close.threshold_exposure_ratio_slope = -0.04;
    });
    add("trailing close", t(CloseTrailingLong, CloseTrailingShort), Some((true, 4.0)), &|c| {
        c.held = (8.0, PRICE);
        c.tm.close.threshold_base = 0.02;
        c.tm.close.retracement_base = 0.01;
    });
    add("EMA Anchor entry", t(EntryEmaAnchorLong, EntryEmaAnchorShort), None, &|c| {
        c.kind = StrategyKind::EmaAnchor;
        c.held = (2.0, PRICE);
    });
    add("EMA Anchor close", t(CloseEmaAnchorLong, CloseEmaAnchorShort), None, &|c| {
        c.kind = StrategyKind::EmaAnchor;
        c.held = (8.0, PRICE);
    });
    families
}

/// Find the order's natural price in a run that fills nothing.
fn unfilled(family: &Family) -> VenueOrder {
    family.case.run(
        |data| arm(family, data),
        |_| (),
        |bt, fills| {
            assert!(fills.is_empty());
            let v = bt.venue();
            let mut orders: Vec<_> = v.facts.orders.iter()
                .filter(|o| o.standing() && o.terms.order.order_type == family.order_type)
                .cloned()
                .collect();
            orders.sort_by_key(|o| o.rank);
            assert!(!orders.is_empty(), "{}: {:?}", family.name, v.decisions.last());
            assert_eq!(v.decisions.iter().skip(1).map(Decision::writes).sum::<usize>(), 0,
                "{}: the unfilled order must rest", family.name);
            orders.swap_remove(0)
        },
    )
}

fn arm(family: &Family, data: &mut Array3<f64>) {
    if let Some((is_close, distance)) = family.arm {
        reach(data, 1, family.case.side, is_close, away(family.case.side, is_close, distance));
    }
}

#[test]
fn every_strategy_family_keeps_its_exact_remainder_for_any_fragmentation() {
    for side in SIDES {
        for mut family in strategy_families(side) {
            family.case.bars = 30;
            let name = family.name;
            let whole = unfilled(&family);
            let is_close = whole.is_close();
            let part = (whole.original * 3 / 10).max(1);
            let mut last_context: Option<serde_json::Value> = None;
            for fragments in [vec![part], vec![1; part as usize]] {
                let last_fill = 3 + fragments.len() - 1;
                family.case.run(
                    |data| {
                        arm(&family, data);
                        for bar in 3..=last_fill {
                            reach(data, bar, side, is_close, whole.terms.order.price);
                        }
                    },
                    |bt| {
                        for (i, &steps) in fragments.iter().enumerate() {
                            venue(bt).script.insert(
                                3 + i,
                                vec![(Pick::Id(whole.id.clone()), Amount::Steps(steps))],
                            );
                        }
                    },
                    |bt, fills| {
                        let v = bt.venue();
                        let order = v.order(&whole.id);
                        assert_eq!(fills.len(), fragments.len(), "{name}");
                        assert_eq!(role_writes(v, 2, is_close), Vec::<String>::new(), "{name}");
                        assert!(order.standing(), "{name}");
                        assert_eq!(order.executed + order.leaves(), whole.original, "{name}");
                        assert_eq!(order.executed, part, "{name}");
                        let delta = part as f64 * 0.1 * if is_close { -1.0 } else { 1.0 };
                        let held = bt.actual_position(0, side).size.abs();
                        assert!((held - family.case.held.0 - delta).abs() < 1e-9, "{name}");
                        let last = v.decisions.last().unwrap();
                        assert_eq!(last.groups.len(), 1, "{name}");
                        let group = &last.groups[0];
                        assert!((group.position_before.size.abs() - family.case.held.0).abs()
                            < 1e-9, "{name}");
                        // Fragmentation is not a decision input.
                        let mut context = serde_json::to_value(group).unwrap();
                        context["orders"][0]["fill_price"] = serde_json::Value::Null;
                        context["orders"][0]["last_fill_ms"] = serde_json::Value::Null;
                        if fragments.len() == 1 {
                            last_context = Some(context);
                        } else {
                            context["trailing_before"] =
                                last_context.as_ref().unwrap()["trailing_before"].clone();
                            assert_eq!(Some(context), last_context, "{name}");
                        }
                    },
                );
            }
        }
    }
}

#[test]
fn completing_a_fragmented_order_matches_one_complete_fill() {
    for side in SIDES {
        for family in strategy_families(side) {
            let name = family.name;
            let whole = unfilled(&family);
            let is_close = whole.is_close();
            let price = whole.terms.order.price;
            let finish = |events: Vec<(usize, Amount)>| family.case.run(
                |data| {
                    arm(&family, data);
                    for (bar, _) in &events {
                        reach(data, *bar, side, is_close, price);
                    }
                },
                |bt| for (bar, amount) in &events {
                    venue(bt).script.entry(*bar).or_default()
                        .push((Pick::Id(whole.id.clone()), *amount));
                },
                |bt, fills| {
                    let v = bt.venue();
                    assert_eq!(v.order(&whole.id).status, Status::Filled, "{name}");
                    assert!(v.decisions.iter().filter(|d| d.bar >= 5)
                        .all(|d| d.groups.is_empty()), "{name}");
                    let pnl: f64 = fills.iter().map(|f| f.pnl).sum();
                    (bt.actual_position(0, side), bt.balance.usd_total_balance, pnl)
                },
            );
            let single = finish(vec![(5, Amount::Leaves)]);
            let split = finish(vec![
                (3, Amount::Percent(30)), (4, Amount::Percent(20)), (5, Amount::Leaves),
            ]);
            assert!((single.0.size - split.0.size).abs() < 1e-9, "{name}");
            assert!((single.0.price - split.0.price).abs() < 1e-9, "{name}");
            assert!((single.1 - split.1).abs() < 1e-9, "{name}");
            assert!((single.2 - split.2).abs() < 1e-9, "{name}");
        }
    }
}

/// Replan the final boundary as if no partial context had been supplied.
fn ordinary_alternative(bt: &Backtest, k: usize) -> Vec<orchestrator::ExecutableOrder> {
    let mut input = bt.orchestrator_input_cache.clone().unwrap();
    assert_eq!(input.timestamp_ms, k as u64 * 60_000);
    assert!(!input.partial_fills.is_empty());
    input.partial_fills.clear();
    orchestrator::compute_ideal_orders(&input).unwrap().orders
}

#[test]
fn partial_context_is_what_prevents_reset_and_more_aggressive_substitution() {
    for side in SIDES {
        for (name, is_close) in [
            ("trailing close", true), ("trailing entry", false), ("EMA Anchor entry", false),
        ] {
            let family = strategy_families(side).into_iter().find(|f| f.name == name).unwrap();
            let whole = unfilled(&family);
            family.case.run(
                |data| {
                    arm(&family, data);
                    reach(data, 4, side, is_close, whole.terms.order.price);
                },
                |bt| {
                    venue(bt).script.insert(4, vec![(Pick::Id(whole.id.clone()), Amount::Percent(40))]);
                },
                |bt, _| {
                    let order = bt.venue().order(&whole.id);
                    assert!(order.standing(), "{name}");
                    let matching = ordinary_alternative(bt, family.case.bars - 2).into_iter()
                        .filter(|o| {
                            orchestrator::is_close_order_type(o.order_type) == is_close
                                && (o.price - whole.terms.order.price).abs() < 1e-9
                                && to_steps(o.qty.abs(), 0.1) == order.leaves()
                        })
                        .count();
                    assert_eq!(matching, 0, "{name}: ordinary planning would replace the order");
                },
            );
        }
    }
}

#[test]
fn trailing_signal_advances_with_the_market_and_can_still_be_withdrawn() {
    for side in SIDES {
        let family = strategy_families(side).into_iter()
            .find(|f| f.name == "trailing close").unwrap();
        let whole = unfilled(&family);
        // A later extreme without a retracement removes the original signal.
        for (extreme, kept) in [(3.0, true), (9.0, false)] {
            family.case.run(
                |data| {
                    arm(&family, data);
                    reach(data, 3, side, true, whole.terms.order.price);
                    let price = away(side, true, extreme);
                    for bar in 5..10 {
                        reach(data, bar, side, true, price);
                        if !kept {
                            // Trade at the new extreme from here on.
                            for feature in [HIGH, LOW, CLOSE] {
                                data[[bar, 0, feature]] = price;
                            }
                        }
                    }
                },
                |bt| {
                    venue(bt).script.insert(3, vec![(Pick::Id(whole.id.clone()), Amount::Percent(40))]);
                },
                |bt, _| {
                    let v = bt.venue();
                    let before = v.decisions.iter().find(|d| d.bar == 4).unwrap();
                    assert!(before.canceled.is_empty());
                    let reference = &v.decisions.iter()
                        .find(|d| d.bar == 5 && !d.groups.is_empty()).unwrap()
                        .groups[0].trailing_before;
                    let seen = if side == LONG {
                        reference.max_since_open
                    } else {
                        reference.min_since_open
                    };
                    // 4 armed the order before the fill, 9 is newer market history.
                    let expected = if kept { away(side, true, 4.0) + sign(side) * 0.05 }
                        else { away(side, true, 9.0) };
                    assert!((seen - expected).abs() < 1e-9, "{seen} {expected}");
                    assert_eq!(v.order(&whole.id).standing(), kept);
                    if !kept {
                        assert!(standing(v, true).is_empty());
                    }
                },
            );
        }
    }
}

#[test]
fn a_repriced_objective_desires_only_the_residual_then_replans_from_facts() {
    for side in SIDES {
        let family = strategy_families(side).into_iter()
            .find(|f| f.name == "EMA Anchor entry").unwrap();
        let whole = unfilled(&family);
        family.case.run(
            |data| {
                reach(data, 3, side, false, whole.terms.order.price);
                // Market moves away, so the same entry is wanted at a nearer price.
                for bar in 6..10 {
                    for feature in [HIGH, LOW, CLOSE] {
                        data[[bar, 0, feature]] = PRICE + sign(side) * 2.0;
                    }
                }
            },
            |bt| {
                venue(bt).script.insert(3, vec![(Pick::Id(whole.id.clone()), Amount::Percent(40))]);
            },
            |bt, _| {
                let v = bt.venue();
                let at_move: Vec<_> = v.decisions.iter().filter(|d| d.bar == 6).collect();
                assert_eq!(at_move.len(), 2, "cancel, then a fresh decision");
                let residual: Vec<_> = at_move[0].desired.iter()
                    .filter(|o| o.order_type == whole.terms.order.order_type)
                    .collect();
                assert_eq!(residual.len(), 1);
                assert!(at_move[0].canceled.contains(&whole.id));
                assert!(at_move[0].created.iter().all(|id| v.order(id).is_close()));
                assert!((residual[0].price - whole.terms.order.price) * sign(side) > 0.0);
                assert!(residual[0].keep_order_ref.is_none());
                assert!(to_steps(residual[0].qty.abs(), 0.1) < whole.original);
                // The terminal order carries no debit into the next decision.
                assert!(at_move[1].groups.is_empty());
                assert_eq!(v.order(&whole.id).status, Status::Canceled);
            },
        );
    }
}

fn close_ladder(side: usize) -> Case {
    let mut case = strategy_families(side).into_iter()
        .find(|f| f.name == "grid close ladder").unwrap().case;
    case.bars = 12;
    case
}

#[test]
fn grid_levels_are_credited_separately_in_either_fill_order() {
    for side in SIDES {
        for is_close in [true, false] {
            let case = if is_close { close_ladder(side) } else {
                let mut case = Case::new(side);
                case.held = (3.0, PRICE);
                case
            };
            let ladder: Vec<VenueOrder> = case.run(|_| (), |_| (), |bt, _| {
                let mut orders: Vec<_> =
                    standing(bt.venue(), is_close).into_iter().cloned().collect();
                orders.sort_by(|a, b| {
                    let distance = |o: &VenueOrder| (o.terms.order.price - PRICE).abs();
                    distance(a).total_cmp(&distance(b))
                });
                orders
            });
            assert!(ladder.len() >= 2, "{ladder:?}");
            let (near, deep) = (&ladder[0], &ladder[1]);
            // A deeper level may trade before a nearer one is posted or filled.
            for first in [near, deep] {
                let second = if first.id == near.id { deep } else { near };
                case.run(
                    |data| for (bar, order) in [(3, first), (5, second)] {
                        reach(data, bar, side, is_close, order.terms.order.price);
                    },
                    |bt| {
                        let script = &mut venue(bt).script;
                        script.insert(3, vec![(Pick::Id(first.id.clone()), Amount::Steps(2))]);
                        script.insert(5, vec![(Pick::Id(second.id.clone()), Amount::Steps(3))]);
                    },
                    |bt, _| {
                        let v = bt.venue();
                        assert_eq!(role_writes(v, 2, is_close), Vec::<String>::new());
                        for order in &ladder {
                            let executed = if order.id == first.id { 2 }
                                else if order.id == second.id { 3 } else { 0 };
                            assert_eq!(v.order(&order.id).leaves(), order.original - executed);
                        }
                        let groups = &v.decisions.last().unwrap().groups;
                        assert_eq!(groups.len(), 1);
                        assert_eq!(groups[0].orders.len(), 2);
                        assert!((groups[0].position_before.size.abs() - case.held.0).abs() < 1e-9);
                    },
                );
            }
        }
    }
}

#[test]
fn a_completed_sibling_stays_factual_while_the_other_level_is_credited() {
    for side in SIDES {
        let case = close_ladder(side);
        let kind = typed(side, OrderType::CloseGridLong, OrderType::CloseGridShort);
        case.run(
            |data| for bar in [3, 4] {
                reach(data, bar, side, true, away(side, true, 5.4));
            },
            |bt| {
                let script = &mut venue(bt).script;
                script.insert(3, vec![(Pick::First(kind), Amount::Leaves)]);
                script.insert(4, vec![(Pick::First(kind), Amount::Steps(1))]);
            },
            |bt, _| {
                let v = bt.venue();
                let filled: i64 = v.facts.orders.iter()
                    .filter(|o| o.status == Status::Filled).map(|o| o.original).sum();
                let d = v.decisions.iter().find(|d| d.bar == 4).unwrap();
                let before = d.groups[0].position_before.size.abs();
                assert!((before - (case.held.0 - filled as f64 * 0.1)).abs() < 1e-9);
                assert_eq!(d.groups[0].orders.len(), 1);
            },
        );
    }
}

#[test]
fn pruned_expansion_cannot_hide_a_working_level() {
    for side in SIDES {
        for is_close in [true, false] {
            let mut outcomes = Vec::new();
            for full_ladder in [true, false] {
                let mut case = if is_close { close_ladder(side) } else {
                    let mut case = Case::new(side);
                    case.held = (3.0, PRICE);
                    case
                };
                case.full_ladder = full_ladder;
                let (long, short) = if is_close {
                    (OrderType::CloseGridLong, OrderType::CloseGridShort)
                } else {
                    (OrderType::EntryGridNormalLong, OrderType::EntryGridNormalShort)
                };
                let kind = typed(side, long, short);
                let price = case.run(|_| (), |_| (), |bt, _| {
                    let v = bt.venue();
                    let rank = standing(v, is_close).iter().map(|o| o.rank).min().unwrap();
                    standing(v, is_close).iter().find(|o| o.rank == rank).unwrap()
                        .terms.order.price
                });
                outcomes.push(case.run(
                    |data| reach(data, 4, side, is_close, price),
                    |bt| { venue(bt).script.insert(4, vec![(Pick::First(kind), Amount::Steps(2))]); },
                    |bt, _| {
                        let v = bt.venue();
                        let partial = v.facts.orders.iter().find(|o| o.executed > 0).unwrap();
                        assert!(partial.standing());
                        (partial.terms.order.price, partial.original, partial.leaves(),
                         bt.actual_position(0, side).size)
                    },
                ));
            }
            assert_eq!(outcomes[0], outcomes[1]);
        }
    }
}

#[test]
fn own_fills_do_not_cool_down_the_exact_entry_but_still_block_every_new_entry() {
    for side in SIDES {
        for flat in [true, false] {
            let mut case = Case::new(side);
            case.bars = 16;
            case.bot.risk_entry_cooldown_minutes = 5.0;
            case.tm.entry.initial_qty_fraction = 0.1;
            if !flat {
                case.held = (5.0, PRICE);
            }
            let kind = if flat {
                typed(side, OrderType::EntryInitialNormalLong, OrderType::EntryInitialNormalShort)
            } else {
                typed(side, OrderType::EntryGridNormalLong, OrderType::EntryGridNormalShort)
            };
            case.run(
                |data| for bar in [3, 5, 7] {
                    reach(data, bar, side, false, away(side, false, 2.0));
                },
                |bt| {
                    let script = &mut venue(bt).script;
                    script.insert(3, vec![(Pick::Only(kind), Amount::Steps(3))]);
                    script.insert(5, vec![(Pick::Only(kind), Amount::Steps(2))]);
                    script.insert(7, vec![(Pick::Only(kind), Amount::Leaves)]);
                },
                |bt, _| {
                    let v = bt.venue();
                    let entry = v.facts.orders.iter()
                        .find(|o| o.terms.order.order_type == kind).unwrap();
                    assert_eq!(entry.status, Status::Filled);
                    let entries = |bar: usize| v.decisions.iter()
                        .filter(|d| d.bar == bar)
                        .flat_map(|d| &d.desired)
                        .filter(|o| !orchestrator::is_close_order_type(o.order_type))
                        .collect::<Vec<_>>();
                    for (bar, leaves) in [(3, 3), (4, 3), (5, 5), (6, 5)] {
                        let rows = entries(bar);
                        assert_eq!(rows.len(), 1, "bar {bar}: {rows:?}");
                        assert_eq!(rows[0].keep_order_ref.as_ref(), Some(&entry.id));
                        assert_eq!(to_steps(rows[0].qty.abs(), 0.1), entry.original - leaves);
                    }
                    // Completion leaves only the actual cooldown, from the last fill.
                    for bar in 7..12 {
                        assert!(entries(bar).is_empty(), "bar {bar}");
                    }
                    assert!(!entries(12).is_empty());
                },
            );
        }
    }
}

#[test]
fn an_independent_entry_fill_ends_the_cooldown_exception() {
    for side in SIDES {
        let mut case = Case::new(side);
        case.bars = 14;
        case.held = (3.0, PRICE);
        case.bot.risk_entry_cooldown_minutes = 0.0;
        let kind = typed(side, OrderType::EntryGridNormalLong, OrderType::EntryGridNormalShort);
        let ladder: Vec<VenueOrder> = case.run(|_| (), |_| (), |bt, _| {
            standing(bt.venue(), false).into_iter().cloned().collect()
        });
        let ids: Vec<_> = ladder.iter()
            .filter(|o| o.terms.order.order_type == kind).map(|o| o.id.clone()).collect();
        assert!(ids.len() >= 2);
        let prices: Vec<_> = ids.iter()
            .map(|id| ladder.iter().find(|o| o.id == *id).unwrap().terms.order.price).collect();
        // Both levels were posted without a cooldown. One then applies.
        case.run(
            |data| for (bar, price) in [(3, prices[0]), (4, prices[1])] {
                reach(data, bar, side, false, price);
            },
            |bt| {
                let script = &mut venue(bt).script;
                script.insert(3, vec![(Pick::Id(ids[0].clone()), Amount::Steps(2))]);
                script.insert(4, vec![(Pick::Id(ids[1].clone()), Amount::Steps(2))]);
                venue(bt).cooldown_from = Some((4, 5.0));
            },
            |bt, _| {
                let v = bt.venue();
                assert!(standing(v, false).iter().all(|o| !ids.contains(&o.id)));
                let blocked: Vec<_> = v.decisions.iter().filter(|d| (4..9).contains(&d.bar))
                    .flat_map(|d| &d.desired)
                    .filter(|o| !orchestrator::is_close_order_type(o.order_type))
                    .collect();
                assert!(blocked.is_empty(), "{blocked:?}");
            },
        );
    }
}

#[test]
fn an_entry_admitted_within_exposure_tolerance_keeps_its_remainder() {
    // Ordinary sizing lets an entry end up to 1% above its exposure cap.
    for side in SIDES {
        let mut case = Case::new(side);
        case.held = (7.2, PRICE);
        case.tm.entry.reentry_qty_multiplier = if side == LONG { 0.4 } else { 0.39 };
        // The portfolio cap is looser than the position cap under test.
        case.bot.wallet_exposure_limit_ratio = 1.0;
        case.bot.total_wallet_exposure_limit_ratio = 2.0;
        let kind = typed(side, OrderType::EntryGridNormalLong, OrderType::EntryGridNormalShort);
        let whole = case.run(|_| (), |_| (), |bt, _| {
            let v = bt.venue();
            standing(v, false).into_iter().find(|o| o.terms.order.order_type == kind)
                .unwrap().clone()
        });
        let exposure = 7.2 * PRICE + whole.original as f64 * 0.1 * whole.terms.order.price;
        assert!(exposure > 1000.0 && exposure < 1010.0, "{exposure}");
        case.run(
            |data| reach(data, 3, side, false, whole.terms.order.price),
            |bt| {
                venue(bt).script.insert(3, vec![(Pick::Id(whole.id.clone()), Amount::Percent(40))]);
            },
            |bt, _| assert!(bt.venue().order(&whole.id).standing()),
        );
    }
}

#[test]
fn protective_orders_follow_actual_need_without_a_second_debit() {
    use OrderType::*;
    for side in SIDES {
        let mut cases = Vec::new();
        let mut wel = Case::new(side);
        wel.held = (12.0, PRICE);
        wel.bot.risk_wel_enforcer_threshold_ratio = 1.0;
        cases.push((wel, typed(side, CloseAutoReduceWelLong, CloseAutoReduceWelShort), true));
        let mut twel = Case::new(side);
        twel.held = (12.0, PRICE);
        // Half a lot of slack: the reducer realizes a small loss on each fill.
        twel.bot.total_wallet_exposure_limit_ratio = 1.005;
        twel.bot.risk_wel_enforcer_enabled = false;
        twel.bot.risk_twel_enforcer_threshold_ratio = 1.0;
        cases.push((twel, typed(side, CloseAutoReduceTwelLong, CloseAutoReduceTwelShort), true));
        let mut unstuck = Case::new(side);
        unstuck.held = (8.0, away(side, false, -10.0));
        unstuck.bot.unstuck_enabled = true;
        unstuck.bot.unstuck_ema_gating_enabled = false;
        unstuck.bot.unstuck_loss_allowance_fraction = 0.02;
        unstuck.bot.unstuck_exposure_trigger_ratio = 0.5;
        cases.push((unstuck, typed(side, CloseUnstuckLong, CloseUnstuckShort), false));
        for (case, kind, target_is_fixed) in cases {
            case.run(
                |data| reach(data, 3, side, true, PRICE),
                |bt| {
                    venue(bt).script.insert(3, vec![(Pick::Only(kind), Amount::Percent(40))]);
                },
                |bt, _| {
                    let v = bt.venue();
                    let partial = v.facts.orders.iter().find(|o| o.executed > 0).unwrap();
                    assert_eq!(partial.terms.order.order_type, kind);
                    assert!(v.decisions.iter().all(|d| d.groups.is_empty()));
                    if target_is_fixed {
                        // Actual excess already fell by the fill: the leaves are exactly due.
                        assert!(partial.standing(), "{kind:?} {:?}", v.decisions.last());
                    }
                    let last = v.decisions.last().unwrap();
                    let due: i64 = last.desired.iter()
                        .filter(|o| o.order_type == kind)
                        .map(|o| to_steps(o.qty.abs(), 0.1))
                        .sum();
                    let working: i64 = v.facts.orders.iter()
                        .filter(|o| o.terms.order.order_type == kind)
                        .map(VenueOrder::leaves)
                        .sum();
                    assert_eq!(due, working, "{kind:?}");
                },
            );
        }
    }
}

#[test]
fn panic_replaces_an_ordinary_partial_and_then_keeps_its_own_remainder() {
    for side in SIDES {
        let mut case = Case::new(side);
        case.held = (9.0, PRICE);
        case.hsl = true;
        case.bars = 14;
        let kind = typed(side, OrderType::CloseGridLong, OrderType::CloseGridShort);
        let panic = typed(side, OrderType::ClosePanicLong, OrderType::ClosePanicShort);
        let crash = PRICE - sign(side) * 20.0;
        case.run(
            |data| {
                reach(data, 3, side, true, away(side, true, 5.4));
                for bar in 5..14 {
                    for feature in [HIGH, LOW, CLOSE] {
                        data[[bar, 0, feature]] = crash;
                    }
                }
                reach(data, 8, side, true, crash);
            },
            |bt| {
                let script = &mut venue(bt).script;
                script.insert(3, vec![(Pick::Only(kind), Amount::Percent(30))]);
                script.insert(8, vec![(Pick::Only(panic), Amount::Percent(30))]);
            },
            |bt, _| {
                let v = bt.venue();
                let ordinary = v.facts.orders.iter()
                    .find(|o| o.terms.order.order_type == kind && o.executed > 0).unwrap();
                assert_eq!(ordinary.status, Status::Canceled);
                let working = standing(v, true);
                assert_eq!(working.len(), 1);
                assert_eq!(working[0].terms.order.order_type, panic);
                assert!(working[0].executed > 0, "the same panic order rests");
                let held = to_steps(bt.actual_position(0, side).size.abs(), 0.1);
                assert_eq!(working[0].leaves(), held);
                assert!(standing(v, false).is_empty());
                assert_eq!(role_writes(v, 8, true), Vec::<String>::new());
            },
        );
    }
}

#[test]
fn a_fill_during_cancellation_is_counted_before_any_replacement() {
    for side in SIDES {
        let family = strategy_families(side).into_iter()
            .find(|f| f.name == "EMA Anchor entry").unwrap();
        let whole = unfilled(&family);
        let price = whole.terms.order.price;
        family.case.run(
            |data| {
                reach(data, 3, side, false, price);
                for feature in [HIGH, LOW, CLOSE] {
                    for bar in 5..10 {
                        data[[bar, 0, feature]] = PRICE + sign(side) * 2.0;
                    }
                }
                reach(data, 6, side, false, price);
            },
            |bt| {
                let v = venue(bt);
                v.slow_cancels.insert(5, 2);
                v.script.insert(3, vec![(Pick::Id(whole.id.clone()), Amount::Steps(4))]);
                v.script.insert(6, vec![(Pick::Id(whole.id.clone()), Amount::Steps(3))]);
            },
            |bt, fills| {
                let v = bt.venue();
                assert_eq!(fills.len(), 2);
                let entries_created = |bar: usize| v.decisions.iter()
                    .filter(|d| d.bar == bar)
                    .flat_map(|d| &d.created)
                    .filter(|id| !v.order(id).is_close())
                    .count();
                assert_eq!(v.order(&whole.id).status, Status::Canceled);
                assert_eq!(v.order(&whole.id).executed, 7);
                assert_eq!((entries_created(5), entries_created(6)), (0, 0));
                assert_eq!(entries_created(7), 1);
                assert!((bt.actual_position(0, side).size.abs() - 2.7).abs() < 1e-9);
                let fresh = v.decisions.iter().find(|d| d.bar == 7).unwrap();
                assert!(fresh.groups.is_empty());
            },
        );
    }
}

#[test]
fn surfaces_arriving_in_either_order_never_cause_a_write() {
    for side in SIDES {
        let family = strategy_families(side).into_iter()
            .find(|f| f.name == "grid close").unwrap();
        let whole = unfilled(&family);
        let mut settled = Vec::new();
        for late in [None, Some(LateSurface::Orders), Some(LateSurface::Fills)] {
            settled.push(family.case.run(
                |data| reach(data, 4, side, true, whole.terms.order.price),
                |bt| {
                    let v = venue(bt);
                    if let Some(late) = late {
                        v.late_surface.insert(4, late);
                    }
                    v.script.insert(4, vec![(Pick::Id(whole.id.clone()), Amount::Percent(30))]);
                },
                |bt, _| {
                    let v = bt.venue();
                    let d = v.decisions.iter().find(|d| d.bar == 4).unwrap();
                    assert_eq!(d.groups.is_empty(), late.is_some());
                    if late.is_some() {
                        assert_eq!(d.writes(), 0);
                    }
                    assert_eq!(role_writes(v, 3, true), Vec::<String>::new());
                    serde_json::to_value(&v.decisions.last().unwrap().groups).unwrap()
                },
            ));
        }
        assert_eq!(settled[0], settled[1]);
        assert_eq!(settled[0], settled[2]);
    }
}

#[test]
fn restart_shuffled_and_duplicate_facts_rebuild_the_same_context() {
    for side in SIDES {
        let case = close_ladder(side);
        let kind = typed(side, OrderType::CloseGridLong, OrderType::CloseGridShort);
        case.run(
            |data| reach(data, 3, side, true, away(side, true, 5.4)),
            |bt| {
                venue(bt).script.insert(3, vec![
                    (Pick::First(kind), Amount::Steps(1)),
                    (Pick::First(kind), Amount::Steps(2)),
                ]);
            },
            |bt, _| {
                let k = case.bars - 2;
                let facts = &bt.venue().facts;
                let json = |facts: &Facts| {
                    let context = bt.reconstruct_partials(facts, k).unwrap();
                    assert!(context.unsettled.is_empty());
                    serde_json::to_value(&context.groups).unwrap()
                };
                let expected = json(facts);
                assert_eq!(expected.as_array().unwrap().len(), 1);
                let mut shuffled = facts.clone();
                shuffled.orders.reverse();
                shuffled.executions.reverse();
                shuffled.executions.push(shuffled.executions[0].clone());
                assert_eq!(json(&shuffled), expected);

                let mut conflicting = facts.clone();
                let mut altered = conflicting.executions[0].clone();
                altered.price += 0.1;
                conflicting.executions.push(altered);
                assert!(bt.reconstruct_partials(&conflicting, k).is_err());
            },
        );
    }
}

/// Minimal ledger for context-boundary checks, as (order, role, steps) rows.
fn ledger(side: usize, opening: f64, rows: &[(&str, bool, i64)], originals: &[(&str, bool, i64)])
    -> Vec<orchestrator::PartialFillGroup>
{
    let direction = sign(side) as i64;
    let step = 0.1;
    let mut facts = Facts {
        orders: Vec::new(),
        executions: Vec::new(),
        opening: [vec![Position::default()], vec![Position::default()]],
        opening_increase_ms: [vec![None], vec![None]],
        qty_steps: vec![step],
        price_steps: vec![0.01],
    };
    if opening != 0.0 {
        facts.opening[side][0] = Position { size: sign(side) * opening, price: PRICE };
    }
    for (i, &(id, is_close, original)) in originals.iter().enumerate() {
        let executed: i64 = rows.iter().filter(|r| r.0 == id).map(|r| r.2).sum();
        let order_type = if is_close {
            typed(side, OrderType::CloseGridLong, OrderType::CloseGridShort)
        } else {
            typed(side, OrderType::EntryGridNormalLong, OrderType::EntryGridNormalShort)
        };
        let buys = (side == LONG) != is_close;
        facts.orders.push(VenueOrder {
            id: id.into(),
            coin: 0,
            side,
            terms: BacktestOrder {
                order: Order {
                    qty: original as f64 * step * if buys { 1.0 } else { -1.0 },
                    price: PRICE,
                    order_type,
                },
                execution_type: orchestrator::ExecutionType::Limit,
                hsl_origin: None,
            },
            original,
            executed,
            status: if executed == original { Status::Filled } else { Status::Working },
            created_ms: i as u64,
            rank: i,
        });
    }
    for (i, &(id, is_close, steps)) in rows.iter().enumerate() {
        facts.executions.push(Execution {
            id: format!("e{i}"),
            sequence: i as u64,
            order_id: (id != "manual").then(|| id.into()),
            coin: 0,
            side,
            steps: steps * if is_close { -direction } else { direction },
            price: if id == "discount" { 94.0 } else { PRICE },
            bar: i + 1,
            timestamp_ms: (i as u64 + 1) * 60_000,
            liquidity: "maker",
        });
    }
    let events: Vec<&Execution> = facts.executions.iter().collect();
    let (actual, _) = facts.replay(0, side, &events, &BTreeSet::new()).unwrap();
    facts.reconstruct(
        rows.len() + 1,
        |_, s| if s == side { actual } else { Position::default() },
        |_, _| Some((PRICE, PRICE, PRICE)),
    ).unwrap().groups
}

#[test]
fn position_episodes_and_independent_changes_bound_the_context() {
    for side in SIDES {
        let size = |g: &orchestrator::PartialFillGroup| to_steps(g.position_before.size.abs(), 0.1);
        // An independent increase ends a partial reduction for good.
        let groups = ledger(side, 10.0,
            &[("a", true, 10), ("manual", false, 5), ("a", true, 5)], &[("a", true, 40)]);
        assert!(groups.is_empty());
        // Only orders first filled after the increase keep their context.
        let groups = ledger(side, 10.0,
            &[("a", true, 10), ("manual", false, 5), ("b", true, 5)],
            &[("a", true, 40), ("b", true, 20)]);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].orders.len(), 1);
        assert_eq!(groups[0].orders[0].order_ref, "b");
        assert_eq!(size(&groups[0]), 95);
        // Crossing flat starts a new episode.
        let groups = ledger(side, 1.0,
            &[("a", false, 5), ("manual", true, 15), ("manual", false, 10), ("a", false, 5)],
            &[("a", false, 30)]);
        assert!(groups.is_empty());
        // A manual reduction is retained, never attributed to the order.
        let groups = ledger(side, 10.0,
            &[("a", true, 10), ("manual", true, 20)], &[("a", true, 40)]);
        assert_eq!(size(&groups[0]), 80);
        // A reduction taken from the entry's own fill leaves no valid reference.
        let groups = ledger(side, 0.0,
            &[("a", false, 5), ("manual", true, 2)], &[("a", false, 30)]);
        assert!(groups.is_empty());
        // The latest increase outside the group is the independent cooldown fact.
        let groups = ledger(side, 10.0,
            &[("manual", false, 5), ("a", false, 5), ("a", false, 5)], &[("a", false, 30)]);
        assert_eq!(groups[0].last_increase_before_ms, Some(60_000));
        let groups = ledger(side, 10.0, &[("a", false, 5)], &[("a", false, 30)]);
        assert_eq!(groups[0].last_increase_before_ms, None);
        // An intervening close changes the weight of an entry execution.
        // Fall back to actual planning if the aggregate cannot prove this basis.
        let groups = ledger(side, 10.0, &[("discount", false, 20), ("manual", true, 30)],
                            &[("discount", false, 40)]);
        assert!(groups.is_empty());
        // Both roles can be live. Each retains the other's fills.
        let groups = ledger(side, 10.0,
            &[("in", false, 5), ("out", true, 8)], &[("in", false, 30), ("out", true, 40)]);
        assert_eq!(groups.iter().map(size).collect::<Vec<_>>(), vec![92, 105]);
    }
}

#[test]
fn whole_fill_mode_reproduces_the_ordinary_engine_exactly() {
    for side in SIDES {
        for family in strategy_families(side) {
            let mut case = family.case;
            case.bars = 60;
            case.full_ladder = false;
            case.maker_fee = 0.0002;
            let walk = |data: &mut Array3<f64>| for bar in 1..60 {
                let wave = [0.0, -1.2, -2.6, -1.0, 1.4, 3.1, 1.1][bar % 7];
                data[[bar, 0, CLOSE]] = PRICE + wave;
                data[[bar, 0, HIGH]] = PRICE + wave + 1.7;
                data[[bar, 0, LOW]] = PRICE + wave - 1.9;
            };
            let digest = |bt: &Backtest, fills: &[Fill]| {
                (format!("{fills:?}"), bt.strategy_equity_series.clone(),
                 bt.balance.usd_total_balance.to_bits())
            };
            let scripted = case.run(walk, |bt| venue(bt).mirror_ordinary = true, |bt, fills| {
                assert!(bt.venue().decisions.iter().all(|d| d.groups.is_empty()));
                digest(bt, fills)
            });
            let ordinary = case.execute(walk, |_| (), digest).unwrap();
            assert_ne!(ordinary.0, "[]", "{}", family.name);
            assert_eq!(scripted, ordinary, "{}", family.name);
        }
    }
}

#[test]
fn unreachable_or_oversized_scripted_fills_are_rejected() {
    for side in SIDES {
        let family = strategy_families(side).into_iter().find(|f| f.name == "grid close").unwrap();
        let whole = unfilled(&family);
        for (touch, steps) in [(false, 1), (true, whole.original + 1), (true, 0)] {
            let error = family.case.try_run(
                |data| if touch { reach(data, 3, side, true, whole.terms.order.price) },
                |bt| {
                    venue(bt).script.insert(3, vec![(Pick::Id(whole.id.clone()), Amount::Steps(steps))]);
                },
                |_, _| (),
            ).unwrap_err();
            assert!(error.contains(if touch { "cannot execute" } else { "does not reach" }));
        }
    }
}

#[test]
fn malformed_keep_rows_reject_the_whole_batch_before_any_change() {
    for side in SIDES {
        let family = strategy_families(side).into_iter().find(|f| f.name == "grid close").unwrap();
        let whole = unfilled(&family);
        family.case.run(|_| (), |_| (), |bt, _| {
            let v = bt.scripted.as_deref().unwrap();
            let row = orchestrator::ExecutableOrder {
                keep_order_ref: Some(whole.id.clone()),
                ..v.decisions.last().unwrap().desired.iter()
                    .find(|o| o.order_type == family.order_type).unwrap().clone()
            };
            let check = |rows: Vec<orchestrator::ExecutableOrder>| {
                let mut facts_only = Venue {
                    facts: v.facts.clone(), script: BTreeMap::new(), mirror_ordinary: false,
                    full_ladder: true, slow_cancels: BTreeMap::new(),
                    late_surface: BTreeMap::new(), cooldown_from: None, decisions: Vec::new(), next_id: 100,
                };
                let before = format!("{:?}", facts_only.facts);
                let rows: Vec<_> = rows.into_iter()
                    .map(|o| { let terms = bt.backtest_order(&o); (o, terms) }).collect();
                let result = facts_only.reconcile(
                    9, 0, &rows, &BTreeSet::new(), |c, s| bt.actual_position(c, s));
                if result.is_err() {
                    assert_eq!(format!("{:?}", facts_only.facts), before);
                }
                result.map(|(_, created, _)| created)
            };
            assert_eq!(check(vec![row.clone()]).unwrap(), Vec::<String>::new());
            assert!(check(vec![row.clone(), row.clone()]).unwrap_err().contains("two rows"));
            let mut vanished = row.clone();
            vanished.keep_order_ref = Some("gone".into());
            let mut resized = row.clone();
            resized.qty *= 0.5;
            let mut repriced = row;
            repriced.price += 0.1;
            for bad in [vanished, resized, repriced] {
                assert!(check(vec![bad]).unwrap_err().contains("no exact order"));
            }
        });
    }
}
