//! Deterministic simulated venue for partially executed resting limits.
//!
//! The venue owns facts only: standing orders, unique executions and the opening
//! position. A fixture scripts which executable leaves fill on which bar. The
//! ordinary engine still does all accounting, and the ordinary Rust decision
//! still chooses every order. Each decision rebuilds its partial context from
//! the facts, so no continuation state survives between boundaries.

use super::*;
use std::collections::{BTreeMap, BTreeSet};

type SideKey = (usize, usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Status {
    Working,
    /// Cancellation requested and unresolved. The leaves can still execute.
    Canceling { resolved_at: usize },
    Filled,
    Canceled,
}

#[derive(Debug, Clone)]
pub(super) struct VenueOrder {
    pub id: String,
    pub coin: usize,
    pub side: usize,
    pub terms: BacktestOrder,
    pub original: i64,
    pub executed: i64,
    pub status: Status,
    pub created_ms: u64,
    /// Position in the latest ideal batch. Used only to mirror ordinary fill order.
    rank: usize,
}

impl VenueOrder {
    pub fn leaves(&self) -> i64 {
        if self.standing() { self.original - self.executed } else { 0 }
    }
    pub fn standing(&self) -> bool {
        matches!(self.status, Status::Working | Status::Canceling { .. })
    }
    fn is_close(&self) -> bool {
        orchestrator::is_close_order_type(self.terms.order.order_type)
    }
    fn role(&self) -> (usize, usize, bool) {
        (self.coin, self.side, self.is_close())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Execution {
    pub id: String,
    pub sequence: u64,
    pub order_id: Option<String>,
    pub coin: usize,
    pub side: usize,
    /// Signed quantity steps.
    pub steps: i64,
    pub price: f64,
    pub bar: usize,
    pub timestamp_ms: u64,
    pub liquidity: &'static str,
}

/// Everything a restarted process could observe. Nothing here is a decision.
#[derive(Debug, Clone)]
pub(super) struct Facts {
    pub orders: Vec<VenueOrder>,
    pub executions: Vec<Execution>,
    pub opening: [Vec<Position>; 2],
    pub opening_increase_ms: [Vec<Option<u64>>; 2],
    pub qty_steps: Vec<f64>,
    pub price_steps: Vec<f64>,
}

#[derive(Debug, Default)]
pub(super) struct Reconstruction {
    pub groups: Vec<orchestrator::PartialFillGroup>,
    /// Order and fill surfaces disagree. No write may spend that quantity.
    pub unsettled: BTreeSet<SideKey>,
}

pub(super) fn to_steps(qty: f64, step: f64) -> i64 {
    let steps = (qty / step).round();
    assert!((qty / step - steps).abs() < 1e-6, "{qty} is off the {step} grid");
    steps as i64
}

fn from_steps(steps: i64, step: f64) -> f64 {
    round_(steps as f64 * step, step)
}

fn is_protective(order_type: OrderType) -> bool {
    use OrderType::*;
    matches!(
        order_type,
        ClosePanicLong | ClosePanicShort | CloseUnstuckLong | CloseUnstuckShort
            | CloseAutoReduceTwelLong | CloseAutoReduceTwelShort
            | CloseAutoReduceWelLong | CloseAutoReduceWelShort
    )
}

fn pside(side: usize) -> orchestrator::PositionSide {
    if side == LONG { orchestrator::PositionSide::Long } else { orchestrator::PositionSide::Short }
}

impl Facts {
    /// Verified context for each compatible entry or close group.
    ///
    /// `candle` supplies completed bars, `actual` the engine's position
    /// (used only to prove that the ledger is complete).
    pub fn reconstruct(
        &self,
        k: usize,
        actual: impl Fn(usize, usize) -> Position,
        candle: impl Fn(usize, usize) -> Option<(f64, f64, f64)>,
    ) -> Result<Reconstruction, String> {
        let mut unique: BTreeMap<&str, &Execution> = BTreeMap::new();
        for execution in &self.executions {
            if let Some(previous) = unique.insert(&execution.id, execution) {
                if previous != execution {
                    return Err(format!("conflicting execution {}", execution.id));
                }
            }
        }
        let mut ledger: Vec<&Execution> = unique.into_values().collect();
        ledger.sort_by_key(|execution| execution.sequence);

        let mut result = Reconstruction::default();
        for order in &self.orders {
            let filled: i64 = ledger.iter()
                .filter(|e| e.order_id.as_deref() == Some(order.id.as_str()))
                .map(|e| e.steps.abs())
                .sum();
            if filled != order.executed {
                result.unsettled.insert((order.coin, order.side));
            }
        }

        for side in [LONG, SHORT] {
            for coin in 0..self.qty_steps.len() {
                if result.unsettled.contains(&(coin, side)) {
                    continue;
                }
                let events: Vec<&Execution> = ledger.iter().copied()
                    .filter(|e| e.coin == coin && e.side == side)
                    .collect();
                let (position, _) = self.replay(coin, side, &events, &BTreeSet::new())
                    .ok_or("factual ledger crosses flat")?;
                let held = actual(coin, side);
                let step = self.qty_steps[coin];
                if (position.size - held.size).abs() > step * 1e-6
                    || (position.price - held.price).abs() > held.price.abs() * 1e-12
                {
                    return Err(format!("ledger {position:?} does not explain position {held:?}"));
                }
                for is_close in [false, true] {
                    self.group(k, coin, side, is_close, held, &events, &candle, &mut result.groups);
                }
            }
        }
        Ok(result)
    }

    /// Shared position math over the ledger, omitting the named orders' fills.
    /// Also returns the last retained event.
    fn replay<'e>(
        &self,
        coin: usize,
        side: usize,
        events: &[&'e Execution],
        without: &BTreeSet<&str>,
    ) -> Option<(Position, Option<&'e Execution>)> {
        let step = self.qty_steps[coin];
        let sign = if side == LONG { 1.0 } else { -1.0 };
        let mut position = self.opening[side][coin];
        let mut last = None;
        for event in events {
            if event.order_id.as_deref().is_some_and(|id| without.contains(id)) {
                continue;
            }
            let qty = from_steps(event.steps, step);
            if qty * sign > 0.0 {
                let (size, price) =
                    calc_new_psize_pprice(position.size, position.price, qty, event.price, step);
                position = Position { size, price };
            } else {
                let size = round_(position.size + qty, step);
                if size * sign < 0.0 {
                    return None;
                }
                position.size = size;
                if size == 0.0 {
                    position = Position::default();
                }
            }
            last = Some(*event);
        }
        Some((position, last))
    }

    #[allow(clippy::too_many_arguments)]
    fn group(
        &self,
        k: usize,
        coin: usize,
        side: usize,
        is_close: bool,
        held: Position,
        events: &[&Execution],
        candle: &impl Fn(usize, usize) -> Option<(f64, f64, f64)>,
        groups: &mut Vec<orchestrator::PartialFillGroup>,
    ) {
        let sign: i64 = if side == LONG { 1 } else { -1 };
        let step = self.qty_steps[coin];
        let first_fill = |id: &str| {
            events.iter().position(|e| e.order_id.as_deref() == Some(id))
        };
        let mut members: Vec<&VenueOrder> = self.orders.iter()
            .filter(|o| {
                o.role() == (coin, side, is_close)
                    && o.standing()
                    && o.terms.execution_type == orchestrator::ExecutionType::Limit
                    && 0 < o.executed
                    && o.executed < o.original
                    && !is_protective(o.terms.order.order_type)
            })
            .collect();
        let candidates: BTreeSet<&str> = members.iter().map(|o| o.id.as_str()).collect();

        // A flat position, or an increase outside the group after a partial
        // reduction, starts a new context. Later fragments cannot revive it.
        let mut size = to_steps(self.opening[side][coin].size, step);
        for (i, event) in events.iter().enumerate() {
            size += event.steps;
            let member = event.order_id.as_deref().is_some_and(|id| candidates.contains(id));
            let independent_increase = is_close && event.steps * sign > 0 && !member;
            if size == 0 || independent_increase {
                members.retain(|o| first_fill(&o.id).is_some_and(|first| first > i));
            }
        }
        if members.is_empty() {
            return;
        }
        let ids: BTreeSet<&str> = members.iter().map(|o| o.id.as_str()).collect();
        let Some((position_before, anchor)) = self.replay(coin, side, events, &ids) else {
            return;
        };
        if is_close && position_before.size == 0.0 {
            return;
        }
        let mut trailing_before = TrailingPriceBundle::default();
        if position_before.size != 0.0 {
            for bar in anchor.map_or(0, |e| e.bar) + 1..=k {
                if let Some((high, low, close)) = candle(coin, bar) {
                    update_trailing_bundle_with_candle(&mut trailing_before, high, low, close);
                }
            }
        }
        let last_increase_before_ms = events.iter().rev()
            .find(|e| {
                e.steps * sign > 0
                    && !e.order_id.as_deref().is_some_and(|id| ids.contains(id))
            })
            .map(|e| e.timestamp_ms)
            .or(self.opening_increase_ms[side][coin]);
        members.sort_by(|a, b| (a.created_ms, &a.id).cmp(&(b.created_ms, &b.id)));
        let orders = members.iter()
            .map(|o| {
                let (qty, cost) = events.iter()
                    .filter(|e| e.order_id.as_deref() == Some(o.id.as_str()))
                    .fold((0.0, 0.0), |(q, c), e| {
                        let qty = e.steps.abs() as f64;
                        (q + qty, c + qty * e.price)
                    });
                orchestrator::PartialFillOrder {
                    order_ref: o.id.clone(),
                    order_type: o.terms.order.order_type,
                    price: o.terms.order.price,
                    original_qty: from_steps(o.original, step),
                    filled_qty: from_steps(o.executed, step),
                    remaining_qty: from_steps(o.leaves(), step),
                    fill_price: Some(cost / qty),
                    created_ms: Some(o.created_ms),
                    last_fill_ms: events.iter().rev()
                        .find(|e| e.order_id.as_deref() == Some(o.id.as_str()))
                        .map(|e| e.timestamp_ms),
                }
            })
            .collect();
        let group = orchestrator::PartialFillGroup {
            price_precision: None,
            symbol_idx: coin,
            pside: pside(side),
            position_before,
            trailing_before,
            last_increase_before_ms,
            orders,
        };
        if group.basis_matches(held, self.price_steps[coin]) {
            groups.push(group);
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum Pick {
    Id(String),
    /// The sole standing order of this type.
    Only(OrderType),
    /// The first standing order of this type in the latest ideal batch.
    First(OrderType),
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Amount {
    Steps(i64),
    /// Share of the original quantity, rounded down to at least one step.
    Percent(i64),
    Leaves,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LateSurface {
    Orders,
    Fills,
}

#[derive(Debug, Clone)]
pub(super) struct Decision {
    pub bar: usize,
    pub groups: Vec<orchestrator::PartialFillGroup>,
    pub desired: Vec<orchestrator::ExecutableOrder>,
    pub canceled: Vec<String>,
    pub created: Vec<String>,
}

impl Decision {
    pub fn writes(&self) -> usize {
        self.canceled.len() + self.created.len()
    }
}

#[derive(Debug)]
pub(super) struct Venue {
    pub facts: Facts,
    /// Explicit intrabar execution order. A candle alone never supplies it.
    pub script: BTreeMap<usize, Vec<(Pick, Amount)>>,
    /// Fill every eligible order completely, as the ordinary engine does.
    pub mirror_ordinary: bool,
    /// Hide next-candle expansion hints and always price the full ladder.
    pub full_ladder: bool,
    /// Cancellations requested on this bar resolve this many bars later.
    pub slow_cancels: BTreeMap<usize, usize>,
    /// On this bar, one surface has not yet reported the bar's executions.
    pub late_surface: BTreeMap<usize, LateSurface>,
    /// From this bar on, apply this entry cooldown in minutes.
    pub cooldown_from: Option<(usize, f64)>,
    pub decisions: Vec<Decision>,
    next_id: u64,
}

impl Venue {
    pub fn order(&self, id: &str) -> &VenueOrder {
        self.facts.orders.iter().find(|o| o.id == id).expect("known order")
    }

    fn pick(&self, pick: &Pick) -> Result<usize, String> {
        let mut matches: Vec<usize> = self.facts.orders.iter().enumerate()
            .filter(|(_, o)| o.standing() && match pick {
                Pick::Id(id) => o.id == *id,
                Pick::Only(kind) | Pick::First(kind) => o.terms.order.order_type == *kind,
            })
            .map(|(i, _)| i)
            .collect();
        if matches!(pick, Pick::First(_)) {
            matches.sort_by_key(|&i| self.facts.orders[i].rank);
            matches.truncate(1);
        }
        match matches[..] {
            [only] => Ok(only),
            _ => Err(format!(
                "script wants one {pick:?}, book has {:?}",
                self.facts.orders.iter().filter(|o| o.standing())
                    .map(|o| (&o.id, &o.terms.order, o.leaves())).collect::<Vec<_>>()
            )),
        }
    }

    fn observed(&self, k: usize) -> Facts {
        let mut facts = self.facts.clone();
        match self.late_surface.get(&k) {
            Some(LateSurface::Fills) => facts.executions.retain(|e| e.bar != k),
            Some(LateSurface::Orders) => {
                for e in self.facts.executions.iter().filter(|e| e.bar == k) {
                    if let Some(order) = facts.orders.iter_mut()
                        .find(|o| Some(o.id.as_str()) == e.order_id.as_deref())
                    {
                        order.executed -= e.steps.abs();
                        if order.status == Status::Filled {
                            order.status = Status::Working;
                        }
                    }
                }
            }
            None => {}
        }
        facts
    }

    /// Match one complete ideal batch against standing leaves. Returns whether a
    /// partial was released, which ends its context and requires a fresh decision.
    pub(super) fn reconcile(
        &mut self,
        k: usize,
        now_ms: u64,
        desired: &[(orchestrator::ExecutableOrder, BacktestOrder)],
        unsettled: &BTreeSet<SideKey>,
        position: impl Fn(usize, usize) -> Position,
    ) -> Result<(Vec<String>, Vec<String>, bool), String> {
        let key = |o: &orchestrator::ExecutableOrder| (o.symbol_idx, o.pside.to_pside_int());
        // Validate and bind before changing anything.
        let mut claims: Vec<Option<usize>> = vec![None; desired.len()];
        let mut claimed = BTreeSet::new();
        for (i, (row, _)) in desired.iter().enumerate() {
            let Some(id) = &row.keep_order_ref else { continue };
            let step = self.facts.qty_steps[row.symbol_idx];
            let found = self.facts.orders.iter().position(|o| {
                o.id == *id
                    && o.standing()
                    && o.role() == (key(row).0, key(row).1,
                        orchestrator::is_close_order_type(row.order_type))
                    && o.terms.order.price == row.price
                    && o.leaves() == to_steps(row.qty.abs(), step)
                    && o.terms.order.qty.signum() == row.qty.signum()
                    && row.execution_type == orchestrator::ExecutionType::Limit
            });
            let found = found.ok_or_else(|| format!("keep row has no exact order: {row:?}"))?;
            if !claimed.insert(found) {
                return Err(format!("two rows claim order {id}"));
            }
            claims[i] = Some(found);
        }
        for same_type in [true, false] {
            for (i, (row, _)) in desired.iter().enumerate() {
                if claims[i].is_some() || row.execution_type != orchestrator::ExecutionType::Limit {
                    continue;
                }
                let step = self.facts.qty_steps[row.symbol_idx];
                let found = self.facts.orders.iter().enumerate().position(|(j, o)| {
                    !claimed.contains(&j)
                        && o.standing()
                        && o.terms.execution_type == row.execution_type
                        && o.role() == (key(row).0, key(row).1,
                            orchestrator::is_close_order_type(row.order_type))
                        && if same_type {
                            o.terms.order.order_type == row.order_type
                        } else {
                            is_protective(o.terms.order.order_type) == is_protective(row.order_type)
                        }
                        && (o.terms.order.price - row.price).abs() <= row.price * 1e-12
                        && o.leaves() == to_steps(row.qty.abs(), step)
                });
                if let Some(found) = found {
                    claimed.insert(found);
                    claims[i] = Some(found);
                }
            }
        }

        let mut canceled = Vec::new();
        let mut released = BTreeSet::new();
        let delay = self.slow_cancels.get(&k).copied();
        for (j, order) in self.facts.orders.iter_mut().enumerate() {
            if order.status != Status::Working
                || claimed.contains(&j)
                || unsettled.contains(&(order.coin, order.side))
            {
                continue;
            }
            canceled.push(order.id.clone());
            order.status = match delay {
                Some(bars) => Status::Canceling { resolved_at: k + bars },
                None => Status::Canceled,
            };
            if order.executed > 0 && delay.is_none() {
                released.insert(order.role());
            }
        }
        // New risk waits for every cancellation that could still execute.
        let unresolved: BTreeSet<_> = self.facts.orders.iter()
            .filter(|o| matches!(o.status, Status::Canceling { .. }))
            .map(VenueOrder::role)
            .collect();

        let mut created = Vec::new();
        for (i, (row, terms)) in desired.iter().enumerate() {
            if let Some(found) = claims[i] {
                self.facts.orders[found].rank = i;
                continue;
            }
            let (coin, side) = key(row);
            let role = (coin, side, orchestrator::is_close_order_type(row.order_type));
            if unsettled.contains(&(coin, side))
                || released.contains(&role)
                || unresolved.contains(&role)
            {
                continue;
            }
            if matches!(
                row.order_type,
                OrderType::EntryInitialNormalLong | OrderType::EntryInitialNormalShort
            ) && position(coin, side).size != 0.0
            {
                return Err(format!("new initial entry on a held side: {row:?}"));
            }
            self.next_id += 1;
            let id = format!("order-{:04}", self.next_id);
            created.push(id.clone());
            self.facts.orders.push(VenueOrder {
                id,
                coin,
                side,
                terms: terms.clone(),
                original: to_steps(row.qty.abs(), self.facts.qty_steps[coin]),
                executed: 0,
                status: Status::Working,
                created_ms: now_ms,
                rank: i,
            });
        }

        // Count every physical reduction once, including unresolved cancellations.
        for side in [LONG, SHORT] {
            for coin in 0..self.facts.qty_steps.len() {
                if unsettled.contains(&(coin, side)) {
                    continue;
                }
                let working: i64 = self.facts.orders.iter()
                    .filter(|o| o.role() == (coin, side, true))
                    .map(VenueOrder::leaves)
                    .sum();
                let held = to_steps(position(coin, side).size.abs(), self.facts.qty_steps[coin]);
                if working > held {
                    return Err(format!("closes for {working} steps exceed held {held}"));
                }
            }
        }
        Ok((canceled, created, !released.is_empty()))
    }
}

impl<const ORGANILLO: bool> BacktestEngine<'_, ORGANILLO> {
    /// Start scripted execution from the engine's current positions.
    pub(super) fn enable_scripted_execution(&mut self, full_ladder: bool) -> &mut Venue {
        assert!(!ORGANILLO, "scripted execution does not support rotating eligibility");
        self.scripted.insert(Box::new(Venue {
            facts: Facts {
                orders: Vec::new(),
                executions: Vec::new(),
                opening: [self.positions.long.clone(), self.positions.short.clone()],
                opening_increase_ms: [
                    self.last_increase_fill_timestamp_long.clone(),
                    self.last_increase_fill_timestamp_short.clone(),
                ],
                qty_steps: self.exchange_params_list.iter().map(|e| e.qty_step).collect(),
                price_steps: self.exchange_params_list.iter().map(|e| e.price_step).collect(),
            },
            script: BTreeMap::new(),
            mirror_ordinary: false,
            full_ladder,
            slow_cancels: BTreeMap::new(),
            late_surface: BTreeMap::new(),
            cooldown_from: None,
            decisions: Vec::new(),
            next_id: 0,
        }))
    }

    pub(super) fn venue(&self) -> &Venue {
        self.scripted.as_deref().expect("scripted execution enabled")
    }

    fn actual_position(&self, coin: usize, side: usize) -> Position {
        if side == LONG { self.positions.long[coin] } else { self.positions.short[coin] }
    }

    pub(super) fn reconstruct_partials(
        &self,
        facts: &Facts,
        k: usize,
    ) -> Result<Reconstruction, String> {
        facts.reconstruct(
            k,
            |coin, side| self.actual_position(coin, side),
            |coin, bar| {
                self.coin_is_valid_at(coin, bar).then(|| (
                    self.hlcvs_value(bar, coin, HIGH),
                    self.hlcvs_value(bar, coin, LOW),
                    self.hlcvs_value(bar, coin, CLOSE),
                ))
            },
        )
    }

    pub(super) fn scripted_fills(&mut self, k: usize) -> Result<(), String> {
        let mut venue = self.scripted.take().expect("scripted execution enabled");
        let result = self.scripted_fills_inner(k, &mut venue);
        self.scripted = Some(venue);
        result
    }

    fn scripted_fills_inner(&mut self, k: usize, venue: &mut Venue) -> Result<(), String> {
        if venue.mirror_ordinary {
            let mut eligible: Vec<(usize, OrderFillExecution)> = venue.facts.orders.iter()
                .enumerate()
                .filter(|(_, o)| o.standing())
                .filter_map(|(i, o)| {
                    self.order_fill_execution(k, o.coin, &o.terms).map(|exec| (i, exec))
                })
                .collect();
            eligible.sort_by_key(|(i, _)| {
                let o = &venue.facts.orders[*i];
                (o.side, o.coin, !o.is_close(), o.rank)
            });
            for (index, exec) in eligible {
                let leaves = venue.facts.orders[index].leaves();
                self.scripted_execution(k, venue, index, leaves, exec)?;
            }
            return Ok(());
        }
        for (pick, amount) in venue.script.remove(&k).unwrap_or_default() {
            let index = venue.pick(&pick)?;
            let order = &venue.facts.orders[index];
            let steps = match amount {
                Amount::Steps(steps) => steps,
                Amount::Percent(percent) => (order.original * percent / 100).max(1),
                Amount::Leaves => order.leaves(),
            };
            if steps < 1 || steps > order.leaves() {
                return Err(format!("{} cannot execute {steps} of {}", order.id, order.leaves()));
            }
            let exec = self.order_fill_execution(k, order.coin, &order.terms)
                .ok_or_else(|| format!("bar {k} does not reach {:?}", order.terms.order))?;
            self.scripted_execution(k, venue, index, steps, exec)?;
        }
        Ok(())
    }

    /// Account for one execution exactly once through the ordinary functions.
    fn scripted_execution(
        &mut self,
        k: usize,
        venue: &mut Venue,
        index: usize,
        steps: i64,
        exec: OrderFillExecution,
    ) -> Result<(), String> {
        let order = &mut venue.facts.orders[index];
        let (coin, side, is_close) = order.role();
        let step = venue.facts.qty_steps[coin];
        let sign = order.terms.order.qty.signum();
        let held = to_steps(self.actual_position(coin, side).size.abs(), step);
        if is_close && steps > held {
            return Err(format!("{} would reduce {steps} of {held}", order.id));
        }
        let fill = Order {
            qty: if steps == order.original {
                order.terms.order.qty
            } else {
                sign * from_steps(steps, step)
            },
            ..order.terms.order
        };
        order.executed += steps;
        if order.executed == order.original {
            order.status = Status::Filled;
        } else if order.terms.execution_type == orchestrator::ExecutionType::Market {
            order.status = Status::Canceled;
        }
        let order_id = order.id.clone();
        let timestamp_ms = self.fill_timestamp_ms(k, exec)?;
        match (side, is_close) {
            (LONG, true) => self.process_close_fill_long(k, coin, &fill, exec)?,
            (LONG, false) => self.process_entry_fill_long(k, coin, &fill, exec)?,
            (_, true) => self.process_close_fill_short(k, coin, &fill, exec)?,
            (_, false) => self.process_entry_fill_short(k, coin, &fill, exec)?,
        }
        let (filled, increase) = if side == LONG {
            (&mut self.did_fill_long[coin], &mut self.last_increase_fill_timestamp_long[coin])
        } else {
            (&mut self.did_fill_short[coin], &mut self.last_increase_fill_timestamp_short[coin])
        };
        *filled = true;
        if !is_close {
            *increase = Some(timestamp_ms);
        }
        let sequence = venue.facts.executions.len() as u64;
        venue.facts.executions.push(Execution {
            id: format!("fill-{sequence:04}"),
            sequence,
            order_id: Some(order_id),
            coin,
            side,
            steps: steps * sign as i64,
            price: exec.price,
            bar: k,
            timestamp_ms,
            liquidity: exec.liquidity,
        });
        Ok(())
    }

    pub(super) fn scripted_decision(&mut self, k: usize) -> Result<(), String> {
        let mut venue = self.scripted.take().expect("scripted execution enabled");
        let result = self.scripted_decision_inner(k, &mut venue);
        self.scripted = Some(venue);
        result
    }

    fn scripted_decision_inner(&mut self, k: usize, venue: &mut Venue) -> Result<(), String> {
        for order in &mut venue.facts.orders {
            if matches!(order.status, Status::Canceling { resolved_at } if resolved_at <= k) {
                order.status = Status::Canceled;
            }
        }
        let hysteresis = self.forager_hysteresis_state_from_open_orders();
        let now_ms = self.first_timestamp_ms + (k as u64) * self.interval_ms;
        // Each repeat follows a confirmed cancellation of a partial, so it ends.
        loop {
            let context = self.reconstruct_partials(&venue.observed(k), k)?;
            let mut input = self.get_orchestrator_input_cached(k, None, Some(hysteresis.clone()));
            let groups = context.groups.clone();
            input.partial_fills = context.groups;
            if venue.full_ladder {
                input.symbols.iter_mut().for_each(|s| s.next_candle = None);
            }
            if let Some((_, minutes)) = venue.cooldown_from.filter(|(bar, _)| k >= *bar) {
                for symbol in &mut input.symbols {
                    symbol.long.bot_params.risk_entry_cooldown_minutes = minutes;
                    symbol.short.bot_params.risk_entry_cooldown_minutes = minutes;
                }
            }
            let res = self.compute_ideal_orders(k, &input)?;
            self.orchestrator_input_cache = Some(input);
            let desired: Vec<_> = res.orders.into_iter()
                .map(|o| { let terms = self.backtest_order(&o); (o, terms) })
                .collect();
            let (canceled, created, replan) = venue.reconcile(
                k,
                now_ms,
                &desired,
                &context.unsettled,
                |coin, side| self.actual_position(coin, side),
            )?;
            venue.decisions.push(Decision {
                bar: k,
                groups,
                desired: desired.into_iter().map(|(o, _)| o).collect(),
                canceled,
                created,
            });
            if !replan {
                break;
            }
        }
        // Standing leaves remain the incumbents seen by the next Forager decision.
        self.open_orders.clear_all();
        for order in venue.facts.orders.iter().filter(|o| o.standing()) {
            let mut resting = order.terms.clone();
            resting.order.qty = resting.order.qty.signum()
                * from_steps(order.leaves(), venue.facts.qty_steps[order.coin]);
            let bundle = if order.side == LONG {
                &mut self.open_orders.long[order.coin]
            } else {
                &mut self.open_orders.short[order.coin]
            };
            if order.is_close() {
                bundle.closes.push(resting);
            } else {
                bundle.entries.push(resting);
            }
        }
        Ok(())
    }

    /// A delisting settles the position outside any order and ends every order.
    pub(super) fn scripted_forced_close(&mut self, k: usize, coin: usize, long: f64, short: f64) {
        let Some(mut venue) = self.scripted.take() else { return };
        for order in venue.facts.orders.iter_mut().filter(|o| o.coin == coin && o.standing()) {
            order.status = Status::Canceled;
        }
        for (side, size) in [(LONG, long), (SHORT, short)] {
            if size == 0.0 || self.actual_position(coin, side).size != 0.0 {
                continue;
            }
            let sequence = venue.facts.executions.len() as u64;
            venue.facts.executions.push(Execution {
                id: format!("fill-{sequence:04}"),
                sequence,
                order_id: None,
                coin,
                side,
                steps: -to_steps(size, venue.facts.qty_steps[coin]),
                price: self.hlcvs_value(k, coin, CLOSE),
                bar: k,
                timestamp_ms: self.first_timestamp_ms + (k as u64 + 1) * self.interval_ms,
                liquidity: "taker",
            });
        }
        self.scripted = Some(venue);
    }
}

#[cfg(test)]
#[path = "backtest_partial_fill_tests.rs"]
mod tests;
