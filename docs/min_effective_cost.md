# Minimum Effective Cost and Initial Entry Sizing

This note explains how Passivbot checks exchange minimums, computes initial entries, and how to
reason about the minimum account balance required for a given configuration.

## What is “effective min cost”?

Exchanges enforce minimum order notional per symbol. Passivbot maintains an **effective min cost** per
symbol:
- `effective_min_cost = max(exchange_min_cost, min_qty * last_price)`
- It is refreshed with `update_effective_min_cost` (after markets init and periodically).

When deciding if a symbol is tradable, the bot compares the *planned initial entry* against this
effective min cost. If it cannot meet the minimum, the symbol is excluded (leading to
“No long/short symbols are approved due to min effective cost too high…”).

## How is the initial entry computed?

For most perpetuals, `initial_notional ≈ balance * effective_wel * strategy_initial_sizing_fraction`.

With:
- `balance`: current account balance in quote currency (e.g., USDT/USDC).
- `twel = total_wallet_exposure_limit_ratio`: side-level cap; divided by `risk.max_positions` to get per-position WE.
- `we_allowance`: optional headroom multiplier on per-position WEL. This is always bounded to `min(max(0, risk.we_excess_allowance_fraction), max(0, twel / wallet_exposure_limit_ratio - 1))`, capped so a single symbol cannot exceed the side-level TWEL. If `wallet_exposure_limit_ratio` is non-positive/non-finite, Passivbot treats both the allowance and allowed exposure as zero; if `twel` is non-positive/non-finite, Passivbot grants no excess headroom.
- `effective_wel = wallet_exposure_limit_ratio * (1 + we_allowance)`.
- `strategy_initial_sizing_fraction`: fraction of the per-position exposure used for the first
  order. For `bot.portfolio.strategy_kind = "trailing_martingale"`, this is
  `bot.<side>.strategy.trailing_martingale.entry.initial_qty_fraction`; for
  `bot.portfolio.strategy_kind = "ema_anchor"`, this is `bot.<side>.strategy.ema_anchor.base_qty_fraction`.


## Pass/fail check

The bot requires:
```
initial_notional >= effective_min_cost
```
If this fails, the symbol is dropped, unless `filter_by_min_effective_cost` is set to false, in which case the bot will place the initial entry with qty modified to meet exchange's requirements. Note that this can be risky, since initial entry will then be greater than what the bot wants, which might lead to significant discrepancies between backtested and live behavior.

## Estimating required balance

Rearrange the inequality to solve for the minimum balance:

`balance_required ≈ effective_min_cost / (effective_wel * strategy_initial_sizing_fraction)`

Use the highest effective_min_cost among the symbols you want to trade. Example:
- `effective_min_cost = 10 USDT`
- `total_wallet_exposure_limit_ratio = 0.6`, `risk.max_positions = 3` → `wallet_exposure_limit_ratio = 0.2`
- `risk.we_excess_allowance_fraction = 0.5` (effective_wel = 0.2 * (1 + 0.5) = 0.3)
- `strategy_initial_sizing_fraction = 0.015`
→ `balance_required >= 10 / (0.3 * 0.015) ≈ 2,222.22 USDT`

If you run multiple positions concurrently, ensure your balance comfortably exceeds this threshold so
other risk checks (total exposure, risk.max_positions) aren’t immediately binding.

## Practical tips

- To lower the required balance (while preserving filtering):
  - Increase the active strategy initial sizing fraction (if risk allows).
  - Increase `wallet_exposure_limit_ratio` (raises per-position sizing; increases risk).
  - Reduce `risk.max_positions` so fewer symbols compete for balance.
- Avoid disabling `filter_by_min_effective_cost` unless you accept higher initial qty.
- If using very small balances, prioritize symbols with low min cost and lower price levels.

## Where to see/debug

- Logs show the warning when all candidate symbols fail the min-cost check for a side.
- `update_effective_min_cost` runs after market init; you can inspect `effective_min_cost` per symbol
  in the cached state or by instrumenting logs if needed.
