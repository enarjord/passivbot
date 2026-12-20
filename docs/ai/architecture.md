# Passivbot Architecture

## Ownership Boundary

```text
Python (src/)                              Rust (passivbot-rust/src/)
├── live orchestration and exchange I/O ─►├── strategy and order calculation
├── config and data preparation          ├── risk and unstuck behavior
├── reconciliation and execution gating  ├── backtest simulation
└── backtest/optimizer coordination      └── behavioral analysis metrics
```

Rust owns trading behavior. Python may determine whether a proposed action is currently executable
from contract-valid exchange state, but must not reimplement strategy intent.

## Core Python Components

| Component | Responsibility |
|---|---|
| `src/passivbot.py` and `src/live/` | Live orchestration, state refresh, reconciliation, gating, execution |
| `src/backtest.py` | Historical-run coordination |
| `src/optimize.py` | Optimizer coordination |
| `src/candlestick_manager.py` | OHLCV fetch, cache, continuity, and projections |
| `src/fill_events_manager.py` | Fill/PnL ingestion and coverage |
| `src/exchanges/` | Exchange adapters and payload normalization |
| `src/config/` | Canonical config loading and access |

## Live Data Flow

Live strategy and shared policy projection into native input dictionaries live in
`src/live/planner_inputs.py`. Exchange parameters, market evidence, and execution
admission retain their respective owners.

1. Refresh account and relevant market state.
2. Build canonical strategy and risk inputs.
3. Ask Rust for ideal orders.
4. Validate the complete Rust result as one current-intent batch.
5. Reconcile ideal orders with exchange orders.
6. Evaluate concrete create/cancel actions against readiness and safety gates.
7. Submit only approved actions.
8. Confirm or classify ambiguous exchange outcomes before retrying.

Only a complete, valid Rust batch enters reconciliation. An absent ideal authorizes cancellation
only within such a batch. Malformed output is fatal before reconciliation; prior ideals and actual
exchange orders are not fallback strategy intent. Stopping before exchange actions may leave an
existing order physically resting, but does not authorize the live bot to manage it as current
Rust intent.

Reconciliation owns equivalence decisions such as `satisfied_existing`. Gatekeeper decisions are
structured (`approved`, `deferred`, `rejected`, or `satisfied_existing`) and include stable reason
codes plus required/missing surfaces. The executor submits approved requests; it does not invent
strategy policy.

`graceful_stop` blocks new initial entries once flat, but does not disable management of an existing
position, including configured DCA and closes.

Ordinary preparation can bind current account facts after strategy acquisition when position facts, the prepared universe, mode overrides, trailing anchors and the strategy minute remain compatible. A symbol gaining its first open order during acquisition requires fresh strategy preparation. Consumption and connector admission still validate current account receipts.

## Backtest And Optimize Flows

Backtest loads config and OHLCV, invokes the Rust simulation, and emits results. Optimize generates
candidate configs and evaluates them through the same Rust backtest contract. Differences between
live and backtest runtime inputs require explicit parity tests rather than duplicated assumptions.

The experimental `gpu` optimizer executes the existing GPU replay of Rust-owned
backtest semantics. Python owns canonical preparation, ask/tell evolution, scoring/limits,
Pareto/results and checkpoints. `NativeBacktestService` owns simulation, packing and residency on
NVIDIA CUDA, Apple Metal and supported AMD ROCm runtimes.
No CPU simulation validates native optimizer fitness during a run. Independent parity tools
remain required for changes to backtest behavior, and native evaluation identities prevent
reuse of CPU or screening/validation fitness. See `docs/gpu_backtest_service.md` for current
limitations and the active development contract in `docs/plans/gpu_optimizer_contract.md` for
the acceptance checklist.

Live may annotate a known missing symbol EMA bundle so Rust can scope only consumers that actually
need it. The annotation is not a fallback value: backtest and unannotated inputs stay strict, Rust
still owns the resulting ideal-order set, and reconciliation cancels resting orders absent from
that set.

Python supplies authoritative working-order and execution evidence alongside
the ordinary account snapshot. Rust owns [partial limit decisions](features/strategy_runtime.md#working-limit-remainders).
The reconciler consumes an identity-bound keep once and cannot submit it.

## Exchange-Write Safety

Create/cancel retries must account for ambiguous outcomes: a timeout does not prove that the
exchange rejected the request. Correlation IDs, reconciliation, and authoritative confirmation
should establish the outcome before a retry could duplicate or reverse an exchange action.

Shutdown and task cancellation must not strand partially classified exchange writes. Exact
exchange-specific behavior belongs in `features/exchange_integrations.md` and focused tests.

## Configuration Ownership

Use the narrowest consumer-owned section. Shared strategy and trading policy lives in
`config.bot`, including account-wide controls under `bot.portfolio`, shared directional defaults
under `bot.global`, and side-specific policy under `bot.long` or `bot.short`. Live execution,
exchange I/O, account and process controls live under `config.live`. Simulation-only behavior
lives under `config.backtest` and optimizer-only behavior under `config.optimize`. Resolve
defaults during canonical loading and formatting. Runtime consumers must not reapply them.

The checked-in `schemas/config-v9.schema.json` supports offline schema consumers without a
native build. Regeneration and runtime config preparation use the Rust strategy and metric
registries so their defaults and identifiers share the runtime source of truth.
