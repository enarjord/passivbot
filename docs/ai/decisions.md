# Active Decision Index

This index records why selected current contracts exist. The linked contract, not this summary, is
normative. Superseded discussion remains in git history and `case_studies/`.

| Decision | Rationale | Current contract |
|---|---|---|
| Rust owns trading behavior | Prevent live/backtest divergence and Python-side strategy patches | `principles.md`, `architecture.md` |
| Rust ideal-order batches validate atomically | A partial or prior-intent fallback makes Python a second strategy authority | `architecture.md`, `error_contract.md`, `case_studies/trading_contract_failures.md` |
| Live readiness uses canonical inputs, not raw arrival | Exchange publication order must not bias forager selection or over-block unaffected actions | `error_contract.md`, `features/candlestick_manager.md`, `case_studies/trading_contract_failures.md` |
| Live liveness outweighs strict input perfection | For leveraged martingale mean-reversion with HSL, blocking order emission via strict completeness gates is more dangerous than acting on slightly imperfect price, quantity, or timing | `principles.md`, `error_contract.md`, `runbooks/pr_review.md` |
| Prefer deletion and simplification | Removing a redundant check or giving one component ownership can eliminate a class of bugs across callers. | [Fix preference order](principles.md#fix-preference-order), [review](runbooks/pr_review.md#architecture-and-behavioral-equivalence) |
| Decisions are restart-reproducible | Local history must not silently change post-restart trading behavior | `principles.md` |
| Exchange fetch methods propagate failures | Caller policy needs complete error context for retry, defer, or restart | `error_contract.md` |
| Bybit closed-PnL uses hybrid pagination | Cursor-only and broad time windows can each lose coverage | `features/exchange_integrations.md`, `features/fill_events_manager.md` |
| Auto-unstuck and the portfolio loss gate share one account-wide realized drawdown and decay span | Each net-realized fill updates the shared memory once. Unstuck scales its allowance by the applicable TWEL. The gate applies its cap directly at account scale | `features/strategy_runtime.md`, `../v9_risk_model.md` |
| Canonical strategy schema does not silently accept removed legacy fields | Development-branch aliases hide migration errors and split behavior | `features/strategy_runtime.md` |

Add an entry only when the rationale materially prevents a likely future reversal. Do not duplicate
ordinary feature documentation here.
