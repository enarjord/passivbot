# Validation And Review Matrix

Validation is proportional to the contract changed, not to the number of edited lines. Record the
commands run, outcomes, environmental limitations, and any intentionally untested surface.

## Minimum Matrix

| Change class | Minimum validation |
|---|---|
| Documentation only | Link/path/router checks; verify technical claims against current code/tests |
| Python orchestration | Focused pytest for changed callers and failure paths; compile/lint if configured |
| Rust strategy/order/risk | Focused Rust tests, extension rebuild/verification, Python parity tests, bounded real backtest when behaviorally relevant |
| Exchange adapter | Offline fixtures and request-construction tests; documented exchange contract review; no authenticated calls without approval |
| Config/schema | Loader/default/roundtrip tests, parity across every canonical default-producing surface, affected example configs, CLI parse or bounded smoke |
| Candles/data preparation | Gap/coverage/integrity tests and a bounded local-cache or CLI smoke when performance/integration changes |
| Fill/PnL/risk readiness | Coverage, degraded/unavailable, recovery, and restart/parity tests |
| Logging/monitor/events | Routing, boundedness, redaction, sink-failure isolation, event-registry parity, fake-live when useful |
| Backtest/optimizer | Focused tests plus a bounded real CLI integration smoke |

Run broader suites when the affected dependency surface justifies them. Bare `pytest` is neither a
universal minimum nor a substitute for a contract-specific smoke.

## Rust Extension Validation

Rust-backed Python tests must use the current compiled source, not a stub or stale shadowing module.
Follow `runbooks/rust_extension.md` to rebuild, identify the loaded ABI3/package artifact, verify its
source fingerprint, and distinguish stub-compatible tests from tests requiring the real extension.

## Exchange And Network Tiers

These tiers are canonical; other documents link here.

1. **Offline deterministic:** unit tests, fixtures, cached data, Rust backtests without downloads,
   and `src/tools/run_fake_live.py` using the local `fake` exchange. Safe by default.
2. **Public unauthenticated network:** public candles, market metadata, and explicitly
   unauthenticated probes. State that network access will occur; observe rate limits.
3. **Authenticated read-only:** balances, positions, open orders, private fills, account modes, and
   any endpoint requiring keys. Requires explicit user approval.
4. **Authenticated mutating:** bot startup, order create/cancel, leverage/margin/position-mode setup,
   deployment, or remote process control. Requires explicit user approval and a clear target.

Testnet, demo, sandbox, and paper-trading labels do not lower the authority tier if credentials or
account mutations are involved.

## Review Method

- Review the complete change against its current merge base and record base/head SHAs.
- Trace changed behavior through direct callers and consumers.
- For telemetry or log changes, apply the
  [event-stream-first review gate](logging_policy.md#event-stream-first).
- Distinguish regressions introduced by the change from failures reproduced on the target branch.
- Prefer findings about correctness, trading safety, security, operations, and maintainability over
  style-only commentary.
- Include exact locations, evidence and impact. Apply the [fix preference order](principles.md#fix-preference-order)
  to proposed fixes, including your own. For live gates, report the
  [liveness assessment](runbooks/pr_review.md#live-order-liveness) even on a clean review.

## Documentation Classes

- Canonical contracts state current normative behavior.
- Feature contracts add subsystem-specific invariants, failure semantics, validation, and code maps.
- Runbooks describe procedures and may contain commands.
- Generated references mirror code-owned registries.
- Case studies and plans explain history or in-progress work; they do not override current
  contracts. A contract may link an active plan for unfinished work. When the work lands, move its
  durable rules into the contract and delete the plan or mark it historical.

Keep canonical documents timeless, compact, and free of progress ledgers. Put each durable rule in
one canonical location and link to it elsewhere. Feature contracts end with `Validation` and
`Key Code`; add new sections before them.

## Documentation Checks

Run documentation checks with:

```bash
PYTHONPATH=src python src/tools/check_ai_docs.py
PYTHONPATH=src python src/tools/generate_live_event_registry.py --check
PYTHONPATH=src python src/tools/generate_config_field_reference.py --check
PYTHONPATH=src python src/tools/generate_metric_reference.py --check
PYTHONPATH=src python src/tools/config_schema.py --check
pytest tests/test_ai_docs.py tests/test_live_event_registry_docs.py
pytest tests/test_config_field_registry.py
pytest tests/test_config_json_schema.py tests/test_metric_definitions.py
```

The mandatory-context ceiling is 1,500 words and is warning-only. Missing routed files and stale
generated registries remain test failures.
