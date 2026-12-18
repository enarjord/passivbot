# Troubleshooting

This page collects common setup and CLI issues that are easy to fix once you know what to check.

## `passivbot` runs the wrong command after reinstalling or switching environments

Symptom:

- `venv/bin/passivbot ...` behaves differently from `passivbot ...`
- `passivbot -h` still shows old help output after reinstalling
- `passivbot` appears to ignore changes from the current checkout

Cause:

- Your shell is resolving a different `passivbot` executable than the one inside the active virtualenv.
- This is common with `pyenv`, multiple virtualenvs, or shells that cache command paths.
- Newer Passivbot builds detect this and either re-exec into the active environment's `passivbot`
  script or fail loudly with an explicit mismatch message.

Check which command is being used:

```bash
type -a passivbot
command -v passivbot
python -c "import sys; print(sys.executable)"
```

Expected result:

- `command -v passivbot` should point to the active venv, for example:

```bash
/path/to/passivbot/venv/bin/passivbot
```

The Python executable should also point to the same virtualenv, for example:

```bash
/path/to/passivbot/venv/bin/python
```

If either command points somewhere else, refresh shell command lookup:

```bash
hash -r
```

If your shell also supports `rehash` (`zsh`, `tcsh`), run that too:

```bash
rehash
```

If that is not enough, reactivate the venv:

```bash
deactivate
source venv/bin/activate
hash -r
```

For shells with `rehash`, run it after reactivating:

```bash
rehash
```

If you use `pyenv`, also refresh its shims:

```bash
pyenv which passivbot
pyenv rehash
```

If you still need to confirm the current checkout is correct, compare:

```bash
venv/bin/passivbot optimize -h | head -40
passivbot optimize -h | head -40
```

If the first command is correct and the second is not, the problem is shell path resolution, not Passivbot itself.

## `passivbot optimize requires the full Passivbot install`

Install the full profile:

```bash
python3 -m pip install -e ".[full]"
```

## `passivbot_rust` missing or stale

Activate the intended venv and reinstall the profile you use:

```bash
source venv/bin/activate
python3 -m pip install -e .
# or: python3 -m pip install -e ".[full]"
# or: python3 -m pip install -e ".[dev]"
```

If an import still loads a stale extension, follow the
[locked rebuild and verification procedure](ai/runbooks/rust_extension.md#rebuild-and-verify)
from the checkout root. It selects the crate, removes shadowing local copies, and verifies the
loaded artifact against the current Rust sources.

## Rust build fails with `feature edition2024 is required`

From the checkout root, check the active Cargo and Rust versions against `rust-toolchain.toml`.
The repository supplies a Cargo lockfile and a pinned toolchain.

```bash
command -v cargo
rustup show active-toolchain
cargo --version
rustc --version
```

If the shell resolves a distro Cargo or another override, switch to the Rustup-managed pinned
toolchain and retry the same install profile.

## `maturin develop` says it could not find a virtualenv or conda environment

Activate the environment first and verify which interpreter it selects.

```bash
source venv/bin/activate
python -m pip --version
python -c "import sys; print(sys.executable)"
```

Both paths should belong to the intended venv. Then follow the
[locked rebuild and verification procedure](ai/runbooks/rust_extension.md#rebuild-and-verify).
If necessary, recreate the venv with Python 3.12 or 3.14 and reinstall.

## Ordinary planning stalls during slow account reads

If `ordinary_accepted_age` keeps growing, check `planning.unavailable` for repeated
`prepared_strategy_inputs_expired` or `prepared_market_inputs_unavailable`. Compare
`cycle.completed` timing `timings_ms.authoritative` with the ten-second quote lifetime.
This measures the account refresh as a whole, including overlapping reads.

With HSL enabled, the bot gives recovery up to one second after protection.
If preparation finishes during the execution delay, the next pass can use it
after protection while the same account snapshot is still fresh. If the account,
quotes or close EMAs expire during calculation, or the candle minute changes,
the bot discards that plan and continues refreshing.

Full preparation can still miss both opportunities. For example, with the default
two-second execution delay, a 3.5-second Forager preparation can finish during
the next account read. If each read takes 12 seconds or longer, quotes can expire
again before use. This pattern can prevent all ordinary plans from being accepted
even while protective passes continue. These timings illustrate one possible
schedule. The exact outcome also depends on quote timing and the candle minute.

A `planning.ordinary_planning_starved` warning with
reason `prepared_inputs_expired` identifies repeated failures. If they persist for
five minutes, the bot reports an error and continues protection and recovery. The
error can repeat every five minutes. Account outages and confirmation waits end
the expiry episode. Check account latency, quote availability and candle refresh
time together. A completed protective cycle alone does not establish that ordinary
orders were updated.

## Bitunix ordinary creates are paused

Look for `[bitunix] ordinary create recovery pending` in the logs or
`unresolved_create_attempt` on a create deferral event. A failed ordinary placement
can keep a durable reservation when the exchange outcome is ambiguous. This includes
error code `710003`, which can also start an entry cooldown for the affected symbol.
While the reservation is pending, all ordinary creates for the account are deferred,
including new closes on other symbols. Cancellations and dedicated Hard Stop Loss
protection still use their normal admission checks.

Keep the journal in `var/bitunix/<user>/create_attempts.sqlite3` and retain the same
account alias and [persistent data directory](container_deployment.md#persistent-live-state)
across restarts. Passivbot reconciles the original client order ID against fresh open
orders or order history and confirms any executed quantity with fills. When a lookup
misses, the reservation stays active and recovery retries. Cooldown expiry and restart
leave durable evidence available for that recovery.

If recovery stays pending, inspect venue orders and fills for the journaled client order
ID and any known venue order ID. Preserve the journal and establish the original order
outcome before authorizing further creates or rolling back to a version that cannot read
the journal. [Recovery details](ai/features/exchanges/bitunix.md#recovery-of-ordinary-creations)
