# Releases and development versions

The latest tagged release is **[v9.0.0](https://github.com/enarjord/passivbot/releases/tag/v9.0.0)**,
published on 2026-11-29. See the [v9.0.0 release notes](release_notes_v9.0.0.md).

For changes on `master` after that tag, read **Unreleased** in `CHANGELOG.md` at the
revision you intend to install.

| Version surface | Meaning |
|---|---|
| Release tag, such as `v9.0.0` | A fixed published revision with release notes |
| Package version (`passivbot --version`) | The package's declared version; record the Git commit too when using `master` |
| `config_version` | Config schema compatibility, independent of the package/release number |

This revision uses config schema **v9.0.0**. Use the
[v8 migration guide](v8_to_v9_migration.md) to identify supported inputs and prepare a
compatible config before switching to v9. Keep the original config, checkout, and environment
together for rollback. Use examples and documentation from the installed revision.

The v9 risk model is an incompatible behavior change: choose new loss-memory spans,
retune and re-backtest migrated configurations, and discard old optimizer fitness/checkpoints.
See the migration guide for the changes to HSL and auto-unstuck memory.

## v8 rollback reference

[v8.2.1](https://github.com/enarjord/passivbot/releases/tag/v8.2.1) is the final v8 release,
at commit [`b3e2d0dca4147ae37dc38ffa28d271adf0707097`](https://github.com/enarjord/passivbot/tree/b3e2d0dca4147ae37dc38ffa28d271adf0707097).
For your installation, retain the exact v8 revision that ran it and its matching
configuration, native extension, environment, and launch command.

## Choose an installation revision

A fresh clone selects `master`, the released v9 line. For a fixed revision,
select the tag before installing dependencies.

```bash
git clone https://github.com/enarjord/passivbot.git
cd passivbot
git switch --detach v9.0.0
```

Then follow [Installation](installation.md), using the guide and examples at that revision.
A detached release checkout does not advance with `git pull`. To follow development again,
commit or back up local changes, switch to `master`, and follow the update instructions.

Record both the package version and source revision when reporting a problem:

```bash
passivbot --version
git rev-parse HEAD
git status --short
```

Review status output before sharing it; include only relevant public code changes.

## Release history

- [v9.0.0 — 2026-11-29](release_notes_v9.0.0.md)
- [v8.2.1 — 2026-12-05](release_notes_v8.2.1.md)
- [v8.2.0 — 2026-11-29](release_notes_v8.2.0.md)
- [v8.1.0 — 2026-08-10](release_notes_v8.1.0.md)
- [v8.0.0 — 2026-07-14](release_notes_v8.0.0.md), including the v7 upgrade boundary
- [Complete changelog](https://github.com/enarjord/passivbot/blob/master/CHANGELOG.md)
- [Earlier post-v8.1.0 implementation ledger](https://github.com/enarjord/passivbot/blob/0acfeaae6d70dc5527dc1e6ff56cb6e2ace06655/docs/development_history_since_v8.1.0.md)

Contributors should add net user-facing changes under `Unreleased`, combining superseded entries
for the same feature. Leave tagged sections faithful to their release. Version bumps, release
validation, tagging, and publication follow the [release runbook](ai/runbooks/release.md).
