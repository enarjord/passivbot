# Releases and development versions

The latest tagged v8 release is **[v8.2.1](https://github.com/enarjord/passivbot/releases/tag/v8.2.1)**,
dated 2026-12-05. See the [v8.2.1 release notes](release_notes_v8.2.1.md) before upgrading.

A normal `git clone` or a pull on `master` follows the default development branch. Read
[Unreleased in the development changelog](https://github.com/enarjord/passivbot/blob/master/CHANGELOG.md#unreleased)
for changes beyond its latest tag. Select a tag to install a fixed revision.

| Version surface | Meaning |
|---|---|
| Release tag, such as `v8.2.1` | A fixed published revision with release notes |
| Package version (`passivbot --version`) | The package's declared version; record the Git commit too when using `master` |
| `config_version` | Config schema compatibility, independent of the package/release number |

The v8.2.1 release uses config schema **v8.6.0** (unchanged from v8.2.0). Supported schemas v8.0.0 through v8.5.0 migrate on
load subject to the compatibility requirements below. The literal schema value `"v8.2.0"` is an
older schema and identifies a different config format. Use examples from the installed revision
and keep an original config for rollback. See [Config Workflow](config_workflow.md).

## v8.2.0 upgrade compatibility

**This final v8 feature release has incompatible HSL and wallet-exposure changes despite the
minor package version.** Convert older enabled HSL configs with `passivbot tool migrate-hsl`,
re-backtest, and reevaluate saved HSL optimizer fitness. Config loading rejects
`we_excess_allowance_mode: "legacy_raw"`. Remove that setting, review the new allowance bounded
by the side's total wallet exposure limit, and re-backtest. Follow the
[upgrade checklist](release_notes_v8.2.0.md#upgrade-checklist).

## Choose an installation revision

A fresh clone defaults to `master`. To install the tagged release instead, select it before
installing dependencies:

```bash
git clone https://github.com/enarjord/passivbot.git
cd passivbot
git switch --detach v8.2.1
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

- [v8.2.1 — 2026-12-05](release_notes_v8.2.1.md)
- [v8.2.0 — 2026-11-29](release_notes_v8.2.0.md)
- [v8.1.0 — 2026-08-10](release_notes_v8.1.0.md)
- [v8.0.0 — 2026-07-14](release_notes_v8.0.0.md), including the v7 upgrade boundary
- [Complete v8 changelog](https://github.com/enarjord/passivbot/blob/v8.2.1/CHANGELOG.md)
- [Earlier post-v8.1.0 implementation ledger](development_history_since_v8.1.0.md)

Contributors should add net user-facing changes under `Unreleased`, combining superseded entries
for the same feature. Leave tagged sections faithful to their release. Version bumps, release
validation, tagging, and publication follow the [release runbook](ai/runbooks/release.md).
