# Branch Runbook

`master` is the default branch and the single active release line for v9.0.0 and later.
The final v8 tag is [`v8.2.0`](../../releases.md#v8-rollback-reference). Use the documentation,
config schema, and environment from that tag when investigating released v8 behavior.

## Choosing A Base

- Use the base the task names. For existing PRs, confirm the base in the PR metadata.
- Target `master` by default for features, fixes, refactors, and documentation.
- Refresh the target before review and record the exact base and head SHAs.

Follow the [release runbook](release.md) for release preparation and publication.
