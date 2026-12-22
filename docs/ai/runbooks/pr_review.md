# Pull Request Review Runbook

Use this for repository-owned semantic review. Read `AGENTS.md`, `../principles.md`,
`../validation.md`, and the subsystem contracts routed by `../README.md`.

Review does not authorize code changes unless the user explicitly asks for implementation.
Follow the authority and network boundaries in `AGENTS.md` while gathering evidence and posting
replies.

## Standard Treatment

When asked for “standard treatment”, apply the [fix preference order](../principles.md#fix-preference-order)
to every PR and proposed fix, including reviewer suggestions. State which option fits and why
higher-ranked options would be unsafe, insufficient or out of scope. Recommend a simpler
solution when it meets the contract. Include this assessment in delegated reviews and in the
coordinator’s conclusion, even when there are no blocking findings.

Check scope, regressions and validation. For PRs, obtain independent reviews from different
models when available, adjudicate findings and verify the final reviewed head and CI before
merge. Keep fixes within the [review loop](#review-loop) limits. Standard treatment alone
does not authorize edits, publication, merge or deployment.

## Review Loop

For a one-time review, make one complete pass. For continuous review, use a durable scheduler that
can resume after restarts and retain only enough compact state to identify the PR and completed
reviews. GitHub and fetched repository refs remain authoritative.

The compact change detector includes PR and draft state, exact base, head, and effective merge-base
identities, and digests of CI and review/comment metadata. Scope completed-review records by
reviewer and those identities, preserving the decision. Do not persist credentials, full comments,
diffs, test output, or exchange data.

- Discover the current base and head from live PR metadata. Default-branch loops discover the
  repository's current default branch rather than hardcoding a historical target.
- Review ready PRs when they are new, their head, base, or effective merge base changes, re-review is
  requested, or new evidence invalidates an earlier conclusion. Do not review drafts unless
  requested.
- A review applies to its exact base, head, and effective merge base. Do not duplicate reviews when
  those identities are unchanged, and do not treat CI-only updates as a reason to repeat semantic
  review.
- After interruption or a transient failure, reconcile live PR metadata and continue with bounded
  retry rather than relying on stale state.

For authorized automated fixes, count one round per fix and completed re-review, regardless of
reviewer count. A round is unsuccessful if any blocking finding remains, including a new one.
Keep the count and last counted revision with the PR across restarts and head changes. Reconcile
with completed reviews before resuming so retries do not count twice. After three unsuccessful
rounds, stop automatic edits and ask the maintainer to choose redesign, adjudication or closure.
Revisit ownership earlier if fixes accumulate around the same failure. Leave unresolved findings
visible. Passive monitoring, CI refreshes and human pushes do not count as rounds.

## Multi-Agent Review

When multiple reviewers are requested, give everyone the same scope, authority limits and posting
instructions. Assign different primary questions, combine roles for smaller teams and rotate
assignments across reviews.

1. Give one reviewer only the problem, target SHA and target contracts within those limits.
   Record their expected behavior and simplest design before sharing the PR link, head, diff,
   rationale or other verdicts. If prior context already revealed the proposal, disclose the
   exposure and derive a separate test from the contract. Do not claim a blind assessment.
2. Then give all reviewers the same base, head and merge base. Each reviewer covers the full
   change and reports material findings outside their assignment. Form initial conclusions
   independently, then consider prior findings and objections before sign-off.

| Primary responsibility | Independent question |
|---|---|
| Correctness and regression | Can you reproduce the problem on the target and show what changes on the head, including a control that should stay unchanged? |
| Architecture and simplification | Which component owns the decision? Can deleting code or delegating to that component eliminate the failure across paths? |
| Adversarial and differential testing | Which counterexample would falsify the proposed guarantee? Compare the changed path with its reference on the same inputs. |
| System-wide impact | Which callers, venue rules, operating modes, cache states or recovery paths could change the outcome? |

### Coordinator Synthesis

Even with unanimous approval, verify that the reviews cover the same base, head and merge base.
Reconcile any differences before combining conclusions. Identify shared assumptions, repeated
coverage and untested cases. Independently check the most consequential gap and assess whether
a simpler design preserves the contract. Report the resulting judgment, material dissent and
remaining uncertainty. If a check is blocked, say what remains unverified.
Keep individual verdicts and the coordinator's assessment distinct.

Complete synthesis before publishing formal approvals unless the user requests independent
posting as reviewers finish. In that case, flag outstanding synthesis and report any subsequent
blocker. Respect read-only assignments and refresh refs at sign-off.

## Review

1. Fetch the current base and PR head, compute their effective merge base, and review from a clean
   checkout or worktree.
2. Review the complete target-relative change, its relevant callers and consumers, and any material
   restart or failure behavior.
3. Apply the routed contracts and the checks below. Choose proportionate validation from
   `../validation.md`. Check CI and mergeability, but do not treat CI as a substitute for review.
4. Distinguish defects introduced by the PR from failures already present on the target branch or
   caused by the environment.
5. Report actionable findings first with exact locations, evidence, impact, and a credible fix.
   Avoid style-only findings unless they affect correctness or maintainability.

### Architecture and Behavioral Equivalence

- Each reviewer must identify the decision owner and classify each proposed fix, including
  their own recommendations, using the [fix preference order](../principles.md#fix-preference-order).
  Explain why higher-ranked options do not fit or recommend one that does. Judge simplification
  by the logic or duplication removed across callers. A smaller diff alone proves little.
  Apply the [architectural proposal check](#architectural-proposal-check) to trading-critical changes.
- For an alternate path, name its canonical counterpart and compare the actual checks on both
  paths. State what must agree and which differences the contract permits. Check availability
  as well as output values, including recovery when authoritative data arrives.
- When a gate is relaxed or eligibility expands, list newly admitted inputs. For each unsafe
  case, show which remaining check excludes it. Challenge that check with missing, stale,
  incomplete or incorrect metadata. For example, a candle reader can report no internal gaps
  while the start of a required window is missing. Test the coverage rule for the affected venue.

Even for a clean review, summarize the invariants checked, counterexamples tried, results and
material limits. Require a credible failure path and concrete evidence for blocking findings.
Label speculative risks and optional improvements as advisory. A review need not find a defect.

## Review Feedback Adjudication

Use the standing PR-reply authority and its exceptions in
`AGENTS.md` (Working And Validation). The procedure below governs how to
address review feedback within that authority.

Do not silently treat disputed reviewer feedback as addressed. When an agent disagrees with a
finding:

1. Reply in the original review thread before moving on. State the decision, cite the exact code
   and governing contract, explain the regression or authority violation the recommendation would
   introduce, and identify the preferred contract-preserving alternative when one exists.
2. Explicitly ask the reviewer to reconsider or provide counter-evidence. A private agent note or
   local classification is not a substitute for this visible exchange.
3. Leave the thread unresolved while the reviewer has an opportunity to respond. Do not resolve it
   in the same action as the disagreement reply.
4. Re-evaluate new evidence rather than repeating the prior conclusion. Resolve only after the
   reviewer acknowledges the rationale, a new exact-head review explicitly clears the dispute, or
   the user makes the final adjudication after the reviewer was asked to reconsider.

If a public reply is not permitted under the canonical authority, draft the same evidence-backed
reply and ask for authorization before posting instead of silently rejecting the finding.
Continuous-review state may record that adjudication is pending, but it must not record the thread
as addressed.

## Architectural Proposal Check

Before recommending a trading-critical fix or fallback:

1. Name the current authority for the decision: Rust intent, exchange truth, canonical input
   readiness, reconciliation, or execution policy.
2. Distinguish a valid empty decision from malformed producer output and unavailable input.
3. Reject proposals that preserve, synthesize, or reinterpret strategy intent outside Rust.
4. Check restart reproducibility and live/backtest parity under realistic live data delay, including
   whether selection would favor whichever symbols refreshed first.
5. Fix a hypothetical producer defect at its producer boundary. Do not add consumer-side trading
   policy without evidence of the failure and an explicit contract authorizing that policy.
6. Distinguish bounded schema/cross-field validation from replaying the trading engine. Do not
   recommend duplicating Rust strategy, sizing, realized-loss, or exposure calculations in Python
   merely to detect a hypothetical internally consistent Rust decision.
7. Apply the [live order liveness assessment](#live-order-liveness) to any change that can
   delay or suppress an exchange action.

### Live Order Liveness

For every new or stricter gate, wait or deferral, including checks suggested during review,
each reviewer must report these tradeoffs even on a clean review. Apply
[Liveness Versus Input Perfection](../error_contract.md#liveness-versus-input-perfection).

- **Affected orders.** Trace direct and indirect effects through planning, reconciliation and
  submission. Which symbols, sides, creates or cancels can stall? Check protection, ordinary
  closes, DCA and initial entries separately. Can one symbol invalidate a shared batch?
- **Worst outcomes.** Compare the worst credible harm from acting on approximate facts with
  the harm from withholding action. What evidence makes waiting safer? Can deleting the gate
  or reusing a bounded, observable fallback preserve the contract?
- **Recovery.** Assume the input never arrives. State the end-to-end delay and what happens
  at expiry. Can retries, new observations or restarts renew the wait? A timeout on each
  request alone does not bound the time without an order.

Keep restrictions local to the affected symbol and order class unless a documented
account-critical surface is missing or a documented gate protects shared account-level safety
or accounting state. Recoverable waits must carry both a finite bound and a defined outcome
on expiry. Documented persistent invalid-state holds and durable write-proof obligations
persist through observable recovery and escalation until trustworthy reconciliation resolves
them. Cite the applicable exception. Incomplete historical data alone does not establish one.
Keep mandatory current facts and atomic Rust validation intact.

## Reviewing an Updated Head

When a new head only incorporates the target branch or resolves a mechanical conflict, prior
semantic approval may be carried forward after a focused delta review only when:

1. The target-relative production, test, configuration, and contract diff is unchanged.
2. Direct inspection confirms that the new commit delta is mechanical and does not change the
   reviewed behavior.
3. The integrated branch is mergeable and required CI is green.
4. The review records the old and new heads, target SHA, inspected delta, validation, and reason the
   prior approval still applies.

Any substantive change to code, tests, configuration, dependencies, contracts, runtime behavior,
or documentation requires a current-head review of the affected result.

## Sign-Off

Re-fetch the exact base and head and recompute the effective merge base immediately before posting.
If any identity changed, review the changed integrated result instead of publishing a stale verdict.

Every completed review records the reviewer identity, exact base, head, and effective merge-base
SHAs, and decision, and ends with:

```text
reviewed by <model/harness name>
```

This marker records completion by that reviewer, not approval. When blocking findings remain,
post them through the appropriate review mechanism, record a changes-requested decision, and do not
approve. Advisory suggestions never prevent approval. When no blocking findings remain, approve
when authorized and available. A requested draft review
remains advisory and uses `COMMENT` unless formal approval of the draft was explicitly requested.
If self-approval is unavailable, a completed-review comment is not a formal GitHub approval.

If semantic review is intended to be an enforced merge gate, use repository protection or a
head-bound check; comments alone are advisory.

Call a PR merge-ready only when the current head has the required review sign-off and required CI is
green. A draft is not merge-ready. After a new push, review the changed result and issue a new
sign-off for that integrated state.
