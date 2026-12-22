from pathlib import Path

from tools.check_ai_docs import check_ai_docs


AI_DOCS_DIR = Path(__file__).resolve().parents[1] / "docs" / "ai"


def test_ai_documentation_has_no_structural_errors():
    errors = [issue for issue in check_ai_docs() if issue.level == "error"]
    assert errors == []


def test_pr_review_contract_preserves_scheduler_and_verdict_semantics():
    contract = " ".join(
        (AI_DOCS_DIR / "runbooks" / "pr_review.md").read_text(encoding="utf-8").split()
    )

    required_contracts = [
        "digests of CI and review/comment metadata",
        "exact base, head, and effective merge-base identities",
        "Scope completed-review records by reviewer and those identities",
        "The target-relative production, test, configuration, and contract diff is unchanged",
        "records the old and new heads, target SHA, inspected delta, validation",
        (
            "Re-fetch the exact base and head and recompute the effective merge base immediately "
            "before posting"
        ),
        (
            "Every completed review records the reviewer identity, exact base, head, and effective "
            "merge-base SHAs"
        ),
        "This marker records completion by that reviewer, not approval",
        (
            "A requested draft review remains advisory and uses `COMMENT` unless formal approval "
            "of the draft was explicitly requested"
        ),
        "Distinguish a valid empty decision from malformed producer output and unavailable input",
        "Reject proposals that preserve, synthesize, or reinterpret strategy intent outside Rust",
    ]

    for required_contract in required_contracts:
        assert required_contract in contract


def test_multi_agent_review_routes_and_responsibilities():
    agents = (AI_DOCS_DIR.parents[1] / "AGENTS.md").read_text(encoding="utf-8")
    router = (AI_DOCS_DIR / "README.md").read_text(encoding="utf-8")
    runbook = (AI_DOCS_DIR / "runbooks" / "pr_review.md").read_text(encoding="utf-8")
    assert "(docs/ai/runbooks/pr_review.md) for every PR review" in agents
    assert "(docs/ai/runbooks/pr_review.md#multi-agent-review)" in agents
    assert "multi-agent coordination | `runbooks/pr_review.md`" in router

    section = runbook.partition("## Multi-Agent Review\n")[2].partition("\n## ")[0]
    for responsibility in (
        "Correctness and regression",
        "Architecture and simplification",
        "Adversarial and differential testing",
        "System-wide impact",
    ):
        assert f"| {responsibility} |" in section
    assert "### Coordinator Synthesis" in section
    duties = " ".join(section.split())
    for requirement in (
        "Record their expected behavior and simplest design before sharing the PR link",
        "derive a separate test from the contract",
        "Each reviewer covers the full change",
        "Even with unanimous approval, verify that the reviews cover the same base, head and merge base",
        "Independently check the most consequential gap",
        "Complete synthesis before publishing formal approvals unless the user requests independent posting",
    ):
        assert requirement in duties


def test_review_blockers_and_automated_fix_limits():
    contract = " ".join(
        (AI_DOCS_DIR / "runbooks" / "pr_review.md").read_text(encoding="utf-8").split()
    )
    for requirement in (
        "Advisory suggestions never prevent approval",
        "A round is unsuccessful if any blocking finding remains, including a new one",
        "Keep the count and last counted revision with the PR across restarts and head changes",
        "After three unsuccessful rounds, stop automatic edits",
        "Passive monitoring, CI refreshes and human pushes do not count as rounds",
    ):
        assert requirement in contract


def test_trading_contract_boundaries_remain_explicit():
    principles = " ".join((AI_DOCS_DIR / "principles.md").read_text(encoding="utf-8").split())
    architecture = " ".join((AI_DOCS_DIR / "architecture.md").read_text(encoding="utf-8").split())
    error_contract = " ".join(
        (AI_DOCS_DIR / "error_contract.md").read_text(encoding="utf-8").split()
    )

    assert "A Rust ideal-order result is atomic current intent" in principles
    assert "not identical raw-data availability" in principles
    assert "Preserve trading liveness over input perfection" in principles
    assert "An absent ideal authorizes cancellation only within such a batch" in architecture
    assert "A malformed Rust ideal-order batch is fatal before reconciliation" in error_contract
    assert "## Liveness Versus Input Perfection" in error_contract
    assert "blocking the live bot from emitting orders because of overly strict completeness gates is worse" in error_contract
    assert "unless a documented account-critical surface is missing" in error_contract
    assert (
        "or a documented gate protects shared account-level safety or accounting state"
        in error_contract
    )
    assert (
        "Waits for recoverable readiness or confirmation must carry both a finite bound "
        "and a defined outcome on expiry" in error_contract
    )
    assert (
        "Documented fail-closed holds on persistent invalid exchange state or durable "
        "write-proof obligations" in error_contract
    )
    assert (
        "persist through observable recovery and escalation until trustworthy "
        "reconciliation resolves them" in error_contract
    )


def test_fix_preference_order_and_review_routing():
    principles = (AI_DOCS_DIR / "principles.md").read_text(encoding="utf-8")
    order = principles.partition("## Fix Preference Order\n")[2].partition("\n## ")[0]
    assert [line.split("**", 2)[:2] for line in order.splitlines() if "**" in line] == [
        ["1. ", "Code deletion"],
        ["2. ", "Architectural simplification"],
        ["3. ", "Architectural redesign"],
        ["4. ", "General patch"],
        ["5. ", "Narrow targeted patch"],
    ]
    assert "reuse, refactoring or centralized ownership" in " ".join(order.split())
    for path in ("validation.md", "decisions.md", "runbooks/pr_review.md"):
        assert "principles.md#fix-preference-order)" in (AI_DOCS_DIR / path).read_text(encoding="utf-8")
    validation = (AI_DOCS_DIR / "validation.md").read_text(encoding="utf-8")
    assert "(runbooks/pr_review.md#live-order-liveness)" in validation
    runbook = (AI_DOCS_DIR / "runbooks" / "pr_review.md").read_text(encoding="utf-8")
    review = " ".join(runbook.split())
    agents = (AI_DOCS_DIR.parents[1] / "AGENTS.md").read_text(encoding="utf-8")
    assert "[standard treatment](docs/ai/runbooks/pr_review.md#standard-treatment)" in agents
    standard = runbook.partition("## Standard Treatment\n")[2].partition("\n## ")[0]
    assert "(../principles.md#fix-preference-order)" in standard
    assert "every PR and proposed fix" in " ".join(standard.split())
    assert "classify each proposed fix, including their own recommendations" in review
    assert "Explain why higher-ranked options do not fit" in review


def test_liveness_review_covers_new_and_stricter_checks():
    runbook = (AI_DOCS_DIR / "runbooks" / "pr_review.md").read_text(encoding="utf-8")
    section = runbook.partition("### Live Order Liveness\n")[2].partition("\n## ")[0]
    pr_review = " ".join(section.split())
    for requirement in (
        "new or stricter gate, wait or deferral, including checks suggested during review",
        "each reviewer must report these tradeoffs even on a clean review",
        "(../error_contract.md#liveness-versus-input-perfection)",
        "direct and indirect effects",
        "protection, ordinary closes, DCA and initial entries separately",
        "harm from acting on approximate facts with the harm from withholding action",
        "deleting the gate",
        "Assume the input never arrives",
        "end-to-end delay",
        "retries, new observations or restarts renew the wait",
    ):
        assert requirement in pr_review
    assert (
        "unless a documented account-critical surface is missing or a documented gate "
        "protects shared account-level safety or accounting state" in pr_review
    )
    assert "carry both a finite bound and a defined outcome on expiry" in pr_review
    assert (
        "persist through observable recovery and escalation until trustworthy "
        "reconciliation resolves them" in pr_review
    )


def test_release_hygiene_trigger_is_always_routed():
    principles = " ".join((AI_DOCS_DIR / "principles.md").read_text(encoding="utf-8").split())
    router = " ".join((AI_DOCS_DIR / "README.md").read_text(encoding="utf-8").split())
    release_runbook = AI_DOCS_DIR / "runbooks" / "release.md"

    assert "(runbooks/release.md)" in principles
    assert "Version selection, release trigger, release preparation, or publication" in router
    release_policy = " ".join(release_runbook.read_text(encoding="utf-8").split())
    assert "at least 50 Unreleased entries" in release_policy
    assert "at least 14 days since the stable tag and at least 10" in release_policy
    assert "require current-task maintainer approval" in release_policy
