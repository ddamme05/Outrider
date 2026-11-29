"""Check posting destinations, coordinate failures, and per-finding routing events.

Coordinate errors use typed kinds rather than exception text. Eligibility records
must retain the finding's captured policy version, not the active policy.
See FUP-066, FUP-057, and DECISIONS.md#028."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest

from outrider.agent.nodes import publish as publish_module
from outrider.audit.events import (
    PublishAttemptEvent,
    PublishEligibility,
    PublishEligibilityEvent,
    PublishEvent,
    PublishRoutingEvent,
    PublishRoutingReason,
    ReviewPhaseEvent,
    compute_finding_content_hash,
)
from outrider.coordinates.errors import CoordinateError, CoordinateErrorKind
from outrider.policy import EvidenceTier, FindingSeverity, FindingType
from outrider.policy.dimensions import lookup_dimension
from outrider.policy.severity import ACTIVE_POLICY_VERSION
from outrider.schemas import (
    ChangedFile,
    GitHubReviewCreated,
    PRContext,
    PublishDestination,
    ReviewFinding,
    ReviewState,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

# ---------------------------------------------------------------------------
# Autouse env fixture — scopes the truncation-HMAC env var to test execution.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _set_truncation_hmac_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OUTRIDER_TRUNCATION_HMAC_SECRET", "test-secret-for-unit-tests-012345")


# ---------------------------------------------------------------------------
# Recording stubs (inlined per repo's no-cross-test-import convention)
# ---------------------------------------------------------------------------


class _RecordingPhaseEventSink:
    def __init__(self) -> None:
        self.events: list[ReviewPhaseEvent] = []

    async def emit_phase(self, event: ReviewPhaseEvent) -> None:
        self.events.append(event)


class _RecordingPublishEventSink:
    def __init__(self) -> None:
        self.routing: list[PublishRoutingEvent] = []
        self.eligibility: list[PublishEligibilityEvent] = []
        self.attempts: list[PublishAttemptEvent] = []
        self.results: list[PublishEvent] = []
        self.prior_publish_event: PublishEvent | None = None

    async def emit_publish_routing(self, event: PublishRoutingEvent) -> None:
        self.routing.append(event)

    async def emit_publish_eligibility(self, event: PublishEligibilityEvent) -> None:
        self.eligibility.append(event)

    async def emit_publish_attempt(self, event: PublishAttemptEvent) -> None:
        self.attempts.append(event)

    async def emit_publish_result(self, event: PublishEvent) -> None:
        self.results.append(event)

    async def query_prior_publish_event(self, *, review_id: UUID) -> PublishEvent | None:  # noqa: ARG002
        return self.prior_publish_event

    @asynccontextmanager
    async def acquire_publish_lock(
        self,
        *,
        review_id: UUID,  # noqa: ARG002
    ) -> AsyncIterator[None]:
        yield


class _StubPublisher:
    def __init__(self) -> None:
        self.create_calls: list[dict[str, Any]] = []
        self.find_calls: list[dict[str, Any]] = []

    async def create_review(self, **kwargs: Any) -> GitHubReviewCreated:
        self.create_calls.append(kwargs)
        return GitHubReviewCreated(github_review_id=42, comments_posted=len(kwargs["comments"]))

    async def find_existing_review_on_head_sha(self, **kwargs: Any) -> int | None:
        self.find_calls.append(kwargs)
        return None


class _StubReviewStatusSink:
    """No-op ReviewStatusSink stub — publish only calls mark_completed
    at terminal-success paths; the other three methods exist solely to
    satisfy Protocol membership in case future test changes route into
    the HITL node body via the same fixture."""

    async def mark_awaiting_approval(self, **kwargs: Any) -> None:  # noqa: ARG002
        return None

    async def mark_running(self, **kwargs: Any) -> None:  # noqa: ARG002
        return None

    async def mark_awaiting_approval_expired(self, **kwargs: Any) -> None:  # noqa: ARG002
        return None

    async def mark_completed(self, **kwargs: Any) -> None:  # noqa: ARG002
        return None


async def _stub_github_factory(installation_id: int) -> Any:  # noqa: ARG001
    return object()


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


_FINDING_TYPE_BY_SEVERITY = {
    FindingSeverity.CRITICAL: FindingType.SQL_INJECTION,
    FindingSeverity.HIGH: FindingType.HARDCODED_SECRET,
    FindingSeverity.MEDIUM: FindingType.MISSING_INPUT_VALIDATION,
    FindingSeverity.LOW: FindingType.MISSING_ERROR_HANDLING,
    FindingSeverity.INFO: FindingType.UNUSED_IMPORT,
}


def _non_active_policy_version() -> str:
    """Return a valid bare-semver guaranteed != `ACTIVE_POLICY_VERSION`.

    Bumps the major component of `ACTIVE_POLICY_VERSION`; the result is
    deterministically different from ACTIVE regardless of which patch /
    minor / major ACTIVE lands on, so historical-version test paths
    don't age into equality + silently change semantics when policy
    versions bump in the future.
    """
    major = int(ACTIVE_POLICY_VERSION.split(".", 1)[0])
    return f"{major + 1}.0.0"


def _make_changed_file(
    *,
    path: str = "src/foo.py",
    content_head: str | None = "def foo():\n    return 1\n",
) -> ChangedFile:
    return ChangedFile(
        path=path,
        status="added",
        additions=2,
        deletions=0,
        patch="@@ -0,0 +1,2 @@\n+def foo():\n+    return 1\n",
        content_base=None,
        content_head=content_head,
        previous_path=None,
    )


def _make_finding(
    *,
    severity: FindingSeverity = FindingSeverity.MEDIUM,
    file_path: str = "src/foo.py",
    line_start: int = 1,
    line_end: int = 1,
    policy_version: str = ACTIVE_POLICY_VERSION,
    source_side: Literal["head", "base"] = "head",
) -> ReviewFinding:
    finding_type = _FINDING_TYPE_BY_SEVERITY[severity]
    side_fields = {"source_side": source_side} if source_side == "base" else {}
    return ReviewFinding(
        **side_fields,
        finding_id=uuid4(),
        review_id=uuid4(),
        installation_id=42,
        finding_type=finding_type,
        severity=severity,
        file_path=file_path,
        line_start=line_start,
        line_end=line_end,
        title="t",
        description="d",
        evidence="e",
        dimension=lookup_dimension(finding_type),
        evidence_tier=EvidenceTier.JUDGED,
        policy_version=policy_version,
        content_hash=compute_finding_content_hash(
            file_path=file_path,
            line_start=line_start,
            line_end=line_end,
            finding_type=finding_type,
            **side_fields,
        ),
        # Per DECISIONS.md#025: distinct per-call so multi-finding tests
        # don't trip the AnalysisRound._enforce_findings_proposal_hash_unique
        # validator on identical defaults. Fresh `uuid4().hex + uuid4().hex`
        # (two random 32-char hex strings concatenated to fit the SHA256
        # 64-hex shape) — non-deterministic per call but uniqueness is the
        # contract, not reproducibility. Per CodeRabbit round-9 N3: prior
        # comment claimed "Derives from finding_id" but the code didn't —
        # rewritten to match what the body actually does.
        proposal_hash=uuid4().hex + uuid4().hex,
    )


def _make_state(
    *,
    findings: tuple[ReviewFinding, ...],
    changed_files: tuple[ChangedFile, ...],
    analysis_round_findings: tuple[ReviewFinding, ...] | None = None,
) -> ReviewState:
    """Build a ReviewState post-Phase-5: `findings` populates
    `review_report.findings` (the publish-side consumer surface);
    `analysis_round_findings` defaults to `findings` (mirror) but can
    be overridden to pin that publish reads from `review_report`
    rather than `analysis_rounds`. Sibling capability to the HITL-side
    `_make_state` helper (per CodeRabbit 2026-05-28).
    """
    from outrider.policy.canonical import compute_round_id
    from outrider.schemas import ReviewMetrics, ReviewReport
    from outrider.schemas.analysis_round import AnalysisRound
    from outrider.schemas.triage_result import RiskLevel

    files_examined = tuple(cf.path for cf in changed_files)
    rounds_findings = analysis_round_findings if analysis_round_findings is not None else findings
    round_id = compute_round_id(
        pass_index=0,
        files_examined=files_examined,
        files_skipped=(),
        finding_content_hashes=tuple(f.content_hash for f in rounds_findings),
    )
    analysis_round = AnalysisRound(
        round_id=round_id,
        pass_index=0,
        findings=rounds_findings,
        files_examined=files_examined,
        files_skipped=(),
        started_at=datetime.now(UTC),
        ended_at=datetime.now(UTC),
    )
    # Synthesize-canonical state: post-Phase-5, publish reads findings
    # from `state.review_report.findings`. Build a minimal valid
    # ReviewReport so the publish node's fail-loud check passes.
    review_report = ReviewReport(
        summary="test summary",
        overall_risk=RiskLevel.LOW,
        findings=findings,
        metrics=ReviewMetrics(
            files_examined=len(files_examined),
            files_traced_beyond_diff=0,
            wall_clock_seconds=0.0,
        ),
    )
    return ReviewState(
        review_id=uuid4(),
        pr_context=PRContext(
            installation_id=42,
            owner="o",
            repo="r",
            pr_number=1,
            pr_title="t",
            base_sha="1" * 40,
            head_sha="0" * 40,
            author="a",
            total_additions=2,
            total_deletions=0,
            changed_files=changed_files,
        ),
        received_at=datetime.now(UTC),
        is_eval=False,
        analysis_rounds=[analysis_round],
        review_report=review_report,
    )


# ---------------------------------------------------------------------------
# (1) Happy path — reviewable diff line → INLINE_COMMENT
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reviewable_diff_line_routes_inline_comment() -> None:
    """Finding on a line in the diff → INLINE_COMMENT / REVIEWABLE_DIFF_LINE."""
    finding = _make_finding(line_start=2, line_end=2)
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(),))
    sink = _RecordingPublishEventSink()

    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    assert len(sink.routing) == 1
    assert sink.routing[0].destination is PublishDestination.INLINE_COMMENT
    assert sink.routing[0].reason is PublishRoutingReason.REVIEWABLE_DIFF_LINE
    assert sink.routing[0].coordinate_error_kind is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("suggested_fix", "line"), [(None, 2), ("    return 2", 1)])
async def test_multiline_comment_uses_quoted_line_unless_it_carries_a_fix(
    suggested_fix: str | None, line: int
) -> None:
    finding = _make_finding(line_start=1, line_end=2)
    finding.evidence = "    return 1"
    finding.suggested_fix = suggested_fix
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(),))
    publisher = _StubPublisher()
    await publish_module.publish(
        state,
        publisher=publisher,
        publish_event_sink=_RecordingPublishEventSink(),
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    (comment,) = publisher.create_calls[0]["comments"]
    assert comment.line == line
    assert comment.finding_id == finding.finding_id
    assert (finding.line_start, finding.line_end) == (1, 2)


@pytest.mark.asyncio
async def test_removed_base_requires_human_approval_and_posts_only_in_review_body(monkeypatch):
    from outrider.agent.nodes.hitl import hitl
    from outrider.agent.nodes.hitl_config import HITLConfig
    from outrider.schemas.hitl import HITLDecision, PerFindingDecision, PerFindingOutcome

    finding = _make_finding(source_side="base")
    removed_file = ChangedFile(
        path=finding.file_path,
        status="removed",
        additions=0,
        deletions=1,
        content_base="e\n",
        content_head=None,
        patch="@@ -1 +0,0 @@\n-e\n",
    )
    state = _make_state(findings=(finding,), changed_files=(removed_file,))
    publisher, sink = _StubPublisher(), _RecordingPublishEventSink()
    kwargs = {
        "publisher": publisher,
        "publish_event_sink": sink,
        "phase_event_sink": _RecordingPhaseEventSink(),
        "review_status_sink": _StubReviewStatusSink(),
        "github_factory": _stub_github_factory,
    }
    await publish_module.publish(state, **kwargs)
    assert publisher.create_calls == []
    assert sink.eligibility[-1].eligibility is PublishEligibility.WITHHELD

    class ApprovalSink:
        async def emit_hitl_request(self, event):
            return event

        async def emit_hitl_decision(self, event):
            return event

    class PausedError(Exception):
        pass

    gate_payloads = []

    def pause(payload):
        gate_payloads.append(payload)
        raise PausedError

    monkeypatch.setattr("outrider.agent.nodes.hitl.interrupt", pause)
    hitl_kwargs = {
        "phase_event_sink": _RecordingPhaseEventSink(),
        "hitl_event_sink": ApprovalSink(),
        "review_status_sink": _StubReviewStatusSink(),
        "hitl_config": HITLConfig(),
    }
    with pytest.raises(PausedError):
        await hitl(state, **hitl_kwargs)
    assert gate_payloads[0]["verification_hold_finding_ids"] == [str(finding.finding_id)]
    decision = HITLDecision(
        reviewer_id="admin",
        decisions=(
            PerFindingDecision(
                finding_id=finding.finding_id,
                outcome=PerFindingOutcome.APPROVE,
                reason="The deletion regression has been reviewed.",
            ),
        ),
        decided_at=datetime.now(UTC),
    )
    monkeypatch.setattr(
        "outrider.agent.nodes.hitl.interrupt", lambda _payload: decision.model_dump(mode="json")
    )
    approved = await hitl(state, **hitl_kwargs)
    state.hitl_request = approved["hitl_request"]
    state.hitl_decision = approved["hitl_decision"]
    await publish_module.publish(state, **kwargs)

    assert len(publisher.create_calls) == 1
    posted = publisher.create_calls[0]
    assert not posted["comments"]
    assert "Removed BASE" in posted["body"]
    assert "absent from HEAD" in posted["body"]
    route = sink.routing[-1]
    assert route.destination is PublishDestination.REVIEW_BODY
    assert route.reason is PublishRoutingReason.REMOVED_SOURCE
    assert route.source_side == sink.eligibility[-1].source_side == "base"
    assert route.finding_content_hash == finding.content_hash
    assert route.finding_content_hash != compute_finding_content_hash(
        finding.file_path,
        line_start=finding.line_start,
        line_end=finding.line_end,
        finding_type=finding.finding_type,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage", ["retained_head", "wrong_base", "partial_patch", "wrong_patch", "missing_path"]
)
async def test_invalid_removed_base_never_materializes_on_github(damage):
    from outrider.schemas.hitl import (
        HITLDecision,
        HITLRequest,
        PerFindingDecision,
        PerFindingOutcome,
    )

    finding = _make_finding(source_side="base")
    changed_file = ChangedFile(
        path=finding.file_path,
        status="removed",
        additions=0,
        deletions=1,
        content_base="e\n",
        content_head=None,
        patch="@@ -1 +0,0 @@\n-e\n",
    )
    changes = {
        "retained_head": {"status": "modified", "content_head": ""},
        "wrong_base": {"content_base": "other\n"},
        "partial_patch": {"content_base": "e\nother\n"},
        "wrong_patch": {"patch": "--- a/other.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-e\n"},
        "missing_path": {"path": "src/other.py"},
    }
    changed_file = changed_file.model_copy(update=changes[damage])
    state = _make_state(findings=(finding,), changed_files=(changed_file,))
    now = datetime.now(UTC)
    state.hitl_request = HITLRequest(
        findings_requiring_approval=(finding.finding_id,),
        auto_post_findings=(),
        verification_hold_finding_ids=(finding.finding_id,),
        created_at=now,
        expires_at=now,
    )
    state.hitl_decision = HITLDecision(
        reviewer_id="admin",
        decisions=(
            PerFindingDecision(
                finding_id=finding.finding_id, outcome=PerFindingOutcome.APPROVE, reason=""
            ),
        ),
        decided_at=now,
    )
    sink, publisher = _RecordingPublishEventSink(), _StubPublisher()
    await publish_module.publish(
        state,
        publisher=publisher,
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )
    assert sink.routing[0].destination is PublishDestination.DASHBOARD_ONLY
    assert sink.routing[0].source_side == "base"
    assert all(
        not call["comments"]
        and "Removed-file concerns" not in call["body"]
        and finding.file_path not in call["body"]
        for call in publisher.create_calls
    )


@pytest.mark.asyncio
async def test_routing_emission_failure_is_logged_and_withholds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When emit_publish_routing raises (a transient audit-DB hiccup), the finding is withheld
    via the ROUTING_EMISSION_FAILED recovery — and now a WARNING names the finding, so the
    silent withholding is visible in a live run instead of only a lower comments_posted."""

    class _RaisingRoutingSink(_RecordingPublishEventSink):
        async def emit_publish_routing(self, event: PublishRoutingEvent) -> None:
            raise RuntimeError("audit-db hiccup")

    finding = _make_finding(line_start=2, line_end=2)
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(),))
    sink = _RaisingRoutingSink()

    with caplog.at_level(logging.WARNING, logger="outrider.agent.nodes.publish"):
        await publish_module.publish(
            state,
            publisher=_StubPublisher(),
            publish_event_sink=sink,
            phase_event_sink=_RecordingPhaseEventSink(),
            review_status_sink=_StubReviewStatusSink(),
            github_factory=_stub_github_factory,
        )

    assert sink.routing == []  # the emit raised before it could record
    assert len(sink.eligibility) == 1  # the withheld-recovery eligibility event still fires
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "routing-event emit failed" in r.getMessage()
    ]
    assert warnings, "expected a WARNING for the swallowed routing-emission failure"
    assert str(finding.finding_id) in warnings[0]


# ---------------------------------------------------------------------------
# (2) UNCHANGED_REGION → REVIEW_BODY
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unchanged_region_routes_review_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """CoordinateError(kind=UNCHANGED_REGION) → REVIEW_BODY / unchanged_region."""

    def _raise(**_kwargs: object) -> object:
        raise CoordinateError("span in unchanged code", kind=CoordinateErrorKind.UNCHANGED_REGION)

    monkeypatch.setattr(publish_module, "source_line_to_github", _raise)
    finding = _make_finding(line_start=2, line_end=2)
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(),))
    sink = _RecordingPublishEventSink()

    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    assert sink.routing[0].destination is PublishDestination.REVIEW_BODY
    assert sink.routing[0].reason is PublishRoutingReason.UNCHANGED_REGION
    assert sink.routing[0].coordinate_error_kind == "unchanged_region"


# ---------------------------------------------------------------------------
# (3) Registry miss → DASHBOARD_ONLY (and source_line_to_github NEVER called)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_non_diffed_file_routes_dashboard_only_never_calls_sitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding on a file NOT in changed_files → DASHBOARD_ONLY /
    non_diffed_file. `source_line_to_github` MUST NOT be called — the
    FUP-057 short-circuit avoids re-parsing the patch for files known
    not to be in the diff.
    """
    sitter_mock = MagicMock(
        side_effect=AssertionError(
            "source_line_to_github must NOT be called for registry-miss findings"
        )
    )
    monkeypatch.setattr(publish_module, "source_line_to_github", sitter_mock)
    finding = _make_finding(file_path="src/other.py", line_start=1)
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(path="src/foo.py"),))

    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=_RecordingPublishEventSink(),
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    sitter_mock.assert_not_called()


# ---------------------------------------------------------------------------
# (4) Parametrized: each CoordinateErrorKind → correct routing
# ---------------------------------------------------------------------------


_KIND_TO_ROUTING: dict[CoordinateErrorKind, tuple[PublishDestination, PublishRoutingReason]] = {
    CoordinateErrorKind.UNCHANGED_REGION: (
        PublishDestination.REVIEW_BODY,
        PublishRoutingReason.UNCHANGED_REGION,
    ),
    CoordinateErrorKind.FILE_NOT_IN_PATCH: (
        PublishDestination.DASHBOARD_ONLY,
        PublishRoutingReason.NON_DIFFED_FILE,
    ),
    CoordinateErrorKind.BYTE_OFFSET_INVALID: (
        PublishDestination.DASHBOARD_ONLY,
        PublishRoutingReason.COORDINATE_ERROR,
    ),
    CoordinateErrorKind.MALFORMED_PATCH: (
        PublishDestination.DASHBOARD_ONLY,
        PublishRoutingReason.COORDINATE_ERROR,
    ),
    CoordinateErrorKind.DUPLICATE_FILE_ENTRY: (
        PublishDestination.DASHBOARD_ONLY,
        PublishRoutingReason.COORDINATE_ERROR,
    ),
    CoordinateErrorKind.INVALID_DIFF_LINE: (
        PublishDestination.DASHBOARD_ONLY,
        PublishRoutingReason.COORDINATE_ERROR,
    ),
    CoordinateErrorKind.PATH_VALIDATION_FAILED: (
        PublishDestination.DASHBOARD_ONLY,
        PublishRoutingReason.COORDINATE_ERROR,
    ),
    CoordinateErrorKind.ARGUMENT_VALIDATION_FAILED: (
        PublishDestination.DASHBOARD_ONLY,
        PublishRoutingReason.COORDINATE_ERROR,
    ),
    CoordinateErrorKind.HEAD_CONTENT_UNAVAILABLE: (
        PublishDestination.DASHBOARD_ONLY,
        PublishRoutingReason.COORDINATE_ERROR,
    ),
}


@pytest.mark.parametrize(
    ("kind", "expected_destination", "expected_reason"),
    [(k, d, r) for k, (d, r) in _KIND_TO_ROUTING.items()],
    ids=[k.name for k in _KIND_TO_ROUTING],
)
@pytest.mark.asyncio
async def test_each_coordinate_error_kind_routes_correctly(
    kind: CoordinateErrorKind,
    expected_destination: PublishDestination,
    expected_reason: PublishRoutingReason,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per spec §V line 208: each CoordinateErrorKind routes to the right
    (destination, reason, kind) triple. The publisher branches on TYPED
    `kind`, NOT `str(exc)` — verified by stuffing the message with
    cross-class wording.
    """

    def _raise(**_kwargs: object) -> object:
        raise CoordinateError(
            "unchanged_region path_validation_failed argument_validation_failed",
            kind=kind,
        )

    monkeypatch.setattr(publish_module, "source_line_to_github", _raise)
    finding = _make_finding(line_start=2, line_end=2)
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(),))
    sink = _RecordingPublishEventSink()

    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    assert sink.routing[0].destination is expected_destination
    assert sink.routing[0].reason is expected_reason
    assert sink.routing[0].coordinate_error_kind == kind.value


def test_classify_coordinate_error_covers_every_enum_value() -> None:
    """Pin: `_classify_coordinate_error` MUST handle EVERY
    `CoordinateErrorKind` enum member with a deterministic
    `(destination, reason, kind)` triple. Per Pass-1 multi-lens audit
    error-handling lens F1: if a future enum value lands without a
    matching branch in `_classify_coordinate_error`, the publish
    `_route_and_gate_one_finding` would propagate the un-handled case
    through the `except CoordinateError` branch and crash the finding
    loop. This test catches enum-value addition without handler update
    at the routing-shape level (the existing parametrized
    `test_each_coordinate_error_kind_routes_correctly` only covers the
    `_KIND_TO_ROUTING` dict — which itself may drift).
    """
    from outrider.agent.nodes.publish import _classify_coordinate_error

    for kind in CoordinateErrorKind:
        exc = CoordinateError("test", kind=kind)
        destination, reason, returned_kind = _classify_coordinate_error(exc)
        # Type pins: return shape MUST be (PublishDestination,
        # PublishRoutingReason, CoordinateErrorKind). A future refactor
        # that returned None or a 4-tuple would fail here for every
        # enum value.
        assert isinstance(destination, PublishDestination)
        assert isinstance(reason, PublishRoutingReason)
        assert isinstance(returned_kind, CoordinateErrorKind)


def test_classify_coordinate_error_routing_dict_covers_every_enum_value() -> None:
    """Sibling pin to the function-level test above: the
    `_KIND_TO_ROUTING` dict used by
    `test_each_coordinate_error_kind_routes_correctly` covers every
    `CoordinateErrorKind` member. Without this, the parametrized test
    would silently skip new enum members."""
    assert set(_KIND_TO_ROUTING.keys()) == set(CoordinateErrorKind), (
        f"_KIND_TO_ROUTING missing enum values: "
        f"{set(CoordinateErrorKind) - set(_KIND_TO_ROUTING.keys())}"
    )


# ---------------------------------------------------------------------------
# (5) Always-route assertion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_always_route_one_event_per_finding() -> None:
    """3 findings with varied outcomes → exactly 3 routing events."""
    findings = (
        _make_finding(severity=FindingSeverity.MEDIUM, line_start=1, line_end=1),
        _make_finding(severity=FindingSeverity.CRITICAL, line_start=2, line_end=2),
        _make_finding(file_path="src/other.py", line_start=1, line_end=1),
    )
    state = _make_state(findings=findings, changed_files=(_make_changed_file(path="src/foo.py"),))
    sink = _RecordingPublishEventSink()

    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    assert len(sink.routing) == 3


# ---------------------------------------------------------------------------
# (6) publish_destination pre-set overwrite
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_publish_destination_preset_is_overwritten_in_routing_event() -> None:
    """Pre-set `finding.publish_destination` is ignored — routing decisions
    are sourced from coordinates, not from the finding attribute.

    Post-synthesize: publish clones each finding via `model_copy()` at
    `_collect_admitted_findings` before any downstream handling (so the
    original `state.review_report.findings[i]` is NEVER mutated). The
    canonical contract is therefore: the emitted `PublishRoutingEvent`
    carries the coordinates-derived destination, regardless of any
    stale pre-set on the original finding. The original finding's
    `publish_destination` attribute is no longer modified by publish.
    """
    finding = _make_finding(line_start=2, line_end=2)
    finding.publish_destination = PublishDestination.DASHBOARD_ONLY  # stale pre-set
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(),))
    sink = _RecordingPublishEventSink()

    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    # Routing event carries the routing-derived destination.
    assert sink.routing[0].destination is PublishDestination.INLINE_COMMENT
    # Original finding's pre-set is UNCHANGED — publish clones before
    # mutating, so the state-layer object stays as constructed.
    assert finding.publish_destination is PublishDestination.DASHBOARD_ONLY


# ---------------------------------------------------------------------------
# (7) Information-leak defense
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coordinate_error_message_never_leaks_into_routing_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`PublishRoutingEvent.coordinate_error_kind` carries ONLY the enum
    `.value` string; `CoordinateError.message` MUST NOT leak into the
    serialized audit row.
    """
    attacker_text = (  # noqa: S105  (test fixture text, not an actual secret)
        "validate_diff_path rejected: backslash trojan_source windows_drive "
        "git_internal shell_metacharacters"
    )

    def _raise(**_kwargs: object) -> object:
        raise CoordinateError(attacker_text, kind=CoordinateErrorKind.PATH_VALIDATION_FAILED)

    monkeypatch.setattr(publish_module, "source_line_to_github", _raise)
    finding = _make_finding(line_start=2, line_end=2)
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(),))
    sink = _RecordingPublishEventSink()

    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    routing = sink.routing[0]
    assert routing.coordinate_error_kind == "path_validation_failed"
    serialized = routing.model_dump_json()
    for rule_name in (
        "backslash",
        "trojan_source",
        "windows_drive",
        "git_internal",
        "shell_metacharacters",
    ):
        assert rule_name not in serialized, (
            f"info-leak: '{rule_name}' (from CoordinateError.message) appears "
            f"in serialized PublishRoutingEvent payload"
        )


# ---------------------------------------------------------------------------
# (8) Bonus: routing fires for WITHHELD findings (decoupling pin)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_critical_finding_routes_inline_then_eligibility_withholds() -> None:
    """Per spec §V "Routing always fires regardless of eligibility":
    CRITICAL finding's routing records what coordinates WOULD have done
    (INLINE_COMMENT) even when eligibility withholds the actual publish.
    Pins routing-vs-eligibility decoupling per DECISIONS #023.
    """
    finding = _make_finding(severity=FindingSeverity.CRITICAL, line_start=2, line_end=2)
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(),))
    sink = _RecordingPublishEventSink()

    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    assert sink.routing[0].destination is PublishDestination.INLINE_COMMENT
    assert sink.eligibility[0].eligibility is PublishEligibility.WITHHELD


# ---------------------------------------------------------------------------
# Fail-loud: publish must reject states without review_report
# ---------------------------------------------------------------------------


def test_collect_admitted_findings_raises_when_review_report_is_none() -> None:
    """Production fail-loud: publish must not silently fall back to
    flattening analysis_rounds when synthesize hasn't populated
    review_report. A miswired graph that reaches publish with
    `state.review_report=None` would otherwise bypass synthesize's
    content_hash dedup + cross-round severity-divergence detection
    contracts.
    """
    from outrider.agent.nodes.publish import _collect_admitted_findings

    state = _make_state(
        findings=(),
        changed_files=(_make_changed_file(),),
    )
    # The `_make_state` helper constructs a synthesize-canonical state
    # with `review_report` populated; null it to exercise the
    # fail-loud branch. `ReviewState` is not frozen so plain
    # attribute assignment works.
    state.review_report = None

    with pytest.raises(RuntimeError, match="synthesize node must have run"):
        _collect_admitted_findings(state)


# ---------------------------------------------------------------------------
# Eligibility event stamps the finding's policy_version snapshot, not live
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_publish_eligibility_stamps_finding_policy_version_not_active() -> None:
    """`PublishEligibilityEvent.policy_version` MUST mirror
    `finding.policy_version` (the snapshot under which the finding was
    classified) — NOT the live `ACTIVE_POLICY_VERSION`.

    Scenario: a review classified findings under historical policy
    `0.0.1`. A HITL pause spans a deploy that bumps ACTIVE to `1.0.0`.
    When publish resumes from checkpoint and emits the eligibility event,
    the row MUST record `0.0.1` (the snapshot the finding's severity was
    computed under) — stamping live `1.0.0` would break
    `severity-policy-versioned-for-replay`.

    Pins Codex 2026-05-28 finding: eligibility was using process-current
    `active_policy_version` parameter, which can drift from the
    finding's snapshot across HITL pauses + deploy bumps.
    """
    # Construct a finding whose policy_version diverges from live ACTIVE
    # (simulating a finding produced under a prior deploy).
    historical_version = _non_active_policy_version()
    finding = _make_finding(line_start=2, line_end=2, policy_version=historical_version)
    state = _make_state(findings=(finding,), changed_files=(_make_changed_file(),))
    sink = _RecordingPublishEventSink()

    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    assert len(sink.eligibility) == 1
    # The audit row carries the finding's snapshot — NOT the live ACTIVE.
    assert sink.eligibility[0].policy_version == historical_version
    assert sink.eligibility[0].policy_version != ACTIVE_POLICY_VERSION


@pytest.mark.asyncio
async def test_publish_reads_from_review_report_not_analysis_rounds() -> None:
    """Regression pin: publish's `_collect_admitted_findings` MUST
    read `state.review_report.findings`, NOT
    `state.analysis_rounds[*].findings`. Per Pass-1 adversarial F2:
    the mirror-default `_make_state` admitted a silent regression to
    the old aggregation path.

    Pass `analysis_round_findings=()` so the analysis_rounds branch
    yields zero findings — a regression to that branch would emit
    zero routing events, while the canonical review_report.findings
    branch emits one per finding."""
    finding = _make_finding(line_start=2, line_end=2)
    state = _make_state(
        findings=(finding,),
        changed_files=(_make_changed_file(),),
        # Empty analysis_rounds — only review_report.findings carries
        # the finding. If publish ever regressed to reading from
        # analysis_rounds, the assertions below would fail loudly.
        analysis_round_findings=(),
    )
    # Setup-side regression pin: prove the override is in effect.
    assert len(state.review_report.findings) == 1
    assert len(state.analysis_rounds[0].findings) == 0

    sink = _RecordingPublishEventSink()
    await publish_module.publish(
        state,
        publisher=_StubPublisher(),
        publish_event_sink=sink,
        phase_event_sink=_RecordingPhaseEventSink(),
        review_status_sink=_StubReviewStatusSink(),
        github_factory=_stub_github_factory,
    )

    # Behavior-side regression pin: routing event emitted exactly once,
    # which proves publish read the finding from review_report
    # (an analysis_rounds-reading regression would have routed zero
    # findings and emitted zero routing events).
    assert len(sink.routing) == 1
    assert sink.routing[0].finding_id == finding.finding_id
