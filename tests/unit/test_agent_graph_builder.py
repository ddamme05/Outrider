"""Check build_graph dependency validation.

Missing dependencies and unsupported objects must raise BuildGraphError.
Runtime-checkable protocols test member presence, not callable signatures;
compiled-graph behavior is covered in the wiring and integration tests."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from outrider.agent.graph import BuildGraphError, build_graph
from outrider.agent.nodes.cache_config import CacheMode
from outrider.audit.aggregates import ReviewLLMAggregates
from outrider.llm.config import ModelConfig

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from outrider.audit.events import (
        AnalyzeCompletedEvent,
        AnalyzeResponseRejectedEvent,
        CacheLookupEvent,
        FileExaminationEvent,
        FindingProposalRejectedEvent,
        PublishAttemptEvent,
        PublishEligibilityEvent,
        PublishEvent,
        PublishRoutingEvent,
        ReviewPhaseEvent,
        ScopeExclusionEvent,
        TraceDecisionEvent,
    )
    from outrider.github import InstallationGitHubClient
    from outrider.llm.base import LLMRequest, LLMResponse
    from outrider.schemas import GitHubReviewCreated, InlineComment
    from outrider.schemas.review_finding import ReviewFinding


# ---------------------------------------------------------------------------
# Minimal protocol-satisfying stubs
# ---------------------------------------------------------------------------


class _StubProvider:
    """Satisfies LLMProvider Protocol structurally (`complete` + `aclose`)."""

    async def complete(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError("test stub")

    async def aclose(self) -> None:
        return None


class _StubPhaseSink:
    """Satisfies PhaseEventSink Protocol structurally (has `emit_phase`)."""

    async def emit_phase(self, event: ReviewPhaseEvent) -> None:
        return None


class _StubFileExaminationSink:
    """Satisfies FileExaminationSink Protocol structurally."""

    async def emit_file_examination(self, event: FileExaminationEvent) -> None:
        return None


class _StubAnalyzeEventSink:
    """Satisfies AnalyzeEventSink Protocol structurally (has all 7 emit_* members)."""

    async def emit_finding(  # noqa: ARG002
        self, finding: ReviewFinding, *, is_eval: bool, phase_key: str | None = None
    ) -> None:
        return None

    async def emit_finding_proposal_rejected(self, event: FindingProposalRejectedEvent) -> None:
        return None

    async def emit_analyze_response_rejected(self, event: AnalyzeResponseRejectedEvent) -> None:
        return None

    async def emit_analyze_completed(self, event: AnalyzeCompletedEvent) -> None:
        return None

    async def emit_scope_exclusion(self, event: ScopeExclusionEvent) -> None:
        return None

    async def emit_cache_lookup(self, event: CacheLookupEvent) -> None:
        return None

    async def emit_cache_serve(self, event: object) -> None:  # noqa: ARG002
        return None

    async def emit_observed_skip_shadow(self, event: object) -> None:  # noqa: ARG002
        return None


class _StubCandidateEventSink:
    async def emit_native_candidate(self, event: Any) -> None:
        return None

    async def emit_candidate_check_started(self, event: Any) -> None:
        return None

    async def emit_candidate_assessment(self, event: Any) -> None:
        return None


class _StubImportPathResolver:
    """Satisfies ImportPathResolver Protocol structurally (has `resolve_candidate_paths`)."""

    def resolve_candidate_paths(self, import_string: str, import_root: Path) -> list[Path]:
        return []

    def resolve_specifier_candidate_paths(
        self, specifier: str, importing_file_path: str, import_root: Path
    ) -> list[Path]:
        return []


class _StubPublishEventSink:
    """Satisfies PublishEventSink Protocol structurally (4 emit_* + 1 query method)."""

    async def emit_publish_routing(self, event: PublishRoutingEvent) -> None:
        return None

    async def emit_publish_eligibility(self, event: PublishEligibilityEvent) -> None:
        return None

    async def emit_publish_attempt(self, event: PublishAttemptEvent) -> None:
        return None

    async def emit_publish_result(self, event: PublishEvent) -> None:
        return None

    async def query_prior_publish_event(self, *, review_id: UUID) -> PublishEvent | None:  # noqa: ARG002
        return None

    @asynccontextmanager
    async def acquire_publish_lock(
        self,
        *,
        review_id: UUID,  # noqa: ARG002
    ) -> AsyncIterator[None]:
        yield


class _StubTraceEventSink:
    """Satisfies TraceEventSink Protocol structurally (emit returning
    the canonical persisted event per M7 b, plus the read-side
    recovery query returning no persisted decisions)."""

    async def emit_trace_decision(self, event: TraceDecisionEvent) -> TraceDecisionEvent:
        return event

    async def get_trace_decisions(self, *, review_id: UUID) -> tuple[TraceDecisionEvent, ...]:
        return ()


class _StubHITLEventSink:
    """Satisfies HITLEventSink Protocol structurally (two emit methods,
    audit-first non-None return)."""

    async def emit_hitl_request(self, event: Any) -> Any:
        return event

    async def emit_hitl_decision(self, event: Any) -> Any:
        return event


class _StubSynthesizeEventSink:
    """Satisfies SynthesizeEventSink Protocol structurally."""

    async def emit_synthesize_completed(self, event: Any) -> None:
        return None

    async def query_review_llm_aggregates(  # noqa: ARG002
        self, *, review_id: Any, is_eval: bool
    ) -> ReviewLLMAggregates:
        return ReviewLLMAggregates(
            llm_calls_made=0, total_input_tokens=0, total_output_tokens=0, total_cost_usd=0.0
        )


class _StubAnomalySink:
    """Satisfies AnomalySink Protocol structurally."""

    async def emit_anomaly(
        self,
        *,
        review_id: Any,
        rule_name: Any,
        severity: Any,
        details: dict[str, Any],
        is_eval: bool,
    ) -> None:
        return None


class _StubReviewStatusSink:
    """Satisfies ReviewStatusSink Protocol structurally (four async
    methods, all no-op stubs)."""

    async def mark_awaiting_approval(
        self, *, review_id: Any, expires_at: Any, hitl_request_payload: dict[str, Any]
    ) -> None:
        return None

    async def mark_running(self, *, review_id: Any, hitl_decision_payload: dict[str, Any]) -> None:
        return None

    async def mark_awaiting_approval_expired(self, *, review_id: Any) -> None:
        return None

    async def mark_completed(self, *, review_id: Any) -> None:
        return None


class _StubGitHubPublisher:
    """Satisfies GitHubPublisher Protocol structurally (has create_review +
    find_existing_review_on_head_sha)."""

    async def create_review(
        self,
        *,
        gh: InstallationGitHubClient,
        owner: str,
        repo: str,
        pull_number: int,
        head_sha: str,
        review_status: str,
        body_marker: str,
        body: str | None = None,
        comments: tuple[InlineComment, ...],
    ) -> GitHubReviewCreated:
        raise NotImplementedError("test stub")

    async def find_existing_review_on_head_sha(
        self,
        *,
        gh: InstallationGitHubClient,
        owner: str,
        repo: str,
        pull_number: int,
        head_sha: str,
        body_marker: str,
    ) -> int | None:
        raise NotImplementedError("test stub")


def _stub_db_factory() -> async_sessionmaker[AsyncSession]:
    """A callable stub satisfying both the None-check and the
    `callable()` check at construction time. The duck-typed runtime
    use (opening a session) is exercised in integration tests, not
    here."""

    def _factory() -> Any:
        msg = "test stub — db_factory should not be invoked in build-time tests"
        raise NotImplementedError(msg)

    return _factory  # type: ignore[return-value]


async def _stub_github_factory(installation_id: int) -> InstallationGitHubClient:
    """A callable that satisfies the type at the call site; never invoked
    in these unit tests."""
    raise NotImplementedError("test stub")


async def _stub_installation_authorizer(installation_id: int, repo_id: int) -> Any:
    raise NotImplementedError("gate-guard tests never run the authorizer")


def _valid_args() -> dict[str, Any]:
    """Build a complete, valid set of kwargs. Tests perturb one at a time."""
    from langgraph.checkpoint.memory import InMemorySaver  # noqa: PLC0415

    from outrider.agent.checkpoint_serde import build_checkpoint_serde  # noqa: PLC0415
    from outrider.agent.nodes.hitl_config import HITLConfig  # noqa: PLC0415
    from outrider.agent.nodes.patch_config import PatchConfig  # noqa: PLC0415

    return {
        "provider": _StubProvider(),
        "model_config": ModelConfig(),
        "phase_event_sink": _StubPhaseSink(),
        "file_examination_sink": _StubFileExaminationSink(),
        "analyze_event_sink": _StubAnalyzeEventSink(),
        "publish_event_sink": _StubPublishEventSink(),
        "trace_sink": _StubTraceEventSink(),
        "hitl_event_sink": _StubHITLEventSink(),
        "synthesize_event_sink": _StubSynthesizeEventSink(),
        "review_status_sink": _StubReviewStatusSink(),
        "anomaly_sink": _StubAnomalySink(),
        "hitl_config": HITLConfig(),
        "patch_config": PatchConfig(),
        "checkpointer": InMemorySaver(serde=build_checkpoint_serde()),
        "publisher": _StubGitHubPublisher(),
        "import_path_resolver": _StubImportPathResolver(),
        "db_factory": _stub_db_factory(),
        "github_factory": _stub_github_factory,
        "installation_authorizer": _stub_installation_authorizer,
    }


# ---------------------------------------------------------------------------
# Happy path: all three deps valid → returns compiled graph
# ---------------------------------------------------------------------------


def test_build_graph_happy_path_returns_compiled_graph() -> None:
    """Valid dependencies build a runnable graph with the optional Slack resolver omitted."""
    graph = build_graph(**_valid_args())
    assert callable(graph.ainvoke)


def test_candidate_checks_reject_cache_serving() -> None:
    with pytest.raises(BuildGraphError, match="candidate checks cannot serve cached analysis"):
        build_graph(
            **_valid_args(),
            candidate_checks_enabled=True,
            candidate_event_sink=_StubCandidateEventSink(),
            analyze_cache_store=object(),
            cache_mode=CacheMode.SERVE,
        )


@pytest.mark.parametrize(
    ("candidate_checks_enabled", "cache_mode", "has_cache_store"),
    [
        (True, CacheMode.SHADOW, True),
        (False, CacheMode.SERVE, True),
        (True, CacheMode.SERVE, False),
    ],
)
def test_candidate_checks_allow_cache_modes_that_do_not_bypass_checks(
    candidate_checks_enabled: bool, cache_mode: CacheMode, has_cache_store: bool
) -> None:
    graph = build_graph(
        **_valid_args(),
        candidate_checks_enabled=candidate_checks_enabled,
        candidate_event_sink=_StubCandidateEventSink(),
        analyze_cache_store=object() if has_cache_store else None,
        cache_mode=cache_mode,
    )
    assert callable(graph.ainvoke)


def test_companion_context_requires_supplemental_context() -> None:
    with pytest.raises(ValueError, match="companion context requires supplemental context"):
        build_graph(
            **_valid_args(),
            companion_context_enabled=True,
            supplemental_context_enabled=False,
        )


@pytest.mark.parametrize(
    "partial",
    [
        {"profile_id": "baseten"},
        {"reasoning_enabled": False},
        {"profile_contract_digest": "a" * 64},
        {"profile_id": "baseten", "reasoning_enabled": False},
    ],
)
def test_build_graph_rejects_partial_identity_triad(partial: dict[str, object]) -> None:
    """The host-identity triad (DECISIONS.md#056) is peers — build_graph rejects a partial set
    before it can reach the per-node completion events' coherence validator."""
    with pytest.raises(BuildGraphError, match="all-present or all-None"):
        build_graph(**{**_valid_args(), **partial})


def test_build_graph_accepts_full_and_absent_triad() -> None:
    """All-None (unqualified / pre-#056) and a COHERENT all-present triad both construct
    — the _valid_args claude-family models under the native "anthropic" host."""
    build_graph(**_valid_args())  # absent
    build_graph(
        **_valid_args(),  # claude-family models
        profile_id="anthropic",
        reasoning_enabled=False,
        profile_contract_digest="a" * 64,
    )


def test_build_graph_rejects_nonanthropic_model_config_without_triad() -> None:
    """FUP-194: a non-anthropic model_config (GLM-on-baseten slugs) with NO host-identity
    triad would silently stamp UNQUALIFIED completion events — build_graph fails loud at
    build instead of fail-late at the persister's fresh-write guard."""
    with pytest.raises(BuildGraphError, match="incoherent with the host-identity triad"):
        build_graph(**{**_valid_args(), "model_config": ModelConfig.for_host("baseten")})


def test_build_graph_rejects_nonanthropic_model_config_under_anthropic_triad() -> None:
    """Review fold (CONFIRMED): non-anthropic slugs tagged with the NATIVE "anthropic"
    profile_id are incoherent — the guard rejects this too, not only the all-None case
    (the triad would mis-stamp GLM completion events as anthropic)."""
    with pytest.raises(BuildGraphError, match="incoherent with the host-identity triad"):
        build_graph(
            **{**_valid_args(), "model_config": ModelConfig.for_host("baseten")},
            profile_id="anthropic",
            reasoning_enabled=False,
            profile_contract_digest="a" * 64,
        )


def test_build_graph_accepts_nonanthropic_model_config_with_triad() -> None:
    """The same baseten model_config WITH the full (registry-host) triad constructs."""
    graph = build_graph(
        **{**_valid_args(), "model_config": ModelConfig.for_host("baseten")},
        profile_id="baseten",
        reasoning_enabled=False,
        profile_contract_digest="a" * 64,
    )
    assert callable(graph.ainvoke)


def test_build_graph_rejects_anthropic_model_config_under_registry_host_triad() -> None:
    """Review fold (Greptile): the INVERSE mismatch — claude-family models (a plain
    ModelConfig()) tagged with a registry-host triad (profile_id="baseten") — is also
    incoherent and rejected; the coherence guard is symmetric, not anthropic-only."""
    with pytest.raises(BuildGraphError, match="incoherent with the host-identity triad"):
        build_graph(
            **_valid_args(),  # claude-family models
            profile_id="baseten",
            reasoning_enabled=False,
            profile_contract_digest="a" * 64,
        )


# ---------------------------------------------------------------------------
# None rejections (3 sibling tests)
# ---------------------------------------------------------------------------


def test_build_graph_rejects_provider_none() -> None:
    args = _valid_args()
    args["provider"] = None
    with pytest.raises(BuildGraphError, match="provider must not be None"):
        build_graph(**args)


def test_build_graph_rejects_provider_missing_aclose() -> None:
    """A provider with `complete` but no `aclose` fails the runtime-checkable
    Protocol gate (aclose formalized per DECISIONS.md#035, retained #058) and the error names
    the ACTUAL missing member (`aclose`), not a hardcoded `complete`. This pins
    the gap that let a `complete`-only eval-driver double regress past the gate.
    """

    class _NoAcloseProvider:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            raise NotImplementedError("test stub")

    args = _valid_args()
    args["provider"] = _NoAcloseProvider()
    with pytest.raises(BuildGraphError, match=r"missing member\(s\): aclose"):
        build_graph(**args)


def test_build_graph_rejects_model_config_none() -> None:
    args = _valid_args()
    args["model_config"] = None
    with pytest.raises(BuildGraphError, match="model_config must not be None"):
        build_graph(**args)


def test_build_graph_rejects_phase_event_sink_none() -> None:
    args = _valid_args()
    args["phase_event_sink"] = None
    with pytest.raises(BuildGraphError, match="phase_event_sink must not be None"):
        build_graph(**args)


def test_build_graph_rejects_file_examination_sink_none() -> None:
    args = _valid_args()
    args["file_examination_sink"] = None
    with pytest.raises(BuildGraphError, match="file_examination_sink must not be None"):
        build_graph(**args)


def test_build_graph_rejects_analyze_event_sink_none() -> None:
    args = _valid_args()
    args["analyze_event_sink"] = None
    with pytest.raises(BuildGraphError, match="analyze_event_sink must not be None"):
        build_graph(**args)


def test_build_graph_rejects_publish_event_sink_none() -> None:
    args = _valid_args()
    args["publish_event_sink"] = None
    with pytest.raises(BuildGraphError, match="publish_event_sink must not be None"):
        build_graph(**args)


def test_build_graph_rejects_trace_sink_none() -> None:
    """`trace_sink` parity with the other required sinks — None must
    raise BuildGraphError, not silently propagate a NoneType down to
    the first `await trace_sink.emit_trace_decision(...)` call."""
    args = _valid_args()
    args["trace_sink"] = None
    with pytest.raises(BuildGraphError, match="trace_sink must not be None"):
        build_graph(**args)


def test_build_graph_rejects_publisher_none() -> None:
    args = _valid_args()
    args["publisher"] = None
    with pytest.raises(BuildGraphError, match="publisher must not be None"):
        build_graph(**args)


def test_build_graph_rejects_import_path_resolver_none() -> None:
    args = _valid_args()
    args["import_path_resolver"] = None
    with pytest.raises(BuildGraphError, match="import_path_resolver must not be None"):
        build_graph(**args)


def test_build_graph_rejects_synthesize_event_sink_none() -> None:
    """`synthesize_event_sink` parity with the other required sinks —
    None must raise BuildGraphError, not silently propagate a NoneType
    down to the first `await synthesize_event_sink.emit_synthesize_completed(...)`
    call. Per CodeRabbit catch: new constructor parameters need the
    same negative-path coverage as siblings."""
    args = _valid_args()
    args["synthesize_event_sink"] = None
    with pytest.raises(BuildGraphError, match="synthesize_event_sink must not be None"):
        build_graph(**args)


def test_build_graph_rejects_anomaly_sink_none() -> None:
    """`anomaly_sink` parity with the other required sinks — None must
    raise BuildGraphError. Per CodeRabbit catch + the two-caller-class
    contract on `AnomalySink`: synthesize is the first in-graph caller
    and structural rejection at build_graph closes the silent-None
    propagation path before the divergence-detection emit hits the
    sink."""
    args = _valid_args()
    args["anomaly_sink"] = None
    with pytest.raises(BuildGraphError, match="anomaly_sink must not be None"):
        build_graph(**args)


def test_build_graph_rejects_db_factory_none() -> None:
    args = _valid_args()
    args["db_factory"] = None
    with pytest.raises(BuildGraphError, match="db_factory must not be None"):
        build_graph(**args)


def test_build_graph_rejects_github_factory_none() -> None:
    args = _valid_args()
    args["github_factory"] = None
    with pytest.raises(BuildGraphError, match="github_factory must not be None"):
        build_graph(**args)


def test_build_graph_rejects_db_factory_non_callable() -> None:
    """A non-None but non-callable `db_factory` (e.g., a bare object())
    passes the None check but would fail at first intake invocation with
    a confusing TypeError. The callable check at build time surfaces
    misconfiguration BEFORE the first review is dispatched."""
    args = _valid_args()
    args["db_factory"] = object()  # non-callable
    with pytest.raises(BuildGraphError, match="db_factory must be callable"):
        build_graph(**args)


def test_build_graph_rejects_github_factory_non_callable() -> None:
    """Same shape as the db_factory check: non-callable github_factory
    fails at build time, not at first intake invocation."""
    args = _valid_args()
    args["github_factory"] = object()  # non-callable
    with pytest.raises(BuildGraphError, match="github_factory must be callable"):
        build_graph(**args)


def test_build_graph_rejects_installation_authorizer_none() -> None:
    """The #065 live-auth gate authorizer is REQUIRED — a None value must fail the build,
    never silently fail-open (skip the security gate)."""
    args = _valid_args()
    args["installation_authorizer"] = None
    with pytest.raises(BuildGraphError, match="installation_authorizer must not be None"):
        build_graph(**args)


def test_build_graph_rejects_installation_authorizer_non_callable() -> None:
    args = _valid_args()
    args["installation_authorizer"] = object()  # non-callable
    with pytest.raises(BuildGraphError, match="installation_authorizer must be callable"):
        build_graph(**args)


# ---------------------------------------------------------------------------
# Structural Protocol rejection
# ---------------------------------------------------------------------------


def test_build_graph_rejects_provider_missing_complete_member() -> None:
    """`isinstance(provider, LLMProvider)` fails on objects without
    `complete`. Pin the gate; PEP 544 member-presence-only semantics —
    wrong-signature `complete` would NOT be caught here."""
    args = _valid_args()
    args["provider"] = object()  # no `complete` attribute
    with pytest.raises(BuildGraphError, match="provider does not satisfy LLMProvider"):
        build_graph(**args)


def test_build_graph_rejects_phase_event_sink_missing_emit_phase_member() -> None:
    """`isinstance(sink, PhaseEventSink)` fails on objects without
    `emit_phase`. Pins the no-silent-phase-drop guarantee at the
    construction-time gate."""
    args = _valid_args()
    args["phase_event_sink"] = object()  # no `emit_phase` attribute
    with pytest.raises(BuildGraphError, match="phase_event_sink does not satisfy PhaseEventSink"):
        build_graph(**args)


def test_build_graph_rejects_file_examination_sink_missing_member() -> None:
    """`isinstance(sink, FileExaminationSink)` fails on objects without
    `emit_file_examination`. Same shape as the phase-event sink gate."""
    args = _valid_args()
    args["file_examination_sink"] = object()
    with pytest.raises(
        BuildGraphError,
        match="file_examination_sink does not satisfy FileExaminationSink",
    ):
        build_graph(**args)


def test_build_graph_rejects_analyze_event_sink_missing_member() -> None:
    """`isinstance(sink, AnalyzeEventSink)` fails on objects lacking any of
    the six `emit_*` methods. PEP 544 member-presence semantics."""
    args = _valid_args()
    args["analyze_event_sink"] = object()
    with pytest.raises(
        BuildGraphError,
        match="analyze_event_sink does not satisfy AnalyzeEventSink",
    ):
        build_graph(**args)


def test_build_graph_rejects_import_path_resolver_missing_member() -> None:
    """`isinstance(resolver, ImportPathResolver)` fails on objects without
    `resolve_candidate_paths`. PEP 544 member-presence semantics."""
    args = _valid_args()
    args["import_path_resolver"] = object()
    with pytest.raises(
        BuildGraphError,
        match="import_path_resolver does not satisfy ImportPathResolver",
    ):
        build_graph(**args)


def test_build_graph_rejects_publish_event_sink_missing_member() -> None:
    """`isinstance(sink, PublishEventSink)` fails on objects lacking any
    of the five expected methods (4 emit_* + 1 query). PEP 544
    member-presence semantics."""
    args = _valid_args()
    args["publish_event_sink"] = object()
    with pytest.raises(
        BuildGraphError,
        match="publish_event_sink does not satisfy PublishEventSink",
    ):
        build_graph(**args)


def test_build_graph_rejects_trace_sink_missing_member() -> None:
    """`isinstance(sink, TraceEventSink)` fails on objects lacking
    `emit_trace_decision`. PEP 544 member-presence semantics; parity
    with `publish_event_sink_missing_member` so trace_sink's structural
    guard isn't silently undone by a future refactor."""
    args = _valid_args()
    args["trace_sink"] = object()
    with pytest.raises(
        BuildGraphError,
        match="trace_sink does not satisfy TraceEventSink",
    ):
        build_graph(**args)


def test_build_graph_rejects_publisher_missing_member() -> None:
    """`isinstance(pub, GitHubPublisher)` fails on objects lacking
    `create_review` / `find_existing_review_on_head_sha`. PEP 544
    member-presence semantics."""
    args = _valid_args()
    args["publisher"] = object()
    with pytest.raises(
        BuildGraphError,
        match="publisher does not satisfy GitHubPublisher",
    ):
        build_graph(**args)


def test_build_graph_rejects_non_int_total_review_budget_tokens() -> None:
    """`total_review_budget_tokens` is a public int; non-int input fails
    fast at graph construction."""
    args = _valid_args()
    args["total_review_budget_tokens"] = "200000"  # str, not int
    with pytest.raises(BuildGraphError, match="total_review_budget_tokens must be int"):
        build_graph(**args)


@pytest.mark.parametrize("limit", [True, 0, -1, "50000"])
def test_build_graph_rejects_invalid_file_limit(limit: object) -> None:
    args = _valid_args()
    args["analyze_max_file_tokens"] = limit
    with pytest.raises(BuildGraphError, match="analyze_max_file_tokens"):
        build_graph(**args)


def test_build_graph_rejects_bool_total_review_budget_tokens() -> None:
    """`bool` is technically an `int` subclass in Python; reject it
    explicitly so a typo'd `total_review_budget_tokens=True` doesn't
    silently become `1`."""
    args = _valid_args()
    args["total_review_budget_tokens"] = True
    with pytest.raises(BuildGraphError, match="total_review_budget_tokens must be int"):
        build_graph(**args)


# ---------------------------------------------------------------------------
# Other shapes: a class that has BOTH missing methods is rejected by the
# FIRST gate (provider). Documents the gate order.
# ---------------------------------------------------------------------------


def test_build_graph_provider_gate_fires_before_sink_gate() -> None:
    """If multiple deps fail simultaneously, the provider gate fires
    first. Useful so future hardening (e.g., aggregating errors) is an
    intentional decision, not an accidental change of behavior."""
    args = _valid_args()
    args["provider"] = object()
    args["phase_event_sink"] = object()
    with pytest.raises(BuildGraphError, match="provider"):
        build_graph(**args)


# ---------------------------------------------------------------------------
# build_graph is keyword-only — positional invocation fails
# ---------------------------------------------------------------------------


def test_build_graph_signature_is_keyword_only() -> None:
    """Defensive: build_graph uses keyword-only args. A positional call
    would be a TypeError — pinning prevents accidental signature
    relaxation."""
    with pytest.raises(TypeError):
        # Positional invocation should fail
        build_graph(
            _StubProvider(),  # type: ignore[misc]
            ModelConfig(),
            _StubPhaseSink(),
        )


# ---------------------------------------------------------------------------
# Slack notification wiring — orchestrator + channel are all-or-nothing
# ---------------------------------------------------------------------------


async def _stub_resolver(_installation_id: int) -> None:
    """A valid (callable) per-install resolver returning no target — enough to pass
    the build_graph callable guard. Real resolution lives in the lifespan (FUP-186)."""
    return None


def test_build_graph_rejects_non_callable_resolver() -> None:
    """resolve_slack_target must be an async callable; a non-callable is a miswired
    composition root — fail closed at construction, not as a mid-review TypeError."""
    args = _valid_args()
    args["resolve_slack_target"] = object()
    with pytest.raises(BuildGraphError, match="callable"):
        build_graph(**args)


def test_build_graph_accepts_callable_resolver() -> None:
    """A callable per-install resolver → Slack enabled; the graph builds."""
    args = _valid_args()
    args["resolve_slack_target"] = _stub_resolver
    graph = build_graph(**args)
    assert callable(graph.ainvoke)
