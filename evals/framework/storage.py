"""Canonical v2.0 evaluation run schemas, atomic storage, incremental checkpoints, and baseline diffing.

Implements the canonical JSON contract defined in
``.AGENTS.DEVELOPMENT.PLAN/phase_1_evals/01_ai_layers_and_eval_framework.md``:
- Pydantic v2 schemas with exact ``Decimal`` USD cost representation (never floats).
- SHA-256 dataset fingerprinting & strictly read-only git metadata capture.
- Atomic JSON writes (``*.tmp`` -> ``fsync`` -> ``os.replace``).
- Crash-safe incremental checkpointing (``<run_id>.partial.json``) with ``--resume-run`` support
  and hard ``Decimal`` USD budget circuit breaking.
- Baseline regression diffing (numeric metric deltas + regressed/fixed case IDs).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import StrEnum
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Annotated, Any, Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator, model_validator

from evals.framework.metrics import latency_summary


# ---------------------------------------------------------------------------
# Controlled Taxonomies & Decimal Serialization
# ---------------------------------------------------------------------------


class FailureModeTag(StrEnum):
    """Shared controlled failure-mode taxonomy used by both LLM-as-a-Judge and Human reviewers."""

    WRONG_ROUTE = "wrong_route"
    MISSED_RETRIEVAL = "missed_retrieval"
    FALSE_DROP_PRUNING = "false_drop_pruning"
    HALLUCINATION = "hallucination"
    UNSUPPORTED_CITATION = "unsupported_citation"
    WRONG_TOOL_SELECTED = "wrong_tool_selected"
    INVALID_TOOL_ARGS = "invalid_tool_args"
    STAGNATION_LOOP = "stagnation_loop"
    INCOMPLETE_ANSWER = "incomplete_answer"
    MEMORY_FACT_LOSS = "memory_fact_loss"
    SCOPE_OR_RBAC_LEAK = "scope_or_rbac_leak"
    HIL_PROTOCOL_VIOLATION = "hil_protocol_violation"
    FORMATTING_OR_CLARITY = "formatting_or_clarity"
    LATENCY_OR_COST_BLOAT = "latency_or_cost_bloat"


OverallVerdict = Literal["PASS", "BORDERLINE", "FAIL"]
JudgeStatus = Literal["completed", "error", "skipped"]
AdjudicationSource = Literal["human", "llm_judge", "deterministic", "none"]
RunStatus = Literal["in_progress", "completed", "degraded", "aborted_budget", "failed"]
CalibrationStatus = Literal["CALIBRATED", "NEEDS_TUNING", "INSUFFICIENT_DATA"]


def _format_usd_decimal(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.000001'))}"


UsdDecimal = Annotated[
    Decimal,
    PlainSerializer(_format_usd_decimal, return_type=str, when_used="json"),
]


def _coerce_decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if value is None or value == "":
        return Decimal("0")
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid Decimal USD value: {value!r}") from exc


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 ``YYYY-MM-DDTHH:MM:SSZ`` format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_run_id(suite: str) -> str:
    """Generate a sortable run identifier ``<suite>_<YYYYMMDDTHHMMSSZ>_<short_hex>``."""
    safe_suite = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in suite.strip())
    if not safe_suite:
        safe_suite = "eval"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_id = uuid.uuid4().hex[:6]
    return f"{safe_suite}_{ts}_{short_id}"


# ---------------------------------------------------------------------------
# Canonical v2.0 Pydantic Schemas
# ---------------------------------------------------------------------------


class GitMetadata(BaseModel):
    """Read-only git repository snapshot attached to every run artifact."""

    commit_sha: str | None = Field(default=None, description="Short HEAD commit SHA.")
    branch: str | None = Field(default=None, description="Current git branch name.")
    is_dirty: bool = Field(default=False, description="True if working tree has uncommitted changes.")


class EnvironmentMetadata(BaseModel):
    """Sanitized runtime model and retrieval configuration (never contains secrets)."""

    chat_model: str | None = Field(default=None, description="Primary SUT chat LLM model.")
    router_model: str | None = Field(default=None, description="QueryRouter classification model.")
    embedding_model: str | None = Field(default=None, description="Dense embedding model.")
    sparse_model: str | None = Field(default=None, description="Sparse BM25 model name.")
    reranker_enabled: bool = Field(default=False, description="Whether reranker was enabled.")
    reranker_backend: str | None = Field(default=None, description="Reranker backend type.")
    reranker_model: str | None = Field(default=None, description="Reranker model name.")
    reranker_min_score: float | None = Field(default=None, description="Minimum calibrated score.")
    reranker_relative_ratio: float | None = Field(default=None, description="Relative cutoff ratio.")
    judge_model: str | None = Field(default=None, description="Independent LLM-as-a-Judge model.")
    judge_same_family_as_sut: bool = Field(
        default=False,
        description="Audit flag: True when judge model belongs to the same model family as SUT.",
    )
    extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional sanitized environment parameters.",
    )


class DatasetFingerprint(BaseModel):
    """Dataset provenance and SHA-256 content hash."""

    name: str = Field(..., description="Logical dataset name.")
    path: str = Field(..., description="Relative or absolute path to dataset file.")
    sha256: str = Field(..., description="SHA-256 hex digest of dataset file bytes.")
    case_count: int = Field(..., ge=0, description="Number of evaluation cases in the dataset.")


class JudgeCriterionScore(BaseModel):
    """Per-criterion judge score with Evidence-First CoT field ordering."""

    evidence_quotes: list[str] = Field(
        default_factory=list,
        description="Verbatim quotes from context, tool outputs, or answer supporting the score.",
    )
    rationale: str = Field(
        ...,
        description="Concise 1-2 sentence explanation grounded in the evidence quotes.",
    )
    score: int = Field(..., ge=1, le=5, description="Integer rubric score from 1 (worst) to 5 (best).")
    pass_threshold: int = Field(default=4, ge=1, le=5, description="Minimum score required to pass.")
    passed: bool | None = Field(
        default=None,
        description="True when score >= pass_threshold (computed automatically if omitted).",
    )

    @model_validator(mode="after")
    def _ensure_passed_matches_threshold(self) -> JudgeCriterionScore:
        if self.passed is None:
            self.passed = self.score >= self.pass_threshold
        return self


class LLMJudgeResult(BaseModel):
    """Structured LLM-as-a-Judge evaluation record for a single case."""

    status: JudgeStatus = Field(default="completed", description="Execution status of judge grading.")
    rubric_version: str = Field(..., description="Rubric version identifier (e.g. 'e2e_v1.0').")
    judge_model: str = Field(..., description="Exact judge model identifier used.")
    scores: dict[str, JudgeCriterionScore] = Field(
        default_factory=dict,
        description="Criterion-keyed rubric scores.",
    )
    hallucination_detected: bool = Field(
        default=False,
        description="True if the judge detected fabricated or unsupported claims.",
    )
    failure_modes: list[FailureModeTag] = Field(
        default_factory=list,
        description="Controlled taxonomy failure tags detected on this case.",
    )
    overall_verdict: OverallVerdict | None = Field(
        default=None,
        description="PASS, BORDERLINE, or FAIL (None when status is error/skipped).",
    )
    prompt_tokens: int = Field(default=0, ge=0, description="Judge input prompt token count.")
    completion_tokens: int = Field(default=0, ge=0, description="Judge output token count.")
    cost_usd: UsdDecimal = Field(
        default=Decimal("0"),
        ge=Decimal("0"),
        description="Exact Decimal USD cost for this judge call.",
    )
    latency_ms: float = Field(default=0.0, ge=0.0, description="End-to-end judge latency in ms.")
    error_message: str | None = Field(
        default=None,
        description="Populated when status == 'error'; never silently scored as 0.",
    )

    @field_validator("cost_usd", mode="before")
    @classmethod
    def _validate_cost(cls, value: Any) -> Decimal:
        return _coerce_decimal(value)


class HumanReviewEntry(BaseModel):
    """Single human reviewer's grading record for a case."""

    rater_id: str = Field(..., min_length=1, description="Unique identifier of the human reviewer.")
    reviewed_at_utc: str = Field(default_factory=utc_now_iso, description="UTC timestamp of review.")
    blinded: bool = Field(
        default=True,
        description="True if LLM-as-a-Judge scores were hidden during human grading.",
    )
    scores: dict[str, int] = Field(
        default_factory=dict,
        description="Criterion-keyed 1..5 integer scores matching the rubric criteria.",
    )
    hallucination_detected: bool = Field(
        default=False,
        description="True if human reviewer detected hallucination.",
    )
    failure_modes: list[FailureModeTag] = Field(
        default_factory=list,
        description="Controlled failure-mode tags identified by the human reviewer.",
    )
    overall_verdict: OverallVerdict = Field(..., description="Human overall verdict.")
    notes: str = Field(default="", description="Actionable root-cause observation.")
    disagrees_with_gold_dataset: bool = Field(
        default=False,
        description="True if reviewer flags the benchmark question/gold label as flawed or ambiguous.",
    )

    @field_validator("scores", mode="after")
    @classmethod
    def _validate_score_range(cls, value: dict[str, int]) -> dict[str, int]:
        for criterion, score in value.items():
            if not isinstance(score, int) or isinstance(score, bool) or not 1 <= score <= 5:
                raise ValueError(
                    f"Human score for criterion '{criterion}' must be an integer in 1..5, got {score!r}."
                )
        return value


class TokenUsage(BaseModel):
    """Prompt and completion token counts for an execution."""

    prompt: int = Field(default=0, ge=0)
    completion: int = Field(default=0, ge=0)


class ExecutionTrace(BaseModel):
    """Captured runtime trace for an evaluated scenario."""

    selected_route: str | None = Field(default=None)
    sse_events: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    child_labourer_cycles: int = Field(default=0, ge=0)
    stagnation_events: list[dict[str, Any]] = Field(default_factory=list)
    hil_events: list[dict[str, Any]] = Field(default_factory=list)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    total_latency_ms: float | None = Field(default=None, ge=0.0)
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: UsdDecimal = Field(default=Decimal("0"), ge=Decimal("0"))
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("cost_usd", mode="before")
    @classmethod
    def _validate_cost(cls, value: Any) -> Decimal:
        return _coerce_decimal(value)


class DeterministicOutcome(BaseModel):
    """Deterministic pass/fail assertions and numeric metrics for a single case."""

    passed: bool = Field(..., description="True if all required deterministic assertions passed.")
    checks: dict[str, bool] = Field(default_factory=dict, description="Named boolean checks.")
    metrics: dict[str, Any] = Field(default_factory=dict, description="Raw numeric metrics.")
    notes: list[str] = Field(default_factory=list, description="Optional diagnostic failure messages.")


class CaseRecord(BaseModel):
    """Single evaluated case stored inside ``EvalRunArtifact.cases``."""

    case_id: str = Field(..., min_length=1, description="Unique case identifier within the run.")
    layer: str = Field(..., description="Target AI layer or suite identifier.")
    tier: str | None = Field(default=None, description="Optional routing tier or sub-suite.")
    category: str | None = Field(default=None, description="Scenario category for stratified analysis.")
    input: dict[str, Any] = Field(default_factory=dict, description="Case input payload.")
    expected: dict[str, Any] = Field(default_factory=dict, description="Expected gold assertions/facts.")
    execution_trace: ExecutionTrace = Field(default_factory=ExecutionTrace)
    output: dict[str, Any] = Field(default_factory=dict, description="System output (e.g. final_answer).")
    deterministic: DeterministicOutcome | None = Field(default=None)
    llm_judge: LLMJudgeResult | None = Field(default=None)
    human_reviews: list[HumanReviewEntry] = Field(default_factory=list)
    adjudicated_verdict: OverallVerdict | None = Field(default=None)
    adjudication_source: AdjudicationSource = Field(default="none")


class CostSummary(BaseModel):
    """Aggregate exact ``Decimal`` USD spend across SUT and LLM-as-a-Judge."""

    sut_total_cost_usd: UsdDecimal = Field(default=Decimal("0"), ge=Decimal("0"))
    judge_total_cost_usd: UsdDecimal = Field(default=Decimal("0"), ge=Decimal("0"))
    total_cost_usd: UsdDecimal = Field(default=Decimal("0"), ge=Decimal("0"))

    @field_validator("sut_total_cost_usd", "judge_total_cost_usd", "total_cost_usd", mode="before")
    @classmethod
    def _validate_costs(cls, value: Any) -> Decimal:
        return _coerce_decimal(value)


class LLMJudgeAggregate(BaseModel):
    """Aggregate statistics across all completed LLM-as-a-Judge evaluations."""

    evaluated_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    borderline_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    fail_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    mean_scores: dict[str, float] = Field(default_factory=dict)
    hallucination_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    failure_mode_counts: dict[str, int] = Field(default_factory=dict)


class HumanAggregate(BaseModel):
    """Aggregate statistics across all human-reviewed cases."""

    reviewed_count: int = Field(default=0, ge=0)
    total_reviews: int = Field(default=0, ge=0)
    pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    borderline_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    fail_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    mean_scores: dict[str, float] = Field(default_factory=dict)
    hallucination_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    failure_mode_counts: dict[str, int] = Field(default_factory=dict)
    gold_dataset_disagreement_count: int = Field(default=0, ge=0)


class RunAggregates(BaseModel):
    """Top-level aggregate summary block in the canonical v2.0 schema."""

    deterministic: dict[str, Any] = Field(default_factory=dict)
    llm_judge: LLMJudgeAggregate | None = Field(default=None)
    human: HumanAggregate | None = Field(default=None)
    cost_summary: CostSummary = Field(default_factory=CostSummary)


class JudgeVsHumanAgreement(BaseModel):
    """Statistical alignment report between LLM-as-a-Judge and Human reviewers."""

    paired_cases: int = Field(default=0, ge=0)
    pass_fail_agreement: float | None = Field(default=None)
    cohen_kappa: float | None = Field(default=None)
    weighted_kappa_by_criterion: dict[str, float | None] = Field(default_factory=dict)
    spearman_rho_by_criterion: dict[str, float | None] = Field(default_factory=dict)
    mean_score_bias_judge_minus_human: dict[str, float] = Field(default_factory=dict)
    hallucination_recall_vs_human: float | None = Field(default=None)
    threshold_checks: dict[str, bool] = Field(default_factory=dict)
    top_disagreement_case_ids: list[str] = Field(default_factory=list)
    calibration_status: CalibrationStatus = Field(default="INSUFFICIENT_DATA")


class BaselineDiff(BaseModel):
    """Regression diff comparing current run against a pinned baseline artifact."""

    baseline_run_id: str = Field(..., description="Run ID of the reference baseline artifact.")
    metric_deltas: dict[str, float] = Field(
        default_factory=dict,
        description="Signed numeric deltas (current - baseline) keyed by dotted metric path.",
    )
    newly_regressed_case_ids: list[str] = Field(
        default_factory=list,
        description="Case IDs that passed in baseline and regressed in current run.",
    )
    newly_fixed_case_ids: list[str] = Field(
        default_factory=list,
        description="Case IDs that failed/borderlined in baseline and now pass.",
    )


class EvalRunArtifact(BaseModel):
    """Canonical v2.0 evaluation run artifact persisted under ``evals/results/<suite>/``."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal["2.0"] = Field(default="2.0")
    run_id: str = Field(..., min_length=1)
    suite: str = Field(..., min_length=1)
    timestamp_utc: str = Field(default_factory=utc_now_iso)
    status: RunStatus = Field(default="in_progress")
    degraded_reasons: list[str] = Field(default_factory=list)
    git: GitMetadata = Field(default_factory=GitMetadata)
    environment: EnvironmentMetadata = Field(default_factory=EnvironmentMetadata)
    datasets: list[DatasetFingerprint] = Field(default_factory=list)
    calibration_diagnostics: dict[str, Any] = Field(default_factory=dict)
    aggregates: RunAggregates = Field(default_factory=RunAggregates)
    judge_vs_human_agreement: JudgeVsHumanAgreement | None = Field(default=None)
    cases: list[CaseRecord] = Field(default_factory=list)
    baseline_diff: BaselineDiff | None = Field(default=None)


# ---------------------------------------------------------------------------
# Provenance Helpers (Dataset SHA-256, Read-Only Git, Sanitized Environment)
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file using streamed reads."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_dataset(
    name: str,
    path: Path | str,
    *,
    case_count: int | None = None,
    repo_root: Path | None = None,
) -> DatasetFingerprint:
    """Fingerprint a dataset file with SHA-256 and inferred case count."""
    file_path = Path(path)
    sha256 = compute_file_sha256(file_path)

    resolved_count = case_count
    if resolved_count is None:
        raw_text = file_path.read_text(encoding="utf-8")
        try:
            payload = json.loads(raw_text)
            if isinstance(payload, list):
                resolved_count = len(payload)
            elif isinstance(payload, dict):
                for key in ("cases", "scenarios", "queries", "items"):
                    if isinstance(payload.get(key), list):
                        resolved_count = len(payload[key])
                        break
                if resolved_count is None:
                    resolved_count = len(payload)
            else:
                resolved_count = 0
        except json.JSONDecodeError:
            resolved_count = 0

    display_path = str(file_path)
    if repo_root is not None:
        try:
            display_path = file_path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            display_path = file_path.as_posix()

    return DatasetFingerprint(
        name=name,
        path=display_path,
        sha256=sha256,
        case_count=resolved_count,
    )


def _run_readonly_git(args: list[str], cwd: Path) -> str | None:
    """Execute strictly read-only git inspection commands; never mutates repo state."""
    allowed_prefixes = {
        ("rev-parse", "--short", "HEAD"),
        ("rev-parse", "--abbrev-ref", "HEAD"),
        ("status", "--porcelain"),
    }
    if tuple(args) not in allowed_prefixes:
        raise ValueError(f"Disallowed git command in read-only capture: {args!r}")
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def capture_git_metadata(repo_root: Path | None = None) -> GitMetadata:
    """Capture short commit SHA, branch name, and dirty status via read-only git commands."""
    cwd = (repo_root or Path.cwd()).resolve()
    commit_sha = _run_readonly_git(["rev-parse", "--short", "HEAD"], cwd)
    branch = _run_readonly_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    porcelain = _run_readonly_git(["status", "--porcelain"], cwd)
    return GitMetadata(
        commit_sha=commit_sha or None,
        branch=branch or None,
        is_dirty=bool(porcelain),
    )


def capture_environment_metadata(
    *,
    judge_model: str | None = None,
    judge_same_family_as_sut: bool | None = None,
    router_model: str | None = None,
    extra: dict[str, Any] | None = None,
) -> EnvironmentMetadata:
    """Capture sanitized model/RAG configuration from ``core.settings`` without any secrets."""
    chat_model: str | None = None
    embedding_model: str | None = None
    sparse_model: str | None = None
    reranker_enabled = False
    reranker_backend: str | None = None
    reranker_model: str | None = None
    reranker_min_score: float | None = None
    reranker_relative_ratio: float | None = None

    try:
        from core.settings import settings

        chat_model = settings.MAIN_LLM_MODEL_NAME
        embedding_model = settings.EMBEDDING_MODEL_NAME
        sparse_model = settings.SPARSE_MODEL_NAME if settings.SPARSE_ENABLED else None
        reranker_enabled = bool(settings.RERANKER_ENABLED)
        reranker_backend = settings.RERANKER_BACKEND
        reranker_model = settings.RERANKER_MODEL_MODEL_NAME
        reranker_min_score = settings.RERANKER_MIN_SCORE
        reranker_relative_ratio = settings.RERANKER_RELATIVE_RATIO
    except Exception:
        chat_model = os.getenv("MAIN_LLM_MODEL_NAME")
        embedding_model = os.getenv("EMBEDDING_MODEL_NAME")
        sparse_model = os.getenv("SPARSE_MODEL_NAME")

    from evals.framework.llm_judge import detect_same_model_family, load_dotenv_file

    dotenv_vals = load_dotenv_file()
    resolved_judge_model = (
        judge_model
        if judge_model is not None
        else (os.getenv("EVAL_JUDGE_MODEL") or dotenv_vals.get("EVAL_JUDGE_MODEL"))
    )
    resolved_same_family = judge_same_family_as_sut
    if resolved_same_family is None:
        resolved_same_family = detect_same_model_family(chat_model, resolved_judge_model)

    return EnvironmentMetadata(
        chat_model=chat_model,
        router_model=router_model or chat_model,
        embedding_model=embedding_model,
        sparse_model=sparse_model,
        reranker_enabled=reranker_enabled,
        reranker_backend=reranker_backend,
        reranker_model=reranker_model,
        reranker_min_score=reranker_min_score,
        reranker_relative_ratio=reranker_relative_ratio,
        judge_model=resolved_judge_model,
        judge_same_family_as_sut=bool(resolved_same_family),
        extra=dict(extra or {}),
    )


# ---------------------------------------------------------------------------
# Atomic Persistence & Adjudication / Aggregation
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path | str, payload: Any, *, indent: int = 2) -> Path:
    """Atomically write JSON via sibling temp file + ``fsync`` + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    serialized = json.dumps(payload, indent=indent, ensure_ascii=False)
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def save_run_artifact(artifact: EvalRunArtifact, path: Path | str) -> Path:
    """Serialize and atomically write an ``EvalRunArtifact`` to disk."""
    return atomic_write_json(path, artifact.model_dump(mode="json"))


def load_run_artifact(path: Path | str) -> EvalRunArtifact:
    """Load and validate an ``EvalRunArtifact`` from disk."""
    file_path = Path(path)
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return EvalRunArtifact.model_validate(raw)


_VERDICT_SEVERITY: dict[OverallVerdict, int] = {
    "FAIL": 3,
    "BORDERLINE": 2,
    "PASS": 1,
}


def adjudicate_human_verdicts(reviews: list[HumanReviewEntry]) -> OverallVerdict:
    """Resolve multiple human rater verdicts via majority vote with conservative tie-break.

    Conservative tie-break order: ``FAIL > BORDERLINE > PASS`` so disagreements
    never silently hide failures.
    """
    if not reviews:
        raise ValueError("Cannot adjudicate empty human_reviews list.")
    counts = Counter(review.overall_verdict for review in reviews)
    max_votes = max(counts.values())
    tied = [verdict for verdict, cnt in counts.items() if cnt == max_votes]
    tied.sort(key=lambda v: _VERDICT_SEVERITY[v], reverse=True)
    return tied[0]


def adjudicate_case(case: CaseRecord) -> tuple[OverallVerdict | None, AdjudicationSource]:
    """Compute canonical adjudicated verdict: Human > LLM Judge > Deterministic."""
    if case.human_reviews:
        return adjudicate_human_verdicts(case.human_reviews), "human"
    if (
        case.llm_judge is not None
        and case.llm_judge.status == "completed"
        and case.llm_judge.overall_verdict is not None
    ):
        return case.llm_judge.overall_verdict, "llm_judge"
    if case.deterministic is not None:
        return ("PASS" if case.deterministic.passed else "FAIL"), "deterministic"
    return None, "none"


def refresh_case_adjudications(cases: list[CaseRecord]) -> None:
    """Update ``adjudicated_verdict`` and ``adjudication_source`` in-place for every case."""
    for case in cases:
        verdict, source = adjudicate_case(case)
        case.adjudicated_verdict = verdict
        case.adjudication_source = source


def compute_run_aggregates(
    cases: list[CaseRecord],
    *,
    extra_deterministic: dict[str, Any] | None = None,
) -> RunAggregates:
    """Compute canonical deterministic, LLM-judge, human, and exact Decimal cost aggregates."""
    det_cases = [c for c in cases if c.deterministic is not None]
    deterministic_summary: dict[str, Any] = {}
    if det_cases:
        passed_count = sum(1 for c in det_cases if c.deterministic and c.deterministic.passed)
        deterministic_summary["case_count"] = len(det_cases)
        deterministic_summary["pass_rate"] = round(passed_count / len(det_cases), 6)

    latencies = [
        c.execution_trace.total_latency_ms
        for c in cases
        if c.execution_trace.total_latency_ms is not None
    ]
    if latencies:
        lat = latency_summary(latencies)
        deterministic_summary["latency_p50_ms"] = lat["p50_ms"]
        deterministic_summary["latency_p95_ms"] = lat["p95_ms"]
        deterministic_summary["latency_p99_ms"] = lat["p99_ms"]

    ttfts = [
        c.execution_trace.ttft_ms
        for c in cases
        if c.execution_trace.ttft_ms is not None
    ]
    if ttfts:
        ttft = latency_summary(ttfts)
        deterministic_summary["ttft_p50_ms"] = ttft["p50_ms"]
        deterministic_summary["ttft_p95_ms"] = ttft["p95_ms"]

    if extra_deterministic:
        deterministic_summary.update(extra_deterministic)

    # LLM-as-a-Judge aggregate
    judge_cases = [c.llm_judge for c in cases if c.llm_judge is not None]
    completed_judge = [j for j in judge_cases if j.status == "completed"]
    error_judge = [j for j in judge_cases if j.status == "error"]
    llm_judge_agg: LLMJudgeAggregate | None = None
    if judge_cases:
        n_completed = len(completed_judge)
        criterion_buckets: dict[str, list[int]] = {}
        tag_counts: Counter[str] = Counter()
        for j in completed_judge:
            for crit, score_obj in j.scores.items():
                criterion_buckets.setdefault(crit, []).append(score_obj.score)
            for tag in j.failure_modes:
                tag_counts[tag.value] += 1

        mean_scores = {
            crit: round(sum(vals) / len(vals), 4)
            for crit, vals in sorted(criterion_buckets.items())
            if vals
        }
        llm_judge_agg = LLMJudgeAggregate(
            evaluated_count=n_completed,
            error_count=len(error_judge),
            pass_rate=(
                round(
                    sum(1 for j in completed_judge if j.overall_verdict == "PASS") / n_completed,
                    6,
                )
                if n_completed
                else 0.0
            ),
            borderline_rate=(
                round(
                    sum(1 for j in completed_judge if j.overall_verdict == "BORDERLINE")
                    / n_completed,
                    6,
                )
                if n_completed
                else 0.0
            ),
            fail_rate=(
                round(
                    sum(1 for j in completed_judge if j.overall_verdict == "FAIL") / n_completed,
                    6,
                )
                if n_completed
                else 0.0
            ),
            mean_scores=mean_scores,
            hallucination_rate=(
                round(
                    sum(1 for j in completed_judge if j.hallucination_detected) / n_completed,
                    6,
                )
                if n_completed
                else 0.0
            ),
            failure_mode_counts=dict(sorted(tag_counts.items())),
        )

    # Human evaluation aggregate (case-level adjudicated across raters)
    reviewed_cases = [c for c in cases if c.human_reviews]
    human_agg: HumanAggregate | None = None
    if reviewed_cases:
        n_reviewed = len(reviewed_cases)
        total_reviews = sum(len(c.human_reviews) for c in reviewed_cases)
        verdicts = [adjudicate_human_verdicts(c.human_reviews) for c in reviewed_cases]

        human_crit_buckets: dict[str, list[float]] = {}
        human_tag_counts: Counter[str] = Counter()
        hallucinated_cases = 0
        gold_disagreements = 0

        for c in reviewed_cases:
            per_case_scores: dict[str, list[int]] = {}
            case_tags: set[str] = set()
            for r in c.human_reviews:
                for crit, sc in r.scores.items():
                    per_case_scores.setdefault(crit, []).append(sc)
                for tag in r.failure_modes:
                    case_tags.add(tag.value)
            for crit, vals in per_case_scores.items():
                human_crit_buckets.setdefault(crit, []).append(sum(vals) / len(vals))
            for tag_val in case_tags:
                human_tag_counts[tag_val] += 1
            if any(r.hallucination_detected for r in c.human_reviews):
                hallucinated_cases += 1
            if any(r.disagrees_with_gold_dataset for r in c.human_reviews):
                gold_disagreements += 1

        human_mean_scores = {
            crit: round(sum(vals) / len(vals), 4)
            for crit, vals in sorted(human_crit_buckets.items())
            if vals
        }
        human_agg = HumanAggregate(
            reviewed_count=n_reviewed,
            total_reviews=total_reviews,
            pass_rate=round(sum(1 for v in verdicts if v == "PASS") / n_reviewed, 6),
            borderline_rate=round(sum(1 for v in verdicts if v == "BORDERLINE") / n_reviewed, 6),
            fail_rate=round(sum(1 for v in verdicts if v == "FAIL") / n_reviewed, 6),
            mean_scores=human_mean_scores,
            hallucination_rate=round(hallucinated_cases / n_reviewed, 6),
            failure_mode_counts=dict(sorted(human_tag_counts.items())),
            gold_dataset_disagreement_count=gold_disagreements,
        )

    # Exact Decimal cost aggregation
    sut_total = sum((c.execution_trace.cost_usd for c in cases), Decimal("0"))
    judge_total = sum(
        (c.llm_judge.cost_usd for c in cases if c.llm_judge is not None),
        Decimal("0"),
    )
    cost_summary = CostSummary(
        sut_total_cost_usd=sut_total,
        judge_total_cost_usd=judge_total,
        total_cost_usd=sut_total + judge_total,
    )

    return RunAggregates(
        deterministic=deterministic_summary,
        llm_judge=llm_judge_agg,
        human=human_agg,
        cost_summary=cost_summary,
    )


# ---------------------------------------------------------------------------
# Baseline Regression Diffing
# ---------------------------------------------------------------------------


def _flatten_numeric_metrics(prefix: str, data: dict[str, Any]) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, val in data.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            flattened[dotted] = float(val)
        elif isinstance(val, Decimal):
            flattened[dotted] = float(val)
        elif isinstance(val, str):
            try:
                flattened[dotted] = float(Decimal(val))
            except InvalidOperation:
                continue
        elif isinstance(val, dict):
            flattened.update(_flatten_numeric_metrics(dotted, val))
    return flattened


def _effective_case_passed(case: CaseRecord) -> bool | None:
    verdict = case.adjudicated_verdict
    if verdict is None:
        verdict, _ = adjudicate_case(case)
    if verdict is None:
        return None
    return verdict == "PASS"


def diff_against_baseline(
    current: EvalRunArtifact,
    baseline: EvalRunArtifact,
) -> BaselineDiff:
    """Compute signed metric deltas (``current - baseline``) and regressed/fixed case IDs."""
    curr_metrics = _flatten_numeric_metrics("", current.aggregates.model_dump(mode="python"))
    base_metrics = _flatten_numeric_metrics("", baseline.aggregates.model_dump(mode="python"))

    metric_deltas: dict[str, float] = {}
    for key in sorted(set(curr_metrics) & set(base_metrics)):
        delta = round(curr_metrics[key] - base_metrics[key], 6)
        metric_deltas[key] = delta

    base_by_id = {c.case_id: c for c in baseline.cases}
    curr_by_id = {c.case_id: c for c in current.cases}

    newly_regressed: list[str] = []
    newly_fixed: list[str] = []

    for case_id in sorted(set(curr_by_id) & set(base_by_id)):
        base_pass = _effective_case_passed(base_by_id[case_id])
        curr_pass = _effective_case_passed(curr_by_id[case_id])
        if base_pass is True and curr_pass is False:
            newly_regressed.append(case_id)
        elif base_pass is False and curr_pass is True:
            newly_fixed.append(case_id)

    return BaselineDiff(
        baseline_run_id=baseline.run_id,
        metric_deltas=metric_deltas,
        newly_regressed_case_ids=newly_regressed,
        newly_fixed_case_ids=newly_fixed,
    )


# ---------------------------------------------------------------------------
# Crash-Safe Incremental Run Writer & Budget Circuit Breaker
# ---------------------------------------------------------------------------


class BudgetExceededError(RuntimeError):
    """Raised when cumulative SUT + Judge Decimal USD spend exceeds ``max_usd_budget``."""

    def __init__(self, spent_usd: Decimal, max_budget_usd: Decimal) -> None:
        self.spent_usd = spent_usd
        self.max_budget_usd = max_budget_usd
        super().__init__(
            f"Evaluation budget exceeded: spent ${spent_usd:.6f} > limit ${max_budget_usd:.6f}."
        )


class IncrementalRunWriter:
    """Crash-safe writer that checkpoints ``<run_id>.partial.json`` after every completed case.

    Supports resuming partial runs via :meth:`resume`, enforcing hard ``Decimal`` USD
    budget caps, and atomically promoting ``<run_id>.partial.json`` -> ``<run_id>.json``.
    """

    def __init__(
        self,
        artifact: EvalRunArtifact,
        output_dir: Path | str,
        *,
        max_usd_budget: Decimal | None = None,
    ) -> None:
        self.artifact = artifact
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_usd_budget = (
            _coerce_decimal(max_usd_budget) if max_usd_budget is not None else None
        )
        self._cases_by_id: dict[str, int] = {
            case.case_id: idx for idx, case in enumerate(self.artifact.cases)
        }

    @property
    def partial_path(self) -> Path:
        return self.output_dir / f"{self.artifact.run_id}.partial.json"

    @property
    def final_path(self) -> Path:
        return self.output_dir / f"{self.artifact.run_id}.json"

    @property
    def completed_case_ids(self) -> set[str]:
        return set(self._cases_by_id.keys())

    @property
    def cumulative_cost_usd(self) -> Decimal:
        sut = sum((c.execution_trace.cost_usd for c in self.artifact.cases), Decimal("0"))
        judge = sum(
            (c.llm_judge.cost_usd for c in self.artifact.cases if c.llm_judge is not None),
            Decimal("0"),
        )
        return sut + judge

    @classmethod
    def start(
        cls,
        *,
        suite: str,
        output_dir: Path | str,
        datasets: list[DatasetFingerprint] | None = None,
        environment: EnvironmentMetadata | None = None,
        git: GitMetadata | None = None,
        calibration_diagnostics: dict[str, Any] | None = None,
        run_id: str | None = None,
        max_usd_budget: Decimal | None = None,
    ) -> IncrementalRunWriter:
        """Create a new in-progress run and immediately persist its initial partial checkpoint."""
        artifact = EvalRunArtifact(
            run_id=run_id or generate_run_id(suite),
            suite=suite,
            status="in_progress",
            git=git or capture_git_metadata(),
            environment=environment or capture_environment_metadata(),
            datasets=list(datasets or []),
            calibration_diagnostics=dict(calibration_diagnostics or {}),
        )
        writer = cls(artifact, output_dir, max_usd_budget=max_usd_budget)
        writer.checkpoint()
        return writer

    @classmethod
    def resume(
        cls,
        partial_path: Path | str,
        *,
        max_usd_budget: Decimal | None = None,
    ) -> IncrementalRunWriter:
        """Resume an interrupted run from its ``*.partial.json`` checkpoint."""
        path = Path(partial_path)
        artifact = load_run_artifact(path)
        artifact.status = "in_progress"
        return cls(artifact, path.parent, max_usd_budget=max_usd_budget)

    def checkpoint(self) -> Path:
        """Atomically persist the current in-progress artifact to ``<run_id>.partial.json``."""
        refresh_case_adjudications(self.artifact.cases)
        self.artifact.aggregates = compute_run_aggregates(self.artifact.cases)
        return save_run_artifact(self.artifact, self.partial_path)

    def record_case(self, case: CaseRecord) -> Path:
        """Upsert a completed case, write an incremental checkpoint, and enforce USD budget."""
        verdict, source = adjudicate_case(case)
        case.adjudicated_verdict = verdict
        case.adjudication_source = source

        if case.case_id in self._cases_by_id:
            self.artifact.cases[self._cases_by_id[case.case_id]] = case
        else:
            self._cases_by_id[case.case_id] = len(self.artifact.cases)
            self.artifact.cases.append(case)

        saved_path = self.checkpoint()

        if self.max_usd_budget is not None and self.cumulative_cost_usd > self.max_usd_budget:
            self.artifact.status = "aborted_budget"
            self.artifact.degraded_reasons.append(
                f"budget_exceeded: ${self.cumulative_cost_usd:.6f} > ${self.max_usd_budget:.6f}"
            )
            save_run_artifact(self.artifact, self.partial_path)
            raise BudgetExceededError(self.cumulative_cost_usd, self.max_usd_budget)

        return saved_path

    def finalize(
        self,
        *,
        status: RunStatus | None = None,
        extra_deterministic_aggregates: dict[str, Any] | None = None,
        baseline_path: Path | str | None = None,
    ) -> Path:
        """Recompute aggregates, calibration, and optional baseline diff; promote to ``<run_id>.json``."""
        from evals.framework.calibration import compute_judge_vs_human_agreement

        refresh_case_adjudications(self.artifact.cases)
        self.artifact.aggregates = compute_run_aggregates(
            self.artifact.cases,
            extra_deterministic=extra_deterministic_aggregates,
        )

        if any(c.human_reviews for c in self.artifact.cases):
            self.artifact.judge_vs_human_agreement = compute_judge_vs_human_agreement(
                self.artifact.cases
            )

        if status is not None:
            self.artifact.status = status
        elif self.artifact.status == "in_progress":
            self.artifact.status = "degraded" if self.artifact.degraded_reasons else "completed"

        if baseline_path is not None:
            baseline = load_run_artifact(baseline_path)
            self.artifact.baseline_diff = diff_against_baseline(self.artifact, baseline)

        final_file = save_run_artifact(self.artifact, self.final_path)
        if self.partial_path.exists():
            try:
                self.partial_path.unlink()
            except OSError:
                pass
        return final_file


# ---------------------------------------------------------------------------
# CLI Entrypoint (Diff & Inspect)
# ---------------------------------------------------------------------------


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.framework.storage",
        description="Inspect or diff canonical v2.0 evaluation run JSON artifacts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    diff_cmd = sub.add_parser("diff", help="Diff a current run JSON against a baseline run JSON.")
    diff_cmd.add_argument("current", type=Path, help="Path to current canonical run JSON.")
    diff_cmd.add_argument("baseline", type=Path, help="Path to baseline canonical run JSON.")
    diff_cmd.add_argument(
        "--write-back",
        action="store_true",
        help="Persist baseline_diff directly into the current run JSON atomically.",
    )

    inspect_cmd = sub.add_parser("inspect", help="Print a concise summary of a canonical run JSON.")
    inspect_cmd.add_argument("run_json", type=Path, help="Path to canonical run JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.command == "diff":
        current = load_run_artifact(args.current)
        baseline = load_run_artifact(args.baseline)
        diff = diff_against_baseline(current, baseline)
        if args.write_back:
            current.baseline_diff = diff
            save_run_artifact(current, args.current)
        print(json.dumps(diff.model_dump(mode="json"), indent=2))
        return 0

    if args.command == "inspect":
        artifact = load_run_artifact(args.run_json)
        summary = {
            "run_id": artifact.run_id,
            "suite": artifact.suite,
            "status": artifact.status,
            "cases": len(artifact.cases),
            "aggregates": artifact.aggregates.model_dump(mode="json"),
            "judge_vs_human_agreement": (
                artifact.judge_vs_human_agreement.model_dump(mode="json")
                if artifact.judge_vs_human_agreement
                else None
            ),
        }
        print(json.dumps(summary, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
