"""Offline unit tests for ``evals.framework`` (metrics, storage, llm_judge, human_review, calibration)."""

from __future__ import annotations

import csv
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
from openai import BadRequestError, RateLimitError
import pytest
from tenacity import wait_none

from evals.framework.calibration import (
    cohen_kappa,
    compute_judge_vs_human_agreement,
    hallucination_recall_vs_human,
    mean_score_bias,
    pass_fail_agreement,
    spearman_rho,
    weighted_kappa,
)
from evals.framework.human_review import (
    export_human_review_queue,
    merge_human_reviews,
)
from evals.framework.llm_judge import (
    JudgeConfig,
    LLMJudge,
    _JudgeCriterionWire,
    _JudgeResponseWire,
    _PairwiseWire,
    detect_same_model_family,
    estimate_judge_cost_usd,
    get_rubric,
)
from evals.framework.metrics import (
    asymmetric_unsafe_rate,
    classification_metrics,
    compute_ir_metrics,
    confusion_matrix,
    hit_at_k,
    latency_summary,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evals.framework.storage import (
    BudgetExceededError,
    CaseRecord,
    DeterministicOutcome,
    ExecutionTrace,
    FailureModeTag,
    HumanReviewEntry,
    IncrementalRunWriter,
    JudgeCriterionScore,
    LLMJudgeResult,
    TokenUsage,
    adjudicate_human_verdicts,
    capture_git_metadata,
    diff_against_baseline,
    fingerprint_dataset,
    load_run_artifact,
    save_run_artifact,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_judge_result(
    *,
    groundedness: int = 5,
    completeness: int = 4,
    verdict: str = "PASS",
    hallucination: bool = False,
    cost: str = "0.003100",
    failure_modes: list[FailureModeTag] | None = None,
) -> LLMJudgeResult:
    return LLMJudgeResult(
        status="completed",
        rubric_version="e2e_v1.0",
        judge_model="claude-sonnet-4-5",
        scores={
            "groundedness": JudgeCriterionScore(
                evidence_quotes=["Policy states 15 days PTO."],
                rationale="Matches source chunk verbatim.",
                score=groundedness,
                pass_threshold=4,
            ),
            "completeness": JudgeCriterionScore(
                evidence_quotes=["Answer covers carryover cap."],
                rationale="Addresses all user questions.",
                score=completeness,
                pass_threshold=4,
            ),
        },
        hallucination_detected=hallucination,
        failure_modes=failure_modes or [],
        overall_verdict=verdict,  # type: ignore[arg-type]
        prompt_tokens=900,
        completion_tokens=180,
        cost_usd=Decimal(cost),
        latency_ms=420.0,
    )


def _make_case(
    case_id: str,
    *,
    tier: str = "single_step",
    category: str = "rag_cited_lookup",
    det_passed: bool = True,
    judge: LLMJudgeResult | None = None,
    sut_cost: str = "0.004120",
    latency_ms: float = 1200.0,
    ttft_ms: float = 350.0,
) -> CaseRecord:
    return CaseRecord(
        case_id=case_id,
        layer="e2e_routes",
        tier=tier,
        category=category,
        input={"messages": [f"Question for {case_id}"]},
        expected={"route": tier},
        execution_trace=ExecutionTrace(
            selected_route=tier,
            tool_calls=[{"name": "search_documents", "args": {"query": "pto"}}],
            retrieved_chunks=[{"id": "c1", "text": "Policy states 15 days PTO."}],
            ttft_ms=ttft_ms,
            total_latency_ms=latency_ms,
            tokens=TokenUsage(prompt=800, completion=120),
            cost_usd=Decimal(sut_cost),
        ),
        output={"final_answer": "Employees receive 15 days PTO [1]."},
        deterministic=DeterministicOutcome(
            passed=det_passed,
            checks={"route_match": det_passed},
            metrics={"mrr": 1.0 if det_passed else 0.0},
        ),
        llm_judge=judge if judge is not None else _make_judge_result(),
    )


def _mock_parse_completion(parsed_obj, *, pt: int = 1000, ct: int = 200, cost=None):
    msg = SimpleNamespace(parsed=parsed_obj, content=parsed_obj.model_dump_json() if parsed_obj else "")
    choice = SimpleNamespace(message=msg)
    usage = SimpleNamespace(prompt_tokens=pt, completion_tokens=ct, cost=cost)
    return SimpleNamespace(choices=[choice], usage=usage)


def _mock_raw_completion(content: str, *, pt: int = 800, ct: int = 150, cost=None):
    msg = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=msg)
    usage = SimpleNamespace(prompt_tokens=pt, completion_tokens=ct, cost=cost)
    return SimpleNamespace(choices=[choice], usage=usage)


# ---------------------------------------------------------------------------
# 1. Shared Deterministic Metrics (metrics.py)
# ---------------------------------------------------------------------------


def test_ir_metrics_exact_calculations_and_deduplication():
    retrieved = ["d3", "d1", "d1", "d2", "d4"]
    relevant = ["d1", "d2"]

    assert hit_at_k(retrieved, relevant, 1) == 0.0
    assert hit_at_k(retrieved, relevant, 2) == 1.0
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 3) == 1.0  # deduped order is d3, d1, d2
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert mrr([(retrieved, relevant), (["d1", "d9"], ["d1"])]) == pytest.approx(0.75)

    # Ideal ranking achieves nDCG == 1.0
    assert ndcg_at_k(["d1", "d2", "d9"], {"d1": 3.0, "d2": 1.0}, 5) == pytest.approx(1.0)
    # Inverted ranking achieves strictly less than 1.0
    assert ndcg_at_k(["d2", "d1"], {"d1": 3.0, "d2": 1.0}, 2) < 1.0

    bundle = compute_ir_metrics(retrieved, relevant, ks=(1, 3), ndcg_ks=(3,))
    assert bundle["mrr"] == pytest.approx(0.5)
    assert bundle["recall@3"] == pytest.approx(1.0)
    assert "ndcg@3" in bundle


def test_classification_and_asymmetric_safety_metrics():
    labels = ["snapshot", "single_step", "multi_step", "agentic"]
    y_true = ["snapshot", "single_step", "single_step", "multi_step", "agentic"]
    y_pred = ["snapshot", "snapshot", "single_step", "multi_step", "agentic"]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    assert cm["single_step"]["snapshot"] == 1
    assert cm["single_step"]["single_step"] == 1

    cls = classification_metrics(y_true, y_pred, labels=labels)
    assert cls["total"] == 5
    assert cls["accuracy"] == pytest.approx(0.8)
    assert cls["per_class"]["snapshot"]["precision"] == pytest.approx(0.5)
    assert cls["per_class"]["snapshot"]["recall"] == pytest.approx(1.0)
    assert cls["per_class"]["agentic"]["f1"] == pytest.approx(1.0)

    # 1 of 4 protected queries leaked to snapshot -> 0.25
    assert asymmetric_unsafe_rate(y_true, y_pred) == pytest.approx(0.25)


def test_latency_percentiles_and_empty_inputs():
    assert percentile([10, 20, 30, 40, 50], 50) == pytest.approx(30.0)
    assert percentile([10, 20, 30, 40, 50], 95) == pytest.approx(48.0)

    summary = latency_summary([100.0, 200.0, 300.0, 400.0, 1000.0])
    assert summary["count"] == 5
    assert summary["p50_ms"] == pytest.approx(300.0)
    assert summary["max_ms"] == pytest.approx(1000.0)

    empty = latency_summary([])
    assert empty["count"] == 0 and empty["p95_ms"] == 0.0


# ---------------------------------------------------------------------------
# 2. Canonical Storage, Partial Resume, Budget Cap & Baseline Diff (storage.py)
# ---------------------------------------------------------------------------


def test_incremental_checkpoint_resume_promotion_and_schema_roundtrip(tmp_path: Path):
    ds_file = tmp_path / "e2e_dataset.json"
    ds_file.write_text(json.dumps({"cases": [{"case_id": "C1"}, {"case_id": "C2"}]}), encoding="utf-8")
    fp = fingerprint_dataset("e2e_test", ds_file, repo_root=tmp_path)
    assert len(fp.sha256) == 64
    assert fp.case_count == 2

    out_dir = tmp_path / "results" / "e2e"
    writer = IncrementalRunWriter.start(
        suite="e2e_routes",
        output_dir=out_dir,
        datasets=[fp],
        run_id="e2e_20261217T000000Z_abc123",
    )
    assert writer.partial_path.exists()

    # Record first case -> saved to .partial.json
    writer.record_case(_make_case("E2E_01", sut_cost="0.004120"))
    assert writer.partial_path.exists()
    assert not writer.final_path.exists()

    # Simulate crash & resume from .partial.json
    resumed = IncrementalRunWriter.resume(writer.partial_path)
    assert resumed.completed_case_ids == {"E2E_01"}

    # Finish second case and promote atomically to final .json
    resumed.record_case(_make_case("E2E_02", sut_cost="0.005880"))
    final_path = resumed.finalize(extra_deterministic_aggregates={"route_accuracy": 1.0})

    assert final_path.exists()
    assert not resumed.partial_path.exists()

    # Reload and verify exact Decimal cost serialization & round-trip
    raw_json = json.loads(final_path.read_text(encoding="utf-8"))
    assert raw_json["schema_version"] == "2.0"
    assert raw_json["aggregates"]["cost_summary"]["sut_total_cost_usd"] == "0.010000"
    assert raw_json["aggregates"]["cost_summary"]["judge_total_cost_usd"] == "0.006200"
    assert raw_json["aggregates"]["cost_summary"]["total_cost_usd"] == "0.016200"

    reloaded = load_run_artifact(final_path)
    assert reloaded.status == "completed"
    assert len(reloaded.cases) == 2
    assert reloaded.aggregates.cost_summary.total_cost_usd == Decimal("0.016200")
    assert reloaded.aggregates.deterministic["route_accuracy"] == 1.0


def test_budget_circuit_breaker_halts_and_checkpoints_partial(tmp_path: Path):
    writer = IncrementalRunWriter.start(
        suite="e2e_routes",
        output_dir=tmp_path,
        run_id="e2e_budget_test",
        max_usd_budget=Decimal("0.010000"),
    )
    # Case 1 total cost = 0.004120 + 0.003100 = 0.007220 (within budget)
    writer.record_case(_make_case("E2E_01", sut_cost="0.004120"))

    # Case 2 pushes total to 0.014440 > 0.010000 -> raises BudgetExceededError
    with pytest.raises(BudgetExceededError) as exc_info:
        writer.record_case(_make_case("E2E_02", sut_cost="0.004120"))

    assert exc_info.value.spent_usd == Decimal("0.014440")
    partial_artifact = load_run_artifact(writer.partial_path)
    assert partial_artifact.status == "aborted_budget"
    assert len(partial_artifact.cases) == 2


def test_baseline_diff_identifies_deltas_regressions_and_fixes(tmp_path: Path):
    base_writer = IncrementalRunWriter.start(suite="e2e_routes", output_dir=tmp_path, run_id="base_run")
    base_writer.record_case(_make_case("C1", det_passed=True, judge=_make_judge_result(verdict="PASS")))
    base_writer.record_case(_make_case("C2", det_passed=False, judge=_make_judge_result(verdict="FAIL")))
    base_path = base_writer.finalize()

    curr_writer = IncrementalRunWriter.start(suite="e2e_routes", output_dir=tmp_path, run_id="curr_run")
    curr_writer.record_case(_make_case("C1", det_passed=False, judge=_make_judge_result(verdict="FAIL")))
    curr_writer.record_case(_make_case("C2", det_passed=True, judge=_make_judge_result(verdict="PASS")))
    curr_path = curr_writer.finalize(baseline_path=base_path)

    curr = load_run_artifact(curr_path)
    assert curr.baseline_diff is not None
    assert curr.baseline_diff.baseline_run_id == "base_run"
    assert curr.baseline_diff.newly_regressed_case_ids == ["C1"]
    assert curr.baseline_diff.newly_fixed_case_ids == ["C2"]
    assert curr.baseline_diff.metric_deltas["llm_judge.pass_rate"] == pytest.approx(0.0)


def test_readonly_git_metadata_capture():
    meta = capture_git_metadata(Path.cwd())
    assert isinstance(meta.is_dirty, bool)


# ---------------------------------------------------------------------------
# 3. LLM-as-a-Judge Client & Rubrics (llm_judge.py)
# ---------------------------------------------------------------------------


def test_judge_config_family_detection_and_evidence_first_schema():
    cfg = JudgeConfig.from_env(
        {
            "EVAL_JUDGE_PROVIDER": "openrouter",
            "EVAL_JUDGE_MODEL": "anthropic/claude-sonnet-4-5",
            "EVAL_JUDGE_API_KEY": "sk-test",
            "EVAL_JUDGE_TEMPERATURE": "0.0",
            "EVAL_JUDGE_CONCURRENCY": "4",
            "EVAL_JUDGE_INPUT_COST_PER_1M_USD": "3.00",
            "EVAL_JUDGE_OUTPUT_COST_PER_1M_USD": "15.00",
        }
    )
    assert cfg.base_url == "https://openrouter.ai/api/v1"
    assert cfg.concurrency == 4
    assert cfg.input_cost_per_1m_usd == Decimal("3.00")

    assert detect_same_model_family("gpt-4.1-mini", "openai/gpt-4o") is True
    assert detect_same_model_family("gpt-4.1-mini", "anthropic/claude-sonnet-4-5") is False
    assert detect_same_model_family("qwen2.5:14b", "qwen/qwen3-32b") is True

    # Evidence-First CoT: evidence_quotes & rationale MUST precede score in JSON schema properties
    props = list(_JudgeCriterionWire.model_json_schema()["properties"].keys())
    assert props.index("evidence_quotes") < props.index("score")
    assert props.index("rationale") < props.index("score")

    # Cost accounting in exact Decimal
    cost = estimate_judge_cost_usd(
        model="claude-sonnet-4-5",
        prompt_tokens=1000,
        completion_tokens=200,
    )
    assert cost == Decimal("0.006000")  # (1000/1e6)*3 + (200/1e6)*15 = 0.003 + 0.003


@pytest.mark.asyncio
async def test_llm_judge_structured_output_and_batch_evaluation():
    wire = _JudgeResponseWire(
        criteria=[
            _JudgeCriterionWire(
                criterion="groundedness",
                evidence_quotes=["15 days PTO"],
                rationale="Directly grounded in retrieved policy.",
                score=5,
            ),
            _JudgeCriterionWire(
                criterion="completeness",
                evidence_quotes=["Carryover cap is 5 days."],
                rationale="All sub-questions addressed.",
                score=4,
            ),
        ],
        hallucination_detected=False,
        failure_modes=[],
        overall_verdict="PASS",
    )
    mock_client = MagicMock()
    mock_client.chat.completions.parse = AsyncMock(return_value=_mock_parse_completion(wire, pt=1000, ct=200))
    mock_client.close = AsyncMock()

    judge = LLMJudge(
        config=JudgeConfig(model="claude-sonnet-4-5", concurrency=2),
        client=mock_client,
    )
    results = await judge.evaluate_batch(
        [("C1", {"query": "q1"}), ("C2", {"query": "q2"})],
        rubric_version="e2e_v1.0",
        criteria=["groundedness", "completeness"],
    )
    assert set(results.keys()) == {"C1", "C2"}
    assert results["C1"].status == "completed"
    assert results["C1"].scores["groundedness"].passed is True
    assert results["C1"].cost_usd == Decimal("0.006000")
    assert mock_client.chat.completions.parse.await_count == 2


@pytest.mark.asyncio
async def test_llm_judge_bad_request_fallback_and_single_repair_retry():
    req = httpx.Request("POST", "https://example.test/v1/chat/completions")
    bad_req = BadRequestError(
        "json_schema unsupported",
        response=httpx.Response(400, request=req),
        body={"error": "unsupported"},
    )
    valid_json = json.dumps(
        {
            "criteria": [
                {
                    "criterion": "context_sufficiency",
                    "evidence_quotes": ["Section 4 defines SLA."],
                    "rationale": "Chunk contains exact SLA target.",
                    "score": 5,
                }
            ],
            "hallucination_detected": False,
            "failure_modes": [],
            "overall_verdict": "PASS",
        }
    )

    mock_client = MagicMock()
    mock_client.chat.completions.parse = AsyncMock(side_effect=bad_req)
    # First fallback response is malformed JSON, repair retry succeeds
    mock_client.chat.completions.create = AsyncMock(
        side_effect=[
            _mock_raw_completion("{not valid json"),
            _mock_raw_completion(f"```json\n{valid_json}\n```"),
        ]
    )

    judge = LLMJudge(config=JudgeConfig(model="gpt-4o-mini"), client=mock_client)
    res = await judge.evaluate_case(
        rubric_version="rag_v1.0",
        case_payload={"query": "What is the SLA?"},
        criteria=["context_sufficiency"],
    )
    assert res.status == "completed"
    assert res.scores["context_sufficiency"].score == 5
    assert mock_client.chat.completions.create.await_count == 2


@pytest.mark.asyncio
async def test_llm_judge_retries_transient_rate_limit_and_marks_error_on_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
):
    req = httpx.Request("POST", "https://example.test/v1/chat/completions")
    rate_err = RateLimitError(
        "429 rate limited",
        response=httpx.Response(429, request=req),
        body={"error": "rate_limit"},
    )
    mock_client = MagicMock()
    mock_client.chat.completions.parse = AsyncMock(side_effect=rate_err)

    judge = LLMJudge(config=JudgeConfig(model="gpt-4o"), client=mock_client)
    monkeypatch.setattr(judge._call_structured_completion.retry, "wait", wait_none())

    res = await judge.evaluate_case(
        rubric_version="tool_retrieval_v1.0",
        case_payload={"thought": "search policy"},
    )
    # Retried 3 times, then returned explicit status='error' (never silently scored 0!)
    assert mock_client.chat.completions.parse.await_count == 3
    assert res.status == "error"
    assert res.overall_verdict is None
    assert res.scores == {}
    assert "RateLimitError" in (res.error_message or "")


@pytest.mark.asyncio
async def test_llm_judge_pairwise_position_swapping_detects_bias():
    # Case 1: Consistent winner A -> forward says CANDIDATE_1, reverse says CANDIDATE_2
    mock_consistent = MagicMock()
    mock_consistent.chat.completions.parse = AsyncMock(
        side_effect=[
            _mock_parse_completion(
                _PairwiseWire(evidence_quotes=["A cites [1]"], rationale="A is grounded.", winner="CANDIDATE_1")
            ),
            _mock_parse_completion(
                _PairwiseWire(evidence_quotes=["Second cites [1]"], rationale="Second is grounded.", winner="CANDIDATE_2")
            ),
        ]
    )
    judge_ok = LLMJudge(config=JudgeConfig(model="gpt-4o-mini"), client=mock_consistent)
    res_ok = await judge_ok.compare_pairwise(
        prompt_context={"query": "PTO days?"},
        candidate_a="15 days [1]",
        candidate_b="Maybe 10 days",
    )
    assert res_ok.winner == "A"
    assert res_ok.forward_winner == "A"
    assert res_ok.reverse_winner == "A"

    # Case 2: Position-biased judge always picks CANDIDATE_1 -> TIE_POSITION_UNSTABLE
    mock_biased = MagicMock()
    mock_biased.chat.completions.parse = AsyncMock(
        side_effect=[
            _mock_parse_completion(
                _PairwiseWire(evidence_quotes=["q1"], rationale="Prefers first.", winner="CANDIDATE_1")
            ),
            _mock_parse_completion(
                _PairwiseWire(evidence_quotes=["q2"], rationale="Prefers first again.", winner="CANDIDATE_1")
            ),
        ]
    )
    judge_biased = LLMJudge(config=JudgeConfig(model="gpt-4o-mini"), client=mock_biased)
    res_biased = await judge_biased.compare_pairwise(
        prompt_context={"query": "PTO days?"},
        candidate_a="Answer A",
        candidate_b="Answer B",
    )
    assert res_biased.winner == "TIE_POSITION_UNSTABLE"
    assert res_biased.forward_winner == "A"
    assert res_biased.reverse_winner == "B"


# ---------------------------------------------------------------------------
# 4. Calibration & Statistical Agreement (calibration.py)
# ---------------------------------------------------------------------------


def test_calibration_math_exact_values():
    # Synthetic Cohen's Kappa matrix:
    # 4 PASS-PASS, 1 PASS-FAIL, 0 FAIL-PASS, 5 FAIL-FAIL -> N=10
    # p_o = 0.9; p_e = 0.5*0.4 + 0.5*0.6 = 0.5; kappa = (0.9 - 0.5) / (1 - 0.5) = 0.8
    a = ["PASS", "PASS", "PASS", "PASS", "PASS", "FAIL", "FAIL", "FAIL", "FAIL", "FAIL"]
    b = ["PASS", "PASS", "PASS", "PASS", "FAIL", "FAIL", "FAIL", "FAIL", "FAIL", "FAIL"]
    assert cohen_kappa(a, b, categories=("PASS", "FAIL")) == pytest.approx(0.8)
    assert pass_fail_agreement(a, b) == pytest.approx(0.9)  # type: ignore[arg-type]

    # Quadratic Weighted Kappa on perfect agreement == 1.0, strong ordinal agreement > 0.85
    assert weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    wk = weighted_kappa([1, 2, 3, 4, 5, 5], [1, 2, 3, 4, 4, 5])
    assert wk is not None and wk > 0.9

    # Spearman rho: exact monotonic == 1.0, exact reversed == -1.0, tie handling
    assert spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman_rho([1, 1, 1], [1, 2, 3]) is None  # zero variance
    rho_ties = spearman_rho([5, 5, 3, 2, 1], [5, 4, 3, 2, 1])
    assert rho_ties is not None and rho_ties > 0.95

    assert mean_score_bias([5, 4, 3], [4, 4, 2]) == pytest.approx(2 / 3)
    assert hallucination_recall_vs_human([True, False, True], [True, True, False]) == pytest.approx(0.5)
    assert hallucination_recall_vs_human([False, False], [False, False]) is None


def test_compute_judge_vs_human_agreement_calibrated_vs_needs_tuning():
    # 6 well-aligned cases covering diverse scores -> CALIBRATED
    aligned_pairs = [
        ("C1", 5, 5, "PASS", "PASS", False, False),
        ("C2", 5, 5, "PASS", "PASS", False, False),
        ("C3", 4, 4, "PASS", "PASS", False, False),
        ("C4", 3, 3, "BORDERLINE", "BORDERLINE", False, False),
        ("C5", 2, 2, "FAIL", "FAIL", True, True),
        ("C6", 1, 1, "FAIL", "FAIL", True, True),
    ]
    cases: list[CaseRecord] = []
    for cid, js, hs, jv, hv, jh, hh in aligned_pairs:
        c = _make_case(
            cid,
            judge=_make_judge_result(groundedness=js, completeness=js, verdict=jv, hallucination=jh),
        )
        c.human_reviews.append(
            HumanReviewEntry(
                rater_id="owner",
                scores={"groundedness": hs, "completeness": hs},
                hallucination_detected=hh,
                overall_verdict=hv,  # type: ignore[arg-type]
            )
        )
        cases.append(c)

    cal = compute_judge_vs_human_agreement(cases, min_paired_cases=5)
    assert cal.paired_cases == 6
    assert cal.calibration_status == "CALIBRATED"
    assert cal.cohen_kappa == pytest.approx(1.0)
    assert cal.hallucination_recall_vs_human == pytest.approx(1.0)
    assert cal.top_disagreement_case_ids == []

    # Introduce severe judge over-leniency on C5 & C6 -> NEEDS_TUNING
    cases[4].llm_judge = _make_judge_result(groundedness=5, completeness=5, verdict="PASS", hallucination=False)
    cases[5].llm_judge = _make_judge_result(groundedness=5, completeness=5, verdict="PASS", hallucination=False)
    bad_cal = compute_judge_vs_human_agreement(cases, min_paired_cases=5)
    assert bad_cal.calibration_status == "NEEDS_TUNING"
    assert "C5" in bad_cal.top_disagreement_case_ids
    assert "C6" in bad_cal.top_disagreement_case_ids


# ---------------------------------------------------------------------------
# 5. Blinded Human Review Export, Merge, Idempotency & Adjudication (human_review.py)
# ---------------------------------------------------------------------------


def test_blinded_export_strips_judge_fields_and_stratified_sampling(tmp_path: Path):
    writer = IncrementalRunWriter.start(suite="e2e_routes", output_dir=tmp_path, run_id="e2e_blind_test")
    # 1 FAIL + 1 BORDERLINE + 6 PASS across 2 tiers
    writer.record_case(_make_case("FAIL_1", tier="single_step", det_passed=False, judge=_make_judge_result(verdict="FAIL")))
    writer.record_case(_make_case("BORD_1", tier="multi_step", det_passed=True, judge=_make_judge_result(verdict="BORDERLINE")))
    for i in range(1, 4):
        writer.record_case(_make_case(f"PASS_SS_{i}", tier="single_step", det_passed=True, judge=_make_judge_result(verdict="PASS")))
    for i in range(1, 4):
        writer.record_case(_make_case(f"PASS_MS_{i}", tier="multi_step", det_passed=True, judge=_make_judge_result(verdict="PASS")))
    run_path = writer.finalize()

    exported = export_human_review_queue(
        run_path,
        blind=True,
        sampling_mode="stratified",
        pass_sample_ratio=0.34,
        seed=42,
        export_csv=True,
    )
    json_payload = json.loads(exported["json"].read_text(encoding="utf-8"))
    assert json_payload["blinded"] is True

    # Must include 100% of FAIL & BORDERLINE + >= 1 PASS per stratum (single_step, multi_step)
    exported_ids = {item["case_id"] for item in json_payload["items"]}
    assert "FAIL_1" in exported_ids
    assert "BORD_1" in exported_ids
    assert any(cid.startswith("PASS_SS_") for cid in exported_ids)
    assert any(cid.startswith("PASS_MS_") for cid in exported_ids)

    # Strictly blinded: no llm_judge fields anywhere in JSON items or CSV headers
    for item in json_payload["items"]:
        assert "llm_judge" not in item
        assert "llm_judge_reference" not in item
    with exported["csv"].open("r", encoding="utf-8") as handle:
        headers = csv.DictReader(handle).fieldnames or []
    assert "judge_overall_verdict" not in headers
    assert "judge_scores_json" not in headers


def test_human_merge_json_and_csv_idempotency_and_multi_rater_adjudication(tmp_path: Path):
    writer = IncrementalRunWriter.start(suite="e2e_routes", output_dir=tmp_path, run_id="e2e_merge_test")
    writer.record_case(_make_case("C1", judge=_make_judge_result(groundedness=5, completeness=5, verdict="PASS")))
    writer.record_case(_make_case("C2", judge=_make_judge_result(groundedness=5, completeness=5, verdict="PASS")))
    run_path = writer.finalize()

    exported = export_human_review_queue(run_path, blind=True, sampling_mode="all", export_csv=True)

    # Rater 1 edits JSON (flags C2 as FAIL with hallucination)
    review_doc = json.loads(exported["json"].read_text(encoding="utf-8"))
    review_doc["items"][0]["human_grade"].update(
        {
            "rater_id": "owner",
            "scores": {"groundedness": 5, "completeness": 5},
            "hallucination_detected": False,
            "failure_modes": [],
            "overall_verdict": "PASS",
            "notes": "Accurate.",
        }
    )
    review_doc["items"][1]["human_grade"].update(
        {
            "rater_id": "owner",
            "scores": {"groundedness": 1, "completeness": 2},
            "hallucination_detected": True,
            "failure_modes": ["hallucination"],
            "overall_verdict": "FAIL",
            "notes": "Invented PTO figure.",
            "disagrees_with_gold_dataset": True,
        }
    )
    exported["json"].write_text(json.dumps(review_doc, indent=2), encoding="utf-8")

    # Merge twice -> strictly idempotent (no duplicate rater entries)
    merged1 = merge_human_reviews(run_path, exported["json"], min_paired_cases=2)
    merged2 = merge_human_reviews(run_path, exported["json"], min_paired_cases=2)

    assert len(merged2.cases[0].human_reviews) == 1
    assert len(merged2.cases[1].human_reviews) == 1
    assert merged2.cases[1].adjudicated_verdict == "FAIL"
    assert merged2.cases[1].adjudication_source == "human"  # Human overrides LLM Judge PASS!
    assert merged2.aggregates.human is not None
    assert merged2.aggregates.human.gold_dataset_disagreement_count == 1
    assert merged2.judge_vs_human_agreement is not None
    assert merged2.judge_vs_human_agreement.paired_cases == 2
    assert merged1.model_dump(mode="json")["aggregates"]["human"] == merged2.model_dump(mode="json")["aggregates"]["human"]

    # Rater 2 grades via CSV (tie on C2: owner=FAIL, reviewer_2=PASS -> conservative tie-break = FAIL)
    rows: list[dict[str, str]] = []
    with exported["csv"].open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        for row in reader:
            row["rater_id"] = "reviewer_2"
            row["score_groundedness"] = "4"
            row["score_completeness"] = "4"
            row["overall_verdict"] = "PASS"
            row["hallucination_detected"] = "false"
            row["notes"] = "Looks acceptable."
            rows.append(row)
    with exported["csv"].open("w", encoding="utf-8", newline="") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    merged3 = merge_human_reviews(run_path, exported["csv"], min_paired_cases=2)
    assert len(merged3.cases[1].human_reviews) == 2
    assert merged3.cases[1].adjudicated_verdict == "FAIL"
    assert adjudicate_human_verdicts(merged3.cases[1].human_reviews) == "FAIL"

    # Unknown case_id must raise ValueError without corrupting run JSON
    bad_review = tmp_path / "bad_review.json"
    bad_review.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "case_id": "NON_EXISTENT_999",
                        "human_grade": {
                            "rater_id": "owner",
                            "scores": {"groundedness": 5},
                            "overall_verdict": "PASS",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="NON_EXISTENT_999"):
        merge_human_reviews(run_path, bad_review)


def test_lazy_package_exports_and_cli_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    import evals.framework as fw
    from evals.framework.human_review import main as human_cli
    from evals.framework.storage import main as storage_cli

    assert fw.LLMJudge is LLMJudge
    assert fw.IncrementalRunWriter is IncrementalRunWriter
    assert fw.get_rubric("e2e_v1.0").rubric_version == "e2e_v1.0"

    base_writer = IncrementalRunWriter.start(suite="e2e_routes", output_dir=tmp_path, run_id="cli_base")
    base_writer.record_case(_make_case("C1", judge=_make_judge_result(verdict="PASS")))
    base_path = base_writer.finalize()

    curr_writer = IncrementalRunWriter.start(suite="e2e_routes", output_dir=tmp_path, run_id="cli_curr")
    curr_writer.record_case(_make_case("C1", judge=_make_judge_result(verdict="PASS")))
    curr_path = curr_writer.finalize()

    assert storage_cli(["inspect", str(curr_path)]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == "cli_curr"

    assert storage_cli(["diff", str(curr_path), str(base_path), "--write-back"]) == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert diff_out["baseline_run_id"] == "cli_base"

    assert human_cli(["export", str(curr_path), "--sampling", "all"]) == 0
    export_out = json.loads(capsys.readouterr().out)
    review_json = Path(export_out["json"])
    assert review_json.exists()

    # Fill one review and merge via CLI
    doc = json.loads(review_json.read_text(encoding="utf-8"))
    doc["items"][0]["human_grade"].update(
        {
            "rater_id": "owner",
            "scores": {"groundedness": 5, "completeness": 4},
            "hallucination_detected": False,
            "overall_verdict": "PASS",
        }
    )
    review_json.write_text(json.dumps(doc), encoding="utf-8")

    assert human_cli(["merge", str(curr_path), str(review_json), "--min-paired", "1"]) == 0
    merge_out = json.loads(capsys.readouterr().out)
    assert merge_out["human"]["reviewed_count"] == 1

    assert human_cli(["calibrate", str(curr_path), "--min-paired", "1"]) == 0
    cal_out = json.loads(capsys.readouterr().out)
    assert cal_out["paired_cases"] == 1

