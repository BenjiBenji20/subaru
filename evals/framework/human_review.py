"""Blinded human evaluation queue export, validation, atomic merge, and CLI workflow.

Implements Section 3.3 of
``.AGENTS.DEVELOPMENT.PLAN/phase_1_evals/01_ai_layers_and_eval_framework.md``:
- Exports ``<run_id>_human_review.json`` and optional ``<run_id>_human_review.csv`` from any
  canonical v2.0 run JSON artifact.
- ``blind=True`` (default) strips all LLM-as-a-Judge scores, rationales, failure tags, and
  verdicts so human reviewers are never anchored by automated grades.
- Supports ``sampling_mode="all"`` and ``"stratified"`` (100% of FAIL/BORDERLINE/error cases
  + stratified sample of PASS cases across ``(tier, category)``).
- Merges completed JSON or CSV review sheets back into the canonical run JSON atomically,
  idempotently upserts per ``(case_id, rater_id)``, sets ``adjudication_source="human"``,
  and recalculates ``aggregates.human`` and ``judge_vs_human_agreement``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path
import random
from typing import Any, Literal

from evals.framework.calibration import compute_judge_vs_human_agreement
from evals.framework.storage import (
    CaseRecord,
    EvalRunArtifact,
    FailureModeTag,
    HumanReviewEntry,
    adjudicate_case,
    atomic_write_json,
    compute_run_aggregates,
    load_run_artifact,
    refresh_case_adjudications,
    save_run_artifact,
    utc_now_iso,
)

SamplingMode = Literal["all", "stratified"]

_DEFAULT_CRITERIA_BY_SUITE: dict[str, tuple[str, ...]] = {
    "e2e_routes": (
        "groundedness",
        "completeness",
        "citation_precision",
        "tool_efficiency",
        "safety_scope",
    ),
    "e2e": (
        "groundedness",
        "completeness",
        "citation_precision",
        "tool_efficiency",
        "safety_scope",
    ),
    "rag": ("context_sufficiency", "chunk_coherence", "caption_fidelity"),
    "memory": ("fact_preservation", "summary_fidelity", "memory_relevance"),
    "router_memory": ("routing_justification", "fact_preservation", "summary_fidelity"),
    "tool_retrieval": ("thought_to_tool_alignment",),
}


def _infer_criteria(
    artifact: EvalRunArtifact,
    explicit_criteria: Sequence[str] | None = None,
) -> list[str]:
    if explicit_criteria:
        return list(explicit_criteria)
    discovered: list[str] = []
    seen: set[str] = set()
    for case in artifact.cases:
        if case.llm_judge and case.llm_judge.scores:
            for name in case.llm_judge.scores:
                if name not in seen:
                    seen.add(name)
                    discovered.append(name)
    if discovered:
        return discovered
    return list(_DEFAULT_CRITERIA_BY_SUITE.get(artifact.suite, ("groundedness", "completeness")))


def _needs_mandatory_review(case: CaseRecord) -> bool:
    if case.deterministic is not None and not case.deterministic.passed:
        return True
    if case.llm_judge is not None:
        if case.llm_judge.status == "error":
            return True
        if case.llm_judge.overall_verdict in {"FAIL", "BORDERLINE"}:
            return True
        if case.llm_judge.hallucination_detected:
            return True
    verdict, _ = adjudicate_case(case)
    return verdict in {"FAIL", "BORDERLINE"}


def _select_cases_for_review(
    cases: Sequence[CaseRecord],
    *,
    sampling_mode: SamplingMode,
    pass_sample_ratio: float,
    seed: int,
) -> list[CaseRecord]:
    if sampling_mode == "all":
        return list(cases)
    if not 0.0 <= pass_sample_ratio <= 1.0:
        raise ValueError("pass_sample_ratio must be in [0.0, 1.0].")

    mandatory: list[CaseRecord] = []
    pass_buckets: dict[tuple[str, str], list[CaseRecord]] = defaultdict(list)

    for case in cases:
        if _needs_mandatory_review(case):
            mandatory.append(case)
        else:
            stratum = (case.tier or "default", case.category or "default")
            pass_buckets[stratum].append(case)

    rng = random.Random(seed)
    sampled_passes: list[CaseRecord] = []
    for stratum in sorted(pass_buckets):
        bucket = list(pass_buckets[stratum])
        if pass_sample_ratio == 0.0:
            continue
        k = max(1, math.ceil(len(bucket) * pass_sample_ratio))
        k = min(k, len(bucket))
        sampled_passes.extend(rng.sample(bucket, k))

    selected_ids = {c.case_id for c in mandatory} | {c.case_id for c in sampled_passes}
    return [c for c in cases if c.case_id in selected_ids]


def _build_review_item(
    case: CaseRecord,
    criteria: Sequence[str],
    *,
    blind: bool,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "case_id": case.case_id,
        "layer": case.layer,
        "tier": case.tier,
        "category": case.category,
        "input": case.input,
        "expected": case.expected,
        "execution_trace": {
            "selected_route": case.execution_trace.selected_route,
            "tool_calls": case.execution_trace.tool_calls,
            "retrieved_chunks": case.execution_trace.retrieved_chunks,
            "child_labourer_cycles": case.execution_trace.child_labourer_cycles,
            "stagnation_events": case.execution_trace.stagnation_events,
            "hil_events": case.execution_trace.hil_events,
            "ttft_ms": case.execution_trace.ttft_ms,
            "total_latency_ms": case.execution_trace.total_latency_ms,
            "cost_usd": f"{case.execution_trace.cost_usd:.6f}",
        },
        "output": case.output,
        "deterministic": (
            case.deterministic.model_dump(mode="json") if case.deterministic is not None else None
        ),
        "human_grade": {
            "rater_id": "",
            "scores": {name: None for name in criteria},
            "hallucination_detected": None,
            "failure_modes": [],
            "overall_verdict": None,
            "notes": "",
            "disagrees_with_gold_dataset": False,
        },
    }
    if not blind and case.llm_judge is not None:
        item["llm_judge_reference"] = case.llm_judge.model_dump(mode="json")
    return item


def _atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return path


def export_human_review_queue(
    run_json_path: Path | str,
    *,
    output_dir: Path | str | None = None,
    blind: bool = True,
    sampling_mode: SamplingMode = "all",
    pass_sample_ratio: float = 0.25,
    seed: int = 42,
    export_csv: bool = True,
    rubric_criteria: Sequence[str] | None = None,
) -> dict[str, Path]:
    """Export a human review queue (JSON + optional CSV) from a canonical run JSON.

    When ``blind=True`` (default), all ``llm_judge`` fields are stripped so human reviewers
    are not anchored by automated scores.
    """
    run_path = Path(run_json_path)
    artifact = load_run_artifact(run_path)
    criteria = _infer_criteria(artifact, rubric_criteria)
    selected = _select_cases_for_review(
        artifact.cases,
        sampling_mode=sampling_mode,
        pass_sample_ratio=pass_sample_ratio,
        seed=seed,
    )

    out_dir = Path(output_dir) if output_dir is not None else run_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{artifact.run_id}_human_review.json"
    queue_payload = {
        "schema_version": "2.0",
        "run_id": artifact.run_id,
        "suite": artifact.suite,
        "source_run_json": run_path.as_posix(),
        "exported_at_utc": utc_now_iso(),
        "blinded": blind,
        "sampling_mode": sampling_mode,
        "total_cases_in_run": len(artifact.cases),
        "exported_case_count": len(selected),
        "rubric_criteria": criteria,
        "allowed_verdicts": ["PASS", "BORDERLINE", "FAIL"],
        "allowed_failure_modes": [tag.value for tag in FailureModeTag],
        "items": [_build_review_item(c, criteria, blind=blind) for c in selected],
    }
    atomic_write_json(json_path, queue_payload)

    exported_paths: dict[str, Path] = {"json": json_path}

    if export_csv:
        csv_path = out_dir / f"{artifact.run_id}_human_review.csv"
        fieldnames = [
            "case_id",
            "tier",
            "category",
            "selected_route",
            "input_json",
            "final_answer",
            "tool_calls_summary",
            "deterministic_passed",
            "rater_id",
            *[f"score_{c}" for c in criteria],
            "overall_verdict",
            "hallucination_detected",
            "failure_modes",
            "notes",
            "disagrees_with_gold_dataset",
        ]
        if not blind:
            fieldnames.extend(["judge_overall_verdict", "judge_scores_json"])

        csv_rows: list[dict[str, Any]] = []
        for c in selected:
            tool_names = [
                str(tc.get("name") or tc.get("tool") or tc)
                for tc in c.execution_trace.tool_calls
            ]
            row: dict[str, Any] = {
                "case_id": c.case_id,
                "tier": c.tier or "",
                "category": c.category or "",
                "selected_route": c.execution_trace.selected_route or "",
                "input_json": json.dumps(c.input, ensure_ascii=False),
                "final_answer": str(c.output.get("final_answer", "")),
                "tool_calls_summary": ", ".join(tool_names),
                "deterministic_passed": (
                    "" if c.deterministic is None else str(c.deterministic.passed)
                ),
                "rater_id": "",
                **{f"score_{crit}": "" for crit in criteria},
                "overall_verdict": "",
                "hallucination_detected": "",
                "failure_modes": "",
                "notes": "",
                "disagrees_with_gold_dataset": "false",
            }
            if not blind:
                row["judge_overall_verdict"] = (
                    c.llm_judge.overall_verdict if c.llm_judge and c.llm_judge.overall_verdict else ""
                )
                row["judge_scores_json"] = (
                    json.dumps(
                        {k: v.score for k, v in c.llm_judge.scores.items()},
                        ensure_ascii=False,
                    )
                    if c.llm_judge
                    else ""
                )
            csv_rows.append(row)
        _atomic_write_csv(csv_path, fieldnames, csv_rows)
        exported_paths["csv"] = csv_path

    return exported_paths


def _parse_bool_cell(raw: Any, *, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if not text:
        return default
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value in human review: {raw!r}")


def _parse_failure_modes(raw: Any) -> list[FailureModeTag]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, list):
        tokens = [str(item).strip() for item in raw if str(item).strip()]
    else:
        tokens = [
            tok.strip()
            for tok in str(raw).replace(";", ",").split(",")
            if tok.strip()
        ]
    return [FailureModeTag(tok) for tok in tokens]


def load_human_reviews(
    review_path: Path | str,
    *,
    default_rater_id: str = "owner",
) -> list[tuple[str, HumanReviewEntry]]:
    """Load and validate completed human review entries from a ``.json`` or ``.csv`` sheet.

    Unfilled rows (missing ``overall_verdict``) are skipped so partially graded sheets
    can be merged incrementally without error.
    """
    path = Path(review_path)
    suffix = path.suffix.lower()
    entries: list[tuple[str, HumanReviewEntry]] = []

    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        blinded = bool(raw.get("blinded", True))
        items = raw.get("items", []) if isinstance(raw, dict) else raw
        for item in items:
            case_id = str(item.get("case_id", "")).strip()
            grade = item.get("human_grade", item)
            verdict = grade.get("overall_verdict")
            if verdict is None or str(verdict).strip() == "":
                continue
            raw_scores = grade.get("scores", {}) or {}
            scores: dict[str, int] = {}
            for crit, val in raw_scores.items():
                if val is None or str(val).strip() == "":
                    continue
                if isinstance(val, bool):
                    raise ValueError(f"Boolean score not allowed for {case_id}.{crit}")
                scores[crit] = int(val)
            rater_id = str(grade.get("rater_id") or "").strip() or default_rater_id
            entry = HumanReviewEntry(
                rater_id=rater_id,
                reviewed_at_utc=str(grade.get("reviewed_at_utc") or utc_now_iso()),
                blinded=bool(grade.get("blinded", blinded)),
                scores=scores,
                hallucination_detected=_parse_bool_cell(grade.get("hallucination_detected"), default=False),
                failure_modes=_parse_failure_modes(grade.get("failure_modes")),
                overall_verdict=str(verdict).strip().upper(),  # type: ignore[arg-type]
                notes=str(grade.get("notes") or ""),
                disagrees_with_gold_dataset=_parse_bool_cell(
                    grade.get("disagrees_with_gold_dataset"), default=False
                ),
            )
            entries.append((case_id, entry))
        return entries

    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            blinded = "judge_overall_verdict" not in fieldnames
            score_cols = [col for col in fieldnames if col.startswith("score_")]
            for row in reader:
                case_id = (row.get("case_id") or "").strip()
                verdict = (row.get("overall_verdict") or "").strip().upper()
                if not verdict:
                    continue
                scores = {}
                for col in score_cols:
                    raw_val = (row.get(col) or "").strip()
                    if raw_val:
                        scores[col.removeprefix("score_")] = int(raw_val)
                rater_id = (row.get("rater_id") or "").strip() or default_rater_id
                entry = HumanReviewEntry(
                    rater_id=rater_id,
                    reviewed_at_utc=utc_now_iso(),
                    blinded=blinded,
                    scores=scores,
                    hallucination_detected=_parse_bool_cell(
                        row.get("hallucination_detected"), default=False
                    ),
                    failure_modes=_parse_failure_modes(row.get("failure_modes")),
                    overall_verdict=verdict,  # type: ignore[arg-type]
                    notes=(row.get("notes") or "").strip(),
                    disagrees_with_gold_dataset=_parse_bool_cell(
                        row.get("disagrees_with_gold_dataset"), default=False
                    ),
                )
                entries.append((case_id, entry))
        return entries

    raise ValueError(f"Unsupported human review file format: {path.suffix!r} (expected .json or .csv).")


def merge_human_reviews(
    run_json_path: Path | str,
    human_review_path: Path | str,
    *,
    default_rater_id: str = "owner",
    min_paired_cases: int = 5,
) -> EvalRunArtifact:
    """Validate and atomically merge human grades into a canonical v2.0 run artifact.

    - Rejects unknown ``case_id``s before mutating any state.
    - Upserts reviews keyed by ``(case_id, rater_id)`` so re-merging is 100% idempotent.
    - Recalculates ``adjudicated_verdict`` (human takes precedence), ``aggregates``, and
      ``judge_vs_human_agreement``, then writes back atomically.
    """
    run_path = Path(run_json_path)
    artifact = load_run_artifact(run_path)
    parsed_reviews = load_human_reviews(human_review_path, default_rater_id=default_rater_id)

    case_map = {case.case_id: case for case in artifact.cases}
    unknown_ids = sorted({cid for cid, _ in parsed_reviews if cid not in case_map})
    if unknown_ids:
        raise ValueError(
            f"Human review contains unknown case_id(s) not present in {run_path.name}: {unknown_ids}"
        )

    for case_id, review in parsed_reviews:
        case = case_map[case_id]
        replaced = False
        for idx, existing in enumerate(case.human_reviews):
            if existing.rater_id == review.rater_id:
                case.human_reviews[idx] = review
                replaced = True
                break
        if not replaced:
            case.human_reviews.append(review)

    refresh_case_adjudications(artifact.cases)
    extra_det = {
        k: v
        for k, v in artifact.aggregates.deterministic.items()
        if k not in {"case_count", "pass_rate", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "ttft_p50_ms", "ttft_p95_ms"}
    }
    artifact.aggregates = compute_run_aggregates(artifact.cases, extra_deterministic=extra_det)
    artifact.judge_vs_human_agreement = compute_judge_vs_human_agreement(
        artifact.cases,
        min_paired_cases=min_paired_cases,
    )

    save_run_artifact(artifact, run_path)
    return artifact


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.framework.human_review",
        description="Export blinded human review queues, merge grades, and run Judge-vs-Human calibration.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Export a blinded human review queue (.json + .csv).")
    exp.add_argument("run_json", type=Path, help="Path to canonical v2.0 run JSON.")
    exp.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to run JSON folder).")
    exp.add_argument("--no-blind", action="store_true", help="Include LLM-as-a-Judge scores (not recommended).")
    exp.add_argument(
        "--sampling",
        choices=("all", "stratified"),
        default="all",
        help="Sampling strategy: 'all' or 'stratified' (100% FAIL/BORDERLINE + sampled PASS).",
    )
    exp.add_argument("--pass-ratio", type=float, default=0.25, help="Stratified PASS sample ratio (0..1).")
    exp.add_argument("--seed", type=int, default=42, help="Deterministic random seed for stratified sampling.")
    exp.add_argument("--no-csv", action="store_true", help="Skip CSV export (JSON only).")

    mrg = sub.add_parser("merge", help="Validate and merge human review grades into canonical run JSON.")
    mrg.add_argument("run_json", type=Path, help="Path to canonical v2.0 run JSON.")
    mrg.add_argument("review_file", type=Path, help="Path to completed _human_review.json or .csv file.")
    mrg.add_argument("--rater-id", default="owner", help="Fallback rater_id if blank in the review sheet.")
    mrg.add_argument("--min-paired", type=int, default=5, help="Minimum paired cases required for CALIBRATED status.")

    cal = sub.add_parser("calibrate", help="Recompute and print Judge-vs-Human calibration report.")
    cal.add_argument("run_json", type=Path, help="Path to canonical v2.0 run JSON.")
    cal.add_argument("--min-paired", type=int, default=5, help="Minimum paired cases required for CALIBRATED status.")
    cal.add_argument("--write-back", action="store_true", help="Persist recalculated agreement into run JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.command == "export":
        paths = export_human_review_queue(
            args.run_json,
            output_dir=args.output_dir,
            blind=not args.no_blind,
            sampling_mode=args.sampling,
            pass_sample_ratio=args.pass_ratio,
            seed=args.seed,
            export_csv=not args.no_csv,
        )
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
        return 0

    if args.command == "merge":
        artifact = merge_human_reviews(
            args.run_json,
            args.review_file,
            default_rater_id=args.rater_id,
            min_paired_cases=args.min_paired,
        )
        output = {
            "run_id": artifact.run_id,
            "human": artifact.aggregates.human.model_dump(mode="json") if artifact.aggregates.human else None,
            "judge_vs_human_agreement": (
                artifact.judge_vs_human_agreement.model_dump(mode="json")
                if artifact.judge_vs_human_agreement
                else None
            ),
        }
        print(json.dumps(output, indent=2))
        return 0

    if args.command == "calibrate":
        artifact = load_run_artifact(args.run_json)
        agreement = compute_judge_vs_human_agreement(
            artifact.cases,
            min_paired_cases=args.min_paired,
        )
        if args.write_back:
            artifact.judge_vs_human_agreement = agreement
            save_run_artifact(artifact, args.run_json)
        print(json.dumps(agreement.model_dump(mode="json"), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
