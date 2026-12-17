"""Human vs. LLM-as-a-Judge statistical agreement and calibration diagnostics.

Pure-Python (stdlib-only) implementations of all calibration KPIs from
``.AGENTS.DEVELOPMENT.PLAN/phase_1_evals/01_ai_layers_and_eval_framework.md`` Section 3.4:
- Pass/Fail binary agreement % (target >= 0.85)
- Cohen's Kappa on overall verdicts (target >= 0.70)
- Quadratic Weighted Kappa on 1..5 rubric criteria (target >= 0.75)
- Spearman Rank Correlation with exact midrank tie handling (target >= 0.80)
- Mean Score Bias (judge - human, target abs(bias) <= 0.35)
- Hallucination Recall vs. Human (target >= 0.90)
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from evals.framework.storage import (
    CalibrationStatus,
    CaseRecord,
    JudgeVsHumanAgreement,
    OverallVerdict,
    adjudicate_human_verdicts,
)

# Default Section 3.4 calibration targets
PASS_FAIL_AGREEMENT_MIN: float = 0.85
COHEN_KAPPA_MIN: float = 0.70
WEIGHTED_KAPPA_MIN: float = 0.75
SPEARMAN_RHO_MIN: float = 0.80
MAX_ABS_SCORE_BIAS: float = 0.35
HALLUCINATION_RECALL_MIN: float = 0.90


def pass_fail_agreement(
    judge_verdicts: Sequence[OverallVerdict],
    human_verdicts: Sequence[OverallVerdict],
) -> float | None:
    """Compute binary Pass vs. Non-Pass agreement fraction in ``[0.0, 1.0]``."""
    if len(judge_verdicts) != len(human_verdicts):
        raise ValueError("judge_verdicts and human_verdicts must have equal length.")
    if not judge_verdicts:
        return None
    matches = sum(
        1
        for j, h in zip(judge_verdicts, human_verdicts, strict=True)
        if (j == "PASS") == (h == "PASS")
    )
    return round(matches / len(judge_verdicts), 6)


def cohen_kappa(
    labels_a: Sequence[str],
    labels_b: Sequence[str],
    *,
    categories: Sequence[str] | None = None,
) -> float | None:
    """Compute unweighted Cohen's Kappa (``(p_o - p_e) / (1 - p_e)``).

    When both raters assign the exact same single label to every item (``p_e == 1.0``
    and ``p_o == 1.0``), returns ``1.0``; if ``p_e == 1.0`` with disagreements, returns ``0.0``.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have equal length.")
    n = len(labels_a)
    if n == 0:
        return None

    cats = list(categories) if categories is not None else sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    p_e = sum(
        (sum(1 for a in labels_a if a == c) / n) * (sum(1 for b in labels_b if b == c) / n)
        for c in cats
    )

    denom = 1.0 - p_e
    if math.isclose(denom, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(p_o, 1.0, abs_tol=1e-12) else 0.0
    return round((p_o - p_e) / denom, 6)


def weighted_kappa(
    scores_a: Sequence[int],
    scores_b: Sequence[int],
    *,
    min_score: int = 1,
    max_score: int = 5,
    weights: str = "quadratic",
) -> float | None:
    """Compute linear or quadratic weighted Cohen's Kappa for ordinal rubric scores."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length.")
    if max_score <= min_score:
        raise ValueError("max_score must be greater than min_score.")
    if weights not in {"quadratic", "linear"}:
        raise ValueError("weights must be 'quadratic' or 'linear'.")

    n = len(scores_a)
    if n == 0:
        return None

    span = max_score - min_score
    size = span + 1
    observed = [[0.0] * size for _ in range(size)]
    hist_a = [0.0] * size
    hist_b = [0.0] * size

    for a, b in zip(scores_a, scores_b, strict=True):
        ia = int(a) - min_score
        ib = int(b) - min_score
        if not (0 <= ia < size and 0 <= ib < size):
            raise ValueError(
                f"Scores ({a}, {b}) fall outside [{min_score}, {max_score}]."
            )
        observed[ia][ib] += 1.0
        hist_a[ia] += 1.0
        hist_b[ib] += 1.0

    obs_weighted = 0.0
    exp_weighted = 0.0
    for i in range(size):
        for j in range(size):
            w = ((i - j) / span) ** 2 if weights == "quadratic" else abs(i - j) / span
            o_ij = observed[i][j] / n
            e_ij = (hist_a[i] / n) * (hist_b[j] / n)
            obs_weighted += w * o_ij
            exp_weighted += w * e_ij

    if math.isclose(exp_weighted, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(obs_weighted, 0.0, abs_tol=1e-12) else 0.0
    return round(1.0 - (obs_weighted / exp_weighted), 6)


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Assign 1-indexed midranks for tie-aware Spearman correlation."""
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for pos in range(i, j + 1):
            ranks[indexed[pos][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(
    xs: Sequence[float],
    ys: Sequence[float],
) -> float | None:
    """Compute tie-aware Spearman rank correlation coefficient in ``[-1.0, 1.0]``.

    Returns ``None`` if ``len(xs) < 2`` or either input has zero variance.
    """
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have equal length.")
    n = len(xs)
    if n < 2:
        return None

    rx = _average_ranks([float(x) for x in xs])
    ry = _average_ranks([float(y) for y in ys])
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n

    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry, strict=True))
    var_x = sum((a - mean_x) ** 2 for a in rx)
    var_y = sum((b - mean_y) ** 2 for b in ry)
    denom = math.sqrt(var_x * var_y)
    if math.isclose(denom, 0.0, abs_tol=1e-12):
        return None
    return round(max(-1.0, min(1.0, cov / denom)), 6)


def mean_score_bias(
    judge_scores: Sequence[float],
    human_scores: Sequence[float],
) -> float | None:
    """Compute signed mean bias ``mean(judge_score - human_score)``."""
    if len(judge_scores) != len(human_scores):
        raise ValueError("judge_scores and human_scores must have equal length.")
    if not judge_scores:
        return None
    diffs = [float(j) - float(h) for j, h in zip(judge_scores, human_scores, strict=True)]
    return round(sum(diffs) / len(diffs), 6)


def hallucination_recall_vs_human(
    judge_flags: Sequence[bool],
    human_flags: Sequence[bool],
) -> float | None:
    """Compute recall of LLM-Judge hallucination detection against human ground-truth flags.

    Returns ``None`` when no cases were flagged as hallucinated by human reviewers.
    """
    if len(judge_flags) != len(human_flags):
        raise ValueError("judge_flags and human_flags must have equal length.")
    human_pos = [
        (bool(j), bool(h))
        for j, h in zip(judge_flags, human_flags, strict=True)
        if bool(h)
    ]
    if not human_pos:
        return None
    true_pos = sum(1 for j, _ in human_pos if j)
    return round(true_pos / len(human_pos), 6)


def compute_judge_vs_human_agreement(
    cases: Sequence[CaseRecord],
    *,
    min_paired_cases: int = 5,
    pass_fail_min: float = PASS_FAIL_AGREEMENT_MIN,
    cohen_kappa_min: float = COHEN_KAPPA_MIN,
    weighted_kappa_min: float = WEIGHTED_KAPPA_MIN,
    spearman_rho_min: float = SPEARMAN_RHO_MIN,
    max_abs_bias: float = MAX_ABS_SCORE_BIAS,
    hallucination_recall_min: float = HALLUCINATION_RECALL_MIN,
) -> JudgeVsHumanAgreement:
    """Calculate full Human vs. LLM-as-a-Judge agreement and calibration status across cases."""
    judge_verdicts: list[OverallVerdict] = []
    human_verdicts: list[OverallVerdict] = []
    judge_halluc: list[bool] = []
    human_halluc: list[bool] = []

    criterion_pairs_int: dict[str, tuple[list[int], list[int]]] = {}
    criterion_pairs_float: dict[str, tuple[list[float], list[float]]] = {}
    disagreement_scores: list[tuple[float, str]] = []

    for case in cases:
        if (
            case.llm_judge is None
            or case.llm_judge.status != "completed"
            or case.llm_judge.overall_verdict is None
            or not case.human_reviews
        ):
            continue

        j_verdict = case.llm_judge.overall_verdict
        h_verdict = adjudicate_human_verdicts(case.human_reviews)
        judge_verdicts.append(j_verdict)
        human_verdicts.append(h_verdict)

        j_hal = bool(case.llm_judge.hallucination_detected)
        h_hal = any(r.hallucination_detected for r in case.human_reviews)
        judge_halluc.append(j_hal)
        human_halluc.append(h_hal)

        max_gap = 0.0
        for crit, j_score_obj in case.llm_judge.scores.items():
            h_vals = [r.scores[crit] for r in case.human_reviews if crit in r.scores]
            if not h_vals:
                continue
            h_mean = sum(h_vals) / len(h_vals)
            h_rounded = max(1, min(5, int(round(h_mean))))
            j_list_i, h_list_i = criterion_pairs_int.setdefault(crit, ([], []))
            j_list_i.append(j_score_obj.score)
            h_list_i.append(h_rounded)

            j_list_f, h_list_f = criterion_pairs_float.setdefault(crit, ([], []))
            j_list_f.append(float(j_score_obj.score))
            h_list_f.append(h_mean)

            max_gap = max(max_gap, abs(float(j_score_obj.score) - h_mean))

        verdict_mismatch = j_verdict != h_verdict
        if verdict_mismatch or max_gap >= 2.0 or (j_hal != h_hal):
            severity = max_gap + (2.0 if verdict_mismatch else 0.0) + (2.0 if j_hal != h_hal else 0.0)
            disagreement_scores.append((severity, case.case_id))

    paired = len(judge_verdicts)
    if paired == 0:
        return JudgeVsHumanAgreement(
            paired_cases=0,
            calibration_status="INSUFFICIENT_DATA",
        )

    pf_agr = pass_fail_agreement(judge_verdicts, human_verdicts)
    ck = cohen_kappa(
        judge_verdicts,
        human_verdicts,
        categories=("PASS", "BORDERLINE", "FAIL"),
    )
    hal_recall = hallucination_recall_vs_human(judge_halluc, human_halluc)

    wk_by_crit: dict[str, float | None] = {}
    rho_by_crit: dict[str, float | None] = {}
    bias_by_crit: dict[str, float] = {}

    for crit in sorted(criterion_pairs_int):
        j_int, h_int = criterion_pairs_int[crit]
        j_flt, h_flt = criterion_pairs_float[crit]
        wk_by_crit[crit] = weighted_kappa(j_int, h_int, min_score=1, max_score=5, weights="quadratic")
        rho_by_crit[crit] = spearman_rho(j_flt, h_flt)
        bias_val = mean_score_bias(j_flt, h_flt)
        if bias_val is not None:
            bias_by_crit[crit] = bias_val

    threshold_checks: dict[str, bool] = {}
    if pf_agr is not None:
        threshold_checks["pass_fail_agreement"] = pf_agr >= pass_fail_min
    if ck is not None:
        threshold_checks["cohen_kappa"] = ck >= cohen_kappa_min
    for crit, val in wk_by_crit.items():
        if val is not None:
            threshold_checks[f"weighted_kappa.{crit}"] = val >= weighted_kappa_min
    for crit, val in rho_by_crit.items():
        if val is not None:
            threshold_checks[f"spearman_rho.{crit}"] = val >= spearman_rho_min
    for crit, val in bias_by_crit.items():
        threshold_checks[f"mean_score_bias.{crit}"] = abs(val) <= max_abs_bias
    if hal_recall is not None:
        threshold_checks["hallucination_recall_vs_human"] = hal_recall >= hallucination_recall_min

    if paired < min_paired_cases:
        status: CalibrationStatus = "INSUFFICIENT_DATA"
    elif threshold_checks and all(threshold_checks.values()):
        status = "CALIBRATED"
    else:
        status = "NEEDS_TUNING"

    disagreement_scores.sort(key=lambda item: (-item[0], item[1]))
    top_disagreements = [cid for _, cid in disagreement_scores]

    return JudgeVsHumanAgreement(
        paired_cases=paired,
        pass_fail_agreement=pf_agr,
        cohen_kappa=ck,
        weighted_kappa_by_criterion=wk_by_crit,
        spearman_rho_by_criterion=rho_by_crit,
        mean_score_bias_judge_minus_human=bias_by_crit,
        hallucination_recall_vs_human=hal_recall,
        threshold_checks=threshold_checks,
        top_disagreement_case_ids=top_disagreements,
        calibration_status=status,
    )
