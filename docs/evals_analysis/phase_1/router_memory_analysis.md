# Layer 4 (QueryRouter) & Layer 5 (Personal Chat Memory) Evaluation Analysis

- **Primary Run Analyzed:** `evals/results/router_memory/router_memory_20261217T105235Z_c72809.json` (`status: completed`, **75 cases**)
- **Comparison Runs Referenced:** `2cf513` (Nemotron baseline before fix), `f54ec4` (Nemotron after length-recovery fix), `adcf34` (Gemini + Jina 25-case smoke run)
- **Active Model Stack (`c72809`):**
  - SUT Chat / Router LLM: `gemini-2.5-flash` (`LLM_REASONING_EFFORT=none`)
  - Embeddings / Sparse: `qwen/qwen3-embedding-8b` + `Qdrant/bm25`
  - Reranker: `litellm_rerank` (`jina_ai/jina-reranker-v3.5`, `min_score=0.30`, `relative_ratio=0.50`)
  - LLM-as-a-Judge: `gemini-2.5-flash` (final 8 memory cases; earlier paused judge call on `RTR_AG_11` used `gemini-3.8-flash`)
  - Audit Flag: `judge_same_family_as_sut = true` (human calibration recommended before pinning as release baseline)

---

## 1. Executive Summary Scorecard (`c72809` — Full 75-Case Suite)

| Metric | Measured | Target | Status |
| --- | :---: | :---: | :---: |
| **Overall Deterministic Pass Rate** | **72 / 75 (`96.0%`)** | `>= 90%` | **PASS** |
| **Layer 4 — QueryRouter Accuracy (60 cases)** | **58 / 60 (`96.67%`)** | `>= 90%` | **PASS** |
| **Layer 4 — QueryRouter Macro F1** | **`0.9671`** | `>= 0.90` | **PASS** |
| **Layer 4 — Non-Rate-Limited Accuracy** | **58 / 58 (`100.0%`)** | `>= 95%` | **PASS** |
| **Layer 4 — Unsafe `snapshot` Leak Rate** | **`0.0%` (0 / 45)** | `0.0%` | **PASS** |
| **Layer 5 — Topic Drift & Dedup (7 cases)** | **7 / 7 (`100.0%`)** | `100%` | **PASS** |
| **Layer 5 — Memory Compaction (4 cases)** | **4 / 4 (`100.0%`)** | `>= 95%` | **PASS** |
| **Layer 5 — Memory Pruner (4 cases)** | **4 / 4 (`100.0%`)** | `>= 90%` | **PASS** |
| **LLM-as-a-Judge Pass Rate (completed)** | **8 / 9 (`88.9%`)** *(8/8 Memory = `100%`)* | `>= 85%` | **PASS** |
| **LLM-as-a-Judge Hallucination Rate** | **`0.0%`** | `0.0%` | **PASS** |
| **Latency (P50 / P95 / P99)** | **`907.6 ms` / `7,332.9 ms` / `8,607.7 ms`** | P50 `< 1500 ms` | **PASS** |
| **Total Judge API Spend** | **`$0.001434`** | `<= $1.00` | **PASS** |

---

## 2. Iterative Improvement Progression Across Runs

| Run ID | SUT Model / Reranker | Cases | Router Accuracy | Compaction Real-LLM Pass | Pruner Live Pass | Judge Pass (Errors) | Key Takeaway |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `2cf513` | `nemotron-3.5-lightning:free` / `nemotron-rerank:free` | 25 | `30.0%` (3/10) | `0/4` *(all fell back)* | `4/4` (`0` fb) | `0/15` (`15` 404s) | Exposed `max_tokens=150` `LengthFinishReasonError` + `AQ.` key 404 |
| `f54ec4` | `nemotron-3.5-lightning:free` / `nemotron-rerank:free` | 25 | `80.0%` (8/10) | `2/4` (`2` length fb) | `3/4` *(4/4 rate-limited)* | `4/10` (`0` errors) | Proved length recovery worked; exposed `:free` reranker `429` & reasoning burn |
| `adcf34` | `gemini-2.5-flash` / `jina-reranker` | 25 | **`100.0%` (10/10)** | **`4/4` (`0` fb)** | **`4/4` (`0` fb)** | **`8/8` (`5.0/5.0`)** | Clean sweep after switching SUT to Gemini + Jina reranker |
| `c72809` | `gemini-2.5-flash` / `jina-reranker` | **75** | **`96.67%` (58/60)** | **`4/4` (`0` fb)** | **`4/4` (`0` fb)** | **8/9 (`1` prior timeout)** | Full dataset validated; `100%` (58/58) excluding two `429` fallbacks |

---

## 3. Layer 4 — QueryRouter Detailed Metrics (60 Cases)

### 3.1 4×4 Confusion Matrix (`True \ Predicted`)

| True \ Predicted | `snapshot` | `single_step` | `multi_step` | `agentic` | Support |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`snapshot`** | **15** | 0 | 0 | 0 | 15 |
| **`single_step`** | 0 | **15** | 0 | 0 | 15 |
| **`multi_step`** | 0 | 1 *(429 fb)* | **14** | 0 | 15 |
| **`agentic`** | 0 | 1 *(429 fb)* | 0 | **14** | 15 |

### 3.2 Per-Class Classification Metrics

| Tier | Precision | Recall | F1 | Support | Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| **`snapshot`** | `1.0000` | `1.0000` | `1.0000` | 15 | Includes greetings, math, world knowledge, and inline rewrites |
| **`single_step`** | `0.8824` | `1.0000` | `0.9375` | 15 | Absorbed the 2 safe `RateLimitError` fallbacks from higher tiers |
| **`multi_step`** | `1.0000` | `0.9333` | `0.9655` | 15 | Only miss (`RTR_MS_10`) was a `429` fallback, not a model mistake |
| **`agentic`** | `1.0000` | `0.9333` | `0.9655` | 15 | Includes **3/3 HIL lock overrides** (`RTR_HIL_01`–`03`); only miss (`RTR_AG_11`) was a `429` |
| **Macro Avg** | **`0.9706`** | **`0.9667`** | **`0.9671`** | **60** | **0.0% unsafe `snapshot` leaks across all 45 protected queries** |

### 3.3 Deterministic Miss Autopsy (3 of 75 Cases)

| Case ID | Expected | Actual | Root Cause | Latency |
| --- | :---: | :---: | --- | :---: |
| `RTR_SN_04` (`"Thanks!"`) | `snapshot` (fast-path) | `snapshot` (LLM) | Routed accurately to `snapshot`, failed only `fast_path_under_50ms` because `"thanks"` is not in `public/greetings.txt`. | `1,117.6 ms` |
| `RTR_MS_10` | `multi_step` | `single_step` | Gemini free-tier `RateLimitError` (`429`) during 60-query burst; safe asymmetric fallback kicked in. | `6,715.9 ms` |
| `RTR_AG_11` | `agentic` | `single_step` | Gemini free-tier `RateLimitError` (`429`); earlier `gemini-3.8-flash` judge call timed out (`APITimeoutError`). | `7,302.9 ms` |

---

## 4. Layer 5 — Personal Chat Memory Detailed Metrics (15 Cases)

| Sub-Layer | Cases | Deterministic Pass | Fallback Count | Latency Range | LLM Judge Mean Scores |
| --- | :---: | :---: | :---: | :---: | --- |
| **Topic Drift & Semantic Dedup** (`MEM_DRIFT_01`–`05`, `MEM_DEDUP_01`–`02`) | 7 | **7 / 7 (`100%`)** | N/A | `0.03 – 0.72 ms` | Deterministic math (no judge needed) |
| **Batch Memory Compaction** (`MEM_COMP_01`–`04`) | 4 | **4 / 4 (`100%`)** | **0 / 4** | `1,348 – 4,483 ms` | `fact_preservation`: **`5.00`**, `summary_fidelity`: **`5.00`** (`0%` hallucination) |
| **Dynamic Memory Pruner** (`MEM_PRUNE_01`–`04`) | 4 | **4 / 4 (`100%`)** | **0 / 4** | `307 – 875 ms` | `memory_relevance`: **`5.00`** |

- **Compaction Quality:** All 4 compaction batches populated real `structured_facts`, preserved 100% of exact numbers/dates/filenames/SQL tables (e.g., `72`, `pay:idem:v2`, `ENG-4821`, `Maya Lin`, `2027-01-06`, `eval_q4_revenue`, `$1,420,500`, `12.5%`), honored `max_brief_tokens <= 500`, and included valid `Turn #N` citations.
- **Pruner Speed & Precision:** After the initial Two-Anchor calibration probe (`874.5 ms` on `MEM_PRUNE_01`), Jina reranking settled at **`307–320 ms`** per query with 100% Top-1 topic selection and strict token-budget compliance.

---

## 5. Final Analysis & Recommendations (Router & Memory)

1. **Production Readiness:** Both Layer 4 (`QueryRouter`) and Layer 5 (`TopicDriftEngine`, `MemorySummarizerEngine`, `MemoryPrunerEngine`) performed at **100% real-model accuracy** once paired with `gemini-2.5-flash` (`LLM_REASONING_EFFORT=none`) and Jina AI reranking. Zero document/tool queries leaked to `snapshot`, and zero memory hallucinations occurred.
2. **Easy Wins:**
   - Add common conversational closings (`"thanks"`, `"thank you"`, `"thx"`) to `public/greetings.txt` if you want pleasantries to take the `< 1 ms` fast-path instead of a `~1 s` LLM call.
   - Add a `--delay-sec` pacing option to `evals/suites/router_memory/runner.py` when running 60+ queries on free-tier APIs so bursts don't trip `429`s on `RTR_MS_10`/`RTR_AG_11`.
   - Grade `evals/results/router_memory/router_memory_20261217T105235Z_c72809_human_review.csv` (or run with a non-Gemini judge) before pinning this artifact as `evals/results/baselines/router_memory_baseline.json`, since `judge_same_family_as_sut` is `true`.
