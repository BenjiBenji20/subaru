# Conversational Memory Pipeline (Lightweight Topic Buckets)

The **Topic Bucket Memory Pipeline** manages short-term and long-term conversational memory for Phase 1 personal chats. Rather than maintaining a complex turn-to-turn knowledge graph or cramming an entire thread into one flat rolling summary, every conversation organizes turns into a lightweight two-level hierarchy (**Conversation → Topic Buckets → Turns**) across **PostgreSQL** (durable source of truth), **Redis** (hot 24h cache), and **Qdrant** (hybrid semantic + keyword recall).

```mermaid
flowchart LR
    Q["User Query"] --> R{"Route"}

    R -- "snapshot" --> SNAP["Redis Fast-Path\n(Focus Topic Brief + Last 3 Summaries)"]
    SNAP --> LLM["Main LLM"]

    R -- "single_step /\nmulti_step / agentic" --> PAR["Parallel Memory Fetch\n(Scoped to conversation_id)"]
    PAR --> REC["Redis / PG\n(Last 3 Recent Turns)"]
    PAR --> QDR["Qdrant Hybrid RRF\n(Topics + Older Turns)"]
    QDR --> PRUNE["Two-Anchor Reranker +\nDynamic Top-K Pruning"]
    REC --> LLM
    PRUNE --> LLM
    LLM -. "Need exact detail?" .-> INSP["inspect_prev_turns\n(Redis -> PG Fallback)"]
    INSP -.-> LLM

    LLM --> SAVE["Sync Commit\n(chat.messages)"]
    SAVE -. "BackgroundTask" .-> BG["Single Summarizer Call\n(Hysteresis + Topic Upsert + Dedup)"]
    BG -.-> STORE["Postgres -> Qdrant -> Redis\n(Cold-Archive Untouched Topics)"]
```

---

## 1. Overview

**Source & Schema:** `src/modules/personal_chat/model_memory/personal_chat/model.py` (`memory.conversation_topics`, `memory.memory_turns`, `memory.memory_turn_topics`), `src/modules/mcp_server/turn_memory/tool.py` (`inspect_prev_turns`)

Memory is split cleanly into three storage responsibilities—all strictly scoped to the active `conversation_id` (Phase 2 multi-user workspace channels will use a separate, isolated memory design):

| Store | Responsibility | Key Properties |
| --- | --- | --- |
| **PostgreSQL (`memory` schema)** | Durable source of truth | Stores unlimited `conversation_topics`, unlimited `memory_turns` (linked by FK to `chat.messages`—no raw text duplication), and `memory_turn_topics` bridge links |
| **Qdrant (`memory_{user_id}`)** | Long-term semantic & keyword recall | Hybrid `dense` + `bm25` vectors for both topic briefs (`record_type="topic"`) and turn summaries (`record_type="turn"`), filtered by `conversation_id` and `is_active_branch=true` |
| **Redis (24h TTL)** | Sub-5ms hot working cache & write lock | Caches the active focus topic brief, last 3 recent turns, `TurnDetail` entries for `inspect_prev_turns`, and a per-conversation lock (`memory:lock:{conv_id}`); falls back to Postgres on cache miss |

**LangGraph Boundary:** When `multi_step` or `agentic` routes execute inside LangGraph, LangGraph owns **per-run workflow state and HIL pause/resume checkpoints** only. Long-term conversational memory lives exclusively in Postgres, Qdrant, and Redis so Message Branching, Copy-on-Fork, and topic recall remain queryable and unbloated.

---

## 2. Problems It Solves

Standard chat memory designs break down quickly during real multi-topic office sessions:

| Failure Mode in Traditional Memory | How Lightweight Topic Buckets Solve It |
| --- | --- |
| **Sliding Window Amnesia & Drift:** Pivoting from *Memory Design* (Turns 1–4) to *Window Viewport* (Turns 5–7) pushes *Memory Design* completely out of a 3-turn window. | Returning to *Memory Design* on Turn 8 matches **Topic Bucket 1** in Qdrant and restores its clean summary + relevant turns without *Window Viewport* noise. |
| **Single Rolling Summary Bloat & Dilution:** Cramming 50+ turns across unrelated topics into one summary either explodes token usage or drops critical decisions/numbers. | Each topic maintains its own **bounded Living Topic Brief (~500 tokens)** prioritizing Key Facts, User Preferences/Rules, Decisions/Approvals, Open Items, Exact Identifiers/Numbers, Superseded Facts, and Active Working Context—while all individual turns remain searchable in Qdrant underneath. |
| **Full Topic Graph Complexity & Drift:** Letting an LLM maintain turn-to-turn graph edges adds extra hot-path LLM calls, cyclic/fragmented graphs, and brittle branch handling. | A flat 2-level relational structure (`Topic ← Turn`) with a background **Topic Upsert** (hysteresis + `>= 0.85` semantic dedup gate + optional `secondary` bridge link in `memory_turn_topics`) delivers block-level recall with **zero graph edges** and **zero extra hot-path LLM calls**. |
| **Unbounded Growth Over Long Threads:** Dumping all topic titles into a classifier or keeping every old topic in Redis does not scale. | Qdrant pre-filters background upsert candidates to **max 4 topics** (`current_focus` + top 3 nearest), and topics untouched for 50+ turns are **cold-archived** (`is_active = false`—evicted from Redis, still searchable in Qdrant). |
| **Lossy Compression vs. Exact Recall:** Summarizing away exact code, SQL, or numbers breaks follow-up edits. | Working routes receive a compact `TurnPointer` menu alongside inline `(Turn #N)` references in the Topic Brief; when exact wording/numbers are needed, the model calls **`inspect_prev_turns(turn_ids)`** (`Redis -> Postgres` read-through fallback). |

---

## 3. Route-Aware Memory Budgets

Different routes pay only for the memory depth they actually need:

- **`snapshot` (Ultra-Fast):** Reads the current focus Topic Brief + last 3 compact turn summaries directly from Redis (~2ms, Postgres fallback on miss). **Zero Qdrant searches and zero reranking.**
- **`single_step` / `multi_step` / `agentic` (Grounded Work):** Runs memory retrieval **in parallel (`asyncio.gather`)** with RAG document retrieval, injecting:
  1. **0–2 dynamically pruned Topic Briefs** (~500 tokens max each)
  2. **Last 3 recent turns** (immediate conversational continuity)
  3. **0–5 dynamically pruned `TurnPointer` previews** (older matching turns, excluding the last 3 turn IDs)

---

## 4. Reusing Dynamic Top-K Pruning (and Why We Applied It)

**Reuses:** Two-Anchor Score Normalization & Dynamic Top-K Pruning from [retrieval-pipeline.md](./retrieval-pipeline.md) (`src/modules/rag/retriever/document_reranker.py`, `src/modules/rag/retriever/calibration.py`).

### Why We Decided to Apply It to Memory

Fixed `top_k` retrieval creates the exact same precision problem in conversational memory as it does in document RAG—and often worse, because irrelevant past turns actively confuse the model about what the user is currently asking:

1. **Clean Slate on Brand-New Topics (`min_score` Floor):** When a user abruptly pivots to a brand-new subject (e.g., *Window Viewport* mid-*Memory* chat), a fixed `top_k=2` forces old *Memory* topics into the prompt. Applying `min_score` drops below-threshold candidates cleanly to **`0` Topic Briefs**, keeping the prompt unpolluted until the new topic is created in the background.
2. **Sharp Cut-Off on Single-Turn Callbacks (`relative_ratio` Drop-Off):** If Turn #4 is an exact match (`0.91`) while the next 4 candidates are weak background noise (`0.34`), the relative ratio cutoff (`0.91 * 0.55 = 0.50`) keeps **only Turn #4** instead of padding the prompt with 4 low-value `TurnPointer`s.
3. **Predictable Prompt Footprint (`max_k` + `token_budget`):** Even when many older turns score well during a deep 100-turn investigation, hard caps guarantee memory never crowds out RAG document chunks or tool outputs.
4. **Provider-Agnostic Thresholds (Two-Anchor Calibration):** Because Project Subaru swaps reranker models across cloud and self-hosted setups, reusing the startup-calibrated `[0.0, 1.0]` scale keeps memory cutoffs consistent without per-model tuning.

### Memory Pruning Thresholds & Fallback

On working routes (`single_step`, `multi_step`, `agentic`), Qdrant Hybrid RRF fetches a small recall pool (**~4 topic candidates** + **~10 older turn candidates**), then scores them with the calibrated reranker and prunes with separate budgets:

| Memory Target | Candidate Pool | `max_k` | `min_score` | `relative_ratio` | `token_budget` |
| --- | --- | --- | --- | --- | --- |
| **Topic Briefs** | ~4 | `2` | `0.45` | `0.65` | `1000` tokens |
| **`TurnPointer` Previews** | ~10 | `5` | `0.35` | `0.55` | `300` tokens |

- **RRF Fallback Safety:** Raw Qdrant RRF scores sit around `~0.015–0.032` and are incompatible with `[0.0, 1.0]` cutoffs. If the reranker is disabled or fails transiently, pruning falls back cleanly using `apply_score_threshold=False`—preserving RRF rank order bounded by `max_k` and `token_budget`, matching [retrieval-pipeline.md](./retrieval-pipeline.md).

---

## 5. Related Documentation

- [retrieval-pipeline.md](./retrieval-pipeline.md) — Hybrid RRF search, Two-Anchor calibration, and Dynamic Top-K Pruning
- [query-router.md](./query-router.md) — Four-tier query complexity routing (`snapshot`, `single_step`, `multi_step`, `agentic`)
- [embedding-pipeline.md](./embedding-pipeline.md) — Dense + FastEmbed BM25 vector indexing in Qdrant
