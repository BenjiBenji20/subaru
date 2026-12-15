# Summarization Pipeline & Memory Injection

This document explains the two runtime halves of Project Subaru's **Personal Conversational Memory (Lightweight Topic Buckets)**:
1. **How Background Summarization & Compaction Happen** (token- and drift-triggered batching with zero per-turn LLM overhead on short turns).
2. **How Memory Is Injected Into the Model** (strict prompt priority stack, route-specific budgets, Dynamic Top-K Pruning, and on-demand `Turn #N` inspection).

---

## 1. Background Summarization Pipeline

**Sources:** `src/modules/model_memory/personal_chat/{model,schema,topic_drift,summarizer}.py`, `src/utils/maintain_cache_key.py`

Raw turns are always committed synchronously to `chat.messages` first. Background summarization runs asynchronously in a LangGraph `StateGraph` (`write_graph.py`) using an isolated `postgres_session()`—never holding the HTTP request's DB session open and never blocking SSE streaming.

### Compaction Triggers (Why Token + Drift, Not Fixed Turn Count)

We intentionally avoid a fixed turn-count trigger (e.g., *"every 4 turns"*): short exchanges like greetings or acknowledgments (*"hi" → "hello"*, *"thanks" → "welcome"*) would waste LLM calls compressing near-empty text. Instead, compaction triggers on **two meaningful signals**:

1. **Token Budget Trigger (`uncompacted_tokens >= 600`):** Fires once the accumulated uncompacted turns actually hold enough substance (~500–700 tokens) to warrant compaction—preventing the uncompacted window from bloating future prompts while letting trivial short turns buffer for free.
2. **Topic Drift Flush (`similarity < 0.55` vs. current focus topic):** If the user abruptly pivots to a new subject mid-buffer (e.g., *Memory Design* → *Window Viewport*), the pipeline flushes the accumulated turns into the previous Topic Bucket cleanly before starting the new topic.

If neither condition triggers, the pipeline simply refreshes the Redis hot buffer (`memory:recent:{conv_id}`, 24h TTL) and exits with **zero LLM calls**.

### Summarization Flow Diagram

```mermaid
flowchart TD
    COMMIT["Sync Commit Done\n(chat.messages)"] --> BG["BackgroundTask\n(Isolated postgres_session)"]
    BG --> LOCK["1. Acquire Redis Lock\nmemory:lock:conv_id (NX EX 30)"]
    LOCK --> IDEM["2. Idempotency & Load Uncompacted Turns\n(chat.messages not yet in memory.memory_turns)"]

    IDEM --> TRIG{"uncompacted_tokens >= 600\nOR drift_similarity < 0.55?"}
    TRIG -- "No (0 LLM Calls)" --> HOT_ONLY["Refresh Redis Hot Buffer\n(memory:recent:conv_id, TTL 24h)"]
    HOT_ONLY --> UNLOCK["Release Redis Lock\n(Token-Safe Lua DEL)"]

    TRIG -- "Yes (Batch Compact)" --> CAND["3. Qdrant Candidate Pre-Filter (max 4)\nFocus Topic + Top 3 Nearest Topics"]
    CAND --> DRIFT["4. TopicDriftEngine.evaluate_drift\nHysteresis: >=0.78 active | >=0.72 & +0.10 return | else LLM"]
    DRIFT --> SUM["5. MemorySummarizerEngine.summarize\n1 Strict Structured Outputs Call (chat.completions.parse)"]

    SUM --> CAP["6. Enforce ~500-Token Brief Cap\nTopicDriftEngine.enforce_brief_budget"]
    CAP --> ACT{"topic_action == CREATE_NEW?"}
    ACT -- "Yes" --> DEDUP["7. Semantic Dedup Gate (>= 0.85)\nAuto-convert duplicate -> UPSERT_EXISTING"]
    ACT -- "No" --> PG["8. Atomic Postgres Commit\nUpsert Topic + Bulk Insert Turns & Links + Cold-Archive >=50 Turns"]
    DEDUP --> PG

    PG --> SYNC["9. Qdrant Upsert (Topic + Turn Vectors)\n& Refresh Redis Hot Cache (TTL 24h)"]
    SYNC --> UNLOCK
```

### What the Single Batched Summarizer Produces

Using OpenAI SDK native **Structured Outputs** (`client.chat.completions.parse(..., response_format=_SummarizerLLMResponse)` with automatic `BadRequestError` → `json_object` fallback for older proxies), **one** background call produces:

- **`turn_summaries`:** One compact 1–2 sentence summary for every `turn_index` in the batch (backfilled deterministically if omitted, hallucinated indices dropped), persisted to `memory.memory_turns`, indexed in Qdrant (`record_type="turn"`), and cached at `thread:{conv_id}:turn:{turn_id}`.
- **`topic_action` & `target_topic_id`:** `upsert_active`, `upsert_existing`, or `create_new` (plus optional `secondary_topic_id` + `secondary_bridge_note` for cross-topic bridge turns), strictly sanitized against real candidate UUIDs.
- **`updated_summary_brief` (Unified Topic Summary, `<= 500` tokens):** Merges the batch into the existing Topic Brief with inline **`Turn #N:`** citations (e.g., `Turn #4: Redis lock uses NX EX 30 + Lua release`), prioritizing all 7 categories:
  1. Key Facts
  2. Topic-Scoped Preferences & Rules
  3. Decisions & Approvals
  4. Open Action Items & Unresolved Questions
  5. Exact Identifiers & Numbers (never paraphrased)
  6. Corrections & Superseded Facts (stale statements replaced)
  7. Active Working Artifacts

---

## 2. Memory Injection Pipeline (Read Path)

**Sources:** `src/modules/model_memory/personal_chat/{schema,pruner}.py`, `src/modules/rag/retriever/document_reranker.py`, `src/modules/mcp_server/turn_memory/`

Memory injection is **route-aware** and strictly isolated to `(owner_user_id, conversation_id, is_active_branch=True)`. Custom folder/conversation instructions are resolved by `personal_chat/chat/` and injected separately at **Priority #2**—never mixed into `model_memory`.

### Memory Injection Flow Diagram

```mermaid
flowchart TD
    Q["Incoming User Query"] --> CTX["Load Folder + Conversation Rules\n(personal_chat/chat/ — Priority #2)"]
    CTX --> ROUTE{"Selected Pipeline Route"}

    %% Snapshot Fast Path
    ROUTE -- "snapshot\n(Zero Qdrant / Zero Rerank)" --> SNAP_R["Redis Read (TTL 24h)\nFocus Topic Brief + Last 3 Recent Turns"]
    SNAP_R -- "Cache Miss" --> SNAP_PG["Postgres Fallback -> Re-warm Redis"]
    SNAP_PG --> SNAP_P["Assemble Snapshot Prompt\nBase + Custom Rules + Focus Brief + 3 Turns + Query"]
    SNAP_R -- "Cache Hit" --> SNAP_P
    SNAP_P --> LLM_FAST["Main LLM (Fast Reply)"]

    %% Working Routes Path
    ROUTE -- "single_step /\nmulti_step / agentic" --> FAN["Parallel Fetch (asyncio.gather)"]
    FAN --> REC["1. Redis / Postgres\nUncompacted Recent Buffer (Last 2-3 Turns)"]
    FAN --> QMEM["2. Qdrant Memory (memory_user_id)\n~4 Topic Candidates + ~10 Older Turn Candidates"]
    FAN --> QRAG["3. RAG Retrieval Pipeline\nDocumentRetriever -> DocumentReranker -> AssetHydrator"]

    QMEM --> PRUNE["MemoryPrunerEngine (Reuses DocumentReranker)\nTopics: max_k=2, min=0.45, ratio=0.65, <=1000 tok\nTurns: max_k=5, min=0.35, ratio=0.55, <=300 tok"]

    REC --> STACK["Assemble Prompt Priority Stack"]
    PRUNE --> STACK
    QRAG --> STACK

    STACK --> LLM_WORK["Main LLM / Agent Loop"]
    LLM_WORK -. "Sees 'Turn #4: ...' in Topic Brief\nor TurnPointer preview?" .-> TOOL["MCP Tool: inspect_prev_turns(turn_ids)\n(Redis -> Postgres Read-Through Fallback)"]
    TOOL -.-> LLM_WORK
    LLM_WORK --> OUT["Stream Final Response (SSE)"]
```

### Exact Prompt Injection Priority Stack (Working Routes)

Context is assembled in strict priority order so high-authority instructions and current intent are never drowned out by older history:

| Priority | Block | Source | Token / Count Budget |
| --- | --- | --- | --- |
| **1** | Base System & Safety Instructions | Route Engine (`modules/router/`) | Fixed |
| **2** | Custom Folder & Conversation Rules | `chat.folders` + `chat.conversations` (`custom_instructions`) | User-configured |
| **3** | Matched Topic Bucket Unified Brief(s) | Qdrant → `pruner.py` (Dynamic Top-K Pruned) | **0–2 briefs** (`<= 1,000` tokens; **`0`** on brand-new unrelated subjects!) |
| **4** | Uncompacted Recent Turn Buffer | Redis `memory:recent:{conv_id}` (Postgres fallback) | **Last 2–3 turns** (prevents amnesia before the `600`-token batch triggers) |
| **5** | Older `TurnPointer` Previews | Qdrant → `pruner.py` (excludes recent buffer) | **0–5 pointers** (`<= 300` tokens) |
| **6** | Hydrated RAG Document Chunks | `RetrievalPipelineService` (scoped to pinned `document_ids` if set) | Dynamically pruned (`<= 3,000` tokens) |
| **7** | Current User Query | Incoming request | Current turn |

### How `Turn #N:` Citations + `inspect_prev_turns` Work Together

1. **Routine Follow-Ups (0 Tool Calls):** The Unified Topic Brief (`<= 500` tokens) plus the recent buffer already contain decisions, exact IDs, and active rules, so the model answers immediately.
2. **Exact Verbatim Recall (On Demand):** When the user asks for an exact earlier code block, formula, or quote, the model spots the inline citation (`Turn #4: Redis lock uses NX EX 30 + Lua release`) or matching `TurnPointer` preview and invokes **`inspect_prev_turns`**.
3. **Cache-Miss Resilience:** `inspect_prev_turns` checks Redis (`thread:{conv_id}:turn:{turn_id}`) first; if the 24h TTL has expired on an older thread, it falls back seamlessly to PostgreSQL (`memory.memory_turns` + `chat.messages`) and re-warms Redis.

---

## 3. Related Documentation

- [memory-topic-buckets.md](./memory-topic-buckets.md) — High-level Topic Bucket overview, problems solved, and Dynamic Top-K Pruning rationale
- [retrieval-pipeline.md](./retrieval-pipeline.md) — Two-Anchor calibration and Dynamic Top-K Pruning (`DocumentReranker`)
- [query-router.md](./query-router.md) — Four-tier routing architecture (`snapshot`, `single_step`, `multi_step`, `agentic`)
