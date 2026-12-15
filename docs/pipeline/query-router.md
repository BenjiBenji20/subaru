# Query Complexity Router (Personal Chat)

Before running retrieval or spawning agents, every user query passes through a **Query Complexity Router** (`QueryRouter`) that selects the lightest pipeline capable of answering accurately. Instead of hosting a separate local ONNX/NLI model, routing runs through the shared **provider-agnostic `AsyncOpenAI` LLM client** (`MAIN_LLM_MODEL_NAME`, compatible with OpenAI, LiteLLM, vLLM, and `llama.cpp`) using strict Structured Outputs, preceded by a `0 ms` deterministic greeting fast-path.

```mermaid
flowchart LR
    Q["User Query"] --> G{"Greeting / Empty\nFast-Path?"}
    G -- "Yes (0 ms)" --> S["snapshot\n(Direct LLM + Hot Memory)"]
    G -- "No" --> LLM["QueryRouter LLM\n(Structured Output via AsyncOpenAI)"]
    LLM --> C{"snapshot AND\nLow Confidence?"}
    C -- "Yes (Safe Escalation)" --> R1["single_step\n(Hybrid RAG + Memory)"]
    C -- "No" --> Out{"Selected Route"}
    LLM -. "Runtime / Parse Error" .-> R1
    Out --> S
    Out --> R1
    Out --> R2["multi_step\n(Multi-File RAG + MCP Tools)"]
    Out --> R3["agentic\n(Workflows + Docs / HIL)"]
```

---

## 1. The Four Pipeline Tiers

**Source:** `src/shares/route_enums.py`, `src/modules/router/personal_chat/schema.py`, `src/modules/router/personal_chat/query_router.py`

| Route (`PipelineRoute`) | Intended Workload | Memory & Tool Scope | Example Query |
| --- | --- | --- | --- |
| **`snapshot`** | Greetings, rephrasing, general knowledge, simple math, everyday advice | Hot focus brief + last 3 turns only (no Qdrant/RAG/tools) | *"What is 25 * 4?"* |
| **`single_step`** | Direct lookup in internal company policies, handbooks, or uploaded files | Topic Buckets + Dynamic Top-K Pruning + single-pass RAG | *"What's the company policy for remote work?"* |
| **`multi_step`** | Comparing or synthesizing across multiple documents, revisions, or MCP tools | Topic Buckets + `inspect_prev_turns` + multi-tool RAG/SQL/vision | *"Compare the 2022 and 2024 remote work policies"* |
| **`agentic`** | Autonomous multi-step workflows, collaborative doc drafting, external actions/HIL | Full agent loop (`agent_runs`/`agent_steps`) + user-enabled MCP tools | *"Find the travel policy, draft a guide, and email it to me"* |

Every routing call produces a validated decision containing `route`, clamped `confidence` (`0.0–1.0`), `reason`, `needs_clarification`, and `fallback_used`.

---

## 2. Deterministic Greeting Fast-Path

**Source:** `src/modules/router/personal_chat/query_router.py`, `public/greetings.txt`

Short greetings and pleasantries (loaded from `public/greetings.txt`, overrideable via `GREETINGS_FILE_PATH`) as well as empty inputs bypass the LLM completely (`0 ms`) and route directly to `snapshot` with `confidence = 1.0`. `_normalize_text()` lowercases input, strips outer punctuation, and collapses extra whitespace before matching.

---

## 3. Provider-Agnostic LLM Classification (`QueryRouter`)

**Source:** `src/modules/router/personal_chat/query_router.py`, `src/clients/openai_client.py`, `src/core/settings.py`

- **Zero Extra Model Footprint:** Reuses `get_llm_client()` (`LLM_PROVIDER_URL`, `MAIN_LLM_MODEL_NAME`) with no local ONNX/PyTorch weights to download or pin in RAM—running identically across cloud APIs and self-hosted OpenAI-compatible servers.
- **Structured Outputs + Fallback:** Requests a compact, schema-enforced JSON routing decision (`chat.completions.parse` with automatic `json_object` fallback for providers without strict `json_schema` support) at low temperature (`0.0–0.1`) and tight token cap.
- **Lightweight Context Awareness:** Accepts optional active conversation focus/recent turn context so short follow-ups (e.g., *"Compare that with last quarter"*) escalate cleanly instead of being misclassified as standalone `snapshot` queries.
- **Transient Resilience:** Retries transient transport/rate-limit errors (`tenacity`) with bounded timeout so routing never stalls SSE startup.

---

## 4. Asymmetric Confidence Gate and Resilient Fallback

**Source:** `src/modules/router/personal_chat/query_router.py`, `src/core/settings.py`

Misrouting is asymmetric: sending a general question to `single_step` is harmless because the calibrated reranker (`RERANKER_MIN_SCORE = 0.30`) and Dynamic Top-K Pruning drop off-topic chunks cleanly, whereas sending an internal policy or workspace question to `snapshot` risks hallucination.

1. **Conservative `snapshot` Escalation:** Ambiguous or low-confidence `snapshot` classifications escalate safely to `single_step` (`fallback_used = True`).
2. **Safe Failure Fallback:** If the LLM call times out, errors after retries, or returns unparseable output, the router logs the failure and defaults safely to `single_step` (`fallback_used = True`).

---

## 5. Phase 2 Separation (Workspace Routing)

Personal Chat routing (`src/modules/router/personal_chat/`) assumes every user message expects an AI reply. Phase 2 multi-user group channels will introduce a separate router under `src/modules/router/workspace/` that adds a **silence vs. respond gate** (mentions, assignments, escalation rules) and multi-agent role dispatch rather than overloading personal-chat routing tiers.
