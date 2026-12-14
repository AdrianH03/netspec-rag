# System Architecture & Engineering Design

## 1. LangGraph State Machine

NetSpec-RAG models question answering as a cyclic directed state graph (`AgentState`) rather than a linear retrieve-then-generate chain. This allows the agent to detect insufficient context, reformulate queries, and verify citations before returning a response to the user.

```mermaid
flowchart TD
    START([User Query + thread_id]) --> ROUTER[1. Protocol Router]
    ROUTER -->|No supported protocols| ABSTAIN[Abstain Node]
    ROUTER -->|Supported protocols identified| RETRIEVER[2. Hybrid Retriever]
    RETRIEVER --> GRADER[3. Relevance Grader]
    GRADER -->|Insufficient & retries left| REWRITER[4. Query Rewriter]
    REWRITER --> RETRIEVER
    GRADER -->|Insufficient & max retries reached| ABSTAIN
    GRADER -->|Context sufficient| SYNTHESIZER[5. Grounded Synthesizer]
    SYNTHESIZER --> VERIFIER[6. Citation Verifier]
    VERIFIER -->|Invalid citation & retry available| SYNTHESIZER
    VERIFIER -->|Verification failed| ABSTAIN
    VERIFIER -->|Verified citations| END([Final Verified Answer])
    ABSTAIN --> END
```

---

## 2. Pipeline Nodes & Responsibilities

1. **Protocol Router (`route_query_node`):**
   - Uses structured output (`RouteDecision`) alongside conversation history (`_format_history_snippet`) to resolve coreferences and map the query to the 8 supported protocols (`OSPF`, `BGP`, `IPv6`, `TCP`, `QUIC`, `TLS`, `IPv4`, `DHCP`).
   - Includes a deterministic keyword fallback map (`2328` $\rightarrow$ `OSPF`, `4271` $\rightarrow$ `BGP`, etc.) to ensure reliable routing even when running smaller quantized local models.
   - Immediately routes out-of-scope queries (e.g., MPLS, STP, EIGRP) to `abstain` without wasting retrieval or synthesis cycles.

2. **Hybrid Retriever (`retrieve_docs_node`):**
   - Applies metadata filtering (`target_protocols`) to restrict the search space to relevant RFC documents.
   - Combines **dense semantic search** (ChromaDB vector store) with **sparse lexical matching** (BM25) so exact protocol identifiers (e.g., `OpenConfirm`, `Type 5 LSA`, `0x86DD`, `protocol 89`) are not diluted by dense embedding smoothing.

3. **Relevance Grader (`grade_relevance_node`):**
   - Evaluates whether the top-ranked retrieved chunks contain sufficient authoritative specification details to answer the question.
   - Prevents the synthesizer from extrapolating when retrieval misses the target RFC section.

4. **Query Rewriter (`rewrite_query_node`):**
   - Triggered when the grader marks retrieved chunks as insufficient. Expands acronyms, adds IETF terminology, and queries the retriever again up to a bounded retry limit.

5. **Grounded Synthesizer (`synthesize_answer_node`):**
   - Generates a concise, technically precise answer constrained exclusively to the graded RFC excerpts.
   - Enforces inline section citations in `(RFC XXXX, Section Y.Z)` format.

6. **Citation Verifier (`verify_citations_node`):**
   - Audits the synthesized draft against the retrieved chunk metadata to confirm that every cited RFC number and section actually exists in the supporting context and matches the stated claim.
   - Triggers either a targeted regeneration or deterministic abstention if verification fails.

---

## 3. Three-Layer Hallucination Defense

| Layer                       | Mechanism                                          | Failure Mode Prevented                                                    |
| :-------------------------- | :------------------------------------------------- | :------------------------------------------------------------------------ |
| **Layer 1: Scope Gate**     | `route_query_node` out-of-scope detection          | Answering questions about unindexed protocols using parametric LLM memory |
| **Layer 2: Evidence Gate**  | `grade_relevance_node` + `rewrite_query_node` loop | Generating answers from tangential or incomplete RFC chunks               |
| **Layer 3: Citation Audit** | `verify_citations_node` post-generation check      | Fabricated RFC numbers, wrong section references, or unsupported claims   |

---

## 4. Engineering Trade-offs & Observations

- **Cloud (`Gemini`) vs. Local Small Models (`Ollama`):** Cloud inference (`gemini-2.5-flash` / `gemini-2.0-flash`) reliably handles 15-chunk contexts and nested Pydantic structured outputs in ~1–3 seconds. Smaller local models (`qwen2.5:3b`) require adaptive context slicing (`max_docs=5`, `num_ctx=4096`) and deterministic keyword augmentation in the router to avoid CPU memory thrashing and overly conservative relevance grading.
- **Section-Aware Chunking:** Standard fixed-size character splitting breaks multi-paragraph RFC state machine transitions (such as BGP-4 FSM events in RFC 4271). Preserving section hierarchy metadata enables exact `(RFC, Section)` attribution during synthesis and verification.
- **Filesystem Watcher Stability:** On Windows machines running inside OneDrive-synced directories, running Uvicorn without `--reload` avoids file-locking conflicts on `chroma.sqlite3` during concurrent API requests.
