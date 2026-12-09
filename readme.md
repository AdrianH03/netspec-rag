# NetSpec-RAG: Agentic Protocol Assistant for IETF Networking RFCs

Horváth Adrián Márk (PKFUUC) - horvath.adrianmark@edu.bme.hu

## Introduction

Network engineers and students regularly consult lengthy, densely cross-referenced IETF Request for Comments (RFC) specifications where overlooking a single timer, state transition, or normative `MUST`/`SHOULD` rule leads to protocol misconfigurations. **NetSpec-RAG** solves this problem by providing a citation-verified question-answering assistant over official plain-text IETF networking RFCs (OSPFv2, BGP-4, IPv6, TCP, QUIC, and TLS 1.3). The system orchestrates a cyclic self-correcting retrieval pipeline with **LangGraph**, **LangChain**, **Chroma**, **sentence-transformers**, **Gemini API / Ollama**, **FastAPI**, and **Streamlit**, and evaluates retrieval and grounding accuracy quantitatively using **Ragas**.

## Main objectives

The system is built for network engineers, computer science students, and protocol developers who need fast, verifiable answers backed by exact RFC section citations without manually searching hundreds of pages of specifications. The main objectives of this project is:

- **Section-Cited Protocol Q&A:** Answer natural-language questions on packet header fields, finite-state machines, timers, and error handling across core routing and transport RFCs with exact `(RFC, Section)` citations.
- **Self-Correcting Retrieval & Grounding Loop:** Automatically grade retrieved RFC excerpts for sufficiency, rewrite queries with precise IETF terminology when context is incomplete, and verify every cited section against retrieved metadata before responding—or abstain when a topic is out of scope.
- **Interactive Web App & Session Persistence:** Serve a **Streamlit** chat interface backed by **FastAPI** and **SQLite** so users can ask multi-turn follow-up questions and inspect the exact source RFC paragraphs.
- **Optional Extension (Cloud vs. Local Inference Toggle):** Support switching between cloud inference (**Gemini API**) and local inference (**Ollama**) to compare privacy-preserving offline execution against cloud accuracy and latency.

## Data sources

All documents are official, publicly accessible plain-text specifications hosted by the IETF RFC Editor (`https://www.rfc-editor.org/`) (~2.25 MB total across 8 core RFCs, ~340,000 words):

1. **RFC 2328 – OSPF Version 2:** `https://www.rfc-editor.org/rfc/rfc2328.txt` (~560 KB)
2. **RFC 4271 – A Border Gateway Protocol 4 (BGP-4):** `https://www.rfc-editor.org/rfc/rfc4271.txt` (~260 KB)
3. **RFC 8200 – Internet Protocol, Version 6 (IPv6) Specification:** `https://www.rfc-editor.org/rfc/rfc8200.txt` (~105 KB)
4. **RFC 9293 – Transmission Control Protocol (TCP):** `https://www.rfc-editor.org/rfc/rfc9293.txt` (~240 KB)
5. **RFC 9000 – QUIC: A UDP-Based Multiplexed and Secure Transport:** `https://www.rfc-editor.org/rfc/rfc9000.txt` (~485 KB)
6. **RFC 8446 – The Transport Layer Security (TLS) Protocol Version 1.3:** `https://www.rfc-editor.org/rfc/rfc8446.txt` (~390 KB)
7. **RFC 791 – Internet Protocol (IPv4):** `https://www.rfc-editor.org/rfc/rfc791.txt` (~100 KB)
8. **RFC 2131 – Dynamic Host Configuration Protocol (DHCP):** `https://www.rfc-editor.org/rfc/rfc2131.txt` (~115 KB)

**Acquisition and Preparation:** A Python ingestion script fetches the `.txt` files directly from `rfc-editor.org` via HTTP, strips ASCII page headers and form-feed footers, and parses numbered section headings (`1.`, `1.1.`, `Appendix A`) using regular expressions. Instead of naive fixed-size splitting—which breaks ASCII packet diagrams and normative condition lists—chunks (~450–650 tokens with 80-token overlap) are created within section boundaries and enriched with structured metadata (`rfc_number`, `protocol`, `section_id`, `section_title`). Chunks are embedded locally using `BAAI/bge-base-en-v1.5` via **sentence-transformers** and indexed in **Chroma**.

## Architecture

The system separates offline RFC parsing and vector indexing from the online **LangGraph** stateful workflow exposed via **FastAPI** and **Streamlit**:

```mermaid
flowchart TD
    subgraph Offline["Offline Ingestion Pipeline"]
        RFC["IETF RFC .txt Files (rfc-editor.org)"] --> Clean["Header Stripper & Section Parser"]
        Clean --> Embed["sentence-transformers (bge-base-en-v1.5)"]
        Embed --> Chroma[("Chroma Vector DB")]
    end

    subgraph Online["Online LangGraph Workflow (FastAPI + SQLite Checkpointer)"]
        User(["User Query (Streamlit UI)"]) --> Router["1. Protocol Router (Pydantic Schema)"]
        Router --> Retrieve["2. Metadata-Filtered Chroma Retriever"]
        Chroma -.-> Retrieve
        Retrieve --> Grader["3. Relevance Grader (LLM + Pydantic)"]
        Grader -- "Insufficient & retries < 2" --> Rewrite["4. IETF Query Rewriter"]
        Rewrite --> Retrieve
        Grader -- "Sufficient" --> Synth["5. Citation-Constrained Synthesizer"]
        Grader -- "Max retries reached" --> Abstain["Abstain (Out of Corpus Scope)"]
        Synth --> Verify["6. RFC Section Citation Verifier"]
        Verify -- "Invalid citation & retries < 1" --> Synth
        Verify -- "Verified" --> Out(["Final Answer + Verified RFC Excerpts"])
    end
```

**Protocol Router:** Uses structured **Pydantic** output to identify target protocol filters (e.g., `OSPF`, `BGP`, `QUIC`, or `MULTI_PROTOCOL`).
**Retriever & Relevance Grader:** Queries **Chroma** with metadata filters and evaluates whether the retrieved sections contain the exact rule or packet field needed; if not, **IETF Query Rewriter** reformulates the query (up to 2 retries) and re-retrieves.
**Synthesizer & Citation Verifier:** Generates an answer grounded strictly in the retrieved context and verifies that every cited `(RFC, Section)` pair exists in the retrieved chunk metadata before saving conversation state in **SQLite**.

## Used technologies

| Technology                | Origin  | Purpose in the project                                                                                                                                                                                    |
| ------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **LangGraph**             | **new** | Orchestrates the cyclic, stateful agent workflow (conditional protocol routing, relevance grading, bounded query-rewrite loops, citation verification) and persists multi-turn threads via `SqliteSaver`. |
| **Ragas**                 | **new** | Runs automated, component-level RAG evaluation (`Context Precision`, `Context Recall`, `Faithfulness`, `Answer Correctness`) across the benchmark query set.                                              |
| **LangChain**             | course  | Provides LLM abstractions, prompt templates, LCEL runnables, and structured Pydantic output parsers within individual graph nodes.                                                                        |
| **Chroma**                | course  | Stores dense section embeddings and supports metadata-filtered similarity search by RFC number and protocol name.                                                                                         |
| **sentence-transformers** | course  | Computes local dense embeddings (`BAAI/bge-base-en-v1.5`) for RFC sections and user queries.                                                                                                              |
| **Gemini API & Ollama**   | course  | Powers primary cloud reasoning/grading (`gemini-2.5-flash`) and local model execution (`qwen2.5:7b`) for offline ablation testing.                                                                        |
| **FastAPI & Pydantic**    | course  | Exposes typed REST endpoints (`/query`, `/history`) and enforces strict JSON schemas for routing, grading, and citation objects.                                                                          |
| **SQLite & Streamlit**    | course  | Persists LangGraph conversation checkpoints and renders an interactive web UI with expandable RFC source excerpts.                                                                                        |

**Why LangGraph is essential:** Standard course LangChain pipelines are Directed Acyclic Graphs (DAGs) built for single-pass `retrieve -> generate` execution. Without **LangGraph**, implementing bounded conditional cycles (grading retrieved RFC sections, rewriting queries on failure, looping back to retrieval up to a retry limit, and re-generating if citation verification fails) alongside persistent multi-turn thread checkpointing would require building a custom state machine, retry counters, and state serialization layer from scratch.

## Evaluation plan

- **Test Dataset (45 items):** A curated ground-truth benchmark derived directly from the 8 indexed RFCs, each paired with a verified reference answer and exact target `(RFC, Section)` tags:
  - _20 single-RFC factual queries_ (e.g., OSPF Hello/Dead intervals, BGP notification error codes, IPv6 extension header order).
  - _15 multi-section / cross-RFC queries_ (e.g., comparing TCP 3-way handshake vs. QUIC 1-RTT/0-RTT connection establishment, or TLS 1.3 integration in QUIC).
  - _10 unanswerable / out-of-scope edge cases_ (e.g., questions about MPLS, IS-IS, or HTTP/3 not present in the 8 RFCs, testing hallucination resistance and abstention).
- **Metrics:**
  - _RAG Quality (**Ragas**):_ `Context Precision` and `Context Recall` (retrieval quality), `Faithfulness` (strict grounding without hallucination), and `Answer Correctness` (factual and semantic alignment with reference answers).
  - _Deterministic Domain Metrics:_ **Citation Exact-Match Accuracy** (percentage of cited `(RFC, Section)` tags matching ground truth) and **Abstention Accuracy** on the 10 out-of-scope queries.
- **Baselines & Ablations:**
  1. _Linear RAG Baseline:_ A single-pass LangChain LCEL retriever (`top-k=5`) + generator without LangGraph routing, relevance grading, or query-rewrite loops, isolating the quality improvement from cyclic self-correction.
  2. _Inference Backend Ablation:_ Identical LangGraph workflow evaluated with cloud `gemini-2.5-flash` vs. local `qwen2.5:7b` via **Ollama**.
- **Latency & Cost Measurement:** An automated evaluation harness logs per-node and end-to-end wall-clock latency (`p50`, `p95` in seconds via `time.perf_counter()`) and input/output token counts per node, calculating exact USD cost per 100 queries for Gemini API pricing versus $0.00 marginal API cost for local Ollama execution.
