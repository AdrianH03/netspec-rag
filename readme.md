# NetSpec-RAG

**Verifiable Multi-Agent IETF RFC Specification Assistant with Hybrid Retrieval & Citation Guardrails**

NetSpec-RAG is a domain-specific Retrieval-Augmented Generation (RAG) system built on **LangGraph**, **FastAPI**, **ChromaDB**, and **Streamlit**. Designed for network engineering workflows, it answers technical protocol questions grounded strictly in authoritative IETF RFC specifications, enforces section-level citations, and safely abstains when queries fall outside the indexed corpus.

---

## Key Features

- **Agentic LangGraph Pipeline:** Stateful multi-node orchestration (`router` $\rightarrow$ `retriever` $\rightarrow$ `grader` $\rightarrow$ `rewriter` / `synthesizer` $\rightarrow$ `verifier` $\rightarrow$ `abstain`) with automated self-correction loops.
- **Hybrid Protocol-Aware Retrieval:** Combines **ChromaDB** dense vector embeddings with **BM25** lexical keyword matching and metadata protocol filtering to capture both conceptual semantics and exact protocol constants (timers, packet fields, FSM states, protocol numbers).
- **Strict Citation Verification & Abstention:** Every technical claim must cite an indexed source in `(RFC XXXX, Section Y.Z)` format. Queries regarding unindexed protocols (e.g., MPLS, IS-IS, HTTP/3, STP, EIGRP) or unsupported details trigger deterministic abstention rather than hallucination.
- **Conversational Memory:** Multi-turn follow-up resolution via LangGraph thread checkpoints (`thread_id`).
- **Dual Inference Engine Architecture:** Supports **Google Gemini** (cloud primary engine) and local **Ollama** models (`qwen2.5:3b` / `7b`) with adaptive context slicing and deterministic keyword routing fallback.
- **Full Node-Level Telemetry:** Tracks per-node execution latency (`node_latencies`), token consumption (`token_usage`), target protocols, and verification status on every request.

---

## Indexed IETF RFC Corpus

The knowledge base indexes **~1,235 section-aware chunks** across 8 foundational networking specifications:

| Protocol    | RFC      | Specification Title                                               |
| :---------- | :------- | :---------------------------------------------------------------- |
| **IPv4**    | RFC 791  | Internet Protocol (DARPA Internet Program Protocol Specification) |
| **DHCP**    | RFC 2131 | Dynamic Host Configuration Protocol                               |
| **OSPFv2**  | RFC 2328 | OSPF Version 2                                                    |
| **BGP-4**   | RFC 4271 | A Border Gateway Protocol 4 (BGP-4)                               |
| **IPv6**    | RFC 8200 | Internet Protocol, Version 6 (IPv6) Specification                 |
| **TLS 1.3** | RFC 8446 | The Transport Layer Security (TLS) Protocol Version 1.3           |
| **QUIC**    | RFC 9000 | QUIC: A UDP-Based Multiplexed and Secure Transport                |
| **TCP**     | RFC 9293 | Transmission Control Protocol (TCP)                               |

---

## Project Structure

```text
NetSpec-RAG/
├── src/
│   ├── agent/
│   │   ├── graph.py          # LangGraph state machine definition & conditional edges
│   │   ├── nodes.py          # Router, Retriever, Grader, Rewriter, Synthesizer, Verifier nodes
│   │   └── state.py          # Typed AgentState and Pydantic structured output schemas
│   ├── api/
│   │   └── main.py           # FastAPI application and /query REST endpoint
│   ├── ingestion/            # RFC downloader, section-aware chunker, and ChromaDB indexer
│   └── ui/
│       └── app.py            # Streamlit interactive chat & telemetry dashboard
├── eval/
│   ├── run_benchmark.py      # Automated Ragas evaluation runner
│   └── results/
│       └── benchmark_summary.json
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quickstart & Installation

### 1. Environment Setup

Clone the repository, create a virtual environment, and install dependencies:

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash)
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

### 2. Environment Variables

Create a `.env` file in the project root and configure your Google Gemini API key:

```env
GEMINI_API_KEY="your_google_gemini_api_key"
OLLAMA_BASE_URL="http://localhost:11434"
OLLAMA_MODEL="qwen2.5:7b"
```

### 3. Build the Vector Index (Ingestion)

Run the ingestion pipeline to download the RFC texts and populate the local ChromaDB vector store:

```bash
python -m src.ingestion.ingest
```

### 4. Start the Backend & Frontend

Start the FastAPI backend server (run without `--reload` on Windows/OneDrive synced directories to avoid file-watcher locks):

```bash
python -m uvicorn src.api.main:app
```

In a second terminal (with `.venv` activated), launch the Streamlit interface:

```bash
streamlit run src/ui/app.py
```

---

## API Usage

### `POST /query`

**Request:**

```json
{
  "question": "What IP protocol number is assigned to OSPF?",
  "thread_id": "session-001",
  "provider": "gemini"
}
```

**Response (Excerpt):**

```json
{
  "answer": "According to (RFC 2328, Section A.3.1), OSPF is IP protocol number 89.",
  "target_protocols": ["OSPF"],
  "abstained": false,
  "provider_used": "gemini",
  "node_latencies": {
    "router": 0.62,
    "retriever": 0.18,
    "grader": 0.74,
    "synthesizer": 1.15,
    "verifier": 0.58
  }
}
```

---

## Evaluation & Ragas Benchmark

The system is evaluated against a 45-question benchmark dataset covering single-RFC fact retrieval, multi-RFC comparisons, conversational follow-ups, and out-of-scope abstention cases.

```bash
# Quick smoke test (6 questions)
python eval/run_benchmark.py --limit 6

# Full 45-question benchmark suite
python eval/run_benchmark.py
```

## Results in Short

Evaluated using the automated benchmark harness (`eval/run_benchmark.py`, `provider="gemini"`, `N = 6` stratified evaluation queries) comparing a single-pass **Linear RAG Baseline** against the full **NetSpec Agentic RAG** pipeline (full analysis in [`EVALUATION.md`](EVALUATION.md)):

| Metric                           | Linear Baseline | NetSpec Agentic RAG |    Delta     |
| :------------------------------- | :-------------: | :-----------------: | :----------: |
| **Grounded Answer Rate**         |     `75.0%`     |    **`100.0%`**     | **`+25.0%`** |
| **Out-of-Scope Abstention Rate** |     `50.0%`     |    **`100.0%`**     | **`+50.0%`** |
| **Citation Precision**           |    `100.0%`     |    **`100.0%`**     |    `0.0%`    |
| **Faithfulness (Ragas)**         |    `1.0000`     |      `0.9167`       |  `-0.0833`   |
| **Answer Relevancy (Ragas)**     |    `0.9751`     |      `0.9486`       |  `-0.0265`   |
| **Context Recall (Ragas)**       |    `0.7500`     |      `0.7500`       |   `0.0000`   |
| **Context Precision (Ragas)**    |    `0.7083`     |      `0.0000`       |  `-0.7083`   |
| **Mean End-to-End Latency**      |    `5.57 s`     |      `15.27 s`      |  `+9.70 s`   |
| **Estimated Cost (6 queries)**   |    `$0.0017`    |      `$0.0058`      |  `+$0.0041`  |
