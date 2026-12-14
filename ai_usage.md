# AI Tools & Model Usage Disclosure

## 1. Runtime AI Models (Integrated System Components)

NetSpec-RAG integrates foundation models and dense embedding models as controlled nodes inside a deterministic LangGraph workflow:

| Pipeline Role                       | Graph Node / Module                             | Model / Provider                              | Usage & Guardrails                                                                                                                                          |
| :---------------------------------- | :---------------------------------------------- | :-------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Protocol Scope & Intent Routing** | `route_query_node` (`src/agent/nodes.py`)       | Google Gemini (`langchain-google-genai`)      | Maps user questions and dialogue history to the 8 supported protocols via Pydantic structured output (`RouteDecision`) with deterministic keyword fallback. |
| **Evidence Sufficiency Grading**    | `grade_relevance_node` (`src/agent/nodes.py`)   | Google Gemini                                 | Evaluates whether retrieved RFC chunks contain sufficient authoritative evidence to answer the query.                                                       |
| **Query Reformulation**             | `rewrite_query_node` (`src/agent/nodes.py`)     | Google Gemini                                 | Expands technical abbreviations and normative IETF terminology when initial retrieval is graded insufficient.                                               |
| **Grounded Answer Generation**      | `synthesize_answer_node` (`src/agent/nodes.py`) | Google Gemini                                 | Synthesizes technical answers strictly constrained to retrieved chunks and enforces `(RFC XXXX, Section Y.Z)` citations.                                    |
| **Citation Verification**           | `verify_citations_node` (`src/agent/nodes.py`)  | Google Gemini + deterministic metadata checks | Audits generated claims and section citations against source chunk metadata prior to returning a response.                                                  |
| **Semantic Text Embeddings**        | `src/ingestion/` & `retrieve_docs_node`         | HuggingFace Sentence-Transformers             | Computes dense vector embeddings stored in ChromaDB for hybrid retrieval.                                                                                   |

_(Note: The codebase also retains optional local inference support via `langchain-ollama` for offline experimentation, while Google Gemini serves as the primary evaluated inference engine.)_

---

## 2. AI-Assisted Development Tools

Conversational AI tools (Google Gemini) were used during software development as an engineering assistant:

- **Scaffolding & Boilerplate:** Generating initial Pydantic schema definitions, FastAPI endpoint wrappers, Streamlit session state boilerplate, and `pytest` smoke test templates.
- **Troubleshooting & Performance Tuning:** Diagnosing Windows/OneDrive file-watcher locks in Uvicorn, resolving text chunk slicing edge cases on deep RFC state machines (e.g., BGP-4 FSM), and refining prompt constraints for strict `(RFC, Section)` citation compliance.
- **Documentation & Diagramming:** Formatting Markdown tables and Mermaid state-machine diagrams across `README.md`, `DATA.md`, `EVALUATION.md`, and `docs/architecture.md`.

### Verification & Authorship Statement

All system architecture choices, RFC corpus curation, chunking heuristics, LangGraph routing logic, anti-hallucination verification rules, benchmark test cases, and empirical test executions were authored, reviewed, and validated by the project author.
