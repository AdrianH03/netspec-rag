from pathlib import Path
import sys
import time
from typing import Any
from langchain_core.prompts import ChatPromptTemplate

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.nodes import (
    CITATION_REGEX,
    _extract_text,
    _extract_token_counts,
    get_llm,
    get_vectorstore,
)
from src.config import settings

BASELINE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful computer networking assistant. Answer the user's question "
            "using the retrieved IETF RFC excerpts below. Cite sources in the format "
            "(RFC XXXX, Section Y). If the context does not contain the answer, say so.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

def run_baseline_rag(
    question: str,
    provider: str | None = None,
    k: int = 6,
) -> dict[str, Any]:
    """Egylepeses linearis RAG baseline (routing, rerank, grader es verifier nelkul)."""
    t0 = time.perf_counter()
    active_provider = settings.resolve_provider(provider)
    vs = get_vectorstore()
    llm = get_llm(active_provider, temperature=0.0)

    docs = vs.similarity_search(question, k=k)
    contexts = [d.page_content for d in docs]
    retrieved_tags = {d.metadata.get("citation_tag", "") for d in docs}

    formatted_context = "\n\n---\n\n".join(
        f"{d.metadata.get('citation_tag', '')} {d.metadata.get('section_title', '')}:\n{d.page_content}"
        for d in docs
    )

    chain = BASELINE_PROMPT | llm
    response = chain.invoke({"context": formatted_context, "question": question})
    answer = _extract_text(response.content)
    in_tok, out_tok = _extract_token_counts(response)
    latency_s = round(time.perf_counter() - t0, 4)

    # Ellenorizzuk a hivatkozasok ervenyesseget es az abstention viselkedest
    raw_matches = CITATION_REGEX.findall(answer)
    cited_tags = [f"(RFC {rfc_num}, Section {sec_id})" for rfc_num, sec_id in raw_matches]
    valid_citations = [t for t in cited_tags if t in retrieved_tags]

    abstain_phrases = (
        "cannot answer",
        "do not contain",
        "does not contain",
        "not mentioned in the provided",
        "insufficient information",
        "not covered",
    )
    abstained = any(p in answer.lower() for p in abstain_phrases)

    return {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "retrieved_tags": sorted(retrieved_tags),
        "cited_tags": cited_tags,
        "valid_citations": valid_citations,
        "abstained": abstained,
        "latency_s": latency_s,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "provider": active_provider,
    }