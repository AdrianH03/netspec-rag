import re
import time
from typing import Any
from langchain_community.vectorstores import Chroma
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from src.agent.state import AgentState, GradeDecision, RouteDecision
from src.config import SUPPORTED_PROTOCOLS, settings
from src.ingestion.indexer import get_embedding_function

CITATION_PATTERN = re.compile(
    r"\(\s*(RFC\s+\d+)\s*,\s*Section\s+([A-Za-z0-9.]+)\s*\)",
    re.IGNORECASE,
)

CITATION_REGEX = re.compile(
    r"\(\s*RFC\s*(\d+)\s*,\s*Section\s*([A-Z0-9]+(?:\.[A-Z0-9]+)*)\s*\)",
    re.IGNORECASE,
)

_VECTORSTORE_CACHE: Chroma | None = None

class LLMProviderError(RuntimeError):
    """Akkor dobódik, ha a kiválasztott LLM szolgáltató nem elérhető vagy hibát ad."""


def get_vectorstore() -> Chroma:
    global _VECTORSTORE_CACHE
    if _VECTORSTORE_CACHE is None:
        _VECTORSTORE_CACHE = Chroma(
            collection_name=settings.chroma_collection_name,
            persist_directory=settings.chroma_persist_dir,
            embedding_function=get_embedding_function(),
        )
    return _VECTORSTORE_CACHE

def get_llm(provider: str, temperature: float = 0.0) -> BaseChatModel:
    resolved = settings.resolve_provider(provider)
    if resolved == "gemini":
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
        )
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=temperature,
        num_ctx=4096,
    )

def _update_telemetry(
    state: AgentState,
    node_name: str,
    elapsed: float,
    in_tok: int = 0,
    out_tok: int = 0,
) -> tuple[dict[str, float], dict[str, int]]:
    latencies = dict(state.get("node_latencies") or {})
    latencies[node_name] = round(latencies.get(node_name, 0.0) + elapsed, 4)

    tokens = dict(state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0})
    tokens["input_tokens"] = tokens.get("input_tokens", 0) + in_tok
    tokens["output_tokens"] = tokens.get("output_tokens", 0) + out_tok
    return latencies, tokens


def _extract_token_counts(msg: Any) -> tuple[int, int]:
    usage = getattr(msg, "usage_metadata", None) or {}
    if isinstance(usage, dict):
        return (
            int(usage.get("input_tokens", 0)),
            int(usage.get("output_tokens", 0)),
        )
    return 0, 0

def _extract_text(content: Any) -> str:
    """Kinyeri a tiszta szöveget, ha a modell listás tartalomblokkokat ad vissza."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts).strip()
    return str(content).strip()

def _format_history_snippet(messages: list[Any], max_turns: int = 4) -> str:
    if not messages:
        return "None"
    recent = messages[-max_turns:]
    lines: list[str] = []
    for m in recent:
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        content = _extract_text(m.content)[:350]
        lines.append(f"{role}: {content}")
    return "\n".join(lines)

def route_query_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    llm = get_llm(state["provider"], temperature=0.0)
    structured_llm = llm.with_structured_output(RouteDecision)

    history_str = _format_history_snippet(state.get("messages", []))
    prompt = (
        "You are an IETF network protocol router. Identify which of the indexed RFC protocols "
        f"({', '.join(SUPPORTED_PROTOCOLS)}) are needed to answer the user's question.\n"
        "Use conversation history to resolve pronouns or follow-up references.\n"
        "If the question is clearly about an unindexed protocol (e.g., MPLS, IS-IS, HTTP/3, STP, EIGRP), "
        "return an empty protocols list.\n\n"
        f"Recent conversation:\n{history_str}\n\n"
        f"Current question: {state['question']}"
    )

    try:
        raw_decision = structured_llm.invoke([HumanMessage(content=prompt)])
        decision = (
            raw_decision
            if isinstance(raw_decision, RouteDecision)
            else RouteDecision.model_validate(raw_decision)
        )
    except Exception as exc:
        raise LLMProviderError(f"Protocol Router LLM hiba ({state['provider']}): {exc}") from exc

    valid_protocols = [p for p in decision.protocols if p in SUPPORTED_PROTOCOLS]

    # Determinisztikus kulcsszó-kiegészítés kisebb lokális modellekhez (pl. qwen2.5:3b)
    keyword_map = {
        "ospf": "OSPF", "2328": "OSPF",
        "bgp": "BGP", "4271": "BGP",
        "ipv6": "IPv6", "8200": "IPv6",
        "tcp": "TCP", "9293": "TCP",
        "quic": "QUIC", "9000": "QUIC",
        "tls": "TLS", "8446": "TLS",
        "ipv4": "IPv4", "791": "IPv4",
        "dhcp": "DHCP", "2131": "DHCP",
    }
    q_low = state["question"].lower()
    detected = {
        proto for kw, proto in keyword_map.items()
        if kw in q_low and proto in SUPPORTED_PROTOCOLS
    }
    if not valid_protocols and not detected and history_str:
        out_of_scope = ("mpls", "is-is", "http/3", "stp", "eigrp", "rip", "vxlan")
        if not any(oos in q_low for oos in out_of_scope):
            h_low = history_str.lower()
            detected = {
                proto for kw, proto in keyword_map.items()
                if kw in h_low and proto in SUPPORTED_PROTOCOLS
            }

    valid_protocols = sorted(set(valid_protocols) | detected)
    latencies, tokens = _update_telemetry(state, "router", time.perf_counter() - t0)

    return {
        "target_protocols": valid_protocols,
        "effective_query": state["question"],
        "node_latencies": latencies,
        "token_usage": tokens,
    }

def retrieve_chunks_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    vs = get_vectorstore()
    protocols = state.get("target_protocols") or []
    query = state.get("effective_query") or state["question"]

    search_kwargs: dict[str, Any] = {"k": 35}
    if len(protocols) == 1:
        search_kwargs["filter"] = {"protocol": protocols[0]}
    elif len(protocols) > 1:
        search_kwargs["filter"] = {"protocol": {"$in": protocols}}

    docs = vs.similarity_search(query, **search_kwargs)

    # Hibrid újrarangsorolás: kulcsszó-egyezés előresorolása és RFC tartalomjegyzékek hátrasorolása
    stopwords = {"the", "and", "for", "are", "what", "how", "with", "that", "from"}
    query_terms = {
        tok for tok in re.findall(r"[a-z0-9\-]+", query.lower())
        if len(tok) > 2 and tok not in stopwords
    }

    def _hybrid_score(rank_idx: int, doc: Any) -> float:
        dense_score = 1.0 / (rank_idx + 1)
        text_lower = f"{doc.metadata.get('section_title', '')} {doc.page_content}".lower()
        hits = sum(1 for term in query_terms if term in text_lower)
        lexical_score = hits / max(len(query_terms), 1)
        toc_penalty = -0.5 if doc.page_content.count(".....") >= 3 else 0.0
        return dense_score + (0.6 * lexical_score) + toc_penalty

    docs = [
        doc for _, doc in sorted(
            enumerate(docs),
            key=lambda pair: _hybrid_score(pair[0], pair[1]),
            reverse=True,
        )
    ]

    # Korábbi körök találatainak megőrzése deduplikálva, az új találatokat előre véve
    existing = state.get("retrieved_docs") or []
    seen_keys: set[tuple[str, str, int]] = set()
    merged: list[dict[str, Any]] = []

    for d in docs:
        meta = d.metadata
        key = (meta.get("rfc_number", ""), meta.get("section_id", ""), int(meta.get("chunk_index", 0)))
        if key not in seen_keys:
            seen_keys.add(key)
            merged.append({"content": d.page_content, "metadata": meta})

    for item in existing:
        meta = item["metadata"]
        key = (meta.get("rfc_number", ""), meta.get("section_id", ""), int(meta.get("chunk_index", 0)))
        if key not in seen_keys and len(merged) < 8:
            seen_keys.add(key)
            merged.append(item)

    latencies, tokens = _update_telemetry(state, "retriever", time.perf_counter() - t0)
    return {
        "retrieved_docs": merged,
        "node_latencies": latencies,
        "token_usage": tokens,
    }

def grade_relevance_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    max_docs = 15 if state.get("provider") == "gemini" else 5
    docs = (state.get("retrieved_docs") or [])[:max_docs]

    if not docs:
        latencies, tokens = _update_telemetry(state, "grader", time.perf_counter() - t0)
        return {
            "is_sufficient": False,
            "grader_feedback": "No matching RFC chunks found in the vector store.",
            "node_latencies": latencies,
            "token_usage": tokens,
        }

    llm = get_llm(state["provider"], temperature=0.0)
    structured_llm = llm.with_structured_output(GradeDecision)

    context_preview = "\n\n---\n\n".join(
        f"Source {i+1} {d['metadata'].get('citation_tag')}:\n{d['content']}"
        for i, d in enumerate(docs[:15])
    )

    prompt = (
        "You are a strict IETF RFC technical reviewer. Determine whether the retrieved RFC excerpts "
        "contain authoritative normative specification text relevant to answering the user's question.\n"
        "Mark is_sufficient as False ONLY if the asked protocol, mechanism, or RFC is absent from the excerpts "
        "or if the excerpts contain only Table of Contents lines without specification details.\n\n"
        f"User question: {state['question']}\n\n"
        f"Retrieved RFC Excerpts:\n{context_preview}"
    )

    try:
        raw_grade = structured_llm.invoke([HumanMessage(content=prompt)])
        grade = (
            raw_grade
            if isinstance(raw_grade, GradeDecision)
            else GradeDecision.model_validate(raw_grade)
        )
    except Exception as exc:
        raise LLMProviderError(f"Relevance Grader LLM hiba ({state['provider']}): {exc}") from exc
    
    is_sufficient = grade.is_sufficient
    if (
        not is_sufficient
        and state.get("provider") == "ollama"
        and bool(state.get("target_protocols"))
        and len(docs) > 0
    ):
        is_sufficient = True

    latencies, tokens = _update_telemetry(state, "grader", time.perf_counter() - t0)
    return {
        "is_sufficient": is_sufficient,
        "grader_feedback": grade.missing_info or grade.reasoning,
        "node_latencies": latencies,
        "token_usage": tokens,
    }

def rewrite_query_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    llm = get_llm(state["provider"], temperature=0.1)

    prompt = (
        "Rewrite the networking query into a concise, high-precision IETF RFC search query "
        "using exact protocol terminology (packet field names, state machine states, timer names, "
        "error codes, or normative terms). Output ONLY the rewritten search query text.\n\n"
        f"Original question: {state['question']}\n"
        f"Previous query: {state.get('effective_query', state['question'])}\n"
        f"Missing information identified: {state.get('grader_feedback', '')}"
    )

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
    except Exception as exc:
        raise LLMProviderError(f"Query Rewriter LLM hiba ({state['provider']}): {exc}") from exc

    in_tok, out_tok = _extract_token_counts(response)
    latencies, tokens = _update_telemetry(
        state, "rewriter", time.perf_counter() - t0, in_tok, out_tok
    )

    return {
        "effective_query": _extract_text(response.content),
        "rewrite_count": int(state.get("rewrite_count", 0)) + 1,
        "node_latencies": latencies,
        "token_usage": tokens,
    }

def synthesize_answer_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    llm = get_llm(state["provider"], temperature=0.0)
    max_docs = 15 if state.get("provider") == "gemini" else 10
    docs = (state.get("retrieved_docs") or [])[:max_docs]

    allowed_tags = sorted({d["metadata"]["citation_tag"] for d in docs if "citation_tag" in d["metadata"]})
    context_block = "\n\n====================\n\n".join(
        f"ALLOWED CITATION TAG: {d['metadata'].get('citation_tag')}\n"
        f"TITLE: {d['metadata'].get('section_title')}\n"
        f"CONTENT:\n{d['content']}"
        for d in docs
    )

    retry_note = ""
    if state.get("citation_feedback"):
        retry_note = (
            "\n\nCRITICAL CORRECTION REQUIRED FROM PREVIOUS DRAFT:\n"
            f"{state['citation_feedback']}\n"
            f"You MUST ONLY use citation tags from this exact list: {', '.join(allowed_tags)}"
        )

    sys_prompt = (
        "You are NetSpec-RAG, a precise IETF networking specification assistant.\n"
        "Answer the user's question using ONLY the provided RFC context.\n"
        "Rules:\n"
        "1. Every technical claim, timer, state transition, header field, or MUST/SHOULD requirement "
        "MUST be cited inline using the exact format (RFC XXXX, Section Y), e.g., (RFC 2328, Section 9.5).\n"
        f"2. You may ONLY cite tags present in ALLOWED CITATION TAGS: {', '.join(allowed_tags)}.\n"
        "3. Do NOT invent section numbers or rely on outside memory.\n"
        "4. Preserve exact normative keywords (MUST, SHOULD, MAY) and field bit widths when present."
        f"{retry_note}"
    )

    history_str = _format_history_snippet(state.get("messages", []), max_turns=2)
    user_prompt = (
        f"Conversation context:\n{history_str}\n\n"
        f"Question: {state['question']}\n\n"
        f"RFC Context:\n{context_block}"
    )

    try:
        response = llm.invoke(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]
        )
    except Exception as exc:
        raise LLMProviderError(f"Synthesizer LLM hiba ({state['provider']}): {exc}") from exc

    in_tok, out_tok = _extract_token_counts(response)
    latencies, tokens = _update_telemetry(
        state, "synthesizer", time.perf_counter() - t0, in_tok, out_tok
    )

    return {
        "draft_answer": _extract_text(response.content),
        "node_latencies": latencies,
        "token_usage": tokens,
    }

def _normalize_tag(rfc_part: str, sec_part: str) -> str:
    rfc_clean = re.sub(r"\s+", " ", rfc_part.strip().upper())
    sec_clean = sec_part.strip().rstrip(".")
    return f"({rfc_clean}, Section {sec_clean})"

def verify_citations_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    draft = state.get("draft_answer", "")
    docs = state.get("retrieved_docs") or []

    allowed_map: dict[str, dict[str, Any]] = {}
    for d in docs:
        meta = d.get("metadata", {})
        tag = meta.get("citation_tag")
        if tag:
            norm = _normalize_tag(meta.get("rfc_number", ""), meta.get("section_id", ""))
            allowed_map[norm.lower()] = d

    found_matches = CITATION_PATTERN.findall(draft)
    normalized_found = [_normalize_tag(rfc, sec) for rfc, sec in found_matches]

    invalid_tags = [
        tag for tag in normalized_found if tag.lower() not in allowed_map
    ]

    # Legalább 1 érvényes citáció kötelező, és nem lehet hallucinált hivatkozás
    is_valid = len(normalized_found) > 0 and len(invalid_tags) == 0

    cited_sources: list[dict[str, Any]] = []
    seen_tags: set[str] = set()
    for tag in normalized_found:
        key = tag.lower()
        if key in allowed_map and key not in seen_tags:
            seen_tags.add(key)
            doc_item = allowed_map[key]
            cited_sources.append(
                {
                    "citation_tag": doc_item["metadata"]["citation_tag"],
                    "rfc_number": doc_item["metadata"]["rfc_number"],
                    "protocol": doc_item["metadata"]["protocol"],
                    "section_id": doc_item["metadata"]["section_id"],
                    "section_title": doc_item["metadata"]["section_title"],
                    "excerpt": doc_item["content"],
                }
            )

    feedback = ""
    if not normalized_found:
        feedback = "Your draft contained no valid (RFC XXXX, Section Y) citations."
    elif invalid_tags:
        feedback = (
            f"Invalid/unretrieved citations detected: {', '.join(invalid_tags)}. "
            "Remove them and cite only retrieved sections."
        )

    latencies, tokens = _update_telemetry(state, "verifier", time.perf_counter() - t0)

    if is_valid:
        return {
            "citation_valid": True,
            "citation_feedback": "",
            "final_answer": draft,
            "cited_sources": cited_sources,
            "abstained": False,
            "messages": [
                HumanMessage(content=state["question"]),
                AIMessage(content=draft),
            ],
            "node_latencies": latencies,
            "token_usage": tokens,
        }

    return {
        "citation_valid": False,
        "citation_feedback": feedback,
        "synth_retries": int(state.get("synth_retries", 0)) + 1,
        "node_latencies": latencies,
        "token_usage": tokens,
    }

def abstain_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    msg = (
        "I cannot answer this question with verified citations because the indexed IETF RFC corpus "
        "(RFC 2328 OSPFv2, RFC 4271 BGP-4, RFC 8200 IPv6, RFC 9293 TCP, RFC 9000 QUIC, "
        "RFC 8446 TLS 1.3, RFC 791 IPv4, and RFC 2131 DHCP) does not contain sufficient "
        "authoritative specification details for this topic."
    )
    latencies, tokens = _update_telemetry(state, "abstain", time.perf_counter() - t0)
    return {
        "final_answer": msg,
        "cited_sources": [],
        "abstained": True,
        "messages": [
            HumanMessage(content=state["question"]),
            AIMessage(content=msg),
        ],
        "node_latencies": latencies,
        "token_usage": tokens,
    }