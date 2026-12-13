from pathlib import Path
import time
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.agent.graph import get_compiled_graph, run_agent
from src.agent.nodes import LLMProviderError, _extract_text
from src.config import SUPPORTED_PROTOCOLS, settings

app = FastAPI(
    title="NetSpec-RAG API",
    description="Agentic IETF RFC Protocol Assistant backed by LangGraph, Chroma, and SQLite.",
    version="1.0.0",
)

class QueryRequest(BaseModel):
    question: str = Field(..., description="Természetes nyelvű hálózati protokoll kérdés.")
    thread_id: str = Field(
        default="default-session",
        description="Munkamenet azonosító a többfordulós SQLite állapottároláshoz.",
    )
    provider: str | None = Field(
        default=None,
        description="LLM szolgáltató: 'gemini' vagy 'ollama'. Üresen hagyva az alapértelmezett fut.",
    )
    allow_fallback: bool = Field(
        default=True,
        description="Ha igaz és a Gemini API hibát ad, automatikusan átvált lokális Ollamára.",
    )

class CitedSource(BaseModel):
    citation_tag: str
    rfc_number: str
    protocol: str
    section_id: str
    section_title: str
    excerpt: str

class QueryResponse(BaseModel):
    question: str
    answer: str
    cited_sources: list[CitedSource]
    abstained: bool
    target_protocols: list[str]
    rewrite_count: int
    provider_used: str
    fallback_used: bool
    node_latencies: dict[str, float]
    total_latency_s: float
    token_usage: dict[str, int]

class HistoryMessage(BaseModel):
    role: str
    content: str

class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage]

@app.get("/health")
def health_check() -> dict[str, Any]:
    chroma_ready = Path(settings.chroma_persist_dir).exists()
    return {
        "status": "ok",
        "default_provider": settings.resolve_provider(),
        "gemini_configured": bool(settings.gemini_api_key.strip()),
        "ollama_model": settings.ollama_model,
        "gemini_model": settings.gemini_model,
        "chroma_indexed": chroma_ready,
        "supported_protocols": SUPPORTED_PROTOCOLS,
    }

@app.post("/query", response_model=QueryResponse)
def query_rfc_agent(payload: QueryRequest) -> QueryResponse:
    cleaned = (payload.question or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="A kérdés nem lehet üres.")
    if len(cleaned) > 2000:
        raise HTTPException(status_code=400, detail="A kérdés túl hosszú (maximum 2000 karakter).")

    t0 = time.perf_counter()
    requested = settings.resolve_provider(payload.provider)
    fallback_used = False

    try:
        result = run_agent(
            question=cleaned,
            thread_id=payload.thread_id,
            provider=requested,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMProviderError as exc:
        if requested == "gemini" and payload.allow_fallback:
            try:
                result = run_agent(
                    question=cleaned,
                    thread_id=payload.thread_id,
                    provider="ollama",
                )
                fallback_used = True
            except Exception as fallback_exc:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"A Gemini API és a lokális Ollama fallback sem érhető el. "
                        f"Gemini hiba: {exc} | Ollama hiba: {fallback_exc}"
                    ),
                ) from fallback_exc
        else:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    total_latency = round(time.perf_counter() - t0, 4)
    sources = [CitedSource(**src) for src in result.get("cited_sources", [])]

    return QueryResponse(
        question=cleaned,
        answer=result.get("final_answer", ""),
        cited_sources=sources,
        abstained=bool(result.get("abstained", False)),
        target_protocols=result.get("target_protocols", []),
        rewrite_count=int(result.get("rewrite_count", 0)),
        provider_used=result.get("provider", requested),
        fallback_used=fallback_used,
        node_latencies=result.get("node_latencies", {}),
        total_latency_s=total_latency,
        token_usage=result.get("token_usage", {"input_tokens": 0, "output_tokens": 0}),
    )

@app.get("/history/{thread_id}", response_model=HistoryResponse)
def get_session_history(thread_id: str) -> HistoryResponse:
    cleaned_id = (thread_id or "").strip()
    if not cleaned_id:
        raise HTTPException(status_code=400, detail="A thread_id nem lehet üres.")

    graph = get_compiled_graph()
    snapshot = graph.get_state({"configurable": {"thread_id": cleaned_id}})
    raw_messages = snapshot.values.get("messages", []) if snapshot and snapshot.values else []

    formatted: list[HistoryMessage] = []
    for msg in raw_messages:
        role = "user" if msg.type == "human" else "assistant"
        formatted.append(HistoryMessage(role=role, content=_extract_text(msg.content)))

    return HistoryResponse(thread_id=cleaned_id, messages=formatted)