from unittest.mock import patch
from fastapi.testclient import TestClient
import pytest
from src.agent.graph import run_agent
from src.agent.nodes import LLMProviderError, verify_citations_node
from src.api.main import app
from src.config import Settings
from src.ingestion.parser import (
    chunk_rfc_sections,
    parse_rfc_sections,
    strip_rfc_headers_and_footers,
)

SAMPLE_RAW_RFC = """
RFC 2328                      OSPF Version 2                  April 1998

1.  Introduction

   This memo documents version 2 of the OSPF protocol.

Moy                         Standards Track                     [Page 1]
\x0c
RFC 2328                      OSPF Version 2                  April 1998

    C.3 Interface parameters

   HelloInterval
      The length of time, in seconds, between the Hello packets that the
      router sends on the interface. Sample value for a local area
      network: 10 seconds.
"""

def test_rfc_parser_strips_headers_and_extracts_sections() -> None:
    cleaned = strip_rfc_headers_and_footers(SAMPLE_RAW_RFC)
    assert "[Page 1]" not in cleaned
    assert "\x0c" not in cleaned

    sections = parse_rfc_sections(cleaned)
    section_ids = [s["section_id"] for s in sections]
    assert "1" in section_ids
    assert "C.3" in section_ids

    docs = chunk_rfc_sections(sections, rfc_number="RFC 2328", protocol="OSPF")
    assert len(docs) >= 2
    assert any(d.metadata["citation_tag"] == "(RFC 2328, Section C.3)" for d in docs)

def test_citation_verifier_validates_retrieved_tags_only() -> None:
    retrieved = [
        {
            "content": "Sample value for a local area network: 10 seconds.",
            "metadata": {
                "rfc_number": "RFC 2328",
                "protocol": "OSPF",
                "section_id": "C.3",
                "section_title": "Interface parameters",
                "citation_tag": "(RFC 2328, Section C.3)",
            },
        }
    ]

    # 1. Érvényes hivatkozás elfogadása
    valid_state = {
        "question": "HelloInterval?",
        "draft_answer": "The default HelloInterval is 10 seconds (RFC 2328, Section C.3).",
        "retrieved_docs": retrieved,
        "synth_retries": 0,
        "node_latencies": {},
        "token_usage": {},
    }
    res_ok = verify_citations_node(valid_state)  # type: ignore[arg-type]
    assert res_ok["citation_valid"] is True
    assert len(res_ok["cited_sources"]) == 1

    # 2. Hallucinált (nem lekérdezett) fejezet elutasítása
    hallucinated_state = {
        "question": "HelloInterval?",
        "draft_answer": "The value is 10 seconds (RFC 2328, Section 99.9).",
        "retrieved_docs": retrieved,
        "synth_retries": 0,
        "node_latencies": {},
        "token_usage": {},
    }
    res_bad = verify_citations_node(hallucinated_state)  # type: ignore[arg-type]
    assert res_bad["citation_valid"] is False
    assert "RFC 2328, Section 99.9" in res_bad["citation_feedback"]

def test_empty_input_rejected_in_agent_and_api() -> None:
    with pytest.raises(ValueError):
        run_agent("   ")

    client = TestClient(app)
    resp = client.post("/query", json={"question": "   ", "thread_id": "t1"})
    assert resp.status_code == 400

def test_api_fallback_on_gemini_failure() -> None:
    client = TestClient(app)
    def fake_run_agent(question: str, thread_id: str, provider: str | None = None):
        if provider == "gemini":
            raise LLMProviderError("Simulated 429 Quota Exceeded")
        return {
            "final_answer": "Fallback answer from Ollama (RFC 8200, Section 3).",
            "cited_sources": [],
            "abstained": False,
            "target_protocols": ["IPv6"],
            "rewrite_count": 0,
            "provider": "ollama",
            "node_latencies": {"router": 0.1},
            "token_usage": {"input_tokens": 50, "output_tokens": 20},
        }

    with patch("src.api.main.run_agent", side_effect=fake_run_agent):
        resp = client.post(
            "/query",
            json={"question": "Explain IPv6 header", "provider": "gemini", "allow_fallback": True},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["fallback_used"] is True
        assert body["provider_used"] == "ollama"

def test_provider_resolves_to_ollama_when_no_api_key() -> None:
    cfg = Settings(gemini_api_key="", default_llm_provider="gemini")
    assert cfg.resolve_provider() == "ollama"