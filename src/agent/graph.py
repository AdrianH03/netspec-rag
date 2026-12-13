import sqlite3
from typing import Any, Literal
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from src.agent.nodes import (
    abstain_node,
    grade_relevance_node,
    retrieve_chunks_node,
    rewrite_query_node,
    route_query_node,
    synthesize_answer_node,
    verify_citations_node,
)
from src.agent.state import AgentState
from src.config import settings


def _route_after_grader(state: AgentState) -> Literal["synthesizer", "rewriter", "abstain"]:
    if state.get("is_sufficient"):
        return "synthesizer"
    if int(state.get("rewrite_count", 0)) < 2:
        return "rewriter"
    return "abstain"


def _route_after_verifier(state: AgentState) -> Literal["end", "synthesizer", "abstain"]:
    if state.get("citation_valid"):
        return "end"
    if int(state.get("synth_retries", 0)) <= 1:
        return "synthesizer"
    return "abstain"


def build_graph(use_checkpointer: bool = True):
    workflow = StateGraph(AgentState)

    workflow.add_node("router", route_query_node)
    workflow.add_node("retriever", retrieve_chunks_node)
    workflow.add_node("grader", grade_relevance_node)
    workflow.add_node("rewriter", rewrite_query_node)
    workflow.add_node("synthesizer", synthesize_answer_node)
    workflow.add_node("verifier", verify_citations_node)
    workflow.add_node("abstain", abstain_node)

    workflow.add_edge(START, "router")
    workflow.add_edge("router", "retriever")
    workflow.add_edge("retriever", "grader")

    workflow.add_conditional_edges(
        "grader",
        _route_after_grader,
        {
            "synthesizer": "synthesizer",
            "rewriter": "rewriter",
            "abstain": "abstain",
        },
    )
    workflow.add_edge("rewriter", "retriever")
    workflow.add_edge("synthesizer", "verifier")

    workflow.add_conditional_edges(
        "verifier",
        _route_after_verifier,
        {
            "end": END,
            "synthesizer": "synthesizer",
            "abstain": "abstain",
        },
    )
    workflow.add_edge("abstain", END)

    if use_checkpointer:
        settings.ensure_directories()
        conn = sqlite3.connect(settings.sqlite_db_path, check_same_thread=False)
        checkpointer = SqliteSaver(conn)
        return workflow.compile(checkpointer=checkpointer)

    return workflow.compile()


_COMPILED_GRAPH = None


def get_compiled_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_graph(use_checkpointer=True)
    return _COMPILED_GRAPH


def run_agent(
    question: str,
    thread_id: str = "default-session",
    provider: str | None = None,
) -> dict[str, Any]:
    """Futtat egy kérdést a NetSpec-RAG LangGraph ágensen."""
    cleaned_q = (question or "").strip()
    if not cleaned_q:
        raise ValueError("A kérdés nem lehet üres.")

    resolved_provider = settings.resolve_provider(provider)
    graph = get_compiled_graph()

    initial_state: dict[str, Any] = {
        "question": cleaned_q,
        "effective_query": cleaned_q,
        "provider": resolved_provider,
        "target_protocols": [],
        "retrieved_docs": [],
        "is_sufficient": False,
        "grader_feedback": "",
        "rewrite_count": 0,
        "draft_answer": "",
        "citation_valid": False,
        "citation_feedback": "",
        "synth_retries": 0,
        "final_answer": "",
        "cited_sources": [],
        "abstained": False,
        "node_latencies": {},
        "token_usage": {"input_tokens": 0, "output_tokens": 0},
    }

    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(initial_state, config=config)
    return result

if __name__ == "__main__":
    res = run_agent(
        "What is the default HelloInterval and RouterDeadInterval in OSPFv2 on broadcast networks?",
        thread_id="cli-smoke-test",
    )
    print("Provider:", res["provider"])
    print("Abstained:", res["abstained"])
    print("Rewrite count:", res["rewrite_count"])
    print("Latencies (s):", res["node_latencies"])
    print("\nAnswer:\n", res["final_answer"])