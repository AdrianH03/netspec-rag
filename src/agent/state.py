from typing import Annotated, Any, Literal, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

ProtocolLiteral = Literal[
    "OSPF", "BGP", "IPv6", "TCP", "QUIC", "TLS", "IPv4", "DHCP"
]

class RouteDecision(BaseModel):
    protocols: list[ProtocolLiteral] = Field(
        default_factory=list,
        description=(
            "A kérdésben érintett IETF protokollok listája a támogatottak közül "
            "(OSPF, BGP, IPv6, TCP, QUIC, TLS, IPv4, DHCP). "
            "Üres lista, ha egyik támogatott protokoll sem érintett."
        ),
    )
    is_multi_protocol: bool = Field(
        default=False,
        description="Igaz, ha a kérdés egynél több protokollt hasonlít össze vagy kapcsol össze.",
    )
    reasoning: str = Field(
        default="",
        description="Rövid indoklás, miért ezek a protokollok relevánsak.",
    )

class GradeDecision(BaseModel):
    is_sufficient: bool = Field(
        description=(
            "Igaz, ha a lekérdezett RFC szakaszok tartalmazzák a kérdés "
            "pontos megválaszolásához szükséges szabályt, mezőt, időzítőt vagy állapotot."
        )
    )
    missing_info: str = Field(
        default="",
        description="Ha nem elégséges, milyen konkrét IETF fogalom, fejezet vagy paraméter hiányzik.",
    )
    reasoning: str = Field(
        default="",
        description="Rövid szakmai értékelés a kontextusról.",
    )

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    effective_query: str
    provider: str

    target_protocols: list[str]
    retrieved_docs: list[dict[str, Any]]

    is_sufficient: bool
    grader_feedback: str
    rewrite_count: int

    draft_answer: str
    citation_valid: bool
    citation_feedback: str
    synth_retries: int

    final_answer: str
    cited_sources: list[dict[str, Any]]
    abstained: bool

    # Telemetria a kiértékeléshez (latencia másodpercben, tokenszámok)
    node_latencies: dict[str, float]
    token_usage: dict[str, int]