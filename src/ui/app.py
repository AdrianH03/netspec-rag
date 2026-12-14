from pathlib import Path
import sys
import uuid
import httpx
import streamlit as st

# Biztosítja, hogy a projekt gyökere benne legyen a Python elérési útban
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import settings

st.set_page_config(
    page_title="NetSpec-RAG | IETF RFC Assistant",
    page_icon="🌐",
    layout="wide",
)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

def fetch_health() -> dict | None:
    try:
        resp = httpx.get(f"{settings.api_base_url}/health", timeout=5.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None

def load_history_from_api(thread_id: str) -> None:
    try:
        resp = httpx.get(f"{settings.api_base_url}/history/{thread_id}", timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        st.session_state.chat_history = [
            {"role": m["role"], "content": m["content"], "meta": None}
            for m in data.get("messages", [])
        ]
        st.toast(f"Előzmények betöltve ({len(st.session_state.chat_history)} üzenet).")
    except Exception as exc:
        st.error(f"Nem sikerült betölteni a munkamenetet: {exc}")


with st.sidebar:
    st.header("NetSpec-RAG Beállítások")
    health = fetch_health()
    if health:
        st.success("FastAPI Backend: Online")
        st.caption(f"Indexelt protokollok: {', '.join(health.get('supported_protocols', []))}")
    else:
        st.error("FastAPI Backend: Offline (indítsd el az uvicorn szervert!)")

    st.divider()
    provider_choice = st.radio(
        "Inferencia motor (Cloud vs. Local)",
        options=["gemini", "ollama"],
        index=0 if settings.resolve_provider() == "gemini" else 1,
        format_func=lambda x: (
            f"Cloud: Gemini ({settings.gemini_model})"
            if x == "gemini"
            else f"Local Offline: Ollama ({settings.ollama_model})"
        ),
    )
    allow_fallback = st.checkbox(
        "Automatikus Ollama fallback API hiba esetén",
        value=True,
    )

    st.divider()
    st.subheader("Munkamenet (SQLite)")
    session_input = st.text_input("Thread ID", value=st.session_state.thread_id)
    if session_input.strip() != st.session_state.thread_id:
        st.session_state.thread_id = session_input.strip()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Új chat", use_container_width=True):
            st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
            st.session_state.chat_history = []
            st.rerun()
    with col2:
        if st.button("Betöltés", use_container_width=True):
            load_history_from_api(st.session_state.thread_id)
            st.rerun()


st.title("NetSpec-RAG: Agentic IETF RFC Assistant")
st.caption(
    "Hivatkozás-ellenőrzött protokoll asszisztens (OSPFv2, BGP-4, IPv6, TCP, QUIC, TLS 1.3, IPv4, DHCP)"
)

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        meta = item.get("meta")
        if meta:
            if meta.get("fallback_used"):
                st.warning("A Gemini API hiba miatt a válasz lokális Ollama modellel készült.")

            cols = st.columns(4)
            cols[0].metric("Motor", meta.get("provider_used", "-"))
            cols[1].metric("Latencia", f"{meta.get('total_latency_s', 0):.2f} s")
            cols[2].metric("Query Rewrite", f"{meta.get('rewrite_count', 0)} kör")
            cols[3].metric("Állapot", "Abstained" if meta.get("abstained") else "Verified")

            sources = meta.get("cited_sources") or []
            if sources:
                with st.expander(f"Hitelesített RFC források ({len(sources)} szakasz)"):
                    for src in sources:
                        st.markdown(
                            f"**{src['citation_tag']} — {src['section_title']}** (`{src['protocol']}`)"
                        )
                        st.code(src["excerpt"], language="text")

user_prompt = st.chat_input("Kérdezz az RFC specifikációkról (pl. TCP 3-way handshake vs. QUIC 1-RTT)...")

if user_prompt is not None:
    if not user_prompt.strip():
        st.warning("Kérlek írj be egy nem üres kérdést!")
    else:
        st.session_state.chat_history.append(
            {"role": "user", "content": user_prompt.strip(), "meta": None}
        )
        with st.chat_message("user"):
            st.markdown(user_prompt.strip())

        with st.chat_message("assistant"):
            with st.spinner("LangGraph ágens futtatása (Routing -> Retrieval -> Grading -> Verification)..."):
                try:
                    resp = httpx.post(
                        f"{settings.api_base_url}/query",
                        json={
                            "question": user_prompt.strip(),
                            "thread_id": st.session_state.thread_id,
                            "provider": provider_choice,
                            "allow_fallback": allow_fallback,
                        },
                        timeout=120.0,
                    )
                    if resp.status_code != 200:
                        detail = resp.json().get("detail", resp.text)
                        st.error(f"API Hiba ({resp.status_code}): {detail}")
                    else:
                        data = resp.json()
                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": data["answer"],
                                "meta": data,
                            }
                        )
                        st.rerun()
                except httpx.ConnectError:
                    st.error(
                        "Nem érhető el a FastAPI szerver! Indítsd el előbb: "
                        "`uvicorn src.api.main:app --reload`"
                    )
                except Exception as exc:
                    st.error(f"Váratlan hiba történt: {exc}")