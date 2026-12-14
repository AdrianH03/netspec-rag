import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.baseline_rag import run_baseline_rag
from src.agent.graph import run_agent
from src.agent.nodes import CITATION_REGEX, get_llm, get_vectorstore
from src.config import settings

# Gemini Flash Lite becsult arak ($ / 1M token)
PRICE_INPUT_PER_1M = 0.075
PRICE_OUTPUT_PER_1M = 0.30


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return round(ordered[idx], 4)


def _compute_ragas_scores(
    records: list[dict[str, Any]],
    provider: str,
) -> dict[str, float]:
    """Kiszamitja a Ragas metrikakat (faithfulness, answer_relevancy, context_precision, context_recall)."""
    answerable = [r for r in records if not r["should_abstain"] and r["contexts"]]
    if not answerable:
        return {}

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        vs = get_vectorstore()
        raw_emb = getattr(vs, "embeddings", None) or getattr(vs, "_embedding_function", None)
        if raw_emb is None:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            raw_emb = HuggingFaceEmbeddings(model_name=settings.embedding_model)

        eval_llm = LangchainLLMWrapper(get_llm(provider, temperature=0.0))
        eval_emb = LangchainEmbeddingsWrapper(raw_emb)

        ds = Dataset.from_dict(
            {
                "question": [r["question"] for r in answerable],
                "answer": [r["answer"] for r in answerable],
                "contexts": [r["contexts"] for r in answerable],
                "ground_truth": [r["ground_truth"] for r in answerable],
            }
        )

        result = evaluate(
            dataset=ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=eval_llm,
            embeddings=eval_emb,
            raise_exceptions=False,
        )
        df = result.to_pandas()
        scores: dict[str, float] = {}
        for col in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
            if col in df.columns:
                val = pd.to_numeric(df[col], errors="coerce").dropna().mean()
                scores[col] = round(float(val), 4) if not pd.isna(val) else 0.0
        return scores
    except Exception as exc:
        print(f"[FIGYELEM] Ragas kiertekeles hiba miatt kihagyva: {exc}")
        return {}


def _summarize_system(
    records: list[dict[str, Any]],
    ragas_scores: dict[str, float],
) -> dict[str, Any]:
    latencies = [r["latency_s"] for r in records]
    total_in = sum(r["input_tokens"] for r in records)
    total_out = sum(r["output_tokens"] for r in records)

    # 1. Hivatkozasi pontossag (megvalaszolhato kerdeseknel hany hivatkozas szarmazik tenylegesen lekert szekciobol)
    answerable = [r for r in records if not r["should_abstain"]]
    all_cited = [c for r in answerable for c in r["cited_tags"]]
    all_valid = [c for r in answerable for c in r["valid_citations"]]
    citation_precision = round(len(all_valid) / len(all_cited), 4) if all_cited else 0.0
    answered_with_valid_cite = sum(
        1 for r in answerable if (not r["abstained"]) and len(r["valid_citations"]) > 0
    )
    grounded_answer_rate = (
        round(answered_with_valid_cite / len(answerable), 4) if answerable else 0.0
    )

    # 2. Out-of-Scope Abstention pontossag (10 OOS kerdesbol mennyinel tagadta meg helyesen)
    oos_items = [r for r in records if r["should_abstain"]]
    oos_correct = sum(1 for r in oos_items if r["abstained"])
    oos_abstention_rate = round(oos_correct / len(oos_items), 4) if oos_items else 0.0

    # 3. Koltseg becsles
    est_cost_usd = round(
        (total_in / 1_000_000) * PRICE_INPUT_PER_1M + (total_out / 1_000_000) * PRICE_OUTPUT_PER_1M,
        5,
    )

    return {
        "total_queries": len(records),
        "ragas": ragas_scores,
        "citation_precision": citation_precision,
        "grounded_answer_rate": grounded_answer_rate,
        "oos_abstention_rate": oos_abstention_rate,
        "mean_latency_s": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
        "p95_latency_s": _percentile(latencies, 95),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "estimated_cost_usd": est_cost_usd,
        "avg_rewrites": round(
            sum(r.get("rewrite_count", 0) for r in records) / len(records), 4
        )
        if records
        else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NetSpec-RAG vs. Linear Baseline Benchmark")
    parser.add_argument("--dataset", default="data/eval_dataset.json")
    parser.add_argument("--provider", default=None, help="'gemini' vagy 'ollama'")
    parser.add_argument("--limit", type=int, default=0, help="Csak az elso N kerdes futtatasa (0 = osszes)")
    parser.add_argument("--sleep", type=float, default=1.0, help="Szunet (mp) API hivasok kozott")
    parser.add_argument("--skip-ragas", action="store_true", help="Csak determinisztikus metrikak szamitasa")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Hianyzik a tesztkeszlet: {dataset_path}. Futtasd elobb: python eval/build_dataset.py")

    items: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if args.limit > 0:
        # Kiegyensulyozott reszhalmazt valasztunk minden kategoriabol
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_cat.setdefault(it["category"], []).append(it)
        selected: list[dict[str, Any]] = []
        idx = 0
        while len(selected) < min(args.limit, len(items)):
            for cat in ("single_protocol", "multi_protocol", "out_of_scope"):
                if idx < len(by_cat.get(cat, [])) and len(selected) < args.limit:
                    selected.append(by_cat[cat][idx])
            idx += 1
        items = selected

    active_provider = settings.resolve_provider(args.provider)
    print(f"Benchmark inditasa | Kerdesek szama: {len(items)} | Motor: {active_provider}")

    baseline_records: list[dict[str, Any]] = []
    agent_records: list[dict[str, Any]] = []

    for i, item in enumerate(items, start=1):
        q = item["question"]
        print(f"[{i}/{len(items)}] ({item['category']}) {q[:75]}...")

        # A) Linear LCEL Baseline
        b_res = run_baseline_rag(q, provider=active_provider, k=6)
        baseline_records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "should_abstain": item["should_abstain"],
                "ground_truth": item["ground_truth"],
                **b_res,
            }
        )
        if args.sleep > 0:
            time.sleep(args.sleep)

        # B) Agentic NetSpec-RAG (LangGraph)
        t0 = time.perf_counter()
        a_state = run_agent(q, thread_id=f"bench-{item['id']}", provider=active_provider)
        a_latency = round(time.perf_counter() - t0, 4)

        retrieved_docs = a_state.get("retrieved_docs", [])
        contexts = [d["content"] for d in retrieved_docs]
        retrieved_tags = {d["metadata"].get("citation_tag", "") for d in retrieved_docs}
        answer = a_state.get("final_answer", "")
        raw_matches = CITATION_REGEX.findall(answer)
        cited_tags = [f"(RFC {rfc_num}, Section {sec_id})" for rfc_num, sec_id in raw_matches]
        valid_citations = [t for t in cited_tags if t in retrieved_tags]
        tok = a_state.get("token_usage", {"input_tokens": 0, "output_tokens": 0})

        agent_records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "should_abstain": item["should_abstain"],
                "ground_truth": item["ground_truth"],
                "question": q,
                "answer": answer,
                "contexts": contexts,
                "retrieved_tags": sorted(retrieved_tags),
                "cited_tags": cited_tags,
                "valid_citations": valid_citations,
                "abstained": bool(a_state.get("abstained", False)),
                "rewrite_count": int(a_state.get("rewrite_count", 0)),
                "latency_s": a_latency,
                "input_tokens": int(tok.get("input_tokens", 0)),
                "output_tokens": int(tok.get("output_tokens", 0)),
                "provider": active_provider,
            }
        )
        if args.sleep > 0:
            time.sleep(args.sleep)

    b_ragas = {} if args.skip_ragas else _compute_ragas_scores(baseline_records, active_provider)
    a_ragas = {} if args.skip_ragas else _compute_ragas_scores(agent_records, active_provider)

    summary = {
        "provider": active_provider,
        "linear_baseline": _summarize_system(baseline_records, b_ragas),
        "netspec_agentic_rag": _summarize_system(agent_records, a_ragas),
    }

    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Reszletes soronkenti CSV export
    rows = []
    for b, a in zip(baseline_records, agent_records):
        rows.append(
            {
                "id": b["id"],
                "category": b["category"],
                "should_abstain": b["should_abstain"],
                "question": b["question"],
                "baseline_abstained": b["abstained"],
                "agent_abstained": a["abstained"],
                "baseline_valid_cites": len(b["valid_citations"]),
                "agent_valid_cites": len(a["valid_citations"]),
                "agent_rewrites": a["rewrite_count"],
                "baseline_latency_s": b["latency_s"],
                "agent_latency_s": a["latency_s"],
                "baseline_answer": b["answer"],
                "agent_answer": a["answer"],
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "detailed_predictions.csv", index=False, encoding="utf-8")

    print("\n=== BENCHMARK OSSZEFOGLALO ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nEredmenyek elmentve ide: {out_dir}")

if __name__ == "__main__":
    main()