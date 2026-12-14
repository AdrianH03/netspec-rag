import argparse
import shutil
import time
from pathlib import Path
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import RFC_SOURCES, settings
from src.ingestion.downloader import download_all_rfcs
from src.ingestion.parser import (
    chunk_rfc_sections,
    parse_rfc_sections,
    strip_rfc_headers_and_footers,
)

def get_embedding_function() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )

def build_documents(sample_only: bool = False) -> list[Document]:
    all_docs: list[Document] = []
    if sample_only:
        sample_file = Path(settings.sample_rfc_dir) / "rfc8200_sample.txt"
        if not sample_file.exists():
            raise FileNotFoundError(f"Hiányzó mintafájl: {sample_file}")
        raw_text = sample_file.read_text(encoding="utf-8", errors="replace")
        cleaned = strip_rfc_headers_and_footers(raw_text)
        sections = parse_rfc_sections(cleaned)
        docs = chunk_rfc_sections(
            sections=sections,
            rfc_number="RFC 8200",
            protocol="IPv6",
            target_tokens=settings.chunk_target_tokens,
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        print(f"[SAMPLE] RFC 8200 minta -> {len(sections)} szekció, {len(docs)} chunk")
        return docs

    download_all_rfcs(force=False)
    raw_dir = Path(settings.raw_rfc_dir)

    for source in RFC_SOURCES:
        file_path = raw_dir / source["filename"]
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        cleaned = strip_rfc_headers_and_footers(raw_text)
        sections = parse_rfc_sections(cleaned)
        docs = chunk_rfc_sections(
            sections=sections,
            rfc_number=source["rfc_number"],
            protocol=source["protocol"],
            target_tokens=settings.chunk_target_tokens,
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        print(
            f"[PARSE] {source['rfc_number']} ({source['protocol']}): "
            f"{len(sections)} szekció -> {len(docs)} chunk"
        )
        all_docs.extend(docs)

    return all_docs

def index_corpus(sample_only: bool = False) -> None:
    t0 = time.perf_counter()
    settings.ensure_directories()

    persist_dir = Path(settings.chroma_persist_dir)
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    docs = build_documents(sample_only=sample_only)
    print(f"\n[EMBED] Modell betöltése: {settings.embedding_model} ...")
    embeddings = get_embedding_function()

    print(f"[CHROMA] {len(docs)} chunk indexelése ide: {persist_dir} ...")
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=settings.chroma_collection_name,
        persist_directory=str(persist_dir),
    )

    elapsed = time.perf_counter() - t0
    print(f"[DONE] Sikeres indexelés! Összesen {len(docs)} chunk mentve ({elapsed:.2f} s).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IETF RFC Chroma Indexer")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Csak a data/sample/rfc8200_sample.txt mintafájl indexelése",
    )
    args = parser.parse_args()
    index_corpus(sample_only=args.sample)