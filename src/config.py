from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


RFC_SOURCES: list[dict[str, str]] = [
    {
        "rfc_number": "RFC 2328",
        "protocol": "OSPF",
        "title": "OSPF Version 2",
        "url": "https://www.rfc-editor.org/rfc/rfc2328.txt",
        "filename": "rfc2328.txt",
    },
    {
        "rfc_number": "RFC 4271",
        "protocol": "BGP",
        "title": "A Border Gateway Protocol 4 (BGP-4)",
        "url": "https://www.rfc-editor.org/rfc/rfc4271.txt",
        "filename": "rfc4271.txt",
    },
    {
        "rfc_number": "RFC 8200",
        "protocol": "IPv6",
        "title": "Internet Protocol, Version 6 (IPv6) Specification",
        "url": "https://www.rfc-editor.org/rfc/rfc8200.txt",
        "filename": "rfc8200.txt",
    },
    {
        "rfc_number": "RFC 9293",
        "protocol": "TCP",
        "title": "Transmission Control Protocol (TCP)",
        "url": "https://www.rfc-editor.org/rfc/rfc9293.txt",
        "filename": "rfc9293.txt",
    },
    {
        "rfc_number": "RFC 9000",
        "protocol": "QUIC",
        "title": "QUIC: A UDP-Based Multiplexed and Secure Transport",
        "url": "https://www.rfc-editor.org/rfc/rfc9000.txt",
        "filename": "rfc9000.txt",
    },
    {
        "rfc_number": "RFC 8446",
        "protocol": "TLS",
        "title": "The Transport Layer Security (TLS) Protocol Version 1.3",
        "url": "https://www.rfc-editor.org/rfc/rfc8446.txt",
        "filename": "rfc8446.txt",
    },
    {
        "rfc_number": "RFC 791",
        "protocol": "IPv4",
        "title": "Internet Protocol (IPv4)",
        "url": "https://www.rfc-editor.org/rfc/rfc791.txt",
        "filename": "rfc791.txt",
    },
    {
        "rfc_number": "RFC 2131",
        "protocol": "DHCP",
        "title": "Dynamic Host Configuration Protocol (DHCP)",
        "url": "https://www.rfc-editor.org/rfc/rfc2131.txt",
        "filename": "rfc2131.txt",
    },
]

SUPPORTED_PROTOCOLS: list[str] = [item["protocol"] for item in RFC_SOURCES]

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    default_llm_provider: str = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    chroma_persist_dir: str = "data/chroma_db"
    chroma_collection_name: str = "ietf_rfcs"
    sqlite_db_path: str = "data/checkpoints.sqlite"
    raw_rfc_dir: str = "data/raw_rfcs"
    sample_rfc_dir: str = "data/sample"
    api_base_url: str = "http://localhost:8000"

    # Chunking paraméterek (~450-650 token, 80 token átfedés)
    chunk_target_tokens: int = 550
    chunk_max_tokens: int = 650
    chunk_overlap_tokens: int = 80

    def resolve_provider(self, requested_provider: str | None = None) -> str:
        provider = (requested_provider or self.default_llm_provider).strip().lower()
        if provider == "gemini" and not self.gemini_api_key.strip():
            return "ollama"
        return provider if provider in {"gemini", "ollama"} else "ollama"

    def ensure_directories(self) -> None:
        for path_str in [
            self.chroma_persist_dir,
            self.raw_rfc_dir,
            self.sample_rfc_dir,
            str(Path(self.sqlite_db_path).parent),
        ]:
            Path(path_str).mkdir(parents=True, exist_ok=True)

settings = Settings()