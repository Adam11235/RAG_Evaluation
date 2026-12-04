"""Central configuration loader. Reads secrets strictly from .env / environment."""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    rag_base_url: str
    rag_api_key: str
    lehmus_base_url: str
    lehmus_api_key: str
    lehmus_small_model: str
    lehmus_large_model: str
    lehmus_embedding_model: str
    rag_max_concurrency: int
    rag_max_total_requests: int
    ragas_max_workers: int


def get_settings(require_lehmus: bool = False) -> Settings:
    rag_base_url = os.getenv("RAG_API_BASE_URL", "").rstrip("/")
    rag_api_key = os.getenv("RAG_API_KEY", "").strip()
    lehmus_base_url = os.getenv("LEHMUS_API_BASE_URL", "https://api.lehmus-ai.oulu.fi/v1").rstrip("/")
    lehmus_api_key = os.getenv("LEHMUS_API_KEY", "").strip()

    if not rag_base_url or not rag_api_key:
        raise EnvironmentError(
            "Missing RAG_API_BASE_URL or RAG_API_KEY. Copy .env.example to .env and fill in your credentials."
        )
    if require_lehmus and not lehmus_api_key:
        raise EnvironmentError(
            "Missing LEHMUS_API_KEY in .env (also ensure University of Oulu VPN is active)."
        )

    return Settings(
        rag_base_url=rag_base_url,
        rag_api_key=rag_api_key,
        lehmus_base_url=lehmus_base_url,
        lehmus_api_key=lehmus_api_key,
        lehmus_small_model=os.getenv("LEHMUS_SMALL_MODEL", "wnofibsjlomanbprgbdp"),
        lehmus_large_model=os.getenv("LEHMUS_LARGE_MODEL", "azsydsttjnlbfjbgqnwd"),
        lehmus_embedding_model=os.getenv("LEHMUS_EMBEDDING_MODEL", "sxnzyzvwqxurdogkfxoe"),
        rag_max_concurrency=int(os.getenv("RAG_MAX_CONCURRENCY", "2")),
        rag_max_total_requests=int(os.getenv("RAG_MAX_TOTAL_REQUESTS", "950")),
        ragas_max_workers=int(os.getenv("RAGAS_MAX_WORKERS", "4")),
    )
