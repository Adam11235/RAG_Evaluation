"""OpenAI-compatible wrappers for Lehmus AI models (LLM judge + 512-token-safe embeddings)."""

from typing import List, Optional
from openai import OpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from src.config import Settings


class TruncatingOpenAIEmbeddings(OpenAIEmbeddings):
    """OpenAIEmbeddings subclass that clips texts to stay safely under Lehmus's 512-token cap.

    Sets check_embedding_ctx_length=False so plain strings (not token ID arrays) are sent.
    """

    max_chars: int = 1400

    def _clip(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return " "
        return text[: self.max_chars]

    def embed_documents(self, texts: List[str], chunk_size: Optional[int] = None) -> List[List[float]]:
        clipped = [self._clip(t) for t in texts]
        return super().embed_documents(clipped, chunk_size=chunk_size)

    def embed_query(self, text: str) -> List[float]:
        return super().embed_query(self._clip(text))

    async def aembed_documents(self, texts: List[str], chunk_size: Optional[int] = None) -> List[List[float]]:
        clipped = [self._clip(t) for t in texts]
        return await super().aembed_documents(clipped, chunk_size=chunk_size)

    async def aembed_query(self, text: str) -> List[float]:
        return await super().aembed_query(self._clip(text))


def build_openai_client(settings: Settings) -> OpenAI:
    return OpenAI(
        api_key=settings.lehmus_api_key,
        base_url=settings.lehmus_base_url,
        timeout=120.0,
    )


def build_ragas_llm(settings: Settings, use_large: bool = True) -> LangchainLLMWrapper:
    model_id = settings.lehmus_large_model if use_large else settings.lehmus_small_model
    chat = ChatOpenAI(
        model=model_id,
        api_key=settings.lehmus_api_key,
        base_url=settings.lehmus_base_url,
        temperature=0.0,
        timeout=180,
        max_retries=3,
    )
    return LangchainLLMWrapper(chat)


def build_ragas_embeddings(settings: Settings) -> LangchainEmbeddingsWrapper:
    emb = TruncatingOpenAIEmbeddings(
        model=settings.lehmus_embedding_model,
        api_key=settings.lehmus_api_key,
        base_url=settings.lehmus_base_url,
        check_embedding_ctx_length=False,
        timeout=120,
        max_retries=3,
    )
    return LangchainEmbeddingsWrapper(emb)
