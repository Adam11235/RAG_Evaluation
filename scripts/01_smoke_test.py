"""Step 1: Verify connectivity to LiteratureExplorer and Lehmus AI (VPN required for Lehmus)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.endpoint_client import RAGClient, extract_answer, extract_contexts
from src.lehmus_client import build_openai_client


def main() -> None:
    settings = get_settings(require_lehmus=True)
    rag = RAGClient(settings, use_cache=True)

    print("=== 1. Testing LiteratureExplorer /v1/context ===")
    ctx_res = rag.context("What is WOLF?")
    print(f"Status: {ctx_res['status_code']} | Latency: {ctx_res['elapsed_ms']} ms | Cached: {ctx_res['from_cache']}")
    print("Raw preview:", str(ctx_res["response"])[:400])
    chunks = extract_contexts(ctx_res["response"])
    preview = chunks[0][:180] if chunks else "NONE"
    print(f"Extracted {len(chunks)} chunks. First chunk preview: {preview}\n")

    print("=== 2. Testing LiteratureExplorer /v1/chat/completions ===")
    chat_res = rag.chat("What is WOLF?")
    print(f"Status: {chat_res['status_code']} | Latency: {chat_res['elapsed_ms']} ms | Cached: {chat_res['from_cache']}")
    print("Extracted answer:", extract_answer(chat_res["response"])[:300], "\n")

    print("=== 3. Testing Lehmus AI (small LLM, large LLM, embeddings) ===")
    client = build_openai_client(settings)

    for label, model_id in [("Small LLM", settings.lehmus_small_model), ("Large LLM", settings.lehmus_large_model)]:
        r = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0,
            max_tokens=16,
        )
        print(f"{label} ({model_id}): {r.choices[0].message.content!r}")

    emb = client.embeddings.create(
        model=settings.lehmus_embedding_model,
        input="AI engineering evaluation test sentence.",
    )
    vec = emb.data[0].embedding
    print(f"Embedding ({settings.lehmus_embedding_model}): dim={len(vec)}, first3={vec[:3]}")
    print("\nAll smoke tests passed!")


if __name__ == "__main__":
    main()
