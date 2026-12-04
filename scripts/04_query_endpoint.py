"""Step 4: Query /v1/context and /v1/chat/completions for every question in the test set.

Saves all raw responses and latency measurements to outputs/raw_responses.jsonl.
Respects max 2 parallel requests and caches every response.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ROOT_DIR, get_settings
from src.endpoint_client import RAGClient, extract_answer, extract_contexts


def load_testset(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path).fillna("").to_dict(orient="records")
    return json.loads(path.read_text(encoding="utf-8"))


def query_single(rag: RAGClient, item: Dict[str, Any]) -> Dict[str, Any]:
    q = str(item["question"])
    ctx_res = rag.context(q)
    chat_res = rag.chat(q)
    return {
        "id": item.get("id"),
        "question_type": item.get("question_type"),
        "source_document": item.get("source_document"),
        "question": q,
        "reference_answer": item.get("reference_answer", ""),
        "retrieved_contexts": extract_contexts(ctx_res["response"]),
        "answer": extract_answer(chat_res["response"]),
        "context_status_code": ctx_res["status_code"],
        "context_elapsed_ms": ctx_res["elapsed_ms"],
        "chat_status_code": chat_res["status_code"],
        "chat_elapsed_ms": chat_res["elapsed_ms"],
        "raw_context_response": ctx_res["response"],
        "raw_chat_response": chat_res["response"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect raw responses from LiteratureExplorer.")
    parser.add_argument("--testset", type=Path, default=ROOT_DIR / "data" / "testset.json")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "outputs" / "raw_responses.jsonl")
    parser.add_argument("--workers", type=int, default=2, help="Max concurrent requests (keep <= 3)")
    args = parser.parse_args()

    if args.workers > 3:
        raise ValueError("Assignment rules restrict concurrency to at most 2-3 parallel requests.")

    settings = get_settings(require_lehmus=False)
    rag = RAGClient(settings, use_cache=True)
    items = load_testset(args.testset)

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(query_single, rag, item): item for item in items}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Querying RAG endpoint"):
            results.append(fut.result())

    order = {item.get("id", idx): idx for idx, item in enumerate(items)}
    results.sort(key=lambda r: order.get(r.get("id"), 999999))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ok_chat = sum(1 for r in results if r["chat_status_code"] == 200)
    ok_ctx = sum(1 for r in results if r["context_status_code"] == 200)
    print(f"\nSaved {len(results)} records to {args.out}")
    print(f"Success rate: /v1/context {ok_ctx}/{len(results)}, /v1/chat/completions {ok_chat}/{len(results)}")


if __name__ == "__main__":
    main()
