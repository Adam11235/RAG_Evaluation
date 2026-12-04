"""Step 5: Run Ragas evaluation on cached raw_responses.jsonl using Lehmus AI.

Selected metrics (tailored to a single-turn black-box RAG system):
- Faithfulness: checks whether generated claims are grounded in retrieved chunks
- ResponseRelevancy: checks whether the generated answer addresses the user question
- LLMContextPrecisionWithReference: checks whether relevant chunks rank above irrelevant ones
- LLMContextRecall: checks whether retrieved chunks contain the facts needed for the reference answer
- FactualCorrectness: end-to-end factual match against the reference answer
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.run_config import RunConfig
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    FactualCorrectness,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ROOT_DIR, get_settings
from src.lehmus_client import build_ragas_embeddings, build_ragas_llm


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def to_samples(records: List[Dict[str, Any]]) -> EvaluationDataset:
    samples = []
    for r in records:
        contexts = r.get("retrieved_contexts") or ["(No context returned)"]
        samples.append(
            SingleTurnSample(
                user_input=str(r["question"]),
                response=str(r.get("answer", "")),
                retrieved_contexts=[str(c) for c in contexts],
                reference=str(r.get("reference_answer", "")),
            )
        )
    return EvaluationDataset(samples=samples)


def run_eval(records: List[Dict[str, Any]], use_large: bool, max_workers: int, include_ref_metrics: bool) -> pd.DataFrame:
    settings = get_settings(require_lehmus=True)
    llm = build_ragas_llm(settings, use_large=use_large)
    embeddings = build_ragas_embeddings(settings)

    metrics = [
        Faithfulness(llm=llm),
        ResponseRelevancy(llm=llm, embeddings=embeddings),
    ]
    if include_ref_metrics:
        metrics.extend(
            [
                LLMContextPrecisionWithReference(llm=llm),
                LLMContextRecall(llm=llm),
                FactualCorrectness(llm=llm),
            ]
        )

    dataset = to_samples(records)
    run_cfg = RunConfig(max_workers=max_workers, timeout=240, max_retries=3)

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        run_config=run_cfg,
        raise_exceptions=False,
    )
    df = result.to_pandas()
    meta = pd.DataFrame(
        [
            {
                "id": r["id"],
                "question_type": r["question_type"],
                "source_document": r["source_document"],
                "n_chunks": len(r.get("retrieved_contexts") or []),
                "context_elapsed_ms": r.get("context_elapsed_ms"),
                "chat_elapsed_ms": r.get("chat_elapsed_ms"),
            }
            for r in records
        ]
    )
    return pd.concat([meta, df], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate raw RAG responses with Ragas.")
    parser.add_argument("--raw", type=Path, default=ROOT_DIR / "outputs" / "raw_responses.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "outputs" / "ragas_scores_large.csv")
    parser.add_argument("--judge", choices=["large", "small"], default="large")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--subset", type=int, default=0, help="Optional: evaluate only first N in-domain rows")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output file")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        print(f"Cached evaluation already exists at {args.out}. Use --force to re-run.")
        return

    records = load_jsonl(args.raw)
    in_domain = [r for r in records if r.get("question_type") != "unanswerable_ood"]
    ood = [r for r in records if r.get("question_type") == "unanswerable_ood"]

    if args.subset > 0:
        in_domain = in_domain[: args.subset]
        ood = []

    use_large = args.judge == "large"
    print(f"Running Ragas ({args.judge} judge, workers={args.max_workers}) on {len(in_domain)} in-domain questions...")
    df_in = run_eval(in_domain, use_large=use_large, max_workers=args.max_workers, include_ref_metrics=True)

    frames = [df_in]
    if ood:
        print(f"Running reference-free Ragas metrics on {len(ood)} out-of-domain questions...")
        df_ood = run_eval(ood, use_large=use_large, max_workers=args.max_workers, include_ref_metrics=False)
        frames.append(df_ood)

    full_df = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(args.out, index=False)
    print(f"\nSaved Ragas evaluation scores to {args.out}")


if __name__ == "__main__":
    main()
