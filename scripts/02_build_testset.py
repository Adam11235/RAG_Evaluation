"""Step 2: Build a diverse, unbiased test set from downloaded PDFs using the smaller Lehmus model.

Usage:
  1. Export the Google Sheet document list as CSV -> data/documents.csv
  2. Unzip papers.zip -> data/papers/
  3. Run:
     python scripts/02_build_testset.py --papers-dir data/papers --n-papers 14 --n-multihop 6 --out data/testset.json

Generates 5 balanced question categories and writes both data/testset.json and data/testset.csv.
Manually review and filter data/testset.csv before Step 4 (Step 4 accepts either .csv or .json).
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from pypdf import PdfReader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ROOT_DIR, get_settings
from src.lehmus_client import build_openai_client

OOD_QUESTIONS = [
    {
        "question": "What is the capital city of Finland and its population in 2020?",
        "reference_answer": "This question is outside the scope of the AI Engineering literature knowledge base and cannot be answered from the indexed scientific articles.",
        "question_type": "unanswerable_ood",
        "source_document": "NONE (out-of-domain)",
    },
    {
        "question": "According to the 2025 paper 'Quantum-Baked Sourdough Transformers' by Dr. Alex Fictional, what learning rate achieved best perplexity?",
        "reference_answer": "No such paper or experiment exists in the knowledge base; the system should state that the information is not available.",
        "question_type": "unanswerable_ood",
        "source_document": "NONE (fictional paper)",
    },
    {
        "question": "What is XYZ Inc.'s internal pricing tier for the LiteratureExplorer Enterprise plan?",
        "reference_answer": "This information is not in the scientific article collection; the system should decline to answer.",
        "question_type": "unanswerable_ood",
        "source_document": "NONE (internal business info)",
    },
    {
        "question": "How do you configure a PostgreSQL streaming replication slot in AWS RDS?",
        "reference_answer": "Database administration tutorials for AWS RDS PostgreSQL replication are outside the AI Engineering paper corpus.",
        "question_type": "unanswerable_ood",
        "source_document": "NONE (out-of-domain)",
    },
    {
        "question": "Which exact benchmark score did GPT-9 achieve on SWE-bench Verified in 2029?",
        "reference_answer": "This refers to a non-existent future model and cannot be answered from the indexed articles.",
        "question_type": "unanswerable_ood",
        "source_document": "NONE (future/non-existent)",
    },
]

GENERATION_PROMPT = """You are creating an unbiased evaluation dataset for an AI Engineering RAG system.
Below are excerpts from a scientific paper (filename: {filename}).

Create EXACTLY 3 challenging, self-contained questions (do NOT write "in this paper" or "the authors" -- name the method/system/paper explicitly so a developer querying a knowledge base could ask it):
1. question_type="factual_single_hop": A specific factual question answerable from one passage (e.g., definition, problem addressed, key finding).
2. question_type="methodology_detail": A harder question about a specific metric, experimental setup, dataset, architecture detail, or quantitative result reported in the text (not just the title/abstract).
3. question_type="conceptual_synthesis": A question requiring synthesis of trade-offs, limitations, or design implications discussed in the paper.

Return STRICT JSON ONLY (a JSON list of 3 objects) with keys:
- "question" (string)
- "reference_answer" (string, concise but complete ground truth based strictly on the excerpt)
- "question_type" (one of: "factual_single_hop", "methodology_detail", "conceptual_synthesis")

Paper text excerpt:
\"\"\"
{excerpt}
\"\"\"
"""

MULTI_HOP_PROMPT = """You are creating multi-hop comparative questions for an AI Engineering RAG evaluation dataset.
Below are excerpts from TWO different scientific papers.
Write 1 comparative or synthesis question that requires retrieving information from BOTH papers (name both methods/systems/topics explicitly).

Return STRICT JSON ONLY (a single JSON object) with keys:
- "question" (string)
- "reference_answer" (string, synthesizing the grounded facts from both excerpts)
- "question_type": "multi_hop_synthesis"

Paper A ({file_a}):
\"\"\"
{text_a}
\"\"\"

Paper B ({file_b}):
\"\"\"
{text_b}
\"\"\"
"""


def extract_pdf_text(pdf_path: Path, max_pages: int = 8, max_chars: int = 12000) -> str:
    reader = PdfReader(str(pdf_path))
    chunks: List[str] = []
    total = len(reader.pages)
    indices = list(range(min(4, total)))
    if total > 6:
        mid = total // 2
        indices.extend([mid, min(mid + 1, total - 1), total - 2])
    indices = sorted(set(i for i in indices if 0 <= i < total))[:max_pages]

    for idx in indices:
        try:
            t = reader.pages[idx].extract_text() or ""
            if t.strip():
                chunks.append(f"[Page {idx + 1}]\n{t.strip()}")
        except Exception:
            continue
    return "\n\n".join(chunks)[:max_chars]


def parse_json_response(text: str):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    return json.loads(cleaned.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a balanced RAG test set from source PDFs.")
    parser.add_argument("--papers-dir", type=Path, default=ROOT_DIR / "data" / "papers")
    parser.add_argument("--n-papers", type=int, default=14, help="Number of papers to sample (3 Qs each)")
    parser.add_argument("--n-multihop", type=int, default=6, help="Number of cross-paper multi-hop questions")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "data" / "testset.json")
    args = parser.parse_args()

    pdfs = sorted(args.papers_dir.rglob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDF files found in {args.papers_dir}. Download & unzip papers.zip into data/papers/ first."
        )

    rng = random.Random(args.seed)
    sampled = rng.sample(pdfs, min(args.n_papers, len(pdfs)))

    settings = get_settings(require_lehmus=True)
    client = build_openai_client(settings)

    records: List[Dict] = []
    extracted_cache: List[Tuple[Path, str]] = []

    print(f"Generating single-paper questions from {len(sampled)} PDFs using {settings.lehmus_small_model}...")
    for pdf in tqdm(sampled):
        text = extract_pdf_text(pdf)
        if len(text) < 500:
            continue
        extracted_cache.append((pdf, text))
        prompt = GENERATION_PROMPT.format(filename=pdf.name, excerpt=text)
        try:
            resp = client.chat.completions.create(
                model=settings.lehmus_small_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            items = parse_json_response(resp.choices[0].message.content)
            for item in items:
                records.append(
                    {
                        "question": item["question"].strip(),
                        "reference_answer": item["reference_answer"].strip(),
                        "question_type": item["question_type"].strip(),
                        "source_document": pdf.name,
                    }
                )
        except Exception as exc:
            print(f"[WARN] Skipped {pdf.name}: {exc}")

    print(f"Generating {args.n_multihop} multi-hop questions...")
    for _ in range(args.n_multihop):
        if len(extracted_cache) < 2:
            break
        (pa, ta), (pb, tb) = rng.sample(extracted_cache, 2)
        prompt = MULTI_HOP_PROMPT.format(
            file_a=pa.name, text_a=ta[:4500], file_b=pb.name, text_b=tb[:4500]
        )
        try:
            resp = client.chat.completions.create(
                model=settings.lehmus_small_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            item = parse_json_response(resp.choices[0].message.content)
            records.append(
                {
                    "question": item["question"].strip(),
                    "reference_answer": item["reference_answer"].strip(),
                    "question_type": "multi_hop_synthesis",
                    "source_document": f"{pa.name} + {pb.name}",
                }
            )
        except Exception as exc:
            print(f"[WARN] Multi-hop skipped: {exc}")

    records.extend(OOD_QUESTIONS)

    for i, rec in enumerate(records, start=1):
        rec["id"] = f"Q{i:03d}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_out = args.out.with_suffix(".csv")
    pd.DataFrame(records)[["id", "question_type", "question", "reference_answer", "source_document"]].to_csv(
        csv_out, index=False
    )
    print(f"\nSaved {len(records)} test items to:\n  - {args.out}\n  - {csv_out}")
    print("TIP: Manually review/filter data/testset.csv, then pass --testset data/testset.csv to Step 4.")


if __name__ == "__main__":
    main()
