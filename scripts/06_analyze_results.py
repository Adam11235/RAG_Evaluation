"""Step 6: Summarize Ragas scores (overall + by question_type), system tests,
inter-judge agreement, and concrete worst-case failure examples for the report.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ROOT_DIR


def detect_metric_cols(df: pd.DataFrame) -> List[str]:
    cols = []
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ("faithfulness", "relevancy", "precision", "recall", "correctness")):
            if pd.api.types.is_numeric_dtype(df[c]):
                cols.append(c)
    return cols


def latency_summary(series: pd.Series) -> str:
    s = series.dropna().astype(float)
    if s.empty:
        return "N/A"
    q25, med, q75, p95 = np.percentile(s, [25, 50, 75, 95])
    return f"n={len(s)} | median={med:.0f} ms | IQR={q75 - q25:.0f} ms ({q25:.0f}-{q75:.0f}) | p95={p95:.0f} ms | max={s.max():.0f} ms"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze evaluation outputs and produce Markdown summary.")
    parser.add_argument("--scores-large", type=Path, default=ROOT_DIR / "outputs" / "ragas_scores_large.csv")
    parser.add_argument("--scores-small", type=Path, default=ROOT_DIR / "outputs" / "ragas_scores_small.csv")
    parser.add_argument("--system-tests", type=Path, default=ROOT_DIR / "outputs" / "system_tests.json")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "outputs" / "analysis_summary.md")
    args = parser.parse_args()

    lines: List[str] = ["# Evaluation Analysis Summary\n"]

    if args.scores_large.exists():
        df = pd.read_csv(args.scores_large)
        metric_cols = detect_metric_cols(df)

        lines.append("## 1. Overall Ragas Scores (Primary Judge, In-Domain)\n")
        in_dom = df[df["question_type"] != "unanswerable_ood"]
        summary_rows = []
        for m in metric_cols:
            vals = in_dom[m].dropna()
            summary_rows.append(
                {
                    "Metric": m,
                    "n": len(vals),
                    "Mean": round(vals.mean(), 3) if len(vals) else None,
                    "Median": round(vals.median(), 3) if len(vals) else None,
                    "Std": round(vals.std(), 3) if len(vals) else None,
                    "NaN_count": int(in_dom[m].isna().sum()),
                }
            )
        lines.append(pd.DataFrame(summary_rows).to_markdown(index=False))
        lines.append("")

        lines.append("## 2. Ragas Scores by Question Type\n")
        by_type = df.groupby("question_type").agg(
            n=("id", "count"),
            **{m: (m, "mean") for m in metric_cols},
        ).round(3).reset_index()
        lines.append(by_type.to_markdown(index=False))
        lines.append("")

        lines.append("## 3. Endpoint Latency on Test Set\n")
        lines.append(f"- `/v1/context`: {latency_summary(df['context_elapsed_ms'])}")
        lines.append(f"- `/v1/chat/completions`: {latency_summary(df['chat_elapsed_ms'])}\n")

        lines.append("## 4. Concrete Failure Examples (Lowest-Scoring Cases)\n")
        in_dom = in_dom.copy()
        in_dom["avg_score"] = in_dom[metric_cols].mean(axis=1)
        worst = in_dom.sort_values("avg_score").head(5)
        for _, row in worst.iterrows():
            scores_str = ", ".join(f"{m}={row[m]:.2f}" if pd.notna(row[m]) else f"{m}=NaN" for m in metric_cols)
            lines.append(f"### {row['id']} ({row['question_type']}) -- {scores_str}")
            lines.append(f"- **Source:** {row['source_document']}")
            lines.append(f"- **Question:** {row.get('user_input', '')}")
            lines.append(f"- **Reference:** {str(row.get('reference', ''))[:300]}")
            lines.append(f"- **RAG Answer:** {str(row.get('response', ''))[:350]}")
            lines.append(f"- **Retrieved Contexts (preview):** {str(row.get('retrieved_contexts', ''))[:350]}\n")

    if args.scores_large.exists() and args.scores_small.exists():
        df_l = pd.read_csv(args.scores_large)
        df_s = pd.read_csv(args.scores_small)
        merged = df_l.merge(df_s, on="id", suffixes=("_large", "_small"))
        metric_cols = detect_metric_cols(df_l)
        lines.append("## 5. Inter-Judge Agreement (Large vs. Small Lehmus Model)\n")
        agree_rows = []
        for m in metric_cols:
            c1, c2 = f"{m}_large", f"{m}_small"
            if c1 in merged and c2 in merged:
                pair = merged[[c1, c2]].dropna()
                if len(pair) >= 3:
                    mae = float(np.abs(pair[c1] - pair[c2]).mean())
                    corr = float(pair[c1].corr(pair[c2]))
                    agree_rows.append({"Metric": m, "n": len(pair), "MAE": round(mae, 3), "Pearson_r": round(corr, 3)})
        if agree_rows:
            lines.append(pd.DataFrame(agree_rows).to_markdown(index=False))
            lines.append("")

    if args.system_tests.exists():
        sys_data = json.loads(args.system_tests.read_text(encoding="utf-8"))
        lines.append("## 6. Black-Box System Tests\n")
        cov = sys_data.get("coverage_test", {})
        if cov and not cov.get("skipped"):
            lines.append(
                f"- **Document Coverage:** {cov['likely_indexed_count']}/{cov['sample_size']} "
                f"({cov['estimated_coverage_pct']}%) of sampled papers from {cov['total_docs_in_sheet']} listed documents."
            )
            missing = [d["title"] for d in cov.get("details", []) if not d["likely_indexed"]]
            if missing:
                lines.append(f"- **Sample Missing/Unretrieved Titles:** {missing[:5]}")
        edges = sys_data.get("edge_case_tests", [])
        if edges:
            lines.append("\n### Edge-Case & Error-Handling Results\n")
            lines.append(
                pd.DataFrame(
                    [
                        {
                            "Case": e["case"],
                            "Route": e["route"],
                            "HTTP": e["status_code"],
                            "ms": e["elapsed_ms"],
                            "Preview": str(e["response_preview"])[:80],
                        }
                        for e in edges
                    ]
                ).to_markdown(index=False)
            )

    text = "\n".join(lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote summary to {args.out}\n")
    print(text[:2000])


if __name__ == "__main__":
    main()
