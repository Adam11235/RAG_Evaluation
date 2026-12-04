# Mapping Outputs to Evaluation-report.docx (Max 2 Pages)

1. **Section 1 -- Evaluation approach (~0.5 page)**
   - Ragas generation metrics: `Faithfulness`, `ResponseRelevancy`, `FactualCorrectness`.
   - Ragas retrieval metrics: `LLMContextPrecisionWithReference`, `LLMContextRecall`.
   - Excluded: agentic/tool-use and multi-turn Ragas metrics (stateless single-turn RAG API).
   - Test set: exact `n` across the 5 types (`factual_single_hop`, `methodology_detail`, `conceptual_synthesis`, `multi_hop_synthesis`, `unanswerable_ood`), drafted with Gemma4 26B MoE from sampled PDFs and manually filtered.
   - System tests: indexing coverage (`n=30` titles via `/v1/context`), latency distribution (median, IQR, p95), and 8 edge-case / error-handling probes.

2. **Section 2 -- Findings (~1 page)**
   - Paste Overall and By Question Type tables from `outputs/analysis_summary.md`.
   - Paste latency (median, IQR, p95), coverage %, and edge-case results.
   - Include 2-3 concrete failure examples (question, retrieved chunks, answer, likely cause: indexing vs. retrieval vs. generation).
   - Critical interpretation: report inter-judge agreement (`MAE`, `Pearson r`), spot-check 5-10 extreme scores manually, note the Lehmus 512-token embedding cap & model mismatch vs. `Titan Text Embeddings v2`, and state black-box limits.

3. **Section 3 -- Final verdict and areas to improve (~0.5 page)**
   - 2-4 sentence verdict (Ready / Conditional / Not ready) + prioritized fixes with how XYZ Inc. can verify each fix.
   - Fill in *Use of AI tools* (1-2 sentences).
