# AI Usage Disclosure — Phase 2

We used an AI assistant during Phase 2 to:
- Design the 20 evaluation queries (5 keyword, 5 natural-language, 5 ambiguous acronyms, 5 noisy/typo-heavy) and bootstrap relevance pools (≥20 documents per query) in `phase2_queries.json`.
- Engineer the 20 ranking features per `(query, document)` pair from Phase 1 signals (`bm25_score`, `dense_score`, `rank_diff`, lexical overlap, length ratios, field indicators, variant/sub-topic flags).
- Draft the pointwise Logistic Regression and pairwise/listwise LightGBM LambdaMART training pipeline (`train_ltr.py`).
- Draft the evaluation script (`evaluate_phase2.py`) computing Precision@10, Recall@100, MAP, and nDCG@10 per query and aggregate, and generate the helped/hurt failure analysis.
- Implement the GUI ranking toggle in `app.py` (Phase 1 fusion ↔ Learned Ranking) with per-feature logistic attribution.
- Draft `Dockerfile`, `docker-compose.yml`, and one-command run instructions in `README.md`.

All generated code was:
- Read and understood by the team.
- Executed locally in `.venv` (macOS ARM, Python 3.11) with `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1`.
- Verified end-to-end: `init_phase2_queries.py` → `build_ltr_dataset.py` → `train_ltr.py` → `evaluate_phase2.py` → Streamlit GUI toggle and Docker build.

Known model artifacts discovered and documented during evaluation:
- `is_medium` dominance in LambdaMART due to relevance pools built on `medium`-variant documents.
- Overfitting on 20 query groups and feature sparsity on typo-heavy queries (`K3`, `T4`, `K4` hurt cases).

Full session transcript is in `transcript.md` in this directory.