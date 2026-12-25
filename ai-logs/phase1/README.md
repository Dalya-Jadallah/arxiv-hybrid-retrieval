# AI Usage Disclosure — Phase 1

We used an AI assistant during Phase 1 to:
- Plan the project structure and corpus collection strategy (arXiv API queries for `cs.CL` across 4 sub-topics).
- Draft initial boilerplate for `collect_corpus.py`, `build_index.py`, `retriever.py`, `app.py`, and `report_stats.py`.
- Suggest retrieval design choices: BM25 parameters (`k1=1.5`, `b=0.75`), `all-MiniLM-L6-v2` embeddings + FAISS `IndexFlatIP`, Reciprocal Rank Fusion (`k=60`), and post-fusion phrase boosting (`1 + 0.2 × hits`).
- Suggest query preprocessing logic (corpus-vocabulary spell-checking, abbreviation expansion dict, lowercase normalization, quoted-phrase extraction).

All generated code was:
- Read and understood by the team.
- Executed end-to-end locally inside `.venv` (macOS ARM, Python 3.11).
- Verified against the collected 480-paper `cs.CL` corpus and generated `report/phase1_report.pdf`.

Full session transcript is in `transcript.md` in this directory.