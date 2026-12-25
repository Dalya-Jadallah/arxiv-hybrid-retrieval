# arXiv cs.CL Hybrid Retrieval & Learning-to-Rank System

Hybrid search (BM25 + dense + fusion) over **480 cs.CL papers** across 4 sub-topics (machine translation, question answering, summarization, dialogue systems), extended in Phase 2 with **machine-learned ranking** (Logistic Regression + LightGBM LambdaMART), feature attribution, and a GUI ranking toggle.

---

## 🚀 One-Command Run (Docker — Recommended for Graders)

```bash
docker-compose up --build