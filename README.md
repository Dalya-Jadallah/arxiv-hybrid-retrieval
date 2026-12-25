# arXiv cs.CL Hybrid Retrieval & Learning-to-Rank System

Hybrid search (**BM25 + Dense + Fusion**) over **480 arXiv `cs.CL` papers** across 4 sub-topics (machine translation, question answering, summarization, dialogue systems), extended in Phase 2 with **machine-learned ranking** (**Logistic Regression** + **LightGBM LambdaMART**), per-document feature attribution, and a GUI ranking toggle.

---

## 🚀 One-Command Run (Docker — Recommended for Graders)

```bash
docker-compose up --build
```

Then open **http://localhost:8501** in your browser.

- Pre-downloads `all-MiniLM-L6-v2` at image build time.
- Mounts `./data` and `./report` as volumes.
- If `data/dense_index.faiss` is missing, automatically runs `collect_corpus.py` and `build_index.py` on first start.
- Sets `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` to prevent macOS/Linux OpenMP/FAISS/LightGBM thread-contention segfaults.

---

## 📹 Demo Video (5–7 min)

**Link:** `[INSERT YOUR VIDEO LINK HERE]`

The walkthrough covers:
1. **GUI ranking toggle:** Phase 1 RRF fusion ↔ Phase 2 Learned Ranking (Logistic / LambdaMART).
2. **Strong results where LTR helped:** **N2** (`+0.2521` nDCG@10) and **T5** (`+0.2318`).
3. **Failure cases where LTR hurt:** **K3** (`−0.2111`) and **T4** (`−0.1402`).
4. **Feature explanation:** expanded per-feature breakdown (`coefficient × value`) shown live in the GUI.
5. **Reproducibility:** `docker-compose up --build` running from a clean state.

---

## 📦 Project Structure

```text
arxiv-hybrid-retrieval/
├── README.md
├── requirements.txt
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── collect_corpus.py          # Phase 1: collects 480 cs.CL papers across 4 sub-topics
├── build_index.py             # Phase 1: short/medium/long variants, BM25, FAISS
├── retriever.py               # Phase 1: query preprocessing + BM25 + dense + RRF/weighted
├── report_stats.py            # Phase 1: generates report/phase1_report.pdf
├── init_phase2_queries.py     # Phase 2: 20 eval queries + relevance pools
├── build_ltr_dataset.py       # Phase 2: 20 ranking features per (query, doc)
├── train_ltr.py               # Phase 2: trains Logistic Regression + LambdaMART
├── retriever_ltr.py           # Phase 2: learned re-ranker + feature attribution
├── evaluate_phase2.py         # Phase 2: P@10, Recall, MAP, nDCG@10 + PDF report
├── app.py                     # Streamlit GUI with Phase 1 / Phase 2 toggle
├── phase2_queries.json        # 20 queries + ground-truth relevance pools (>=20 rel docs/query)
├── ai-logs/
│   ├── phase1/
│   │   ├── README.md
│   │   └── transcript.md
│   └── phase2/
│       ├── README.md
│       └── transcript.md
├── data/
│   ├── corpus_raw.json
│   ├── corpus_manifest.json
│   ├── documents.jsonl
│   ├── bm25.pkl
│   ├── dense_index.faiss
│   ├── dense_embeddings.npy
│   ├── dense_meta.json
│   ├── ltr_features.jsonl
│   └── ltr_models/
│       ├── logistic_pipeline.joblib
│       ├── logistic_coefs.json
│       ├── lambdamart.txt
│       └── lgb_feature_importance.json
└── report/
    ├── phase1_report.pdf
    ├── phase2_report.pdf
    ├── phase2_metrics_per_query.csv
    └── phase2_ndcg_comparison.png
```

---

## 🧪 Manual / Local Run (No Docker)

### 1. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **macOS Apple Silicon note:** Always invoke `python` (not `python3`) after activating `.venv`, and export `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1` before running FAISS + LightGBM scripts.

### 2. Phase 1 — Corpus & Retrieval Engine

```bash
python collect_corpus.py           # ~3 min — hits arXiv API (480 papers, 4 sub-topics)
python build_index.py              # ~5–10 min — length variants, BM25, FAISS
python report_stats.py             # <30 sec — report/phase1_report.pdf
```

### 3. Phase 2 — Learned Ranking & Evaluation

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1

python init_phase2_queries.py      # phase2_queries.json (20 queries, >=20 rel docs each)
python build_ltr_dataset.py        # data/ltr_features.jsonl (2,959 rows: 421 pos, 2,538 neg)
python train_ltr.py                # Logistic Regression + LambdaMART
python evaluate_phase2.py          # report/phase2_report.pdf + CSV + plot
```

### 4. Launch GUI

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501**.

---

## 📚 Phase 1: Corpus & Hybrid Retrieval Engine

### Corpus
- **Category:** `cs.CL` (Computation and Language)
- **Size:** 480 papers (≥400 required)
- **Date range:** `2023-01-01` → `2026-06-30`
- **Four sub-topics** (~120 papers each):
  1. `machine_translation` — `cat:cs.CL AND abs:"machine translation"`
  2. `question_answering` — `cat:cs.CL AND abs:"question answering"`
  3. `summarization` — `cat:cs.CL AND abs:"summarization"`
  4. `dialogue_systems` — `cat:cs.CL AND abs:"dialogue"`
- **Length variants (3 per paper):**
  - `short` — title + abstract (≤1,500 chars)
  - `medium` — up to 6,000 chars
  - `long` — up to 40,000 chars (arXiv HTML text when available; falls back to abstract if unavailable)
- **Stored fields:** `doc_id`, `arxiv_id`, `link`, `title`, `text`, `subtopic`, `published`, `variant`, `had_full_text`
- **Reproducibility:** exact queries + date range saved in `data/corpus_manifest.json`

### Retrieval Engine
- **Sparse:** `BM25Okapi` (`k1=1.5`, `b=0.75`) via `rank_bm25`
- **Dense:** `all-MiniLM-L6-v2` sentence embeddings + `FAISS IndexFlatIP` (cosine similarity on normalized vectors)
- **Fusion:**
  - **RRF** — Reciprocal Rank Fusion with `k=60`
  - **Weighted** — min-max normalized, `α=0.5` BM25 + `0.5` dense
- **Query handling (`Retriever.preprocess`):**
  - Lowercase normalization
  - Corpus-vocabulary-backed spell correction (`pyspellchecker`)
  - Abbreviation expansion (`NLP→natural language processing`, `QA→question answering`, `MT→machine translation`, `RAG→retrieval augmented generation`, `IR→information retrieval`, `LLM→large language model`, `SOTA→state of the art`, `POS→part of speech`, `NER→named entity recognition`)
  - Quoted-phrase extraction with post-fusion phrase boost (`1 + 0.2 × hits`)

---

## 🧠 Phase 2: Machine-Learned Ranking (Learning-to-Rank)

### 20 Evaluation Queries (`phase2_queries.json`)
Binary relevance judgments, ≥20 relevant documents per query:

| Type | QIDs | Examples |
|---|---|---|
| Keyword | K1–K5 | `"machine translation BLEU"`, `"dialogue state tracking"` |
| Natural-language | N1–N5 | `"How do neural models improve machine translation quality for low-resource languages?"` |
| Ambiguous / acronym | A1–A5 | `"MT evaluation"`, `"QA dataset"`, `"RAG summarization"` |
| Noisy / typo-heavy | T1–T5 | `"machien translaton bleu score"`, `"dialoge systm memory managment"` |

**Why each type is challenging:**
- **Keyword** — tests exact lexical match vs. semantic generalization.
- **Natural-language** — dense retriever should dominate; tests length normalization and query/doc length ratios.
- **Ambiguous** — overloaded acronyms (`MT`, `QA`, `RAG`, `IR`) test expansion and context disambiguation.
- **Noisy/typo** — tests spell correction and feature sparsity on rare corrected terms.

### Feature Engineering (`build_ltr_dataset.py`)
20 features extracted per `(query, document)` pair from Phase 1 signals:

| Group | Features |
|---|---|
| Retrieval scores & ranks | `bm25_score`, `bm25_rank`, `dense_score`, `dense_rank`, `rank_diff` |
| Lexical overlap | `overlap_unigram`, `overlap_bigram` |
| Length statistics | `query_len`, `doc_len`, `len_ratio`, `len_diff` |
| Field indicators | `title_match_count`, `phrase_hits` |
| Variant indicators | `is_short`, `is_medium`, `is_long` |
| Sub-topic one-hot | `subtopic_mt`, `subtopic_qa`, `subtopic_sum`, `subtopic_dial` |

Dataset: **2,959 (query, doc) rows** across 20 queries (**421 positive**, **2,538 negative**) in `data/ltr_features.jsonl`.

### Models Trained (`train_ltr.py`)
1. **Pointwise Logistic Regression** (`StandardScaler` + `LogisticRegression(max_iter=1000, class_weight="balanced")`)
   - In-sample ROC-AUC: **0.9848**
   - Coefficients saved in `data/ltr_models/logistic_coefs.json` (used for per-feature attribution in the GUI).
2. **Pairwise/Listwise LambdaMART** (`LightGBM`, `objective="lambdarank"`, `metric="ndcg"`, `ndcg_eval_at=[10]`, `num_leaves=15`, `min_data_in_leaf=10`, `learning_rate=0.05`, 100 boosting rounds)
   - Saved in `data/ltr_models/lambdamart.txt`.
   - Top gain features: `is_medium` (1947.5), `bm25_score` (265.1), `dense_score` (227.8), `dense_rank` (193.4), `rank_diff` (88.5).

### Evaluation (`evaluate_phase2.py`)
Compares **Phase 1 RRF** vs. **Learned Ranker** on all 20 queries using **Precision@10, Recall@100, MAP, nDCG@10** per query and aggregate.

Outputs:
- `report/phase2_metrics_per_query.csv` — per-query metrics table
- `report/phase2_ndcg_comparison.png` — side-by-side bar chart
- `report/phase2_report.pdf` — full evaluation report

### Helped vs. Hurt Cases

#### ✅ Where Learning-to-Rank Helped
| QID | Query | Δ nDCG@10 |
|---|---|---|
| **N2** | `What methods retrieve evidence passages to answer open-domain questions?` | **+0.2521** |
| **T5** | `neural machine trnslation low resorce` | **+0.2318** |
| **N4** | `How do conversational agents maintain long-term memory across dialogue turns?` | **+0.1737** |

For natural-language and typo-heavy queries, Phase 1 RRF weights BM25 and dense equally even when BM25 is noisy or dense is strong. LTR learned to weight `dense_score`/`dense_rank` higher and combine `rank_diff` with lexical overlap, surfacing relevant documents that RRF ranked lower.

#### ❌ Where Learning-to-Rank Hurt
| QID | Query | Δ nDCG@10 |
|---|---|---|
| **K3** | `abstractive summarization transformer` | **−0.2111** |
| **T4** | `dialoge systm memory managment` | **−0.1402** |
| **K4** | `dialogue state tracking` | **−0.0894** |

**Failure modes:**
1. **Label-pool artifact (`is_medium` dominance):** Relevance pools were built on `medium`-variant documents → LambdaMART assigned gain `1947.5` to `is_medium`, partially learning "return medium variants." This hurts queries where the best lexical matches are `short` or `long` variants (**K3**).
2. **Overfitting to 20 training queries:** With only 20 query groups, the pointwise logistic model can memorize query-specific feature distributions; on ambiguous/rare-term queries (**K4**), learned weights down-rank exact BM25 matches that RRF kept near the top.
3. **Feature sparsity on rare/noisy terms:** For typo-heavy queries (**T4**), spell correction yields rare domain terms with sparse BM25 signals; the learned ranker places more weight on dense similarity, which is weaker for low-frequency terms → relevant exact matches drop.

### GUI Ranking Toggle (`app.py`)
The **"Ranking system"** dropdown offers 4 options:
- `Phase 1 — RRF fusion`
- `Phase 1 — Weighted fusion (0.5/0.5)`
- `Phase 2 — Learned (Logistic)`
- `Phase 2 — Learned (LambdaMART)`

For learned rankings, each result expands a **"Feature breakdown / explanation"** panel showing:
- The full feature vector (`bm25_score`, `dense_score`, `rank_diff`, `overlap_unigram`, `title_match_count`, variant/subtopic flags, etc.)
- Top-5 feature contributions (`coefficient × value`) for the logistic model
- LambdaMART feature-importance reference (`data/ltr_models/lgb_feature_importance.json`)

This makes the difference between fixed fusion and learned ranking directly visible and explainable for every top-10 result.

---

## 🐳 Docker Deployment Details

- **Base image:** `python:3.11-slim`
- **System deps:** `build-essential`, `libgomp1` (required by LightGBM / FAISS)
- **Model pre-cache:** `all-MiniLM-L6-v2` downloaded at image build time
- **Volumes:** `./data:/app/data`, `./report:/app/report`
- **Port:** `8501`

Rebuild clean:
```bash
docker-compose build --no-cache && docker-compose up
```

Run evaluation inside the container:
```bash
docker-compose run --rm app python evaluate_phase2.py
```

---

## 🤖 AI Usage Disclosure

All AI usage transcripts are stored under:
- `/ai-logs/phase1/` — Phase 1 planning, corpus collection, retrieval engine, and GUI.
- `/ai-logs/phase2/` — Phase 2 query design, feature engineering, LTR training, evaluation, Docker, and GUI toggle.

Each directory contains a `README.md` summarizing AI usage and a `transcript.md` with the full session log. All generated code was read, executed locally in `.venv` (macOS ARM, Python 3.11), and verified end-to-end before submission.

---

## ✅ Deliverables Checklist

### Phase 1
- [x] ≥400 papers from `cs.CL` (480 collected)
- [x] ≥4 sub-topics (≥100 papers each)
- [x] Short / medium / long variants for each paper
- [x] Title, text, arXiv ID/link, sub-topic label stored locally
- [x] Exact queries + date range in `corpus_manifest.json`
- [x] BM25 + dense retriever + RRF/weighted fusion
- [x] Query preprocessing (spelling, abbreviation, case, phrase matching)
- [x] Streamlit GUI with search box, fusion selector, top-10 results, scores, snippets
- [x] `report/phase1_report.pdf`
- [x] `ai-logs/phase1/`

### Phase 2
- [x] 20 evaluation queries (5 keyword, 5 NL, 5 ambiguous, 5 noisy), ≥20 relevant docs each
- [x] 20 ranking features engineered per (query, doc) pair
- [x] Logistic Regression (pointwise) + LambdaMART (pairwise/listwise) trained
- [x] Per-query + aggregate evaluation: P@10, Recall, MAP, nDCG@10
- [x] ≥2 helped cases (N2, T5, N4) and ≥2 hurt cases (K3, T4, K4) analyzed
- [x] GUI toggle between Phase 1 fusion and Learned ranking + feature explanations
- [x] One-command Docker run (`docker-compose up --build`)
- [x] `report/phase2_report.pdf` + `phase2_metrics_per_query.csv` + `phase2_ndcg_comparison.png`
- [x] `ai-logs/phase2/`
- [ ] Demo video (5–7 min) — *insert link above*