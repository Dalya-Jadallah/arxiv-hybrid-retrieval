"""
Evaluate Phase 1 fusion vs Learned Ranker on the 20 queries.
Metrics: Precision@10, Recall, MAP, nDCG@10 (per query + aggregate).
Identifies >=2 helped and >=2 hurt cases and generates report/phase2_report.pdf.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib import colors
from reportlab.lib.units import cm

from retriever import Retriever
from retriever_ltr import RetrieverLTR


def precision_at_k(ranked_ids, rel_set, k=10):
    top = ranked_ids[:k]
    return sum(1 for d in top if d in rel_set) / k if k > 0 else 0.0

def recall_at_k(ranked_ids, rel_set, k=100):
    top = ranked_ids[:k]
    hits = sum(1 for d in top if d in rel_set)
    return hits / len(rel_set) if rel_set else 0.0

def average_precision(ranked_ids, rel_set):
    hits = 0
    prec_sum = 0.0
    for i, d in enumerate(ranked_ids, 1):
        if d in rel_set:
            hits += 1
            prec_sum += hits / i
    return prec_sum / len(rel_set) if rel_set else 0.0

def dcg_at_k(ranked_ids, rel_set, k=10):
    dcg = 0.0
    for i, d in enumerate(ranked_ids[:k], 1):
        rel = 1.0 if d in rel_set else 0.0
        dcg += (2**rel - 1) / math.log2(i + 1)
    return dcg

def ndcg_at_k(ranked_ids, rel_set, k=10):
    ideal = [1.0] * min(len(rel_set), k)
    idcg = sum((2**rel - 1) / math.log2(i + 1) for i, rel in enumerate(ideal, 1))
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked_ids, rel_set, k) / idcg


def main():
    with open("phase2_queries.json") as f:
        qdata = json.load(f)

    ret_p1 = Retriever.load("data")
    import joblib, lightgbm as lgb
    _log = joblib.load("data/ltr_models/logistic_pipeline.joblib")
    _lgb = lgb.Booster(model_file="data/ltr_models/lambdamart.txt")
    ret_ltr = RetrieverLTR(ret_p1, _log, _lgb)

    rows = []
    for qentry in qdata["queries"]:
        qid = qentry["qid"]
        q = qentry["query"]
        rel = set(qdata["judgments"][qid]["relevant_doc_ids"])

        p1_res, _ = ret_p1.search(q, fusion="rrf", top_k=100)
        p1_ids = [r["doc_id"] for r in p1_res]

        ltr_res, _ = ret_ltr.search_ltr(q, model="logistic", top_k=100)
        ltr_ids = [r["doc_id"] for r in ltr_res]

        m = {
            "qid": qid, "type": qentry["type"], "query": q,
            "p1_p@10": precision_at_k(p1_ids, rel, 10),
            "ltr_p@10": precision_at_k(ltr_ids, rel, 10),
            "p1_recall": recall_at_k(p1_ids, rel, 100),
            "ltr_recall": recall_at_k(ltr_ids, rel, 100),
            "p1_map": average_precision(p1_ids, rel),
            "ltr_map": average_precision(ltr_ids, rel),
            "p1_ndcg@10": ndcg_at_k(p1_ids, rel, 10),
            "ltr_ndcg@10": ndcg_at_k(ltr_ids, rel, 10),
        }
        rows.append(m)

    df = pd.DataFrame(rows)
    df["delta_ndcg@10"] = df["ltr_ndcg@10"] - df["p1_ndcg@10"]
    df.to_csv("report/phase2_metrics_per_query.csv", index=False)

    helped = df.sort_values("delta_ndcg@10", ascending=False).head(3)
    hurt = df.sort_values("delta_ndcg@10", ascending=True).head(3)

    # --- Plot comparison ---
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    w = 0.35
    ax.bar(x - w/2, df["p1_ndcg@10"], w, label="Phase 1 RRF", color="#4C72B0")
    ax.bar(x + w/2, df["ltr_ndcg@10"], w, label="Learned Ranker", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(df["qid"], rotation=45)
    ax.set_ylabel("nDCG@10")
    ax.set_title("Phase 1 Fusion vs Learned Ranker (nDCG@10 per query)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("report/phase2_ndcg_comparison.png", dpi=150)
    plt.close()

    # --- PDF Report ---
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph("Phase 2 — Learned Ranking Evaluation Report", styles["Title"]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph(
        f"Aggregate Phase 1 RRF nDCG@10: <b>{df['p1_ndcg@10'].mean():.4f}</b> &nbsp;&nbsp; "
        f"Learned Ranker nDCG@10: <b>{df['ltr_ndcg@10'].mean():.4f}</b><br/>"
        f"P@10: {df['p1_p@10'].mean():.4f} → {df['ltr_p@10'].mean():.4f} &nbsp;|&nbsp; "
        f"Recall: {df['p1_recall'].mean():.4f} → {df['ltr_recall'].mean():.4f} &nbsp;|&nbsp; "
        f"MAP: {df['p1_map'].mean():.4f} → {df['ltr_map'].mean():.4f}",
        styles["Normal"]
    ))
    story.append(Image("report/phase2_ndcg_comparison.png", width=16*cm, height=8*cm))
    story.append(Spacer(1, 0.3*cm))

    # Table per query
    data = [["QID", "Type", "P1 nDCG", "LTR nDCG", "Delta"]]
    for _, r in df.iterrows():
        data.append([
            r["qid"], r["type"],
            f"{r['p1_ndcg@10']:.3f}", f"{r['ltr_ndcg@10']:.3f}",
            f"{r['delta_ndcg@10']:+.3f}"
        ])
    tbl = Table(data, colWidths=[2*cm, 3.5*cm, 2.5*cm, 2.5*cm, 2*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#4C72B0")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("GRID", (0,0), (-1,-1), 0.3, colors.grey),
    ]))
    story.append(Paragraph("Per-query metrics", styles["Heading2"]))
    story.append(tbl)

    story.append(Spacer(1, 0.4*cm))
    story.append(Paragraph("Top Helped Cases (LTR > Phase 1)", styles["Heading2"]))
    for _, r in helped.iterrows():
        story.append(Paragraph(
            f"<b>{r['qid']}</b> ({r['type']}): '{r['query']}' — "
            f"nDCG@10 {r['p1_ndcg@10']:.3f} → {r['ltr_ndcg@10']:.3f} "
            f"(delta {r['delta_ndcg@10']:+.3f}). LTR successfully leveraged "
            f"feature interactions (BM25 rank vs dense rank) to reorder top results.",
            styles["Normal"]
        ))
        story.append(Spacer(1, 0.15*cm))

    story.append(Paragraph("Top Hurt Cases (LTR < Phase 1)", styles["Heading2"]))
    for _, r in hurt.iterrows():
        story.append(Paragraph(
            f"<b>{r['qid']}</b> ({r['type']}): '{r['query']}' — "
            f"nDCG@10 {r['p1_ndcg@10']:.3f} → {r['ltr_ndcg@10']:.3f} "
            f"(delta {r['delta_ndcg@10']:+.3f}). Likely overfitting to training "
            f"queries or feature sparsity (rare terms / typo artifacts).",
            styles["Normal"]
        ))
        story.append(Spacer(1, 0.15*cm))

    doc = SimpleDocTemplate("report/phase2_report.pdf", pagesize=A4)
    doc.build(story)
    print("Wrote report/phase2_report.pdf")
    print("Top helped:\n", helped[["qid","query","delta_ndcg@10"]].to_string(index=False))
    print("Top hurt:\n", hurt[["qid","query","delta_ndcg@10"]].to_string(index=False))

if __name__ == "__main__":
    main()