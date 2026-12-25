"""
Build (query, doc) feature dataset for Learning-to-Rank from Phase 1 signals.
Reads: data/ (Phase 1 indexes + documents), phase2_queries.json
Writes: data/ltr_features.jsonl  (one row per query-doc pair with label)
"""
import json
import re
import numpy as np
from tqdm import tqdm
from retriever import Retriever


def extract_features(ret: Retriever, query: str, doc_id: str, bm25_score: float, bm25_rank: int, dense_score: float, dense_rank: int):
    doc = ret.docs[doc_id]
    text = doc["text"].lower()
    title = doc["title"].lower()
    abstract = doc.get("abstract", "") if "abstract" in doc else ""
    # preprocess query
    pre = ret.preprocess(query)
    q_tokens = pre["clean"].split()
    q_set = set(q_tokens)
    d_tokens = text.split()
    d_set = set(d_tokens)
    if len(d_tokens) > 0 and len(q_tokens) > 0:
        len_ratio = len(q_tokens) / len(d_tokens)
        len_diff = abs(len(d_tokens) - len(q_tokens))
    else:
        len_ratio = 0.0
        len_diff = 0

    overlap_uni = len(q_set & d_set)
    # bigram overlap
    q_bigrams = set(zip(q_tokens, q_tokens[1:]))
    d_bigrams = set(zip(d_tokens, d_tokens[1:]))
    overlap_bi = len(q_bigrams & d_bigrams)
    title_match = sum(1 for t in q_set if t in title.split())
    phrase_hits = sum(1 for p in pre["phrases"] if p.lower() in text)

    feat = {
        "qid": None,  # filled outside
        "doc_id": doc_id,
        "bm25_score": float(bm25_score),
        "bm25_rank": int(bm25_rank),
        "dense_score": float(dense_score),
        "dense_rank": int(dense_rank),
        "rank_diff": int(bm25_rank - dense_rank),
        "overlap_unigram": overlap_uni,
        "overlap_bigram": overlap_bi,
        "query_len": len(q_tokens),
        "doc_len": len(d_tokens),
        "len_ratio": float(len_ratio),
        "len_diff": int(len_diff),
        "title_match_count": int(title_match),
        "phrase_hits": int(phrase_hits),
        "is_short": int(doc.get("variant") == "short"),
        "is_medium": int(doc.get("variant") == "medium"),
        "is_long": int(doc.get("variant") == "long"),
        "subtopic_mt": int(doc.get("subtopic") == "machine_translation"),
        "subtopic_qa": int(doc.get("subtopic") == "question_answering"),
        "subtopic_sum": int(doc.get("subtopic") == "summarization"),
        "subtopic_dial": int(doc.get("subtopic") == "dialogue_systems"),
    }
    return feat


def main():
    ret = Retriever.load("data")
    with open("phase2_queries.json") as f:
        qdata = json.load(f)

    # Build mapping: for each query, get top 100 BM25 + dense results with scores/ranks
    all_rows = []
    for qentry in tqdm(qdata["queries"], desc="Extracting features for 20 queries"):
        qid = qentry["qid"]
        query = qentry["query"]
        rel_ids = set(qdata["judgments"][qid]["relevant_doc_ids"])
        pre = ret.preprocess(query)
        stext = pre["search_text"] or pre["clean"] or query

        bm25_res = ret.bm25_search(stext, k=100)
        dense_res = ret.dense_search(stext, k=100)

        # union candidate docs
        cand = {}
        for rank, (did, sc) in enumerate(bm25_res, 1):
            cand.setdefault(did, {})
            cand[did]["bm25_score"] = sc
            cand[did]["bm25_rank"] = rank
        for rank, (did, sc) in enumerate(dense_res, 1):
            cand.setdefault(did, {})
            cand[did]["dense_score"] = sc
            cand[did]["dense_rank"] = rank

        for did, scores in cand.items():
            bm25_score = scores.get("bm25_score", 0.0)
            bm25_rank = scores.get("bm25_rank", 101)
            dense_score = scores.get("dense_score", 0.0)
            dense_rank = scores.get("dense_rank", 101)
            feat = extract_features(ret, query, did, bm25_score, bm25_rank, dense_score, dense_rank)
            feat["qid"] = qid
            rel_arxiv_ids = {rid.split("__")[0] for rid in rel_ids}
            feat["label"] = 1 if did.split("__")[0] in rel_arxiv_ids else 0
            all_rows.append(feat)

    with open("data/ltr_features.jsonl", "w") as f:
        for row in all_rows:
            f.write(json.dumps(row) + "\n")
    pos = sum(1 for r in all_rows if r["label"] == 1)
    print(f"Wrote {len(all_rows)} rows ({pos} positive, {len(all_rows)-pos} negative) to data/ltr_features.jsonl")


if __name__ == "__main__":
    main()