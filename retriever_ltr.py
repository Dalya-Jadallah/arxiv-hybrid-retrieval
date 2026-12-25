"""
RetrieverLTR: extends Retriever with logistic/lightgbm learned re-ranking
and per-document feature explanation.
"""
import json
import joblib
import numpy as np
import lightgbm as lgb
from retriever import Retriever
from build_ltr_dataset import extract_features

FEATURE_COLS = [
    "bm25_score", "bm25_rank", "dense_score", "dense_rank", "rank_diff",
    "overlap_unigram", "overlap_bigram",
    "query_len", "doc_len", "len_ratio", "len_diff",
    "title_match_count", "phrase_hits",
    "is_short", "is_medium", "is_long",
    "subtopic_mt", "subtopic_qa", "subtopic_sum", "subtopic_dial",
]


class RetrieverLTR:
    def __init__(self, base: Retriever, logistic_pipe, lgb_model):
        self.base = base
        self.logistic_pipe = logistic_pipe
        self.lgb_model = lgb_model

    @classmethod
    def load(cls, data_dir="data"):
        base = Retriever.load(data_dir)
        logistic_pipe = joblib.load(f"{data_dir}/ltr_models/logistic_pipeline.joblib")
        lgb_model = lgb.Booster(model_file=f"{data_dir}/ltr_models/lambdamart.txt")
        return cls(base, logistic_pipe, lgb_model)

    def _build_feature_matrix(self, query: str, cand_docs: dict):
        doc_ids = list(cand_docs.keys())
        rows = []
        for did in doc_ids:
            s = cand_docs[did]
            feat = extract_features(
                self.base, query, did,
                s.get("bm25_score", 0.0), s.get("bm25_rank", 101),
                s.get("dense_score", 0.0), s.get("dense_rank", 101),
            )
            rows.append([feat[c] for c in FEATURE_COLS])
        return np.array(rows, dtype=float), doc_ids

    def search_ltr(self, query: str, model="logistic", top_k=10):
        pre = self.base.preprocess(query)
        stext = pre["search_text"] or pre["clean"] or query
        bm25_res = self.base.bm25_search(stext, k=100)
        dense_res = self.base.dense_search(stext, k=100)

        cand = {}
        for rank, (did, sc) in enumerate(bm25_res, 1):
            cand.setdefault(did, {})["bm25_score"] = sc
            cand[did]["bm25_rank"] = rank
        for rank, (did, sc) in enumerate(dense_res, 1):
            cand.setdefault(did, {})["dense_score"] = sc
            cand[did]["dense_rank"] = rank

        X, doc_ids = self._build_feature_matrix(query, cand)
        if len(doc_ids) == 0:
            return [], pre

        if model == "logistic":
            scores = self.logistic_pipe.predict_proba(X)[:, 1]
        else:
            scores = self.lgb_model.predict(X)

        order = np.argsort(-scores)
        results = []
        coefs = (self.logistic_pipe.named_steps["clf"].coef_[0]
                 if model == "logistic" else None)

        for idx in order[:top_k]:
            did = doc_ids[idx]
            d = self.base.docs[did]
            terms = pre["clean"].split() + pre["phrases"]
            snip = self.base.make_snippet(did, terms, length=200)

            feat_row = dict(zip(FEATURE_COLS, X[idx].tolist()))
            if model == "logistic" and coefs is not None:
                contrib = {c: float(x * coef)
                           for c, x, coef in zip(FEATURE_COLS, X[idx], coefs)}
                top_feats = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
            else:
                top_feats = []

            results.append({
                "doc_id": did,
                "arxiv_id": d["arxiv_id"],
                "link": d["link"],
                "title": d["title"],
                "subtopic": d["subtopic"],
                "variant": d["variant"],
                "snippet": snip,
                "score": float(scores[idx]),
                "feature_values": feat_row,
                "top_feature_contributions": top_feats,
            })
        return results, pre