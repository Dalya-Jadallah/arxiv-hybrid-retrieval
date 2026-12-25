"""
Streamlit GUI — arXiv cs.CL Hybrid Retrieval
Phase 2: toggle between Phase 1 fusion ranking and Learned ranking (LTR),
with per-feature attribution explanation.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import lightgbm as lgb
import streamlit as st
from retriever import Retriever
from retriever_ltr import RetrieverLTR

st.set_page_config(page_title="arXiv cs.CL Hybrid Search", layout="wide")


@st.cache_resource
def load_all():
    base = Retriever.load("data")
    logistic = joblib.load("data/ltr_models/logistic_pipeline.joblib")
    lgbm = lgb.Booster(model_file="data/ltr_models/lambdamart.txt")
    ltr = RetrieverLTR(base, logistic, lgbm)
    return base, ltr


base, ltr = load_all()

st.title("🔎 arXiv cs.CL — Hybrid Retrieval (Phase 1 + Phase 2)")
st.caption(
    "Phase 1: BM25 + Dense fusion (RRF / Weighted)  ·  "
    "Phase 2: Learned-to-Rank (Logistic / LambdaMART)"
)

col1, col2, col3 = st.columns([3, 1.4, 1])
with col1:
    query = st.text_input(
        "Search query",
        placeholder='e.g. "neural machine translation" QA',
    )
with col2:
    ranking_mode = st.selectbox(
        "Ranking system",
        ["phase1_rrf", "phase1_weighted", "ltr_logistic", "ltr_lambdamart"],
        format_func=lambda x: {
            "phase1_rrf": "Phase 1 — RRF fusion",
            "phase1_weighted": "Phase 1 — Weighted fusion (0.5/0.5)",
            "ltr_logistic": "Phase 2 — Learned (Logistic)",
            "ltr_lambdamart": "Phase 2 — Learned (LambdaMART)",
        }[x],
    )
with col3:
    top_k = st.number_input("Top K", min_value=5, max_value=20, value=10, step=1)

if query:
    if ranking_mode.startswith("phase1_"):
        fusion = "rrf" if ranking_mode == "phase1_rrf" else "weighted"
        results, pre = base.search(query, fusion=fusion, top_k=top_k)
        st.markdown("**Query preprocessing**")
        st.code(
            f"clean: {pre['clean']}\nphrases: {pre['phrases']}\nsearch: {pre['search_text']}"
        )
        st.markdown(f"### Top {len(results)} — Phase 1 ({fusion.upper()})")
        for i, r in enumerate(results, 1):
            st.markdown(f"#### {i}. [{r['title']}]({r['link']})")
            st.caption(
                f"Score: `{r['score']:.4f}` · Sub-topic: **{r['subtopic']}** · "
                f"Variant: **{r['variant']}** · arXiv: `{r['arxiv_id']}`"
            )
            st.write(r["snippet"])
            st.divider()
    else:
        model = "logistic" if ranking_mode == "ltr_logistic" else "lambdamart"
        results, pre = ltr.search_ltr(query, model=model, top_k=top_k)
        st.markdown("**Query preprocessing**")
        st.code(
            f"clean: {pre['clean']}\nphrases: {pre['phrases']}\nsearch: {pre['search_text']}"
        )
        st.markdown(
            f"### Top {len(results)} — Learned Ranking ({model.upper()})"
        )
        if not results:
            st.warning("No results.")
        for i, r in enumerate(results, 1):
            st.markdown(f"#### {i}. [{r['title']}]({r['link']})")
            st.caption(
                f"Score: `{r['score']:.4f}` · Sub-topic: **{r['subtopic']}** · "
                f"Variant: **{r['variant']}** · arXiv: `{r['arxiv_id']}`"
            )
            st.write(r["snippet"])

            with st.expander("Feature breakdown / explanation"):
                fv = r["feature_values"]
                st.write("Feature values:")
                st.json(fv)
                if r.get("top_feature_contributions"):
                    st.write("Top feature contributions (logistic coef × value):")
                    for fname, contrib in r["top_feature_contributions"]:
                        st.markdown(f"- **{fname}**: `{contrib:+.4f}`")
                else:
                    st.info(
                        "LambdaMART feature importance: see "
                        "`data/ltr_models/lgb_feature_importance.json`. "
                        "Top gain features: is_medium, bm25_score, dense_score, "
                        "dense_rank, rank_diff."
                    )
            st.divider()
else:
    st.info("Enter a query above to search.")