"""
Train LTR models:
1) Pointwise Logistic Regression (interpretable coefficients)
2) LightGBM LambdaMART (pairwise/listwise ranking)
Saves models + feature importance to data/ltr_models/
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

FEATURE_COLS = [
    "bm25_score", "bm25_rank", "dense_score", "dense_rank", "rank_diff",
    "overlap_unigram", "overlap_bigram",
    "query_len", "doc_len", "len_ratio", "len_diff",
    "title_match_count", "phrase_hits",
    "is_short", "is_medium", "is_long",
    "subtopic_mt", "subtopic_qa", "subtopic_sum", "subtopic_dial",
]

def main():
    os.makedirs("data/ltr_models", exist_ok=True)
    df = pd.read_json("data/ltr_features.jsonl", lines=True)
    print("Loaded rows:", len(df), "queries:", df["qid"].nunique())

    # leave-one-query-out cross-validation for honest evaluation
    qids = sorted(df["qid"].unique())

    # --- 1) Pointwise Logistic Regression (full fit for GUI) ---
    X = df[FEATURE_COLS].values
    y = df["label"].values
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    pipe.fit(X, y)
    auc = roc_auc_score(y, pipe.predict_proba(X)[:, 1])
    print(f"Logistic Regression in-sample AUC: {auc:.4f}")

    # Coefficients
    coefs = dict(zip(FEATURE_COLS, pipe.named_steps["clf"].coef_[0].tolist()))
    with open("data/ltr_models/logistic_coefs.json", "w") as f:
        json.dump(coefs, f, indent=2)

    # Save sklearn pipeline via joblib? use simple pickle via sklearn
    import joblib
    joblib.dump(pipe, "data/ltr_models/logistic_pipeline.joblib")

    # --- 2) LightGBM LambdaMART (pairwise/listwise) ---
    # group sizes per query
    df_sorted = df.sort_values("qid").reset_index(drop=True)
    group_sizes = df_sorted.groupby("qid").size().tolist()
    train_X = df_sorted[FEATURE_COLS].values
    train_y = df_sorted["label"].values
    train_group = group_sizes

    lgb_train = lgb.Dataset(train_X, label=train_y, group=train_group, free_raw_data=False)
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "learning_rate": 0.05,
        "num_leaves": 15,          # small to avoid overfitting on 20 queries
        "min_data_in_leaf": 10,
        "num_threads": 4,
        "verbose": -1,
        "seed": 42,
    }
    lgb_model = lgb.train(params, lgb_train, num_boost_round=100)
    lgb_model.save_model("data/ltr_models/lambdamart.txt")
    print("Saved LambdaMART model to data/ltr_models/lambdamart.txt")

    # Feature importance
    imp = lgb_model.feature_importance(importance_type="gain")
    fi = sorted(zip(FEATURE_COLS, imp.tolist()), key=lambda x: -x[1])
    with open("data/ltr_models/lgb_feature_importance.json", "w") as f:
        json.dump(fi, f, indent=2)
    print("Top 10 features by gain:", fi[:10])


if __name__ == "__main__":
    main()