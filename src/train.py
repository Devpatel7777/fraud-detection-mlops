import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DATA_PATH = BASE_DIR / "data" / "fraud_transactions.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

NUM_COLS = ["amount", "hour", "distance_km", "city_pop"]
CAT_COLS = ["category", "gender"]
FEATURE_COLS = NUM_COLS + CAT_COLS


def load_and_split(csv_path=DATA_PATH, random_state=42):
    """Load the CSV and split 60% train / 20% val / 20% test."""
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS]
    y = df["is_fraud"].to_numpy()

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=random_state
    )
    return df, X_train, X_val, X_test, y_train, y_val, y_test


def _make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])


def get_models():
    """Return three candidate sklearn Pipelines using the same preprocessing."""
    return {
        "LogisticRegression": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", RandomForestClassifier(n_estimators=150, max_depth=14, class_weight="balanced", random_state=42, n_jobs=-1)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=160, random_state=42)),
        ]),
    }


def find_best_threshold(y_val, val_probs):
    """Tune decision threshold on validation F1 score."""
    best_thresh, best_f1 = 0.50, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        score = f1_score(y_val, (val_probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = round(float(t), 2)
    return best_thresh


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df, X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()
    X_tv = pd.concat([X_train, X_val], axis=0)
    y_tv = np.concatenate([y_train, y_val], axis=0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    best_name, best_model, best_val_pr, best_thresh = None, None, -1.0, 0.50

    for name, model in get_models().items():
        cv_scores = cross_val_score(model, X_tv, y_tv, cv=cv, scoring="average_precision")
        model.fit(X_train, y_train)

        val_probs = model.predict_proba(X_val)[:, 1]
        val_pr = float(average_precision_score(y_val, val_probs))
        thresh = find_best_threshold(y_val, val_probs)

        test_probs = model.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

        results.append({
            "model": name,
            "val_pr_auc": round(val_pr, 4),
            "cv_pr_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_pr_auc_std": round(float(cv_scores.std()), 4),
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
            "brier_score": round(float(brier_score_loss(y_test, test_probs)), 4),
            "threshold": thresh,
            "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        })

        if val_pr > best_val_pr:
            best_name, best_model, best_val_pr, best_thresh = name, model, val_pr, thresh

    perm = permutation_importance(best_model, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=42)
    perm_imp = {col: round(float(val), 4) for col, val in sorted(zip(FEATURE_COLS, perm.importances_mean), key=lambda x: x[1], reverse=True)}

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_g, te_g = next(gss.split(df[FEATURE_COLS], df["is_fraud"], groups=df["city_pop"]))
    g_model = get_models()[best_name]
    g_model.fit(df[FEATURE_COLS].iloc[tr_g], df["is_fraud"].iloc[tr_g])
    group_pr_auc = round(float(average_precision_score(df["is_fraud"].iloc[te_g], g_model.predict_proba(df[FEATURE_COLS].iloc[te_g])[:, 1])), 4)

    cat_rates = {
        cat: round(float(rate * 100), 1)
        for cat, rate in df.groupby("category")["is_fraud"].mean().sort_values(ascending=False).items()
    }

    results.sort(key=lambda r: r["val_pr_auc"], reverse=True)
    summary = {
        "dataset": "Kaggle / Sparkov Credit Card Transactions (15K stratified benchmark sample)",
        "rows_total": int(len(df)),
        "fraud_cases": int(df["is_fraud"].sum()),
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "selected_model": best_name,
        "selected_threshold": best_thresh,
        "selected_brier_score": next(r["brier_score"] for r in results if r["model"] == best_name),
        "group_shuffle_city_pr_auc": group_pr_auc,
        "permutation_importance_test_pr_auc": perm_imp,
        "category_fraud_rates_pct": cat_rates,
        "categories": sorted(df["category"].unique().tolist()),
        "results": results,
    }

    with open(ARTIFACTS_DIR / "model.pkl", "wb") as f:
        pickle.dump(
            {
                "model": best_model,
                "model_name": best_name,
                "threshold": best_thresh,
                "features": FEATURE_COLS,
                "categories": summary["categories"],
            },
            f,
        )

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Rows: {len(df)} (Train {len(y_train)} / Val {len(y_val)} / Test {len(y_test)})")
    print(f"Best model: {best_name} | Threshold: {best_thresh}")
    for r in results:
        print(
            f"  {r['model']:<22} ROC-AUC={r['roc_auc']:.4f}  PR-AUC={r['pr_auc']:.4f}  "
            f"Precision={r['precision']:.4f}  Recall={r['recall']:.4f}  F1={r['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
