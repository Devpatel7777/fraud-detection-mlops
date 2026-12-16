import json
import pickle
import time
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def load_artifacts():
    with open(ARTIFACTS_DIR / "model.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(ARTIFACTS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    return bundle, metrics


HIGH_RISK_CATEGORIES = {"misc_net", "shopping_net", "grocery_pos", "shopping_pos"}


def describe_signals(tx_data):
    """Highlight plain-English risk factors from the 6 transaction inputs."""
    signals = []
    amt = float(tx_data["amount"])
    hr = int(tx_data["hour"])
    dist = float(tx_data["distance_km"])
    cat = str(tx_data["category"])
    pop = int(tx_data["city_pop"])

    if amt >= 250:
        signals.append(f"High transaction amount (${amt:.2f})")
    if hr <= 5 or hr >= 22:
        signals.append(f"Late-night hour ({hr:02d}:00)")
    if dist >= 50:
        signals.append(f"Merchant is {dist:.0f} km from home address")
    if cat in HIGH_RISK_CATEGORIES:
        signals.append(f"High-fraud merchant category ({cat.replace('_', ' ')})")
    if pop <= 5000 and amt >= 200:
        signals.append(f"High spend in small city (pop {pop:,})")

    return signals or ["Routine amount, daytime hour, and distance pattern"]


def predict_transaction(tx_data, bundle):
    t0 = time.perf_counter()
    features = bundle["features"]
    df = pd.DataFrame([[tx_data[col] for col in features]], columns=features)
    prob = float(bundle["model"].predict_proba(df)[0][1])
    threshold = float(bundle["threshold"])
    block_cutoff = max(0.80, threshold)

    if prob >= block_cutoff:
        decision = "BLOCK"
    elif prob >= threshold:
        decision = "REVIEW"
    else:
        decision = "APPROVE"

    out = {
        "is_fraud": prob >= threshold,
        "prediction": "Fraud" if prob >= threshold else "Normal",
        "decision": decision,
        "fraud_probability": round(prob, 4),
        "risk_pct": round(prob * 100, 1),
        "threshold": threshold,
        "block_threshold": block_cutoff,
        "model": bundle["model_name"],
        "signals": describe_signals(tx_data),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    if tx_data.get("label"):
        out["label"] = tx_data["label"]
        out["amount"] = round(float(tx_data["amount"]), 2)
    return out


def score_batch(tx_list, bundle):
    results = [predict_transaction(tx, bundle) for tx in tx_list]
    results.sort(key=lambda r: r["fraud_probability"], reverse=True)
    return {
        "count": len(results),
        "blocked": sum(1 for r in results if r["decision"] == "BLOCK"),
        "review": sum(1 for r in results if r["decision"] == "REVIEW"),
        "approved": sum(1 for r in results if r["decision"] == "APPROVE"),
        "results": results,
    }
