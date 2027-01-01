from fastapi.testclient import TestClient

from app.main import app
from src.predict import describe_signals

client = TestClient(app)


def test_ui_health_metrics_and_samples():
    page = client.get("/")
    assert page.status_code == 200
    assert "Credit Card Fraud Detection Console" in page.text

    fav = client.get("/favicon.ico")
    assert fav.status_code == 204

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    m = client.get("/metrics")
    assert m.status_code == 200
    data = m.json()
    assert len(data["results"]) == 3
    assert data["results"][0]["model"] == data["selected_model"]

    s = client.get("/samples")
    assert s.status_code == 200
    assert set(s.json().keys()) == {"normal", "review", "attack", "batch"}


def test_samples_cover_all_decision_tiers_consistently():
    samples = client.get("/samples").json()

    normal = client.post("/predict", json=samples["normal"]).json()
    assert normal["decision"] == "APPROVE"
    assert normal["is_fraud"] is False

    review = client.post("/predict", json=samples["review"]).json()
    assert review["decision"] == "REVIEW"
    assert review["is_fraud"] is True

    attack = client.post("/predict", json=samples["attack"]).json()
    assert attack["decision"] == "BLOCK"
    assert attack["is_fraud"] is True

    batch = client.post("/batch-score", json={"transactions": samples["batch"]}).json()
    attack_in_batch = next(r for r in batch["results"] if r.get("label") == samples["attack"]["label"])
    assert attack_in_batch["fraud_probability"] == attack["fraud_probability"]


def test_batch_score_sorts_highest_risk_first():
    samples = client.get("/samples").json()["batch"]
    res = client.post("/batch-score", json={"transactions": samples})
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 5
    probs = [r["fraud_probability"] for r in body["results"]]
    assert probs == sorted(probs, reverse=True)


def test_invalid_payloads_return_422():
    base = client.get("/samples").json()["normal"]

    for field, bad_val in [
        ("amount", -25.0),
        ("category", "unknown_category"),
        ("gender", "X"),
        ("hour", 25),
    ]:
        bad = dict(base, **{field: bad_val})
        assert client.post("/predict", json=bad).status_code == 422

    assert client.post("/batch-score", json={"transactions": []}).status_code == 422


def test_describe_signals_matches_empirical_categories():
    travel_day = {"amount": 25.0, "category": "travel", "hour": 14, "distance_km": 10.0, "city_pop": 25000, "gender": "F"}
    assert describe_signals(travel_day) == ["Routine amount, daytime hour, and distance pattern"]

    risky = {"amount": 400.0, "category": "shopping_pos", "hour": 2, "distance_km": 80.0, "city_pop": 25000, "gender": "F"}
    signals = describe_signals(risky)
    assert any("High-fraud merchant category (shopping pos)" in s for s in signals)

    small_town = {"amount": 250.0, "category": "travel", "hour": 14, "distance_km": 10.0, "city_pop": 1500, "gender": "M"}
    assert any("small city" in s.lower() for s in describe_signals(small_town))


def test_unlabeled_predict_keeps_amount_and_enforces_limits():
    samples = client.get("/samples").json()
    unlabeled = {k: v for k, v in samples["normal"].items() if k != "label"}
    res = client.post("/predict", json=unlabeled)
    assert res.status_code == 200
    assert res.json()["amount"] == round(float(unlabeled["amount"]), 2)

    over_limit = [unlabeled] * 51
    assert client.post("/batch-score", json={"transactions": over_limit}).status_code == 422

    res_nan = client.post("/predict", content='{"amount": NaN, "category": "travel", "hour": 14, "distance_km": 5, "city_pop": 1000, "gender": "F"}', headers={"Content-Type": "application/json"})
    assert res_nan.status_code == 422
