<div align="center">

# Credit Card Fraud Detection & Risk Scoring Service

**A fast, explainable machine learning API and live web console that flags risky card payments before approval — routing them to Approve, OTP Review, or Block.**

<p>
  <a href="https://github.com/Devpatel7777/fraud-detection-mlops/actions/workflows/ci.yml">
    <img src="https://github.com/Devpatel7777/fraud-detection-mlops/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Scikit--learn-1.6.1-F7931E?style=flat&logo=scikitlearn&logoColor=white" alt="Scikit-learn" />
  <img src="https://img.shields.io/badge/Tests-6%20Passing-2EA44F?style=flat" alt="Tests Passing" />
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white" alt="Docker" />
</p>

[Overview](#what-this-project-does) &bull;
[Live Preview](#live-console-preview) &bull;
[How It Works](#how-it-works-in-4-simple-steps) &bull;
[Model Results](#model-results-602020-split) &bull;
[API Docs](#api-endpoints) &bull;
[Run Locally](#how-to-run-locally)

</div>

---

## What This Project Does

When someone pays by credit card, a bank has milliseconds to decide whether the charge is genuine or fraud. A regular afternoon dinner near home is safe to **Approve** immediately, a late-night charge from an unusual distance may deserve an **OTP check**, and a high-value 2:00 AM retail spike should be **Blocked** before money leaves the account.

Most beginner fraud projects stop inside a Jupyter notebook using hard-to-read anonymized PCA columns (`V1`–`V28`) and report misleading accuracy scores. **This project turns fraud detection into a working software service** using **6 plain transaction inputs** that any product manager, analyst, or reviewer can understand immediately.

### Key Highlights at a Glance

- **Plain-English Inputs:** Uses `amount`, `category`, `hour`, `distance_km`, `city_pop`, and `gender` — zero opaque `V1..V28` columns.
- **Strong Fraud Detection:** Selected `HistGradientBoosting` model achieves **0.9581 Test PR-AUC** (`0.9930` ROC-AUC), catching **89.5% of unseen fraud cases** (`179 / 200`) with only `18` false alarms across `3,000` unseen test rows.
- **Actionable Bank Decisions:** Converts probabilities into **3 practical tiers**: `APPROVE` (`< 0.51`), `REVIEW` OTP (`0.51 – 0.79`), and `BLOCK` (`>= 0.80`).
- **Production-Style Engineering:** Ships with strict Pydantic schema validation, interactive Swagger `/docs`, a live responsive web console (`web/index.html`), automated `pytest` checks, GitHub Actions CI, and a `Dockerfile`.

---

## Live Console Preview

<div align="center">
  <img src="./screenshots/dashboard.png" alt="Credit Card Fraud Detection Console" width="100%" />
</div>

The interactive dashboard served at `GET /` allows anyone to test real sample scenarios, drag transaction sliders live, see why risk signals fired, inspect raw JSON responses, compare all 3 trained models, and score a 5-transaction batch queue sorted by highest risk.

### Three Sample Scenarios Verified on Live API

| Scenario | Sample Inputs | Fraud Risk | Decision | Why It Triggered |
| :--- | :--- | :---: | :---: | :--- |
| **Afternoon Entertainment** | `$39.20` · `entertainment` · `14:00` · `22 km` | `0.0%` | **APPROVE** | Routine amount, daytime hour, local distance |
| **Late-Night Dining** | `$110.89` · `food_dining` · `23:00` · `91 km` | `70.0%` | **REVIEW** | Late-night hour (`23:00`), `91 km` from home |
| **Late-Night Shopping** | `$746.76` · `shopping_pos` · `02:00` · `96 km` | `92.2%` | **BLOCK** | High spend, `02:00 AM`, `96 km` away, high-fraud category |

---

## How It Works in 4 Simple Steps

```mermaid
flowchart LR
    A["1. 15K Dataset<br/>data/fraud_transactions.csv"] --> B["2. Split & Train Pipeline<br/>src/train.py"]
    B --> C["3. Saved Model Bundle<br/>artifacts/model.pkl + metrics.json"]
    C --> D["4. Risk Tiers & Context<br/>src/predict.py"]
    D --> E["5. FastAPI Endpoints<br/>app/main.py"]
    E --> F["Interactive UI & Swagger<br/>web/index.html + /docs"]
```

1. **Clean Inputs Enter (`app/main.py`):** A transaction sends 6 fields (`amount`, `category`, `hour`, `distance_km`, `city_pop`, `gender`). Pydantic checks all rules (for example, `hour` must be `0–23`, `category` must match 1 of 14 valid merchant types) and rejects invalid payloads with HTTP `422`.
2. **Preprocessing + ML Scoring (`src/train.py` & `src/predict.py`):** Inside a single Scikit-learn `Pipeline`, numeric columns are scaled (`StandardScaler`) and text columns are one-hot encoded (`OneHotEncoder`), then scored by the trained `HistGradientBoostingClassifier`.
3. **Smart Banking Decision (`src/predict.py`):** Instead of only returning `Yes/No`, scores route into `APPROVE` (`< 0.51`), `REVIEW` (`0.51 – 0.79` for 2FA/OTP), or `BLOCK` (`>= 0.80`), with warm single-request inference completing in `< 10 ms`.
4. **Clear Risk Context:** Alongside the model probability, `describe_signals()` highlights human-readable context flags backed by dataset fraud rates (`amount >= $250`, late-night `22:00–05:00`, distance `>= 50 km`, and high-fraud merchant categories). *(Note: these are transparent rule-based context flags alongside the ML score, not post-hoc SHAP values.)*

---

## Input Features & What EDA Revealed

| Feature | Type | Allowed Range / Values | What Data Analysis Showed |
| :--- | :---: | :--- | :--- |
| `amount` | `float` | `0 – 1,000,000` USD | Strongest model driver (`0.8565` Test PR-AUC permutation importance). Fraud rises sharply on high-value purchases. |
| `category` | `string` | `14` merchant categories | Second strongest driver (`0.4167` importance). Highest fraud rates occur in `misc_net` (`17.1%`), `shopping_net` (`16.1%`), `grocery_pos` (`15.1%`), and `shopping_pos` (`8.4%`), vs `health_fitness` (`1.4%`). |
| `hour` | `int` | `0 – 23` | Late-night window (`22:00 – 03:00`) shows major fraud spikes compared to daytime shopping (`0.0836` importance). |
| `distance_km` | `float` | `0 – 20,000` km | Haversine distance between cardholder home and merchant location. |
| `city_pop` | `int` | `0 – 50,000,000` | Urban vs small-town spend baseline (`0.0009` low permutation weight; unseen-city `GroupShuffleSplit` still scores `0.9699 PR-AUC`, proving no city-ID memorization). |
| `gender` | `string` | `M` / `F` | Cardholder demographic baseline with minimal weight (`0.0011` importance). |

---

## Model Results (`60/20/20` Split)

To prevent any validation or test leakage, the `15,000` rows are split strictly into **9,000 Train / 3,000 Validation / 3,000 Test**. Preprocessing fits only on Train, the decision cutoff is tuned only on Validation (`F1`), and final metrics are reported on the **3,000 unseen Test transactions**:

| Model | Val PR-AUC | 5-Fold CV PR-AUC | Test ROC-AUC | Test PR-AUC | Cutoff | Precision | Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** *(Selected)* | **0.9569** | **0.9560 ± 0.0099** | 0.9930 | 0.9581 | `0.51` | 0.9086 | **0.8950** | 0.9018 |
| RandomForest | 0.9534 | 0.9488 ± 0.0085 | **0.9951** | **0.9620** | `0.50` | **0.9462** | 0.8800 | **0.9119** |
| LogisticRegression | 0.6281 | 0.6248 ± 0.0565 | 0.9238 | 0.6047 | `0.71` | 0.7304 | 0.7450 | 0.7376 |

### Key Engineering Decisions Explained Simply

1. **Why PR-AUC instead of Accuracy?** In this sample, `93.33%` of rows are normal. A useless model predicting "Normal" for everything still gets `93.3%` accuracy. **PR-AUC** directly measures how well the model catches fraud without flooding genuine customers with false alerts.
2. **Why `HistGradientBoosting` over `RandomForest`?** `RandomForest` slightly edges ahead on the single 3,000-row Test split, but **model selection must never peek at Test**. `HistGradientBoosting` wins strictly on **Validation PR-AUC** (`0.9569` vs `0.9534`) and across **5-Fold Stratified Cross-Validation** (`0.9560` vs `0.9488`), while catching more actual frauds (`179` vs `176` of `200`, `Brier Score = 0.0096`).
3. **Dataset & Production Scope Note:** `data/fraud_transactions.csv` (`532 KB`) is a lightweight stratified sample (`1,000` fraud + `14,000` normal = `6.67%` fraud rate) from the simulated **Kaggle / Sparkov** transaction dataset (real bank cardholder logs are private under PCI-DSS). Because the full simulation has a `~0.57%` fraud rate, live production deployment would recalibrate predicted probabilities to the true base rate.

---

## API Endpoints

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/` | Interactive Fraud Detection Console UI |
| `GET` | `/docs` | Interactive Swagger / OpenAPI 3.1 API playground |
| `GET` | `/health` | Service status, active model name, and threshold |
| `GET` | `/metrics` | Training summary, `results` comparison, confusion matrices, categories |
| `GET` | `/samples` | Sample transactions (`normal`, `review`, `attack`, `batch`) |
| `POST` | `/predict` | Score a single transaction and return probability, tier, and context signals |
| `POST` | `/batch-score` | Score up to 50 transactions and sort highest risk alerts first |

<details>
<summary><b>Try a Sample <code>POST /predict</code> Request &amp; Response</b></summary>

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 746.76,
    "category": "shopping_pos",
    "hour": 2,
    "distance_km": 96.0,
    "city_pop": 50835,
    "gender": "F"
  }'
```

```json
{
  "is_fraud": true,
  "prediction": "Fraud",
  "decision": "BLOCK",
  "fraud_probability": 0.9224,
  "risk_pct": 92.2,
  "threshold": 0.51,
  "block_threshold": 0.8,
  "model": "HistGradientBoosting",
  "signals": [
    "High transaction amount ($746.76)",
    "Late-night hour (02:00)",
    "Merchant is 96 km from home address",
    "High-fraud merchant category (shopping pos)"
  ],
  "latency_ms": 7.45
}
```

</details>

---

## Project Structure

```text
fraud-detection-mlops/
├── .github/workflows/ci.yml    # Automated training + pytest CI on every push
├── app/main.py                 # FastAPI app, startup warmup & strict Pydantic schemas
├── src/
│   ├── train.py                # 60/20/20 split, Pipelines, Val threshold tuning & export
│   └── predict.py              # Single/batch risk scoring, tiering & context signals
├── web/index.html              # Responsive Light Fintech Fraud Console UI
├── notebooks/fraud_eda.ipynb   # Category/hour EDA plots, PR curves & confusion matrix
├── data/fraud_transactions.csv # 15,000 Sparkov benchmark transactions (532 KB)
├── artifacts/
│   ├── model.pkl               # Saved HistGradientBoosting pipeline bundle
│   └── metrics.json            # Measured evaluation metrics & confusion matrices
├── tests/test_app.py           # Automated pytest suite (UI, tiers, batch sort, 422, signals)
├── screenshots/dashboard.png   # Live console preview screenshot
├── Dockerfile                  # Container build & uvicorn runtime
└── requirements.txt            # Python dependencies
```

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/Devpatel7777/fraud-detection-mlops.git
cd fraud-detection-mlops

# 2. Install dependencies and train the model
pip install -r requirements.txt
python src/train.py

# 3. Run the web console and API (UI at http://127.0.0.1:8000, Swagger at /docs)
uvicorn app.main:app --reload

# 4. Run automated tests
pytest -v
```

### Run with Docker (Local & Hugging Face Spaces)

```bash
docker build -t fraud-detection-mlops .
docker run -p 7860:7860 fraud-detection-mlops
```

### Future Production Extensions

- Add per-transaction **SHAP / TreeExplainer** feature attributions in `/predict`.
- Incorporate card velocity features (transactions per hour) and device fingerprints in streaming traffic.
- Add probability re-calibration and scheduled data-drift monitoring for imbalanced production streams (`~0.57%` fraud rate).
