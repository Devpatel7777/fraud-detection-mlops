import sys
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.predict import load_artifacts, predict_transaction, score_batch

bundle, metrics = load_artifacts()


def _format_row(row):
    return {
        "amount": round(float(row["amount"]), 2),
        "category": str(row["category"]),
        "hour": int(row["hour"]),
        "distance_km": round(float(row["distance_km"]), 2),
        "city_pop": int(row["city_pop"]),
        "gender": str(row["gender"]),
    }


def _load_sample_cases():
    df = pd.read_csv(BASE_DIR / "data" / "fraud_transactions.csv")
    return {
        "normal": {"label": "Afternoon Entertainment", **_format_row(df.iloc[40])},
        "review": {"label": "Late-Night Dining", **_format_row(df.iloc[333])},
        "attack": {"label": "Late-Night Shopping", **_format_row(df.iloc[3])},
        "batch": [
            {"label": "Afternoon Entertainment", **_format_row(df.iloc[40])},
            {"label": "Late-Night Shopping", **_format_row(df.iloc[3])},
            {"label": "Late-Night Dining", **_format_row(df.iloc[333])},
            {"label": "3 AM Grocery Order", **_format_row(df.iloc[36])},
            {"label": "Midday Food Order", **_format_row(df.iloc[204])},
        ],
    }


SAMPLE_CASES = _load_sample_cases()
predict_transaction(SAMPLE_CASES["normal"], bundle)  # warm up sklearn/pandas threadpool at boot

VALID_CATEGORIES = Literal[
    "entertainment",
    "food_dining",
    "gas_transport",
    "grocery_net",
    "grocery_pos",
    "health_fitness",
    "home",
    "kids_pets",
    "misc_net",
    "misc_pos",
    "personal_care",
    "shopping_net",
    "shopping_pos",
    "travel",
]

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time fraud classification API trained on a 15K Kaggle/Sparkov benchmark sample.",
    version="1.0.0",
)


@app.exception_handler(RequestValidationError)
def clean_validation_error(_req: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": str(exc.errors())})


class TransactionInput(BaseModel):
    label: str | None = Field(default=None, max_length=60)
    amount: float = Field(..., ge=0, le=1_000_000, allow_inf_nan=False, description="Transaction amount in USD")
    category: VALID_CATEGORIES = Field(..., description="Merchant category")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    distance_km: float = Field(..., ge=0, le=20_000, allow_inf_nan=False, description="Distance from home to merchant (km)")
    city_pop: int = Field(..., ge=0, le=50_000_000, description="City population")
    gender: Literal["M", "F"]


class BatchTransactionInput(BaseModel):
    transactions: list[TransactionInput] = Field(..., min_length=1, max_length=50)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "web" / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": bundle["model_name"],
        "threshold": bundle["threshold"],
    }


@app.get("/metrics")
def get_metrics():
    return metrics


@app.get("/samples")
def get_samples():
    return SAMPLE_CASES


@app.post("/predict")
def predict(tx: TransactionInput):
    return predict_transaction(tx.model_dump(), bundle)


@app.post("/batch-score")
def batch_score(payload: BatchTransactionInput):
    return score_batch([tx.model_dump() for tx in payload.transactions], bundle)
