"""Part E: FastAPI serving layer for the Zomato Order Intelligence platform.

Loads the saved Part B pipelines and the Part D support assistant once at start-up, and serves
them behind a small set of endpoints. The ETA and cancel-risk pipelines both start with the same
build_features step used in training (see src/features.py), so predictions here cannot drift from
the offline models: nothing about feature engineering is re-implemented for serving.
"""
import hashlib
import json
import logging
import os
import sys
import time
from typing import List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root

import src.features  # noqa: E402,F401  (saved pipelines refer to src.features.build_features)
from app.models import get_llm  # noqa: E402
from app.retrieval import CrossEncoderReranker, build_index  # noqa: E402
from app.retrieval import answer as rag_answer  # noqa: E402
from app.triage import load_prompt  # noqa: E402
from guardrails.input_guard import combined_check  # noqa: E402
from guardrails.output_guard import output_guard  # noqa: E402

# Chosen in Part D: task 3 compared four retrievers by Hit Rate@3 / MRR, task 4 swept the
# similarity threshold. Both are training-time decisions (see reports/partD_support_assistant.md),
# so they are fixed constants here rather than recomputed on every start-up.
BEST_RETRIEVER = "(d) hybrid + cross-encoder"
SUPPORT_THRESHOLD = 0.25

ETA_MODEL_PATH = "models/eta_pipeline.joblib"
CANCEL_MODEL_PATH = "models/cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = "models/cancel_threshold.json"
REFUSAL_FOR_INJECTION = "I can't help with that request."

log = logging.getLogger("prediction_log")


def _file_hash(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


app = FastAPI(title="Zomato Order Intelligence API")


@app.on_event("startup")
def load_models():
    """Everything expensive happens once, here, not per request."""
    app.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    app.state.eta_version = _file_hash(ETA_MODEL_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    app.state.cancel_version = _file_hash(CANCEL_MODEL_PATH)
    with open(CANCEL_THRESHOLD_PATH, encoding="utf-8") as fh:
        app.state.cancel_threshold = json.load(fh)["threshold"]
    app.state.index = build_index()
    app.state.cross = CrossEncoderReranker()
    app.state.llm = get_llm()
    app.state.rag_prompt = load_prompt("prompts/rag_answer.txt")
    app.state.recent_flags = []          # last 100 cancel-risk flags, for the monitoring gauge
    app.state.total_predictions = 0
    app.state.total_errors = 0


# ------------------------------------------------------------------ request/response models
class OrderFeatures(BaseModel):
    """Exactly the raw columns build_features() needs; everything else in training data is
    dropped by the pipeline's ColumnTransformer and is never required here."""
    restaurant_id: int
    order_ts: str
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)
    rider_load: float = Field(ge=0)


class ETAResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelResponse(BaseModel):
    cancel_probability: float
    flag: bool
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    question: str


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: List[str]
    input_guard_flagged: bool


# ------------------------------------------------------------------ endpoints
@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    feature_list = src.features.NUMERIC_FEATURES + src.features.CATEGORICAL_FEATURES
    return {
        "eta_model": {"name": "eta_pipeline", "version": app.state.eta_version,
                     "features": feature_list},
        "cancel_model": {"name": "cancel_pipeline", "version": app.state.cancel_version,
                         "threshold": app.state.cancel_threshold, "features": feature_list},
    }


def _log_prediction(endpoint, model_version, prediction):
    """One JSON line per request: timestamp, model version, endpoint, prediction. Never the raw
    request body or any personal data."""
    log.info(json.dumps({"timestamp": time.time(), "endpoint": endpoint,
                         "model_version": model_version, "prediction": prediction}))


@app.post("/predict/eta", response_model=ETAResponse)
def predict_eta(order: OrderFeatures):
    start = time.perf_counter()
    try:
        row = pd.DataFrame([order.model_dump()])
        pred = float(app.state.eta_pipeline.predict(row)[0])
        app.state.total_predictions += 1
        _log_prediction("/predict/eta", app.state.eta_version, pred)
        return ETAResponse(eta_minutes=pred, model_version=app.state.eta_version)
    except Exception:
        app.state.total_errors += 1
        raise
    finally:
        app.state.last_latency_ms = (time.perf_counter() - start) * 1000


@app.post("/predict/cancel-risk", response_model=CancelResponse)
def predict_cancel_risk(order: OrderFeatures):
    start = time.perf_counter()
    try:
        row = pd.DataFrame([order.model_dump()])
        proba = float(app.state.cancel_pipeline.predict_proba(row)[:, 1][0])
        threshold = app.state.cancel_threshold
        flag = proba >= threshold
        app.state.recent_flags = (app.state.recent_flags + [flag])[-100:]
        app.state.total_predictions += 1
        _log_prediction("/predict/cancel-risk", app.state.cancel_version, proba)
        return CancelResponse(cancel_probability=proba, flag=flag, threshold=threshold,
                              model_version=app.state.cancel_version)
    except Exception:
        app.state.total_errors += 1
        raise
    finally:
        app.state.last_latency_ms = (time.perf_counter() - start) * 1000


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(req: SupportRequest):
    """Input guard first; only if it clears do we retrieve, generate and apply the output guard."""
    flagged, _l1, _l2 = combined_check(req.question, app.state.llm)
    if flagged:
        return SupportResponse(answer=REFUSAL_FOR_INJECTION, refused=True, sources=[],
                               input_guard_flagged=True)
    result = rag_answer(req.question, app.state.index, app.state.cross, app.state.llm,
                        app.state.rag_prompt, BEST_RETRIEVER, SUPPORT_THRESHOLD)
    safe_answer = output_guard(result["answer"])
    return SupportResponse(answer=safe_answer, refused=result["refused"],
                           sources=result["context_doc_ids"], input_guard_flagged=False)