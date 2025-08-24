from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
from churn_guard.paths import MODEL_PATH
from churn_guard.features import ensure_feature_order
from churn_guard.model import TrainedModel

app = FastAPI(title="ChurnGuard API", version="0.1.0")

class Features(BaseModel):
    tenure_months: float = Field(..., ge=0)
    monthly_charges: float = Field(..., ge=0)
    total_charges: float = Field(..., ge=0)
    contract_type: int = Field(..., ge=0, le=2)
    has_internet: int = Field(..., ge=0, le=1)
    num_services: int = Field(..., ge=0)
    support_calls_last_month: int = Field(..., ge=0)
    is_senior: int = Field(..., ge=0, le=1)

@app.on_event("startup")
def load_model():
    global model
    model = TrainedModel.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok", "model_found": MODEL_PATH.exists()}

@app.post("/predict")
def predict(features: Features):
    df = pd.DataFrame([features.dict()])
    df = ensure_feature_order(df)
    proba = model.predict_proba(df)[0]
    return {"churn_probability": float(proba)}
