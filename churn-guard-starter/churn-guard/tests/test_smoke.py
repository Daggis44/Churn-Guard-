from __future__ import annotations
from pathlib import Path
import json
import pandas as pd

from churn_guard.paths import RAW_DATA, MODEL_PATH
from churn_guard.data import load_raw, train_test_split_df
from churn_guard.features import ensure_feature_order
from churn_guard.model import TrainedModel, build_pipeline

def test_training_and_save(tmp_path):
    df = load_raw(RAW_DATA)
    X_train, X_test, y_train, y_test = train_test_split_df(df, test_size=0.3, random_state=0)
    X_train = ensure_feature_order(X_train)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    model = TrainedModel(pipe)
    path = tmp_path / "model.joblib"
    model.save(path)
    assert path.exists()

def test_feature_order_columns():
    df = load_raw(RAW_DATA)
    X_train, *_ = train_test_split_df(df)
    Xo = ensure_feature_order(X_train)
    assert list(Xo.columns) == [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "contract_type",
        "has_internet",
        "num_services",
        "support_calls_last_month",
        "is_senior",
    ]
