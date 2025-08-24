from __future__ import annotations
from dataclasses import dataclass
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

@dataclass
class TrainedModel:
    pipeline: Pipeline

    def save(self, path):
        joblib.dump(self.pipeline, path)

    @staticmethod
    def load(path) -> "TrainedModel":
        pipeline = joblib.load(path)
        return TrainedModel(pipeline)

    def predict_proba(self, X) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
