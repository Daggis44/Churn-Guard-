from __future__ import annotations
from pathlib import Path
from sklearn.metrics import roc_auc_score
from churn_guard.paths import RAW_DATA, MODEL_PATH
from churn_guard.data import load_raw, train_test_split_df
from churn_guard.features import ensure_feature_order
from churn_guard.model import TrainedModel, build_pipeline

def main():
    df = load_raw(RAW_DATA)
    X_train, X_test, y_train, y_test = train_test_split_df(df, test_size=0.25, random_state=42)
    X_train = ensure_feature_order(X_train)
    X_test = ensure_feature_order(X_test)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"Test ROC AUC: {auc:.3f}")

    model = TrainedModel(pipe)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    main()
