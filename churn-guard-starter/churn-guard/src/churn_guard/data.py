from __future__ import annotations
import pandas as pd

def load_raw(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def train_test_split_df(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=["churn", "customer_id"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    return X_train, X_test, y_train, y_test
