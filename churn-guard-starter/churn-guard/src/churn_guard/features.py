from __future__ import annotations
import pandas as pd

FEATURE_ORDER = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract_type",
    "has_internet",
    "num_services",
    "support_calls_last_month",
    "is_senior",
]

def ensure_feature_order(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURE_ORDER].copy()
