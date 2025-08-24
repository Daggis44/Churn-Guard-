from pathlib import Path

# Project root is the directory containing this file, two levels up
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DATA = DATA_DIR / "raw" / "sample_customers.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODELS_DIR / "model.joblib"
