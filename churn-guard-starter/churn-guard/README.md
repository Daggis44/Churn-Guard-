# ChurnGuard — Customer Churn Prediction (ML + API)

End‑to‑end, portfolio‑ready project: data → model → tests → CI → Docker → FastAPI API.

## What it does
- Trains a simple Logistic Regression to predict customer churn (0/1).
- Ships an HTTP API (FastAPI) for real‑time predictions.
- Includes tests and GitHub Actions CI.

## Quickstart
```bash
# 1) Create and activate a virtual environment (optional but recommended)
python -m venv .venv && source .venv/bin/activate  # on Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Train model (uses synthetic sample data in data/raw)
make train

# 4) Run tests
make test

# 5) Serve API
make serve  # then open http://127.0.0.1:8000/docs
```

## API example
`POST /predict` with JSON:
```json
{
  "tenure_months": 12,
  "monthly_charges": 69.9,
  "total_charges": 838.8,
  "contract_type": 1,
  "has_internet": 1,
  "num_services": 3,
  "support_calls_last_month": 2,
  "is_senior": 0
}
```

## Repo structure
```
churn-guard/
├─ README.md
├─ requirements.txt
├─ Makefile
├─ Dockerfile
├─ LICENSE
├─ .gitignore
├─ .pre-commit-config.yaml
├─ .github/workflows/ci.yml
├─ data/
│  └─ raw/sample_customers.csv
├─ models/
├─ app/
│  └─ main.py
├─ scripts/
│  └─ train.py
├─ src/churn_guard/
│  ├─ __init__.py
│  ├─ data.py
│  ├─ features.py
│  ├─ model.py
│  └─ paths.py
└─ tests/
   └─ test_smoke.py
```

## Push to GitHub
```bash
git init
git add .
git commit -m "feat: initial commit for ChurnGuard"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/churn-guard.git
git push -u origin main
```

## Notes
- Uses only lightweight, widely available libraries.
- Swap in a real dataset later (e.g., telecom or SaaS churn). Update `data/raw` and adjust features if needed.
"# Churn-Guard-" 
"# Churn-Guard-" 
