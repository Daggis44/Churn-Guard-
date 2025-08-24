install:
	pip install -r requirements.txt

format:
	black .

lint:
	flake8 .

test:
	pytest -q

train:
	python scripts/train.py

serve:
	uvicorn app.main:app --reload
