#!/bin/sh
set -eu

python main.py
python -m scripts.build_features
python -m scripts.prepare_datasets
python -m scripts.train_models
python -m scripts.evaluate_models
python -m scripts.package_model

exec python -m uvicorn app:app --host 0.0.0.0 --port "${PORT:-8000}"