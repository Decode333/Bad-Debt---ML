# Bad Debt Prediction

A machine learning project for predicting customer bad-debt risk. The project processes customer bureau data, creates multiple feature dataset versions, trains and compares models, evaluates the selected model, packages it for production, and exposes prediction through a CLI and FastAPI application.

## Features

- Raw Excel data loading and merging
- Customer duplicate removal
- Six configurable feature dataset versions
- Stratified train, validation, and test splitting
- Numerical and categorical preprocessing
- CatBoost, XGBoost, LightGBM, and additional model training
- MLflow experiment tracking
- Validation metrics, test metrics, and SHAP explainability
- Production model packaging
- Customer-level prediction API
- CSV batch prediction

## Project Structure

```text
.
├── app.py                       # FastAPI prediction application
├── main.py                      # Initial data-loading pipeline
├── config/
│   ├── config.yaml              # Data, training, and MLflow settings
│   ├── features.yaml            # Feature groups and dataset versions
│   ├── models.yaml              # Model and evaluation configuration
│   └── logging.yaml             # Logging configuration
├── scripts/
│   ├── build_features.py        # Build feature dataset versions
│   ├── prepare_datasets.py      # Split and preprocess datasets
│   ├── train_models.py          # Train and compare models
│   ├── evaluate_models.py       # Evaluate and explain the final model
│   ├── package_model.py         # Create the production model bundle
│   └── predict_customer.py      # Generate predictions from CSV
├── src/
│   ├── data/                    # Loading, merging, and analysis
│   ├── features/                # Feature engineering
│   ├── preprocessing/           # Dataset splitting and preprocessing
│   ├── models/                  # Training, evaluation, and prediction
│   └── utils/                   # Configuration, paths, and logging
├── data/processed/              # Processed datasets and splits
├── models/production/           # Packaged production model
├── artifacts/reports/           # Metrics and generated reports
├── artifacts/evaluation/        # Evaluation outputs
├── mlflow.db                    # MLflow SQLite tracking database
└── requirements.txt
```

## Requirements

- Python 3.10 or newer
- pandas
- NumPy
- openpyxl
- scikit-learn
- SciPy
- XGBoost
- LightGBM
- CatBoost
- SHAP
- MLflow
- FastAPI
- Uvicorn

## Installation

Create and activate a virtual environment.

### Windows

```powershell
python -m venv .badDbt
.badDbt\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux or macOS

```bash
python -m venv .badDbt
source .badDbt/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Data Configuration

Configure source files and merge settings in `config/config.yaml`:

```yaml
data:
  files:
    Data: "src/resources/data/raw/Data.xlsm"
    Additional_Info: "src/resources/data/raw/Additional_Info.xlsx"

  merge:
    key: "Customer"
    how: "inner"

  duplicate_handling:
    keep: "first"
```

Both source datasets must contain the configured merge key. Customer records are deduplicated after merging.

Feature dataset versions are configured in `config/features.yaml`:

- `V1_All_Features`
- `V2_Risk_Default`
- `V3_Score_Accounts`
- `V4_Enquiry_Payment`
- `V5_Customer_Profile`
- `V6_Combined`

## Pipeline

Run every stage from the project root.

### 1. Merge and clean source data

```bash
python main.py
```

Outputs:

```text
data/processed/merged_data.parquet
artifacts/reports/missing_values_summary.csv
```

### 2. Build feature dataset versions

```bash
python -m scripts.build_features
```

Outputs:

```text
data/processed/features/*.parquet
data/processed/features/V6_Combined_customer_lookup.parquet
data/processed/features/dataset_summary.csv
```

### 3. Split and preprocess datasets

```bash
python -m scripts.prepare_datasets
```

This creates train, validation, and test datasets under:

```text
data/processed/splits/<dataset-version>/
```

### 4. Train models

```bash
python -m scripts.train_models
```

Outputs:

```text
artifacts/reports/model_comparison.csv
artifacts/reports/best_models_summary.csv
models/<dataset-version>/best_model.joblib
```

MLflow experiments are tracked in `mlflow.db`.

### 5. Evaluate the selected model

```bash
python -m scripts.evaluate_models
```

This creates validation reports, test metrics, SHAP outputs, comparisons, and plots under `artifacts/`.

### 6. Package the production model

```bash
python -m scripts.package_model
```

Production artifacts:

```text
models/production/bad_debt_model_bundle.joblib
models/production/prediction_input_template.csv
artifacts/reports/model_metadata.json
```

The production bundle is based on the `V6_Combined` dataset and CatBoost model.

## Customer Prediction API

### Start the API

```bash
python -m uvicorn app:app --reload
```

Open:

- API information: <http://127.0.0.1:8000/>
- Health check: <http://127.0.0.1:8000/health>
- Swagger documentation: <http://127.0.0.1:8000/docs>

### Predict by customer ID

```text
GET /predict/{customer_id}
```

Example:

```bash
curl http://127.0.0.1:8000/predict/2986012754
```

Example response:

```json
{
  "customer_id": "2986012754",
  "bad_debt_probability": 0.42,
  "risk_flag": "Lower Risk",
  "recommended_action": "Continue Standard Assessment"
}
```

The customer lookup is read from:

```text
data/processed/features/V6_Combined_customer_lookup.parquet
```

The lookup and model paths can be changed with environment variables.

### Linux or macOS

```bash
export MODEL_BUNDLE_PATH=/absolute/path/to/bad_debt_model_bundle.joblib
export CUSTOMER_LOOKUP_PATH=/absolute/path/to/V6_Combined_customer_lookup.parquet
```

### Windows

```powershell
$env:MODEL_BUNDLE_PATH="C:\path\to\bad_debt_model_bundle.joblib"
$env:CUSTOMER_LOOKUP_PATH="C:\path\to\V6_Combined_customer_lookup.parquet"
```

## Batch Prediction from CSV

Fill in the generated prediction template:

```text
models/production/prediction_input_template.csv
```

Then run:

```bash
python -m scripts.predict_customer \
  --input models/production/prediction_input_template.csv \
  --output artifacts/reports/customer_predictions.csv
```

Optional custom bundle:

```bash
python -m scripts.predict_customer \
  --input models/production/prediction_input_template.csv \
  --output artifacts/reports/customer_predictions.csv \
  --bundle models/production/bad_debt_model_bundle.joblib
```

The input CSV must contain all feature columns required by the model bundle. Unrelated columns are ignored.

## Prediction Threshold

The production bundle uses a default probability threshold of `0.50`:

- Probability greater than or equal to `0.50`: `High Risk`
- Probability below `0.50`: `Lower Risk`

High-risk predictions recommend:

```text
Manual Credit Review
```

Lower-risk predictions recommend:

```text
Continue Standard Assessment
```

## MLflow Monitoring

MLflow is configured in `config/config.yaml`:

```yaml
mlflow:
  experiment_name: "Bad_Debt_Customer_Prediction"
  tracking_uri: "sqlite:///mlflow.db"
  registry_model_name: "BadDebtPrediction"
```

Start the local MLflow UI:

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://127.0.0.1:5000>.

## Troubleshooting

### Missing input file

Verify the paths in `config/config.yaml`:

```text
src/resources/data/raw/Data.xlsm
src/resources/data/raw/Additional_Info.xlsx
```

### Missing merge key

Both source datasets must contain the configured merge key, normally `Customer`.

### Missing model bundle

Package the model:

```bash
python -m scripts.package_model
```

### Missing customer lookup

Run feature engineering:

```bash
python -m scripts.build_features
```

### Parquet mixed-type conversion error

A column may contain both numbers and strings. Normalize mixed object columns or convert the affected source values to a consistent type before calling `to_parquet()`.

### Customer ID not found

Verify the ID exists in:

```text
data/processed/features/V6_Combined_customer_lookup.parquet
```

The API normalizes integer values and values ending in `.0`, but the lookup must contain exactly one matching customer record.

## Development Notes

- Run commands from the project root.
- Configuration files control paths and feature selection where possible.
- Numerical missing values are preserved when supported.
- Categorical missing values are represented with `__MISSING__`.
- Duplicate customer IDs are rejected when building the prediction lookup.
- FastAPI startup requires both the model bundle and the V6 customer lookup.