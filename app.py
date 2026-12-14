
"""FastAPI application for bad-debt prediction."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.predictor import BadDebtPredictor


ROOT_DIR = Path(__file__).resolve().parent

MODEL_BUNDLE = Path(
    os.getenv(
        "MODEL_BUNDLE_PATH",
        str(
            ROOT_DIR
            / "models/production/bad_debt_model_bundle.joblib"
        ),
    )
)

CUSTOMER_LOOKUP = Path(
    os.getenv(
        "CUSTOMER_LOOKUP_PATH",
        str(
            ROOT_DIR
            / "data/processed/features/"
            "V6_Combined_customer_lookup.parquet"
        ),
    )
)

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Bad Debt Prediction API",
    description="Customer-level bad-debt risk prediction.",
    version="1.0.0",
)

predictor: BadDebtPredictor | None = None


class PredictionResponse(BaseModel):
    customer_id: str
    bad_debt_probability: float
    risk_flag: str
    recommended_action: str


@app.on_event("startup")
def load_model() -> None:
    """Load the production model when the application starts."""

    global predictor

    predictor = BadDebtPredictor(MODEL_BUNDLE)

    if not CUSTOMER_LOOKUP.exists():
        raise FileNotFoundError(
            f"Customer lookup dataset not found: {CUSTOMER_LOOKUP}"
        )

    logger.info("Prediction application initialized.")


def normalize_customer_id(value: object) -> str:
    """Normalize customer identifiers consistently."""

    if pd.isna(value):
        return ""

    customer_id = str(value).strip()

    if re.fullmatch(r"\d+\.0+", customer_id):
        customer_id = customer_id.split(".")[0]

    return customer_id


@app.get("/")
def home() -> dict:
    """Application information."""

    return {
        "application": "Bad Debt Prediction API",
        "status": "running",
        "documentation": "/docs",
    }


@app.get("/health")
def health() -> dict:
    """Health check."""

    return {
        "status": "healthy",
        "model_loaded": predictor is not None,
    }


@app.get(
    "/predict/{customer_id}",
    response_model=PredictionResponse,
)
def predict_customer(customer_id: str) -> PredictionResponse:
    """Predict bad-debt risk for a customer ID."""

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not initialized.",
        )

    try:
        lookup_data = pd.read_parquet(CUSTOMER_LOOKUP)

        normalized_ids = lookup_data["Customer"].map(
            normalize_customer_id
        )

        requested_id = normalize_customer_id(customer_id)

        matching_rows = lookup_data.loc[
            normalized_ids == requested_id
        ]

        if matching_rows.empty:
            raise HTTPException(
                status_code=404,
                detail=f"Customer ID '{customer_id}' not found.",
            )

        if len(matching_rows) > 1:
            raise HTTPException(
                status_code=409,
                detail="Multiple records found for this customer ID.",
            )

        features = matching_rows.loc[
            :,
            predictor.feature_columns,
        ].copy()

        result = predictor.predict(features).iloc[0]

        return PredictionResponse(
            customer_id=requested_id,
            bad_debt_probability=float(
                result["Bad_Debt_Probability"]
            ),
            risk_flag=str(result["Risk_Flag"]),
            recommended_action=str(
                result["Recommended_Action"]
            ),
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Prediction failed for customer ID %s",
            customer_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check application logs.",
        )
