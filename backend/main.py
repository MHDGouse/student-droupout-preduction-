"""
backend/main.py
---------------
FastAPI application — Student Dropout Prediction API.

Run from backend/ directory:
   
 uvicorn main:app --reload --port 8000
Interactive docs:
    http://localhost:8000/docs      ← Swagger UI
    http://localhost:8000/redoc     ← ReDoc
"""

import io
import csv
import json
import pathlib
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from schemas import (
    StudentFeatures, PredictionResponse, HealthResponse, ModelInfoResponse,
    FeatureImportancesResponse, FeatureImportanceItem,
)
from model.predict import predict_single, predict_batch, load_meta, load_model, load_scaler

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Student Dropout Prediction API",
    description=(
        "Predicts whether a student is at risk of dropping out using a "
        "Random Forest model trained with SMOTE on real higher-education data."
    ),
    version="1.0.0",
    contact={
        "name": "Student Dropout Prediction Project",
    },
    license_info={"name": "MIT"},
)

# Allow all origins in development (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup event: pre-load model ─────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    """Pre-load all artifacts on startup so first request is fast."""
    try:
        load_model()
        load_scaler()
        load_meta()
        print("✅ Model artifacts loaded successfully.")
    except FileNotFoundError as e:
        print(f"⚠️  {e}")


# ══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════════════════════

# ── GET /health ───────────────────────────────────────────────────────────────
@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
async def health_check():
    """Returns 200 OK when the service is running."""
    return {"status": "ok", "message": "Student Dropout Prediction API is running."}


# ── GET /model/info ───────────────────────────────────────────────────────────
@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    summary="Get model metadata",
    tags=["Model"],
)
async def model_info():
    """Returns model type, training accuracy, feature list, and class encodings."""
    try:
        meta = load_meta()
        return meta
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )


# ── GET /model/importances ────────────────────────────────────────────────────
@app.get(
    "/model/importances",
    response_model=FeatureImportancesResponse,
    summary="Get feature importances",
    tags=["Model"],
)
async def feature_importances():
    """Returns feature importances from the trained model, sorted by importance."""
    try:
        meta = load_meta()
        importances_dict = meta.get("feature_importances", {})
        if not importances_dict:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Feature importances not available. Retrain the model.",
            )
        items = [
            FeatureImportanceItem(feature=f, importance=v)
            for f, v in importances_dict.items()
        ]
        return FeatureImportancesResponse(
            model_type=meta.get("model_type", "Unknown"),
            importances=items,
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )


# ── POST /predict ─────────────────────────────────────────────────────────────
@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Single student prediction",
    tags=["Prediction"],
    status_code=status.HTTP_200_OK,
)
async def predict(student: StudentFeatures):
    """
    Predict student dropout risk from a JSON body.

    Returns:
    - **prediction**: `Dropout` or `Graduate`
    - **probability_dropout**: probability of dropout (0–1)
    - **probability_graduate**: probability of graduation (0–1)
    - **risk_level**: `LOW RISK` / `MEDIUM RISK` / `HIGH RISK`
    """
    try:
        result = predict_single(student.to_feature_dict())
        return result
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Prediction error: {e}",
        )


# ── POST /predict/batch ───────────────────────────────────────────────────────
@app.post(
    "/predict/batch",
    summary="Batch prediction via CSV upload",
    tags=["Prediction"],
)
async def predict_batch_endpoint(
    file: Annotated[UploadFile, File(description="CSV file with student records")]
):
    """
    Upload a CSV file containing multiple student records.
    The CSV must include all 33 feature columns (original CSV column names).

    Returns a downloadable CSV with added prediction columns:
    `Prediction`, `Probability_Dropout`, `Probability_Graduate`, `Risk_Level`
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv files are accepted.",
        )

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not parse CSV: {e}",
        )

    try:
        meta = load_meta()
        # Validate against raw_features only — engineered columns are computed internally
        required_cols = meta.get("raw_features", meta["features"])
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Missing columns: {sorted(missing)}",
            )

        df_out = predict_batch(df)
    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

    # Return results as a downloadable CSV
    output = io.StringIO()
    df_out.to_csv(output, index=False)
    output.seek(0)

    return StreamingResponse(
        io.BytesIO(output.getvalue().encode()),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=dropout_predictions.csv"},
    )
