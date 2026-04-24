"""
backend/model/predict.py
------------------------
Inference utilities — load saved artifacts and run predictions.
Computes engineered features on the fly from the raw 33-column input.
The FastAPI app imports from this module exclusively.
"""

import pathlib
import json
import functools
import numpy as np
import pandas as pd
import joblib

BACKEND_DIR  = pathlib.Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BACKEND_DIR / "model" / "artifacts"
MODEL_PATH   = ARTIFACT_DIR / "rf_model.pkl"
SCALER_PATH  = ARTIFACT_DIR / "scaler.pkl"
META_PATH    = ARTIFACT_DIR / "model_meta.json"


def _check_artifacts() -> None:
    for path in (MODEL_PATH, SCALER_PATH, META_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing artifact: {path}\n"
                "Run `python -m model.train` first to train and save the model."
            )


@functools.lru_cache(maxsize=1)
def load_model():
    _check_artifacts()
    return joblib.load(MODEL_PATH)


@functools.lru_cache(maxsize=1)
def load_scaler():
    _check_artifacts()
    return joblib.load(SCALER_PATH)


@functools.lru_cache(maxsize=1)
def load_meta() -> dict:
    _check_artifacts()
    return json.loads(META_PATH.read_text())


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 4 engineered features from the raw 33 columns.

    This mirrors the same function in train.py to ensure consistency.
    """
    df = df.copy()

    enrolled_s1 = df["Curricular units 1st sem (enrolled)"].replace(0, np.nan)
    enrolled_s2 = df["Curricular units 2nd sem (enrolled)"].replace(0, np.nan)

    df["approval_rate_sem1"] = (
        df["Curricular units 1st sem (approved)"] / enrolled_s1
    ).fillna(0.0)

    df["approval_rate_sem2"] = (
        df["Curricular units 2nd sem (approved)"] / enrolled_s2
    ).fillna(0.0)

    df["grade_change"] = (
        df["Curricular units 2nd sem (grade)"]
        - df["Curricular units 1st sem (grade)"]
    )

    df["total_approved"] = (
        df["Curricular units 1st sem (approved)"]
        + df["Curricular units 2nd sem (approved)"]
    )

    return df


def _risk_label(prob_dropout: float) -> str:
    if prob_dropout < 0.35:
        return "LOW RISK"
    elif prob_dropout < 0.65:
        return "MEDIUM RISK"
    return "HIGH RISK"


def predict_single(feature_dict: dict) -> dict:
    """Run inference on a single student.

    Args:
        feature_dict: Original-column-name keyed dict (33 raw features).

    Returns:
        dict with prediction, probabilities, and risk_level.
    """
    meta   = load_meta()
    model  = load_model()
    scaler = load_scaler()

    # Build DataFrame from raw features, then add engineered ones
    raw_features = meta.get("raw_features", meta["features"])
    df = pd.DataFrame([feature_dict])[raw_features]
    df = add_engineered_features(df)

    # Select all features in the correct order
    all_features = meta["features"]
    X_scaled = scaler.transform(df[all_features])

    probs = model.predict_proba(X_scaled)[0]
    # class order: [Dropout=0, Graduate=1]
    prob_dropout  = float(probs[0])
    prob_graduate = float(probs[1])
    prediction    = "Dropout" if prob_dropout >= 0.5 else "Graduate"

    return {
        "prediction":           prediction,
        "probability_dropout":  round(prob_dropout, 4),
        "probability_graduate": round(prob_graduate, 4),
        "risk_level":           _risk_label(prob_dropout),
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Run inference on a DataFrame.

    Args:
        df: Must contain all 33 raw feature columns (original names).

    Returns:
        Input DataFrame with added prediction columns.
    """
    meta   = load_meta()
    model  = load_model()
    scaler = load_scaler()

    # Add engineered features
    raw_features = meta.get("raw_features", meta["features"])
    df_eng = add_engineered_features(df[raw_features])

    all_features = meta["features"]
    X_scaled = scaler.transform(df_eng[all_features])
    probs    = model.predict_proba(X_scaled)

    result = df.copy()
    result["Probability_Dropout"]  = probs[:, 0].round(4)
    result["Probability_Graduate"] = probs[:, 1].round(4)
    result["Prediction"]  = ["Dropout" if p >= 0.5 else "Graduate" for p in probs[:, 0]]
    result["Risk_Level"]  = [_risk_label(p) for p in probs[:, 0]]
    return result
