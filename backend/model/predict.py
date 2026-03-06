"""
backend/model/predict.py
------------------------
Inference utilities — load saved artifacts and run predictions.
The FastAPI app imports from this module exclusively.
"""

import pathlib
import json
import functools
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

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
def load_model() -> RandomForestClassifier:
    _check_artifacts()
    return joblib.load(MODEL_PATH)


@functools.lru_cache(maxsize=1)
def load_scaler() -> StandardScaler:
    _check_artifacts()
    return joblib.load(SCALER_PATH)


@functools.lru_cache(maxsize=1)
def load_meta() -> dict:
    _check_artifacts()
    return json.loads(META_PATH.read_text())


def _risk_label(prob_dropout: float) -> str:
    if prob_dropout < 0.35:
        return "LOW RISK"
    elif prob_dropout < 0.65:
        return "MEDIUM RISK"
    return "HIGH RISK"


def predict_single(feature_dict: dict) -> dict:
    """Run inference on a single student.

    Args:
        feature_dict: Original-column-name keyed dict of feature values.

    Returns:
        dict with prediction, probabilities, and risk_level.
    """
    meta   = load_meta()
    model  = load_model()
    scaler = load_scaler()

    df = pd.DataFrame([feature_dict])[meta["features"]]
    X_scaled = scaler.transform(df)

    probs = model.predict_proba(X_scaled)[0]
    # class order: [Dropout=0, Graduate=1]
    prob_dropout  = float(probs[0])
    prob_graduate = float(probs[1])
    prediction    = "Dropout" if prob_dropout >= 0.5 else "Graduate"

    return {
        "prediction":        prediction,
        "probability_dropout":  round(prob_dropout, 4),
        "probability_graduate": round(prob_graduate, 4),
        "risk_level":        _risk_label(prob_dropout),
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Run inference on a DataFrame.

    Args:
        df: Must contain all feature columns (original names).

    Returns:
        Input DataFrame with added prediction columns.
    """
    meta   = load_meta()
    model  = load_model()
    scaler = load_scaler()

    X_scaled = scaler.transform(df[meta["features"]])
    probs    = model.predict_proba(X_scaled)

    result = df.copy()
    result["Probability_Dropout"]  = probs[:, 0].round(4)
    result["Probability_Graduate"] = probs[:, 1].round(4)
    result["Prediction"]  = ["Dropout" if p >= 0.5 else "Graduate" for p in probs[:, 0]]
    result["Risk_Level"]  = [_risk_label(p) for p in probs[:, 0]]
    return result
