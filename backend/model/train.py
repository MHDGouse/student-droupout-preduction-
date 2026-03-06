"""
backend/model/train.py
----------------------
Trains a Random Forest classifier on the real student dropout dataset.

Steps:
  1. Load & clean the dataset (mirrors student_predictions.py logic)
  2. Encode the Target column (Dropout=0, Graduate=1)
  3. Apply SMOTE to handle class imbalance
  4. Train a Random Forest with 5-fold cross-validation
  5. Save the model and scaler to backend/model/artifacts/

Run from the backend/ directory:
    python -m model.train
"""

import pathlib
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

# ── Paths ─────────────────────────────────────────────────────────────────────
BACKEND_DIR  = pathlib.Path(__file__).resolve().parent.parent
ROOT_DIR     = BACKEND_DIR.parent
DATA_PATH    = ROOT_DIR / "data" / "students_df_cleaned.csv"
ARTIFACT_DIR = BACKEND_DIR / "model" / "artifacts"
MODEL_PATH   = ARTIFACT_DIR / "rf_model.pkl"
SCALER_PATH  = ARTIFACT_DIR / "scaler.pkl"
META_PATH    = ARTIFACT_DIR / "model_meta.json"

# ── Feature columns (kept after EDA in student_predictions.py) ────────────────
FEATURES = [
    "Marital status", "Application mode", "Application order", "Course",
    "Daytime/evening attendance", "Previous qualification",
    "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
    "Displaced", "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender", "Scholarship holder",
    "Age at enrollment", "International",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate", "Inflation rate", "GDP",
]
TARGET = "Target"


def load_and_clean(path: pathlib.Path) -> pd.DataFrame:
    """Load CSV and clean data (mirrors student_predictions.py logic)."""
    df = pd.read_csv(path)

    # Encode Target: keep only Dropout (0) and Graduate (1) — drop Enrolled (2)
    # The cleaned CSV already has Target as 0/1/2
    df = df[df[TARGET] != 2].copy()
    return df


def train() -> dict:
    """Train, evaluate and save the Random Forest model.

    Returns:
        dict with accuracy, cv_mean, cv_std
    """
    print("📂 Loading dataset …")
    df = load_and_clean(DATA_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    print(f"   Shape: {X.shape} | Classes: {dict(y.value_counts())}")

    # ── Scale features ────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── SMOTE for class imbalance ─────────────────────────────────────────────
    print("⚖️  Applying SMOTE …")
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_scaled, y)
    print(f"   After SMOTE: {dict(zip(*np.unique(y_res, return_counts=True)))}")

    # ── Train / test split ────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
    )

    # ── Random Forest ─────────────────────────────────────────────────────────
    print("🌲 Training Random Forest …")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # ── Evaluation ────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_res, y_res, cv=cv, scoring="accuracy")

    print("\n" + "=" * 52)
    print(f"Hold-out Accuracy  : {accuracy:.4f}")
    print(f"5-Fold CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Dropout", "Graduate"]))
    print("=" * 52)

    # ── Save artifacts ────────────────────────────────────────────────────────
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    import json
    meta = {
        "model_type": "RandomForestClassifier",
        "n_estimators": 200,
        "features": FEATURES,
        "target_classes": {0: "Dropout", 1: "Graduate"},
        "hold_out_accuracy": round(accuracy, 4),
        "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cv_accuracy_std": round(float(cv_scores.std()), 4),
        "smote_applied": True,
        "n_training_samples": int(len(X_res)),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    print(f"\n✅ Model   → {MODEL_PATH}")
    print(f"✅ Scaler  → {SCALER_PATH}")
    print(f"✅ Metadata→ {META_PATH}")

    return meta


if __name__ == "__main__":
    train()
