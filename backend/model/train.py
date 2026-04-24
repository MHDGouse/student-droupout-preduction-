"""
backend/model/train.py
----------------------
Improved training pipeline for Student Dropout Prediction.

Improvements over the original:
  1. Data cleaning from notebook (category merging, Application order imputation)
  2. Feature engineering (approval rates, grade change, total approved)
  3. Hyperparameter tuning via RandomizedSearchCV
  4. Multi-model comparison (RF, GradientBoosting, XGBoost if available)
  5. Saves precision/recall/F1, feature importances in metadata

Run from the backend/ directory:
    python -m model.train
"""

import pathlib
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from scipy.stats import mode
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    RandomizedSearchCV,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Paths ─────────────────────────────────────────────────────────────────────
BACKEND_DIR  = pathlib.Path(__file__).resolve().parent.parent
ROOT_DIR     = BACKEND_DIR.parent
DATA_PATH    = ROOT_DIR / "data" / "students_df_cleaned.csv"
ARTIFACT_DIR = BACKEND_DIR / "model" / "artifacts"
MODEL_PATH   = ARTIFACT_DIR / "rf_model.pkl"
SCALER_PATH  = ARTIFACT_DIR / "scaler.pkl"
META_PATH    = ARTIFACT_DIR / "model_meta.json"

# ── Original 33 feature columns (raw input from the CSV / API) ────────────────
RAW_FEATURES = [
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

# ── Engineered feature names ──────────────────────────────────────────────────
ENGINEERED_FEATURES = [
    "approval_rate_sem1",
    "approval_rate_sem2",
    "grade_change",
    "total_approved",
]

TARGET = "Target"

# ── Categorical columns for category merging ──────────────────────────────────
CATEGORICAL_COLS = [
    "Marital status", "Application mode", "Application order", "Course",
    "Daytime/evening attendance", "Previous qualification",
    "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
    "Displaced", "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add computed features from the raw 33 columns."""
    df = df.copy()

    # Approval rate: approved / enrolled (avoid division by zero)
    enrolled_s1 = df["Curricular units 1st sem (enrolled)"].replace(0, np.nan)
    enrolled_s2 = df["Curricular units 2nd sem (enrolled)"].replace(0, np.nan)

    df["approval_rate_sem1"] = (
        df["Curricular units 1st sem (approved)"] / enrolled_s1
    ).fillna(0.0)

    df["approval_rate_sem2"] = (
        df["Curricular units 2nd sem (approved)"] / enrolled_s2
    ).fillna(0.0)

    # Grade change: how much did grades improve/decline between semesters
    df["grade_change"] = (
        df["Curricular units 2nd sem (grade)"]
        - df["Curricular units 1st sem (grade)"]
    )

    # Total units approved across both semesters
    df["total_approved"] = (
        df["Curricular units 1st sem (approved)"]
        + df["Curricular units 2nd sem (approved)"]
    )

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply data cleaning from the notebook (category merging, imputation)."""
    df = df.copy()

    # ── Impute Application order value 0 with mode ────────────────────────────
    if (df["Application order"] == 0).any():
        mode_val = mode(df["Application order"][df["Application order"] != 0],
                        keepdims=True).mode[0]
        df["Application order"] = df["Application order"].replace(0, mode_val)
        print(f"   Imputed Application order 0 → mode({mode_val})")

    # ── Rename Nacionality → Nationality if present ───────────────────────────
    if "Nacionality" in df.columns:
        df = df.rename(columns={"Nacionality": "Nationality"})

    # ── Merge low-frequency categories ────────────────────────────────────────
    min_freq = 150
    combined_count = 0
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        if df[col].nunique() <= 2:
            continue
        counts = df[col].value_counts()
        low_freq = counts[counts < min_freq].index.tolist()
        if len(low_freq) >= 2:
            df[col] = df[col].apply(lambda x, lf=low_freq: -1 if x in lf else x)
            combined_count += 1
            pct = (df[col] == -1).sum() / len(df) * 100
            print(f"   {col}: merged {len(low_freq)} rare categories → -1 ({pct:.1f}%)")

    if combined_count:
        print(f"   Total columns with category merging: {combined_count}")

    return df


def load_and_clean(path: pathlib.Path) -> pd.DataFrame:
    """Load CSV, filter Enrolled, clean, and engineer features."""
    df = pd.read_csv(path)

    # Keep only Dropout (0) and Graduate (1)
    df = df[df[TARGET] != 2].copy()

    # Apply notebook cleaning
    df = clean_data(df)

    # Add engineered features
    df = add_engineered_features(df)

    return df


def _try_xgboost():
    """Try to import XGBoost; return the classifier class or None."""
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except ImportError:
        return None


def train() -> dict:
    """Train, evaluate, compare models, and save the best one.

    Returns:
        dict with full metadata including metrics and feature importances.
    """
    print("📂 Loading dataset …")
    df = load_and_clean(DATA_PATH)

    all_features = RAW_FEATURES + ENGINEERED_FEATURES
    X = df[all_features]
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

    # ════════════════════════════════════════════════════════════════════════════
    # MODEL COMPARISON
    # ════════════════════════════════════════════════════════════════════════════
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {}

    # ── 1. Random Forest with hyperparameter tuning ───────────────────────────
    print("\n🌲 Training Random Forest (with hyperparameter search) …")
    rf_param_grid = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        rf_param_grid,
        n_iter=20,
        cv=cv,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    rf_cv_scores = cross_val_score(rf_best, X_res, y_res, cv=cv, scoring="accuracy")
    rf_test_acc = accuracy_score(y_test, rf_best.predict(X_test))
    candidates["RandomForest"] = {
        "model": rf_best,
        "cv_mean": rf_cv_scores.mean(),
        "cv_std": rf_cv_scores.std(),
        "test_acc": rf_test_acc,
        "params": rf_search.best_params_,
    }
    print(f"   Best RF params: {rf_search.best_params_}")
    print(f"   RF CV: {rf_cv_scores.mean():.4f} ± {rf_cv_scores.std():.4f} | Test: {rf_test_acc:.4f}")

    # ── 2. Gradient Boosting ──────────────────────────────────────────────────
    print("\n🚀 Training Gradient Boosting …")
    gb_param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.8, 0.9, 1.0],
    }
    gb_search = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=42),
        gb_param_grid,
        n_iter=15,
        cv=cv,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    gb_search.fit(X_train, y_train)
    gb_best = gb_search.best_estimator_
    gb_cv_scores = cross_val_score(gb_best, X_res, y_res, cv=cv, scoring="accuracy")
    gb_test_acc = accuracy_score(y_test, gb_best.predict(X_test))
    candidates["GradientBoosting"] = {
        "model": gb_best,
        "cv_mean": gb_cv_scores.mean(),
        "cv_std": gb_cv_scores.std(),
        "test_acc": gb_test_acc,
        "params": gb_search.best_params_,
    }
    print(f"   Best GB params: {gb_search.best_params_}")
    print(f"   GB CV: {gb_cv_scores.mean():.4f} ± {gb_cv_scores.std():.4f} | Test: {gb_test_acc:.4f}")

    # ── 3. XGBoost (optional) ─────────────────────────────────────────────────
    XGBClassifier = _try_xgboost()
    if XGBClassifier:
        print("\n⚡ Training XGBoost …")
        xgb_param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0],
        }
        xgb_search = RandomizedSearchCV(
            XGBClassifier(random_state=42, eval_metric="logloss", verbosity=0),
            xgb_param_grid,
            n_iter=15,
            cv=cv,
            scoring="accuracy",
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )
        xgb_search.fit(X_train, y_train)
        xgb_best = xgb_search.best_estimator_
        xgb_cv_scores = cross_val_score(xgb_best, X_res, y_res, cv=cv, scoring="accuracy")
        xgb_test_acc = accuracy_score(y_test, xgb_best.predict(X_test))
        candidates["XGBoost"] = {
            "model": xgb_best,
            "cv_mean": xgb_cv_scores.mean(),
            "cv_std": xgb_cv_scores.std(),
            "test_acc": xgb_test_acc,
            "params": xgb_search.best_params_,
        }
        print(f"   Best XGB params: {xgb_search.best_params_}")
        print(f"   XGB CV: {xgb_cv_scores.mean():.4f} ± {xgb_cv_scores.std():.4f} | Test: {xgb_test_acc:.4f}")
    else:
        print("\n⚠️  XGBoost not installed — skipping.")

    # ════════════════════════════════════════════════════════════════════════════
    # SELECT BEST MODEL
    # ════════════════════════════════════════════════════════════════════════════
    best_name = max(candidates, key=lambda k: candidates[k]["cv_mean"])
    best_info = candidates[best_name]
    best_model = best_info["model"]

    print(f"\n{'=' * 60}")
    print(f"🏆 BEST MODEL: {best_name}")
    print(f"{'=' * 60}")

    # ── Full evaluation on the best model ─────────────────────────────────────
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted"
    )

    print(f"Hold-out Accuracy  : {accuracy:.4f}")
    print(f"5-Fold CV Accuracy : {best_info['cv_mean']:.4f} ± {best_info['cv_std']:.4f}")
    print(f"Precision          : {precision:.4f}")
    print(f"Recall             : {recall:.4f}")
    print(f"F1 (weighted)      : {f1:.4f}")
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred, target_names=["Dropout", "Graduate"])
    print(report)

    # ── Feature importances ───────────────────────────────────────────────────
    importances = best_model.feature_importances_
    imp_df = pd.DataFrame({
        "feature": all_features,
        "importance": importances,
    }).sort_values("importance", ascending=False)
    print("\nTop 15 Feature Importances:")
    for _, row in imp_df.head(15).iterrows():
        bar = "█" * int(row["importance"] * 100)
        print(f"  {row['feature']:50s} {row['importance']:.4f}  {bar}")

    # ── Comparison table ──────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("MODEL COMPARISON")
    print(f"{'Model':<22} {'CV Mean':>9} {'CV Std':>9} {'Test Acc':>9}")
    print("-" * 60)
    for name, info in candidates.items():
        marker = " 🏆" if name == best_name else ""
        print(f"{name:<22} {info['cv_mean']:>9.4f} {info['cv_std']:>9.4f} {info['test_acc']:>9.4f}{marker}")
    print(f"{'=' * 60}")

    # ── Save artifacts ────────────────────────────────────────────────────────
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    # Build feature importances dict (sorted)
    feature_importances = {
        row["feature"]: round(float(row["importance"]), 4)
        for _, row in imp_df.iterrows()
    }

    # Build comparison dict
    comparison = {}
    for name, info in candidates.items():
        comparison[name] = {
            "cv_mean": round(float(info["cv_mean"]), 4),
            "cv_std": round(float(info["cv_std"]), 4),
            "test_accuracy": round(float(info["test_acc"]), 4),
            "params": {k: (v if v is not None else "None") for k, v in info["params"].items()},
        }

    meta = {
        "model_type": type(best_model).__name__,
        "best_model_name": best_name,
        "n_estimators": getattr(best_model, "n_estimators", None),
        "features": all_features,
        "raw_features": RAW_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "target_classes": {"0": "Dropout", "1": "Graduate"},
        "hold_out_accuracy": round(accuracy, 4),
        "cv_accuracy_mean": round(float(best_info["cv_mean"]), 4),
        "cv_accuracy_std": round(float(best_info["cv_std"]), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "smote_applied": True,
        "n_training_samples": int(len(X_res)),
        "feature_importances": feature_importances,
        "model_comparison": comparison,
        "best_params": {k: (v if v is not None else "None") for k, v in best_info["params"].items()},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    print(f"\n✅ Model   → {MODEL_PATH}")
    print(f"✅ Scaler  → {SCALER_PATH}")
    print(f"✅ Metadata→ {META_PATH}")

    return meta


if __name__ == "__main__":
    train()
