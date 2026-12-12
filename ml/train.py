"""
Model Training & Technique Comparison Pipeline for CIC-IDS2017 (HarpyAI).

Trains and compares multiple top tabular ML techniques on the 9-class
Attack_Category target using the pre-built stratified splits (zero leakage):
  1. XGBoost (Hist, Unweighted)
  2. XGBoost (Hist, Balanced Sample Weights)
  3. XGBoost (Hist, Sqrt-Dampened Weights + Tuned Depth)
  4. HistGradientBoostingClassifier (Balanced)
  5. RandomForestClassifier (Balanced Subsample)

Selects the best model by Validation Macro-F1, evaluates it once on the
held-out Test split, saves ONLY the winning model to model/best_model.joblib,
and writes full comparison metrics to model/training_results.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SPLITS_DIR = Path("data/processed/splits")
MODEL_DIR = Path("model")


def load_data():
    """Load unscaled splits (for tree models) and category targets."""
    X_train = pd.read_pickle(SPLITS_DIR / "X_train.pkl")
    X_val = pd.read_pickle(SPLITS_DIR / "X_val.pkl")
    X_test = pd.read_pickle(SPLITS_DIR / "X_test.pkl")

    npz = np.load(SPLITS_DIR / "scaled_splits.npz")
    y_train = npz["y_train_cat"]
    y_val = npz["y_val_cat"]
    y_test = npz["y_test_cat"]

    cat_enc = joblib.load(MODEL_DIR / "category_encoder.joblib")
    return X_train, X_val, X_test, y_train, y_val, y_test, cat_enc


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, benign_idx: int
) -> dict[str, float]:
    """Compute multi-class and binary (BENIGN vs ATTACK) metrics."""
    y_true_bin = (y_true != benign_idx).astype(np.int8)
    y_pred_bin = (y_pred != benign_idx).astype(np.int8)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "binary_attack_f1": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 6),
        "binary_attack_recall": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 6),
        "binary_attack_precision": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 6),
    }


def main() -> None:
    print("Loading unscaled splits and category targets...")
    X_train, X_val, X_test, y_train, y_val, y_test, cat_enc = load_data()
    class_names = list(cat_enc.classes_)
    benign_idx = int(cat_enc.transform(["BENIGN"])[0])
    num_classes = len(class_names)

    print(
        f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,} | "
        f"Classes ({num_classes}): {class_names}"
    )

    balanced_sw = compute_sample_weight("balanced", y_train)
    dampened_sw = np.sqrt(balanced_sw)

    candidates = []

    # 1. XGBoost (Hist, Unweighted)
    def run_xgb_unweighted():
        model = XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            early_stopping_rounds=20,
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        return model

    candidates.append(("XGBoost (Hist, Unweighted)", run_xgb_unweighted))

    # 2. XGBoost (Hist, Full Balanced Sample Weights)
    def run_xgb_balanced():
        model = XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            early_stopping_rounds=20,
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=42,
        )
        model.fit(
            X_train,
            y_train,
            sample_weight=balanced_sw,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return model

    candidates.append(("XGBoost (Hist, Balanced Weights)", run_xgb_balanced))

    # 3. XGBoost (Hist, Sqrt-Dampened Weights + Tuned Depth)
    def run_xgb_dampened():
        model = XGBClassifier(
            n_estimators=400,
            max_depth=10,
            min_child_weight=2,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            early_stopping_rounds=25,
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=42,
        )
        model.fit(
            X_train,
            y_train,
            sample_weight=dampened_sw,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return model

    candidates.append(("XGBoost (Hist, Sqrt-Dampened Weights + Tuned)", run_xgb_dampened))

    # 4. HistGradientBoostingClassifier (Balanced)
    def run_hgb_balanced():
        model = HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=10,
            learning_rate=0.1,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=42,
        )
        model.fit(X_train, y_train)
        return model

    candidates.append(("HistGradientBoosting (Balanced)", run_hgb_balanced))

    # 5. RandomForestClassifier (Balanced Subsample)
    def run_rf_balanced():
        model = RandomForestClassifier(
            n_estimators=150,
            max_depth=24,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X_train, y_train)
        return model

    candidates.append(("RandomForest (Balanced Subsample)", run_rf_balanced))

    results: list[dict] = []
    best_name = None
    best_model = None
    best_score = (-1.0, -1.0)  # (macro_f1, weighted_f1)

    for name, train_fn in candidates:
        print(f"\n--- Training: {name} ---")
        t0 = time.perf_counter()
        model = train_fn()
        train_sec = round(time.perf_counter() - t0, 2)

        y_val_pred = model.predict(X_val)
        val_metrics = compute_metrics(y_val, y_val_pred, benign_idx)
        val_metrics["train_seconds"] = train_sec
        val_metrics["technique"] = name
        results.append(val_metrics)

        print(
            f"Done in {train_sec}s | Val Macro-F1: {val_metrics['macro_f1']:.4f} | "
            f"Weighted-F1: {val_metrics['weighted_f1']:.4f} | "
            f"Acc: {val_metrics['accuracy']:.4f} | "
            f"Binary Attack F1: {val_metrics['binary_attack_f1']:.4f}"
        )

        score_tuple = (val_metrics["macro_f1"], val_metrics["weighted_f1"])
        if score_tuple > best_score:
            best_score = score_tuple
            best_name = name
            best_model = model

    # Evaluate ONLY the winning model once on held-out Test split
    print(f"\n=== Winner on Validation: {best_name} (Macro-F1={best_score[0]:.4f}) ===")
    y_test_pred = best_model.predict(X_test)
    test_metrics = compute_metrics(y_test, y_test_pred, benign_idx)
    test_report = classification_report(
        y_test, y_test_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    print("Test Set Metrics (Best Model):")
    print(
        f"  Macro-F1: {test_metrics['macro_f1']:.4f} | "
        f"Weighted-F1: {test_metrics['weighted_f1']:.4f} | "
        f"Accuracy: {test_metrics['accuracy']:.4f} | "
        f"Binary Attack F1: {test_metrics['binary_attack_f1']:.4f}"
    )
    print(classification_report(y_test, y_test_pred, target_names=class_names, digits=4, zero_division=0))

    # Keep ONLY the best model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(best_model, best_model_path)

    summary = {
        "target": "Attack_Category (9 classes)",
        "selection_metric": "val_macro_f1",
        "best_technique": best_name,
        "best_model_path": str(best_model_path),
        "validation_comparison": sorted(
            results, key=lambda r: (r["macro_f1"], r["weighted_f1"]), reverse=True
        ),
        "test_metrics_best_model": test_metrics,
        "test_per_class_report": test_report,
    }
    with open(MODEL_DIR / "training_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved best model to {best_model_path} and results to model/training_results.json.")


if __name__ == "__main__":
    main()
