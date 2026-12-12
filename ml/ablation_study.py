"""
Feature Ablation Study for HarpyAI (CIC-IDS2017) based on SHAP findings.

Trains four multiclass XGBoost variants using identical train/validation splits,
random seed (42), and baseline hyperparameters from ml/train.py, without modifying
or overwriting any existing baseline models, datasets, or preprocessing artifacts.
Does NOT touch X_test.

Variants:
  1. baseline_all_69      : All 69 features
  2. no_dest_port         : Remove Destination Port (68 features)
  3. no_init_win          : Remove Init_Win_bytes_forward & Init_Win_bytes_backward (67 features)
  4. no_all_5_suspect     : Remove all 5 suspect features (64 features)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from xgboost import XGBClassifier

SPLITS_DIR = Path("data/processed/splits")
MODEL_DIR = Path("model")
ABLATION_MODEL_DIR = MODEL_DIR / "ablation"
ABLATION_OUT_DIR = Path("data/processed/ablation_study")

SUSPECT_FIVE = [
    "Destination Port",
    "Init_Win_bytes_backward",
    "Init_Win_bytes_forward",
    "min_seg_size_forward",
    "Fwd Header Length",
]


def load_train_val_data():
    """Load training and validation splits only (X_test is never touched)."""
    feature_cols = joblib.load(MODEL_DIR / "feature_columns.joblib")
    cat_enc = joblib.load(MODEL_DIR / "category_encoder.joblib")

    X_train = pd.read_pickle(SPLITS_DIR / "X_train.pkl")[feature_cols]
    X_val = pd.read_pickle(SPLITS_DIR / "X_val.pkl")[feature_cols]

    npz = np.load(SPLITS_DIR / "scaled_splits.npz")
    y_train = npz["y_train_cat"]
    y_val = npz["y_val_cat"]

    return X_train, X_val, y_train, y_val, feature_cols, cat_enc


def measure_single_latency_ms(model: XGBClassifier, X_val_sub: pd.DataFrame, runs: int = 100) -> dict:
    """Measure single-sample prediction latency in milliseconds."""
    rows = [X_val_sub.iloc[[i]] for i in range(runs)]
    _ = model.predict(rows[0])  # warm-up
    times_ms = []
    for r in rows:
        t0 = time.perf_counter()
        _ = model.predict(r)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(times_ms)), 3),
        "median_ms": round(float(np.median(times_ms)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
    }


def evaluate_variant(
    name: str,
    model: XGBClassifier,
    X_val_sub: pd.DataFrame,
    y_val: np.ndarray,
    class_names: list[str],
    benign_idx: int,
    bot_idx: int,
    train_seconds: float,
) -> tuple[dict, np.ndarray]:
    """Compute comprehensive validation metrics including FPR, FNR, Bot->BENIGN, and latency."""
    y_pred = model.predict(X_val_sub)

    acc = float(accuracy_score(y_val, y_pred))
    macro_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_val, y_pred, average="weighted", zero_division=0))

    # Binary intrusion detection rates (positive = ATTACK, negative = BENIGN)
    y_true_bin = (y_val != benign_idx).astype(np.int8)
    y_pred_bin = (y_pred != benign_idx).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Per-class report
    per_class = classification_report(
        y_val, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    # Bot-specific error analysis
    bot_mask = y_val == bot_idx
    bot_total = int(bot_mask.sum())
    bot_correct = int((y_pred[bot_mask] == bot_idx).sum())
    bot_as_benign = int((y_pred[bot_mask] == benign_idx).sum())
    bot_recall = float(per_class["Bot"]["recall"])

    latency = measure_single_latency_ms(model, X_val_sub, runs=100)
    cm_norm = confusion_matrix(y_val, y_pred, normalize="true") * 100.0

    metrics = {
        "variant": name,
        "num_features": int(X_val_sub.shape[1]),
        "train_seconds": round(train_seconds, 2),
        "best_iteration": int(getattr(model, "best_iteration", -1)),
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "binary_fpr": round(fpr, 6),
        "binary_fnr": round(fnr, 6),
        "bot_total_val": bot_total,
        "bot_correct": bot_correct,
        "bot_misclassified_as_benign": bot_as_benign,
        "bot_as_benign_pct": round(bot_as_benign / bot_total * 100.0, 2) if bot_total else 0.0,
        "bot_recall": round(bot_recall, 6),
        "latency": latency,
        "per_class": {
            cls: {
                "precision": round(float(per_class[cls]["precision"]), 4),
                "recall": round(float(per_class[cls]["recall"]), 4),
                "f1": round(float(per_class[cls]["f1-score"]), 4),
                "support": int(per_class[cls]["support"]),
            }
            for cls in class_names
        },
    }
    return metrics, cm_norm


def plot_confusion_matrices(
    cms: list[tuple[str, np.ndarray]], class_names: list[str], out_path: Path
) -> None:
    """Save 2x2 grid of row-normalized confusion matrices for all 4 variants."""
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    for ax, (title, cm) in zip(axes.ravel(), cms):
        sns.heatmap(
            cm,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            cbar=False,
        )
        ax.set_title(f"{title} (% per Actual Class)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_recall(
    results: list[dict], class_names: list[str], out_path: Path
) -> None:
    """Save grouped bar chart comparing per-class recall across all 4 variants."""
    rows = []
    for r in results:
        for cls in class_names:
            rows.append(
                {
                    "Variant": r["variant"],
                    "Class": cls,
                    "Recall": r["per_class"][cls]["recall"],
                }
            )
    df_plot = pd.DataFrame(rows)

    plt.figure(figsize=(15, 6))
    sns.barplot(data=df_plot, x="Class", y="Recall", hue="Variant")
    plt.ylim(0.5, 1.03)
    plt.title("Per-Class Validation Recall Across Ablation Variants")
    plt.xticks(rotation=20)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    ABLATION_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ABLATION_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading train/val splits (X_test is NOT used)...")
    X_train, X_val, y_train, y_val, all_features, cat_enc = load_train_val_data()
    class_names = list(cat_enc.classes_)
    benign_idx = int(cat_enc.transform(["BENIGN"])[0])
    bot_idx = int(cat_enc.transform(["Bot"])[0])

    variants = [
        ("1_baseline_all_69", []),
        ("2_no_dest_port", ["Destination Port"]),
        ("3_no_init_win", ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]),
        ("4_no_all_5_suspect", SUSPECT_FIVE),
    ]

    all_results: list[dict] = []
    all_cms: list[tuple[str, np.ndarray]] = []

    for v_name, drop_cols in variants:
        keep_cols = [c for c in all_features if c not in set(drop_cols)]
        print(f"\n=== Training {v_name} ({len(keep_cols)} features; dropped={drop_cols}) ===")

        X_tr_v = X_train[keep_cols]
        X_va_v = X_val[keep_cols]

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

        t0 = time.perf_counter()
        model.fit(X_tr_v, y_train, eval_set=[(X_va_v, y_val)], verbose=False)
        train_sec = time.perf_counter() - t0

        metrics, cm_norm = evaluate_variant(
            v_name, model, X_va_v, y_val, class_names, benign_idx, bot_idx, train_sec
        )
        all_results.append(metrics)
        all_cms.append((v_name, cm_norm))

        # Save each variant model and its feature list separately
        joblib.dump(model, ABLATION_MODEL_DIR / f"{v_name}_model.joblib")
        joblib.dump(keep_cols, ABLATION_MODEL_DIR / f"{v_name}_features.joblib")

        print(
            f"  Done in {train_sec:.1f}s | Acc={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | Weighted-F1={metrics['weighted_f1']:.4f} | "
            f"FPR={metrics['binary_fpr']:.5f} | FNR={metrics['binary_fnr']:.5f} | "
            f"Bot Recall={metrics['bot_recall']:.4f} "
            f"(Bot->BENIGN: {metrics['bot_misclassified_as_benign']}/{metrics['bot_total_val']})"
        )

    plot_confusion_matrices(
        all_cms, class_names, ABLATION_OUT_DIR / "confusion_matrices.png"
    )
    plot_per_class_recall(
        all_results, class_names, ABLATION_OUT_DIR / "per_class_recall_comparison.png"
    )

    summary = {
        "evaluation_split": "validation (378,098 rows; X_test not touched)",
        "hyperparameters": {
            "n_estimators": 300,
            "max_depth": 8,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "early_stopping_rounds": 20,
            "random_state": 42,
        },
        "variants": all_results,
    }
    with open(ABLATION_OUT_DIR / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved all 4 models, feature lists, plots, and ablation_results.json.")


if __name__ == "__main__":
    main()
