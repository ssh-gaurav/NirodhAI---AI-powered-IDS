"""
Targeted Improvements for HarpyAI (CIC-IDS2017) Addressing All 3 Identified Issues:

  1. Low Bot Recall (75.7%):
     - Modest targeted sample weighting (5x on Bot and Infiltration)
     - Validation-calibrated probability threshold for Bot (without touching X_test)
  2. Testbed Shortcut Reliance (Destination Port & Init_Win_bytes_*):
     - Removes Destination Port (port-agnostic)
     - Adds 8 OS/port-independent behavioral ratio features (IAT CV, packet CV, etc.)
     - Evaluates both port-agnostic and port+window-agnostic variants
  3. Ultra-Rare / Zero-Day Fallback (Heartbleed n=1, Infiltration n=5):
     - Trains an unsupervised IsolationForest strictly on BENIGN training flows
       as a secondary anomaly-flagging layer for flows predicted BENIGN.

Saves all outputs to model/improved/ and data/processed/improved_study/
without modifying any existing baseline models or datasets.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

SPLITS_DIR = Path("data/processed/splits")
MODEL_DIR = Path("model")
IMP_MODEL_DIR = MODEL_DIR / "improved"
IMP_OUT_DIR = Path("data/processed/improved_study")


def add_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 8 port/OS-independent behavioral ratio features (zero leakage)."""
    out = df.copy()
    eps = np.float32(1e-6)
    out["fwd_bwd_pkt_ratio"] = (
        out["Total Fwd Packets"] / (out["Total Backward Packets"] + np.float32(1.0))
    ).astype(np.float32)
    out["fwd_bwd_byte_ratio"] = (
        out["Total Length of Fwd Packets"] / (out["Total Length of Bwd Packets"] + np.float32(1.0))
    ).astype(np.float32)
    out["flow_iat_cv"] = (out["Flow IAT Std"] / (out["Flow IAT Mean"] + eps)).astype(np.float32)
    out["pkt_len_cv"] = (out["Packet Length Std"] / (out["Packet Length Mean"] + eps)).astype(np.float32)
    out["syn_ack_ratio"] = (out["SYN Flag Count"] / (out["ACK Flag Count"] + np.float32(1.0))).astype(np.float32)
    out["psh_fin_ratio"] = (out["PSH Flag Count"] / (out["FIN Flag Count"] + np.float32(1.0))).astype(np.float32)
    out["bytes_per_pkt_fwd"] = (
        out["Total Length of Fwd Packets"] / (out["Total Fwd Packets"] + np.float32(1.0))
    ).astype(np.float32)
    out["bytes_per_pkt_bwd"] = (
        out["Total Length of Bwd Packets"] / (out["Total Backward Packets"] + np.float32(1.0))
    ).astype(np.float32)
    return out


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    benign_idx: int,
    bot_idx: int,
) -> dict:
    """Compute multiclass, binary FPR/FNR, and Bot-specific metrics."""
    y_true_bin = (y_true != benign_idx).astype(np.int8)
    y_pred_bin = (y_pred != benign_idx).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin).ravel()

    per_class = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    bot_mask = y_true == bot_idx
    bot_total = int(bot_mask.sum())
    bot_as_benign = int((y_pred[bot_mask] == benign_idx).sum())

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "binary_attack_f1": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 6),
        "binary_fpr": round(float(fp / (fp + tn)), 6),
        "binary_fnr": round(float(fn / (fn + tp)), 6),
        "bot_precision": round(float(per_class["Bot"]["precision"]), 4),
        "bot_recall": round(float(per_class["Bot"]["recall"]), 4),
        "bot_f1": round(float(per_class["Bot"]["f1-score"]), 4),
        "bot_misclassified_as_benign": bot_as_benign,
        "bot_total": bot_total,
    }


def apply_bot_threshold(
    y_proba: np.ndarray, bot_idx: int, benign_idx: int, threshold: float
) -> np.ndarray:
    """Override BENIGN prediction to Bot if P(Bot) >= threshold."""
    y_pred = np.argmax(y_proba, axis=1)
    override = (y_pred == benign_idx) & (y_proba[:, bot_idx] >= threshold)
    y_pred[override] = bot_idx
    return y_pred


def main() -> None:
    IMP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    IMP_OUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_cols = joblib.load(MODEL_DIR / "feature_columns.joblib")
    cat_enc = joblib.load(MODEL_DIR / "category_encoder.joblib")
    class_names = list(cat_enc.classes_)
    benign_idx = int(cat_enc.transform(["BENIGN"])[0])
    bot_idx = int(cat_enc.transform(["Bot"])[0])
    infil_idx = int(cat_enc.transform(["Infiltration"])[0])

    print("Loading splits & engineering behavioral ratio features...")
    X_train = add_behavioral_features(pd.read_pickle(SPLITS_DIR / "X_train.pkl")[feature_cols])
    X_val = add_behavioral_features(pd.read_pickle(SPLITS_DIR / "X_val.pkl")[feature_cols])
    X_test = add_behavioral_features(pd.read_pickle(SPLITS_DIR / "X_test.pkl")[feature_cols])

    npz = np.load(SPLITS_DIR / "scaled_splits.npz")
    y_train = npz["y_train_cat"]
    y_val = npz["y_val_cat"]
    y_test = npz["y_test_cat"]

    # Targeted modest sample weights: 5x for Bot & Infiltration, 1x for all others
    sample_weights = np.ones(len(y_train), dtype=np.float32)
    sample_weights[y_train == bot_idx] = 5.0
    sample_weights[y_train == infil_idx] = 5.0

    all_plus_behav = list(X_train.columns)
    port_agnostic_cols = [c for c in all_plus_behav if c != "Destination Port"]
    port_and_win_agnostic_cols = [
        c
        for c in port_agnostic_cols
        if c not in {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}
    ]

    configs = [
        ("A_port_agnostic_behavioral_5xBot", port_agnostic_cols),
        ("B_port_and_win_agnostic_behavioral_5xBot", port_and_win_agnostic_cols),
    ]

    val_results = []
    best_cfg_name = None
    best_model = None
    best_cols = None
    best_thresh = 0.5
    best_macro_f1 = -1.0

    for name, cols in configs:
        print(f"\n=== Training {name} ({len(cols)} features) ===")
        model = XGBClassifier(
            n_estimators=350,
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
        model.fit(
            X_train[cols],
            y_train,
            sample_weight=sample_weights,
            eval_set=[(X_val[cols], y_val)],
            verbose=False,
        )
        train_sec = round(time.perf_counter() - t0, 2)

        y_val_proba = model.predict_proba(X_val[cols])

        # Sweep Bot threshold on validation set ONLY
        best_t_for_cfg = 0.5
        best_f1_for_cfg = -1.0
        sweep_log = []
        for t in [0.50, 0.35, 0.25, 0.20, 0.15]:
            y_val_pred_t = apply_bot_threshold(y_val_proba, bot_idx, benign_idx, t)
            m = compute_metrics(y_val, y_val_pred_t, class_names, benign_idx, bot_idx)
            m["bot_threshold"] = t
            sweep_log.append(m)
            if m["macro_f1"] > best_f1_for_cfg and m["binary_fpr"] < 0.0015:
                best_f1_for_cfg = m["macro_f1"]
                best_t_for_cfg = t

        best_m = dict([x for x in sweep_log if x["bot_threshold"] == best_t_for_cfg][0])
        best_m["variant"] = name
        best_m["num_features"] = len(cols)
        best_m["train_seconds"] = train_sec
        best_m["threshold_sweep"] = sweep_log
        val_results.append(best_m)

        print(
            f"  Done in {train_sec}s | Best Bot thresh={best_t_for_cfg} | "
            f"Macro-F1={best_m['macro_f1']:.4f} | FPR={best_m['binary_fpr']:.5f} | "
            f"Bot Recall={best_m['bot_recall']:.4f} (Bot->BENIGN={best_m['bot_misclassified_as_benign']}/{best_m['bot_total']})"
        )

        if best_m["macro_f1"] > best_macro_f1:
            best_macro_f1 = best_m["macro_f1"]
            best_cfg_name = name
            best_model = model
            best_cols = cols
            best_thresh = best_t_for_cfg

    # Problem 3: Train IsolationForest strictly on BENIGN training flows (port-agnostic behavioral)
    print("\n=== Training Unsupervised IsolationForest Anomaly Fallback (BENIGN-only) ===")
    benign_train = X_train.loc[y_train == benign_idx, port_agnostic_cols].sample(
        n=100_000, random_state=42
    )
    iso = IsolationForest(
        n_estimators=150,
        contamination=0.01,
        n_jobs=-1,
        random_state=42,
    )
    iso.fit(benign_train)

    # Evaluate winning improved model + anomaly fallback ONCE on held-out Test split
    print(f"\n=== Final Test Evaluation: {best_cfg_name} (Bot threshold={best_thresh}) ===")
    y_test_proba = best_model.predict_proba(X_test[best_cols])
    y_test_pred = apply_bot_threshold(y_test_proba, bot_idx, benign_idx, best_thresh)
    test_metrics = compute_metrics(y_test, y_test_pred, class_names, benign_idx, bot_idx)

    # Anomaly fallback check on flows predicted BENIGN in X_test
    pred_benign_mask = y_test_pred == benign_idx
    iso_flags = iso.predict(X_test.loc[pred_benign_mask, port_agnostic_cols]) == -1
    missed_attacks_mask = (y_test != benign_idx) & pred_benign_mask
    missed_total = int(missed_attacks_mask.sum())
    iso_full_flags = np.zeros(len(y_test), dtype=bool)
    iso_full_flags[pred_benign_mask] = iso_flags
    caught_by_iso = int((missed_attacks_mask & iso_full_flags).sum())
    benign_flagged_by_iso = int(((y_test == benign_idx) & iso_full_flags).sum())

    # Check rare classes specifically
    rare_fallback = {}
    for rare_cls in ["Bot", "Infiltration", "Heartbleed"]:
        r_idx = class_names.index(rare_cls)
        r_missed = (y_test == r_idx) & pred_benign_mask
        r_caught = int((r_missed & iso_full_flags).sum())
        rare_fallback[rare_cls] = {
            "missed_by_xgb": int(r_missed.sum()),
            "flagged_by_isolation_forest": r_caught,
        }

    test_report = classification_report(
        y_test, y_test_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    # Save improved artifacts
    joblib.dump(best_model, IMP_MODEL_DIR / "improved_xgb_model.joblib")
    joblib.dump(best_cols, IMP_MODEL_DIR / "improved_feature_columns.joblib")
    joblib.dump(iso, IMP_MODEL_DIR / "benign_isolation_forest.joblib")

    summary = {
        "best_improved_variant": best_cfg_name,
        "calibrated_bot_threshold": best_thresh,
        "validation_results": val_results,
        "test_metrics_improved_xgb": test_metrics,
        "test_per_class_report": test_report,
        "isolation_forest_fallback_on_test": {
            "total_attacks_missed_as_benign": missed_total,
            "caught_by_isolation_forest": caught_by_iso,
            "benign_false_flags_by_isolation_forest": benign_flagged_by_iso,
            "rare_class_fallback": rare_fallback,
        },
    }
    with open(IMP_OUT_DIR / "improved_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Test Macro-F1={test_metrics['macro_f1']:.4f} | Acc={test_metrics['accuracy']:.4f} | "
        f"FPR={test_metrics['binary_fpr']:.5f} | FNR={test_metrics['binary_fnr']:.5f} | "
        f"Bot Recall={test_metrics['bot_recall']:.4f} (Bot->BENIGN={test_metrics['bot_misclassified_as_benign']}/{test_metrics['bot_total']})"
    )
    print(f"IsolationForest fallback caught {caught_by_iso}/{missed_total} missed attacks ({rare_fallback}).")
    print("Saved improved models and improved_results.json.")


if __name__ == "__main__":
    main()
