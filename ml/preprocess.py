
from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.utils.class_weight import compute_class_weight


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
SPLITS_DIR = PROCESSED_DIR / "splits"
MODEL_ARTIFACTS_DIR = Path("model")

# Known CICFlowMeter features where -1 is a valid sentinel (e.g., no TCP window)
SENTINEL_NEGATIVE_COLS = {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}

# Strictly non-negative features where negative values indicate CICFlowMeter bugs
STRICTLY_NON_NEGATIVE_COLS = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
]

ATTACK_CATEGORY_MAP = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Bot": "Bot",
    "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed",
}


def load_raw_dataset(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load and concatenate all CSV files from data/raw."""
    files = sorted(raw_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir.resolve()}")

    frames: list[pd.DataFrame] = []
    for file_path in files:
        df = pd.read_csv(file_path, low_memory=False, encoding="latin1")
        df.columns = df.columns.str.strip()
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    return combined


def clean_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize encoding artifacts in Label and add Attack_Category & Binary_Label."""
    df["Label"] = (
        df["Label"]
        .astype(str)
        .str.strip()
        .str.replace("\u00ef\u00bf\u00bd", "-", regex=False)
        .str.replace("\x96", "-", regex=False)
        .str.replace("\ufffd", "-", regex=False)
        .str.replace(r"\s+-\s+", " - ", regex=True)
    )
    df["Label"] = df["Label"].replace(
        {
            "Web Attack  Brute Force": "Web Attack - Brute Force",
            "Web Attack  XSS": "Web Attack - XSS",
            "Web Attack  Sql Injection": "Web Attack - Sql Injection",
        }
    )

    df["Attack_Category"] = df["Label"].map(ATTACK_CATEGORY_MAP).fillna("Other")
    df["Binary_Label"] = (df["Label"] != "BENIGN").astype(np.int8)
    return df

## for better storage management.....
def downcast_numeric(df: pd.DataFrame, exclude_cols: set[str]) -> pd.DataFrame:
    """Downcast float64 -> float32 and int64 -> int32 to reduce memory footprint."""
    for col in df.columns:
        if col in exclude_cols:
            continue
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(df[col]):
            col_min, col_max = df[col].min(), df[col].max()
            if col_min >= np.iinfo(np.int32).min and col_max <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
    return df


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run full cleaning pipeline and return cleaned DataFrame + audit report."""
    report: dict = {"initial_rows": int(len(df)), "initial_cols": int(df.shape[1])}

    # 1. Clean label strings and create grouped/binary targets
    df = clean_labels(df)

    # 2. Drop duplicate column 'Fwd Header Length.1' if present and identical
    dropped_duplicate_cols: list[str] = []
    if "Fwd Header Length.1" in df.columns and "Fwd Header Length" in df.columns:
        if df["Fwd Header Length"].equals(df["Fwd Header Length.1"]):
            df = df.drop(columns=["Fwd Header Length.1"])
            dropped_duplicate_cols.append("Fwd Header Length.1")
    report["dropped_duplicate_cols"] = dropped_duplicate_cols

    # 3. Replace +/-inf with NaN and drop rows with missing values
    target_cols = {"Label", "Attack_Category", "Binary_Label"}
    feature_cols = [c for c in df.columns if c not in target_cols]

    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    nan_rows = int(df.isna().any(axis=1).sum())
    df = df.dropna().reset_index(drop=True)
    report["dropped_nan_or_inf_rows"] = nan_rows

    # 4. Drop exact duplicate rows (prevents train/test leakage)
    dup_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["dropped_duplicate_rows"] = dup_rows

    # 5. Drop rows with invalid negative values in strictly non-negative features
    neg_mask = pd.Series(False, index=df.index)
    for col in STRICTLY_NON_NEGATIVE_COLS:
        if col in df.columns:
            neg_mask |= df[col] < 0
    neg_rows = int(neg_mask.sum())
    if neg_rows > 0:
        df = df.loc[~neg_mask].reset_index(drop=True)
    report["dropped_invalid_negative_rows"] = neg_rows

    # 6. Drop zero-variance (constant) feature columns
    feature_cols = [c for c in df.columns if c not in target_cols]
    constant_cols = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]
    if constant_cols:
        df = df.drop(columns=constant_cols)
    report["dropped_constant_cols"] = constant_cols

    # 7. Downcast numeric types
    df = downcast_numeric(df, exclude_cols=target_cols)

    report["final_rows"] = int(len(df))
    report["final_cols"] = int(df.shape[1])
    report["num_features"] = int(df.shape[1] - len(target_cols))
    report["label_distribution"] = df["Label"].value_counts().to_dict()
    report["category_distribution"] = df["Attack_Category"].value_counts().to_dict()
    report["binary_distribution"] = {
        "BENIGN (0)": int((df["Binary_Label"] == 0).sum()),
        "ATTACK (1)": int((df["Binary_Label"] == 1).sum()),
    }
    return df, report


def find_high_correlation_pairs(
    df: pd.DataFrame, feature_cols: list[str], threshold: float = 0.98
) -> list[dict]:
    """Identify highly correlated feature pairs above threshold (for reference)."""
    sample = df[feature_cols].sample(n=min(100_000, len(df)), random_state=42)
    corr = sample.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = []
    for col in upper.columns:
        high = upper.index[upper[col] > threshold].tolist()
        for row in high:
            pairs.append(
                {"feature_1": row, "feature_2": col, "abs_corr": round(float(upper.loc[row, col]), 4)}
            )
    return sorted(pairs, key=lambda x: x["abs_corr"], reverse=True)


def prepare_splits_and_artifacts(df: pd.DataFrame, report: dict) -> None:
    """Create stratified 70/15/15 splits and fit scalers/encoders on train only."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    target_cols = ["Label", "Attack_Category", "Binary_Label"]
    feature_cols = [c for c in df.columns if c not in target_cols]

    # Save full cleaned dataset
    df.to_pickle(PROCESSED_DIR / "cicids2017_cleaned.pkl")

    # Encode labels
    label_enc = LabelEncoder()
    y_multi = label_enc.fit_transform(df["Label"])

    cat_enc = LabelEncoder()
    y_cat = cat_enc.fit_transform(df["Attack_Category"])

    y_bin = df["Binary_Label"].to_numpy()
    X = df[feature_cols]

    # Stratified 70% train / 30% temp, then 15% val / 15% test (stratified on Label)
    X_train, X_temp, y_train_m, y_temp_m, y_train_c, y_temp_c, y_train_b, y_temp_b = (
        train_test_split(
            X,
            y_multi,
            y_cat,
            y_bin,
            test_size=0.30,
            random_state=42,
            stratify=y_multi,
        )
    )
    X_val, X_test, y_val_m, y_test_m, y_val_c, y_test_c, y_val_b, y_test_b = (
        train_test_split(
            X_temp,
            y_temp_m,
            y_temp_c,
            y_temp_b,
            test_size=0.50,
            random_state=42,
            stratify=y_temp_m,
        )
    )

    # Fit RobustScaler ONLY on X_train (handles heavy-tailed network traffic outliers)
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    # Save unscaled splits (ideal for tree models: XGBoost, LightGBM, RandomForest)
    X_train.to_pickle(SPLITS_DIR / "X_train.pkl")
    X_val.to_pickle(SPLITS_DIR / "X_val.pkl")
    X_test.to_pickle(SPLITS_DIR / "X_test.pkl")

    # Save scaled splits & targets in compressed npz (ideal for MLP, SVM, LogisticRegression)
    np.savez_compressed(
        SPLITS_DIR / "scaled_splits.npz",
        X_train=X_train_scaled,
        X_val=X_val_scaled,
        X_test=X_test_scaled,
        y_train_multi=y_train_m,
        y_val_multi=y_val_m,
        y_test_multi=y_test_m,
        y_train_cat=y_train_c,
        y_val_cat=y_val_c,
        y_test_cat=y_test_c,
        y_train_bin=y_train_b,
        y_val_bin=y_val_b,
        y_test_bin=y_test_b,
    )

    # Compute balanced class weights for training
    classes_m = np.unique(y_train_m)
    weights_m = compute_class_weight("balanced", classes=classes_m, y=y_train_m)
    class_weights_multi = {
        str(label_enc.inverse_transform([c])[0]): round(float(w), 4)
        for c, w in zip(classes_m, weights_m)
    }

    classes_c = np.unique(y_train_c)
    weights_c = compute_class_weight("balanced", classes=classes_c, y=y_train_c)
    class_weights_cat = {
        str(cat_enc.inverse_transform([c])[0]): round(float(w), 4)
        for c, w in zip(classes_c, weights_c)
    }

    # Save preprocessing artifacts
    joblib.dump(scaler, MODEL_ARTIFACTS_DIR / "robust_scaler.joblib")
    joblib.dump(label_enc, MODEL_ARTIFACTS_DIR / "label_encoder.joblib")
    joblib.dump(cat_enc, MODEL_ARTIFACTS_DIR / "category_encoder.joblib")
    joblib.dump(feature_cols, MODEL_ARTIFACTS_DIR / "feature_columns.joblib")

    # Multicollinearity & split summary
    report["split_sizes"] = {
        "train": int(len(X_train)),
        "val": int(len(X_val)),
        "test": int(len(X_test)),
    }
    report["class_weights_multi"] = class_weights_multi
    report["class_weights_category"] = class_weights_cat
    report["high_correlation_pairs_gt_0.98"] = find_high_correlation_pairs(
        df, feature_cols, threshold=0.98
    )

    with open(PROCESSED_DIR / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main() -> None:
    print("Loading raw CSV files from data/raw...")
    raw_df = load_raw_dataset()
    print(f"Loaded {len(raw_df):,} rows x {raw_df.shape[1]} columns.")

    print("Cleaning dataset...")
    cleaned_df, report = clean_dataset(raw_df)
    print(
        f"Cleaned dataset: {report['final_rows']:,} rows x {report['final_cols']} columns "
        f"(dropped {report['dropped_nan_or_inf_rows']:,} NaN/Inf, "
        f"{report['dropped_duplicate_rows']:,} duplicates, "
        f"{report['dropped_invalid_negative_rows']:,} invalid negatives, "
        f"{len(report['dropped_constant_cols'])} constant cols, "
        f"{len(report['dropped_duplicate_cols'])} duplicate cols)."
    )

    print("Creating stratified splits & fitting preprocessing artifacts (no training)...")
    prepare_splits_and_artifacts(cleaned_df, report)
    print("Done! Saved cleaned data, splits, scaler/encoders, and cleaning_report.json.")


if __name__ == "__main__":
    main()
