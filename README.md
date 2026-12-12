# HarpyAI — Network Intrusion Detection (CIC-IDS2017)

End-to-end data cleaning, exploratory data analysis, and machine learning pipeline for multi-class network intrusion detection on the **CIC-IDS2017** dataset.

---

## 1. Dataset & Data Cleaning Summary

- **Raw Dataset**: 8 CSV files (`2,830,743` rows × `79` columns)
- **Cleaning Steps** ([`ml/preprocess.py`](ml/preprocess.py)):
  - Stripped whitespace from column names and normalized `Web Attack` label encoding artifacts.
  - Dropped `1` duplicate column (`Fwd Header Length.1`) and `8` zero-variance (constant) columns.
  - Replaced `±inf` with `NaN` and dropped `2,867` rows with missing/infinite values.
  - Removed `307,078` exact duplicate rows to prevent train/test data leakage.
  - Removed `142` rows with invalid negative values in strictly non-negative flow features (preserving `-1` sentinels in `Init_Win_bytes_forward` / `Init_Win_bytes_backward`).
  - Downcasted numeric types (`float64` → `float32`, `int64` → `int32`).
- **Final Cleaned Dataset**: `2,520,656` rows × `72` columns (`69` features + `Label`, `Attack_Category`, `Binary_Label`).
- **Stratified Splits (70% / 15% / 15%)**:
  - **Train**: `1,764,459` rows
  - **Validation**: `378,098` rows
  - **Test**: `378,099` rows

---

## 2. Training Techniques Comparison (Validation Set)

All 5 techniques were trained on the 9-class `Attack_Category` target (`BENIGN`, `Bot`, `BruteForce`, `DDoS`, `DoS`, `Heartbleed`, `Infiltration`, `PortScan`, `WebAttack`) using [`ml/train.py`](ml/train.py) and evaluated on the held-out validation split (`378,098` rows):

| Rank | Technique | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Binary Attack F1 | Train Time |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1 (Winner)** | **XGBoost (Hist, Unweighted)** | **0.9588** | **0.9992** | **0.9992** | **0.9977** | 307.43s |
| 2 | XGBoost (Hist, Sqrt-Dampened Weights + Tuned) | 0.9492 | 0.9992 | 0.9991 | 0.9976 | 274.27s |
| 3 | XGBoost (Hist, Balanced Weights) | 0.9202 | 0.9991 | 0.9991 | 0.9974 | 291.03s |
| 4 | RandomForest (Balanced Subsample) | 0.9132 | 0.9979 | 0.9974 | 0.9924 | 203.61s |
| 5 | HistGradientBoosting (Balanced) | 0.8979 | 0.9980 | 0.9979 | 0.9940 | 43.74s |

### Model Selection & Rejection Rationale

- **Selection Metric (`Validation Macro-F1`)**: Because `BENIGN` makes up ~83% of the dataset, raw accuracy can look high even if rare attacks (`Heartbleed`, `Infiltration`, `Bot`, `WebAttack`) are missed. `Macro-F1` weights all 9 classes equally, making it the strictest measure of balanced multi-class performance.

1. **SELECTED — `XGBoost (Hist, Unweighted)` (`Macro-F1: 0.9588`)**
   - Achieved the **highest Validation Macro-F1 (`0.9588`)**, **highest Weighted-F1 (`0.9992`)**, and **highest Binary Attack F1 (`0.9977`)**.
   - Histogram-based gradient boosting (`tree_method="hist"`) with early stopping (`early_stopping_rounds=20`) naturally separated both majority and minority attack classes without distorting decision boundaries or inflating false positives on `BENIGN`.

2. **REJECTED — `XGBoost (Hist, Sqrt-Dampened Weights + Tuned)` (`Macro-F1: 0.9492`)**
   - Scored `-0.0096` lower in Macro-F1 than the winner.
   - Square-root dampened weights (`sqrt(balanced_weight)`) slightly shifted decision boundaries toward minority classes, trading off precision without enough recall gain to beat unweighted XGBoost.

3. **REJECTED — `XGBoost (Hist, Balanced Weights)` (`Macro-F1: 0.9202`)**
   - Scored `-0.0386` lower in Macro-F1 and lower in Binary Attack F1 (`0.9974`).
   - Full inverse-frequency weighting assigns extreme weights to ultra-rare classes (e.g., `24,506x` for `Heartbleed`, `7,842x` for `Infiltration`), causing the model to over-predict rare classes and generate false positives.

4. **REJECTED — `RandomForest (Balanced Subsample)` (`Macro-F1: 0.9132`)**
   - Scored `-0.0456` lower in Macro-F1 and had the lowest Accuracy (`0.9974`) and Binary Attack F1 (`0.9924`).
   - Independent bagged trees with `balanced_subsample` weighting were less effective than sequential gradient boosting at capturing fine-grained boundaries in skewed network flow features.

5. **REJECTED — `HistGradientBoosting (Balanced)` (`Macro-F1: 0.8979`)**
   - Scored `-0.0609` lower in Macro-F1 despite being the fastest to train (`43.74s`).
   - Using `class_weight="balanced"` caused the same minority-class over-prediction issue and resulted in the lowest overall Macro-F1.

---

## 3. Winning Model — Held-Out Test Set Results (`378,099` rows)

- **Selected Model**: `XGBoost (Hist, Unweighted)` saved to `model/best_model.joblib`
- **Test Macro-F1**: `0.9680`
- **Test Weighted-F1**: `0.9991`
- **Test Accuracy**: `0.9992`
- **Test Binary Attack F1 (`BENIGN` vs `ATTACK`)**: `0.9976`

### Per-Class Test Performance

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `BENIGN` | 0.9997 | 0.9993 | 0.9995 | 314,238 |
| `DDoS` | 1.0000 | 1.0000 | 1.0000 | 19,202 |
| `Heartbleed` | 1.0000 | 1.0000 | 1.0000 | 1 |
| `DoS` | 0.9979 | 0.9994 | 0.9987 | 29,062 |
| `BruteForce` | 1.0000 | 0.9971 | 0.9985 | 1,373 |
| `PortScan` | 0.9894 | 0.9993 | 0.9943 | 13,604 |
| `WebAttack` | 0.9905 | 0.9752 | 0.9828 | 322 |
| `Infiltration` | 1.0000 | 0.8000 | 0.8889 | 5 |
| `Bot` | 0.9271 | 0.7842 | 0.8497 | 292 |

---

## 4. Project Structure & Usage

```text
HarpyAI/
├── data/
│   ├── raw/                        # Raw CIC-IDS2017 CSVs (gitignored)
│   └── processed/
│       ├── cleaning_report.json    # Data cleaning audit & class weights
│       └── figures/                # EDA visualizations
├── ml/
│   ├── preprocess.py               # Data cleaning, splitting & scaler fitting
│   └── train.py                    # 5-technique training & comparison
├── model/
│   └── training_results.json       # Validation & test metrics
├── notebooks/
│   └── eda.ipynb                   # Executed EDA notebook
└── requirement.txt                 # Python dependencies
```

### Run Pipeline
```powershell
# 1. Install dependencies
.\venv\Scripts\pip.exe install -r requirement.txt

# 2. Clean data & generate stratified splits
.\venv\Scripts\python.exe ml/preprocess.py

# 3. Train & compare models (saves best model to model/best_model.joblib)
.\venv\Scripts\python.exe ml/train.py
```
