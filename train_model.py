"""
train_model.py
--------------
End-to-end training pipeline for the Predictive Maintenance model.

Run this script once before launching the Streamlit app:
    $ python train_model.py

Outputs written to models/:
    rul_model.pkl    – trained RandomForestRegressor
    scaler.pkl       – fitted MinMaxScaler
    feature_cols.pkl – ordered list of feature column names

The script also prints Train RMSE, Test RMSE, and the percentage improvement
over a LinearRegression baseline so you can verify the model is sensible.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from data_utils import (
    compute_rul,
    engineer_features,
    load_cmapss_data,
    preprocess,
)

# ---------------------------------------------------------------------------
# Paths — all relative to this script so the project is portable
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

TRAIN_FILE = DATA_DIR / "train_FD001.txt"
TEST_FILE = DATA_DIR / "test_FD001.txt"
RUL_FILE = DATA_DIR / "RUL_FD001.txt"

MODEL_PATH = MODELS_DIR / "rul_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
FEATURE_COLS_PATH = MODELS_DIR / "feature_cols.pkl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def rmse(y_true, y_pred) -> float:
    """Return the Root Mean Squared Error between *y_true* and *y_pred*.

    RMSE is measured in the same unit as RUL (cycles), making it easy to
    interpret: "on average the model is X cycles off".
    """
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def load_test_with_rul(test_file: Path, rul_file: Path) -> "pd.DataFrame":
    import pandas as pd
    from data_utils import COLUMN_NAMES, RUL_CLIP

    df_test = load_cmapss_data(test_file)

    # Ground-truth RUL for the last cycle of each engine
    true_rul = pd.read_csv(rul_file, header=None, names=["true_rul"])
    true_rul["unit_number"] = true_rul.index + 1

    # The last cycle in the test set acts as "time = 0 remaining"
    last_cycle = df_test.groupby("unit_number")["time_in_cycles"].max().reset_index()
    last_cycle.rename(columns={"time_in_cycles": "last_cycle"}, inplace=True)

    df_test = df_test.merge(last_cycle, on="unit_number")
    df_test = df_test.merge(true_rul, on="unit_number")

    # Reconstruct the full RUL at every cycle using the anchor
    df_test["RUL"] = (
        df_test["true_rul"] + df_test["last_cycle"] - df_test["time_in_cycles"]
    )
    df_test["RUL"] = df_test["RUL"].clip(upper=RUL_CLIP)

    df_test.drop(columns=["last_cycle", "true_rul"], inplace=True)
    return df_test


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the full training pipeline and save artefacts to disk."""
    import pandas as pd

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1 – Load training data
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 1 — Loading training data")
    print("=" * 60)
    df_train_raw = load_cmapss_data(TRAIN_FILE)
    print(f"  → Raw training set: {df_train_raw.shape[0]:,} rows, "
          f"{df_train_raw.shape[1]} columns")
    print(f"  → Engines in training set: {df_train_raw['unit_number'].nunique()}")

    # ------------------------------------------------------------------
    # Step 2 – Attach RUL labels
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2 — Computing Remaining Useful Life (RUL) labels")
    print("=" * 60)
    df_train = compute_rul(df_train_raw)
    print(f"  → RUL range: {df_train['RUL'].min()}–{df_train['RUL'].max()} cycles")
    print(f"  → Mean RUL : {df_train['RUL'].mean():.1f} cycles")

    # ------------------------------------------------------------------
    # Step 3 – Feature engineering
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3 — Engineering lag and rolling features")
    print("=" * 60)
    df_train, feature_cols = engineer_features(df_train)
    print(f"  → {len(feature_cols)} features total")
    print(f"  → Sample features: {feature_cols[:4]} … {feature_cols[-2:]}")

    # ------------------------------------------------------------------
    # Step 4 – Train/validation split (80/20) and scaling
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4 — Splitting 80/20 and scaling features")
    print("=" * 60)

    # Stratify by unit_number so the split respects engine boundaries.
    # Without this, cycles from the same engine could appear in both splits,
    # leaking temporal information.
    units = df_train["unit_number"].unique()
    train_units, val_units = train_test_split(units, test_size=0.2, random_state=42)

    df_tr = df_train[df_train["unit_number"].isin(train_units)]
    df_val = df_train[df_train["unit_number"].isin(val_units)]

    print(f"  → Train engines: {len(train_units)} | Val engines: {len(val_units)}")
    print(f"  → Train samples: {len(df_tr):,} | Val samples: {len(df_val):,}")

    X_tr, y_tr, scaler = preprocess(df_tr, feature_cols, fit_scaler=True)
    X_val, y_val, _ = preprocess(df_val, feature_cols, scaler=scaler)

    # ------------------------------------------------------------------
    # Step 5 – Baseline: LinearRegression
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 5 — Training baseline LinearRegression")
    print("=" * 60)
    lr = LinearRegression()
    lr.fit(X_tr, y_tr)
    lr_val_rmse = rmse(y_val, lr.predict(X_val))
    print(f"  → LinearRegression validation RMSE: {lr_val_rmse:.3f} cycles")

    # ------------------------------------------------------------------
    # Step 6 – Train RandomForestRegressor
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 6 — Training RandomForestRegressor (this may take ~60 s)")
    print("=" * 60)

    # n_estimators=150 gives a good variance/speed trade-off.
    # max_depth=15 prevents trees from memorising individual engine histories
    # (overfitting), while still capturing non-linear degradation patterns.
    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        random_state=42,
        n_jobs=-1,  # use all CPU cores
    )
    rf.fit(X_tr, y_tr)

    train_rmse = rmse(y_tr, rf.predict(X_tr))
    val_rmse = rmse(y_val, rf.predict(X_val))
    improvement = (lr_val_rmse - val_rmse) / lr_val_rmse * 100

    print(f"  → Train RMSE      : {train_rmse:.3f} cycles")
    print(f"  → Validation RMSE : {val_rmse:.3f} cycles")
    print(f"  → Improvement vs baseline: {improvement:.1f}%")

    # ------------------------------------------------------------------
    # Step 7 – Evaluate on the held-out NASA test set
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 7 — Evaluating on NASA test set (test_FD001.txt)")
    print("=" * 60)

    df_test_raw = load_test_with_rul(TEST_FILE, RUL_FILE)
    df_test, _ = engineer_features(df_test_raw)
    X_test, y_test, _ = preprocess(df_test, feature_cols, scaler=scaler)

    test_rmse = rmse(y_test, rf.predict(X_test))
    lr_test_rmse = rmse(y_test, lr.predict(X_test))
    test_improvement = (lr_test_rmse - test_rmse) / lr_test_rmse * 100

    print(f"  → LinearRegression test RMSE : {lr_test_rmse:.3f} cycles")
    print(f"  → RandomForest    test RMSE  : {test_rmse:.3f} cycles")
    print(f"  → Improvement vs baseline    : {test_improvement:.1f}%")

    # ------------------------------------------------------------------
    # Step 8 – Save artefacts
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 8 — Saving model, scaler, and feature list")
    print("=" * 60)

    joblib.dump(rf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(feature_cols, FEATURE_COLS_PATH)

    print(f"  → Model saved   : {MODEL_PATH}")
    print(f"  → Scaler saved  : {SCALER_PATH}")
    print(f"  → Features saved: {FEATURE_COLS_PATH}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE — Summary")
    print("=" * 60)
    print(f"  Train RMSE : {train_rmse:.3f} cycles")
    print(f"  Val RMSE   : {val_rmse:.3f} cycles")
    print(f"  Test RMSE  : {test_rmse:.3f} cycles")
    print(f"  Improvement: {test_improvement:.1f}% over LinearRegression baseline")
    print("=" * 60)
    print("  Run 'streamlit run app.py' to launch the dashboard.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
