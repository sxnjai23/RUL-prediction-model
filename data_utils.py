from pathlib import Path
import numpy as np
import pandas as pd


COLUMN_NAMES: list[str] = (
    ["unit_number", "time_in_cycles"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


SELECTED_SENSORS: list[int] = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]

RUL_CLIP: int = 125


def load_cmapss_data(filepath: Path | str) -> pd.DataFrame:
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {filepath}\n"
            "Download from https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data "
            "and place in the data/ folder."
        )

    df = pd.read_csv(
        filepath,
        sep=r"\s+",
        header=None,
        engine="python",
    )

    # Drop trailing empty columns if they exist
    df.dropna(axis=1, how="all", inplace=True)

    # Assign human-readable names
    df.columns = COLUMN_NAMES[: len(df.columns)]

    # Ensure identifiers are plain integers for groupby operations
    df["unit_number"] = df["unit_number"].astype(int)
    df["time_in_cycles"] = df["time_in_cycles"].astype(int)

    return df


def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Compute each engine's total lifespan (the last recorded cycle)
    max_cycle = (
        df.groupby("unit_number")["time_in_cycles"]
        .max()
        .rename("max_cycle")
    )
    df = df.merge(max_cycle, on="unit_number")
    df["RUL"] = df["max_cycle"] - df["time_in_cycles"]
    df["RUL"] = df["RUL"].clip(upper=RUL_CLIP)

    df.drop(columns=["max_cycle"], inplace=True)
    return df


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()

    base_sensor_cols = [f"sensor_{i}" for i in SELECTED_SENSORS]
    new_feature_cols: list[str] = []

    for sensor_col in base_sensor_cols:
        lag_col = f"{sensor_col}_lag3"
        roll_col = f"{sensor_col}_roll5"

        # Lag: shift within each engine's time series
        df[lag_col] = df.groupby("unit_number")[sensor_col].shift(3)

        # Rolling mean: 5-cycle window, min_periods=1 avoids NaN at the start
        df[roll_col] = (
            df.groupby("unit_number")[sensor_col]
            .transform(lambda x: x.rolling(5, min_periods=1).mean())
        )

        new_feature_cols.extend([lag_col, roll_col])
    # Forward-fill lag features to handle NaNs from shifting, then fill any remaining NaNs with 0
    df[new_feature_cols] = df[new_feature_cols].ffill().fillna(0)

    # The full feature set = original selected sensors + engineered features
    feature_cols = base_sensor_cols + new_feature_cols
    return df, feature_cols


def preprocess(
    df: pd.DataFrame,
    feature_cols: list[str],
    scaler=None,
    fit_scaler: bool = False,
):
    from sklearn.preprocessing import MinMaxScaler

    X = df[feature_cols].values
    y = df["RUL"] if "RUL" in df.columns else None

    if scaler is None:
        scaler = MinMaxScaler()

    if fit_scaler:
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    return X_scaled, y, scaler
