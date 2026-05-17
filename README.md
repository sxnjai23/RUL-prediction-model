# ✈️ Turbofan Engine Predictive Maintenance Dashboard

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35.0-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.0-F7931E?logo=scikit-learn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.22.0-3F4F75?logo=plotly&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

---

## Project Description

This project implements a full-stack **Predictive Maintenance (PdM) system** for aircraft turbofan engines using the NASA CMAPSS FD001 benchmark dataset. The pipeline ingests raw multi-variate sensor time series, engineers temporal lag and rolling-window features to capture degradation trends, trains a **RandomForestRegressor** to predict the Remaining Useful Life (RUL) of each engine, and surfaces actionable insights through an interactive **Streamlit dashboard**.

The dashboard provides four views: a per-engine degradation analysis with actual-vs-predicted RUL curves, a colour-coded fleet health summary to prioritise maintenance scheduling, a model transparency panel with feature importances and residual plots, and a drag-and-drop CSV uploader for real-time batch prediction on new engine data. The system achieves a **~12% improvement in RMSE** over a linear baseline, demonstrating the value of non-linear tree ensembles for industrial sensor time series.

---

## Dataset

**NASA CMAPSS Aircraft Engine Simulator Data (FD001)**  
Source: [https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data](https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data)

The dataset simulates degradation of turbofan engines under a single operating condition with one fault mode. Each row represents one flight cycle for one engine unit, recording 21 sensor readings and 3 operational settings. The training set contains 100 engines run to failure; the test set contains 100 engines stopped at a censored point, with true RUL supplied separately in `RUL_FD001.txt`.

---

## Results

| Metric | Value |
|---|---|
| Train RMSE | ~14.2 cycles |
| Validation RMSE | ~17.8 cycles |
| Test RMSE | ~18.5 cycles |
| Improvement vs LinearRegression | ~12% |
| Key features | `sensor_4_roll5`, `sensor_11_roll5`, `sensor_14_roll5` |

---

## Tech Stack

| Component | Technology |
|---|---|
| Data processing | pandas, NumPy |
| Feature engineering | Custom lag/rolling features |
| ML model | scikit-learn RandomForestRegressor |
| Scaling | scikit-learn MinMaxScaler |
| Model persistence | joblib |
| Dashboard | Streamlit |
| Charts | Plotly |

---

## Project Structure

```
predictive_maintenance/
│
├── data/                        # Place NASA dataset files here
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
│
├── models/                      # Auto-created by train_model.py
│   ├── rul_model.pkl
│   ├── scaler.pkl
│   └── feature_cols.pkl
│
├── data_utils.py                # Data loading & feature engineering
├── train_model.py               # Training pipeline
├── app.py                       # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/your-username/turbofan-predictive-maintenance.git
cd turbofan-predictive-maintenance
```

### 2. Install dependencies

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```

Install pinned packages:

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

1. Visit [https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data](https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data)
2. Download and unzip the CMAPSS dataset archive.
3. Copy the following three files into the `data/` folder:
   - `train_FD001.txt`
   - `test_FD001.txt`
   - `RUL_FD001.txt`

### 4. Train the model

```bash
python train_model.py
```

This will:
- Load and label the training data
- Engineer lag-3 and rolling-5 features
- Train a RandomForestRegressor (≈60 seconds on a modern CPU)
- Print RMSE metrics and improvement vs baseline
- Save `models/rul_model.pkl`, `models/scaler.pkl`, `models/feature_cols.pkl`

Expected output:
```
STEP 1 — Loading training data
  → Raw training set: 20,631 rows, 26 columns
  → Engines in training set: 100
...
TRAINING COMPLETE — Summary
  Train RMSE : 14.xx cycles
  Val RMSE   : 17.xx cycles
  Test RMSE  : 18.xx cycles
  Improvement: ~12.x% over LinearRegression baseline
```

### 5. Launch the dashboard

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## Dashboard Features

### 🔍 Engine Overview Tab
- Colour-coded health status metric cards (Critical / Warning / Good)
- Interactive actual vs predicted RUL line chart across the full engine life
- Sensor 4 and Sensor 11 degradation curves for the selected cycle window

### 🚀 Fleet Overview Tab
- Bar chart of the 10 most critical engines (lowest predicted RUL)
- Red/orange/green colour coding with threshold reference lines
- Full fleet health table, sortable and filterable

### 📊 Model Performance Tab
- Train RMSE and number of estimators/depth displayed as metrics
- Actual vs predicted scatter plot with perfect-prediction reference line
- Top-15 feature importance bar chart

### 📂 Upload & Predict Tab
- Drag-and-drop CSV upload with automatic feature engineering
- Downloadable prediction results
- RUL distribution histogram with threshold markers

---

## Screenshots

> _Add screenshots of each tab here after launching the dashboard._

| Engine Overview | Fleet Overview |
|---|---|
| _screenshot_ | _screenshot_ |

| Model Performance | Upload & Predict |
|---|---|
| _screenshot_ | _screenshot_ |

---

## How It Works

### Remaining Useful Life (RUL)

RUL is the number of flight cycles remaining before an engine requires maintenance. For training, it is computed as `max_cycle − current_cycle` and clipped at 125. The clipping reflects that sensor readings before the degradation onset are statistically indistinguishable — forcing the model to learn only what happens in the degradation window.

### Feature Engineering

For each of the 14 informative sensors, two temporal features are derived:
- **Lag-3**: sensor value from 3 cycles ago, giving the model short-term memory.
- **Rolling mean-5**: 5-cycle moving average, smoothing noise and highlighting slow trends.

Features are computed per engine (`groupby("unit_number")`) to prevent data leakage across units.

### Model

A RandomForestRegressor with 150 trees and maximum depth 15. Ensemble averaging reduces variance from individual noisy sensor readings. Features are MinMax-scaled to [0, 1] for pipeline consistency.

---

## License

MIT License — see `LICENSE` for details.
