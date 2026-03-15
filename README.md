# energy-forecast

> Heating energy demand forecasting using Machine Learning and Deep Learning.  
> XGBoost + LSTM · Interactive Streamlit dashboard · When2Heat dataset (EU, 2008–2022)

---

## Overview

This project demonstrates how operational time-series data combined with weather signals
(DJU — Heating Degree Days) can forecast daily heating energy demand with high accuracy,
and generate a delivery priority score per region.

**Key results**

| Model   | R²     | MAPE   | Notes                        |
|---------|--------|--------|------------------------------|
| XGBoost | 0.9912 | 8.2%   | Full feature set with lags   |
| LSTM    | 0.8309 | 24.2%  | Sequential model, D+7 target |

---

## Stack

- **Python 3.12**
- **XGBoost** — gradient boosting with demand lags + DJU features
- **TensorFlow / Keras** — stacked LSTM (64→32 units), Huber loss
- **Streamlit** — interactive dashboard with XGBoost vs LSTM comparison
- **pandas · numpy · scikit-learn · matplotlib · seaborn**

---

## Project structure

```
energy-forecast/
├── 01_ingest.py              # Download & prepare When2Heat → data/processed/dataset.csv
├── 02_model.py               # EDA + XGBoost training + 4 figures
├── 03_deep_learning.py       # LSTM training + XGBoost comparison + fig5
├── app.py                    # Streamlit interactive dashboard
├── requirements.txt
├── data/
│   ├── raw/                  # when2heat_raw.csv (not versioned)
│   └── processed/            # dataset.csv (not versioned)
├── notebooks/
│   └── demo.ipynb            # Full demo notebook
└── outputs/                  # PNG figures (not versioned)
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/<your-username>/energy-forecast.git
cd energy-forecast

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download & prepare data (~328 MB)
python 01_ingest.py

# 5. Train XGBoost + generate figures
python 02_model.py

# 6. Train LSTM + compare with XGBoost
python 03_deep_learning.py

# 7. Launch Streamlit dashboard
streamlit run app.py
# → open http://localhost:8501 in your browser
```

---

## Dataset

**When2Heat** — Open Power System Data  
Hourly heating demand profiles for 28 European countries (2008–2022).

- Direct: https://data.open-power-system-data.org/when2heat/latest/when2heat.csv
- Kaggle: https://www.kaggle.com/datasets/matthewjansen/when2heat-european-heating-demand-dataset

Place the file as `data/raw/when2heat_raw.csv` before running `01_ingest.py`.

---

## Key concepts

### DJU — Heating Degree Days

$$DJU = \max(0,\ 18°C - T_{mean})$$

Primary predictor of heating demand. Used by gas distributors to anticipate
consumption and plan deliveries.

### Delivery urgency score

```python
score = (dju_7d * 0.5 + demand_ma_7d / demand_max * 30 - is_weekend * 5).clip(0, 100)
```

Regions scoring above 40 are flagged for priority delivery scheduling.

---

## Architecture

```
When2Heat (raw CSV)
        ↓  01_ingest.py
data/processed/dataset.csv
        ↓  02_model.py / 03_deep_learning.py
XGBoost + LSTM models
        ↓  app.py
Streamlit dashboard → http://localhost:8501
```

---

## Notes

- `data/` and `outputs/` are excluded from version control (.gitignore)
- LSTM training is cached by Streamlit after the first run
- GPU automatically used if CUDA is available
