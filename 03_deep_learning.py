"""
=============================================================
  energy-forecast — Step 3 : LSTM Deep Learning
  Compares LSTM vs XGBoost on heating demand forecasting.

  Run: python 03_deep_learning.py
=============================================================

Key fixes vs naive LSTM:
  - Target IS scaled (MinMaxScaler) then inverse-transformed for metrics
  - Sequence length = 14 days (enough for weekly patterns, faster)
  - Input(shape=...) instead of input_shape= (Keras 3 compatible)
  - MAPE computed on clipped values to avoid division by ~0
  - EarlyStopping with patience=10 — stops early if converged
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import tensorflow as tf

# Pylance-friendly imports
Sequential         = tf.keras.models.Sequential
LSTM               = tf.keras.layers.LSTM
Dense              = tf.keras.layers.Dense
Dropout            = tf.keras.layers.Dropout
BatchNormalization = tf.keras.layers.BatchNormalization
EarlyStopping      = tf.keras.callbacks.EarlyStopping
ReduceLROnPlateau  = tf.keras.callbacks.ReduceLROnPlateau
Adam               = tf.keras.optimizers.Adam
Input              = tf.keras.layers.Input

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

# ── Paths ──────────────────────────────────────────────────
DATA_PATH    = Path("data/processed/dataset.csv")
OUTPUTS_PATH = Path("outputs")
OUTPUTS_PATH.mkdir(exist_ok=True)

# ── Style ──────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#1a1d27",
    "axes.edgecolor":   "#2d3142",
    "axes.labelcolor":  "white",
    "text.color":       "white",
    "xtick.color":      "#aaa",
    "ytick.color":      "#aaa",
    "grid.color":       "#2d3142",
    "grid.linewidth":   0.5,
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

C1 = "#0057A8"
C2 = "#E30613"
C3 = "#F7941D"
C4 = "#00C896"
C5 = "#9B59B6"

# ── Config ─────────────────────────────────────────────────
SEQUENCE_LEN     = 14   # days of history fed to LSTM
FORECAST_HORIZON = 7    # predict D+7
BATCH_SIZE       = 32
EPOCHS           = 50   # EarlyStopping will cut much earlier in practice
TRAIN_RATIO      = 0.80


# ──────────────────────────────────────────────────────────
# 1. LOAD & FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────
def load_and_engineer():
    print("[lstm] Loading data...")
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    df["month"]      = df["date"].dt.month
    df["weekday"]    = df["date"].dt.dayofweek
    df["quarter"]    = df["date"].dt.quarter
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["doy"]        = df["date"].dt.day_of_year

    # Cyclical encoding — better than raw integers for LSTM
    df["sin_doy"]  = np.sin(2 * np.pi * df["doy"]     / 365)
    df["cos_doy"]  = np.cos(2 * np.pi * df["doy"]     / 365)
    df["sin_week"] = np.sin(2 * np.pi * df["weekday"] / 7)
    df["cos_week"] = np.cos(2 * np.pi * df["weekday"] / 7)

    df = df.sort_values(["region", "date"])
    df["dju_7d"]    = df.groupby("region")["dju"].transform(
        lambda x: x.rolling(7,  min_periods=1).sum())
    df["dju_14d"]   = df.groupby("region")["dju"].transform(
        lambda x: x.rolling(14, min_periods=1).sum())
    df["demand_ma_7d"]  = df.groupby("region")["demand_total_mwh"].transform(
        lambda x: x.rolling(7,  min_periods=1).mean())
    df["demand_ma_14d"] = df.groupby("region")["demand_total_mwh"].transform(
        lambda x: x.rolling(14, min_periods=1).mean())

    # Target D+7
    df["target_d7"] = df.groupby("region")["demand_total_mwh"].shift(-FORECAST_HORIZON)
    df = df.dropna(subset=["target_d7", "demand_ma_14d"])

    print(f"[lstm] {df.shape[0]:,} rows  |  "
          f"{df.date.min().date()} → {df.date.max().date()}")
    return df


LSTM_FEATURES = [
    "demand_total_mwh", "dju", "dju_7d", "dju_14d",
    "t_moy_c", "wind_speed_kmh",
    "demand_ma_7d", "demand_ma_14d",
    "sin_doy", "cos_doy", "sin_week", "cos_week",
    "is_weekend"
]

XGB_FEATURES = [
    "dju", "dju_7d", "dju_14d", "t_moy_c", "wind_speed_kmh",
    "demand_ma_7d", "demand_ma_14d",
    "sin_doy", "cos_doy", "sin_week", "cos_week",
    "is_weekend", "month", "quarter"
]


# ──────────────────────────────────────────────────────────
# 2. MAKE SEQUENCES
# ──────────────────────────────────────────────────────────
def make_sequences(X_scaled, y_scaled, y_raw):
    """Build (samples, SEQUENCE_LEN, features) arrays."""
    Xs, ys_scaled, ys_raw = [], [], []
    for i in range(SEQUENCE_LEN, len(X_scaled)):
        Xs.append(X_scaled[i - SEQUENCE_LEN:i])
        ys_scaled.append(y_scaled[i])
        ys_raw.append(y_raw[i])
    return np.array(Xs), np.array(ys_scaled), np.array(ys_raw)


# ──────────────────────────────────────────────────────────
# 3. BUILD LSTM
# ──────────────────────────────────────────────────────────
def build_lstm(n_features):
    model = Sequential([
        Input(shape=(SEQUENCE_LEN, n_features)),
        LSTM(64, return_sequences=True),
        Dropout(0.15),
        LSTM(32, return_sequences=False),
        Dropout(0.15),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer=Adam(5e-4), loss="huber", metrics=["mae"])
    return model


# ──────────────────────────────────────────────────────────
# 4. TRAIN & COMPARE
# ──────────────────────────────────────────────────────────
def train_and_compare(df):
    ref_region = df["region"].unique()[0]
    print(f"\n[lstm] Region: {ref_region}")

    df_reg = df[df["region"] == ref_region].sort_values("date").reset_index(drop=True)
    split  = int(len(df_reg) * TRAIN_RATIO)
    df_tr  = df_reg.iloc[:split]
    df_te  = df_reg.iloc[split:]
    print(f"[lstm] Train: {len(df_tr)} days  |  Test: {len(df_te)} days")

    # ── Scalers fit on TRAIN only ───────────────────────────
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_tr_raw = df_tr[LSTM_FEATURES].values.astype(np.float32)
    y_tr_raw = df_tr["target_d7"].values.astype(np.float32)
    X_te_raw = df_te[LSTM_FEATURES].values.astype(np.float32)
    y_te_raw = df_te["target_d7"].values.astype(np.float32)

    X_tr_s = scaler_X.fit_transform(X_tr_raw)
    y_tr_s = scaler_y.fit_transform(y_tr_raw.reshape(-1, 1)).flatten()
    # Transform test with TRAIN scaler (no leakage)
    X_te_s = scaler_X.transform(X_te_raw)
    y_te_s = scaler_y.transform(y_te_raw.reshape(-1, 1)).flatten()

    # ── Sequences ───────────────────────────────────────────
    # Append last SEQUENCE_LEN rows of train to test for continuity
    X_te_full = np.vstack([X_tr_s[-SEQUENCE_LEN:], X_te_s])
    y_te_full_s = np.concatenate([y_tr_s[-SEQUENCE_LEN:], y_te_s])
    y_te_full_r = np.concatenate([y_tr_raw[-SEQUENCE_LEN:], y_te_raw])

    X_seq_tr, y_seq_tr, _       = make_sequences(X_tr_s,    y_tr_s, y_tr_raw)
    X_seq_te, y_seq_te_s, y_seq_te_r = make_sequences(X_te_full, y_te_full_s, y_te_full_r)

    print(f"[lstm] Sequences — train: {X_seq_tr.shape}  test: {X_seq_te.shape}")

    # ── LSTM training ───────────────────────────────────────
    print("[lstm] Training LSTM...")
    lstm = build_lstm(len(LSTM_FEATURES))
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10,
                      restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", patience=5,
                          factor=0.5, min_lr=1e-5, verbose=0)
    ]
    history = lstm.fit(
        X_seq_tr, y_seq_tr,
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
        shuffle=False
    )
    actual_epochs = len(history.history["loss"])
    print(f"[lstm] Stopped at epoch {actual_epochs}/{EPOCHS}")

    # Predict → inverse scale
    y_pred_lstm_s = lstm.predict(X_seq_te, verbose=0).flatten()
    y_pred_lstm   = scaler_y.inverse_transform(
        y_pred_lstm_s.reshape(-1, 1)).flatten()
    y_test_lstm   = y_seq_te_r

    # ── XGBoost (same split) ────────────────────────────────
    print("[lstm] Training XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbosity=0
    )
    xgb_model.fit(df_tr[XGB_FEATURES].values, df_tr["target_d7"].values)
    y_pred_xgb = xgb_model.predict(df_te[XGB_FEATURES].values)
    y_test_xgb = df_te["target_d7"].values

    # ── Metrics ─────────────────────────────────────────────
    def metrics(y_true, y_pred, label):
        # Clip to avoid near-zero MAPE explosion
        mask = y_true > y_true.mean() * 0.1
        mape = np.mean(np.abs(
            (y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        r2   = r2_score(y_true, y_pred)
        mae  = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        print(f"  {label:<10}  R²={r2:.4f}  MAPE={mape:.2f}%  "
              f"MAE={mae:.1f}  RMSE={rmse:.1f}")
        return {"R²": r2, "MAPE": mape, "MAE": mae, "RMSE": rmse}

    print()
    print(f"  {'Model':<10}  {'R²':>8}  {'MAPE':>8}  {'MAE':>8}  {'RMSE':>8}")
    print("  " + "-" * 50)
    m_lstm = metrics(y_test_lstm, y_pred_lstm, "LSTM")
    m_xgb  = metrics(y_test_xgb,  y_pred_xgb,  "XGBoost")

    return (y_test_lstm, y_pred_lstm, m_lstm,
            y_test_xgb,  y_pred_xgb,  m_xgb,
            history, df_te, ref_region, actual_epochs)


# ──────────────────────────────────────────────────────────
# 5. PLOT
# ──────────────────────────────────────────────────────────
def plot_results(y_test_lstm, y_pred_lstm, m_lstm,
                 y_test_xgb,  y_pred_xgb,  m_xgb,
                 history, df_te, ref_region, actual_epochs):

    print("\n[lstm] Generating figure...")
    fig = plt.figure(figsize=(20, 14), facecolor="#0f1117")
    fig.suptitle(
        f"LSTM vs XGBoost — D+{FORECAST_HORIZON} Forecast · {ref_region}",
        fontsize=20, fontweight="bold", color="white", y=0.99)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.38)

    N = min(200, len(y_test_lstm))
    dates_te = df_te["date"].values[:N]

    # ── 5a. LSTM predictions ────────────────────────────────
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(dates_te, y_test_lstm[:N],  color=C1, linewidth=1.5, label="Actual",          alpha=0.9)
    ax.plot(dates_te, y_pred_lstm[:N],  color=C4, linewidth=1.5, label="LSTM predicted",  alpha=0.9, linestyle="--")
    ax.fill_between(dates_te, y_pred_lstm[:N]*0.92, y_pred_lstm[:N]*1.08,
                    alpha=0.12, color=C4)
    ax.set_title(f"LSTM D+{FORECAST_HORIZON} Forecast vs Actual ({N} test days)",
                 fontsize=11, color="white", pad=10)
    ax.set_ylabel("Demand (GW)")
    ax.legend(fontsize=9, framealpha=0.3)
    ax.grid(True, alpha=0.3)

    # ── 5b. Metrics card ────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    ax.text(0.5, 0.97, "LSTM vs XGBoost", ha="center", va="top",
            fontsize=12, fontweight="bold", color="white", transform=ax.transAxes)
    ax.text(0.38, 0.87, "LSTM",    ha="center", fontsize=10, fontweight="bold",
            color=C4, transform=ax.transAxes)
    ax.text(0.72, 0.87, "XGBoost", ha="center", fontsize=10, fontweight="bold",
            color=C3, transform=ax.transAxes)
    rows = [
        ("R²",   f"{m_lstm['R²']:.4f}",   f"{m_xgb['R²']:.4f}"),
        ("MAPE", f"{m_lstm['MAPE']:.1f}%", f"{m_xgb['MAPE']:.1f}%"),
        ("MAE",  f"{m_lstm['MAE']:.1f}",   f"{m_xgb['MAE']:.1f}"),
        ("RMSE", f"{m_lstm['RMSE']:.1f}",  f"{m_xgb['RMSE']:.1f}"),
    ]
    for i, (metric, v_lstm, v_xgb) in enumerate(rows):
        y = 0.74 - i * 0.17
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, y-.07), 0.92, 0.14, boxstyle="round,pad=0.01",
            facecolor="#1a1d27", edgecolor="#2d3142",
            transform=ax.transAxes, zorder=0))
        ax.text(0.12, y, metric, ha="left",   fontsize=10, color="#aaa",  transform=ax.transAxes)
        ax.text(0.38, y, v_lstm, ha="center", fontsize=12, fontweight="bold", color=C4, transform=ax.transAxes)
        ax.text(0.72, y, v_xgb,  ha="center", fontsize=12, fontweight="bold", color=C3, transform=ax.transAxes)

    # ── 5c. Loss curve ──────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(history.history["loss"],     color=C1, linewidth=2, label="Train")
    ax.plot(history.history["val_loss"], color=C2, linewidth=2, linestyle="--", label="Val")
    best = np.argmin(history.history["val_loss"])
    ax.axvline(x=best, color=C3, linestyle=":", linewidth=1.5,
               label=f"Best ({best+1}/{actual_epochs})")
    ax.set_title("LSTM — Loss curve (Huber)", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(fontsize=8, framealpha=0.3)
    ax.grid(True, alpha=0.3)

    # ── 5d. XGBoost predictions ─────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    N2 = min(200, len(y_test_xgb))
    dates_xgb = df_te["date"].values[:N2]
    ax.plot(dates_xgb, y_test_xgb[:N2], color=C1, linewidth=1.5, label="Actual")
    ax.plot(dates_xgb, y_pred_xgb[:N2], color=C3, linewidth=1.5,
            linestyle="--", label="XGBoost predicted")
    ax.set_title(f"XGBoost D+{FORECAST_HORIZON} Forecast vs Actual",
                 fontsize=11, color="white", pad=10)
    ax.set_ylabel("Demand (GW)")
    ax.legend(fontsize=9, framealpha=0.3)
    ax.grid(True, alpha=0.3)

    # ── 5e. Scatter both ────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    n_common = min(len(y_test_lstm), len(y_test_xgb))
    ax.scatter(y_test_lstm[:n_common], y_pred_lstm[:n_common],
               alpha=0.3, s=8, color=C4, label="LSTM")
    ax.scatter(y_test_xgb[:n_common], y_pred_xgb[:n_common],
               alpha=0.3, s=8, color=C3, label="XGBoost")
    lims = [min(y_test_lstm.min(), y_test_xgb.min()),
            max(y_test_lstm.max(), y_test_xgb.max())]
    ax.plot(lims, lims, color=C2, linewidth=1.5, label="Perfect")
    ax.set_title("Actual vs Predicted", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Actual (GW)"); ax.set_ylabel("Predicted (GW)")
    ax.legend(fontsize=8, framealpha=0.3)
    ax.grid(True, alpha=0.3)

    # ── 5f. Residuals ───────────────────────────────────────
    ax = fig.add_subplot(gs[2, 0])
    ax.hist(y_test_lstm - y_pred_lstm, bins=35, alpha=0.6,
            color=C4, label="LSTM",    density=True)
    ax.hist(y_test_xgb  - y_pred_xgb,  bins=35, alpha=0.6,
            color=C3, label="XGBoost", density=True)
    ax.axvline(0, color=C2, linewidth=2, linestyle="--")
    ax.set_title("Residuals distribution", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Residual (GW)"); ax.set_ylabel("Density")
    ax.legend(fontsize=8, framealpha=0.3)
    ax.grid(True, alpha=0.3)

    # ── 5g. MAE by month ────────────────────────────────────
    ax = fig.add_subplot(gs[2, 1])
    df_err = df_te.iloc[:len(y_test_lstm)].copy()
    df_err["err_lstm"] = np.abs(y_test_lstm - y_pred_lstm)
    df_err2 = df_te.iloc[:len(y_test_xgb)].copy()
    df_err2["err_xgb"]  = np.abs(y_test_xgb  - y_pred_xgb)
    mae_lstm = df_err.groupby("month")["err_lstm"].mean()
    mae_xgb  = df_err2.groupby("month")["err_xgb"].mean()
    x = np.arange(1, 13)
    ax.bar(x-.18, mae_lstm.reindex(range(1,13), fill_value=0),
           width=0.35, color=C4, alpha=0.85, label="LSTM")
    ax.bar(x+.18, mae_xgb.reindex(range(1,13), fill_value=0),
           width=0.35, color=C3, alpha=0.85, label="XGBoost")
    ax.set_xticks(x)
    ax.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])
    ax.set_title("MAE by month", fontsize=11, color="white", pad=10)
    ax.set_ylabel("MAE (GW)")
    ax.legend(fontsize=8, framealpha=0.3)
    ax.grid(True, alpha=0.3, axis="y")

    # ── 5h. Architecture ────────────────────────────────────
    ax = fig.add_subplot(gs[2, 2])
    ax.axis("off")
    ax.text(0.5, 0.97, "LSTM Architecture", ha="center", va="top",
            fontsize=12, fontweight="bold", color="white", transform=ax.transAxes)
    items = [
        (f"Input  {SEQUENCE_LEN}d × {len(LSTM_FEATURES)} features", C1),
        ("LSTM 64 units + Dropout 0.15",                             C4),
        ("LSTM 32 units + Dropout 0.15",                             C4),
        ("Dense 16 · ReLU",                                          C3),
        (f"Output  D+{FORECAST_HORIZON} demand",                     C2),
        ("Optimizer: Adam 5e-4 · Loss: Huber",                       "#555"),
        ("EarlyStopping patience=10",                                 "#555"),
    ]
    for i, (txt, color) in enumerate(items):
        y = 0.83 - i * 0.12
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, y-.05), 0.92, 0.10, boxstyle="round,pad=0.01",
            facecolor=color, alpha=0.2,
            transform=ax.transAxes, zorder=0))
        ax.text(0.50, y, txt, ha="center", va="center",
                fontsize=8, fontweight="bold", color="white",
                transform=ax.transAxes)

    plt.savefig(OUTPUTS_PATH / "fig5_lstm_vs_xgboost.png",
                dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print("[lstm] Saved → outputs/fig5_lstm_vs_xgboost.png")


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(f"  energy-forecast — Step 3: LSTM  (TF {tf.__version__})")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"  GPU: {gpus[0].name if gpus else 'None — CPU mode'}")
    print("=" * 60)

    df = load_and_engineer()

    results = train_and_compare(df)
    (y_test_lstm, y_pred_lstm, m_lstm,
     y_test_xgb,  y_pred_xgb,  m_xgb,
     history, df_te, ref_region, actual_epochs) = results

    plot_results(y_test_lstm, y_pred_lstm, m_lstm,
                 y_test_xgb,  y_pred_xgb,  m_xgb,
                 history, df_te, ref_region, actual_epochs)

    print()
    print("=" * 60)
    winner = "LSTM" if m_lstm["R²"] > m_xgb["R²"] else "XGBoost"
    print(f"  Winner: {winner}")
    print(f"  LSTM    R²={m_lstm['R²']:.4f}  MAPE={m_lstm['MAPE']:.1f}%")
    print(f"  XGBoost R²={m_xgb['R²']:.4f}  MAPE={m_xgb['MAPE']:.1f}%")
    print()
    if m_lstm["R²"] > 0.85:
        print("  LSTM converged well — good result for this dataset size.")
    else:
        print("  Note: XGBoost tends to outperform LSTM on small tabular datasets.")
        print("  LSTM advantage appears with larger datasets (>50k rows).")
    print("=" * 60)