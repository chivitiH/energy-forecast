"""
=============================================================
  energy-forecast — Streamlit Interactive Dashboard
  XGBoost vs LSTM — side by side comparison
  Run: streamlit run app.py
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'       # silence TF startup logs
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true' # avoid GPU memory pre-allocation
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
Sequential         = tf.keras.models.Sequential
LSTM               = tf.keras.layers.LSTM
Dense              = tf.keras.layers.Dense
Dropout            = tf.keras.layers.Dropout
EarlyStopping      = tf.keras.callbacks.EarlyStopping
ReduceLROnPlateau  = tf.keras.callbacks.ReduceLROnPlateau
Adam               = tf.keras.optimizers.Adam
Input              = tf.keras.layers.Input
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Energy Forecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = Path("data/processed/dataset.csv")

C1="#0057A8"; C2="#E30613"; C3="#F7941D"; C4="#00C896"; C5="#9B59B6"
COLORS = [C1, C2, C3, C4, C5]

plt.rcParams.update({
    "figure.facecolor":"#0f1117","axes.facecolor":"#1a1d27",
    "axes.edgecolor":"#2d3142","axes.labelcolor":"white",
    "text.color":"white","xtick.color":"#aaa","ytick.color":"#aaa",
    "grid.color":"#2d3142","grid.linewidth":0.5,
    "axes.spines.top":False,"axes.spines.right":False,
})

SEQUENCE_LEN  = 14
FORECAST_H    = 7
TRAIN_RATIO   = 0.80

LSTM_FEATURES = [
    "demand_total_mwh","dju","dju_7d","dju_14d",
    "t_moy_c","wind_speed_kmh",
    "demand_ma_7d","demand_ma_14d",
    "sin_doy","cos_doy","sin_week","cos_week","is_weekend"
]
XGB_FEATURES = [
    "dju","dju_7d","dju_14d","t_moy_c","wind_speed_kmh",
    "demand_ma_7d","demand_ma_14d",
    "sin_doy","cos_doy","sin_week","cos_week",
    "is_weekend","month","quarter"
]

# ── Load & engineer ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df["year"]       = df["date"].dt.year
    df["month"]      = df["date"].dt.month
    df["weekday"]    = df["date"].dt.dayofweek
    df["quarter"]    = df["date"].dt.quarter
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["doy"]        = df["date"].dt.day_of_year
    df["sin_doy"]    = np.sin(2*np.pi*df["doy"]/365)
    df["cos_doy"]    = np.cos(2*np.pi*df["doy"]/365)
    df["sin_week"]   = np.sin(2*np.pi*df["weekday"]/7)
    df["cos_week"]   = np.cos(2*np.pi*df["weekday"]/7)
    df["season"]     = df["month"].map({
        12:"Winter",1:"Winter",2:"Winter",
        3:"Spring",4:"Spring",5:"Spring",
        6:"Summer",7:"Summer",8:"Summer",
        9:"Autumn",10:"Autumn",11:"Autumn"})
    df = df.sort_values(["region","date"])
    df["dju_7d"]     = df.groupby("region")["dju"].transform(lambda x: x.rolling(7, min_periods=1).sum())
    df["dju_14d"]    = df.groupby("region")["dju"].transform(lambda x: x.rolling(14,min_periods=1).sum())
    for lag in [1,2,7,14]:
        df[f"demand_lag_{lag}d"] = df.groupby("region")["demand_total_mwh"].shift(lag)
    df["demand_ma_7d"]  = df.groupby("region")["demand_total_mwh"].transform(lambda x: x.rolling(7, min_periods=1).mean())
    df["demand_ma_14d"] = df.groupby("region")["demand_total_mwh"].transform(lambda x: x.rolling(14,min_periods=1).mean())
    df["target_d7"]     = df.groupby("region")["demand_total_mwh"].shift(-FORECAST_H)
    df["urgency_score"] = (
        df["dju_7d"]*0.5 +
        df["demand_ma_7d"]/df["demand_total_mwh"].max()*30 +
        df["is_weekend"]*(-5)
    ).clip(0,100).round(1)
    return df.dropna(subset=["demand_lag_14d","target_d7","demand_ma_14d"])


# ── Train XGBoost ───────────────────────────────────────────
@st.cache_resource
def train_xgboost(_df):
    le = LabelEncoder()
    df = _df.copy()
    df["region_enc"] = le.fit_transform(df["region"])
    FEAT = ["region_enc","month","weekday","quarter","is_weekend",
            "dju","dju_7d","dju_14d","t_moy_c","wind_speed_kmh",
            "demand_lag_1d","demand_lag_2d","demand_lag_7d","demand_lag_14d","demand_ma_7d"]
    df = df.sort_values(["date","region"]).reset_index(drop=True)
    X, y = df[FEAT].values, df["demand_total_mwh"].values
    tscv = TimeSeriesSplit(n_splits=5)
    tr, te = list(tscv.split(X))[-1]
    model = xgb.XGBRegressor(n_estimators=400,max_depth=6,learning_rate=0.05,
                              subsample=0.8,colsample_bytree=0.8,random_state=42,
                              n_jobs=-1,verbosity=0)
    model.fit(X[tr],y[tr],verbose=False)
    y_pred = model.predict(X[te])
    y_test = y[te]
    mape = np.mean(np.abs((y_test-y_pred)/(y_test+1e-6)))*100
    return model, le, FEAT, {
        "R²":r2_score(y_test,y_pred),
        "MAPE":mape,
        "MAE":mean_absolute_error(y_test,y_pred),
        "RMSE":np.sqrt(mean_squared_error(y_test,y_pred))
    }


# ── Train LSTM ──────────────────────────────────────────────
def make_sequences(X_s, y_s, y_raw):
    Xs, ys, yr = [], [], []
    for i in range(SEQUENCE_LEN, len(X_s)):
        Xs.append(X_s[i-SEQUENCE_LEN:i])
        ys.append(y_s[i])
        yr.append(y_raw[i])
    return np.array(Xs), np.array(ys), np.array(yr)

@st.cache_resource
def train_lstm(_df):
    ref = _df["region"].unique()[0]
    df_reg = _df[_df["region"]==ref].sort_values("date").reset_index(drop=True)
    split  = int(len(df_reg)*TRAIN_RATIO)
    df_tr, df_te = df_reg.iloc[:split], df_reg.iloc[split:]

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_tr_s = scaler_X.fit_transform(df_tr[LSTM_FEATURES].values.astype(np.float32))
    y_tr_r = df_tr["target_d7"].values.astype(np.float32)
    y_tr_s = scaler_y.fit_transform(y_tr_r.reshape(-1,1)).flatten()
    X_te_s = scaler_X.transform(df_te[LSTM_FEATURES].values.astype(np.float32))
    y_te_r = df_te["target_d7"].values.astype(np.float32)

    X_te_full = np.vstack([X_tr_s[-SEQUENCE_LEN:], X_te_s])
    y_te_full_s = np.concatenate([y_tr_s[-SEQUENCE_LEN:],
                                   scaler_y.transform(y_te_r.reshape(-1,1)).flatten()])
    y_te_full_r = np.concatenate([y_tr_r[-SEQUENCE_LEN:], y_te_r])

    X_seq_tr, y_seq_tr, _ = make_sequences(X_tr_s, y_tr_s, y_tr_r)
    X_seq_te, _, y_seq_te_r = make_sequences(X_te_full, y_te_full_s, y_te_full_r)

    model = Sequential([
        Input(shape=(SEQUENCE_LEN, len(LSTM_FEATURES))),
        LSTM(64, return_sequences=True),
        Dropout(0.15),
        LSTM(32),
        Dropout(0.15),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer=Adam(5e-4), loss="huber", metrics=["mae"])
    cbs = [EarlyStopping(patience=10, restore_best_weights=True, verbose=0),
           ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-5, verbose=0)]
    history = model.fit(X_seq_tr, y_seq_tr, validation_split=0.15,
                        epochs=50, batch_size=32, callbacks=cbs,
                        verbose=0, shuffle=False)

    y_pred_s = model.predict(X_seq_te, verbose=0).flatten()
    y_pred   = scaler_y.inverse_transform(y_pred_s.reshape(-1,1)).flatten()
    y_test   = y_seq_te_r
    mask     = y_test > y_test.mean()*0.1
    mape     = np.mean(np.abs((y_test[mask]-y_pred[mask])/y_test[mask]))*100

    metrics = {
        "R²":  r2_score(y_test, y_pred),
        "MAPE":mape,
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE":np.sqrt(mean_squared_error(y_test, y_pred))
    }
    epochs_run = len(history.history["loss"])
    return model, scaler_X, scaler_y, metrics, y_test, y_pred, history, df_te, epochs_run


# ── Helpers ─────────────────────────────────────────────────
def metric_delta(val_lstm, val_xgb, higher_better=True):
    """Return delta string and color for st.metric."""
    diff = val_lstm - val_xgb
    if higher_better:
        color = "normal" if diff >= 0 else "inverse"
        sign  = "+" if diff >= 0 else ""
    else:
        color = "normal" if diff <= 0 else "inverse"
        sign  = "+" if diff >= 0 else ""
    return f"{sign}{diff:.2f}", color


# ════════════════════════════════════════════════════════════
#  MAIN APP
# ════════════════════════════════════════════════════════════
if not DATA_PATH.exists():
    st.error(f"Dataset not found: `{DATA_PATH}` — run `python 01_ingest.py` first.")
    st.stop()

df = load_data()

# ── Sidebar ─────────────────────────────────────────────────
st.sidebar.title("⚡ Energy Forecast")
st.sidebar.markdown("---")

regions  = sorted(df["region"].unique())
min_date = df["date"].min().date()
max_date = df["date"].max().date()

st.sidebar.subheader("🗺️ Region")
region = st.sidebar.selectbox("Select region", regions)

st.sidebar.subheader("📅 Period")
d_from = st.sidebar.date_input("From", value=min_date, min_value=min_date, max_value=max_date)
d_to   = st.sidebar.date_input("To",   value=max_date, min_value=min_date, max_value=max_date)

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 Models")
run_lstm = st.sidebar.checkbox("Enable LSTM comparison", value=True,
                                help="First load takes ~2–4 min (cached after)")

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Show sections")
show_breakdown = st.sidebar.checkbox("Demand breakdown", value=True)
show_heatmap   = st.sidebar.checkbox("DJU heatmap",      value=True)
show_urgency   = st.sidebar.checkbox("Urgency scores",   value=True)

st.sidebar.markdown("---")
st.sidebar.caption(f"{df.shape[0]:,} rows · {df.region.nunique()} regions")
st.sidebar.caption(f"{min_date} → {max_date}")

# ── Filter ───────────────────────────────────────────────────
df_reg = df[
    (df["region"]==region) &
    (df["date"] >= pd.Timestamp(d_from)) &
    (df["date"] <= pd.Timestamp(d_to))
].copy()

# ── Header ───────────────────────────────────────────────────
st.title("⚡ Heating Energy Demand Forecast")
st.markdown(f"**Region:** `{region}`  ·  **Period:** `{d_from}` → `{d_to}`  ·  **{len(df_reg):,} days**")
st.markdown("---")

# ── KPIs ─────────────────────────────────────────────────────
k1,k2,k3,k4,k5 = st.columns(5)
k1.metric("Avg Demand",   f"{df_reg.demand_total_mwh.mean():.1f} GW")
k2.metric("Max Demand",   f"{df_reg.demand_total_mwh.max():.1f} GW")
k3.metric("Avg DJU",      f"{df_reg.dju.mean():.1f}")
k4.metric("Avg Temp",     f"{df_reg.t_moy_c.mean():.1f} °C")
k5.metric("Urgency Score",f"{df_reg.urgency_score.mean():.0f}/100")
st.markdown("---")

# ── Demand time series ───────────────────────────────────────
st.subheader("📈 Demand over time")
fig, ax = plt.subplots(figsize=(14,4), facecolor="#0f1117")
ax.fill_between(df_reg["date"], df_reg["demand_total_mwh"], alpha=0.2, color=C1)
ax.plot(df_reg["date"], df_reg["demand_total_mwh"], color=C1, linewidth=1, label="Actual")
ax.plot(df_reg["date"], df_reg["demand_ma_7d"],     color=C3, linewidth=1.5, linestyle="--", label="7-day MA")
ax.axhline(df_reg["demand_total_mwh"].quantile(0.8), color=C2, linestyle=":", linewidth=1, label="P80")
ax.set_ylabel("Demand (GW)"); ax.legend(fontsize=8, framealpha=0.3); ax.grid(True, alpha=0.3)
st.pyplot(fig, width='stretch'); plt.close()
st.markdown("---")

# ── Train models ─────────────────────────────────────────────
with st.spinner("Training XGBoost..."):
    xgb_model, le, XGB_FEAT, m_xgb = train_xgboost(df)

if run_lstm:
    with st.spinner("Training LSTM (cached after first run — ~2–4 min)..."):
        lstm_model, scaler_X, scaler_y, m_lstm, y_test_lstm, y_pred_lstm, \
            history, df_te_lstm, epochs_run = train_lstm(df)

# ── Model comparison header ───────────────────────────────────
st.subheader("🤖 Model Comparison — XGBoost vs LSTM")

if run_lstm:
    # Metrics side by side
    cols = st.columns(4)
    metrics_def = [
        ("R²",   m_lstm["R²"],   m_xgb["R²"],   True,  ".4f", ""),
        ("MAPE", m_lstm["MAPE"], m_xgb["MAPE"], False, ".1f", "%"),
        ("MAE",  m_lstm["MAE"],  m_xgb["MAE"],  False, ".0f", " GW"),
        ("RMSE", m_lstm["RMSE"], m_xgb["RMSE"], False, ".0f", " GW"),
    ]
    for col, (name, v_lstm, v_xgb, hb, fmt, unit) in zip(cols, metrics_def):
        delta_str, delta_type = metric_delta(v_lstm, v_xgb, higher_better=hb)
        col.metric(
            label=f"{name}  (LSTM vs XGB)",
            value=f"{v_lstm:{fmt}}{unit}",
            delta=f"LSTM {delta_str}{unit} vs XGBoost",
            delta_color=delta_type
        )
    st.caption(f"LSTM trained on region `{df['region'].unique()[0]}` · "
               f"stopped at epoch {epochs_run}/50 · sequence={SEQUENCE_LEN}d · D+{FORECAST_H} forecast")
else:
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("R²",   f"{m_xgb['R²']:.4f}")
    c2.metric("MAPE", f"{m_xgb['MAPE']:.1f}%")
    c3.metric("MAE",  f"{m_xgb['MAE']:.0f} GW")
    c4.metric("RMSE", f"{m_xgb['RMSE']:.0f} GW")

st.markdown("---")

# ── Forecast charts side by side ─────────────────────────────
if run_lstm:
    st.subheader(f"📉 D+{FORECAST_H} Forecast — side by side")
    col_xgb, col_lstm = st.columns(2)

    # XGBoost forecast on selected region/period
    df_pred = df_reg.copy()
    df_pred["region_enc"] = le.transform(df_pred["region"])
    valid = df_pred[XGB_FEAT].notna().all(axis=1)
    df_pred = df_pred[valid]
    if len(df_pred) > 0:
        df_pred["xgb_pred"] = xgb_model.predict(df_pred[XGB_FEAT].values)

    with col_xgb:
        st.markdown(f"**XGBoost** — R²={m_xgb['R²']:.4f}")
        fig, ax = plt.subplots(figsize=(7,4), facecolor="#0f1117")
        if len(df_pred) > 0:
            ax.plot(df_pred["date"], df_pred["demand_total_mwh"],
                    color=C1, linewidth=1.2, label="Actual")
            ax.plot(df_pred["date"], df_pred["xgb_pred"],
                    color=C3, linewidth=1.2, linestyle="--", label="XGBoost")
        ax.set_ylabel("Demand (GW)"); ax.legend(fontsize=8, framealpha=0.3)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, width='stretch'); plt.close()

    with col_lstm:
        st.markdown(f"**LSTM** — R²={m_lstm['R²']:.4f}")
        fig, ax = plt.subplots(figsize=(7,4), facecolor="#0f1117")
        N = min(200, len(y_test_lstm))
        dates_l = df_te_lstm["date"].values[:N]
        ax.plot(dates_l, y_test_lstm[:N],  color=C1, linewidth=1.2, label="Actual")
        ax.plot(dates_l, y_pred_lstm[:N],  color=C4, linewidth=1.2,
                linestyle="--", label="LSTM")
        ax.fill_between(dates_l, y_pred_lstm[:N]*0.92, y_pred_lstm[:N]*1.08,
                        alpha=0.12, color=C4)
        ax.set_ylabel("Demand (GW)"); ax.legend(fontsize=8, framealpha=0.3)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, width='stretch'); plt.close()

    # Loss curve + scatter
    with st.expander("📊 LSTM training details"):
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6,3.5), facecolor="#0f1117")
            ax.plot(history.history["loss"],     color=C1, linewidth=2, label="Train loss")
            ax.plot(history.history["val_loss"], color=C2, linewidth=2,
                    linestyle="--", label="Val loss")
            best = np.argmin(history.history["val_loss"])
            ax.axvline(best, color=C3, linestyle=":", linewidth=1.5,
                       label=f"Best epoch {best+1}")
            ax.set_title("Loss curve (Huber)", color="white")
            ax.set_xlabel("Epoch"); ax.legend(fontsize=8, framealpha=0.3)
            ax.grid(True, alpha=0.3)
            st.pyplot(fig, width='stretch'); plt.close()
        with c2:
            fig, ax = plt.subplots(figsize=(6,3.5), facecolor="#0f1117")
            ax.scatter(y_test_lstm, y_pred_lstm, alpha=0.3, s=6, color=C4, label="LSTM")
            lims = [y_test_lstm.min(), y_test_lstm.max()]
            ax.plot(lims, lims, color=C2, linewidth=1.5, label="Perfect")
            ax.set_title("Actual vs Predicted", color="white")
            ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
            ax.legend(fontsize=8, framealpha=0.3); ax.grid(True, alpha=0.3)
            st.pyplot(fig, width='stretch'); plt.close()

else:
    # XGBoost only forecast
    st.subheader("📉 XGBoost Forecast")
    df_pred = df_reg.copy()
    df_pred["region_enc"] = le.transform(df_pred["region"])
    valid = df_pred[XGB_FEAT].notna().all(axis=1)
    df_pred = df_pred[valid]
    if len(df_pred) > 0:
        df_pred["xgb_pred"] = xgb_model.predict(df_pred[XGB_FEAT].values)
        fig, ax = plt.subplots(figsize=(14,4), facecolor="#0f1117")
        ax.plot(df_pred["date"], df_pred["demand_total_mwh"],
                color=C1, linewidth=1.2, label="Actual")
        ax.plot(df_pred["date"], df_pred["xgb_pred"],
                color=C3, linewidth=1.2, linestyle="--", label="XGBoost D+7")
        ax.set_ylabel("Demand (GW)"); ax.legend(fontsize=8, framealpha=0.3)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, width='stretch'); plt.close()

st.markdown("---")

# ── Demand breakdown ─────────────────────────────────────────
if show_breakdown:
    st.subheader("🏗️ Demand breakdown by building type")
    monthly = df_reg.groupby("month")[
        ["demand_sfh_mwh","demand_mfh_mwh","demand_com_mwh","demand_dhw_mwh"]].mean()
    mois = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    labels = ["Single-family","Multi-family","Commercial","Hot water"]
    fig, ax = plt.subplots(figsize=(10,4), facecolor="#0f1117")
    bottom = np.zeros(12)
    for col, lbl, color in zip(monthly.columns, labels, [C1,C3,C4,C5]):
        ax.bar(range(1,13), monthly[col], bottom=bottom,
               label=lbl, color=color, alpha=0.85, width=0.7)
        bottom += monthly[col].values
    ax.set_xticks(range(1,13)); ax.set_xticklabels(mois)
    ax.set_ylabel("GW/day"); ax.legend(fontsize=8, framealpha=0.3)
    ax.grid(True, alpha=0.3, axis="y")
    st.pyplot(fig, width='stretch'); plt.close()
    st.markdown("---")

# ── DJU heatmap ──────────────────────────────────────────────
if show_heatmap:
    st.subheader("🌡️ DJU heatmap (year × month)")
    hm = df_reg.groupby(["year","month"])["dju"].mean().unstack()
    hm.columns = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    fig, ax = plt.subplots(figsize=(14, max(3, len(hm)*0.5)), facecolor="#0f1117")
    sns.heatmap(hm, ax=ax, cmap="RdYlBu_r", annot=True, fmt=".0f",
                linewidths=0.3, linecolor="#0f1117",
                cbar_kws={"label":"Avg DJU"}, annot_kws={"size":7})
    ax.set_title(f"Monthly avg DJU — {region}", color="white", pad=10)
    st.pyplot(fig, width='stretch'); plt.close()
    st.markdown("---")

# ── Urgency scores ───────────────────────────────────────────
if show_urgency:
    st.subheader("🚨 Delivery urgency score — all regions (last 30 days)")
    latest  = df.sort_values("date").groupby("region").tail(30)
    reg_urg = latest.groupby("region")["urgency_score"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8,3), facecolor="#0f1117")
    bars = ax.bar(reg_urg.index, reg_urg.values,
                  color=[C2 if v>40 else C3 if v>20 else C4 for v in reg_urg.values],
                  alpha=0.85, width=0.5)
    ax.axhline(40, color=C2, linestyle="--", linewidth=1.5, label="Alert (40)")
    ax.axhline(20, color=C3, linestyle=":",  linewidth=1,   label="Watch (20)")
    for bar, val in zip(bars, reg_urg.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                f"{val:.0f}", ha="center", fontsize=10, color="white", fontweight="bold")
    ax.set_ylabel("Score (0–100)"); ax.set_ylim(0,70)
    ax.legend(fontsize=8, framealpha=0.3); ax.grid(True, alpha=0.3, axis="y")
    st.pyplot(fig, width='stretch'); plt.close()

# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.caption("energy-forecast · XGBoost + LSTM · When2Heat · Open Power System Data")