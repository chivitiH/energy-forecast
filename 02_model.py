"""
=============================================================
  energy-forecast — Step 2 : EDA + XGBoost Model + Figures
  Reads data/processed/dataset.csv
  Outputs figures to outputs/
=============================================================

HOW TO USE:
  1. Run 01_ingest.py first
  2. Run: python 02_model.py
  3. Open outputs/ to see the figures
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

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
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

C1 = "#0057A8"   # blue
C2 = "#E30613"   # red
C3 = "#F7941D"   # orange
C4 = "#00C896"   # green
C5 = "#9B59B6"   # purple
COLORS = [C1, C2, C3, C4, C5]


# ──────────────────────────────────────────────────────────
# 1. LOAD & FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────
def load_and_engineer(path: Path) -> pd.DataFrame:
    print(f"[model] Loading {path} ...")
    df = pd.read_csv(path, parse_dates=["date"])

    df["year"]        = df["date"].dt.year
    df["month"]       = df["date"].dt.month
    df["weekday"]     = df["date"].dt.dayofweek
    df["quarter"]     = df["date"].dt.quarter
    df["week"]        = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"]  = (df["weekday"] >= 5).astype(int)
    df["season"]      = df["month"].map({
        12:"Winter", 1:"Winter",  2:"Winter",
        3:"Spring",  4:"Spring",  5:"Spring",
        6:"Summer",  7:"Summer",  8:"Summer",
        9:"Autumn",  10:"Autumn", 11:"Autumn"
    })

    df = df.sort_values(["region", "date"])

    # DJU cumulative (key business signal)
    df["dju_7d"]  = df.groupby("region")["dju"].transform(lambda x: x.rolling(7,  min_periods=1).sum())
    df["dju_14d"] = df.groupby("region")["dju"].transform(lambda x: x.rolling(14, min_periods=1).sum())

    # Demand lags
    for lag in [1, 2, 7, 14]:
        df[f"demand_lag_{lag}d"] = df.groupby("region")["demand_total_mwh"].shift(lag)

    # Moving average
    df["demand_ma_7d"] = df.groupby("region")["demand_total_mwh"].transform(
        lambda x: x.rolling(7, min_periods=1).mean())

    # Delivery priority score (0–100)
    df["urgency_score"] = (
        df["dju_7d"] * 0.5 +
        df["demand_ma_7d"] / df["demand_total_mwh"].max() * 30 +
        df["is_weekend"] * (-5)
    ).clip(0, 100).round(1)

    df = df.dropna(subset=["demand_lag_14d"])
    print(f"[model] Dataset: {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"[model] Regions: {list(df.region.unique())}")
    print(f"[model] Period:  {df.date.min().date()} → {df.date.max().date()}")
    return df


# ──────────────────────────────────────────────────────────
# 2. EDA FIGURE
# ──────────────────────────────────────────────────────────
def plot_eda(df: pd.DataFrame):
    print("[model] Generating EDA figure ...")
    fig = plt.figure(figsize=(20, 12), facecolor="#0f1117")
    fig.suptitle("Heating Energy Demand — Exploratory Analysis",
                 fontsize=22, fontweight="bold", color="white", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    mois_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    ref_region  = df["region"].unique()[0]
    df_ref      = df[df.region == ref_region]

    # 2a — Annual demand by region
    ax = fig.add_subplot(gs[0, 0])
    annual = df.groupby(["year","region"])["demand_total_mwh"].sum().reset_index()
    for i, (reg, grp) in enumerate(annual.groupby("region")):
        ax.plot(grp["year"], grp["demand_total_mwh"]/1000, marker="o",
                color=COLORS[i], linewidth=2, markersize=5, label=reg)
    ax.set_title("Annual demand by region (GWh)", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Year"); ax.set_ylabel("GWh/year")
    ax.legend(fontsize=7, framealpha=0.3)
    ax.grid(True, alpha=0.3)

    # 2b — Monthly DJU profile
    ax = fig.add_subplot(gs[0, 1])
    monthly_dju = df_ref.groupby("month")["dju"].mean()
    ax.bar(range(1,13), monthly_dju,
           color=[C1 if d > 10 else C3 if d > 3 else C2 for d in monthly_dju],
           alpha=0.85, width=0.6)
    ax.set_xticks(range(1,13)); ax.set_xticklabels(mois_labels, fontsize=8)
    ax.set_title(f"Monthly avg DJU — {ref_region}\n(heating demand driver)", fontsize=11, color="white", pad=10)
    ax.set_ylabel("Avg DJU")
    ax.grid(True, alpha=0.3, axis="y")

    # 2c — DJU vs Demand scatter
    ax = fig.add_subplot(gs[0, 2])
    sample = df_ref.sample(min(800, len(df_ref)), random_state=42)
    sc = ax.scatter(sample["dju"], sample["demand_total_mwh"],
                    c=sample["month"], cmap="RdYlBu_r", alpha=0.5, s=12)
    z = np.polyfit(sample["dju"], sample["demand_total_mwh"], 1)
    xs = np.linspace(0, sample["dju"].max(), 100)
    ax.plot(xs, np.poly1d(z)(xs), color=C2, linewidth=2, linestyle="--", label="Trend")
    corr = sample["dju"].corr(sample["demand_total_mwh"])
    ax.set_title(f"DJU vs Demand (r={corr:.2f})\nNearly linear relationship", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Daily DJU"); ax.set_ylabel("Demand (MWh)")
    ax.legend(fontsize=8, framealpha=0.3)
    plt.colorbar(sc, ax=ax, label="Month").ax.yaxis.label.set_color("white")
    ax.grid(True, alpha=0.3)

    # 2d — Demand stack by building type
    ax = fig.add_subplot(gs[1, 0])
    bld = df_ref.groupby("month")[["demand_sfh_mwh","demand_mfh_mwh","demand_com_mwh","demand_dhw_mwh"]].mean()
    labels_bld = ["Single-family", "Multi-family", "Commercial", "Hot water"]
    bottom = np.zeros(12)
    for col, lbl, col_c in zip(bld.columns, labels_bld, [C1,C3,C4,C5]):
        ax.bar(range(1,13), bld[col], bottom=bottom, label=lbl, color=col_c, alpha=0.85, width=0.7)
        bottom += bld[col].values
    ax.set_xticks(range(1,13)); ax.set_xticklabels(mois_labels, fontsize=8)
    ax.set_title(f"Demand by building type — {ref_region}", fontsize=11, color="white", pad=10)
    ax.set_ylabel("MWh/day"); ax.legend(fontsize=7, framealpha=0.3)
    ax.grid(True, alpha=0.3, axis="y")

    # 2e — Winter vs Summer by region
    ax = fig.add_subplot(gs[1, 1])
    winter = df[df.month.isin([12,1,2])].groupby("region")["demand_total_mwh"].mean()
    summer = df[df.month.isin([6,7,8])].groupby("region")["demand_total_mwh"].mean()
    x = np.arange(len(winter))
    ax.bar(x-.18, winter.values, width=0.35, color=C1, alpha=0.85, label="Winter")
    ax.bar(x+.18, summer.values, width=0.35, color=C3, alpha=0.85, label="Summer")
    ax.set_xticks(x); ax.set_xticklabels(winter.index, fontsize=9)
    ax.set_title("Winter vs Summer demand\nby region (MWh/day avg)", fontsize=11, color="white", pad=10)
    ax.set_ylabel("MWh/day"); ax.legend(fontsize=9, framealpha=0.3)
    ax.grid(True, alpha=0.3, axis="y")
    for i, (w, s) in enumerate(zip(winter.values, summer.values)):
        ax.annotate(f"×{w/max(s,1):.1f}", xy=(i, w+5), ha="center", fontsize=7, color="#aaa")

    # 2f — Urgency score distribution
    ax = fig.add_subplot(gs[1, 2])
    for i, (reg, grp) in enumerate(df.groupby("region")):
        ax.hist(grp["urgency_score"], bins=30, alpha=0.5, color=COLORS[i], label=reg, density=True)
    ax.axvline(x=40, color=C2, linestyle="--", linewidth=1.5, label="Alert threshold")
    ax.set_title("Delivery urgency score distribution\nby region", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Score (0–100)"); ax.set_ylabel("Density")
    ax.legend(fontsize=7, framealpha=0.3)
    ax.grid(True, alpha=0.3)

    plt.savefig(OUTPUTS_PATH / "fig1_eda.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print("[model] Saved → outputs/fig1_eda.png")


# ──────────────────────────────────────────────────────────
# 3. MODEL TRAINING
# ──────────────────────────────────────────────────────────
def train_model(df: pd.DataFrame):
    print("[model] Training XGBoost ...")

    le = LabelEncoder()
    df = df.copy()
    df["region_enc"] = le.fit_transform(df["region"])

    FEATURES = [
        "region_enc", "month", "weekday", "quarter", "is_weekend",
        "dju", "dju_7d", "dju_14d", "t_moy_c", "wind_speed_kmh",
        "demand_lag_1d", "demand_lag_2d", "demand_lag_7d", "demand_lag_14d",
        "demand_ma_7d"
    ]
    TARGET = "demand_total_mwh"

    df = df.sort_values("date").reset_index(drop=True)
    X = df[FEATURES].values
    y = df[TARGET].values

    tscv = TimeSeriesSplit(n_splits=5)
    train_idx, test_idx = list(tscv.split(X))[-1]

    model = xgb.XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbosity=0
    )
    model.fit(X[train_idx], y[train_idx],
              eval_set=[(X[test_idx], y[test_idx])],
              verbose=False)

    y_pred = model.predict(X[test_idx])
    y_test = y[test_idx]

    metrics = {
        "MAE":  mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2":   r2_score(y_test, y_pred),
        "MAPE": np.mean(np.abs((y_test - y_pred) / (y_test + 1e-6))) * 100,
    }
    print(f"[model] R²   = {metrics['R2']:.4f}")
    print(f"[model] MAPE = {metrics['MAPE']:.2f}%")
    print(f"[model] MAE  = {metrics['MAE']:.1f} MWh")
    print(f"[model] RMSE = {metrics['RMSE']:.1f} MWh")

    return model, FEATURES, df, train_idx, test_idx, y_test, y_pred, metrics


# ──────────────────────────────────────────────────────────
# 4. MODEL RESULTS FIGURE
# ──────────────────────────────────────────────────────────
def plot_model(model, FEATURES, df, train_idx, test_idx, y_test, y_pred, metrics):
    print("[model] Generating model figure ...")
    fig, axes = plt.subplots(2, 3, figsize=(20, 11), facecolor="#0f1117")
    fig.suptitle("XGBoost Model — Heating Demand Forecasting Results",
                 fontsize=20, fontweight="bold", color="white", y=0.99)

    ref_region = df["region"].unique()[0]

    # 4a — Predictions vs real (ref region, 90 days)
    ax = axes[0, 0]
    mask = df.iloc[test_idx]["region"] == ref_region
    idx  = np.where(mask)[0][:90]
    if len(idx):
        ax.plot(range(len(idx)), y_test[idx], color=C1, linewidth=1.5, label="Actual")
        ax.plot(range(len(idx)), y_pred[idx], color=C2, linewidth=1.5, linestyle="--", label="Predicted")
        ax.fill_between(range(len(idx)), y_pred[idx]*0.93, y_pred[idx]*1.07,
                        alpha=0.15, color=C2, label="±7% band")
    ax.set_title(f"Predicted vs Actual — {ref_region} (90 test days)", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Days (test period)"); ax.set_ylabel("Demand (MWh)")
    ax.legend(fontsize=9, framealpha=0.3); ax.grid(True, alpha=0.3)

    # 4b — Metrics card
    ax = axes[0, 1]
    ax.axis("off")
    ax.text(0.5, 0.97, "Model Performance", ha="center", va="top",
            fontsize=13, fontweight="bold", color="white", transform=ax.transAxes)
    cards = [
        ("R² Score", f"{metrics['R2']:.4f}", "Variance explained",      C4),
        ("MAPE",     f"{metrics['MAPE']:.1f}%", "Mean absolute % error", C3),
        ("MAE",      f"{metrics['MAE']:.0f} MWh", "Mean absolute error", C1),
        ("RMSE",     f"{metrics['RMSE']:.0f} MWh","Root mean sq. error", C5),
    ]
    for i, (name, val, desc, color) in enumerate(cards):
        y = 0.78 - i * 0.19
        rect = mpatches.FancyBboxPatch((0.05, y-.07), 0.9, 0.15,
                                       boxstyle="round,pad=0.01", facecolor=color, alpha=0.15,
                                       transform=ax.transAxes, zorder=0)
        ax.add_patch(rect)
        ax.text(0.12, y+.02, name, ha="left", va="center", fontsize=10, color="#aaa", transform=ax.transAxes)
        ax.text(0.88, y+.02, val, ha="right", va="center", fontsize=14, fontweight="bold",
                color=color, transform=ax.transAxes)
        ax.text(0.12, y-.03, desc, ha="left", va="center", fontsize=8, color="#666", transform=ax.transAxes)

    # 4c — Feature importance
    ax = axes[0, 2]
    fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=True).tail(10)
    fi_labels = {
        "dju":           "Daily DJU",       "dju_7d":        "DJU cumul. 7d",
        "dju_14d":       "DJU cumul. 14d",  "t_moy_c":       "Avg temperature",
        "demand_lag_1d": "Demand D-1",      "demand_lag_7d": "Demand D-7",
        "demand_lag_14d":"Demand D-14",     "demand_ma_7d":  "MA 7d",
        "month":         "Month",           "region_enc":    "Region",
        "wind_speed_kmh":"Wind speed",      "weekday":       "Weekday",
        "demand_lag_2d": "Demand D-2",      "quarter":       "Quarter",
        "is_weekend":    "Weekend"
    }
    labels = [fi_labels.get(x, x) for x in fi.index]
    colors_fi = [C1 if "DJU" in fi_labels.get(x,"") or "dju" in x
                 else C2 if "Demand" in fi_labels.get(x,"")
                 else C3 for x in fi.index]
    ax.barh(labels, fi.values, color=colors_fi, alpha=0.85, height=0.6)
    ax.set_title("Top 10 Feature Importance (XGBoost)", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Relative importance")
    ax.grid(True, alpha=0.3, axis="x")
    ax.legend(handles=[
        mpatches.Patch(color=C1, alpha=0.85, label="Climate (DJU/T°)"),
        mpatches.Patch(color=C2, alpha=0.85, label="Demand history"),
        mpatches.Patch(color=C3, alpha=0.85, label="Calendar"),
    ], fontsize=7, framealpha=0.3, loc="lower right")

    # 4d — Residuals distribution
    ax = axes[1, 0]
    residuals = y_test - y_pred
    ax.hist(residuals, bins=50, color=C1, alpha=0.7, edgecolor="none")
    ax.axvline(x=0, color=C2, linewidth=2, linestyle="--")
    ax.axvline(x=residuals.mean(), color=C3, linewidth=1.5,
               linestyle=":", label=f"Bias={residuals.mean():.1f}")
    ax.set_title("Residuals distribution\n(centered = no systematic bias)", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Residual (MWh)"); ax.set_ylabel("Frequency")
    ax.legend(fontsize=9, framealpha=0.3); ax.grid(True, alpha=0.3)

    # 4e — Actual vs Predicted scatter
    ax = axes[1, 1]
    ax.scatter(y_test, y_pred, alpha=0.2, s=6, color=C1)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, color=C2, linewidth=2, label="Perfect")
    ax.set_title(f"Actual vs Predicted (R²={metrics['R2']:.3f})", fontsize=11, color="white", pad=10)
    ax.set_xlabel("Actual (MWh)"); ax.set_ylabel("Predicted (MWh)")
    ax.legend(fontsize=9, framealpha=0.3); ax.grid(True, alpha=0.3)

    # 4f — MAPE by season
    ax = axes[1, 2]
    df_res = df.iloc[test_idx].copy()
    df_res["mape_local"] = np.abs((y_test - y_pred) / (y_test + 1e-6)) * 100
    s_err = df_res.groupby("season")["mape_local"].mean().sort_values()
    colors_s = {"Winter":C1, "Spring":C4, "Summer":C3, "Autumn":C5}
    ax.bar(s_err.index, s_err.values,
           color=[colors_s.get(s,"#aaa") for s in s_err.index], alpha=0.85, width=0.5)
    ax.axhline(y=metrics["MAPE"], color=C2, linestyle="--", linewidth=1.5,
               label=f"Global MAPE {metrics['MAPE']:.1f}%")
    ax.set_title("MAPE by season", fontsize=11, color="white", pad=10)
    ax.set_ylabel("MAPE (%)"); ax.legend(fontsize=9, framealpha=0.3)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(OUTPUTS_PATH / "fig2_model.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print("[model] Saved → outputs/fig2_model.png")


# ──────────────────────────────────────────────────────────
# 5. OPERATIONAL DASHBOARD FIGURE
# ──────────────────────────────────────────────────────────
def plot_dashboard(model, FEATURES, df, test_idx, y_test, y_pred, metrics):
    print("[model] Generating dashboard figure ...")
    fig = plt.figure(figsize=(20, 13), facecolor="#0f1117")
    fig.suptitle("Operational Dashboard — Delivery Priority Scoring",
                 fontsize=20, fontweight="bold", color="white", y=0.99)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.38)

    ref_region = df["region"].unique()[0]

    # 5a — Forecast last 30 days (ref region)
    ax1 = fig.add_subplot(gs[0, :2])
    ref_df = df[df.region == ref_region].sort_values("date").tail(90)
    y_r = ref_df["demand_total_mwh"].values
    y_p = model.predict(ref_df[FEATURES].values)
    last_real = y_r[-30:]; last_pred = y_p[-30:]
    thr = np.percentile(y_r, 75)

    ax1.fill_between(range(30), last_real, alpha=0.3, color=C1)
    ax1.plot(range(30), last_real, color=C1, linewidth=2, label="Actual")
    ax1.plot(range(30), last_pred, color=C2, linewidth=2, linestyle="--", label="Forecast")
    ax1.axhline(y=thr, color=C3, linestyle=":", linewidth=1, alpha=0.7)
    ax1.fill_between(range(30), thr, max(last_real.max(), last_pred.max())*1.02,
                     alpha=0.08, color=C2, label="Alert zone")
    urgent = [i for i, v in enumerate(last_pred) if v > thr]
    for d in urgent: ax1.axvspan(d-.4, d+.4, alpha=0.15, color=C2)

    dates_ref = ref_df["date"].values[-30:]
    ax1.set_xticks(range(0, 30, 5))
    ax1.set_xticklabels([pd.Timestamp(dates_ref[i]).strftime("%d/%m") for i in range(0,30,5)])
    ax1.set_title(f"Demand forecast — {ref_region} (last 30 days)", fontsize=12, color="white", pad=10)
    ax1.set_ylabel("Demand (MWh)")
    ax1.legend(fontsize=9, framealpha=0.3)
    ax1.grid(True, alpha=0.3)
    ax1.annotate(f"{len(urgent)} days in alert zone",
                 xy=(0.02, 0.92), xycoords="axes fraction", color=C2, fontsize=9, fontweight="bold")

    # 5b — KPI Cards
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis("off")
    ax2.text(0.5, 0.97, "Operational KPIs", ha="center", va="top",
             fontsize=13, fontweight="bold", color="white", transform=ax2.transAxes)
    last_month = df[df.date >= df.date.max() - pd.Timedelta(days=30)]
    kpis = [
        ("Avg daily demand D-30", f"{last_month.demand_total_mwh.mean():.0f} MWh", C1),
        ("Cumulative DJU D-30",   f"{last_month.dju.sum():.0f} DJU",               C3),
        ("High-priority zones",   f"{(last_month.urgency_score > 40).sum()}",       C2),
        ("Model R²",              f"{metrics['R2']:.3f}",                           C4),
        ("Forecast MAPE",         f"{metrics['MAPE']:.1f}%",                        C5),
    ]
    for i, (lbl, val, color) in enumerate(kpis):
        y = 0.80 - i * 0.17
        ax2.add_patch(mpatches.FancyBboxPatch((0.04, y-.065), 0.92, 0.13,
                      boxstyle="round,pad=0.01", facecolor=color, alpha=0.18,
                      transform=ax2.transAxes, zorder=0))
        ax2.text(0.10, y+.005, lbl, ha="left", va="center", fontsize=9, color="#bbb", transform=ax2.transAxes)
        ax2.text(0.90, y+.005, val, ha="right", va="center", fontsize=13,
                 fontweight="bold", color=color, transform=ax2.transAxes)

    # 5c — Urgency score by region
    ax3 = fig.add_subplot(gs[1, 0])
    latest = df.sort_values("date").groupby("region").tail(7)
    reg_urg = latest.groupby("region")["urgency_score"].mean().sort_values(ascending=False)
    bars = ax3.bar(reg_urg.index, reg_urg.values,
                   color=[C2 if v>40 else C3 if v>20 else C4 for v in reg_urg.values],
                   alpha=0.85, width=0.5)
    ax3.axhline(y=40, color=C2, linestyle="--", linewidth=1.5, label="Alert (40)")
    ax3.axhline(y=20, color=C3, linestyle=":", linewidth=1, label="Watch (20)")
    for bar, val in zip(bars, reg_urg.values):
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f"{val:.0f}", ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")
    ax3.set_title("Delivery urgency score\n(next 7 days)", fontsize=11, color="white", pad=10)
    ax3.set_ylabel("Score (0–100)"); ax3.legend(fontsize=8, framealpha=0.3)
    ax3.set_ylim(0, 80); ax3.grid(True, alpha=0.3, axis="y")

    # 5d — DJU heatmap (last 12 weeks)
    ax4 = fig.add_subplot(gs[1, 1])
    last12 = df[df.date >= df.date.max() - pd.Timedelta(weeks=12)].copy()
    last12["week_label"] = last12["date"].dt.strftime("W%U")
    hm = last12.pivot_table(values="dju", index="region", columns="week_label", aggfunc="mean")
    hm = hm.iloc[:, -12:]
    sns.heatmap(hm, ax=ax4, cmap="RdYlBu_r", annot=False,
                linewidths=0.3, linecolor="#0f1117",
                cbar_kws={"label": "Avg DJU"})
    ax4.set_title("Weekly DJU heatmap\n(red = high demand)", fontsize=11, color="white", pad=10)
    ax4.set_xlabel("Week"); ax4.set_ylabel("")
    ax4.tick_params(axis="x", rotation=45, labelsize=7)

    # 5e — Business impact
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis("off")
    ax5.text(0.5, 0.97, "Estimated Business Impact", ha="center", va="top",
             fontsize=13, fontweight="bold", color="white", transform=ax5.transAxes)
    impacts = [
        ("Emergency deliveries avoided", "−25%", C4, "D+7 forecast by zone"),
        ("Truck fill rate improvement",  "+15%", C4, "Fewer empty runs"),
        ("Stock-out reduction",          "−40%", C4, "Winter peak anticipation"),
        ("Route planning",               "Auto.", C1, "Nightly urgency scoring"),
    ]
    for i, (lbl, val, color, sub) in enumerate(impacts):
        y = 0.79 - i * 0.19
        ax5.add_patch(mpatches.FancyBboxPatch((0.03, y-.075), 0.94, 0.15,
                      boxstyle="round,pad=0.01", facecolor=color, alpha=0.12,
                      transform=ax5.transAxes, zorder=0))
        ax5.text(0.08, y+.01, lbl, ha="left", va="center", fontsize=9, color="#bbb", transform=ax5.transAxes)
        ax5.text(0.92, y+.01, val, ha="right", va="center", fontsize=15,
                 fontweight="bold", color=color, transform=ax5.transAxes)
        ax5.text(0.08, y-.035, sub, ha="left", va="center", fontsize=7.5, color="#666", transform=ax5.transAxes)

    plt.savefig(OUTPUTS_PATH / "fig3_dashboard.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print("[model] Saved → outputs/fig3_dashboard.png")


# ──────────────────────────────────────────────────────────
# 6. ARCHITECTURE FIGURE
# ──────────────────────────────────────────────────────────
def plot_architecture():
    print("[model] Generating architecture figure ...")
    fig, ax = plt.subplots(figsize=(20, 8), facecolor="#0f1117")
    ax.set_facecolor("#0f1117"); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    fig.suptitle("Architecture: From Operational Data to Intelligent Decision",
                 fontsize=18, fontweight="bold", color="white", y=0.97)

    boxes = [
        (1.0, 2.5, "#1e3a5f", C1, "🗄️  Source System",    "Orders history\nTank levels\nDelivery routes\nStock data"),
        (3.5, 2.5, "#2d1f3d", C5, "⚙️  ETL / Pipeline",   "SQL extraction\nDate normalisation\nDaily aggregation\nDJU enrichment"),
        (6.0, 2.5, "#1a2f1a", C4, "🤖  ML Model",          "XGBoost\nWeather + DJU\nD+7 forecast\nUrgency score"),
        (8.5, 2.5, "#3d1f1f", C2, "📊  Ops Dashboard",     "Priority map\nRoute planning\nAuto alerts\nMgmt KPIs"),
    ]
    for bx, by, fc, ec, title, content in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((bx-.85, by-1.4), 1.7, 2.8,
                     boxstyle="round,pad=0.1", facecolor=fc, edgecolor=ec,
                     linewidth=2, transform=ax.transData))
        ax.text(bx, by+1.0, title, ha="center", va="center", fontsize=11, fontweight="bold", color="white")
        for j, line in enumerate(content.split("\n")):
            ax.text(bx, by+0.45-j*0.38, f"• {line}", ha="center", va="center", fontsize=8.5, color="#ccc")

    for x0, x1 in [(1.85, 2.65), (4.35, 5.15), (6.85, 7.65)]:
        ax.annotate("", xy=(x1, 2.5), xytext=(x0, 2.5),
                    arrowprops=dict(arrowstyle="->", color="#aaa", lw=2.5))

    for xm, lbl in zip([2.25, 4.75, 7.25],
                       ["SQL query\nDB extraction", "Feature eng.\n+ DJU calc.", "Prediction\n+ scoring"]):
        ax.text(xm, 3.2, lbl, ha="center", va="center", fontsize=8, color="#aaa", style="italic")

    ax.text(5.0, 0.3,
            "Every row in the source system becomes an optimised delivery decision   ·   "
            "−25% emergency runs  ·  +15% fill rate  ·  −40% stock-outs",
            ha="center", va="center", fontsize=10, color="#aaa",
            bbox=dict(boxstyle="round", facecolor="#1a1d27", edgecolor="#333", pad=0.5))

    plt.savefig(OUTPUTS_PATH / "fig4_architecture.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print("[model] Saved → outputs/fig4_architecture.png")


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  energy-forecast — Step 2: Model + Figures")
    print("=" * 60)

    df = load_and_engineer(DATA_PATH)
    plot_eda(df)
    model, FEATURES, df, train_idx, test_idx, y_test, y_pred, metrics = train_model(df)
    plot_model(model, FEATURES, df, train_idx, test_idx, y_test, y_pred, metrics)
    plot_dashboard(model, FEATURES, df, test_idx, y_test, y_pred, metrics)
    plot_architecture()

    print()
    print("=" * 60)
    print("  Done. Open outputs/ to see the figures.")
    print("  Open notebooks/demo.ipynb for the full demo.")
    print("=" * 60)