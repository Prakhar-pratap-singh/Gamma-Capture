"""
Method 3 - Standard Deviation of Log Returns (Intraday Realized Vol)
====================================================================

SPY 0-DTE ATM straddle priced off intraday *realized* volatility computed from
1-minute close-to-close log returns:

    RV_ann = std(ln(C_i / C_{i-1})) * sqrt(252 * 390)

The prior day's RV becomes sigma in Black-Scholes for today's quote (only prior
information is available at the 9:30 open).

DATA SOURCE NOTE
----------------
The original Colab used Dukascopy 1-minute data via the `dukascopy-node` CLI,
which needs Node.js and Google Drive mounting - awkward outside Colab. This
PyCharm version supports two sources, controlled by DATA_SOURCE:

    "csv"       -> read a pre-downloaded Dukascopy CSV (set DUKASCOPY_CSV).
                   Columns expected (any case): timestamp/date, open, high,
                   low, close. Timestamps in Unix ms are auto-detected.
    "yfinance"  -> pull 1-min bars from yfinance. NOTE: yfinance only serves
                   the last ~30 days of 1-min data, so a full-year 2025
                   backtest is NOT possible this way - use it only to smoke-test
                   the pipeline on recent days.

For the real full-year run, download the Dukascopy CSV once (instructions in
README) and point DUKASCOPY_CSV at it.

Run
---
    python -m methods.method_3_std_dev_log
"""

from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from scipy.stats import linregress

from common.pricing import bs_straddle, RISK_FREE, T_0DTE, TRADING_DAYS, BARS_PER_DAY

# --- Configuration ----------------------------------------------------------
YEAR = 2025
SPREAD_HALF = 0.02      # +/-2% bid-ask
DATA_SOURCE = "csv"     # "csv" (Dukascopy) or "yfinance" (recent days only)
DUKASCOPY_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "spyusd_m1_2025.csv")
YF_TICKER = "SPY"

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


# --- Data loading -----------------------------------------------------------
def load_dukascopy_csv(csv_path: str) -> pd.DataFrame:
    """Load a Dukascopy m1 CSV, parse timestamps, filter to NYSE hours (ET)."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dukascopy CSV not found at {csv_path}. See README for how to "
            f"download it, or set DATA_SOURCE='yfinance' for a recent-days smoke test."
        )
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    ts_cols = [c for c in df.columns if "time" in c or "date" in c]
    if not ts_cols:
        raise ValueError(f"No timestamp column found in {df.columns.tolist()}")
    ts_col = ts_cols[0]

    # Dukascopy exports Unix ms; detect numeric vs. string timestamps.
    if np.issubdtype(df[ts_col].dtype, np.number):
        df[ts_col] = pd.to_datetime(df[ts_col], unit="ms", utc=True)
    else:
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True)

    df = df.rename(columns={ts_col: "datetime"}).set_index("datetime").sort_index()
    # Keep NYSE regular hours: 13:30-19:59 UTC
    df = df[(df.index.time >= pd.Timestamp("13:30", tz="UTC").time()) &
            (df.index.time <= pd.Timestamp("19:59", tz="UTC").time())]
    df.index = df.index.tz_convert("America/New_York")
    df.columns = [c.capitalize() for c in df.columns]
    print(f"  Loaded {len(df):,} 1-min bars across "
          f"{df.index.normalize().nunique()} trading days")
    return df


def load_yfinance_1m(ticker: str) -> pd.DataFrame:
    """Recent 1-min bars from yfinance (last ~30 days only). Smoke test only."""
    import yfinance as yf
    df = yf.download(ticker, period="1mo", interval="1m",
                     auto_adjust=True, progress=False)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert("America/New_York")
    df = df.between_time("09:30", "16:00")
    print(f"  [yfinance smoke test] Loaded {len(df):,} 1-min bars across "
          f"{df.index.normalize().nunique()} recent trading days")
    return df


# --- Realized vol -----------------------------------------------------------
def realized_vol_close_to_close(closes: np.ndarray) -> float:
    """Annualized close-to-close RV from 1-min log returns."""
    log_rets = np.diff(np.log(closes))
    if len(log_rets) < 10:
        return np.nan
    return np.std(log_rets, ddof=1) * np.sqrt(TRADING_DAYS * BARS_PER_DAY)


def compute_day_stats(day_bars: pd.DataFrame) -> dict:
    closes = day_bars["Close"].values
    rv = realized_vol_close_to_close(closes)
    return {
        "spy_open": round(closes[0], 2),
        "spy_close": round(closes[-1], 2),
        "spy_high": round(day_bars["High"].max(), 2),
        "spy_low": round(day_bars["Low"].min(), 2),
        "n_bars": len(day_bars),
        "rv_ann": rv,
    }


# --- Backtest ---------------------------------------------------------------
def run_backtest(all_bars: pd.DataFrame) -> pd.DataFrame:
    trading_days = sorted(all_bars.index.normalize().unique())

    daily = {}
    for day in trading_days:
        day_bars = all_bars[all_bars.index.normalize() == day]
        if len(day_bars) >= 60:
            daily[day] = compute_day_stats(day_bars)

    computed_days = sorted(daily.keys())
    print(f"\nRunning backtest over {len(computed_days)} trading days...")

    results = []
    for i, day in enumerate(computed_days):
        if i == 0:
            continue  # no prior day for the first day
        prior_rv = daily[computed_days[i - 1]]["rv_ann"]
        today = daily[day]

        S = today["spy_open"]
        K = round(S)
        bs = bs_straddle(S, K, T_0DTE, RISK_FREE, prior_rv)
        actual = round(abs(today["spy_close"] - K), 2)

        bid = round(max(0.05, bs["straddle"] * (1 - SPREAD_HALF)), 2)
        ask = round(bs["straddle"] * (1 + SPREAD_HALF), 2)

        results.append({
            "Date": day.date(),
            "SPY_Open": S,
            "SPY_Close": today["spy_close"],
            "SPY_High": today["spy_high"],
            "SPY_Low": today["spy_low"],
            "Day_Range": round(today["spy_high"] - today["spy_low"], 2),
            "ATM_Strike": K,
            "N_Bars": today["n_bars"],
            "RV_Prior_Pct": round(prior_rv * 100, 3),
            "RV_Today_Pct": round(today["rv_ann"] * 100, 3),
            "BS_Call": bs["call"],
            "BS_Put": bs["put"],
            "BS_Mid": bs["straddle"],
            "MM_Bid": bid,
            "MM_Ask": ask,
            "Delta_Call": bs["delta_call"],
            "Vega": bs["vega"],
            "Theta": bs["theta_straddle"],
            "Actual": actual,
            "InMarket": bid <= actual <= ask,
            "Error": round(bs["straddle"] - actual, 3),
            "PnL_AsSeller": round(ask - actual, 3),
        })

    df = pd.DataFrame(results)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")
    print(f"  {len(df)} trading days processed")
    return df


# --- Reporting --------------------------------------------------------------
def print_report(df: pd.DataFrame):
    e = df["Error"].dropna()
    p = df["PnL_AsSeller"].dropna()
    print("=" * 66)
    print("  SPY 0DTE: INTRADAY RV -> BS STRADDLE  |  FULL YEAR 2025")
    print("  sigma = Close-to-Close RV from 1-min bars  |  T = 1/252")
    print("=" * 66)
    print(f"\n  {'Trading days':.<42} {len(df)}")
    print(f"  {'Avg bars per day':.<42} {df['N_Bars'].mean():.0f}")
    print(f"  {'Avg prior-day RV used as sigma':.<42} {df['RV_Prior_Pct'].mean():.2f}%")
    print(f"  {'Avg BS Mid':.<42} ${df['BS_Mid'].mean():.2f}")
    print(f"  {'Avg Actual Straddle Value':.<42} ${df['Actual'].mean():.2f}")
    print("\n  PRICING ACCURACY")
    print(f"  {'MAE':.<42} ${e.abs().mean():.3f}")
    print(f"  {'RMSE':.<42} ${np.sqrt((e ** 2).mean()):.3f}")
    print(f"  {'Bias (+ = overpriced)':.<42} ${e.mean():.3f}")
    print(f"  {'Inside bid-ask':.<42} {df['InMarket'].mean() * 100:.1f}%")
    print("\n  P&L AS STRADDLE SELLER (sell @ ask)")
    print(f"  {'Win rate':.<42} {(p > 0).mean() * 100:.1f}%")
    print(f"  {'Avg daily P&L':.<42} ${p.mean():.2f}")
    print(f"  {'Total annual P&L':.<42} ${p.sum():.2f}")
    print(f"  {'Best day':.<42} ${p.max():.2f}")
    print(f"  {'Worst day':.<42} ${p.min():.2f}")
    print("=" * 66)


def plot_results(df: pd.DataFrame, save_path: str | None = None):
    df = df.dropna(subset=["BS_Mid", "Actual"])
    BG, TEXT, ACCENT = "#161b22", "#e6edf3", "#00d4ff"
    GREEN, RED, YELLOW = "#39ff14", "#ff4444", "#ffd700"
    GREY, ORANGE = "#8b949e", "#ff8c00"

    fig = plt.figure(figsize=(18, 20))
    fig.patch.set_facecolor("#0d1117")
    gs = gridspec.GridSpec(3, 2, hspace=0.48, wspace=0.34)

    def sa(ax, title):
        ax.set_facecolor(BG)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.set_title(title, color=TEXT, fontsize=10, fontweight="bold", pad=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363d")
        ax.xaxis.label.set_color(GREY)
        ax.yaxis.label.set_color(GREY)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.fill_between(df.index, df["MM_Bid"], df["MM_Ask"], alpha=0.18,
                     color=ACCENT, label="Bid-Ask Market")
    ax1.plot(df.index, df["BS_Mid"], color=ACCENT, lw=1.6, label="BS Mid (Intraday RV sigma)")
    ax1.plot(df.index, df["Actual"], color=YELLOW, lw=1.2, ls="--",
             label="Actual |Close - ATM|", alpha=0.9)
    ax1b = ax1.twinx()
    ax1b.plot(df.index, df["RV_Prior_Pct"], color=ORANGE, lw=0.9, alpha=0.55,
              ls=":", label="Prior-Day RV %")
    ax1b.set_ylabel("RV (ann %)", color=ORANGE, fontsize=9)
    ax1b.tick_params(colors=ORANGE, labelsize=8)
    sa(ax1, "SPY 0DTE Straddle - Intraday RV -> BS Mid vs Actual (2025)")
    ax1.set_ylabel("Straddle Price ($)", color=GREY)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1b.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", facecolor=BG,
               edgecolor="#30363d", labelcolor=TEXT, fontsize=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(df["Error"], bins=40, color=ACCENT, alpha=0.82, edgecolor="#30363d")
    ax2.axvline(0, color="white", lw=1.5, ls="--", label="Zero")
    ax2.axvline(df["Error"].mean(), color=YELLOW, lw=1.5,
                label=f"Bias ${df['Error'].mean():.2f}")
    sa(ax2, "Pricing Error Distribution (BS Mid - Actual)")
    ax2.set_xlabel("Error ($)")
    ax2.set_ylabel("Count")
    ax2.legend(facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=8)

    ax3 = fig.add_subplot(gs[1, 1])
    cum = df["PnL_AsSeller"].cumsum()
    col = GREEN if cum.iloc[-1] > 0 else RED
    ax3.plot(df.index, cum, color=col, lw=2)
    ax3.fill_between(df.index, 0, cum, where=cum >= 0, alpha=0.15, color=GREEN)
    ax3.fill_between(df.index, 0, cum, where=cum < 0, alpha=0.15, color=RED)
    ax3.axhline(0, color=GREY, lw=0.8, ls="--")
    sa(ax3, "Cumulative MM P&L (Selling @ Ask, 1/Day)")
    ax3.set_ylabel("Cum P&L ($)", color=GREY)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    ax4 = fig.add_subplot(gs[2, 0])
    sc = ax4.scatter(df["RV_Prior_Pct"], df["BS_Mid"], c=df["PnL_AsSeller"],
                     cmap="RdYlGn", alpha=0.65, s=22, vmin=-10, vmax=10)
    sl, ic, r, *_ = linregress(df["RV_Prior_Pct"].dropna(), df["BS_Mid"].dropna())
    xl = np.linspace(df["RV_Prior_Pct"].min(), df["RV_Prior_Pct"].max(), 100)
    ax4.plot(xl, sl * xl + ic, color=ACCENT, lw=1.5, label=f"R2={r ** 2:.3f}")
    sa(ax4, "Prior-Day RV% vs BS Mid (Color = P&L)")
    ax4.set_xlabel("Prior-Day RV (ann %)")
    ax4.set_ylabel("BS Mid ($)")
    ax4.legend(facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=8)
    plt.colorbar(sc, ax=ax4, label="P&L ($)")

    ax5 = fig.add_subplot(gs[2, 1])
    monthly = df.groupby(df.index.month).agg(
        WR=("PnL_AsSeller", lambda x: (x > 0).mean() * 100),
        AvgRV=("RV_Prior_Pct", "mean"))
    months = [datetime(2025, m, 1).strftime("%b") for m in monthly.index]
    x = np.arange(len(months))
    ax5.bar(x, monthly["WR"], color=[GREEN if v >= 50 else RED for v in monthly["WR"]],
            alpha=0.8, edgecolor="#30363d")
    ax5.axhline(50, color=GREY, lw=1.2, ls="--")
    ax5b = ax5.twinx()
    ax5b.plot(x, monthly["AvgRV"], color=ORANGE, marker="o", ms=5, lw=1.5)
    ax5b.set_ylabel("Avg RV %", color=ORANGE, fontsize=8)
    ax5b.tick_params(colors=ORANGE, labelsize=8)
    ax5.set_xticks(x)
    ax5.set_xticklabels(months)
    ax5.set_ylim(0, 100)
    sa(ax5, "Monthly Win Rate vs Avg Intraday RV")
    ax5.set_ylabel("Win Rate (%)", color=GREY)

    fig.suptitle(
        "SPY 0DTE ATM STRADDLE - INTRADAY REALIZED VOL + BLACK-SCHOLES (2025)\n"
        "sigma = Prior-Day Close-to-Close RV from 1-min OHLCV  |  T = 1/252  |  r = 5.25%",
        color=TEXT, fontsize=12, fontweight="bold", y=0.997)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"\n   Chart saved to {save_path}")
    plt.show()


def main():
    if DATA_SOURCE == "csv":
        print(f"Loading Dukascopy 1-min data from {DUKASCOPY_CSV}...")
        bars = load_dukascopy_csv(DUKASCOPY_CSV)
    elif DATA_SOURCE == "yfinance":
        print("Loading recent 1-min data from yfinance (smoke test only)...")
        bars = load_yfinance_1m(YF_TICKER)
    else:
        raise ValueError(f"Unknown DATA_SOURCE: {DATA_SOURCE!r}")

    results = run_backtest(bars)
    print_report(results)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, "method3_std.csv")
    results.to_csv(csv_path)
    print(f"\n   Results saved to {csv_path}")

    plot_results(results, save_path=os.path.join(OUTPUT_DIR, "method3_std.png"))


if __name__ == "__main__":
    main()
