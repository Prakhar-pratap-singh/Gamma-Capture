"""
Method 1 - Average True Range (ATR)
===================================

SPY 0-DTE ATM straddle market-maker priced off the 5-day ATR as an
expected-move proxy. No IV feed, no options chain needed.

Pricing logic
-------------
    straddle mid ~ ATR_5 * scale_factor
    bid/ask      = mid +/- spread_half

The scale factor accounts for the fact that an ATM straddle is worth roughly
0.75-0.80x the expected daily move (lognormal geometry). A scale-factor sweep
finds the value that makes the mean pricing error closest to zero.

Run
---
    python -m methods.method_1_atr
or open in PyCharm and hit Run.
"""

from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

from common.data import download_daily
from common.pricing import actual_straddle_value

# --- Configuration ----------------------------------------------------------
TICKER = "SPY"
YEAR = 2025
ATR_PERIOD = 5          # 5-day ATR lookback
SCALE_FACTOR = 0.75     # straddle as % of expected daily move
SPREAD_HALF = 0.02      # +/-2% around mid = 4% total spread

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


# --- ATR mechanics ----------------------------------------------------------
def compute_true_range(df: pd.DataFrame) -> pd.Series:
    """TR = max(High-Low, |High-PrevClose|, |Low-PrevClose|). Captures gaps."""
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def compute_atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Simple rolling mean of True Range."""
    return compute_true_range(df).rolling(window=period, min_periods=period).mean()


def make_market(atr_value: float, spy_open: float, scale: float) -> dict | None:
    """Quote the ATM straddle from today's ATR (computed on prior days only)."""
    if pd.isna(atr_value) or pd.isna(spy_open):
        return None
    atm_strike = round(spy_open)
    mid = atr_value * scale
    half = mid * SPREAD_HALF
    return {
        "atm_strike": atm_strike,
        "mid": round(mid, 2),
        "bid": max(0.10, round(mid - half, 2)),
        "ask": round(mid + half, 2),
        "spread": round((mid + half) - max(0.10, mid - half), 2),
        "atr_used": round(atr_value, 2),
        "spy_open": round(spy_open, 2),
    }


# --- Backtest ---------------------------------------------------------------
def run_backtest(df: pd.DataFrame, year: int, scale: float = SCALE_FACTOR) -> pd.DataFrame:
    df = df.copy()
    df["TR"] = compute_true_range(df)
    df["ATR"] = compute_atr(df, ATR_PERIOD)

    year_df = df[df.index.year == year].copy()

    results = []
    for date, row in year_df.iterrows():
        prior_rows = df[df.index < date]
        if prior_rows.empty:
            continue
        prior_atr = prior_rows["ATR"].iloc[-1]

        quote = make_market(prior_atr, row["Open"], scale)
        if quote is None:
            continue

        actual = actual_straddle_value(row["Open"], row["Close"])
        mm_pnl_sell = quote["ask"] - actual  # P&L if we sold at ask

        results.append({
            "Date": date,
            "SPY_Open": quote["spy_open"],
            "SPY_Close": round(row["Close"], 2),
            "SPY_High": round(row["High"], 2),
            "SPY_Low": round(row["Low"], 2),
            "Daily_Range": round(row["High"] - row["Low"], 2),
            "ATM_Strike": quote["atm_strike"],
            "ATR_5": quote["atr_used"],
            "MM_Bid": quote["bid"],
            "MM_Mid": quote["mid"],
            "MM_Ask": quote["ask"],
            "MM_Spread": quote["spread"],
            "Actual_Value": round(actual, 2),
            "Inside_Market": quote["bid"] <= actual <= quote["ask"],
            "Mid_Error": round(quote["mid"] - actual, 2),
            "MM_PnL_AsSeller": round(mm_pnl_sell, 2),
            "Pct_Error": round((quote["mid"] - actual) / actual * 100, 1) if actual > 0 else np.nan,
        })

    return pd.DataFrame(results).set_index("Date")


def sweep_scale_factors(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Test a range of scale factors; the best has mean error nearest zero."""
    scale_factors = [0.30, 0.35, 0.40, 0.45, 0.50,
                     0.55, 0.60, 0.65, 0.70, 0.75]
    summary = []
    for scale in scale_factors:
        res = run_backtest(df, year, scale)
        loss_as_buyer = res["MM_Bid"] - res["Actual_Value"]
        loss_as_seller = res["Actual_Value"] - res["MM_Ask"]
        summary.append({
            "Scale_Factor": scale,
            "MAE": round(res["Mid_Error"].abs().mean(), 3),
            "Mean_Error": round(res["Mid_Error"].mean(), 3),
            "Overvalued_%": round((res["Mid_Error"] > 0).mean() * 100, 1),
            "Undervalued_%": round((res["Mid_Error"] < 0).mean() * 100, 1),
            "Avg_Loss_As_Buyer": round(loss_as_buyer.mean(), 3),
            "Avg_Loss_As_Seller": round(loss_as_seller.mean(), 3),
        })
    summary_df = pd.DataFrame(summary)
    best = summary_df.loc[summary_df["Mean_Error"].abs().idxmin(), "Scale_Factor"]

    print("\n" + "=" * 75)
    print("   SCALE FACTOR OPTIMIZATION - MARKET MAKER BOTH SIDES")
    print("=" * 75)
    print(summary_df.to_string(index=False))
    print(f"\n Most balanced scale factor = {best} (mean error closest to zero)")
    print("=" * 75)
    return summary_df


# --- Reporting --------------------------------------------------------------
def print_accuracy_report(df: pd.DataFrame):
    errors = df["Mid_Error"]
    pct_errs = df["Pct_Error"].dropna()
    pnl = df["MM_PnL_AsSeller"]

    print("=" * 60)
    print("   MARKET MAKER ACCURACY REPORT - SPY 0DTE STRADDLE 2025")
    print("=" * 60)
    print("\n  PRICING ACCURACY (Mid vs. Realized)")
    print(f"  {'Mean Absolute Error (MAE)':<35} ${errors.abs().mean():.3f}")
    print(f"  {'Root Mean Sq Error (RMSE)':<35} ${np.sqrt((errors ** 2).mean()):.3f}")
    print(f"  {'Mean Bias (+ = overpriced)':<35} ${errors.mean():.3f}")
    print(f"  {'Avg % Error':<35} {pct_errs.mean():.1f}%")
    print(f"  {'Trades inside bid-ask':<35} {df['Inside_Market'].mean() * 100:.1f}%")

    print("\n  MARKET MAKER P&L (as straddle seller @ ask)")
    print(f"  {'Win Rate':<35} {(pnl > 0).mean() * 100:.1f}%")
    print(f"  {'Avg Daily P&L per straddle':<35} ${pnl.mean():.2f}")
    print(f"  {'Total Annual P&L (1/day)':<35} ${pnl.sum():.2f}")
    print(f"  {'Best Day':<35} ${pnl.max():.2f}")
    print(f"  {'Worst Day':<35} ${pnl.min():.2f}")

    print("\n  ATR STATISTICS")
    print(f"  {'Mean ATR_5':<35} ${df['ATR_5'].mean():.2f}")
    print(f"  {'Mean MM Mid Quote':<35} ${df['MM_Mid'].mean():.2f}")
    print(f"  {'Mean Actual Straddle Value':<35} ${df['Actual_Value'].mean():.2f}")
    print("=" * 60)


def plot_results(df: pd.DataFrame, save_path: str | None = None):
    fig = plt.figure(figsize=(18, 20))
    fig.patch.set_facecolor("#0d1117")
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    ACCENT, GREEN, RED = "#00d4ff", "#39ff14", "#ff4444"
    YELLOW, GREY, BG, TEXT, WHITE = "#ffd700", "#8b949e", "#161b22", "#e6edf3", "#ffffff"

    def style_ax(ax, title):
        ax.set_facecolor(BG)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        ax.xaxis.label.set_color(GREY)
        ax.yaxis.label.set_color(GREY)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.fill_between(df.index, df["MM_Bid"], df["MM_Ask"], alpha=0.25,
                     color=ACCENT, label="Our Bid-Ask Market")
    ax1.plot(df.index, df["MM_Mid"], color=ACCENT, lw=1.5, label="MM Mid Price")
    ax1.plot(df.index, df["Actual_Value"], color=YELLOW, lw=1.2, ls="--",
             label="Actual Straddle Value", alpha=0.9)
    ax1.plot(df.index, df["ATR_5"], color=GREEN, lw=0.8, ls=":",
             label="5-Day ATR", alpha=0.7)
    style_ax(ax1, "SPY 0DTE ATM Straddle - MM Quote vs. Realized Value (2025)")
    ax1.set_ylabel("Price ($)")
    ax1.legend(loc="upper left", facecolor=BG, edgecolor="#30363d",
               labelcolor=TEXT, fontsize=8)
    ax1.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))

    ax2 = fig.add_subplot(gs[1, 0])
    errors = df["Mid_Error"]
    ax2.hist(errors, bins=35, color=ACCENT, alpha=0.8, edgecolor="#30363d")
    ax2.axvline(0, color=WHITE, lw=1.5, ls="--", label="Zero error")
    ax2.axvline(errors.mean(), color=YELLOW, lw=1.5,
                label=f"Mean bias: ${errors.mean():.2f}")
    style_ax(ax2, "Pricing Error Distribution (Mid - Actual)")
    ax2.set_xlabel("Error ($)")
    ax2.set_ylabel("Frequency")
    ax2.legend(facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=8)

    ax3 = fig.add_subplot(gs[1, 1])
    cum_pnl = df["MM_PnL_AsSeller"].cumsum()
    ax3.plot(df.index, cum_pnl, color=GREEN if cum_pnl.iloc[-1] > 0 else RED, lw=2)
    ax3.fill_between(df.index, 0, cum_pnl, where=cum_pnl >= 0, alpha=0.2, color=GREEN)
    ax3.fill_between(df.index, 0, cum_pnl, where=cum_pnl < 0, alpha=0.2, color=RED)
    ax3.axhline(0, color=GREY, lw=0.8, ls="--")
    style_ax(ax3, "Cumulative MM P&L (Selling @ Ask, 1/Day)")
    ax3.set_ylabel("Cumulative P&L ($)")
    ax3.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))

    ax4 = fig.add_subplot(gs[2, 0])
    scatter = ax4.scatter(df["ATR_5"], df["Actual_Value"], c=df["MM_PnL_AsSeller"],
                          cmap="RdYlGn", alpha=0.7, s=25, vmin=-5, vmax=5)
    slope, intercept, r, p, se = stats.linregress(df["ATR_5"], df["Actual_Value"])
    x_line = np.linspace(df["ATR_5"].min(), df["ATR_5"].max(), 100)
    ax4.plot(x_line, slope * x_line + intercept, color=ACCENT, lw=1.5, label=f"R2={r ** 2:.3f}")
    ax4.plot(x_line, x_line * SCALE_FACTOR, color=YELLOW, lw=1, ls="--", alpha=0.6,
             label=f"Model (ATR x {SCALE_FACTOR})")
    style_ax(ax4, "ATR_5 vs Actual Straddle Value (Color = P&L)")
    ax4.set_xlabel("5-Day ATR ($)")
    ax4.set_ylabel("Actual Straddle Value ($)")
    ax4.legend(facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=8)
    plt.colorbar(scatter, ax=ax4, label="MM P&L ($)")

    ax5 = fig.add_subplot(gs[2, 1])
    monthly = df.groupby(df.index.month).agg(
        Win_Rate=("MM_PnL_AsSeller", lambda x: (x > 0).mean() * 100),
    )
    months = [datetime(2025, m, 1).strftime("%b") for m in monthly.index]
    x = np.arange(len(months))
    ax5.bar(x, monthly["Win_Rate"],
            color=[GREEN if v >= 50 else RED for v in monthly["Win_Rate"]],
            alpha=0.8, edgecolor="#30363d")
    ax5.axhline(50, color=GREY, lw=1, ls="--", label="50% breakeven")
    ax5.set_xticks(x)
    ax5.set_xticklabels(months)
    ax5.set_ylim(0, 100)
    style_ax(ax5, "Monthly Win Rate (Selling @ Ask)")
    ax5.set_ylabel("Win Rate (%)")
    ax5.legend(facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=8)

    fig.suptitle(
        "SPY 0DTE ATM STRADDLE - ATR-BASED MARKET MAKER BACKTEST 2025\n"
        f"Method: 5-Day Average True Range  |  Scale Factor: {SCALE_FACTOR}  |  Spread: +/-2%",
        color=TEXT, fontsize=13, fontweight="bold", y=0.98)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"\n   Chart saved to {save_path}")
    plt.show()


def main():
    print(f"Downloading {TICKER} daily data for {YEAR} (with warmup)...")
    df = download_daily(TICKER, YEAR)
    print(f"{len(df)} trading days loaded.\n")

    sweep_scale_factors(df, YEAR)

    results = run_backtest(df, YEAR)
    print_accuracy_report(results)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, "method1_atr.csv")
    results.to_csv(csv_path)
    print(f"\n   Results saved to {csv_path}")

    plot_results(results, save_path=os.path.join(OUTPUT_DIR, "method1_atr.png"))


if __name__ == "__main__":
    main()
