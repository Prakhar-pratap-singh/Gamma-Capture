"""
Method 2 - VIX as Implied Volatility
=====================================

SPY 0-DTE ATM straddle market-maker that feeds the *prior day's VIX close*
directly into Black-Scholes as sigma.

    sigma = VIX_prior_close / 100        (annualized IV decimal)
    S     = SPY open,  K = round(S),  T = 1/252,  r = 5.25%
    mid   = BS straddle,  bid/ask = mid +/- 2%

VIX gives a cleaner anchor than ATR (it *is* an implied-vol measure), so the
spread can be tighter. Greeks (delta, gamma, vega, theta) come out of the same
BS call for hedging context.

Run
---
    python -m methods.method_2_vix
"""

from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from scipy import stats
from scipy.stats import norm

from common.data import download_spy_and_vix
from common.pricing import bs_straddle, approx_atm_straddle, RISK_FREE, T_0DTE

# --- Configuration ----------------------------------------------------------
YEAR = 2025
SPREAD_HALF = 0.02      # +/-2% around mid

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


# --- Backtest ---------------------------------------------------------------
def run_backtest(raw_df: pd.DataFrame, year: int) -> pd.DataFrame:
    year_df = raw_df[raw_df.index.year == year].copy()
    print(f"Backtesting {year}: {len(year_df)} trading days\n")

    results = []
    for date, row in year_df.iterrows():
        prior = raw_df[raw_df.index < date]
        if prior.empty:
            continue
        prior_vix = prior["VIX_Close"].dropna().iloc[-1]
        if np.isnan(prior_vix):
            continue

        S = row["SPY_Open"]
        K = round(S)
        sigma = prior_vix / 100.0

        bs = bs_straddle(S, K, T_0DTE, RISK_FREE, sigma)
        approx = approx_atm_straddle(S, sigma, T_0DTE)

        mid = bs["straddle"]
        bid = round(max(0.05, mid * (1 - SPREAD_HALF)), 2)
        ask = round(mid * (1 + SPREAD_HALF), 2)
        actual = round(abs(row["SPY_Close"] - K), 2)

        results.append({
            "Date": date,
            "SPY_Open": round(S, 2),
            "SPY_Close": round(row["SPY_Close"], 2),
            "SPY_High": round(row["SPY_High"], 2),
            "SPY_Low": round(row["SPY_Low"], 2),
            "Daily_Range": round(row["SPY_High"] - row["SPY_Low"], 2),
            "ATM_Strike": K,
            "VIX_Prior": round(prior_vix, 2),
            "IV_Pct": round(sigma * 100, 2),
            "BS_Call": bs["call"],
            "BS_Put": bs["put"],
            "BS_Mid": round(mid, 2),
            "BS_Approx": approx,
            "MM_Bid": bid,
            "MM_Ask": ask,
            "d1": bs["d1"],
            "d2": bs["d2"],
            "Delta_Call": bs["delta_call"],
            "Delta_Put": bs["delta_put"],
            "Gamma": bs["gamma"],
            "Vega": bs["vega"],
            "Theta": bs["theta_straddle"],
            "Actual": actual,
            "InMkt": bid <= actual <= ask,
            "Error": round(mid - actual, 2),
            "AbsError": round(abs(mid - actual), 2),
            "PctError": round((mid - actual) / actual * 100, 1) if actual > 0 else np.nan,
            "PnL": round(ask - actual, 2),
        })

    return pd.DataFrame(results).set_index("Date")


# --- Reporting --------------------------------------------------------------
def print_accuracy_report(df: pd.DataFrame):
    e = df["Error"]
    p = df["PnL"]
    print("=" * 70)
    print("  BLACK-SCHOLES VIX MARKET MAKER - ACCURACY REPORT 2025")
    print("  Inputs: Prior VIX Close -> sigma  |  T=1/252  |  r=5.25%")
    print("=" * 70)
    print("\n  PRICING ACCURACY")
    print(f"  {'Trading days analyzed':.<44} {len(df)}")
    print(f"  {'MAE (BS Mid vs Actual)':.<44} ${e.abs().mean():.3f}")
    print(f"  {'RMSE':.<44} ${np.sqrt((e ** 2).mean()):.3f}")
    print(f"  {'Mean Bias (+ = overprice)':.<44} ${e.mean():.3f}")
    print(f"  {'Avg % error':.<44} {df['PctError'].dropna().mean():.1f}%")
    print(f"  {'% trades inside bid-ask':.<44} {df['InMkt'].mean() * 100:.1f}%")
    print("\n  P&L AS STRADDLE SELLER (sell @ ask each day)")
    print(f"  {'Win rate':.<44} {(p > 0).mean() * 100:.1f}%")
    print(f"  {'Avg daily P&L (1 straddle)':.<44} ${p.mean():.2f}")
    print(f"  {'Total annual P&L (1/day)':.<44} ${p.sum():.2f}")
    print(f"  {'Best single day':.<44} ${p.max():.2f}")
    print(f"  {'Worst single day':.<44} ${p.min():.2f}")
    print("\n  GREEKS SUMMARY (avg across year)")
    print(f"  {'Avg VIX used as IV':.<44} {df['VIX_Prior'].mean():.2f}")
    print(f"  {'Avg BS Mid':.<44} ${df['BS_Mid'].mean():.2f}")
    print(f"  {'Avg Actual Straddle Value':.<44} ${df['Actual'].mean():.2f}")
    print(f"  {'Avg Delta (call leg, ATM ~ 0.50)':.<44} {df['Delta_Call'].mean():.4f}")
    print(f"  {'Avg Vega (per 1% IV move)':.<44} ${df['Vega'].mean():.4f}")
    print(f"  {'Avg Theta (per calendar day)':.<44} ${df['Theta'].mean():.4f}")
    print("=" * 70)


def plot_results(df: pd.DataFrame, save_path: str | None = None):
    BG, TEXT, ACCENT = "#161b22", "#e6edf3", "#00d4ff"
    GREEN, RED, YELLOW = "#39ff14", "#ff4444", "#ffd700"
    GREY, ORANGE = "#8b949e", "#ff8c00"

    fig = plt.figure(figsize=(18, 22))
    fig.patch.set_facecolor("#0d1117")
    gs = gridspec.GridSpec(4, 2, hspace=0.50, wspace=0.36)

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
    ax1.plot(df.index, df["BS_Mid"], color=ACCENT, lw=1.6, label="BS Mid (VIX-based)")
    ax1.plot(df.index, df["Actual"], color=YELLOW, lw=1.2, ls="--",
             label="Actual |Close-ATM|", alpha=0.9)
    ax1b = ax1.twinx()
    ax1b.plot(df.index, df["VIX_Prior"], color=ORANGE, lw=0.9, alpha=0.55,
              ls=":", label="VIX (prior day)")
    ax1b.set_ylabel("VIX", color=ORANGE, fontsize=9)
    ax1b.tick_params(colors=ORANGE, labelsize=8)
    sa(ax1, "SPY 0DTE ATM Straddle - BS/VIX Market Maker: Quote vs Realized (2025)")
    ax1.set_ylabel("Straddle Price ($)", color=GREY)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1b.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", facecolor=BG,
               edgecolor="#30363d", labelcolor=TEXT, fontsize=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(df["Error"], bins=40, color=ACCENT, alpha=0.82, edgecolor="#30363d")
    ax2.axvline(0, color="white", lw=1.5, ls="--", label="Zero error")
    ax2.axvline(df["Error"].mean(), color=YELLOW, lw=1.5,
                label=f"Bias ${df['Error'].mean():.2f}")
    mu, std = df["Error"].mean(), df["Error"].std()
    xf = np.linspace(df["Error"].min(), df["Error"].max(), 200)
    yf = norm.pdf(xf, mu, std) * len(df) * (df["Error"].max() - df["Error"].min()) / 40
    ax2.plot(xf, yf, color=RED, lw=1.5, label="Normal fit")
    sa(ax2, "Error Distribution (BS Mid - Actual)")
    ax2.set_xlabel("Error ($)")
    ax2.set_ylabel("Count")
    ax2.legend(facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=8)

    ax3 = fig.add_subplot(gs[1, 1])
    cum = df["PnL"].cumsum()
    col = GREEN if cum.iloc[-1] > 0 else RED
    ax3.plot(df.index, cum, color=col, lw=2)
    ax3.fill_between(df.index, 0, cum, where=cum >= 0, alpha=0.15, color=GREEN)
    ax3.fill_between(df.index, 0, cum, where=cum < 0, alpha=0.15, color=RED)
    ax3.axhline(0, color=GREY, lw=0.8, ls="--")
    tariff = df[(df.index >= "2025-04-02") & (df.index <= "2025-04-12")]
    if not tariff.empty:
        wd = tariff["PnL"].idxmin()
        ax3.annotate("Tariff Shock", xy=(wd, cum.loc[wd]), xytext=(wd, cum.loc[wd] + 25),
                     color=RED, fontsize=7.5, ha="center",
                     arrowprops=dict(arrowstyle="->", color=RED, lw=1))
    sa(ax3, "Cumulative MM P&L - Selling @ Ask (1/Day)")
    ax3.set_ylabel("Cum P&L ($)", color=GREY)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    ax4 = fig.add_subplot(gs[2, 0])
    sc = ax4.scatter(df["VIX_Prior"], df["BS_Mid"], c=df["PnL"], cmap="RdYlGn",
                     alpha=0.65, s=22, vmin=-10, vmax=10)
    sl, ic, r_val, *_ = stats.linregress(df["VIX_Prior"], df["BS_Mid"])
    xl = np.linspace(df["VIX_Prior"].min(), df["VIX_Prior"].max(), 100)
    ax4.plot(xl, sl * xl + ic, color=ACCENT, lw=1.5, label=f"Fit R2={r_val ** 2:.3f}")
    sa(ax4, "Prior VIX vs BS Straddle Mid (Color = P&L)")
    ax4.set_xlabel("VIX Prior Close")
    ax4.set_ylabel("BS Mid ($)")
    ax4.legend(facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=8)
    plt.colorbar(sc, ax=ax4, label="P&L ($)")

    ax5 = fig.add_subplot(gs[2, 1])
    sc2 = ax5.scatter(df["VIX_Prior"], df["Actual"], c=df["Error"], cmap="coolwarm",
                      alpha=0.65, s=22, vmin=-8, vmax=8)
    sl2, ic2, r2, *_ = stats.linregress(df["VIX_Prior"], df["Actual"])
    ax5.plot(xl, sl2 * xl + ic2, color=YELLOW, lw=1.5, label=f"R2={r2 ** 2:.3f}")
    sa(ax5, "Prior VIX vs Actual Straddle Value (Color = Error)")
    ax5.set_xlabel("VIX Prior Close")
    ax5.set_ylabel("Actual ($)")
    ax5.legend(facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=8)
    plt.colorbar(sc2, ax=ax5, label="Error ($)")

    ax6 = fig.add_subplot(gs[3, 0])
    monthly = df.groupby(df.index.month).agg(
        WR=("PnL", lambda x: (x > 0).mean() * 100),
        AvgVIX=("VIX_Prior", "mean"))
    months = [datetime(2025, m, 1).strftime("%b") for m in monthly.index]
    x = np.arange(len(months))
    ax6.bar(x, monthly["WR"], color=[GREEN if v >= 50 else RED for v in monthly["WR"]],
            alpha=0.8, edgecolor="#30363d")
    ax6.axhline(50, color=GREY, lw=1.2, ls="--")
    ax6b = ax6.twinx()
    ax6b.plot(x, monthly["AvgVIX"], color=ORANGE, marker="o", ms=5, lw=1.5)
    ax6b.set_ylabel("Avg VIX", color=ORANGE, fontsize=8)
    ax6b.tick_params(colors=ORANGE, labelsize=8)
    ax6.set_xticks(x)
    ax6.set_xticklabels(months)
    ax6.set_ylim(0, 100)
    sa(ax6, "Monthly Win Rate vs Avg VIX")
    ax6.set_ylabel("Win Rate (%)", color=GREY)

    ax7 = fig.add_subplot(gs[3, 1])
    ax7.plot(df.index, df["Delta_Call"], color=ACCENT, lw=1.2, label="Delta Call")
    ax7.axhline(0.5, color=GREY, lw=0.7, ls=":")
    ax7v = ax7.twinx()
    ax7v.plot(df.index, df["Vega"] * 100, color=YELLOW, lw=1.2, alpha=0.8, label="Vega x100")
    ax7v.set_ylabel("Vega x100 ($)", color=YELLOW, fontsize=8)
    ax7v.tick_params(colors=YELLOW, labelsize=8)
    sa(ax7, "BS Greeks Over Year (Delta & Vega)")
    ax7.set_ylabel("Delta", color=GREY)
    ax7.set_ylim(0.35, 0.65)
    ax7.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax7.legend(facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=8, loc="upper left")
    ax7v.legend(facecolor=BG, edgecolor="#30363d", labelcolor=YELLOW, fontsize=8, loc="upper right")

    fig.suptitle(
        "SPY 0DTE ATM STRADDLE - BLACK-SCHOLES / VIX MARKET MAKER (2025)\n"
        "sigma = Prior Day VIX/100  |  T = 1/252  |  r = 5.25%  |  K = round(SPY Open)  |  Spread +/-2%",
        color=TEXT, fontsize=12, fontweight="bold", y=0.997)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"\n   Chart saved to {save_path}")
    plt.show()


def main():
    print(f"Downloading SPY + VIX for {YEAR}...")
    raw = download_spy_and_vix(YEAR)
    results = run_backtest(raw, YEAR)
    print_accuracy_report(results)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, "method2_vix.csv")
    results.to_csv(csv_path)
    print(f"\n   Results saved to {csv_path}")

    plot_results(results, save_path=os.path.join(OUTPUT_DIR, "method2_vix.png"))


if __name__ == "__main__":
    main()
