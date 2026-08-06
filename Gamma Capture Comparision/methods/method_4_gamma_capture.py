"""
Method 4 - Gamma Capture (Barrier Crossing)
===========================================

Estimates realized volatility by counting how often price crosses a grid of
evenly-spaced horizontal barriers, then converting the crossing frequency into
an annualized vol:

    GC vol = barrier% * sqrt(avg_crossings_per_bar) * sqrt(bars_per_day) * sqrt(trading_days)

The barrier width is calibrated daily to the trailing 20-day (1-month) realized
vol, so the grid spacing adapts to the current regime. The resulting sigma feeds
Black-Scholes for the 0-DTE ATM straddle quote.

NOTE ON DATA
------------
The original Colab pulled live intraday windows around "today" via yfinance,
which only serves ~7 days of 1-min history and hard-coded some March 2026 dates.
This version keeps the Gamma Capture engine intact and demonstrates it on:

    (a) a single live-ish trading day from yfinance 1-min data, and
    (b) a reproducible synthetic 100-bar simulation (seeded), which is the part
        of the notebook that always runs regardless of data availability.

For a real backtest, feed the `gamma_capture_vol` engine the same 1-min bars
Method 3 uses (Dukascopy CSV) - the engine is source-agnostic.

Run
---
    python -m methods.method_4_gamma_capture
"""

from __future__ import annotations

import os
import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

from common.pricing import TRADING_DAYS, HOURS_PER_DAY

# --- Configuration ----------------------------------------------------------
TICKER = "SPY"
RISK_FREE = 0.04
T_0DTE = 1 / 252
HV_LOOKBACK = 21        # trailing closes for 20-day (1-month) HV
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


# --- Gamma Capture engine ---------------------------------------------------
def gamma_capture_vol(prices, barrier_pct: float, hr_day: float,
                      trading_days: int):
    """
    Estimate realized vol via barrier-crossing counts.

    Parameters
    ----------
    prices       : array-like of intraday prices
    barrier_pct  : barrier spacing as a fraction of the mid price
    hr_day       : trading hours per day (6.5 for RTH)
    trading_days : annualization factor (252)

    Returns
    -------
    gc_vol       : annualized volatility estimate
    df_cross     : per-barrier up/down crossing counts
    barrier_nom  : barrier spacing in $ nominal terms
    total_x      : total crossings across all barriers
    avg_x        : average crossings per bar (total / n_bars)
    """
    prices = np.asarray(prices)
    n = len(prices)
    mid = prices.mean()
    barrier_nom = mid * barrier_pct

    # Horizontal grid spanning the price range, padded so edges aren't missed.
    grid = np.arange(prices.min() - 2 * barrier_nom,
                     prices.max() + 2 * barrier_nom,
                     barrier_nom)

    rows = []
    for b in grid:
        above = (prices > b).astype(int)
        diffs = np.diff(above)
        up = int(np.sum(diffs == 1))     # crossed from below -> above
        down = int(np.sum(diffs == -1))  # crossed from above -> below
        total = up + down
        if total > 0:
            rows.append({
                "barrier": round(b, 4),
                "up": up,
                "down": down,
                "total": total,
                "ratio": round(up / down, 2) if down > 0 else np.inf,
            })

    df_cross = pd.DataFrame(rows)
    total_x = df_cross["total"].sum()
    avg_x = total_x / n
    gc_vol = barrier_pct * np.sqrt(avg_x) * np.sqrt(hr_day * 60) * np.sqrt(trading_days)
    return gc_vol, df_cross, barrier_nom, total_x, avg_x


def bs_straddle_simple(S, K, T, r, sig):
    """Compact BS call+put (used for the single-day demo quote)."""
    from scipy.stats import norm
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    call = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    put = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return call, put


# --- 20-day HV -> barrier width ---------------------------------------------
def calibrate_barrier_width(ticker: str = TICKER) -> float:
    """
    Barrier % = 20-day annualized HV / sqrt(252 * 6.5 * 60).
    Pull ~40 calendar days to guarantee 21 trading closes.
    """
    import yfinance as yf
    equity = yf.Ticker(ticker)
    today = datetime.date.today()
    start = today - datetime.timedelta(days=40)
    daily = equity.history(interval="1d", start=start, end=today)
    daily.index = daily.index.tz_convert("America/New_York")
    closes = daily["Close"].values[-HV_LOOKBACK:]

    log_rets = np.log(closes[1:] / closes[:-1])
    hv20_daily = log_rets.std()
    hv20_ann = hv20_daily * np.sqrt(TRADING_DAYS)
    barrier_pct = hv20_ann / np.sqrt(TRADING_DAYS * HOURS_PER_DAY * 60)

    print(f"20-Day HV window: {daily.index[-HV_LOOKBACK].date()} - {daily.index[-1].date()}")
    print(f"Daily rVol:       {hv20_daily * 100:.4f}%")
    print(f"20-Day HV (ann.): {hv20_ann * 100:.2f}%")
    print(f"Barrier %:        {barrier_pct * 100:.5f}%")
    return round(barrier_pct, 7)


# --- Live-ish single-day demo ----------------------------------------------
def demo_single_day(barrier_pct: float):
    """
    Pull the most recent full trading day of 1-min SPY bars from yfinance and
    run Gamma Capture on it, then price a straddle. Best-effort: yfinance only
    serves a few days of 1-min data.
    """
    import yfinance as yf
    spy = yf.Ticker(TICKER)
    df = spy.history(interval="1m", period="5d")
    if df.empty:
        print("  [demo] No intraday data returned by yfinance; skipping live demo.")
        return
    df.index = df.index.tz_convert("America/New_York")

    last_day = sorted(df.index.normalize().unique())[-1]
    session = df[df.index.normalize() == last_day].between_time("09:30", "16:00")
    prices = session["Close"].values
    if len(prices) < 60:
        print("  [demo] Latest session has too few bars; skipping live demo.")
        return

    gc_vol, df_cross, delta_usd, total_x, avg_x = gamma_capture_vol(
        prices, barrier_pct, HOURS_PER_DAY, TRADING_DAYS)

    S = prices[-1]
    K = round(S)
    call, put = bs_straddle_simple(S, K, T_0DTE, RISK_FREE, gc_vol)
    straddle = call + put
    half = max(straddle * 0.01, 0.05)

    print(f"\n  --- Live single-day demo ({last_day.date()}) ---")
    print(f"  Bars:            {len(prices)}")
    print(f"  Barrier delta:   ${delta_usd:.4f}")
    print(f"  Total crossings: {total_x}")
    print(f"  GC vol (annual): {gc_vol * 100:.2f}%")
    print(f"  S=${S:.2f}  K={K}")
    print(f"  BID ${straddle - half:.2f}  MID ${straddle:.2f}  ASK ${straddle + half:.2f}")


# --- Reproducible synthetic simulation --------------------------------------
def synthetic_simulation(save_path: str | None = None):
    """
    Seeded 100-bar random walk - the always-reproducible demonstration of the
    barrier-crossing engine and its diagnostic plot.
    """
    np.random.seed(42)
    theo_price_start = 680
    n_bars = 100
    minute_rets = np.random.normal(0, 0.0005, n_bars)
    prices = theo_price_start * np.cumprod(1 + minute_rets)
    times = pd.date_range("2024-01-15 09:30", periods=n_bars, freq="1min")

    gc_vol, df_cross, delta_usd, total_x, avg_x = gamma_capture_vol(
        prices, 0.000410, HOURS_PER_DAY, TRADING_DAYS)

    print("\n" + "=" * 45)
    print("  SYNTHETIC 100-BAR GAMMA CAPTURE DEMO")
    print(f"  Barrier spacing   : ${delta_usd:.4f}")
    print(f"  Active barriers   : {len(df_cross)}")
    print(f"  Total up          : {df_cross['up'].sum()}")
    print(f"  Total down        : {df_cross['down'].sum()}")
    print(f"  Avg crossings/bar : {avg_x:.4f}")
    print(f"  GC Vol (annual)   : {gc_vol * 100:.2f}%")
    print("=" * 45)

    print("\n-- Barrier Crossing Table (top 10 by total) --")
    print(df_cross.sort_values("total", ascending=False).head(10).to_string(index=False))

    _plot_synthetic(times, prices, df_cross, delta_usd, gc_vol, save_path)


def _plot_synthetic(times, prices, df_cross, delta_usd, gc_vol, save_path):
    fig = plt.figure(figsize=(14, 10), facecolor="#0d1117")
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35, height_ratios=[1.6, 1])
    ax_price = fig.add_subplot(gs[0, :])
    ax_up = fig.add_subplot(gs[1, 0])
    ax_down = fig.add_subplot(gs[1, 1])

    DARK, PANEL, BORDER = "#0d1117", "#161b22", "#30363d"
    BLUE, GREEN, RED, GOLD = "#58a6ff", "#3fb950", "#f85149", "#f0883e"
    MUTED, WHITE = "#8b949e", "#e6edf3"

    for ax in (ax_price, ax_up, ax_down):
        ax.set_facecolor(PANEL)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(WHITE)

    ax_price.plot(times, prices, color=BLUE, linewidth=1.6, zorder=3)
    grid = np.arange(prices.min() - 2 * delta_usd, prices.max() + 2 * delta_usd, delta_usd)
    for b in grid:
        ax_price.axhline(b, color=BORDER, linewidth=0.6, ls="--", alpha=0.7, zorder=1)
    ax_price.set_title("SPY - 1-Minute - 100 Bars  |  Barrier Grid Overlay",
                       fontsize=12, fontweight="bold", pad=10)
    ax_price.set_ylabel("Price ($)", fontsize=9)
    ax_price.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: pd.Timestamp(x).strftime("%H:%M")))
    ax_price.tick_params(axis="x", rotation=30)
    ax_price.text(0.01, 0.96,
                  f"GC Vol (ann.) = {gc_vol * 100:.2f}%   |   width = ${delta_usd:.4f}   "
                  f"|   barriers = {len(df_cross)}",
                  transform=ax_price.transAxes, fontsize=9, color=GOLD, va="top",
                  bbox=dict(facecolor=DARK, edgecolor=BORDER, boxstyle="round,pad=0.4", alpha=0.9))

    ax_up.barh(df_cross["barrier"], df_cross["up"], color=GREEN, alpha=0.85, height=delta_usd * 0.8)
    ax_up.set_title("Up Crossings per Barrier", fontsize=10, fontweight="bold")
    ax_up.set_xlabel("Count", fontsize=9)
    ax_up.set_ylabel("Barrier ($)", fontsize=9)
    ax_up.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    ax_down.barh(df_cross["barrier"], df_cross["down"], color=RED, alpha=0.85, height=delta_usd * 0.8)
    ax_down.set_title("Down Crossings per Barrier", fontsize=10, fontweight="bold")
    ax_down.set_xlabel("Count", fontsize=9)
    ax_down.set_ylabel("Barrier ($)", fontsize=9)
    ax_down.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    fig.suptitle("Gamma Capture Volatility - SPY Simulation",
                 color=WHITE, fontsize=14, fontweight="bold", y=1.01)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK)
        print(f"\n   Chart saved to {save_path}")
    plt.show()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Calibrate barrier width to trailing 20-day HV (needs network).
    try:
        barrier_pct = calibrate_barrier_width()
    except Exception as e:
        print(f"  [warn] Could not calibrate from live data ({e}); "
              f"using fallback barrier 0.000410.")
        barrier_pct = 0.000410

    # 2. Best-effort live single-day demo.
    try:
        demo_single_day(barrier_pct)
    except Exception as e:
        print(f"  [warn] Live demo skipped ({e}).")

    # 3. Always-reproducible synthetic simulation + plot.
    synthetic_simulation(save_path=os.path.join(OUTPUT_DIR, "method4_gamma_capture.png"))


if __name__ == "__main__":
    main()
