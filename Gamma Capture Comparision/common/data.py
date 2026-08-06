"""
Shared data-loading helpers.

Methods 1, 2 and 4 pull from yfinance. Method 3 uses Dukascopy 1-minute data
(handled inside that method because it needs a Node.js CLI). These helpers
cover the yfinance daily/intraday paths.
"""

from __future__ import annotations

import pandas as pd


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance sometimes returns a MultiIndex on columns; flatten it."""
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df


def download_daily(ticker: str, year: int) -> pd.DataFrame:
    """
    Daily OHLCV for `ticker`, pulled from the prior year through the following
    year so there is enough warmup history for rolling indicators (e.g. ATR).
    """
    import yfinance as yf
    start = f"{year - 1}-01-01"
    end = f"{year + 1}-01-01"
    df = yf.download(ticker, start=start, end=end,
                     auto_adjust=True, progress=False)
    df = _flatten_columns(df)
    df.index = pd.to_datetime(df.index)
    return df


def download_spy_and_vix(year: int, spy_ticker: str = "SPY",
                         vix_ticker: str = "^VIX") -> pd.DataFrame:
    """
    Download SPY OHLC + VIX close, aligned on SPY's trading calendar.
    Returns columns: SPY_Open, SPY_High, SPY_Low, SPY_Close, VIX_Close.
    """
    import yfinance as yf
    start = f"{year - 1}-12-01"
    end = f"{year + 1}-01-15"
    spy = yf.download(spy_ticker, start=start, end=end,
                      auto_adjust=True, progress=False)
    vix = yf.download(vix_ticker, start=start, end=end,
                      auto_adjust=True, progress=False)
    spy = _flatten_columns(spy)
    vix = _flatten_columns(vix)

    df = spy[["Open", "High", "Low", "Close"]].copy()
    df.columns = ["SPY_Open", "SPY_High", "SPY_Low", "SPY_Close"]
    df["VIX_Close"] = vix["Close"].reindex(df.index).ffill()
    df.index = pd.to_datetime(df.index)
    return df
