"""
Shared pricing utilities for the SPY 0-DTE ATM straddle market-maker project.

Every method (ATR, VIX, Std-Dev-of-Log-Returns, Gamma Capture) ultimately needs
the same two things:

    1. A way to turn a volatility estimate into a straddle price.
    2. A consistent "actual value at expiry" measurement to grade against.

Keeping them here means all four methods are compared on identical machinery —
the ONLY thing that differs between methods is how sigma (the vol estimate) is
produced.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

# --- Project-wide constants -------------------------------------------------
RISK_FREE = 0.0525        # ~2025 Fed Funds, annualized
T_0DTE = 1 / 252          # one trading day expressed in years
TRADING_DAYS = 252
BARS_PER_DAY = 390        # 1-min RTH bars, 9:30-16:00
HOURS_PER_DAY = 6.5


def bs_straddle(S: float, K: float, T: float, r: float, sigma: float) -> dict:
    """
    Exact Black-Scholes ATM straddle price + Greeks.

    Parameters
    ----------
    S     : spot price (SPY open)
    K     : strike (ATM = round(S))
    T     : time to expiry in YEARS (0DTE = 1/252)
    r     : risk-free rate, annualized decimal
    sigma : implied/realized vol, annualized decimal (VIX 20 -> 0.20)

    Returns
    -------
    dict with call, put, straddle, d1, d2, and Greeks. Returns NaNs if inputs
    are degenerate (non-positive sigma/S/K/T).
    """
    if T <= 0 or sigma is None or np.isnan(sigma) or sigma <= 0 or S <= 0 or K <= 0:
        keys = ["call", "put", "straddle", "d1", "d2", "delta_call",
                "delta_put", "gamma", "vega", "theta_straddle"]
        return {k: np.nan for k in keys}

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc = np.exp(-r * T)

    call = S * norm.cdf(d1) - K * disc * norm.cdf(d2)
    put = K * disc * norm.cdf(-d2) - S * norm.cdf(-d1)
    straddle = call + put

    delta_call = norm.cdf(d1)
    delta_put = delta_call - 1.0
    gamma = norm.pdf(d1) / (S * sigma * sqrt_T)
    vega = S * norm.pdf(d1) * sqrt_T / 100.0            # per 1% IV move
    theta_call = (-(S * norm.pdf(d1) * sigma) / (2 * sqrt_T)
                  - r * K * disc * norm.cdf(d2)) / 365
    theta_put = (-(S * norm.pdf(d1) * sigma) / (2 * sqrt_T)
                 + r * K * disc * norm.cdf(-d2)) / 365

    return {
        "call": round(call, 4),
        "put": round(put, 4),
        "straddle": round(straddle, 4),
        "d1": round(d1, 6),
        "d2": round(d2, 6),
        "delta_call": round(delta_call, 4),
        "delta_put": round(delta_put, 4),
        "gamma": round(gamma, 6),
        "vega": round(vega, 4),
        "theta_straddle": round(theta_call + theta_put, 4),
    }


def approx_atm_straddle(S: float, sigma: float, T: float) -> float:
    """
    Fast ATM approximation (S = K, r ~ 0):
        straddle ~ S * sigma * sqrt(2T/pi) = 0.7979 * S * sigma * sqrt(T)
    Useful as a sanity check against the full BS formula.
    """
    return round(S * sigma * np.sqrt(2 * T / np.pi), 4)


def actual_straddle_value(spy_open: float, spy_close: float) -> float:
    """
    Realized 0DTE straddle value at expiry.

    A 0DTE straddle struck ATM pays |S_close - K| at 4pm, where the strike
    K = round(open). This is the cleanest measurable "truth" from daily OHLC.
    It understates true value vs. the intraday high/low path, but it is
    consistent across all four methods so comparisons are fair.
    """
    atm_strike = round(spy_open)
    return abs(spy_close - atm_strike)


def make_market(mid_price: float, spread_half: float, min_tick: float = 0.05) -> dict:
    """
    Wrap a fair mid into a two-sided quote.

    Bid = mid * (1 - spread_half), Ask = mid * (1 + spread_half), floored at
    the exchange minimum tick.
    """
    if mid_price is None or np.isnan(mid_price):
        return None
    half = mid_price * spread_half
    bid = max(min_tick, round(mid_price - half, 2))
    ask = round(mid_price + half, 2)
    return {"bid": bid, "mid": round(mid_price, 2), "ask": ask,
            "spread": round(ask - bid, 2)}
