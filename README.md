# Gamma Capture: four ways to price a SPY 0-DTE straddle

A market maker quoting an at-the-money SPY straddle at the 9:30 open needs one number it can't observe: how much SPY will move before the 16:00 close. This project prices the same 0-DTE straddle four ways over 2025 and grades every quote against the same payoff at expiry.

Pricing and grading live in one shared module ([`common/pricing.py`](Gamma%20Capture%20Comparision/common/pricing.py)), so the **only** thing that differs between methods is how the volatility $\sigma$ is produced.

| # | Method | Where $\sigma$ comes from | Code |
|:-:|:--|:--|:--|
| 1 | Average True Range | 5-day ATR scaled to an expected move. No implied vol, no option chain | [`method_1_atr.py`](Gamma%20Capture%20Comparision/methods/method_1_atr.py) |
| 2 | VIX as implied vol | Prior day's VIX close fed into Black–Scholes | [`method_2_vix.py`](Gamma%20Capture%20Comparision/methods/method_2_vix.py) |
| 3 | Intraday realized vol | Prior day's standard deviation of 1-minute log returns | [`method_3_std_dev_log.py`](Gamma%20Capture%20Comparision/methods/method_3_std_dev_log.py) |
| 4 | Gamma Capture | Count of crossings through a grid of evenly spaced price barriers | [`method_4_gamma_capture.py`](Gamma%20Capture%20Comparision/methods/method_4_gamma_capture.py) |

## The estimators

**Method 3** annualizes the spread of one-minute log returns, with 390 one-minute bars in a session:

```math
\sigma_{RV} = \operatorname{std}\!\left(\ln\frac{C_i}{C_{i-1}}\right)\sqrt{252 \times 390}
```

**Method 4** counts how often price crosses barriers set a fixed percentage $b$ apart. If $\bar{N}$ is the average number of crossings per bar,

```math
\sigma_{GC} = b\,\sqrt{\bar{N}}\,\sqrt{\text{bars per day}}\,\sqrt{252}
```

The barrier width is recalibrated every day to the trailing 20-day realized volatility, so the grid adapts to the current regime. The resulting $\sigma_{GC}$ goes into Black–Scholes for the straddle quote.

**Worked example.** Take a barrier width of $b = 0.05\%$ and suppose price crosses a barrier on average $\bar{N} = 0.5$ times per one-minute bar. Then

```math
\sigma_{GC} = 0.0005 \times \sqrt{0.5} \times \sqrt{390} \times \sqrt{252} \approx 0.0005 \times 0.707 \times 19.75 \times 15.87 \approx 11.1\%
```

annualized, which is in the range SPY actually trades at in a calm market.

## Output

<p align="center">
  <img src="Gamma%20Capture%20Comparision/outputs/method4_gamma_capture.png" width="760" alt="Gamma Capture on 100 one-minute SPY bars: price path with the barrier grid, and up- and down-crossing counts per barrier">
</p>

<table>
  <tr>
    <td width="50%"><img src="Gamma%20Capture%20Comparision/outputs/method1_atr.png" alt="Method 1, ATR straddle quotes against realized payoff across 2025"></td>
    <td width="50%"><img src="Gamma%20Capture%20Comparision/outputs/method2_vix.png" alt="Method 2, VIX-fed Black–Scholes straddle quotes against realized payoff across 2025"></td>
  </tr>
  <tr>
    <td align="center">Method 1: ATR</td>
    <td align="center">Method 2: VIX into Black–Scholes</td>
  </tr>
</table>

Daily results for 2025 are in [`outputs/`](Gamma%20Capture%20Comparision/outputs) as CSV files (quote, bid/ask, realized payoff, error and P&L for every session).

> **Scope note.** Method 4 here runs on one recent trading day and a seeded 100-bar simulation, so it always runs. The full-year calibration of Gamma Capture on 2025 SPY minute bars, with statistical tests against Black–Scholes, is in the follow-up project **[Calibration-Model_0DTE](https://github.com/Prakhar-pratap-singh/Calibration-Model_0DTE)**.

## Run it

```bash
cd "Gamma Capture Comparision"
pip install -r requirements.txt

python -m methods.method_1_atr
python -m methods.method_2_vix
python -m methods.method_3_std_dev_log    # needs the Dukascopy 1-minute CSV, see data/README.md
python -m methods.method_4_gamma_capture
```

Each method also has a notebook in [`notebooks/`](Gamma%20Capture%20Comparision/notebooks). Market data isn't committed. [`data/README.md`](Gamma%20Capture%20Comparision/data/README.md) explains how to download it.

## Layout

```
Gamma Capture Comparision/
├── common/      shared Black–Scholes pricing, payoff grading, data loading
├── methods/     one module per volatility estimator
├── notebooks/   the same four methods as notebooks
├── outputs/     charts and daily CSV results
└── data/        download instructions (data itself is not committed)
```

Background on the barrier-crossing framework: [Gamma Capture read-me (PDF)](Gamma%20Capture%20Comparision/Gamma_Capture_Barrier_Crossing%20-Read%20me.pdf).

Part of the Gamma Capture research project sponsored by Louis Pellathy (OptionsTree). Author: [Prakhar Singh](https://github.com/Prakhar-pratap-singh).
