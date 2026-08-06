# Data folder

Market data lives here but is **not committed** (see `.gitignore`) — files are
large and can be re-downloaded.

## Method 3 (Std Dev of Log Returns) — Dukascopy 1-minute SPY

The full-year 2025 backtest needs 1-minute OHLCV for SPY. `yfinance` only
serves ~30 days of 1-min data, so use Dukascopy for the full year.

Download once with the `dukascopy-node` CLI (needs Node.js):

```bash
npm install -g dukascopy-node
npx dukascopy-node -i spyusd -from 2025-01-01 -to 2026-01-02 -t m1 -p bid -f csv --volumes true
```

Move/rename the resulting CSV to:

```
data/spyusd_m1_2025.csv
```

Then run `python -m methods.method_3_std_dev_log` with `DATA_SOURCE = "csv"`.

To smoke-test the pipeline without Dukascopy, set `DATA_SOURCE = "yfinance"`
in `methods/method_3_std_dev_log.py` (recent days only).
