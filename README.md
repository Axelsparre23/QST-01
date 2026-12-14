# QST-01

European-equity swing-trading research and paper simulation. GitHub Actions runs on weekdays at 18:00 Europe/Stockholm and uploads reports as a 30-day artifact.

## Run locally
```bash
python -m pip install -r requirements.txt
python qst01.py
```

## Outputs
- `output/report.md`: latest signal summary and simulation overview
- `output/signals.csv`: latest score and signal for each downloaded instrument
- `output/trades.csv`: historical simulated closed trades
- `output/metrics.csv`: summary metrics

## Strategy outline
- Selected European large-cap equities in `universe.csv`
- Market filter: STOXX 50 above its 200-day SMA
- Trend: close above EMA50, EMA50 above EMA200, EMA50 rising over 20 sessions
- Relative strength: positive 60-session return
- Setup: RSI 40–55, volume below 20-day average, close above prior day's high
- Entry: next session open; stop 2 ATR; target 2R; EMA20 close exit; 15-calendar-day time exit
- Intended risk budget: 0.5% of 10,000 SEK per trade; sizing is simplified

## Limitations
This is research software, not an execution system or investment advice. Current constituents create survivorship bias. Daily bars cannot resolve intraday stop/target ordering; stop-first is assumed. FX, taxes, commissions, slippage and overlapping portfolio exposure are simplified or omitted. Yahoo Finance coverage and adjusted data can change. Backtest results are exploratory and do not demonstrate future profitability. Validate data, costs, parameters and a point-in-time universe before relying on results.

No OpenAI API key is required; reports are deterministic and do not use a paid AI API.

Validation trigger added temporarily.

Validation guard fixed.
