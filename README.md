# QST-01

European-equity momentum swing-trading research and paper simulation. GitHub Actions runs on weekdays at 18:00 Europe/Stockholm and uploads reports as a 30-day artifact.

## Run locally
```bash
python -m pip install -r requirements.txt
python qst01.py
```

## Outputs
- `output/report.md`: next-session momentum plan and research summary
- `output/next_session_plan.csv`: ranked entry plans for the next trading session
- `output/signals.csv`: latest momentum score and conditions for each instrument
- `output/trades.csv`: historical simulated closed trades
- `output/metrics.csv`: summary metrics

## Strategy outline
- Selected European large-cap equities in `universe.csv`
- Market regime: STOXX 50 above its 200-day SMA
- Momentum trend: close > EMA20 > EMA50 > EMA200, with EMA50 rising over 20 sessions
- Breakout: close above the previous 20-session high
- Relative strength: 20-session return > 2% and 60-session return > 5%
- Volume confirmation: volume > 1.2 times its 20-day average
- RSI confirmation: RSI14 between 55 and 75
- Score threshold: 70/100, plus trend, rising EMA50, positive momentum and market regime
- Signal uses completed daily data after the close; entry plan is for the next session open
- Gap filter: skip if next open is >0.5 ATR above signal-day close
- Initial stop: 2 ATR below actual fill; target: 2R; exit below EMA20 or after 15 calendar days
- Intended risk budget: 0.5% of 10,000 SEK per trade; sizing remains simplified

## Timing and limitations
The evening report is designed to be used the following trading session; no new morning report is needed. It cannot know the next opening price in advance. If the stock opens above the stated maximum entry, skip it rather than chase it. Stops and targets must be recalculated from the actual fill.

This is research software, not an execution system or investment advice. Daily bars cannot resolve intraday stop/target ordering; stop-first is assumed. FX, taxes, commissions, slippage and overlapping portfolio exposure are simplified or omitted. Current constituents create survivorship bias. Historical results are exploratory and do not demonstrate future profitability.

No OpenAI API key is required; reports are deterministic and do not use a paid AI API.
