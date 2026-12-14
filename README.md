# QST-01

European-equity quantitative momentum swing-trading research and paper simulation. GitHub Actions runs on weekdays at 18:00 Europe/Stockholm and uploads reports as a 30-day artifact.

## Run locally
```bash
python -m pip install -r requirements.txt
python qst01.py
python news.py
```

## Outputs
- `output/report.md`: next-session momentum plan, news and event-risk overlay, research summary
- `output/next_session_plan.csv`: ranked entry plans for the next trading session
- `output/signals.csv`: latest momentum score and conditions for each instrument
- `output/news.csv`: recent RSS headlines, heuristic sentiment, event flags and source links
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

## News overlay
The workflow fetches recent public Google News RSS headlines for each universe company and European macro markets. VADER plus a small financial keyword adjustment labels headline sentiment; event keywords flag earnings, guidance, corporate actions, regulatory issues, capital actions and management changes. News is contextual risk information only and cannot create or raise a trade signal. Headlines must be opened and verified; RSS is incomplete and headline sentiment is noisy.

## Research limitations
This is not yet an institutional-grade quant system. The current backtest is per-symbol rather than a synchronized portfolio simulation, and does not fully model concurrent exposure, cash, FX conversion, fees, taxes or slippage. Current constituents create survivorship bias. The Yahoo Finance feed can have gaps and adjusted-price quirks. Historical metrics are exploratory, not proof of predictive power. A proper next stage is point-in-time universe data, realistic costs, portfolio equity curve/drawdown/Sharpe, walk-forward validation and benchmark comparison.

This is research software, not an execution system or investment advice. It does not place live orders. No paid AI API key is required; news classification is deterministic and heuristic.
