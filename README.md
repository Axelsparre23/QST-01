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
- `output/strategy_sensitivity.csv`: fixed score-threshold sensitivity across train/validation/test periods
- `output/entry_exit_experiments.csv`: fixed breakout/pullback and exit/target comparisons
- `output/expanded_universe_experiments.csv`: 44-instrument European 12-1 momentum research
- `output/sweden_universe_experiments.csv`: Swedish cross-sectional momentum by rank, market regime and exit
- `output/sweden_robustness_matrix.csv`: Swedish stop, exit, holding-period, regime and cost sensitivity
- `output/sweden_robust_candidate_cost_stress.csv`: top-5% Swedish breadth candidate at 1.0x–2.5x costs
- `output/sweden_rank70_omxspi_cost_stress.csv`: broader Swedish 12-1 momentum candidate, OMXSPI regime, 1.0x–2.5x costs
- `output/sweden_consistency_candidate_cost_stress.csv`: 85th/90th percentile Swedish momentum candidates at 1.0x–2.5x costs
- `output/sweden_swing_horizon_matrix.csv`: separate 15/30-session swing-horizon experiments
- `output/sweden_pullback_ema_swing_matrix.csv`: 15-session pullback entries with EMA20 exits
- `output/sweden_pullback_donchian_swing_matrix.csv`: 10/15-session pullback entries with Donchian exits
- `output/sweden_short_swing_candidate_cost_stress.csv`: short-horizon pullback candidates stress-tested at 1.0x–2.5x costs
- `output/sweden_short_swing_risk_sensitivity.csv`: short-swing return/drawdown sensitivity to 0.5%–1.5% risk per trade
- `output/sweden_candidate_cost_stress.csv` and `output/sweden_longhold_cost_stress.csv`: earlier candidate and longer-hold cost tests
- `output/walk_forward_folds.csv` and `output/walk_forward_summary.csv`: rolling 3-year training / 1-year out-of-sample tests, with 1.5x and 2.0x cost assumptions

## Strategy outline
- Universe: `universe.csv` (large caps). Regime: STOXX 50 above its 200-day SMA.
- Score: EMA trend 25, rising EMA50 15, 20-day breakout 20, 20/60-day momentum 20, volume 10, RSI 10.
- Signal: score >= 70 plus trend, rising EMA50, momentum and regime.
- Entry at next open; skip if >0.5 ATR above the close or >1 ATR below it. No position if fees would exceed the stop risk.
- Stop 2 ATR, target 2R. EMA20 exit or 15-session time exit fills at the following open.

## Architecture
`qst01.py` data, signals, plans, report; `engine.py` sizing, portfolio simulation, metrics;
`news.py` headline overlay. Tests: `python -m unittest discover -s tests`.

## Assumptions and limitations
Shared-cash simulation in SEK with whole shares (constants in `engine.py`). Commission and local-currency minimums use Avanza Mini-style rates (0.25%, minimum one local currency unit); automatic FX spread is modelled at 0.25% per side. Slippage remains a conservative 0.10% per side assumption. Verify your actual courtage class and each market's current fee schedule before relying on the model. Data: Yahoo Finance and Google News RSS. Survivorship bias,
earnings dates from Yahoo (live plans only, not backtested), no holiday calendar, walk-forward selection is research-only, price-only benchmark.
All cross-sectional, Swedish, European, short-horizon and walk-forward variants are research-only and do not alter the live scanner. Walk-forward selection requires at least 15 training trades, PF above 1.05, positive training return and drawdown no worse than 15%; otherwise it stays in cash. Historical folds remain exploratory because the universe and research design have been inspected; future paper trading is still required. The historical test slice has been inspected repeatedly and is no longer a pristine holdout; use future paper-trading observations for untouched validation. Research software: no live orders, not investment advice.
