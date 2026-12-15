# QST-01 backtest integrity audit

Date: 2026-12-15
Scope: review of the active Swedish 1–15-session pullback paper strategy and Run #80 research artifact.
Status: audit only; no active scanner or risk settings changed.

## Executive conclusion

Do not promote a new strategy and do not treat the current positive backtest as evidence of a durable trading edge. The current strategy's reported return is small relative to the benchmark and highly sensitive to the small sample and cost assumptions. The Run #80 relative-strength candidate does not pass the untouched-test requirement.

## Verified Run #80 results

Source: `qst01-report-80` artifact, generated 2026-12-14, data through 2026-12-11.

- Active pullback strategy: 99 closed trades; +3.32% total return; +0.36% CAGR; -2.32% maximum drawdown; profit factor 1.30; Sharpe 0.30.
- Gross realized trade P&L: 976.30 SEK; estimated costs: 643.88 SEK; net realized trade P&L: 332.47 SEK.
- OMXSGI gross total-return benchmark: +159.19% over the same full period. The strategy materially underperformed.
- Train/validation/test equity returns: +0.64% / +0.52% / +2.17%. The test slice has only 23 closed trades.
- Test trade P&L is concentrated: 2025 contributed +278.68 SEK of the strategy's +332.47 SEK total realized P&L; 2026 contributed only +19.34 SEK.
- Exit attribution: 70 time exits generated +934.80 SEK; 16 Donchian-20 exits lost -490.09 SEK; stop and gap-stop exits lost a further -347.39 SEK. This is a useful diagnostic, not proof that changing the exit will improve future results.
- A simple IID bootstrap of the 99 net trade outcomes gives an approximate 95% interval for mean trade P&L of -2.91 to +9.66 SEK. This ignores serial dependence, regime clustering and the research-selection process, so it is only a warning about uncertainty, not a formal significance test.

## Run #80 relative-strength candidate

Source: `sweden_pullback_rs60_quality_cost_stress.csv`.

The highest reported full-period result in the selected row is +5.06% at 1.5x costs, but its test-period return is only +0.40% across 13 closed trades. At 2.0x costs its test return is -0.10%; at 2.5x costs it is -0.13%. It fails the requirement for positive test-period performance under cost stress. Keep PR #120 research-only and do not merge/promote its candidate.

## Code-path review

The initial breakout signal construction in `main()` feeds earlier diagnostic experiments. Later in `main()`, the active scanner is explicitly rebuilt with `strategy="pullback"` and the fixed active settings (3 ATR stop, 2R target, 20-session-low exit, 15-session maximum hold, 1.5x costs). The active strategy wiring is consistent with the Run #80 report; the earlier breakout call is not the active scanner.

The simulator also explicitly models next-session-open entries, gap stops, conservative stop-before-target ordering on daily bars, scheduled next-open exits, terminal liquidation and per-side costs. These are positive implementation controls, but unit tests cannot establish the quality of the underlying historical data.

## Material research limitations

1. **Survivorship bias:** the Swedish research universe is a fixed list of currently known/currently listed companies. Historical constituents and delisted securities are not represented. This can materially inflate historical results.
2. **Holdout contamination:** the historical test slice has been examined repeatedly across strategy and parameter experiments. It is no longer an untouched holdout. Future paper trading or a newly sourced independent dataset is needed for a genuinely fresh evaluation.
3. **Small sample:** 99 trades overall and 23 active-strategy test trades are insufficient to establish a stable edge. The selected Run #80 candidate has only 13 test trades.
4. **Benchmark gap:** the active strategy's +3.32% full-period return is not economically compelling beside the +159.19% OMXSGI total-return benchmark. Report absolute return and benchmark-relative return together.
5. **Execution assumptions:** commission, minimum fees and slippage are estimates. Daily OHLC bars cannot determine the true intraday ordering of stops and targets; the current conservative stop-first rule is appropriate but still approximate. Gap-through-stop losses can exceed planned risk.
6. **Corporate actions and data provenance:** the price downloader uses Yahoo Finance with `auto_adjust=True`. Document the adjustment semantics, validate split/dividend handling and volume consistency, and add data-quality checks before relying on volume gates or absolute-price position sizing.
7. **Period attribution:** period tables classify closed trades by exit date while the portfolio is continuous across chronological slices. Trades crossing a boundary can have entry costs and exposure in one slice and their exit P&L in another. Add explicit boundary accounting or a separate fold-reset simulation before interpreting trade-level period statistics.
8. **Multiple testing:** many variants have been explored on the same historical data. Selecting the best row from a grid creates selection bias even when the grid is predeclared. Keep all candidate selection inside training data and treat validation/test as one-time diagnostics.

## Required next steps before further strategy optimization

1. Add data-quality and provenance checks: duplicate dates, missing OHLC, non-positive prices, impossible OHLC relationships, stale bars, split discontinuities, missing FX and volume discontinuities.
2. Add tests for trade accounting invariants: initial risk sizing, entry/exit fee reconciliation, cash plus marked positions equals equity, and terminal liquidation.
3. Make period/fold accounting explicit: either flatten positions at fold boundaries with costs or carry positions and report boundary holdings separately.
4. Replace the current-constituent historical universe with point-in-time constituents including delisted securities, or clearly limit claims to a survivorship-biased research universe.
5. Freeze a small number of strategy families and hypotheses before another test. Avoid large parameter sweeps and avoid changing risk to force a positive return.
6. Use a fresh forward paper-trading period as the next untouched validation. No live execution until a meaningful sample survives realistic costs and multiple regimes.

## Promotion gate

A candidate is not eligible for promotion solely because full-period return or profit factor is positive. Require positive out-of-sample net expectancy after at least 2x estimated costs, positive results across multiple chronological folds, acceptable drawdown, adequate trade count, benchmark-relative reporting, and a forward paper sample. If no candidate passes, the correct scanner decision is WAIT / cash.

## Safety and scope

This repository remains research and paper trading only. This audit makes no broker calls, sends no orders, changes no active risk limits, and does not claim that a profitable strategy has been found.
