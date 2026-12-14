"""Rolling walk-forward selection for research-only QST-01 strategies.

Each test year selects a candidate using only the preceding training window.
No candidate is promoted to the live scanner. Test windows are liquidated at
their end and transaction costs are applied during both selection and testing.
"""
from __future__ import annotations

import math
import pandas as pd
import engine


def choose_candidate(rows, min_trades=15, min_profit_factor=1.05,
                     max_drawdown_pct=-15.0):
    """Choose from training-only summaries; return None when no edge qualifies."""
    eligible = []
    for row in rows:
        trades = int(row.get("trades", 0) or 0)
        pf = row.get("profit_factor")
        ret = row.get("return_pct")
        drawdown = row.get("max_drawdown_pct")
        if trades < min_trades or pf is None or ret is None or drawdown is None:
            continue
        pf_value, return_value, drawdown_value = float(pf), float(ret), float(drawdown)
        if (math.isnan(pf_value) or not math.isfinite(return_value)
                or not math.isfinite(drawdown_value)):
            continue
        if pf_value < min_profit_factor or return_value <= 0:
            continue
        if float(drawdown) < max_drawdown_pct:
            continue
        score = float(ret) - 0.5 * abs(float(drawdown))
        eligible.append((score, str(row["name"])))
    return max(eligible)[1] if eligible else None


def make_folds(dates, train_years=3, test_years=1, warmup=252):
    """Create fixed-length rolling training windows and non-overlapping OOS folds."""
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
    if len(dates) <= warmup + 2:
        return []
    first = dates[warmup]
    last = dates[-1]
    test_start = first + pd.DateOffset(years=train_years)
    folds = []
    while test_start <= last:
        train_start_bound = test_start - pd.DateOffset(years=train_years)
        train_end_bound = test_start - pd.Timedelta(days=1)
        test_end_bound = min(test_start + pd.DateOffset(years=test_years) - pd.Timedelta(days=1), last)
        train_dates = dates[(dates >= train_start_bound) & (dates <= train_end_bound)]
        test_dates = dates[(dates >= test_start) & (dates <= test_end_bound)]
        if len(train_dates) > 2 and len(test_dates) > 2:
            folds.append({
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
            })
        test_start = test_start + pd.DateOffset(years=test_years)
    return folds


def _masked_frames(signal_frames, start, end, warmup=252):
    """Copy frames, enforce per-instrument warm-up, and allow signals only in window."""
    result = {}
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    for ticker, original in signal_frames.items():
        frame = original.loc[original.index <= end].copy()
        if frame.empty:
            continue
        signal = frame["signal"].fillna(False).astype(bool)
        if len(frame) <= warmup:
            signal[:] = False
        else:
            signal.iloc[:warmup] = False
        signal &= (frame.index >= start) & (frame.index <= end)
        frame["signal"] = signal
        result[ticker] = frame
    return result


def _summary(trades, equity, start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    curve = equity.loc[(equity.index >= start) & (equity.index <= end)]
    trade_rows = trades[
        trades.exit_date.between(start.date().isoformat(), end.date().isoformat())
    ] if len(trades) else trades
    stats = engine.curve_stats(curve) if len(curve) > 1 else {}
    pnl = trade_rows.pnl_sek if len(trade_rows) else pd.Series(dtype=float)
    loss = -float(pnl[pnl < 0].sum()) if len(pnl) else 0.0
    profit = float(pnl[pnl > 0].sum()) if len(pnl) else 0.0
    return {
        "trades": int(len(trade_rows)),
        "return_pct": stats.get("total_return_pct", 0.0),
        "max_drawdown_pct": stats.get("max_drawdown_pct", 0.0),
        "profit_factor": profit / loss if loss > 0 else (None if len(pnl) == 0 else float("inf")),
        "net_pnl_sek": float(pnl.sum()) if len(pnl) else 0.0,
        "equity_end": float(curve.iloc[-1]) if len(curve) else float(engine.CAPITAL),
    }


def _benchmark_return(benchmark, start, end):
    """Measure benchmark close-to-close return from the prior close through test end."""
    if benchmark is None:
        return None
    series = benchmark.dropna().copy()
    if series.empty:
        return None
    series.index = pd.to_datetime(series.index)
    series = series.sort_index()
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    prior = series.loc[series.index < start]
    through_end = series.loc[series.index <= end]
    if prior.empty or through_end.empty:
        return None
    start_value = float(prior.iloc[-1])
    end_value = float(through_end.iloc[-1])
    if start_value <= 0 or end_value <= 0:
        return None
    return (end_value / start_value - 1.0) * 100.0


def run_walk_forward(signal_sets, configs, currencies, fx, benchmark=None,
                      train_years=3, test_years=1, warmup=252,
                      selection_cost=1.5, test_costs=(1.5, 2.0),
                      min_trades=15):
    """Select on trailing history, then test once on the immediately following year.

    Each fold's test portfolio compounds from the previous OOS fold's ending
    capital. The same candidate is evaluated at 1.5x and 2.0x estimated costs.
    """
    all_dates = sorted({date for frames in signal_sets.values()
                        for frame in frames.values() for date in frame.index})
    folds = make_folds(all_dates, train_years, test_years, warmup)
    if not folds:
        return pd.DataFrame(), pd.DataFrame()

    base_capital = engine.CAPITAL
    capital_by_cost = {float(cost): base_capital for cost in test_costs}
    fold_rows = []
    try:
        for fold_no, fold in enumerate(folds, start=1):
            train_summaries = []
            for config in configs:
                frames = _masked_frames(signal_sets[config["name"]],
                                        fold["train_start"], fold["train_end"], warmup)
                engine.CAPITAL = base_capital
                trades, equity, _, _ = engine.simulate(
                    frames, currencies, fx,
                    stop_atr=config["stop_atr"], target_r=None,
                    max_hold=config["max_hold"], ema20_exit=False,
                    donchian_exit=True,
                    donchian_exit_lookback=config["exit_lookback"],
                    cost_multiplier=selection_cost,
                )
                summary = _summary(trades, equity, fold["train_start"], fold["train_end"])
                train_summaries.append({"name": config["name"], **summary})

            selected = choose_candidate(train_summaries, min_trades=min_trades)
            selected_config = next((c for c in configs if c["name"] == selected), None)
            for cost in test_costs:
                cost = float(cost)
                benchmark_return = _benchmark_return(
                    benchmark, fold["test_start"], fold["test_end"]
                )
                if selected_config is None:
                    test = {"trades": 0, "return_pct": 0.0, "max_drawdown_pct": 0.0,
                            "profit_factor": None, "net_pnl_sek": 0.0,
                            "equity_end": capital_by_cost[cost]}
                else:
                    frames = _masked_frames(signal_sets[selected],
                                            fold["test_start"], fold["test_end"], warmup)
                    engine.CAPITAL = capital_by_cost[cost]
                    trades, equity, _, _ = engine.simulate(
                        frames, currencies, fx,
                        stop_atr=selected_config["stop_atr"], target_r=None,
                        max_hold=selected_config["max_hold"], ema20_exit=False,
                        donchian_exit=True,
                        donchian_exit_lookback=selected_config["exit_lookback"],
                        cost_multiplier=cost,
                    )
                    test = _summary(trades, equity, fold["test_start"], fold["test_end"])
                    capital_by_cost[cost] = test["equity_end"]
                chosen_train = next((r for r in train_summaries if r["name"] == selected), None)
                fold_rows.append({
                    "fold": fold_no,
                    "train_start": fold["train_start"].date().isoformat(),
                    "train_end": fold["train_end"].date().isoformat(),
                    "test_start": fold["test_start"].date().isoformat(),
                    "test_end": fold["test_end"].date().isoformat(),
                    "selected_candidate": selected or "CASH",
                    "selection_train_return_pct": chosen_train["return_pct"] if chosen_train else None,
                    "selection_train_profit_factor": chosen_train["profit_factor"] if chosen_train else None,
                    "selection_train_trades": chosen_train["trades"] if chosen_train else 0,
                    "cost_multiplier": cost,
                    "test_trades": test["trades"],
                    "test_return_pct": test["return_pct"],
                    "test_benchmark_return_pct": benchmark_return,
                    "test_profit_factor": test["profit_factor"],
                    "test_net_pnl_sek": round(test["net_pnl_sek"], 2),
                    "test_max_drawdown_pct": test["max_drawdown_pct"],
                    "ending_capital_sek": round(test["equity_end"], 2),
                })
    finally:
        engine.CAPITAL = base_capital

    folds_frame = pd.DataFrame(fold_rows)
    summaries = []
    for cost, group in folds_frame.groupby("cost_multiplier"):
        ordered = group.sort_values("fold")
        total_return = (capital_by_cost[float(cost)] / base_capital - 1) * 100
        pnl = float(ordered.test_net_pnl_sek.sum())
        valid_pf = ordered[ordered.test_profit_factor.notna()]
        benchmark_returns = ordered.test_benchmark_return_pct.dropna()
        benchmark_compound = (
            (float((1.0 + benchmark_returns / 100.0).prod()) - 1.0) * 100.0
            if len(benchmark_returns) else None
        )
        # Combined trade-level PF is reconstructed from per-fold PF and net P&L
        # only for diagnostics; the fold table remains the authoritative detail.
        summaries.append({
            "cost_multiplier": float(cost),
            "oos_folds": int(len(ordered)),
            "selected_years": int((ordered.selected_candidate != "CASH").sum()),
            "oos_trades": int(ordered.test_trades.sum()),
            "compounded_oos_return_pct": round(total_return, 2),
            "benchmark_compounded_return_pct": round(benchmark_compound, 2)
                if benchmark_compound is not None else None,
            "excess_vs_benchmark_pct": round(total_return - benchmark_compound, 2)
                if benchmark_compound is not None else None,
            "net_pnl_sek": round(pnl, 2),
            "mean_test_profit_factor": round(float(valid_pf.test_profit_factor.mean()), 2)
                if len(valid_pf) else None,
            "positive_test_folds": int((ordered.test_return_pct > 0).sum()),
            "ending_capital_sek": round(float(capital_by_cost[float(cost)]), 2),
        })
    return folds_frame, pd.DataFrame(summaries)
