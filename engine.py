"""Sizing, portfolio simulation and metrics. Pure functions, no network access."""
import math
import numpy as np
import pandas as pd

CAPITAL = 10000.0
RISK_FRACTION = 0.005
MAX_POSITIONS = 5
MAX_POSITION_FRACTION = 0.20
MAX_EXPOSURE = 0.80
MAX_HOLD = 15              # trading sessions, including entry and exit sessions
MAX_ENTRY_GAP_ATR = 0.50
STOP_ATR = 2.0
MAX_GAP_DOWN_ATR = 1.0
TARGET_R = 2.0

# Cost ASSUMPTIONS, per side. Replace with your broker's actual price list.
COMMISSION = 0.0025
MIN_FEE_LOCAL = 1.0
SLIPPAGE = 0.0010          # half spread plus slippage
FX_FEE = 0.0025            # non-SEK instruments only


def side_cost(notional_sek, currency, fx, cost_multiplier=1.0):
    """Avanza Mini-style commission, minimum one unit of the traded currency.

    fx is SEK per unit of local currency. FX conversion spread is charged per side
    for non-SEK instruments; slippage remains a separate conservative assumption.
    """
    if cost_multiplier <= 0:
        raise ValueError("cost_multiplier must be positive")
    minimum_sek = MIN_FEE_LOCAL * fx
    cost = max(notional_sek * COMMISSION, minimum_sek) + notional_sek * SLIPPAGE
    if currency != "SEK":
        cost += notional_sek * FX_FEE
    return cost * cost_multiplier


def position_size(equity, cash, exposure, price, atr, fx, currency, stop_atr=STOP_ATR, cost_multiplier=1.0, risk_fraction=RISK_FRACTION):
    """Whole shares such that stop loss plus both-side costs stays within the risk budget."""
    if not all(math.isfinite(v) and v > 0 for v in (equity, price, atr, fx, risk_fraction)):
        return 0
    price_sek = price * fx
    notional_limit = min(equity * MAX_POSITION_FRACTION,
                         equity * MAX_EXPOSURE - exposure, cash)
    shares = int(max(notional_limit, 0) // price_sek)
    budget = equity * risk_fraction
    while shares > 0:
        notional = shares * price_sek
        costs = 2 * side_cost(notional, currency, fx, cost_multiplier)
        stop_loss = shares * stop_atr * atr * fx
        if costs > stop_loss:
            return 0
        if (stop_loss + costs <= budget
                and notional + side_cost(notional, currency, fx, cost_multiplier) <= cash):
            break
        shares -= 1
    return shares


def simulate(scored, currencies, fx, *, stop_atr=STOP_ATR, target_r=TARGET_R,
             max_hold=MAX_HOLD, ema20_exit=True, donchian_exit=False, donchian_exit_lookback=20,
             cost_multiplier=1.0, risk_fraction=RISK_FRACTION):
    """Shared-cash simulation. Signals at close fill next available ticker session open.

    Intraday stops are conservatively assumed to execute before targets. EMA20 and
    time exits fill at the next open. Any remaining positions are liquidated at the
    final available close and explicitly recorded as end_of_test trades.
    Defaults preserve the live strategy; optional parameters are for research.
    """
    if stop_atr <= 0 or (target_r is not None and target_r <= 0) or max_hold < 2 or donchian_exit_lookback < 2 or cost_multiplier <= 0 or not 0 < risk_fraction <= 1:
        raise ValueError("stop_atr must be positive, target_r positive or None, and max_hold >= 2")
    # Build the shared calendar and per-date ticker lists once. The previous
    # implementation scanned every instrument for every global date in every
    # parameter simulation, which made research grids unnecessarily expensive.
    date_tickers = {}
    for ticker, frame in scored.items():
        for date in frame.index:
            date_tickers.setdefault(date, []).append(ticker)
    dates = sorted(date_tickers)
    rates = {c: s.reindex(s.index.union(dates)).ffill() for c, s in fx.items()}
    rows = {t: dict(zip(d.index, d.itertuples())) for t, d in scored.items()}
    cash, open_pos, pending, trades, curve = CAPITAL, {}, {}, [], []
    skipped = {"gap": 0, "size": 0, "slots": 0}
    closed_today = set()
    # Keep the last local-currency close so positions on closed exchanges can
    # still be marked in SEK using the latest available FX rate each global day.
    last_close = {ticker: None for ticker in scored}

    def rate(ticker, date):
        c = currencies[ticker]
        return 1.0 if c == "SEK" else float(rates[c].loc[date])

    def close_out(ticker, price, date, reason):
        nonlocal cash
        p = open_pos.pop(ticker)
        exit_value = p["shares"] * price * rate(ticker, date)
        exit_fee = side_cost(exit_value, currencies[ticker], rate(ticker, date), cost_multiplier)
        cash += exit_value - exit_fee
        gross_pnl = exit_value - p["entry_notional_sek"]
        total_cost = p["entry_fee_sek"] + exit_fee
        pnl = gross_pnl - total_cost
        closed_today.add(ticker)
        trades.append({
            "ticker": ticker, "currency": currencies[ticker],
            "entry_date": p["date"].date().isoformat(),
            "exit_date": date.date().isoformat(),
            "entry": round(p["entry"], 4), "exit": round(price, 4),
            "shares": p["shares"],
            "entry_notional_sek": round(p["entry_notional_sek"], 2),
            "exit_notional_sek": round(exit_value, 2),
            "gross_pnl_sek": round(gross_pnl, 2),
            "entry_cost_sek": round(p["entry_fee_sek"], 2),
            "exit_cost_sek": round(exit_fee, 2),
            "total_cost_sek": round(total_cost, 2),
            "pnl_sek": round(pnl, 2),
            "initial_risk_sek": round(p["risk_sek"], 2),
            "initial_risk_pct_equity": round(p["risk_sek"] / p["entry_equity_sek"] * 100, 3),
            "position_fraction_pct": round(p["entry_notional_sek"] / p["entry_equity_sek"] * 100, 3),
            "gross_r_multiple": round(gross_pnl / p["risk_sek"], 3),
            "r_multiple": round(pnl / p["risk_sek"], 3),
            "sessions_held": p["held"], "exit_reason": reason
        })

    for date in dates:
        closed_today.clear()
        today = date_tickers[date]

        # Revalue existing positions in SEK even when their local exchange is
        # closed today. Use the last local close and today's latest available FX.
        for t, p in open_pos.items():
            if last_close[t] is not None:
                p["mark"] = last_close[t] * rate(t, date)

        # 1. Exits scheduled at the prior close, plus gap stop/target exits.
        for t in [t for t in today if t in open_pos]:
            p, bar = open_pos[t], rows[t][date]
            p["held"] += 1
            if bar.open <= p["stop"]:
                close_out(t, bar.open, date, "gap_stop")
            elif p["exit_next"]:
                close_out(t, bar.open, date, p["exit_next"])
            elif bar.open >= p["target"]:
                close_out(t, bar.open, date, "gap_target")

        # 2. Pending orders are consumed on the next available bar for that ticker.
        orders = sorted((pending.pop(t) for t in today if t in pending),
                        key=lambda o: (-o["score"], -o["rs60"], o["ticker"]))
        for o in orders:
            t, bar = o["ticker"], rows[o["ticker"]][date]
            if t in open_pos or t in closed_today:
                continue
            if (bar.open > o["close"] + MAX_ENTRY_GAP_ATR * o["atr"]
                    or bar.open < o["close"] - MAX_GAP_DOWN_ATR * o["atr"]):
                skipped["gap"] += 1
                continue
            if len(open_pos) >= MAX_POSITIONS:
                skipped["slots"] += 1
                continue
            r = rate(t, date)
            exposure = sum(p["shares"] * p["mark"] for p in open_pos.values())
            entry_equity = cash + exposure
            shares = position_size(entry_equity, cash, exposure, bar.open,
                                   o["atr"], r, currencies[t], stop_atr=stop_atr,
                                   cost_multiplier=cost_multiplier, risk_fraction=risk_fraction)
            if shares == 0:
                skipped["size"] += 1
                continue
            notional = shares * bar.open * r
            entry_fee = side_cost(notional, currencies[t], r, cost_multiplier)
            cash -= notional + entry_fee
            risk = stop_atr * o["atr"]
            open_pos[t] = {
                "date": date, "entry": bar.open, "shares": shares,
                "entry_notional_sek": notional, "entry_fee_sek": entry_fee,
                "risk_sek": shares * risk * r + 2 * entry_fee,
                "entry_equity_sek": entry_equity,
                "stop": bar.open - risk, "target": (bar.open + target_r * risk) if target_r is not None else math.inf,
                "held": 1, "exit_next": None, "mark": bar.open * r
            }

        # 3. Intraday stop/target, then close-based exit decisions.
        for t in today:
            bar = rows[t][date]
            last_close[t] = bar.close
            if t in open_pos:
                p = open_pos[t]
                if bar.low <= p["stop"]:
                    close_out(t, p["stop"], date, "stop")
                elif bar.high >= p["target"]:
                    close_out(t, p["target"], date, "target")
                else:
                    p["mark"] = bar.close * rate(t, date)
                    if ema20_exit and bar.close < bar.ema20:
                        p["exit_next"] = "ema20"
                    elif donchian_exit and bar.close < getattr(bar, f"low{donchian_exit_lookback}_prev"):
                        p["exit_next"] = f"donchian{donchian_exit_lookback}"
                    elif p["held"] >= max(max_hold - 1, 1):
                        # Exit at next open, making total holding time MAX_HOLD sessions.
                        p["exit_next"] = "time"
            if (t not in open_pos and t not in closed_today
                    and bool(bar.signal) and bar.atr > 0):
                pending[t] = {"ticker": t, "close": bar.close, "atr": bar.atr,
                              "score": bar.score, "rs60": bar.rs60}

        # 4. Liquidate on each instrument's final available bar, not merely the
        # final global date (some instruments have shorter/staler histories).
        for t in list(open_pos):
            if date == scored[t].index[-1]:
                close_out(t, rows[t][date].close, date, "end_of_test")

        curve.append((date, cash + sum(p["shares"] * p["mark"] for p in open_pos.values())))

    equity = pd.Series(dict(curve), dtype=float)
    return pd.DataFrame(trades), equity, skipped, len(open_pos)


def curve_stats(equity):
    if len(equity) < 2:
        return {}
    ret = equity.pct_change().dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    per_year = len(ret) / years
    downside = math.sqrt(float((ret.clip(upper=0) ** 2).mean()))
    total = equity.iloc[-1] / equity.iloc[0] - 1
    return {
        "total_return_pct": round(total * 100, 2),
        "cagr_pct": round(((1 + total) ** (1 / years) - 1) * 100, 2),
        "max_drawdown_pct": round(float((equity / equity.cummax() - 1).min()) * 100, 2),
        "sharpe_rf0": round(float(ret.mean() / ret.std() * math.sqrt(per_year)), 2) if ret.std() > 0 else None,
        "sortino_rf0": round(float(ret.mean() / downside * math.sqrt(per_year)), 2) if downside > 0 else None,
    }


def trade_stats(trades):
    if trades.empty:
        return {"trades": 0}
    p = trades.pnl_sek
    loss = -p[p < 0].sum()
    return {"trades": len(p), "win_rate_pct": round(float((p > 0).mean()) * 100, 2),
            "profit_factor": round(float(p[p > 0].sum() / loss), 2) if loss > 0 else None,
            "expectancy_sek": round(float(p.mean()), 2),
            "expectancy_r": round(float(trades.r_multiple.mean()), 3),
            "avg_sessions_held": round(float(trades.sessions_held.mean()), 1)}


def period_table(equity, trades, benchmark=None):
    """Chronological 60/20/20 slices; zero-trade periods are explicitly unvalidated."""
    columns = ["period", "start", "end", "status", "closed_trades",
               "total_return_pct", "cagr_pct", "max_drawdown_pct", "sharpe_rf0",
               "sortino_rf0", "win_rate_pct", "profit_factor", "expectancy_sek",
               "expectancy_r", "avg_sessions_held", "benchmark_return_pct"]
    if equity.empty:
        return pd.DataFrame(columns=columns)
    n = len(equity)
    cuts = {"full": (0, n), "train_60": (0, int(n * .6)),
            "validation_20": (int(n * .6), int(n * .8)), "test_20": (int(n * .8), n)}
    out = []
    for name, (a, b) in cuts.items():
        e = equity.iloc[a:b]
        if len(e) < 2:
            continue
        start, end = e.index[0].date().isoformat(), e.index[-1].date().isoformat()
        closed = trades[trades.exit_date.between(start, end)] if len(trades) else trades
        stats = curve_stats(e)
        trade_metrics = trade_stats(closed)
        status = "NO_CLOSED_TRADES_UNVALIDATED" if closed.empty else "TRADES_OBSERVED"
        row = {"period": name, "start": start, "end": end, "status": status,
               "closed_trades": int(len(closed)),
               **stats, **{k: v for k, v in trade_metrics.items() if k != "trades"}}
        if benchmark is not None:
            bench = benchmark.reindex(benchmark.index.union(e.index)).ffill().loc[e.index].dropna()
            row["benchmark_return_pct"] = curve_stats(bench).get("total_return_pct")
        out.append(row)
    return pd.DataFrame(out, columns=columns)
