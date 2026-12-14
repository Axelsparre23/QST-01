"""Sizing, portfolio simulation and metrics. Pure functions, no network access."""
import math
import numpy as np
import pandas as pd

CAPITAL = 10000.0
RISK_FRACTION = 0.005
MAX_POSITIONS = 5
MAX_POSITION_FRACTION = 0.20
MAX_EXPOSURE = 0.80
MAX_HOLD = 15              # trading sessions
MAX_ENTRY_GAP_ATR = 0.50
STOP_ATR = 2.0
MAX_GAP_DOWN_ATR = 1.0
TARGET_R = 2.0

# Cost ASSUMPTIONS, per side. Replace with your broker's actual price list.
COMMISSION = 0.0015
MIN_FEE_SEK = 10.0
SLIPPAGE = 0.0010          # half spread plus slippage
FX_FEE = 0.0025            # non-SEK instruments only


def side_cost(notional_sek, currency):
    cost = max(notional_sek * COMMISSION, MIN_FEE_SEK) + notional_sek * SLIPPAGE
    if currency != "SEK":
        cost += notional_sek * FX_FEE
    return cost


def position_size(equity, cash, exposure, price, atr, fx, currency):
    """Whole shares such that stop loss plus both-side costs stays within the risk budget."""
    if not all(math.isfinite(v) and v > 0 for v in (equity, price, atr, fx)):
        return 0
    price_sek = price * fx
    notional_limit = min(equity * MAX_POSITION_FRACTION,
                         equity * MAX_EXPOSURE - exposure, cash)
    shares = int(max(notional_limit, 0) // price_sek)
    budget = equity * RISK_FRACTION
    while shares > 0:
        notional = shares * price_sek
        costs = 2 * side_cost(notional, currency)
        stop_loss = shares * STOP_ATR * atr * fx
        if costs > stop_loss:
            return 0       # fees would be most of the risk; smaller sizes are worse
        if (stop_loss + costs <= budget
                and notional + side_cost(notional, currency) <= cash):
            break
        shares -= 1
    return shares


def simulate(scored, currencies, fx):
    """One shared cash ledger. scored: {ticker: DataFrame}; fx: {currency: Series of SEK per unit}.

    Signals use bar t's close; entries fill at bar t+1's open. EMA20 and time exits
    are decided at a close and filled at the following open. Stops gapped through
    fill at the open. Stop is assumed to come before target within one bar.
    """
    dates = sorted(set().union(*[d.index for d in scored.values()])) if scored else []
    rates = {c: s.reindex(s.index.union(dates)).ffill() for c, s in fx.items()}
    rows = {t: dict(zip(d.index, d.itertuples())) for t, d in scored.items()}
    cash, open_pos, pending, trades, curve = CAPITAL, {}, {}, [], []
    skipped = {"gap": 0, "size": 0, "slots": 0}

    def rate(ticker, date):
        c = currencies[ticker]
        return 1.0 if c == "SEK" else float(rates[c].loc[date])

    def close_out(ticker, price, date, reason):
        nonlocal cash
        p = open_pos.pop(ticker)
        value = p["shares"] * price * rate(ticker, date)
        fee = side_cost(value, currencies[ticker])
        cash += value - fee
        pnl = value - fee - p["cost_sek"]
        trades.append({"ticker": ticker, "currency": currencies[ticker],
                       "entry_date": p["date"].date().isoformat(),
                       "exit_date": date.date().isoformat(),
                       "entry": round(p["entry"], 4), "exit": round(price, 4),
                       "shares": p["shares"], "pnl_sek": round(pnl, 2),
                       "r_multiple": round(pnl / p["risk_sek"], 3),
                       "sessions_held": p["held"], "exit_reason": reason})

    for date in dates:
        today = [t for t in scored if date in rows[t]]
        # 1. Exits that happen at the open.
        for t in [t for t in today if t in open_pos]:
            p, bar = open_pos[t], rows[t][date]
            p["held"] += 1
            if bar.open <= p["stop"]:
                close_out(t, bar.open, date, "gap_stop")
            elif p["exit_next"]:
                close_out(t, bar.open, date, p["exit_next"])
            elif bar.open >= p["target"]:
                close_out(t, bar.open, date, "gap_target")
        # 2. Entries at the open, best ranked first. A signal expires after one session.
        orders = sorted((pending.pop(t) for t in today if t in pending),
                        key=lambda o: (-o["score"], -o["rs60"], o["ticker"]))
        for o in orders:
            t, bar = o["ticker"], rows[o["ticker"]][date]
            if t in open_pos:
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
            shares = position_size(cash + exposure, cash, exposure, bar.open,
                                   o["atr"], r, currencies[t])
            if shares == 0:
                skipped["size"] += 1
                continue
            notional = shares * bar.open * r
            total = notional + side_cost(notional, currencies[t])
            cash -= total
            risk = STOP_ATR * o["atr"]
            open_pos[t] = {"date": date, "entry": bar.open, "shares": shares,
                           "cost_sek": total, "risk_sek": shares * risk * r + 2 * side_cost(notional, currencies[t]),
                           "stop": bar.open - risk, "target": bar.open + TARGET_R * risk,
                           "held": 1, "exit_next": None, "mark": bar.open * r}
        # 3. Intraday stop/target, then close-based decisions.
        for t in today:
            bar = rows[t][date]
            if t in open_pos:
                p = open_pos[t]
                if bar.low <= p["stop"]:
                    close_out(t, p["stop"], date, "stop")
                elif bar.high >= p["target"]:
                    close_out(t, p["target"], date, "target")
                else:
                    p["mark"] = bar.close * rate(t, date)
                    if bar.close < bar.ema20:
                        p["exit_next"] = "ema20"
                    elif p["held"] >= MAX_HOLD:
                        p["exit_next"] = "time"
            if t not in open_pos and bool(bar.signal) and bar.atr > 0:
                pending[t] = {"ticker": t, "close": bar.close, "atr": bar.atr,
                              "score": bar.score, "rs60": bar.rs60}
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
    columns = ["period", "start", "end", "status", "entries", "closed_trades",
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
        if len(trades):
            entries = trades[trades.entry_date.between(start, end)]
            closed = trades[trades.exit_date.between(start, end)]
        else:
            entries, closed = trades, trades
        stats = curve_stats(e)
        trade_metrics = trade_stats(closed)
        status = "NO_ENTRIES_UNVALIDATED" if entries.empty else (
            "NO_CLOSED_TRADES_UNVALIDATED" if closed.empty else "TRADES_OBSERVED")
        row = {"period": name, "start": start, "end": end, "status": status,
               "entries": int(len(entries)), "closed_trades": int(len(closed)),
               **stats, **{k: v for k, v in trade_metrics.items() if k != "trades"}}
        if benchmark is not None:
            bench = benchmark.reindex(benchmark.index.union(e.index)).ffill().loc[e.index].dropna()
            row["benchmark_return_pct"] = curve_stats(bench).get("total_return_pct")
        out.append(row)
    return pd.DataFrame(out, columns=columns)
