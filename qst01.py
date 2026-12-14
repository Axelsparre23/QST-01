from pathlib import Path
import math
import time
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
CAPITAL, RISK_FRACTION, MAX_POSITIONS, MAX_HOLD = 10000.0, 0.005, 5, 15
MAX_ENTRY_GAP_ATR = 0.50

def indicators(frame):
    c, h, l, v = frame.Close, frame.High, frame.Low, frame.Volume
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1/14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    prev = c.shift(1)
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    return pd.DataFrame({
        "open": frame.Open, "high": h, "low": l, "close": c, "volume": v,
        "ema20": c.ewm(span=20, adjust=False).mean(),
        "ema50": c.ewm(span=50, adjust=False).mean(),
        "ema200": c.ewm(span=200, adjust=False).mean(),
        "rsi": rsi, "atr": tr.rolling(14).mean(),
        "rs20": c / c.shift(20) - 1, "rs60": c / c.shift(60) - 1,
        "volavg": v.rolling(20).mean(),
        "high20_prev": h.shift(1).rolling(20).max(),
        "ema50_prev20": c.ewm(span=50, adjust=False).mean().shift(20)
    })

def add_signals(d, market_ok):
    x = d.copy()
    # Momentum continuation/breakout: all values are known at this session's close.
    x["trend"] = (x.close > x.ema20) & (x.ema20 > x.ema50) & (x.ema50 > x.ema200)
    x["ema_rising"] = x.ema50 > x.ema50_prev20
    x["breakout"] = x.close > x.high20_prev
    x["momentum"] = (x.rs20 > 0.02) & (x.rs60 > 0.05)
    x["volume_confirm"] = x.volume > 1.20 * x.volavg
    x["rsi_ok"] = x.rsi.between(55, 75)
    x["score"] = (
        x.trend.astype(int) * 25 +
        x.ema_rising.astype(int) * 15 +
        x.breakout.astype(int) * 20 +
        x.momentum.astype(int) * 20 +
        x.volume_confirm.astype(int) * 10 +
        x.rsi_ok.astype(int) * 10
    )
    x["market_ok"] = market_ok.reindex(x.index).fillna(False).astype(bool)
    x["setup"] = (x.score >= 70) & x.trend & x.ema_rising & x.momentum
    x["signal"] = x.setup & x.market_ok
    return x

def main():
    universe = pd.read_csv(ROOT / "universe.csv")
    tickers = universe.ticker.tolist()
    # Download sequentially: concurrent yfinance calls can contend for its SQLite cookie cache
    # and cause the benchmark request to fail with "database is locked".
    data = {}
    def download_one(symbol):
        last_error = None
        for attempt in range(3):
            try:
                frame = yf.download(symbol, period="10y", auto_adjust=True,
                                    progress=False, threads=False, timeout=30)
                if frame is None or frame.empty:
                    raise RuntimeError("empty price history")
                if isinstance(frame.columns, pd.MultiIndex):
                    frame.columns = frame.columns.get_level_values(0)
                required = ["Open", "High", "Low", "Close", "Volume"]
                frame = frame.loc[:, required].dropna(subset=["Close"])
                if len(frame) < 220:
                    raise RuntimeError("fewer than 220 daily observations")
                return indicators(frame.dropna(subset=["Open", "High", "Low", "Close"]))
            except Exception as exc:
                last_error = exc
                print(f"Download attempt {attempt + 1}/3 failed for {symbol}: {exc}")
                time.sleep(2 * (attempt + 1))
        print(f"Skip {symbol}: {last_error}")
        return None

    benchmark = download_one("^STOXX50E")
    for ticker in tickers:
        result = download_one(ticker)
        if result is not None:
            data[ticker] = result

    if benchmark is None:
        raise RuntimeError("STOXX 50 benchmark data unavailable; market regime cannot be evaluated.")
    benchmark_sma = benchmark.close.rolling(200).mean()
    market_series = benchmark.close > benchmark_sma
    market_ok = bool(market_series.iloc[-1])

    scored = {ticker: add_signals(d, market_series) for ticker, d in data.items()}
    latest_rows, plans, trades = [], [], []

    for ticker, d in scored.items():
        z = d.iloc[-1]
        latest_rows.append({
            "ticker": ticker, "date": d.index[-1].date().isoformat(),
            "close": round(float(z.close), 3), "score": int(z.score),
            "rsi14": round(float(z.rsi), 2) if pd.notna(z.rsi) else None,
            "rs20_pct": round(float(z.rs20) * 100, 2) if pd.notna(z.rs20) else None,
            "rs60_pct": round(float(z.rs60) * 100, 2) if pd.notna(z.rs60) else None,
            "breakout20": bool(z.breakout), "volume_confirmed": bool(z.volume_confirm),
            "market_filter": bool(z.market_ok), "setup": bool(z.setup),
            "signal": bool(z.signal)
        })
        if bool(z.signal) and len(d) >= 2 and pd.notna(z.atr) and z.atr > 0:
            plans.append({
                "ticker": ticker, "signal_date": d.index[-1].date().isoformat(),
                "reference_close": round(float(z.close), 3),
                "planned_entry": "Next session open, only if gap <= 0.5 ATR",
                "max_entry_price": round(float(z.close + MAX_ENTRY_GAP_ATR * z.atr), 3),
                "initial_stop_if_filled_at_reference_close": round(float(z.close - 2 * z.atr), 3),
                "target_if_filled_at_reference_close": round(float(z.close + 4 * z.atr), 3),
                "atr14": round(float(z.atr), 3), "score": int(z.score),
                "risk_reward": "1:2", "validity": "Next trading session only"
            })

        # Historical walk-forward simulation: signal at close i, entry at open i+1.
        active = None
        for i in range(200, len(d) - 1):
            row = d.iloc[i]
            if active is None and bool(row.signal):
                next_row = d.iloc[i + 1]
                atr = float(row.atr)
                entry = float(next_row.open)
                if not math.isfinite(atr) or atr <= 0:
                    continue
                # Avoid chasing a large overnight gap; use only information known at entry.
                if entry > float(row.close) + MAX_ENTRY_GAP_ATR * atr:
                    continue
                risk = 2 * atr
                qty = min(CAPITAL * RISK_FRACTION / risk,
                          CAPITAL / MAX_POSITIONS / entry)
                active = {"entry": entry, "risk": risk, "qty": qty,
                          "stop": entry - risk, "target": entry + 2 * risk,
                          "date": d.index[i + 1]}
                # Daily OHLC cannot determine intraday order; conservative stop-first.
                if float(next_row.low) <= active["stop"]:
                    exit_reason, exit_price = "stop", active["stop"]
                elif float(next_row.high) >= active["target"]:
                    exit_reason, exit_price = "target", active["target"]
                else:
                    exit_reason = exit_price = None
                if exit_reason:
                    pnl = (exit_price - entry) * qty
                    trades.append({"ticker": ticker, "entry_date": active["date"].date().isoformat(),
                        "exit_date": active["date"].date().isoformat(), "entry": round(entry, 4),
                        "exit": round(exit_price, 4), "quantity": round(qty, 4),
                        "pnl": round(pnl, 2), "r_multiple": round(pnl / (risk * qty), 3),
                        "exit_reason": exit_reason})
                    active = None
            elif active is not None:
                reason, price = None, None
                if float(row.low) <= active["stop"]:
                    reason, price = "stop", active["stop"]
                elif float(row.high) >= active["target"]:
                    reason, price = "target", active["target"]
                elif float(row.close) < float(row.ema20):
                    reason, price = "ema20", float(row.close)
                elif (d.index[i] - active["date"]).days >= MAX_HOLD:
                    reason, price = "time", float(row.close)
                if reason:
                    pnl = (price - active["entry"]) * active["qty"]
                    trades.append({"ticker": ticker, "entry_date": active["date"].date().isoformat(),
                        "exit_date": d.index[i].date().isoformat(), "entry": round(active["entry"], 4),
                        "exit": round(price, 4), "quantity": round(active["qty"], 4),
                        "pnl": round(pnl, 2), "r_multiple": round(pnl / (active["risk"] * active["qty"]), 3),
                        "exit_reason": reason})
                    active = None

    sig = pd.DataFrame(latest_rows).sort_values(["signal", "score"], ascending=[False, False])
    plan = pd.DataFrame(plans).sort_values("score", ascending=False) if plans else pd.DataFrame(
        columns=["ticker", "signal_date", "reference_close", "planned_entry", "max_entry_price",
                 "initial_stop_if_filled_at_reference_close", "target_if_filled_at_reference_close",
                 "atr14", "score", "risk_reward", "validity"])
    tr = pd.DataFrame(trades)
    sig.to_csv(OUT / "signals.csv", index=False)
    plan.to_csv(OUT / "next_session_plan.csv", index=False)
    tr.to_csv(OUT / "trades.csv", index=False)

    wins = tr.loc[tr.pnl > 0, "pnl"].sum() if len(tr) else 0
    losses = abs(tr.loc[tr.pnl < 0, "pnl"].sum()) if len(tr) else 0
    winrate = float((tr.pnl > 0).mean() * 100) if len(tr) else 0
    pf = wins / losses if losses else (float("inf") if wins else 0)
    net = float(tr.pnl.sum()) if len(tr) else 0
    pd.DataFrame([{"capital_sek": CAPITAL, "instruments_downloaded": len(data),
        "market_filter_above_sma200": market_ok, "closed_trades": len(tr),
        "win_rate_pct": round(winrate, 2), "profit_factor": round(pf, 3) if math.isfinite(pf) else "inf",
        "net_simulated_pnl_sek": round(net, 2)}]).to_csv(OUT / "metrics.csv", index=False)

    candidates = sig[sig.signal]
    lines = ["# QST-01 — next-session momentum report", "",
        "Generated: " + pd.Timestamp.now(tz="Europe/Stockholm").isoformat(),
        "Capital model: 10,000 SEK (paper simulation only)",
        "Market regime (STOXX 50 above SMA200): " + str(market_ok),
        "Signal timing: all signal inputs use completed daily bars available at this report timestamp.",
        "Execution plan: use this report at the next session open; no next-morning rescan is required.",
        "Gap rule: skip a candidate if its opening price is more than 0.5 ATR above the signal-day close.",
        "Risk model: initial stop 2 ATR below actual fill; target 2R above actual fill.",
        "", "## Next-session trade plan"]
    if candidates.empty:
        lines.append("No actionable next-session momentum signals.")
    else:
        lines += ["| Ticker | Score | Close | RSI | RS20 | RS60 | Max entry |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for p in plans:
            lines.append("| {} | {} | {} | {} | {}% | {}% | {} |".format(
                p["ticker"], p["score"], p["reference_close"],
                next(r["rsi14"] for r in latest_rows if r["ticker"] == p["ticker"]),
                next(r["rs20_pct"] for r in latest_rows if r["ticker"] == p["ticker"]),
                next(r["rs60_pct"] for r in latest_rows if r["ticker"] == p["ticker"]),
                p["max_entry_price"]))
        lines += ["", "Entries are plans, not guaranteed fills. Recalculate stop and target from the actual fill price."]
    lines += ["", "## Highest momentum scores"]
    for r in sig.head(8).itertuples():
        lines.append("- {}: score {}, setup={}, actionable={}, RSI={}, RS20={}%, RS60={}%".format(
            r.ticker, r.score, r.setup, r.signal, r.rsi14, r.rs20_pct, r.rs60_pct))
    lines += ["", "## Historical simulation",
        "Closed trades: {}".format(len(tr)),
        "Win rate: {:.2f}%".format(winrate),
        "Profit factor: {:.3f}".format(pf) if math.isfinite(pf) else "Profit factor: infinite",
        "Net simulated P/L: {:.2f} SEK".format(net), "",
        "## Important limitations",
        "- This is a momentum hypothesis, not a reliable prediction of tomorrow's price.",
        "- Signal is calculated after the close; the next session open can gap beyond the allowed entry.",
        "- Daily OHLC cannot establish intraday stop/target order; stop-first is assumed.",
        "- Historical market regime is aligned by date to avoid applying today's regime to past trades.",
        "- Position sizing is per instrument and does not fully model concurrent portfolio exposure or cash.",
        "- Currency conversion, fees, taxes, slippage and survivorship bias remain unresolved.",
        "- Yahoo Finance data availability and adjusted history can vary.",
        "- Research/paper simulation only; no live orders are placed."]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
