from pathlib import Path
import time
import numpy as np
import pandas as pd
import yfinance as yf
import engine
import walkforward

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
EXCHANGES = {"ST": "Nasdaq Stockholm", "CO": "Nasdaq Copenhagen", "DE": "Xetra",
             "AS": "Euronext Amsterdam", "PA": "Euronext Paris", "SW": "SIX Swiss"}

def build_signal_table(rows):
    """Build the active swing signal table, including the empty-universe case."""
    columns = [
        "ticker", "date", "close", "score", "rsi14", "rs20_pct", "rs60_pct",
        "pullback_rsi_ok", "pullback_volume_ok", "above_ema200", "ema50_above_ema200",
        "ema50_rising", "market_filter", "setup", "signal",
    ]
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values(
        ["signal", "score", "ticker"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def drop_unfinished(frame, now=None):
    """Remove today's bar before 18:00 Stockholm, when it may still be incomplete."""
    now = now or pd.Timestamp.now(tz="Europe/Stockholm")
    if now.hour < 18:
        frame = frame[frame.index.date < now.date()]
    return frame

def download_history(symbol):
    for attempt in range(3):
        try:
            frame = yf.download(symbol, period="10y", auto_adjust=True,
                                progress=False, threads=False, timeout=30)
            if frame is None or frame.empty:
                raise RuntimeError("empty price history")
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            frame = drop_unfinished(frame).dropna(subset=["Open", "High", "Low", "Close"])
            if len(frame) < 220:
                raise RuntimeError("fewer than 220 daily observations")
            return frame.loc[:, ["Open", "High", "Low", "Close", "Volume"]]
        except Exception as exc:
            print(f"Download attempt {attempt + 1}/3 failed for {symbol}: {exc}")
            time.sleep(2 * (attempt + 1))
    return None

def download_omxsgi_total_return():
    """Fetch Nasdaq OMX Stockholm All-Share Gross Index (dividends reinvested) from FRED."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NASDAQOMXSGI"
    try:
        raw = pd.read_csv(url)
        date_col = next(c for c in raw.columns if c.lower() in {"observation_date", "date"})
        value_col = next(c for c in raw.columns if c != date_col)
        values = pd.to_numeric(raw[value_col], errors="coerce")
        dates = pd.to_datetime(raw[date_col], errors="coerce")
        series = pd.Series(values.to_numpy(), index=dates).dropna()
        series = series[~series.index.isna()].sort_index()
        if len(series) < 220:
            raise RuntimeError("OMXSGI history is too short")
        return pd.DataFrame({"Close": series})
    except Exception as exc:
        print(f"OMXSGI total-return benchmark unavailable: {exc}")
        return None


def calculate_breadth(data, min_coverage=0.70):
    """Fraction of instruments above EMA200, requiring minimum valid coverage."""
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    if not data:
        return pd.Series(dtype=float)
    matrix = pd.concat(
        {ticker: (frame.close > frame.ema200).astype(float).where(
            frame.close.notna() & frame.ema200.notna())
         for ticker, frame in data.items()}, axis=1)
    required = int(np.ceil(len(data) * min_coverage))
    return matrix.mean(axis=1).where(matrix.count(axis=1) >= required)


def filter_currency_data(data, currencies, currency):
    """Return only instruments denominated in the requested local currency."""
    missing = set(data) - set(currencies)
    if missing:
        raise KeyError(f"Missing currency metadata for: {sorted(missing)}")
    return {ticker: frame for ticker, frame in data.items()
            if currencies[ticker] == currency}


def indicators(frame):
    c, h, l, v = frame.Close, frame.High, frame.Low, frame.Volume
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1/14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    # Standard RSI boundary handling: all gains -> 100; a flat series -> 50.
    rsi = rsi.mask((loss == 0) & (gain > 0), 100.0)
    rsi = rsi.mask((loss == 0) & (gain == 0), 50.0)
    prev = c.shift(1)
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    return pd.DataFrame({
        "open": frame.Open, "high": h, "low": l, "close": c, "volume": v,
        "ema20": c.ewm(span=20, adjust=False).mean(),
        "ema50": c.ewm(span=50, adjust=False).mean(),
        "ema200": c.ewm(span=200, adjust=False).mean(),
        "rsi": rsi, "atr": tr.rolling(14).mean(),
        "rs20": c / c.shift(20) - 1, "rs60": c / c.shift(60) - 1,
        "mom_12_1": c.shift(21) / c.shift(252) - 1,
        "volavg": v.rolling(20).mean(),
        "high20_prev": h.shift(1).rolling(20).max(),
        "high1_prev": h.shift(1),
        "high55_prev": h.shift(1).rolling(55).max(),
        "low10_prev": l.shift(1).rolling(10).min(),
        "low20_prev": l.shift(1).rolling(20).min(),
        "low50_prev": l.shift(1).rolling(50).min(),
        "low100_prev": l.shift(1).rolling(100).min(),
        "low200_prev": l.shift(1).rolling(200).min(),
        "ema50_prev20": c.ewm(span=50, adjust=False).mean().shift(20)
    })

def add_signals(d, market_ok, min_score=70, strategy="breakout", relative_rank=None, rank_threshold=0.70, pullback_variant="strict"):
    if not 0 <= min_score <= 100:
        raise ValueError("min_score must be between 0 and 100")
    if strategy not in {"breakout", "pullback", "donchian", "momentum_12_1"}:
        raise ValueError("unknown strategy mode")
    if pullback_variant not in {"strict", "no_volume", "wide_rsi", "wide_rsi_no_volume"}:
        raise ValueError("unknown pullback variant")
    x = d.copy()
    x["trend"] = (x.close > x.ema20) & (x.ema20 > x.ema50) & (x.ema50 > x.ema200)
    x["ema_rising"] = x.ema50 > x.ema50_prev20
    x["breakout"] = x.close > x.high20_prev
    x["momentum"] = (x.rs20 > 0.02) & (x.rs60 > 0.05)
    x["volume_confirm"] = x.volume > 1.20 * x.volavg
    x["rsi_ok"] = x.rsi.between(55, 75)
    pullback_rsi_band = (35, 60) if pullback_variant in {"wide_rsi", "wide_rsi_no_volume"} else (40, 55)
    pullback_volume_required = pullback_variant in {"strict", "wide_rsi"}
    x["pullback_rsi_ok"] = x.rsi.between(*pullback_rsi_band)
    x["pullback_volume_ok"] = (x.volume < x.volavg) if pullback_volume_required else True
    x["pullback"] = x["pullback_rsi_ok"] & (x.close > x.high1_prev) & x["pullback_volume_ok"]
    x["donchian_breakout"] = False
    if relative_rank is not None:
        x["relative_rank"] = relative_rank.reindex(x.index, method="ffill")
    else:
        x["relative_rank"] = np.nan

    if strategy == "momentum_12_1":
        if relative_rank is None or "mom_12_1" not in x.columns:
            raise ValueError("momentum_12_1 requires mom_12_1 and cross-sectional relative_rank")
        x["score"] = ((x.close > x.ema200).astype(int) * 25 +
                      (x.ema50 > x.ema200).astype(int) * 25 +
                      x.ema_rising.astype(int) * 20 +
                      (x.mom_12_1 > 0).astype(int) * 15 +
                      (x.relative_rank >= rank_threshold).astype(int) * 15)
        setup = ((x.close > x.ema200) & (x.ema50 > x.ema200) & x.ema_rising &
                 (x.mom_12_1 > 0) & (x.relative_rank >= rank_threshold))
    elif strategy == "donchian":
        if "high55_prev" not in x.columns:
            raise ValueError("donchian strategy requires high55_prev indicator data")
        x["donchian_breakout"] = x.close > x.high55_prev
        x["score"] = (x.ema_rising.astype(int) * 30 +
                      (x.ema50 > x.ema200).astype(int) * 30 +
                      x.donchian_breakout.astype(int) * 25 +
                      (x.rs60 > 0).astype(int) * 15)
        setup = (x.score >= min_score) & x.ema_rising & (x.ema50 > x.ema200) & x.donchian_breakout & (x.rs60 > 0)
    elif strategy == "breakout":
        x["score"] = (x.trend.astype(int) * 25 + x.ema_rising.astype(int) * 15 +
                      x.breakout.astype(int) * 20 + x.momentum.astype(int) * 20 +
                      x.volume_confirm.astype(int) * 10 + x.rsi_ok.astype(int) * 10)
        setup = (x.score >= min_score) & x.trend & x.ema_rising & x.momentum
    else:
        x["score"] = (x.trend.astype(int) * 25 + x.ema_rising.astype(int) * 15 +
                      x.pullback.astype(int) * 20 + x.momentum.astype(int) * 20 +
                      (x.volume < x.volavg).astype(int) * 10 +
                      x["pullback_rsi_ok"].astype(int) * 10)
        setup = (x.score >= min_score) & x.trend & x.ema_rising & x.momentum & x.pullback

    x["market_ok"] = market_ok.reindex(x.index, method="ffill").fillna(False).astype(bool)
    x["setup"] = setup
    x["signal"] = x.setup & x.market_ok
    return x

EARNINGS_BLOCK_SESSIONS = 2

def fetch_earnings_dates(symbol):
    """Dates from Yahoo's calendar; empty when unavailable. Coverage is not guaranteed."""
    try:
        return list((yf.Ticker(symbol).calendar or {}).get("Earnings Date", []))
    except Exception as exc:
        print(f"Earnings calendar failed for {symbol}: {exc}")
        return []

def apply_earnings_rule(plan, dates, today):
    """Fail closed when earnings timing is unknown or within two weekdays."""
    normalized = []
    for value in dates:
        try:
            normalized.append(pd.Timestamp(value).date())
        except (TypeError, ValueError):
            continue
    upcoming = sorted(d for d in normalized if d >= today)
    if not upcoming:
        plan["upcoming_events"] = "Earnings date UNKNOWN: verify on the company's investor-relations site"
        plan["decision"] = "WAIT (earnings date unverified)"
        return plan
    sessions = int(np.busday_count(today, upcoming[0]))
    plan["upcoming_events"] = f"Earnings {upcoming[0]} (Yahoo, unverified), {sessions} weekdays away"
    if sessions <= EARNINGS_BLOCK_SESSIONS:
        plan["decision"] = "WAIT (earnings due)"
    return plan

def build_momentum_plan(ticker, meta, d, fx_rate, relative_rank,
                        *, stop_atr=3.0, max_hold=180, exit_lookback=100,
                        cost_multiplier=1.5):
    """Build a paper-only entry plan for the promoted Swedish 12-1 momentum model."""
    z = d.iloc[-1]
    close, atr, currency = float(z.close), float(z.atr), meta["currency"]
    max_entry = close + engine.MAX_ENTRY_GAP_ATR * atr
    stop_distance = stop_atr * atr
    shares = engine.position_size(
        engine.CAPITAL, engine.CAPITAL, 0.0, max_entry, atr, fx_rate, currency,
        stop_atr=stop_atr, cost_multiplier=cost_multiplier)
    notional = shares * max_entry * fx_rate
    round_trip_cost = (2 * engine.side_cost(notional, currency, fx_rate, cost_multiplier)
                       if shares else 0.0)
    planned_loss = shares * stop_distance * fx_rate + round_trip_cost if shares else 0.0
    reasons = [
        "close above EMA200", "EMA50 above EMA200", "EMA50 rising",
        "positive 12-1 momentum", "top-decile Swedish relative strength",
        "OMXSPI above SMA200"
    ]
    return {
        "company": meta["name"], "ticker": ticker,
        "exchange": EXCHANGES.get(ticker.rsplit(".", 1)[-1], "unknown"),
        "currency": currency, "decision": "PAPER ENTRY IF CONDITIONS HOLD" if shares else "SKIP (cannot size within risk limits)",
        "signal_date": d.index[-1].date().isoformat(),
        "previous_close": round(close, 2), "score": int(z.score),
        "relative_rank_pct": round(float(relative_rank) * 100, 2),
        "momentum_12_1_pct": round(float(z.mom_12_1) * 100, 2),
        "rs60_pct": round(float(z.rs60) * 100, 2), "reasons": "; ".join(reasons),
        "entry_range_low": round(close - engine.MAX_GAP_DOWN_ATR * atr, 2),
        "entry_range_high": round(max_entry, 2), "max_entry_price": round(max_entry, 2),
        "stop_distance": round(stop_distance, 2),
        "stop_if_filled_at_close": round(close - stop_distance, 2),
        "target_if_filled_at_close": None, "risk_reward": "No fixed profit target",
        "shares": shares, "position_sek_at_max_entry": round(notional),
        "planned_max_loss_sek": round(planned_loss, 2),
        "support_ema20": round(float(z.ema20), 2),
        "support_low20": round(float(d.low.tail(20).min()), 2),
        "resistance_high252": round(float(d.high.tail(252).max()), 2),
        "exit_rule": f"Exit next open after close below prior {exit_lookback}-session low; max hold {max_hold} sessions",
        "invalid_if": (f"open above {max_entry:.2f} (do not chase) or below "
                       f"{close - engine.MAX_GAP_DOWN_ATR * atr:.2f}; material negative news; "
                       "or not filled in the next session"),
        "upcoming_events": "NOT CHECKED: verify the earnings date before entry",
    }



def build_swing_plan(ticker, meta, d, fx_rate, *, stop_atr=3.0,
                     target_r=2.0, exit_lookback=20, max_hold=15,
                     cost_multiplier=1.5):
    """Build a paper-only plan for the 1–15-session pullback swing strategy."""
    z = d.iloc[-1]
    close, atr, currency = float(z.close), float(z.atr), meta["currency"]
    if atr <= 0 or stop_atr <= 0 or target_r <= 0 or not 2 <= max_hold <= 15:
        raise ValueError("Invalid short-swing risk or holding parameters")
    max_entry = close + engine.MAX_ENTRY_GAP_ATR * atr
    stop_distance = stop_atr * atr
    shares = engine.position_size(engine.CAPITAL, engine.CAPITAL, 0.0, max_entry,
        atr, fx_rate, currency, stop_atr=stop_atr, cost_multiplier=cost_multiplier)
    notional = shares * max_entry * fx_rate
    round_trip_cost = 2 * engine.side_cost(notional, currency, fx_rate, cost_multiplier) if shares else 0.0
    planned_loss = shares * stop_distance * fx_rate + round_trip_cost if shares else 0.0
    return {
        "company": meta["name"], "ticker": ticker,
        "exchange": EXCHANGES.get(ticker.rsplit(".", 1)[-1], "unknown"), "currency": currency,
        "decision": "PAPER SWING ENTRY IF CONDITIONS HOLD" if shares else "SKIP (cannot size within risk limits)",
        "signal_date": d.index[-1].date().isoformat(), "previous_close": round(close, 2),
        "score": int(z.score),
        "entry_range_low": round(close - engine.MAX_GAP_DOWN_ATR * atr, 2),
        "entry_range_high": round(max_entry, 2), "max_entry_price": round(max_entry, 2),
        "stop_distance": round(stop_distance, 2),
        "stop_if_filled_at_close": round(close - stop_distance, 2),
        "target_if_filled_at_close": round(close + target_r * stop_distance, 2),
        "risk_reward": f"1:{target_r:g} before costs",
        "shares": shares, "position_sek_at_max_entry": round(notional),
        "planned_max_loss_sek": round(planned_loss, 2),
        "support_ema20": round(float(z.ema20), 2),
        "support_low20": round(float(d.low.tail(20).min()), 2),
        "resistance_high252": round(float(d.high.tail(252).max()), 2),
        "reasons": "EMA trend aligned; rising EMA50; pullback RSI; positive 20/60-session momentum",
        "exit_rule": (f"Initial stop {stop_atr:g} ATR; take-profit {target_r:g}R; "
                      f"exit next open after close below prior {exit_lookback}-session low; "
                      f"hard maximum {max_hold} trading sessions"),
        "invalid_if": (f"open above {max_entry:.2f} (do not chase) or below "
                       f"{close - engine.MAX_GAP_DOWN_ATR * atr:.2f}; material negative news; "
                       "or not filled in the next session"),
        "upcoming_events": "NOT CHECKED: verify the earnings date before entry",
    }

def build_plan(ticker, meta, d, fx_rate):
    z = d.iloc[-1]
    close, atr, currency = float(z.close), float(z.atr), meta["currency"]
    max_entry = close + engine.MAX_ENTRY_GAP_ATR * atr
    risk = engine.STOP_ATR * atr
    # Size at the maximum entry (worst permitted price), assuming an empty portfolio.
    shares = engine.position_size(engine.CAPITAL, engine.CAPITAL, 0.0, max_entry,
                                  atr, fx_rate, currency)
    notional = shares * max_entry * fx_rate
    loss = shares * risk * fx_rate + 2 * engine.side_cost(notional, currency, fx_rate) if shares else 0.0
    reasons = [label for flag, label in [
        (z.trend, "EMA trend aligned"), (z.ema_rising, "EMA50 rising"),
        (z.breakout, "20-session breakout"), (z.momentum, "20/60-session momentum"),
        (z.volume_confirm, "volume above 1.2x average"), (z.rsi_ok, "RSI 55-75")] if flag]
    return {
        "company": meta["name"], "ticker": ticker,
        "exchange": EXCHANGES.get(ticker.rsplit(".", 1)[-1], "unknown"), "currency": currency,
        "decision": "TRADE IF CONDITIONS HOLD" if shares else "SKIP (cannot size within risk limits)",
        "signal_date": d.index[-1].date().isoformat(), "previous_close": round(close, 2),
        "score": int(z.score), "rs60_pct": round(float(z.rs60) * 100, 2),
        "reasons": "; ".join(reasons),
        "entry_range_low": round(close - engine.MAX_GAP_DOWN_ATR * atr, 2), "entry_range_high": round(max_entry, 2),
        "max_entry_price": round(max_entry, 2), "stop_distance": round(risk, 2),
        "stop_if_filled_at_close": round(close - risk, 2),
        "target_if_filled_at_close": round(close + engine.TARGET_R * risk, 2),
        "risk_reward": f"1:{engine.TARGET_R:g} before costs",
        "shares": shares, "position_sek_at_max_entry": round(notional),
        "planned_max_loss_sek": round(loss, 2),
        "support_ema20": round(float(z.ema20), 2),
        "support_low20": round(float(d.low.tail(20).min()), 2),
        "resistance_high252": round(float(d.high.tail(252).max()), 2),
        "invalid_if": (f"open above {max_entry:.2f} (do not chase) or below {close - engine.MAX_GAP_DOWN_ATR * atr:.2f}; "
                       "material negative news; not filled in the next session"),
        "upcoming_events": "NOT CHECKED: verify the earnings date before entry",
    }

COMMON_WARMUP_SESSIONS = 252

def simulate_research(scored, currencies, fx, **kwargs):
    """Backtest only after each instrument has 252 observations.

    Apply the mask once to each signal frame. Research grids reuse the same
    scored frames across multiple cost/exit simulations, so copying every
    ticker's full history on every simulation is unnecessary.
    """
    for frame in scored.values():
        if frame.attrs.get("_qst01_warmup_applied", False):
            continue
        if "signal" in frame.columns:
            frame["signal"] = frame["signal"].fillna(False).astype(bool)
            frame.iloc[:COMMON_WARMUP_SESSIONS, frame.columns.get_loc("signal")] = False
        frame.attrs["_qst01_warmup_applied"] = True
    return engine.simulate(scored, currencies, fx, **kwargs)


def main():
    universe = pd.read_csv(ROOT / "universe.csv")
    meta = {r.ticker: {"name": r.name, "currency": r.currency} for r in universe.itertuples(index=False)}
    currencies = {t: m["currency"] for t, m in meta.items()}
    warnings, data, fx = [], {}, {}
    # Sequential downloads: concurrent yfinance calls can lock its SQLite cookie cache.
    benchmark = download_history("^STOXX50E")
    if benchmark is None:
        raise RuntimeError("STOXX 50 benchmark data unavailable; market regime cannot be evaluated.")
    for currency in sorted(set(currencies.values()) | {"EUR", "GBP"}):
        if currency != "SEK":
            rates = download_history(f"{currency}SEK=X")
            if rates is None:
                raise RuntimeError(f"No {currency}/SEK rate; cannot size or value positions.")
            fx[currency] = rates.Close
    for ticker in meta:
        frame = download_history(ticker)
        if frame is None:
            warnings.append(f"{ticker}: no usable price history; excluded")
        else:
            data[ticker] = indicators(frame)

    # Expanded research universe is isolated from live scanner plans and signals.
    research_universe = pd.read_csv(ROOT / "universe_research.csv")
    research_meta = {r.ticker: {"name": r.name, "currency": r.currency}
                     for r in research_universe.itertuples(index=False)}
    research_data = dict(data)
    for ticker in research_meta:
        if ticker in research_data:
            continue
        frame = download_history(ticker)
        if frame is None:
            warnings.append(f"{ticker}: research universe data unavailable; excluded")
        else:
            research_data[ticker] = indicators(frame)
    research_currencies = {t: research_meta[t]["currency"] for t in research_data}
    market_series = benchmark.Close > benchmark.Close.rolling(200).mean()
    latest_date = max([benchmark.index[-1]] + [d.index[-1] for d in data.values()])
    today = pd.Timestamp.now(tz="Europe/Stockholm").date()
    benchmark_stale = ((today - benchmark.index[-1].date()).days > 4
                       or benchmark.index[-1] < latest_date)
    market_ok = bool(market_series.iloc[-1]) and not benchmark_stale
    if (today - latest_date.date()).days > 4:
        warnings.append(f"Newest data is {latest_date.date()}; no plans issued")
    if benchmark_stale:
        warnings.append(f"Benchmark stale or behind stock data: last bar {benchmark.index[-1].date()}; current signals disabled")

    scored = {t: add_signals(d, market_series) for t, d in data.items()}
    rows, plans = [], []
    for ticker, d in scored.items():
        z = d.iloc[-1]
        stale = d.index[-1] < latest_date or (today - d.index[-1].date()).days > 4
        if stale:
            warnings.append(f"{ticker}: stale, last bar {d.index[-1].date()}; not actionable")
        actionable = bool(z.signal) and not stale and not benchmark_stale and z.atr > 0
        rows.append({"ticker": ticker, "date": d.index[-1].date().isoformat(),
            "close": round(float(z.close), 3), "score": int(z.score),
            "rsi14": round(float(z.rsi), 2), "rs20_pct": round(float(z.rs20) * 100, 2),
            "rs60_pct": round(float(z.rs60) * 100, 2), "breakout20": bool(z.breakout),
            "volume_confirmed": bool(z.volume_confirm), "market_filter": bool(z.market_ok),
            "setup": bool(z.setup), "signal": actionable})
        if actionable:
            c = meta[ticker]["currency"]
            plan = build_plan(ticker, meta[ticker], d,
                              1.0 if c == "SEK" else float(fx[c].iloc[-1]))
            plans.append(apply_earnings_rule(plan, fetch_earnings_dates(ticker), today))
    plans.sort(key=lambda p: (-p["score"], -p["rs60_pct"], p["ticker"]))

    trades, equity, skipped, still_open = simulate_research(scored, currencies, fx)
    # Common 252-session warm-up across all strategies.
    if len(equity):
        equity = equity.iloc[COMMON_WARMUP_SESSIONS:]
    bench_sek = benchmark.Close * fx["EUR"].reindex(benchmark.index, method="ffill")
    periods = engine.period_table(equity, trades, bench_sek)

    # European-wide short-swing validation. Research only: this uses a
    # broadened, currently-listed universe; it is NOT survivorship-bias free.
    # FX series must cover every research currency, not only live-universe FX.
    for currency in sorted(set(research_currencies.values()) - {"SEK"}):
        if currency not in fx:
            rates = download_history(f"{currency}SEK=X")
            if rates is None:
                raise RuntimeError(f"No {currency}/SEK rate for European research; aborting.")
            fx[currency] = rates.Close

    european_market_ok = benchmark.Close > benchmark.Close.rolling(200).mean()
    rs60_matrix = pd.DataFrame({t: d["rs60"] for t, d in research_data.items()})
    rs60_rank = rs60_matrix.rank(axis=1, pct=True)
    european_specs = [
        {"name": "EU_strict_pullback_3ATR_2R_low20_15d",
         "variant": "strict", "rank_cutoff": None, "stop": 3.0, "target": 2.0},
        {"name": "EU_wide_no_volume_RS70_2ATR_2R_low20_15d",
         "variant": "wide_rsi_no_volume", "rank_cutoff": 0.70, "stop": 2.0, "target": 2.0},
    ]
    european_rows = []
    european_trade_counts = {}
    benchmark_sek = benchmark.Close * fx["EUR"].reindex(benchmark.index, method="ffill")
    for spec in european_specs:
        signals = {}
        for ticker, frame in research_data.items():
            scored_frame = add_signals(
                frame, european_market_ok, min_score=70, strategy="pullback",
                pullback_variant=spec["variant"])
            if spec["rank_cutoff"] is not None:
                rank = rs60_rank[ticker].reindex(scored_frame.index, method="ffill")
                scored_frame["signal"] &= rank >= spec["rank_cutoff"]
                scored_frame["setup"] &= rank >= spec["rank_cutoff"]
            signals[ticker] = scored_frame

        for cost_mult in (1.5, 2.0, 2.5):
            et, ee, _, eo = simulate_research(
                signals, research_currencies, fx,
                stop_atr=spec["stop"], target_r=spec["target"], max_hold=15,
                ema20_exit=False, donchian_exit=True,
                donchian_exit_lookback=20, cost_multiplier=cost_mult)
            if len(ee):
                ee = ee.iloc[COMMON_WARMUP_SESSIONS:]
            european_trade_counts[(spec["name"], cost_mult)] = len(et)
            for period_name in ("full", "train_60", "validation_20", "test_20"):
                base_period = periods[periods.period == period_name]
                if base_period.empty or ee.empty:
                    continue
                start_date = pd.Timestamp(base_period.iloc[0].start)
                end_date = pd.Timestamp(base_period.iloc[0].end)
                ep = ee.loc[(ee.index >= start_date) & (ee.index <= end_date)]
                tp = et[pd.to_datetime(et["exit_date"], errors="coerce").dt.date.between(start_date.date(), end_date.date())] if len(et) else et
                profits = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                losses = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                bp = benchmark_sek.reindex(benchmark_sek.index.union(ep.index)).ffill().loc[ep.index].dropna() if len(ep) else pd.Series(dtype=float)
                benchmark_return = (bp.iloc[-1] / bp.iloc[0] - 1) * 100 if len(bp) > 1 else None
                strategy_return = (ep.iloc[-1] / ep.iloc[0] - 1) * 100 if len(ep) > 1 else None
                european_rows.append({
                    "candidate": spec["name"], "cost_multiplier": cost_mult,
                    "period": period_name, "universe_symbols": len(research_data),
                    "closed_trades": len(tp),
                    "equity_return_pct": round(strategy_return, 2) if strategy_return is not None else None,
                    "benchmark_return_pct": round(benchmark_return, 2) if benchmark_return is not None else None,
                    "excess_return_pct": round(strategy_return - benchmark_return, 2) if strategy_return is not None and benchmark_return is not None else None,
                    "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                    "profit_factor": round(profits / losses, 2) if losses else None,
                    "win_rate_pct": round(float((tp.pnl_sek > 0).mean()) * 100, 2) if len(tp) else None,
                    "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                    "expectancy_r": round(float(tp.r_multiple.mean()), 3) if len(tp) and "r_multiple" in tp else None,
                    "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                    "average_holding_sessions": round(float(tp.sessions_held.mean()), 2) if len(tp) and "sessions_held" in tp else None,
                    "positions_open_at_end": eo,
                })
    pd.DataFrame(european_rows).to_csv(OUT / "european_short_swing_cost_stress.csv", index=False)
    pd.DataFrame([
        {"candidate": name, "cost_multiplier": cost, "total_closed_trades": count}
        for (name, cost), count in european_trade_counts.items()
    ]).to_csv(OUT / "european_short_swing_trade_counts.csv", index=False)


    # Fixed, predeclared entry/exit experiment matrix. Nothing is auto-selected.
    experiment_rows = []
    for entry_style in ("breakout", "pullback"):
        variant = {t: add_signals(d, market_series, min_score=70, strategy=entry_style)
                   for t, d in data.items()}
        for ema_exit in (True, False):
            for target_r in (1.5, 2.0, 2.5):
                variant_trades, variant_equity, _, variant_open = simulate_research(
                    variant, currencies, fx, stop_atr=2.0, target_r=target_r,
                    max_hold=15, ema20_exit=ema_exit)
                if len(variant_equity):
                    variant_equity = variant_equity.iloc[COMMON_WARMUP_SESSIONS:]
                for period in ("full", "train_60", "validation_20", "test_20"):
                    base = periods[periods.period == period]
                    if base.empty or variant_equity.empty:
                        continue
                    start, end = base.iloc[0].start, base.iloc[0].end
                    eperiod = variant_equity.loc[(variant_equity.index.date >= pd.Timestamp(start).date()) &
                                                 (variant_equity.index.date <= pd.Timestamp(end).date())]
                    tperiod = variant_trades[variant_trades.exit_date.between(start, end)] if len(variant_trades) else variant_trades
                    gross = float(tperiod.gross_pnl_sek.sum()) if len(tperiod) else 0.0
                    costs = float(tperiod.total_cost_sek.sum()) if len(tperiod) else 0.0
                    net = float(tperiod.pnl_sek.sum()) if len(tperiod) else 0.0
                    loss = -float(tperiod.loc[tperiod.pnl_sek < 0, "pnl_sek"].sum()) if len(tperiod) else 0.0
                    wins = float(tperiod.loc[tperiod.pnl_sek > 0, "pnl_sek"].sum()) if len(tperiod) else 0.0
                    experiment_rows.append({
                        "entry_style": entry_style, "ema20_exit": ema_exit,
                        "target_r": target_r, "stop_atr": 2.0, "max_hold": 15,
                        "period": period, "closed_trades": len(tperiod),
                        "equity_return_pct": round((eperiod.iloc[-1] / eperiod.iloc[0] - 1) * 100, 2) if len(eperiod)>1 else None,
                        "gross_pnl_sek": round(gross, 2), "costs_sek": round(costs, 2),
                        "net_pnl_sek": round(net, 2),
                        "profit_factor": round(wins / loss, 2) if loss else None,
                        "win_rate_pct": round(float((tperiod.pnl_sek > 0).mean()) * 100, 2) if len(tperiod) else None,
                        "expectancy_sek": round(float(tperiod.pnl_sek.mean()), 2) if len(tperiod) else None,
                        "max_drawdown_pct": engine.curve_stats(eperiod).get("max_drawdown_pct"),
                        "positions_open_at_end": variant_open
                    })
    # Classic trend-following reference: 55-day breakout, 3 ATR initial stop,
    # 20-day low exit, no fixed profit target, 60-session max hold.
    donchian_signals = {t: add_signals(d, market_series, min_score=70, strategy="donchian")
                        for t, d in data.items()}
    dt, de, _, do = simulate_research(donchian_signals, currencies, fx,
        stop_atr=3.0, target_r=None, max_hold=60, ema20_exit=False, donchian_exit=True)
    if len(de):
        de = de.iloc[COMMON_WARMUP_SESSIONS:]
    for period in ("full", "train_60", "validation_20", "test_20"):
        base = periods[periods.period == period]
        if base.empty or de.empty:
            continue
        start, end = base.iloc[0].start, base.iloc[0].end
        ep = de.loc[(de.index.date >= pd.Timestamp(start).date()) & (de.index.date <= pd.Timestamp(end).date())]
        tp = dt[dt.exit_date.between(start, end)] if len(dt) else dt
        gross = float(tp.gross_pnl_sek.sum()) if len(tp) else 0.0
        costs = float(tp.total_cost_sek.sum()) if len(tp) else 0.0
        net = float(tp.pnl_sek.sum()) if len(tp) else 0.0
        loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
        wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
        experiment_rows.append({
            "entry_style": "donchian55", "ema20_exit": False, "target_r": None,
            "stop_atr": 3.0, "max_hold": 60, "period": period, "closed_trades": len(tp),
            "equity_return_pct": round((ep.iloc[-1] / ep.iloc[0] - 1) * 100, 2) if len(ep)>1 else None,
            "gross_pnl_sek": round(gross, 2), "costs_sek": round(costs, 2),
            "net_pnl_sek": round(net, 2), "profit_factor": round(wins/loss, 2) if loss else None,
            "win_rate_pct": round(float((tp.pnl_sek > 0).mean())*100, 2) if len(tp) else None,
            "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
            "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
            "positions_open_at_end": do
        })
    # Cross-sectional 12-1 momentum: rank trailing 12-month return excluding
    # the most recent month; buy top 30% in a positive long-term trend.
    momentum_frame = pd.DataFrame({t: d["mom_12_1"] for t, d in data.items()})
    momentum_rank = momentum_frame.rank(axis=1, pct=True)
    for rank_cutoff in (0.70, 0.80, 0.90):
      for regime_name, regime_series in (("SMA200", market_series),
                                         ("no_market_filter", pd.Series(True, index=market_series.index))):
        ms = {t: add_signals(d, regime_series, strategy="momentum_12_1",
                             relative_rank=momentum_rank[t], rank_threshold=rank_cutoff)
              for t, d in data.items()}
        for exit_lookback in (20, 50):
          mt, me, _, mo = simulate_research(ms, currencies, fx, stop_atr=3.0,
              target_r=None, max_hold=60, ema20_exit=False, donchian_exit=True,
              donchian_exit_lookback=exit_lookback)
          if len(me):
              me = me.iloc[COMMON_WARMUP_SESSIONS:]
          for period in ("full", "train_60", "validation_20", "test_20"):
            base = periods[periods.period == period]
            if base.empty or me.empty:
                continue
            start, end = base.iloc[0].start, base.iloc[0].end
            ep = me.loc[(me.index.date >= pd.Timestamp(start).date()) & (me.index.date <= pd.Timestamp(end).date())]
            tp = mt[mt.exit_date.between(start, end)] if len(mt) else mt
            gross = float(tp.gross_pnl_sek.sum()) if len(tp) else 0.0
            costs = float(tp.total_cost_sek.sum()) if len(tp) else 0.0
            net = float(tp.pnl_sek.sum()) if len(tp) else 0.0
            loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
            wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
            experiment_rows.append({
                "entry_style": "momentum_12_1", "rank_cutoff": rank_cutoff,
                "market_filter": regime_name, "exit_lookback": exit_lookback,
                "ema20_exit": False, "target_r": None, "stop_atr": 3.0,
                "max_hold": 60, "period": period, "closed_trades": len(tp),
                "equity_return_pct": round((ep.iloc[-1] / ep.iloc[0] - 1) * 100, 2) if len(ep)>1 else None,
                "gross_pnl_sek": round(gross, 2), "costs_sek": round(costs, 2),
                "net_pnl_sek": round(net, 2), "profit_factor": round(wins/loss, 2) if loss else None,
                "win_rate_pct": round(float((tp.pnl_sek > 0).mean())*100, 2) if len(tp) else None,
                "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                "positions_open_at_end": mo
            })
    experiments = pd.DataFrame(experiment_rows)
    experiments.to_csv(OUT / "entry_exit_experiments.csv", index=False)

    # Sweden-only research universe avoids FX conversion charges and broadens
    # the investable local-stock cross-section without changing live plans.
    swe_universe = pd.read_csv(ROOT / "universe_swe_research.csv")
    swe_meta = {r.ticker: {"name": r.name, "currency": r.currency}
                for r in swe_universe.itertuples(index=False)}
    if set(swe_universe.currency) != {"SEK"}:
        raise ValueError("Sweden-only research universe must contain SEK listings only")
    # Include only Swedish listings from the live universe; carrying over the
    # full live universe here would mislabel DKK/EUR/CHF prices as SEK.
    swe_data = filter_currency_data(data, currencies, "SEK")
    for row in swe_universe.itertuples(index=False):
        if row.ticker in swe_data:
            continue
        frame = download_history(row.ticker)
        if frame is None:
            warnings.append(f"{row.ticker}: Sweden research data unavailable; excluded")
        else:
            swe_data[row.ticker] = indicators(frame)
    swe_currencies = {t: "SEK" for t in swe_data}
    swe_momentum = pd.DataFrame({t: d["mom_12_1"] for t, d in swe_data.items()})
    swe_rank = swe_momentum.rank(axis=1, pct=True)
    swe_rows = []
    # Compare the Europe-wide filter with a local Stockholm All-Share filter.
    # ^OMXSPI is the SEK-denominated OMX Stockholm All-Share price index.
    # Keep OMXSPI for the local market-regime filter, but compare returns
    # against OMXSGI, which reinvests dividends like the adjusted stock prices.
    swe_market_index = download_history("^OMXSPI")
    swe_benchmark = download_omxsgi_total_return()
    swe_benchmark_label = "OMXSGI gross total-return index"
    if swe_benchmark is None:
        if swe_market_index is not None:
            swe_benchmark = swe_market_index
            swe_benchmark_label = "OMXSPI price-only fallback"
            warnings.append("OMXSGI unavailable; using price-only OMXSPI fallback for benchmark returns")
        else:
            warnings.append("Swedish benchmark unavailable; benchmark-relative returns omitted")
    swe_regimes = [
        ("STOXX50_SMA200", market_series),
        ("no_market_filter", pd.Series(True, index=market_series.index)),
    ]
    if swe_market_index is None:
        warnings.append("OMXSPI unavailable; local Swedish market-filter experiments skipped")
        # Fail closed: never let the rank-70 local-index candidate silently
        # run without its required local-market filter.
        swe_market_series = pd.Series(False, index=market_series.index)
    else:
        swe_market_series = swe_market_index.Close > swe_market_index.Close.rolling(200).mean()
        swe_regimes.insert(1, ("OMXSPI_SMA200", swe_market_series))
    for rank_cutoff in (0.70, 0.80, 0.90):
      for regime_name, regime_series in swe_regimes:
        ss = {t: add_signals(d, regime_series, strategy="momentum_12_1",
                             relative_rank=swe_rank[t], rank_threshold=rank_cutoff)
              for t, d in swe_data.items()}
        for exit_lookback in (20, 50):
          st, se, _, so = simulate_research(ss, swe_currencies, fx, stop_atr=3.0,
              target_r=None, max_hold=60, ema20_exit=False, donchian_exit=True,
              donchian_exit_lookback=exit_lookback)
          if len(se):
              se = se.iloc[COMMON_WARMUP_SESSIONS:]
          for period in ("full", "train_60", "validation_20", "test_20"):
            base = periods[periods.period == period]
            if base.empty or se.empty:
                continue
            start, end = base.iloc[0].start, base.iloc[0].end
            ep = se.loc[(se.index.date >= pd.Timestamp(start).date()) & (se.index.date <= pd.Timestamp(end).date())]
            tp = st[st.exit_date.between(start, end)] if len(st) else st
            gross = float(tp.gross_pnl_sek.sum()) if len(tp) else 0.0
            costs = float(tp.total_cost_sek.sum()) if len(tp) else 0.0
            net = float(tp.pnl_sek.sum()) if len(tp) else 0.0
            loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
            wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
            benchmark_return = None
            if swe_benchmark is not None and len(ep) > 1:
                benchmark_curve = swe_benchmark.Close.reindex(
                    swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                benchmark_return = engine.curve_stats(benchmark_curve).get("total_return_pct")
            swe_rows.append({
                "universe_size": len(swe_data), "rank_cutoff": rank_cutoff,
                "market_filter": regime_name, "exit_lookback": exit_lookback,
                "period": period, "closed_trades": len(tp),
                "equity_return_pct": round((ep.iloc[-1] / ep.iloc[0] - 1) * 100, 2) if len(ep)>1 else None,
                "benchmark_return_pct": benchmark_return,
                    "excess_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100 - benchmark_return, 2) if benchmark_return is not None and len(ep)>1 else None,
                    "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                "gross_pnl_sek": round(gross, 2), "costs_sek": round(costs, 2),
                "net_pnl_sek": round(net, 2), "profit_factor": round(wins/loss, 2) if loss else None,
                "win_rate_pct": round(float((tp.pnl_sek > 0).mean())*100, 2) if len(tp) else None,
                "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                "positions_open_at_end": so
            })
    swe_experiments = pd.DataFrame(swe_rows)
    swe_experiments.to_csv(OUT / "sweden_universe_experiments.csv", index=False)

    # Candidate chosen from the predeclared Swedish matrix: top 10%, SMA200, 50-day low exit.
    candidate_signals = {t: add_signals(d, market_series, strategy="momentum_12_1",
        relative_rank=swe_rank[t], rank_threshold=0.90) for t, d in swe_data.items()}
    candidate_rows = []
    for cost_mult in (1.0, 1.5, 2.0):
        ct, ce, _, co = simulate_research(candidate_signals, swe_currencies, fx,
            stop_atr=3.0, target_r=None, max_hold=60, ema20_exit=False,
            donchian_exit=True, donchian_exit_lookback=50, cost_multiplier=cost_mult)
        if len(ce):
            ce = ce.iloc[252:]
        if cost_mult == 1.0:
            ct.to_csv(OUT / "sweden_candidate_trades.csv", index=False)
            ce.rename("equity_sek").to_csv(OUT / "sweden_candidate_equity.csv", index_label="date")
            if len(ct):
                ct.assign(exit_year=ct.exit_date.str[:4]).groupby("exit_year").pnl_sek.agg(
                    ["count", "sum", "mean"]).round(2).to_csv(OUT / "sweden_candidate_by_year.csv")
                ct.groupby("ticker").pnl_sek.agg(["count", "sum", "mean"]).round(2).to_csv(
                    OUT / "sweden_candidate_by_ticker.csv")
        for period in ("full", "train_60", "validation_20", "test_20"):
            base = periods[periods.period == period]
            if base.empty or ce.empty:
                continue
            start, end = base.iloc[0].start, base.iloc[0].end
            ep = ce.loc[(ce.index.date >= pd.Timestamp(start).date()) & (ce.index.date <= pd.Timestamp(end).date())]
            tp = ct[ct.exit_date.between(start, end)] if len(ct) else ct
            loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
            wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
            candidate_rows.append({
                "cost_multiplier": cost_mult, "period": period, "closed_trades": len(tp),
                "equity_return_pct": round((ep.iloc[-1] / ep.iloc[0] - 1) * 100, 2) if len(ep)>1 else None,
                "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                "profit_factor": round(wins/loss, 2) if loss else None,
                "win_rate_pct": round(float((tp.pnl_sek > 0).mean())*100, 2) if len(tp) else None,
                "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                "positions_open_at_end": co
            })
    pd.DataFrame(candidate_rows).to_csv(OUT / "sweden_candidate_cost_stress.csv", index=False)
    # Long-hold stress: 100-session low exit, 120-session maximum holding period.
    longhold_rows = []
    for cost_mult in (1.0, 1.5, 2.0):
        lt, le, _, lo = simulate_research(candidate_signals, swe_currencies, fx,
            stop_atr=3.0, target_r=None, max_hold=120, ema20_exit=False,
            donchian_exit=True, donchian_exit_lookback=100, cost_multiplier=cost_mult)
        if len(le):
            le = le.iloc[COMMON_WARMUP_SESSIONS:]
        for period in ("full", "train_60", "validation_20", "test_20"):
            base = periods[periods.period == period]
            if base.empty or le.empty:
                continue
            start, end = base.iloc[0].start, base.iloc[0].end
            ep = le.loc[(le.index.date >= pd.Timestamp(start).date()) & (le.index.date <= pd.Timestamp(end).date())]
            tp = lt[lt.exit_date.between(start, end)] if len(lt) else lt
            losses = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
            profits = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
            longhold_rows.append({
                "cost_multiplier": cost_mult, "period": period, "closed_trades": len(tp),
                "equity_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100, 2) if len(ep)>1 else None,
                "benchmark_return_pct": (round(engine.curve_stats(
                    swe_benchmark.Close.reindex(swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                ).get("total_return_pct"), 2) if swe_benchmark is not None and len(ep)>1 else None),
                "excess_return_pct": (round((ep.iloc[-1]/ep.iloc[0]-1)*100 - engine.curve_stats(
                    swe_benchmark.Close.reindex(swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                ).get("total_return_pct"), 2) if swe_benchmark is not None and len(ep)>1 else None),
                "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                "profit_factor": round(profits/losses, 2) if losses else None,
                "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                "positions_open_at_end": lo
            })
    pd.DataFrame(longhold_rows).to_csv(OUT / "sweden_longhold_cost_stress.csv", index=False)

    # Predeclared robustness grid. The current candidate is not promoted; this
    # checks alternative regime breadth, stop width, exit horizon and holding cap at 1.5x costs.
    # Detailed 1.0x-2.5x cost stress is reserved for named candidates to avoid
    # doubling the runtime of the broad parameter grid.
    swe_breadth = calculate_breadth(swe_data, min_coverage=0.70)
    regime_grid = {
        "STOXX_SMA200": market_series,
        "SWE_BREADTH_50": swe_breadth >= 0.50,
        "NO_FILTER": pd.Series(True, index=market_series.index),
    }
    if swe_market_index is not None:
        regime_grid["OMXSPI_SMA200"] = swe_market_series
    robustness_rows = []
    for rank_cutoff in (0.85, 0.90, 0.95):
      for regime_name, regime_series in regime_grid.items():
        # Signal frames depend only on rank and regime, not exit, stop or cost.
        # Build once per pair rather than rebuilding the same 33 DataFrames 8 times.
        signals = {t: add_signals(d, regime_series, strategy="momentum_12_1",
                    relative_rank=swe_rank[t], rank_threshold=rank_cutoff)
                   for t, d in swe_data.items()}
        for stop_atr in (3.0, 4.0):
         for exit_lookback in (50, 100):
          for max_hold in (60, 90):
           for cost_mult in (1.5,):
            rt, re, _, ro = simulate_research(signals, swe_currencies, fx,
                stop_atr=stop_atr, target_r=None, max_hold=max_hold,
                ema20_exit=False, donchian_exit=True,
                donchian_exit_lookback=exit_lookback, cost_multiplier=cost_mult)
            if len(re):
                re = re.iloc[COMMON_WARMUP_SESSIONS:]
            for period in ("full", "train_60", "validation_20", "test_20"):
                base = periods[periods.period == period]
                if base.empty or re.empty:
                    continue
                start_date, end_date = base.iloc[0].start, base.iloc[0].end
                ep = re.loc[(re.index.date >= pd.Timestamp(start_date).date()) &
                            (re.index.date <= pd.Timestamp(end_date).date())]
                tp = rt[rt.exit_date.between(start_date, end_date)] if len(rt) else rt
                losses = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                profits = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                robustness_rows.append({
                    "rank_cutoff": rank_cutoff, "stop_atr": stop_atr,
                    "exit_lookback": exit_lookback, "max_hold": max_hold,
                    "market_filter": regime_name, "cost_multiplier": cost_mult,
                    "period": period, "closed_trades": len(tp),
                    "equity_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100, 2) if len(ep)>1 else None,
                    "benchmark_return_pct": (round(engine.curve_stats(swe_benchmark.Close.reindex(
                        swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()).get("total_return_pct"), 2)
                        if swe_benchmark is not None and len(ep)>1 else None),
                    "excess_return_pct": (round((ep.iloc[-1]/ep.iloc[0]-1)*100 - engine.curve_stats(
                        swe_benchmark.Close.reindex(swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                    ).get("total_return_pct"), 2) if swe_benchmark is not None and len(ep)>1 else None),
                    "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                    "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                    "profit_factor": round(profits/losses, 2) if losses else None,
                    "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                    "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                    "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                    "positions_open_at_end": ro
                })
    pd.DataFrame(robustness_rows).to_csv(OUT / "sweden_robustness_matrix.csv", index=False)

    # Follow-up cost stress for the strongest predeclared configuration in the
    # robustness grid. It remains research-only and is not promoted to live use.

    robust_candidate_signals = {t: add_signals(d, swe_breadth >= 0.50,
        strategy="momentum_12_1", relative_rank=swe_rank[t], rank_threshold=0.95)
        for t, d in swe_data.items()}
    robust_cost_rows = []
    for cost_mult in (1.0, 1.5, 2.0, 2.5):
        rct, rce, _, rco = simulate_research(robust_candidate_signals, swe_currencies, fx,
            stop_atr=3.0, target_r=None, max_hold=60, ema20_exit=False,
            donchian_exit=True, donchian_exit_lookback=100, cost_multiplier=cost_mult)
        if len(rce):
            rce = rce.iloc[COMMON_WARMUP_SESSIONS:]
        if cost_mult == 1.0:
            rct.to_csv(OUT / "sweden_robust_candidate_trades.csv", index=False)
            rce.rename("equity_sek").to_csv(OUT / "sweden_robust_candidate_equity.csv", index_label="date")
            if len(rct):
                rct.assign(exit_year=rct.exit_date.str[:4]).groupby("exit_year").pnl_sek.agg(
                    ["count", "sum", "mean"]).round(2).to_csv(OUT / "sweden_robust_candidate_by_year.csv")
                rct.groupby("ticker").pnl_sek.agg(["count", "sum", "mean"]).round(2).to_csv(
                    OUT / "sweden_robust_candidate_by_ticker.csv")
        for period in ("full", "train_60", "validation_20", "test_20"):
            base = periods[periods.period == period]
            if base.empty or rce.empty:
                continue
            start, end = base.iloc[0].start, base.iloc[0].end
            ep = rce.loc[(rce.index.date >= pd.Timestamp(start).date()) &
                         (rce.index.date <= pd.Timestamp(end).date())]
            tp = rct[rct.exit_date.between(start, end)] if len(rct) else rct
            loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
            wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
            robust_cost_rows.append({
                "cost_multiplier": cost_mult, "period": period, "closed_trades": len(tp),
                "equity_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100, 2) if len(ep)>1 else None,
                "benchmark_return_pct": (round(engine.curve_stats(
                    swe_benchmark.Close.reindex(swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                ).get("total_return_pct"), 2) if swe_benchmark is not None and len(ep)>1 else None),
                "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                "profit_factor": round(wins/loss, 2) if loss else None,
                "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                "positions_open_at_end": rco
            })
    pd.DataFrame(robust_cost_rows).to_csv(OUT / "sweden_robust_candidate_cost_stress.csv", index=False)

    # Cost stress for the broader 70th-percentile local-market momentum setup.
    # This is a separate candidate, not auto-selected for production.
    rank70_signals = {t: add_signals(d, swe_market_series, strategy="momentum_12_1",
        relative_rank=swe_rank[t], rank_threshold=0.70) for t, d in swe_data.items()}
    rank70_cost_rows = []
    for cost_mult in (1.0, 1.5, 2.0, 2.5):
        r70t, r70e, _, r70o = simulate_research(rank70_signals, swe_currencies, fx,
            stop_atr=3.0, target_r=None, max_hold=60, ema20_exit=False,
            donchian_exit=True, donchian_exit_lookback=20, cost_multiplier=cost_mult)
        if len(r70e):
            r70e = r70e.iloc[COMMON_WARMUP_SESSIONS:]
        for period in ("full", "train_60", "validation_20", "test_20"):
            base = periods[periods.period == period]
            if base.empty or r70e.empty:
                continue
            start_date, end_date = base.iloc[0].start, base.iloc[0].end
            ep = r70e.loc[(r70e.index.date >= pd.Timestamp(start_date).date()) &
                          (r70e.index.date <= pd.Timestamp(end_date).date())]
            tp = r70t[r70t.exit_date.between(start_date, end_date)] if len(r70t) else r70t
            loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
            wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
            benchmark_return = None
            if swe_benchmark is not None and len(ep) > 1:
                benchmark_curve = swe_benchmark.Close.reindex(
                    swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                benchmark_return = engine.curve_stats(benchmark_curve).get("total_return_pct")
            strategy_return = (ep.iloc[-1]/ep.iloc[0]-1)*100 if len(ep)>1 else None
            rank70_cost_rows.append({
                "cost_multiplier": cost_mult, "period": period, "closed_trades": len(tp),
                "equity_return_pct": round(strategy_return, 2) if strategy_return is not None else None,
                "benchmark_return_pct": round(benchmark_return, 2) if benchmark_return is not None else None,
                "excess_return_pct": round(strategy_return-benchmark_return, 2) if strategy_return is not None and benchmark_return is not None else None,
                "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                "profit_factor": round(wins/loss, 2) if loss else None,
                "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                "positions_open_at_end": r70o
            })
    rank70_cost_stress = pd.DataFrame(rank70_cost_rows)
    rank70_cost_stress.to_csv(OUT / "sweden_rank70_omxspi_cost_stress.csv", index=False)

    # Cost stress for two higher-consistency configurations from the 1.5x grid.
    # These are exploratory candidates; no parameter is promoted automatically.
    consistency_specs = [
        {"name": "rank85_stop3_hold90", "rank": 0.85, "stop": 3.0, "hold": 90},
        {"name": "rank90_stop3_hold90", "rank": 0.90, "stop": 3.0, "hold": 90},
        {"name": "rank85_stop4_hold90", "rank": 0.85, "stop": 4.0, "hold": 90},
    ]
    consistency_rows = []
    for spec in consistency_specs:
        spec_signals = {t: add_signals(d, swe_market_series, strategy="momentum_12_1",
            relative_rank=swe_rank[t], rank_threshold=spec["rank"]) for t, d in swe_data.items()}
        for cost_mult in (1.0, 1.5, 2.0, 2.5):
            ct, ce, _, co = simulate_research(spec_signals, swe_currencies, fx,
                stop_atr=spec["stop"], target_r=None, max_hold=spec["hold"],
                ema20_exit=False, donchian_exit=True, donchian_exit_lookback=100,
                cost_multiplier=cost_mult)
            if len(ce):
                ce = ce.iloc[COMMON_WARMUP_SESSIONS:]
            for period in ("full", "train_60", "validation_20", "test_20"):
                base = periods[periods.period == period]
                if base.empty or ce.empty:
                    continue
                start_date, end_date = base.iloc[0].start, base.iloc[0].end
                ep = ce.loc[(ce.index.date >= pd.Timestamp(start_date).date()) &
                            (ce.index.date <= pd.Timestamp(end_date).date())]
                tp = ct[ct.exit_date.between(start_date, end_date)] if len(ct) else ct
                loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                benchmark_return = None
                if swe_benchmark is not None and len(ep) > 1:
                    benchmark_curve = swe_benchmark.Close.reindex(
                        swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                    benchmark_return = engine.curve_stats(benchmark_curve).get("total_return_pct")
                strategy_return = (ep.iloc[-1]/ep.iloc[0]-1)*100 if len(ep)>1 else None
                consistency_rows.append({
                    "candidate": spec["name"], "rank_threshold": spec["rank"],
                    "stop_atr": spec["stop"], "exit_lookback": 100,
                    "max_hold": spec["hold"], "cost_multiplier": cost_mult,
                    "period": period, "closed_trades": len(tp),
                    "equity_return_pct": round(strategy_return, 2) if strategy_return is not None else None,
                    "benchmark_return_pct": round(benchmark_return, 2) if benchmark_return is not None else None,
                    "excess_return_pct": round(strategy_return-benchmark_return, 2) if strategy_return is not None and benchmark_return is not None else None,
                    "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                    "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                    "profit_factor": round(wins/loss, 2) if loss else None,
                    "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                    "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                    "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                    "positions_open_at_end": co
                })
    consistency_stress = pd.DataFrame(consistency_rows)
    consistency_stress.to_csv(OUT / "sweden_consistency_candidate_cost_stress.csv", index=False)

    # Shorter swing-horizon research: 15/30-session caps, 20/50-session
    # trailing-low exits, fixed 1.5x costs. Kept separate from long-hold momentum.
    swing_regimes = {"SWE_BREADTH_50": swe_breadth >= 0.50}
    if swe_market_index is not None:
        swing_regimes["OMXSPI_SMA200"] = swe_market_series
    swing_rows = []
    for rank_cutoff in (0.70, 0.80, 0.90):
      for regime_name, regime_series in swing_regimes.items():
        swing_signals = {t: add_signals(d, regime_series, strategy="momentum_12_1",
            relative_rank=swe_rank[t], rank_threshold=rank_cutoff)
            for t, d in swe_data.items()}
        for stop_atr in (2.0, 3.0):
         for exit_lookback in (20, 50):
          for max_hold in (15, 30):
            swt, swe, _, swo = simulate_research(swing_signals, swe_currencies, fx,
                stop_atr=stop_atr, target_r=None, max_hold=max_hold,
                ema20_exit=False, donchian_exit=True,
                donchian_exit_lookback=exit_lookback, cost_multiplier=1.5)
            if len(swe):
                swe = swe.iloc[COMMON_WARMUP_SESSIONS:]
            for period in ("full", "train_60", "validation_20", "test_20"):
                base = periods[periods.period == period]
                if base.empty or swe.empty:
                    continue
                start_date, end_date = base.iloc[0].start, base.iloc[0].end
                ep = swe.loc[(swe.index.date >= pd.Timestamp(start_date).date()) &
                             (swe.index.date <= pd.Timestamp(end_date).date())]
                tp = swt[swt.exit_date.between(start_date, end_date)] if len(swt) else swt
                loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                benchmark_return = None
                if swe_benchmark is not None and len(ep) > 1:
                    benchmark_curve = swe_benchmark.Close.reindex(
                        swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                    benchmark_return = engine.curve_stats(benchmark_curve).get("total_return_pct")
                swing_rows.append({
                    "rank_cutoff": rank_cutoff, "market_filter": regime_name,
                    "stop_atr": stop_atr, "exit_lookback": exit_lookback,
                    "max_hold": max_hold, "cost_multiplier": 1.5,
                    "period": period, "closed_trades": len(tp),
                    "equity_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100, 2) if len(ep)>1 else None,
                    "benchmark_return_pct": benchmark_return,
                    "excess_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100 - benchmark_return, 2)
                        if benchmark_return is not None and len(ep)>1 else None,
                    "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                    "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                    "profit_factor": round(wins/loss, 2) if loss else None,
                    "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                    "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                    "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                    "positions_open_at_end": swo
                })
    swing_experiments = pd.DataFrame(swing_rows)
    swing_experiments.to_csv(OUT / "sweden_swing_horizon_matrix.csv", index=False)

    # Original pullback-continuation setup tested as a true short swing strategy.
    pullback_regimes = {"SWE_BREADTH_50": swe_breadth >= 0.50}
    if swe_market_index is not None:
        pullback_regimes["OMXSPI_SMA200"] = swe_market_series
    pullback_regimes["NO_FILTER"] = pd.Series(True, index=market_series.index)
    pullback_ema_rows = []
    pullback_signals_by_regime = {
        regime_name: {t: add_signals(d, regime_series, min_score=70,
            strategy="pullback") for t, d in swe_data.items()}
        for regime_name, regime_series in pullback_regimes.items()
    }
    for regime_name, pullback_signals in pullback_signals_by_regime.items():
      for target_r in (1.5, 2.0, None):
       for ema_exit in (True, False):
        pt, pe, _, po = simulate_research(pullback_signals, swe_currencies, fx,
            stop_atr=2.0, target_r=target_r, max_hold=15,
            ema20_exit=ema_exit, donchian_exit=False, cost_multiplier=1.5)
        if len(pe):
            pe = pe.iloc[COMMON_WARMUP_SESSIONS:]
        for period in ("full", "train_60", "validation_20", "test_20"):
            base = periods[periods.period == period]
            if base.empty or pe.empty:
                continue
            start_date, end_date = base.iloc[0].start, base.iloc[0].end
            ep = pe.loc[(pe.index.date >= pd.Timestamp(start_date).date()) &
                        (pe.index.date <= pd.Timestamp(end_date).date())]
            tp = pt[pt.exit_date.between(start_date, end_date)] if len(pt) else pt
            loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
            wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
            benchmark_return = None
            if swe_benchmark is not None and len(ep) > 1:
                benchmark_curve = swe_benchmark.Close.reindex(
                    swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                benchmark_return = engine.curve_stats(benchmark_curve).get("total_return_pct")
            pullback_ema_rows.append({
                "market_filter": regime_name, "target_r": target_r,
                "ema20_exit": ema_exit, "stop_atr": 2.0, "max_hold": 15,
                "cost_multiplier": 1.5, "period": period, "closed_trades": len(tp),
                "equity_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100, 2) if len(ep)>1 else None,
                "benchmark_return_pct": benchmark_return,
                "excess_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100 - benchmark_return, 2)
                    if benchmark_return is not None and len(ep)>1 else None,
                "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                "profit_factor": round(wins/loss, 2) if loss else None,
                "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                "positions_open_at_end": po
            })
    pullback_ema_experiments = pd.DataFrame(pullback_ema_rows)
    pullback_ema_experiments.to_csv(OUT / "sweden_pullback_ema_swing_matrix.csv", index=False)

    # Longer trend-following extension for the strongest Swedish cross-sectional
    # momentum family. This is a position-trading experiment, not a swing setup.
    longtrend_specs = [
        {"name": "rank85_stop3_exit200_hold180", "rank": 0.85, "stop": 3.0, "exit": 200, "hold": 180},
        {"name": "rank90_stop3_exit200_hold180", "rank": 0.90, "stop": 3.0, "exit": 200, "hold": 180},
        {"name": "rank95_stop3_exit200_hold180", "rank": 0.95, "stop": 3.0, "exit": 200, "hold": 180},
        {"name": "rank90_stop4_exit200_hold180", "rank": 0.90, "stop": 4.0, "exit": 200, "hold": 180},
        {"name": "rank90_stop3_exit100_hold180", "rank": 0.90, "stop": 3.0, "exit": 100, "hold": 180},
        {"name": "rank90_stop3_exit200_hold120", "rank": 0.90, "stop": 3.0, "exit": 200, "hold": 120},
    ]
    longtrend_rows = []
    for spec in longtrend_specs:
        signals = {t: add_signals(d, swe_market_series, strategy="momentum_12_1",
                    relative_rank=swe_rank[t], rank_threshold=spec["rank"])
                   for t, d in swe_data.items()}
        for cost_mult in (1.5, 2.5):
            lt, le, _, lo = simulate_research(signals, swe_currencies, fx,
                stop_atr=spec["stop"], target_r=None, max_hold=spec["hold"],
                ema20_exit=False, donchian_exit=True,
                donchian_exit_lookback=spec["exit"], cost_multiplier=cost_mult)
            if len(le):
                le = le.iloc[COMMON_WARMUP_SESSIONS:]
            for period in ("full", "train_60", "validation_20", "test_20"):
                base = periods[periods.period == period]
                if base.empty or le.empty:
                    continue
                start_date, end_date = base.iloc[0].start, base.iloc[0].end
                ep = le.loc[(le.index.date >= pd.Timestamp(start_date).date()) &
                            (le.index.date <= pd.Timestamp(end_date).date())]
                tp = lt[lt.exit_date.between(start_date, end_date)] if len(lt) else lt
                losses = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                profits = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                benchmark_return = None
                if swe_benchmark is not None and len(ep) > 1:
                    benchmark_curve = swe_benchmark.Close.reindex(
                        swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                    benchmark_return = engine.curve_stats(benchmark_curve).get("total_return_pct")
                strategy_return = (ep.iloc[-1]/ep.iloc[0]-1)*100 if len(ep)>1 else None
                longtrend_rows.append({
                    "candidate": spec["name"], "rank_cutoff": spec["rank"],
                    "stop_atr": spec["stop"], "exit_lookback": spec["exit"],
                    "max_hold": spec["hold"], "cost_multiplier": cost_mult,
                    "period": period, "closed_trades": len(tp),
                    "equity_return_pct": round(strategy_return, 2) if strategy_return is not None else None,
                    "benchmark_return_pct": round(benchmark_return, 2) if benchmark_return is not None else None,
                    "excess_return_pct": round(strategy_return-benchmark_return, 2) if strategy_return is not None and benchmark_return is not None else None,
                    "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                    "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                    "profit_factor": round(profits/losses, 2) if losses else None,
                    "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                    "positions_open_at_end": lo
                })
    longtrend_stress = pd.DataFrame(longtrend_rows)
    longtrend_stress.to_csv(OUT / "sweden_longtrend_extension_stress.csv", index=False)
    # Original pullback swing setup: trend + rising EMA50 + positive 20/60 momentum,
    # RSI 40-55, low volume and close above the previous session high.
    pullback_regimes = {
        "SWE_BREADTH_50": swe_breadth >= 0.50,
        "NO_FILTER": pd.Series(True, index=market_series.index),
    }
    if swe_market_index is not None:
        pullback_regimes["OMXSPI_SMA200"] = swe_market_series
    pullback_donchian_rows = []
    for regime_name, regime_series in pullback_regimes.items():
        pullback_signals = {t: add_signals(d, regime_series, min_score=70, strategy="pullback")
                            for t, d in swe_data.items()}
        for stop_atr in (2.0, 3.0):
          for exit_lookback in (10, 20):
           for max_hold in (10, 15):
            for target_r in (2.0, None):
                pt, pe, _, po = simulate_research(pullback_signals, swe_currencies, fx,
                    stop_atr=stop_atr, target_r=target_r, max_hold=max_hold,
                    ema20_exit=False, donchian_exit=True,
                    donchian_exit_lookback=exit_lookback, cost_multiplier=1.5)
                if len(pe):
                    pe = pe.iloc[COMMON_WARMUP_SESSIONS:]
                for period in ("full", "train_60", "validation_20", "test_20"):
                    base = periods[periods.period == period]
                    if base.empty or pe.empty:
                        continue
                    start_date, end_date = base.iloc[0].start, base.iloc[0].end
                    ep = pe.loc[(pe.index.date >= pd.Timestamp(start_date).date()) &
                                (pe.index.date <= pd.Timestamp(end_date).date())]
                    tp = pt[pt.exit_date.between(start_date, end_date)] if len(pt) else pt
                    losses = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                    profits = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                    benchmark_return = None
                    if swe_benchmark is not None and len(ep) > 1:
                        benchmark_curve = swe_benchmark.Close.reindex(
                            swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                        benchmark_return = engine.curve_stats(benchmark_curve).get("total_return_pct")
                    pullback_donchian_rows.append({
                        "market_filter": regime_name, "stop_atr": stop_atr,
                        "exit_lookback": exit_lookback, "max_hold": max_hold,
                        "target_r": target_r, "cost_multiplier": 1.5,
                        "period": period, "closed_trades": len(tp),
                        "equity_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100, 2) if len(ep)>1 else None,
                        "benchmark_return_pct": round(benchmark_return, 2) if benchmark_return is not None else None,
                        "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                        "profit_factor": round(profits/losses, 2) if losses else None,
                        "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                        "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                        "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                        "positions_open_at_end": po
                    })
    pullback_donchian_experiments = pd.DataFrame(pullback_donchian_rows)
    pullback_donchian_experiments.to_csv(OUT / "sweden_pullback_donchian_swing_matrix.csv", index=False)

    # Research-only short-swing quality grid. Rank pullback signals by same-day
    # cross-sectional 60-session relative strength; select candidates on TRAIN
    # only, then report validation/test and cost stress without auto-promotion.
    rs60_matrix = pd.DataFrame({t: d["rs60"] for t, d in swe_data.items()})
    rs60_rank = rs60_matrix.rank(axis=1, pct=True)
    quality_rows = []
    quality_configs = []
    for rank_cutoff in (0.50, 0.70, 0.85):
      for regime_name in ("NO_FILTER", "OMXSPI_SMA200"):
        regime = pullback_regimes[regime_name]
        signals = {}
        for ticker, frame in swe_data.items():
            scored_frame = add_signals(frame, regime, min_score=70, strategy="pullback")
            scored_frame["signal"] = scored_frame["signal"] & (
                rs60_rank[ticker].reindex(scored_frame.index) >= rank_cutoff
            )
            signals[ticker] = scored_frame
        for stop_atr in (2.0, 3.0):
         for target_r in (1.5, 2.0):
          for exit_lookback in (10, 20):
           for max_hold in (10, 15):
            for cost_mult in (1.5, 2.0):
                qt, qe, _, qo = simulate_research(signals, swe_currencies, fx,
                    stop_atr=stop_atr, target_r=target_r, max_hold=max_hold,
                    ema20_exit=False, donchian_exit=True,
                    donchian_exit_lookback=exit_lookback, cost_multiplier=cost_mult)
                if len(qe):
                    qe = qe.iloc[COMMON_WARMUP_SESSIONS:]
                config = {
                    "rank_cutoff": rank_cutoff, "market_filter": regime_name,
                    "stop_atr": stop_atr, "target_r": target_r,
                    "exit_lookback": exit_lookback, "max_hold": max_hold,
                    "cost_multiplier": cost_mult,
                }
                quality_configs.append(config)
                for period in ("full", "train_60", "validation_20", "test_20"):
                    base = periods[periods.period == period]
                    if base.empty or qe.empty:
                        continue
                    start_date, end_date = base.iloc[0].start, base.iloc[0].end
                    ep = qe.loc[(qe.index.date >= pd.Timestamp(start_date).date()) &
                                (qe.index.date <= pd.Timestamp(end_date).date())]
                    tp = qt[qt.exit_date.between(start_date, end_date)] if len(qt) else qt
                    losses = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                    profits = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                    quality_rows.append({
                        **config, "period": period, "closed_trades": len(tp),
                        "equity_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100, 2) if len(ep)>1 else None,
                        "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                        "profit_factor": round(profits/losses, 2) if losses else None,
                        "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                        "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                        "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                        "positions_open_at_end": qo,
                    })
    quality_matrix = pd.DataFrame(quality_rows)
    quality_matrix.to_csv(OUT / "sweden_pullback_rs60_quality_matrix.csv", index=False)
    # Select at most three configurations using TRAIN metrics only. Validation
    # and test are strictly reporting slices, never ranking inputs.
    train_quality = quality_matrix[quality_matrix.period == "train_60"].copy()
    train_quality = train_quality[
        (train_quality.closed_trades >= 15) &
        (train_quality.equity_return_pct > 0) &
        (train_quality.profit_factor > 1.0)
    ].sort_values(["equity_return_pct", "profit_factor"], ascending=False)
    stress_rows = []
    stress_configs = train_quality.drop_duplicates([
        "rank_cutoff", "market_filter", "stop_atr", "target_r",
        "exit_lookback", "max_hold"
    ]).head(3)
    for selected in stress_configs.itertuples(index=False):
        regime = pullback_regimes[selected.market_filter]
        signals = {}
        for ticker, frame in swe_data.items():
            scored_frame = add_signals(frame, regime, min_score=70, strategy="pullback")
            scored_frame["signal"] = scored_frame["signal"] & (
                rs60_rank[ticker].reindex(scored_frame.index) >= selected.rank_cutoff
            )
            signals[ticker] = scored_frame
        for cost_mult in (1.5, 2.0, 2.5):
            qt, qe, _, qo = simulate_research(signals, swe_currencies, fx,
                stop_atr=selected.stop_atr, target_r=selected.target_r,
                max_hold=selected.max_hold, ema20_exit=False, donchian_exit=True,
                donchian_exit_lookback=selected.exit_lookback,
                cost_multiplier=cost_mult)
            if len(qe):
                qe = qe.iloc[COMMON_WARMUP_SESSIONS:]
            for period in ("full", "train_60", "validation_20", "test_20"):
                base = periods[periods.period == period]
                if base.empty or qe.empty:
                    continue
                start_date, end_date = base.iloc[0].start, base.iloc[0].end
                ep = qe.loc[(qe.index.date >= pd.Timestamp(start_date).date()) &
                            (qe.index.date <= pd.Timestamp(end_date).date())]
                tp = qt[qt.exit_date.between(start_date, end_date)] if len(qt) else qt
                losses = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                profits = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                stress_rows.append({
                    "rank_cutoff": selected.rank_cutoff,
                    "market_filter": selected.market_filter,
                    "stop_atr": selected.stop_atr, "target_r": selected.target_r,
                    "exit_lookback": selected.exit_lookback,
                    "max_hold": selected.max_hold, "cost_multiplier": cost_mult,
                    "period": period, "closed_trades": len(tp),
                    "equity_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100, 2) if len(ep)>1 else None,
                    "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                    "profit_factor": round(profits/losses, 2) if losses else None,
                    "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                    "positions_open_at_end": qo,
                })
    pd.DataFrame(stress_rows).to_csv(OUT / "sweden_pullback_rs60_quality_cost_stress.csv", index=False)

    # Cost stress for short-horizon pullback swing variants that were positive
    # in all chronological slices at 1.5x costs. Research only; not promoted.
    short_swing_specs = [
        {"name": "pullback_no_filter_3atr_low20_15d_2r", "filter": "NO_FILTER",
         "stop": 3.0, "exit": 20, "hold": 15, "target": 2.0, "ema": False},
        {"name": "pullback_breadth_3atr_low10_15d_2r", "filter": "SWE_BREADTH_50",
         "stop": 3.0, "exit": 10, "hold": 15, "target": 2.0, "ema": False},
        {"name": "pullback_no_filter_2atr_no_ema_exit_15d_1p5r", "filter": "NO_FILTER",
         "stop": 2.0, "exit": None, "hold": 15, "target": 1.5, "ema": False},
    ]
    short_swing_rows = []
    for spec in short_swing_specs:
        regime = pullback_regimes[spec["filter"]]
        signals = {t: add_signals(d, regime, min_score=70, strategy="pullback")
                   for t, d in swe_data.items()}
        for cost_mult in (1.0, 1.5, 2.0, 2.5):
            st, se, _, so = simulate_research(signals, swe_currencies, fx,
                stop_atr=spec["stop"], target_r=spec["target"], max_hold=spec["hold"],
                ema20_exit=spec["ema"], donchian_exit=spec["exit"] is not None,
                donchian_exit_lookback=spec["exit"] or 20, cost_multiplier=cost_mult)
            if len(se):
                se = se.iloc[COMMON_WARMUP_SESSIONS:]
            for period in ("full", "train_60", "validation_20", "test_20"):
                base = periods[periods.period == period]
                if base.empty or se.empty:
                    continue
                start_date, end_date = base.iloc[0].start, base.iloc[0].end
                ep = se.loc[(se.index.date >= pd.Timestamp(start_date).date()) &
                            (se.index.date <= pd.Timestamp(end_date).date())]
                tp = st[st.exit_date.between(start_date, end_date)] if len(st) else st
                losses = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                profits = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                benchmark_return = None
                if swe_benchmark is not None and len(ep) > 1:
                    benchmark_curve = swe_benchmark.Close.reindex(
                        swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                    benchmark_return = engine.curve_stats(benchmark_curve).get("total_return_pct")
                strategy_return = (ep.iloc[-1]/ep.iloc[0]-1)*100 if len(ep)>1 else None
                short_swing_rows.append({
                    "candidate": spec["name"], "market_filter": spec["filter"],
                    "stop_atr": spec["stop"], "exit_lookback": spec["exit"],
                    "max_hold": spec["hold"], "target_r": spec["target"],
                    "cost_multiplier": cost_mult, "period": period,
                    "closed_trades": len(tp),
                    "equity_return_pct": round(strategy_return, 2) if strategy_return is not None else None,
                    "benchmark_return_pct": round(benchmark_return, 2) if benchmark_return is not None else None,
                    "excess_return_pct": round(strategy_return-benchmark_return, 2) if strategy_return is not None and benchmark_return is not None else None,
                    "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                    "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                    "profit_factor": round(profits/losses, 2) if losses else None,
                    "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                    "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                    "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                    "positions_open_at_end": so
                })
    short_swing_cost_stress = pd.DataFrame(short_swing_rows)
    short_swing_cost_stress.to_csv(OUT / "sweden_short_swing_candidate_cost_stress.csv", index=False)

    # Entry-logic sensitivity for the short-swing pullback baseline. Exit is
    # fixed at 2 ATR / 1.5R / 15 sessions; only RSI band and low-volume gate vary.
    pullback_variant_rows = []
    for variant in ("strict", "no_volume", "wide_rsi", "wide_rsi_no_volume"):
      for regime_name, regime in (("NO_FILTER", pullback_regimes["NO_FILTER"]),
                                  ("SWE_BREADTH_50", pullback_regimes["SWE_BREADTH_50"])):
        signals = {t: add_signals(d, regime, min_score=70, strategy="pullback",
                    pullback_variant=variant) for t, d in swe_data.items()}
        for cost_mult in (1.0, 1.5, 2.0, 2.5):
            vt, ve, _, vo = simulate_research(signals, swe_currencies, fx,
                stop_atr=2.0, target_r=1.5, max_hold=15, ema20_exit=False,
                donchian_exit=False, cost_multiplier=cost_mult)
            if len(ve):
                ve = ve.iloc[COMMON_WARMUP_SESSIONS:]
            for period in ("full", "train_60", "validation_20", "test_20"):
                base = periods[periods.period == period]
                if base.empty or ve.empty:
                    continue
                start_date, end_date = base.iloc[0].start, base.iloc[0].end
                ep = ve.loc[(ve.index.date >= pd.Timestamp(start_date).date()) &
                            (ve.index.date <= pd.Timestamp(end_date).date())]
                tp = vt[vt.exit_date.between(start_date, end_date)] if len(vt) else vt
                losses = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
                wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
                benchmark_return = None
                if swe_benchmark is not None and len(ep) > 1:
                    benchmark_curve = swe_benchmark.Close.reindex(
                        swe_benchmark.index.union(ep.index)).ffill().loc[ep.index].dropna()
                    benchmark_return = engine.curve_stats(benchmark_curve).get("total_return_pct")
                strategy_return = (ep.iloc[-1]/ep.iloc[0]-1)*100 if len(ep)>1 else None
                pullback_variant_rows.append({
                    "entry_variant": variant, "market_filter": regime_name,
                    "stop_atr": 2.0, "target_r": 1.5, "max_hold": 15,
                    "cost_multiplier": cost_mult, "period": period, "closed_trades": len(tp),
                    "equity_return_pct": round(strategy_return, 2) if strategy_return is not None else None,
                    "benchmark_return_pct": round(benchmark_return, 2) if benchmark_return is not None else None,
                    "excess_return_pct": round(strategy_return-benchmark_return, 2) if strategy_return is not None and benchmark_return is not None else None,
                    "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                    "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                    "profit_factor": round(wins/losses, 2) if losses else None,
                    "win_rate_pct": round(float((tp.pnl_sek>0).mean())*100, 2) if len(tp) else None,
                    "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                    "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                    "positions_open_at_end": vo
                })
    pullback_variant_matrix = pd.DataFrame(pullback_variant_rows)
    pullback_variant_matrix.to_csv(OUT / "sweden_pullback_entry_variant_matrix.csv", index=False)
    # Position-risk sensitivity for the short-horizon pullback candidate.
    # Keeps the live default at 0.5%; higher budgets are research-only.
    risk_sensitivity_rows = []
    risk_spec = short_swing_specs[0]
    risk_regime = pullback_regimes[risk_spec["filter"]]
    risk_signals = {t: add_signals(d, risk_regime, min_score=70, strategy="pullback")
                    for t, d in swe_data.items()}
    for risk_fraction in (0.005, 0.0075, 0.01, 0.0125, 0.015):
        rt, re, _, ro = simulate_research(risk_signals, swe_currencies, fx,
            stop_atr=risk_spec["stop"], target_r=risk_spec["target"],
            max_hold=risk_spec["hold"], ema20_exit=risk_spec["ema"],
            donchian_exit=True, donchian_exit_lookback=risk_spec["exit"],
            cost_multiplier=1.5, risk_fraction=risk_fraction)
        if len(re):
            re = re.iloc[COMMON_WARMUP_SESSIONS:]
        for period in ("full", "train_60", "validation_20", "test_20"):
            base = periods[periods.period == period]
            if base.empty or re.empty:
                continue
            start_date, end_date = base.iloc[0].start, base.iloc[0].end
            ep = re.loc[(re.index.date >= pd.Timestamp(start_date).date()) &
                        (re.index.date <= pd.Timestamp(end_date).date())]
            tp = rt[rt.exit_date.between(start_date, end_date)] if len(rt) else rt
            risk_sensitivity_rows.append({
                "risk_fraction_pct": round(risk_fraction*100, 2), "period": period,
                "closed_trades": len(tp),
                "equity_return_pct": round((ep.iloc[-1]/ep.iloc[0]-1)*100, 2) if len(ep)>1 else None,
                "avg_initial_risk_pct_equity": round(float(tp.initial_risk_pct_equity.mean()), 3) if len(tp) and "initial_risk_pct_equity" in tp else None,
                "avg_position_fraction_pct": round(float(tp.position_fraction_pct.mean()), 3) if len(tp) and "position_fraction_pct" in tp else None,
                "cagr_pct": engine.curve_stats(ep).get("cagr_pct"),
                "net_pnl_sek": round(float(tp.pnl_sek.sum()), 2) if len(tp) else 0.0,
                "profit_factor": (round(float(tp.loc[tp.pnl_sek>0,"pnl_sek"].sum()) /
                    -float(tp.loc[tp.pnl_sek<0,"pnl_sek"].sum()), 2)
                    if len(tp) and (tp.pnl_sek<0).any() else None),
                "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                "positions_open_at_end": ro
            })
    pd.DataFrame(risk_sensitivity_rows).to_csv(OUT / "sweden_short_swing_risk_sensitivity.csv", index=False)
    # Broad-universe cross-sectional momentum research (not used by live scanner).
    expanded_momentum = pd.DataFrame({t: d["mom_12_1"] for t, d in research_data.items()})
    expanded_rank = expanded_momentum.rank(axis=1, pct=True)
    expanded_rows = []
    for rank_cutoff in (0.70, 0.80):
      for regime_name, regime_series in (("SMA200", market_series),
                                         ("no_market_filter", pd.Series(True, index=market_series.index))):
        es = {t: add_signals(d, regime_series, strategy="momentum_12_1",
                             relative_rank=expanded_rank[t], rank_threshold=rank_cutoff)
              for t, d in research_data.items()}
        for exit_lookback in (20, 50):
          et, ee, _, eo = simulate_research(es, research_currencies, fx, stop_atr=3.0,
              target_r=None, max_hold=60, ema20_exit=False, donchian_exit=True,
              donchian_exit_lookback=exit_lookback)
          if len(ee):
              ee = ee.iloc[COMMON_WARMUP_SESSIONS:]
          for period in ("full", "train_60", "validation_20", "test_20"):
            base = periods[periods.period == period]
            if base.empty or ee.empty:
                continue
            start, end = base.iloc[0].start, base.iloc[0].end
            ep = ee.loc[(ee.index.date >= pd.Timestamp(start).date()) & (ee.index.date <= pd.Timestamp(end).date())]
            tp = et[et.exit_date.between(start, end)] if len(et) else et
            gross = float(tp.gross_pnl_sek.sum()) if len(tp) else 0.0
            costs = float(tp.total_cost_sek.sum()) if len(tp) else 0.0
            net = float(tp.pnl_sek.sum()) if len(tp) else 0.0
            loss = -float(tp.loc[tp.pnl_sek < 0, "pnl_sek"].sum()) if len(tp) else 0.0
            wins = float(tp.loc[tp.pnl_sek > 0, "pnl_sek"].sum()) if len(tp) else 0.0
            expanded_rows.append({
                "universe_size": len(research_data), "rank_cutoff": rank_cutoff,
                "market_filter": regime_name, "exit_lookback": exit_lookback,
                "period": period, "closed_trades": len(tp),
                "equity_return_pct": round((ep.iloc[-1] / ep.iloc[0] - 1) * 100, 2) if len(ep)>1 else None,
                "gross_pnl_sek": round(gross, 2), "costs_sek": round(costs, 2),
                "net_pnl_sek": round(net, 2), "profit_factor": round(wins/loss, 2) if loss else None,
                "win_rate_pct": round(float((tp.pnl_sek > 0).mean())*100, 2) if len(tp) else None,
                "expectancy_sek": round(float(tp.pnl_sek.mean()), 2) if len(tp) else None,
                "max_drawdown_pct": engine.curve_stats(ep).get("max_drawdown_pct"),
                "positions_open_at_end": eo
            })
    expanded_experiments = pd.DataFrame(expanded_rows)
    expanded_experiments.to_csv(OUT / "expanded_universe_experiments.csv", index=False)
    # Rolling walk-forward selection: choose only from the preceding three years,
    # then evaluate the selected configuration on the next year. Research only.
    wf_regimes = {
        "OMXSPI_SMA200": swe_market_series,
        "SWE_BREADTH_50": swe_breadth >= 0.50,
        "NO_FILTER": pd.Series(True, index=market_series.index),
    }
    wf_configs = [
        {"name": "rank70_omxspi_low20", "rank": 0.70, "regime": "OMXSPI_SMA200",
         "stop_atr": 3.0, "exit_lookback": 20, "max_hold": 60},
        {"name": "rank80_omxspi_low50", "rank": 0.80, "regime": "OMXSPI_SMA200",
         "stop_atr": 3.0, "exit_lookback": 50, "max_hold": 60},
        {"name": "rank90_omxspi_low100", "rank": 0.90, "regime": "OMXSPI_SMA200",
         "stop_atr": 3.0, "exit_lookback": 100, "max_hold": 60},
        {"name": "rank85_breadth_low100", "rank": 0.85, "regime": "SWE_BREADTH_50",
         "stop_atr": 3.0, "exit_lookback": 100, "max_hold": 90},
        {"name": "rank90_breadth_stop4_low100", "rank": 0.90, "regime": "SWE_BREADTH_50",
         "stop_atr": 4.0, "exit_lookback": 100, "max_hold": 60},
        {"name": "rank95_breadth_low100", "rank": 0.95, "regime": "SWE_BREADTH_50",
         "stop_atr": 3.0, "exit_lookback": 100, "max_hold": 60},
        {"name": "rank85_no_filter_low50", "rank": 0.85, "regime": "NO_FILTER",
         "stop_atr": 3.0, "exit_lookback": 50, "max_hold": 60},
    ]
    wf_signal_sets = {}
    for config in wf_configs:
        wf_signal_sets[config["name"]] = {
            ticker: add_signals(frame, wf_regimes[config["regime"]],
                strategy="momentum_12_1", relative_rank=swe_rank[ticker],
                rank_threshold=config["rank"])
            for ticker, frame in swe_data.items()
        }
    wf_folds, wf_summary = walkforward.run_walk_forward(
        wf_signal_sets, wf_configs, swe_currencies, fx,
        benchmark=swe_benchmark.Close if swe_benchmark is not None else None,
        train_years=3, test_years=1, warmup=COMMON_WARMUP_SESSIONS,
        selection_cost=1.5, test_costs=(1.5, 2.0), min_trades=15,
    )
    wf_folds.to_csv(OUT / "walk_forward_folds.csv", index=False)
    wf_summary.to_csv(OUT / "walk_forward_summary.csv", index=False)

    # Active paper scanner: short-horizon pullback swing candidate.
    # Fixed specification from the predeclared short-swing cost-stress matrix.
    active_stop_atr, active_target_r = 3.0, 2.0
    active_exit_lookback, active_max_hold = 20, 15
    active_cost_multiplier = 1.5
    active_latest_date = max(frame.index[-1] for frame in swe_data.values())
    active_market_series = pd.Series(True, index=market_series.index)
    active_scored = {
        ticker: add_signals(frame, active_market_series, min_score=70, strategy="pullback")
        for ticker, frame in swe_data.items()
    }
    active_rows, active_plans = [], []
    for ticker, frame in active_scored.items():
        z = frame.iloc[-1]
        stale = frame.index[-1] < active_latest_date or (today - frame.index[-1].date()).days > 4
        actionable = bool(z.signal) and not stale and z.atr > 0
        active_rows.append({
            "ticker": ticker, "date": frame.index[-1].date().isoformat(),
            "close": round(float(z.close), 3), "score": int(z.score),
            "rsi14": round(float(z.rsi), 2),
            "rs20_pct": round(float(z.rs20) * 100, 2),
            "rs60_pct": round(float(z.rs60) * 100, 2),
            "pullback_rsi_ok": bool(z.pullback_rsi_ok),
            "pullback_volume_ok": bool(z.pullback_volume_ok),
            "above_ema200": bool(z.close > z.ema200),
            "ema50_above_ema200": bool(z.ema50 > z.ema200),
            "ema50_rising": bool(z.ema_rising),
            "market_filter": "none", "setup": bool(z.setup), "signal": actionable,
        })
        if actionable:
            plan = build_swing_plan(ticker, swe_meta.get(ticker, {"name": ticker, "currency": "SEK"}),
                frame, 1.0, stop_atr=active_stop_atr, target_r=active_target_r,
                exit_lookback=active_exit_lookback, max_hold=active_max_hold,
                cost_multiplier=active_cost_multiplier)
            active_plans.append(apply_earnings_rule(plan, fetch_earnings_dates(ticker), today))
    active_plans.sort(key=lambda p: (-p["score"], p["ticker"]))
    active_trades, active_equity, active_skipped, active_open = simulate_research(
        active_scored, swe_currencies, fx, stop_atr=active_stop_atr,
        target_r=active_target_r, max_hold=active_max_hold, ema20_exit=False,
        donchian_exit=True, donchian_exit_lookback=active_exit_lookback,
        cost_multiplier=active_cost_multiplier)
    if len(active_equity):
        active_equity = active_equity.iloc[COMMON_WARMUP_SESSIONS:]
    active_periods = engine.period_table(active_equity, active_trades,
        swe_benchmark.Close if swe_benchmark is not None else None)
    rows, plans = active_rows, active_plans
    trades, equity, skipped, still_open, periods = (
        active_trades, active_equity, active_skipped, active_open, active_periods)
    latest_date = active_latest_date
    market_ok = True
    experiments = pd.DataFrame(experiment_rows)
    experiments.to_csv(OUT / "entry_exit_experiments.csv", index=False)
    gross_trade_pnl = float(trades.gross_pnl_sek.sum()) if len(trades) else 0.0
    estimated_costs = float(trades.total_cost_sek.sum()) if len(trades) else 0.0
    net_trade_pnl = float(trades.pnl_sek.sum()) if len(trades) else 0.0

    sig = build_signal_table(rows)
    sig.to_csv(OUT / "signals.csv", index=False)
    pd.DataFrame(plans, columns=None if plans else ["ticker", "decision"]).to_csv(
        OUT / "next_session_plan.csv", index=False)
    trades.to_csv(OUT / "trades.csv", index=False)
    equity.rename("equity_sek").to_csv(OUT / "equity.csv", index_label="date")
    periods.to_csv(OUT / "metrics.csv", index=False)
    if len(trades):
        for name, key in [("by_year", trades.exit_date.str[:4]), ("by_ticker", trades.ticker)]:
            trades.groupby(key).pnl_sek.agg(["count", "sum", "mean"]).round(2).to_csv(OUT / f"{name}.csv")

    lines = ["# QST-01 — next-session swing-trading report", "",
        "Generated: " + pd.Timestamp.now(tz="Europe/Stockholm").isoformat(),
        f"Data through: {latest_date.date()}",
        "Strategy: Swedish pullback swing; maximum 15 trading sessions; no broad-market filter.",
        "", "## Next-session trade plans"]
    if not plans:
        lines.append("**WAIT.** No actionable short-swing pullback signals.")
    for p in plans:
        lines += ["", f"### {p['company']} ({p['ticker']}, {p['exchange']}, {p['currency']})",
            f"**{p['decision']}** | score {p['score']} | {p['reasons']}",
            f"- Previous close {p['previous_close']}; enter {p['entry_range_low']} to {p['entry_range_high']}. "
            f"**Open above {p['max_entry_price']}: SKIP, do not chase.**",
            f"- Initial stop = fill - {p['stop_distance']}; target {p['target_if_filled_at_close']} at signal-close reference; {p['exit_rule']}.",
            f"- Size: {p['shares']} shares, about {p['position_sek_at_max_entry']} SEK; planned max loss "
            f"{p['planned_max_loss_sek']} SEK (a gap through the stop can lose more).",
            f"- Support: EMA20 {p['support_ema20']}, 20-day low {p['support_low20']}. 52-week high {p['resistance_high252']}.",
            f"- Invalid if: {p['invalid_if']}.",
            f"- Events: {p['upcoming_events']}."]
    lines += ["", "## Portfolio and risk",
        f"Sizes assume no open positions. Limits: {engine.MAX_POSITIONS} positions, "
        f"{engine.MAX_POSITION_FRACTION:.0%} each, {engine.MAX_EXPOSURE:.0%} total, "
        f"{engine.RISK_FRACTION:.1%} risk per trade, no leverage.",
        "", "## Simulated backtest (not real performance)",
        "```", periods.to_string(index=False), "```",
        f"Signals skipped: {skipped}. Positions open at end: {still_open}.",
        "", "## Trade P&L and cost attribution",
        f"- Gross realized trade P&L: {gross_trade_pnl:.2f} SEK",
        f"- Estimated round-trip costs: {estimated_costs:.2f} SEK",
        f"- Net realized trade P&L: {net_trade_pnl:.2f} SEK",
        "- Cost model: Avanza Mini-style commission (0.25%, minimum one local currency unit), 0.25% automatic FX spread per side for non-SEK trades, plus assumed 0.10% slippage per side.",
        "", "## Entry/exit research experiments",
        "The active paper scanner uses a Swedish short-horizon pullback setup: 3 ATR initial stop, 2R target, prior 20-session low exit and a hard 15-session maximum hold. Long-horizon 12-1 momentum remains research-only.",
        "```", experiments.to_string(index=False), "```",
        "The active Swedish paper strategy is compared with OMXSGI gross total return where available; this reinvests dividends. All results remain historical simulations, not live performance.",
        "", "## Expanded-universe research",
        f"European research universe: {len(research_data)} instruments; Swedish universe: {len(swe_data)} instruments. The short-horizon pullback swing model is the active paper scanner; no broker orders are sent.",
        "", f"### Sweden-only research — all chronological periods ({swe_benchmark_label})",
        "```", swe_experiments.to_string(index=False), "```",
        "", "### European research — all chronological periods",
        "```", expanded_experiments.to_string(index=False), "```",
        "", "### Swedish candidate transaction-cost stress — full and test periods",
        "```", pd.DataFrame(candidate_rows)[pd.DataFrame(candidate_rows).period.isin(["full", "test_20"])].to_string(index=False), "```",
        "", "### Swedish 100-session exit / 120-session hold cost stress — full and test periods",
        "```", pd.DataFrame(longhold_rows)[pd.DataFrame(longhold_rows).period.isin(["full", "test_20"])].to_string(index=False), "```",
        "", "### Swedish long-trend exit extensions — position-trading research only",
        "```", longtrend_stress.to_string(index=False), "```",
        "", "### Swedish short-horizon pullback risk-budget sensitivity — 0.5%–1.5% per trade",
        "```", pd.DataFrame(risk_sensitivity_rows).to_string(index=False), "```",
        "", "### Swedish pullback entry variants — fixed 15-session exit, 1.0x–2.5x costs",
        "```", pullback_variant_matrix.to_string(index=False), "```",
        "", "### Swedish short-horizon pullback swing candidates — 1.0x–2.5x cost stress",
        "```", short_swing_cost_stress.to_string(index=False), "```",
        "", "### Swedish higher-consistency momentum candidates — 1.0x–2.5x cost stress",
        "```", consistency_stress.to_string(index=False), "```",
        "", "### Swedish rank-70% OMXSPI momentum candidate — cost stress across all periods",
        "```", rank70_cost_stress.to_string(index=False), "```",
        "", "### Swedish top-5% breadth candidate — cost stress across all periods",
        "```", pd.DataFrame(robust_cost_rows).to_string(index=False), "```",
        "", "### Swedish pullback RS60 quality filter grid — train-selected, validation/test reported separately",
        "```", quality_matrix.to_string(index=False), "```",
        "", "### RS60 quality candidates — training-only selection, cost stress",
        "```", pd.DataFrame(stress_rows).to_string(index=False), "```",
        "", "### Swedish short-horizon swing grid — 1.5x costs, all periods",
        "```", swing_experiments.to_string(index=False), "```",
        "", "### Swedish pullback EMA20 / fixed-target exit grid — 1.5x costs, all periods",
        "```", pullback_ema_experiments.to_string(index=False), "```",
        "", "### Swedish pullback Donchian swing grid — 1.5x costs, all periods",
        "```", pullback_donchian_experiments.to_string(index=False), "```",
        "", "### Rolling walk-forward selection — 3-year train, 1-year OOS; 1.5x and 2.0x costs",
        "Selection gate: at least 15 training trades, PF > 1.05, positive return and max drawdown no worse than -15%; otherwise cash.",
        "```", wf_summary.to_string(index=False), "```",
        "Fold-level selections and test results: walk_forward_folds.csv.",
        "", f"Benchmark: {swe_benchmark_label}. OMXSGI reinvests dividends; OMXSPI fallback is price-only. Strategy stock prices are dividend-adjusted. Additional Swedish robustness grid: sweden_robustness_matrix.csv. No parameter is auto-selected.",
        "", "CSV detail files: expanded_universe_experiments.csv and sweden_universe_experiments.csv.",
        "", "## Data-quality warnings"] + ([f"- {w}" for w in warnings] or ["- None detected."])
    lines += ["", "## Limitations",
        "- Today's large caps only: survivorship bias.",
        "- Costs use Avanza Mini-style fee assumptions and assumed slippage; verify current market-specific fees and actual fills.",
        "- The historical test slice has now been inspected repeatedly during research; it is no longer a pristine holdout. Use future paper-trading data as the next untouched validation set.",
        "- Earnings dates come from Yahoo and are not applied in the backtest; no exchange-holiday calendar. A plan expires after the next session. All open positions are forced out after at most 15 trading sessions.",
        "- Research and paper trading only."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
