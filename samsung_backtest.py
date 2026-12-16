"""Single-stock QST-01 backtest for Samsung Electronics (005930.KS).\n\nThis dedicated workflow is independent of the Swedish multi-stock scanner.

Uses the active short-swing entry/exit rules, one ticker only, whole shares,
SEK accounting, KRW transaction costs and USD-denominated starting-capital
scenarios. Research only; no broker orders.
"""
from pathlib import Path
import math
import time

import numpy as np
import pandas as pd
import yfinance as yf

import engine
import qst01

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
TICKER = "005930.KS"
STARTING_USD = (10, 100, 500, 1_000, 10_000)
COST_MULTIPLIER = 1.5
STOP_ATR = 3.0
TARGET_R = 2.0
MAX_HOLD = 15
EXIT_LOOKBACK = 20


def download_series(symbol, period="10y"):
    last_error = None
    for attempt in range(3):
        try:
            frame = yf.download(
                symbol, period=period, auto_adjust=True,
                progress=False, threads=False, timeout=30
            )
            if frame is None or frame.empty:
                raise RuntimeError(f"No data returned for {symbol}")
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            if "Close" not in frame:
                raise RuntimeError(f"Close column missing for {symbol}")
            series = pd.to_numeric(frame["Close"], errors="coerce").dropna()
            series.index = pd.to_datetime(series.index).tz_localize(None)
            return series.sort_index()
        except Exception as exc:
            last_error = exc
            print(f"{symbol} download attempt {attempt + 1}/3 failed: {exc}")
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not download {symbol}: {last_error}")


def download_ohlcv():
    last_error = None
    for attempt in range(3):
        try:
            frame = yf.download(
                TICKER, period="10y", auto_adjust=True,
                progress=False, threads=False, timeout=30
            )
            if frame is None or frame.empty:
                raise RuntimeError("Samsung price history is empty")
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
            frame.index = pd.to_datetime(frame.index).tz_localize(None)
            if len(frame) < 500:
                raise RuntimeError(f"Only {len(frame)} daily bars; need at least 500")
            return frame.loc[:, ["Open", "High", "Low", "Close", "Volume"]].sort_index()
        except Exception as exc:
            last_error = exc
            print(f"Samsung download attempt {attempt + 1}/3 failed: {exc}")
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not download Samsung history: {last_error}")


def main():
    prices = download_ohlcv()
    usdsek = download_series("SEK=X")
    usdkrw = download_series("KRW=X")

    # Yahoo currency tickers are quoted as local currency units per USD.
    fx = (usdsek / usdkrw).replace([np.inf, -np.inf], np.nan).dropna()
    fx.name = "SEK_per_KRW"
    usdsek.name = "SEK_per_USD"

    data = qst01.indicators(prices)
    # Single-stock trend/pullback conditions; no cross-sectional ranking and
    # no Swedish/European market filter. This isolates Samsung-specific price action.
    always_on = pd.Series(True, index=data.index, dtype=bool)
    signals = qst01.add_signals(
        data, always_on, min_score=70, strategy="pullback",
        pullback_variant="strict"
    )
    signals = signals.replace([np.inf, -np.inf], np.nan)
    signals["signal"] = signals["signal"].fillna(False).astype(bool)

    # Align both FX series and the stock's trading calendar; only use dates
    # with a valid KRW->SEK and USD->SEK conversion.
    dates = signals.index
    fx = fx.reindex(fx.index.union(dates)).sort_index().ffill().reindex(dates)
    usdsek = usdsek.reindex(usdsek.index.union(dates)).sort_index().ffill().reindex(dates)
    valid = fx.notna() & usdsek.notna()
    signals = signals.loc[valid]
    fx = fx.loc[valid]
    usdsek = usdsek.loc[valid]
    if len(signals) < 500:
        raise RuntimeError("Insufficient aligned Samsung and FX history")

    currencies = {TICKER: "KRW"}
    fx_map = {"KRW": fx}
    base_capital = engine.CAPITAL
    all_metrics = []
    selected_trades = None
    selected_equity = None
    try:
        for start_usd in STARTING_USD:
            initial_date = signals.index[0]
            initial_usdsek = float(usdsek.loc[initial_date])
            start_sek = float(start_usd) * initial_usdsek
            engine.CAPITAL = start_sek

            trades, equity_sek, skipped, open_positions = engine.simulate(
                {TICKER: signals},
                currencies,
                fx_map,
                stop_atr=STOP_ATR,
                target_r=TARGET_R,
                max_hold=MAX_HOLD,
                ema20_exit=False,
                donchian_exit=True,
                donchian_exit_lookback=EXIT_LOOKBACK,
                cost_multiplier=COST_MULTIPLIER,
            )
            usd_rates = usdsek.reindex(usdsek.index.union(equity_sek.index)).sort_index().ffill()
            equity_usd = equity_sek / usd_rates.reindex(equity_sek.index)
            equity_usd = equity_usd.dropna()
            stats = engine.curve_stats(equity_usd) if len(equity_usd) > 1 else {}
            trade_frame = trades.copy()
            if len(trade_frame):
                exit_dates = pd.to_datetime(trade_frame["exit_date"])
                exit_rates = usdsek.reindex(usdsek.index.union(exit_dates)).sort_index().ffill()
                trade_frame["pnl_usd"] = [
                    float(row.pnl_sek) / float(exit_rates.loc[date])
                    for row, date in zip(trade_frame.itertuples(), exit_dates)
                ]
                winners = float(trade_frame.loc[trade_frame.pnl_usd > 0, "pnl_usd"].sum())
                losers = -float(trade_frame.loc[trade_frame.pnl_usd < 0, "pnl_usd"].sum())
                pf = winners / losers if losers > 0 else (math.inf if winners > 0 else None)
                win_rate = float((trade_frame.pnl_usd > 0).mean() * 100)
                expectancy = float(trade_frame.pnl_usd.mean())
            else:
                pf, win_rate, expectancy = None, None, None

            ending_usd = float(equity_usd.iloc[-1]) if len(equity_usd) else float(start_usd)
            result = {
                "ticker": TICKER,
                "company": "Samsung Electronics Co., Ltd. ordinary shares",
                "starting_capital_usd": start_usd,
                "ending_value_usd": round(ending_usd, 2),
                "net_profit_usd": round(ending_usd - start_usd, 2),
                "return_pct": round((ending_usd / start_usd - 1) * 100, 2),
                "buy_hold_return_pct": round(
                    (float(benchmark_usd.iloc[-1]) / float(benchmark_usd.iloc[0]) - 1) * 100, 2
                ) if len(benchmark_usd) > 1 else None,
                "excess_vs_buy_hold_pct": round(
                    (ending_usd / start_usd - 1) * 100 -
                    (float(benchmark_usd.iloc[-1]) / float(benchmark_usd.iloc[0]) - 1) * 100, 2
                ) if len(benchmark_usd) > 1 else None,
                "trades": int(len(trades)),
                "win_rate_pct": round(win_rate, 2) if win_rate is not None else None,
                "profit_factor": round(pf, 3) if pf is not None and math.isfinite(pf) else None,
                "expectancy_usd": round(expectancy, 3) if expectancy is not None else None,
                "max_drawdown_pct": stats.get("max_drawdown_pct"),
                "sharpe_rf0": stats.get("sharpe_rf0"),
                "skipped_gap": skipped.get("gap", 0),
                "skipped_size": skipped.get("size", 0),
                "skipped_slots": skipped.get("slots", 0),
                "open_positions_at_end": int(open_positions),
                "cost_multiplier": COST_MULTIPLIER,
                "assumed_commission_per_side_pct": engine.COMMISSION * 100,
                "assumed_minimum_fee_krw": engine.MIN_FEE_LOCAL,
                "assumed_slippage_per_side_pct": engine.SLIPPAGE * 100,
                "assumed_fx_fee_per_side_pct": engine.FX_FEE * 100,
            }
            all_metrics.append(result)
            if start_usd == 10_000:
                selected_trades = trade_frame
                selected_equity = equity_usd.rename("equity_usd")
    finally:
        engine.CAPITAL = base_capital

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(OUT / "samsung_capital_scenarios.csv", index=False)
    if selected_trades is not None:
        selected_trades.to_csv(OUT / "samsung_trades_10000_usd.csv", index=False)
    if selected_equity is not None:
        selected_equity.to_csv(OUT / "samsung_equity_10000_usd.csv", index_label="date")

    buy_hold = prices["Close"] / prices["Close"].iloc[0]
    benchmark = pd.DataFrame({
        "date": prices.index,
        "buy_hold_index": buy_hold.values,
    })
    benchmark.to_csv(OUT / "samsung_buy_hold.csv", index=False)

    start_date = signals.index[0].date().isoformat()
    end_date = signals.index[-1].date().isoformat()
    lines = [
        "# QST-01 Samsung Electronics single-stock backtest",
        "",
        f"- Instrument: Samsung Electronics ordinary shares ({TICKER}, KRX)",
        f"- Data window: {start_date} to {end_date}",
        f"- Daily bars: {len(signals)}",
        "- Entry: QST-01 strict pullback-continuation rules, score >= 70",
        "- Filters: EMA20 > EMA50 > EMA200, rising EMA50, positive 20/60-session momentum, RSI 40-55, close above prior session high, below-average volume",
        f"- Exit: {STOP_ATR} ATR initial stop, {TARGET_R}R target, prior {EXIT_LOOKBACK}-session low exit, maximum {MAX_HOLD} sessions",
        "- Market filter: none; single-stock test",
        "- Execution: next available Samsung session open; whole shares; shared cash",
        f"- Costs: {COST_MULTIPLIER}x model; commission {engine.COMMISSION*100:.2f}%/side (minimum {engine.MIN_FEE_LOCAL:g} KRW), slippage {engine.SLIPPAGE*100:.2f}%/side, FX {engine.FX_FEE*100:.2f}%/side",
        "- Currency accounting: KRW trade prices, SEK internal portfolio accounting, USD result conversion",
        "- Not modelled: Korean securities transaction tax, broker-specific custody/market charges, exact broker FX execution, taxes",
        "- Adjusted Yahoo Finance prices; dividend-adjusted price history. Data source may be revised.",
        "",
        "## Starting capital scenarios",
        "",
        "```csv",\n        metrics.to_csv(index=False).rstrip(),\n        "```",
        "",
        "## Interpretation",
        "",
        "This is a historical simulation, not a forecast. A zero-trade result at small capital means the whole-share and risk constraints prevented entries; it does not mean the signal had zero return. Compare strategy return with Samsung buy-and-hold before drawing conclusions. The single-stock history is not an independent out-of-sample guarantee.",
    ]
    (OUT / "samsung_backtest_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(metrics.to_string(index=False))
    print(f"Samsung backtest complete: {start_date} to {end_date}")


if __name__ == "__main__":
    main()
