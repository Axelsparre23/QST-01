"""No-key Yahoo Finance history coverage audit.

This measures availability for the supplied ticker list only. It does NOT create
a point-in-time universe or recover omitted/delisted securities.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
DEFAULT_UNIVERSE = ROOT / "universe_research.csv"
DEFAULT_OUTPUT = ROOT / "output" / "free_data_coverage_audit.csv"


def normalize_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output and retain valid dated OHLC rows."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not set(required).issubset(out.columns):
        return pd.DataFrame(columns=required)
    out = out.loc[:, required].copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out.loc[~out.index.isna()]
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    # Remove invalid rows before deduplication: otherwise a later duplicate
    # with missing OHLC can overwrite an earlier valid observation.
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def summarize_history(ticker: str, currency: str, name: str,
                      history: pd.DataFrame, requested_period: str) -> dict:
    frame = normalize_history(history)
    if frame.empty:
        return {
            "ticker": ticker, "currency": currency, "name": name,
            "status": "NO_DATA", "requested_period": requested_period,
            "first_date": "", "last_date": "", "observations": 0,
            "calendar_years": 0.0, "duplicate_dates_removed": 0,
            "missing_ohlc_rows_removed": 0,
        }
    span_days = (frame.index.max() - frame.index.min()).days
    return {
        "ticker": ticker, "currency": currency, "name": name,
        "status": "OK", "requested_period": requested_period,
        "first_date": frame.index.min().date().isoformat(),
        "last_date": frame.index.max().date().isoformat(),
        "observations": int(len(frame)),
        "calendar_years": round(span_days / 365.25, 2),
        "duplicate_dates_removed": int(history.index.duplicated().sum()) if history is not None else 0,
        "missing_ohlc_rows_removed": int(len(history) - len(frame)) if history is not None else 0,
    }


def run_audit(universe: pd.DataFrame, period: str = "max",
              pause_seconds: float = 0.25, downloader=None) -> pd.DataFrame:
    """Download each listed ticker independently; injectable downloader enables tests."""
    required = {"ticker", "currency", "name"}
    if not required.issubset(universe.columns):
        raise ValueError(f"Universe must contain columns: {sorted(required)}")
    download = downloader or (lambda symbol: yf.download(
        symbol, period=period, auto_adjust=True, progress=False,
        threads=False, timeout=30,
    ))
    rows = []
    for row in universe.itertuples(index=False):
        try:
            history = download(row.ticker)
            rows.append(summarize_history(
                row.ticker, row.currency, row.name, history, period
            ))
        except Exception as exc:
            rows.append({
                "ticker": row.ticker, "currency": row.currency, "name": row.name,
                "status": "ERROR", "requested_period": period,
                "first_date": "", "last_date": "", "observations": 0,
                "calendar_years": 0.0, "duplicate_dates_removed": 0,
                "missing_ohlc_rows_removed": 0, "error": str(exc)[:300],
            })
        if pause_seconds:
            time.sleep(pause_seconds)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    parser.add_argument("--period", default="max")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pause", type=float, default=0.25)
    args = parser.parse_args()

    universe = pd.read_csv(args.universe).drop_duplicates("ticker")
    result = run_audit(universe, period=args.period, pause_seconds=args.pause)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    ok = int((result["status"] == "OK").sum())
    print(f"Coverage audit: {ok}/{len(result)} tickers returned usable history")
    print(f"Saved: {args.output}")
    print("LIMITATION: current supplied ticker list only; not survivorship-bias-free.")


if __name__ == "__main__":
    main()
