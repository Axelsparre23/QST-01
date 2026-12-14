from pathlib import Path
import math
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
CAPITAL, RISK_FRACTION, MAX_POSITIONS, MAX_HOLD = 10000.0, 0.005, 5, 15

def indicators(frame):
    c, h, l, v = frame.Close, frame.High, frame.Low, frame.Volume
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1/14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    prev = c.shift(1)
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    return pd.DataFrame({
        "open":frame.Open, "high":h, "low":l, "close":c, "volume":v,
        "ema20":c.ewm(span=20, adjust=False).mean(),
        "ema50":c.ewm(span=50, adjust=False).mean(),
        "ema200":c.ewm(span=200, adjust=False).mean(),
        "rsi":rsi, "atr":tr.rolling(14).mean(),
        "rs60":c/c.shift(60)-1, "volavg":v.rolling(20).mean()
    })

def main():
    universe = pd.read_csv(ROOT/"universe.csv")
    tickers = universe.ticker.tolist()
    raw = yf.download(tickers+["^STOXX50E"], period="10y", auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    data = {}
    for ticker in tickers+["^STOXX50E"]:
        try:
            f = raw[ticker].dropna(subset=["Close"]) if isinstance(raw.columns, pd.MultiIndex) else raw.dropna(subset=["Close"])
            if len(f) >= 220:
                data[ticker] = indicators(f[["Open","High","Low","Close","Volume"]].dropna())
        except Exception as exc:
            print("Skip", ticker, str(exc))
    benchmark = data.pop("^STOXX50E", None)
    if benchmark is None:
        raise RuntimeError("STOXX 50 benchmark data unavailable; market filter cannot be evaluated.")
    market_ok = bool(benchmark.close.iloc[-1] > benchmark.close.rolling(200).mean().iloc[-1])
    signals, trades = [], []
    for ticker, d in data.items():
        d = d.copy()
        d["score"] = ((d.close>d.ema50)*20 + (d.ema50>d.ema200)*20 +
                      (d.ema50>d.ema50.shift(20))*15 + (d.rs60>0)*20 +
                      d.rsi.between(40,55)*15 + (d.volume<d.volavg)*10)
        d["signal"] = (d.score>=75) & market_ok & (d.close>d.high.shift(1))
        z=d.iloc[-1]
        signals.append({"ticker":ticker,"date":d.index[-1].date().isoformat(),
            "close":round(float(z.close),3),"score":int(z.score),
            "rsi14":round(float(z.rsi),2) if pd.notna(z.rsi) else None,
            "rs60_pct":round(float(z.rs60)*100,2) if pd.notna(z.rs60) else None,
            "signal":bool(z.signal),"market_filter":market_ok})
        active=None
        for i in range(200,len(d)-1):
            row=d.iloc[i]
            if active is None and bool(d.signal.iloc[i]):
                entry=float(d.open.iloc[i+1]); atr=float(row.atr)
                if not math.isfinite(atr) or atr<=0: continue
                risk=2*atr
                qty=min(CAPITAL*RISK_FRACTION/risk,CAPITAL/MAX_POSITIONS/entry)
                active={"entry":entry,"risk":risk,"qty":qty,"stop":entry-risk,
                        "target":entry+2*risk,"date":d.index[i+1]}
            elif active:
                reason, price = None, None
                if float(row.low)<=active["stop"]: reason,price="stop",active["stop"]
                elif float(row.high)>=active["target"]: reason,price="target",active["target"]
                elif float(row.close)<float(row.ema20): reason,price="ema20",float(row.close)
                elif (d.index[i]-active["date"]).days>=MAX_HOLD: reason,price="time",float(row.close)
                if reason:
                    pnl=(price-active["entry"])*active["qty"]
                    trades.append({"ticker":ticker,"entry_date":active["date"].date().isoformat(),
                        "exit_date":d.index[i].date().isoformat(),"entry":round(active["entry"],4),
                        "exit":round(price,4),"quantity":round(active["qty"],4),
                        "pnl":round(pnl,2),"r_multiple":round(pnl/(active["risk"]*active["qty"]),3),
                        "exit_reason":reason})
                    active=None
    sig=pd.DataFrame(signals).sort_values(["signal","score"],ascending=[False,False])
    tr=pd.DataFrame(trades)
    sig.to_csv(OUT/"signals.csv",index=False)
    tr.to_csv(OUT/"trades.csv",index=False)
    wins=tr.loc[tr.pnl>0,"pnl"].sum() if len(tr) else 0
    losses=abs(tr.loc[tr.pnl<0,"pnl"].sum()) if len(tr) else 0
    winrate=float((tr.pnl>0).mean()*100) if len(tr) else 0
    pf=wins/losses if losses else (float("inf") if wins else 0)
    net=float(tr.pnl.sum()) if len(tr) else 0
    pd.DataFrame([{"capital_sek":CAPITAL,"instruments_downloaded":len(data),
        "market_filter_above_sma200":market_ok,"closed_trades":len(tr),
        "win_rate_pct":round(winrate,2),"profit_factor":round(pf,3) if math.isfinite(pf) else "inf",
        "net_simulated_pnl_sek":round(net,2)}]).to_csv(OUT/"metrics.csv",index=False)
    candidates=sig[sig.signal]
    lines=["# QST-01 daily research report","",
        "Generated: "+pd.Timestamp.now(tz="Europe/Stockholm").isoformat(),
        "Simulated capital: 10,000 SEK",
        "STOXX 50 above SMA200: "+str(market_ok),"","## Latest candidates"]
    if candidates.empty: lines.append("No qualifying signals today.")
    else:
        lines += ["| Ticker | Close | Score | RSI | RS60 |","|---|---:|---:|---:|---:|"]
        for r in candidates.itertuples():
            lines.append("| {} | {} | {} | {} | {}% |".format(r.ticker,r.close,r.score,r.rsi14,r.rs60_pct))
    lines += ["","## Historical simulation","Closed trades: {}".format(len(tr)),
        "Win rate: {:.2f}%".format(winrate),
        "Profit factor: {:.3f}".format(pf) if math.isfinite(pf) else "Profit factor: infinite",
        "Net simulated P/L: {:.2f} SEK".format(net),"","## Limitations",
        "- Current constituents create survivorship bias; this is not point-in-time universe data.",
        "- Daily bars cannot resolve intraday stop/target order; stop-first is assumed.",
        "- Simplified sizing does not fully model concurrent exposure, FX, fees, taxes or slippage.",
        "- Yahoo Finance history and ticker availability can vary.",
        "- Exploratory paper simulation only; results do not establish future profitability."]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print("\n".join(lines))

if __name__=="__main__":
    main()
