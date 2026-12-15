"""IID bootstrap stress test for 1,000-trade sequences.

This does NOT create additional historical observations. It resamples the
observed net trade outcomes with replacement to estimate scenario dispersion.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {
    "gross_pnl_sek", "total_cost_sek", "initial_risk_sek",
    "initial_risk_pct_equity",
}


def run_monte_carlo(
    trades: pd.DataFrame,
    *,
    paths: int = 10_000,
    trades_per_path: int = 1_000,
    seed: int = 20_261_215,
    cost_multipliers: tuple[float, ...] = (1.5, 2.0, 2.5),
    observed_cost_multiplier: float = 1.5,
    starting_equity: float = 10_000.0,
) -> pd.DataFrame:
    """Bootstrap observed trades IID, compounding each trade's realized risk.

    Per-trade risk fraction is taken from the historical ledger. Costs are
    restated from the observed cost multiplier to each stress multiplier.
    Simulated paths assume independent draws and sequential trade realization;
    they do not model overlapping positions, regime clustering or capacity.
    """
    missing = REQUIRED - set(trades.columns)
    if missing:
        raise ValueError(f"trade ledger missing columns: {sorted(missing)}")
    if trades.empty:
        raise ValueError("trade ledger is empty")
    if paths < 1 or trades_per_path < 1 or starting_equity <= 0:
        raise ValueError("paths, trades_per_path and starting_equity must be positive")
    if observed_cost_multiplier <= 0 or any(x <= 0 for x in cost_multipliers):
        raise ValueError("cost multipliers must be positive")

    gross = pd.to_numeric(trades["gross_pnl_sek"], errors="coerce").to_numpy(float)
    costs = pd.to_numeric(trades["total_cost_sek"], errors="coerce").to_numpy(float)
    risk = pd.to_numeric(trades["initial_risk_sek"], errors="coerce").to_numpy(float)
    risk_pct = pd.to_numeric(trades["initial_risk_pct_equity"], errors="coerce").to_numpy(float) / 100.0
    if not (np.isfinite(gross).all() and np.isfinite(costs).all()
            and np.isfinite(risk).all() and np.isfinite(risk_pct).all()):
        raise ValueError("trade ledger contains non-finite numeric values")
    if (risk <= 0).any() or (risk_pct <= 0).any() or (costs < 0).any():
        raise ValueError("risk must be positive and costs non-negative")

    rng = np.random.default_rng(seed)
    sampled_indices = rng.integers(0, len(trades), size=(paths, trades_per_path))
    rows = []
    for multiplier in cost_multipliers:
        stressed_pnl = gross - costs * (multiplier / observed_cost_multiplier)
        net_r = stressed_pnl / risk
        sampled_r = net_r[sampled_indices]
        sampled_risk_pct = risk_pct[sampled_indices]
        factors = 1.0 + sampled_r * sampled_risk_pct
        # A loss exceeding all equity is treated as account failure.
        bankrupt = (factors <= 0).any(axis=1)
        log_factors = np.log(np.maximum(factors, 1e-12))
        cumulative_log_equity = np.cumsum(log_factors, axis=1)
        final_equity = starting_equity * np.exp(
            np.clip(cumulative_log_equity[:, -1], -700, 700)
        )
        final_equity[bankrupt] = 0.0
        with_start = np.concatenate(
            [np.zeros((paths, 1)), cumulative_log_equity], axis=1
        )
        peaks = np.maximum.accumulate(with_start, axis=1)[:, 1:]
        drawdowns = np.exp(np.clip(cumulative_log_equity - peaks, -700, 0)) - 1.0
        max_drawdown = drawdowns.min(axis=1)
        rows.append({
            "cost_multiplier": multiplier,
            "historical_trades_resampled": len(trades),
            "trades_per_path": trades_per_path,
            "simulation_paths": paths,
            "mean_net_r_per_trade": float(net_r.mean()),
            "probability_profitable_pct": float((final_equity > starting_equity).mean() * 100),
            "median_final_equity_sek": float(np.median(final_equity)),
            "p05_final_equity_sek": float(np.percentile(final_equity, 5)),
            "p95_final_equity_sek": float(np.percentile(final_equity, 95)),
            "median_return_pct": float((np.median(final_equity) / starting_equity - 1) * 100),
            "p05_return_pct": float((np.percentile(final_equity, 5) / starting_equity - 1) * 100),
            "p95_return_pct": float((np.percentile(final_equity, 95) / starting_equity - 1) * 100),
            "median_max_drawdown_pct": float(np.median(max_drawdown) * 100),
            "p05_max_drawdown_pct": float(np.percentile(max_drawdown, 5) * 100),
            "probability_loss_20pct_or_more_pct": float((final_equity <= starting_equity * 0.8).mean() * 100),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades", default="output/trades.csv")
    parser.add_argument("--paths", type=int, default=10_000)
    parser.add_argument("--trades-per-path", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20_261_215)
    parser.add_argument("--output", default="output/monte_carlo_1000_trades.csv")
    args = parser.parse_args()

    ledger = pd.read_csv(args.trades)
    summary = run_monte_carlo(
        ledger, paths=args.paths, trades_per_path=args.trades_per_path, seed=args.seed
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    report = output.with_suffix(".md")
    report.write_text(
        "# 1,000-trade Monte Carlo stress test\\n\\n"
        "This is an IID bootstrap of the historical trade ledger, not 1,000 new "
        "historical observations. It assumes sequential trade realization and "
        "uses each observed trade's risk fraction. It does not preserve overlapping "
        "positions, serial correlation or regime clustering.\\n\\n"
        + "```\\n" + summary.to_string(index=False, float_format=lambda x: f"{x:.2f}") + "\\n```\\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"Saved {output} and {report}")


if __name__ == "__main__":
    main()
