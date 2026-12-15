import unittest

import numpy as np
import pandas as pd

from monte_carlo import run_monte_carlo


class MonteCarloTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({
            "gross_pnl_sek": [20.0, -10.0, 15.0, -5.0],
            "total_cost_sek": [2.0, 2.0, 2.0, 2.0],
            "initial_risk_sek": [50.0, 50.0, 50.0, 50.0],
            "initial_risk_pct_equity": [0.5, 0.5, 0.5, 0.5],
        })

    def test_deterministic_for_fixed_seed(self):
        a = run_monte_carlo(self.sample(), paths=20, trades_per_path=30, seed=7)
        b = run_monte_carlo(self.sample(), paths=20, trades_per_path=30, seed=7)
        pd.testing.assert_frame_equal(a, b)

    def test_reports_requested_trade_count_and_paths(self):
        result = run_monte_carlo(self.sample(), paths=12, trades_per_path=100)
        self.assertTrue((result["trades_per_path"] == 100).all())
        self.assertTrue((result["simulation_paths"] == 12).all())

    def test_higher_costs_do_not_improve_mean_net_r(self):
        result = run_monte_carlo(self.sample(), paths=10, trades_per_path=20)
        self.assertTrue(np.all(np.diff(result["mean_net_r_per_trade"]) < 0))

    def test_empty_ledger_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            run_monte_carlo(self.sample().iloc[0:0])

    def test_missing_columns_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing columns"):
            run_monte_carlo(pd.DataFrame({"pnl": [1.0]}))


if __name__ == "__main__":
    unittest.main()
