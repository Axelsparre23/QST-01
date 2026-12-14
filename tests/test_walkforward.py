import unittest
import pandas as pd

import walkforward


class WalkForwardTests(unittest.TestCase):
    def test_candidate_selection_rejects_weak_training_results(self):
        rows = [
            {"name": "high_return_but_bad_pf", "trades": 40, "profit_factor": 0.99,
             "return_pct": 12.0, "max_drawdown_pct": -5.0},
            {"name": "too_few_trades", "trades": 8, "profit_factor": 1.8,
             "return_pct": 8.0, "max_drawdown_pct": -3.0},
            {"name": "too_deep_drawdown", "trades": 35, "profit_factor": 1.4,
             "return_pct": 15.0, "max_drawdown_pct": -18.0},
            {"name": "qualified", "trades": 25, "profit_factor": 1.2,
             "return_pct": 6.0, "max_drawdown_pct": -4.0},
        ]
        self.assertEqual(walkforward.choose_candidate(rows), "qualified")

    def test_candidate_selection_allows_infinite_profit_factor(self):
        rows = [
            {"name": "perfect_sample", "trades": 18, "profit_factor": float("inf"),
             "return_pct": 4.0, "max_drawdown_pct": -2.0},
        ]
        self.assertEqual(walkforward.choose_candidate(rows), "perfect_sample")

    def test_no_candidate_means_cash(self):
        rows = [
            {"name": "negative", "trades": 30, "profit_factor": 1.3,
             "return_pct": -1.0, "max_drawdown_pct": -4.0},
        ]
        self.assertIsNone(walkforward.choose_candidate(rows))

    def test_walk_forward_folds_are_chronological_and_non_overlapping(self):
        dates = pd.bdate_range("2015-01-01", "2024-12-31")
        folds = walkforward.make_folds(dates, train_years=3, test_years=1, warmup=252)
        self.assertGreaterEqual(len(folds), 4)
        for fold in folds:
            self.assertLess(fold["train_start"], fold["train_end"])
            self.assertLess(fold["train_end"], fold["test_start"])
            self.assertLess(fold["test_start"], fold["test_end"])
        for previous, current in zip(folds, folds[1:]):
            self.assertLess(previous["test_end"], current["test_start"])

    def test_benchmark_return_includes_prior_close_for_cash_years(self):
        dates = pd.to_datetime(["2024-12-09", "2024-12-10", "2024-12-11", "2024-12-12"])
        benchmark = pd.Series([100.0, 105.0, 110.0, 121.0], index=dates)
        # Start from the close immediately before the OOS window.\n        result = walkforward._benchmark_return(benchmark, dates[2], dates[3])
        self.assertAlmostEqual(result, (121.0 / 105.0 - 1.0) * 100.0, places=8)

    def test_benchmark_return_requires_prior_close(self):
        dates = pd.to_datetime(["2024-12-11", "2024-12-12"])
        benchmark = pd.Series([110.0, 121.0], index=dates)
        self.assertIsNone(walkforward._benchmark_return(benchmark, dates[0], dates[1]))

    def test_signal_mask_only_allows_signals_inside_window(self):
        dates = pd.bdate_range("2020-01-01", periods=300)
        frame = pd.DataFrame({"signal": True, "close": 100.0}, index=dates)
        masked = walkforward._masked_frames(
            {"ABC": frame}, dates[260], dates[280], warmup=252
        )["ABC"]
        self.assertFalse(masked.loc[dates[250], "signal"])
        self.assertTrue(masked.loc[dates[260], "signal"])
        self.assertTrue(masked.loc[dates[280], "signal"])
        self.assertNotIn(dates[281], masked.index)
        self.assertEqual(len(masked), 281)


if __name__ == "__main__":
    unittest.main()
