import unittest

import pandas as pd

from qst01 import build_signal_table, build_swing_plan


class SignalTableTests(unittest.TestCase):
    def test_empty_active_universe_returns_valid_empty_table(self):
        table = build_signal_table([])
        self.assertTrue(table.empty)
        self.assertIn("relative_rank_pct", table.columns)
        self.assertIn("signal", table.columns)

    def test_active_momentum_rows_sort_by_signal_score_and_rank(self):
        rows = [
            {"ticker": "AAA.ST", "signal": False, "score": 99, "relative_rank_pct": 99},
            {"ticker": "BBB.ST", "signal": True, "score": 80, "relative_rank_pct": 91},
            {"ticker": "CCC.ST", "signal": True, "score": 80, "relative_rank_pct": 95},
        ]
        table = build_signal_table(rows)
        self.assertEqual(table["ticker"].tolist(), ["CCC.ST", "BBB.ST", "AAA.ST"])


class SwingPlanTests(unittest.TestCase):
    def test_active_plan_has_15_session_cap_and_defined_risk_reward(self):
        frame = pd.DataFrame([{
            "close": 100.0, "atr": 2.0, "score": 80, "relative_rank": 0.9,
            "ema20": 99.0, "low": 95.0, "high": 105.0,
        }], index=pd.DatetimeIndex(["2026-12-11"]))
        plan = build_swing_plan("TEST.ST", {"name": "Test", "currency": "SEK"}, frame, 1.0)
        self.assertIn("hard maximum 15 trading sessions", plan["exit_rule"])
        self.assertEqual(plan["stop_distance"], 6.0)
        self.assertEqual(plan["target_if_filled_at_close"], 112.0)
        self.assertEqual(plan["risk_reward"], "1:2 before costs")

if __name__ == "__main__":
    unittest.main()
