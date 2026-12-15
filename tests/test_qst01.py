import unittest

import pandas as pd

from qst01 import build_signal_table, build_swing_plan, validate_ohlcv


class OHLCVValidationTests(unittest.TestCase):
    def make_frame(self):
        return pd.DataFrame({
            "Open": [10.0, 10.5], "High": [11.0, 11.5],
            "Low": [9.5, 10.0], "Close": [10.5, 11.0],
            "Volume": [1000, 1200],
        }, index=pd.to_datetime(["2025-01-02", "2025-01-03"]))

    def test_valid_ohlcv_passes(self):
        frame = self.make_frame()
        self.assertIs(validate_ohlcv(frame, "TEST"), frame)

    def test_impossible_ohlc_is_rejected(self):
        frame = self.make_frame()
        frame.loc[frame.index[0], "High"] = 9.0
        with self.assertRaisesRegex(ValueError, "impossible OHLC"):
            validate_ohlcv(frame, "TEST")

    def test_duplicate_dates_are_rejected(self):
        frame = self.make_frame()
        frame.index = pd.to_datetime(["2025-01-02", "2025-01-02"])
        with self.assertRaisesRegex(ValueError, "duplicate trading dates"):
            validate_ohlcv(frame, "TEST")

    def test_non_positive_prices_are_rejected(self):
        frame = self.make_frame()
        frame.loc[frame.index[0], "Low"] = 0.0
        with self.assertRaisesRegex(ValueError, "non-positive"):
            validate_ohlcv(frame, "TEST")


class SignalTableTests(unittest.TestCase):
    def test_empty_active_universe_returns_valid_empty_table(self):
        table = build_signal_table([])
        self.assertTrue(table.empty)
        self.assertIn("pullback_rsi_ok", table.columns)
        self.assertIn("signal", table.columns)

    def test_active_momentum_rows_sort_by_signal_score_and_rank(self):
        rows = [
            {"ticker": "AAA.ST", "signal": False, "score": 99, "relative_rank_pct": 99},
            {"ticker": "BBB.ST", "signal": True, "score": 80, "relative_rank_pct": 91},
            {"ticker": "CCC.ST", "signal": True, "score": 80, "relative_rank_pct": 95},
        ]
        table = build_signal_table(rows)
        self.assertEqual(table["ticker"].tolist(), ["BBB.ST", "CCC.ST", "AAA.ST"])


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
