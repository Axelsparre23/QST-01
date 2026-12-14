import unittest
import pandas as pd
import engine
from qst01 import apply_earnings_rule


class EngineTests(unittest.TestCase):
    def test_side_cost_includes_minimum_commission_and_slippage(self):
        self.assertAlmostEqual(engine.side_cost(1000, "SEK"), 11.0)
        self.assertAlmostEqual(engine.side_cost(1000, "EUR"), 13.5)

    def test_position_size_respects_risk_and_cash(self):
        shares = engine.position_size(10000, 10000, 0, 100, 1, 1, "SEK")
        self.assertGreater(shares, 0)
        notional = shares * 100
        total_risk = shares * 2 + 2 * engine.side_cost(notional, "SEK")
        self.assertLessEqual(total_risk, 10000 * engine.RISK_FRACTION)
        self.assertLessEqual(notional + engine.side_cost(notional, "SEK"), 10000)

    def test_position_size_rejects_invalid_inputs(self):
        self.assertEqual(engine.position_size(10000, 10000, 0, 100, 1, 0, "EUR"), 0)
        self.assertEqual(engine.position_size(10000, 10000, 0, float("nan"), 1, 1, "SEK"), 0)

    def test_simulator_enters_next_session_and_stops(self):
        dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
        frame = pd.DataFrame({
            "open": [100, 100, 99], "high": [101, 101, 100],
            "low": [99, 99, 97], "close": [100, 100, 98],
            "ema20": [99, 99, 99], "atr": [1, 1, 1],
            "signal": [True, False, False], "score": [80, 0, 0],
            "rs60": [0.10, 0.0, 0.0],
        }, index=dates)
        trades, equity, skipped, open_count = engine.simulate(
            {"TEST": frame}, {"TEST": "SEK"}, {})
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0].entry_date, "2025-01-03")
        self.assertEqual(trades.iloc[0].exit_date, "2025-01-06")
        self.assertEqual(trades.iloc[0].exit_reason, "stop")
        self.assertLess(trades.iloc[0].pnl_sek, 0)
        self.assertEqual(open_count, 0)

    def test_zero_trade_periods_are_explicitly_unvalidated(self):
        dates = pd.bdate_range("2024-01-01", periods=300)
        equity = pd.Series(10000.0, index=dates)
        trades = pd.DataFrame(columns=["entry_date", "exit_date", "pnl_sek",
                                       "r_multiple", "sessions_held"])
        result = engine.period_table(equity, trades)
        self.assertIn("status", result.columns)
        self.assertTrue((result.loc[result.period != "full", "status"] ==
                         "NO_CLOSED_TRADES_UNVALIDATED").all())

    def test_unknown_earnings_date_blocks_trade_plan(self):
        plan = {"decision": "TRADE IF CONDITIONS HOLD"}
        result = apply_earnings_rule(plan, [], pd.Timestamp("2025-01-06").date())
        self.assertEqual(result["decision"], "WAIT (earnings date unverified)")

    def test_nearby_earnings_blocks_trade_plan(self):
        plan = {"decision": "TRADE IF CONDITIONS HOLD"}
        result = apply_earnings_rule(plan, ["2025-01-07"], pd.Timestamp("2025-01-06").date())
        self.assertEqual(result["decision"], "WAIT (earnings due)")
