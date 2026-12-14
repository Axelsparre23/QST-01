import unittest
from unittest.mock import patch
import pandas as pd
import engine
from qst01 import apply_earnings_rule, add_signals, filter_currency_data, calculate_breadth, download_omxsgi_total_return, indicators


class EngineTests(unittest.TestCase):
    def make_frame(self, dates, signal=None, close=None, low=None, high=None):
        n = len(dates)
        return pd.DataFrame({
            "open": [100.0] * n,
            "high": high or [101.0] * n,
            "low": low or [99.0] * n,
            "close": close or [100.0] * n,
            "ema20": [90.0] * n,
            "atr": [1.0] * n,
            "signal": signal or [False] * n,
            "score": [80.0] * n,
            "rs60": [0.10] * n,
        }, index=dates)


    def test_rsi_handles_zero_average_loss_correctly(self):
        dates = pd.bdate_range("2025-01-02", periods=30)
        increasing = pd.Series(range(100, 130), index=dates, dtype=float)
        decreasing = pd.Series(range(130, 100, -1), index=dates, dtype=float)
        flat = pd.Series([100.0] * len(dates), index=dates)
        def make_input(close):
            return pd.DataFrame({
                "Open": close, "High": close + 1, "Low": close - 1,
                "Close": close, "Volume": [1000] * len(close)
            }, index=dates)
        self.assertAlmostEqual(indicators(make_input(increasing)).rsi.iloc[-1], 100.0)
        self.assertAlmostEqual(indicators(make_input(decreasing)).rsi.iloc[-1], 0.0)
        self.assertAlmostEqual(indicators(make_input(flat)).rsi.iloc[-1], 50.0)

    def test_side_cost_includes_minimum_commission_and_slippage(self):
        self.assertAlmostEqual(engine.side_cost(1000, "SEK", 1.0), 3.5)
        self.assertAlmostEqual(engine.side_cost(1000, "EUR", 11.5), 15.0)
        self.assertAlmostEqual(engine.side_cost(1000, "DKK", 1.5), 6.0)

    def test_cost_multiplier_scales_transaction_costs(self):
        base = engine.side_cost(1000, "SEK", 1.0)
        self.assertAlmostEqual(engine.side_cost(1000, "SEK", 1.0, 1.5), base * 1.5)
        self.assertAlmostEqual(engine.side_cost(1000, "SEK", 1.0, 2.0), base * 2.0)
        with self.assertRaises(ValueError):
            engine.side_cost(1000, "SEK", 1.0, 0)
    def test_position_size_respects_risk_and_cash(self):
        shares = engine.position_size(10000, 10000, 0, 100, 1, 1, "SEK", stop_atr=2.0)
        self.assertGreater(shares, 0)
        notional = shares * 100
        total_risk = shares * 2 + 2 * engine.side_cost(notional, "SEK", 1.0)
        self.assertLessEqual(total_risk, 10000 * engine.RISK_FRACTION)
        self.assertLessEqual(notional + engine.side_cost(notional, "SEK", 1.0), 10000)

    def test_position_size_risk_fraction_is_configurable(self):
        conservative = engine.position_size(10000, 10000, 0, 100, 1, 1, "SEK",
            stop_atr=2.0, risk_fraction=0.005)
        aggressive = engine.position_size(10000, 10000, 0, 100, 1, 1, "SEK",
            stop_atr=2.0, risk_fraction=0.01)
        self.assertGreater(aggressive, conservative)
        self.assertEqual(engine.position_size(10000, 10000, 0, 100, 1, 1, "SEK",
            risk_fraction=0), 0)

    def test_position_size_rejects_invalid_inputs(self):
        self.assertEqual(engine.position_size(10000, 10000, 0, 100, 1, 0, "EUR"), 0)
        self.assertEqual(engine.position_size(10000, 10000, 0, float("nan"), 1, 1, "SEK"), 0)


    def test_foreign_position_is_revalued_when_local_exchange_is_closed(self):
        dates = pd.bdate_range("2025-01-06", periods=5)
        foreign_dates = dates[[0, 2, 4]]
        local_dates = dates[[1, 3]]
        foreign = self.make_frame(foreign_dates, signal=[True, False, False])
        local = self.make_frame(local_dates)
        fx = {"DKK": pd.Series([1.50, 1.50, 1.50, 1.60, 1.60], index=dates)}
        trades, equity, _, _ = engine.simulate(
            {"DKK_TEST": foreign, "SEK_TEST": local},
            {"DKK_TEST": "DKK", "SEK_TEST": "SEK"}, fx)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0].entry_date, dates[2].date().isoformat())
        # No DKK bar exists on dates[3], but the SEK value should reflect FX.
        self.assertGreater(equity.loc[dates[3]], equity.loc[dates[2]])
        self.assertAlmostEqual(
            equity.loc[dates[3]] - equity.loc[dates[2]],
            trades.iloc[0].shares * 100.0 * 0.10, places=2)

    def test_simulator_enters_next_session_and_stops(self):
        dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
        frame = self.make_frame(dates, signal=[True, False, False],
                                close=[100, 100, 98], low=[99, 99, 97])
        trades, equity, skipped, open_count = engine.simulate(
            {"TEST": frame}, {"TEST": "SEK"}, {})
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0].entry_date, "2025-01-03")
        self.assertEqual(trades.iloc[0].exit_date, "2025-01-06")
        self.assertEqual(trades.iloc[0].exit_reason, "stop")
        self.assertLess(trades.iloc[0].pnl_sek, 0)
        self.assertEqual(open_count, 0)
        self.assertIn("gross_pnl_sek", trades.columns)
        self.assertIn("total_cost_sek", trades.columns)
        self.assertIn("initial_risk_pct_equity", trades.columns)
        self.assertIn("position_fraction_pct", trades.columns)
        self.assertGreater(trades.iloc[0].initial_risk_pct_equity, 0)
        self.assertGreater(trades.iloc[0].position_fraction_pct, 0)

    def test_time_exit_is_at_most_fifteen_sessions(self):
        dates = pd.bdate_range("2025-01-02", periods=20)
        frame = self.make_frame(dates, signal=[True] + [False] * 19)
        trades, _, _, open_count = engine.simulate({"TEST": frame}, {"TEST": "SEK"}, {})
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0].exit_reason, "time")
        self.assertEqual(trades.iloc[0].sessions_held, engine.MAX_HOLD)
        self.assertEqual(trades.iloc[0].exit_date, dates[engine.MAX_HOLD].date().isoformat())

    def test_final_open_position_is_liquidated_and_recorded(self):
        dates = pd.bdate_range("2025-02-03", periods=2)
        frame = self.make_frame(dates, signal=[True, False])
        trades, equity, _, open_count = engine.simulate({"TEST": frame}, {"TEST": "SEK"}, {})
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0].exit_reason, "end_of_test")
        self.assertEqual(trades.iloc[0].exit_date, dates[-1].date().isoformat())
        self.assertEqual(open_count, 0)
        self.assertAlmostEqual(equity.iloc[-1], 10000 + trades.iloc[0].pnl_sek, places=1)

    def test_same_day_exit_does_not_schedule_reentry(self):
        dates = pd.bdate_range("2025-03-03", periods=4)
        frame = self.make_frame(dates, signal=[True, True, True, False],
                                low=[99, 99, 97, 99])
        trades, _, _, _ = engine.simulate({"TEST": frame}, {"TEST": "SEK"}, {})
        self.assertEqual(len(trades), 1)

    def test_zero_trade_periods_are_explicitly_unvalidated(self):
        dates = pd.bdate_range("2024-01-01", periods=300)
        equity = pd.Series(10000.0, index=dates)
        trades = pd.DataFrame(columns=["entry_date", "exit_date", "pnl_sek",
                                       "r_multiple", "sessions_held"])
        result = engine.period_table(equity, trades)
        self.assertIn("status", result.columns)
        self.assertTrue((result.loc[result.period != "full", "status"] ==
                         "NO_CLOSED_TRADES_UNVALIDATED").all())

    def test_signal_score_threshold_is_configurable(self):
        dates = pd.to_datetime(["2025-01-02"])
        frame = pd.DataFrame({
            "close": [100.0], "ema20": [99.0], "ema50": [98.0],
            "ema200": [97.0], "ema50_prev20": [96.0],
            "high20_prev": [101.0], "high1_prev": [99.0], "rs20": [0.03], "rs60": [0.06],
            "volume": [130.0], "volavg": [100.0], "rsi": [60.0],
        }, index=dates)
        market = pd.Series([True], index=dates)
        self.assertTrue(add_signals(frame, market, min_score=80).signal.iloc[0])
        self.assertFalse(add_signals(frame, market, min_score=90).signal.iloc[0])
        with self.assertRaises(ValueError):
            add_signals(frame, market, min_score=101)
    def test_donchian_exit_reason_records_configured_lookback(self):
        dates = pd.date_range("2025-01-01", periods=5, freq="B")
        frame = self.make_frame(dates, signal=[True, False, False, False, False],
                                close=[100, 100, 90, 90, 90])
        frame["low50_prev"] = [80, 80, 95, 95, 95]
        trades, _, _, _ = engine.simulate({"AAA": frame}, {"AAA": "SEK"}, {},
            stop_atr=3.0, target_r=None, max_hold=60, ema20_exit=False,
            donchian_exit=True, donchian_exit_lookback=50)
        self.assertEqual(trades.iloc[0].exit_reason, "donchian50")

    def test_simulator_can_disable_ema20_exit(self):
        dates = pd.bdate_range("2025-01-02", periods=6)
        frame = self.make_frame(dates, signal=[True, False, False, False, False, False],
                                close=[100, 100, 89, 100, 100, 100],
                                low=[99, 99, 99, 99, 99, 99])
        # Entry is 100; close below EMA20 schedules exit for the following open.
        on, _, _, _ = engine.simulate({"TEST": frame}, {"TEST": "SEK"}, {}, ema20_exit=True)
        off, _, _, _ = engine.simulate({"TEST": frame}, {"TEST": "SEK"}, {}, ema20_exit=False)
        self.assertEqual(on.iloc[0].exit_reason, "ema20")
        self.assertNotEqual(off.iloc[0].exit_reason, "ema20")

    def test_pullback_signal_requires_low_volume_rsi_and_prior_high_reclaim(self):
        dates = pd.to_datetime(["2025-01-02"])
        frame = pd.DataFrame({
            "close": [100.0], "ema20": [99.0], "ema50": [98.0],
            "ema200": [97.0], "ema50_prev20": [96.0], "high20_prev": [101.0],
            "high1_prev": [99.0], "rs20": [0.03], "rs60": [0.06],
            "volume": [80.0], "volavg": [100.0], "rsi": [50.0],
        }, index=dates)
        result = add_signals(frame, pd.Series([True], index=dates), strategy="pullback")
        self.assertTrue(result.signal.iloc[0])
        frame.loc[dates[0], "volume"] = 120.0
        result = add_signals(frame, pd.Series([True], index=dates), strategy="pullback")
        self.assertFalse(result.signal.iloc[0])
    def test_pullback_entry_variants_relax_only_configured_gates(self):
        dates = pd.to_datetime(["2025-01-02"])
        frame = pd.DataFrame({
            "close": [100.0], "ema20": [99.0], "ema50": [98.0],
            "ema200": [97.0], "ema50_prev20": [96.0], "high20_prev": [101.0],
            "high1_prev": [99.0], "rs20": [0.03], "rs60": [0.06],
            "volume": [120.0], "volavg": [100.0], "rsi": [50.0],
        }, index=dates)
        market = pd.Series([True], index=dates)
        strict = add_signals(frame, market, strategy="pullback", pullback_variant="strict")
        no_volume = add_signals(frame, market, strategy="pullback", pullback_variant="no_volume")
        wide_rsi = add_signals(frame, market, strategy="pullback", pullback_variant="wide_rsi")
        wide_no_volume = add_signals(frame, market, strategy="pullback",
                                     pullback_variant="wide_rsi_no_volume")
        self.assertFalse(strict.signal.iloc[0])
        self.assertTrue(no_volume.signal.iloc[0])
        self.assertFalse(wide_rsi.signal.iloc[0])
        self.assertTrue(wide_no_volume.signal.iloc[0])

    def test_donchian_signal_requires_55_day_breakout(self):
        dates = pd.to_datetime(["2025-01-02"])
        frame = pd.DataFrame({
            "close": [110.0], "ema20": [105.0], "ema50": [104.0],
            "ema200": [100.0], "ema50_prev20": [102.0], "high20_prev": [108.0],
            "high1_prev": [109.0], "high55_prev": [109.0], "low20_prev": [95.0],
            "rs20": [0.01], "rs60": [0.04], "volume": [100.0],
            "volavg": [100.0], "rsi": [60.0],
        }, index=dates)
        market = pd.Series([True], index=dates)
        self.assertTrue(add_signals(frame, market, strategy="donchian").signal.iloc[0])
        frame.loc[dates[0], "close"] = 108.0
        self.assertFalse(add_signals(frame, market, strategy="donchian").signal.iloc[0])

    def test_simulator_supports_donchian_exit_without_fixed_target(self):
        dates = pd.bdate_range("2025-01-02", periods=5)
        frame = self.make_frame(dates, signal=[True, False, False, False, False],
                                close=[100, 100, 90, 90, 90], low=[99, 99, 98, 98, 98])
        frame["low20_prev"] = [95, 95, 95, 95, 95]
        trades, _, _, _ = engine.simulate({"TEST": frame}, {"TEST": "SEK"}, {},
            stop_atr=3.0, target_r=None, max_hold=60, ema20_exit=False, donchian_exit=True)
        self.assertEqual(trades.iloc[0].exit_reason, "donchian20")
    def test_cross_sectional_12_1_momentum_requires_top_rank(self):
        dates = pd.to_datetime(["2025-01-02"])
        frame = pd.DataFrame({
            "close": [110.0], "ema20": [105.0], "ema50": [104.0],
            "ema200": [100.0], "ema50_prev20": [102.0], "high20_prev": [108.0],
            "high1_prev": [109.0], "high55_prev": [109.0], "low20_prev": [95.0],
            "rs20": [0.01], "rs60": [0.04], "mom_12_1": [0.20],
            "volume": [100.0], "volavg": [100.0], "rsi": [60.0],
        }, index=dates)
        market = pd.Series([True], index=dates)
        rank = pd.Series([0.80], index=dates)
        self.assertTrue(add_signals(frame, market, strategy="momentum_12_1",
                                    relative_rank=rank).signal.iloc[0])
        rank.iloc[0] = 0.60
        self.assertFalse(add_signals(frame, market, strategy="momentum_12_1",
                                     relative_rank=rank).signal.iloc[0])
    def test_momentum_rank_cutoff_is_parameterized(self):
        dates = pd.to_datetime(["2025-01-02"])
        frame = pd.DataFrame({
            "close": [110.0], "ema20": [105.0], "ema50": [104.0],
            "ema200": [100.0], "ema50_prev20": [102.0], "high20_prev": [108.0],
            "high1_prev": [109.0], "high55_prev": [109.0], "low20_prev": [95.0],
            "low50_prev": [90.0], "rs20": [0.01], "rs60": [0.04],
            "mom_12_1": [0.20], "volume": [100.0], "volavg": [100.0], "rsi": [60.0],
        }, index=dates)
        market = pd.Series([True], index=dates)
        rank = pd.Series([0.75], index=dates)
        self.assertTrue(add_signals(frame, market, strategy="momentum_12_1",
            relative_rank=rank, rank_threshold=0.70).signal.iloc[0])
        self.assertFalse(add_signals(frame, market, strategy="momentum_12_1",
            relative_rank=rank, rank_threshold=0.80).signal.iloc[0])
    def test_indicators_include_100_session_prior_low(self):
        from qst01 import indicators
        idx = pd.bdate_range("2020-01-01", periods=230)
        frame = pd.DataFrame({
            "Open": range(100, 330), "High": range(101, 331),
            "Low": range(99, 329), "Close": range(100, 330),
            "Volume": [1000] * 230
        }, index=idx)
        result = indicators(frame)
        self.assertIn("low10_prev", result.columns)
        self.assertEqual(result["low10_prev"].iloc[10], 99.0)
        self.assertEqual(result["low10_prev"].iloc[11], 100.0)
        self.assertIn("low100_prev", result.columns)
        self.assertAlmostEqual(result["low100_prev"].iloc[-1], 228.0)
        self.assertIn("low200_prev", result.columns)
        self.assertAlmostEqual(result["low200_prev"].iloc[-1], 128.0)
    @patch("qst01.pd.read_csv")
    def test_omxsgi_total_return_benchmark_parses_fred_series(self, mock_read_csv):
        dates = pd.bdate_range("2020-01-01", periods=230)
        mock_read_csv.return_value = pd.DataFrame({
            "observation_date": dates.strftime("%Y-%m-%d"),
            "NASDAQOMXSGI": [100.0 + i for i in range(len(dates))]
        })
        result = download_omxsgi_total_return()
        self.assertEqual(len(result), 230)
        self.assertEqual(result.columns.tolist(), ["Close"])
        self.assertAlmostEqual(result.Close.iloc[0], 100.0)
        self.assertAlmostEqual(result.Close.iloc[-1], 329.0)

    def test_add_signals_rejects_unknown_pullback_variant(self):
        with self.assertRaises(ValueError):
            add_signals(pd.DataFrame(), pd.Series(dtype=bool), strategy="pullback", pullback_variant="bad")
    def test_calculate_breadth_requires_minimum_coverage(self):
        dates = pd.date_range("2025-01-01", periods=2, freq="B")
        data = {
            "A": pd.DataFrame({"close": [11, 11], "ema200": [10, 10]}, index=dates),
            "B": pd.DataFrame({"close": [9, 11], "ema200": [10, 10]}, index=dates),
            "C": pd.DataFrame({"close": [11, float("nan")], "ema200": [10, 10]}, index=dates),
            "D": pd.DataFrame({"close": [9, float("nan")], "ema200": [10, 10]}, index=dates),
        }
        breadth = calculate_breadth(data, min_coverage=0.75)
        self.assertAlmostEqual(breadth.iloc[0], 0.50)
        self.assertTrue(pd.isna(breadth.iloc[1]))
        with self.assertRaises(ValueError):
            calculate_breadth(data, min_coverage=0)

    def test_filter_currency_data_excludes_foreign_listings(self):
        data = {"VOLV-B.ST": "swedish", "NOVO-B.CO": "danish", "SAP.DE": "german"}
        currencies = {"VOLV-B.ST": "SEK", "NOVO-B.CO": "DKK", "SAP.DE": "EUR"}
        self.assertEqual(filter_currency_data(data, currencies, "SEK"),
                         {"VOLV-B.ST": "swedish"})
        with self.assertRaises(KeyError):
            filter_currency_data(data, {"VOLV-B.ST": "SEK"}, "SEK")

    def test_donchian_exit_reason_uses_configured_lookback(self):
        dates = pd.bdate_range("2025-01-02", periods=5)
        frame = self.make_frame(dates, signal=[True, False, False, False, False],
                                close=[100, 100, 90, 90, 90], low=[99, 99, 98, 98, 98])
        frame["low50_prev"] = [95, 95, 95, 95, 95]
        trades, _, _, _ = engine.simulate({"TEST": frame}, {"TEST": "SEK"}, {},
            stop_atr=3.0, target_r=None, max_hold=120, ema20_exit=False,
            donchian_exit=True, donchian_exit_lookback=50)
        self.assertEqual(trades.iloc[0].exit_reason, "donchian50")
    def test_unknown_earnings_date_blocks_trade_plan(self):
        plan = {"decision": "TRADE IF CONDITIONS HOLD"}
        result = apply_earnings_rule(plan, [], pd.Timestamp("2025-01-06").date())
        self.assertEqual(result["decision"], "WAIT (earnings date unverified)")

    def test_nearby_earnings_blocks_trade_plan(self):
        plan = {"decision": "TRADE IF CONDITIONS HOLD"}
        result = apply_earnings_rule(plan, ["2025-01-07"], pd.Timestamp("2025-01-06").date())
        self.assertEqual(result["decision"], "WAIT (earnings due)")


    def test_research_simulation_blocks_first_252_observations_per_ticker(self):
        from qst01 import simulate_research
        dates = pd.bdate_range("2024-01-02", periods=270)
        signals = [False] * 270
        signals[0] = True
        signals[252] = True
        frame = self.make_frame(dates, signal=signals)
        trades, _, _, _ = simulate_research({"TEST": frame}, {"TEST": "SEK"}, {})
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0].entry_date, dates[253].date().isoformat())

    def test_research_warmup_is_per_instrument(self):
        from qst01 import simulate_research
        dates_a = pd.bdate_range("2024-01-02", periods=270)
        dates_b = pd.bdate_range("2024-02-01", periods=270)
        signals_a = [False] * 270
        signals_b = [False] * 270
        signals_a[252] = True
        signals_b[100] = True
        a = self.make_frame(dates_a, signal=signals_a)
        b = self.make_frame(dates_b, signal=signals_b)
        trades, _, _, _ = simulate_research(
            {"A": a, "B": b}, {"A": "SEK", "B": "SEK"}, {})
        self.assertEqual(trades.ticker.tolist(), ["A"])


    def test_promoted_momentum_plan_uses_three_atr_stop_and_long_trend_exit(self):
        from qst01 import build_momentum_plan
        date = pd.Timestamp("2026-12-11")
        frame = pd.DataFrame({
            "close": [100.0], "atr": [2.0], "score": [100],
            "mom_12_1": [0.25], "rs60": [0.18],
            "ema20": [98.0], "low": [95.0], "high": [105.0],
        }, index=[date])
        plan = build_momentum_plan(
            "VOLV-B.ST", {"name": "Volvo B", "currency": "SEK"},
            frame, 1.0, 0.95)
        self.assertEqual(plan["stop_distance"], 6.0)
        self.assertEqual(plan["stop_if_filled_at_close"], 94.0)
        self.assertIsNone(plan["target_if_filled_at_close"])
        self.assertIn("100-session low", plan["exit_rule"])
        self.assertIn("180 sessions", plan["exit_rule"])
        self.assertGreater(plan["shares"], 0)
        self.assertLessEqual(plan["planned_max_loss_sek"],
                             engine.CAPITAL * engine.RISK_FRACTION)

    def test_promoted_momentum_signal_requires_top_decile_and_local_market_filter(self):
        dates = pd.to_datetime(["2025-01-02"])
        frame = pd.DataFrame({
            "close": [110.0], "ema20": [105.0], "ema50": [104.0],
            "ema200": [100.0], "ema50_prev20": [102.0],
            "high20_prev": [108.0], "high1_prev": [109.0],
            "high55_prev": [109.0], "low20_prev": [95.0],
            "low50_prev": [90.0], "low100_prev": [85.0],
            "low200_prev": [80.0], "rs20": [0.01], "rs60": [0.04],
            "mom_12_1": [0.20], "volume": [100.0], "volavg": [100.0],
            "rsi": [60.0],
        }, index=dates)
        market = pd.Series([True], index=dates)
        top_decile = pd.Series([0.95], index=dates)
        below_cutoff = pd.Series([0.89], index=dates)
        self.assertTrue(add_signals(frame, market, strategy="momentum_12_1",
            relative_rank=top_decile, rank_threshold=0.90).signal.iloc[0])
        self.assertFalse(add_signals(frame, market, strategy="momentum_12_1",
            relative_rank=below_cutoff, rank_threshold=0.90).signal.iloc[0])
        self.assertFalse(add_signals(frame, pd.Series([False], index=dates),
            strategy="momentum_12_1", relative_rank=top_decile,
            rank_threshold=0.90).signal.iloc[0])


if __name__ == "__main__":
    unittest.main()
