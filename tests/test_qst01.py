import unittest

from qst01 import build_signal_table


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


if __name__ == "__main__":
    unittest.main()
