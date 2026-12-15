import unittest

import pandas as pd

from free_data_audit import normalize_history, run_audit, summarize_history


class FreeDataAuditTests(unittest.TestCase):
    def test_normalize_sorts_deduplicates_and_drops_invalid_rows(self):
        frame = pd.DataFrame({
            "Open": [2, 1, None],
            "High": [3, 2, 3],
            "Low": [1, 0.5, 1],
            "Close": [2.5, 1.5, 2],
            "Volume": [100, 200, 300],
        }, index=pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-02"]))
        normalized = normalize_history(frame)
        self.assertEqual(len(normalized), 2)
        self.assertTrue(normalized.index.is_monotonic_increasing)
        self.assertEqual(normalized.index[0].date().isoformat(), "2024-01-02")

    def test_empty_history_is_reported_as_no_data(self):
        row = summarize_history("TEST.ST", "SEK", "Test",
                                pd.DataFrame(), "max")
        self.assertEqual(row["status"], "NO_DATA")
        self.assertEqual(row["observations"], 0)

    def test_run_audit_uses_injected_downloader_without_network(self):
        universe = pd.DataFrame([{
            "ticker": "TEST.ST", "currency": "SEK", "name": "Test"
        }])
        history = pd.DataFrame({
            "Open": [10, 11], "High": [12, 13], "Low": [9, 10],
            "Close": [11, 12], "Volume": [100, 110],
        }, index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
        result = run_audit(universe, pause_seconds=0,
                           downloader=lambda _: history)
        self.assertEqual(result.loc[0, "status"], "OK")
        self.assertEqual(result.loc[0, "observations"], 2)

    def test_missing_universe_columns_raise(self):
        with self.assertRaises(ValueError):
            run_audit(pd.DataFrame([{"ticker": "TEST.ST"}]), pause_seconds=0)


if __name__ == "__main__":
    unittest.main()
