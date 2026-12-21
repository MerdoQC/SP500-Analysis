import unittest
from datetime import date, datetime, timezone

import pandas as pd

from backend.corporate_actions import apply_to_row, merge_actions, suspicious_moves
from backend.market_calendar import is_session_complete
from backend.performance import build_performance
from backend.update_data import detected_splits, merge_sessions, refresh_rows, site_prices, to_traded_prices

SPLIT = {"ticker": "AAA", "date": "2026-11-20", "type": "split", "ratio": 8}
SPIN = {"ticker": "BBB", "date": "2026-10-01", "type": "spin_off", "note": "ayrıldı"}


def row(ticker, price, target=2000.0):
    return {"ticker": ticker, "yf_ticker": ticker, "company_name": ticker, "sector_sp500": "Tech",
            "current_price": price, "analyst_target_price": target, "fundamental_target_price": target,
            "ml_forecast_date": "2026-09-07", "ml_signal": "STRONG"}


class CalendarTests(unittest.TestCase):
    def test_intraday_session_is_not_complete(self):
        during = datetime(2026, 12, 15, 16, 11, tzinfo=timezone.utc)
        self.assertFalse(is_session_complete(date(2026, 12, 15), during))
        self.assertTrue(is_session_complete(date(2026, 12, 14), during))

    def test_complete_after_close_winter_and_summer(self):
        self.assertTrue(is_session_complete(date(2026, 12, 15), datetime(2026, 12, 15, 21, 30, tzinfo=timezone.utc)))
        self.assertFalse(is_session_complete(date(2026, 12, 15), datetime(2026, 12, 15, 20, 30, tzinfo=timezone.utc)))
        self.assertTrue(is_session_complete(date(2026, 7, 15), datetime(2026, 7, 15, 20, 30, tzinfo=timezone.utc)))


class CorporateActionTests(unittest.TestCase):
    def test_split_adjusts_targets_once(self):
        once = apply_to_row(row("AAA", 94.0), [SPLIT], "2026-12-16")
        twice = apply_to_row(once, [SPLIT], "2026-12-16")
        self.assertEqual(once["analyst_target_price"], 250.0)
        self.assertEqual(twice["analyst_target_price"], 250.0)

    def test_targets_set_after_split_are_untouched(self):
        fresh = row("AAA", 94.0, 120.0) | {"targets_as_of": "2026-12-01"}
        self.assertEqual(apply_to_row(fresh, [SPLIT], "2026-12-16")["analyst_target_price"], 120.0)

    def test_spin_off_invalidates_targets(self):
        item = apply_to_row(row("BBB", 12.0), [SPIN], "2026-12-16")
        self.assertIsNone(item["analyst_target_price"])
        self.assertEqual(item["targets_invalid_reason"], "ayrıldı")

    def test_split_is_not_suspicious_but_unknown_jump_is(self):
        flagged = suspicious_moves({"AAA": 755.0, "CCC": 100.0}, {"AAA": 80.0, "CCC": 50.0}, [SPLIT],
                                   "2026-11-19", "2026-11-20")
        self.assertEqual(flagged, {"CCC": -50.0})

    def test_manual_action_wins(self):
        merged = merge_actions([SPLIT | {"note": "elle"}], [SPLIT | {"note": "oto"}])
        self.assertEqual([a["note"] for a in merged], ["elle"])


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.to_datetime(["2026-11-18", "2026-11-19", "2026-11-20"])
        self.close = pd.DataFrame({"AAA": [100.0, 94.0, 80.0], "CCC": [50.0, 51.0, 52.0]}, index=self.index)
        self.splits = pd.DataFrame({"AAA": [0, 0, 8.0], "CCC": [0, 0, 0.0]}, index=self.index)
        self.symbols = {"AAA": "AAA", "CCC": "CCC"}

    def test_history_restored_to_traded_prices(self):
        self.assertEqual(to_traded_prices(self.close, self.splits)["AAA"].tolist(), [800.0, 752.0, 80.0])
        self.assertEqual([a["ratio"] for a in detected_splits(self.splits, self.symbols)], [8.0])

    def test_missing_sessions_filled_without_overwriting_or_intraday(self):
        now = datetime(2026, 11, 20, 17, 0, tzinfo=timezone.utc)
        merged = merge_sessions({"2026-11-18": {"AAA": 801.0, "CCC": 50.0}},
                                to_traded_prices(self.close, self.splits), self.symbols, now)
        self.assertEqual(sorted(merged), ["2026-11-18", "2026-11-19"])
        self.assertEqual(merged["2026-11-18"]["AAA"], 801.0)

    def test_day_copied_from_previous_session_is_repaired(self):
        names = [f"T{i}" for i in range(100)]
        close = pd.DataFrame([[100.0] * 100, [103.0] * 100], pd.to_datetime(["2026-11-18", "2026-11-19"]), names)
        archive = {"2026-11-18": dict.fromkeys(names, 100.0) | {"T0": 90.0}, "2026-11-19": dict.fromkeys(names, 100.0)}
        merged = merge_sessions(archive, close, {n: n for n in names}, datetime(2026, 12, 1, tzinfo=timezone.utc))
        self.assertEqual(merged["2026-11-19"]["T5"], 103.0)
        self.assertEqual(merged["2026-11-18"]["T0"], 90.0)

    def test_partial_download_is_rejected(self):
        partial = self.close.assign(AAA=float("nan"))
        self.assertEqual(merge_sessions({}, partial, self.symbols, datetime(2026, 12, 1, tzinfo=timezone.utc)), {})

    def test_upside_and_status(self):
        prices = {"2026-11-19": {"AAA": 752.0, "CCC": 100.0}, "2026-11-20": {"AAA": 80.0, "CCC": 40.0}}
        out = {r["ticker"]: r for r in refresh_rows([row("AAA", 752.0), row("CCC", 100.0), row("DDD", 9.0)],
                                                    prices, [SPLIT], "t")}
        self.assertEqual(out["AAA"]["analyst_upside_pct"], 212.5)
        self.assertEqual(out["AAA"]["price_status"], "OK")
        self.assertEqual(out["CCC"]["price_status"], "REVIEW")
        self.assertEqual(out["DDD"]["price_status"], "STALE")

    def test_chart_series_is_split_adjusted(self):
        chart = site_prices({"2026-11-19": {"AAA": 752.0}, "2026-11-20": {"AAA": 80.0}}, [SPLIT])
        self.assertEqual(chart["close"]["AAA"], [94.0, 80.0])


class PerformanceTests(unittest.TestCase):
    def test_split_and_spin_off(self):
        forecasts = [{"ticker": t, "forecast_date": "2026-09-07", "start_price": p, "ml_target_price_12m": p * 1.2,
                      "predicted_return_12m_pct": 20, "signal": s}
                     for t, p, s in (("AAA", 800.0, "STRONG"), ("BBB", 80.0, "WEAK"), ("CCC", 50.0, "WEAK"))]
        prices = {"2026-09-04": {"SPY": 100.0}, "2026-12-16": {"AAA": 110.0, "BBB": 12.0, "CCC": 45.0, "SPY": 105.0}}
        rows = [row(t, 1.0) for t in ("AAA", "BBB", "CCC")]
        cohort = build_performance(forecasts, rows, prices, [SPLIT, SPIN], "t")["cohorts"][0]
        groups = {g["signal"]: g["mean_return_pct"] for g in cohort["groups"]}
        self.assertEqual(groups, {"STRONG": 10.0, "WEAK": -10.0})
        self.assertEqual(cohort["benchmark_return_pct"], 5.0)
        self.assertEqual(cohort["excluded"][0]["ticker"], "BBB")


if __name__ == "__main__":
    unittest.main()
