import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from backend.estimates import save_snapshot, track_estimates
from backend.scoring import assess_fundamental, score_rows
from backend.fundamentals import summarize_estimates, summarize_insiders
from ml.insiders import parse_quarter, quarter_links
from ml.patterns import INSIDER_PATTERNS, add_insiders


def archive(**tables):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, rows in tables.items():
            z.writestr(f"{name}.tsv", "\n".join("\t".join(r) for r in rows))
    return buffer.getvalue()


class InsiderTests(unittest.TestCase):
    def test_only_open_market_trades_of_managers(self):
        table = parse_quarter(archive(
            SUBMISSION=[("ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"), ("1", "05-MAR-2024", "4", "0000000320"),
                        ("2", "05-MAR-2024", "4/A", "320"), ("3", "06-MAR-2024", "4", "320"), ("4", "06-MAR-2024", "4", "320")],
            REPORTINGOWNER=[("ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"), ("1", "11", "Officer"), ("2", "11", "Officer"),
                            ("3", "12", "Director,Officer"), ("4", "13", "TenPercentOwner")],
            NONDERIV_TRANS=[("ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"), ("1", "P", "100", "10.5"), ("1", "A", "900", "0"),
                            ("2", "P", "100", "10.5"), ("3", "S", "50", "20"), ("4", "P", "5000", "10")]))
        self.assertEqual(table["buy_value"].sum(), 1050)
        self.assertEqual(table.loc[table["sell_value"] > 0, ["cik", "sell_value", "sellers"]].values.tolist(), [[320, 1000, 1]])
        self.assertEqual(table["filed"].min(), pd.Timestamp("2024-03-05"))

    def test_links(self):
        html = '<a href="/files/a/2013q4_form345.zip"></a><a href="/files/a/2024q1_form345.zip"></a><a href="https://evil.example/2025q1_form345.zip"></a>'
        self.assertEqual(quarter_links(html, "2014q1"), {"2024q1": "https://www.sec.gov/files/a/2024q1_form345.zip"})

    def test_events_start_after_filing(self):
        index = pd.bdate_range("2024-01-01", periods=120)
        close = pd.DataFrame({"X": np.linspace(100, 60, 120)}, index)
        rows = [(index[80], "a", 2e5), (index[85], "b", 2e6), (index[90], "c", 5e4)]
        insiders = pd.DataFrame([{"ticker": "X", "filed": d, "owner": o, "buy_value": v, "sell_value": 0.0, "sellers": 0} for d, o, v in rows])
        out = {k: np.flatnonzero(v[:, 0]).tolist() for k, v in add_insiders({}, close, insiders).items()}
        self.assertEqual(out, {"yonetici_alimi": [81, 86], "buyuk_yonetici_alimi": [86], "toplu_yonetici_alimi": [91],
                               "dususte_yonetici_alimi": [81, 86], "toplu_yonetici_satisi": []})
        self.assertEqual(set(out), set(INSIDER_PATTERNS))

    def test_yahoo_summary(self):
        table = pd.DataFrame({"Text": ["Purchase at price 10.00 per share.", "Sale at price 9.00 per share.", "Stock Award(Grant) at price 0.00", "Purchase at price 1"],
                              "Insider": ["A", "B", "C", "A"], "Value": [1000, 500, 0, 7], "Start Date": pd.to_datetime(["2026-11-01", "2026-12-01", "2026-12-01", "2025-01-01"])})
        self.assertEqual(summarize_insiders(table, pd.Timestamp("2026-12-21")),
                         {"insider_buyers_6m": 1, "insider_buy_value_6m": 1000.0, "insider_sellers_6m": 1, "insider_sell_value_6m": 500.0})


    def test_large_shareholder_is_not_a_manager(self):
        table = pd.DataFrame({"Text": ["Purchase at price 1"] * 3, "Insider": ["Fon", "Kurul", "CEO"], "Value": [9e8, 2e5, 1e5],
                              "Position": ["Beneficial Owner of more than 10% of a Class of Security", "Director and Beneficial Owner of more than 10%", "Chief Executive Officer"],
                              "Start Date": pd.Timestamp("2026-12-01")})
        out = summarize_insiders(table, pd.Timestamp("2026-12-21"))
        self.assertEqual((out["insider_buyers_6m"], out["insider_buy_value_6m"]), (2, 3e5))


class EstimateTests(unittest.TestCase):
    def test_change_and_tiny_earnings(self):
        trend = pd.DataFrame({"current": [5.5, 1.0], "30daysAgo": [5.0, 0.1], "90daysAgo": [4.0, np.nan]}, index=["+1y", "0y"])
        out = summarize_estimates(trend, pd.DataFrame({"upLast30days": [9], "downLast30days": [np.nan]}, index=["+1y"]))
        self.assertEqual((out["eps_change_30d_pct"], out["eps_change_90d_pct"], out["eps_up_30d"], out["eps_down_30d"]), (10.0, 37.5, 9, None))
        self.assertIsNone(summarize_estimates(trend.rename(index={"0y": "+1y", "+1y": "0y"}), None)["eps_change_30d_pct"])

    def test_snapshot_is_monthly_and_starts_after_recording(self):
        tickers = [f"T{i:03d}" for i in range(400)]
        rows = [{"ticker": t, "eps_change_30d_pct": float(i)} for i, t in enumerate(tickers)]
        prices = {"2027-01-04": dict.fromkeys(tickers, 50.0), "2027-01-05": dict.fromkeys(tickers, 100.0) | {"SPY": 400.0}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.assertTrue(save_snapshot(rows, "2027-01-04", path))
            self.assertIsNone(track_estimates(prices, [], path)[0]["average_return_pct"])
            prices["2027-01-25"] = {t: 110.0 if i >= 320 else 95.0 for i, t in enumerate(tickers)} | {"T399": 55.0, "SPY": 420.0}
            self.assertFalse(save_snapshot(rows, "2027-01-25", path))
            result = track_estimates(prices, [{"ticker": "T399", "date": "2027-01-10", "type": "split", "ratio": 2}], path)[0]
        self.assertEqual((result["raised_return_pct"], result["lowered_return_pct"], result["benchmark_return_pct"], result["group_size"]), (10.0, -5.0, 5.0, 80))


class FundamentalTargetTests(unittest.TestCase):
    def test_median_and_reliability(self):
        row = {"target_price_pe": 90.0, "target_price_ev_ebitda": 110.0, "target_price_fcf": 200.0, "targets_price": 100.0}
        out = assess_fundamental(row)
        self.assertEqual((out["fundamental_target_price"], out["fundamental_unreliable_reason"]), (110.0, None))
        self.assertIn("farklı", assess_fundamental(row | {"target_price_fcf": 300.0})["fundamental_unreliable_reason"])
        extreme = {"target_price_pe": 400.0, "target_price_ev_ebitda": 450.0, "targets_price": 100.0}
        self.assertIn("uzak", assess_fundamental(extreme)["fundamental_unreliable_reason"])

    def test_unreliable_target_cannot_lift_the_score(self):
        rows = [{"ticker": f"T{i}", "sector_sp500": "Tech", "fundamental_upside_pct": float(i), "fundamental_target_mean": 100.0 + i,
                 "analyst_upside_pct": 5.0, "analyst_target_mean": 105.0, "fundamental_unreliable_reason": None} for i in range(40)]
        rows.append(rows[0] | {"ticker": "X", "fundamental_upside_pct": 900.0, "fundamental_unreliable_reason": "uzak"})
        rank = {r["ticker"]: r for r in score_rows(rows, False)}["X"]
        self.assertIsNone(rank["fundamental_score"])
        self.assertGreater(rank["sp500_rank"], 10)


if __name__ == "__main__":
    unittest.main()
