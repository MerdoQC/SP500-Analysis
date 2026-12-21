import unittest
from unittest import mock

import numpy as np
import pandas as pd

from ml.evaluate import compare, walk_forward
from ml.features import build_panel, month_end_sessions
from ml.filings import FILING_FEATURES, company_history, fetch_filings, filing_features, is_real_split, sec_headers, single_quarter
from ml.models import MODELS
from tests.test_ml import market_data


def fact(start, end, value, filed, form="10-Q"):
    return {"end": end, "val": value, "filed": filed, "form": form} | ({"start": start} if start else {})


def company():
    income = [fact("2019-01-01", "2019-12-31", 100, "2020-02-10", "10-K"), fact("2019-01-01", "2019-03-31", 20, "2019-05-01"),
              fact("2020-01-01", "2020-03-31", 35, "2020-05-01"), fact("2019-01-01", "2019-12-31", 90, "2020-08-01", "10-K/A"),
              fact("2020-01-01", "2020-03-31", 999, "2020-05-02", "8-K")]
    assets = [fact(None, "2019-12-31", 1000, "2020-02-10", "10-K"), fact(None, "2020-03-31", 1100, "2020-05-01")]
    cover = [fact(None, "2020-02-01", 5e8, "2020-02-10", "10-K"), fact(None, "2020-04-20", 5e8, "2020-05-01")]
    return {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": income}}, "Assets": {"units": {"USD": assets}}},
                      "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": cover}}}}}


class HistoryTests(unittest.TestCase):
    def test_trailing_year_and_restatement(self):
        table = company_history(company()).set_index("filed")
        self.assertEqual(table.loc["2020-02-10", "net_income"], 100)
        self.assertEqual(table.loc["2020-05-01", "net_income"], 115)  # 100 + 35 - 20
        self.assertEqual(table.loc["2020-08-01", "net_income"], 105)  # düzeltme yalnızca sonradan görünür
        self.assertNotIn(pd.Timestamp("2020-05-02"), table.index)

    def test_malformed_periods_are_ignored(self):
        broken = company()
        broken["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"] += [fact(None, "2020-03-31", 7, "2020-05-01")]
        broken["facts"]["us-gaap"]["Assets"]["units"]["USD"] += [fact("2020-01-01", "2020-06-30", 7, "2020-05-01")]
        pd.testing.assert_frame_equal(company_history(broken), company_history(company()))

    def test_single_quarters(self):
        values = {(0, 90): 10, (0, 272): 33, (0, 365): 50, (366, 456): 12}
        self.assertEqual([single_quarter(values, e) for e in (90, 365, 456, 272)], [10, 17, 12, None])

    def test_total_revenue_beats_partial_line(self):
        data = company()
        year = lambda v: {"units": {"USD": [fact("2019-01-01", "2019-12-31", v, "2020-02-10", "10-K")]}}
        data["facts"]["us-gaap"] |= {"RevenueFromContractWithCustomerExcludingAssessedTax": year(5), "Revenues": year(400)}
        self.assertEqual(company_history(data).set_index("filed").loc["2020-02-10", "revenue"], 400)

    def test_known_only_after_filing_day_and_expires(self):
        index = pd.to_datetime(["2020-02-10", "2020-02-11", "2020-05-01", "2020-05-04", "2021-06-01"])
        price = pd.DataFrame({"X": 10.0}, index)
        out = filing_features(company_history(company()).assign(ticker="X"), price, price * 0, index).set_index("date")
        self.assertTrue(np.isnan(out.loc["2020-02-10", "return_on_assets"]))
        self.assertAlmostEqual(out.loc["2020-02-11", "return_on_assets"], 0.1)
        self.assertAlmostEqual(out.loc["2020-05-01", "return_on_assets"], 0.1)
        self.assertAlmostEqual(out.loc["2020-05-04", "return_on_assets"], 115 / 1100)
        self.assertTrue(np.isnan(out.loc["2021-06-01", "return_on_assets"]))

    def test_market_value_survives_split_and_spin_off(self):
        index = pd.to_datetime(["2020-03-02", "2020-03-20"])
        filings = company_history(company()).assign(ticker="X")
        filings["net_income"] *= 1e7
        filings["assets"] *= 1e7
        event = pd.Timestamp("2020-03-10")
        full = pd.DatetimeIndex([index[0], event, index[1]])
        # 4'e 1 bölünme: düzeltilmiş fiyat sabit, piyasa değeri değişmez.
        price = pd.DataFrame({"X": [10.0, 10.0, 10.0]}, full)
        splits = pd.DataFrame({"X": [0, 4.0, 0]}, full)
        out = filing_features(filings, price, splits, index)["earnings_yield"].tolist()
        self.assertAlmostEqual(out[0], 1e9 / (10 * 5e8 * 4))
        self.assertAlmostEqual(out[0], out[1])
        # Ayrılma: hisse sayısı değişmez, olaydan sonra oran uygulanmaz.
        out = filing_features(filings, price, splits.replace(4.0, 1.118), index)["earnings_yield"].tolist()
        self.assertAlmostEqual(out[1], 1e9 / (10 * 5e8))
        self.assertAlmostEqual(out[0], 1e9 / (10 * 5e8 * 1.118))

    def test_split_ratios(self):
        self.assertTrue(all(is_real_split(r) for r in (2, 8, 20, 1.5, 0.1, 1.25)))
        self.assertFalse(any(is_real_split(r) for r in (6.665, 1.118, 1.0463)))


class ContactTests(unittest.TestCase):
    def test_contact_is_required_and_refusal_is_final(self):
        with mock.patch.dict("os.environ", {"SEC_CONTACT": ""}), self.assertRaises(RuntimeError):
            fetch_filings({"X": 1})
        reply = mock.Mock(status_code=403)
        with mock.patch.dict("os.environ", {"SEC_CONTACT": "Test test@example.com"}), \
                mock.patch("requests.Session.get", return_value=reply) as get, self.assertRaises(RuntimeError):
            fetch_filings({f"X{i}": i for i in range(1, 30)})
        self.assertLessEqual(get.call_count, 4)

    def test_turkish_letters_and_line_breaks(self):
        with mock.patch.dict("os.environ", {"SEC_CONTACT": "Işıl Şöğüt\nisil@example.com"}):
            self.assertEqual(sec_headers()["User-Agent"], "SP500-Analysis Isil Sogut isil@example.com")

    def test_company_table_is_built_from_reply(self):
        reply = mock.Mock(status_code=200, json=company)
        with mock.patch.dict("os.environ", {"SEC_CONTACT": "Test test@example.com"}), \
                mock.patch("requests.Session.get", return_value=reply):
            table, missing = fetch_filings({"A": 1, "B": 1})
        self.assertEqual((set(table["ticker"]), missing), ({"A", "B"}, []))


class FilingModelTests(unittest.TestCase):
    def panel(self, strength):
        close, volume, market, sectors = market_data(seed=5)
        dates = month_end_sessions(close.index)[13:]
        rng = np.random.default_rng(2)
        quality = pd.Series(rng.normal(size=close.shape[1]), close.columns)
        close = close * np.exp(np.outer(np.arange(len(close)), quality * strength))
        rows = pd.MultiIndex.from_product([dates, close.columns], names=["date", "ticker"]).to_frame(index=False)
        for name in FILING_FEATURES:
            sign = -1 if name in ("accruals", "asset_growth", "share_issuance") else 1
            rows[name] = rows["ticker"].map(quality) * sign + rng.normal(0, .5, len(rows))
        rows.loc[rows["ticker"] == "S000", FILING_FEATURES] = np.nan
        return build_panel(close, volume, market, sectors, dates, filings=rows)

    def test_planted_balance_sheet_signal_is_found(self):
        panel = self.panel(0.0006)
        self.assertTrue((panel.loc[panel["ticker"] == "S000", FILING_FEATURES] == 0).all().all())
        scored = walk_forward(panel, {k: MODELS[k] for k in ("dusuk_oynaklik", "kalite", "ridge_bilanco")}, 24)
        report = compare(scored)
        self.assertIn(report["selected"], ("kalite", "ridge_bilanco"))
        self.assertTrue(report["gate"]["passed"])

    def test_filing_models_skipped_without_filings(self):
        close, volume, market, sectors = market_data(days=1000, stocks=40)
        panel = build_panel(close, volume, market, sectors, month_end_sessions(close.index)[13:])
        scored = walk_forward(panel, None, 12)
        self.assertIn("momentum", scored)
        self.assertNotIn("deger", scored)


if __name__ == "__main__":
    unittest.main()
