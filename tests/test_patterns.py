import unittest

import numpy as np
import pandas as pd

from ml.features import build_panel, month_end_sessions
from ml.models import MODELS
from ml.patterns import add_reports, PATH_FEATURES, PATTERNS, chart_features, detect, scan, swings
from tests.test_ml import market_data


def table(values):
    close = pd.DataFrame({"X": np.asarray(values, float)}, pd.bdate_range("2020-01-01", periods=len(values)))
    return close, close * 0 + 1e6


def line(*points, step=10):
    return np.concatenate([np.linspace(a, b, step, endpoint=False) for a, b in zip(points, points[1:])] + [[points[-1]]])


class DetectionTests(unittest.TestCase):
    def days(self, values, name):
        return np.flatnonzero(detect(*table(values))[name][:, 0])

    def test_two_and_three_separate_drops(self):
        values = line(100, 88, 100, 87, 99, 86, 95)
        self.assertEqual(len(self.days(values, "iki_ayri_dusus")), 1)
        self.assertEqual(len(self.days(values, "uc_ayri_dusus")), 1)
        second, third = self.days(values, "iki_ayri_dusus")[0], self.days(values, "uc_ayri_dusus")[0]
        self.assertTrue(20 < second <= 30 and 40 < third <= 50)
        self.assertEqual(len(self.days(line(100, 88, 100), "iki_ayri_dusus")), 0)

    def test_consecutive_drops(self):
        values = line(100, 89, 78, 69)
        self.assertEqual(len(self.days(values, "ust_uste_iki_dusus")), 1)
        self.assertEqual(len(self.days(values, "ust_uste_uc_dusus")), 1)
        self.assertEqual(len(self.days(line(100, 89, 100, 89), "ust_uste_iki_dusus")), 0)

    def test_shapes(self):
        self.assertGreater(len(self.days(line(120, 100, 112, 100.5, 125), "cift_dip")), 0)
        self.assertGreater(len(self.days(line(80, 100, 90, 100, 75), "cift_tepe")), 0)
        self.assertGreater(len(self.days(line(80, 100, 90, 112, 90, 100, 75), "omuz_bas_omuz")), 0)
        self.assertGreater(len(self.days(line(120, 100, 110, 88, 110, 100, 125), "ters_omuz_bas_omuz")), 0)
        self.assertEqual(len(self.days(line(100, 150), "cift_dip")), 0)

    def test_no_look_ahead(self):
        close, volume, _, _ = market_data(days=700, stocks=15)
        full, cut = detect(close, volume), detect(close[:500], volume[:500])
        for name in PATTERNS:
            np.testing.assert_array_equal(full[name][:500], cut[name], name)
        day = [close.index[480]]
        pd.testing.assert_frame_equal(chart_features(close, day), chart_features(close[:481], day))

    def test_swings_alternate(self):
        sides = [s[1] for s in swings(line(100, 80, 100, 80, 100), 0.1)]
        self.assertEqual(sides, [-1, 1, -1, 1])


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.close, _ = table(line(100, 88, 100, 87, 99, 120, step=20))
        self.index = self.close.index
        ends = [730000 + 91 * k for k in range(4)]
        self.filings = pd.DataFrame({"ticker": "X", "filed": self.index[[5, 30, 58, 60]], "net_income_q_end": [ends[0], ends[1], ends[2], ends[2]],
                                     "net_income_q": [120.0, 130, 140, 1], "net_income_q_prior": [100.0, 100, 100, 100]})

    def test_events_start_the_session_after_filing_and_restatements_are_ignored(self):
        out = add_reports(detect(self.close, self.close), self.close, self.filings, None)
        self.assertEqual(np.flatnonzero(out["rapor_kar_artisi"][:, 0]).tolist(), [6, 31, 59])
        self.assertEqual(np.flatnonzero(out["uc_ceyrek_artis"][:, 0]).tolist(), [59])
        self.assertFalse(out["rapor_kar_dususu"].any())

    def test_chart_and_report_combination(self):
        found = detect(self.close, self.close)
        out = add_reports(found, self.close, self.filings, None)
        self.assertEqual(found["iki_ayri_dusus"].sum(), 1)
        self.assertEqual(out["iki_ayri_dusus+kar_artiyor"].sum(), 1)
        self.assertEqual(out["iki_ayri_dusus+kar_dusuyor"].sum(), 0)

    def test_cheap_condition_uses_last_known_month(self):
        day = self.index[45]
        monthly = pd.DataFrame({"date": day, "ticker": ["X", "Y", "Z"], "earnings_yield": [.2, .1, .0], "fcf_yield": [.2, .1, .0]})
        found = {name: np.ones(self.close.shape, bool) for name in PATTERNS}
        cheap = add_reports(found, self.close, self.filings, monthly)["yillik_dip+ucuz"][:, 0]
        self.assertEqual((cheap[:45].any(), cheap[45], cheap[-1]), (False, True, False))


class ScanTests(unittest.TestCase):
    def test_noise_is_rejected(self):
        confirmed = sum(scan(*market_data(seed=s, days=2600, stocks=60)[:2])["confirmed"] for s in range(4))
        self.assertLessEqual(confirmed, 1)

    def test_planted_rebound_is_confirmed(self):
        rng = np.random.default_rng(3)
        days, stocks = 2800, 60
        steps = rng.normal(0, 0.025, (days, stocks))
        prices = np.zeros((days, stocks))
        for j in range(stocks):
            level, boost, path = 100.0, 0, [100.0] * 6
            for i in range(days):
                level *= np.exp(steps[i, j] + (0.004 if boost > 0 else -0.0004))
                boost -= 1
                path.append(level)
                if boost < -30 and level / path[-6] - 1 <= -0.10:
                    boost = 25
                prices[i, j] = level
        close = pd.DataFrame(prices, pd.bdate_range("2014-01-01", periods=days), [f"S{i}" for i in range(stocks)])
        report = scan(close, close * 0 + 1e6)
        verdict = {(r["name"], r["horizon_days"]): r["verdict"] for r in report["patterns"]}
        self.assertEqual(verdict["sert_dusus", 21], "dogrulandi")

    def test_chart_models_run(self):
        close, volume, market, sectors = market_data(days=900, stocks=40)
        dates = month_end_sessions(close.index)[13:]
        panel = build_panel(close, volume, market, sectors, dates, charts=chart_features(close, dates))
        self.assertFalse(panel[PATH_FEATURES].isna().any().any())
        train = panel[panel["target"].notna()]
        for name in ("benzer_grafik", "grafik_agac"):
            self.assertEqual(len(MODELS[name]().fit(train).predict(panel)), len(panel))


if __name__ == "__main__":
    unittest.main()
