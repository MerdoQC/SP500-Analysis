import json
import unittest

import numpy as np
import pandas as pd

from backend.fundamentals import fetch_all, value_companies
from backend.scoring import BASE_WEIGHTS, score_rows, scoring_upsides, weights
from ml.evaluate import OVERLAP, compare, newey_west_t, split_dates, walk_forward
from ml.features import FEATURES, build_panel, month_end_sessions
from ml.models import MODELS
from ml.monthly import merge_forecasts, outperform_rates, predict_latest


def market_data(signal=0.0, days=2700, stocks=80, seed=0):
    """Yapay piyasa. signal > 0 ise düşük oynaklıklı hisseler gerçekten daha çok kazanır."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-01", periods=days)
    names = [f"S{i:03d}" for i in range(stocks)]
    common = rng.normal(0.0003, 0.008, days)[:, None]
    vol = rng.uniform(0.008, 0.03, stocks)
    drift = -signal * (vol - vol.mean())
    close = pd.DataFrame(100 * np.exp(np.cumsum(common + drift + rng.normal(0, 1, (days, stocks)) * vol, axis=0)), index, names)
    volume = pd.DataFrame(rng.lognormal(13, 0.3, (days, stocks)), index, names)
    return close, volume, close.mean(axis=1), {n: f"Sektör{i % 4}" for i, n in enumerate(names)}


FAST = {k: MODELS[k] for k in ("momentum", "dusuk_oynaklik", "ridge_sira")}


class LeakageTests(unittest.TestCase):
    def test_features_ignore_the_future(self):
        close, volume, market, sectors = market_data(days=600)
        day = close.index[400]
        base = build_panel(close, volume, market, sectors, pd.DatetimeIndex([day]))
        changed = close.copy()
        changed.iloc[401:] *= 7
        after = build_panel(changed, volume, changed.mean(axis=1), sectors, pd.DatetimeIndex([day]))
        pd.testing.assert_frame_equal(base[FEATURES], after[FEATURES])

    def test_live_features_match_training_features(self):
        close, volume, market, sectors = market_data(days=600)
        day = close.index[450]
        trained = build_panel(close, volume, market, sectors, pd.DatetimeIndex([close.index[300], day]))
        live = build_panel(close[:451], volume[:451], market[:451], sectors, pd.DatetimeIndex([day]))
        pd.testing.assert_frame_equal(trained[trained["date"] == day][FEATURES].reset_index(drop=True), live[FEATURES])

    def test_training_never_uses_unknown_outcomes(self):
        close, volume, market, sectors = market_data(days=1500)
        panel = build_panel(close, volume, market, sectors, month_end_sessions(close.index)[13:])
        pairs = []

        class Spy:
            def fit(self, frame):
                self.last_outcome = frame["outcome_date"].max()
                return self

            def predict(self, frame):
                pairs.append((self.last_outcome, frame["date"].iloc[0]))
                return np.zeros(len(frame))

        walk_forward(panel, {"spy": Spy}, 12)
        self.assertGreater(len(pairs), 20)
        for last_outcome, predicted_on in pairs:
            self.assertLessEqual(last_outcome, predicted_on)

    def test_incomplete_month_is_excluded(self):
        index = pd.bdate_range("2026-01-01", "2026-03-10")
        self.assertEqual(month_end_sessions(index)[-1], pd.Timestamp("2026-02-27"))


class SelectionTests(unittest.TestCase):
    def run_case(self, signal, seed):
        close, volume, market, sectors = market_data(signal=signal, seed=seed)
        panel = build_panel(close, volume, market, sectors, month_end_sessions(close.index)[13:])
        scored = walk_forward(panel, FAST, 24)
        return panel, scored, compare(scored), (close, volume, market, sectors)

    def test_real_signal_passes_and_predicts(self):
        panel, scored, report, data = self.run_case(0.06, 1)
        self.assertTrue(report["gate"]["passed"], report["gate"])
        latest = predict_latest(panel, *data, set(data[0].columns), report["selected"], data[0].index[-1])
        self.assertEqual(len(latest), 80)
        self.assertEqual((latest["signal"] == "WEAK").sum(), 16)
        rates = outperform_rates(scored, report["selected"])
        self.assertGreater(rates[9], rates[0])
        json.dumps(report, allow_nan=False)

    def test_noise_rarely_passes(self):
        passed = sum(self.run_case(0.0, seed)[2]["gate"]["passed"] for seed in range(10, 22))
        self.assertLessEqual(passed, 2)

    def test_periods_do_not_overlap(self):
        _, scored, _, _ = self.run_case(0.0, 3)
        selection, holdout = split_dates(scored)
        dates = sorted(scored.loc[scored["relative_return"].notna(), "date"].unique())
        self.assertGreaterEqual(dates.index(holdout[0]) - dates.index(selection[-1]), OVERLAP)

    def test_t_stat_penalizes_overlap(self):
        x = np.repeat(np.random.default_rng(0).normal(0.05, 0.1, 30), 3)
        self.assertLess(newey_west_t(x, 2), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


class ScoringTests(unittest.TestCase):
    def test_weights(self):
        self.assertEqual(weights(True), BASE_WEIGHTS)
        off = weights(False)
        self.assertEqual(off["ml_score"], 0)
        self.assertAlmostEqual(sum(off.values()), 1, places=5)

    def test_unvalidated_ml_cannot_change_scores(self):
        rng = np.random.default_rng(0)
        fields = ["fundamental_upside_pct", "analyst_upside_pct", "fcf_yield_pct", "roe_pct", "volatility_12m_pct"]
        rows = [{"ticker": f"T{i}", "sector_sp500": "Tech", "price_status": "STALE" if i == 5 else "OK", "ml_score": float(i),
                 **{f: float(rng.normal()) for f in fields}} for i in range(40)]
        a = {r["ticker"]: r for r in score_rows(rows, False)}
        b = {r["ticker"]: r for r in score_rows([r | {"ml_score": 99.0} for r in rows], False)}
        self.assertEqual([a[t]["final_score"] for t in a], [b[t]["final_score"] for t in a])
        self.assertIsNone(a["T5"]["sp500_rank"])

    def test_old_targets_do_not_reward_falling_prices(self):
        base = {"targets_as_of": "2026-09-07", "targets_price": 100.0, "analyst_target_price": 120.0,
                "fundamental_target_price": 110.0, "analyst_upside_pct": 140.0, "fundamental_upside_pct": 120.0}
        self.assertAlmostEqual(scoring_upsides(base, "2026-12-16")["analyst_upside_pct"], 20.0)
        self.assertEqual(scoring_upsides(base, "2026-09-30")["analyst_upside_pct"], 140.0)

    def test_published_forecast_is_immutable(self):
        old = [{"ticker": "A", "forecast_date": "2027-01-04", "signal": "WEAK"}]
        merged = merge_forecasts(old, [{"ticker": "A", "forecast_date": "2027-01-20", "signal": "STRONG"},
                                       {"ticker": "A", "forecast_date": "2027-02-02", "signal": "STRONG"}])
        self.assertEqual([f["signal"] for f in merged], ["WEAK", "STRONG"])


class FundamentalTests(unittest.TestCase):
    def test_valuation_and_failures(self):
        def fake(symbol):
            if symbol == "BAD":
                raise ValueError
            return {"yf_ticker": symbol, "quote_price": 100.0, "market_cap": 1000.0, "ebitda": 100.0 if symbol != "C" else -5.0,
                    "free_cash_flow": 50.0, "net_debt": 100.0, "ev_ebitda": 11.0, "forward_eps": 5.0, "forward_pe": 20.0,
                    "fcf_yield_pct": 5.0}
        rows, failed = fetch_all(["A", "B", "C", "BAD"], fake, 0)
        out = {r["yf_ticker"]: r for r in value_companies(rows, {s: "Tech" for s in "ABC"})}
        self.assertEqual(failed, ["BAD"])
        self.assertEqual(out["A"]["fundamental_target_mean"], 100.0)
        self.assertEqual(out["C"]["valuation_method_count"], 2)
        self.assertIsNone(out["C"]["target_price_ev_ebitda"])


if __name__ == "__main__":
    unittest.main()
