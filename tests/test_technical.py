import json
import unittest

import numpy as np
import pandas as pd

from ml.technical import METHODS, TERMS, WINDOWS, all_signals, current_signals, fibonacci, scoreboard, signals


def bars(days=900, stocks=12, seed=0, drift=0.0003):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2018-01-01", periods=days)
    names = [f"S{i}" for i in range(stocks)]
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.018, (days, stocks)), axis=0))
    start = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.006, close.shape))
    high = np.maximum(start, close) * np.exp(np.abs(rng.normal(0, 0.007, close.shape)))
    low = np.minimum(start, close) * np.exp(-np.abs(rng.normal(0, 0.007, close.shape)))
    volume = rng.lognormal(13, 0.4, close.shape)
    return {k: pd.DataFrame(v, index, names) for k, v in zip(("Open", "High", "Low", "Close", "Volume"), (start, high, low, close, volume))}


class SignalTests(unittest.TestCase):
    def test_every_method_fires_both_ways_and_never_looks_ahead(self):
        data = bars(1300, 20)
        full = all_signals(data)
        cut = 1004  # cuma: haftalık çubuk tamam
        self.assertEqual(data["Close"].index[cut].weekday(), 4)
        part = all_signals({k: v.iloc[:cut + 1] for k, v in data.items()})
        for term in ("ay", "uc_ay"):
            for name in METHODS:
                np.testing.assert_array_equal(full[term][name][:cut + 1], part[term][name], f"{term} {name}")
        for name, table in full["ay"].items():
            self.assertTrue((table > 0).any() and (table < 0).any(), name)

    def test_open_week_gives_no_weekly_signal(self):
        data = bars(1002)
        self.assertLess(data["Close"].index[-1].weekday(), 4)
        self.assertFalse(any(t[-1].any() for t in all_signals(data)["uc_ay"].values()))

    def test_fibonacci_bounce(self):
        # 100'den 120'ye çıkış; %50 düzeyi 110. 109'a inip dönünce sinyal, %61,8 düzeyine (107,6) değmez.
        c = np.concatenate([np.linspace(110, 100, 8), np.linspace(101, 120, 20), np.linspace(118, 109, 8), np.linspace(110.5, 116, 6)])
        self.assertEqual([s for _, s in fibonacci(c, c, c, 0.5)], [1])
        self.assertEqual(fibonacci(c, c, c, 0.618), [])
        mirrored = 220 - c
        self.assertEqual([s for _, s in fibonacci(mirrored, mirrored, mirrored, 0.5)], [-1])


class ScoreTests(unittest.TestCase):
    def test_counts_match_a_direct_recount(self):
        data = bars(800, 6)
        close, found = data["Close"], all_signals(data)
        board = scoreboard(close, found)
        json.dumps(board, allow_nan=False)
        m = list(METHODS).index("macd")
        for term, info in TERMS.items():
            h, table, prices = info["days"], found[term]["macd"][:, 2], close["S2"].to_numpy()
            total = right = 0
            for i in range(len(prices)):
                end = i + 1 + h
                if table[i] and len(prices) - 252 <= end < len(prices):
                    total += 1
                    right += (prices[end] - prices[i + 1]) * table[i] > 0
            self.assertEqual(board["stocks"]["S2"][term]["1y"][3 * m:3 * m + 2], [total, right], term)

    def test_noise_past_accuracy_does_not_persist(self):
        data = bars(2700, 60, seed=4, drift=0)
        board = scoreboard(data["Close"], all_signals(data))
        test = board["best_pick_test"]["hafta"]["1y"]
        self.assertGreater(test["past_pct"], 65)
        self.assertLess(abs(test["next_pct"] - 50), 4)
        self.assertFalse(any(x["reliable"] for t in board["ranking"].values() for x in t["5y"]))

    def test_current_signals(self):
        data = bars(700)
        found = all_signals(data)
        now = current_signals(data["Close"].index, data["Close"].columns, found)
        first = next(iter(now.values()))[0]
        self.assertIn(first[0], METHODS)
        self.assertIn(first[2], (-1, 1))
        self.assertEqual(set(WINDOWS), {"3a", "6a", "1y", "5y"})


if __name__ == "__main__":
    unittest.main()
