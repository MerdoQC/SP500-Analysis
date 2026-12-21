"""Ay başına tek CSV tutan fiyat arşivi (ham kapanış: seans tarihi, hisse, fiyat)."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

PRICE_DIR = Path(__file__).resolve().parents[1] / "data" / "prices"
Prices = dict[str, dict[str, float]]


def load_prices(directory: Path = PRICE_DIR) -> Prices:
    prices: Prices = {}
    for path in sorted(directory.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                prices.setdefault(row["date"], {})[row["ticker"]] = float(row["close"])
    return prices


def save_prices(prices: Prices, directory: Path = PRICE_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    months = defaultdict(list)
    for day in sorted(prices):
        for ticker in sorted(prices[day]):
            months[day[:7]].append((day, ticker, f"{prices[day][ticker]:.4f}".rstrip("0").rstrip(".")))
    for month, rows in months.items():
        with (directory / f"{month}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("date", "ticker", "close"))
            writer.writerows(rows)
