"""Kâr tahmini değişimi: ayda bir kayıt ve sonrasındaki gerçek sonuç.

Tahmin değişiminin ücretsiz geçmişi yok. Bu yüzden bugünden itibaren kaydedilir ve canlı ölçülür.
Kayıtlar sonradan değiştirilmez.
"""
from __future__ import annotations

import csv
from pathlib import Path

from backend.corporate_actions import spin_off_after, split_factor

DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "estimates"
FIELDS = ("ticker", "start_price", "eps_next_year", "eps_change_30d_pct", "eps_change_90d_pct", "eps_up_30d", "eps_down_30d")
MIN_COMPANIES = 300
SHARE = 0.20


def save_snapshot(rows: list[dict], prices: dict, session: str, directory: Path = DIRECTORY) -> bool:
    if any(p.stem[:7] == session[:7] for p in directory.glob("*.csv")):
        return False
    usable = [r | {"start_price": prices[session].get(r["ticker"])} for r in rows if r.get("eps_change_30d_pct") is not None]
    usable = [r for r in usable if r["start_price"]]
    if len(usable) < MIN_COMPANIES:
        return False
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{session}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(usable, key=lambda r: r["ticker"]))
    return True


def track_estimates(prices: dict, actions: list[dict], directory: Path = DIRECTORY) -> list[dict]:
    """Tahmini en çok yükselen ve düşen beşte birlik grupların o günden bugüne getirisi."""
    last, out = max(prices), []
    for path in sorted(directory.glob("*.csv"), reverse=True):
        day = path.stem
        with path.open(encoding="utf-8", newline="") as handle:
            rows = sorted(csv.DictReader(handle), key=lambda r: float(r["eps_change_30d_pct"]))
        returns = {}
        for r in rows:
            price = prices[last].get(r["ticker"])
            if price and not spin_off_after(actions, r["ticker"], day, last):
                returns[r["ticker"]] = (price * split_factor(actions, r["ticker"], day, last) / float(r["start_price"]) - 1) * 100
        size = int(len(rows) * SHARE)
        average = lambda group: (lambda v: round(sum(v) / len(v), 2) if v else None)([returns[r["ticker"]] for r in group if r["ticker"] in returns])
        out.append({"date": day, "last_session": last, "count": len(returns), "group_size": size,
                    "raised_return_pct": average(rows[-size:]) if last > day else None,
                    "lowered_return_pct": average(rows[:size]) if last > day else None,
                    "average_return_pct": average(rows) if last > day else None})
    return out
