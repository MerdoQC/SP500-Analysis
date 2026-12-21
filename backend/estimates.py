"""Aylık kayıtlar ve sonraki gerçek sonuçları: genel puan ve kâr tahmini değişimi.

Kayıtlar sonradan değiştirilmez. Getiri, kaydın alındığı seanstan SONRAKİ ilk kapanıştan
başlar; böylece kayıt sırasında bilinen hiçbir fiyat hareketi sonuca karışmaz.
"""
from __future__ import annotations

import csv
from pathlib import Path

from backend.corporate_actions import spin_off_after, split_factor

DATA = Path(__file__).resolve().parents[1] / "data"
ESTIMATES, SCORES = DATA / "estimates", DATA / "scores"
ESTIMATE_FIELDS = ("ticker", "eps_next_year", "eps_change_30d_pct", "eps_change_90d_pct", "eps_up_30d", "eps_down_30d")
SCORE_FIELDS = ("ticker", "final_score", "final_category", "method")
MIN_COMPANIES = 300
SHARE = 0.20
TOP = 25
BENCHMARK = "SPY"


def _save(rows: list[dict], fields, session: str, directory: Path) -> bool:
    if len(rows) < MIN_COMPANIES or any(p.stem[:7] == session[:7] for p in directory.glob("*.csv")):
        return False
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{session}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["ticker"]))
    return True


def save_snapshot(rows: list[dict], session: str, directory: Path = ESTIMATES) -> bool:
    return _save([r for r in rows if r.get("eps_change_30d_pct") is not None], ESTIMATE_FIELDS, session, directory)


def save_score_snapshot(rows: list[dict], session: str, directory: Path = SCORES) -> bool:
    ranked = [r | {"method": "yeni"} for r in rows if r.get("sp500_rank") is not None]
    return _save(ranked, SCORE_FIELDS, session, directory)


def _follow(path: Path, column: str, size, prices: dict, actions: list[dict]) -> dict:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = sorted((r for r in csv.DictReader(handle) if r[column]), key=lambda r: float(r[column]))
    last, day = max(prices), path.stem
    start = next((d for d in sorted(prices) if d > day), None)
    size = size if isinstance(size, int) else int(len(rows) * size)
    result = {"date": day, "method": rows[0].get("method"), "start_session": start, "last_session": last, "group_size": size,
              "top": None, "bottom": None, "average": None, "benchmark": None}
    if not start or start >= last:
        return result
    returns = {}
    for ticker in [r["ticker"] for r in rows] + [BENCHMARK]:
        first, now = prices[start].get(ticker), prices[last].get(ticker)
        if first and now and not spin_off_after(actions, ticker, start, last):
            returns[ticker] = (now * split_factor(actions, ticker, start, last) / first - 1) * 100
    mean = lambda group: (lambda v: round(sum(v) / len(v), 2) if v else None)([returns[r["ticker"]] for r in group if r["ticker"] in returns])
    benchmark = returns.get(BENCHMARK)
    return result | {"top": mean(rows[-size:]), "bottom": mean(rows[:size]), "average": mean(rows),
                     "benchmark": None if benchmark is None else round(benchmark, 2)}


def _named(item: dict, top: str, bottom: str) -> dict:
    out = {k: v for k, v in item.items() if k not in ("top", "bottom", "average", "benchmark")}
    return out | {top: item["top"], bottom: item["bottom"], "average_return_pct": item["average"], "benchmark_return_pct": item["benchmark"]}


def track_estimates(prices: dict, actions: list[dict], directory: Path = ESTIMATES) -> list[dict]:
    """Kâr tahmini en çok yükselen ve düşen beşte birlik gruplar."""
    return [_named(_follow(p, "eps_change_30d_pct", SHARE, prices, actions), "raised_return_pct", "lowered_return_pct")
            for p in sorted(directory.glob("*.csv"), reverse=True)]


def track_scores(prices: dict, actions: list[dict], directory: Path = SCORES) -> list[dict]:
    """Genel puanı en yüksek ve en düşük 25 hisse."""
    return [_named(_follow(p, "final_score", TOP, prices, actions), "top_return_pct", "bottom_return_pct")
            for p in sorted(directory.glob("*.csv"), reverse=True)]
