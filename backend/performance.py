"""Yayınlanmış tahminlerin gerçek sonuçları. Saf hesaplama; ağ erişimi yoktur."""
from __future__ import annotations

from collections import defaultdict
from datetime import date

import pandas as pd

from backend.corporate_actions import spin_off_after, split_factor

BENCHMARK = "SPY"
GROUPS = ("STRONG", "NEUTRAL", "WEAK")


def expected_price(start: float, target: float, elapsed_months: float) -> float:
    return start * (target / start) ** (min(max(elapsed_months, 0), 12) / 12)


def closeness(actual: float, expected: float) -> float:
    return max(0.0, 100 - abs(actual - expected) / expected * 100) if expected > 0 else 0.0


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def _spearman(x: pd.Series, y: pd.Series) -> float | None:
    if len(x) < 10 or x.nunique() < 2:
        return None
    value = x.rank().corr(y.rank())
    return None if pd.isna(value) else round(float(value), 3)


def cohort_performance(forecast_date: str, forecasts: list[dict], rows: dict[str, dict],
                       prices: dict, actions: list[dict]) -> dict:
    sessions = [d for d in sorted(prices) if d > forecast_date]
    if not sessions:
        return {"forecast_date": forecast_date, "sessions": 0}
    last = sessions[-1]
    usable, excluded = [], []
    for f in forecasts:
        ticker = f["ticker"]
        if spin_off_after(actions, ticker, forecast_date, last):
            excluded.append({"ticker": ticker, "reason": "Şirket ayrılması"})
        elif ticker not in prices[last]:
            excluded.append({"ticker": ticker, "reason": "Güncel fiyat yok"})
        else:
            usable.append(f)
    returns = {f["ticker"]: (prices[last][f["ticker"]] * split_factor(actions, f["ticker"], forecast_date, last)
                             / f["start_price"] - 1) * 100 for f in usable}
    signal = {f["ticker"]: f.get("signal") or rows.get(f["ticker"], {}).get("ml_signal") or "NEUTRAL" for f in usable}
    benchmark_start = next((prices[d][BENCHMARK] for d in sorted(prices, reverse=True)
                            if d <= forecast_date and BENCHMARK in prices[d]), None)
    benchmark_end = prices[last].get(BENCHMARK)
    benchmark = round((benchmark_end / benchmark_start - 1) * 100, 2) if benchmark_start and benchmark_end else None
    average = _mean(returns.values())

    groups = []
    for name in GROUPS:
        values = [returns[t] for t in returns if signal[t] == name]
        if values:
            groups.append({"signal": name, "count": len(values), "mean_return_pct": _mean(values),
                           "median_return_pct": round(float(pd.Series(values).median()), 2),
                           "vs_average_pct": round(_mean(values) - average, 2),
                           "beat_average_rate_pct": round(sum(v > average for v in values) / len(values) * 100, 1)})

    series = []
    for day in sessions:
        point = {"date": day}
        buckets = defaultdict(list)
        for f in usable:
            price = prices[day].get(f["ticker"])
            if price is not None:
                change = (price * split_factor(actions, f["ticker"], forecast_date, day) / f["start_price"] - 1) * 100
                buckets[signal[f["ticker"]]].append(change)
                buckets["ALL"].append(change)
        for name in GROUPS + ("ALL",):
            point[name] = _mean(buckets[name])
        price = prices[day].get(BENCHMARK)
        point[BENCHMARK] = round((price / benchmark_start - 1) * 100, 2) if price and benchmark_start else None
        series.append(point)

    frame = pd.DataFrame({"ret": returns})
    frame["prediction"] = pd.Series({f["ticker"]: f.get("score", f.get("predicted_return_12m_pct")) for f in usable})
    frame["sector"] = pd.Series({t: rows.get(t, {}).get("sector_sp500", "?") for t in returns})
    frame = frame.dropna()
    relative = frame["ret"] - frame.groupby("sector")["ret"].transform("mean")
    elapsed = (date.fromisoformat(last) - date.fromisoformat(forecast_date)).days / 30.4375
    with_target = [f for f in usable if f.get("ml_target_price_12m")]
    model_fit = [closeness(f["start_price"] * (1 + returns[f["ticker"]] / 100),
                           expected_price(f["start_price"], f["ml_target_price_12m"], elapsed)) for f in with_target]
    naive_fit = [closeness(f["start_price"] * (1 + returns[f["ticker"]] / 100), f["start_price"]) for f in with_target]
    top, bottom = frame.nlargest(20, "prediction")["ret"], frame.nsmallest(20, "prediction")["ret"]
    return {
        "forecast_date": forecast_date, "model_version": forecasts[0].get("model_version", "2.0"),
        "last_session": last, "sessions": len(sessions), "elapsed_months": round(elapsed, 1),
        "count": len(usable), "excluded": excluded, "average_return_pct": average,
        "benchmark_return_pct": benchmark, "groups": groups,
        "rank_ic": _spearman(frame["prediction"], frame["ret"]),
        "sector_neutral_ic": _spearman(frame["prediction"], relative),
        "top20_return_pct": _mean(top), "bottom20_return_pct": _mean(bottom),
        "model_closeness_pct": _mean(model_fit), "no_change_closeness_pct": _mean(naive_fit),
        "series": series,
    }


def weekly_summary(rows: dict[str, dict], prices: dict, actions: list[dict]) -> dict | None:
    days = sorted(prices)
    if len(days) < 6:
        return None
    last = days[-1]
    limit = (pd.Timestamp(last) - pd.Timedelta(days=7)).date().isoformat()
    base = max((d for d in days if d <= limit), default=days[0])
    changes = {}
    for ticker, price in prices[last].items():
        old = prices[base].get(ticker)
        if old and ticker != BENCHMARK and ticker in rows and not spin_off_after(actions, ticker, base, last):
            changes[ticker] = round((price * split_factor(actions, ticker, base, last) / old - 1) * 100, 2)
    sectors = defaultdict(list)
    for ticker, change in changes.items():
        sectors[rows[ticker].get("sector_sp500", "?")].append(change)
    ordered = sorted(changes.items(), key=lambda kv: kv[1])
    entry = lambda kv: {"ticker": kv[0], "company_name": rows[kv[0]]["company_name"], "change_pct": kv[1]}
    return {"from": base, "to": last, "average_pct": _mean(changes.values()),
            "advancers": sum(v > 0 for v in changes.values()), "decliners": sum(v < 0 for v in changes.values()),
            "gainers": [entry(x) for x in ordered[::-1][:5]], "losers": [entry(x) for x in ordered[:5]],
            "sectors": sorted(({"sector": s, "change_pct": _mean(v)} for s, v in sectors.items()),
                              key=lambda x: -x["change_pct"])}


def build_performance(forecasts: list[dict], rows: list[dict], prices: dict, actions: list[dict], stamp: str) -> dict:
    by_ticker = {r["ticker"]: r for r in rows}
    cohorts = defaultdict(list)
    for f in forecasts:
        cohorts[f["forecast_date"]].append(f)
    return {"generated_from_data_stamp": stamp, "last_session": max(prices),
            "cohorts": [cohort_performance(d, cohorts[d], by_ticker, prices, actions) for d in sorted(cohorts, reverse=True)],
            "weekly": weekly_summary(by_ticker, prices, actions)}
