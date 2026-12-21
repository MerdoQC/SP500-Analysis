"""Aylık iş: modelleri baştan sınar, eşiği geçeni kullanır, temel veriyi ve puanları yeniler.

Eşiği geçen model yoksa seçilen aday "gölge" olarak kaydedilir: sonucu izlenir,
puana ve sinyallere girmez.
"""
from __future__ import annotations

import io
import json
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from backend.corporate_actions import load_actions, merge_actions, save_actions
from backend.fundamentals import fetch_all, value_companies
from backend.market_calendar import is_session_complete
from backend.price_store import load_prices, save_prices
from backend.update_data import (DATA_DIR, FORECAST_FILE, HISTORY_START, LATEST_JSON, detected_splits, download_market,
                                 merge_sessions, publish, refresh_rows, to_traded_prices, write_atomic)
from ml.evaluate import compare, walk_forward
from ml.features import HORIZON, MIN_HISTORY, build_panel, month_end_sessions
from ml.models import MODELS

MEMBERS_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
               "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
REPORT = DATA_DIR / "model_report.json"
VERSION = "3.0"
YEARS = 13
HEADERS = {"User-Agent": "Mozilla/5.0 (SP500-Analysis)"}


def current_universe() -> pd.DataFrame:
    response = requests.get(WIKI_URL, headers=HEADERS, timeout=30)
    response.raise_for_status()
    table = pd.read_html(io.StringIO(response.text))[0].rename(columns={
        "Symbol": "ticker", "Security": "company_name", "GICS Sector": "sector_sp500", "GICS Sub-Industry": "industry_sp500"})
    if not 490 <= len(table) <= 510:
        raise RuntimeError(f"Endeks listesi beklenmedik boyutta: {len(table)}")
    table["yf_ticker"] = table["ticker"].str.replace(".", "-", regex=False)
    return table[["ticker", "yf_ticker", "company_name", "sector_sp500", "industry_sp500"]]


def historical_members():
    response = requests.get(MEMBERS_URL, headers=HEADERS, timeout=60)
    response.raise_for_status()
    table = pd.read_csv(io.StringIO(response.text), parse_dates=["date"]).sort_values("date")
    sets = [frozenset(x.replace(".", "-").split(",")) for x in table["tickers"]]
    dates = pd.DatetimeIndex(table["date"])
    return lambda day: sets[max(dates.searchsorted(pd.Timestamp(day), side="right") - 1, 0)], dates, sets


def download_history(symbols: list[str], start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    import yfinance as yf

    closes, volumes = [], []
    for i in range(0, len(symbols), 100):
        raw = yf.download(symbols[i:i + 100], start=start, auto_adjust=True, progress=False, threads=True)
        closes.append(raw["Close"])
        volumes.append(raw["Volume"])
        time.sleep(2)
    close, volume = pd.concat(closes, axis=1), pd.concat(volumes, axis=1)
    complete = [is_session_complete(d.date()) for d in close.index]
    return close.loc[complete].dropna(axis=1, how="all"), volume.loc[complete]


def research(close, volume, market, sectors, members, min_train_months=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dates = [d for d in month_end_sessions(close.index) if close.index.get_loc(d) >= MIN_HISTORY]
    panel = build_panel(close, volume, market, sectors, pd.DatetimeIndex(dates), members)
    scored = walk_forward(panel, **({"min_train_months": min_train_months} if min_train_months else {}))
    return panel, scored, compare(scored)


def predict_latest(panel, close, volume, market, sectors, tickers, model_name, as_of) -> pd.DataFrame:
    """Araştırmada kullanılan özellik kodunun aynısını son seansa uygular."""
    model = MODELS[model_name]().fit(panel[panel["target"].notna()])
    today = build_panel(close, volume, market, sectors, pd.DatetimeIndex([as_of]), lambda _: tickers)
    today["score"] = model.predict(today)
    today["percentile"] = today["score"].rank(pct=True) * 100
    today["signal"] = "NEUTRAL"
    today.loc[today["percentile"] >= 80, "signal"] = "STRONG"
    today.loc[today["percentile"] <= 20, "signal"] = "WEAK"
    return today.set_index("ticker")


def outperform_rates(scored: pd.DataFrame, name: str) -> dict[int, float]:
    """Her onda birlik dilimin, eğitim dışı tahminlerde sektörünü geçme oranı."""
    frame = scored[scored["relative_return"].notna()].copy()
    frame["bin"] = (frame.groupby("date")[name].rank(pct=True) * 10).clip(upper=9.999).astype(int)
    return (frame["relative_return"].gt(0).groupby(frame["bin"]).mean() * 100).round(1).to_dict()


def merge_forecasts(existing: list[dict], new: list[dict]) -> list[dict]:
    """Ayda tek tahmin serisi; yayınlanmış tahmin değiştirilmez."""
    seen = {(f["ticker"], f["forecast_date"][:7]) for f in existing}
    return existing + [f for f in new if (f["ticker"], f["forecast_date"][:7]) not in seen]


def main() -> None:
    now = datetime.now(timezone.utc)
    universe = current_universe()
    members, dates, sets = historical_members()
    start = (pd.Timestamp(now.date()) - pd.DateOffset(years=YEARS)).normalize()
    past = set().union(*(s for d, s in zip(dates, sets) if d >= start)) | members(start)
    symbols = sorted(past | set(universe["yf_ticker"]) | {"SPY"})
    close, volume = download_history(symbols, start.date().isoformat())
    if "SPY" not in close or len(set(universe["yf_ticker"]) & set(close)) < 0.9 * len(universe):
        raise RuntimeError("Fiyat geçmişi eksik indi; yayındaki model korunuyor")
    market = close.pop("SPY")
    volume = volume.reindex(columns=close.columns)
    sectors = universe.set_index("yf_ticker")["sector_sp500"].to_dict()
    panel, scored, report = research(close, volume, market, sectors, members)
    covered = panel.groupby("date").size() / pd.Series({d: len(members(d)) for d in panel["date"].unique()})
    passed = report["gate"]["passed"]
    as_of = close.index[-1]
    latest = predict_latest(panel, close, volume, market, sectors, set(universe["yf_ticker"]), report["selected"], as_of)
    rates = outperform_rates(scored, report["selected"])

    old = {r["ticker"]: r for r in json.loads(LATEST_JSON.read_text(encoding="utf-8"))}
    fetched, failed = fetch_all(universe["yf_ticker"].tolist())
    fresh = len(fetched) >= 0.8 * len(universe)
    fundamentals = {r["yf_ticker"]: r for r in value_companies(fetched, sectors)} if fresh else {}
    session = as_of.date().isoformat()
    quotes = {r["yf_ticker"]: r["quote_price"] for r in fetched}
    rows = []
    for base in universe.to_dict("records"):
        symbol = base["yf_ticker"]
        item = {**old.get(base["ticker"], {}), **base}
        if symbol in fundamentals:
            item.update(fundamentals[symbol])
            item.update(targets_as_of=session, targets_price=quotes[symbol], applied_actions=[], targets_invalid_reason=None)
        if symbol in latest.index:
            p = latest.loc[symbol]
            for window, name in (("ret_3m", "return_3m_pct"), ("ret_6m", "return_6m_pct"), ("vol_12m", "volatility_12m_pct")):
                item[name] = round(float(p[f"raw_{window}"]) * 100, 2)
            window = close[symbol].dropna().tail(252)
            item["return_12m_pct"] = round((window.iloc[-1] / window.iloc[0] - 1) * 100, 2)
            item["max_drawdown_12m_pct"] = round(float((window / window.cummax() - 1).min()) * 100, 2)
        for name in ("ml_predicted_return_12m_pct", "ml_target_price_12m", "ml_start_price", "ml_maturity_date",
                     "ml_signal", "ml_score", "ml_rank_percentile", "ml_outperform_probability_pct"):
            item[name] = None
        if passed and symbol in latest.index:
            percentile = float(latest.loc[symbol, "percentile"])
            item.update(ml_signal=latest.loc[symbol, "signal"], ml_rank_percentile=round(percentile, 2), ml_score=round(percentile, 2),
                        ml_outperform_probability_pct=rates.get(min(int(percentile / 10), 9)))
        item.update(ml_status="VALIDATED" if passed else "NOT_VALIDATED", ml_model_version=VERSION, ml_forecast_date=session)
        rows.append(item)

    prices, actions = load_prices(), load_actions()
    names = universe.set_index("yf_ticker")["ticker"].to_dict()
    added = {symbol: name for symbol, name in names.items() if name not in old}
    if added:  # endekse yeni girenlerin fiyat geçmişi
        recent, splits = download_market(sorted(added), HISTORY_START)
        prices = merge_sessions(prices, to_traded_prices(recent, splits), added, now)
        actions = merge_actions(actions, detected_splits(splits, added))
        save_prices(prices)
        save_actions(actions)
    if session not in prices:
        raise RuntimeError(f"{session} fiyatları arşivde yok; önce günlük güncelleme çalışmalı")
    stamp = now.isoformat()
    new = [{"forecast_id": f"{names[s]}_{session}", "ticker": names[s], "forecast_date": session,
            "maturity_date": (as_of + pd.offsets.BDay(HORIZON)).date().isoformat(), "start_price": prices[session][names[s]],
            "score": round(float(p["score"]), 5), "signal": p["signal"], "model_version": VERSION if passed else f"{VERSION} (gölge)",
            "status": "ACTIVE" if passed else "SHADOW"}
           for s, p in latest.iterrows() if names[s] in prices[session]]
    forecasts = merge_forecasts(json.loads(FORECAST_FILE.read_text(encoding="utf-8")), new)
    report.update({"version": VERSION, "status": "validated" if passed else "not_validated", "generated_at": stamp, "horizon_sessions": HORIZON,
                   "data": {"source": "Yahoo Finance, tarihsel S&P 500 üyeliği", "panel_rows": len(panel), "months": int(panel["date"].nunique()),
                            "mean_member_coverage_pct": round(float(covered.mean() * 100), 1),
                            "min_member_coverage_pct": round(float(covered.min() * 100), 1),
                            "note": "Yahoo'da artık bulunmayan eski üyeler eksiktir; hayatta kalma yanlılığı azalır ama bitmez."},
                   "fundamentals_failed": failed, "fundamentals_refreshed": fresh})
    write_atomic(FORECAST_FILE, json.dumps(forecasts, ensure_ascii=False, indent=1))
    write_atomic(REPORT, json.dumps(report, ensure_ascii=False, indent=1))
    publish(refresh_rows(rows, prices, actions, stamp), prices, actions, stamp)
    print(json.dumps({"seçilen": report["selected"], "eşik": report["gate"], "temel veri alınamayan": len(failed)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
