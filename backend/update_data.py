"""Günlük güncelleme: tamamlanmış seansları alır, kaçanları doldurur, bölünmeleri düzeltir."""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backend.corporate_actions import (apply_to_row, load_actions, merge_actions, save_actions,
                                       suspicious_moves)
from backend.estimates import save_score_snapshot, track_estimates, track_scores
from backend.market_calendar import is_session_complete
from backend.performance import build_performance
from backend.price_store import Prices, load_prices, save_prices
from backend.scoring import assess_fundamental, score_rows, weights

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SITE_DATA_DIR = ROOT / "docs"
LATEST_JSON = DATA_DIR / "latest_results.json"
FORECAST_FILE = DATA_DIR / "forecasts" / "forecasts.json"
BENCHMARK = "SPY"
HISTORY_START = "2026-09-01"
MIN_SUCCESS_RATIO = 0.80
STALE_AFTER_DAYS = 5
WRONG_DAY_SHARE = 0.20


class RefreshError(RuntimeError):
    pass


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def download_market(yf_tickers: list[str], start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kapanış ve bölünme tabloları (satır: seans, sütun: Yahoo kodu)."""
    import yfinance as yf

    raw = yf.download(yf_tickers, start=start, interval="1d", auto_adjust=False, actions=True,
                      progress=False, threads=True)
    if raw.empty:
        raise RefreshError("Yahoo Finance boş yanıt verdi; yayındaki veri korunuyor")
    close = raw["Close"]
    splits = raw["Stock Splits"] if "Stock Splits" in raw.columns.get_level_values(0) else close * 0
    return close, splits.fillna(0)


def to_traded_prices(close: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Yahoo geçmiş kapanışları sonraki bölünmelere göre küçültür; o günkü gerçek fiyata çevirir."""
    ratio = splits.reindex_like(close).fillna(0).where(lambda x: x > 0, 1.0)
    later = ratio.iloc[::-1].cumprod().iloc[::-1] / ratio
    return close * later


def detected_splits(splits: pd.DataFrame, symbols: dict[str, str]) -> list[dict]:
    found = []
    for yf_ticker in splits.columns:
        for day, ratio in splits[yf_ticker].items():
            if ratio and ratio > 0 and ratio != 1:
                found.append({"ticker": symbols.get(yf_ticker, yf_ticker),
                              "date": pd.Timestamp(day).date().isoformat(), "type": "split",
                              "ratio": float(ratio), "note": "Yahoo Finance'ten otomatik alındı"})
    return found


def merge_sessions(prices: Prices, close: pd.DataFrame, symbols: dict[str, str],
                   now: datetime | None = None) -> Prices:
    """Kapanmış seansları ekler. Arşivdeki gün, kaynaktan toplu halde sapıyorsa o gün düzeltilir.

    Tek tük farklar (sonradan düzeltilen kapanışlar) arşivdeki değeri değiştirmez.
    """
    merged = {day: dict(values) for day, values in prices.items()}
    for stamp, row in close.iterrows():
        session = pd.Timestamp(stamp).date()
        if not is_session_complete(session, now):
            continue
        valid = {symbols[c]: round(float(v), 4) for c, v in row.items()
                 if c in symbols and pd.notna(v) and math.isfinite(v) and v > 0}
        if len(valid) < MIN_SUCCESS_RATIO * len(symbols):
            continue
        target = merged.setdefault(session.isoformat(), {})
        shared = [t for t in valid if t in target]
        wrong = sum(abs(target[t] / valid[t] - 1) > 0.003 for t in shared)
        if len(shared) >= 50 and wrong > WRONG_DAY_SHARE * len(shared):
            print(f"Arşiv düzeltildi: {session} ({wrong}/{len(shared)} hisse farklıydı)")
            target.update(valid)
        for ticker, value in valid.items():
            target.setdefault(ticker, value)
    return merged


def last_quotes(prices: Prices) -> dict[str, tuple[str, float]]:
    quotes: dict[str, tuple[str, float]] = {}
    for day in sorted(prices):
        for ticker, value in prices[day].items():
            quotes[ticker] = (day, value)
    return quotes


def refresh_rows(rows: list[dict], prices: Prices, actions: list[dict], stamp: str) -> list[dict]:
    session = max(prices)
    earlier = [d for d in sorted(prices) if d < session]
    flagged = (suspicious_moves(prices[earlier[-1]], prices[session], actions, earlier[-1], session)
               if earlier else {})
    quotes = last_quotes(prices)
    refreshed = []
    for row in rows:
        item = assess_fundamental(apply_to_row(row, actions, session))
        day, price = quotes.get(item["ticker"], (None, None))
        if price is not None:
            item["current_price"] = price
            item["last_price_date"] = day
            for prefix in ("analyst", "fundamental"):
                target = item.get(f"{prefix}_target_price") or item.get(f"{prefix}_target_mean")
                item[f"{prefix}_upside_pct"] = round((target / price - 1) * 100, 2) if target else None
            if day == session:
                item["last_market_update_utc"] = stamp
        old = (pd.Timestamp(session) - pd.Timestamp(day)).days if day else None
        item["price_status"] = ("STALE" if old is None or old > STALE_AFTER_DAYS
                                else "REVIEW" if item["ticker"] in flagged else "OK")
        item["price_review_change_pct"] = flagged.get(item["ticker"])
        refreshed.append(item)
    return refreshed


def site_prices(prices: Prices, actions: list[dict]) -> dict:
    """Grafikler için bölünmeye göre düzeltilmiş kapanışlar."""
    days = sorted(prices)
    series = {}
    for ticker in sorted({t for d in days for t in prices[d]}):
        splits = [a for a in actions if a["ticker"] == ticker and a["type"] == "split"]
        values = []
        for day in days:
            value = prices[day].get(ticker)
            if value is not None:
                for a in splits:
                    if day < a["date"] <= days[-1]:
                        value /= float(a["ratio"])
                value = round(value, 2)
            values.append(value)
        series[ticker] = values
    return {"dates": days, "close": series}


def ml_enabled(rows: list[dict]) -> bool:
    """ML, yalnızca eşiği geçmiş modelin kendi puanları satırlardaysa kullanılır."""
    path = DATA_DIR / "model_report.json"
    if not path.exists():
        return False
    report = json.loads(path.read_text(encoding="utf-8"))
    return (report.get("status") == "validated" and report["gate"]["passed"]
            and any(r.get("ml_model_version") == report["version"] and r.get("ml_status") == "VALIDATED" for r in rows))


def publish(rows: list[dict], prices: Prices, actions: list[dict], stamp: str) -> dict:
    enabled = ml_enabled(rows)
    rows = score_rows([r | {"ml_status": r.get("ml_status") or "NOT_VALIDATED"} for r in rows], enabled, max(prices))
    forecasts = json.loads(FORECAST_FILE.read_text(encoding="utf-8")) if FORECAST_FILE.exists() else []
    save_score_snapshot(rows, max(prices))
    performance = build_performance(forecasts, rows, prices, actions, stamp)
    performance["scores"] = track_scores(prices, actions)
    performance["estimates"] = track_estimates(prices, actions)
    performance["score_policy"] = {"ml_enabled": enabled, "weights": weights(enabled)}
    compact = {"ensure_ascii": False, "separators": (",", ":"), "allow_nan": False}
    latest = json.dumps(rows, ensure_ascii=False, indent=1, allow_nan=False)
    write_atomic(LATEST_JSON, latest)
    write_atomic(SITE_DATA_DIR / "latest_results.json", latest)
    write_atomic(DATA_DIR / "performance.json", json.dumps(performance, ensure_ascii=False, indent=1, allow_nan=False))
    write_atomic(SITE_DATA_DIR / "performance.json", json.dumps(performance, **compact))
    write_atomic(SITE_DATA_DIR / "prices.json", json.dumps(site_prices(prices, actions), **compact))
    for name in ("model_report.json", "pattern_report.json"):
        if (DATA_DIR / name).exists():
            write_atomic(SITE_DATA_DIR / name, (DATA_DIR / name).read_text(encoding="utf-8"))
    return performance


def run_refresh(now: datetime | None = None, downloader=download_market) -> dict:
    now = now or datetime.now(timezone.utc)
    stamp = now.isoformat()
    rows = json.loads(LATEST_JSON.read_text(encoding="utf-8"))
    if len({r["ticker"] for r in rows}) != len(rows):
        raise RefreshError("Sonuç dosyasında yinelenen hisse var")
    symbols = {row["yf_ticker"]: row["ticker"] for row in rows} | {BENCHMARK: BENCHMARK}
    close, splits = downloader(sorted(symbols), HISTORY_START)
    prices = load_prices()
    before = set(prices)
    prices = merge_sessions(prices, to_traded_prices(close, splits), symbols, now)
    if not prices:
        raise RefreshError("Tamamlanmış seans bulunamadı")
    session = max(prices)
    if session < max(before, default=""):
        raise RefreshError("Yahoo verisi arşivden eski; yayındaki veri korunuyor")
    actions = merge_actions(load_actions(), detected_splits(splits, symbols))
    refreshed = refresh_rows(rows, prices, actions, stamp)
    save_prices(prices)
    save_actions(actions)
    publish(refreshed, prices, actions, stamp)
    return {"status": "completed", "session": session, "added_sessions": sorted(set(prices) - before),
            "review": [r["ticker"] for r in refreshed if r["price_status"] == "REVIEW"],
            "stale": [r["ticker"] for r in refreshed if r["price_status"] == "STALE"]}


def rebuild_offline() -> dict:
    """İnternet olmadan, eldeki arşivden sonuç ve performans dosyalarını yeniden üretir."""
    rows = json.loads(LATEST_JSON.read_text(encoding="utf-8"))
    prices, actions = load_prices(), load_actions()
    stamp = max((r.get("last_market_update_utc") or "" for r in rows), default="")
    refreshed = refresh_rows(rows, prices, actions, stamp)
    return publish(refreshed, prices, actions, stamp)


if __name__ == "__main__":
    import sys

    if "--offline" in sys.argv:
        rebuild_offline()
    else:
        print(json.dumps(run_refresh(), ensure_ascii=False, indent=2))
