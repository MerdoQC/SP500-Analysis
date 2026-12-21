"""Bölünme ve şirket ayrılması (spin-off) düzeltmeleri.

Bölünmede hedefler orana bölünür, çünkü şirketin değeri değişmez. Spin-off'ta
eski hedef yeni şirketi ölçmez; hedef geçersiz sayılır ve tahmin askıya alınır.
"""
from __future__ import annotations

import json
from pathlib import Path

ACTIONS_FILE = Path(__file__).resolve().parents[1] / "data" / "corporate_actions.json"

ANALYST_PRICE_FIELDS = ("analyst_target_mean", "analyst_target_median", "analyst_target_low",
                        "analyst_target_high", "analyst_target_price")
FUNDAMENTAL_PRICE_FIELDS = ("fundamental_target_mean", "fundamental_target_price", "target_price_pe",
                            "target_price_ev_ebitda", "target_price_fcf", "forward_eps")
ML_PRICE_FIELDS = ("ml_start_price", "ml_target_price_12m", "targets_price")
PRICE_FIELDS = ANALYST_PRICE_FIELDS + FUNDAMENTAL_PRICE_FIELDS + ML_PRICE_FIELDS
SUSPICIOUS_MOVE = 0.40


def load_actions(path: Path = ACTIONS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def save_actions(actions: list[dict], path: Path = ACTIONS_FILE) -> None:
    ordered = sorted(actions, key=lambda a: (a["date"], a["ticker"]))
    path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def merge_actions(existing: list[dict], new: list[dict]) -> list[dict]:
    """Aynı hisse, gün ve türdeki işlem ikinci kez eklenmez; elle girilen kayıt korunur."""
    merged = {(a["ticker"], a["date"], a["type"]): a for a in new}
    merged.update({(a["ticker"], a["date"], a["type"]): a for a in existing})
    return list(merged.values())


def split_factor(actions: list[dict], ticker: str, after: str, until: str) -> float:
    """`after` gününden sonra, `until` dahil gerçekleşen bölünmelerin toplam oranı."""
    factor = 1.0
    for a in actions:
        if a["ticker"] == ticker and a["type"] == "split" and after < a["date"] <= until:
            factor *= float(a["ratio"])
    return factor


def spin_off_after(actions: list[dict], ticker: str, after: str, until: str) -> dict | None:
    return next((a for a in actions if a["ticker"] == ticker and a["type"] == "spin_off"
                 and after < a["date"] <= until), None)


def apply_to_row(row: dict, actions: list[dict], session: str) -> dict:
    """Satıra henüz uygulanmamış işlemleri bir kez uygular (tekrar çalıştırmak güvenlidir)."""
    item = dict(row)
    targets_date = item.get("targets_as_of") or item.get("ml_forecast_date") or "2026-09-07"
    applied = list(item.get("applied_actions", []))
    item.setdefault("targets_as_of", targets_date)
    if item.get("targets_price") is None and not applied:
        item["targets_price"] = item.get("ml_start_price")  # hedeflerin verildiği günkü fiyat
    for a in sorted(actions, key=lambda x: x["date"]):
        key = f"{a['type']}:{a['date']}"
        if a["ticker"] != item["ticker"] or key in applied or not targets_date < a["date"] <= session:
            continue
        if a["type"] == "split":
            for field in PRICE_FIELDS:
                if item.get(field) is not None:
                    item[field] = round(item[field] / float(a["ratio"]), 4)
        elif a["type"] == "spin_off":
            for field in PRICE_FIELDS + ("analyst_upside_pct", "fundamental_upside_pct"):
                if field in item:
                    item[field] = None
            item["targets_invalid_reason"] = a.get("note", "Şirket ayrılması")
        applied.append(key)
    if applied:
        item["applied_actions"] = applied
    return item


def suspicious_moves(previous: dict[str, float], current: dict[str, float],
                     actions: list[dict], since: str, session: str) -> dict[str, float]:
    """Kayıtlı bir işlemle açıklanamayan büyük fiyat sıçramaları (yüzde)."""
    flagged = {}
    for ticker, price in current.items():
        old = previous.get(ticker)
        if not old or not price or spin_off_after(actions, ticker, since, session):
            continue
        change = price * split_factor(actions, ticker, since, session) / old - 1
        if abs(change) >= SUSPICIOUS_MOVE:
            flagged[ticker] = round(change * 100, 2)
    return flagged
