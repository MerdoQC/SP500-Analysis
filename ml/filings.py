"""SEC EDGAR'dan geçmiş bilanço verisi, açıklandığı güne göre (point-in-time).

Her değer dosyalandığı günden SONRA kullanılır. Sonradan düzeltilen rakamlar, düzeltme
dosyalanmadan önceki tarihlerde görünmez.
"""
from __future__ import annotations

import os
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from fractions import Fraction
from threading import Event, Lock

import numpy as np
import pandas as pd
import requests

# SEC, otomatik erişimde kimlik belirtilmesini ve saniyede en çok 10 isteği şart koşar.
def sec_headers() -> dict[str, str]:
    """Ulaşılabilir bir iletişim e-postası SEC_CONTACT ayarından okunur; koda ve kayda yazılmaz."""
    contact = os.environ.get("SEC_CONTACT", "").strip()
    if "@" not in contact:
        raise RuntimeError("SEC_CONTACT ayarı yok (örnek: Ad Soyad ad@ornek.com)")
    # HTTP başlığı Türkçe harfleri taşıyamaz: ı -> i, ş -> s ...
    contact = unicodedata.normalize("NFKD", contact.replace("ı", "i")).encode("ascii", "ignore").decode()
    contact = " ".join(contact.split())
    return {"User-Agent": f"SP500-Analysis {contact}", "Accept-Encoding": "gzip, deflate"}


FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
REQUESTS_PER_SECOND = 7
MAX_AGE_DAYS = 220  # dönem sonu bundan eskiyse bilanço bayat sayılır

FLOWS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense", "SalesRevenueGoodsNet"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "operating_cash": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "gross_profit": ["GrossProfit"],
    "cost": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
}
STOCKS = {"assets": ["Assets"], "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]}
DILUTED = "WeightedAverageNumberOfDilutedSharesOutstanding"
COVER = "EntityCommonStockSharesOutstanding"
FILING_FEATURES = ["earnings_yield", "fcf_yield", "book_to_price", "sales_yield", "gross_profitability", "return_on_assets",
                   "accruals", "asset_growth", "revenue_growth", "earnings_change", "share_issuance"]


def _day(text: str) -> int:
    return date.fromisoformat(text).toordinal()


def trailing_year(values: dict, end: int) -> float | None:
    """Son 12 ay = yıllık + bu yılın birikimi - geçen yılın aynı birikimi."""
    ending = sorted(((s, v) for (s, e), v in values.items() if e == end), key=lambda x: x[0])
    for start, value in ending:
        if 350 <= end - start <= 380:
            return value
    for start, value in ending:
        if end - start >= 350:
            continue
        for (s, e), annual in values.items():
            if 350 <= e - s <= 380 and abs(e - start) <= 7:
                for (ps, pe), prior in values.items():
                    if abs(ps - s) <= 7 and abs(pe - (end - 365)) <= 10:
                        return annual + value - prior
    return None


def single_quarter(values: dict, end: int) -> float | None:
    """Tek çeyreğin değeri; dördüncü çeyrek yıllık eksi dokuz aydan bulunur."""
    for (s, e), v in values.items():
        if e == end and 80 <= e - s <= 100:
            return v
    for (s, e), annual in values.items():
        if e == end and 350 <= e - s <= 380:
            for (ys, ye), nine in values.items():
                if abs(ys - s) <= 7 and 255 <= ye - ys <= 290:
                    return annual - nine
    return None


def _quarter(concepts: dict, names: list[str], largest: bool = False) -> tuple[int, float, float] | None:
    """(çeyrek sonu, değer, geçen yılın aynı çeyreği)"""
    best = None
    for name in names:
        values = concepts.get(name)
        if not values:
            continue
        ends = {e for _, e in values}
        end = max(ends)
        prior_end = next((e for e in ends if abs(e - (end - 365)) <= 10), None)
        now, before = single_quarter(values, end), single_quarter(values, prior_end) if prior_end else None
        if now is None or before is None:
            continue
        if best is None or end > best[0] or (largest and end == best[0] and now > best[1]):
            best = (end, now, before)
    return best


def _flow(concepts: dict, names: list[str], largest: bool = False) -> tuple[int, float, float | None] | None:
    """(dönem sonu, son 12 ay, bir yıl önceki 12 ay); en güncel dönemi olan kavram kullanılır.

    `largest`: aynı dönemde birden çok gelir kalemi varsa toplam olan (en büyüğü) alınır.
    Kira veya prim geliri olan şirketlerde "müşteri sözleşmesi geliri" yalnızca bir alt kalemdir.
    """
    best = None
    for name in names:
        values = concepts.get(name)
        if not values:
            continue
        ends = sorted({e for _, e in values}, reverse=True)
        for end in [e for e in ends if e >= ends[0] - 140]:
            if best and (end < best[0] or (end == best[0] and not largest)):
                break
            total = trailing_year(values, end)
            if total is not None:
                if best and end == best[0] and total <= best[1]:
                    break
                prior_end = next((e for e in ends if abs(e - (end - 365)) <= 10), None)
                best = (end, total, trailing_year(values, prior_end) if prior_end else None)
                break
    return best


def _stock(concepts: dict, names: list[str]) -> tuple[int, float, float | None] | None:
    best = None
    for name in names:
        values = concepts.get(name)
        if not values:
            continue
        end = max(e for _, e in values)
        if best is None or end > best[0]:
            prior = next((v for (_, e), v in values.items() if abs(e - (end - 365)) <= 20), None)
            best = (end, values[(None, end)], prior)
    return best


def _diluted(values: dict | None) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    end = max(e for _, e in values)
    start = max(s for s, e in values if e == end)  # en kısa dönem en günceldir
    prior = next((v for (s, e), v in values.items() if abs(e - (end - 365)) <= 10 and abs((e - s) - (end - start)) <= 10), None)
    return values[(start, end)], prior


def company_history(facts: dict) -> pd.DataFrame:
    """Her dosyalama günü için o gün bilinen 12 aylık ve bilanço kalemleri."""
    wanted = {n for names in (*FLOWS.values(), *STOCKS.values()) for n in names} | {DILUTED}
    instants = {n for names in STOCKS.values() for n in names} | {COVER}
    by_filed = defaultdict(list)
    sources = [("us-gaap", n) for n in wanted] + [("dei", COVER)]
    for taxonomy, name in sources:
        for unit, items in facts.get("facts", {}).get(taxonomy, {}).get(name, {}).get("units", {}).items():
            if unit not in ("USD", "shares"):
                continue
            for item in items:
                # Bilanço kalemi tek güne, gelir/nakit kalemi bir döneme ait olmalı; aksi bozuk kayıttır.
                if bool(item.get("start")) == (name in instants):
                    continue
                if str(item.get("form", "")).startswith("10-") and item.get("val") is not None:
                    key = (_day(item["start"]) if item.get("start") else None, _day(item["end"]))
                    by_filed[item["filed"]].append((name, key, float(item["val"])))
    concepts: dict[str, dict] = defaultdict(dict)
    rows = []
    for filed in sorted(by_filed):
        cover = None
        for name, key, value in by_filed[filed]:
            if name == COVER:
                cover = value if cover is None else max(cover, value)
            else:
                concepts[name][key] = value
        row = {"filed": pd.Timestamp(filed)}
        for label, names in FLOWS.items():
            found = _flow(concepts, names, largest=label == "revenue")
            if found:
                row[f"{label}_end"], row[label], row[f"{label}_prior"] = found
        for label, names in STOCKS.items():
            found = _stock(concepts, names)
            if found:
                row[f"{label}_end"], row[label], row[f"{label}_prior"] = found
        for label in ("net_income", "revenue"):
            found = _quarter(concepts, FLOWS[label], largest=label == "revenue")
            if found:
                row[f"{label}_q_end"], row[f"{label}_q"], row[f"{label}_q_prior"] = found
        diluted, prior = _diluted(concepts.get(DILUTED))
        row["shares"] = cover or diluted
        row["shares_growth"] = diluted / prior - 1 if diluted and prior and prior > 0 else None
        rows.append(row)
    return pd.DataFrame(rows)


def cik_map(current: dict[str, int]) -> dict[str, int]:
    """Güncel üyeler için Wikipedia, eskiler için SEC'in kod listesi."""
    response = requests.get(TICKERS_URL, headers=sec_headers(), timeout=30)
    response.raise_for_status()
    listed = {v["ticker"].upper(): int(v["cik_str"]) for v in response.json().values()}
    return listed | current


def fetch_filings(ciks: dict[str, int]) -> tuple[pd.DataFrame, list[str]]:
    headers = sec_headers()
    session, lock, clock = requests.Session(), Lock(), [0.0]

    refused = Event()

    def one(cik):
        if refused.is_set():
            return cik, None
        for attempt in range(4):
            with lock:
                pause = clock[0] + 1 / REQUESTS_PER_SECOND - time.monotonic()
                if pause > 0:
                    time.sleep(pause)
                clock[0] = time.monotonic()
            try:
                response = session.get(FACTS_URL.format(cik), headers=headers, timeout=60)
                if response.status_code == 404:
                    return cik, None
                if response.status_code == 403:  # erişim reddi: ısrar edilmez
                    refused.set()
                    return cik, None
                response.raise_for_status()
                return cik, company_history(response.json())
            except (requests.RequestException, ValueError):
                time.sleep(3 * (attempt + 1))
        return cik, None

    with ThreadPoolExecutor(4) as pool:
        by_cik = dict(pool.map(one, sorted(set(ciks.values()))))
    if refused.is_set():
        raise RuntimeError("SEC erişimi reddetti (403)")
    frames, missing = [], []
    for ticker, cik in ciks.items():
        table = by_cik.get(cik)
        if table is None or table.empty:
            missing.append(ticker)
        else:
            frames.append(table.assign(ticker=ticker))
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing


def is_real_split(ratio: float) -> bool:
    """Yahoo şirket ayrılmalarını da kesirli bölünme gibi yazar; onlarda hisse sayısı değişmez."""
    ratio = ratio if ratio >= 1 else 1 / ratio
    return abs(float(Fraction(ratio).limit_denominator(10)) - ratio) < 1e-4


def filing_features(filings: pd.DataFrame, price: pd.DataFrame, splits: pd.DataFrame, dates) -> pd.DataFrame:
    """Satır: (tarih, hisse). `price` bölünmeye göre düzeltilmiş, temettüye göre düzeltilmemiş kapanıştır."""
    grid = price.loc[pd.DatetimeIndex(dates)].rename_axis("date").rename_axis("ticker", axis=1).stack().rename("quote").reset_index()
    known = filings.sort_values("filed")
    grid["date"], known["filed"] = grid["date"].astype("datetime64[ns]"), known["filed"].astype("datetime64[ns]")
    # Aynı gün dosyalanan bilanço kapanıştan sonra gelmiş olabilir: ertesi gün kullanılır.
    merged = pd.merge_asof(grid.sort_values("date"), known, left_on="date", right_on="filed", by="ticker", allow_exact_matches=False)
    today = merged["date"].map(pd.Timestamp.toordinal)
    column = lambda n: merged[n].astype(float) if n in merged else pd.Series(np.nan, merged.index)

    def fresh(label, name=None):
        return column(name or label).where(today - column(f"{label}_end") <= MAX_AGE_DAYS)

    factor = pd.Series(1.0, merged.index)
    for ticker in splits.columns.intersection(merged["ticker"].unique()):
        events = splits[ticker][splits[ticker] > 0]
        if len(events):
            rows = merged["ticker"].eq(ticker)
            for day, ratio in events.items():
                applies = rows & merged["filed"].lt(day)
                factor[applies if is_real_split(ratio) else applies & merged["date"].lt(day)] *= ratio
    cap = merged["quote"] * column("shares") * factor
    assets, equity, income = fresh("assets"), fresh("equity"), fresh("net_income")
    revenue, cash = fresh("revenue"), fresh("operating_cash")
    # Hisse sınıfı veya birim uyuşmazlığı olan şirketlerde piyasa değeri güvenilmez.
    cap = cap.where((cap > 1e8) & ~(revenue / cap > 20) & ~(equity.abs() / cap > 10) & ~(income.abs() / cap > 2))
    margin = fresh("gross_profit").fillna(revenue - fresh("cost"))
    assets_positive = assets.where(assets > 0)
    prior = lambda n: column(f"{n}_prior").where(lambda s: s > 0)
    out = pd.DataFrame({
        "date": merged["date"], "ticker": merged["ticker"],
        "earnings_yield": income / cap, "fcf_yield": (cash - fresh("capex").fillna(0)) / cap,
        "book_to_price": equity / cap, "sales_yield": revenue / cap,
        "gross_profitability": margin / assets_positive, "return_on_assets": income / assets_positive,
        "accruals": (income - cash) / assets_positive, "asset_growth": assets / prior("assets") - 1,
        "revenue_growth": revenue / prior("revenue") - 1,
        "earnings_change": (income - column("net_income_prior")) / assets_positive,
        "share_issuance": column("shares_growth").where(assets.notna()),
    })
    return out.replace([np.inf, -np.inf], np.nan)
