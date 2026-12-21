"""Yönetici ve kurul üyelerinin borsadan alım satımları (SEC Form 4, çeyreklik veri setleri).

Yalnızca açık piyasa işlemleri sayılır: P (alım) ve S (satış). Hibe, opsiyon ve vergi kesintisi sayılmaz.
Hesap, işlem gününe değil SEC'e bildirildiği güne göre yapılır. İşlenen çeyrekler önbellekte tutulur.
"""
from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

from ml.filings import sec_headers

PAGE = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
CACHE = Path(__file__).resolve().parents[1] / ".cache" / "insiders"
COLUMNS = ["cik", "filed", "owner", "buy_value", "sell_value", "sellers"]


def quarter_links(html: str, first: str) -> dict[str, str]:
    """Sayfadaki çeyrek dosyaları: '2024q1' -> adres."""
    links = {}
    for href in re.findall(r'href="([^"]+form345\.zip)"', html):
        found = re.search(r"(\d{4}q[1-4])_form345\.zip$", href)
        if found and found[1] >= first:
            address = href if href.startswith("http") else "https://www.sec.gov" + href
            if address.startswith("https://www.sec.gov/"):
                links[found[1]] = address
    return links


def parse_quarter(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = {Path(n).name.upper(): n for n in archive.namelist()}
        read = lambda name, columns: pd.read_csv(archive.open(names[name]), sep="\t", dtype=str, usecols=columns, quoting=3, on_bad_lines="skip")
        filings = read("SUBMISSION.TSV", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"])
        owners = read("REPORTINGOWNER.TSV", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
        trades = read("NONDERIV_TRANS.TSV", ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    filings = filings[filings["DOCUMENT_TYPE"].eq("4")]  # düzeltme (4/A) aynı işlemi ikinci kez saydırır
    owners = owners[owners["RPTOWNER_RELATIONSHIP"].fillna("").str.contains("officer|director", case=False)].drop_duplicates("ACCESSION_NUMBER")
    trades = trades[trades["TRANS_CODE"].isin(["P", "S"])]
    value = pd.to_numeric(trades["TRANS_SHARES"], errors="coerce") * pd.to_numeric(trades["TRANS_PRICEPERSHARE"], errors="coerce")
    trades = trades.assign(value=value)
    merged = trades[trades["value"] > 0].merge(filings, on="ACCESSION_NUMBER").merge(owners, on="ACCESSION_NUMBER")
    merged["filed"] = pd.to_datetime(merged["FILING_DATE"], format="mixed", errors="coerce")
    merged["cik"] = pd.to_numeric(merged["ISSUERCIK"], errors="coerce")
    merged = merged.dropna(subset=["filed", "cik"]).astype({"cik": int})
    buys = merged[merged["TRANS_CODE"].eq("P")].groupby(["cik", "filed", "RPTOWNERCIK"], as_index=False)["value"].sum()
    buys = buys.rename(columns={"RPTOWNERCIK": "owner", "value": "buy_value"}).assign(sell_value=0.0, sellers=0)
    sells = merged[merged["TRANS_CODE"].eq("S")].groupby(["cik", "filed"], as_index=False).agg(sell_value=("value", "sum"), sellers=("RPTOWNERCIK", "nunique"))
    return pd.concat([buys, sells.assign(owner="", buy_value=0.0)], ignore_index=True)[COLUMNS]


def load_insiders(ciks: dict[str, int], first_year: int) -> pd.DataFrame:
    """Hisse koduna göre işlemler. Önbellekte olmayan çeyrekler SEC'ten indirilir."""
    headers = sec_headers()
    page = requests.get(PAGE, headers=headers, timeout=30)
    page.raise_for_status()
    links = quarter_links(page.text, f"{first_year}q1")
    if len(links) < 8:
        raise RuntimeError("SEC yönetici işlemleri sayfasında dosya bulunamadı")
    CACHE.mkdir(parents=True, exist_ok=True)
    parts = []
    for quarter, address in sorted(links.items()):
        path = CACHE / f"{quarter}.parquet"
        if not path.exists():
            reply = requests.get(address, headers=headers, timeout=120)
            reply.raise_for_status()
            parse_quarter(reply.content).to_parquet(path, index=False)
            time.sleep(0.5)
        parts.append(pd.read_parquet(path))
    table = pd.concat(parts, ignore_index=True)
    names = pd.DataFrame({"ticker": list(ciks), "cik": list(ciks.values())})
    return table.merge(names, on="cik")
