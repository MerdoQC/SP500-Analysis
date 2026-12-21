"""Yahoo Finance'ten temel ve analist verisi; notebook 5, 6, 8 ve 10. bölümlerin karşılığı."""
from __future__ import annotations

import time

import pandas as pd

VALUATION = ["target_price_pe", "target_price_ev_ebitda", "target_price_fcf"]


def _pct(value):
    return None if value is None else round(float(value) * 100, 2)


def fetch_company(yf_ticker: str) -> dict:
    import yfinance as yf

    ticker = yf.Ticker(yf_ticker)
    info = ticker.get_info()
    price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    if not price:
        raise ValueError("fiyat yok")
    cap, ebitda, fcf = info.get("marketCap"), info.get("ebitda"), info.get("freeCashflow")
    debt, cash = info.get("totalDebt"), info.get("totalCash")
    net_debt = debt - cash if debt is not None and cash is not None else None
    try:
        targets = ticker.analyst_price_targets or {}
    except Exception:
        targets = {}
    try:
        table = ticker.recommendations_summary
        count = float(table.iloc[0][["strongBuy", "buy", "hold", "sell", "strongSell"]].sum()) if len(table) else None
    except Exception:
        count = None
    mean, low, high = targets.get("mean"), targets.get("low"), targets.get("high")
    return {
        "yf_ticker": yf_ticker, "quote_price": price, "market_cap": cap, "ebitda": ebitda, "free_cash_flow": fcf,
        "net_debt": net_debt, "ev_ebitda": info.get("enterpriseToEbitda"), "forward_eps": info.get("forwardEps"),
        "forward_pe": info.get("forwardPE"), "fcf_yield_pct": round(fcf / cap * 100, 2) if fcf is not None and cap else None,
        "revenue_growth_pct": _pct(info.get("revenueGrowth")), "earnings_growth_pct": _pct(info.get("earningsGrowth")),
        "ebitda_margin_pct": _pct(info.get("ebitdaMargins")), "net_margin_pct": _pct(info.get("profitMargins")),
        "roe_pct": _pct(info.get("returnOnEquity")),
        "net_debt_ebitda": round(net_debt / ebitda, 2) if net_debt is not None and ebitda and ebitda > 0 else None,
        "analyst_target_mean": mean, "analyst_target_median": targets.get("median"), "analyst_target_low": low,
        "analyst_target_high": high, "analyst_target_price": mean, "analyst_count": count,
        "analyst_dispersion_pct": round((high - low) / mean * 100, 2) if mean and high is not None and low is not None else None,
    }


def fetch_all(yf_tickers: list[str], fetch=fetch_company, pause=0.15) -> tuple[list[dict], list[str]]:
    results, failed = [], []
    for symbol in yf_tickers:
        for attempt in range(3):
            try:
                results.append(fetch(symbol))
                break
            except Exception:
                if attempt == 2:
                    failed.append(symbol)
                else:
                    time.sleep(pause * 10 * (attempt + 1))
        time.sleep(pause)
    return results, failed


def value_companies(rows: list[dict], sectors: dict[str, str]) -> list[dict]:
    """Sektör medyanı çarpanlarıyla üç yöntemli hedef fiyat."""
    df = pd.DataFrame(rows)
    text = {"yf_ticker"}
    for column in df.columns.difference(list(text)):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    sector = df["yf_ticker"].map(sectors)
    shares = (df["market_cap"] / df["quote_price"]).where(df["market_cap"].gt(0))
    median = lambda name, low, high: df[name].where(df[name].between(low, high)).groupby(sector).transform("median")
    df["sector_forward_pe"] = median("forward_pe", 1, 100)
    df["target_price_pe"] = df["forward_eps"] * df["sector_forward_pe"]
    df["target_price_ev_ebitda"] = ((df["ebitda"] * median("ev_ebitda", 1, 50) - df["net_debt"]) / shares).where(df["ebitda"].gt(0))
    df["target_price_fcf"] = (df["free_cash_flow"] / (median("fcf_yield_pct", 0.1, 30) / 100) / shares).where(df["free_cash_flow"].gt(0))
    df[VALUATION] = df[VALUATION].where(df[VALUATION] > 0)
    df["valuation_method_count"] = df[VALUATION].notna().sum(axis=1)
    df["fundamental_target_mean"] = df[VALUATION].mean(axis=1)
    df["fundamental_target_price"] = df["fundamental_target_mean"]
    df = df.round(4).astype(object).where(df.notna(), None)
    return df.drop(columns=["ebitda", "free_cash_flow", "net_debt", "ev_ebitda", "quote_price"]).to_dict("records")
