"""Eğitim ve canlı tahminin birlikte kullandığı tek özellik kodu.

Bütün göstergeler günlük kapanış ve hacimden, yalnızca geçmişe bakarak hesaplanır.
Her tarihte sektör içi sıraya çevrilir; model piyasanın yönünü değil, hisseler
arasındaki farkı öğrenir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.filings import FILING_FEATURES
from ml.patterns import CHART_FEATURES, PATH_FEATURES

FEATURES = ["ret_1m", "ret_3m", "ret_6m", "mom_12_1", "vol_12m", "vol_3m", "beta_12m", "idio_vol_12m",
            "dist_high_12m", "sma200_gap", "volume_change_3m", "max_daily_1m"]
HORIZON = 63  # işlem günü, yaklaşık üç ay
MIN_HISTORY = 253


def daily_features(close: pd.DataFrame, volume: pd.DataFrame, market: pd.Series) -> dict[str, pd.DataFrame]:
    returns = close.pct_change(fill_method=None)
    market_returns = market.pct_change(fill_method=None)
    variance = market_returns.rolling(252, min_periods=200).var()
    mean_product = returns.mul(market_returns, axis=0).rolling(252, min_periods=200).mean()
    means = returns.rolling(252, min_periods=200).mean().mul(market_returns.rolling(252, min_periods=200).mean(), axis=0)
    beta = (mean_product - means).div(variance, axis=0)
    total_variance = returns.rolling(252, min_periods=200).var()
    idiosyncratic = (total_variance - (beta ** 2).mul(variance, axis=0)).clip(lower=0)
    recent = volume.rolling(63, min_periods=40).mean()
    return {
        "ret_1m": close / close.shift(21) - 1,
        "ret_3m": close / close.shift(63) - 1,
        "ret_6m": close / close.shift(126) - 1,
        "mom_12_1": close.shift(21) / close.shift(252) - 1,
        "vol_12m": np.sqrt(total_variance * 252),
        "vol_3m": returns.rolling(63, min_periods=50).std() * np.sqrt(252),
        "beta_12m": beta,
        "idio_vol_12m": np.sqrt(idiosyncratic * 252),
        "dist_high_12m": close / close.rolling(252, min_periods=200).max() - 1,
        "sma200_gap": close / close.rolling(200, min_periods=180).mean() - 1,
        "volume_change_3m": recent / recent.shift(63) - 1,
        "max_daily_1m": returns.rolling(21, min_periods=15).max(),
    }


def month_end_sessions(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Yalnızca tamamlanmış ayların son seansı."""
    last = pd.Series(index, index=index).groupby(index.to_period("M")).last()
    return pd.DatetimeIndex(last.iloc[:-1])


def sector_rank(values: pd.Series, groups: list) -> pd.Series:
    """Sektör içi sıra, -0,5 ile 0,5 arası; beşten az üyeli sektörde genel sıra."""
    overall = values.groupby(groups[0]).rank(pct=True) - 0.5
    grouped = values.groupby(groups)
    within = grouped.rank(pct=True) - 0.5 - 0.5 / grouped.transform("count")
    return within.where(grouped.transform("count") >= 5, overall)


def build_panel(close: pd.DataFrame, volume: pd.DataFrame, market: pd.Series, sectors: dict[str, str],
                dates: pd.DatetimeIndex, members=None, horizon: int = HORIZON, filings: pd.DataFrame | None = None,
                charts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Satır: (tarih, hisse). `members(tarih)` verilirse yalnızca o günkü endeks üyeleri alınır.

    `filings`, `filing_features` çıktısıdır; bilançosu olmayan hisse nötr (0) sıra alır.
    """
    raw = daily_features(close, volume, market)
    forward = close.shift(-horizon) / close - 1
    outcome = pd.Series(close.index, index=close.index).shift(-horizon)
    frames = []
    for day in dates:
        frame = pd.DataFrame({name: table.loc[day] for name, table in raw.items()})
        frame["forward_return"] = forward.loc[day]
        frame["outcome_date"] = outcome.loc[day]
        frame["price"] = close.loc[day]
        frame = frame[frame["price"].notna()]
        if members is not None:
            frame = frame[frame.index.isin(members(day))]
        frame.insert(0, "ticker", frame.index)
        frame.insert(0, "date", day)
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    panel["sector"] = panel["ticker"].map(sectors).fillna("Bilinmiyor")
    panel = panel[panel["mom_12_1"].notna() & panel["vol_12m"].notna()].reset_index(drop=True)
    names = list(FEATURES)
    if filings is not None:
        panel["date"] = panel["date"].astype("datetime64[ns]")
        panel = panel.merge(filings, on=["date", "ticker"], how="left", validate="one_to_one")
        names += FILING_FEATURES
    if charts is not None:
        panel["date"] = panel["date"].astype("datetime64[ns]")
        panel = panel.merge(charts.assign(date=charts["date"].astype("datetime64[ns]")), on=["date", "ticker"], how="left", validate="one_to_one")
        panel[PATH_FEATURES] = panel[PATH_FEATURES].fillna(0.0)
        names += CHART_FEATURES
    keys = [panel["date"], panel["sector"]]
    for name in names:
        panel[f"raw_{name}"] = panel[name]
        panel[name] = sector_rank(panel[name].replace([np.inf, -np.inf], np.nan), keys).fillna(0.0)
    panel["relative_return"] = panel["forward_return"] - panel["forward_return"].groupby(keys).transform("mean")
    panel["target"] = panel["relative_return"].groupby(panel["date"]).rank(pct=True) - 0.5
    return panel
