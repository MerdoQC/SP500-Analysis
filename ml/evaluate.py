"""İleriye yürüyen sınama, model seçimi ve yayın eşiği."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ml.features import HORIZON
from ml.models import LABELS, MODELS, NEEDS_CHARTS, NEEDS_FILINGS, REFERENCE_ONLY

RETRAIN_EVERY = 3
MIN_TRAIN_MONTHS = 36
OVERLAP = math.ceil(HORIZON / 21)
SELECTION_SHARE = 0.60
COST_PER_SIDE = 0.001
PORTFOLIO = 30
# Yayın eşiği, sonuçlar görülmeden belirlendi. Yalnızca ayrılmış son dönemde ölçülür.
# Bilanço modelleri aynı sınav dönemini ikinci kez kullandığı için t eşiği 1,65 yerine 1,96 (0,05 / 2),
# grafik modelleri üçüncü kez kullandığı için 2,13 (0,05 / 3) oldu.
GATE = {"min_months": 24, "min_ic": 0.01, "min_t": 2.13, "min_positive_pct": 55.0, "min_top_excess_pct": 0.0}


def walk_forward(panel: pd.DataFrame, factories=None, min_train_months=MIN_TRAIN_MONTHS) -> pd.DataFrame:
    """Her tarihte yalnızca sonucu o tarihte belli olmuş satırlarla eğitir."""
    if factories is None:
        has_filings = "earnings_yield" in panel
        factories = {n: f for n, f in MODELS.items() if (has_filings or n not in NEEDS_FILINGS)
                     and ("path_00" in panel or n not in NEEDS_CHARTS)}
    dates = sorted(panel["date"].unique())
    labeled = panel[panel["target"].notna()]
    outputs, fitted = [], {}
    first = min_train_months + OVERLAP
    for i in range(first, len(dates)):
        day = dates[i]
        current = panel[panel["date"] == day]
        if (i - first) % RETRAIN_EVERY == 0:
            train = labeled[labeled["date"] <= dates[i - OVERLAP]]
            # Ay sonları arası 63 seanstan kısa olabilir: sonuç tarihi de denetlenir.
            train = train[train["outcome_date"] <= day] if "outcome_date" in train else train
            fitted = {name: make().fit(train) for name, make in factories.items()}
        scored = current[["date", "ticker", "sector", "forward_return", "relative_return"]].copy()
        for name, model in fitted.items():
            scored[name] = model.predict(current)
        outputs.append(scored)
    return pd.concat(outputs, ignore_index=True)


def newey_west_t(values: np.ndarray, lags: int = OVERLAP - 1) -> float:
    x = np.asarray(values, float)
    n = len(x)
    if n < 6:
        return float("nan")
    e = x - x.mean()
    variance = e @ e / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return float(x.mean() / math.sqrt(variance / n)) if variance > 0 else float("nan")


def monthly_table(scored: pd.DataFrame, name: str) -> pd.DataFrame:
    rows, previous = [], set()
    frame = scored[scored["relative_return"].notna()]
    for day, g in frame.groupby("date"):
        rank = g[name].rank(pct=True, method="first")
        top = g.loc[g[name].nlargest(PORTFOLIO).index]
        held = set(top["ticker"])
        turnover = 1 - len(held & previous) / PORTFOLIO if previous else 1.0
        previous = held
        rows.append({"date": day, "ic": g[name].rank().corr(g["relative_return"].rank()),
                     "spread": g.loc[rank > 0.8, "relative_return"].mean() - g.loc[rank <= 0.2, "relative_return"].mean(),
                     "top_excess": top["forward_return"].mean() - g["forward_return"].mean(), "turnover": turnover})
    return pd.DataFrame(rows).set_index("date")


def summarize(table: pd.DataFrame) -> dict:
    yearly = table["ic"].groupby(table.index.year).mean()
    cost = table["turnover"].iloc[1:].mean() * 2 * COST_PER_SIDE if len(table) > 1 else 0
    return {"months": int(len(table)), "mean_ic": round(float(table["ic"].mean()), 4),
            "t_stat": round(newey_west_t(table["ic"].to_numpy()), 2),
            "ic_std": round(float(table["ic"].std()), 4),
            "positive_months_pct": round(float((table["ic"] > 0).mean() * 100), 1),
            "quintile_spread_3m_pct": round(float(table["spread"].mean() * 100), 2),
            "top30_excess_3m_pct": round(float((table["top_excess"].mean() - cost) * 100), 2),
            "worst_year_ic": round(float(yearly.min()), 4), "monthly_turnover_pct": round(float(table["turnover"].iloc[1:].mean() * 100), 1)}


def split_dates(scored: pd.DataFrame) -> tuple[list, list]:
    """Seçim ve sınav dönemleri; aralarında sonuç süresi kadar boşluk bırakılır."""
    dates = sorted(scored.loc[scored["relative_return"].notna(), "date"].unique())
    cut = int(len(dates) * SELECTION_SHARE)
    return dates[:cut], dates[cut + OVERLAP - 1:]


def choose(selection: dict[str, dict]) -> str:
    """En iyi t-istatistiğinin 0,25 yakınındaki en basit model."""
    eligible = [n for n in MODELS if n in selection and n not in REFERENCE_ONLY and not math.isnan(selection[n]["t_stat"])]
    best = max(selection[n]["t_stat"] for n in eligible)
    return next(n for n in eligible if selection[n]["t_stat"] >= best - 0.25)


def passes_gate(result: dict) -> dict:
    checks = {"Yeterli ay sayısı": result["months"] >= GATE["min_months"], "Ortalama sıra uyumu": result["mean_ic"] >= GATE["min_ic"],
              "İstatistiksel güç": result["t_stat"] >= GATE["min_t"], "Pozitif ay oranı": result["positive_months_pct"] >= GATE["min_positive_pct"],
              "İlk 30 hissenin farkı": result["top30_excess_3m_pct"] > GATE["min_top_excess_pct"]}
    return {"passed": all(checks.values()), "checks": {k: bool(v) for k, v in checks.items()}}


def compare(scored: pd.DataFrame) -> dict:
    selection_dates, holdout_dates = split_dates(scored)
    names = [n for n in MODELS if n in scored]
    tables = {n: monthly_table(scored, n) for n in names}
    selection = {n: summarize(tables[n].loc[tables[n].index.isin(selection_dates)]) for n in names}
    holdout = {n: summarize(tables[n].loc[tables[n].index.isin(holdout_dates)]) for n in names}
    chosen = choose(selection)
    day = lambda d: pd.Timestamp(d).date().isoformat()
    return {"selected": chosen, "selected_label": LABELS[chosen], "gate": passes_gate(holdout[chosen]) | {"thresholds": GATE},
            "selection_period": [day(selection_dates[0]), day(selection_dates[-1])],
            "holdout_period": [day(holdout_dates[0]), day(holdout_dates[-1])],
            "models": [{"name": n, "label": LABELS[n], "reference_only": n in REFERENCE_ONLY, "uses_filings": n in NEEDS_FILINGS,
                        "selection": selection[n], "holdout": holdout[n]} for n in names],
            "monthly_ic": [{"date": day(d), "ic": round(float(v), 4)} for d, v in tables[chosen]["ic"].items()]}
