"""Notebook'taki puanlamanın backend karşılığı; her güncellemede yeniden hesaplanır.

ML yalnızca yayın eşiğini geçmiş bir model varsa puana girer. Geçmediyse ağırlığı
sıfırdır ve kalan ağırlıklar oransal büyütülür; kullanılan ağırlıklar yayınlanır.
"""
from __future__ import annotations

import pandas as pd

BASE_WEIGHTS = {"fundamental_score": 0.25, "analyst_score": 0.20, "ml_score": 0.25,
                "quality_score": 0.15, "consistency_score": 0.10, "risk_safety_score": 0.05}
INPUTS = ["fundamental_upside_pct", "valuation_method_count", "fcf_yield_pct", "analyst_upside_pct", "analyst_count",
          "analyst_dispersion_pct", "revenue_growth_pct", "earnings_growth_pct", "ebitda_margin_pct", "net_margin_pct",
          "roe_pct", "volatility_12m_pct", "max_drawdown_12m_pct", "net_debt_ebitda"]
MAX_TARGET_AGE_DAYS = 45
ML_INPUTS = ["ml_rank_percentile", "ml_outperform_probability_pct"]
QUALITY = ["revenue_growth_pct", "earnings_growth_pct", "ebitda_margin_pct", "net_margin_pct", "roe_pct", "fcf_yield_pct"]


def weights(ml_enabled: bool) -> dict[str, float]:
    active = {k: v for k, v in BASE_WEIGHTS.items() if ml_enabled or k != "ml_score"}
    total = sum(active.values())
    return {k: round(active.get(k, 0) / total, 6) for k in BASE_WEIGHTS}


def _percentile(series: pd.Series, higher=True) -> pd.Series:
    score = series.rank(pct=True) * 100
    return score if higher else 100 - score


METHODS = ("target_price_pe", "target_price_ev_ebitda", "target_price_fcf")
MAX_METHOD_SPREAD = 3.0      # yöntemler bundan fazla ayrışıyorsa hedef güvenilmez
PLAUSIBLE_RATIO = (0.25, 2.5)  # hedef / fiyat; dışına çıkan sonuç fırsattan çok hesap bozulmasıdır


def assess_fundamental(row: dict) -> dict:
    """Temel hedefi yöntemlerin ortancası yapar ve güvenilmez olanı işaretler.

    Güvenilmez hedef ekranda gösterilir, ama puanda nötr sayılır.
    """
    targets = sorted(row[m] for m in METHODS if row.get(m))
    if not targets:
        return row
    middle = len(targets) // 2
    target = targets[middle] if len(targets) % 2 else (targets[middle - 1] + targets[middle]) / 2
    price = row.get("targets_price") or row.get("current_price")
    reason = None
    if len(targets) > 1 and targets[-1] / targets[0] > MAX_METHOD_SPREAD:
        reason = "Değerleme yöntemleri birbirinden çok farklı sonuç veriyor"
    elif price and not PLAUSIBLE_RATIO[0] <= target / price <= PLAUSIBLE_RATIO[1]:
        reason = "Hesaplanan hedef fiyattan aşırı uzak"
    return row | {"fundamental_target_mean": round(target, 4), "fundamental_target_price": round(target, 4),
                  "fundamental_unreliable_reason": reason}


def scoring_upsides(row: dict, session: str) -> dict:
    """Hedefler eskiyse farkı hedef günündeki fiyata göre ölçer.

    Aksi halde fiyatı düşen her hisse, hedefi güncellenmediği için "ucuzlamış" görünür.
    """
    as_of, base = row.get("targets_as_of"), row.get("targets_price")
    if not as_of or not base or (pd.Timestamp(session) - pd.Timestamp(as_of)).days <= MAX_TARGET_AGE_DAYS:
        return row
    changed = {}
    for prefix in ("analyst", "fundamental"):
        target = row.get(f"{prefix}_target_price")
        changed[f"{prefix}_upside_pct"] = (target / base - 1) * 100 if target else None
    return row | changed


def score_rows(rows: list[dict], ml_enabled: bool, session: str | None = None) -> list[dict]:
    df = pd.DataFrame([scoring_upsides(r, session) for r in rows] if session else rows)
    for column in INPUTS + ML_INPUTS + ["fundamental_target_mean", "analyst_target_mean", "ml_score"]:
        df[column] = pd.to_numeric(df[column], errors="coerce") if column in df else float("nan")
    if "fundamental_unreliable_reason" in df:
        unreliable = df["fundamental_unreliable_reason"].notna()
        df.loc[unreliable, ["fundamental_upside_pct", "fundamental_target_mean"]] = float("nan")
    sector = df["sector_sp500"]
    in_sector = lambda c, higher=True: (df[c].groupby(sector).rank(pct=True) * 100).pipe(lambda s: s if higher else 100 - s)
    out = pd.DataFrame(index=df.index)
    out["fundamental_score"] = (_percentile(df["fundamental_upside_pct"]) * 0.60
                                + df["valuation_method_count"].clip(0, 3) / 3 * 100 * 0.20 + in_sector("fcf_yield_pct").fillna(50) * 0.20)
    out["analyst_score"] = (_percentile(df["analyst_upside_pct"]) * 0.60 + _percentile(df["analyst_count"]).fillna(50) * 0.20
                            + _percentile(df["analyst_dispersion_pct"], False).fillna(50) * 0.20)
    out["ml_score"] = df["ml_score"]
    out["quality_score"] = pd.concat([in_sector(c) for c in QUALITY], axis=1).mean(axis=1)
    mean_target = (df["fundamental_target_mean"] + df["analyst_target_mean"]) / 2
    out["consistency_score"] = (100 - (df["fundamental_target_mean"] - df["analyst_target_mean"]).abs() / mean_target * 100).clip(0, 100)
    out["risk_safety_score"] = pd.concat([_percentile(df["volatility_12m_pct"], False), _percentile(df["max_drawdown_12m_pct"]),
                                          in_sector("net_debt_ebitda", False), _percentile(df["analyst_dispersion_pct"], False)], axis=1).mean(axis=1)
    needed = INPUTS + (ML_INPUTS if ml_enabled else [])
    out["data_completeness_pct"] = df[needed].notna().mean(axis=1) * 100
    policy = weights(ml_enabled)
    raw = sum(out[name].fillna(50) * weight for name, weight in policy.items() if weight)
    out["final_score"] = (raw * (0.70 + 0.30 * out["data_completeness_pct"] / 100)).round(2)
    # Güncel fiyatı olmayan hisse sıralamaya girmez.
    eligible = df["price_status"].ne("STALE") if "price_status" in df else pd.Series(True, index=df.index)
    ranked = out["final_score"].where(eligible)
    out["final_rank_percentile"] = (ranked.rank(pct=True) * 100).round(2)
    out["sp500_rank"] = ranked.rank(ascending=False, method="min")
    direction = lambda s: (s > 2).astype(int) - (s < -2).astype(int)
    agree = direction(df["fundamental_upside_pct"]).eq(direction(df["analyst_upside_pct"]))
    strong = (out["final_rank_percentile"].ge(95) & out["data_completeness_pct"].ge(70) & df["valuation_method_count"].ge(2) & agree)
    category = pd.cut(out["final_rank_percentile"], [-1, 10, 30, 80, 95, 101],
                      labels=["Yüksek Risk / Zayıf", "Zayıf", "Nötr", "Olumlu", "Puanı yüksek"]).astype(object)
    category = category.mask(category.eq("Puanı yüksek") & ~strong, "Olumlu").where(eligible, "Nötr")
    result = []
    for i, row in enumerate(rows):
        item = dict(row)
        for name in out:
            value = out[name].iat[i]
            item[name] = None if pd.isna(value) else round(float(value), 2)
        item["sp500_rank"] = None if pd.isna(out["sp500_rank"].iat[i]) else int(out["sp500_rank"].iat[i])
        item["final_category"] = category.iat[i]
        item["qualified_strong_candidate"] = bool(strong.iat[i] and eligible.iat[i])
        result.append(item)
    return sorted(result, key=lambda r: (r["sp500_rank"] is None, r["sp500_rank"] or 0, r["ticker"]))
