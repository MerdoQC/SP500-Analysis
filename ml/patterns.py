"""Grafik örüntüleri: tarama, istatistiksel sınama ve modeller için grafik özellikleri.

Her örüntü yalnızca o güne kadarki kapanışla tanınır. Alım ertesi kapanışta varsayılır.
Örüntüler eski yıllarda aranır (keşif), son beş yılda sınanır (doğrulama).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

HORIZONS = (21, 63)
VALIDATION_YEARS = 5
COOLDOWN = 21       # aynı hissede aynı örüntü için en az bir ay ara
ROUND_TRIP_COST = 0.002
MIN_EVENTS, MIN_MONTHS = 100, 24
DISCOVERY_T = 2.0
PATH_STEPS, STEP = 25, 5
CHART_FEATURES = ["rsi_14", "macd_gap", "band_position", "drops_12m", "rises_12m", "dist_low_12m", "up_days_1m", "trend_fit_6m"]
PATH_FEATURES = [f"path_{i:02d}" for i in range(PATH_STEPS)]

PATTERNS = {
    "iki_ayri_dusus": "İki ayrı %10 düşüş (arada toparlanma)", "uc_ayri_dusus": "Üç ayrı %10 düşüş (arada toparlanma)",
    "ust_uste_iki_dusus": "Üst üste iki %10 düşüş", "ust_uste_uc_dusus": "Üst üste üç %10 düşüş",
    "iki_ayri_yukselis": "İki ayrı %10 yükseliş", "sert_dusus": "5 günde %10 düşüş", "sert_yukselis": "5 günde %10 yükseliş",
    "bes_gun_dusus": "Beş gün üst üste düşüş", "bes_gun_yukselis": "Beş gün üst üste yükseliş",
    "rsi_asiri_satim": "RSI 30'un altına indi", "rsi_asiri_alim": "RSI 70'in üstüne çıktı",
    "altin_kesisim": "Altın kesişim (50/200 gün)", "olum_kesisimi": "Ölüm kesişimi (50/200 gün)",
    "macd_yukari": "MACD yukarı kesişim", "macd_asagi": "MACD aşağı kesişim",
    "bant_alti": "Bollinger alt bandının altı", "bant_ustu": "Bollinger üst bandının üstü",
    "yillik_zirve": "52 haftanın zirvesi", "yillik_dip": "52 haftanın dibi",
    "hacimli_yukselis": "Yüksek hacimli yükseliş", "hacimli_dusus": "Yüksek hacimli düşüş",
    "yukselen_trendde_geri_cekilme": "Yükselen trendde geri çekilme",
    "cift_dip": "Çift dip", "cift_tepe": "Çift tepe", "omuz_bas_omuz": "Omuz-baş-omuz", "ters_omuz_bas_omuz": "Ters omuz-baş-omuz",
}

REPORT_PATTERNS = {
    "rapor_kar_artisi": "Çeyrek raporu: kâr geçen yıla göre %10+ arttı", "rapor_kar_dususu": "Çeyrek raporu: kâr geçen yıla göre %10+ azaldı",
    "rapor_zarardan_kara": "Çeyrek raporu: zarardan kâra geçti", "rapor_kardan_zarara": "Çeyrek raporu: kârdan zarara geçti",
    "uc_ceyrek_artis": "Üç çeyrek üst üste kâr artışı", "uc_ceyrek_azalis": "Üç çeyrek üst üste kâr düşüşü",
    "rapor_gelir_ve_kar": "Çeyrek raporu: gelir ve kâr birlikte arttı", "iyi_rapor_dusen_fiyat": "Kâr arttı ama hisse rapor öncesi 1 ayda %5+ düştü",
}
INSIDER_PATTERNS = {
    "yonetici_alimi": "Yönetici kendi parasıyla hisse aldı (100 bin $+)", "buyuk_yonetici_alimi": "Büyük yönetici alımı (1 milyon $+)",
    "toplu_yonetici_alimi": "30 günde en az 3 yönetici aldı", "dususte_yonetici_alimi": "Hisse 3 ayda %10+ düşmüşken yönetici aldı",
    "toplu_yonetici_satisi": "30 günde 5+ yönetici sattı, alan yok (10 milyon $+)",
}
CONDITIONS = {"kar_artiyor": "son çeyrek kârı artıyor", "kar_dusuyor": "son çeyrek kârı düşüyor", "ucuz": "bilançosuna göre ucuz"}
COMBINED = ("iki_ayri_dusus", "uc_ayri_dusus", "ust_uste_iki_dusus", "sert_dusus", "rsi_asiri_satim", "yillik_dip")
LABELS = PATTERNS | REPORT_PATTERNS | INSIDER_PATTERNS | {f"{p}+{c}": f"{PATTERNS[p]} + {text}" for p in COMBINED for c, text in CONDITIONS.items()}
REPORT_VALID_SESSIONS = 100


def swings(prices: np.ndarray, threshold: float) -> list[tuple[int, int, int, float]]:
    """Tamamlandığı gün bilinen dönüşler: (teyit günü, yön, uç nokta günü, uç nokta fiyatı).

    yön -1: tepeden `threshold` kadar düşüş teyit edildi (uç nokta tepedir). +1: dipten yükseliş (uç nokta diptir).
    """
    out, direction = [], 0
    high = low = None
    for i, p in enumerate(prices):
        if not p == p:
            continue
        if high is None:
            high = low = (i, p)
            continue
        if p > high[1]:
            high = (i, p)
        if p < low[1]:
            low = (i, p)
        if direction >= 0 and p <= high[1] * (1 - threshold):
            out.append((i, -1, *high))
            direction, low = -1, (i, p)
        elif direction <= 0 and p >= low[1] * (1 + threshold):
            out.append((i, 1, *low))
            direction, high = 1, (i, p)
    return out


def _stair_drops(prices: np.ndarray, count: int, step=0.10, window=126) -> list[int]:
    """Toparlanmadan üst üste `count` kez %10 düşüş; %10 yükseliş sayacı sıfırlar."""
    events, reference, low, hits = [], None, None, []
    for i, p in enumerate(prices):
        if not p == p:
            continue
        if reference is None or p > reference:
            reference, low, hits = p, p, [] if not hits or p > reference else hits
            continue
        low = min(low, p)
        if p >= low * (1 + step):
            reference, low, hits = p, p, []
        elif p <= reference * (1 - step):
            hits = [h for h in hits if i - h <= window] + [i]
            reference = low = p
            if len(hits) == count:
                events.append(i)
    return events


def _shapes(prices: np.ndarray) -> dict[str, list[int]]:
    """Çift dip/tepe ve omuz-baş-omuz; boyun çizgisi kırıldığı gün işaretlenir."""
    out = {"cift_dip": [], "cift_tepe": [], "omuz_bas_omuz": [], "ters_omuz_bas_omuz": []}
    marks = swings(prices, 0.05)
    for k in range(2, len(marks)):
        day, side, _, _ = marks[k]
        end = marks[k + 1][0] if k + 1 < len(marks) else len(prices)
        points = [(m[2], m[3]) for m in marks[max(0, k - 4):k + 1]]
        (d1, a), (_, neck), (d2, b) = points[-3:]
        names = ("cift_dip", "ters_omuz_bas_omuz") if side == 1 else ("cift_tepe", "omuz_bas_omuz")
        crossed = lambda level: next((i for i in range(day, min(end, day + 63)) if prices[i] * side > level * side), None)
        if abs(b / a - 1) <= 0.03 and 15 <= d2 - d1 <= 126:
            hit = crossed(neck)
            if hit is not None:
                out[names[0]].append(hit)
        if len(points) == 5:
            left, n1, head, n2, right = (p for _, p in points)
            extreme = head * side < min(left * side, right * side) - 0.03 * head
            if extreme and abs(right / left - 1) <= 0.05 and points[-1][0] - points[0][0] <= 189:
                hit = crossed(max(n1 * side, n2 * side) * side)
                if hit is not None:
                    out[names[1]].append(hit)
    return out


def indicators(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
    macd = close.ewm(span=12, min_periods=26).mean() - close.ewm(span=26, min_periods=26).mean()
    middle, deviation = close.rolling(20).mean(), close.rolling(20).std()
    return {"rsi": 100 - 100 / (1 + gain / loss.where(loss > 0)), "macd": macd - macd.ewm(span=9, min_periods=9).mean(),
            "band": (close - middle) / (2 * deviation.where(deviation > 0))}


def detect(close: pd.DataFrame, volume: pd.DataFrame) -> dict[str, np.ndarray]:
    """Örüntü adı -> (gün x hisse) doğru/yanlış tablosu."""
    tools = indicators(close)
    returns = close.pct_change(fill_method=None)
    enters = lambda condition: (condition & ~condition.shift(1, fill_value=False)).to_numpy()
    crosses = lambda a: ((a > 0) & (a.shift(1) <= 0)).to_numpy()
    average = close.rolling(50).mean() - close.rolling(200).mean()
    sma200 = close.rolling(200).mean()
    five = close / close.shift(5) - 1
    down, up = (returns < 0).astype(int), (returns > 0).astype(int)
    busy = volume > 3 * volume.rolling(63, min_periods=40).mean().shift(1)
    out = {
        "sert_dusus": enters(five <= -0.10), "sert_yukselis": enters(five >= 0.10),
        "bes_gun_dusus": enters(down.rolling(5).sum() == 5), "bes_gun_yukselis": enters(up.rolling(5).sum() == 5),
        "rsi_asiri_satim": enters(tools["rsi"] < 30), "rsi_asiri_alim": enters(tools["rsi"] > 70),
        "altin_kesisim": crosses(average), "olum_kesisimi": crosses(-average),
        "macd_yukari": crosses(tools["macd"]), "macd_asagi": crosses(-tools["macd"]),
        "bant_alti": enters(tools["band"] < -1), "bant_ustu": enters(tools["band"] > 1),
        "yillik_zirve": enters(close >= close.rolling(252).max()), "yillik_dip": enters(close <= close.rolling(252).min()),
        "hacimli_yukselis": (busy & (returns > 0.03)).to_numpy(), "hacimli_dusus": (busy & (returns < -0.03)).to_numpy(),
        "yukselen_trendde_geri_cekilme": enters((close > sma200) & (tools["rsi"] < 40) & (average > 0)),
    }
    for name in PATTERNS:
        out.setdefault(name, np.zeros(close.shape, bool))
    for j, ticker in enumerate(close.columns):
        prices = close[ticker].to_numpy(float)
        marks = swings(prices, 0.10)
        for side, names in ((-1, {2: "iki_ayri_dusus", 3: "uc_ayri_dusus"}), (1, {2: "iki_ayri_yukselis"})):
            days = [m[0] for m in marks if m[1] == side]
            for count, name in names.items():
                for k in range(count - 1, len(days)):
                    if days[k] - days[k - count + 1] <= 126 and (k < count or days[k] - days[k - count] > 126):
                        out[name][days[k], j] = True
        for count, name in ((2, "ust_uste_iki_dusus"), (3, "ust_uste_uc_dusus")):
            out[name][_stair_drops(prices, count), j] = True
        for name, days in _shapes(prices).items():
            out[name][days, j] = True
    return out


def add_reports(found: dict, close: pd.DataFrame, filings: pd.DataFrame, monthly: pd.DataFrame | None) -> dict:
    """Çeyrek raporu örüntüleri ve grafik + bilanço birleşimleri.

    Rapor, dosyalandığı günden sonraki ilk seansta bilinir sayılır. `monthly`, ay sonu
    bilanço göstergeleridir (`filing_features`); "ucuz" koşulu bir sonraki ay sonuna kadar geçerlidir.
    """
    shape, position = close.shape, {t: j for j, t in enumerate(close.columns)}
    out = dict(found) | {name: np.zeros(shape, bool) for name in REPORT_PATTERNS}
    growth = np.zeros(shape)  # +1: son çeyrek kârı geçen yıldan yüksek, -1: düşük, 0: bilinmiyor
    month_change = (close / close.shift(21) - 1).to_numpy()
    if "net_income_q" in filings:
        for ticker, table in filings.dropna(subset=["net_income_q", "net_income_q_prior"]).groupby("ticker"):
            if ticker not in position:
                continue
            j, last_end, streak = position[ticker], 0, 0
            for row in table.sort_values("filed").to_dict("records"):
                if row["net_income_q_end"] <= last_end:
                    continue  # aynı çeyreğin düzeltmesi yeni rapor değildir
                gap, last_end = row["net_income_q_end"] - last_end, row["net_income_q_end"]
                now, before = row["net_income_q"], row["net_income_q_prior"]
                sign = int(np.sign(now - before))
                streak = streak + sign if sign and streak * sign > 0 and gap <= 120 else sign
                i = int(close.index.searchsorted(pd.Timestamp(row["filed"]), side="right"))
                if i >= shape[0]:
                    continue
                growth[i:, j] = 0
                growth[i:i + REPORT_VALID_SESSIONS, j] = sign
                if row["filed"] < close.index[0]:
                    continue
                rising = before > 0 and now >= before * 1.10
                sales, sales_before = row.get("revenue_q"), row.get("revenue_q_prior")
                out["rapor_kar_artisi"][i, j] = rising
                out["rapor_kar_dususu"][i, j] = before > 0 and 0 < now <= before * 0.90
                out["rapor_zarardan_kara"][i, j] = before < 0 < now
                out["rapor_kardan_zarara"][i, j] = now < 0 < before
                out["uc_ceyrek_artis"][i, j] = streak == 3
                out["uc_ceyrek_azalis"][i, j] = streak == -3
                out["rapor_gelir_ve_kar"][i, j] = bool(rising and row.get("revenue_q_end") == last_end and sales_before
                                                       and sales_before > 0 and sales >= sales_before * 1.05)
                out["iyi_rapor_dusen_fiyat"][i, j] = bool(rising and month_change[i, j] <= -0.05)
    cheap = np.zeros(shape, bool)
    if monthly is not None and len(monthly):
        ranks = monthly.set_index("date")[["earnings_yield", "fcf_yield"]].groupby(level=0).rank(pct=True).mean(axis=1, skipna=False)
        wide = monthly.assign(cheap=(ranks >= 2 / 3).to_numpy()).pivot(index="date", columns="ticker", values="cheap")
        cheap = (wide.astype(float).reindex(index=close.index.union(wide.index)).ffill(limit=25)
                 .reindex(index=close.index, columns=close.columns).fillna(0).to_numpy() > 0)
    states = {"kar_artiyor": growth > 0, "kar_dusuyor": growth < 0, "ucuz": cheap}
    for name in COMBINED:
        for condition, state in states.items():
            out[f"{name}+{condition}"] = found[name] & state
    return out


def add_insiders(found: dict, close: pd.DataFrame, insiders: pd.DataFrame) -> dict:
    """Yönetici işlemleri; SEC'e bildirildiği günden sonraki ilk seansta bilinir sayılır."""
    shape = close.shape
    out = dict(found) | {name: np.zeros(shape, bool) for name in INSIDER_PATTERNS}
    change = (close / close.shift(63) - 1).to_numpy()
    for ticker, table in insiders.groupby("ticker"):
        if ticker not in close.columns:
            continue
        j = close.columns.get_loc(ticker)
        table = table.sort_values("filed")
        filed, buys, sells = table["filed"].to_numpy("datetime64[ns]"), table["buy_value"].to_numpy(), table["sell_value"].to_numpy()
        owners, sellers = table["owner"].to_numpy(), table["sellers"].to_numpy()
        for day in np.unique(filed):
            i = int(close.index.searchsorted(pd.Timestamp(day), side="right"))
            if i >= shape[0] or day < close.index[0].to_datetime64():
                continue
            today = filed == day
            month = (filed <= day) & (filed > day - np.timedelta64(30, "D"))
            bought = buys[today].sum()
            if bought > 0:
                out["yonetici_alimi"][i, j] |= bought >= 1e5
                out["buyuk_yonetici_alimi"][i, j] |= bought >= 1e6
                out["dususte_yonetici_alimi"][i, j] |= bought >= 1e5 and change[i, j] <= -0.10
                out["toplu_yonetici_alimi"][i, j] |= len(set(owners[month & (buys > 0)])) >= 3
            elif sellers[month].sum() >= 5 and sells[month].sum() >= 1e7:
                quarter = (filed <= day) & (filed > day - np.timedelta64(90, "D"))
                out["toplu_yonetici_satisi"][i, j] |= not (buys[quarter] > 0).any()
    return out


def _cooldown(table: np.ndarray) -> np.ndarray:
    kept = np.zeros_like(table)
    for j in range(table.shape[1]):
        last = -COOLDOWN
        for i in np.flatnonzero(table[:, j]):
            if i - last >= COOLDOWN:
                kept[i, j], last = True, i
    return kept


def _t_statistic(monthly: np.ndarray, lags: int) -> float:
    n, e = len(monthly), monthly - monthly.mean()
    variance = e @ e / n + sum(2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return float(monthly.mean() / math.sqrt(variance / n)) if variance > 0 else 0.0


def _measure(mask, future, excess, months, horizon, baseline_up) -> dict | None:
    rows, cols = np.nonzero(mask & np.isfinite(excess))
    if len(rows) < MIN_EVENTS:
        return None
    gains, raw = excess[rows, cols], future[rows, cols]
    # Aynı ayda onlarca hisse birlikte düşer; her ay tek gözlem sayılır.
    monthly = pd.Series(gains).groupby(months[rows]).mean().to_numpy()
    if len(monthly) < MIN_MONTHS:
        return None
    return {"events": int(len(rows)), "months": int(len(monthly)), "up_rate_pct": round(float((raw > 0).mean() * 100), 1),
            "usual_up_rate_pct": round(float(baseline_up[rows].mean() * 100), 1),
            "mean_return_pct": round(float(raw.mean() * 100), 2), "excess_pct": round(float(monthly.mean() * 100), 2),
            "t_stat": round(_t_statistic(monthly, max(1, horizon // 21)), 2)}


def scan(close: pd.DataFrame, volume: pd.DataFrame, members=None, filings=None, monthly=None, insiders=None) -> dict:
    """Bütün örüntüleri iki dönemde ölçer; karar yalnızca doğrulama dönemine dayanır."""
    found = detect(close, volume)
    if filings is not None:
        found = add_reports(found, close, filings, monthly)
    if insiders is not None:
        found = add_insiders(found, close, insiders)
    kind = lambda name: "grafik" if name in PATTERNS else "yonetici" if name in INSIDER_PATTERNS else "bilanco"
    detected = {name: _cooldown(table) for name, table in found.items()}
    index = close.index
    eligible = close.notna().to_numpy()
    if members is not None:
        columns = np.asarray(close.columns)
        for _, days in pd.Series(np.arange(len(index)), index=index).groupby(index.to_period("M")):
            eligible[days.to_numpy()] &= np.isin(columns, list(members(index[days.iloc[0]])))
    cut = int(index.searchsorted(index[-1] - pd.DateOffset(years=VALIDATION_YEARS)))
    months = index.to_period("M").astype(str).to_numpy()
    entry, results = close.shift(-1), []
    for horizon in HORIZONS:
        future = np.where(eligible, (close.shift(-1 - horizon) / entry - 1).to_numpy(), np.nan)
        count = np.maximum(np.isfinite(future).sum(axis=1), 1)
        excess = future - (np.nansum(future, axis=1) / count)[:, None]
        baseline_up = (future > 0).sum(axis=1) / count
        for name, table in detected.items():
            early, late = table.copy(), table.copy()
            early[max(cut - horizon - 1, 0):] = False  # sonucu doğrulama dönemine taşan olaylar keşfe girmez
            late[:cut] = False
            results.append({"name": name, "label": LABELS[name], "kind": kind(name), "horizon_days": horizon,
                            "discovery": _measure(early, future, excess, months, horizon, baseline_up),
                            "validation": _measure(late, future, excess, months, horizon, baseline_up)})
    promising = [r for r in results if r["discovery"] and r["validation"] and abs(r["discovery"]["t_stat"]) >= DISCOVERY_T]
    needed = float(norm.ppf(1 - 0.05 / max(len(promising), 1)))
    for r in results:
        r["verdict"] = "yetersiz" if not (r["discovery"] and r["validation"]) else "yok"
    for r in promising:
        sign = math.copysign(1, r["discovery"]["t_stat"])
        works = (sign * r["validation"]["t_stat"] >= needed and sign * r["validation"]["excess_pct"] / 100 > ROUND_TRIP_COST)
        r["verdict"] = "dogrulandi" if works else "kayboldu"
        r["direction"] = int(sign)
    recent = {name: [str(t) for t in close.columns[table[-5:].any(axis=0) & eligible[-1]]] for name, table in detected.items()}
    day = lambda i: index[i].date().isoformat()
    return {"discovery_period": [day(0), day(cut - 1)], "validation_period": [day(cut), day(-1)], "tests": len(results),
            "promising": len(promising), "needed_t": round(needed, 2), "confirmed": sum(r["verdict"] == "dogrulandi" for r in results),
            "patterns": results, "recent": recent}


def chart_features(close: pd.DataFrame, dates) -> pd.DataFrame:
    """Ay sonlarında gösterge değerleri ve oynaklığa göre ölçeklenmiş son altı ayın grafik biçimi."""
    tools, returns = indicators(close), close.pct_change(fill_method=None)
    counts = {s: np.zeros(close.shape) for s in (-1, 1)}
    for j, ticker in enumerate(close.columns):
        for day, side, _, _ in swings(close[ticker].to_numpy(float), 0.10):
            counts[side][day, j] = 1
    yearly = lambda table: pd.DataFrame(table, close.index, close.columns).rolling(252, min_periods=1).sum()
    drops, rises = yearly(counts[-1]), yearly(counts[1])
    low, up_days = close.rolling(252, min_periods=200).min(), (returns > 0).rolling(21).mean()
    logs = np.log(close)
    scale = returns.rolling(126, min_periods=100).std() * math.sqrt(PATH_STEPS * STEP)
    frames = []
    for day in pd.DatetimeIndex(dates):
        i = close.index.get_loc(day)
        frame = pd.DataFrame({"rsi_14": tools["rsi"].iloc[i], "macd_gap": tools["macd"].iloc[i] / close.iloc[i],
                              "band_position": tools["band"].iloc[i], "drops_12m": drops.iloc[i], "rises_12m": rises.iloc[i],
                              "dist_low_12m": close.iloc[i] / low.iloc[i] - 1, "up_days_1m": up_days.iloc[i]})
        if i >= PATH_STEPS * STEP:
            path = logs.iloc[[i - k * STEP for k in range(PATH_STEPS, -1, -1)]]
            shape = ((path - path.iloc[-1]) / scale.iloc[i]).iloc[:-1]
            frame[PATH_FEATURES] = shape.T.to_numpy()
            x = np.arange(PATH_STEPS + 1) - PATH_STEPS / 2
            values = path.to_numpy() - path.to_numpy().mean(axis=0)
            spread = np.sqrt((values ** 2).sum(axis=0) * (x ** 2).sum())
            frame["trend_fit_6m"] = np.divide(x @ values, spread, out=np.full(len(spread), np.nan), where=spread > 0)
        else:
            frame[PATH_FEATURES + ["trend_fit_6m"]] = np.nan
        frame.insert(0, "ticker", frame.index)
        frame.insert(0, "date", day)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
