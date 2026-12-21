"""Teknik analiz yöntemlerinin hisse bazında doğruluk karnesi.

Her yöntem yalnızca o güne kadarki veriyle yükseliş (+1) veya düşüş (-1) sinyali verir.
Giriş ertesi kapanıştır; sinyal, vade sonunda fiyat aynı yöne gittiyse doğrudur.
"Gerçekçi beklenti", geçmiş doğruluğu benzer olan yöntemlerin SONRAKİ üç ayda gerçekte
ne kadar tuttuğundan gelir (`calibrate`).
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm

from backend.market_calendar import is_session_complete
from backend.update_data import LATEST_JSON, SITE_DATA_DIR, RefreshError, write_atomic
from ml.patterns import _shapes, _t_statistic, swings

METHODS = {
    "fib_38": "Fibonacci %38,2 dönüşü", "fib_50": "Fibonacci %50 dönüşü", "fib_62": "Fibonacci %61,8 dönüşü",
    "rsi": "RSI (30/70)", "rsi_uyumsuzluk": "RSI uyumsuzluğu", "macd": "MACD kesişimi", "stokastik": "Stokastik (20/80)",
    "cci": "CCI (±100)", "mfi": "Para akışı endeksi (MFI)", "bollinger_donus": "Bollinger bandından dönüş",
    "bollinger_kirilim": "Bollinger daralma sonrası kırılım", "ort_20_50": "20/50 ortalama kesişimi", "ort_50_200": "50/200 ortalama kesişimi",
    "ort_200": "200 günlük ortalama kesişimi", "ichimoku": "Ichimoku bulut kırılımı", "adx": "ADX / yön göstergesi",
    "sar": "Parabolik SAR", "supertrend": "SuperTrend", "donchian": "Donchian 20 kırılımı (Turtle)", "obv": "Hacim dengesi (OBV)",
    "yutan_mum": "Yutan mum", "cekic": "Çekiç / kayan yıldız", "cift_dip_tepe": "Çift dip / çift tepe", "omuz_bas_omuz": "Omuz-baş-omuz",
}
TERMS = {"hafta": {"label": "1 hafta", "chart": "günlük grafik", "days": 5}, "ay": {"label": "1 ay", "chart": "günlük grafik", "days": 21},
         "uc_ay": {"label": "3 ay", "chart": "haftalık grafik", "days": 63}}
WINDOWS = {"3a": ("Son 3 ay", 63), "6a": ("Son 6 ay", 126), "1y": ("Son 1 yıl", 252), "5y": ("Son 5 yıl", 1260)}
BINS = [0, 40, 50, 60, 70, 80, 101]
MIN_SIGNALS = 5
QUARTER = 63
YEARS = 11
STATS_MAX_AGE_DAYS = 6


def _cross(a: pd.DataFrame, b) -> np.ndarray:
    d = a - b
    return ((d > 0) & (d.shift(1) <= 0)).to_numpy().astype(np.int8) - ((d < 0) & (d.shift(1) >= 0)).to_numpy().astype(np.int8)


def _leaves(x: pd.DataFrame, low: float, high: float) -> np.ndarray:
    """Aşırı satım bölgesinden yukarı çıkış +1, aşırı alımdan aşağı iniş -1."""
    return (((x > low) & (x.shift(1) <= low)).to_numpy().astype(np.int8) - ((x < high) & (x.shift(1) >= high)).to_numpy().astype(np.int8))


def _smooth(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.ewm(alpha=1 / n, min_periods=n).mean()


def fibonacci(high, low, close, ratio: float) -> list[tuple[int, int]]:
    """En az %10'luk hareketin `ratio` kadarı geri alınıp fiyat yeniden ana yöne dönünce sinyal."""
    events, marks = [], swings(close, 0.05)
    for k in range(1, len(marks)):
        confirmed, side, end_day, end = marks[k]
        begin, trend = marks[k - 1][3], -side  # tepe teyidi (side -1) öncesindeki hareket yukarıdır
        if abs(end / begin - 1) < 0.10:
            continue
        level, touched = end - ratio * (end - begin), False
        for i in range(end_day + 1, min(end_day + 64, len(close))):
            if (close[i] - end) * trend > 0 or (close[i] - begin) * trend < 0:
                break
            touched |= bool(((low if trend > 0 else high)[i] - level) * trend <= 0)
            if touched and i >= confirmed and (close[i] - level) * trend > 0 and (close[i] - close[i - 1]) * trend > 0:
                events.append((i, trend))
                break
    return events


def parabolic_sar(high, low, step=0.02, limit=0.2) -> np.ndarray:
    out = np.zeros(len(high), np.int8)
    valid = np.flatnonzero(np.isfinite(high) & np.isfinite(low))
    if len(valid) < 3:
        return out
    trend, sar, extreme, speed = 1, low[valid[0]], high[valid[0]], step
    for a, b in zip(valid, valid[1:]):
        sar += speed * (extreme - sar)
        sar = min(sar, low[a]) if trend > 0 else max(sar, high[a])
        if (low[b] < sar) if trend > 0 else (high[b] > sar):
            trend, sar, speed = -trend, extreme, step
            extreme = low[b] if trend < 0 else high[b]
            out[b] = trend
        elif (high[b] > extreme) if trend > 0 else (low[b] < extreme):
            extreme, speed = high[b] if trend > 0 else low[b], min(speed + step, limit)
    return out


def supertrend(high, low, close, atr, factor=3.0) -> np.ndarray:
    out, trend, upper, lower = np.zeros(len(close), np.int8), 0, np.inf, -np.inf
    for i in range(1, len(close)):
        if not (np.isfinite(atr[i]) and np.isfinite(close[i]) and np.isfinite(close[i - 1])):
            continue
        middle = (high[i] + low[i]) / 2
        up, down = middle + factor * atr[i], middle - factor * atr[i]
        upper = up if up < upper or close[i - 1] > upper else upper
        lower = down if down > lower or close[i - 1] < lower else lower
        new = 1 if close[i] > upper else -1 if close[i] < lower else trend
        if trend and new != trend:
            out[i] = new
        trend = new or (1 if close[i] > middle else -1)
    return out


def _divergence(close, rsi) -> list[tuple[int, int]]:
    events, last = [], {}
    for confirmed, side, day, price in swings(close, 0.05):
        if side in last:
            old_day, old_price = last[side]
            if day - old_day <= 126 and (price - old_price) * side < 0 and (rsi[day] - rsi[old_day]) * side > 0:
                events.append((confirmed, side))
        last[side] = (day, price)
    return events


def signals(bars: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Yöntem -> (çubuk x hisse) tablosu: +1 yükseliş, -1 düşüş, 0 sinyal yok."""
    o, h, l, c, v = (bars[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    change = c.diff()
    gain, loss = _smooth(change.clip(lower=0), 14), _smooth(-change.clip(upper=0), 14)
    rsi = 100 - 100 / (1 + gain / loss.where(loss > 0))
    macd = c.ewm(span=12, min_periods=26).mean() - c.ewm(span=26, min_periods=26).mean()
    typical = (h + l + c) / 3
    span = h.rolling(14).max() - l.rolling(14).min()
    stochastic = ((c - l.rolling(14).min()) / span.where(span > 0) * 100).rolling(3).mean()
    average = typical.rolling(20).mean()
    deviation = sum((typical.shift(k) - average).abs() for k in range(20)) / 20
    flow = typical * v
    rising, falling = flow.where(typical.diff() > 0, 0).rolling(14).sum(), flow.where(typical.diff() < 0, 0).rolling(14).sum()
    middle, sd = c.rolling(20).mean(), c.rolling(20).std()
    width = 4 * sd / middle
    squeezed = (width <= width.rolling(120).quantile(0.2)).rolling(5).max().shift(1) > 0
    midpoint = lambda n: (h.rolling(n).max() + l.rolling(n).min()) / 2
    spans = ((midpoint(9) + midpoint(26)) / 2).shift(26), midpoint(52).shift(26)
    top, bottom = np.maximum(*spans), np.minimum(*spans)
    previous = c.shift(1)
    true_range = np.maximum(np.maximum(h - l, (h - previous).abs()), (l - previous).abs())
    atr = _smooth(true_range, 14)
    up, down = h.diff(), -l.diff()
    plus = 100 * _smooth(up.where((up > down) & (up > 0), 0), 14) / atr
    minus = 100 * _smooth(down.where((down > up) & (down > 0), 0), 14) / atr
    strength = _smooth(100 * (plus - minus).abs() / (plus + minus).where(plus + minus > 0), 14)
    balance = (np.sign(change).fillna(0) * v.fillna(0)).cumsum()
    body, ago = (c - o).abs(), (c.shift(1) - o.shift(1))
    size = (h - l).where(h > l)
    lower_wick, upper_wick = np.minimum(o, c) - l, h - np.maximum(o, c)
    trend10 = c.shift(1) / c.shift(11) - 1
    sign = lambda a, b: a.fillna(False).to_numpy().astype(np.int8) - b.fillna(False).to_numpy().astype(np.int8)
    out = {
        "rsi": _leaves(rsi, 30, 70), "macd": _cross(macd, macd.ewm(span=9, min_periods=9).mean()), "stokastik": _leaves(stochastic, 20, 80),
        "cci": _leaves((typical - average) / (0.015 * deviation.where(deviation > 0)), -100, 100),
        "mfi": _leaves(100 * rising / (rising + falling).where(rising + falling > 0), 20, 80),
        "bollinger_donus": sign((c > middle - 2 * sd) & (previous <= (middle - 2 * sd).shift(1)), (c < middle + 2 * sd) & (previous >= (middle + 2 * sd).shift(1))),
        "bollinger_kirilim": sign(squeezed & (c > middle + 2 * sd) & (previous <= (middle + 2 * sd).shift(1)), squeezed & (c < middle - 2 * sd) & (previous >= (middle - 2 * sd).shift(1))),
        "ort_20_50": _cross(middle, c.rolling(50).mean()), "ort_50_200": _cross(c.rolling(50).mean(), c.rolling(200).mean()),
        "ort_200": _cross(c, c.rolling(200).mean()),
        "ichimoku": sign((c > top) & (previous <= top.shift(1)), (c < bottom) & (previous >= bottom.shift(1))),
        "adx": _cross(plus, minus) * (strength > 20).to_numpy().astype(np.int8),
        "donchian": sign((c > h.rolling(20).max().shift(1)) & (previous <= h.rolling(20).max().shift(2)), (c < l.rolling(20).min().shift(1)) & (previous >= l.rolling(20).min().shift(2))),
        "obv": _cross(balance, balance.rolling(20).mean()),
        "yutan_mum": sign((ago < 0) & (c > o) & (c >= o.shift(1)) & (o <= previous) & (body > ago.abs()) & (trend10 < 0), (ago > 0) & (c < o) & (c <= o.shift(1)) & (o >= previous) & (body > ago.abs()) & (trend10 > 0)),
        "cekic": sign((lower_wick >= 2 * body) & (upper_wick <= 0.1 * size) & (trend10 < -0.03), (upper_wick >= 2 * body) & (lower_wick <= 0.1 * size) & (trend10 > 0.03)),
    }
    for name in METHODS:
        out.setdefault(name, np.zeros(c.shape, np.int8))
    for j, ticker in enumerate(c.columns):
        hj, lj, cj = (x[ticker].to_numpy(float) for x in (h, l, c))
        for name, ratio in (("fib_38", 0.382), ("fib_50", 0.5), ("fib_62", 0.618)):
            for i, side in fibonacci(hj, lj, cj, ratio):
                out[name][i, j] = side
        out["sar"][:, j] = parabolic_sar(hj, lj)
        out["supertrend"][:, j] = supertrend(hj, lj, cj, atr[ticker].to_numpy())
        for i, side in _divergence(cj, rsi[ticker].to_numpy()):
            out["rsi_uyumsuzluk"][i, j] = side
        for name, days in _shapes(cj).items():
            out["cift_dip_tepe" if name.startswith("cift") else "omuz_bas_omuz"][days, j] = 1 if name in ("cift_dip", "ters_omuz_bas_omuz") else -1
    return {name: out[name] for name in METHODS}


def weekly(bars: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], np.ndarray]:
    """Tamamlanmış haftalar ve her haftanın son seansının sıra numarası."""
    index = bars["Close"].index
    weeks = index.to_period("W-FRI")
    rules = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    out = {k: getattr(bars[k].groupby(weeks), rule)() for k, rule in rules.items()}
    last = pd.Series(np.arange(len(index))).groupby(weeks).last().to_numpy()
    if index[-1].weekday() < 4:  # içinde bulunulan hafta bitmedi
        out, last = {k: x.iloc[:-1] for k, x in out.items()}, last[:-1]
    return out, last


def all_signals(bars) -> dict[str, dict[str, np.ndarray]]:
    daily = signals(bars)
    by_week, last = weekly(bars)
    placed = {}
    for name, table in signals(by_week).items():
        placed[name] = np.zeros(bars["Close"].shape, np.int8)
        placed[name][last] = table
    return {"hafta": daily, "ay": daily, "uc_ay": placed}


def outcomes(close: pd.DataFrame, days: int) -> np.ndarray:
    """Ertesi kapanıştan vade sonuna getiri; sonucu belli olmayanlar NaN."""
    return (close.shift(-1 - days) / close.shift(-1) - 1).to_numpy()


def _ledger(table: np.ndarray, future: np.ndarray):
    """Sonucu belli sinyaller: (yükseliş, düşüş, doğru) günlük sayaçları."""
    known = np.isfinite(future)
    ups, downs = (table > 0) & known, (table < 0) & known
    return ups, downs, (ups & (future > 0)) | (downs & (future < 0))


def _known_by(x: np.ndarray, delay: int) -> np.ndarray:
    """Birikimli toplam; olay, sonucunun belli olduğu gün sayılır."""
    shifted = np.zeros((len(x) + 1, x.shape[1]), np.int32)
    shifted[delay + 1:] = x[:len(x) - delay]
    return shifted.cumsum(axis=0)


def _between(total: np.ndarray, end: int, length: int) -> np.ndarray:
    return total[end] - total[max(end - length, 0)]


def scoreboard(close: pd.DataFrame, found: dict) -> dict:
    """Hisse x yöntem x dönem karnesi, genel sıralama ve gerçekçi beklenti tablosu."""
    n = len(close)
    stocks = {t: {} for t in close.columns}
    ranking, calibration, picks = {}, {}, {}
    months = close.index.to_period("M").astype(str).to_numpy()
    tests = len(METHODS) * len(TERMS)
    needed = float(norm.ppf(1 - 0.05 / tests))
    for term, info in TERMS.items():
        future, delay = outcomes(close, info["days"]), info["days"] + 1
        known = np.isfinite(future)
        market_up = np.where(known.any(axis=1), (future > 0).sum(axis=1) / np.maximum(known.sum(axis=1), 1), np.nan)
        up_total, known_total = _known_by(future > 0, delay), _known_by(known, delay)
        ends = [e for e in range(n - QUARTER - delay, 252, -QUARTER)][:20]
        bins = {w: np.zeros((len(BINS) - 1, 3)) for w in WINDOWS}
        best = {w: {e: (np.full(close.shape[1], -1.0), np.zeros((3, close.shape[1]))) for e in ends} for w in WINDOWS}
        ranking[term] = {w: [] for w in WINDOWS}
        cells = {w: [] for w in WINDOWS}
        for name in METHODS:
            table = found[term][name]
            ups, downs, right = _ledger(table, future)
            fired = ups | downs
            expected = np.where(ups, market_up[:, None], 0) + np.where(downs, 1 - market_up[:, None], 0)
            up_t, down_t, right_t = (_known_by(x, delay) for x in (ups, downs, right))
            fired_c, right_c, expected_c = (np.vstack([np.zeros(close.shape[1]), x.cumsum(axis=0)]) for x in (fired, right, expected))
            for w, (_, length) in WINDOWS.items():
                u, d, r = (_between(x, n, length) for x in (up_t, down_t, right_t))
                rate = _between(up_total, n, length) / np.maximum(_between(known_total, n, length), 1)
                total = u + d
                usual = np.where(total > 0, (u * rate + d * (1 - rate)) / np.maximum(total, 1), 0)
                cells[w].append((total, r, np.rint(usual * 100).astype(int)))
                rows = np.arange(max(n - delay - length, 0), n - delay)
                count = int(fired[rows].sum())
                if count >= 100:
                    edge = np.where(fired, right - expected, 0)[rows].sum(axis=1)
                    monthly = pd.DataFrame({"e": edge, "n": fired[rows].sum(axis=1)}).groupby(months[rows]).sum()
                    monthly = (monthly["e"] / monthly["n"].where(monthly["n"] > 0)).dropna().to_numpy()
                    t = _t_statistic(monthly, max(1, info["days"] // 21)) if len(monthly) >= 24 else None
                    ranking[term][w].append({"method": name, "signals": count, "accuracy_pct": round(right[rows].sum() / count * 100, 1),
                                             "usual_pct": round(expected[rows].sum() / count * 100, 1), "t_stat": None if t is None else round(t, 2),
                                             "reliable": bool(t is not None and t >= needed)})
                for e in ends:
                    past = _between(up_t, e, length) + _between(down_t, e, length)
                    enough = past >= MIN_SIGNALS
                    share = np.where(enough, _between(right_t, e, length) / np.maximum(past, 1), -1.0)
                    later = np.array([x[e + QUARTER] - x[e] for x in (fired_c, right_c, expected_c)])
                    place = np.digitize(share * 100, BINS) - 1
                    for b in range(len(BINS) - 1):
                        bins[w][b] += later[:, enough & (place == b)].sum(axis=1)
                    top, chosen = best[w][e]
                    better = enough & (share > top) & (later[0] > 0)
                    top[better], chosen[:, better] = share[better], later[:, better]
        for w in WINDOWS:
            ranking[term][w].sort(key=lambda x: x["usual_pct"] - x["accuracy_pct"])
            for j, ticker in enumerate(close.columns):
                stocks[ticker].setdefault(term, {})[w] = [int(x[j]) for cell in cells[w] for x in cell]
        calibration[term] = {w: [{"from": BINS[b], "to": min(BINS[b + 1], 100), "signals": int(row[0]),
                                  "actual_pct": round(row[1] / row[0] * 100, 1) if row[0] >= 100 else None,
                                  "usual_pct": round(row[2] / row[0] * 100, 1) if row[0] >= 100 else None}
                                 for b, row in enumerate(bins[w])] for w in WINDOWS}
        picks[term] = {}
        for w in WINDOWS:
            shares = np.concatenate([top[top >= 0] for top, _ in best[w].values()]) if ends else np.array([])
            total = sum((chosen.sum(axis=1) for _, chosen in best[w].values()), np.zeros(3))
            picks[term][w] = ({"past_pct": round(float(shares.mean() * 100), 1), "next_pct": round(total[1] / total[0] * 100, 1),
                               "usual_pct": round(total[2] / total[0] * 100, 1), "signals": int(total[0])} if total[0] >= 100 else None)
    return {"methods": METHODS, "terms": TERMS, "windows": {k: v[0] for k, v in WINDOWS.items()}, "min_signals": MIN_SIGNALS,
            "needed_t": round(needed, 2), "ranking": ranking, "calibration": calibration, "best_pick_test": picks, "stocks": stocks}


def current_signals(index: pd.DatetimeIndex, columns, found: dict) -> dict:
    """Son 5 seansta sinyal veren yöntemler: hisse -> [yöntem, vade, yön, tarih]."""
    out = {}
    for term in ("ay", "uc_ay"):
        for name, table in found[term].items():
            recent = table[-5:]
            for j in np.flatnonzero(recent.any(axis=0)):
                i = int(np.flatnonzero(recent[:, j])[-1])
                out.setdefault(str(columns[j]), []).append([name, "gunluk" if term == "ay" else "haftalik", int(recent[i, j]),
                                                            index[len(index) - len(recent) + i].date().isoformat()])
    return out


def download_bars(symbols: dict[str, str], years: int) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    start = (pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=years)).date().isoformat()
    parts, names = {k: [] for k in ("Open", "High", "Low", "Close", "Volume")}, sorted(symbols)
    for i in range(0, len(names), 100):
        raw = yf.download(names[i:i + 100], start=start, auto_adjust=True, progress=False, threads=True)
        for key, tables in parts.items():
            tables.append(raw[key])
        time.sleep(1)
    bars = {k: pd.concat(t, axis=1).rename(columns=symbols) for k, t in parts.items()}
    # Yahoo'nun yarım gönderdiği seans ve açık seans kullanılmaz.
    keep = bars["Close"].notna().mean(axis=1).ge(0.5) & [is_session_complete(d.date()) for d in bars["Close"].index]
    columns = bars["Close"].columns[bars["Close"].notna().sum() > 60]
    if len(columns) < 0.8 * len(symbols):
        raise RefreshError("Teknik analiz için fiyat geçmişi eksik indi")
    return {k: t.loc[keep, columns] for k, t in bars.items()}


def main(full: bool) -> None:
    now = datetime.now(timezone.utc)
    rows = json.loads(LATEST_JSON.read_text(encoding="utf-8"))
    path = SITE_DATA_DIR / "technical.json"
    if not full and path.exists():
        made = datetime.fromisoformat(json.loads(path.read_text(encoding="utf-8"))["generated_at"])
        full = (now - made).days >= STATS_MAX_AGE_DAYS
    else:
        full = True
    bars = download_bars({r["yf_ticker"]: r["ticker"] for r in rows}, YEARS if full else 3)
    found = all_signals(bars)
    close = bars["Close"]
    compact = {"ensure_ascii": False, "separators": (",", ":"), "allow_nan": False}
    session = close.index[-1].date().isoformat()
    write_atomic(SITE_DATA_DIR / "signals.json", json.dumps({"session": session, "signals": current_signals(close.index, close.columns, found)}, **compact))
    if full:
        board = scoreboard(close, found) | {"generated_at": now.isoformat(), "session": session}
        write_atomic(path, json.dumps(board, **compact))
        print(json.dumps({"en iyi seçim sınaması": board["best_pick_test"]}, ensure_ascii=False))


if __name__ == "__main__":
    main("--full" in sys.argv)
