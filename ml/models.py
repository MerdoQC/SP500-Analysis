"""Aday modeller, basitten karmaşığa. Hepsi aynı arayüzle eğitilir ve puan üretir."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

from ml.features import FEATURES
from ml.filings import FILING_FEATURES
from ml.patterns import CHART_FEATURES, PATH_FEATURES

ALL_FEATURES = FEATURES + FILING_FEATURES
RAW = [f"raw_{name}" for name in FEATURES]


class Factor:
    """Eğitim gerektirmeyen, işareti baştan belirlenmiş sıra ortalaması."""

    def __init__(self, **weights):
        self.weights = weights

    def fit(self, frame):
        return self

    def predict(self, frame):
        return sum(frame[name] * weight for name, weight in self.weights.items()).to_numpy()


class RidgeRank:
    def __init__(self, alpha=2000.0, features=FEATURES):
        self.alpha, self.features = alpha, features

    def fit(self, frame):
        self.model = Ridge(alpha=self.alpha).fit(frame[self.features], frame["target"])
        return self

    def predict(self, frame):
        return self.model.predict(frame[self.features])


class BoostedRank:
    def __init__(self, seeds=(1, 2, 3), features=FEATURES):
        self.seeds, self.features = seeds, features

    def fit(self, frame):
        self.models = [HistGradientBoostingRegressor(learning_rate=0.03, max_iter=120, max_depth=3, min_samples_leaf=300,
                                                     l2_regularization=20, max_features=0.5, early_stopping=False,
                                                     random_state=s).fit(frame[self.features], frame["target"])
                       for s in self.seeds]
        return self

    def predict(self, frame):
        return np.mean([m.predict(frame[self.features]) for m in self.models], axis=0)


class Ensemble:
    """Ridge, ağaç modeli ve basit bir kuralın sıra ortalaması."""

    def __init__(self, features=FEATURES, rule="momentum_dusuk_risk"):
        self.features, self.rule = features, rule

    def fit(self, frame):
        self.parts = [RidgeRank(features=self.features).fit(frame), BoostedRank(features=self.features).fit(frame), MODELS[self.rule]()]
        return self

    def predict(self, frame):
        dates = frame["date"].to_numpy()
        ranks = [pd.Series(p.predict(frame)).groupby(dates).rank(pct=True).to_numpy() for p in self.parts]
        return np.mean(ranks, axis=0) - 0.5


def last_five_years(frame):
    return frame[frame["date"] > frame["date"].max() - pd.DateOffset(years=5)]


class SimilarCharts:
    """Son altı ayın grafiğini önceki beş yılın bütün grafikleriyle kıyaslar; benzeyenlerin sonraki getirisini kullanır."""

    def __init__(self, neighbors=200):
        self.neighbors = neighbors

    def fit(self, frame):
        frame = last_five_years(frame)
        self.index = NearestNeighbors(n_neighbors=min(self.neighbors, len(frame)), algorithm="brute").fit(frame[PATH_FEATURES].to_numpy())
        self.target = frame["target"].to_numpy()
        return self

    def predict(self, frame):
        return self.target[self.index.kneighbors(frame[PATH_FEATURES].to_numpy(), return_distance=False)].mean(axis=1)


class ChartTrees(BoostedRank):
    """Teknik göstergeler ve grafik biçiminden örüntü öğrenir; son beş yılla eğitilir."""

    def __init__(self):
        super().__init__(features=FEATURES + CHART_FEATURES + PATH_FEATURES)

    def fit(self, frame):
        return super().fit(last_five_years(frame))


class ChartFilingTrees(BoostedRank):
    """Grafik örüntüsü, teknik göstergeler ve bilanço birlikte; son beş yılla eğitilir."""

    def __init__(self):
        super().__init__(features=ALL_FEATURES + CHART_FEATURES + PATH_FEATURES)

    def fit(self, frame):
        return super().fit(last_five_years(frame))


class V2Style:
    """Eski yaklaşımın karşılığı: ham göstergeler, mutlak getiri hedefi, derin ağaçlar."""

    def fit(self, frame):
        low, high = frame["forward_return"].quantile([0.01, 0.99])
        self.sectors = sorted(frame["sector"].unique())
        self.model = HistGradientBoostingRegressor(learning_rate=0.04, max_iter=400, max_leaf_nodes=20,
                                                   min_samples_leaf=50, l2_regularization=5, random_state=42)
        self.model.fit(self._matrix(frame), frame["forward_return"].clip(low, high))
        return self

    def _matrix(self, frame):
        codes = pd.Categorical(frame["sector"], categories=self.sectors).codes
        raw = frame[RAW].replace([np.inf, -np.inf], np.nan)
        market = {f"piyasa_{c}": raw[c].groupby(frame["date"]).transform("median") for c in ("raw_ret_3m", "raw_ret_6m", "raw_mom_12_1")}
        return raw.assign(sector=codes, **market)

    def predict(self, frame):
        return self.model.predict(self._matrix(frame))


# İşaretler sonuçlara bakılarak değil, yerleşik faktör literatürüne göre belirlendi.
VALUE = {"earnings_yield": 0.25, "fcf_yield": 0.25, "book_to_price": 0.25, "sales_yield": 0.25}
QUALITY = {"gross_profitability": 0.2, "return_on_assets": 0.2, "accruals": -0.2, "asset_growth": -0.2, "share_issuance": -0.2}


def _blend(*parts):
    return {name: weight / len(parts) for part in parts for name, weight in part.items()}


# Sıra karmaşıklık sırasıdır: seçim kuralı eşitlikte daha basit olanı alır.
MODELS = {
    "momentum": lambda: Factor(mom_12_1=1.0),
    "dusuk_oynaklik": lambda: Factor(vol_12m=-1.0),
    "momentum_dusuk_risk": lambda: Factor(mom_12_1=0.5, vol_12m=-0.25, idio_vol_12m=-0.25),
    "deger": lambda: Factor(**VALUE),
    "kalite": lambda: Factor(**QUALITY),
    "deger_kalite": lambda: Factor(**_blend(VALUE, QUALITY)),
    "deger_kalite_momentum": lambda: Factor(**_blend(VALUE, QUALITY, {"mom_12_1": 1.0})),
    "ridge_sira": RidgeRank,
    "ridge_bilanco": lambda: RidgeRank(features=ALL_FEATURES),
    "agac_sira": BoostedRank,
    "agac_bilanco": lambda: BoostedRank(features=ALL_FEATURES),
    "topluluk": Ensemble,
    "topluluk_bilanco": lambda: Ensemble(ALL_FEATURES, "deger_kalite_momentum"),
    "benzer_grafik": SimilarCharts,
    "grafik_agac": ChartTrees,
    "grafik_bilanco_agac": ChartFilingTrees,
    "v2_tarzi": V2Style,
}
NEEDS_FILINGS = {"deger", "kalite", "deger_kalite", "deger_kalite_momentum", "ridge_bilanco", "agac_bilanco", "topluluk_bilanco"}
NEEDS_CHARTS = {"benzer_grafik", "grafik_agac", "grafik_bilanco_agac"}
NEEDS_FILINGS |= {"grafik_bilanco_agac"}
REFERENCE_ONLY = {"v2_tarzi"}
LABELS = {
    "grafik_bilanco_agac": "Grafik + bilanço ağaçları (son 5 yıl)",
    "benzer_grafik": "Benzer grafikler (son 5 yıl)", "grafik_agac": "Grafik örüntüsü ağaçları (son 5 yıl)",
    "deger": "Değer (bilanço)", "kalite": "Kalite (bilanço)", "deger_kalite": "Değer + kalite (bilanço)",
    "deger_kalite_momentum": "Değer + kalite + momentum", "ridge_bilanco": "Ridge + bilanço",
    "agac_bilanco": "Sığ ağaçlar + bilanço", "topluluk_bilanco": "Topluluk + bilanço",
    "momentum": "Momentum (12-1 ay)", "dusuk_oynaklik": "Düşük oynaklık",
    "momentum_dusuk_risk": "Momentum + düşük risk", "ridge_sira": "Ridge (sektöre göre sıra)",
    "agac_sira": "Sığ ağaçlar (sektöre göre sıra)", "topluluk": "Topluluk (üçünün ortalaması)",
    "v2_tarzi": "Eski yaklaşım (mutlak getiri)",
}
