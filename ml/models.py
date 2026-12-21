"""Aday modeller, basitten karmaşığa. Hepsi aynı arayüzle eğitilir ve puan üretir."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from ml.features import FEATURES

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
    def __init__(self, alpha=2000.0):
        self.alpha = alpha

    def fit(self, frame):
        self.model = Ridge(alpha=self.alpha).fit(frame[FEATURES], frame["target"])
        return self

    def predict(self, frame):
        return self.model.predict(frame[FEATURES])


class BoostedRank:
    def __init__(self, seeds=(1, 2, 3)):
        self.seeds = seeds

    def fit(self, frame):
        self.models = [HistGradientBoostingRegressor(learning_rate=0.03, max_iter=120, max_depth=3, min_samples_leaf=300,
                                                     l2_regularization=20, max_features=0.5, early_stopping=False,
                                                     random_state=s).fit(frame[FEATURES], frame["target"])
                       for s in self.seeds]
        return self

    def predict(self, frame):
        return np.mean([m.predict(frame[FEATURES]) for m in self.models], axis=0)


class Ensemble:
    """Ridge, ağaç modeli ve düşük risk/momentum karışımının sıra ortalaması."""

    def fit(self, frame):
        self.parts = [RidgeRank().fit(frame), BoostedRank().fit(frame), MODELS["momentum_dusuk_risk"]()]
        return self

    def predict(self, frame):
        dates = frame["date"].to_numpy()
        ranks = [pd.Series(p.predict(frame)).groupby(dates).rank(pct=True).to_numpy() for p in self.parts]
        return np.mean(ranks, axis=0) - 0.5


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


# Sıra karmaşıklık sırasıdır: seçim kuralı eşitlikte daha basit olanı alır.
MODELS = {
    "momentum": lambda: Factor(mom_12_1=1.0),
    "dusuk_oynaklik": lambda: Factor(vol_12m=-1.0),
    "momentum_dusuk_risk": lambda: Factor(mom_12_1=0.5, vol_12m=-0.25, idio_vol_12m=-0.25),
    "ridge_sira": RidgeRank,
    "agac_sira": BoostedRank,
    "topluluk": Ensemble,
    "v2_tarzi": V2Style,
}
REFERENCE_ONLY = {"v2_tarzi"}
LABELS = {
    "momentum": "Momentum (12-1 ay)", "dusuk_oynaklik": "Düşük oynaklık",
    "momentum_dusuk_risk": "Momentum + düşük risk", "ridge_sira": "Ridge (sektöre göre sıra)",
    "agac_sira": "Sığ ağaçlar (sektöre göre sıra)", "topluluk": "Topluluk (üçünün ortalaması)",
    "v2_tarzi": "Eski yaklaşım (mutlak getiri)",
}
