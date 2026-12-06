"""Event-regime routing and per-regime LightGBM wrapper compatible with Contract 2/3."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from src.features.modeling import predictor_frame

REGIMES = ("concert", "baseball", "arena_sports")
MIN_REGIME_TRAIN_EVENTS = 20


def event_regime_series(df: pd.DataFrame) -> pd.Series:
    """Deterministic event regime per row from (venue_zone_id, event_type)."""
    etype = df["event_type"].astype(str).str.lower()
    venue = pd.to_numeric(df["venue_zone_id"], errors="coerce")
    is_concert = etype.str.contains("concert", na=False) | etype.str.contains("music", na=False)
    is_baseball = (~is_concert) & ((venue == 93) | (etype == "baseball"))
    return pd.Series(
        np.where(is_concert, "concert", np.where(is_baseball, "baseball", "arena_sports")),
        index=df.index,
        dtype=object,
    )


def event_regime(row: Any) -> str:
    """Deterministic event regime for a single row or dict."""
    etype = str(row["event_type"] if isinstance(row, dict) else row.event_type).lower()
    venue = int(row["venue_zone_id"] if isinstance(row, dict) else row.venue_zone_id)
    if "concert" in etype or "music" in etype:
        return "concert"
    if venue == 93 or etype == "baseball":
        return "baseball"
    return "arena_sports"


class RegimeLightGBMWrapper(BaseEstimator, RegressorMixin):
    """Single serializable estimator routing each row to its regime's CurveFeatures + LGBM pipeline."""

    expects_dataframe = True

    def __init__(
        self,
        global_preprocessor: Any = None,
        global_model: Any = None,
        global_feature_names: list[str] | None = None,
        regime_pipelines: dict[str, dict[str, Any]] | None = None,
        regime_params: dict[str, dict[str, Any]] | None = None,
    ):
        self.global_preprocessor = global_preprocessor
        self.global_model = global_model
        self.global_feature_names = list(global_feature_names or [])
        self.regime_pipelines = dict(regime_pipelines or {})
        self.regime_params = dict(regime_params or {})
        self.n_features_in_ = len(self.global_feature_names)

    def fit(self, X, y=None, **kwargs):
        """Accept pre-fitted pipelines or fit global/regime models when passed DataFrame X and y."""
        if self.global_model is not None and self.global_preprocessor is not None:
            self.n_features_in_ = len(self.global_feature_names)
            return self
        raise ValueError("Use train_regime_lgbm() to fit RegimeLightGBMWrapper with train/val splits.")

    def _route_components(self, regime: str) -> tuple[Any, Any, list[str]]:
        entry = self.regime_pipelines.get(regime)
        if entry is not None:
            return entry["preprocessor"], entry["model"], entry["feature_names"]
        return self.global_preprocessor, self.global_model, self.global_feature_names

    def predict(self, X) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            return self.global_model.predict(X)
        if X.empty:
            return np.empty(0, dtype=float)
        inputs = predictor_frame(X)
        regimes = event_regime_series(inputs)
        preds = np.empty(len(inputs), dtype=float)
        for regime, idx in regimes.groupby(regimes, sort=False).groups.items():
            pos = inputs.index.get_indexer(idx)
            prep, model, _ = self._route_components(str(regime))
            X_sub = prep.transform(inputs.loc[idx])
            preds[pos] = model.predict(X_sub)
        return preds

    def predict_contributions(self, df: pd.DataFrame) -> np.ndarray:
        """Exact TreeSHAP contributions aligned to global_feature_names (+ expected value column)."""
        inputs = predictor_frame(df)
        n_global = len(self.global_feature_names)
        out = np.zeros((len(inputs), n_global + 1), dtype=float)
        if inputs.empty:
            return out
        global_index = {name: i for i, name in enumerate(self.global_feature_names)}
        regimes = event_regime_series(inputs)
        for regime, idx in regimes.groupby(regimes, sort=False).groups.items():
            pos = inputs.index.get_indexer(idx)
            prep, model, sub_names = self._route_components(str(regime))
            X_sub = prep.transform(inputs.loc[idx])
            contrib = np.asarray(model.booster_.predict(X_sub, pred_contrib=True), dtype=float)
            for j, name in enumerate(sub_names):
                gi = global_index.get(name)
                if gi is not None:
                    out[pos, gi] = contrib[:, j]
            out[pos, -1] = contrib[:, -1]
        return out

    def shap_values(self, df: pd.DataFrame) -> np.ndarray:
        """Mean-compatible TreeSHAP matrix (n_rows, n_global_features) for evaluation_summary."""
        return self.predict_contributions(df)[:, :-1]

    def feature_importances_by_type(self, importance_type: str = "gain") -> np.ndarray:
        """Aggregate booster feature_importance across active sub-models onto global_feature_names."""
        n_global = len(self.global_feature_names)
        totals = np.zeros(n_global, dtype=float)
        global_index = {name: i for i, name in enumerate(self.global_feature_names)}
        entries = list(self.regime_pipelines.values())
        if not entries:
            entries = [{"model": self.global_model, "feature_names": self.global_feature_names}]
        for entry in entries:
            vals = np.asarray(
                entry["model"].booster_.feature_importance(importance_type=importance_type),
                dtype=float,
            )
            for j, name in enumerate(entry["feature_names"]):
                gi = global_index.get(name)
                if gi is not None:
                    totals[gi] += vals[j]
        return totals
