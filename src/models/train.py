"""Train/validation search, or optional XGBoost held-out comparison; no artifact writes."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from src.features.modeling import TARGET, chronological_split, make_preprocessor, predictor_frame
from src.models.evaluate import (
    compute_metrics, compute_r2, grouped_metrics, peak_errors, rmse_improvement,
    summarize_peaks, supplemental_evaluation,
)
from src.models.regime import (
    MIN_REGIME_TRAIN_EVENTS, REGIMES, RegimeLightGBMWrapper, event_regime_series,
)

SEED = 42
LGBM_FIXED_PARAMS = dict(learning_rate=0.03, max_depth=6,
                         reg_alpha=1.0, random_state=SEED, n_jobs=1,
                         deterministic=True, force_col_wise=True, verbosity=-1)
RIDGE_ALPHAS = (0.1, 1, 10, 100)
LGBM_SEARCH = [
    dict(num_leaves=leaves, min_child_samples=minimum, n_estimators=trees, reg_lambda=lam)
    for leaves, minimum, trees, lam in product((7, 15, 23), (10, 20, 32), (150, 250), (0.0, 0.1, 1.0, 5.0))
]
XGB_FIXED_PARAMS = dict(objective="reg:squarederror", learning_rate=0.03,
                        min_child_weight=20, reg_alpha=1.0, reg_lambda=10.0,
                        tree_method="hist", random_state=SEED, n_jobs=1)
XGB_SEARCH = [dict(max_depth=depth, n_estimators=trees)
              for depth, trees in product((2, 3), (100, 250))]


def compute_log_ratio_target(actual: pd.Series | np.ndarray, baseline: pd.Series | np.ndarray) -> np.ndarray:
    """Multiplicative log-ratio target: log(clip(actual, 1.0) / clip(baseline, 1.0))."""
    num = np.clip(np.asarray(actual, dtype=float), 1.0, None)
    den = np.clip(np.asarray(baseline, dtype=float), 1.0, None)
    return np.log(num / den)


def _target_values(frame: pd.DataFrame, target: str, target_mode: str,
                   actual_col: str | None, baseline_col: str | None) -> np.ndarray:
    if target_mode == "log_ratio":
        if not actual_col or not baseline_col:
            raise ValueError("actual_col and baseline_col are required for log_ratio target_mode")
        return compute_log_ratio_target(frame[actual_col], frame[baseline_col])
    return frame[target].to_numpy(dtype=float)


def lgbm_monotone_constraints(prep) -> list[int]:
    """Enforce non-negative (+1) monotonicity on rain features (precipitation_mm, is_raining); 0 elsewhere."""
    return [1 if str(name) in ("precipitation_mm", "is_raining") else 0 for name in prep.get_feature_names_out()]


def select_model(candidates, X_train, y_train, X_val, y_val):
    """Fit candidates on training only with uniform weights; choose minimum validation RMSE."""
    records, best_model, best_rmse = [], None, float("inf")
    for params, model in candidates:
        model.fit(X_train, y_train)
        train = compute_metrics(y_train, model.predict(X_train))
        val = compute_metrics(y_val, model.predict(X_val))
        records.append({"params": params, "train_rmse": train["rmse"],
                        "train_mae": train["mae"], "val_rmse": val["rmse"],
                        "val_mae": val["mae"]})
        if val["rmse"] < best_rmse:
            best_model, best_rmse = model, val["rmse"]
    if best_model is None:
        raise ValueError("At least one candidate is required")
    return best_model, pd.DataFrame(records)


def train_validate(data, target=TARGET, target_mode="additive",
                   actual_col=None, baseline_col=None):
    """Test rows participate only in split reconstruction, never transformation/scoring.

    Trains and validation-selects a separate CurveFeatures + LGBMRegressor per event
    regime (`concert`, `baseball`, `arena_sports`) when >= 20 training events exist,
    falling back to a global model otherwise. No refitting on combined train/val.
    """
    rows = chronological_split(data)
    train, val = rows[rows.split == "train"], rows[rows.split == "val"]
    if train.empty or val.empty:
        raise ValueError("Nonempty training and validation splits are required")
    prep = make_preprocessor()
    X_train = prep.fit_transform(predictor_frame(train))
    X_val = prep.transform(predictor_frame(val))
    y_train = _target_values(train, target, target_mode, actual_col, baseline_col)
    y_val = _target_values(val, target, target_mode, actual_col, baseline_col)

    ridge, ridge_search = select_model(
        [(dict(alpha=a), Ridge(alpha=a, random_state=SEED)) for a in RIDGE_ALPHAS],
        X_train, y_train, X_val, y_val)
    global_constraints = lgbm_monotone_constraints(prep)
    global_lgbm, lgbm_search = select_model(
        [(params, LGBMRegressor(**params, **LGBM_FIXED_PARAMS, monotone_constraints=global_constraints))
         for params in LGBM_SEARCH],
        X_train, y_train, X_val, y_val)
    best_lgbm_idx = int(lgbm_search["val_rmse"].idxmin())
    best_lgbm_params = {**LGBM_FIXED_PARAMS, **lgbm_search.loc[best_lgbm_idx, "params"]}

    train_regimes = event_regime_series(train)
    val_regimes = event_regime_series(val)
    regime_pipelines, regime_params = {}, {}
    for regime in REGIMES:
        r_train = train[train_regimes == regime]
        r_val = val[val_regimes == regime]
        if r_train["event_id"].nunique() >= MIN_REGIME_TRAIN_EVENTS and not r_val.empty:
            r_prep = make_preprocessor()
            X_r_train = r_prep.fit_transform(predictor_frame(r_train))
            X_r_val = r_prep.transform(predictor_frame(r_val))
            y_r_train = _target_values(r_train, target, target_mode, actual_col, baseline_col)
            y_r_val = _target_values(r_val, target, target_mode, actual_col, baseline_col)
            r_constraints = lgbm_monotone_constraints(r_prep)
            r_lgbm, r_search = select_model(
                [(params, LGBMRegressor(**params, **LGBM_FIXED_PARAMS, monotone_constraints=r_constraints))
                 for params in LGBM_SEARCH],
                X_r_train, y_r_train, X_r_val, y_r_val)
            r_best_idx = int(r_search["val_rmse"].idxmin())
            r_best_params = {**LGBM_FIXED_PARAMS, **r_search.loc[r_best_idx, "params"]}
            regime_pipelines[regime] = {
                "preprocessor": r_prep,
                "model": r_lgbm,
                "feature_names": r_prep.get_feature_names_out().tolist(),
                "params": r_best_params,
            }
            regime_params[regime] = r_best_params
        else:
            regime_params[regime] = {"fallback": "global", **best_lgbm_params}

    lgbm_wrapper = RegimeLightGBMWrapper(
        global_preprocessor=prep,
        global_model=global_lgbm,
        global_feature_names=prep.get_feature_names_out().tolist(),
        regime_pipelines=regime_pipelines,
        regime_params=regime_params,
    )
    models = {"ridge": ridge, "lightgbm": lgbm_wrapper}
    summary, validation_predictions = [], {}
    for split, part, X, y in [("train", train, X_train, y_train), ("val", val, X_val, y_val)]:
        predictions = {
            "control_median": np.zeros(len(y)),
            "ridge": ridge.predict(X),
            "lightgbm": lgbm_wrapper.predict(part),
        }
        if target_mode == "log_ratio":
            y_eval = part[target].to_numpy(dtype=float)
            base_vals = part[baseline_col].to_numpy(dtype=float)
            eval_predictions = {
                name: (np.zeros(len(y_eval)) if name == "control_median" else base_vals * (np.exp(pred) - 1.0))
                for name, pred in predictions.items()
            }
        else:
            y_eval = y
            eval_predictions = predictions
        baseline_rmse = compute_metrics(y_eval, eval_predictions["control_median"])["rmse"]
        for name, prediction in eval_predictions.items():
            metrics = compute_metrics(y_eval, prediction)
            summary.append({"split": split, "model": name, **metrics,
                            "rmse_improvement_pct": rmse_improvement(baseline_rmse, metrics["rmse"])})
        if split == "val":
            validation_predictions = eval_predictions
    best_ridge_idx = int(ridge_search["val_rmse"].idxmin())
    best_ridge_params = {"alpha": ridge_search.loc[best_ridge_idx, "params"]["alpha"], "random_state": SEED}
    return {"preprocessor": prep, "models": models,
            "selected_params": {"lightgbm": best_lgbm_params, "ridge": best_ridge_params, "regimes": regime_params},
            "summary": pd.DataFrame(summary), "ridge_search": ridge_search,
            "lightgbm_search": lgbm_search,
            "validation_by_venue": grouped_metrics(val, validation_predictions, "venue_zone_id", target=target),
            "validation_by_bucket": grouped_metrics(val, validation_predictions, "mins_since_end", target=target),
            "split_sizes": rows.groupby("split").agg(events=("event_id", "nunique"), rows=("event_id", "size"))}


def train_xgboost(train, val):
    """Select XGBoost using training-only preprocessing and validation RMSE only."""
    from xgboost import XGBRegressor

    prep = make_preprocessor()
    X_train = prep.fit_transform(predictor_frame(train))
    X_val = prep.transform(predictor_frame(val))
    model, search = select_model(
        [(params, XGBRegressor(**params, **XGB_FIXED_PARAMS)) for params in XGB_SEARCH],
        X_train, train[TARGET].to_numpy(dtype=float), X_val, val[TARGET].to_numpy(dtype=float))
    return model, prep, search


def compare_xgboost(data, artifacts):
    """Compare a validation-selected XGBoost with existing bundles; never rewrite them.

    The test split is transformed/scored only after selecting XGBoost parameters.
    Prior test results are already known; this is an additional PRD comparison,
    not a new untouched experiment or a primary-model selection exercise.
    """
    from src.models.inference import load_bundle, predict_rows

    rows = chronological_split(data)
    model, prep, search = train_xgboost(rows[rows.split == "train"], rows[rows.split == "val"])
    bundles = {name: load_bundle(Path(artifacts) / filename)
               for name, filename in [("ridge", "ridge.joblib"), ("lightgbm", "model.joblib")]}
    summary, peaks, rolling = [], [], []
    for split in ["train", "val", "test"]:
        part = rows[rows.split == split]
        predictions = {"control_median": np.zeros(len(part)),
                       **{name: predict_rows(bundle, part) for name, bundle in bundles.items()},
                       "xgboost": model.predict(prep.transform(predictor_frame(part)))}
        baseline = compute_metrics(part[TARGET], predictions["control_median"])["rmse"]
        for name, pred in predictions.items():
            metrics = compute_metrics(part[TARGET], pred)
            summary.append({"split": split, "model": name, **metrics,
                            "r2": compute_r2(part[TARGET], pred),
                            "rmse_improvement_pct": rmse_improvement(baseline, metrics["rmse"])})
        if split != "train":
            peak = summarize_peaks(peak_errors(part, predictions))
            peak.insert(0, "split", split)
            peaks.append(peak)
            _, eligible = supplemental_evaluation(part, predictions)
            rolling.append(eligible)
    return {"model": model, "preprocessor": prep, "xgboost_search": search,
            "summary": pd.DataFrame(summary), "peak_summary": pd.concat(peaks, ignore_index=True),
            "persistence_comparison": pd.concat(rolling, ignore_index=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/model_dataset.parquet"))
    parser.add_argument("--xgboost", action="store_true", help="Train XGBoost only; compare with existing Ridge/LightGBM bundles")
    parser.add_argument("--artifacts", type=Path, default=Path("data/artifacts"))
    args = parser.parse_args()
    data = pd.read_parquet(args.dataset)
    if args.xgboost:
        result = compare_xgboost(data, args.artifacts)
        for name in ["xgboost_search", "summary", "peak_summary", "persistence_comparison"]:
            print(f"\n{name}\n{result[name].to_string(index=False)}")
        selected = {**XGB_FIXED_PARAMS, **{key: result["model"].get_params()[key]
                                         for key in ["max_depth", "n_estimators"]}}
        print(f"\nSelected XGBoost: {selected}")
        return
    result = train_validate(data)
    for name in ["split_sizes", "ridge_search", "lightgbm_search", "summary",
                 "validation_by_venue", "validation_by_bucket"]:
        print(f"\n{name}\n{result[name].to_string(index=name == 'split_sizes', float_format=lambda v: f'{v:.4f}')}")
    for name, model in result["models"].items():
        print(f"\nSelected {name}: {model.get_params()}")


if __name__ == "__main__":
    main()
