"""Frozen held-out evaluation and diagnostic reports; no production artifact export."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import VENUE_ZONE_IDS
from src.features.modeling import TARGET, chronological_split, predictor_frame
from src.models.evaluate import compute_metrics, grouped_metrics, peak_errors, rmse_improvement, summarize_peaks
from src.models.train import LGBM_FIXED_PARAMS, SEED, compute_log_ratio_target, train_validate

# Ridge baseline reference and default LightGBM parameters; evaluate_holdout selects
# LightGBM parameters via train_validate() (train-only fit, val selection, no refit).
RIDGE_PARAMS = {"alpha": 100, "random_state": SEED}
LGBM_PARAMS = {**LGBM_FIXED_PARAMS, "num_leaves": 15,
               "min_child_samples": 20, "n_estimators": 250, "reg_lambda": 1.0}


def evaluate_holdout(data, target=TARGET, target_mode="additive", actual_col=None, baseline_col=None):
    rows = chronological_split(data)
    train = rows[rows.split == "train"]
    val_result = train_validate(
        data, target=target, target_mode=target_mode,
        actual_col=actual_col, baseline_col=baseline_col,
    )
    prep = val_result["preprocessor"]
    X_train = prep.transform(predictor_frame(train))
    lgbm_params = val_result["selected_params"]["lightgbm"]
    y_train_fit = (
        compute_log_ratio_target(train[actual_col], train[baseline_col])
        if target_mode == "log_ratio"
        else train[target].to_numpy(dtype=float)
    )
    ridge = Ridge(**RIDGE_PARAMS).fit(X_train, y_train_fit)
    lgbm = val_result["models"]["lightgbm"]
    models = {"ridge": ridge, "lightgbm": lgbm}
    summary, test_predictions, raw_test_predictions = [], {}, {}
    for split in ["train", "val", "test"]:
        part = rows[rows.split == split]
        X = X_train if split == "train" else prep.transform(predictor_frame(part))
        raw_preds = {
            "control_median": np.zeros(len(part)),
            "ridge": ridge.predict(X),
            "lightgbm": lgbm.predict(part) if getattr(lgbm, "expects_dataframe", False) else lgbm.predict(X),
        }
        if target_mode == "log_ratio":
            base_vals = part[baseline_col].to_numpy(dtype=float)
            predictions = {
                name: (np.zeros(len(part)) if name == "control_median" else base_vals * (np.exp(raw) - 1.0))
                for name, raw in raw_preds.items()
            }
        else:
            predictions = raw_preds
        baseline = compute_metrics(part[target], predictions["control_median"])["rmse"]
        for name, pred in predictions.items():
            metrics = compute_metrics(part[target], pred)
            summary.append({"split": split, "model": name, **metrics,
                            "rmse_improvement_pct": rmse_improvement(baseline, metrics["rmse"])})
        if split == "test":
            test_predictions, raw_test_predictions = predictions, raw_preds
    test = rows[rows.split == "test"].reset_index(drop=True)
    errors = peak_errors(test, test_predictions, target=target)
    # Exact TreeSHAP implementation; final column is expected value.
    if hasattr(lgbm, "predict_contributions"):
        contributions = lgbm.predict_contributions(test)
        gain_vals = lgbm.feature_importances_by_type("gain")
        split_vals = lgbm.feature_importances_by_type("split")
    else:
        X_test = prep.transform(predictor_frame(test))
        contributions = lgbm.booster_.predict(X_test, pred_contrib=True)
        gain_vals = lgbm.booster_.feature_importance(importance_type="gain")
        split_vals = lgbm.booster_.feature_importance(importance_type="split")
    if not np.allclose(contributions.sum(axis=1), raw_test_predictions["lightgbm"]):
        raise ValueError("TreeSHAP additivity check failed")
    importance = pd.DataFrame({"feature": prep.get_feature_names_out(),
                               "gain": gain_vals,
                               "splits": split_vals,
                               "mean_abs_shap": np.abs(contributions[:, :-1]).mean(axis=0)})
    return dict(summary=pd.DataFrame(summary), test_by_venue=grouped_metrics(test, test_predictions, "venue_zone_id", target=target),
                test_by_bucket=grouped_metrics(test, test_predictions, "mins_since_end", target=target),
                peak_events=errors, peak_summary=summarize_peaks(errors), feature_importance=importance,
                test=test, predictions=test_predictions, raw_predictions=raw_test_predictions,
                preprocessor=prep, models=models, lgbm_params=lgbm_params,
                regime_params=val_result["selected_params"].get("regimes", {}),
                target=target, target_mode=target_mode)


def write_reports(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    for name in ["summary", "test_by_venue", "test_by_bucket", "peak_events", "peak_summary", "feature_importance"]:
        result[name].to_csv(output / f"{name}.csv", index=False)
    imp = result["feature_importance"].sort_values("mean_abs_shap", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for ax, column, title in [(axes[0], "gain", "LightGBM training split gain"),
                              (axes[1], "mean_abs_shap", "Test mean absolute TreeSHAP (pickups)")]:
        top = imp.nlargest(12, column).sort_values(column)
        ax.barh(top.feature, top[column])
        ax.set_title(title)
    fig.savefig(output / "feature_importance.png", dpi=160)
    plt.close(fig)
    # Diagnostic selection by LightGBM test curve RMSE: best, median, worst per venue.
    selected = []
    errors = result["peak_events"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained", sharex=True)
    for row, venue in enumerate(VENUE_ZONE_IDS.values()):
        ranked = errors[(errors.model == "lightgbm") & (errors.venue_zone_id == venue)].sort_values(["curve_rmse", "event_id"])
        for column, (label, position) in enumerate([("best", 0), ("median", len(ranked) // 2), ("worst", -1)]):
            event = ranked.iloc[position]
            selected.append({"venue_zone_id": venue, "selection": label,
                             "event_id": event.event_id, "lightgbm_curve_rmse": event.curve_rmse})
            part = result["test"][result["test"].event_id == event.event_id].sort_values("mins_since_end")
            ax = axes[row, column]
            ax.plot(part.mins_since_end, part.surge_delta, "o-", color="black", label="Actual")
            for name, values in result["predictions"].items():
                ax.plot(part.mins_since_end, np.asarray(values)[part.index], "--", label=name)
            ax.set_title(f"{event.event_id}\n{label}: LGBM RMSE {event.curve_rmse:.1f}", fontsize=10)
            ax.set_xlabel("Minutes since floored event end")
            ax.set_ylabel("Surge delta (weighted pickups)")
            ax.set_xticks(range(-30, 90, 15))
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output / "representative_curves.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(selected).to_csv(output / "curve_selection.csv", index=False)
    sections = [
        f"Ridge parameters: {RIDGE_PARAMS}",
        f"Validation-selected LightGBM parameters: {result.get('lgbm_params', LGBM_PARAMS)}",
    ]
    for name in ["summary", "test_by_venue", "test_by_bucket", "peak_summary"]:
        sections.append(name + "\n" + result[name].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    sections.append("Feature importance\n" + imp.to_string(index=False))
    sections.append("Diagnostics only; frozen training-only fits. See docs/modeling-preparation.md "
                    "for methodology, input availability and limitations. Peak timing uses earliest "
                    "tied maxima and excludes flat curves. Figures select best/median/worst "
                    "LightGBM errors per venue. TreeSHAP additivity was verified.")
    test = result["test"]
    missing = test.drop_duplicates("event_id").groupby("venue_zone_id").attendance_est.agg(["size", "count"])
    sections.append("Test attendance observed counts\n" + missing.to_string())
    (output / "findings.txt").write_text("\n\n".join(sections) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/model_dataset.parquet"))
    parser.add_argument("--output", type=Path, default=Path("reports/heldout"))
    args = parser.parse_args()
    result = evaluate_holdout(pd.read_parquet(args.dataset))
    write_reports(result, args.output)
    for name in ["summary", "test_by_venue", "test_by_bucket", "peak_summary"]:
        print(f"\n{name}\n{result[name].to_string(index=False)}")
    print("\nTop SHAP features\n", result["feature_importance"].nlargest(10, "mean_abs_shap").to_string(index=False))


if __name__ == "__main__":
    main()
