"""Walk-forward forecasts of dispensed NHS prescription items."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize

HORIZONS = (1, 3)
PUBLISHED_LAG = 2
MIN_HISTORY = 18
BASELINES = ("last_available", "same_month_last_year", "damped_holt_winters")
MODELS = (*BASELINES, "lightgbm")
GLP1_CODES = {"0601023AW", "0601023AB", "0601023AZ"}
DAPA_CODE = "0601023AG"


@dataclass(frozen=True)
class Series:
    scope: str
    key: str
    label: str
    counts: pd.Series


def load_series(input_path, national_extra=None):
    records = pd.read_csv(input_path, dtype={"area_code": "string"})
    records["month"] = pd.PeriodIndex(records["month"], freq="M")
    if records["items"].isna().any() or (records["items"] < 0).any():
        raise ValueError("Expected nonnegative observed prescription-item counts")
    national = records.loc[records["area_type"].eq("England")].copy()
    if set(national["bnf_chemical_substance_code"]) != GLP1_CODES:
        raise ValueError("Unexpected national BNF chemical codes")
    icb = records.loc[records["area_type"].eq("ICB")].copy()
    if not icb["bnf_chemical_substance"].eq("All GLP-1 receptor agonists").all():
        raise ValueError("The ICB series must contain the combined class only")
    national_totals = national.groupby("month")["items"].sum()
    grouped = icb.groupby("month")["items"].sum()
    reference = national_totals.reindex(grouped.index)
    if not (grouped == reference).all():
        raise ValueError("Published ICB item totals do not reconcile to England totals")
    if national_extra is not None:
        supplemental = pd.read_csv(national_extra)
        dapa = supplemental.loc[supplemental["bnf_chemical_substance_code"].eq(DAPA_CODE)].copy()
        if dapa.empty:
            raise ValueError("Dapagliflozin (0601023AG) is missing from the supplement")
        dapa["month"] = pd.PeriodIndex(dapa["month"], freq="M")
        national = pd.concat([national, dapa], ignore_index=True)
    if national.duplicated(["month", "bnf_chemical_substance_code"]).any():
        raise ValueError("Duplicate drug-month observations")
    if icb.dropna(subset=["area_code"]).duplicated(["month", "area_code"]).any():
        raise ValueError("Duplicate ICB-month observations")
    end = national["month"].max()
    series = []
    for key, rows in national.groupby("bnf_chemical_substance_code"):
        values = rows.set_index("month")["items"].sort_index()
        series.append(Series("England", key, rows["bnf_chemical_substance"].iloc[0], values))
    # Stable reporting cohort avoids combining predecessor and replacement ICB codes.
    stable_index = pd.period_range("2022-05", end, freq="M")
    for key, rows in icb.dropna(subset=["area_code"]).groupby("area_code"):
        values = rows.set_index("month")["items"].sort_index()
        if values.index.equals(stable_index):
            series.append(Series("Stable ICB GLP-1 class", key, rows["area_name"].iloc[-1], values))
    return series, {
        "raw_rows": len(records), "national_checks": len(reference),
        "first_month": str(records["month"].min()), "last_month": str(end),
        "stable_icb_codes": sum(row.scope != "England" for row in series),
        "raw_icb_codes": int(icb["area_code"].nunique()),
        "source_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "supplement_sha256": hashlib.sha256(national_extra.read_bytes()).hexdigest()
        if national_extra else None,
    }


def observed_history(counts, cutoff):
    observed = counts.loc[:cutoff]
    if observed.empty or observed.index[-1] != cutoff:
        return np.empty(0)
    month_ids = observed.index.asi8
    gaps = np.flatnonzero(np.diff(month_ids) != 1)
    if len(gaps):
        observed = observed.iloc[gaps[-1] + 1:]
    return observed.to_numpy(dtype=float)


def damped_holt_winters(history, steps):
    """Fit additive error, damped trend and seasonality on log item counts."""
    y = np.log1p(history)
    seasonal = len(y) >= 24
    season_len = 12
    burn_in = season_len if seasonal else 3
    initial_level = y[:burn_in].mean() if seasonal else y[burn_in - 1]
    initial_trend = (y[burn_in:2*burn_in].mean() - initial_level) / burn_in if seasonal else (
        y[burn_in - 1] - y[0]
    ) / (burn_in - 1)

    def filter_history(parameters):
        a, b, g, phi = parameters
        level, trend = initial_level, initial_trend
        seasons = y[:season_len].copy() - initial_level if seasonal else np.zeros(season_len)
        loss = 0.0
        for t in range(burn_in, len(y)):
            phase = t % season_len
            base = level + phi * trend
            residual = y[t] - (base + seasons[phase])
            level = base + a * residual
            trend = phi * trend + b * residual
            if seasonal:
                seasons[phase] += g * residual
            loss += residual**2
        return loss, level, trend, seasons

    result = minimize(
        lambda p: filter_history(p)[0], [0.35, 0.08, 0.12, 0.92],
        bounds=((0.02, 0.98), (0.0, 0.25), (0.0, 0.45), (0.8, 0.995)),
        method="L-BFGS-B", options={"maxiter": 35},
    )
    _, level, trend, seasons = filter_history(result.x)
    trend_offsets = np.cumsum(result.x[3] ** np.arange(1, steps + 1))
    seasonal_offsets = seasons[(len(y) + np.arange(steps)) % season_len]
    prediction = np.expm1(np.clip(level + trend * trend_offsets + seasonal_offsets, 0, 20))
    return float(prediction[-1])


def features(history, target):
    z = np.log1p(history)
    recent = z[-1]
    theta = 2 * np.pi * (target.month - 1) / 12
    return [
        recent, recent - z[-2], recent - z[-3], recent - z[-6], recent - z[-12],
        float(z[-3:].mean() - z[-6:-3].mean()),
        float(z[-3:].std()), float(z[-12:].std()), np.sin(theta), np.cos(theta),
    ]


def build_examples(series, horizon, publication_lag):
    rows = []
    steps = horizon + publication_lag
    for row in series:
        for target, actual in row.counts.items():
            cutoff = target - steps
            history = observed_history(row.counts, cutoff)
            if len(history) < MIN_HISTORY:
                continue
            previous_season = row.counts.get(target - 12, np.nan)
            if pd.isna(previous_season):
                continue
            offset = np.log1p(history[-1])
            rows.append({
                "scope": row.scope, "series": row.key, "label": row.label,
                "target": target, "origin": target - horizon, "latest_known": cutoff,
                "actual": float(actual), "history": history, "offset": offset,
                "features": features(history, target),
                "last_available": float(history[-1]), "same_month_last_year": float(previous_season),
            })
    return pd.DataFrame(rows)


def fit_predict_lightgbm(train, pending):
    y = np.log1p(train["actual"].to_numpy()) - train["offset"].to_numpy()
    X = np.asarray(train["features"].tolist())
    pending_X = np.asarray(pending["features"].tolist())
    model = LGBMRegressor(
        n_estimators=100, num_leaves=7, min_child_samples=12, max_depth=3,
        learning_rate=0.04, reg_lambda=1.0, random_state=42, n_jobs=1,
        force_col_wise=True, verbosity=-1,
    )
    model.fit(X, y)
    # Using the Booster preserves the feature order used by the training array.
    predicted_log_delta = model.booster_.predict(pending_X, num_threads=1)
    return np.expm1(np.clip(pending["offset"].to_numpy() + predicted_log_delta, 0, 20))


def evaluate_horizon(series, horizon, publication_lag, phases):
    examples = build_examples(series, horizon, publication_lag)
    examples["phase"] = examples["target"].map(phases)
    predictions = []
    for (scope, target), block in examples.dropna(subset=["phase"]).groupby(["scope", "target"]):
        cutoff = block["latest_known"].iloc[0]
        available = examples.loc[(examples["scope"] == scope) & (examples["target"] <= cutoff)]
        if len(available) < 16:
            continue
        prediction = fit_predict_lightgbm(available, block)
        for row, lightgbm in zip(block.to_dict(orient="records"), prediction, strict=True):
            estimates = {
                "last_available": row["last_available"],
                "same_month_last_year": row["same_month_last_year"],
                "damped_holt_winters": damped_holt_winters(row["history"], horizon + publication_lag),
                "lightgbm": float(lightgbm),
            }
            public = {key: row[key] for key in (
                "scope", "series", "label", "phase", "target", "origin", "latest_known", "actual",
            )}
            public["horizon"] = horizon
            public["training_examples"] = len(available)
            predictions.extend(dict(public, model=model, predicted=value)
                               for model, value in estimates.items())
    return pd.DataFrame(predictions)


def score(rows, by):
    with_error = rows.assign(error=rows["predicted"] - rows["actual"])
    with_error["absolute_error"] = with_error["error"].abs()
    groups = with_error.groupby(by, as_index=False).agg(
        examples=("actual", "size"), actual_items=("actual", "sum"),
        absolute_error=("absolute_error", "sum"), signed_error=("error", "sum"),
    )
    denominators = groups["actual_items"].replace(0, np.nan)
    groups["wape"] = groups["absolute_error"] / denominators
    groups["bias"] = groups["signed_error"] / denominators
    return groups


def run(input_path, out, national_extra=None):
    series, manifest = load_series(input_path, national_extra)
    end = pd.Period(manifest["last_month"], freq="M")
    test_start = end - 11
    validation_end = test_start - max(HORIZONS) - PUBLISHED_LAG
    validation_start = validation_end - 5
    phases = {
        **dict.fromkeys(pd.period_range(validation_start, validation_end, freq="M"), "validation"),
        **dict.fromkeys(pd.period_range(test_start, end, freq="M"), "test"),
    }
    rows = pd.concat(
        [evaluate_horizon(series, h, PUBLISHED_LAG, phases) for h in HORIZONS],
        ignore_index=True,
    )
    scorecard = score(rows, ["phase", "scope", "horizon", "model"])
    by_series = score(rows, ["phase", "scope", "horizon", "label", "model"])
    test = scorecard[scorecard["phase"].eq("test")]
    val = scorecard[scorecard["phase"].eq("validation")]
    decisions = []
    for (scope, horizon), candidates in val.groupby(["scope", "horizon"]):
        baseline = candidates[candidates["model"].isin(BASELINES)].sort_values("wape").iloc[0]["model"]
        recommended = candidates.sort_values("wape").iloc[0]["model"]
        final = test[(test["scope"] == scope) & (test["horizon"] == horizon)].set_index("model")
        base_wape, ml_wape = final.loc[baseline, "wape"], final.loc["lightgbm", "wape"]
        best_test_baseline = final.loc[list(BASELINES), "wape"].idxmin()
        decisions.append({
            "scope": scope, "horizon": int(horizon), "validation_selected_baseline": baseline,
            "validation_selected_model": recommended, "baseline_test_wape": float(base_wape),
            "lightgbm_test_wape": float(ml_wape),
            "lightgbm_relative_error_reduction": float(1 - ml_wape / base_wape),
            "test_best_baseline": best_test_baseline,
            "test_best_baseline_wape": float(final.loc[best_test_baseline, "wape"]),
        })
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "forecast_predictions.csv", index=False, float_format="%.8f")
    scorecard.to_csv(out / "forecast_scorecard.csv", index=False, float_format="%.8f")
    by_series.to_csv(out / "forecast_by_series.csv", index=False, float_format="%.8f")
    summary = {
        "source": manifest, "publication_lag_months": PUBLISHED_LAG, "minimum_history": MIN_HISTORY,
        "validation_target_range": [str(validation_start), str(validation_end)],
        "test_target_range": [str(test_start), str(end)], "comparison": decisions,
        "test_metrics": test.to_dict(orient="records"),
    }
    (out / "forecast_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nhs_glp1_2026-09.csv"))
    parser.add_argument("--national-extra", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.out, args.national_extra), indent=2))


if __name__ == "__main__":
    main()
