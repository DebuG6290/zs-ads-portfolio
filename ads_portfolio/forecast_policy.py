"""Evaluate forecast model choices made from already-published validation months."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .forecast import score

SCOPE = ["scope", "horizon"]
SERIES = [*SCOPE, "series"]
OBSERVATION = [*SERIES, "target"]
MIN_VALIDATION_MONTHS = 4


def split_predictions(rows):
    required = {"phase", "scope", "horizon", "series", "label", "target", "latest_known",
                "model", "actual", "predicted"}
    if not required.issubset(rows.columns) or rows[list(required)].isna().any().any():
        raise ValueError("Expected complete forecast backtest rows")
    if rows.duplicated([*OBSERVATION, "model"]).any():
        raise ValueError("Duplicate model predictions for a series and target")
    rows = rows.assign(
        target=rows["target"].astype("period[M]"),
        latest_known=rows["latest_known"].astype("period[M]"),
    )
    validation = rows[rows["phase"].eq("validation")]
    test = rows[rows["phase"].eq("test")]
    if validation.empty or test.empty:
        raise ValueError("Both validation and test predictions are required")

    latest_validation = validation.groupby(SCOPE)["target"].max()
    earliest_cutoff = test.groupby(SCOPE)["latest_known"].min()
    available = latest_validation.reindex(earliest_cutoff.index)
    if available.isna().any() or (available > earliest_cutoff).any():
        raise ValueError("All selection months must be published at the first test cutoff")
    # Compare errors on identical targets and actuals for every candidate.
    for phase in (validation, test):
        groups = phase.groupby(OBSERVATION)
        if not groups["actual"].nunique().eq(1).all():
            raise ValueError("Candidate models disagree on the observed target")
        coverage = groups["model"].size()
        expected = phase.groupby(SCOPE)["model"].nunique().reindex(
            coverage.index.droplevel(["series", "target"])
        )
        if not (coverage.to_numpy() == expected.to_numpy()).all():
            raise ValueError("Candidate models must forecast the same targets")
    return validation, test


def best_models(validation, keys, minimum_months=1):
    candidates = score(validation, [*keys, "model"])
    candidates = candidates[candidates["examples"].ge(minimum_months)].dropna(subset=["wape"])
    return candidates.sort_values(["wape", "model"]).drop_duplicates(keys)


def choose_models(validation, series_keys):
    by_scope = best_models(validation, SCOPE)[[*SCOPE, "model"]].rename(
        columns={"model": "scope_model"}
    )
    by_series = best_models(validation, SERIES, MIN_VALIDATION_MONTHS)[
        [*SERIES, "model", "examples", "wape"]
    ].rename(columns={"model": "series_model", "examples": "series_validation_months",
                      "wape": "series_validation_wape"})
    assignments = series_keys.merge(by_scope, on=SCOPE, how="left", validate="many_to_one")
    assignments = assignments.merge(by_series, on=SERIES, how="left", validate="one_to_one")
    if assignments["scope_model"].isna().any():
        raise ValueError("Each scope needs at least one model with a finite validation error")
    assignments["chosen_model"] = assignments["series_model"].fillna(assignments["scope_model"])
    assignments["selection_level"] = assignments["series_model"].notna().map(
        {True: "series", False: "scope_fallback"}
    )
    return assignments


def evaluate(rows):
    validation, test = split_predictions(rows)
    series_keys = test[[*SERIES, "label"]].drop_duplicates()
    assignments = choose_models(validation, series_keys)
    cutoffs = test.groupby(SERIES, as_index=False)["latest_known"].min().rename(
        columns={"latest_known": "first_test_cutoff"}
    )
    assignments = assignments.merge(cutoffs, on=SERIES, validate="one_to_one")
    assigned = test.merge(assignments[[*SERIES, "scope_model", "chosen_model"]],
                          on=SERIES, validate="many_to_one")
    model_policies = {
        "all_lightgbm": assigned["model"].eq("lightgbm"),
        "scope_validation_winner": assigned["model"].eq(assigned["scope_model"]),
        "series_validation_winner": assigned["model"].eq(assigned["chosen_model"]),
    }
    observed_total = len(test[OBSERVATION].drop_duplicates())
    policy_rows = []
    for name, mask in model_policies.items():
        picked = assigned.loc[mask].copy()
        if len(picked) != observed_total:
            raise ValueError(f"Incomplete holdout coverage from {name}")
        policy_rows.append(picked.assign(policy=name))
    predictions = pd.concat(policy_rows, ignore_index=True)
    per_series = score(predictions, [*SERIES, "label", "policy"])
    pooled = score(predictions, [*SCOPE, "policy"])
    per_series_means = per_series.groupby([*SCOPE, "policy"], as_index=False).agg(
        mean_series_wape=("wape", "mean"), series_with_defined_wape=("wape", "count"),
    )
    pooled = pooled.merge(per_series_means, on=[*SCOPE, "policy"], validate="one_to_one")
    return assignments.sort_values(SERIES), pooled, per_series


def run(predictions_path, out):
    rows = pd.read_csv(predictions_path, dtype={"series": str})
    assignments, summary, per_series = evaluate(rows)
    out.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(out / "forecast_policy_assignments.csv", index=False, float_format="%.8f")
    summary.to_csv(out / "forecast_policy_scorecard.csv", index=False, float_format="%.8f")
    per_series.to_csv(out / "forecast_policy_by_series.csv", index=False, float_format="%.8f")
    return json.loads(summary.to_json(orient="records"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("results/forecast_predictions.csv"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(run(args.predictions, args.out), indent=2))


if __name__ == "__main__":
    main()
