#!/usr/bin/env python3
"""Check selected frozen experiment summaries; no model training or rollouts.

Run from repository root:
    python scripts/verify_frozen_results.py

This verifies *saved files*, not independent experimental reproducibility.
"""
from pathlib import Path
import math
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    p = ROOT / relative
    if not p.is_file():
        raise FileNotFoundError(f"Missing frozen input: {p}")
    return pd.read_csv(p)


def near(actual, expected, tol=5e-4, label="value"):
    assert math.isclose(float(actual), float(expected), abs_tol=tol, rel_tol=0), (
        f"{label}: obtained {actual}, expected ~{expected}"
    )


def main():
    print("MSML642 — frozen-artifact consistency check (not a fresh experiment run)")

    # RQ1: five-seed means recorded at Dynamics corruption p = 0.30.
    dyn = load("results/step9b_across_seed_bootstrap_summary.csv")
    row = dyn[(dyn["shift_type"] == "dynamics") & (dyn["condition"].astype(float).sub(0.30).abs() < 1e-9)]
    assert len(row) == 1, "Expected exactly one Dynamics p=0.30 aggregate row"
    row = row.iloc[0]
    near(row["success_rate_mean"], 1.0, label="FourRooms success p=.30")
    near(row["mean_episode_length_mean"], 140.224, label="FourRooms steps p=.30")
    near(row["mean_path_efficiency_mean"], .292115, label="FourRooms path efficiency p=.30")
    print(f"RQ1 FourRooms Dynamics p=.30: success={row['success_rate_mean']:.3f}; steps={row['mean_episode_length_mean']:.3f}; efficiency={row['mean_path_efficiency_mean']:.6f}")

    # RQ2: actual 80 single-rollout records and their grouped means.
    structural = load("results/step9b_structural_v11_episodes.csv")
    assert len(structural) == 80
    assert structural.groupby("seed").size().to_dict() == {42:16, 123:16, 2024:16, 2025:16, 2026:16}
    curve = structural.groupby(["seed", "condition"])["success"].mean().unstack("condition")
    expected = [1.0, 0.5, 1.0/6.0, 0.0, 0.0]
    assert list(curve.columns.astype(int)) == [0,1,2,3,4]
    for seed, arr in curve.iterrows():
        for k, (v, exp) in enumerate(zip(arr, expected)):
            near(v, exp, tol=1e-10, label=f"RQ2 seed={seed}, k={k}")
    matrix = load("results/step10_single_door_success_matrix.csv").set_index("seed")
    sensitive = {}
    for seed, row in matrix.iterrows():
        sensitive[int(seed)] = tuple(k for k, v in row.items() if int(v) == 0)
    assert set(sensitive.values()) == {
        ("lower_vertical", "left_horizontal"),
        ("upper_vertical", "right_horizontal"),
    }, f"Unexpected sensitive-door family assignments: {sensitive}"
    print("RQ2: 80 records, all five curves = [1, 0.5, 1/6, 0, 0]")
    print("RQ2 critical doorway sets:", sensitive)

    # RQ3: metrics are averaged at the fold level, not computed from pooled confusion.
    folds = load("results/step10_lopo_degraded_conditions_fold_metrics.csv")
    assert len(folds) == 5
    near(folds["balanced_accuracy"].mean(), 0.8488888889, tol=1e-8, label="LOPO balanced accuracy")
    near(folds["macro_f1"].mean(), 0.8587012987, tol=1e-8, label="LOPO macro F1")
    pred = load("results/step10_lopo_degraded_conditions_predictions.csv")
    assert len(pred) == 115
    confused = ((pred["shift_type"] == "observability") & (pred["predicted_shift_type"] == "structural")).sum()
    assert int(confused) == 9
    print(f"RQ3: 115 degraded conditions; LOPO balanced accuracy={folds['balanced_accuracy'].mean():.6f}; macro-F1={folds['macro_f1'].mean():.6f}; Observability→Structural={confused}")

    # Complementary FetchReach validation.
    fetch = load("step11_fetchreach/results/step11B_fetchreach_merged_summary.csv")
    sensor = fetch[(fetch["condition_family"] == "sensor") & (fetch["condition_value"].astype(float).sub(0.1).abs() < 1e-9)]
    assert len(sensor) == 5
    near(sensor["success_rate"].mean(), .992, tol=1e-8, label="FetchReach sensor .10 success")
    near(sensor["mean_path_efficiency"].mean(), .38123, tol=5e-5, label="FetchReach sensor .10 efficiency")
    gain = load("step11_fetchreach/results/step12_fetchreach_actuator_gain_aggregate.csv")
    row = gain[gain["actuator_gain"].astype(float).sub(.1).abs() < 1e-9]
    assert len(row) == 1
    row = row.iloc[0]
    near(row["mean_success"], 1.0, tol=1e-10, label="Actuator gain .1 success")
    near(row["mean_steps_ratio"], 8.661415, tol=5e-5, label="Actuator gain .1 step ratio")
    near(row["mean_efficiency"], 1.147161, tol=5e-5, label="Actuator gain .1 geometric efficiency")
    print(f"FetchReach sensor sigma=.10: success={sensor['success_rate'].mean():.3f}; path efficiency={sensor['mean_path_efficiency'].mean():.6f}")
    print(f"Actuator gain=.10: success={row['mean_success']:.3f}; step ratio={row['mean_steps_ratio']:.6f}; geometric efficiency={row['mean_efficiency']:.6f}")
    print("PASS: stored-result consistency checks complete. No trained policies were executed.")


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise
