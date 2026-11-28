"""Response-prediction performance for every model x cohort (Reviewer 3, major 6).

Reads the per-sample predictions written by script/predict_baselines_response.py, adds
Turep's published per-sample percentages, and reports AUROC and average precision for
discriminating responders from non-responders in each cohort.

Usage:  python script/evaluate_response_prediction.py
Output: csv/response_prediction_auroc.csv  (+ a printed summary)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics

CSV_DIR = Path("csv")

# Turep's published per-sample percentages, and how to derive the binary response label in
# each. Definitions match the application notebooks and the baseline prediction script.
TUREP_SOURCES = {
    "GSE246613 BRCA": {
        "file": "reactive_percentage_GSE246613.csv",
        "response": lambda d: d["codex_r"].map({"R1": 1, "R2": 1, "NR": 0}),
    },
    "BioKey BRCA": {
        "file": "reactive_percentage_biokey.csv",
        "response": lambda d: d["expansion"].map({"E": 1, "NE": 0}),
    },
    "GSE123814 BCC": {
        "file": "reactive_percentage_GSE123814.csv",
        "response": lambda d: (d["response"] == "R").astype(int),
    },
    "GSE229861 SKCM": {
        "file": "reactive_percentage_GSE229861.csv",
        "response": lambda d: d["timepoint_response"].str.split("_").str[-1].map(
            {"PR": 1, "CR": 1, "SD": 0, "PD": 0}
        ),
    },
}


def evaluate(y_true, y_score):
    """AUROC and average precision, or NaN when only one class is present."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    ok = ~(np.isnan(y_true) | np.isnan(y_score))
    y_true, y_score = y_true[ok], y_score[ok]
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan, int(y_true.sum()), int(len(y_true) - y_true.sum())
    return (
        metrics.roc_auc_score(y_true, y_score),
        metrics.average_precision_score(y_true, y_score),
        int(y_true.sum()),
        int(len(y_true) - y_true.sum()),
    )


def load_turep() -> pd.DataFrame:
    """Turep per-sample percentages, reshaped to match the baseline table."""
    rows = []
    for cohort, cfg in TUREP_SOURCES.items():
        path = CSV_DIR / cfg["file"]
        if not path.exists():
            print(f"  [warn] {path} missing; Turep omitted for {cohort}")
            continue
        d = pd.read_csv(path)
        resp = cfg["response"](d)
        rows.append(
            pd.DataFrame(
                {
                    "cohort": cohort,
                    "model": "Turep",
                    "method": "Turep",
                    "signature": "ccTR",
                    "reactive_percentage": d["reactive_percentage"].values,
                    #"reactive_percentage_pctl": np.nan,
                    "reactive_mean": d["reactive_mean"].values,
                    "response": resp.values,
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> None:
    baseline_path = CSV_DIR / "baseline_response_per_sample.csv"
    if not baseline_path.exists():
        raise SystemExit(f"{baseline_path} not found; run predict_baselines_response.py first")

    baseline = pd.read_csv(baseline_path)
    turep = load_turep()
    combined = pd.concat([baseline, turep], ignore_index=True).dropna(subset=["response"])

    results = []
    for (cohort, model), grp in combined.groupby(["cohort", "model"]):
        aggregations = [("reactive_percentage", "percentage"),
                        #("reactive_percentage_pctl", "percentage_pctl"),
                        ("reactive_mean", "mean_score")]
        for metric_col, metric_label in aggregations:
            if metric_col not in grp.columns or grp[metric_col].isna().all():
                continue
            auroc, ap, n_r, n_nr = evaluate(grp["response"], grp[metric_col])
            results.append(
                {
                    "cohort": cohort,
                    "model": model,
                    "method": grp["method"].iloc[0],
                    "signature": grp["signature"].iloc[0],
                    "aggregation": metric_label,
                    "n_samples": len(grp),
                    "n_responder": n_r,
                    "n_nonresponder": n_nr,
                    "AUROC": round(auroc, 3) if not np.isnan(auroc) else np.nan,
                    "average_precision": round(ap, 3) if not np.isnan(ap) else np.nan,
                }
            )

    out = pd.DataFrame(results).sort_values(["cohort", "aggregation", "AUROC"],
                                            ascending=[True, True, False])
    out.to_csv(CSV_DIR / "response_prediction_auroc.csv", index=False)

    for aggregation in ["percentage", "percentage_pctl", "mean_score"]:
        print(f"\n{'=' * 78}\nAggregation: reactive {aggregation}\n{'=' * 78}")
        sub = out[out.aggregation == aggregation]
        for metric in ["AUROC", "average_precision"]:
            table = sub.pivot(index="model", columns="cohort", values=metric)
            # Turep first, then baselines by mean performance.
            order = [m for m in ["Turep"] if m in table.index] + sorted(
                [m for m in table.index if m != "Turep"],
                key=lambda m: -table.loc[m].mean(skipna=True),
            )
            print(f"\n--- {metric} ---")
            print(table.loc[order].round(3).to_string())

    counts = out[out.aggregation == "percentage"].groupby("cohort")[
        ["n_samples", "n_responder", "n_nonresponder"]].first()
    print(f"\n--- sample sizes ---\n{counts.to_string()}")
    print(f"\nSaved to {CSV_DIR / 'response_prediction_auroc.csv'}")


if __name__ == "__main__":
    main()
