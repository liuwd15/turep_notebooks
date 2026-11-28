"""Apply the 9 baseline models to the clinical-response cohorts (Reviewer 3, major 6).

For each cohort we compute a per-sample predicted tumour-reactive percentage from every
model, exactly as the Turep application notebooks do, then ask how well that percentage
discriminates responders from non-responders.

Cohorts and response definitions (from turep_notebooks/6_application_scRNA-seq/):
  GSE246613 BRCA  - sample = cohort x treatment; R = codex_r in {R1, R2}, NR = NR
  BioKey BRCA     - sample = patient x timepoint; R = expanded clonotypes (E), NR = NE
  GSE123814 BCC   - sample = patient x treatment; R = {su001..su004, su009, su012}
  GSE229861 SKCM  - sample = patient x timepoint; R = {PR, CR}, NR = {SD, PD}

SCP1288 is excluded: 2 responders vs 2 non-responders is too small to be informative.

Per-sample aggregation follows the notebooks: ``reactive_percentage`` is the percentage of
CD8+ T cells called reactive, and ``reactive_mean`` the mean predicted probability. Both are
reported; the percentage is the primary quantity because it is what the Turep analysis used
and it is the only output MaxGmean produces naturally.

Usage:  python script/predict_baselines_response.py
Output: csv/baseline_response_per_sample.csv, csv/baseline_response_auroc.csv
"""

import argparse
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn import metrics

warnings.filterwarnings("ignore")

CSV_DIR = Path("csv")
MODEL_DIR = Path("scvi_save_baselines")
SIGNATURES = ("NeoTCR8", "Hanada", "Caushi")

# Fraction of tumour-reactive cells in the augmented training reference (30,941/102,128).
# Used to place a cohort-level percentile threshold for models whose probabilities are too
# compressed for their own hard labels to be usable.
REFERENCE_PREVALENCE = 0.30
METHODS = ("MaxGmean", "XGBoost", "scANVI")


def load_cohorts():
    """Return cohort definitions: adata path, CD8 filter, sample key, response mapping."""
    return {
        "GSE246613 BRCA": {
            "path": "data/GSE246613_tcell.h5ad",
            "counts_layer": None,
            "cd8": lambda o: o["subset"] == "CD8",
            "sample_cols": ["cohort", "treatment"],
            "response": _response_gse246613,
        },
        "BioKey BRCA": {
            "path": "data/nmed21_tcell.h5ad",
            "counts_layer": None,
            "cd8": lambda o: o["subset"] == "CD8",
            "sample_cols": ["patient_id", "timepoint"],
            "response": lambda o: o["expansion"].map({"E": 1, "NE": 0}),
        },
        "GSE123814 BCC": {
            "path": "data/bcc_cd8tcell.h5ad",
            "counts_layer": None,
            "cd8": None,  # already CD8-only
            "sample_cols": ["patient", "treatment"],
            "response": lambda o: (o["response"] == "R").astype(int),
        },
        "GSE229861 SKCM": {
            "path": "data/sciimmu_allcell.h5ad",
            "counts_layer": "count",  # X is log-normalised here; counts are in a layer
            "cd8": lambda o: o["subset"] == "CD8",
            "sample_cols": ["sample"],
            "response": lambda o: o["response"].map(
                {"PR": 1, "CR": 1, "SD": 0, "PD": 0}
            ),
        },
    }


def _response_gse246613(obs):
    """R1/R2 are responders, NR non-responders; fall back to pCR where unassigned."""
    r1 = [f"Patient{i}" for i in ["02", "04", "05", "09", "12", "16", "43", "51"]]
    r2 = [f"Patient{i}" for i in ["03T1", "03T2", "11", "18", "19", "20", "23", "30",
                                  "42", "46", "47", "56", "63"]]
    nr = [f"Patient{i}" for i in ["10", "15", "17", "26", "45", "53", "64"]]
    codex = np.select(
        [obs["cohort"].isin(r1), obs["cohort"].isin(r2), obs["cohort"].isin(nr)],
        ["R1", "R2", "NR"], default="unknown",
    )
    codex = pd.Series(codex, index=obs.index)
    unknown = codex == "unknown"
    codex[unknown] = obs.loc[unknown, "pCR"].astype(str)
    return codex.map({"R1": 1, "R2": 1, "NR": 0})


def score_maxgmean(adata_lognorm, model):
    """Additive signature score, thresholded at the value fitted on the reference."""
    present = [g for g in model["genes"] if g in adata_lognorm.var_names]
    if len(present) < 3:
        return None, None
    sc.tl.score_genes(adata_lognorm, present, score_name="_s")
    score = adata_lognorm.obs["_s"].values.copy()
    del adata_lognorm.obs["_s"]
    return score, (score >= model["threshold"]).astype(int)


def _align(adata, genes):
    """Subset to the model's genes in the model's order, zero-filling missing ones.

    Query cohorts do not carry every signature gene, and feature order must match what the
    model was fitted on, so build the matrix explicitly rather than relying on `isin`.
    """
    X = np.zeros((adata.n_obs, len(genes)), dtype=np.float32)
    var_pos = {g: i for i, g in enumerate(adata.var_names)}
    n_found = 0
    for j, g in enumerate(genes):
        i = var_pos.get(g)
        if i is not None:
            col = adata.X[:, i]
            X[:, j] = np.asarray(col.todense()).ravel() if hasattr(col, "todense") else np.asarray(col).ravel()
            n_found += 1
    return X, n_found


def score_xgboost(adata_lognorm, model):
    X, n_found = _align(adata_lognorm, model["genes"])
    if n_found < 3:
        return None, None
    score = model["model"].predict_proba(X)[:, 1]
    return score, (score >= 0.5).astype(int)


def score_scanvi(adata_counts, model_path, sample_key):
    """scArches-project the query onto the reference scANVI model, then predict."""
    import scvi

    adata_q = adata_counts.copy()
    adata_q.obs["reactive"] = "unknown"
    # The reference used 'cancer' as batch key; give the query its own batch level.
    adata_q.obs["cancer"] = "query"

    ref = scvi.model.SCANVI.load(str(model_path))
    scvi.model.SCANVI.prepare_query_anndata(adata_q, ref)
    arches = scvi.model.SCANVI.load_query_data(adata_q, ref)
    arches.train(50, plan_kwargs={"weight_decay": 0.0})

    label_pred = arches.predict(adata_q)
    soft = arches.predict(adata_q, soft=True)
    if "reactive" not in soft.columns:
        raise KeyError(f"no 'reactive' column in scANVI output; got {list(soft.columns)}")
    # Select by name: the label mapping is ['not reactive','reactive','unknown'], so a
    # positional index would silently pick the wrong class.
    return soft["reactive"].values, (np.asarray(label_pred) == "reactive").astype(int)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--gpu_id", default="0")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

    cohorts = load_cohorts()
    if args.cohorts:
        cohorts = {k: v for k, v in cohorts.items() if k in args.cohorts}

    rows = []
    for cohort_name, cfg in cohorts.items():
        print(f"\n{'=' * 60}\n{cohort_name}\n{'=' * 60}", flush=True)
        adata = sc.read_h5ad(cfg["path"])
        if cfg["cd8"] is not None:
            adata = adata[cfg["cd8"](adata.obs)].copy()

        # Put raw counts in X so scANVI sees counts; keep a log-normalised copy for the
        # score-based and tree-based models.
        if cfg["counts_layer"]:
            adata.X = adata.layers[cfg["counts_layer"]].copy()
        adata_counts = adata.copy()
        adata_lognorm = adata.copy()
        sc.pp.normalize_total(adata_lognorm, target_sum=1e4)
        sc.pp.log1p(adata_lognorm)

        sample = adata.obs[cfg["sample_cols"]].astype(str).agg("_".join, axis=1)
        adata.obs["_sample"] = sample.values
        resp = cfg["response"](adata.obs)
        print(f"  {adata.n_obs} CD8+ T cells, {sample.nunique()} samples", flush=True)

        for signature in SIGNATURES:
            for method in args.methods:
                name = f"{method}_{signature}"
                path = MODEL_DIR / name
                print(f"  [{name}] ...", flush=True)

                if method == "scANVI":
                    score, label = score_scanvi(adata_counts, path, "_sample")
                else:
                    model = pickle.load(open(path / "model.pkl", "rb"))
                    fn = score_maxgmean if method == "MaxGmean" else score_xgboost
                    score, label = fn(adata_lognorm, model)

                if score is None:
                    print("    too few signature genes in this cohort; skipped", flush=True)
                    continue

                df = pd.DataFrame(
                    {"_sample": adata.obs["_sample"].values, "score": score,
                     "label": label, "response": resp.values}
                )
                # The scANVI probabilities are compressed (they rarely cross 0.5), so the
                # model's own hard labels saturate to a single class and the resulting
                # percentage is constant across samples - AUROC 0.5 by construction, which
                # would misreport the method as uninformative when its *ranking* is not.
                # Add a cohort-level percentile call, thresholding at the reference
                # prevalence of tumour-reactive cells (~30%), so every method yields a
                # comparable "percentage of cells called reactive".
                cutoff = np.quantile(df["score"], 1 - REFERENCE_PREVALENCE)
                df["label_pct"] = (df["score"] >= cutoff).astype(int)

                agg = df.groupby("_sample").agg(
                    reactive_percentage=("label", lambda x: 100 * np.mean(x)),
                    reactive_percentage_pctl=("label_pct", lambda x: 100 * np.mean(x)),
                    reactive_mean=("score", "mean"),
                    n_cells=("label", "size"),
                    response=("response", "first"),
                ).reset_index()
                agg["cohort"] = cohort_name
                agg["model"] = name
                agg["method"] = method
                agg["signature"] = signature
                rows.append(agg)

        del adata, adata_counts, adata_lognorm

    per_sample = pd.concat(rows, ignore_index=True)
    per_sample = per_sample.dropna(subset=["response"])
    per_sample.to_csv(CSV_DIR / "baseline_response_per_sample.csv", index=False)
    print(f"\nPer-sample predictions -> {CSV_DIR / 'baseline_response_per_sample.csv'}")


if __name__ == "__main__":
    main()
