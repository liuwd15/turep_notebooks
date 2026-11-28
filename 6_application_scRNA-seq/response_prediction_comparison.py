"""Compare Turep with alternative signatures for predicting clinical response.

Addresses Reviewer 3, major comment 6: "it would be more compelling to directly compare
its performance against other methods specifically regarding the prediction of clinical
response."

For each application cohort we already have Turep's per-patient predicted tumour-reactive
fraction. Here we score the published signatures (NeoTCR8, TR30, Hanada, Caushi) and the
single-gene markers (CXCL13, ENTPD1) on the same CD8+ T cells, aggregate them to the same
per-patient level, and ask how well each separates responders from non-responders.

These cohorts contain few evaluable patients, so per-cohort AUCs are imprecise by
construction. We therefore report the number of patients alongside every AUC and treat
the comparison as descriptive.
"""

import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _revision_utils import PROJECT_ROOT, mannwhitney  # noqa: E402

warnings.filterwarnings("ignore")
CSV = PROJECT_ROOT / "csv"
DATA = PROJECT_ROOT / "data"

# Cohorts with a per-cell object on disk and a usable binary response label.
COHORTS = {
    "BCC GSE123813": {
        "h5ad": DATA / "bcc_cd8tcell.h5ad",
        "patient_key": "patient",
        "response_key": "response",
        "responder": ["R"],
        "turep_csv": CSV / "reactive_percentage_natmed19_bcc.csv",
        "turep_patient_col": "patient_treatment",
        "subset": ("treatment", "post"),
    },
    "SCC GSE123813": {
        "h5ad": DATA / "scc_cd8tcell.h5ad",
        "patient_key": "patient",
        "response_key": "response",
        "responder": ["R"],
        "turep_csv": None,
        "subset": ("treatment", "post"),
    },
    "RCC SCP1288": {
        "h5ad": DATA / "ccell21_bi_tcell.h5ad",
        "patient_key": "biosample_id",
        "response_key": "ICB_Response",
        "responder": ["ICB_PR"],
        "turep_csv": CSV / "reactive_percentage_ccell21_bi.csv",
        "turep_patient_col": "biosample_id",
        "subset": None,
        "restrict_response": ["ICB_PR", "ICB_SD", "ICB_PD"],
    },
}


def load_signatures() -> dict[str, list[str]]:
    sig = pd.read_csv(CSV / "tr_gene_signatures.csv")
    out = {c: sig[c].dropna().tolist() for c in ["NeoTCR8", "TR30", "Hanada", "Caushi"]}
    deg = pd.read_csv(CSV / "degene_reactive.csv")
    out["ccTR (score)"] = deg["updown_d1"].dropna().tolist()
    return out


def score_cohort(name: str, cfg: dict, signatures: dict[str, list[str]]) -> pd.DataFrame:
    """Per-patient mean score for every method in one cohort."""
    adata = ad.read_h5ad(cfg["h5ad"])

    if cfg.get("subset"):
        col, val = cfg["subset"]
        if col in adata.obs:
            adata = adata[adata.obs[col] == val].copy()
    if cfg.get("restrict_response"):
        adata = adata[adata.obs[cfg["response_key"]].isin(cfg["restrict_response"])].copy()

    if adata.n_obs == 0:
        return pd.DataFrame()

    # Normalise if the matrix looks like raw counts.
    if adata.X.max() > 50:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    method_cols = []
    for sig_name, genes in signatures.items():
        present = [g for g in genes if g in adata.var_names]
        if len(present) < 5:
            continue
        sc.tl.score_genes(adata, present, score_name=sig_name)
        method_cols.append(sig_name)

    for gene in ["CXCL13", "ENTPD1"]:
        if gene in adata.var_names:
            values = adata[:, gene].X
            adata.obs[gene] = np.asarray(
                values.todense() if hasattr(values, "todense") else values
            ).ravel()
            method_cols.append(gene)

    per_patient = adata.obs.groupby(cfg["patient_key"], observed=True).agg(
        {**{c: "mean" for c in method_cols}, cfg["response_key"]: "first"}
    )
    per_patient["is_responder"] = (
        per_patient[cfg["response_key"]].isin(cfg["responder"]).astype(int)
    )
    per_patient["cohort"] = name
    return per_patient


def attach_turep(per_patient: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add Turep's published per-patient reactive percentage where available."""
    if cfg.get("turep_csv") is None or not Path(cfg["turep_csv"]).exists():
        return per_patient
    turep = pd.read_csv(cfg["turep_csv"])
    col = cfg["turep_patient_col"]

    if cfg.get("subset"):
        # BCC ids are "<patient>_<treatment>"; keep the matching timepoint.
        _, val = cfg["subset"]
        turep = turep[turep[col].str.endswith(val)]
        turep["_key"] = turep[col].str.rsplit("_", n=1).str[0]
    else:
        turep["_key"] = turep[col]

    mapping = turep.set_index("_key")["reactive_percentage"].to_dict()
    # The patient index is categorical in some cohorts, so map on plain strings.
    per_patient["Turep"] = [
        mapping.get(str(idx), np.nan) for idx in per_patient.index.astype(str)
    ]
    if per_patient["Turep"].isna().all():
        print(
            f"  warning: no Turep values matched; "
            f"index sample {list(per_patient.index.astype(str)[:3])} "
            f"vs turep keys {list(mapping)[:3]}"
        )
    return per_patient


def main() -> None:
    signatures = load_signatures()
    frames = []
    for name, cfg in COHORTS.items():
        if not Path(cfg["h5ad"]).exists():
            print(f"skipping {name}: {cfg['h5ad']} not found")
            continue
        print(f"Scoring {name}...")
        per_patient = score_cohort(name, cfg, signatures)
        if per_patient.empty:
            continue
        frames.append(attach_turep(per_patient, cfg))

    if not frames:
        print("No cohorts scored.")
        return

    rows = []
    for per_patient in frames:
        cohort = per_patient["cohort"].iloc[0]
        y = per_patient["is_responder"].values
        n_r, n_nr = int(y.sum()), int((1 - y).sum())
        if n_r < 2 or n_nr < 2:
            print(f"  {cohort}: only {n_r} responders / {n_nr} non-responders, AUC omitted")

        methods = [
            c
            for c in per_patient.columns
            if c not in {"is_responder", "cohort"} and per_patient[c].dtype.kind == "f"
        ]
        for method in methods:
            values = per_patient[method]
            if values.isna().all():
                continue
            ok = ~values.isna()
            if len(np.unique(y[ok])) < 2:
                continue
            auc = roc_auc_score(y[ok], values[ok]) if min(n_r, n_nr) >= 2 else np.nan
            test = mannwhitney(values[ok][y[ok] == 1], values[ok][y[ok] == 0])
            rows.append(
                {
                    "cohort": cohort,
                    "method": method,
                    "n_responder": n_r,
                    "n_nonresponder": n_nr,
                    "auc_response": round(auc, 3) if not np.isnan(auc) else np.nan,
                    "median_responder": round(test["median_x"], 4),
                    "median_nonresponder": round(test["median_y"], 4),
                    "pvalue": round(test["pvalue"], 4),
                }
            )

    out = pd.DataFrame(rows).sort_values(["cohort", "auc_response"], ascending=[True, False])
    out_path = CSV / "response_prediction_comparison.csv"
    out.to_csv(out_path, index=False)
    print("\n" + out.to_string(index=False))
    print(f"\nSaved to {out_path}")
    print(
        "\nNote: with fewer than ~10 patients per cohort these AUCs are highly imprecise; "
        "they are reported descriptively, with patient counts, and not used to claim "
        "a significant advantage."
    )


if __name__ == "__main__":
    main()
