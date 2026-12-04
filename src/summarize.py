"""Aggregate all results/**/metrics.json into mean +- std (+95% CI) tables.

python src/summarize.py --root results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def flatten(r):
    c = r["config"]
    row = dict(exp=c["exp"], model=c["model"], split=c["split"], img_size=c["img_size"],
               aug=c["aug"], max_train=c["max_train"], frozen=c["freeze_backbone"],
               seed=c["seed"], params_M=r["params_total"] / 1e6,
               subj_overlap=r["n_subject_overlap_train_test"])
    for k in ("accuracy", "balanced_accuracy", "f1_macro", "auc", "recall_closed", "ece"):
        row[f"test_{k}"] = r["test"][k]
    row["test_ece_cal"] = r["test_calibrated_ece"]
    for en, em in r.get("external", {}).items():
        row[f"ext_{en}_acc"] = em["accuracy"]
        row[f"ext_{en}_balacc"] = em["balanced_accuracy"]
        row[f"ext_{en}_f1"] = em["f1_macro"]
        row[f"ext_{en}_recall_closed"] = em["recall_closed"]
    return row


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    a = ap.parse_args()
    rows = [flatten(json.loads(p.read_text())) for p in Path(a.root).rglob("metrics.json")]
    if not rows:
        print("no metrics.json found")
        return
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.root) / "all_runs.csv", index=False)
    keys = ["exp", "model", "split", "img_size", "aug", "max_train", "frozen"]
    metrics = [c for c in df.columns if c.startswith(("test_", "ext_"))]
    g = df.groupby(keys)
    summ = g[metrics].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    for m in metrics:
        summ[f"{m}_ci95"] = g[m].apply(ci95)
    summ["n_seeds"] = g.size()
    summ = summ.reset_index()
    summ.to_csv(Path(a.root) / "summary.csv", index=False)
    show = keys[:5] + ["n_seeds", "test_accuracy_mean", "test_accuracy_std", "test_f1_macro_mean",
                       "test_recall_closed_mean", "test_ece_mean"]
    print(summ[show].to_string(index=False))

    # E1: leakage gap = random split score - subject split score (paired by model & seed)
    e1 = df[df.exp == "E1"]
    if {"random", "subject"} <= set(e1.split):
        pv = e1.pivot_table(index=["model", "seed"], columns="split", values="test_accuracy")
        pv["gap"] = pv["random"] - pv["subject"]
        print("\nE1 leakage gap (accuracy, random - subject):")
        print(pv.groupby("model")["gap"].agg(["mean", "std"]).to_string())
        for mname, sub in pv.dropna().groupby("model"):
            if len(sub) >= 5:
                w = stats.wilcoxon(sub["random"], sub["subject"])
                print(f"  {mname}: Wilcoxon p={w.pvalue:.4f}")


if __name__ == "__main__":
    main()
