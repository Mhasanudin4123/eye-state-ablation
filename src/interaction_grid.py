"""Two-way interaction grid: resolution x augmentation and resolution x sample size.

Reuses E2 (96 px, strong, full), E7a (other resolutions, strong, full),
E7b (96 px, none), and E7c (96 px, strong, subsampled). New cells are E8a and E8c.

Accuracy is the test-set overall accuracy used in the resolution tables.
Interaction is the fold-paired difference of simple effects, with 96 px as the
reference level of resolution. A positive augmentation interaction means the
strong-minus-none gain is larger at that resolution than at 96 px.
A positive sample-size interaction means the full-minus-n drop is larger at
that resolution than at 96 px.

python src/interaction_grid.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = {
    "mobilenetv3_small_100": "MobileNetV3-S",
    "resnet18": "ResNet18",
}
FOLDS = (0, 1, 2, 3, 4)


def acc_of(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload["test"]["accuracy"]), int(payload["n_subject_overlap_train_test"])


def locate(model, size, aug, fold, n):
    tag = f"_n{n}" if n else ""
    name = f"{model}_subjectkfold_{size}px_{aug}_s{fold}{tag}"
    if n:
        candidates = [RESULTS / "E8c" / name, RESULTS / "E7c" / name]
    elif aug == "none":
        candidates = [RESULTS / "E8a" / name, RESULTS / "E7b" / name]
    else:
        candidates = [
            RESULTS / "E7a" / name,
            RESULTS / "E2" / name,
            RESULTS / "E8a" / name,
        ]
    for path in candidates:
        metrics = path / "metrics.json"
        if metrics.is_file():
            return metrics
    return None


def series(model, size, aug, n):
    values, missing, overlap = [], [], 0
    for fold in FOLDS:
        path = locate(model, size, aug, fold, n)
        if path is None:
            missing.append(fold)
            continue
        value, n_overlap = acc_of(path)
        values.append(value)
        overlap += n_overlap
    return np.asarray(values, float), missing, overlap


def paired_summary(delta):
    delta = np.asarray(delta, float)
    mean = float(delta.mean())
    sd = float(delta.std(ddof=1))
    t_res = stats.ttest_1samp(delta, 0.0)
    return mean, sd, float(t_res.statistic), float(t_res.pvalue)


def main():
    cell_rows = []
    missing_rows = []
    for model in MODELS:
        for size in (24, 80, 96):
            for aug, n in (("none", 0), ("strong", 0), ("strong", 1000), ("strong", 5000)):
                values, missing, overlap = series(model, size, aug, n)
                if missing:
                    missing_rows.append(dict(model=model, size=size, aug=aug, n=n, folds=missing))
                if len(values) == 5:
                    cell_rows.append(dict(
                        model=model, size=size, aug=aug, n=n or "full",
                        mean=float(values.mean()), std=float(values.std(ddof=1)),
                        overlap=overlap, folds=values.tolist(),
                    ))

    cells = pd.DataFrame(cell_rows)
    out_dir = RESULTS / "E8_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    if cells.empty:
        print("no complete cells")
        print(missing_rows)
        return
    cells.drop(columns=["folds"]).to_csv(out_dir / "cells.csv", index=False)

    inter_rows = []
    gap_rows = []
    for model in MODELS:
        sub = cells[cells.model == model]
        def folds(size, aug, nlabel):
            hit = sub[(sub["size"] == size) & (sub.aug == aug) & (sub.n == nlabel)]
            if hit.empty:
                return None
            return np.asarray(hit.iloc[0].folds, float)

        y_strong = {s: folds(s, "strong", "full") for s in (24, 80, 96)}
        y_none = {s: folds(s, "none", "full") for s in (24, 80, 96)}
        if all(v is not None for v in list(y_strong.values()) + list(y_none.values())):
            for size in (24, 80, 96):
                effect = y_strong[size] - y_none[size]
                mean, sd, tstat, pval = paired_summary(effect)
                inter_rows.append(dict(
                    model=model, grid="aug", contrast=f"strong-none@{size}",
                    mean_pp=100 * mean, std_pp=100 * sd, t=tstat, p=pval,
                ))
            ref = (y_strong[96] - y_none[96])
            for size in (24, 80):
                inter = (y_strong[size] - y_none[size]) - ref
                mean, sd, tstat, pval = paired_summary(inter)
                inter_rows.append(dict(
                    model=model, grid="aug", contrast=f"interaction {size}-vs-96",
                    mean_pp=100 * mean, std_pp=100 * sd, t=tstat, p=pval,
                ))

        for nlabel in (1000, 5000):
            y_n = {s: folds(s, "strong", nlabel) for s in (24, 80, 96)}
            if any(v is None for v in y_n.values()) or any(v is None for v in y_strong.values()):
                continue
            for size in (24, 80, 96):
                effect = y_strong[size] - y_n[size]
                mean, sd, tstat, pval = paired_summary(effect)
                inter_rows.append(dict(
                    model=model, grid="size", contrast=f"full-n{nlabel}@{size}",
                    mean_pp=100 * mean, std_pp=100 * sd, t=tstat, p=pval,
                ))
            ref = y_strong[96] - y_n[96]
            for size in (24, 80):
                inter = (y_strong[size] - y_n[size]) - ref
                mean, sd, tstat, pval = paired_summary(inter)
                inter_rows.append(dict(
                    model=model, grid="size", contrast=f"interaction n{nlabel} {size}-vs-96",
                    mean_pp=100 * mean, std_pp=100 * sd, t=tstat, p=pval,
                ))

        # 80 minus 96 under each second-factor setting
        conditions = [("none", "full"), ("strong", "full"), ("strong", 1000), ("strong", 5000)]
        for aug, nlabel in conditions:
            a80 = folds(80, aug, nlabel)
            a96 = folds(96, aug, nlabel)
            if a80 is None or a96 is None:
                continue
            gap = a80 - a96
            mean, sd, tstat, pval = paired_summary(gap)
            gap_rows.append(dict(
                model=model, aug=aug, n=nlabel,
                mean_pp=100 * mean, std_pp=100 * sd, t=tstat, p=pval,
                acc80=float(a80.mean()), acc96=float(a96.mean()),
            ))

    inter = pd.DataFrame(inter_rows)
    gaps = pd.DataFrame(gap_rows)
    inter.to_csv(out_dir / "interactions.csv", index=False)
    gaps.to_csv(out_dir / "gap80.csv", index=False)
    (out_dir / "missing.json").write_text(json.dumps(missing_rows, indent=2), encoding="utf-8")

    print("CELLS")
    show = cells.copy()
    show["mean"] = show["mean"].map(lambda x: f"{x:.4f}")
    show["std"] = show["std"].map(lambda x: f"{x:.4f}")
    print(show.drop(columns=["folds"]).to_string(index=False))
    print("\nINTERACTIONS (percentage points, fold-paired)")
    if not inter.empty:
        print(inter.to_string(index=False))
    print("\n80 minus 96 (percentage points, fold-paired)")
    if not gaps.empty:
        print(gaps.to_string(index=False))
    if missing_rows:
        print("\nMISSING")
        print(missing_rows)


if __name__ == "__main__":
    main()
