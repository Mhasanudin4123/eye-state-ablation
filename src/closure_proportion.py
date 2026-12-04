"""Frame-closure bias from saved E7a/E2 test predictions.

A frame is counted closed when p_open < 0.5, the same rule as compute_metrics.
Bias is the predicted closed percentage minus the labeled closed percentage.
The propagation applies those measured rates to a stated true percentage p:

    recorded = recall_closed * p + false_closure_rate * (1 - p)

It is not a driving trace.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
MODELS = {
    "MobileNetV3-S": "mobilenetv3_small_100",
    "ResNet18": "resnet18",
}
RESOLUTIONS = (24, 48, 80, 96, 128)
TRUE_P = (0.075, 0.15, 0.25)


def run_dir(prefix, px, seed):
    folder = f"{prefix}_subjectkfold_{px}px_strong_s{seed}"
    base = ROOT / ("E2" if px == 96 else "E7a") / folder
    return base


def rates(df):
    y = df.label.to_numpy()
    closed = df.p_open.to_numpy() < 0.5
    true_c = y == 0
    open_ = ~true_c
    n = len(df)
    true_rate = true_c.mean()
    pred_rate = closed.mean()
    recall_c = closed[true_c].mean() if true_c.any() else float("nan")
    fpr = closed[open_].mean() if open_.any() else float("nan")
    return dict(
        n=n,
        n_subjects=df.subject.nunique(),
        true_rate=true_rate,
        pred_rate=pred_rate,
        bias=pred_rate - true_rate,
        recall_closed=recall_c,
        false_closure=fpr,
    )


def main():
    rows = []
    for model, prefix in MODELS.items():
        for px in RESOLUTIONS:
            for seed in range(5):
                path = run_dir(prefix, px, seed) / "preds_test.csv"
                if not path.exists():
                    raise FileNotFoundError(path)
                rec = rates(pd.read_csv(path))
                rec.update(model=model, px=px, seed=seed)
                # validation subjects must not meet test subjects
                val = pd.read_csv(path.parent / "split_val.csv")
                test = pd.read_csv(path.parent / "split_test.csv")
                train = pd.read_csv(path.parent / "split_train.csv")
                rec["val_subjects"] = val.subject.nunique()
                rec["test_subjects"] = test.subject.nunique()
                rec["train_subjects"] = train.subject.nunique()
                rec["overlap_val_test"] = len(set(val.subject) & set(test.subject))
                rec["overlap_train_test"] = len(set(train.subject) & set(test.subject))
                rec["overlap_train_val"] = len(set(train.subject) & set(val.subject))
                rows.append(rec)
    detail = pd.DataFrame(rows)
    out = ROOT / "closure_proportion.csv"
    detail.to_csv(out, index=False)

    print("overlaps", detail.overlap_val_test.max(), detail.overlap_train_test.max(), detail.overlap_train_val.max())
    print("subjects train/val/test",
          detail.train_subjects.unique().tolist(),
          detail.val_subjects.unique().tolist(),
          detail.test_subjects.unique().tolist())

    g = detail.groupby(["model", "px"])
    summary = g[["true_rate", "pred_rate", "bias", "recall_closed", "false_closure"]].agg(["mean", "std"])
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(summary)

    print("\nPropagation: recorded percentage at stated true p")
    for model in MODELS:
        for px in (24, 96):
            sub = detail[(detail.model == model) & (detail.px == px)]
            rc, fpr = sub.recall_closed.mean(), sub.false_closure.mean()
            parts = [f"{model} {px}px rc={rc:.4f} fpr={fpr:.4f}"]
            for p in TRUE_P:
                recorded = rc * p + fpr * (1 - p)
                parts.append(f"p={p:.3f}-> {100 * recorded:.2f} (bias {100 * (recorded - p):+.2f} pp)")
            print(" | ".join(parts))

    # fold-wise sd of the propagated value, using each fold's own rates
    print("\nFold sd of propagated recorded percentage")
    for model in MODELS:
        for px in (24, 80, 96):
            sub = detail[(detail.model == model) & (detail.px == px)]
            bits = []
            for p in TRUE_P:
                rec = sub.recall_closed * p + sub.false_closure * (1 - p)
                bits.append(f"p={p:.3f}: {100 * rec.mean():.2f} ± {100 * rec.std(ddof=1):.2f}")
            print(f"{model} {px}px | " + " | ".join(bits))


if __name__ == "__main__":
    main()
