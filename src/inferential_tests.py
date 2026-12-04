"""Paired inference and TOST equivalence on the saved subject-folds.

The endpoint is test accuracy, the quantity in the resolution tables.
Folds are paired by index. The subject assignment does not change with resolution.

Equivalence margins were fixed before this script was run:
  primary   delta = 0.01 (the one-point rule already used in the prose)
  secondary delta = 0.02 (wider, and still below the 24-pixel loss)
Two one-sided paired t tests use alpha = 0.05. Equivalence holds when the
90 percent confidence interval of the paired difference lies inside the margin.

Superiority contrasts are one-sided in the pre-specified direction.
A two-sided exact Wilcoxon test on five folds cannot reach p < 0.05.
The one-sided exact test can, and only when every non-zero sign agrees.

python src/inferential_tests.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from interaction_grid import FOLDS, MODELS, locate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "inference"
ALPHA = 0.05
DELTAS = (0.01, 0.02)
RESOLUTIONS = (24, 48, 80, 96, 128)


def metric_of(path, key):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload["test"][key])


def folds(model, size, aug, n, key="accuracy"):
    values = []
    for fold in FOLDS:
        path = locate(model, size, aug, fold, n)
        if path is None:
            raise FileNotFoundError(f"{model} {size}px {aug} n={n} fold {fold}")
        values.append(metric_of(path, key))
    return np.asarray(values, float)


def paired_summary(diff):
    diff = np.asarray(diff, float)
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n)
    df = n - 1
    t_crit_90 = float(stats.t.ppf(1 - ALPHA, df))
    t_crit_95 = float(stats.t.ppf(1 - ALPHA / 2, df))
    t_stat = mean / se if se > 0 else np.nan
    p_two = float(2 * stats.t.sf(abs(t_stat), df)) if se > 0 else np.nan
    return dict(
        n=n, mean=mean, sd=sd, se=se, df=df, t=t_stat, p_two=p_two,
        ci90_lo=mean - t_crit_90 * se, ci90_hi=mean + t_crit_90 * se,
        ci95_lo=mean - t_crit_95 * se, ci95_hi=mean + t_crit_95 * se,
    )


def tost(diff, delta):
    s = paired_summary(diff)
    # H01: mean <= -delta ; H02: mean >= +delta. Reject both to claim equivalence.
    t_lo = (s["mean"] + delta) / s["se"]
    t_hi = (delta - s["mean"]) / s["se"]
    p_lo = float(stats.t.sf(t_lo, s["df"]))
    p_hi = float(stats.t.sf(t_hi, s["df"]))
    p = max(p_lo, p_hi)
    inside = s["ci90_lo"] > -delta and s["ci90_hi"] < delta
    return dict(delta=delta, t_lo=t_lo, t_hi=t_hi, p_lo=p_lo, p_hi=p_hi,
                p_tost=p, equivalent=bool(p < ALPHA and inside))


def wilcoxon_p(diff, alternative):
    diff = np.asarray(diff, float)
    nonzero = diff[np.abs(diff) > 0]
    if len(nonzero) < 1:
        return dict(w_stat=np.nan, w_p=np.nan, w_n=0)
    result = stats.wilcoxon(nonzero, alternative=alternative, method="exact")
    return dict(w_stat=float(result.statistic), w_p=float(result.pvalue), w_n=int(len(nonzero)))


def one_sided_t(diff, alternative):
    diff = np.asarray(diff, float)
    result = stats.ttest_1samp(diff, 0.0, alternative=alternative)
    return float(result.statistic), float(result.pvalue)


def greenhouse_geisser(y):
    """Epsilon from the sample covariance of a folds-by-conditions matrix."""
    k = y.shape[1]
    cov = np.cov(y, rowvar=False, ddof=1)
    center = np.eye(k) - np.ones((k, k)) / k
    hs = center @ cov
    trace = np.trace(hs)
    eps = (trace ** 2) / ((k - 1) * np.trace(hs @ hs))
    return float(np.clip(eps, 1 / (k - 1), 1.0))


def rm_anova(y):
    """One-way repeated-measures ANOVA. Rows are folds, columns are conditions."""
    y = np.asarray(y, float)
    n, k = y.shape
    grand = y.mean()
    row_mean = y.mean(axis=1, keepdims=True)
    col_mean = y.mean(axis=0, keepdims=True)
    ss_rows = k * np.sum((row_mean - grand) ** 2)
    ss_cols = n * np.sum((col_mean - grand) ** 2)
    ss_err = np.sum((y - row_mean - col_mean + grand) ** 2)
    df_c, df_e = k - 1, (n - 1) * (k - 1)
    ms_c, ms_e = ss_cols / df_c, ss_err / df_e
    f_stat = ms_c / ms_e
    p = float(stats.f.sf(f_stat, df_c, df_e))
    eps = greenhouse_geisser(y)
    p_gg = float(stats.f.sf(f_stat, df_c * eps, df_e * eps))
    return dict(F=float(f_stat), df1=df_c, df2=df_e, p=p, epsilon=eps, p_gg=p_gg,
                ss_cols=float(ss_cols), ss_err=float(ss_err), ss_rows=float(ss_rows))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        endpoint="test accuracy",
        alpha=ALPHA,
        deltas=list(DELTAS),
        primary="80 minus 96, strong augmentation, full training set, delta 0.01",
        pairing="fold index 0-4, subject assignment fixed",
        tost="two one-sided paired t tests; 90 percent CI inside the margin",
        superiority="one-sided paired t and exact Wilcoxon, pre-specified direction",
        note="two-sided exact Wilcoxon on five folds cannot reach p < 0.05",
    )
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    fold_rows, tost_rows, sup_rows, anova_rows = [], [], [], []
    cache = {}

    def get(model, size, aug, n, key="accuracy"):
        token = (model, size, aug, n, key)
        if token not in cache:
            cache[token] = folds(model, size, aug, n, key)
        return cache[token]

    parity = [
        ("strong, full", "strong", None),
        ("no augmentation", "none", None),
        ("strong, 5000", "strong", 5000),
        ("strong, 1000", "strong", 1000),
    ]
    for model, label in MODELS.items():
        for condition, aug, n in parity:
            a = get(model, 80, aug, n)
            b = get(model, 96, aug, n)
            diff = a - b
            base = paired_summary(diff)
            w = wilcoxon_p(diff, "two-sided")
            row = dict(model=label, condition=condition, contrast="80-96",
                       role="primary" if condition == "strong, full" else "replication",
                       **{k: base[k] for k in ("mean", "sd", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "t", "p_two")},
                       **w)
            for delta in DELTAS:
                result = tost(diff, delta)
                tag = f"{int(delta * 100)}pp"
                row[f"p_tost_{tag}"] = result["p_tost"]
                row[f"equiv_{tag}"] = result["equivalent"]
            tost_rows.append(row)
            for fold, (va, vb, vd) in enumerate(zip(a, b, diff)):
                fold_rows.append(dict(model=label, condition=condition, fold=fold,
                                       acc_80=va, acc_96=vb, diff=vd))

        # Secondary parity: 128 minus 96 on the full strong cell.
        diff128 = get(model, 128, "strong", None) - get(model, 96, "strong", None)
        base = paired_summary(diff128)
        w = wilcoxon_p(diff128, "two-sided")
        row = dict(model=label, condition="strong, full", contrast="128-96", role="secondary",
                   **{k: base[k] for k in ("mean", "sd", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "t", "p_two")},
                   **w)
        for delta in DELTAS:
            result = tost(diff128, delta)
            tag = f"{int(delta * 100)}pp"
            row[f"p_tost_{tag}"] = result["p_tost"]
            row[f"equiv_{tag}"] = result["equivalent"]
        tost_rows.append(row)

        # Balanced-accuracy sensitivity, primary cell only.
        diff_b = get(model, 80, "strong", None, "balanced_accuracy") - get(model, 96, "strong", None, "balanced_accuracy")
        base = paired_summary(diff_b)
        row = dict(model=label, condition="strong, full", contrast="80-96 balanced",
                   role="sensitivity",
                   **{k: base[k] for k in ("mean", "sd", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "t", "p_two")},
                   **wilcoxon_p(diff_b, "two-sided"))
        for delta in DELTAS:
            result = tost(diff_b, delta)
            tag = f"{int(delta * 100)}pp"
            row[f"p_tost_{tag}"] = result["p_tost"]
            row[f"equiv_{tag}"] = result["equivalent"]
        tost_rows.append(row)

        superiority = [
            ("96 minus 24, strong, full", get(model, 96, "strong", None) - get(model, 24, "strong", None)),
            ("96 minus 48, strong, full", get(model, 96, "strong", None) - get(model, 48, "strong", None)),
            ("strong minus none, 96 px", get(model, 96, "strong", None) - get(model, 96, "none", None)),
            ("96 minus 24, strong, 1000", get(model, 96, "strong", 1000) - get(model, 24, "strong", 1000)),
        ]
        for name, diff in superiority:
            t_stat, p_t = one_sided_t(diff, "greater")
            summary = paired_summary(diff)
            sup_rows.append(dict(
                model=label, contrast=name, mean=summary["mean"], sd=summary["sd"],
                t=t_stat, p_t_greater=p_t, **wilcoxon_p(diff, "greater"),
            ))

        wide = np.column_stack([get(model, size, "strong", None) for size in RESOLUTIONS])
        friedman = stats.friedmanchisquare(*[wide[:, i] for i in range(wide.shape[1])])
        anova = rm_anova(wide)
        anova_rows.append(dict(
            model=label, friedman_chi2=float(friedman.statistic), friedman_p=float(friedman.pvalue),
            **anova,
        ))

    tost_df = pd.DataFrame(tost_rows)
    sup_df = pd.DataFrame(sup_rows)
    anova_df = pd.DataFrame(anova_rows)
    pd.DataFrame(fold_rows).to_csv(OUT / "folds_80_96.csv", index=False)
    tost_df.to_csv(OUT / "tost.csv", index=False)
    sup_df.to_csv(OUT / "superiority.csv", index=False)
    anova_df.to_csv(OUT / "anova.csv", index=False)

    show = tost_df.copy()
    for col in ("mean", "sd", "ci90_lo", "ci90_hi"):
        show[col] = (show[col] * 100).round(2)
    show["p_two"] = show["p_two"].map(lambda v: f"{v:.4f}")
    show["p_tost_1pp"] = show["p_tost_1pp"].map(lambda v: f"{v:.4f}")
    show["p_tost_2pp"] = show["p_tost_2pp"].map(lambda v: f"{v:.4f}")
    cols = ["model", "contrast", "condition", "role", "mean", "sd", "ci90_lo", "ci90_hi",
            "p_two", "w_p", "p_tost_1pp", "equiv_1pp", "p_tost_2pp", "equiv_2pp"]
    print(show[cols].to_string(index=False))
    print()
    sup_show = sup_df.copy()
    sup_show["mean"] = (sup_show["mean"] * 100).round(2)
    sup_show["sd"] = (sup_show["sd"] * 100).round(2)
    print(sup_show.to_string(index=False))
    print()
    print(anova_df.to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
