"""Recompute the video residual table from saved deposit files.

The residual is the model closed share minus the still-image map
applied to the proxy closed share. YawDD intervals are a video
bootstrap with seed 11. SUST-DDD values are taken from the 0.45
release summary. No network is trained.

    python src/video_residuals.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "mva_stage1" / "video_residuals.csv"


def video_residuals():
    mrl = pd.read_csv(RES / "closure_proportion.csv")
    w = pd.read_csv(RES / "ear_audit" / "windows_yawdd_0.45.csv")
    if "dataset" in w:
        w = w[w.dataset == "YawDD"]
    rng = np.random.default_rng(11)
    rows = []
    for (model, px), g in w.groupby(["model", "px"]):
        r = mrl[(mrl.model == model) & (mrl.px == px)]
        rc, f = r.recall_closed.mean(), r.false_closure.mean()
        res = 100 * (g.p_model - (rc * g.p + f * (1 - g.p)))
        by = [v.to_numpy() for _, v in res.groupby(g.video)]
        boot = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(2000)]
        rows.append(dict(dataset="YawDD", model=model, px=px, n=len(g), n_videos=len(by), mean=res.mean(),
                         sd=res.std(ddof=1), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5)))
    rel = json.loads((RES / "eq1_sust_full" / "release_summary.json").read_text())
    block = [b for b in rel if b["overview"]["cut"] == 0.45][0]
    for m in block["models"]:
        rows.append(dict(dataset="SUST-DDD", model=m["model"], px=m["px"], n=block["overview"]["n_clips_kept"],
                         mean=m["residual_mean"], sd=m["residual_sd"], lo=m["clip_boot_lo"], hi=m["clip_boot_hi"]))
    return pd.DataFrame(rows)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table = video_residuals()
    table.to_csv(OUT, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
