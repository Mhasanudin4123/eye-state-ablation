"""E4: cross-dataset evaluation (NIR MRL -> RGB in-the-wild photos) WITHOUT retraining.

External data: Pascal-VOC eye dataset (Kaggle) in data/dataset/
    eye image/{train_image,test_image}/*.jpg
    annotations_xml/{train_annotations,test_annotations}/*.xml   (classes OpenEyes / ClosedEyes)
Each box covers an eye PAIR (both eyes of one face). Since no model is trained on this data,
train+test boxes are all used as test data.

Crop variants:
    mode  pair  : square crop around the whole box
          split : box split into left/right halves -> one square crop per eye; p_open = mean
    margin      : extra context around the box (fraction of the crop side)
    eq          : histogram equalisation of the grayscale crop (NIR vs RGB contrast gap)

python src/eval_external_voc.py --runs "results/E2/*" --out results/E4
"""
import argparse
import glob
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from data import build_transforms
from metrics import compute_metrics
from models import build_model


def load_voc(root):
    root = Path(root)
    rows = []
    for x in sorted(root.glob("annotations_xml/*/*.xml")):
        split = "test_image" if x.parent.name.startswith("test") else "train_image"
        r = ET.parse(x).getroot()
        img = root / "eye image" / split / r.find("filename").text
        if not img.exists():
            continue
        for i, o in enumerate(r.iter("object")):
            bb = o.find("bndbox")
            b = [int(float(bb.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")]
            rows.append(dict(image=str(img), box_id=i, cls=o.find("name").text,
                             label=1 if o.find("name").text.lower().startswith("open") else 0,
                             xmin=b[0], ymin=b[1], xmax=b[2], ymax=b[3],
                             src="test" if split == "test_image" else "train"))
    return pd.DataFrame(rows)


def square(im, cx, cy, side):
    h = side / 2
    return im.crop((int(cx - h), int(cy - h), int(cx + h), int(cy + h)))  # out-of-image -> black


def make_crops(df, mode, margin, eq):
    """returns list of lists of grayscale PIL crops (1 per box for pair, 2 for split)."""
    cache, out = {}, []
    for r in df.itertuples():
        if r.image not in cache:
            cache = {r.image: Image.open(r.image).convert("L")}
        im = cache[r.image]
        w, h = r.xmax - r.xmin, r.ymax - r.ymin
        if mode == "pair":
            parts = [square(im, (r.xmin + r.xmax) / 2, (r.ymin + r.ymax) / 2, max(w, h) * (1 + margin))]
        else:
            side = max(w / 2, h) * (1 + margin)
            cy = (r.ymin + r.ymax) / 2
            parts = [square(im, r.xmin + w / 4, cy, side), square(im, r.xmin + 3 * w / 4, cy, side)]
        if eq:
            parts = [ImageOps.equalize(p) for p in parts]
        out.append(parts)
    return out


@torch.no_grad()
def predict(model, crops, tf, device, bs=256):
    flat = [p for parts in crops for p in parts]
    probs = []
    for i in range(0, len(flat), bs):
        x = torch.stack([tf(p.convert("RGB")) for p in flat[i:i + bs]]).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            probs.append(torch.softmax(model(x).float(), 1)[:, 1].cpu())
    flat_p = torch.cat(probs).numpy()
    out, k = [], 0
    for parts in crops:
        out.append(flat_p[k:k + len(parts)].mean())
        k += len(parts)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc-root", default="data/dataset")
    ap.add_argument("--runs", default="results/E2/*")
    ap.add_argument("--out", default="results/E4")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_voc(a.voc_root)
    df.to_csv(out / "boxes.csv", index=False)
    print(f"boxes={len(df)} open={int(df.label.sum())} closed={int((1 - df.label).sum())} "
          f"images={df.image.nunique()}")

    variants = [(m, g, e) for m in ("pair", "split") for g in (0.3, 0.6) for e in (0, 1)]
    crops = {v: make_crops(df, *v) for v in variants}

    runs = sorted(d for d in glob.glob(a.runs) if (Path(d) / "best.pt").exists())
    rows, preds = [], df[["image", "box_id", "label", "src"]].copy()
    for d in runs:
        cfg = json.loads((Path(d) / "config.json").read_text())
        model = build_model(cfg["model"], cfg["img_size"], pretrained=False)
        model.load_state_dict(torch.load(Path(d) / "best.pt", map_location="cpu"))
        model.to(device).eval()
        _, tf = build_transforms(cfg["img_size"], "none")
        for v in variants:
            p = predict(model, crops[v], tf, device)
            m = compute_metrics(p, df.label.values)
            rows.append(dict(model=cfg["model"], fold=cfg["seed"], mode=v[0], margin=v[1], eq=v[2],
                             **{k: m[k] for k in ("accuracy", "balanced_accuracy", "f1_macro", "auc",
                                                  "recall_closed", "recall_open", "ece")}))
            preds[f"{cfg['model']}_f{cfg['seed']}_{v[0]}_m{v[1]}_eq{v[2]}"] = p
        print(f"done {Path(d).name}")
        del model
        torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    res.to_csv(out / "e4_runs.csv", index=False)
    preds.to_csv(out / "e4_preds.csv", index=False)
    keys = ["model", "mode", "margin", "eq"]
    mets = ["balanced_accuracy", "f1_macro", "auc", "recall_closed", "recall_open", "accuracy"]
    s = res.groupby(keys)[mets].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index().sort_values("balanced_accuracy_mean", ascending=False)
    s.to_csv(out / "e4_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).head(15).to_string(index=False))
    best = s.groupby("model").head(1)
    print("\nbest variant per model:\n", best.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
