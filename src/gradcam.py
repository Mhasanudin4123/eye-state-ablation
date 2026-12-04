"""E6: Grad-CAM for a trained CNN run (correct + misclassified test samples).

python src/gradcam.py --run results/E2/resnet18_subject_96px_strong_s0 --n 16
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from data import build_transforms
from models import build_model


def last_conv(model, img_size):
    """Last Conv2d whose output still has spatial extent (>1x1). E.g. MobileNetV3's conv_head
    runs after global pooling and would give a meaningless 1x1 map."""
    shapes, hooks = {}, []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(lambda mod, i, o: shapes.__setitem__(mod, o.shape)))
    with torch.no_grad():
        model(torch.zeros(1, 3, img_size, img_size))
    for h in hooks:
        h.remove()
    conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m in shapes and shapes[m][-1] > 1:
            conv = m
    if conv is None:
        raise ValueError("no spatial Conv2d layer (ViT models are not supported here)")
    return conv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    model = build_model(cfg["model"], cfg["img_size"], pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model.eval()
    _, tf = build_transforms(cfg["img_size"], "none")

    df = pd.read_csv(run / "preds_test.csv")
    df["pred"] = (df.p_open >= 0.5).astype(int)
    wrong = df[df.pred != df.label]
    right = df[df.pred == df.label]
    k = a.n // 2
    pick = pd.concat([right.sample(min(k, len(right)), random_state=0),
                      wrong.sample(min(a.n - k, len(wrong)), random_state=0)])

    feats, grads = {}, {}
    layer = last_conv(model, cfg["img_size"])
    layer.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))

    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    for ax, (_, r) in zip(np.ravel(axes), pick.iterrows()):
        img = Image.open(r.path).convert("L").convert("RGB")
        x = tf(img).unsqueeze(0)
        out = model(x)
        model.zero_grad()
        out[0, int(out.argmax())].backward()
        w = grads["g"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * feats["a"]).sum(1)).squeeze().detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        base = np.asarray(img.resize((cfg["img_size"],) * 2))
        cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(base.shape[:2][::-1]))
        ax.imshow(base)
        ax.imshow(cam, cmap="jet", alpha=0.4)
        lab = ["Closed", "Open"]
        ax.set_title(f"gt={lab[r.label]} pred={lab[r.pred]}\np_open={r.p_open:.2f}", fontsize=8,
                     color="green" if r.label == r.pred else "red")
        ax.axis("off")
    for ax in np.ravel(axes)[len(pick):]:
        ax.axis("off")
    plt.tight_layout()
    out = run / "gradcam.png"
    plt.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
