"""E4b: domain adaptation on the RGB in-the-wild eye dataset (data/dataset, Pascal VOC).

Protocol: 5-fold StratifiedGroupKFold over IMAGES (all boxes of one photo stay together;
the dataset's own test split has only 7 closed boxes, so it is not used).
Crops: 'split' mode (box halved -> one crop per eye, margin 0.3), the best zero-shot variant
in E4. Box prediction = mean p(open) of its two eye crops.

Per (model, fold) it compares:
    zeroshot  : E2 model (MRL-trained, fold f) applied directly
    ft_mrl    : fine-tune the E2 model on this dataset   (MRL -> RGB transfer)
    ft_imnet  : fine-tune from ImageNet weights only      (no MRL; notebook_cnn: from scratch)
for train fractions 1.0 and 0.25 of the training images. Fixed epochs, no model selection on test.

python src/finetune_voc.py --out results/E4b
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from data import build_transforms
from eval_external_voc import load_voc, make_crops
from metrics import compute_metrics
from models import build_model

MODELS = ["convnext_atto", "resnet18", "efficientnet_b0", "mobilenetv3_small_100",
          "deit_tiny_patch16_224", "notebook_cnn"]


class CropDS(Dataset):
    def __init__(self, crops, labels, tf):
        self.c, self.y, self.tf = crops, labels, tf

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        return self.tf(self.c[i].convert("RGB")), self.y[i]


def flatten(crops, labels, idx):
    c, y, owner = [], [], []
    for i in idx:
        for p in crops[i]:
            c.append(p)
            y.append(int(labels[i]))
            owner.append(i)
    return c, y, np.array(owner)


@torch.no_grad()
def predict_boxes(model, crops, labels, idx, tf, device):
    c, y, owner = flatten(crops, labels, idx)
    dl = DataLoader(CropDS(c, y, tf), batch_size=256, shuffle=False, num_workers=0)
    model.eval()
    ps = []
    for x, _ in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            ps.append(torch.softmax(model(x.to(device)).float(), 1)[:, 1].cpu())
    p = torch.cat(ps).numpy()
    return np.array([p[owner == i].mean() for i in idx])


def finetune(model, crops, labels, idx, img_size, device, epochs, lr, seed):
    torch.manual_seed(seed)
    tf_train, _ = build_transforms(img_size, "strong")
    c, y, _ = flatten(crops, labels, idx)
    dl = DataLoader(CropDS(c, y, tf_train), batch_size=64, shuffle=True, num_workers=0,
                    drop_last=len(c) > 64)
    cnt = np.bincount(y, minlength=2).astype(float)
    w = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)  # 13% closed -> class-balanced loss
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(dl))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    model.train()
    for _ in range(epochs):
        for x, t in dl:
            x, t = x.to(device), t.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = crit(model(x), t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc-root", default="data/dataset")
    ap.add_argument("--e2", default="results/E2")
    ap.add_argument("--out", default="results/E4b")
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--fracs", nargs="*", type=float, default=[1.0, 0.25])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--img-size", type=int, default=96)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_voc(a.voc_root)
    labels = df.label.values
    crops = make_crops(df, "split", 0.3, 0)
    groups = df.image.values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.zeros(len(df)), labels, groups))
    pd.DataFrame([dict(fold=f, n_test=len(te), closed_test=int((labels[te] == 0).sum()),
                       n_train=len(tr), closed_train=int((labels[tr] == 0).sum()))
                  for f, (tr, te) in enumerate(folds)]).to_csv(out / "folds.csv", index=False)
    _, tf_eval = build_transforms(a.img_size, "none")

    res_file = out / "runs.csv"
    done = pd.read_csv(res_file) if res_file.exists() else pd.DataFrame()
    key = lambda r: (r["model"], r["fold"], r["init"], r["frac"])
    done_keys = {key(r) for _, r in done.iterrows()} if len(done) else set()
    rows = done.to_dict("records") if len(done) else []
    preds = {}

    def record(model_name, f, init, frac, p, te):
        m = compute_metrics(p, labels[te])
        r = dict(model=model_name, fold=f, init=init, frac=frac, n_test=len(te),
                 **{k: m[k] for k in ("balanced_accuracy", "auc", "f1_macro", "recall_closed",
                                      "recall_open", "accuracy", "ece")})
        rows.append(r)
        preds[f"{model_name}_f{f}_{init}_{frac}"] = pd.Series(p, index=te)
        pd.DataFrame(rows).to_csv(res_file, index=False)
        print(f"{model_name:24s} f{f} {init:9s} frac={frac:<4} balacc={m['balanced_accuracy']:.3f} "
              f"auc={m['auc']:.3f} recall_closed={m['recall_closed']:.3f}", flush=True)

    for name in a.models:
        for f in a.folds:
            tr, te = folds[f]
            e2_run = Path(a.e2) / f"{name}_subjectkfold_96px_strong_s{f}"
            if (name, f, "zeroshot", 1.0) not in done_keys:
                mdl = build_model(name, a.img_size, pretrained=False)
                mdl.load_state_dict(torch.load(e2_run / "best.pt", map_location="cpu"))
                record(name, f, "zeroshot", 1.0, predict_boxes(mdl.to(device), crops, labels, te,
                                                                tf_eval, device), te)
            for frac in a.fracs:
                rng = random.Random(1000 + f)
                imgs = sorted(set(groups[tr]))
                keep = set(rng.sample(imgs, max(1, int(round(frac * len(imgs))))))
                tr_f = np.array([i for i in tr if groups[i] in keep])
                for init in ("ft_mrl", "ft_imnet"):
                    if (name, f, init, frac) in done_keys:
                        continue
                    if init == "ft_mrl":
                        mdl = build_model(name, a.img_size, pretrained=False)
                        mdl.load_state_dict(torch.load(e2_run / "best.pt", map_location="cpu"))
                        lr = 1e-4
                    else:
                        mdl = build_model(name, a.img_size, pretrained=name != "notebook_cnn")
                        lr = 1e-3 if name == "notebook_cnn" else 3e-4
                    mdl = finetune(mdl.to(device), crops, labels, tr_f, a.img_size, device,
                                   a.epochs, lr, seed=f)
                    record(name, f, init, frac,
                           predict_boxes(mdl, crops, labels, te, tf_eval, device), te)
                    del mdl
                    torch.cuda.empty_cache()

    pd.DataFrame(preds).sort_index().to_csv(out / f"preds_{'_'.join(a.models)[:40]}.csv")
    res = pd.DataFrame(rows)
    s = res.groupby(["model", "init", "frac"])[["balanced_accuracy", "auc", "recall_closed",
                                                 "recall_open", "f1_macro"]].agg(["mean", "std"])
    s.columns = [f"{x}_{y}" for x, y in s.columns]
    s = s.reset_index()
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(3).to_string(index=False))
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))


if __name__ == "__main__":
    main()
