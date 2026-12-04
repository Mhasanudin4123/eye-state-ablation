"""Train + evaluate one configuration (one model x split x img_size x aug x seed).

Example:
  python src/train.py --data-root D:/data/mrl --model resnet18 --split subject --seed 0 ^
      --external yawn=D:/data/yawn-eye/dataset_new/test eyes_test=D:/data/eyes-test
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import (EyeDataset, META_COLS, build_cache, build_mrl_index, build_transforms, describe,
                  load_external_folder, make_split)
from metrics import compute_metrics, fit_temperature, subgroup_metrics
from models import build_model, count_params


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder containing MRL Eye images")
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--split", default="subject", help="random | subject | sensor:N")
    ap.add_argument("--img-size", type=int, default=96)
    ap.add_argument("--aug", default="strong", choices=["none", "notebook", "strong"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--freeze-backbone", action="store_true")
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--max-train", type=int, default=0, help="subsample train set (data-efficiency)")
    ap.add_argument("--external", nargs="*", default=[], help="name=path of Open/Closed folders")
    ap.add_argument("--out", default="results")
    ap.add_argument("--exp", default="E0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cache-dir", default="", help="pre-resized image cache (much faster I/O)")
    return ap.parse_args()


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def main():
    a = parse()
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"{a.model}_{a.split.replace(':', '')}_{a.img_size}px_{a.aug}_s{a.seed}{a.tag}"
    out_dir = Path(a.out) / a.exp / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(a), indent=2))

    # ---------------- data ----------------
    df = build_mrl_index(a.data_root)
    sp = make_split(df, a.split, a.seed)
    if a.max_train and a.max_train < len(sp["train"]):
        sp["train"] = sp["train"].sample(a.max_train, random_state=a.seed).reset_index(drop=True)
    for k in sp:
        print(describe(sp[k], k))
        sp[k].to_csv(out_dir / f"split_{k}.csv", index=False)
    overlap = set(sp["train"].subject) & set(sp["test"].subject)
    print(f"subject overlap train/test: {len(overlap)}")

    tf_train, tf_eval = build_transforms(a.img_size, a.aug)
    cache = build_cache(df, a.img_size, a.cache_dir) if a.cache_dir else None
    # Only train/val loaders keep persistent workers (used every epoch). On Windows each worker is
    # a full Python+torch process, so persistent eval loaders exhaust the paging file.
    # One-shot eval loaders use no workers: spawning fresh worker processes on Windows can stall
    # for tens of minutes under CPU/memory pressure, and cached (memmap) images are cheap to load.
    def mk(d, tf, sh, keep=False):
        nw = a.workers if (keep or not cache) else 0
        return DataLoader(EyeDataset(d, tf, cache), batch_size=a.batch_size, shuffle=sh,
                          num_workers=nw, pin_memory=True, persistent_workers=keep and nw > 0,
                          timeout=600 if nw > 0 else 0)  # fail instead of hanging if a worker dies
    dl_train = mk(sp["train"], tf_train, True, keep=True)
    dl_val = mk(sp["val"], tf_eval, False, keep=True)
    dl_test = mk(sp["test"], tf_eval, False)

    # ---------------- model ----------------
    model = build_model(a.model, a.img_size, bool(a.pretrained), a.freeze_backbone).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    w = None
    if a.class_weight:
        cnt = np.bincount(sp["train"].label, minlength=2)
        w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tl, n = 0.0, 0
        for x, y in dl_train:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(y)
            n += len(y)
        sched.step()
        vl, vy = predict(model, dl_val, device)
        vloss = nn.functional.cross_entropy(vl, vy).item()
        vacc = (vl.argmax(1) == vy).float().mean().item()
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, val_loss=vloss, val_acc=vacc))
        print(f"ep {ep + 1:02d} train_loss={tl / n:.4f} val_loss={vloss:.4f} val_acc={vacc:.4f}")
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop")
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "best.pt")
    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)

    # ---------------- evaluation ----------------
    del dl_train  # shut down persistent training workers before evaluation
    vl, vy = predict(model, dl_val, device)
    del dl_val
    T = fit_temperature(vl, vy)
    tl_, ty = predict(model, dl_test, device)
    p = torch.softmax(tl_, 1)[:, 1].numpy()
    p_cal = torch.softmax(tl_ / T, 1)[:, 1].numpy()

    test_df = sp["test"].copy()
    test_df["p_open"], test_df["p_open_cal"] = p, p_cal
    test_df.to_csv(out_dir / "preds_test.csv", index=False)

    res = dict(
        config=vars(a), run=name, train_time_s=train_time, epochs_run=len(hist),
        params_total=count_params(model), params_trainable=count_params(model, True),
        n_subject_overlap_train_test=len(overlap), temperature=T,
        test=compute_metrics(p, ty.numpy()),
        test_calibrated_ece=compute_metrics(p_cal, ty.numpy())["ece"],
        subgroups=subgroup_metrics(test_df, META_COLS),
        external={},
    )
    for ename in [k for k in sp if k not in ("train", "val", "test")]:  # e.g. xsensor -> sensor2/3
        el, ey = predict(model, mk(sp[ename], tf_eval, False), device)
        ep_ = torch.softmax(el, 1)[:, 1].numpy()
        res["external"][ename] = compute_metrics(ep_, ey.numpy())
        sp[ename].assign(p_open=ep_).to_csv(out_dir / f"preds_ext_{ename}.csv", index=False)
        print(f"external[{ename}] bal_acc={res['external'][ename]['balanced_accuracy']:.4f} "
              f"recall_closed={res['external'][ename]['recall_closed']:.4f}")
    for spec in a.external:
        ename, epath = spec.split("=", 1)
        edf = load_external_folder(epath)
        el, ey = predict(model, mk(edf, tf_eval, False), device)
        ep_ = torch.softmax(el, 1)[:, 1].numpy()
        res["external"][ename] = compute_metrics(ep_, ey.numpy())
        edf.assign(p_open=ep_).to_csv(out_dir / f"preds_ext_{ename}.csv", index=False)
        print(f"external[{ename}] acc={res['external'][ename]['accuracy']:.4f} "
              f"f1={res['external'][ename]['f1_macro']:.4f}")

    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    m = res["test"]
    print(f"TEST acc={m['accuracy']:.4f} f1={m['f1_macro']:.4f} auc={m['auc']:.4f} "
          f"ece={m['ece']:.4f} -> {out_dir}")


if __name__ == "__main__":
    main()
