"""Validate Equation (1) on timed in-car video.

Equation (1) in the manuscript is

    p_hat = r_c * p + f * (1 - p)

with r_c and f measured on still MRL crops that were 52.5% closed. This script
tests that stationary-rate assumption on YawDD in-car videos (Abtahi et al.,
2014). NTHU-DDD requires a signed license. UTA-RLDD labels a video, not a
frame-level closure trace. Those sets are not used.

The timed closure trace is an eyelid-aperture proxy, not an eye-tracker
PERCLOS70. Per video, the open baseline is the 80th percentile of the eye
aspect ratio. A frame is truly closed when the aspect ratio is at most 30% of
that baseline. The classifiers are the five saved subject-folds of
MobileNetV3-Small and ResNet18 at 24 and 96 pixels. A frame is predicted
closed when the mean open-class probability across the five folds is below 0.5.

Windows are non-overlapping 60-second blocks. Primary bins of the true closed
share are [0, 0.05), [0.05, 0.10), [0.10, 0.20), and [0.20, 1]. A secondary
contrast, fixed before the run, compares the lower half of windows with the
upper half, because in-car closure shares may never reach the MRL base rate.

python src/validate_eq1_temporal.py --video-root data/yawdd
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from models import build_model

ROOT = Path(__file__).resolve().parents[1]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
LEFT = (33, 160, 158, 133, 153, 144)
RIGHT = (362, 385, 387, 263, 373, 380)
TARGET_FPS = 5.0
WINDOW_S = 60.0
BASELINE_Q = 0.80
CLOSED_FRACTION = 0.30
MIN_FACE_FRAMES = 100
BINS = ((0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 1.01))
MODELS = (
    ("MobileNetV3-S", "mobilenetv3_small_100", 96, "E2"),
    ("MobileNetV3-S", "mobilenetv3_small_100", 24, "E7a"),
    ("ResNet18", "resnet18", 96, "E2"),
    ("ResNet18", "resnet18", 24, "E7a"),
)


def eval_tf(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def ear(pts):
    a = np.linalg.norm(pts[1] - pts[5])
    b = np.linalg.norm(pts[2] - pts[4])
    c = np.linalg.norm(pts[0] - pts[3])
    if c < 1.0:
        return np.nan
    return (a + b) / (2.0 * c)


def eye_crop(frame, pts, scale=1.8):
    h, w = frame.shape[:2]
    x, y = pts[:, 0], pts[:, 1]
    side = max(float(x.max() - x.min()), float(y.max() - y.min()), 8.0) * scale
    cx, cy = float(x.mean()), float(y.mean())
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1 = int(round(cx + side / 2))
    y1 = int(round(cy + side / 2))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return frame[y0:y1, x0:x1]


def landmark_pts(landmarks, idxs, w, h):
    return np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in idxs], dtype=np.float64)


def find_videos(root: Path):
    vids = []
    for p in root.rglob("*"):
        if p.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"}:
            vids.append(p)
    dash = [p for p in vids if "dash" in str(p).lower()]
    return sorted(dash or vids)


def subject_of(path: Path):
    stem = path.stem.replace(".avi", "")
    head = stem.split("-")[0].strip().split("_")[0]
    return f"{path.parent.name}_{head}" if head else stem


def load_fold_models(device):
    groups = []
    for label, name, size, exp in MODELS:
        models = []
        for seed in range(5):
            folder = f"{name}_subjectkfold_{size}px_strong_s{seed}"
            ckpt = ROOT / "results" / exp / folder / "best.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
            model = build_model(name, size, pretrained=False).to(device)
            state = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            models.append(model)
        groups.append(dict(label=label, size=size, models=models, tf=eval_tf(size)))
    return groups


def batch_p_open(models, tf, crops, device, chunk=32):
    if not crops:
        return np.zeros((0, len(models)), dtype=np.float64)
    cols = [[] for _ in models]
    with torch.no_grad():
        for start in range(0, len(crops), chunk):
            xs = []
            for crop in crops[start:start + chunk]:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                xs.append(tf(Image.fromarray(gray).convert("RGB")))
            x = torch.stack(xs).to(device)
            for i, model in enumerate(models):
                logit = model(x)
                cols[i].append(torch.softmax(logit, 1)[:, 1].detach().cpu().numpy())
    return np.stack([np.concatenate(c) for c in cols], axis=1)


def process_video(path, mesh, groups, device):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / TARGET_FPS)))
    rows = []
    crops_l, crops_r = [], []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step != 0:
            idx += 1
            continue
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = mesh.process(rgb)
        rec = dict(t=t, ear=np.nan, face=0)
        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark
            lp = landmark_pts(lm, LEFT, w, h)
            rp = landmark_pts(lm, RIGHT, w, h)
            values = [ear(lp), ear(rp)]
            values = [v for v in values if np.isfinite(v)]
            if values:
                rec["ear"] = float(np.mean(values))
                rec["face"] = 1
                cl, cr = eye_crop(frame, lp), eye_crop(frame, rp)
                crops_l.append(cl)
                crops_r.append(cr)
            else:
                crops_l.append(None)
                crops_r.append(None)
        else:
            crops_l.append(None)
            crops_r.append(None)
        rows.append(rec)
        idx += 1
    cap.release()
    face_idx = [i for i, r in enumerate(rows) if r["face"] == 1]
    for group in groups:
        key = f"p_{group['label']}_{group['size']}"
        for r in rows:
            r[key] = np.nan
        if not face_idx:
            continue
        # Average the two eyes when both crops exist; otherwise use the one that exists.
        p_sum = np.zeros(len(face_idx), dtype=np.float64)
        p_n = np.zeros(len(face_idx), dtype=np.float64)
        for crops in (crops_l, crops_r):
            valid = [(j, crops[face_idx[j]]) for j in range(len(face_idx)) if crops[face_idx[j]] is not None]
            if not valid:
                continue
            js, ims = zip(*valid)
            p = batch_p_open(group["models"], group["tf"], list(ims), device).mean(axis=1)
            for j, value in zip(js, p):
                p_sum[j] += value
                p_n[j] += 1
        for j, i in enumerate(face_idx):
            if p_n[j] > 0:
                rows[i][key] = p_sum[j] / p_n[j]
    return pd.DataFrame(rows)


def windows_of(df):
    if df.empty:
        return pd.DataFrame()
    t0 = df.t.min()
    df = df.copy()
    df["bin"] = np.floor((df.t - t0) / WINDOW_S).astype(int)
    return df


def analyze(frames: pd.DataFrame, mrl: pd.DataFrame):
    summary_rows = []
    window_rows = []
    for (video, label, size), sub in frames.groupby(["video", "model", "px"], sort=False):
        face = sub[sub.face == 1].copy()
        if len(face) < MIN_FACE_FRAMES or face.ear.notna().sum() < MIN_FACE_FRAMES:
            continue
        baseline = float(face.ear.quantile(BASELINE_Q))
        if not np.isfinite(baseline) or baseline <= 1e-4:
            continue
        face["true_closed"] = face.ear <= CLOSED_FRACTION * baseline
        face["pred_closed"] = face.p_open < 0.5
        face = windows_of(face)
        for b, w in face.groupby("bin"):
            if len(w) < MIN_FACE_FRAMES:
                continue
            p = float(w.true_closed.mean())
            p_model = float(w.pred_closed.mean())
            closed = w.true_closed.to_numpy()
            pred = w.pred_closed.to_numpy()
            rc = float(pred[closed].mean()) if closed.any() else np.nan
            fpr = float(pred[~closed].mean()) if (~closed).any() else np.nan
            window_rows.append(dict(
                video=video, subject=w.subject.iloc[0], model=label, px=size,
                window=int(b), n=len(w), p=p, p_model=p_model,
                recall_closed=rc, false_closure=fpr, baseline=baseline,
            ))
        summary_rows.append(dict(
            video=video, model=label, px=size, baseline=baseline,
            n=len(face), p=float(face.true_closed.mean()),
        ))
    windows = pd.DataFrame(window_rows)
    if windows.empty:
        raise RuntimeError("no complete windows")
    out_rows = []
    for (model, px), sub in windows.groupby(["model", "px"]):
        rc_pool = _pooled_rate(sub, "recall")
        f_pool = _pooled_rate(sub, "false")
        # Recompute pool from frame-weighted window counts.
        rc_pool, f_pool = _rates_from_windows(sub)
        mrl_row = mrl[(mrl.model == model) & (mrl.px == px)]
        rc_mrl = float(mrl_row.recall_closed.mean()) if len(mrl_row) else np.nan
        f_mrl = float(mrl_row.false_closure.mean()) if len(mrl_row) else np.nan
        sub = sub.copy()
        sub["p_eq"] = rc_pool * sub.p + f_pool * (1 - sub.p)
        sub["p_mrl"] = rc_mrl * sub.p + f_mrl * (1 - sub.p)
        sub["err_eq"] = sub.p_model - sub.p_eq
        sub["err_mrl"] = sub.p_model - sub.p_mrl
        for lo, hi in BINS:
            part = sub[(sub.p >= lo) & (sub.p < hi)]
            out_rows.append(_pack(model, px, f"[{lo:.2f},{hi:.2f})", part, rc_pool, f_pool, rc_mrl, f_mrl))
        med = float(sub.p.median())
        out_rows.append(_pack(model, px, f"p<median({med:.3f})", sub[sub.p < med], rc_pool, f_pool, rc_mrl, f_mrl))
        out_rows.append(_pack(model, px, f"p>=median({med:.3f})", sub[sub.p >= med], rc_pool, f_pool, rc_mrl, f_mrl))
        out_rows.append(_pack(model, px, "all", sub, rc_pool, f_pool, rc_mrl, f_mrl))
        # Rates re-estimated inside each half, the direct stationarity check.
        for name, part in (("low-half", sub[sub.p < med]), ("high-half", sub[sub.p >= med])):
            rc_b, f_b = _rates_from_windows(part)
            out_rows.append(dict(
                model=model, px=px, slice=f"rates-{name}", n_windows=len(part),
                p_mean=float(part.p.mean()) if len(part) else np.nan,
                rc=rc_b, fpr=f_b, rc_pool=rc_pool, f_pool=f_pool,
                rc_mrl=rc_mrl, f_mrl=f_mrl,
            ))
    return windows, pd.DataFrame(out_rows)


def _rates_from_windows(sub):
    """Frame-weighted recall and false-closure rate across windows."""
    if sub.empty:
        return np.nan, np.nan
    n_c = sub.p.to_numpy(dtype=float) * sub.n.to_numpy(dtype=float)
    n_o = (1 - sub.p.to_numpy(dtype=float)) * sub.n.to_numpy(dtype=float)
    rc_w = sub.recall_closed.to_numpy(dtype=float)
    f_w = sub.false_closure.to_numpy(dtype=float)
    rc_w = np.where(np.isfinite(rc_w), rc_w, 0.0)
    f_w = np.where(np.isfinite(f_w), f_w, 0.0)
    rc = float((rc_w * n_c).sum() / n_c.sum()) if n_c.sum() > 0 else np.nan
    fpr = float((f_w * n_o).sum() / n_o.sum()) if n_o.sum() > 0 else np.nan
    return rc, fpr


def _pooled_rate(sub, kind):
    return np.nan


def _pack(model, px, name, part, rc_pool, f_pool, rc_mrl, f_mrl):
    if part.empty:
        return dict(model=model, px=px, slice=name, n_windows=0, p_mean=np.nan,
                    p_model=np.nan, err_eq_mean=np.nan, err_eq_sd=np.nan,
                    err_mrl_mean=np.nan, err_mrl_sd=np.nan,
                    rc_pool=rc_pool, f_pool=f_pool, rc_mrl=rc_mrl, f_mrl=f_mrl)
    def sd(x):
        return float(x.std(ddof=1)) if len(x) > 1 else np.nan
    return dict(
        model=model, px=px, slice=name, n_windows=int(len(part)),
        p_mean=float(part.p.mean()), p_model=float(part.p_model.mean()),
        err_eq_mean=float(part.err_eq.mean()), err_eq_sd=sd(part.err_eq),
        err_mrl_mean=float(part.err_mrl.mean()), err_mrl_sd=sd(part.err_mrl),
        rc_pool=rc_pool, f_pool=f_pool, rc_mrl=rc_mrl, f_mrl=f_mrl,
        n_videos=int(part.video.nunique()),
    )


def mrl_rates():
    path = ROOT / "results" / "closure_proportion.csv"
    df = pd.read_csv(path)
    df = df[df.px.isin([24, 96])]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-root", default=str(ROOT / "data" / "yawdd"))
    ap.add_argument("--out", default=str(ROOT / "results" / "eq1_temporal"))
    ap.add_argument("--limit", type=int, default=0, help="optional cap on videos, 0 = all")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    videos = find_videos(Path(args.video_root))
    if args.limit:
        videos = videos[:args.limit]
    if not videos:
        raise SystemExit(f"no videos under {args.video_root}")
    print(f"{len(videos)} videos on {device}")
    done_path = out / "frames.csv"
    done = set()
    if done_path.is_file():
        prev = pd.read_csv(done_path)
        done = set(prev.video.unique())
        print(f"resume, {len(done)} videos already stored")
    else:
        prev = None
    groups = load_fold_models(device)
    chunks = []
    for i, path in enumerate(videos, 1):
        key = str(path)
        if key in done:
            continue
        print(f"[{i}/{len(videos)}] {path.name}", flush=True)
        mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5,
        )
        df = process_video(path, mesh, groups, device)
        mesh.close()
        if df.empty:
            print("  no frames")
            continue
        long_rows = []
        for group in groups:
            col = f"p_{group['label']}_{group['size']}"
            part = df[["t", "ear", "face"]].copy()
            part["p_open"] = df[col]
            part["video"] = key
            part["subject"] = subject_of(path)
            part["model"] = group["label"]
            part["px"] = group["size"]
            long_rows.append(part)
        chunk = pd.concat(long_rows, ignore_index=True)
        chunks.append(chunk)
        # Flush every video so a crash can resume.
        pd.concat(([prev] if prev is not None else []) + chunks, ignore_index=True).to_csv(done_path, index=False)
    frames = pd.read_csv(done_path)
    windows, summary = analyze(frames, mrl_rates())
    windows.to_csv(out / "windows.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="YawDD", window_s=WINDOW_S, target_fps=TARGET_FPS,
        baseline_quantile=BASELINE_Q, closed_fraction_of_baseline=CLOSED_FRACTION,
        min_face_frames=MIN_FACE_FRAMES, n_videos=int(frames.video.nunique()),
    ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
