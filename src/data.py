"""Data utilities: MRL Eye filename parsing, leakage-aware splits, external test folders.

MRL Eye filename format (Fusek, ISVC 2018):
    s0001_00001_0_0_0_0_0_01.png
    subject_imageID_gender_glasses_eyeState_reflections_lighting_sensor
    eyeState: 0 = closed, 1 = open   (same field the Kaggle notebook uses: split('_')[4])
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import Dataset

MRL_RE = re.compile(r"^s(\d{4})_(\d+)_(\d)_(\d)_(\d)_(\d)_(\d)_(\d+)$")
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
META_COLS = ["gender", "glasses", "reflections", "lighting", "sensor"]
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_mrl_index(root):
    rows = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() not in IMG_EXT:
            continue
        m = MRL_RE.match(p.stem)
        if not m:
            continue
        subj, img, g, gl, eye, refl, light, sensor = m.groups()
        rows.append(dict(path=str(p), stem=p.stem, subject=int(subj), gender=int(g),
                         glasses=int(gl), label=int(eye), reflections=int(refl),
                         lighting=int(light), sensor=int(sensor)))
    if not rows:
        raise FileNotFoundError(f"No MRL-style images found under {root}")
    # Kaggle mirrors sometimes contain the same file twice (e.g. copied train/test dirs).
    df = pd.DataFrame(rows).drop_duplicates("stem").sort_values("stem").reset_index(drop=True)
    df["cidx"] = np.arange(len(df))  # row index into the optional image cache
    return df


def build_cache(df, img_size, cache_dir):
    """Pre-resize all images once into a uint8 .npy (opened as memmap by each worker)."""
    f = Path(cache_dir) / f"mrl_{img_size}px_{len(df)}.npy"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        arr = np.lib.format.open_memmap(f.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8,
                                        shape=(len(df), img_size, img_size))
        for i, p in enumerate(df.path):
            arr[i] = np.asarray(Image.open(p).convert("L").resize((img_size, img_size),
                                                                  Image.BILINEAR))
            if i % 20000 == 0:
                print(f"caching {i}/{len(df)}")
        arr.flush()
        del arr
        f.with_suffix(".tmp.npy").rename(f)
    return str(f)


def load_external_folder(root):
    """Any folder tree whose parent dir names contain 'open' / 'clos(e|ed)'.
    Folders such as 'yawn' / 'no_yawn' are ignored."""
    rows = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() not in IMG_EXT:
            continue
        lab = None
        for part in reversed([s.lower() for s in p.parts[:-1]]):
            if "clos" in part:
                lab = 0
                break
            if "open" in part:
                lab = 1
                break
        if lab is not None:
            rows.append(dict(path=str(p), label=lab))
    if not rows:
        raise FileNotFoundError(f"No Open/Closed images found under {root}")
    return pd.DataFrame(rows)


def make_split(df, mode, seed, val_frac=0.15, test_frac=0.20):
    """mode:
       'random'   -> image-level stratified split (what the Kaggle notebook does; leaks subjects)
       'subject'  -> subject-disjoint train/val/test (no identity leakage)
       'sensor:N' -> test = all images of sensor N; train/val subjects never appear in test
    """
    if mode == "random":
        trval, test = train_test_split(df, test_size=test_frac, stratify=df.label, random_state=seed)
        train, val = train_test_split(trval, test_size=val_frac / (1 - test_frac),
                                      stratify=trval.label, random_state=seed)
    elif mode == "subject":
        gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
        tr_idx, te_idx = next(gss.split(df, groups=df.subject))
        trval, test = df.iloc[tr_idx], df.iloc[te_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
        tr_idx, va_idx = next(gss.split(trval, groups=trval.subject))
        train, val = trval.iloc[tr_idx], trval.iloc[va_idx]
    elif mode == "subjectkfold":
        # 5-fold grouped CV over subjects: 'seed' = fold index (0..4). Every subject is tested
        # exactly once across the 5 folds; the subject->fold assignment is fixed (shuffle seed 42).
        subjects = np.random.default_rng(42).permutation(np.sort(df.subject.unique()))
        fold_of = {s: i % 5 for i, s in enumerate(subjects)}
        is_test = df.subject.map(fold_of) == (seed % 5)
        test, trval = df[is_test], df[~is_test]
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
        tr_idx, va_idx = next(gss.split(trval, groups=trval.subject))
        train, val = trval.iloc[tr_idx], trval.iloc[va_idx]
    elif mode == "xsensor":
        # Cross-sensor: train/val/test on sensor-1 subjects that never appear on another sensor;
        # additionally evaluate on ALL images of sensor 2 and sensor 3 (unseen sensor AND subjects).
        other = df[df.sensor != 1]
        s1 = df[(df.sensor == 1) & ~df.subject.isin(other.subject.unique())]
        gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
        tr_idx, te_idx = next(gss.split(s1, groups=s1.subject))
        trval, test = s1.iloc[tr_idx], s1.iloc[te_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
        tr_idx, va_idx = next(gss.split(trval, groups=trval.subject))
        out = dict(train=trval.iloc[tr_idx], val=trval.iloc[va_idx], test=test)
        out.update({f"sensor{s}": g for s, g in other.groupby("sensor")})
        return {k: v.reset_index(drop=True) for k, v in out.items()}
    elif mode.startswith("sensor:"):
        s = int(mode.split(":")[1])
        test = df[df.sensor == s]
        trval = df[(df.sensor != s) & (~df.subject.isin(test.subject.unique()))]
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        tr_idx, va_idx = next(gss.split(trval, groups=trval.subject))
        train, val = trval.iloc[tr_idx], trval.iloc[va_idx]
    else:
        raise ValueError(mode)
    return {k: v.reset_index(drop=True) for k, v in dict(train=train, val=val, test=test).items()}


def build_transforms(img_size, aug):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    base = [T.Resize((img_size, img_size))]
    if aug == "none":
        train = base
    elif aug == "notebook":
        # Faithful to Keras ImageDataGenerator(rotation_range=0.2, shear_range=0.2, zoom_range=0.2):
        # Keras rotation/shear are in DEGREES -> 0.2 deg is practically no augmentation.
        train = base + [T.RandomAffine(degrees=0.2, shear=0.2, scale=(0.8, 1.2))]
    elif aug == "strong":
        train = [T.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
                 T.RandomHorizontalFlip(),
                 T.RandomAffine(degrees=15, translate=(0.05, 0.05)),
                 T.ColorJitter(brightness=0.4, contrast=0.4),
                 T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.3)]
    else:
        raise ValueError(aug)
    return T.Compose(train + norm), T.Compose(base + norm)


class EyeDataset(Dataset):
    def __init__(self, df, transform, cache_file=None):
        self.paths = df.path.tolist()
        self.labels = df.label.astype(int).tolist()
        self.tf = transform
        self.cache_file = cache_file if (cache_file and "cidx" in df) else None
        self.cidx = df.cidx.tolist() if self.cache_file else None
        self._arr = None  # opened lazily so each DataLoader worker gets its own memmap

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # NIR / grayscale images -> replicate to 3 channels so ImageNet backbones can be used
        if self.cache_file:
            if self._arr is None:
                self._arr = np.load(self.cache_file, mmap_mode="r")
            img = Image.fromarray(np.array(self._arr[self.cidx[i]])).convert("RGB")
        else:
            img = Image.open(self.paths[i]).convert("L").convert("RGB")
        return self.tf(img), torch.tensor(self.labels[i])


def describe(df, name):
    n = len(df)
    n_open = int(df.label.sum())
    subj = df.subject.nunique() if "subject" in df else "-"
    return f"{name:>6}: n={n:6d} open={n_open} closed={n - n_open} subjects={subj}"
