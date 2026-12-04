import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)


def ece(p_open, y, n_bins=15):
    p_open, y = np.asarray(p_open), np.asarray(y)
    pred = (p_open >= 0.5).astype(int)
    conf = np.where(pred == 1, p_open, 1 - p_open)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def compute_metrics(p_open, y):
    p_open, y = np.asarray(p_open), np.asarray(y).astype(int)
    pred = (p_open >= 0.5).astype(int)
    out = dict(
        n=int(len(y)),
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred) if len(set(y)) > 1 else float("nan"),
        f1_macro=f1_score(y, pred, average="macro", zero_division=0),
        # 'closed' is the safety-critical class for drowsiness -> report it separately
        recall_closed=recall_score(y, pred, pos_label=0, zero_division=0),
        precision_closed=precision_score(y, pred, pos_label=0, zero_division=0),
        recall_open=recall_score(y, pred, pos_label=1, zero_division=0),
        brier=brier_score_loss(y, p_open),
        ece=ece(p_open, y),
        confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    )
    try:
        out["auc"] = roc_auc_score(y, p_open)
    except ValueError:
        out["auc"] = float("nan")
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def subgroup_metrics(df, cols):
    """df must contain columns: label, p_open, and the metadata cols."""
    res = {}
    for c in cols:
        if c not in df:
            continue
        res[c] = {}
        for v, g in df.groupby(c):
            m = compute_metrics(g.p_open.values, g.label.values)
            res[c][str(v)] = {k: m[k] for k in ("n", "accuracy", "f1_macro", "recall_closed", "ece")}
    return res


def fit_temperature(logits, labels, max_iter=200):
    """Temperature scaling (Guo et al., 2017) fitted on validation logits."""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())
