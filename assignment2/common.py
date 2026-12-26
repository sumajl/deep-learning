"""Helpers shared by the notebooks: seed, data loading, saved splits, metrics, plot style."""
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import train_test_split

from download_data import DATA, URL_CSV

SEED = 42
ROOT = Path(__file__).resolve().parent
MODELS, SPLITS, RESULTS, FIGURES = (ROOT / d for d in ("models", "splits", "results", "figures"))
for folder in (MODELS, SPLITS, RESULTS, FIGURES):
    folder.mkdir(exist_ok=True)
SPLIT_NAMES = ["train", "val", "test"]

# Colours: blue = legitimate / normal, orange = phishing / anomaly, aqua = third series.
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- data
def load_urls():
    """PhiUSIIL with columns url, domain, y. The file uses 1 = legitimate, so the label is inverted."""
    df = pd.read_csv(URL_CSV, usecols=["URL", "Domain", "label"], encoding="utf-8-sig")
    return pd.DataFrame({"url": df["URL"], "domain": df["Domain"], "y": 1 - df["label"]})


def normalise_url(url):
    """Lower-case, then remove the scheme, a leading www. and a trailing slash."""
    url = re.sub(r"^https?://", "", url.lower())
    url = re.sub(r"^www\.", "", url)
    return re.sub(r"/$", "", url)


def load_blocks():
    """All HDFS blocks with columns block, events ('E5 E22 ...'), y, joined on BlockId.

    Event_traces.csv also has its own Label column (Success/Fail). It is the answer, so it is not read."""
    traces = pd.read_csv(DATA / "hdfs" / "Event_traces.csv", usecols=["BlockId", "Features"])
    labels = pd.read_csv(DATA / "hdfs" / "anomaly_label.csv")
    df = traces.merge(labels, on="BlockId", validate="one_to_one")
    events = df["Features"].str.strip("[]").str.replace(",", " ", regex=False)
    return pd.DataFrame({"block": df["BlockId"], "events": events, "y": (df["Label"] == "Anomaly").astype(int)})


def sample_blocks(blocks, n=150_000):
    """Stratified random sample of n blocks (seed 42)."""
    sample, _ = train_test_split(blocks, train_size=n, stratify=blocks["y"], random_state=SEED)
    return sample.reset_index(drop=True)


def save_split(name, parts):
    """Store the split as one small code (0 train, 1 val, 2 test) per row, so every notebook uses the same one."""
    code = np.full(sum(len(p) for p in parts), 255, dtype=np.uint8)
    for k, index in enumerate(parts):
        code[index] = k
    assert (code != 255).all()
    np.savez_compressed(SPLITS / f"{name}_split.npz", code=code)


def load_split(name, df):
    """Return {'train': df, 'val': df, 'test': df} for a saved split."""
    code = np.load(SPLITS / f"{name}_split.npz")["code"]
    assert len(code) == len(df)
    return {s: df[code == k].reset_index(drop=True) for k, s in enumerate(SPLIT_NAMES)}


# ---------------------------------------------------------------- metrics
def best_f1_threshold(y, score):
    """Threshold with the maximum F1. Used on the validation split only."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y, score, threshold):
    """Metrics at a fixed threshold. alert = score >= threshold."""
    tn, fp, fn, tp = confusion_matrix(y, score >= threshold, labels=[0, 1]).ravel()
    rates = {"PR-AUC": average_precision_score(y, score), "F1": 2 * tp / max(2 * tp + fp + fn, 1),
             "Precision": tp / max(tp + fp, 1), "Recall": tp / max(tp + fn, 1), "FPR": fp / max(fp + tn, 1)}
    return {k: float(v) for k, v in rates.items()} | {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


# ---------------------------------------------------------------- plots
def plot_learning_curves(history, title, filename):
    h = pd.DataFrame(history)
    best = h.loc[h["val_pr_auc"].idxmax(), "epoch"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    ax[0].plot(h.epoch, h.train_loss, color=BLUE, marker="o", label="train")
    ax[0].plot(h.epoch, h.val_loss, color=ORANGE, marker="o", label="validation")
    ax[0].set(title=f"{title}: weighted BCE loss", xlabel="epoch", ylabel="loss")
    ax[0].legend()
    ax[1].plot(h.epoch, h.val_pr_auc, color=BLUE, marker="o")
    ax[1].axvline(best, color=GREY, linestyle=":", linewidth=1)
    ax[1].annotate(f"best epoch {best}", (best, h.val_pr_auc.min()), textcoords="offset points",
                   xytext=(-4, 2), ha="right", color=GREY)
    ax[1].set(title=f"{title}: validation PR-AUC", xlabel="epoch", ylabel="PR-AUC")
    ax[1].ticklabel_format(useOffset=False)
    fig.tight_layout()
    fig.savefig(FIGURES / filename)
    plt.show()


def plot_confusion(result, names, title, filename):
    cm = np.array([[result["TN"], result["FP"]], [result["FN"], result["TP"]]])
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]:.2%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "#191919")
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIGURES / filename)
    plt.show()


# ---------------------------------------------------------------- explanation of a single URL
@torch.no_grad()
def explain_url(model, ckpt, url, top=4):
    """Which 5-character windows push this URL towards phishing (+) or legitimate (-)?

    After global max pooling the logit is exactly bias + sum(weight_f * strongest_match_f), so each
    filter's share can be read off and assigned to the window where that filter matched best."""
    ids = [ckpt["vocab"].get(c, 1) for c in url[: ckpt["max_len"]]]
    x = torch.tensor([ids + [0] * (ckpt["max_len"] - len(ids))])
    activation = torch.relu(model.conv(model.embedding(x).transpose(1, 2)))[0]
    strongest, position = activation.max(dim=1)
    share = model.out.weight[0] * strongest
    padded = url[: ckpt["max_len"]].ljust(ckpt["max_len"], "_")  # "_" at the end marks padding
    windows = pd.Series(share.numpy()).groupby([padded[p: p + 5] for p in position.tolist()]).sum().sort_values()

    def tidy(part):
        return {w: round(float(v), 2) for w, v in part.items()}

    return {"legitimate": tidy(windows[windows < 0].head(top)), "phishing": tidy(windows[windows > 0].tail(top)[::-1]),
            "logit": float(share.sum() + model.out.bias)}
