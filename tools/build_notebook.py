"""Generate Assignment1_DLC.ipynb from the cell sources below (run: python tools/build_notebook.py)."""
from pathlib import Path

import nbformat as nbf

cells = []


def md(src: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src: str) -> None:
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


md(r"""
# DLC Assignment 1 — Leakage-Free Intrusion Detection on CIC-IDS2017

**Course:** DLC — Deep Learning in Cybersecurity, Astana IT University (2026–2027)
**Team:** Li Danil, Adi Akhat — group CS-2411
**Task:** binary flow classification (BENIGN vs. ATTACK) with a leakage-free split, classical baselines, a residual PyTorch MLP, multi-seed benchmarking, a regime-shift stress test and error analysis.

| Part | Content | Section |
|---|---|---|
| A (7 pts) | EDA, leakage audit, session-aware 70/15/15 split, train-only preprocessing | §A1–A6 |
| B (5 pts) | Logistic Regression and HistGradientBoosting tuned on Validation, timed | §B1–B3 |
| C (7 pts) | Residual MLP, AdamW, class-weighted / focal loss, early stopping, threshold calibration | §C1–C4 |
| D (6 pts) | 3-seed table, regime shift (unseen DDoS day + timing perturbation), error analysis | §D1–D5 |

**Data.** CIC-IDS2017 *GeneratedLabelledFlows* (CICFlowMeter output with Flow ID, IPs, ports and timestamps), Canadian Institute for Cybersecurity, UNB — Sharafaldin, Lashkari & Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018. The official UNB download needs a registration form, so the parquet conversion of the same CSVs published at `huggingface.co/datasets/bvsam/cic-ids-2017` (folder `traffic_labels/`) was used offline. No network scanning, no private data.

**Compute constraints.** AMD Ryzen 5 5500U (6 cores / 12 threads), 7.3 GB RAM (≈2.5 GB free in practice), no GPU, Windows 11, Python 3.13, PyTorch 2.15 (CPU). The **full** dataset is used: features are held as float32 (duplicates are detected on exactly this model-input precision), so no row subsampling is needed for the final models. Only hyper-parameter *search* uses a fixed-seed 300k-row stratified subsample of Train (documented in §B1).

**Running on Google Colab.** Open via the badge in the README, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. The next cell clones the repository, installs the missing packages and downloads the 8 CIC-IDS2017 parquet files (≈ 291 MB); locally it does nothing. The MLP trains on the GPU when one is present.
""")

code(r"""
# Google Colab setup (skipped when run locally): code + dependencies + CIC-IDS2017 parquet files.
import os, sys, subprocess, urllib.request
if "google.colab" in sys.modules:
    REPO = "/content/deep-learning"
    if not os.path.isdir(REPO):
        subprocess.run(["git", "clone", "-q", "https://github.com/sumajl/deep-learning.git", REPO], check=True)
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow", "seaborn"], check=True)
    from dlc.data import CAPTURES
    os.makedirs("data/raw", exist_ok=True)
    BASE = "https://huggingface.co/datasets/bvsam/cic-ids-2017/resolve/main/traffic_labels/"
    for name in CAPTURES:
        f = f"data/raw/{name}.pcap_ISCX.csv.parquet"
        if not os.path.exists(f):
            print("downloading", os.path.basename(f))
            urllib.request.urlretrieve(BASE + os.path.basename(f), f)
    import torch
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (Runtime > Change runtime type > T4 GPU)")
else:
    print("local run - Colab setup skipped")
""")

code(r"""
import gc, json, pickle, platform, time, warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from dlc import data as D, metrics as Mx, mlp as P, models as M

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 120)
sns.set_theme(style="whitegrid", context="notebook")
torch.set_num_threads(6)

ROOT = Path.cwd() if (Path.cwd() / "dlc").exists() else Path.cwd().parent
RAW, RES, FIG, CACHE = ROOT / "data/raw", ROOT / "results", ROOT / "results/figures", ROOT / "results/cache"
for p in (RES, FIG, CACHE):
    p.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 1024, 2026]
USE_CACHE = True  # re-use trained-model scores from results/cache when re-running the notebook


def cached(name, fn):
    f = CACHE / f"{name}.pkl"
    if USE_CACHE and f.exists():
        return pickle.loads(f.read_bytes())
    out = fn()
    f.write_bytes(pickle.dumps(out))
    return out


def savefig(name):
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


print(platform.platform(), "| Python", platform.python_version(), "| torch", torch.__version__,
      "| sklearn", sklearn.__version__, "| pandas", pd.__version__, "| numpy", np.__version__,
      "| threads", torch.get_num_threads())
""")

# ---------------------------------------------------------------- Part A
md(r"""
---
## Part A — Leakage-Free Data Engineering & Split Audit

### A1. Raw data: shape, class counts, padding rows
""")

code(r"""
t0 = time.perf_counter()
df, load_info = D.load_raw(RAW)
FEATS_ALL = D.feature_columns(df)
print(f"loaded in {time.perf_counter() - t0:.1f}s")
print("dataset shape after removing padding rows (rows x columns):", df.shape)
print("candidate numeric flow features:", len(FEATS_ALL))
print("identifier columns profiled and dropped at load: Source/Destination IP, Source/Destination Port")
pd.DataFrame(load_info).T
""")

code(r"""
cls = df.groupby(["attack", "capture"], observed=True).size().unstack(fill_value=0)
cls["TOTAL"] = cls.sum(axis=1)
cls = cls.sort_values("TOTAL", ascending=False)
cls.loc["ALL"] = cls.sum()
print("Binary: BENIGN", int((df.y == 0).sum()), "| ATTACK", int(df.y.sum()), f"({df.y.mean():.2%})")
cls
""")

md(r"""
The *Thursday-Morning-WebAttacks* file contains **288,602 completely empty padding rows** (an artefact of the original CSV export); they are removed before anything else. The data are strongly imbalanced: BENIGN ≈ 80%, and three attack types have fewer than 100 flows (Infiltration 36, SQL Injection 21, Heartbleed 11).

### A2. Data-quality audit: NaN, ±Inf, negatives, constant columns, duplicates
""")

code(r"""
audit = D.audit_table(df, FEATS_ALL)
print("cells with NaN:", int(audit.nan.sum()), "| +Inf:", int(audit.pos_inf.sum()), "| -Inf:", int(audit.neg_inf.sum()))
display(audit[(audit[["nan", "pos_inf", "neg_inf", "negative"]].sum(axis=1) > 0)])
const_all = audit.index[audit.n_unique <= 1].tolist()
near_const_all = audit.index[(audit.top_value_share >= 0.999) & (audit.n_unique > 1)].tolist()
print("constant columns (1 unique value):", const_all)
print("near-constant columns (one value >= 99.9% of rows):", near_const_all)
print("row-for-row identical column pairs:", D.duplicate_columns(df, FEATS_ALL))
""")

code(r"""
key = df["vec_hash"]
dup_feat = int(key.duplicated().sum())
dup_feat_label = int(pd.DataFrame({"k": key, "l": df["Label"].cat.codes}).duplicated().sum())
print(f"duplicate feature vectors (any label): {dup_feat:,}  ({dup_feat / len(df):.1%} of rows)")
print(f"duplicate (feature vector + label) rows: {dup_feat_label:,}")
df, dedup_info = D.deduplicate(df, FEATS_ALL)
del key; gc.collect()
print("dedup:", dedup_info)
""")

md(r"""
**Findings & actions**

* `Flow Bytes/s` has NaN (0-duration flows, 0/0) and both rate columns have **+Inf** (bytes or packets divided by a 0 µs duration). They are converted to NaN and median-imputed with the **Train** median inside the preprocessor (§A5) — never with global statistics.
* **Negative values** in `Flow Duration`, IAT minima, header lengths and `Init_Win_bytes_*` (−1 = "not observed") are CICFlowMeter artefacts; a sign-preserving `log1p` keeps them representable.
* **8 constant columns** (all bulk-rate fields and `Bwd PSH/URG Flags`) carry no information; 4 near-constant flag columns are kept (they are rare but informative TCP flags).
* **Duplicates.** About a fifth of all flows are exact feature-vector duplicates (e.g. PortScan probes are one-packet flows with identical statistics). Left in place, the *same vector* would appear in Train and Test and inflate every metric. Duplicates are detected on the float32 vectors the models actually receive. We keep only the chronologically first copy. **A few hundred vectors carry contradictory labels** (identical features labelled BENIGN in one row and ATTACK in another); they are irreducible label noise and are removed entirely.

### A3. Session reconstruction and leakage-free 70/15/15 split

Random row shuffling would scatter consecutive flows of the *same* attack burst (and of the same TCP session, which CICFlowMeter cuts into several records at its 120 s timeout) across Train and Test. We therefore split by **groups**:

1. **Session key** = capture file + `Flow ID` (5-tuple); a new session starts whenever the same 5-tuple is idle for more than 120 s.
2. **Group key** = capture file + the 5-minute window in which the session **starts**. Every row of a session inherits that window, so a session can never straddle two splits.
3. **The Friday-afternoon DDoS capture is held out entirely** as the regime-shift slice (§D2): DDoS (LOIC) is an attack family that never appears in Train/Val/Test.
4. Whole groups are assigned to Train/Val/Test with a seeded greedy pass per stratum (the group's dominant attack type) towards 70/15/15 rows. Among 300 seeds, the one with the best *label-only* score is kept: no attack type that occurs in ≥ 3 groups may be missing from a split, and per-type shares should be close to 70/15/15. No model output is involved, so this choice cannot leak test performance.
""")

code(r"""
df = D.add_sessions(df)
df = D.add_groups(df)
in_dist = df["capture"] != D.SHIFT_CAPTURE
split, split_seed, split_search = D.choose_split(df[in_dist])
df["split"] = "shift"
df.loc[split.index, "split"] = split.values
df["split"] = pd.Categorical(df["split"], ["train", "val", "test", "shift"])
print("chosen group-assignment seed:", split_seed)
display(split_search.sort_values("score").head(5))
sizes = df["split"].value_counts().reindex(["train", "val", "test", "shift"])
print(pd.DataFrame({"rows": sizes, "share of in-distribution": (sizes / sizes.iloc[:3].sum()).round(4)}))
print("groups per split:", df.groupby("split", observed=True)["group"].nunique().to_dict())
""")

code(r"""
# ---- proof of zero overlap ----
def overlap(col):
    s = df[df.split != "shift"].groupby(col, observed=True)["split"].nunique()
    return int((s > 1).sum())

h = pd.Series(pd.util.hash_pandas_object(df[FEATS_ALL], index=False).to_numpy(), index=df.index)
ov = {
    "5-min groups present in >1 split": overlap("group"),
    "sessions (capture+FlowID+120s timeout) present in >1 split": overlap("session"),
    "identical feature vectors present in >1 split (incl. shift)": int(df.groupby(h)["split"].nunique().gt(1).sum()),
}
del h
print(json.dumps(ov, indent=2))
raw_fid = df[df.split != "shift"].groupby("Flow ID", observed=True)["split"].nunique()
print(f"(informational) raw 5-tuples re-used in different splits: {int((raw_fid > 1).sum()):,} — periodic NTP/NetBIOS/DNS "
      "conversations re-opened hours apart; by the 120 s rule they are *different* sessions in separate time windows.")
assert all(v == 0 for v in ov.values())
""")

code(r"""
dist = pd.crosstab(df["attack"], df["split"])
share = (dist / dist.sum()).mul(100).round(3)
tab = dist.astype(str) + "  (" + share.astype(str) + "%)"
display(tab.loc[dist["train"].add(dist["shift"]).sort_values(ascending=False).index])
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
dist.drop(index="BENIGN").drop(columns="shift").replace(0, np.nan).plot.barh(ax=ax[0], logx=True, width=0.8)
ax[0].set_title("Attack flows per split (log scale)"); ax[0].set_xlabel("flows")
(df.groupby("split", observed=True)["y"].mean() * 100).plot.bar(ax=ax[1], color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
ax[1].set_title("Attack prevalence per split (%)"); ax[1].set_ylabel("% ATTACK")
plt.tight_layout(); savefig("A3_split_distribution")
""")

md(r"""
**Distribution shift between splits.** Because whole 5-minute windows move together, rare attack types cannot be divided exactly 70/15/15. *DoS GoldenEye* spans only two windows (Train + Val, absent from Test). *Heartbleed* and *SQL Injection* sit in a single window each (Train only). *Infiltration* is split into a handful of flows per split. Attack prevalence differs between splits (DoS Hulk is concentrated in a few very large windows that mostly fall into Train). This is the honest price of a leak-free split. It is exactly why we report the threshold-free PR-AUC together with per-attack recall and FPR. The DDoS shift slice contains a never-seen attack family at a much higher prevalence.

### A4. Feature leakage audit (computed on **Train only**)
""")

code(r"""
tr = df[df.split == "train"]
ID_DROP = {
    "Flow ID": "5-tuple identifier — memorises hosts/sockets",
    "Source IP": "attacker/victim host identity (one attacker IP per scenario)",
    "Destination IP": "victim host identity",
    "Source Port": "ephemeral port — random, or tool-specific",
    "Destination Port": "service identity (80/21/22) — tells *which scenario*, not behaviour",
    "Timestamp": "capture ordering — attacks run in known, scheduled time slots",
}
const_tr = [c for c in FEATS_ALL if tr[c].nunique() <= 1]
dups = {b: f"identical to '{a}'" for a, b in D.duplicate_columns(tr, FEATS_ALL) if b not in const_tr}

# univariate separability on a fixed 300k Train subsample
rs = np.random.default_rng(0)
sub = tr.iloc[rs.choice(len(tr), 300_000, replace=False)]
uni = {}
for c in FEATS_ALL:
    if c in const_tr:
        continue
    v = sub[c].to_numpy(np.float64); v[~np.isfinite(v)] = np.nanmedian(v[np.isfinite(v)])
    a = roc_auc_score(sub.y, v); uni[c] = max(a, 1 - a)
uni = pd.Series(uni).sort_values(ascending=False)
print("Top univariate ROC-AUC on Train (max(AUC, 1-AUC) of the raw feature):")
display(uni.head(12).to_frame("univariate AUC"))
""")

code(r"""
# Initial TCP window sizes behave like an OS/tool fingerprint of the attacking hosts
for c in ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]:
    top = tr.groupby("attack", observed=True)[c].agg(
        lambda s: f"{s.value_counts(normalize=True).index[0]:.0f} ({s.value_counts(normalize=True).iloc[0]:.0%})")
    print(f"\nmost frequent {c} value per class (share of the class):"); print(top.to_string())

# Ablation: how much can a tree model lean on these two fields? (Train subsample -> Val)
va_ = df[df.split == "val"]
def quick_ap(cols):
    m = M.make_hgb(0.15, 12, 20).set_params(max_iter=150)
    X1 = sub[cols].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    X2 = va_[cols].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    m.fit(X1, sub.y)
    return average_precision_score(va_.y, m.predict_proba(X2)[:, 1])
base_cols = [c for c in FEATS_ALL if c not in const_tr and c not in dups]
abl = pd.Series({"all non-constant features": quick_ap(base_cols),
                 "without Init_Win_*": quick_ap([c for c in base_cols if not c.startswith("Init_Win")]),
                 "ONLY the 2 Init_Win_* fields": quick_ap(["Init_Win_bytes_forward", "Init_Win_bytes_backward"])})
abl.to_frame("Val PR-AUC (HGB, 300k Train subsample)")
""")

code(r"""
LEAK_DROP = {
    "Init_Win_bytes_forward": "TCP initial window = OS/tool fingerprint of the attacking machine (-1 sentinel when unseen); 2 fields alone reach a high Val PR-AUC -> host shortcut, not attack behaviour",
    "Init_Win_bytes_backward": "same fingerprint on the victim/server side; changes whenever hosts or OS change",
}
decisions = []
for c in ID_DROP:
    decisions.append((c, "DROP", "identifier", ID_DROP[c]))
for c in FEATS_ALL:
    if c in const_tr:
        decisions.append((c, "DROP", "constant on Train", "zero variance - no information"))
    elif c in dups:
        decisions.append((c, "DROP", "duplicate column", dups[c]))
    elif c in LEAK_DROP:
        decisions.append((c, "DROP", "leakage-prone", LEAK_DROP[c]))
    else:
        note = "behavioural flow statistic"
        if uni.get(c, 0) > 0.95:
            note += f"; strong univariate signal (AUC {uni[c]:.3f}) but describes traffic shape - kept, stress-tested in D2"
        decisions.append((c, "KEEP", "flow feature", note))
decisions = pd.DataFrame(decisions, columns=["feature", "decision", "category", "justification"])
FEATS = decisions.query("decision == 'KEEP'").feature.tolist()
decisions.to_csv(RES / "feature_decisions.csv", index=False)
print(decisions.decision.value_counts().to_dict(), "| model input features:", len(FEATS))
with pd.option_context("display.max_colwidth", 160):
    display(decisions)
""")

md(r"""
**Leakage reasoning.**
* *Identifiers* (`Flow ID`, IPs, ports, `Timestamp`) are dropped. In CIC-IDS2017 each attack is launched from one known attacker host against one victim in a scheduled time slot, so these fields identify *the scenario*, not malicious behaviour.
* *`Init_Win_bytes_*`* is a well-known CIC-IDS2017 shortcut: each attack tool/OS opens connections with a fixed initial TCP window. The ablation above shows how much signal these two fields carry *on their own*. They would not survive a change of attacker machine, so they are dropped.
* *Flow Duration / packet counters / IATs* correlate with specific bursts (e.g. DoS Hulk flows are short and fast). This is the genuine behavioural signal an IDS must use, so we keep these features. Whether the models over-fit to burst-specific timing is tested by the **timing-perturbation stress test** and the **unseen DDoS day** (§D2).
* *Protocol* is kept (TCP/UDP/other): generic, not host-specific.
* Duplicate columns are dropped to avoid redundant inputs: `Fwd Header Length.1`, `Subflow Fwd/Bwd Packets`, `Avg Fwd/Bwd Segment Size` (= the packet-length means), and two copies caused by a CICFlowMeter bug (`SYN Flag Count` = `Fwd PSH Flags`, `CWE Flag Count` = `Fwd URG Flags`).
* Result: **61 model input features** (from 78 numeric columns).

### A5. Train-only preprocessing
`TrainOnlyPreprocessor` (`dlc/data.py`) applies these steps in order:
1. ±Inf → NaN → **median of Train**.
2. Sign-preserving `log1p` (flow statistics span ten orders of magnitude).
3. **`RobustScaler` fitted on Train** (median/IQR, insensitive to attack bursts).
4. Clip to ±50 IQR.

It is fitted once on Train and only `transform`ed on Val/Test/Shift. The same matrices feed every model.
""")

code(r"""
del tr, sub, va_; gc.collect()
pre = D.TrainOnlyPreprocessor(FEATS).fit(df[df.split == "train"])
X, Y, A, RAW_ROWS = {}, {}, {}, {}
for s in ["train", "val", "test", "shift"]:
    part = df[df.split == s]
    X[s] = pre.transform(part)
    Y[s] = part["y"].to_numpy(np.int8)
    A[s] = part["attack"].astype(str).reset_index(drop=True)
    if s != "train":
        RAW_ROWS[s] = part[FEATS + ["capture"]].reset_index(drop=True)  # raw values for perturbation & error analysis
    del part
print({s: X[s].shape for s in X})
print("imputation medians learnt on Train (first 5):", dict(zip(FEATS[:5], pre.medians_[:5].round(2))))
display(pd.DataFrame({s: [X[s].mean(), X[s].std(), bool(np.isfinite(X[s]).all()), Y[s].mean()] for s in X},
                     index=["mean", "std", "all finite", "attack share"]))
del df; gc.collect()
""")

md(r"""
Train is centred near 0 by construction. Val/Test/Shift are *not* re-centred (they use Train statistics), so their slightly different means are the real distribution shift, not a leak.

### A6. Feature geometry after preprocessing
""")

code(r"""
rs = np.random.default_rng(1)
idx = rs.choice(len(X["train"]), 40_000, replace=False)
pca = PCA(2, random_state=0).fit(X["train"][idx])
Z = pca.transform(X["train"][idx]); lab = A["train"].iloc[idx].values
fig, ax = plt.subplots(figsize=(9, 6))
for name in pd.Series(lab).value_counts().index:
    m = lab == name
    ax.scatter(Z[m, 0], Z[m, 1], s=4 if name == "BENIGN" else 9, alpha=0.25 if name == "BENIGN" else 0.7, label=f"{name} ({m.sum()})")
ax.set_title(f"PCA of preprocessed Train flows (40k sample, {pca.explained_variance_ratio_.sum():.0%} variance)")
ax.legend(markerscale=3, fontsize=8, ncol=2); savefig("A6_pca_train")
""")

# ---------------------------------------------------------------- Part B
md(r"""
---
## Part B — Classical Baselines & Hyper-parameter Tuning

### B1. Tuning protocol
Grid search fits on a **fixed-seed, attack-type-stratified 300k-row subsample of Train** (≈ 20% of Train; keeps the 7.3 GB laptop responsive) and scores **PR-AUC on the full Validation split**. The winning configuration is then **refit on the full Train split** and timed. Test is never touched during tuning.
""")

code(r"""
strat = A["train"].where(A["train"].map(A["train"].value_counts()) > 1, "rare")
tune_idx, _ = train_test_split(np.arange(len(Y["train"])), train_size=300_000, stratify=strat, random_state=0)
Xtune, ytune = X["train"][tune_idx], Y["train"][tune_idx]
print("tuning subsample:", Xtune.shape, f"attack share {ytune.mean():.3%} (full Train {Y['train'].mean():.3%})")

lr_grid = cached("lr_grid", lambda: M.tune(M.make_lr, M.LR_GRID, Xtune, ytune, X["val"], Y["val"]))
display(lr_grid)
hgb_grid = cached("hgb_grid", lambda: M.tune(M.make_hgb, M.HGB_GRID, Xtune, ytune, X["val"], Y["val"]))
display(hgb_grid)
BEST_LR = {"C": float(lr_grid.iloc[0]["C"])}
BEST_HGB = {"learning_rate": float(hgb_grid.iloc[0]["learning_rate"]), "max_depth": int(hgb_grid.iloc[0]["max_depth"]),
            "min_samples_leaf": int(hgb_grid.iloc[0]["min_samples_leaf"])}
print("selected LR:", BEST_LR, "| selected HGB:", BEST_HGB)
""")

md(r"""
### B2. Final fits on full Train, Validation-locked thresholds, timing
* **Logistic Regression**: L2, `class_weight='balanced'`, lbfgs. The problem is convex and the solver deterministic, so it is fitted once; its seed std is 0 by construction.
* **HistGradientBoosting**: `class_weight='balanced'`, 300 iterations, ≤ 63 leaves, `l2_regularization=1`, `max_features=0.8`. Column subsampling makes seeds 42/1024/2026 produce genuinely different ensembles.
* **Operating threshold** (all models): the cut-off with the best Validation F1 subject to **Validation FPR ≤ 1%** (alarm budget). It is then locked for Test and Shift.
* **Latency**: median of 3 full scoring passes over the Test split (≈ 285k flows), in ms per 1,000 flows. Same machine, 6 threads, batch scoring.
""")

code(r"""
def run_sklearn(kind, seed):
    def fit():
        model = M.make_lr(**BEST_LR, seed=seed) if kind == "LR" else M.make_hgb(**BEST_HGB, seed=seed)
        model, train_s = M.timed_fit(model, X["train"], Y["train"])
        proba = lambda Z: model.predict_proba(Z)[:, 1]
        return {"train_s": train_s, "lat_ms_1k": M.latency_ms_per_1k(proba, X["test"]), "params": np.nan,
                "model": model, "scores": {s: proba(X[s]) for s in ["val", "test", "shift"]}}
    return cached(f"{kind}_{seed}", fit)

RUNS = {"LR": {SEEDS[0]: run_sklearn("LR", SEEDS[0])}, "HGB": {s: run_sklearn("HGB", s) for s in SEEDS}}
for k, v in RUNS.items():
    for s, r in v.items():
        print(f"{k:3s} seed {s}: train {r['train_s']:.1f}s | {r['lat_ms_1k']:.3f} ms/1k flows | "
              f"Val PR-AUC {average_precision_score(Y['val'], r['scores']['val']):.4f}")
""")

md(r"""
### B3. Baseline discussion
Logistic Regression is limited to a single hyperplane in the log-scaled feature space. Attack families lie on *different sides* of BENIGN: slow DoS produces long, almost idle flows, while brute force and scans produce short, tiny ones. A single hyperplane cannot isolate both, hence LR's much lower PR-AUC. The boosted trees carve axis-aligned boxes and capture these multi-modal attack regions. Full Test metrics are in the §D1 table.

LR's best `C` sits at the large end of the grid, but Validation PR-AUC has plateaued (≈ +0.002 per decade of `C`). Weaker regularisation no longer helps: the limit is the linear model class, not the penalty. HGB prefers shallow trees (depth 6) with large leaves (200 samples), i.e. strong regularisation. Deeper trees over-fit the burst-specific structure of Train windows.

---
## Part C — PyTorch MLP Design, Imbalance Handling & Calibration

### C1. Architecture
""")

code(r"""
print(P.FlowMLP(len(FEATS)))
print("trainable parameters:", P.count_params(P.FlowMLP(len(FEATS))))
""")

md(r"""
`FlowMLP` has four hidden layers:
1. **Linear stem** (63→256) + BatchNorm + GELU.
2. **Two pre-norm residual blocks**: BatchNorm → GELU → Linear → Dropout, plus the identity path.
3. **Bottleneck**: BatchNorm → 256→64 → GELU → Dropout.
4. **Logit**.

**Justified architectural choices**
* **Residual connections.** The identity path preserves the decision directions already found by the stem, and each block only learns a correction. This stabilises optimisation of a deeper stack on heavy-tailed tabular inputs.
* **Bottleneck (256→64).** The flow statistics are highly collinear (packet-length mean/max/std/variance, forward/backward counters). Compressing to 64 units before the logit acts as a learned de-correlation and regulariser.
* **BatchNorm + Dropout 0.2 + AdamW weight decay**: three complementary regularisers.
* **Cosine-annealed learning rate** (decays to 1% of the initial value): large steps early, fine convergence at the end, with no manual schedule.
* **Gradient clipping (norm 5)** guards against rare extreme logits from outlier flows.

### C2. Imbalance-aware loss and hyper-parameter search
Every candidate is trained on the same 300k Train subsample for ≤ 8 epochs with early stopping and scored on Validation PR-AUC:
* `wbce`: `BCEWithLogitsLoss(pos_weight = #benign / #attack)` computed on the training data.
* `focal`: binary focal loss (α = 0.75, γ = 2), which down-weights the easy, abundant flows.
* AdamW `lr ∈ {1e-3, 3e-3}` × `weight_decay ∈ {1e-4, 1e-2}`.
""")

code(r"""
def mlp_grid():
    rows = []
    for loss in ["wbce", "focal"]:
        for lr in [1e-3, 3e-3]:
            for wd in [1e-4, 1e-2]:
                model, hist, sec = P.train_mlp(Xtune, ytune, X["val"], Y["val"], seed=42, lr=lr, weight_decay=wd,
                                               loss=loss, max_epochs=8, patience=3, batch=2048)
                rows.append({"loss": loss, "lr": lr, "weight_decay": wd,
                             "val_pr_auc": max(h["val_pr_auc"] for h in hist), "epochs": len(hist), "train_s": sec})
    return pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False).reset_index(drop=True)

mlp_grid_df = cached("mlp_grid", mlp_grid)
display(mlp_grid_df)
BEST_MLP = {"loss": str(mlp_grid_df.iloc[0]["loss"]), "lr": float(mlp_grid_df.iloc[0]["lr"]),
            "weight_decay": float(mlp_grid_df.iloc[0]["weight_decay"])}
print("selected MLP config:", BEST_MLP)
""")

md(r"""
### C3. Full training with early stopping (Validation PR-AUC, checkpoint restoration) and learning curves
Each seed trains on the **full** Train split for at most 25 epochs (batch 4096). After every epoch the model is scored on Validation. The best-PR-AUC weights are kept and restored once Validation PR-AUC has not improved for 5 epochs.
""")

code(r"""
def run_mlp(seed):
    def fit():
        model, hist, train_s = P.train_mlp(X["train"], Y["train"], X["val"], Y["val"], seed=seed, max_epochs=25,
                                           patience=5, batch=4096, **BEST_MLP)
        proba = lambda Z: P.predict_proba(model, Z)
        return {"train_s": train_s, "lat_ms_1k": M.latency_ms_per_1k(proba, X["test"]),
                "params": P.count_params(model), "history": hist, "state": model.state_dict(),
                "scores": {s: proba(X[s]) for s in ["val", "test", "shift"]}}
    return cached(f"MLP_{seed}", fit)

RUNS["MLP"] = {}
for s in SEEDS:
    RUNS["MLP"][s] = run_mlp(s)
    hh = RUNS["MLP"][s]["history"]
    print(f"MLP seed {s}: {len(hh)} epochs, best epoch {hh[0]['best_epoch']}, "
          f"best Val PR-AUC {max(x['val_pr_auc'] for x in hh):.4f}, train {RUNS['MLP'][s]['train_s']:.0f}s")
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
for s in SEEDS:
    hh = pd.DataFrame(RUNS["MLP"][s]["history"])
    l, = ax[0].plot(hh.epoch, hh.train_loss, label=f"train s{s}")
    ax[0].plot(hh.epoch, hh.val_loss, "--", c=l.get_color(), label=f"val s{s}")
    l, = ax[1].plot(hh.epoch, hh.val_pr_auc, marker="o", ms=3, label=f"seed {s}")
    ax[1].axvline(hh.best_epoch.iloc[0], ls=":", c=l.get_color())
    ax[2].plot(hh.epoch, hh.lr, label=f"seed {s}")
ax[0].set_title(f"{BEST_MLP['loss']} loss (solid = train, dashed = val)"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7)
ax[1].set_title("Validation PR-AUC (dotted = restored checkpoint)"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=8)
ax[2].set_title("Cosine-annealed learning rate"); ax[2].set_xlabel("epoch"); ax[2].set_yscale("log")
plt.tight_layout(); savefig("C3_learning_curves")
""")

md(r"""
### C4. Validation-calibrated operating threshold
We sweep every distinct cut-off on Validation and keep the one with the highest F1 whose **Validation FPR ≤ 1%**, an explicit alarm budget for a SOC. The threshold is then **locked** and reused unchanged on Test and on the shift slice. The 0.5 default is shown for comparison.
""")

code(r"""
THR, SWEEPS = {}, {}
for k, runs in RUNS.items():
    for s, r in runs.items():
        THR[(k, s)], SWEEPS[(k, s)] = Mx.pick_threshold(Y["val"], r["scores"]["val"])

fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
for i, k in enumerate(["LR", "HGB", "MLP"]):
    sw = SWEEPS[(k, SEEDS[0])]; t = THR[(k, SEEDS[0])]
    sw = sw.iloc[np.unique(np.linspace(0, len(sw) - 1, 4000).astype(int))]
    for col in ["recall", "precision", "fpr", "f1"]:
        ax[i].plot(sw.threshold, sw[col], label=col, lw=2 if col == "f1" else 1.2)
    ax[i].axvline(t, c="k", ls="--", label=f"locked thr = {t:.3f}"); ax[i].axvline(0.5, c="grey", ls=":", label="0.5")
    ax[i].axhline(Mx.FPR_BUDGET, c="r", ls=":", lw=0.8)
    ax[i].set_xlim(0, 1); ax[i].set_title(f"{k} (seed {SEEDS[0]}) - Validation sweep"); ax[i].set_xlabel("threshold"); ax[i].legend(fontsize=7)
plt.tight_layout(); savefig("C4_threshold_sweeps")

rows = []
for k in ["LR", "HGB", "MLP"]:
    sc = RUNS[k][SEEDS[0]]["scores"]["val"]
    for name, t in [("0.5 default", 0.5), ("Val-locked", THR[(k, SEEDS[0])])]:
        e = Mx.evaluate(Y["val"], sc, t)
        rows.append({"model": k, "threshold rule": name, "threshold": t, **{m: e[m] for m in ["precision", "recall", "f1_macro", "fpr"]}})
pd.DataFrame(rows).round(4)
""")

# ---------------------------------------------------------------- Part D
md(r"""
---
## Part D — Multi-Seed Benchmarking, Shift Stress-Test & Error Analysis

### D1. Held-out Test results (mean ± std over seeds 42, 1024, 2026)
""")

code(r"""
METRICS = ["pr_auc", "roc_auc", "precision", "recall", "f1_macro", "f1_weighted", "fpr"]
per_seed = []
for k, runs in RUNS.items():
    for s, r in runs.items():
        for split_name in ["test", "shift"]:
            e = Mx.evaluate(Y[split_name], r["scores"][split_name], THR[(k, s)])
            per_seed.append({"model": k, "seed": s, "split": split_name, "threshold": THR[(k, s)], **e,
                             "train_s": r["train_s"], "lat_ms_1k": r["lat_ms_1k"], "params": r["params"]})
per_seed = pd.DataFrame(per_seed)
per_seed.to_csv(RES / "per_seed_metrics.csv", index=False)

def summary(split_name):
    d = per_seed[per_seed.split == split_name]
    g = d.groupby("model", sort=False)
    mean, std = g[METRICS + ["train_s", "lat_ms_1k"]].mean(), g[METRICS + ["train_s", "lat_ms_1k"]].std(ddof=0).fillna(0)
    out = mean[METRICS].map(lambda v: f"{v:.4f}") + " ± " + std[METRICS].map(lambda v: f"{v:.4f}")
    for c in ["train_s", "lat_ms_1k"]:
        out[c] = mean[c].map(lambda v: f"{v:.2f}") + " ± " + std[c].map(lambda v: f"{v:.2f}")
    out["trainable params"] = g["params"].first().map(lambda v: "—" if np.isnan(v) else f"{int(v):,}")
    out["seeds"] = g["seed"].nunique()
    return out

test_table = summary("test")
test_table.to_csv(RES / "test_summary.csv")
test_table
""")

md(r"""
*PR-AUC (primary) and ROC-AUC are threshold-free. Precision / Recall / F1 / FPR use each run's Validation-locked threshold. LR is deterministic, so a single fit is reported (std 0 by construction). HGB has no gradient-trained parameters; its capacity is 300 trees × ≤ 63 leaves.*
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
COL = {"LR": "#4C72B0", "HGB": "#55A868", "MLP": "#C44E52"}
for k in ["LR", "HGB", "MLP"]:
    for s in RUNS[k]:
        p, r, _ = precision_recall_curve(Y["test"], RUNS[k][s]["scores"]["test"])
        ax[0].plot(r, p, c=COL[k], alpha=0.8, lw=1.2, label=k if s == SEEDS[0] else None)
        e = Mx.evaluate(Y["test"], RUNS[k][s]["scores"]["test"], THR[(k, s)])
        ax[0].scatter(e["recall"], e["precision"], color=COL[k], s=30, edgecolor="k", zorder=5)
ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision"); ax[0].set_title("Test PR curves, all seeds (dots = locked thresholds)"); ax[0].legend()
d = per_seed[per_seed.split == "test"]
sns.barplot(data=d, x="model", y="pr_auc", hue="model", palette=COL, errorbar="sd", ax=ax[1], legend=False)
ax[1].set_ylim(max(0, d.pr_auc.min() - 0.1), 1); ax[1].set_title("Test PR-AUC (mean ± sd over seeds)")
plt.tight_layout(); savefig("D1_test_pr_curves")
""")

md(r"""
### D2. Distribution / regime-shift stress test

**(a) Unseen attack day.** The Friday-afternoon DDoS capture (LOIC HTTP flood plus its benign background) was excluded from Train/Val/Test, so DDoS never occurs in training. The closest family the models have seen is the Wednesday DoS tools. Thresholds stay locked from Validation.
""")

code(r"""
shift_table = summary("shift")
shift_table.to_csv(RES / "shift_summary.csv")
display(shift_table[["pr_auc", "roc_auc", "precision", "recall", "f1_macro", "fpr"]])
deg = per_seed.pivot_table(index="model", columns="split", values=["pr_auc", "recall", "fpr"], aggfunc="mean")
deg.columns = [f"{m}_{s}" for m, s in deg.columns]
deg["delta PR-AUC (shift - test)"] = deg.pr_auc_shift - deg.pr_auc_test
deg["delta recall (shift - test)"] = deg.recall_shift - deg.recall_test
deg.round(4)
""")

md(r"""
**(b) Timing-regime perturbation.** Network conditions change (congestion, faster links, a different capture host). We rescale every **time-based** feature in the *raw* Test flows by a factor *s* (durations, IATs, active/idle times × *s*; per-second rates ÷ *s*), push the flows through the **unchanged** Train-fitted preprocessor and re-score them with the locked models. *s* = 1 is the original Test set.
""")

code(r"""
TIME_COLS = [c for c in FEATS if ("IAT" in c or "Duration" in c or c.startswith("Active") or c.startswith("Idle"))]
RATE_COLS = [c for c in FEATS if c.endswith("/s")]
print("time features x s:", len(TIME_COLS), "| rate features / s:", RATE_COLS)
mlp_models = {}
for s in SEEDS:
    m = P.FlowMLP(len(FEATS)); m.load_state_dict(RUNS["MLP"][s]["state"]); m.eval(); mlp_models[s] = m

def score(k, s, Xp):
    return P.predict_proba(mlp_models[s], Xp) if k == "MLP" else RUNS[k][s]["model"].predict_proba(Xp)[:, 1]

pert = []
for factor in [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0]:
    R = RAW_ROWS["test"].copy()
    R[TIME_COLS] = R[TIME_COLS] * factor
    R[RATE_COLS] = R[RATE_COLS] / factor
    Xp = pre.transform(R)
    for k in ["LR", "HGB", "MLP"]:
        for s in RUNS[k]:
            pert.append({"factor": factor, "model": k, "seed": s, **Mx.evaluate(Y["test"], score(k, s, Xp), THR[(k, s)])})
    del R, Xp
pert = pd.DataFrame(pert)
pert.to_csv(RES / "perturbation.csv", index=False)
display(pert.groupby(["factor", "model"])[["pr_auc", "recall", "fpr"]].mean().unstack("model").round(4))
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for i, m in enumerate(["pr_auc", "recall", "fpr"]):
    sns.lineplot(data=pert, x="factor", y=m, hue="model", palette=COL, marker="o", errorbar="sd", ax=ax[i])
    ax[i].set_xscale("log"); ax[i].axvline(1, c="grey", ls=":"); ax[i].set_title(f"Test {m} vs timing scale factor")
plt.tight_layout(); savefig("D2_timing_perturbation")
""")

md(r"""
### D3. Confusion matrices and per-attack detection
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, k in enumerate(["LR", "HGB", "MLP"]):
    pred = (RUNS[k][SEEDS[0]]["scores"]["test"] >= THR[(k, SEEDS[0])]).astype(int)
    cm = confusion_matrix(Y["test"], pred)
    annot = np.array([[f"{v:,}\n({v / cm[r].sum():.2%})" for v in cm[r]] for r in range(2)])
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax[i],
                xticklabels=["BENIGN", "ATTACK"], yticklabels=["BENIGN", "ATTACK"])
    ax[i].set_title(f"{k} seed {SEEDS[0]} - Test"); ax[i].set_xlabel("predicted"); ax[i].set_ylabel("true")
plt.tight_layout(); savefig("D3_confusion_matrices")

det = {}
for k in ["LR", "HGB", "MLP"]:
    det[k] = pd.concat([Mx.per_attack_recall(A["test"], RUNS[k][s]["scores"]["test"], THR[(k, s)]) for s in RUNS[k]], axis=1).mean(axis=1)
det = pd.DataFrame(det)
det.insert(0, "test flows", A["test"].value_counts())
det = det.sort_values("test flows", ascending=False)
det.to_csv(RES / "per_attack_detection_test.csv")
det_shift = pd.DataFrame({k: pd.concat([Mx.per_attack_recall(A["shift"], RUNS[k][s]["scores"]["shift"], THR[(k, s)]) for s in RUNS[k]], axis=1).mean(axis=1)
                          for k in ["LR", "HGB", "MLP"]})
print("Share of flows flagged as ATTACK at the locked threshold, mean over seeds (BENIGN row = FPR).")
print("Shift slice:"); print(det_shift.round(4).to_string())
det.style.format({"test flows": "{:,.0f}", "LR": "{:.3f}", "HGB": "{:.3f}", "MLP": "{:.3f}"}).background_gradient(subset=["LR", "HGB", "MLP"], cmap="RdYlGn")
""")

md(r"""
### D4. Deep error analysis — three concrete cases
To explain *why* an error happens we look at the **local geometry** of the preprocessed feature space. For each flow we find its 25 nearest Train neighbours (Euclidean distance, against a 300k-flow Train reference sample) and measure the share that are attacks. A missed attack whose neighbourhood is almost purely BENIGN lies *inside* the benign manifold. Neither a smooth nor an axis-aligned boundary can separate it without raising false alarms.
""")

code(r"""
ref_idx = np.random.default_rng(3).choice(len(X["train"]), 300_000, replace=False)
knn = NearestNeighbors(n_neighbors=25, algorithm="brute", n_jobs=-1).fit(X["train"][ref_idx])
ref_y = Y["train"][ref_idx]; ref_a = A["train"].iloc[ref_idx].to_numpy()

def neighbourhood(rows):
    dist, ind = knn.kneighbors(X["test"][rows])
    return ref_y[ind].mean(axis=1), dist.mean(axis=1), ind

s_mlp, t_mlp = RUNS["MLP"][SEEDS[0]]["scores"]["test"], THR[("MLP", SEEDS[0])]
s_hgb, t_hgb = RUNS["HGB"][SEEDS[0]]["scores"]["test"], THR[("HGB", SEEDS[0])]
s_lr, t_lr = RUNS["LR"][SEEDS[0]]["scores"]["test"], THR[("LR", SEEDS[0])]
p_mlp, p_hgb, p_lr = s_mlp >= t_mlp, s_hgb >= t_hgb, s_lr >= t_lr
yt, at = Y["test"].astype(bool), A["test"].to_numpy()
SHOW = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
        "Fwd Packet Length Max", "Flow Packets/s", "Flow IAT Mean", "Packet Length Mean", "PSH Flag Count", "ACK Flag Count"]
baseline_nn = neighbourhood(np.arange(0, len(yt), 50))
print(f"reference: mean 25-NN distance of a random Test flow = {baseline_nn[1].mean():.2f}")
""")

md(r"""
#### Case 1 — rare / low-support attacks missed as BENIGN
""")

code(r"""
missed = pd.DataFrame({"attack": at, "missed_MLP": yt & ~p_mlp, "missed_HGB": yt & ~p_hgb, "missed_LR": yt & ~p_lr})[yt]
miss_tab = missed.groupby("attack")[["missed_MLP", "missed_HGB", "missed_LR"]].agg(["sum", "mean"])
miss_tab.insert(0, ("test flows", ""), missed.groupby("attack").size())
display(miss_tab.round(3))
rare = [a for a in det.index if a != "BENIGN" and det.loc[a, "test flows"] <= 500]  # low-support types in Test
rows = np.where(yt & ~p_mlp & np.isin(at, rare))[0]
caught = np.where(yt & p_mlp & np.isin(at, rare))[0]
pur_m, d_m, _ = neighbourhood(rows) if len(rows) else (np.array([np.nan]),) * 3
pur_c, d_c, _ = neighbourhood(caught) if len(caught) else (np.array([np.nan]),) * 3
print(f"low-support types (<= 500 test flows): {rare}")
print("Train support of these types:", {a: int((A['train'] == a).sum()) for a in rare})
print(f"MLP-missed rare attacks: {len(rows)} | attack share among their 25 Train neighbours: {np.nanmean(pur_m):.2f} "
      f"| for caught rare attacks: {np.nanmean(pur_c):.2f}")
RAW_ROWS["test"].loc[rows[:6], ["capture"] + SHOW].assign(
    attack=at[rows[:6]], mlp_score=s_mlp[rows[:6]].round(4), hgb_score=s_hgb[rows[:6]].round(4), nbr_attack_share=pur_m[:6].round(2))
""")

md(r"""
#### Case 2 — benign flows that raise false alarms
""")

code(r"""
fp = np.where(~yt & p_mlp)[0]
top = fp[np.argsort(-s_mlp[fp])][:3000]
pur_fp, d_fp, ind_fp = neighbourhood(top)
print(f"MLP false positives on Test: {len(fp):,} of {(~yt).sum():,} benign flows (FPR {len(fp) / (~yt).sum():.4%})")
print(f"also flagged by HGB: {np.mean(p_hgb[fp]):.1%} | by LR: {np.mean(p_lr[fp]):.1%}")
print(f"attack share among 25 Train neighbours of the {len(top)} most confident FPs: {pur_fp.mean():.2f} "
      f"(mean NN distance {d_fp.mean():.2f})")
print("labels of their 5 nearest Train neighbours:")
print(pd.Series(ref_a[ind_fp[:, :5]].ravel()).value_counts(normalize=True).head(6).round(3).to_string())
tn = np.where(~yt & ~p_mlp)[0]
display(pd.concat({"benign FP (MLP)": RAW_ROWS["test"].loc[fp, SHOW].median(),
                   "benign TN": RAW_ROWS["test"].loc[tn, SHOW].median(),
                   "true attacks": RAW_ROWS["test"].loc[np.where(yt)[0], SHOW].median()}, axis=1))
pd.concat({"FP count": RAW_ROWS["test"].loc[fp, "capture"].value_counts(),
           "FP rate within capture": RAW_ROWS["test"].loc[fp, "capture"].value_counts() / RAW_ROWS["test"].loc[~yt, "capture"].value_counts()}, axis=1).dropna()
""")

md(r"""
#### Case 3 — MLP and gradient-boosted trees disagree
""")

code(r"""
dis = p_mlp != p_hgb
tab = pd.DataFrame({"attack": at[dis], "truth": np.where(yt[dis], "ATTACK", "BENIGN"),
                    "MLP right": p_mlp[dis] == yt[dis], "HGB right": p_hgb[dis] == yt[dis]})
print(f"disagreements: {dis.sum():,} flows ({dis.mean():.3%} of Test) | MLP right on {tab['MLP right'].mean():.1%}, "
      f"HGB right on {tab['HGB right'].mean():.1%}")
display(tab.groupby(["attack", "truth"])[["MLP right", "HGB right"]].agg(["sum", "count"]))

for name, rws in [("HGB right, MLP wrong", np.where(dis & (p_hgb == yt))[0]), ("MLP right, HGB wrong", np.where(dis & (p_mlp == yt))[0])]:
    if len(rws) == 0:
        continue
    pur, dd, _ = neighbourhood(rws)
    print(f"\n{name}: {len(rws)} flows | attack share in 25-NN: {pur.mean():.2f} | mean NN distance {dd.mean():.2f} "
          f"(random Test flow: {baseline_nn[1].mean():.2f})")
    show = rws[np.argsort(-np.abs(s_mlp[rws] - s_hgb[rws]))][:4]
    display(RAW_ROWS["test"].loc[show, SHOW].assign(attack=at[show], mlp=s_mlp[show].round(3), hgb=s_hgb[show].round(3)))
""")

code(r"""
# 1-D view of the decision surfaces along the strongest retained feature
f = next(c for c in uni.index if c in FEATS)
j = FEATS.index(f)
grid = np.tile(np.median(X["test"][~yt], axis=0), (300, 1)).astype(np.float32)
grid[:, j] = np.linspace(np.percentile(X["test"][:, j], 0.5), np.percentile(X["test"][:, j], 99.5), 300)
plt.figure(figsize=(8, 3.5))
plt.plot(grid[:, j], P.predict_proba(mlp_models[SEEDS[0]], grid), label="MLP (smooth)")
plt.plot(grid[:, j], RUNS["HGB"][SEEDS[0]]["model"].predict_proba(grid)[:, 1], label="HGB (step-wise)")
plt.plot(grid[:, j], RUNS["LR"][SEEDS[0]]["model"].predict_proba(grid)[:, 1], label="LR (sigmoid)")
plt.xlabel(f"{f} (log-robust-scaled); all other features fixed at the benign median"); plt.ylabel("P(attack)")
plt.title("Decision surface along one feature"); plt.legend(); savefig("D4_decision_slice")
""")

md(r"""
### D5. Interpretation: regime shift and the three error cases
Numbers quoted below are from the executed run (seed 42 for the single-model error cases, mean over seeds otherwise).

**Regime shift — who degrades gracefully?**
* *Unseen DDoS day.* With 60% attacks on that day, PR-AUC is inflated by prevalence (a random scorer already gets ≈ 0.60), so recall and ROC-AUC are the informative metrics.
  * LR keeps recall 0.62 (ROC-AUC 0.97).
  * The MLP keeps 0.60 ± 0.04 (ROC-AUC 0.92).
  * **HGB collapses to 0.31 ± 0.07** (ROC-AUC 0.91), down from 0.97 on Test.
  * The locked thresholds keep FPR at Test levels for all models, so the loss is purely missed attacks.
  * Why: the trees learnt tight axis-aligned boxes around the *specific* DoS Hulk/GoldenEye signatures, and LOIC flows fall just outside those boxes, where the leaf value defaults to BENIGN. The smooth models extrapolate along the "more DoS-like" direction instead.
* *Timing perturbation.* Rescaling all time features ×0.5 / ×2 costs the MLP 0.010 / 0.003 PR-AUC, but costs HGB 0.025 / 0.055. At ×10 the MLP keeps 0.91 versus HGB 0.78. Trees split on absolute duration/IAT values, so any shift of the time scale moves flows across their thresholds. The MLP's response to a log-scaled feature is smooth.
  * LR is flat (≈ 0.545), which shows its decision barely uses timing. It is robust but weak.

**Case 1 — low-support attacks missed as BENIGN (feature geometry + class imbalance).**
* MLP misses: Bot 23/162, DoS Slowhttptest 15/28, SSH-Patator 11/308, Web Brute Force 11/182, XSS 5/20, Infiltration 2/5. HGB misses almost the same flows.
* The missed flows have only **10% attacks among their 25 nearest Train neighbours, versus 97% for the caught flows of the same types**. They sit *inside* the benign manifold.
* Typical example: an SSH-Patator record with 1 forward + 1 backward packet, 0 payload bytes and a duration of ~100 µs. This is the TCP tear-down fragment of a brute-force session, geometrically identical to millions of benign ACK-only flows. Its "attack" label comes from the time window and attacker IP, which are (correctly) not features.
* Class weighting / focal loss cannot fix such points: no direction in feature space separates them. Lowering the threshold enough to catch them would flag their benign neighbours and break the 1% FPR budget.
* LR misses almost all of these types, because a single hyperplane cannot reach small attack islands on both sides of BENIGN.

**Case 2 — benign flows raising false alarms (decision boundary).**
* The MLP raises 195 false alarms on 273,882 benign Test flows (FPR 0.071%).
* They are spread evenly over all capture days (0.06–0.10% per capture), so they are not one noisy burst.
* The median false alarm: a 31 s flow with 7 forward packets, **0 backward packets**, **0 payload bytes**, PSH set, 0.3 packets/s. That is an unanswered or half-open connection that keeps retrying.
* This is exactly the geometry of slow DoS (Slowhttptest/slowloris hold sockets open while sending almost nothing) and of Hulk's unanswered requests. Their 5 nearest Train neighbours are 23% Slowhttptest and 21% Hulk, and 64% of their 25 neighbours are attacks.
* The boundary that catches slow DoS therefore necessarily encloses benign stalled connections. Only context we deliberately dropped (host identity, TCP window fingerprint) or longer-horizon session features could separate them. LR flags 74% of the same flows, HGB 30%.

**Case 3 — MLP and HGB disagree (shape of the boundary).**
* The two models disagree on only 185 Test flows (0.067%); HGB is right on 75% of them.
* *HGB right, MLP wrong* is mostly BENIGN flows (136/160 disagreements on benign). These are flows with one large PSH packet (400–1,000 bytes) and very few packets. They lie in a **sparse** region: mean 25-NN distance 0.64, versus 0.37 for a typical Test flow. The MLP's smooth function extrapolates a high score from nearby web-attack/Hulk regions. HGB's piecewise-constant leaves, learnt from the dense benign mass, fall back to BENIGN.
* *MLP right, HGB wrong* is mostly **DoS Hulk (17/18) and XSS (4/5)**. These flows lie at normal density (NN distance 0.38) but just on the wrong side of a single-feature split threshold. HGB's step cuts them out, while the MLP integrates several moderately shifted features and recovers them.
* The 1-D decision slice above shows the mechanism: HGB's probability jumps in steps, the MLP's changes smoothly, LR's is a single sigmoid. The same mechanism explains the shift results: steps are precise in-distribution but brittle out of it.
""")

md(r"""
---
## Summary and conclusions
""")

code(r"""
final = test_table[["pr_auc", "roc_auc", "precision", "recall", "f1_macro", "f1_weighted", "fpr", "train_s", "lat_ms_1k", "trainable params", "seeds"]].copy()
final.columns = ["PR-AUC", "ROC-AUC", "Precision", "Recall", "Macro F1", "Weighted F1", "FPR", "Train time (s)", "ms / 1k flows", "Trainable params", "Seeds"]
final.to_csv(RES / "final_table.csv")
summary_json = {
    "split_seed": int(split_seed), "rows": {k: int(len(v)) for k, v in Y.items()},
    "attack_share": {k: float(v.mean()) for k, v in Y.items()}, "n_features": len(FEATS), "features": FEATS,
    "best_lr": BEST_LR, "best_hgb": BEST_HGB, "best_mlp": BEST_MLP,
    "thresholds": {f"{k}_{s}": float(t) for (k, s), t in THR.items()},
    "overlap_checks": ov, "dedup": dedup_info, "init_win_ablation": abl.to_dict(),
}
(RES / "summary.json").write_text(json.dumps(summary_json, indent=2, default=float))
final
""")

md(r"""
**Conclusions**
* **Leakage control first.** After exact de-duplication at model-input precision, session/window-grouped splitting, dropping identifiers and the `Init_Win_bytes_*` fingerprint, and Train-only preprocessing, the audit shows **zero** shared groups, sessions or feature vectors between splits. The ablation shows the fingerprint alone reaches Val PR-AUC 0.86. With it, HGB would score 0.997 instead of 0.985, a gain that would not transfer to new attacker machines.
* **In distribution, HGB ≈ MLP ≫ LR.** Test PR-AUC is 0.9852 ± 0.0001 for HGB, 0.9846 ± 0.0014 for the MLP and 0.545 for LR, on a Test split with only 1.3% attacks.
  * HGB has the higher precision (0.978 vs 0.947) and lower FPR (0.03% vs 0.07%).
  * The MLP has the higher recall (0.976 vs 0.966) and better DoS Hulk / XSS detection.
* **Under regime shift the MLP is the most robust learned model.** It loses far less recall than HGB on the never-seen DDoS day (0.60 vs 0.31) and degrades gracefully under ×0.1–×10 timing changes. Trees are the most brittle, because their boundaries are axis-aligned steps fitted to the training bursts.
* **Cost.** HGB trains in ≈ 55 s and LR in ≈ 270 s. The MLP needs 9–20 min on this 6-core laptop CPU (seed 2026 stopped early at epoch 11, hence the time spread). The MLP has 166,017 trainable parameters. Inference costs 2.6 (LR), 5.9 (MLP) and 10.0 (HGB) ms per 1,000 flows.
* **Calibrated thresholds work.** The Validation-locked cut-offs (FPR ≤ 1%) transfer to Test (Test FPR 0.93% / 0.03% / 0.07%). The 0.5 default would have given LR a 3.5% Val FPR.
* **Remaining errors are geometric, not optimisation failures.** Missed attacks sit inside the benign manifold, and false alarms are benign stalled connections that look like slow DoS. Fixing them needs richer context (session aggregates over time, payload features), not a bigger flow-level classifier.
* **Practical recommendation.** Use HGB for cheap, high-precision in-distribution detection. Use the MLP, or an HGB+MLP ensemble, where new attack variants and changing network timing are expected.

**Reproducibility.** `python tools/build_notebook.py` regenerates this notebook, and `jupyter nbconvert --to notebook --execute --inplace Assignment1_DLC.ipynb` re-runs it end-to-end (≈ 1 h on the stated laptop; set `USE_CACHE=False` to force retraining). Seeds: the split seed is chosen from 0–299 by a label-only score (printed in §A3); models use 42/1024/2026; tuning subsample and kNN reference use seeds 0 and 3.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "Assignment1_DLC.ipynb"
nbf.write(nb, out)
print("wrote", out, "with", len(cells), "cells")
