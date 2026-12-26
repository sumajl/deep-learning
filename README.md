# DLC Assignment 1 — Leakage-Free Intrusion Detection on CIC-IDS2017

**Course:** DLC — Deep Learning in Cybersecurity, Astana IT University (2026–2027)
**Team:** Li Danil, Adi Akhat — group CS-2411

> **Assignment 2** (character CNN for phishing URLs, LSTM for HDFS logs) is in [`assignment2/`](assignment2/README.md).

Binary flow classification (BENIGN vs. ATTACK) on CIC-IDS2017 with:
- a leakage-free, session-aware 70/15/15 split;
- Logistic Regression and HistGradientBoosting baselines;
- a residual PyTorch MLP;
- a 3-seed benchmark, a regime-shift stress test and error analysis.

The full write-up with all outputs and figures is in **[`Assignment1_DLC.ipynb`](Assignment1_DLC.ipynb)**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sumajl/deep-learning/blob/main/Assignment1_DLC.ipynb) — choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all* (the first cell downloads the data).

## Main result — held-out Test (mean ± std over seeds 42 / 1024 / 2026)

| Model | PR-AUC | ROC-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR | Train (s) | ms / 1k flows | Params |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression (C=100, balanced) | 0.5447 ± 0.0000 | 0.9726 | 0.4862 | 0.6757 | 0.7794 | 0.9877 | 0.0093 | 272.5 | 2.60 | — |
| HistGradientBoosting (lr 0.15, depth 6, leaf 200) | **0.9852 ± 0.0001** | 0.9990 | **0.9784 ± 0.0030** | 0.9657 ± 0.0119 | **0.9858 ± 0.0023** | 0.9993 | **0.0003** | 54.7 ± 0.9 | 9.98 | 300 trees |
| Residual MLP (focal loss, AdamW 3e-3 / 1e-4) | 0.9846 ± 0.0014 | 0.9986 | 0.9467 ± 0.0036 | **0.9756 ± 0.0047** | 0.9802 ± 0.0020 | 0.9990 | 0.0007 | 979 ± 295 | 5.91 | 166,017 |

Test contains 277,459 flows, of which only 1.3% are attacks. Thresholds are chosen on Validation (best F1 with Val FPR ≤ 1%) and locked. LR is deterministic, so it was fitted once.

### Regime shift
**Unseen DDoS day** (Friday-afternoon LOIC capture, never used in training; 60% attacks):

| Model | PR-AUC | ROC-AUC | Recall | FPR |
|---|---|---|---|---|
| LR | 0.976 | 0.967 | 0.620 | 0.0047 |
| HGB | 0.943 ± 0.007 | 0.914 ± 0.011 | **0.315 ± 0.072** | 0.0004 |
| MLP | 0.952 ± 0.025 | 0.918 ± 0.047 | 0.604 ± 0.041 | 0.0006 |

**Timing perturbation of Test** (all time features × s, rates ÷ s). Test PR-AUC:

| s | 0.1 | 0.25 | 0.5 | 1 | 2 | 4 | 10 |
|---|---|---|---|---|---|---|---|
| LR | 0.552 | 0.546 | 0.545 | 0.545 | 0.545 | 0.545 | 0.543 |
| HGB | 0.717 | 0.865 | 0.960 | 0.985 | 0.931 | 0.912 | 0.783 |
| MLP | **0.751** | **0.888** | **0.974** | 0.985 | **0.982** | **0.968** | **0.908** |

In distribution, HGB and the MLP are tied. Under shift, the trees degrade most: their axis-aligned step boundaries fit the training bursts tightly. The MLP degrades gracefully.

## What was done (rubric mapping)

**Part A — data & split audit (7 pts)**
- **Raw audit.** 3,119,345 rows, minus 288,602 all-null padding rows. NaN 1,358 and +Inf 4,376 cells (rate columns divided by 0 µs). 8 constant columns, 14 identical column pairs.
- **De-duplication at model-input precision (float32).**
  - 631k duplicate vectors (22.3%).
  - 311 vectors with contradictory labels: all 83k such rows removed.
  - 548k duplicate copies dropped.
  - 2,199,161 flows remain.
- **Leakage drops:**
  - identifiers: Flow ID, IPs, ports, Timestamp;
  - the `Init_Win_bytes_*` TCP-window fingerprint (these two fields alone reach Val PR-AUC 0.86);
  - constant and duplicate columns.
  - 61 features kept. Every decision is in `results/feature_decisions.csv`.
- **Split.**
  - Session key: capture + Flow ID, with a 120 s idle timeout.
  - Group key: capture + the 5-minute window in which the session starts.
  - Whole groups are assigned to 71.7 / 14.3 / 14.0%. The assignment seed was chosen by a label-only score.
  - The DDoS day is held out as the shift slice.
- **Proven zero overlap** of groups, sessions and feature vectors across splits.
- **Class shift reported per split.** Attack prevalence: Train 13.7%, Val 3.3%, Test 1.3%.
- **Preprocessing fitted on Train only.** ±Inf → Train median, signed log1p, RobustScaler.

**Part B — baselines (5 pts).** LR (`C` grid, `class_weight='balanced'`) and HGB (learning rate × depth × min-leaf grid). Both are tuned on Validation PR-AUC (fit on a 300k stratified Train subsample), then refit on full Train. Train time and ms per 1,000 flows are measured on the same machine.

**Part C — MLP (7 pts).**
- `nn.Module`: stem → 2 pre-norm residual blocks (BatchNorm, GELU, Dropout) → 256→64 bottleneck → logit.
- Optimisation: AdamW, cosine-annealed LR, gradient clipping.
- Loss: weighted BCE (`pos_weight`) vs. focal loss, tuned with lr and weight decay on Validation.
- Early stopping on Validation PR-AUC with checkpoint restore; learning curves are plotted.
- Threshold sweep on Validation, locked for Test.

**Part D — benchmarking & errors (6 pts).**
- 3-seed table, as above.
- Unseen-day and timing-perturbation stress tests.
- Confusion matrices and per-attack detection rates.
- Three error cases, explained with k-NN neighbourhood geometry and a 1-D decision-surface slice:
  1. Missed low-support attacks: their Train neighbourhood is 10% attacks, versus 97% for caught ones.
  2. Benign stalled connections that look like slow DoS.
  3. MLP-vs-HGB disagreements: in sparse regions the smooth model extrapolates; near split thresholds the step model cuts.

## Repository layout

```
Assignment1_DLC.ipynb      executed notebook (the report)
dlc/data.py                loading, audit, dedup, sessions, group split, Train-only preprocessor
dlc/models.py              LR / HGB factories, tuning, timing
dlc/mlp.py                 residual MLP, focal loss, early-stopping trainer
dlc/metrics.py             threshold sweep / selection, metrics
tools/build_notebook.py    generates the notebook from source
tests/test_dlc.py          leakage-critical unit tests on synthetic flows (run in CI)
results/                   tables (CSV/JSON) and figures (PNG) produced by the notebook
```

## Reproduce

1. Get CIC-IDS2017 *GeneratedLabelledFlows*. The official source is <https://www.unb.ca/cic/datasets/ids-2017.html> (registration form). We used the parquet conversion of the same CSVs from <https://huggingface.co/datasets/bvsam/cic-ids-2017> (`traffic_labels/*.parquet`). Put the 8 files in `data/raw/`. The data is not redistributed in this repo.
2. Set up the environment:

   ```bash
   python -m venv .venv
   ```

   ```bash
   .venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

   ```bash
   .venv/Scripts/pip install -r requirements.txt
   ```

3. Run everything (≈ 1 h on a 6-core laptop CPU; trained models are cached in `results/cache/`):

   ```bash
   .venv/Scripts/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Assignment1_DLC.ipynb
   ```

4. Unit tests:

   ```bash
   .venv/Scripts/python -m pytest -q tests
   ```

Hardware used: AMD Ryzen 5 5500U (6C/12T), 7.3 GB RAM, no GPU, Windows 11, Python 3.13, PyTorch 2.15 (CPU), scikit-learn 1.10. The full dataset is used; only hyper-parameter search runs on a fixed-seed 300k Train subsample.

## Citation and integrity
- Sharafaldin, I., Lashkari, A. H., Ghorbani, A. A. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018 (CIC-IDS2017).
- Only the public, offline dataset was used. No network scanning, no private data.
- **Generative-AI disclosure:** an AI coding assistant (Anthropic Claude) helped draft code and text. All numbers come from the executed notebook, and the team verified and can defend every step.
