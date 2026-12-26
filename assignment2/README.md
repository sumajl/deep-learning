# DLC Assignment 2: Operation Night Shift

Two detectors for a security operations centre: a character-level CNN for phishing URLs and an LSTM for anomalous HDFS log sequences, plus `predict.py`, which runs both on new data.

Team **LiAkhat**: Li Danil, Adi Akhat (CS-2411)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sumajl/deep-learning/blob/main/assignment2/colab_defence.ipynb) **Defence run:** *Runtime → Run all*. It loads the saved models, recomputes every test number and ends with a cell for new inputs. No training.

## Score new data

```bash
python predict.py input.csv output.csv
```

`input.csv` needs a column `url`, or a column `events` such as `E5 E22 E5 E11 E9`. The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1, at the threshold chosen on validation). URLs are treated as text; nothing is opened.

## Run order

Install the packages first: `pip install -r requirements.txt`

| Step | Notebook | Task | Writes |
|---|---|---|---|
| 1 | `01_urls_baseline` | classes, split by domain, TF-IDF baseline, format check | `splits/url_split.npz`, `models/tfidf_lr.joblib` |
| 2 | `02_char_cnn` | character CNN, test comparison | `models/char_cnn.pt` |
| 3 | `03_redteam` | ten red-team URLs, format stress test | `redteam_urls.csv` |
| 4 | `04_hdfs_rnn` | count baseline, LSTM, order test, three sequences | `splits/hdfs_split.npz`, `models/count_lr.joblib`, `models/log_lstm.pt` |
| 5 | `05_handover` | `predict.py` on both files, forecast, CISO brief | `results/*_scored.csv`, `ciso_brief.txt` |

The whole run takes about 20 minutes on a laptop CPU.

## Datasets

The first cell of every notebook downloads the data if it is missing (or run `python download_data.py`). To place the files by hand:

```
data/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv    UCI Machine Learning Repository, id 967
data/hdfs/Event_traces.csv                         Loghub HDFS_v1.zip, folder preprocessed (Zenodo record 8196385)
data/hdfs/anomaly_label.csv
data/hdfs/HDFS.log_templates.csv
```

The datasets are not part of this repository or of the submission.

## Files

| Path | Content |
|---|---|
| `common.py` | data loading, saved splits, metrics, plots, URL explanation |
| `predict.py` | the handover tool, self-contained |
| `models/` | both networks, both baselines; each file also stores its validation threshold |
| `splits/` | one number per row (0 train, 1 validation, 2 test), so every notebook uses the same split |
| `results/`, `figures/` | tables and plots used in the report |

Seed 42 everywhere. Label 1 means phishing or anomaly.
