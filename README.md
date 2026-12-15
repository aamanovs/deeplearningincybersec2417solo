# DLC Assignment 1 — Leakage-Free Data Preparation and MLP-Based Intrusion Detection

Binary intrusion detection on CIC-IDS2017 (MachineLearningCSV) with a leakage-free pipeline:
audit → cleaning and deduplication → independent 70/15/15 splits → logistic regression, gradient boosting
and a PyTorch MLP → a single evaluation on the test set → a naive (leaky) pipeline for comparison.

## Repository layout

```
notebooks/   01_data_audit  02_cleaning_and_splits  03_baselines  04_mlp  05_evaluation  06_leakage_experiment
src/         common.py (loading, hashing, metrics), mlp_model.py (MLP class, written by notebook 04)
tools/       make_synthetic.py (small fake dataset for a quick smoke test)
report/      main.tex (IEEE template) + generated/ (tables, numbers) + figures/  <- written by the notebooks
artifacts/   split manifest, fitted preprocessor, split arrays          (created when you run; not in git)
models/      trained models                                              (created when you run; not in git)
results/     csv/json results                                            (created when you run)
data/        put the dataset here                                        (NOT in git, NOT in Moodle)
```

## 1. Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10–3.12. Versions are pinned in `requirements.txt`. Only a CPU is needed.

## 2. Data

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page
   (folder `CIC-IDS-2017/CSVs`).
2. Check the archive:
   * Linux / macOS: `md5sum -c MachineLearningCSV.md5`
   * Windows: `certutil -hashfile MachineLearningCSV.zip MD5` and compare with the `.md5` file.
3. Extract the archive into `data/`, so that the files are in `data/MachineLearningCVE/*.csv` (8 files).
   To use another folder, set the environment variable `CICIDS_DIR=/path/to/folder`.

## 3. Run order

Run the notebooks **in order, top to bottom** (each one reads the outputs of the previous ones):

| # | notebook | what it does | approx. time* |
|---|---|---|---|
| 1 | `01_data_audit` | audit table, issue counts per day and label | 3–5 min |
| 2 | `02_cleaning_and_splits` | cleaning, deduplication, split, preprocessing, overlap check, manifest | 3–5 min |
| 3 | `03_baselines` | logistic regression + HGB, search on validation, final fit on full train | 20–40 min |
| 4 | `04_mlp` | MLP, 3 seeds, learning curves, cost | 30–90 min |
| 5 | `05_evaluation` | thresholds on validation, **one** test evaluation, confusion matrix, errors | 3–5 min |
| 6 | `06_leakage_experiment` | naive pipeline vs clean pipeline | 10–15 min |

\* Rough estimates for a 4–8 core laptop CPU; replace them with your own measured times (each notebook prints them).

From the command line (all outputs are saved in the notebooks):
```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    01_data_audit.ipynb 02_cleaning_and_splits.ipynb 03_baselines.ipynb \
    04_mlp.ipynb 05_evaluation.ipynb 06_leakage_experiment.ipynb
```
For screenshots, it is easier to open each notebook in Jupyter and use *Kernel → Restart & Run All*.

**Smoke test without the real data (about 1 minute):**
```bash
python tools/make_synthetic.py data/synthetic
CICIDS_DIR=data/synthetic jupyter nbconvert --to notebook --execute 01_data_audit.ipynb ...
```
The synthetic numbers mean nothing. Delete `artifacts/ models/ results/` before the real run.

## 4. Reproducibility

* Seeds: `SEED = 42` (NumPy, Python `random`, scikit-learn `random_state`, split); MLP seeds `42, 43, 44`
  (`torch.manual_seed` plus a seeded `DataLoader` generator). Defined in `src/common.py`.
* Split manifest: `artifacts/split_manifest.csv.gz`, which gives the split, source file (`day`), row number
  in that file (`src_row`), feature hash and label for every row that was kept. The splits can be rebuilt
  from it exactly.
* No result is hardcoded: every table and number in the report is written by the notebooks to
  `report/generated/` and `report/figures/`.

## 5. Hardware used for the reported results

| | |
|---|---|
| CPU | *fill in (e.g. Intel i5-1135G7, 4 cores / 8 threads)* |
| RAM | *fill in* |
| GPU | none (CPU only) |
| OS | *fill in* |
| Total run time | *fill in* |

## 6. Report

`report/main.tex` uses the IEEE conference template. To build it on Overleaf, upload the `report/` folder
**after** running the notebooks, so that `report/generated/` and `report/figures/` exist.
