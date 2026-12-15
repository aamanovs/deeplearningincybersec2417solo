"""Shared helpers for DLC Assignment 1 (CIC-IDS2017, leakage-free IDS).

Everything that more than one notebook needs lives here, so that every
notebook loads the data, computes hashes and computes metrics in exactly
the same way.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
# Folder with the 8 CSV files extracted from MachineLearningCSV.zip.
# Override with the environment variable CICIDS_DIR if you keep it elsewhere.
DATA_DIR = Path(os.environ.get("CICIDS_DIR", ROOT / "data" / "MachineLearningCVE"))
ART = ROOT / "artifacts"          # splits, manifest, fitted preprocessor
MODELS = ROOT / "models"          # trained models
RESULTS = ROOT / "results"        # csv / json results
FIG = ROOT / "report" / "figures"  # figures used in the report
GEN = ROOT / "report" / "generated"  # LaTeX tables / numbers used in the report
for _d in (ART, MODELS, RESULTS, FIG, GEN):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42                 # global seed (NumPy, scikit-learn, Python)
MLP_SEEDS = [42, 43, 44]  # seeds for the final MLP runs

FILES = [
    ("Monday-WorkingHours.pcap_ISCX.csv", "Mon"),
    ("Tuesday-WorkingHours.pcap_ISCX.csv", "Tue"),
    ("Wednesday-workingHours.pcap_ISCX.csv", "Wed"),
    ("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", "Thu-AM"),
    ("Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv", "Thu-PM"),
    ("Friday-WorkingHours-Morning.pcap_ISCX.csv", "Fri-AM"),
    ("Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", "Fri-PM-PortScan"),
    ("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", "Fri-PM-DDoS"),
]
DAY_ORDER = [d for _, d in FILES]
META = ["Label", "day", "src_row"]   # non-feature columns


def set_seeds(seed: int = SEED) -> None:
    """Fix Python, NumPy and (if installed) PyTorch seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_raw(data_dir: Path | str = DATA_DIR, verbose: bool = True) -> pd.DataFrame:
    """Load all 8 CSV files into one DataFrame.

    * column names are stripped of leading/trailing spaces;
    * numeric columns are read as float32 (~1 GB instead of ~2.5 GB);
    * 'Infinity' / 'NaN' strings become +inf / NaN;
    * files are read as latin-1 so that the broken byte in the web-attack
      labels never raises a decode error (it is repaired in Task 2);
    * `day` = source file, `src_row` = row number inside that file
      (used by the split manifest to rebuild the splits).
    Nothing is removed here - empty rows are reported by the audit.
    """
    data_dir = Path(data_dir)
    parts = []
    for fname, day in FILES:
        path = data_dir / fname
        header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
        dtypes = {c: ("str" if c.strip() == "Label" else "float32") for c in header}
        t0 = time.time()
        df = pd.read_csv(path, dtype=dtypes, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df["day"] = day
        df["src_row"] = np.arange(len(df), dtype=np.int32)
        parts.append(df)
        if verbose:
            print(f"{day:16s} {len(df):>9,d} rows  {time.time() - t0:5.1f}s  {fname}")
    df = pd.concat(parts, ignore_index=True)
    df["day"] = pd.Categorical(df["day"], categories=DAY_ORDER, ordered=True)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META]


# --------------------------------------------------------------------------
# Cleaning helpers (deterministic, row-wise: they learn nothing from data)
# --------------------------------------------------------------------------
_WEB = re.compile(r"^Web Attack\s*[^A-Za-z0-9]+\s*")


def repair_label(label: str) -> str:
    """'Web Attack \x96 Brute Force' / 'Web Attack � XSS' -> 'Web Attack - ...'."""
    label = str(label).strip()
    return _WEB.sub("Web Attack - ", label)


def signed_log1p(x):
    """sign(x) * log(1 + |x|): compresses heavy-tailed rates and byte counts. Fixed function, learns nothing."""
    return np.sign(x) * np.log1p(np.abs(x))


def row_hash(X: pd.DataFrame) -> np.ndarray:
    """64-bit hash of every row (values only, index ignored)."""
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def threshold_max_f1(y_true: np.ndarray, score: np.ndarray) -> float:
    """Decision threshold that maximises F1 (rule used for every model).

    Called on the VALIDATION set only; the value is then applied unchanged
    to the test set.
    """
    prec, rec, thr = precision_recall_curve(y_true, score)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    best = int(np.nanargmax(f1[:-1]))  # last point has no threshold
    return float(thr[best])


def compute_metrics(y_true, score, thr) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(score) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "PR-AUC": average_precision_score(y_true, score),
        "ROC-AUC": roc_auc_score(y_true, score),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "FPR": fp / max(fp + tn, 1),
        "Accuracy": (tp + tn) / len(y_true),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "threshold": float(thr),
    }


# --------------------------------------------------------------------------
# Small persistence helpers
# --------------------------------------------------------------------------
def update_json(path: Path, new: dict) -> dict:
    """Merge `new` into a JSON file (creates it if missing)."""
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(new)
    path.write_text(json.dumps(data, indent=2))
    return data


_DIGITS = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))


def _tex_name(k: str) -> str:
    """LaTeX macro names may contain letters only: 'testF1LR' -> 'testFOneLR'."""
    return "".join(_DIGITS.get(ch, ch) for ch in k if ch.isalnum())


def _tex_value(v) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return f"{v:,}".replace(",", "{,}")
    if isinstance(v, float):
        return f"{v:g}" if abs(v) >= 1e-3 or v == 0 else f"{v:.2e}"
    return str(v)


def write_tex_macros(path: Path, macros: dict) -> None:
    """Write \\newcommand definitions so the report never hardcodes numbers."""
    lines = [f"\\providecommand{{\\{_tex_name(k)}}}{{}}\\renewcommand{{\\{_tex_name(k)}}}{{{_tex_value(v)}}}"
             for k, v in macros.items()]
    Path(path).write_text("\n".join(lines) + "\n")


def load_splits():
    """Load the preprocessed splits written by notebook 02."""
    d = ART / "splits"
    out = {}
    for s in ("train", "val", "test"):
        out[f"X_{s}"] = np.load(d / f"X_{s}.npy")
        out[f"y_{s}"] = np.load(d / f"y_{s}.npy")
        out[f"lab_{s}"] = np.load(d / f"label_{s}.npy", allow_pickle=False)
    return out


def time_inference(predict_fn, X: np.ndarray, n: int = 10_000, repeats: int = 5) -> float:
    """Median wall-clock seconds to score `n` flows."""
    Xs = X[:n]
    predict_fn(Xs)  # warm-up
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(Xs)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


# --------------------------------------------------------------------------
# MLP checkpoint loading (used by notebooks 04 and 05)
# --------------------------------------------------------------------------
def load_mlp(path):
    import torch
    from mlp_model import MLP
    ck = torch.load(path, map_location="cpu")
    m = MLP(ck["n_in"], tuple(ck["hidden"]), ck["p_drop"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def mlp_scores(model, X, batch: int = 65536) -> np.ndarray:
    """Attack probability for every row of X (numpy float32)."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))).numpy())
    return np.concatenate(out)
