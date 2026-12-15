"""Generate a SMALL synthetic copy of CIC-IDS2017 (MachineLearningCSV layout).

Only for smoke-testing the notebooks without the real 2.8M-row dataset:
same file names, same 79 column names (with the leading spaces), and the same
known defects (duplicates, conflicting labels, NaN/Infinity, negatives,
constant and duplicated columns, empty rows, broken web-attack labels).
The numbers it produces mean nothing.

    python tools/make_synthetic.py data/synthetic
    CICIDS_DIR=data/synthetic jupyter nbconvert --execute ...
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
        "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
        "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
        "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
        "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std",
        "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max",
        "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
        "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length",
        "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length",
        "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
        "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
        "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
        "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length.1",
        "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
        "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes",
        "Subflow Bwd Packets", "Subflow Bwd Bytes", "Init_Win_bytes_forward",
        "Init_Win_bytes_backward", "act_data_pkt_fwd", "min_seg_size_forward", "Active Mean",
        "Active Std", "Active Max", "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
        "Label"]
assert len(COLS) == 79

WEB = "Web Attack \x96 "  # the cp1252 en dash that breaks the real labels
FILES = {
    "Monday-WorkingHours.pcap_ISCX.csv": {"BENIGN": 6000},
    "Tuesday-WorkingHours.pcap_ISCX.csv": {"BENIGN": 4000, "FTP-Patator": 400, "SSH-Patator": 300},
    "Wednesday-workingHours.pcap_ISCX.csv": {"BENIGN": 4000, "DoS slowloris": 300,
                                             "DoS Slowhttptest": 300, "DoS Hulk": 1500,
                                             "DoS GoldenEye": 400, "Heartbleed": 11},
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": {"BENIGN": 3000, WEB + "Brute Force": 150,
                                                               WEB + "XSS": 80, WEB + "Sql Injection": 21},
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": {"BENIGN": 3000, "Infiltration": 36},
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": {"BENIGN": 3000, "Bot": 200},
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": {"BENIGN": 2500, "PortScan": 1500},
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": {"BENIGN": 2000, "DDoS": 1500},
}
PORTS = {"FTP-Patator": 21, "SSH-Patator": 22, "PortScan": None, "Bot": 8080, "Infiltration": 444}


def make_rows(rng, label, n):
    attack = label != "BENIGN"
    k = sum(map(ord, label)) % 7  # attack-specific shift
    base = rng.lognormal(mean=3 + (k * 0.4 if attack else 0), sigma=1.3, size=(n, 78))
    df = pd.DataFrame(base.astype("float32"), columns=COLS[:-1])
    if attack and label != "Infiltration":  # infiltration looks benign -> hard
        df.iloc[:, 1:20] *= 1 + 0.6 * k
    port = PORTS.get(label.replace(WEB, ""), 80 if attack else None)
    df["Destination Port"] = port if port else rng.choice([53, 80, 443, 8080, 22], n)
    for c in ["Total Fwd Packets", "Total Backward Packets", "FIN Flag Count", "SYN Flag Count"]:
        df[c] = np.round(df[c] / 10)
    # identical and constant columns, like in the real data
    df["Fwd Header Length.1"] = df["Fwd Header Length"]
    df["Subflow Fwd Packets"] = df["Total Fwd Packets"]
    df["Subflow Bwd Packets"] = df["Total Backward Packets"]
    df["Avg Fwd Segment Size"] = df["Fwd Packet Length Mean"]
    for c in ["Bwd PSH Flags", "Bwd URG Flags", "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk",
              "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate"]:
        df[c] = 0.0
    df["Init_Win_bytes_forward"] = np.where(rng.random(n) < 0.2, -1, df["Init_Win_bytes_forward"])
    neg = rng.random(n) < 0.003
    df.loc[neg, "Flow Duration"] = -1
    df.loc[rng.random(n) < 0.002, "Fwd Header Length"] = -32
    df["Fwd Header Length.1"] = df["Fwd Header Length"]
    df["Label"] = label
    return df


def main(out):
    rng = np.random.default_rng(0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for fname, spec in FILES.items():
        df = pd.concat([make_rows(rng, lab, n) for lab, n in spec.items()], ignore_index=True)
        # exact duplicates (~15%)
        dup = df.sample(frac=0.15, random_state=1)
        # conflicting duplicates: same features, other label
        conf = df[df.Label == "BENIGN"].sample(5, random_state=2).copy()
        other = [l for l in spec if l != "BENIGN"]
        conf["Label"] = other[0] if other else "BENIGN"
        df = pd.concat([df, dup, conf], ignore_index=True).sample(frac=1, random_state=3)
        # NaN / Infinity in the rate columns
        idx = df.sample(frac=0.002, random_state=4).index
        df["Flow Bytes/s"] = df["Flow Bytes/s"].astype(object)
        df["Flow Packets/s"] = df["Flow Packets/s"].astype(object)
        df.loc[idx[: len(idx) // 2], ["Flow Bytes/s", "Flow Packets/s"]] = "Infinity"
        df.loc[idx[len(idx) // 2:], "Flow Bytes/s"] = np.nan
        if "WebAttacks" in fname:  # the real file has a block of empty rows at the end
            empty = pd.DataFrame([[np.nan] * 79] * 500, columns=COLS)
            df = pd.concat([df, empty], ignore_index=True)
        df.columns = [" " + c if c not in ("Flow Bytes/s", "Destination Port") else c for c in COLS]
        df.columns = [c if c != "Destination Port" else " Destination Port" for c in df.columns]
        df.to_csv(out / fname, index=False, encoding="latin-1")
        print(fname, len(df))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")
