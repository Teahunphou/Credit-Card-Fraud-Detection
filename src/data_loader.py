from pathlib import Path
import numpy as np
import pandas as pd
from .features import FEATURES, validate_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPECTED = [(199364, 384), (42719, 56), (42724, 52)]

def load_dataset(csv_path=None):
    if csv_path is None:
        import kagglehub
        from kagglehub import KaggleDatasetAdapter
        frame = kagglehub.dataset_load(KaggleDatasetAdapter.PANDAS,
                                      "mlg-ulb/creditcardfraud", "creditcard.csv")
    else:
        frame = pd.read_csv(csv_path)
    return validate_dataset(frame)

def validate_dataset(frame):
    x = validate_features(frame)
    if "Class" not in frame or not frame["Class"].isin([0, 1]).all():
        raise ValueError("Dataset requires binary Class labels.")
    x["Class"] = frame["Class"].astype(int).to_numpy()
    return x

def chronological_split(frame):
    ordered = validate_dataset(frame).sort_values("Time", kind="stable").reset_index(drop=True)
    t = ordered.Time.to_numpy()
    a, b = [np.searchsorted(t, t[int(len(t)*f)], side="left") for f in (0.70, 0.85)]
    parts = (ordered.iloc[:a].copy(), ordered.iloc[a:b].copy(), ordered.iloc[b:].copy())
    if any(p.empty for p in parts) or not (parts[0].Time.max() < parts[1].Time.min() and parts[1].Time.max() < parts[2].Time.min()):
        raise ValueError("Cannot create three nonoverlapping timestamp partitions.")
    return parts

def verify_partitions(parts):
    parts = [validate_dataset(p) for p in parts]
    actual = [(len(p), int(p.Class.sum())) for p in parts]
    if actual != EXPECTED:
        raise ValueError(f"Unexpected historical partition counts: {actual}")
    if not all(p.Time.is_monotonic_increasing for p in parts) or not (parts[0].Time.max() < parts[1].Time.min() and parts[1].Time.max() < parts[2].Time.min()):
        raise ValueError("Invalid chronological ordering.")
    return actual
