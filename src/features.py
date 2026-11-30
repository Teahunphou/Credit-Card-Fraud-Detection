import numpy as np
import pandas as pd

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]

def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the original PCA inputs in training order; never use Class."""
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Input must contain rows and unique column names.")
    missing = [name for name in FEATURES if name not in frame]
    if missing:
        raise ValueError(f"Missing features: {', '.join(missing)}")
    x = frame[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Inputs must be finite numbers.")
    if (x[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Time and Amount must be nonnegative.")
    return x
