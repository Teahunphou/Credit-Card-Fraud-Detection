import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from .features import FEATURES, validate_features
from .data_loader import ROOT

class FraudPredictor:
    def __init__(self, model_dir=ROOT / "models"):
        model_dir = Path(model_dir)
        self.metadata = json.loads((model_dir / "metadata.json").read_text())
        if self.metadata["sklearn_version"] != sklearn.__version__:
            raise RuntimeError(f"Install scikit-learn=={self.metadata['sklearn_version']} before loading the model.")
        self.threshold = float(self.metadata["threshold"])
        if not 0 < self.threshold < 1 or self.metadata["feature_names"] != FEATURES:
            raise ValueError("Invalid model metadata.")
        # Only load the trusted artifact bundled with this project.
        self.model = joblib.load(model_dir / "random_forest_pipeline.joblib")
        if list(self.model.feature_names_in_) != FEATURES or list(self.model.classes_) != [0, 1]:
            raise ValueError("Model and metadata are inconsistent.")

    def predict(self, frame):
        x = validate_features(frame)
        scores = self.model.predict_proba(x)[:, 1]
        labels = (scores >= self.threshold).astype(int)
        result = frame.copy()
        result["Fraud_Score"] = scores
        result["Predicted_Class"] = labels
        result["Prediction"] = np.where(labels == 1, "Flagged as fraud", "Predicted legitimate")
        return result

def main():
    parser = argparse.ArgumentParser(description="Predict compatible CSV transactions without retraining.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must differ.")
    result = FraudPredictor().predict(pd.read_csv(args.input))
    result.to_csv(args.output, index=False)
    print(f"{len(result)} predictions; {result.Predicted_Class.sum()} flagged.")

if __name__ == "__main__":
    main()
