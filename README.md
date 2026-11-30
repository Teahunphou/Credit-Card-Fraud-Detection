# Credit Card Fraud Detection

An end-to-end machine learning research project and local Streamlit prediction application. No AWS account or model retraining is required for inference.

## Quick start

Use Python 3.14.0 (the model export environment). From the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

On Windows activate with `.venv\Scripts\Activate.ps1`. Dataset preparation requires Kaggle access or `python prepare_data.py --csv /path/to/creditcard.csv`. CSV-upload inference does not require historical data preparation. The app runs locally at the URL printed by Streamlit.

CLI: `python -m src.predict input.csv predictions.csv`.

## Dataset and methodology

[ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions, 492 fraud (0.1727%), 30 predictors. Chronological split: train 199,364 / 384 fraud; validation 42,719 / 56 fraud; test 42,724 / 52 fraud. Tied timestamps remain together. See [methodology](docs/methodology.md) and the [research notebook](notebooks/Credit_Card_Fraud_Detection.ipynb).

## Frozen Random Forest results

| Metric | Test |
|---|---:|
| Accuracy | 99.95% |
| Precision | 88.10% |
| Recall | 71.15% |
| F1 | 0.7872 |
| Average Precision | 0.7533 |
| ROC-AUC | 0.9816 |

37 true positives, 15 missed fraud, 5 false alarms, 42,667 true negatives. The selected threshold is 0.36773651244553623. Latest local exported scores differ slightly from the original Colab experiment; the included CSVs are authoritative for this artifact.

## Architecture

- `prepare_data.py`: historical data acquisition and timestamp-safe partitions.
- `src/features.py`: original 30-feature schema and validation.
- `src/predict.py`: frozen model inference and CSV command line.
- `app.py`: Overview, Prediction, Performance and Methodology dashboard.
- `models/`: serialized pipeline, metadata and model card.
- `results/`: original exported experiment tables.
- `notebooks/`: eight-phase research notebook.
- `tests/`: unit and historical reproduction tests.
- `docs/`: methodology and demonstration guide.

## Limitations

Requires Time, Amount and compatible original V1–V28 PCA features; ordinary card details cannot be converted into these features by this project. Research only, not a live banking or automated blocking system. Historical dataset spans about two days; duplicates were retained. Test precision falls below the validation target of 90%. Scores are not calibrated guarantees. Raw datasets are excluded and remain subject to their original terms. Only load trusted serialized artifacts.

## Verification status

The original local notebook verified serialization and prediction consistency. The packaged application requires a fresh installation and historical reproduction test before claiming end-to-end verification. See [model card](models/model_card.md) and [demo guide](docs/demo_guide.md).

## References

- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd ed., Chapter 2.
- [ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [Scikit-learn](https://scikit-learn.org/stable/)
