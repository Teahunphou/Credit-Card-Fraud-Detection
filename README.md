

# Credit Card Fraud Detection

**An end-to-end machine learning application for detecting fraudulent credit card transactions using supervised classification.**

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.2-orange)
![Tests](https://img.shields.io/badge/Tests-12%20Passed-brightgreen)

## Overview

Credit Card Fraud Detection is an educational and research-oriented machine learning project designed to identify fraudulent transactions while minimizing unnecessary false alarms.

The project combines end-to-end machine learning experimentation, a reusable prediction engine, automated data preparation, automated tests, and an interactive Streamlit application.

The application uses a pretrained Random Forest model.

**No AWS account, cloud infrastructure, or model retraining is required.**

## Project Highlights

- 284,807 credit card transactions
- 492 fraudulent transactions
- 30 numerical input features
- Severe class imbalance analysis
- Chronological training, validation, and testing
- Time-aware cross-validation
- Multiple classification model comparisons
- Hyperparameter optimization
- Classification threshold optimization
- Pretrained Random Forest pipeline
- Prediction error analysis
- Feature importance analysis
- Modular Python architecture
- Automated testing
- Interactive Streamlit dashboard
- Single and batch transaction predictions

## Quick Start

| Usage Method | Description |
|---|---|
| Streamlit Dashboard | Interactive historical and batch predictions |
| Command-Line Interface | Generate predictions from compatible CSV files |
| Research Notebook | Explore and reproduce the machine learning experiments |

## Installation

### Step 1 — Install Required Software

Install the following software:

- [Python 3.14](https://www.python.org/downloads/)
- [Git](https://git-scm.com/downloads)
- [Visual Studio Code](https://code.visualstudio.com/) (optional)

The model was exported using Python 3.14.0 and Scikit-learn 1.7.2.

Matching library versions is important when loading the serialized model.

### Step 2 — Clone the Repository

Open Terminal or PowerShell and run:

```bash
git clone https://github.com/Teahunphou/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

### Step 3 — Create a Virtual Environment

On macOS or Linux:

```bash
python3.14 -m venv .venv
```

On Windows:

```powershell
py -3.14 -m venv .venv
```

### Step 4 — Activate the Virtual Environment

On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5 — Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The requirements file includes the core machine learning dependencies used during model development and serialization.

### Step 6 — Prepare the Historical Dataset

From the project root directory, run:

```bash
python prepare_data.py
```

The data preparation script automatically:

- Downloads the original dataset through KaggleHub.
- Loads and prepares transaction data.
- Creates chronological data partitions.
- Preserves transactions with identical timestamps within the same partition.
- Verifies the generated dataset partitions.
- Protects existing complete partitions against unnecessary overwriting.

The following files are generated locally:

| File | Transactions | Fraud Cases |
|---|---:|---:|
| data/train.csv | 199,364 | 384 |
| data/validation.csv | 42,719 | 56 |
| data/test.csv | 42,724 | 52 |

If you already have the original dataset, you can alternatively run:

```bash
python prepare_data.py --csv /path/to/creditcard.csv
```

Raw and prepared datasets are intentionally excluded from GitHub.

Dataset preparation requires network access and applicable Kaggle permissions when downloading the original dataset.

Historical data preparation is not required for compatible CSV-upload inference.

### Step 7 — Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

The automated tests are designed to verify:

- Dataset preparation and chronological splitting
- Feature validation and ordering
- Model loading and metadata compatibility
- Prediction functionality
- Invalid input handling
- Historical performance reproduction

All 12 automated tests successfully passed in 3.463 seconds
using a fresh GitHub clone and an independent Python virtual
environment on macOS.

### Step 8 — Launch the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed by Streamlit, normally:

http://localhost:8501

The application runs locally on your computer.

No AWS account or model retraining is required.

## Using the Application

The Streamlit dashboard provides four sections.

| Section | Description |
|---|---|
| Overview | Project objectives and dataset statistics |
| Prediction | Historical transaction and CSV-upload predictions |
| Performance | Evaluation metrics, model comparisons, and feature importance |
| Methodology | Machine learning workflow and research limitations |

### Option A — Historical Transaction Prediction

1. Prepare the historical dataset.
2. Launch the Streamlit application.
3. Select Prediction from the sidebar.
4. Choose Historical test transaction.
5. Select a transaction using its test dataset row number.
6. Review the predicted classification and fraud score.

The actual classification is displayed when available for retrospective evaluation.

### Option B — Batch CSV Prediction

1. Launch the Streamlit application.
2. Select Prediction.
3. Choose CSV upload.
4. Upload a compatible CSV containing the required input features.
5. Review the prediction results.
6. Download the generated predictions.

The application requires all 30 original model input features.

### Option C — Command-Line Prediction

Generate predictions directly without launching Streamlit:

```bash
python -m src.predict input.csv predictions.csv
```

For example, after preparing the historical dataset:

```bash
python -m src.predict data/test.csv predictions.csv
```

The output contains the original transaction information and additional prediction columns:

| Column | Description |
|---|---|
| Fraud_Score | Model-estimated fraud score |
| Predicted_Class | Predicted class: 0 or 1 |
| Prediction | Human-readable classification |

## Dataset

The project uses the ULB Credit Card Fraud Detection dataset.

[Download the original dataset from Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Attribute | Value |
|---|---:|
| Total Transactions | 284,807 |
| Legitimate Transactions | 284,315 |
| Fraudulent Transactions | 492 |
| Fraud Rate | 0.1727% |
| Input Features | 30 |
| Missing Values | 0 |
| Duplicate Records | 1,081 |

Duplicate records were retained in the original experiment.

### Dataset Partitions

| Partition | Transactions | Fraud Cases |
|---|---:|---:|
| Training | 199,364 | 384 |
| Validation | 42,719 | 56 |
| Testing | 42,724 | 52 |

The chronological splitting strategy preserves temporal ordering and keeps transactions with identical timestamps within the same partition.

## Input Features

| Feature | Description |
|---|---|
| Time | Seconds elapsed since the first recorded transaction |
| V1–V28 | Anonymized PCA-transformed numerical features |
| Amount | Transaction amount |
| Class | Actual classification, used for evaluation only |

The target variable Class is not supplied to the model as an input feature.

Ordinary credit card information cannot be converted into the original PCA features by this application.

## Machine Learning Methodology

The project follows an eight-phase machine learning methodology adapted from Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*.

1. Look at the Big Picture
2. Get the Data
3. Explore and Visualize the Data
4. Prepare the Data
5. Select and Train Machine Learning Models
6. Fine-Tune the Machine Learning Models
7. Analyze Errors and Draw Conclusions
8. Present and Document the Project

The following classification approaches were evaluated:

- Majority-Class Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest

Average Precision was selected as the primary evaluation metric due to severe class imbalance.

See the [research notebook](notebooks/Credit_Card_Fraud_Detection.ipynb) and [methodology documentation](docs/methodology.md) for additional information.

## Final Model

Random Forest was selected as the final classification model.

| Parameter | Value |
|---|---:|
| Number of Trees | 60 |
| Maximum Depth | 12 |
| Minimum Samples per Leaf | 1 |
| Random State | 42 |
| Classification Threshold | 0.36773651244553623 |
| Primary Metric | Average Precision |

The pretrained pipeline is stored in:

`models/random_forest_pipeline.joblib`

The exact classification threshold, feature names, hyperparameters, and environment configuration are stored in:

`models/metadata.json`

## Final Test Performance

The exported Random Forest model was evaluated on 42,724 historical test transactions.

| Metric | Test Score |
|---|---:|
| Accuracy | 99.95% |
| Precision | 88.10% |
| Recall | 71.15% |
| F1-Score | 0.7872 |
| Average Precision | 0.7533 |
| ROC-AUC | 0.9816 |

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 42,667 | 5 |
| Fraud | 15 | 37 |

The model detected 37 of 52 fraudulent transactions while generating five false alarms.

The latest local exported ranking metrics differ slightly from the original Colab experiment. The included experimental CSV files document the performance of the exported model.

## System Architecture

```mermaid
flowchart TD
    A[Kaggle Dataset] --> B[prepare_data.py]
    B --> C[src/data_loader.py]
    C --> D[Historical Data Partitions]
    D --> E[src/features.py]
    U[Compatible CSV Upload] --> E
    E --> F[src/predict.py]
    M[Random Forest Pipeline] --> F
    N[Model Metadata] --> F
    F --> G[Streamlit Dashboard]
    F --> H[CSV Prediction Results]
```

| Component | Responsibility |
|---|---|
| src/data_loader.py | Dataset acquisition and chronological splitting |
| src/features.py | Input feature validation and ordering |
| src/predict.py | Pretrained model loading and prediction |
| prepare_data.py | Automated dataset preparation |
| app.py | Interactive Streamlit application |
| models/ | Trained model and metadata |
| tests/ | Automated testing |
| results/ | Experimental results |
| notebooks/ | Machine learning research |
| docs/ | Technical documentation |

## Technologies

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| Matplotlib | Research visualization |
| Seaborn | Exploratory data visualization |
| KaggleHub | Dataset acquisition |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| unittest | Automated testing |
| Jupyter Notebook | Machine learning experimentation |
| GitHub | Source code management |

## Repository Structure

```text
Credit-Card-Fraud-Detection/
├── data/
│   └── README.md
├── docs/
│   ├── methodology.md
│   └── demo_guide.md
├── models/
│   ├── random_forest_pipeline.joblib
│   ├── metadata.json
│   ├── model_card.md
│   └── README.md
├── notebooks/
│   ├── Credit_Card_Fraud_Detection.ipynb
│   └── README.md
├── results/
│   ├── phase5/
│   ├── phase6/
│   ├── phase7/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── features.py
│   ├── predict.py
│   └── README.md
├── tests/
│   ├── test_data_loader.py
│   ├── test_features.py
│   ├── test_predict.py
│   └── README.md
├── .gitignore
├── app.py
├── prepare_data.py
├── python_version.txt
├── requirements.txt
└── README.md
```

## Troubleshooting

| Problem | Solution |
|---|---|
| Python command not found | Install Python 3.14 and verify the installation |
| ModuleNotFoundError | Activate the virtual environment and install requirements |
| Historical dataset missing | Run python prepare_data.py |
| Kaggle download failure | Download the original dataset and use the --csv argument |
| Model version mismatch | Install the specified Scikit-learn version |
| Missing prediction features | Provide all 30 required model input features |
| Partial dataset partitions | Back up and remove the incomplete partitions before preparing again |
| Streamlit command not found | Run python -m streamlit run app.py |

## Limitations

- Severe class imbalance.
- Historical dataset covers approximately two days.
- Restricted interpretability of anonymized PCA features.
- Duplicate records were retained.
- Fifteen fraudulent test transactions remained undetected.
- Test precision fell below the validation precision target of 90%.
- Fraud scores are not calibrated guarantees.
- No live financial system evaluation.
- Ordinary credit card information is insufficient for prediction.

## Development Status

- [x] End-to-end machine learning research
- [x] Exploratory data analysis
- [x] Data preprocessing
- [x] Classification model comparison
- [x] Hyperparameter optimization
- [x] Classification threshold optimization
- [x] Final model evaluation
- [x] Model serialization
- [x] Modular Python source code
- [x] Automated data preparation
- [x] Reusable prediction engine
- [x] Automated testing
- [x] Streamlit application
- [x] Technical documentation
- [x] Fresh GitHub installation verification
- [x] Complete automated test verification
- [x] Historical performance reproduction
- [x] Command-line batch prediction verification
- [x] Local Streamlit application verification
- [ ] Manual CSV-upload verification
- [ ] Manual prediction-download verification

## Final System Verification

Final system testing was conducted on November 29, 2026,
using a fresh GitHub clone and an independent Python
virtual environment on macOS.

### Verified Environment

| Component | Version |
|---|---|
| Python | 3.14.10 |
| Scikit-learn | 1.7.2 |
| NumPy | 2.3.4 |
| Pandas | 2.3.3 |
| Matplotlib | 3.10.7 |
| Joblib | 1.5.2 |
| Streamlit | 1.67.0 |
| KaggleHub | 1.0.3 |

### Automated Testing

| Test Module | Tests | Status |
|---|---:|---|
| test_data_loader.py | 3 | Passed |
| test_features.py | 4 | Passed |
| test_predict.py | 5 | Passed |
| **Total** | **12** | **Passed** |

All 12 automated tests passed in 3.463 seconds.

### System Verification Results

| Verification | Result |
|---|---|
| Fresh GitHub installation | Passed |
| Dependency compatibility | Passed |
| Data preparation | 284,807 transactions reproduced |
| Model loading | Passed |
| Feature validation | Passed |
| Historical performance reproduction | Passed |
| Batch prediction | 42,724 transactions processed |
| Flagged transactions | 42 |
| Streamlit application launch | Passed |
| Overview dashboard | Passed |
| Historical transaction prediction | Passed |
| Performance dashboard | Passed |
| Methodology dashboard | Passed |

The pretrained Random Forest model successfully reproduced
the documented historical test performance without retraining.

The application operates locally without AWS infrastructure
or cloud authentication.

CSV-upload and prediction-download functionality require
additional manual verification.

**Final automated testing result: 12/12 tests passed.**

## Future Improvements

- Evaluate additional classification algorithms.
- Investigate alternative class imbalance strategies.
- Evaluate probability calibration.
- Investigate cost-sensitive classification.
- Collect additional historical transaction datasets.
- Develop model monitoring and periodic retraining procedures.
- Implement continuous integration and automated testing.

## Additional Documentation

- [Research Notebook](notebooks/Credit_Card_Fraud_Detection.ipynb)
- [Dataset Documentation](data/README.md)
- [Machine Learning Methodology](docs/methodology.md)
- [Demonstration Guide](docs/demo_guide.md)
- [Model Card](models/model_card.md)
- [Experimental Results](results/README.md)

## References

1. Aurélien Géron. *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*. Third Edition, Chapter 2.
2. [ULB Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
3. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
4. [Streamlit Documentation](https://docs.streamlit.io/)

## Disclaimer

This project is intended for educational and research purposes only.

Predictions are statistical estimates and should not be used as the sole basis for financial decisions or automated transaction blocking.

Only load serialized model artifacts from trusted sources.

Third-party data remains subject to its original licensing and distribution conditions.
