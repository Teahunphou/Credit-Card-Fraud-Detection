# Dataset

This directory stores the datasets used in the Credit Card Fraud Detection project.

## Data Source

The project uses the ULB Credit Card Fraud Detection dataset.

[Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Dataset Overview

| Attribute | Value |
|---|---:|
| Total Transactions | 284,807 |
| Legitimate Transactions | 284,315 |
| Fraudulent Transactions | 492 |
| Input Features | 30 |
| Fraud Rate | 0.1727% |

## Data Preparation

From the project root directory, run:

```bash
python prepare_data.py
```

The script downloads the dataset and generates the chronological data partitions locally.

## Generated Files

| File | Transactions | Fraud Cases |
|---|---:|---:|
| train.csv | 199,364 | 384 |
| validation.csv | 42,719 | 56 |
| test.csv | 42,724 | 52 |

## Data Storage

Raw and prepared datasets are intentionally excluded from the GitHub repository due to their large file sizes.

Users can regenerate these files through the automated data preparation script.

No model retraining is required to use the pretrained prediction system.

## Data Licensing

Third-party datasets remain subject to their original licensing and distribution conditions.
