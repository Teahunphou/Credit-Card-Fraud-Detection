# Methodology

Eight-phase workflow adapted from Aurélien Géron, *Hands-On Machine Learning*, 3rd edition, Chapter 2.

1. Define binary fraud detection and Average Precision as the primary metric.
2. Obtain ULB Kaggle data; retain duplicates and split chronologically at approximately 70/15/15%, keeping tied timestamps together.
3. Explore training data only; inspect imbalance, amount distributions, temporal patterns and correlations.
4. Scale Logistic Regression inputs and log-transform Amount; preserve tree model inputs unchanged.
5. Compare majority baseline, Logistic Regression, Decision Tree and Random Forest.
6. Tune with three expanding chronological folds and select a validation threshold maximizing recall subject to precision ≥ 90%.
7. Freeze model and threshold, evaluate the independent historical test partition and analyze errors.
8. Export fitted pipeline, configuration and results.

The local exported Random Forest has 60 trees, depth 12, minimum leaf size 1 and threshold 0.36773651244553623. The dataset spans approximately two days; 1,081 exact duplicate rows were retained. The 30 inputs include anonymized PCA components whose original transformation is not supplied. Historical performance is not evidence of live banking suitability. Test precision (88.10%) falls below the validation target. Scores are not established as calibrated probabilities.
