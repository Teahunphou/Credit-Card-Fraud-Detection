# Model card — Random Forest

**Intended use:** educational retrospective fraud detection and compatible CSV inference, not production decisions.

**Training:** 199,364 chronological training transactions (384 fraud); 42,719 validation transactions (56 fraud). **Test:** 42,724 transactions (52 fraud).

**Configuration:** 60 trees, max depth 12, min samples leaf 1, random state 42. Threshold 0.36773651244553623 selected using validation data. See metadata.json for exact feature order and serialization environment.

**Latest exported model:** AP 0.7533, ROC-AUC 0.9816, precision 0.8810, recall 0.7115, F1 0.7872. 37 true positives, 15 false negatives, 5 false positives, 42,667 true negatives.

**Limitations:** severe imbalance, anonymized PCA features, two-day historical sample, duplicate records retained, uncalibrated scores, precision target not met on holdout. No live validation or fairness assessment. Only load trusted serialized files.
