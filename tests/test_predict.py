import unittest
import numpy as np
import pandas as pd
from src.features import FEATURES
from src.predict import FraudPredictor
from src.data_loader import DATA, ROOT
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix

class PredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FraudPredictor()
        cls.frame = pd.DataFrame([[0]*30,[1]*30], columns=FEATURES)
    def test_metadata(self):
        self.assertEqual(self.engine.threshold, 0.36773651244553623)
    def test_batch_single(self):
        a = self.engine.predict(self.frame)
        b = self.engine.predict(self.frame.iloc[[0]])
        self.assertAlmostEqual(a.Fraud_Score.iloc[0], b.Fraud_Score.iloc[0])
        self.assertTrue(a.Fraud_Score.between(0,1).all())
    def test_threshold_and_label_exclusion(self):
        a = self.engine.predict(self.frame.assign(Class=1))
        b = self.engine.predict(self.frame.assign(Class=0))
        np.testing.assert_allclose(a.Fraud_Score,b.Fraud_Score)
        np.testing.assert_array_equal(a.Predicted_Class, a.Fraud_Score >= self.engine.threshold)
    def test_missing_input(self):
        with self.assertRaises(ValueError): self.engine.predict(self.frame.drop(columns="V28"))
    @unittest.skipUnless((DATA / "test.csv").exists(), "Run prepare_data.py for historical reproduction")
    def test_historical_reproduction(self):
        frame = pd.read_csv(DATA / "test.csv")
        result = self.engine.predict(frame)
        self.assertEqual(confusion_matrix(frame.Class,result.Predicted_Class,labels=[0,1]).tolist(), [[42667,5],[15,37]])
        metrics = pd.read_csv(ROOT / "results/phase7/final_test_metrics.csv").set_index("Metric")["Test Score"]
        self.assertAlmostEqual(average_precision_score(frame.Class,result.Fraud_Score),metrics["Average Precision"],places=4)
        self.assertAlmostEqual(roc_auc_score(frame.Class,result.Fraud_Score),metrics["ROC-AUC"],places=4)
