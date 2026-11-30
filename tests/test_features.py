import unittest
import numpy as np
import pandas as pd
from src.features import FEATURES, validate_features

class FeaturesTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([[0]*30], columns=FEATURES)
    def test_order_and_target_exclusion(self):
        self.frame["Class"] = 1
        self.assertEqual(list(validate_features(self.frame.iloc[:, ::-1])), FEATURES)
    def test_missing(self):
        with self.assertRaises(ValueError): validate_features(self.frame.drop(columns="V1"))
    def test_nonfinite(self):
        self.frame = self.frame.astype(float)
        self.frame.loc[0, "V1"] = np.inf
        with self.assertRaises(ValueError): validate_features(self.frame)
    def test_negative_amount(self):
        self.frame.loc[0, "Amount"] = -1
        with self.assertRaises(ValueError): validate_features(self.frame)
