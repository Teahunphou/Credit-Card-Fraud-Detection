import unittest
import pandas as pd
from src.features import FEATURES
from src.data_loader import chronological_split, validate_dataset

class DataTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([[0]*30 for _ in range(100)], columns=FEATURES)
        self.frame["Time"] = [i//3 for i in range(100)]
        self.frame["Class"] = 0
    def test_split(self):
        a,b,c = chronological_split(self.frame.iloc[::-1])
        self.assertEqual(sum(map(len,(a,b,c))), 100)
        self.assertLess(a.Time.max(), b.Time.min())
        self.assertLess(b.Time.max(), c.Time.min())
    def test_duplicates_retained(self):
        self.assertEqual(len(validate_dataset(self.frame)), 100)
    def test_invalid_label(self):
        self.frame.loc[0,"Class"] = 2
        with self.assertRaises(ValueError): validate_dataset(self.frame)
