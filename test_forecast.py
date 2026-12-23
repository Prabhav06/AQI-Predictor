import unittest
from Plot_AQI import daily_means
from forecast import features, benchmark
import pandas as pd


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame(dict(city='A', date=pd.date_range('2020-01-01', periods=60), pm25=range(60)))

    def test_missing_hours(self):
        result = daily_means([10]*18+['NoData']*6+[3]*4)
        self.assertEqual(result[0],10)
        self.assertTrue(pd.isna(result[1]))

    def test_gap(self):
        self.assertNotIn(19,features(self.raw.drop(index=20)).pm25.values)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            features(pd.concat([self.raw,self.raw]))

    def test_baseline(self):
        self.assertEqual(benchmark(self.raw).persistence_mae.iloc[0],1)
