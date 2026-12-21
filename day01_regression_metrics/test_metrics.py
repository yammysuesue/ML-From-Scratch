import unittest
import numpy as np
from . import metrics as m

y = [3, -0.5, 2, 7]
p = [2.5, 0, 2, 8]


class Metrics(unittest.TestCase):
    def test_mse(self):
        self.assertAlmostEqual(m.mse(y, p), 0.375)
        self.assertEqual(m.mse(y, y), 0)
        self.assertEqual(m.mse([1], [4]), 9)
        with self.assertRaises(ValueError):
            m.mse(y, np.array(y)[:, None])
        with self.assertRaises(ValueError):
            m.mse([], [])

    def test_mae(self):
        self.assertAlmostEqual(m.mae(y, p), 0.5)
        self.assertEqual(m.mae([1, 2], [2, 1]), 1)

    def test_rmse(self):
        self.assertAlmostEqual(m.rmse(y, p), 0.375**0.5)
        self.assertEqual(m.rmse([0, 0], [3, 4]), np.sqrt(12.5))

    def test_r2(self):
        self.assertAlmostEqual(m.r2(y, p), 1 - 1.5 / 29.1875)
        self.assertEqual(m.r2(y, y), 1)
        self.assertAlmostEqual(m.r2([0, 2], [2, 0]), -3)
        with self.assertRaises(ValueError):
            m.r2([1, 1], [1, 1])
