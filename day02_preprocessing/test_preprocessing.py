import unittest
import numpy as np
from numpy.testing import assert_allclose
from . import preprocessing as p


ZSCORE_EXAMPLE = np.array(
    [[1.0, 2.0],
     [3.0, 4.0],
     [5.0, 6.0]]
)
ZSCORE_EXPECTED = np.array(
    [[-np.sqrt(1.5), -np.sqrt(1.5)],
     [0.0, 0.0],
     [np.sqrt(1.5), np.sqrt(1.5)]]
)

MINMAX_EXAMPLE = np.array(
    [[1.0, 10.0],
     [3.0, 10.0],
     [5.0, 20.0]]
)
MINMAX_EXPECTED = np.array(
    [[0.0, 0.0],
     [0.5, 0.0],
     [1.0, 1.0]]
)


class ZScoreStandardize(unittest.TestCase):
    def test_standard_example(self):
        result = p.zscore_standardize(ZSCORE_EXAMPLE)
        assert_allclose(result, ZSCORE_EXPECTED)

    def test_integer_input(self):
        result = p.zscore_standardize([[1, 2], [3, 4], [5, 6]])
        assert_allclose(result, ZSCORE_EXPECTED)

    def test_negative_and_zero_values(self):
        X = np.array(
            [[-2.0, 0.0],
             [0.0, 2.0],
             [2.0, 4.0]]
        )
        assert_allclose(p.zscore_standardize(X), ZSCORE_EXPECTED)

    def test_constant_feature_maps_to_zero(self):
        X = np.array(
            [[1.0, 2.0],
             [3.0, 2.0],
             [5.0, 2.0]]
        )
        expected = np.array(
            [[-np.sqrt(1.5), 0.0],
             [0.0, 0.0],
             [np.sqrt(1.5), 0.0]]
        )
        assert_allclose(p.zscore_standardize(X), expected)

    def test_all_constant_features(self):
        X = np.array([[4.0, -1.0], [4.0, -1.0], [4.0, -1.0]])
        assert_allclose(p.zscore_standardize(X), np.zeros_like(X))

    def test_single_row_is_constant_per_feature(self):
        X = np.array([[3.0, -8.0, 0.0]])
        result = p.zscore_standardize(X)
        self.assertEqual(result.shape, X.shape)
        assert_allclose(result, np.zeros_like(X, dtype=float))

    def test_single_feature_column(self):
        X = np.array([[1.0], [3.0], [5.0]])
        expected = np.array([[-np.sqrt(1.5)], [0.0], [np.sqrt(1.5)]])
        result = p.zscore_standardize(X)
        self.assertEqual(result.shape, (3, 1))
        assert_allclose(result, expected)

    def test_nonconstant_features_have_zero_mean_and_unit_population_std(self):
        result = p.zscore_standardize(ZSCORE_EXAMPLE)
        assert_allclose(result.mean(axis=0), np.zeros(2), atol=1e-12)
        assert_allclose(result.std(axis=0, ddof=0), np.ones(2), atol=1e-12)

    def test_shape_consistency(self):
        X = np.arange(12, dtype=float).reshape(4, 3)
        result = p.zscore_standardize(X)
        self.assertEqual(result.shape, X.shape)
        self.assertEqual(result.ndim, 2)

    def test_does_not_modify_input(self):
        X = ZSCORE_EXAMPLE.copy()
        original = X.copy()
        result = p.zscore_standardize(X)
        assert_allclose(X, original)
        self.assertIsNot(result, X)

    def test_large_offset_values_remain_finite(self):
        X = np.array(
            [[1.0e12, 1.0e12 + 1.0],
             [1.0e12 + 2.0, 1.0e12 + 3.0],
             [1.0e12 + 4.0, 1.0e12 + 5.0]]
        )
        result = p.zscore_standardize(X)
        self.assertTrue(np.isfinite(result).all())
        assert_allclose(result, ZSCORE_EXPECTED, rtol=1e-5, atol=1e-5)

    def test_rejects_empty_arrays(self):
        with self.assertRaises(ValueError):
            p.zscore_standardize(np.empty((0, 3)))
        with self.assertRaises(ValueError):
            p.zscore_standardize(np.empty((3, 0)))
        with self.assertRaises(ValueError):
            p.zscore_standardize(np.empty((0, 0)))

    def test_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            p.zscore_standardize(np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            p.zscore_standardize(np.ones((2, 2, 2)))
        with self.assertRaises(ValueError):
            p.zscore_standardize(3.0)


class MinMaxNormalize(unittest.TestCase):
    def test_standard_example(self):
        result = p.minmax_normalize(MINMAX_EXAMPLE)
        assert_allclose(result, MINMAX_EXPECTED)

    def test_integer_input(self):
        result = p.minmax_normalize([[1, 10], [3, 10], [5, 20]])
        assert_allclose(result, MINMAX_EXPECTED)

    def test_negative_and_zero_values(self):
        X = np.array(
            [[-2.0, 0.0],
             [0.0, 2.0],
             [2.0, 4.0]]
        )
        expected = np.array(
            [[0.0, 0.0],
             [0.5, 0.5],
             [1.0, 1.0]]
        )
        assert_allclose(p.minmax_normalize(X), expected)

    def test_constant_feature_maps_to_zero(self):
        result = p.minmax_normalize(MINMAX_EXAMPLE)
        assert_allclose(result[:, 1], np.array([0.0, 0.0, 1.0]))
        X = np.array(
            [[1.0, 7.0],
             [3.0, 7.0],
             [5.0, 7.0]]
        )
        expected = np.array(
            [[0.0, 0.0],
             [0.5, 0.0],
             [1.0, 0.0]]
        )
        assert_allclose(p.minmax_normalize(X), expected)

    def test_all_constant_features(self):
        X = np.array([[4.0, -1.0], [4.0, -1.0]])
        assert_allclose(p.minmax_normalize(X), np.zeros_like(X))

    def test_single_row_is_constant_per_feature(self):
        X = np.array([[3.0, -8.0, 0.0]])
        result = p.minmax_normalize(X)
        self.assertEqual(result.shape, X.shape)
        assert_allclose(result, np.zeros_like(X, dtype=float))

    def test_single_feature_column(self):
        X = np.array([[1.0], [3.0], [5.0]])
        expected = np.array([[0.0], [0.5], [1.0]])
        result = p.minmax_normalize(X)
        self.assertEqual(result.shape, (3, 1))
        assert_allclose(result, expected)

    def test_nonconstant_features_span_unit_interval(self):
        X = np.array(
            [[-4.0, 2.0],
             [0.0, 2.0],
             [4.0, 10.0]]
        )
        result = p.minmax_normalize(X)
        assert_allclose(result.min(axis=0), np.array([0.0, 0.0]))
        assert_allclose(result.max(axis=0), np.array([1.0, 1.0]))
        self.assertTrue(np.all(result >= 0.0))
        self.assertTrue(np.all(result <= 1.0))

    def test_shape_consistency(self):
        X = np.arange(12, dtype=float).reshape(4, 3)
        result = p.minmax_normalize(X)
        self.assertEqual(result.shape, X.shape)
        self.assertEqual(result.ndim, 2)

    def test_does_not_modify_input(self):
        X = MINMAX_EXAMPLE.copy()
        original = X.copy()
        result = p.minmax_normalize(X)
        assert_allclose(X, original)
        self.assertIsNot(result, X)

    def test_large_offset_values_remain_finite(self):
        X = np.array(
            [[1.0e12, 1.0e12 + 1.0],
             [1.0e12 + 2.0, 1.0e12 + 3.0],
             [1.0e12 + 4.0, 1.0e12 + 5.0]]
        )
        expected = np.array(
            [[0.0, 0.0],
             [0.5, 0.5],
             [1.0, 1.0]]
        )
        result = p.minmax_normalize(X)
        self.assertTrue(np.isfinite(result).all())
        assert_allclose(result, expected, rtol=1e-5, atol=1e-5)

    def test_rejects_empty_arrays(self):
        with self.assertRaises(ValueError):
            p.minmax_normalize(np.empty((0, 3)))
        with self.assertRaises(ValueError):
            p.minmax_normalize(np.empty((3, 0)))
        with self.assertRaises(ValueError):
            p.minmax_normalize(np.empty((0, 0)))

    def test_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            p.minmax_normalize(np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            p.minmax_normalize(np.ones((2, 2, 2)))
        with self.assertRaises(ValueError):
            p.minmax_normalize(3.0)
