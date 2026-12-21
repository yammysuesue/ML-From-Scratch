"""Day 1. Use NumPy only. Return one float per metric."""
import numpy as np


def paired(y_true, y_pred):
    """Validate two vectors of length n.

    Conversion costs O(n) time and space in the worst case, but O(1)
    when both inputs are already NumPy arrays of the requested dtype.
    """
    y, p = (np.asarray(a, dtype=float) for a in (y_true, y_pred))
    if y.ndim != 1 or y.shape != p.shape or y.size == 0:
        raise ValueError("Expected two nonempty vectors of equal length")
    return y, p


def mse(y_true, y_pred):
    """Mean squared error.

    Time: O(n) to subtract, square, and average n residuals.
    Extra space: O(n) for the residuals and their squares.
    """
    y, p = paired(y_true, y_pred)
    diff = y - p
    return np.mean(diff ** 2)


def mae(y_true, y_pred):
    """Mean absolute error.

    Time: O(n) to subtract, take absolute values, and average.
    Extra space: O(n) for the residuals and their absolute values.
    """
    y, p = paired(y_true, y_pred)
    diff = y - p
    return np.mean(np.abs(diff))


def rmse(y_true, y_pred):
    """Root mean squared error.

    Time and extra space: O(n) from mse; the scalar square root adds O(1).
    """
    return np.sqrt(mse(y_true, y_pred))


def r2(y_true, y_pred):
    """Return 1 - SSE / SST. Raise ValueError for constant targets.

    Time: O(n) for a fixed number of passes over the vectors.
    Extra space: O(n) for temporary residual and centered arrays.
    """
    y, p = paired(y_true, y_pred)
    if np.ptp(y) == 0.0:
        raise ValueError("Constant y values")

    sse = np.sum((y - p) ** 2)
    sst = np.sum((y - np.mean(y)) ** 2)
    return float(1.0 - sse / sst)
