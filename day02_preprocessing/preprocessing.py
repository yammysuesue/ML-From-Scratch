"""Day 2. Use NumPy only. Scale each feature independently."""
import numpy as np


def zscore_standardize(X):
    """
    Exercise 05. Z-score Standardization.

    Standardize each feature of a two-dimensional array so that every
    non-constant feature has mean 0 and population standard deviation 1.

    For feature j with n observations,

        mu_j    = (1 / n) * sum_i X[i, j]
        sigma_j = sqrt( (1 / n) * sum_i (X[i, j] - mu_j)^2 )
        Z[i, j] = (X[i, j] - mu_j) / sigma_j    if sigma_j > 0
        Z[i, j] = 0                             if sigma_j = 0

    Use the population standard deviation, which divides by n.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Two-dimensional numerical data. Rows are observations.
        Columns are features.

    Returns
    -------
    Z : ndarray of shape (n_samples, n_features)
        Standardized features with the same shape as X.
        The original input must not be modified.

    Examples
    --------
    >>> X = [[1.0, 2.0],
    ...      [3.0, 4.0],
    ...      [5.0, 6.0]]
    >>> zscore_standardize(X)
    array([[-1.22474487, -1.22474487],
           [ 0.        ,  0.        ],
           [ 1.22474487,  1.22474487]])

    Constraints
    -----------
    - Use NumPy only.
    - Transform each feature independently.
    - Preserve the input shape.
    - Do not modify the original input.
    - Map constant features to zero.
    - Reject empty arrays and inputs that are not two-dimensional.
    - Require a vectorized implementation.
    - Raise ValueError for invalid inputs.
    """
    # Time Complexity: O(n*d) to compute column statistics and scale n rows by d features.
    # Space Complexity: O(n*d) extra for the input copy and centered values,
    # plus O(d) for column statistics and the mask, excluding the output.
    arr = np.array(X, dtype=float, copy=True)
    
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("Input must be a non-empty two-dimensional array")
    mu = arr.mean(axis=0)
    sigma = arr.std(axis=0)
    is_constant = (np.ptp(arr, axis=0) == 0)

    out = np.zeros_like(arr, dtype=float)
    np.divide(arr - mu, sigma, out=out, where=~is_constant)
    return out

    


def minmax_normalize(X):
    """
    Exercise 06. Min-Max Normalization.

    Rescale each feature of a two-dimensional array onto the interval
    [0, 1] using that feature's minimum and maximum.

    For feature j,

        min_j   = min_i X[i, j]
        max_j   = max_i X[i, j]
        N[i, j] = (X[i, j] - min_j) / (max_j - min_j)    if max_j > min_j
        N[i, j] = 0                                      if max_j = min_j

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Two-dimensional numerical data. Rows are observations.
        Columns are features.

    Returns
    -------
    N : ndarray of shape (n_samples, n_features)
        Normalized features with the same shape as X.
        The original input must not be modified.

    Examples
    --------
    >>> X = [[1.0, 10.0],
    ...      [3.0, 10.0],
    ...      [5.0, 20.0]]
    >>> minmax_normalize(X)
    array([[0.0, 0.0],
           [0.5, 0.0],
           [1.0, 1.0]])

    Constraints
    -----------
    - Use NumPy only.
    - Transform each feature independently.
    - Preserve the input shape.
    - Do not modify the original input.
    - Map constant features to zero.
    - Reject empty arrays and inputs that are not two-dimensional.
    - Require a vectorized implementation.
    - Raise ValueError for invalid inputs.
    """
    # Time Complexity: O(n*d) to find column extrema and scale n rows by d features.
    # Space Complexity: O(n*d) extra for the input copy and shifted values,
    # plus O(d) for column extrema, ranges and the mask, excluding the output.

    arr = np.array(X, dtype=float, copy=True)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("Input must be a non-empty two-dimensional array")
    
    min_vals = arr.min(axis=0)
    max_vals = arr.max(axis=0)
    denom = max_vals - min_vals

    out = np.zeros_like(arr, dtype=float)
    np.divide(arr - min_vals, denom, out=out, where=denom > 0)
    return out