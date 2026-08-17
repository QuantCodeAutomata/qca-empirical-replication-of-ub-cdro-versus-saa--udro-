"""Conditioning-set utilities for the UB-CDRO replication.

The conditioning set is the closed L1 ball

    N = {x ∈ R^3 : ||x - x0||_1 <= 1.2}

centred at x0 = (0.1, 0.1, 0.0) with radius 1.2.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

X0: np.ndarray = np.array([0.1, 0.1, 0.0])
"""Conditioning centre x0."""

RADIUS: float = 1.2
"""L1 radius of the conditioning set."""


# ---------------------------------------------------------------------------
# Core predicates and distances
# ---------------------------------------------------------------------------

def in_conditioning_set(X: np.ndarray) -> np.ndarray:
    """Indicate which rows of X fall inside the L1 conditioning ball.

    Parameters
    ----------
    X : np.ndarray
        Shape (N, 3).  Each row is one observation [x1, x2, x3].

    Returns
    -------
    np.ndarray
        Boolean array of shape (N,).  Entry i is True iff
        ||X[i] - x0||_1 <= RADIUS.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    l1 = np.sum(np.abs(X - X0), axis=1)
    return l1 <= RADIUS


def boundary_distance(X: np.ndarray) -> np.ndarray:
    """Compute each row's absolute distance from the L1 ball boundary.

    .. math::
        d_i = \\bigl| \\|X_i - x_0\\|_1 - 1.2 \\bigr|

    Parameters
    ----------
    X : np.ndarray
        Shape (N, 3).

    Returns
    -------
    np.ndarray
        Shape (N,).  Zero on the boundary, positive on either side.
    """
    # Custom — Context7 found no library equivalent for signed distance to an
    # L1 ball boundary in this context.
    X = np.atleast_2d(np.asarray(X, dtype=float))
    l1 = np.sum(np.abs(X - X0), axis=1)
    return np.abs(l1 - RADIUS)


def split_samples(
    X: np.ndarray, Y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition (X, Y) into outside and inside the conditioning set.

    Parameters
    ----------
    X : np.ndarray
        Shape (N, 3).
    Y : np.ndarray
        Shape (N, 6).

    Returns
    -------
    X_out : np.ndarray
        Rows of X outside N.
    Y_out : np.ndarray
        Corresponding rows of Y.
    X_in : np.ndarray
        Rows of X inside N.
    Y_in : np.ndarray
        Corresponding rows of Y.
    inside_mask : np.ndarray
        Boolean array of shape (N,); True for rows inside N.
    """
    inside_mask = in_conditioning_set(X)
    outside_mask = ~inside_mask
    return (
        X[outside_mask],
        Y[outside_mask],
        X[inside_mask],
        Y[inside_mask],
        inside_mask,
    )
