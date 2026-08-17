"""Distortion risk measures and loss functions for the UB-CDRO replication.

Distortion functions
--------------------
h1(x) = x²                          (convex)
h2(x) = (e^x − 1) / (e − 1)        (convex, maps [0,1]→[0,1])

Loss functions
--------------
ell_linear(z) = −z                   (Lipschitz constant L = 1)
ell_pwl(z)    = max(−z, −2z + 78.2) (Lipschitz constant L = 2)

.. note::
    The piecewise-linear breakpoint **78.2** is a documented assumption:
    it approximates the mean portfolio return E[Y·α] for the uniform
    portfolio α = (1/6, …, 1/6) conditioned on x0 = (0.1, 0.1, 0.0).

Distortion risk
---------------
Given losses r_1, …, r_N with probability weights p_1, …, p_N (summing to 1),
sort in ascending order to get r_(1) ≤ … ≤ r_(N).  Let

    F_i = Σ_{j=1}^{i} p_{(j)}   (cumulative probability at sorted index i)

Then the distortion weight for rank i is

    p̄_i = h(F_i) − h(F_{i−1}),   F_0 = 0

and the distortion risk is

    ρ^h = Σ_i p̄_i · r_(i).

This is the discrete analogue of the Choquet integral with distortion h.
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Mathematical constants
# ---------------------------------------------------------------------------

_E: float = math.e


# ---------------------------------------------------------------------------
# Distortion functions
# ---------------------------------------------------------------------------

def h1(x: np.ndarray) -> np.ndarray:
    """Quadratic distortion h1(x) = x².

    Parameters
    ----------
    x : np.ndarray
        Values in [0, 1]; any shape.

    Returns
    -------
    np.ndarray
        Same shape as *x*.
    """
    x = np.asarray(x, dtype=float)
    return x ** 2


def h2(x: np.ndarray) -> np.ndarray:
    """Exponential distortion h2(x) = (e^x − 1) / (e − 1).

    Maps [0, 1] to [0, 1] with h2(0) = 0 and h2(1) = 1.

    Parameters
    ----------
    x : np.ndarray
        Values in [0, 1]; any shape.

    Returns
    -------
    np.ndarray
        Same shape as *x*.
    """
    x = np.asarray(x, dtype=float)
    return (np.exp(x) - 1.0) / (_E - 1.0)


def dh1_sup() -> float:
    """Supremum of the left-derivative of h1 on [0, 1].

    h1'(x) = 2x, maximised at x = 1, giving ||h1'_−||_∞ = 2.

    Returns
    -------
    float
    """
    return 2.0


def dh2_sup() -> float:
    """Supremum of the left-derivative of h2 on [0, 1].

    h2'(x) = e^x / (e − 1), maximised at x = 1, giving
    ||h2'_−||_∞ = e / (e − 1).

    Returns
    -------
    float
    """
    return _E / (_E - 1.0)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def loss_linear(z: np.ndarray) -> np.ndarray:
    """Linear loss ell(z) = −z.

    Parameters
    ----------
    z : np.ndarray
        Portfolio returns; any shape.

    Returns
    -------
    np.ndarray
        Same shape as *z*.
    """
    return -np.asarray(z, dtype=float)


def loss_pwl(z: np.ndarray) -> np.ndarray:
    """Convex piecewise-linear loss ell(z) = max(−z, −2z + 78.2).

    The two linear pieces meet at z = 78.2:
    * For z < 78.2 the steeper piece −2z + 78.2 dominates.
    * For z ≥ 78.2 the shallower piece −z dominates.

    .. note::
        **Documented assumption** – the breakpoint 78.2 is chosen to
        equal the approximate conditional mean return of the uniform
        portfolio at x0 = (0.1, 0.1, 0.0).  The Lipschitz constant
        of this loss is 2.

    Parameters
    ----------
    z : np.ndarray
        Portfolio returns; any shape.

    Returns
    -------
    np.ndarray
        Same shape as *z*.
    """
    # Custom — Context7 found no library equivalent for this paper-specific
    # piecewise-linear loss with heterogeneous slopes.
    z = np.asarray(z, dtype=float)
    return np.maximum(-z, -2.0 * z + 78.2)


def loss_lipschitz(loss_name: str) -> float:
    """Return the Lipschitz constant for a named loss function.

    Parameters
    ----------
    loss_name : str
        One of ``'linear'`` or ``'pwl'``.

    Returns
    -------
    float
        Lipschitz constant.

    Raises
    ------
    ValueError
        If *loss_name* is not recognised.
    """
    _table = {"linear": 1.0, "pwl": 2.0}
    if loss_name not in _table:
        raise ValueError(
            f"Unknown loss '{loss_name}'. Choose from {sorted(_table)}."
        )
    return _table[loss_name]


# ---------------------------------------------------------------------------
# Distortion risk computation
# ---------------------------------------------------------------------------

def distortion_risk(
    losses: np.ndarray,
    probs: np.ndarray,
    h_func,
) -> float:
    """Compute the distortion risk for arbitrary probability weights.

    Sorts *losses* in ascending order and applies the Choquet-integral
    formula with distortion *h_func*:

    .. math::
        \\rho^h = \\sum_{i=1}^{N} \\bar{p}_i \\, r_{(i)}, \\quad
        \\bar{p}_i = h(F_i) - h(F_{i-1}),\\quad
        F_i = \\sum_{j=1}^{i} p_{(j)}.

    This is equivalent to the Abel/summation-by-parts form stated in the
    paper:

    .. math::
        \\rho^h = r_{(N)} + \\sum_{k=1}^{N-1} h(F_k)
                  \\bigl(r_{(k)} - r_{(k+1)}\\bigr).

    Parameters
    ----------
    losses : np.ndarray
        Shape (N,).  Realised losses r_i = ell(Y_i^T α).
    probs : np.ndarray
        Shape (N,).  Non-negative probability weights summing to 1.
    h_func : callable
        Distortion function mapping [0, 1] → [0, 1].

    Returns
    -------
    float
        Distortion risk value ρ^h.
    """
    # Custom — Context7 found no library equivalent for the discrete Choquet
    # integral with an arbitrary distortion function and non-uniform weights.
    losses = np.asarray(losses, dtype=float)
    probs = np.asarray(probs, dtype=float)
    idx = np.argsort(losses)
    r_sorted = losses[idx]
    p_sorted = probs[idx]
    cumprobs = np.cumsum(p_sorted)
    cumprobs_prev = np.empty_like(cumprobs)
    cumprobs_prev[0] = 0.0
    cumprobs_prev[1:] = cumprobs[:-1]
    pbar = h_func(cumprobs) - h_func(cumprobs_prev)
    return float(np.dot(pbar, r_sorted))


def empirical_distortion_risk(losses: np.ndarray, h_func) -> float:
    """Distortion risk under equal probability weights 1/N.

    Convenience wrapper around :func:`distortion_risk` that assigns weight
    1/N to each observation.

    Parameters
    ----------
    losses : np.ndarray
        Shape (N,).
    h_func : callable
        Distortion function.

    Returns
    -------
    float
    """
    losses = np.asarray(losses, dtype=float)
    N = len(losses)
    return distortion_risk(losses, np.full(N, 1.0 / N), h_func)


def distortion_weights(N: int, h_func) -> np.ndarray:
    """Distortion weights p̄_i for uniform probabilities 1/N.

    The weights are returned in the order corresponding to the *sorted*
    (ascending) loss sequence.  That is, p̄_i is the weight assigned to the
    i-th smallest loss.

    Parameters
    ----------
    N : int
        Sample size.
    h_func : callable
        Distortion function.

    Returns
    -------
    np.ndarray
        Shape (N,), non-negative, summing to h(1) = 1.
    """
    # Custom — Context7 found no library equivalent; discrete distortion
    # weights from a cumulative distortion function evaluated on a uniform grid.
    cumprobs = np.arange(1, N + 1, dtype=float) / N
    cumprobs_prev = np.arange(0, N, dtype=float) / N
    return h_func(cumprobs) - h_func(cumprobs_prev)
