"""Data Generating Process (DGP) for the UB-CDRO replication.

All distributional parameters are taken directly from the paper.  The
lower-triangular Cholesky factor L is a documented assumption because the
paper does not supply the exact matrix; see ``get_L`` for details.

The conditioning set is the L1 ball
    N = {x : ||x - x0||_1 <= 1.2}
with x0 = (0.1, 0.1, 0.0).
"""

from __future__ import annotations

import warnings

import numpy as np

# ---------------------------------------------------------------------------
# Module-level constants (conditioning geometry, kept here so dgp is
# self-contained; mirrored in conditioning.py for the public API)
# ---------------------------------------------------------------------------
_X0 = np.array([0.1, 0.1, 0.0])
_RADIUS = 1.2


# ---------------------------------------------------------------------------
# Fixed parameters
# ---------------------------------------------------------------------------

def get_L() -> np.ndarray:
    """Return the 6×6 lower-triangular Cholesky factor L.

    .. note::
        **Documented assumption** – the paper specifies the covariance
        structure but does not provide L explicitly.  The matrix below is
        chosen to be a plausible lower-triangular factor with moderate
        off-diagonal correlations consistent with a diversified portfolio.

    Returns
    -------
    np.ndarray
        Shape (6, 6), lower triangular.
    """
    # Custom — Context7 found no library equivalent; L is a hand-specified
    # lower-triangular matrix encoding cross-asset correlation structure.
    L = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.3, 0.2, 1.0, 0.0, 0.0, 0.0],
            [0.2, 0.3, 0.1, 1.0, 0.0, 0.0],
            [0.1, 0.2, 0.3, 0.2, 1.0, 0.0],
            [0.4, 0.1, 0.2, 0.3, 0.1, 1.0],
        ],
        dtype=float,
    )
    return L


def get_params() -> dict:
    """Return all fixed DGP parameters as a dictionary.

    Returns
    -------
    dict
        Keys: ``mu``, ``v1``, ``v2``, ``v3``, ``L``, ``x1_mean``,
        ``x1_std``, ``x0``, ``radius``.
    """
    return {
        "mu": np.array([86.8625, 71.6059, 75.3759, 97.6258, 52.7854, 84.8973]),
        "v1": np.array([30.0, -40.0, 0.0, 15.0, -10.0, 5.0]),
        "v2": np.array([-400.0, 60.0, 70.0, 80.0, 90.0, 100.0]),
        "v3": np.array([0.0, 20.0, -25.0, 0.0, 15.0, -12.0]),
        "L": get_L(),
        "x1_mean": 0.1,
        "x1_std": float(np.sqrt(10)),
        "x0": _X0.copy(),
        "radius": _RADIUS,
    }


# ---------------------------------------------------------------------------
# Covariance building blocks
# ---------------------------------------------------------------------------

def gate(x2: np.ndarray) -> np.ndarray:
    """Logistic gate function applied element-wise.

    .. math::
        \\text{gate}(x_2) = \\frac{1}{1 + e^{-4(x_2 - 0.5)}}

    Parameters
    ----------
    x2 : np.ndarray
        Covariate values; any shape.

    Returns
    -------
    np.ndarray
        Same shape as *x2*, values in (0, 1).
    """
    x2 = np.asarray(x2, dtype=float)
    return 1.0 / (1.0 + np.exp(-4.0 * (x2 - 0.5)))


def s_vec(x2: np.ndarray) -> np.ndarray:
    """Heteroscedastic scaling vector s(x2).

    .. math::
        s(x_2) = [1,\\; 1 - 0.5 g,\\; 1 + 6 g,\\; 1,\\; 1 + 6 g,\\; 1]

    where :math:`g = \\text{gate}(x_2)`.

    Parameters
    ----------
    x2 : np.ndarray
        Shape (N,) covariate values.

    Returns
    -------
    np.ndarray
        Shape (N, 6).
    """
    # Custom — Context7 found no library equivalent for this paper-specific
    # heteroscedastic scaling construction.
    x2 = np.atleast_1d(np.asarray(x2, dtype=float))
    g = gate(x2)                         # shape (N,)
    ones = np.ones_like(g)
    return np.column_stack(
        [ones, 1.0 - 0.5 * g, 1.0 + 6.0 * g, ones, 1.0 + 6.0 * g, ones]
    )                                    # shape (N, 6)


# ---------------------------------------------------------------------------
# Conditional moments
# ---------------------------------------------------------------------------

def conditional_mean(X: np.ndarray) -> np.ndarray:
    """Compute the conditional mean m(x) = mu + x1*v1 + x2*v2 + tanh(x3)*v3.

    Parameters
    ----------
    X : np.ndarray
        Shape (N, 3).  Columns are [x1, x2, x3].

    Returns
    -------
    np.ndarray
        Shape (N, 6).
    """
    p = get_params()
    X = np.atleast_2d(np.asarray(X, dtype=float))
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    return (
        p["mu"]
        + x1[:, None] * p["v1"]
        + x2[:, None] * p["v2"]
        + np.tanh(x3)[:, None] * p["v3"]
    )                                    # shape (N, 6)


def conditional_cov(x2_scalar: float) -> np.ndarray:
    """Compute the 6×6 conditional covariance Σ(x2) = L D(x2)² L^T.

    Parameters
    ----------
    x2_scalar : float
        Scalar value of the x2 covariate.

    Returns
    -------
    np.ndarray
        Shape (6, 6), symmetric positive-definite.

    Raises
    ------
    RuntimeWarning
        If the computed matrix is not numerically positive semi-definite.
    """
    L = get_L()
    s = s_vec(np.array([x2_scalar]))[0]  # shape (6,)
    # D(x2)^2 = diag(s^2), so L @ D^2 @ L.T = (L * s) @ (L * s).T via broadcast
    LD = L * s[None, :]                  # shape (6, 6): each col j scaled by s[j]
    Sigma = LD @ LD.T
    eigvals = np.linalg.eigvalsh(Sigma)
    if eigvals.min() < -1e-10:
        warnings.warn(
            f"Σ(x2={x2_scalar:.4f}) has negative eigenvalue {eigvals.min():.4e}; "
            "matrix is not PSD.",
            RuntimeWarning,
            stacklevel=2,
        )
    return Sigma


# ---------------------------------------------------------------------------
# Sample generation helpers (private)
# ---------------------------------------------------------------------------

def _sample_X(N: int, rng: np.random.Generator) -> np.ndarray:
    """Draw N i.i.d. covariate rows [x1, x2, x3].

    Parameters
    ----------
    N : int
        Number of samples.
    rng : np.random.Generator

    Returns
    -------
    np.ndarray
        Shape (N, 3).
    """
    p = get_params()
    x1 = rng.normal(loc=p["x1_mean"], scale=p["x1_std"], size=N)
    x2 = rng.standard_normal(N)
    x3 = rng.standard_normal(N)
    return np.column_stack([x1, x2, x3])


def _sample_Y_given_X(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one Y observation per row of X from N(m(x), Σ(x2)).

    Uses the factorisation Y = m(X) + L @ D(x2) @ Z, Z ~ N(0, I_6),
    which avoids forming the full covariance matrix for each sample.

    Parameters
    ----------
    X : np.ndarray
        Shape (N, 3).
    rng : np.random.Generator

    Returns
    -------
    np.ndarray
        Shape (N, 6).
    """
    # Custom — Context7 found no library equivalent for this batched
    # heteroscedastic Cholesky-factor sampling.
    N = len(X)
    L = get_L()
    s = s_vec(X[:, 1])                  # shape (N, 6), one scaling row per obs
    Z = rng.standard_normal((N, 6))     # i.i.d. N(0, I_6) noise per obs
    scaled_Z = s * Z                    # D(x2_i) @ z_i for each i, shape (N, 6)
    # (L @ scaled_Z.T).T gives L applied to each row-vector: shape (N, 6)
    noise = (L @ scaled_Z.T).T
    return conditional_mean(X) + noise  # shape (N, 6)


# ---------------------------------------------------------------------------
# Public sample generators
# ---------------------------------------------------------------------------

def generate_samples(
    N: int, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Generate N i.i.d. draws from the joint distribution (X, Y).

    Parameters
    ----------
    N : int
        Number of samples.
    seed : int or None
        RNG seed for reproducibility.

    Returns
    -------
    X : np.ndarray
        Shape (N, 3).  Covariates [x1, x2, x3].
    Y : np.ndarray
        Shape (N, 6).  Outcomes.
    """
    rng = np.random.default_rng(seed)
    X = _sample_X(N, rng)
    Y = _sample_Y_given_X(X, rng)
    return X, Y


def generate_conditional_samples(
    N_target: int,
    seed: int | None = None,
    batch_size: int = 10_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate N_target samples from the conditional distribution Y | X ∈ N.

    Uses rejection sampling: draw X from the marginal, keep rows satisfying
    ||X - x0||_1 <= 1.2, then draw Y | X for the accepted rows.  Repeats in
    batches until N_target accepted observations are collected.

    Parameters
    ----------
    N_target : int
        Number of samples to return from the conditioning set.
    seed : int or None
        RNG seed for reproducibility.
    batch_size : int
        Number of candidate X draws per rejection-sampling iteration.

    Returns
    -------
    X : np.ndarray
        Shape (N_target, 3).
    Y : np.ndarray
        Shape (N_target, 6).
    """
    # Custom — Context7 found no library equivalent for L1-ball rejection
    # sampling tailored to this mixed-variance covariate distribution.
    rng = np.random.default_rng(seed)
    X_acc_list: list[np.ndarray] = []
    Y_acc_list: list[np.ndarray] = []
    collected = 0

    while collected < N_target:
        X_batch = _sample_X(batch_size, rng)
        l1_dist = np.sum(np.abs(X_batch - _X0), axis=1)
        mask = l1_dist <= _RADIUS
        X_in = X_batch[mask]
        if len(X_in) == 0:
            continue
        Y_in = _sample_Y_given_X(X_in, rng)
        X_acc_list.append(X_in)
        Y_acc_list.append(Y_in)
        collected += len(X_in)

    X_all = np.vstack(X_acc_list)[:N_target]
    Y_all = np.vstack(Y_acc_list)[:N_target]
    return X_all, Y_all
