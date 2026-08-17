"""Tests for src/models.py — SAA, CSAA, UDRO, CDRO, UBCDRO.

All model constructors require (h_func, loss_func, loss_lip).
model.fit(X, Y) returns an alpha on the probability simplex.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.conditioning import X0
from src.dgp import generate_samples
from src.models import CDRO, CSAA, SAA, UBCDRO, UDRO
from src.risk import h1, dh1_sup, loss_linear

N_OUTCOMES = 6
SEED = 0

# Fixed constructor args shared across tests
_H = h1
_LOSS = loss_linear
_LIP = 1.0
_H_DS = dh1_sup()


def _is_simplex_point(alpha: np.ndarray, tol: float = 1e-5) -> bool:
    """Return True iff alpha is a valid probability vector of length N_OUTCOMES."""
    return (
        alpha.shape == (N_OUTCOMES,)
        and abs(alpha.sum() - 1.0) < tol
        and bool(np.all(alpha >= -tol))
    )


def test_saa_returns_simplex_point():
    """SAA.fit returns a simplex point."""
    X, Y = generate_samples(30, seed=SEED)
    alpha = SAA(_H, _LOSS, _LIP).fit(X, Y)
    assert _is_simplex_point(alpha), (
        f"SAA alpha not on simplex: sum={alpha.sum():.6f}, min={alpha.min():.6f}"
    )


def test_csaa_returns_simplex_point():
    """CSAA.fit returns a simplex point."""
    X, Y = generate_samples(30, seed=SEED)
    alpha = CSAA(_H, _LOSS, _LIP).fit(X, Y)
    assert _is_simplex_point(alpha), (
        f"CSAA alpha not on simplex: sum={alpha.sum():.6f}, min={alpha.min():.6f}"
    )


def test_udro_returns_simplex_point():
    """UDRO.fit returns a simplex point."""
    X, Y = generate_samples(30, seed=SEED)
    alpha = UDRO(_H, _LOSS, _LIP, h_deriv_sup=_H_DS).fit(X, Y)
    assert _is_simplex_point(alpha), (
        f"UDRO alpha not on simplex: sum={alpha.sum():.6f}, min={alpha.min():.6f}"
    )


def test_cdro_returns_simplex_point():
    """CDRO.fit returns a simplex point."""
    X, Y = generate_samples(30, seed=SEED)
    alpha = CDRO(_H, _LOSS, _LIP, h_deriv_sup=_H_DS).fit(X, Y)
    assert _is_simplex_point(alpha), (
        f"CDRO alpha not on simplex: sum={alpha.sum():.6f}, min={alpha.min():.6f}"
    )


def test_ubcdro_returns_simplex_point():
    """UBCDRO.fit returns a simplex point."""
    X, Y = generate_samples(30, seed=SEED)
    alpha = UBCDRO(_H, _LOSS, _LIP, h_deriv_sup=_H_DS).fit(X, Y)
    assert _is_simplex_point(alpha), (
        f"UB-CDRO alpha not on simplex: sum={alpha.sum():.6f}, min={alpha.min():.6f}"
    )


def test_csaa_fallback_no_in_set():
    """When no samples lie in the conditioning set CSAA returns the uniform portfolio."""
    rng = np.random.default_rng(1)
    X_far = np.tile(X0 + 100.0, (30, 1))   # all points far outside the ball
    Y_random = rng.standard_normal((30, N_OUTCOMES))
    alpha = CSAA(_H, _LOSS, _LIP).fit(X_far, Y_random)
    uniform = np.ones(N_OUTCOMES) / N_OUTCOMES
    np.testing.assert_allclose(alpha, uniform, atol=1e-6, err_msg=(
        "CSAA fallback with no in-set samples should return uniform portfolio"
    ))


def test_models_all_simplex_points():
    """All five models return valid simplex points on a moderately sized sample."""
    X, Y = generate_samples(50, seed=7)
    models = {
        "SAA":    SAA(_H, _LOSS, _LIP),
        "CSAA":   CSAA(_H, _LOSS, _LIP),
        "UDRO":   UDRO(_H, _LOSS, _LIP, h_deriv_sup=_H_DS),
        "CDRO":   CDRO(_H, _LOSS, _LIP, h_deriv_sup=_H_DS),
        "UBCDRO": UBCDRO(_H, _LOSS, _LIP, h_deriv_sup=_H_DS),
    }
    for name, model in models.items():
        alpha = model.fit(X, Y)
        assert _is_simplex_point(alpha), (
            f"{name} alpha not on simplex: sum={alpha.sum():.6f}, min={alpha.min():.6f}"
        )


def test_saa_lower_risk_than_random():
    """SAA empirical mean loss is no worse than the mean of 100 random portfolios.

    SAA minimises empirical mean loss over the simplex, so its in-sample risk
    must be at most as large as any feasible portfolio's risk.
    """
    rng = np.random.default_rng(0)
    N = 50
    X, Y = generate_samples(N, seed=0)
    alpha_saa = SAA(_H, _LOSS, _LIP).fit(X, Y)

    saa_losses = loss_linear(Y @ alpha_saa)   # shape (N,)
    saa_risk = float(saa_losses.mean())

    K = 100
    random_risks = []
    for _ in range(K):
        alpha_rand = rng.dirichlet(np.ones(N_OUTCOMES))
        rand_losses = loss_linear(Y @ alpha_rand)
        random_risks.append(float(rand_losses.mean()))

    mean_random_risk = float(np.mean(random_risks))
    assert saa_risk <= mean_random_risk + 1e-4, (
        f"SAA risk {saa_risk:.4f} > mean random portfolio risk {mean_random_risk:.4f}"
    )
