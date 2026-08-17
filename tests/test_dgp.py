import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

# X0 and RADIUS live in conditioning to keep dgp self-contained.
from src.conditioning import RADIUS, X0
from src.dgp import (
    conditional_cov,
    conditional_mean,
    gate,
    generate_conditional_samples,
    generate_samples,
    s_vec,
)


def test_generate_samples_shapes():
    N = 30
    X, Y = generate_samples(N, seed=0)
    assert X.shape == (N, 3), f"Expected X shape ({N}, 3), got {X.shape}"
    assert Y.shape == (N, 6), f"Expected Y shape ({N}, 6), got {Y.shape}"


def test_x1_distribution():
    """X[:,0] ~ N(0.1, sqrt(10)): check sample mean and std within 3-sigma CIs."""
    N = 10_000
    X, _ = generate_samples(N, seed=42)
    x1 = X[:, 0]
    mu_true, sigma_true = 0.1, np.sqrt(10)

    mean_margin = 3.0 * sigma_true / np.sqrt(N)
    std_margin = 3.0 * sigma_true / np.sqrt(2 * (N - 1))

    assert abs(x1.mean() - mu_true) < mean_margin, (
        f"Sample mean {x1.mean():.4f} outside 3-sigma CI of μ={mu_true}"
    )
    assert abs(x1.std(ddof=1) - sigma_true) < std_margin, (
        f"Sample std {x1.std(ddof=1):.4f} outside 3-sigma CI of σ={sigma_true:.4f}"
    )


def test_conditional_mean_at_x0():
    """conditional_mean evaluated at x0 returns a finite 6-vector in a plausible range."""
    # conditional_mean expects shape (N, 3); squeeze to (6,)
    mu = conditional_mean(X0.reshape(1, 3))[0]
    assert mu.shape == (6,), f"Expected shape (6,), got {mu.shape}"
    assert np.all(np.isfinite(mu)), "conditional_mean(x0) contains non-finite values"
    assert np.all(mu > -200) and np.all(mu < 200), (
        f"conditional_mean(x0) values outside plausible range (-200, 200): {mu}"
    )


def test_sigma_psd():
    """conditional_cov(x2) is positive semi-definite for several x2 values."""
    for x2_val in [-1.0, 0.0, 0.5, 1.0, 2.0]:
        S = conditional_cov(x2_val)
        assert S.shape == (6, 6), f"Expected shape (6, 6), got {S.shape}"
        eigenvalues = np.linalg.eigvalsh(S)
        assert np.all(eigenvalues >= -1e-10), (
            f"Σ not PSD for x2={x2_val}: min eigenvalue={eigenvalues.min():.2e}"
        )


def test_gate_range():
    """gate(x2) lies in the open interval (0, 1) for a range of x2 values."""
    for x2_val in np.linspace(-3.0, 3.0, 20):
        g = float(gate(x2_val))
        assert 0.0 < g < 1.0, f"gate({x2_val:.2f}) = {g} not in open interval (0, 1)"


def test_s_vec_range():
    """All components of s_vec are strictly positive (scalar x2 input)."""
    # s_vec vectorises via atleast_1d; a scalar produces shape (1, 6)
    sv = s_vec(np.array([0.0]))[0]  # (1, 6) → (6,)
    assert sv.shape == (6,), f"Expected shape (6,), got {sv.shape}"
    assert np.all(sv > 0.0), f"s_vec components not all positive: {sv}"


def test_generate_conditional_samples():
    """All X from generate_conditional_samples lie inside the conditioning set."""
    N = 50
    X, Y = generate_conditional_samples(N, seed=7)
    assert X.shape == (N, 3), f"Expected X shape ({N}, 3), got {X.shape}"
    assert Y.shape == (N, 6), f"Expected Y shape ({N}, 6), got {Y.shape}"
    l1_dists = np.sum(np.abs(X - X0), axis=1)
    n_outside = int((l1_dists > RADIUS + 1e-9).sum())
    assert n_outside == 0, (
        f"{n_outside} of {N} conditional samples exceed RADIUS={RADIUS} in l1 norm"
    )


def test_reproducibility():
    """generate_samples with the same seed produces identical results."""
    X1, Y1 = generate_samples(20, seed=123)
    X2, Y2 = generate_samples(20, seed=123)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(Y1, Y2)
