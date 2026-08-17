import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.risk import (
    distortion_risk,
    distortion_weights,
    empirical_distortion_risk,
    h1,
    h2,
    loss_linear,
    loss_pwl,
)


def test_h1_range():
    """h1(x) maps [0, 1] into [0, 1]."""
    xs = np.linspace(0.0, 1.0, 100)
    vals = np.array([h1(x) for x in xs])
    assert np.all(vals >= 0.0), f"h1 produced values below 0: min={vals.min():.6f}"
    assert np.all(vals <= 1.0), f"h1 produced values above 1: max={vals.max():.6f}"


def test_h2_range():
    """h2(x) maps [0, 1] into [0, 1]."""
    xs = np.linspace(0.0, 1.0, 100)
    vals = np.array([h2(x) for x in xs])
    assert np.all(vals >= 0.0), f"h2 produced values below 0: min={vals.min():.6f}"
    assert np.all(vals <= 1.0), f"h2 produced values above 1: max={vals.max():.6f}"


def test_h1_boundary():
    """h1 satisfies the boundary conditions h1(0)=0 and h1(1)=1."""
    assert abs(h1(0.0) - 0.0) < 1e-10, f"h1(0) = {h1(0.0)}, expected 0"
    assert abs(h1(1.0) - 1.0) < 1e-10, f"h1(1) = {h1(1.0)}, expected 1"


def test_h2_boundary():
    """h2 satisfies the boundary conditions h2(0)=0 and h2(1)=1."""
    assert abs(h2(0.0) - 0.0) < 1e-10, f"h2(0) = {h2(0.0)}, expected 0"
    assert abs(h2(1.0) - 1.0) < 1e-10, f"h2(1) = {h2(1.0)}, expected 1"


def test_distortion_risk_uniform():
    """Analytical check with h(x)=x^2, losses=[1,2], probs=[0.5,0.5].

    Sorted losses: z_(1)=1, z_(2)=2.
    pbar_1 = h(0.5) - h(0.0) = 0.25 - 0.00 = 0.25
    pbar_2 = h(1.0) - h(0.5) = 1.00 - 0.25 = 0.75
    DR = 0.25 * 1 + 0.75 * 2 = 1.75
    """
    losses = np.array([1.0, 2.0])
    probs = np.array([0.5, 0.5])
    risk = distortion_risk(losses, probs, lambda x: x**2)
    assert abs(risk - 1.75) < 1e-10, f"distortion_risk = {risk:.10f}, expected 1.75"


def test_empirical_distortion_risk_monotone():
    """Shifting all losses upward strictly increases the empirical distortion risk."""
    losses_small = np.array([1.0, 2.0, 3.0])
    losses_large = losses_small + 1.0
    r_small = empirical_distortion_risk(losses_small, h1)
    r_large = empirical_distortion_risk(losses_large, h1)
    assert r_large > r_small, (
        f"risk(losses+1) = {r_large:.6f} not > risk(losses) = {r_small:.6f}"
    )


def test_loss_linear_properties():
    """loss_linear negates its argument: loss_linear(-100) = 100."""
    result = loss_linear(-100.0)
    assert abs(result - 100.0) < 1e-10, f"loss_linear(-100) = {result}, expected 100"


def test_loss_pwl_convex():
    """loss_pwl(z) = max(-z, -2z+78.2) is convex: midpoint value <= avg of endpoints."""
    z1, z2 = -50.0, 50.0
    z_mid = 0.5 * (z1 + z2)
    lhs = loss_pwl(z_mid)
    rhs = 0.5 * (loss_pwl(z1) + loss_pwl(z2))
    assert lhs <= rhs + 1e-10, (
        f"Convexity violated: loss_pwl({z_mid}) = {lhs:.6f} > "
        f"0.5*(loss_pwl({z1}) + loss_pwl({z2})) = {rhs:.6f}"
    )


def test_distortion_weights_sum():
    """distortion_weights(N, h) returns non-negative weights that sum to 1."""
    # API: distortion_weights(N: int, h_func) → shape (N,) for uniform 1/N probs
    N = 5
    w = distortion_weights(N, h1)
    assert w.shape == (N,), f"Expected shape ({N},), got {w.shape}"
    assert abs(w.sum() - 1.0) < 1e-10, f"Weights sum to {w.sum():.10f}, expected 1.0"
    assert np.all(w >= -1e-10), f"Negative distortion weight found: {w}"
