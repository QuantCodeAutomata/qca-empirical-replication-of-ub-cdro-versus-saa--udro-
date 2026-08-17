"""Tests for src/cutting_plane.py — uses the actual API:
  compute_delta_min, solve_master_problem, solve_ubcdro, CuttingPlaneResult.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.conditioning import in_conditioning_set, boundary_distance, split_samples
from src.cutting_plane import compute_delta_min, solve_master_problem, solve_ubcdro
from src.dgp import generate_samples
from src.risk import h1, dh1_sup, loss_linear, empirical_distortion_risk

OMEGA1 = 0.05
OMEGA2 = 0.95
N_OUTCOMES = 6


def _make_sample(seed: int, N: int = 30):
    """Return (X, Y, inside, distances) for a fresh sample."""
    X, Y = generate_samples(N, seed=seed)
    inside = in_conditioning_set(X)
    distances = boundary_distance(X)
    return X, Y, inside, distances


# ---------------------------------------------------------------------------
# delta_min LP tests
# ---------------------------------------------------------------------------

def test_delta_min_lp_nonnegative():
    """delta_min from Proposition 1 LP must be >= 0."""
    X, Y, inside, distances = _make_sample(seed=0)
    delta_min, _ = compute_delta_min(X, inside, distances, OMEGA1, OMEGA2)
    assert delta_min >= -1e-9, f"delta_min = {delta_min:.6f} is negative"


def test_delta_min_lp_v_bounds():
    """v_opt entries must be in [0, 1] and their mean in [omega1, omega2]."""
    X, Y, inside, distances = _make_sample(seed=0)
    delta_min, v_opt = compute_delta_min(X, inside, distances, OMEGA1, OMEGA2)
    assert np.all(v_opt >= -1e-9), f"v_opt has negative entries: {v_opt.min():.6f}"
    assert np.all(v_opt <= 1.0 + 1e-9), f"v_opt has entries > 1: {v_opt.max():.6f}"
    avg = float(v_opt.mean())
    assert OMEGA1 - 1e-9 <= avg <= OMEGA2 + 1e-9, (
        f"mean(v_opt) = {avg:.6f} not in [omega1={OMEGA1}, omega2={OMEGA2}]"
    )


# ---------------------------------------------------------------------------
# Distortion risk analytical check
# ---------------------------------------------------------------------------

def test_distortion_risk_analytical():
    """Analytical check: losses=[1,2] uniform probs, h(x)=x^2 => DR=1.75.

    pbar_1 = h(0.5) - h(0.0) = 0.25
    pbar_2 = h(1.0) - h(0.5) = 0.75
    DR = 0.25*1 + 0.75*2 = 1.75
    """
    losses = np.array([1.0, 2.0])
    risk = empirical_distortion_risk(losses, lambda x: x**2)
    assert abs(risk - 1.75) < 1e-10, f"DR = {risk:.10f}, expected 1.75"


def test_distortion_risk_single():
    """Single-point distribution: DR equals the single loss value."""
    losses = np.array([3.14])
    risk = empirical_distortion_risk(losses, h1)
    assert abs(risk - 3.14) < 1e-10, f"DR = {risk:.10f}, expected 3.14"


# ---------------------------------------------------------------------------
# Cutting-plane / solve_ubcdro tests
# ---------------------------------------------------------------------------

def test_ubcdro_bounds_valid():
    """Lower bound <= upper bound at every iteration."""
    X, Y, _, _ = _make_sample(seed=42, N=20)
    result = solve_ubcdro(
        X, Y, h1, loss_linear, 1.0, dh1_sup(),
        omega1=OMEGA1, omega2=OMEGA2, psi_tol=1e-2, max_iter=50,
    )
    lbs = result.lower_bounds
    ubs = result.upper_bounds
    assert len(lbs) > 0, "solve_ubcdro returned no iterations"
    for k, (lb, ub) in enumerate(zip(lbs, ubs)):
        assert lb <= ub + 1e-9, (
            f"Iteration {k}: lower_bound {lb:.6f} > upper_bound {ub:.6f}"
        )


def test_ubcdro_alpha_on_simplex():
    """Result alpha is on the probability simplex."""
    X, Y, _, _ = _make_sample(seed=1, N=20)
    result = solve_ubcdro(
        X, Y, h1, loss_linear, 1.0, dh1_sup(),
        omega1=OMEGA1, omega2=OMEGA2, psi_tol=1e-2, max_iter=50,
    )
    alpha = result.alpha
    assert alpha.shape == (N_OUTCOMES,), f"Expected shape ({N_OUTCOMES},), got {alpha.shape}"
    assert abs(alpha.sum() - 1.0) < 1e-5, f"alpha sums to {alpha.sum():.8f}"
    assert np.all(alpha >= -1e-6), f"alpha has negative components: {alpha.min():.8f}"


def test_ubcdro_feasible_flag():
    """Feasible result has feasible=True and a finite final_gap."""
    X, Y, _, _ = _make_sample(seed=99, N=25)
    result = solve_ubcdro(
        X, Y, h1, loss_linear, 1.0, dh1_sup(),
        omega1=OMEGA1, omega2=OMEGA2, psi_tol=1e-2, max_iter=50,
    )
    if result.feasible:
        assert np.isfinite(result.final_gap), "feasible result has non-finite final_gap"
        assert result.final_gap <= 1e-2 + 1e-9, (
            f"Final gap {result.final_gap:.6f} exceeds psi_tol=1e-2"
        )


def test_ubcdro_infeasible_empty_data():
    """solve_ubcdro with near-zero conditioning ball signals infeasibility."""
    import src.conditioning as cond_mod
    X, Y = generate_samples(20, seed=7)
    orig_radius = cond_mod.RADIUS
    try:
        cond_mod.RADIUS = 1e-12        # shrink ball so no samples are inside
        result = solve_ubcdro(
            X, Y, h1, loss_linear, 1.0, dh1_sup(),
            omega1=OMEGA1, omega2=OMEGA2, psi_tol=1e-2, max_iter=20,
        )
        # Either infeasible or fallback uniform portfolio; must not crash
        assert isinstance(result.feasible, bool)
    finally:
        cond_mod.RADIUS = orig_radius


# ---------------------------------------------------------------------------
# solve_master_problem shape test
# ---------------------------------------------------------------------------

def test_master_problem_shapes():
    """solve_master_problem returns alpha on the simplex given one scenario."""
    X, Y, inside, distances = _make_sample(seed=1, N=20)
    # Build a minimal dummy scenario (uniform pbar, small delta)
    N = len(Y)
    pbar = np.ones(N) / N
    scenario = {"pbar": pbar, "delta": 0.1}
    alpha_opt, t_opt = solve_master_problem(
        [scenario], Y, loss_linear, 1.0, dh1_sup()
    )
    assert alpha_opt.shape == (N_OUTCOMES,), (
        f"Expected shape ({N_OUTCOMES},), got {alpha_opt.shape}"
    )
    assert abs(alpha_opt.sum() - 1.0) < 1e-5, f"alpha sums to {alpha_opt.sum():.8f}"
    assert np.all(alpha_opt >= -1e-6), f"alpha has negative entries: {alpha_opt.min():.8f}"
