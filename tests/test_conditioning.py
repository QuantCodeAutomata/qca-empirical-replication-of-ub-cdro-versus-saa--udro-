import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

# in_conditioning_set and boundary_distance take shape-(N,3) arrays and use
# the module-level X0 / RADIUS constants internally.
from src.conditioning import RADIUS, X0, boundary_distance, in_conditioning_set, split_samples
from src.dgp import generate_samples


def test_in_conditioning_set_at_x0():
    """x0 itself must be inside the conditioning set (l1 distance = 0 <= RADIUS)."""
    # API: takes (N,3) array; wrap single point with [None] → (1,3)
    assert bool(in_conditioning_set(X0[None])[0])


def test_in_conditioning_set_outside():
    """x0 + [2, 0, 0] has l1 distance 2 > RADIUS=1.2 and must be outside."""
    x_out = X0 + np.array([2.0, 0.0, 0.0])
    assert not bool(in_conditioning_set(x_out[None])[0])


def test_boundary_distance_at_x0():
    """Distance of x0 to the ball boundary equals RADIUS (x0 is at the center)."""
    dist = float(boundary_distance(X0[None])[0])
    assert abs(dist - RADIUS) < 1e-10, (
        f"boundary_distance(x0) = {dist:.6f}, expected RADIUS={RADIUS}"
    )


def test_boundary_distance_outside():
    """For any point, boundary_distance equals |l1_norm(x-x0) - RADIUS|."""
    x_out = X0 + np.array([2.0, 0.0, 0.0])
    l1_norm = float(np.sum(np.abs(x_out - X0)))
    expected = abs(l1_norm - RADIUS)
    dist = float(boundary_distance(x_out[None])[0])
    assert abs(dist - expected) < 1e-10, (
        f"boundary_distance = {dist:.6f}, expected |{l1_norm:.4f} - {RADIUS}| = {expected:.6f}"
    )


def test_split_samples_counts():
    """X_in + X_out row counts must sum to total N."""
    N = 50
    X, Y = generate_samples(N, seed=0)
    # Returns (X_out, Y_out, X_in, Y_in, inside_mask)
    X_out, Y_out, X_in, Y_in, inside_mask = split_samples(X, Y)
    n_in = X_in.shape[0]
    n_out = X_out.shape[0]
    assert n_in + n_out == N, f"in ({n_in}) + out ({n_out}) != total ({N})"


def test_split_samples_labels():
    """inside_mask equals the l1-distance indicator; X_in/X_out are consistent."""
    N = 50
    X, Y = generate_samples(N, seed=0)
    X_out, Y_out, X_in, Y_in, inside_mask = split_samples(X, Y)

    l1_dists = np.sum(np.abs(X - X0), axis=1)
    expected_mask = l1_dists <= RADIUS
    np.testing.assert_array_equal(inside_mask, expected_mask)

    assert X_in.shape[0] == int(inside_mask.sum()), "X_in row count does not match inside_mask"
    assert X_out.shape[0] == int((~inside_mask).sum()), "X_out row count does not match ~inside_mask"
