"""Portfolio optimization models for conditional distortion risk minimization.

Five decision rules are implemented:

* **SAA** — Sample Average Approximation over the full unconditional empirical law.
* **UDRO** — Unconditional DRO with a Wasserstein ball of radius δ₀ = 100/N around
  the full empirical law.
* **CSAA** — Conditional SAA: use only in-neighborhood samples with uniform weights.
* **CDRO** — Conditional DRO: DRO centered at the in-neighborhood empirical law with
  radius δ₀ = 100/N.
* **UBCDRO** — Union-Ball Conditional DRO via the cutting-plane algorithm from
  ``src.cutting_plane``.

All models optimize over the probability simplex
    A = {α ∈ R^6_+ : Σ_i α_i = 1}
as a documented assumption (the paper does not specify A exactly).

Mathematical details
--------------------
Y-space norm: ℓ1.  Dual norm: ℓ∞.  So ‖α‖_* = ‖α‖_∞ ≤ 1 on the simplex.

The DRO objective for the unconditional variants (UDRO, CDRO) is

    min_{α ∈ A}  ρ^h_P̂[ℓ(Y^T α)]  +  Lip(ℓ) · δ₀ · ‖h'_−‖_∞ · ‖α‖_∞

where P̂ is the relevant empirical law and δ₀ = 100/N.

This follows the dualisation of the 1-Wasserstein DRO objective for distortion risk
(analogous to DRO regularisation) and is a documented implementation choice.

Note: Custom — Context7 found no library equivalent for any of these five models
operating on distortion risk with the paper's specific DGP.
"""

from __future__ import annotations

import logging
import warnings
from abc import ABC, abstractmethod

import numpy as np
from scipy.optimize import minimize

from src.conditioning import in_conditioning_set
from src.cutting_plane import CuttingPlaneResult, solve_ubcdro
from src.risk import distortion_risk, empirical_distortion_risk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Simplex optimisation helpers
# ---------------------------------------------------------------------------

_SIMPLEX_CONSTRAINTS = [
    {"type": "eq", "fun": lambda a: np.sum(a) - 1.0},
]
_SIMPLEX_BOUNDS_6 = [(0.0, 1.0)] * 6
_N_ASSETS = 6


def _uniform_alpha() -> np.ndarray:
    """Return the uniform (equal-weight) portfolio."""
    return np.full(_N_ASSETS, 1.0 / _N_ASSETS)


def _project_simplex(a: np.ndarray) -> np.ndarray:
    """Project a onto the probability simplex (Duchi et al. 2008)."""
    a = np.asarray(a, dtype=float)
    u = np.sort(a)[::-1]
    cssv = np.cumsum(u)
    rho = np.where(u * np.arange(1, len(u) + 1) > cssv - 1)[0][-1]
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    return np.maximum(a - theta, 0.0)


def _minimize_distortion_risk(
    Y: np.ndarray,
    h_func,
    loss_func,
    regularization: float = 0.0,
    n_restarts: int = 5,
) -> tuple[np.ndarray, float]:
    """Minimize empirical distortion risk over the simplex using SLSQP.

    Objective::

        f(α) = empirical_distortion_risk(loss(Y @ α), h)
               + regularization · ‖α‖_∞

    The ℓ∞ term is the DRO regulariser for Wasserstein balls.

    Parameters
    ----------
    Y : np.ndarray
        Return matrix, shape (M, 6).
    h_func : callable
        Distortion function.
    loss_func : callable
        Loss function ell(z).
    regularization : float
        Coefficient for ‖α‖_∞ regularisation.
    n_restarts : int
        Number of random simplex restarts.

    Returns
    -------
    alpha_opt : np.ndarray
        Shape (6,) optimal portfolio.
    obj_opt : float
        Optimal objective value.
    """
    # Custom — Context7 found no library equivalent.
    if len(Y) == 0:
        return _uniform_alpha(), float("inf")

    def objective(a: np.ndarray) -> float:
        losses = loss_func(Y @ a)
        risk = empirical_distortion_risk(losses, h_func)
        reg = regularization * float(np.max(np.abs(a)))
        return risk + reg

    best_alpha = _uniform_alpha()
    best_obj = float("inf")

    rng = np.random.default_rng(0)
    x0_candidates = [_uniform_alpha()]
    for _ in range(n_restarts - 1):
        raw = rng.dirichlet(np.ones(_N_ASSETS))
        x0_candidates.append(raw)

    for x0 in x0_candidates:
        try:
            res = minimize(
                objective,
                x0,
                method="SLSQP",
                bounds=_SIMPLEX_BOUNDS_6,
                constraints=_SIMPLEX_CONSTRAINTS,
                options={"ftol": 1e-10, "maxiter": 1000, "disp": False},
            )
            if res.fun < best_obj:
                best_obj = res.fun
                best_alpha = _project_simplex(res.x)
        except Exception as exc:
            logger.debug("SLSQP restart failed: %s", exc)

    return best_alpha, best_obj


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class PortfolioModel(ABC):
    """Abstract base for all five portfolio decision rules.

    Parameters
    ----------
    h_func : callable
        Distortion function h : [0,1] → [0,1].
    loss_func : callable
        Loss function ell(z).
    loss_lip : float
        Lipschitz constant of ell.
    """

    def __init__(self, h_func, loss_func, loss_lip: float) -> None:
        self.h_func = h_func
        self.loss_func = loss_func
        self.loss_lip = loss_lip
        self._alpha: np.ndarray | None = None

    @abstractmethod
    def fit(self, X: np.ndarray, Y: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Fit the model on training data.

        Parameters
        ----------
        X : np.ndarray
            Covariate matrix, shape (N, 3).
        Y : np.ndarray
            Return matrix, shape (N, 6).
        seed : int or None
            Random seed (used by stochastic variants).

        Returns
        -------
        np.ndarray
            Optimal portfolio α, shape (6,).
        """

    @property
    def alpha(self) -> np.ndarray:
        """Fitted portfolio weights."""
        if self._alpha is None:
            raise ValueError("Model has not been fitted yet.")
        return self._alpha

    @abstractmethod
    def name(self) -> str:
        """Short identifier for the model."""


# ---------------------------------------------------------------------------
# SAA — Sample Average Approximation (unconditional)
# ---------------------------------------------------------------------------

class SAA(PortfolioModel):
    """SAA: minimize distortion risk under the unconditional empirical law.

    Uses all N samples with equal weight 1/N.  Solves::

        min_{α ∈ A}  ρ^h_{(1/N)Σδ_{Y_i}}[ℓ(Y^T α)]

    via SLSQP with multiple random restarts.
    """

    def fit(self, X: np.ndarray, Y: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Fit SAA using all N samples."""
        alpha, _ = _minimize_distortion_risk(Y, self.h_func, self.loss_func, 0.0)
        self._alpha = alpha
        return alpha

    def name(self) -> str:
        return "SAA"


# ---------------------------------------------------------------------------
# UDRO — Unconditional Distributionally Robust Optimization
# ---------------------------------------------------------------------------

class UDRO(PortfolioModel):
    """UDRO: DRO with a Wasserstein ball of radius δ₀ = 100/N around the
    full unconditional empirical law.

    Objective (dualised Wasserstein DRO for distortion risk)::

        min_{α ∈ A}  ρ^h[ℓ(Y^T α)]  +  (100/N) · Lip(ℓ) · ‖h'_−‖_∞ · ‖α‖_∞

    The regularisation term is the dual of the Wasserstein constraint with the
    ℓ1 Y-space norm (dual ℓ∞).
    """

    def __init__(
        self, h_func, loss_func, loss_lip: float, h_deriv_sup: float = 2.0
    ) -> None:
        super().__init__(h_func, loss_func, loss_lip)
        self.h_deriv_sup = h_deriv_sup

    def fit(self, X: np.ndarray, Y: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Fit UDRO with unconditional regularisation."""
        N = len(Y)
        delta0 = 100.0 / N
        reg = delta0 * self.loss_lip * self.h_deriv_sup
        alpha, _ = _minimize_distortion_risk(Y, self.h_func, self.loss_func, reg)
        self._alpha = alpha
        return alpha

    def name(self) -> str:
        return "UDRO"


# ---------------------------------------------------------------------------
# CSAA — Conditional SAA (in-set samples only)
# ---------------------------------------------------------------------------

class CSAA(PortfolioModel):
    """CSAA: minimize distortion risk using only in-conditioning-set samples.

    If the conditioning set contains no training samples, logs the infeasibility
    and returns the uniform portfolio as a fallback.
    """

    def fit(self, X: np.ndarray, Y: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Fit CSAA restricted to in-conditioning-set samples."""
        inside = in_conditioning_set(X)
        Y_in = Y[inside]
        if len(Y_in) == 0:
            logger.warning(
                "CSAA: no in-set samples (K_N = 0). Returning uniform portfolio."
            )
            self._alpha = _uniform_alpha()
            return self._alpha
        alpha, _ = _minimize_distortion_risk(Y_in, self.h_func, self.loss_func, 0.0)
        self._alpha = alpha
        return alpha

    def name(self) -> str:
        return "CSAA"


# ---------------------------------------------------------------------------
# CDRO — Conditional Distributionally Robust Optimization
# ---------------------------------------------------------------------------

class CDRO(PortfolioModel):
    """CDRO: DRO centered at the in-conditioning-set empirical law with
    radius δ₀ = 100/N.

    If the conditioning set is empty, returns the uniform portfolio.
    """

    def __init__(
        self, h_func, loss_func, loss_lip: float, h_deriv_sup: float = 2.0
    ) -> None:
        super().__init__(h_func, loss_func, loss_lip)
        self.h_deriv_sup = h_deriv_sup

    def fit(self, X: np.ndarray, Y: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Fit CDRO using in-set samples with DRO regularisation."""
        N = len(Y)
        inside = in_conditioning_set(X)
        Y_in = Y[inside]
        if len(Y_in) == 0:
            logger.warning(
                "CDRO: no in-set samples (K_N = 0). Returning uniform portfolio."
            )
            self._alpha = _uniform_alpha()
            return self._alpha
        delta0 = 100.0 / N
        reg = delta0 * self.loss_lip * self.h_deriv_sup
        alpha, _ = _minimize_distortion_risk(Y_in, self.h_func, self.loss_func, reg)
        self._alpha = alpha
        return alpha

    def name(self) -> str:
        return "CDRO"


# ---------------------------------------------------------------------------
# UBCDRO — Union-Ball Conditional DRO
# ---------------------------------------------------------------------------

class UBCDRO(PortfolioModel):
    """UBCDRO: Union-Ball Conditional DRO via the cutting-plane algorithm.

    Solves the UB-CDRO problem using all N training samples but accounts for
    sample proximity to the conditioning set boundary through the union-ball
    admissible set V_+ from Theorem 3.

    Parameters
    ----------
    h_func : callable
        Distortion function.
    loss_func : callable
        Loss function.
    loss_lip : float
        Lipschitz constant of loss.
    h_deriv_sup : float
        ‖h'_−‖_∞.
    omega1 : float
        Lower bound for 1/ε; default 0.05.
    omega2 : float
        Upper bound for 1/ε; default 0.95.
    psi_tol : float
        Convergence tolerance for the cutting-plane duality gap; default 1e-4.
    max_iter : int
        Maximum cutting-plane iterations; default 50.
    """

    def __init__(
        self,
        h_func,
        loss_func,
        loss_lip: float,
        h_deriv_sup: float = 2.0,
        omega1: float = 0.05,
        omega2: float = 0.95,
        psi_tol: float = 1e-4,
        max_iter: int = 50,
    ) -> None:
        super().__init__(h_func, loss_func, loss_lip)
        self.h_deriv_sup = h_deriv_sup
        self.omega1 = omega1
        self.omega2 = omega2
        self.psi_tol = psi_tol
        self.max_iter = max_iter
        self._result: CuttingPlaneResult | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Fit UBCDRO via the cutting-plane algorithm.

        Parameters
        ----------
        X : np.ndarray
            Shape (N, 3).
        Y : np.ndarray
            Shape (N, 6).
        seed : int or None
            Unused; included for API consistency.

        Returns
        -------
        np.ndarray
            Optimal portfolio, shape (6,).
        """
        result = solve_ubcdro(
            X=X,
            Y=Y,
            h_func=self.h_func,
            loss_func=self.loss_func,
            loss_lip=self.loss_lip,
            h_deriv_sup=self.h_deriv_sup,
            omega1=self.omega1,
            omega2=self.omega2,
            psi_tol=self.psi_tol,
            max_iter=self.max_iter,
            verbose=False,
        )
        self._result = result
        if not result.feasible:
            warnings.warn(
                "UBCDRO declared infeasible; returning uniform portfolio.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._alpha = _uniform_alpha()
        else:
            self._alpha = result.alpha
        return self._alpha

    @property
    def cutting_plane_result(self) -> CuttingPlaneResult | None:
        """Full cutting-plane diagnostics (available after fit)."""
        return self._result

    def name(self) -> str:
        return "UBCDRO"


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def make_models(h_func, loss_func, loss_lip: float, h_deriv_sup: float) -> dict[str, PortfolioModel]:
    """Instantiate all five models for a given distortion/loss configuration.

    Parameters
    ----------
    h_func : callable
        Distortion function.
    loss_func : callable
        Loss function.
    loss_lip : float
        Lipschitz constant.
    h_deriv_sup : float
        ‖h'_−‖_∞.

    Returns
    -------
    dict
        Mapping model name → model instance.
    """
    return {
        "SAA": SAA(h_func, loss_func, loss_lip),
        "UDRO": UDRO(h_func, loss_func, loss_lip, h_deriv_sup),
        "CSAA": CSAA(h_func, loss_func, loss_lip),
        "CDRO": CDRO(h_func, loss_func, loss_lip, h_deriv_sup),
        "UBCDRO": UBCDRO(h_func, loss_func, loss_lip, h_deriv_sup),
    }
