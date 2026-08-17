"""Experiment 2: Algorithmic validation of the cutting-plane scheme.

Tests four properties of the UB-CDRO cutting-plane solver using the
(h1, loss_linear) configuration:
  1. Feasibility — both feasible and infeasible cases.
  2. Convergence — monotone lower bounds, gap history, and iteration counts.
  3. Correctness — small-N comparison against direct scipy optimisation.
  4. Scalability — median runtime and iteration count across N values.
"""

import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cutting_plane import solve_ubcdro
from src.dgp import generate_samples
from src.risk import dh1_sup, empirical_distortion_risk, h1, loss_linear, loss_lipschitz

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
)

N_GRID_CONV = [50, 100, 200, 400]
N_REPLICATIONS = 10

OMEGA1 = 0.05
OMEGA2 = 0.95
PSI_TOL = 1e-4
MAX_ITER = 50

H_FUNC = h1
LOSS_FUNC = loss_linear
LOSS_LIP = loss_lipschitz("linear")
H_DERIV_SUP = dh1_sup()   # ‖h'_-‖_∞ for h1(x) = x²


# ---------------------------------------------------------------------------
# Part 1 — Feasibility
# ---------------------------------------------------------------------------

def _run_part1_feasibility(rows):
    """Test feasible and infeasible initialisation paths."""
    print("\n=== Part 1: Feasibility Logic ===")

    # Feasible case (default radius, N=100)
    X, Y = generate_samples(100, seed=0)
    try:
        result = solve_ubcdro(
            X, Y, H_FUNC, LOSS_FUNC, LOSS_LIP, H_DERIV_SUP,
            OMEGA1, OMEGA2, PSI_TOL, MAX_ITER,
        )
        print(f"  Feasible   — converged={result.feasible}, "
              f"gap={result.final_gap:.2e}, iters={result.n_iterations}")
        rows.append({
            "part": "feasibility", "case": "feasible", "N": 100,
            "converged": result.feasible, "gap": result.final_gap,
            "n_iterations": result.n_iterations,
        })
    except Exception as exc:
        print(f"  [WARN] Feasible case raised: {exc}")
        rows.append({
            "part": "feasibility", "case": "feasible", "N": 100,
            "converged": False, "gap": np.nan, "n_iterations": np.nan,
        })

    # Infeasible case — force by patching RADIUS to near-zero via
    # the conditioning module so the conditioning set contains no samples
    try:
        import src.conditioning as cond_mod
        orig_radius = cond_mod.RADIUS
        cond_mod.RADIUS = 1e-12          # shrink conditioning ball to nothing
        try:
            result_inf = solve_ubcdro(
                X, Y, H_FUNC, LOSS_FUNC, LOSS_LIP, H_DERIV_SUP,
                OMEGA1, OMEGA2, PSI_TOL, MAX_ITER,
            )
            print(f"  Infeasible — converged={result_inf.feasible} "
                  f"(expected False or infeasibility signal)")
            rows.append({
                "part": "feasibility", "case": "infeasible", "N": 100,
                "converged": result_inf.feasible,
                "gap": result_inf.final_gap, "n_iterations": result_inf.n_iterations,
            })
        except Exception as exc:
            print(f"  Infeasible — raised {type(exc).__name__} (expected): {exc}")
            rows.append({
                "part": "feasibility", "case": "infeasible", "N": 100,
                "converged": False, "gap": np.nan, "n_iterations": np.nan,
            })
        finally:
            cond_mod.RADIUS = orig_radius
    except ImportError:
        print("  [WARN] Could not import src.conditioning to test infeasible case.")


# ---------------------------------------------------------------------------
# Part 2 — Convergence
# ---------------------------------------------------------------------------

def _run_part2_convergence(rows):
    """Validate monotone lower bounds and gap trajectories."""
    print("\n=== Part 2: Convergence Validation ===")
    conv_records = []

    for N in N_GRID_CONV:
        print(f"  N={N:3d}:")
        for rep in range(N_REPLICATIONS):
            seed = 100 + rep * 13 + N
            np.random.seed(seed)
            X, Y = generate_samples(N, seed=seed)

            t0 = time.perf_counter()
            try:
                result = solve_ubcdro(
                    X, Y, H_FUNC, LOSS_FUNC, LOSS_LIP, H_DERIV_SUP,
                    OMEGA1, OMEGA2, PSI_TOL, MAX_ITER,
                )
                runtime = time.perf_counter() - t0

                lb = list(result.lower_bounds)
                ub = list(result.upper_bounds)
                gaps = [u - l for u, l in zip(result.upper_bounds, result.lower_bounds)]

                lb_mono = all(lb[i] <= lb[i + 1] + 1e-9 for i in range(len(lb) - 1))
                ub_ge_lb = all(u >= l - 1e-9 for u, l in zip(ub, lb))

                print(f"    rep={rep}: iters={result.n_iterations:3d}, "
                      f"gap={result.final_gap:.2e}, t={runtime:.3f}s, "
                      f"lb_mono={lb_mono}, ub≥lb={ub_ge_lb}")

                rec = {
                    "N": N, "replication": rep,
                    "n_iterations": result.n_iterations,
                    "final_gap": result.final_gap, "runtime": runtime,
                    "lb_nondecreasing": lb_mono, "ub_ge_lb": ub_ge_lb,
                    "converged": result.feasible,
                }
                conv_records.append(rec)
                rows.append({"part": "convergence", **rec})

            except Exception as exc:
                runtime = time.perf_counter() - t0
                print(f"    [WARN] rep={rep}: {exc}")
                rec = {
                    "N": N, "replication": rep,
                    "n_iterations": np.nan, "final_gap": np.nan,
                    "runtime": runtime, "lb_nondecreasing": np.nan,
                    "ub_ge_lb": np.nan, "converged": False,
                }
                conv_records.append(rec)
                rows.append({"part": "convergence", **rec})

    return conv_records


def _get_representative_result():
    """Return one full CuttingPlaneResult for N=100 to use in plots."""
    for rep in range(N_REPLICATIONS):
        seed = 100 + rep * 13 + 100
        try:
            X, Y = generate_samples(100, seed=seed)
            return solve_ubcdro(
                X, Y, H_FUNC, LOSS_FUNC, LOSS_LIP, H_DERIV_SUP,
                OMEGA1, OMEGA2, PSI_TOL, MAX_ITER,
            )
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Part 3 — Correctness
# ---------------------------------------------------------------------------

def _run_part3_correctness(rows):
    """Compare cutting-plane objective to direct scipy minimisation (N=20)."""
    print("\n=== Part 3: Correctness Check (N=20) ===")
    X_small, Y_small = generate_samples(20, seed=42)
    n_assets = Y_small.shape[1]

    # --- Cutting-plane solution ---
    try:
        cp_result = solve_ubcdro(
            X_small, Y_small, H_FUNC, LOSS_FUNC, LOSS_LIP, H_DERIV_SUP,
            OMEGA1, OMEGA2, PSI_TOL, MAX_ITER,
        )
        cp_obj = float(cp_result.obj_value)
        print(f"  Cutting-plane objective : {cp_obj:.6f}")
    except Exception as exc:
        print(f"  [WARN] Cutting-plane failed: {exc}")
        cp_obj = np.nan

    # --- Direct scipy minimisation on the same empirical conditional risk ---
    # We minimise the empirical distortion risk on the full training set as a
    # lower bound for the UBCDRO objective; the two should agree within 1e-3
    # when the uncertainty radii are calibrated to near-zero.
    def objective(alpha):
        try:
            losses = LOSS_FUNC(Y_small @ alpha)  # loss_func takes portfolio return z=Y@alpha
            return float(empirical_distortion_risk(losses, H_FUNC))
        except Exception:
            return np.inf

    alpha0 = np.ones(n_assets) / n_assets
    constraints = [{"type": "eq", "fun": lambda a: float(np.sum(a)) - 1.0}]
    bounds = [(0.0, 1.0)] * n_assets

    try:
        sp_result = minimize(
            objective, alpha0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 2000},
        )
        sp_obj = float(sp_result.fun)
        print(f"  Direct scipy objective  : {sp_obj:.6f}")
    except Exception as exc:
        print(f"  [WARN] scipy failed: {exc}")
        sp_obj = np.nan

    diff = abs(cp_obj - sp_obj) if not (np.isnan(cp_obj) or np.isnan(sp_obj)) else np.nan
    within_tol = bool(diff < 1e-3) if not np.isnan(diff) else False
    print(f"  |Δ| = {diff:.2e}  (threshold 1e-3)  within_tol={within_tol}")

    rows.append({
        "part": "correctness", "N": 20, "replication": 0,
        "cp_objective": cp_obj, "direct_objective": sp_obj,
        "difference": diff, "within_tol": within_tol,
    })


# ---------------------------------------------------------------------------
# Part 4 — Scalability profile
# ---------------------------------------------------------------------------

def _run_part4_scalability(conv_records, rows):
    """Report median runtime and iteration count per N."""
    print("\n=== Part 4: Scalability Profile ===")
    df_conv = pd.DataFrame(conv_records)
    if df_conv.empty:
        print("  No convergence data available.")
        return

    profile = (
        df_conv.groupby("N")[["runtime", "n_iterations", "final_gap"]]
        .median()
        .reset_index()
    )
    print(profile.to_string(index=False))

    for _, r in profile.iterrows():
        rows.append({
            "part": "scalability",
            "N": int(r["N"]),
            "median_runtime": r["runtime"],
            "median_iters": r["n_iterations"],
            "median_gap": r["final_gap"],
        })


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _make_convergence_plot(result):
    """Gap vs iteration for one representative run."""
    fig, ax = plt.subplots(figsize=(7, 4))

    if result is not None and result is not None and len(result.upper_bounds) > 0:
        iters = range(len(result.upper_bounds))
        gaps_plot = [u - l for u, l in zip(result.upper_bounds, result.lower_bounds)]
        ax.semilogy(iters, gaps_plot, "b-o", markersize=4, label="Gap")
        ax.axhline(PSI_TOL, color="red", linestyle="--",
                   linewidth=1.4, label=f"Tolerance {PSI_TOL:.0e}")

        if hasattr(result, "lower_bounds") and len(result.lower_bounds) > 0:
            ax2 = ax.twinx()
            ax2.plot(range(len(result.lower_bounds)), result.lower_bounds,
                     "g--", linewidth=1, alpha=0.7, label="Lower bound")
            ax2.plot(range(len(result.upper_bounds)), result.upper_bounds,
                     "r--", linewidth=1, alpha=0.7, label="Upper bound")
            ax2.set_ylabel("Objective bound")
            ax2.legend(fontsize=7, loc="center right")

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Gap (log scale)")
        ax.set_title("Cutting-Plane Convergence (N=100, representative run)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No result available",
                ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp2_convergence.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Convergence figure saved → {fig_path}")


def _make_scalability_plot(conv_records):
    """Median runtime and iteration count vs N."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    df_conv = pd.DataFrame(conv_records)
    if not df_conv.empty:
        profile = (
            df_conv.groupby("N")[["runtime", "n_iterations"]]
            .median()
            .reset_index()
        )
        ax1.plot(profile["N"], profile["runtime"], "b-o", markersize=6)
        ax1.set_xlabel("Training samples $N$")
        ax1.set_ylabel("Median runtime (s)")
        ax1.set_title("Runtime vs $N$")
        ax1.grid(True, alpha=0.3)

        ax2.plot(profile["N"], profile["n_iterations"], "r-s", markersize=6)
        ax2.set_xlabel("Training samples $N$")
        ax2.set_ylabel("Median iterations")
        ax2.set_title("Iterations to convergence vs $N$")
        ax2.grid(True, alpha=0.3)
    else:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "No data available",
                    ha="center", va="center", transform=ax.transAxes)

    fig.suptitle("Exp 2: Cutting-Plane Scalability", fontsize=12)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp2_scalability.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Scalability figure saved → {fig_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_experiment2():
    """Run all four algorithmic-validation sub-experiments."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    rows = []

    _run_part1_feasibility(rows)
    conv_records = _run_part2_convergence(rows)
    rep_result = _get_representative_result()
    _run_part3_correctness(rows)
    _run_part4_scalability(conv_records, rows)

    # Save CSV
    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "exp2_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved → {csv_path}")

    # Figures
    _make_convergence_plot(rep_result)
    _make_scalability_plot(conv_records)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_experiment2()
