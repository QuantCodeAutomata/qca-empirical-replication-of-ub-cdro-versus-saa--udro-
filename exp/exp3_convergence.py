"""Experiment 3: Target-convergence analysis.

For two representative configurations (h1/loss_linear, h1/loss_pwl):
  1. Compute conditional and marginal oracle solutions and cross-risks.
  2. Over N_GRID × 20 replications, fit all five models and evaluate on both
     conditional and marginal test sets.
  3. Report gap to each oracle and L2 distance to conditional oracle.
  4. Produce a 2×3 figure (row=config, col=panel A/B/C).
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dgp import generate_conditional_samples, generate_samples
from src.models import CDRO, CSAA, SAA, UBCDRO, UDRO
from src.oracle import compute_conditional_oracle, compute_marginal_oracle
from src.risk import (
    dh1_sup,
    dh2_sup,
    empirical_distortion_risk,
    h1,
    h2,
    loss_linear,
    loss_lipschitz,
    loss_pwl,
)

_H_DERIV_SUP = {id(h1): dh1_sup(), id(h2): dh2_sup()}

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
)

N_GRID = [50, 100, 150, 200, 300, 400]
N_REPLICATIONS = 20
N_TEST = 50_000
N_ORACLE = 50_000

OMEGA1 = 0.05
OMEGA2 = 0.95
PSI_TOL = 1e-4
MAX_ITER = 50

# Two representative configurations
CONFIGS = [
    ("h1_linear", h1, loss_linear, "h1", "linear"),
    ("h1_pwl",    h1, loss_pwl,    "h1", "pwl"),
]

MODEL_NAMES = ["SAA", "UDRO", "CSAA", "CDRO", "UBCDRO"]
MODEL_COLORS = {
    "SAA":    "C0",
    "UDRO":   "C1",
    "CSAA":   "C2",
    "CDRO":   "C3",
    "UBCDRO": "C4",
}
MODEL_STYLES = {
    "SAA":    "-",
    "UDRO":   "--",
    "CSAA":   "-.",
    "CDRO":   ":",
    "UBCDRO": "-",
}
MODEL_MARKERS = {
    "SAA":    "o",
    "UDRO":   "s",
    "CSAA":   "^",
    "CDRO":   "D",
    "UBCDRO": "*",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fit_all(X_train, Y_train, h_func, loss_func, loss_lip):
    """Fit all five models; return {name: alpha | None}."""
    h_sup = _H_DERIV_SUP.get(id(h_func), dh1_sup())
    specs = {
        "SAA":    SAA(h_func, loss_func, loss_lip),
        "UDRO":   UDRO(h_func, loss_func, loss_lip, h_deriv_sup=h_sup),
        "CSAA":   CSAA(h_func, loss_func, loss_lip),
        "CDRO":   CDRO(h_func, loss_func, loss_lip, h_deriv_sup=h_sup),
        "UBCDRO": UBCDRO(h_func, loss_func, loss_lip,
                         h_deriv_sup=h_sup,
                         omega1=OMEGA1, omega2=OMEGA2,
                         psi_tol=PSI_TOL, max_iter=MAX_ITER),
    }
    alphas = {}
    for name, model in specs.items():
        try:
            alphas[name] = model.fit(X_train, Y_train)
        except Exception as exc:
            print(f"    [WARN] {name} failed: {exc}")
            alphas[name] = None
    return alphas


def _eval_risk(alpha, Y, h_func, loss_func):
    """Empirical distortion risk; NaN on failure."""
    if alpha is None:
        return np.nan
    try:
        losses = loss_func(Y @ alpha)   # loss_func takes portfolio return z
        return float(empirical_distortion_risk(losses, h_func))
    except Exception:
        return np.nan


def _l2(a, b):
    """L2 distance; NaN if either is None."""
    if a is None or b is None:
        return np.nan
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _group_stats(df_model, col):
    """Return DataFrame with columns [N, mean, p15, p85] for one model/metric."""
    records = []
    for n, grp in df_model.groupby("N"):
        vals = grp[col].values.astype(float)
        records.append({
            "N":   n,
            "mean": np.nanmean(vals),
            "p15":  np.nanpercentile(vals, 15),
            "p85":  np.nanpercentile(vals, 85),
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment3():
    """Run target-convergence analysis and save results/figures."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Shared test sets (generated once)
    print("Generating conditional test set …")
    X_cond_test, Y_cond_test = generate_conditional_samples(
        N_TEST, seed=8888, batch_size=N_TEST
    )
    print("Generating marginal test set …")
    X_marg_test, Y_marg_test = generate_samples(N_TEST, seed=7777)
    print(f"  Cond test:  X={X_cond_test.shape}, Y={Y_cond_test.shape}")
    print(f"  Marg test:  X={X_marg_test.shape}, Y={Y_marg_test.shape}")

    csv_path = os.path.join(RESULTS_DIR, "exp3_results.csv")
    all_rows = []

    for cfg_name, h_func, loss_func, h_label, loss_label in CONFIGS:
        loss_lip = loss_lipschitz(loss_label)
        print(f"\n{'='*60}")
        print(f"Config: {cfg_name}  (h={h_label}, loss={loss_label})")
        print(f"{'='*60}")

        # ------------------------------------------------------------------
        # Step 1 — Oracle solutions
        # ------------------------------------------------------------------
        print(f"  Computing conditional oracle (N={N_ORACLE}) …")
        oracle_alpha_cond, oracle_risk_cond_train = None, np.nan
        try:
            oracle_alpha_cond, oracle_risk_cond_train = compute_conditional_oracle(
                N_ORACLE, seed=2000,
                h_func=h_func, loss_func=loss_func, loss_lip=loss_lip,
            )
        except Exception as exc:
            print(f"  [WARN] Conditional oracle failed: {exc}")

        print(f"  Computing marginal oracle (N={N_ORACLE}) …")
        oracle_alpha_marg, oracle_risk_marg_train = None, np.nan
        try:
            oracle_alpha_marg, oracle_risk_marg_train = compute_marginal_oracle(
                N_ORACLE, seed=2000,
                h_func=h_func, loss_func=loss_func, loss_lip=loss_lip,
            )
        except Exception as exc:
            print(f"  [WARN] Marginal oracle failed: {exc}")

        # Evaluate oracle portfolios on both test sets
        r_cond_cond = _eval_risk(oracle_alpha_cond, Y_cond_test, h_func, loss_func)
        r_cond_marg = _eval_risk(oracle_alpha_cond, Y_marg_test, h_func, loss_func)
        r_marg_cond = _eval_risk(oracle_alpha_marg, Y_cond_test, h_func, loss_func)
        r_marg_marg = _eval_risk(oracle_alpha_marg, Y_marg_test, h_func, loss_func)

        print("\n  Oracle cross-risks:")
        print(f"    Cond risk  of α*_cond : {r_cond_cond:.4f}")
        print(f"    Cond risk  of α*_marg : {r_marg_cond:.4f}")
        print(f"    Marg risk  of α*_cond : {r_cond_marg:.4f}")
        print(f"    Marg risk  of α*_marg : {r_marg_marg:.4f}")

        if oracle_alpha_cond is not None:
            print(f"    α*_cond : {np.round(oracle_alpha_cond, 4)}")
        if oracle_alpha_marg is not None:
            print(f"    α*_marg : {np.round(oracle_alpha_marg, 4)}")

        # Record oracle rows (N=NaN marks oracle, not a training-size result)
        all_rows.append({
            "config": cfg_name, "N": np.nan, "replication": np.nan,
            "model": "oracle_cond",
            "risk_cond": r_cond_cond, "risk_marg": r_cond_marg,
            "gap_cond": 0.0,        "gap_marg": np.nan,
            "l2_to_oracle_cond": 0.0, "l2_to_oracle_marg": np.nan,
        })
        all_rows.append({
            "config": cfg_name, "N": np.nan, "replication": np.nan,
            "model": "oracle_marg",
            "risk_cond": r_marg_cond, "risk_marg": r_marg_marg,
            "gap_cond": np.nan,      "gap_marg": 0.0,
            "l2_to_oracle_cond": np.nan, "l2_to_oracle_marg": 0.0,
        })

        # ------------------------------------------------------------------
        # Step 2 — Monte Carlo loop
        # ------------------------------------------------------------------
        for N in N_GRID:
            print(f"\n  N={N:3d}  ({N_REPLICATIONS} replications)")
            for rep in range(1, N_REPLICATIONS + 1):
                seed = 42 + 1000 * rep + N
                np.random.seed(seed)
                X_train, Y_train = generate_samples(N, seed=seed)

                alphas = _fit_all(X_train, Y_train, h_func, loss_func, loss_lip)

                for model_name in MODEL_NAMES:
                    alpha = alphas[model_name]
                    risk_cond = _eval_risk(alpha, Y_cond_test, h_func, loss_func)
                    risk_marg = _eval_risk(alpha, Y_marg_test, h_func, loss_func)

                    gap_cond = (risk_cond - r_cond_cond
                                if not (np.isnan(risk_cond) or np.isnan(r_cond_cond))
                                else np.nan)
                    gap_marg = (risk_marg - r_marg_marg
                                if not (np.isnan(risk_marg) or np.isnan(r_marg_marg))
                                else np.nan)

                    all_rows.append({
                        "config": cfg_name, "N": N, "replication": rep,
                        "model": model_name,
                        "risk_cond": risk_cond,
                        "risk_marg": risk_marg,
                        "gap_cond":  gap_cond,
                        "gap_marg":  gap_marg,
                        "l2_to_oracle_cond": _l2(alpha, oracle_alpha_cond),
                        "l2_to_oracle_marg": _l2(alpha, oracle_alpha_marg),
                    })

            # Intermediate save after each N
            pd.DataFrame(all_rows).to_csv(csv_path, index=False)
            print(f"  → Saved after N={N}.")

    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    print(f"\nAll results saved → {csv_path}")

    _make_figure(df)


# ---------------------------------------------------------------------------
# Figure (2 rows × 3 cols)
# ---------------------------------------------------------------------------

def _make_figure(df):
    """2×3 figure: rows=config, cols=Panel A (gap_cond) / B (gap_marg) / C (L2)."""
    configs = ["h1_linear", "h1_pwl"]
    config_titles = {
        "h1_linear": r"$h_1$, Linear Loss",
        "h1_pwl":    r"$h_1$, PWL Loss",
    }
    panel_specs = [
        ("gap_cond",          r"$\Delta$ Conditional Risk",             "Panel A"),
        ("gap_marg",          r"$\Delta$ Marginal Risk",                "Panel B"),
        ("l2_to_oracle_cond", r"$\|\hat\alpha - \alpha^*_{cond}\|_2$",  "Panel C"),
    ]

    fig, axes = plt.subplots(
        len(configs), len(panel_specs),
        figsize=(14, 8),
        sharey="col",
    )

    for row_idx, cfg_name in enumerate(configs):
        cfg_df = df[(df["config"] == cfg_name) & (~df["N"].isna())]

        for col_idx, (col, ylabel, panel_label) in enumerate(panel_specs):
            ax = axes[row_idx][col_idx]

            for model_name in MODEL_NAMES:
                m_df = cfg_df[cfg_df["model"] == model_name]
                stats = _group_stats(m_df, col)
                if stats.empty:
                    continue

                ax.plot(
                    stats["N"], stats["mean"],
                    color=MODEL_COLORS[model_name],
                    linestyle=MODEL_STYLES[model_name],
                    marker=MODEL_MARKERS[model_name],
                    markersize=4, linewidth=1.5, label=model_name,
                )
                ax.fill_between(
                    stats["N"], stats["p15"], stats["p85"],
                    color=MODEL_COLORS[model_name], alpha=0.12,
                )

            # Zero reference line for gap panels
            if col in ("gap_cond", "gap_marg"):
                ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")

            title = f"{config_titles[cfg_name]}\n{panel_label}"
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Training samples $N$")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=6, loc="upper right")
            ax.grid(True, alpha=0.3)

    fig.suptitle("Exp 3: Target-Convergence Analysis", fontsize=13)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp3_figure.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved → {fig_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_experiment3()
