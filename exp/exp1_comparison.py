"""Experiment 1: Monte Carlo comparison of SAA, UDRO, CSAA, CDRO, and UB-CDRO.

Evaluates all five models across four distortion/loss configurations
and six training-sample sizes, measuring in-sample and out-of-sample
conditional risk over 20 Monte Carlo replications.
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
from src.oracle import compute_conditional_oracle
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

# (key, h_func, loss_func, h_label, loss_label)
CONFIGS = [
    ("h1_linear", h1, loss_linear, "h1", "linear"),
    ("h1_pwl",    h1, loss_pwl,    "h1", "pwl"),
    ("h2_linear", h2, loss_linear, "h2", "linear"),
    ("h2_pwl",    h2, loss_pwl,    "h2", "pwl"),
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
    """Fit all five models and return {name: alpha | None}."""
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


def _eval_risk(alpha, Y_test, h_func, loss_func):
    """Return empirical distortion risk; NaN on failure."""
    if alpha is None:
        return np.nan
    try:
        losses = loss_func(Y_test @ alpha)   # loss_func takes portfolio return z
        return float(empirical_distortion_risk(losses, h_func))
    except Exception as exc:
        print(f"    [WARN] Evaluation failed: {exc}")
        return np.nan


def _compute_stats(values):
    """Return (mean, p15, p85) ignoring NaN."""
    arr = np.asarray(values, dtype=float)
    return (
        float(np.nanmean(arr)),
        float(np.nanpercentile(arr, 15)),
        float(np.nanpercentile(arr, 85)),
    )


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment1():
    """Run Monte Carlo comparison and save results/figures."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Shared conditional test set — generated once, reused for all evaluations
    print("Generating shared conditional test set …")
    X_test, Y_test = generate_conditional_samples(N_TEST, seed=9999,
                                                   batch_size=N_TEST)
    print(f"  Test set shape: X={X_test.shape}, Y={Y_test.shape}")

    csv_path = os.path.join(RESULTS_DIR, "exp1_results.csv")
    all_rows = []

    for cfg_name, h_func, loss_func, h_label, loss_label in CONFIGS:
        loss_lip = loss_lipschitz(loss_label)
        print(f"\n{'='*60}")
        print(f"Config: {cfg_name}  (h={h_label}, loss={loss_label})")
        print(f"{'='*60}")

        # ------------------------------------------------------------------
        # Conditional oracle (computed once per config)
        # ------------------------------------------------------------------
        print(f"  Computing conditional oracle (N={N_ORACLE}) …")
        oracle_risk = np.nan
        try:
            oracle_alpha, oracle_risk = compute_conditional_oracle(
                N_ORACLE, seed=1234,
                h_func=h_func, loss_func=loss_func, loss_lip=loss_lip,
            )
            print(f"  Oracle conditional risk: {oracle_risk:.6f}")
        except Exception as exc:
            print(f"  [WARN] Oracle failed: {exc}")

        all_rows.append({
            "config": cfg_name, "N": np.nan, "replication": np.nan,
            "model": "oracle_cond",
            "risk_cond": oracle_risk, "risk_marg": np.nan,
        })

        # ------------------------------------------------------------------
        # Monte Carlo loop over N
        # ------------------------------------------------------------------
        for N in N_GRID:
            print(f"\n  N={N:3d}  ({N_REPLICATIONS} replications)")
            rep_risks = {m: [] for m in MODEL_NAMES}

            for rep in range(1, N_REPLICATIONS + 1):
                seed = 42 + 1000 * rep + N
                np.random.seed(seed)
                X_train, Y_train = generate_samples(N, seed=seed)

                alphas = _fit_all(X_train, Y_train, h_func, loss_func, loss_lip)

                for model_name in MODEL_NAMES:
                    alpha = alphas[model_name]
                    risk_cond = _eval_risk(alpha, Y_test, h_func, loss_func)
                    rep_risks[model_name].append(risk_cond)
                    all_rows.append({
                        "config": cfg_name, "N": N, "replication": rep,
                        "model": model_name,
                        "risk_cond": risk_cond, "risk_marg": np.nan,
                    })

            # Summary per N
            for model_name in MODEL_NAMES:
                mean_, p15_, p85_ = _compute_stats(rep_risks[model_name])
                print(f"    {model_name:8s}  mean={mean_:.4f}  "
                      f"[{p15_:.4f}, {p85_:.4f}]")

            # Intermediate save after every N
            pd.DataFrame(all_rows).to_csv(csv_path, index=False)
            print(f"  → Intermediate CSV saved ({len(all_rows)} rows).")

    # Final save
    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    print(f"\nAll results saved → {csv_path}")

    _make_figure(df)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _make_figure(df):
    """4-panel (2×2) figure: rows=distortion, cols=loss."""
    config_positions = {
        "h1_linear": (0, 0),
        "h1_pwl":    (0, 1),
        "h2_linear": (1, 0),
        "h2_pwl":    (1, 1),
    }
    config_titles = {
        "h1_linear": r"$h_1$, Linear Loss",
        "h1_pwl":    r"$h_1$, PWL Loss",
        "h2_linear": r"$h_2$, Linear Loss",
        "h2_pwl":    r"$h_2$, PWL Loss",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    for cfg_name, (row, col) in config_positions.items():
        ax = axes[row][col]

        model_df = df[(df["config"] == cfg_name) & (~df["N"].isna())]
        oracle_rows = df[
            (df["config"] == cfg_name) & (df["model"] == "oracle_cond")
        ]["risk_cond"].values
        oracle_val = oracle_rows[0] if len(oracle_rows) > 0 else np.nan

        for model_name in MODEL_NAMES:
            m_df = model_df[model_df["model"] == model_name]
            ns = sorted(m_df["N"].unique())
            means, p15s, p85s = [], [], []
            for n in ns:
                vals = m_df[m_df["N"] == n]["risk_cond"].values
                means.append(np.nanmean(vals))
                p15s.append(np.nanpercentile(vals, 15))
                p85s.append(np.nanpercentile(vals, 85))

            ax.plot(
                ns, means,
                color=MODEL_COLORS[model_name],
                linestyle=MODEL_STYLES[model_name],
                marker=MODEL_MARKERS[model_name],
                markersize=4, linewidth=1.5, label=model_name,
            )
            ax.fill_between(
                ns, p15s, p85s,
                color=MODEL_COLORS[model_name], alpha=0.12,
            )

        if not np.isnan(oracle_val):
            ax.axhline(
                oracle_val, color="black", linestyle="--",
                linewidth=1.5, label="Oracle",
            )

        ax.set_title(config_titles[cfg_name], fontsize=10)
        ax.set_xlabel("Training samples $N$")
        ax.set_ylabel("Conditional risk")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Exp 1: Monte Carlo Comparison — Conditional Risk vs $N$",
        fontsize=13,
    )
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp1_figure.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved → {fig_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_experiment1()
