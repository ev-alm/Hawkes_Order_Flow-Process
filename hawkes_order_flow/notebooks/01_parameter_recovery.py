"""
notebooks/01_parameter_recovery.py
------------------------------------
Parameter Recovery Demonstration

Demonstrates that MLE correctly recovers known parameters from simulated data.
Each step matches the validation requirements in the technical spec.

Run from project root:
    python notebooks/01_parameter_recovery.py
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.bivariate_hawkes  import HawkesParams
from src.simulate_hawkes   import simulate_bivariate_hawkes, verify_simulation
from src.mle_calibration   import parameter_recovery_test
from src.alpha_signal      import compute_goodness_of_fit

# ── True parameters ───────────────────────────────────────────────────
TRUE = HawkesParams(
    mu_b=0.30,  mu_s=0.30,
    alpha_bb=0.80, alpha_bs=0.30,
    alpha_sb=0.30, alpha_ss=0.80,
    beta_bb=2.00,  beta_bs=1.00,
    beta_sb=1.00,  beta_ss=2.00,
)

SEP = "=" * 65

print(SEP)
print("  HAWKES PROCESS — PARAMETER RECOVERY DEMONSTRATION")
print(SEP)
print(f"\nTrue parameters:\n{TRUE}")

# ── Step 1: Simulate ──────────────────────────────────────────────────
print(f"\n{'─'*65}")
print("STEP 1 — Simulate bivariate Hawkes process  (T = 12 000 s)")
print(f"{'─'*65}")

T = 12_000.0
bt, st, at, tp = simulate_bivariate_hawkes(TRUE, T=T, seed=42)
diag           = verify_simulation(bt, st, TRUE, T)

print(f"  Total events  : {len(at):>7,}")
print(f"  Buy  events   : {diag['n_buy']:>7,}")
print(f"  Sell events   : {diag['n_sell']:>7,}")
print(f"  Empirical  λ_b: {diag['empirical_rate_b']:.4f} ev/s")
print(f"  Theoretical λ_b:{diag['theoretical_rate_b']:.4f} ev/s  (error {diag['rate_error_b_pct']:.1f}%)")
print(f"  Empirical  λ_s: {diag['empirical_rate_s']:.4f} ev/s")
print(f"  Theoretical λ_s:{diag['theoretical_rate_s']:.4f} ev/s  (error {diag['rate_error_s_pct']:.1f}%)")
print(f"  Spectral radius:{diag['spectral_radius']:.4f}  ({'STATIONARY ✓' if diag['is_stationary'] else 'NON-STATIONARY ✗'})")

# ── Step 2: Fit MLE ───────────────────────────────────────────────────
print(f"\n{'─'*65}")
print("STEP 2 — Fit MLE  (L-BFGS-B, 5 restarts)")
print(f"{'─'*65}")

result = parameter_recovery_test(TRUE, T=T, n_restarts=5, seed=42)
fitted = result["fitted_params"]

NAMES  = ["mu_b","mu_s","alpha_bb","alpha_bs","alpha_sb","alpha_ss",
          "beta_bb","beta_bs","beta_sb","beta_ss"]
TRUE_V = TRUE.to_array()
FIT_V  = fitted.to_array()
ERRS   = [result["param_errors"][n] for n in NAMES]

print(f"\n  {'Parameter':<12} {'True':>8} {'Fitted':>8} {'Error%':>8}  Status")
print(f"  {'-'*50}")
for name, tv, fv, err in zip(NAMES, TRUE_V, FIT_V, ERRS):
    status = "✓" if err < 20 else "✗ FAIL"
    print(f"  {name:<12} {tv:>8.4f} {fv:>8.4f} {err:>7.1f}%  {status}")

print(f"\n  Max error        : {result['max_pct_error']:.1f}%")
print(f"  Mean error       : {result['mean_pct_error']:.1f}%")
print(f"  All within 20%   : {'PASS ✓' if result['all_within_20pct'] else 'FAIL ✗'}")
print(f"  Optimizer success: {result['optimizer_success']}")
print(f"  Log-likelihood   : {result['log_likelihood']:.2f}")

# ── Step 3: Goodness-of-fit ───────────────────────────────────────────
print(f"\n{'─'*65}")
print("STEP 3 — Goodness-of-fit  (time-rescaling theorem, KS test)")
print(f"{'─'*65}")

gof = compute_goodness_of_fit(at, tp, fitted, T=T)
for stream, prefix in [("Buy ", "buy"), ("Sell", "sell")]:
    stat  = gof[f"{prefix}_ks_stat"]
    pval  = gof[f"{prefix}_ks_pval"]
    ok    = gof[f"{prefix}_passes"]
    print(f"  {stream} stream — KS stat: {stat:.4f}, p-value: {pval:.4f}  "
          f"{'PASS ✓  (p > 0.05)' if ok else 'FAIL ✗  (p ≤ 0.05)'}")

# ── Step 4: Stationarity check ────────────────────────────────────────
print(f"\n{'─'*65}")
print("STEP 4 — Stationarity check on fitted parameters")
print(f"{'─'*65}")
sr = fitted.spectral_radius()
print(f"  Spectral radius of branching matrix: {sr:.4f}  "
      f"{'< 0.99 ✓  PASS' if sr < 0.99 else '>= 0.99 ✗  FAIL'}")

# ── Step 5: Plots ─────────────────────────────────────────────────────
print(f"\n{'─'*65}")
print("STEP 5 — Saving plots  ->  notebooks/parameter_recovery.png")
print(f"{'─'*65}")

fig = plt.figure(figsize=(16, 11))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)
fig.suptitle("Hawkes Process — Parameter Recovery", fontsize=15, fontweight="bold")

# --- Plot A: True vs Fitted bar chart ---
ax = fig.add_subplot(gs[0, :2])
x  = np.arange(len(NAMES))
ax.bar(x - 0.2, TRUE_V, 0.38, label="True",       color="#2196F3", alpha=0.85)
ax.bar(x + 0.2, FIT_V,  0.38, label="Fitted MLE", color="#FF7043", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(NAMES, rotation=40, ha="right", fontsize=9)
ax.set_ylabel("Parameter value")
ax.set_title("True vs Fitted Parameters")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)

# --- Plot B: % recovery errors ---
ax = fig.add_subplot(gs[0, 2])
colors = ["#43A047" if e < 20 else "#E53935" for e in ERRS]
ax.barh(NAMES[::-1], ERRS[::-1], color=colors[::-1], alpha=0.85)
ax.axvline(x=20, color="red", linestyle="--", linewidth=1.5, label="20% limit")
ax.set_xlabel("Recovery error (%)")
ax.set_title("Parameter Errors")
ax.legend(fontsize=8)
ax.grid(True, axis="x", alpha=0.3)

# --- Plot C: Event process (first 60 s) ---
ax = fig.add_subplot(gs[1, 0])
mask  = at <= 60.0
bm    = tp[mask] == 0
sm    = tp[mask] == 1
ax.scatter(at[mask][bm],  np.ones(bm.sum()),  marker="|", s=250,
           color="#43A047", alpha=0.5, label="Buy")
ax.scatter(at[mask][sm], -np.ones(sm.sum()),  marker="|", s=250,
           color="#E53935", alpha=0.5, label="Sell")
ax.set_xlim(0, 60)
ax.set_ylim(-2, 2)
ax.set_yticks([])
ax.set_xlabel("Time (seconds)")
ax.set_title("Event Stream (first 60 s)")
ax.legend(loc="upper right", fontsize=8)

# --- Plot D: Branching matrix heatmap ---
ax   = fig.add_subplot(gs[1, 1])
G_true  = TRUE.branching_matrix()
G_fitted = fitted.branching_matrix()
im = ax.imshow(
    np.abs(G_fitted - G_true),
    cmap="RdYlGn_r", vmin=0, vmax=0.1, aspect="auto"
)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["From buy", "From sell"])
ax.set_yticklabels(["To buy", "To sell"])
ax.set_title("|Fitted G − True G|")
plt.colorbar(im, ax=ax, fraction=0.046)

# --- Plot E: Spectral radius comparison ---
ax  = fig.add_subplot(gs[1, 2])
cats = ["True\nSpec. Radius", "Fitted\nSpec. Radius", "Stability\nBound"]
vals = [TRUE.spectral_radius(), fitted.spectral_radius(), 1.0]
cols = ["#2196F3", "#FF7043", "#9E9E9E"]
bars = ax.bar(cats, vals, color=cols, alpha=0.85)
ax.axhline(y=1.0, color="red", linestyle="--", linewidth=1.5)
ax.set_ylim(0, 1.3)
ax.set_ylabel("Spectral radius")
ax.set_title("Stationarity Check")
for bar, val in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
            f"{val:.3f}", ha="center", va="bottom", fontsize=9)

out = pathlib.Path(__file__).parent / "parameter_recovery.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"  Saved: {out}")

print(f"\n{SEP}")
print("  PARAMETER RECOVERY COMPLETE")
print(SEP)
