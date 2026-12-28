"""
notebooks/02_backtest_dashboard.py
------------------------------------
Full pipeline: Simulate -> Calibrate -> Generate Alpha -> Backtest -> Compare OFI

Run from project root:
    python notebooks/02_backtest_dashboard.py
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.bivariate_hawkes import HawkesParams
from src.simulate_hawkes  import simulate_bivariate_hawkes
from src.mle_calibration  import fit_hawkes
from src.alpha_signal     import compute_alpha_signals, compute_goodness_of_fit
from src.backtest         import run_backtest, compute_ofi_benchmark, cost_sweep
from src.utils            import train_test_split_events, generate_synthetic_prices

SEP = "=" * 65

SIM_PARAMS = HawkesParams(
    mu_b=0.50, mu_s=0.50,
    alpha_bb=0.35, alpha_bs=0.12,
    alpha_sb=0.10, alpha_ss=0.33,
    beta_bb=2.50,  beta_bs=2.00,
    beta_sb=1.80,  beta_ss=2.20,
)

print(SEP)
print("  HAWKES ALPHA — FULL BACKTEST PIPELINE")
print(SEP)

# ── Step 1: Generate tick data ────────────────────────────────────────
print("\n[1/6] Generating simulated tick data  (T = 10 000 s)...")
_, _, all_times, all_types = simulate_bivariate_hawkes(SIM_PARAMS, T=10_000.0, seed=123)
prices = generate_synthetic_prices(all_times, all_types, initial_price=30_000.0, seed=123)

n_buy  = int((all_types == 0).sum())
n_sell = int((all_types == 1).sum())
print(f"  Total events : {len(all_times):,}")
print(f"  Buy  events  : {n_buy:,}  ({100*n_buy/len(all_times):.1f}%)")
print(f"  Sell events  : {n_sell:,}  ({100*n_sell/len(all_times):.1f}%)")
print(f"  Price range  : {prices.min():.0f} – {prices.max():.0f}")

# ── Step 2: Train / test split ────────────────────────────────────────
print("\n[2/6] Train / test split  (70% / 30% — temporal, no shuffling)...")
(tr_t, tr_tp, tr_p), (te_t, te_tp, te_p) = train_test_split_events(
    all_times, all_types, prices, train_pct=0.70
)
print(f"  Train : {len(tr_t):,} events,  T_train = {tr_t[-1]:.0f} s")
print(f"  Test  : {len(te_t):,} events")

# ── Step 3: Calibrate on training data ───────────────────────────────
print("\n[3/6] Calibrating Hawkes model on training data  (MLE, 5 restarts)...")
T_train = float(tr_t[-1])
fitted, opt_result, _ = fit_hawkes(tr_t, tr_tp, T=T_train, n_restarts=5, seed=42)
print(f"  Optimizer converged : {opt_result.success}")
print(f"  Log-likelihood      : {-opt_result.fun:.2f}")
print(f"  Spectral radius     : {fitted.spectral_radius():.4f}  "
      f"({'stationary ✓' if fitted.is_stationary() else 'NON-STATIONARY ✗'})")
print(f"\n  Fitted parameters:")
print(f"    mu_b={fitted.mu_b:.4f},    mu_s={fitted.mu_s:.4f}")
print(f"    alpha_bb={fitted.alpha_bb:.4f}, alpha_bs={fitted.alpha_bs:.4f}")
print(f"    alpha_sb={fitted.alpha_sb:.4f}, alpha_ss={fitted.alpha_ss:.4f}")
print(f"    beta_bb={fitted.beta_bb:.4f},  beta_bs={fitted.beta_bs:.4f}")
print(f"    beta_sb={fitted.beta_sb:.4f},  beta_ss={fitted.beta_ss:.4f}")

# ── Step 4: Goodness of fit on training data ──────────────────────────
print("\n[4/6] Goodness-of-fit check on training data...")
gof = compute_goodness_of_fit(tr_t, tr_tp, fitted, T=T_train)
for stream, prefix in [("Buy ", "buy"), ("Sell", "sell")]:
    stat = gof[f"{prefix}_ks_stat"]
    pval = gof[f"{prefix}_ks_pval"]
    ok   = gof[f"{prefix}_passes"]
    print(f"  {stream} KS stat={stat:.4f}, p={pval:.4f}  "
          f"{'PASS ✓' if ok else 'FAIL ✗'}")

# ── Step 5: Generate alpha on test data ───────────────────────────────
print("\n[5/6] Generating alpha signals on out-of-sample test data...")
signal_df = compute_alpha_signals(te_t, te_tp, fitted)
print(f"  Mean lambda_b : {signal_df['lambda_b'].mean():.4f}")
print(f"  Mean lambda_s : {signal_df['lambda_s'].mean():.4f}")
print(f"  Alpha z-score : [{signal_df['z_score'].min():.2f}, "
      f"{signal_df['z_score'].max():.2f}]")

# ── Step 6: Backtest both strategies ─────────────────────────────────
print("\n[6/6] Running backtest — Hawkes alpha vs OFI benchmark...")

hawkes_res = run_backtest(
    signal_df, prices=te_p,
    spread_bps=2.0, entry_threshold=1.0, exit_threshold=0.3
)
ofi_res = compute_ofi_benchmark(
    te_t, te_tp, te_p, spread_bps=2.0
)

hm = hawkes_res["metrics"]
om = ofi_res["metrics"]

print(f"""
  ┌───────────────────────────────────────────────────────┐
  │                  PERFORMANCE COMPARISON               │
  ├──────────────────────┬─────────────────┬──────────────┤
  │ Metric               │  Hawkes Alpha   │  OFI Naive   │
  ├──────────────────────┼─────────────────┼──────────────┤
  │ Sharpe Ratio         │ {hm['sharpe_ratio']:>15.3f} │ {om['sharpe_ratio']:>12.3f} │
  │ Max Drawdown         │ {hm['max_drawdown']:>14.2%} │ {om['max_drawdown']:>11.2%} │
  │ Total Return         │ {hm['total_return']:>14.2%} │ {om['total_return']:>11.2%} │
  │ Hit Rate             │ {hm['hit_rate']:>14.1%} │ {om['hit_rate']:>11.1%} │
  │ N Trades             │ {hm['n_trades']:>15,d} │ {om['n_trades']:>12,d} │
  │ Profit Factor        │ {min(hm['profit_factor'],999):>15.2f} │ {min(om['profit_factor'],999):>12.2f} │
  └──────────────────────┴─────────────────┴──────────────┘
""")

# Validation checks
checks = [
    ("Hit rate > 52%",         hm["hit_rate"] > 0.52),
    ("Sharpe > 0.5 after costs", hm["sharpe_ratio"] > 0.5),
    ("Max drawdown < 15%",     abs(hm["max_drawdown"]) < 0.15),
    ("Hawkes Sharpe > OFI",    hm["sharpe_ratio"] > om["sharpe_ratio"]),
]
print("  Validation checks:")
for label, passed in checks:
    print(f"    {'✓ PASS' if passed else '✗ FAIL'}  {label}")

# Cost sweep
print("\n  Transaction cost robustness sweep (0.5 → 5 bps)...")
sweep_df = cost_sweep(signal_df, te_p, cost_range_bps=np.arange(0.5, 5.5, 0.5))
profitable_at = sweep_df[sweep_df["sharpe"] > 0]["cost_bps"]
if len(profitable_at):
    print(f"  Strategy profitable (Sharpe > 0) up to: {profitable_at.max():.1f} bps")
else:
    print("  Strategy not profitable at any cost level tested.")

# ── Plots ─────────────────────────────────────────────────────────────
print("\nGenerating dashboard plots...")

fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.35)
fig.suptitle("Hawkes Alpha Strategy — Backtest Dashboard", fontsize=15, fontweight="bold")

# 1. Equity curves
ax = fig.add_subplot(gs[0, :2])
ax.plot(hawkes_res["equity_curve"], color="#1565C0", lw=1.5, label="Hawkes Alpha")
ax.plot(ofi_res["equity_curve"],    color="#C62828", lw=1.2, alpha=0.75, label="OFI Naive")
ax.axhline(10_000, color="gray", ls="--", lw=0.8, alpha=0.6)
ax.set_title("Equity Curves (out-of-sample)"); ax.set_xlabel("Event index")
ax.set_ylabel("Portfolio value ($)"); ax.legend(); ax.grid(True, alpha=0.25)

# 2. Alpha z-score with thresholds
ax = fig.add_subplot(gs[0, 2])
n_plot = min(2_000, len(signal_df))
z = signal_df["z_score"].values[:n_plot]
ax.plot(z, color="#7B1FA2", lw=0.8, alpha=0.8)
ax.axhline( 1.0, color="#43A047", ls="--", lw=1.2, label="Entry ±1σ")
ax.axhline(-1.0, color="#43A047", ls="--", lw=1.2)
ax.axhline(0,    color="gray",    ls="-",  lw=0.5, alpha=0.4)
ax.fill_between(range(n_plot), z, 0, where=z >  1.0, alpha=0.15, color="#43A047")
ax.fill_between(range(n_plot), z, 0, where=z < -1.0, alpha=0.15, color="#E53935")
ax.set_title("Alpha Z-Score"); ax.set_xlabel("Event index"); ax.legend(fontsize=8)
ax.grid(True, alpha=0.25)

# 3. Conditional intensities
ax = fig.add_subplot(gs[1, 0])
n_i = min(1_500, len(signal_df))
ax.plot(signal_df["lambda_b"].values[:n_i], color="#43A047", lw=1.0, label="λ_b (buy)")
ax.plot(signal_df["lambda_s"].values[:n_i], color="#E53935", lw=1.0, label="λ_s (sell)")
ax.set_title("Conditional Intensities"); ax.set_xlabel("Event index")
ax.set_ylabel("Events / second"); ax.legend(fontsize=8); ax.grid(True, alpha=0.25)

# 4. Raw vs smooth alpha
ax = fig.add_subplot(gs[1, 1])
n_a = min(1_500, len(signal_df))
ax.plot(signal_df["alpha_raw"].values[:n_a],    color="gray",    lw=0.5, alpha=0.5, label="Raw")
ax.plot(signal_df["alpha_smooth"].values[:n_a], color="#1565C0", lw=1.4, label="EMA smooth")
ax.axhline(0, color="black", lw=0.5)
ax.set_title("Alpha Signal (λ_b − λ_s)"); ax.set_xlabel("Event index")
ax.set_ylabel("Alpha"); ax.legend(fontsize=8); ax.grid(True, alpha=0.25)

# 5. Drawdown comparison
ax = fig.add_subplot(gs[1, 2])
h_eq = hawkes_res["equity_curve"]; o_eq = ofi_res["equity_curve"]
h_pk = np.maximum.accumulate(h_eq); o_pk = np.maximum.accumulate(o_eq)
h_dd = (h_eq - h_pk) / (h_pk + 1e-9) * 100
o_dd = (o_eq - o_pk) / (o_pk + 1e-9) * 100
ax.fill_between(range(len(h_dd)), h_dd, 0, alpha=0.45, color="#1565C0", label="Hawkes")
ax.fill_between(range(len(o_dd)), o_dd, 0, alpha=0.35, color="#C62828", label="OFI")
ax.axhline(-15, color="red", ls="--", lw=1.0, label="-15% limit")
ax.set_title("Drawdown (%)"); ax.set_xlabel("Event index")
ax.set_ylabel("Drawdown (%)"); ax.legend(fontsize=8); ax.grid(True, alpha=0.25)

# 6. Cost sweep
ax = fig.add_subplot(gs[2, 0])
ax.plot(sweep_df["cost_bps"], sweep_df["sharpe"], "o-", color="#1565C0", lw=1.5)
ax.axhline(0, color="red", ls="--", lw=1.0, label="Break-even")
ax.axhline(0.5, color="#43A047", ls=":", lw=1.0, label="Sharpe 0.5 target")
ax.set_xlabel("Transaction cost (bps)"); ax.set_ylabel("Annualised Sharpe")
ax.set_title("Sharpe vs Transaction Cost"); ax.legend(fontsize=8); ax.grid(True, alpha=0.25)

# 7. Performance bar chart
ax = fig.add_subplot(gs[2, 1])
labels = ["Sharpe", "Hit Rate\n(×5)", "Return\n(×10)"]
hbars  = [hm["sharpe_ratio"], hm["hit_rate"]*5, hm["total_return"]*10]
obars  = [om["sharpe_ratio"], om["hit_rate"]*5, om["total_return"]*10]
x = np.arange(len(labels))
ax.bar(x - 0.2, hbars, 0.38, label="Hawkes", color="#1565C0", alpha=0.85)
ax.bar(x + 0.2, obars, 0.38, label="OFI",    color="#C62828", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.axhline(0, color="gray", lw=0.5)
ax.set_title("Scaled Metrics Comparison"); ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.25)

# 8. Trade PnL histogram
ax = fig.add_subplot(gs[2, 2])
trades = hawkes_res["trades"]
if not trades.empty and "pnl" in trades.columns:
    pnl = trades["pnl"].values
    ax.hist(pnl, bins=30, color="#1565C0", alpha=0.75, edgecolor="white", lw=0.5)
    ax.axvline(0, color="red", ls="--", lw=1.2)
    ax.axvline(pnl.mean(), color="#43A047", ls="-", lw=1.5, label=f"Mean={pnl.mean():.2f}")
    ax.set_title("Trade PnL Distribution"); ax.set_xlabel("PnL ($)")
    ax.set_ylabel("Count"); ax.legend(fontsize=8); ax.grid(True, alpha=0.25)
else:
    ax.text(0.5, 0.5, "No trades", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Trade PnL Distribution")

out = pathlib.Path(__file__).parent / "backtest_dashboard.png"
import pathlib
out = pathlib.Path(__file__).parent / "backtest_dashboard.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"  Saved: {out}")

print(f"\n{SEP}")
print("  BACKTEST PIPELINE COMPLETE")
print(SEP)
