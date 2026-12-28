# Hawkes Process Order Flow Alpha

Bivariate Hawkes process calibrated to tick-by-tick trade data for directional alpha generation and systematic execution.

---

## Overview

This project implements a complete quantitative research pipeline modelling the self-exciting nature of financial order flow:

| Stage | Module | What it does |
|---|---|---|
| Mathematical model | `bivariate_hawkes.py` | Conditional intensity functions, recursive O(n) computation |
| Simulation | `simulate_hawkes.py` | Ogata thinning algorithm — validates the MLE before touching real data |
| Calibration | `mle_calibration.py` | MLE via L-BFGS-B with multiple restarts |
| Alpha signal | `alpha_signal.py` | Intensity imbalance λ_b(t) − λ_s(t), z-score, goodness-of-fit |
| Backtesting | `backtest.py` | Event-level strategy, OFI benchmark, cost sweep |
| Utilities | `utils.py` | Binance data download, preprocessing, Diebold-Mariano test |

---

## Mathematical Foundation

### Process Definition

```
λ_b(t) = μ_b  +  Σ α_bb · exp(−β_bb · (t − t_i^b))
                +  Σ α_bs · exp(−β_bs · (t − t_i^s))

λ_s(t) = μ_s  +  Σ α_sb · exp(−β_sb · (t − t_i^b))
                +  Σ α_ss · exp(−β_ss · (t − t_i^s))
```

### Alpha Signal

```
Alpha(t) = λ_b(t) − λ_s(t)
```

- `Alpha(t) > 0` → buy pressure dominates → LONG signal
- `Alpha(t) < 0` → sell pressure dominates → SHORT signal

### Log-Likelihood (MLE Objective)

```
L = Σ_{buy} log λ_b(t_k)  +  Σ_{sell} log λ_s(t_k)
  − ∫₀ᵀ λ_b(u) du  −  ∫₀ᵀ λ_s(u) du
```

Integral terms are computed analytically (exponential kernel). Recursive O(n) intensity computation avoids the naive O(n²) sum.

### Stationarity Condition

Spectral radius of the branching ratio matrix `G` must be `< 1`:

```
G = | α_bb/β_bb   α_bs/β_bs |
    | α_sb/β_sb   α_ss/β_ss |

ρ(G) < 1  →  process is stationary
```

---

## Project Structure

```
hawkes_order_flow/
├── src/
│   ├── bivariate_hawkes.py   # HawkesParams dataclass, recursive R-sums, O(n) intensities
│   ├── simulate_hawkes.py    # Ogata thinning algorithm (O(n) simulation)
│   ├── mle_calibration.py    # Negative log-likelihood, fit_hawkes(), parameter_recovery_test()
│   ├── alpha_signal.py       # compute_alpha_signals(), generate_trading_signals(), GOF test
│   ├── backtest.py           # run_backtest(), compute_ofi_benchmark(), cost_sweep()
│   └── utils.py              # Binance download, preprocessing, DM test
├── notebooks/
│   ├── 01_parameter_recovery.py    # Step-by-step MLE recovery on simulated data
│   └── 02_backtest_dashboard.py    # Full pipeline: calibrate → alpha → backtest
├── tests/
│   ├── test_simulation.py    # 12 unit tests for Ogata simulation
│   ├── test_mle.py           # 9 unit tests for MLE fitting and recovery
│   └── test_alpha_signal.py  # 11 unit tests for signals and GOF
├── data/                     # Place downloaded Binance CSV files here
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run parameter recovery demo (simulated data — no API needed)

```bash
python notebooks/01_parameter_recovery.py
```

Output: printed recovery table + `notebooks/parameter_recovery.png`

### 3. Run full backtest demo (simulated data — no API needed)

```bash
python notebooks/02_backtest_dashboard.py
```

Output: printed performance comparison + `notebooks/backtest_dashboard.png`

### 4. Download real Binance data

```python
from src.utils import download_binance_trades
df = download_binance_trades(symbol="BTCUSDT", days=7, save_path="data/btc_trades.csv")
```

Then preprocess:
```python
from src.utils import preprocess_trades
event_times, event_types, prices = preprocess_trades(df)
```

### 5. Run all unit tests

```bash
pytest tests/ -v
```

---

## Validation Checklist

| Check | Method | Pass Criterion |
|---|---|---|
| Stationarity | `params.spectral_radius()` | `< 0.99` |
| MLE recovery | `parameter_recovery_test()` | All params within 20% of true values |
| Goodness-of-fit | Time-rescaling KS test | p-value `> 0.05` for both streams |
| Out-of-sample alpha | Walk-forward hit rate | `> 52%` |
| Sharpe after costs | `run_backtest(spread_bps=2.0)` | `> 0.5` |
| Max drawdown | `metrics["max_drawdown"]` | `< 15%` |
| Cost robustness | `cost_sweep(0.5 → 5 bps)` | Sharpe remains positive |
| Benchmark comparison | DM test vs OFI | p-value `< 0.05` (Hawkes better) |

---

## Key Design Decisions

**Hand-coded MLE:** The log-likelihood and recursive R-sum computation are implemented from scratch using numpy. No wrapper libraries (tick, hawkeslib) are used for calibration — only scipy.optimize for the L-BFGS-B minimiser. This ensures the implementation is fully understood and defensible in a technical interview or SOP discussion.

**O(n) simulation and inference:** Both the Ogata thinning simulator and the MLE intensity computation use recursive update equations, avoiding the naive O(n²) double-sum over all past events.

**Multiple restarts:** MLE is run with `n_restarts=5` random initialisations to avoid local optima. The best result (lowest negative log-likelihood) is returned.

**Walk-forward validation:** Calibration uses strictly the first 70% of data. Alpha signals and backtesting are performed only on the remaining 30%. Zero future data leaks into calibration.

**Realistic transaction costs:** All backtest results include bid-ask spread costs applied at each trade entry and exit. A cost sweep from 0.5 to 5 bps tests robustness.

---

## Key References

- Hawkes, A.G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika*.
- Bacry, E., Mastromatteo, I., & Muzy, J.F. (2015). Hawkes processes in finance. *Market Microstructure and Liquidity*.
- Ogata, Y. (1981). On Lewis' simulation method for point processes. *IEEE Transactions on Information Theory*.
- Nevmyvaka, Y., Feng, Y., & Kearns, M. (2006). Reinforcement learning for optimized trade execution. *ICML*.
