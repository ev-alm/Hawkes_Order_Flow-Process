"""Hawkes Order Flow Alpha — source package."""
from .bivariate_hawkes import HawkesParams, compute_recursive_sums
from .simulate_hawkes  import simulate_bivariate_hawkes, verify_simulation
from .mle_calibration  import neg_log_likelihood, fit_hawkes, parameter_recovery_test
from .alpha_signal     import compute_alpha_signals, generate_trading_signals, compute_goodness_of_fit
from .backtest         import run_backtest, compute_ofi_benchmark, compute_performance_metrics, cost_sweep
from .utils            import (preprocess_trades, generate_synthetic_prices,
                               train_test_split_events, diebold_mariano_test)
