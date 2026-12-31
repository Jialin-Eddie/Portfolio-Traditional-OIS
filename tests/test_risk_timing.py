"""Counterfactual timing audit. Run with python -m tests.test_risk_timing."""
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import optimizer
from src.backtest import compute_portfolio_returns
from src.config import ALL_FEATURES, BETA_COLS
from src.data_loader import resample_monthly


def panel(shock):
    """Ten equal-weight names. Only asset 0 at the last close changes."""
    dates = pd.date_range("2020-01-31", periods=21, freq=pd.offsets.MonthEnd())
    index = pd.MultiIndex.from_product([range(10), dates], names=["permno", "date"])
    daily = pd.DataFrame(0.0, index=index, columns=[
        *ALL_FEATURES, "resid_signal", "excess_ret", "mktcap",
    ])
    daily["mktcap"] = 1.0
    daily.loc[(0, dates[-1]), "excess_ret"] = shock
    return daily, dates


def inputs(shock, offset=-2):
    daily, dates = panel(shock)
    monthly = resample_monthly(daily)
    date = dates[offset]
    predictions = pd.DataFrame({"permno": range(10), "month_end": date, "pred": 0.0})
    predictions.loc[0, "pred"] = 0.05
    predictions[BETA_COLS] = 0.0
    benchmark = predictions[["permno", "month_end"]].assign(weight=0.1)
    factors = predictions[["month_end", *BETA_COLS]].iloc[:1]
    return monthly, predictions, benchmark, factors


def audit(shock, offset=-2):
    monthly, predictions, benchmark, factors = inputs(shock, offset)
    forward = monthly["fwd_ret"].unstack("permno")
    with patch.object(optimizer, "solve_portfolio", wraps=optimizer.solve_portfolio) as solve:
        weights = optimizer.optimize_all_months(forward, predictions, benchmark, factors)
    solve.assert_called_once()
    scenarios = solve.call_args.kwargs["historical_returns"]
    covariance = solve.call_args.args[4]
    pnl = compute_portfolio_returns(weights, monthly).iloc[0] if offset == -2 else None
    return weights.opt_weight.to_numpy(), scenarios, covariance, pnl


def test_future_loss_changes_settlement_only():
    clean, scenarios, cov, pnl = audit(0.0)
    shock, stressed, stressed_cov, loss = audit(-0.60)
    np.testing.assert_allclose(shock, clean, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(stressed, scenarios)
    np.testing.assert_array_equal(stressed_cov, cov)
    assert scenarios.shape == (19, 10)
    # With no past losses, the upper bound binds. Future settlement is -60% * 20%.
    assert abs(clean[0] - 0.20) < 1e-4
    assert pnl == 0 and abs(loss + 0.12) < 1e-4


def test_realized_loss_enters_next_decision():
    weights, scenarios, cov, _ = audit(-0.60, offset=-1)
    assert scenarios.shape == (20, 10)
    assert np.isclose(scenarios[-1, 0], -0.60) and cov[0, 0] > 1e-6
    # Exactly one of 20 scenarios in the 5% tail. Active loss <= 2%.
    assert abs(weights[0] - (0.10 + 0.02 / 0.60)) < 1e-4
    assert abs(weights.sum() - 1.0) < 1e-4


def test_missing_calendar_month_has_no_label():
    daily, dates = panel(-0.60)
    monthly = resample_monthly(daily.drop(index=(0, dates[-2])))
    assert pd.isna(monthly.loc[(0, dates[-3]), "fwd_ret"])


def test_warmup_counts_only_observed_returns():
    monthly, pred, bench, factors = inputs(-0.60, offset=11)
    with patch.object(optimizer, "solve_portfolio", wraps=optimizer.solve_portfolio) as solve:
        weights = optimizer.optimize_all_months(
            monthly.fwd_ret.unstack("permno"), pred, bench, factors,
        )
    solve.assert_not_called()
    np.testing.assert_array_equal(weights.opt_weight.to_numpy(), bench.weight.to_numpy())


def test_window_uses_latest_36_prior_rows():
    dates = pd.date_range("2019-01-31", periods=42, freq=pd.offsets.MonthEnd())
    frame = pd.DataFrame({"a": range(42)}, index=dates)
    history = optimizer.observed_history(frame.iloc[::-1], dates[-2])
    pd.testing.assert_frame_equal(history, frame.iloc[4:40], check_freq=False)
    with np.testing.assert_raises(ValueError):
        optimizer.observed_history(pd.concat([frame, frame.head(1)]), dates[-2])


def test_transform_experiment_uses_same_cutoff():
    import warnings
    with warnings.catch_warnings():
        from scripts.experiment_signal_transforms import run_experiment

    monthly, pred, bench, factors = inputs(-0.60)
    weights = run_experiment(
        pred, monthly, bench, factors, monthly.fwd_ret.unstack("permno"), "cvar", "timing",
    )
    assert abs(weights.opt_weight.iloc[0] - 0.20) < 1e-4


if __name__ == "__main__":
    for name, move, offset in [("T control", 0, -2), ("T shock", -0.60, -2),
                               ("T+1 shock known", -0.60, -1)]:
        weights, risk, _, pnl = audit(move, offset)
        settlement = f"{pnl:.3%}" if offset == -2 else "unavailable"
        print(f"{name}: {len(risk)} scenarios, asset 0 {weights[0]:.3%}, P&L {settlement}")
