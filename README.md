# Equity portfolio research | When is a return observable?

An equity model combines traditional and option-implied signals to set long-only positions against a capitalization-weighted benchmark. A timing audit found that the risk model could see **next month’s loss before choosing this month’s weights**.

**Impact in a controlled example.** A future shock cut one position from 20.00% to 13.33% in the original implementation. Applying the correct information cutoff kept the weight at 20.00% and exposed the full 12% portfolio loss. This is a synthetic validation result. Historical performance estimates are suspended pending a new backtest.

![Before and after the timing fix, with September flat or down 60% for the favored asset](docs/timing.svg)

## Reproduce the finding

Run from the repository root in a clean Python 3.12 environment. The test uses the actual monthly label builder, covariance estimator, CVXPY solver and portfolio return calculation. It needs no market data or credentials.

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.7.2 cvxpy==1.7.5 scs==3.4.0 pytest==8.4.2
python -m tests.test_risk_timing
python -m pytest -q
```

### One intervention, two decision dates

The [fixture](tests/test_risk_timing.py) has ten stocks, equal 10% benchmark weights, zero factor exposures and one positive signal. Only the favored stock’s September 2021 return changes, from zero to −60%. The optimizer runs separately at each close to isolate risk estimates from the previous portfolio’s loss guard.

| Decision and information available | Risk rows | Favored weight | Following portfolio return |
| --- | ---: | ---: | ---: |
| August, [original implementation](https://github.com/Jialin-Eddie/Portfolio-Traditional-OIS/blob/385d71fac8ecf4a0d1e361d9b5be26e9910c53ff/src/optimizer.py#L372-L378), future shock included | 20 | 13.33% | −8.00% |
| August, corrected, flat September | 19 | 20.00% | 0.00% |
| August, corrected, September shock | 19 | 20.00% | −12.00% |
| September, corrected, shock now known | 20 | 13.33% | Unobserved |

**Hand check.** Before the shock, the twice-benchmark cap binds at 20%. Settlement is 20% × −60% = −12%. Once the shock is known, the worst 5% of 20 equally weighted scenarios is exactly one loss. The 2% active CVaR limit gives a maximum weight of 10% + 2% / 60% = 13.33%. A risk budget can still allow a much larger realized loss.

To replay the old result, run these commands from the corrected checkout with the same environment and full Git history.

```bash
git worktree add --detach ../ois-baseline 385d71fac8ecf4a0d1e361d9b5be26e9910c53ff
(cd ../ois-baseline && python -) < tests/test_risk_timing.py
```

## Research pipeline

| Stage | Implementation | Decision or control |
| --- | --- | --- |
| Panel | [Monthly snapshots](src/data_loader.py) | The label at month T requires a return in calendar month T+1. A gap leaves the label missing. |
| Signals | [Preprocessing](src/preprocessing.py) · [XGBoost](src/signals.py) | Combine factor exposures, traditional features and option-implied measures. Smooth monthly estimates with an exponential average. |
| Risk | [Optimizer](src/optimizer.py) · [Transform experiment](scripts/experiment_signal_transforms.py) | Both paths use up to 36 rows strictly before T for covariance and active loss scenarios. Fewer than 12 rows trigger benchmark weights. |
| Allocation | [Limits](src/config.py) · [Optimizer](src/optimizer.py) | Maximize predicted return with long-only bounds and a 0.05 factor tolerance. Initial monthly budgets are 1.5% tracking error and 2% CVaR. Failed solves can relax both before benchmark fallback. |
| Evaluation | [Settlement](src/backtest.py) · [Checks](src/constraints.py) | Use the forward label for settlement. Check realized exposure against the separate 0.10 factor limit. |

## Limits and full replication

The test holds predictions fixed. It establishes invariance of risk inputs and weights to this future outcome. It does not validate feature release dates, model selection, transaction costs or investment performance. Missing scenario values are still filled with zero, and realized losses can exceed the historical CVaR budget.

The legacy report and experiment notes predate the correction. Rebuild labels and predictions from authorized source data before comparing results. The full [pipeline](main.py) requires the dependencies in [requirements.txt](requirements.txt) and a local panel configured in [src/config.py](src/config.py). Run `python main.py` without cached data. The synthetic audit is independent of that panel.
