"""Validation harness: cross-validation, statistical tests and overfitting controls (PLAN.md §7).

Modules:

* ``metrics``: strategy and forecast metrics, including timing value (PLAN.md §13).
* ``forecast``: Diebold-Mariano test and calibration.
* ``cpcv``: combinatorial purged cross-validation with embargo.
* ``dsr``: probabilistic and deflated Sharpe ratios.
* ``pbo``: probability of backtest overfitting (CSCV).
* ``bootstrap``: stationary block bootstrap over dates.
* ``spa``: Hansen's SPA test and Romano-Wolf StepM.
* ``power``: sample sizes and detectable effects.
* ``registry``: hash-chained trial registry (the N behind the deflated Sharpe ratio).
* ``synthetic``: synthetic markets and leak checks for testing the tester (PLAN.md §7.7).
"""
