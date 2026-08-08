from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import portfolios  # noqa: E402


METHODS = ["equal_weight", "minimum_variance", "maximum_sharpe", "risk_parity"]


def asymmetric_returns(n: int = 180) -> pd.DataFrame:
    i = np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "steady": 0.0007 + 0.0004 * np.sin(i / 7.0),
            "volatile": 0.0012 + 0.0180 * np.sin(i / 3.0),
            "weak": -0.0002 + 0.0040 * np.cos(i / 5.0),
            "diversifier": 0.0004 + 0.0025 * np.sin(i / 11.0 + 1.0),
        },
        index=pd.date_range("2020-01-01", periods=n, freq="D"),
    )


class PortfolioTests(unittest.TestCase):
    def test_all_methods_produce_finite_long_only_sum_to_one_weights(self):
        sample = asymmetric_returns()
        for method in METHODS:
            with self.subTest(method=method):
                result = portfolios.optimise_weights(sample, method=method, periods_per_year=252)
                weights = result.weights
                self.assertTrue(np.isfinite(weights.to_numpy()).all())
                self.assertGreaterEqual(weights.min(), -1e-8)
                self.assertLessEqual(weights.max(), 1.0 + 1e-8)
                self.assertAlmostEqual(weights.sum(), 1.0, places=8)

    def test_asymmetric_sample_produces_different_method_weights(self):
        sample = asymmetric_returns()
        weights = {
            method: portfolios.optimise_weights(sample, method=method, periods_per_year=252).weights
            for method in METHODS
        }
        unique = {tuple(np.round(weights[method].to_numpy(), 4)) for method in METHODS}
        self.assertGreaterEqual(len(unique), 3)
        self.assertFalse(np.allclose(weights["equal_weight"], weights["minimum_variance"], atol=1e-3))
        self.assertFalse(np.allclose(weights["minimum_variance"], weights["maximum_sharpe"], atol=1e-3))

    def test_no_lookahead_future_returns_do_not_change_existing_rebalance_weights(self):
        returns = asymmetric_returns(120)
        changed = returns.copy()
        first_live = portfolios.oos_backtest(
            returns,
            method="maximum_sharpe",
            estimation_window=40,
            periods_per_year=252,
        )["target_weights"]
        first_date = first_live.index[0]
        changed.loc[changed.index > first_date, "volatile"] = changed.loc[changed.index > first_date, "volatile"] * -5.0
        changed_first_live = portfolios.oos_backtest(
            changed,
            method="maximum_sharpe",
            estimation_window=40,
            periods_per_year=252,
        )["target_weights"]
        pd.testing.assert_series_equal(first_live.loc[first_date], changed_first_live.loc[first_date])

    def test_estimation_windows_end_before_rebalance_dates(self):
        result = portfolios.oos_backtest(asymmetric_returns(120), estimation_window=40, method="minimum_variance")
        diagnostics = result["diagnostics"]
        self.assertTrue((diagnostics["estimation_end"] < diagnostics["rebalance_date"]).all())
        self.assertTrue((diagnostics["estimation_observations"] == 40).all())

    def test_first_live_date_occurs_after_complete_estimation_window(self):
        returns = asymmetric_returns(80)
        result = portfolios.oos_backtest(returns, method="equal_weight", estimation_window=21)
        self.assertEqual(result["first_live_date"], returns.index[21])
        self.assertEqual(result["diagnostics"].iloc[0]["estimation_start"], returns.index[0])
        self.assertEqual(result["diagnostics"].iloc[0]["estimation_end"], returns.index[20])

    def test_rebalancing_is_monthly_not_daily(self):
        result = portfolios.oos_backtest(asymmetric_returns(120), method="equal_weight", estimation_window=20)
        target_dates = result["target_weights"].index
        self.assertLess(len(target_dates), len(result["daily_returns"]))
        self.assertEqual(len(target_dates.to_period("M")), target_dates.to_period("M").nunique())

    def test_actual_weights_drift_between_rebalances_after_unequal_returns(self):
        dates = pd.date_range("2020-01-01", periods=40, freq="D")
        returns = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
        returns.loc[dates[5], "A"] = 0.10
        result = portfolios.oos_backtest(returns, method="equal_weight", estimation_window=5)
        actual = result["actual_weights"]
        first_live = dates[5]
        next_day = dates[6]
        self.assertTrue(np.allclose(actual.loc[first_live], [0.5, 0.5]))
        self.assertGreater(actual.loc[next_day, "A"], 0.5)
        self.assertLess(actual.loc[next_day, "B"], 0.5)

    def test_target_weights_apply_to_rebalance_date_return_not_next_day(self):
        dates = pd.date_range("2020-01-01", periods=12, freq="D")
        returns = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
        returns.loc[dates[5], "A"] = 0.10
        returns.loc[dates[5], "B"] = -0.10
        target = pd.Series([1.0, 0.0], index=["A", "B"])
        fake_result = portfolios.OptimisationResult(
            weights=target,
            diagnostics={
                "solver_success": True,
                "solver_status": 0,
                "solver_message": "mock target",
                "objective_value": 0.0,
                "fallback_used": False,
            },
        )

        with mock.patch.object(portfolios, "optimise_weights", return_value=fake_result):
            result = portfolios.oos_backtest(returns, method="minimum_variance", estimation_window=5)

        first_live = dates[5]
        self.assertEqual(result["target_weights"].index[0], first_live)
        self.assertTrue(np.allclose(result["actual_weights"].loc[first_live], [1.0, 0.0]))
        self.assertAlmostEqual(result["daily_returns"].loc[first_live], 0.10)

    def test_periods_per_year_setting_drives_crypto_and_equity_annualisation(self):
        returns = pd.Series([0.01, -0.005, 0.002, 0.004], index=pd.date_range("2020-01-01", periods=4))
        equity = portfolios.performance_metrics(returns, periods_per_year=252)
        crypto = portfolios.performance_metrics(returns, periods_per_year=365)
        self.assertNotEqual(equity["annualised_return"], crypto["annualised_return"])
        self.assertGreater(crypto["annualised_volatility"], equity["annualised_volatility"])

        backtest = portfolios.oos_backtest(asymmetric_returns(80), method="equal_weight", estimation_window=20, periods_per_year=365)
        self.assertEqual(backtest["settings"]["periods_per_year"], 365)

    def test_performance_metrics_match_manual_return_series(self):
        returns = pd.Series([0.10, -0.05, 0.02], index=pd.date_range("2020-01-01", periods=3))
        metrics = portfolios.performance_metrics(returns, periods_per_year=3)
        growth = (1.0 + returns).cumprod()
        expected_ann_return = growth.iloc[-1] ** (3 / 3) - 1.0
        daily_std = returns.std(ddof=1)
        expected_vol = daily_std * np.sqrt(3)
        expected_sharpe = returns.mean() / daily_std * np.sqrt(3)
        expected_drawdown = (growth / growth.cummax() - 1.0).min()
        self.assertAlmostEqual(metrics["annualised_return"], expected_ann_return)
        self.assertAlmostEqual(metrics["annualised_volatility"], expected_vol)
        self.assertAlmostEqual(metrics["sharpe_ratio"], expected_sharpe)
        self.assertAlmostEqual(metrics["max_drawdown"], expected_drawdown)

    def test_optimiser_failure_is_reported_and_uses_fallback(self):
        fake = SimpleNamespace(
            success=False,
            status=9,
            message="iteration limit reached",
            fun=123.0,
            x=np.array([np.nan, np.nan, np.nan, np.nan]),
        )
        with mock.patch.object(portfolios, "minimize", return_value=fake):
            result = portfolios.optimise_weights(asymmetric_returns(60), method="minimum_variance")
        self.assertTrue(result.diagnostics["fallback_used"])
        self.assertFalse(result.diagnostics["solver_success"])
        self.assertEqual(result.diagnostics["solver_status"], 9)
        self.assertTrue(np.allclose(result.weights.to_numpy(), np.full(4, 0.25)))

    def test_initial_turnover_is_one_then_later_turnover_uses_pre_trade_drift(self):
        dates = pd.date_range("2020-01-01", periods=40, freq="D")
        returns = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
        returns.loc[dates[5], "A"] = 0.10
        result = portfolios.oos_backtest(returns, method="equal_weight", estimation_window=5)
        first_live = dates[5]
        feb_rebalance = pd.Timestamp("2020-02-01")
        drifted_a = 0.5 * 1.10 / (0.5 * 1.10 + 0.5)
        drifted_b = 1.0 - drifted_a
        expected_later = 0.5 * (abs(0.5 - drifted_a) + abs(0.5 - drifted_b))

        self.assertAlmostEqual(result["turnover"].loc[first_live], 1.0)
        self.assertAlmostEqual(result["diagnostics"].iloc[0]["turnover"], 1.0)
        self.assertEqual(result["diagnostics"].iloc[0]["pre_trade_weight_sum"], 0.0)
        self.assertIn("initial_cash_to_invested_equals_1", result["settings"]["turnover_convention"])
        self.assertAlmostEqual(result["turnover"].loc[feb_rebalance], expected_later)
        self.assertGreater(result["turnover"].loc[feb_rebalance], 0.0)

    def test_maximum_drawdown_comes_from_oos_growth_series(self):
        returns = pd.Series([0.2, -0.25, 0.1], index=pd.date_range("2020-01-01", periods=3))
        metrics = portfolios.performance_metrics(returns, periods_per_year=3)
        self.assertAlmostEqual(metrics["max_drawdown"], -0.25)


if __name__ == "__main__":
    unittest.main()
