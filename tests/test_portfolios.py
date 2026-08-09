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


def many_asset_returns(n_assets: int, n_obs: int = 50) -> pd.DataFrame:
    i = np.arange(n_obs, dtype=float)
    data = {
        f"A{j:02d}": 0.0001 * (j + 1) + 0.001 * np.sin(i / (j + 2.0))
        for j in range(n_assets)
    }
    return pd.DataFrame(data, index=pd.date_range("2021-01-01", periods=n_obs, freq="D"))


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

    def test_rebalance_step_none_preserves_monthly_first_available_schedule(self):
        returns = asymmetric_returns(120)
        result = portfolios.oos_backtest(
            returns,
            method="equal_weight",
            estimation_window=20,
            rebalance_step=None,
        )
        live_dates = returns.index[20:]
        expected = pd.Series(live_dates, index=live_dates).groupby(live_dates.to_period("M")).first()
        pd.testing.assert_index_equal(result["target_weights"].index, pd.DatetimeIndex(expected.to_numpy(), name="date"))
        self.assertEqual(result["settings"]["rebalance_schedule"], "monthly_first_available")
        self.assertIsNone(result["settings"]["rebalance_step"])

    def test_rebalance_step_21_selects_exact_observation_positions(self):
        returns = asymmetric_returns(115)
        result = portfolios.oos_backtest(
            returns,
            method="equal_weight",
            estimation_window=20,
            rebalance_step=21,
        )
        expected = pd.DatetimeIndex(returns.index[range(20, len(returns), 21)], name="date")
        pd.testing.assert_index_equal(result["target_weights"].index, expected)
        self.assertEqual(result["first_live_date"], returns.index[20])
        self.assertEqual(result["settings"]["rebalance_schedule"], "fixed_observation")

    def test_rebalance_step_30_selects_exact_observation_positions(self):
        returns = asymmetric_returns(130)
        result = portfolios.oos_backtest(
            returns,
            method="equal_weight",
            estimation_window=25,
            rebalance_step=30,
        )
        expected = pd.DatetimeIndex(returns.index[range(25, len(returns), 30)], name="date")
        pd.testing.assert_index_equal(result["target_weights"].index, expected)
        self.assertEqual(result["first_live_date"], returns.index[25])

    def test_fixed_step_audit_has_lagged_training_and_complete_holding_blocks(self):
        returns = asymmetric_returns(95)
        irregular_dates = pd.bdate_range("2020-01-01", periods=96).delete(41)
        returns.index = irregular_dates
        result = portfolios.oos_backtest(
            returns,
            method="minimum_variance",
            estimation_window=20,
            rebalance_step=21,
            transaction_cost_bps=5.0,
        )
        audit = result["diagnostics"].reset_index(drop=True)
        required = {
            "training_start", "training_end", "rebalance_date", "holding_end",
            "n_training_observations", "weight_sum", "minimum_target_weight",
            "maximum_target_weight", "requested_max_weight", "resolved_max_weight",
            "configured_crypto_sleeve_weight", "actual_crypto_sleeve_weight",
            "solver_success", "solver_status", "solver_message", "fallback_used",
            "fallback_method", "turnover", "transaction_cost_bps", "transaction_cost",
        }
        self.assertTrue(required.issubset(audit.columns))
        self.assertTrue((audit["training_end"] < audit["rebalance_date"]).all())
        self.assertTrue((audit["n_training_observations"] == 20).all())
        for row_number in range(len(audit) - 1):
            next_rebalance = audit.loc[row_number + 1, "rebalance_date"]
            next_position = returns.index.get_loc(next_rebalance)
            expected_end = returns.index[next_position - 1]
            self.assertEqual(audit.loc[row_number, "holding_end"], expected_end)
            self.assertLess(audit.loc[row_number, "holding_end"], next_rebalance)
        self.assertEqual(audit.iloc[-1]["holding_end"], result["daily_returns"].index[-1])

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


    def test_default_backtest_matches_explicit_zero_cost_unconstrained_baseline(self):
        returns = asymmetric_returns(120)
        baseline = portfolios.oos_backtest(
            returns,
            method="minimum_variance",
            estimation_window=40,
            periods_per_year=252,
        )
        explicit = portfolios.oos_backtest(
            returns,
            method="minimum_variance",
            estimation_window=40,
            periods_per_year=252,
            max_weight=None,
            crypto_tickers=None,
            max_crypto_weight=None,
            transaction_cost_bps=0.0,
        )

        pd.testing.assert_series_equal(baseline["daily_returns"], explicit["daily_returns"])
        pd.testing.assert_frame_equal(baseline["target_weights"], explicit["target_weights"])
        pd.testing.assert_frame_equal(baseline["actual_weights"], explicit["actual_weights"])
        pd.testing.assert_series_equal(baseline["turnover"], explicit["turnover"])
        self.assertEqual(baseline["metrics"], explicit["metrics"])

    def test_single_asset_cap_is_respected_by_optimiser_and_backtest(self):
        sample = asymmetric_returns(140)
        opt = portfolios.optimise_weights(sample, method="maximum_sharpe", max_weight=0.40)
        self.assertLessEqual(opt.weights.max(), 0.40 + 1e-8)
        self.assertEqual(opt.diagnostics["max_weight"], 0.40)

        result = portfolios.oos_backtest(sample, method="maximum_sharpe", estimation_window=40, max_weight=0.40)
        self.assertLessEqual(result["target_weights"].max().max(), 0.40 + 1e-8)
        self.assertTrue((result["diagnostics"]["configured_max_weight"] == 0.40).all())

    def test_combined_crypto_sleeve_cap_is_respected(self):
        sample = asymmetric_returns(140).rename(columns={"volatile": "BTC", "weak": "ETH"})
        result = portfolios.oos_backtest(
            sample,
            method="maximum_sharpe",
            estimation_window=40,
            crypto_tickers=["BTC", "ETH"],
            max_crypto_weight=0.30,
        )
        crypto_weight = result["target_weights"][["BTC", "ETH"]].sum(axis=1)
        self.assertLessEqual(crypto_weight.max(), 0.30 + 1e-8)
        self.assertTrue((result["diagnostics"]["crypto_sleeve_weight"] <= 0.30 + 1e-8).all())
        self.assertTrue(result["settings"]["crypto_cap_applied"])

    def test_crypto_sleeve_cap_is_not_applied_to_crypto_only_fund(self):
        sample = asymmetric_returns(80)[["steady", "volatile"]].rename(columns={"steady": "BTC", "volatile": "ETH"})
        result = portfolios.optimise_weights(
            sample,
            method="equal_weight",
            crypto_tickers=["BTC", "ETH"],
            max_crypto_weight=0.25,
        )
        self.assertFalse(result.diagnostics["crypto_cap_applied"])
        self.assertAlmostEqual(result.diagnostics["crypto_sleeve_weight"], 1.0)

    def test_infeasible_constraints_raise_clear_errors(self):
        sample = asymmetric_returns(80)
        with self.assertRaisesRegex(ValueError, "max_weight=.*infeasible"):
            portfolios.optimise_weights(sample, method="minimum_variance", max_weight=0.20)
        with self.assertRaisesRegex(ValueError, "available constrained capacity"):
            portfolios.optimise_weights(
                sample,
                method="minimum_variance",
                max_weight=0.40,
                crypto_tickers=["volatile", "weak"],
                max_crypto_weight=0.10,
            )
        with self.assertRaisesRegex(ValueError, "assets not in returns"):
            portfolios.optimise_weights(sample, crypto_tickers=["BTC"], max_crypto_weight=0.20)
        with self.assertRaisesRegex(ValueError, "crypto_tickers must be provided"):
            portfolios.optimise_weights(sample, max_crypto_weight=0.20)

    def test_fallback_weights_remain_feasible_under_constraints(self):
        fake = SimpleNamespace(
            success=False,
            status=9,
            message="iteration limit reached",
            fun=123.0,
            x=np.array([np.nan, np.nan, np.nan, np.nan]),
        )
        sample = asymmetric_returns(80).rename(columns={"volatile": "BTC", "weak": "ETH"})
        with mock.patch.object(portfolios, "minimize", return_value=fake):
            result = portfolios.optimise_weights(
                sample,
                method="minimum_variance",
                max_weight=0.40,
                crypto_tickers=["BTC", "ETH"],
                max_crypto_weight=0.30,
            )
        self.assertTrue(result.diagnostics["fallback_used"])
        self.assertLessEqual(result.weights.max(), 0.40 + 1e-8)
        self.assertLessEqual(result.weights[["BTC", "ETH"]].sum(), 0.30 + 1e-8)
        self.assertAlmostEqual(result.weights.sum(), 1.0)

    def test_zero_transaction_cost_gives_gross_equals_net(self):
        result = portfolios.oos_backtest(asymmetric_returns(90), method="equal_weight", estimation_window=20)
        pd.testing.assert_series_equal(
            result["daily_returns"],
            result["gross_daily_returns"].rename("portfolio_return"),
        )
        self.assertTrue((result["transaction_costs"] == 0.0).all())

    def test_transaction_cost_is_charged_on_rebalance_date_only(self):
        result = portfolios.oos_backtest(
            asymmetric_returns(70),
            method="equal_weight",
            estimation_window=20,
            transaction_cost_bps=25.0,
        )
        positive_cost_dates = result["transaction_costs"][result["transaction_costs"] > 0].index
        pd.testing.assert_index_equal(positive_cost_dates, result["turnover"].index)
        self.assertTrue((result["transaction_costs"].drop(index=result["turnover"].index) == 0.0).all())

    def test_initial_transaction_cost_uses_turnover_one(self):
        result = portfolios.oos_backtest(
            asymmetric_returns(70),
            method="equal_weight",
            estimation_window=20,
            transaction_cost_bps=15.0,
        )
        first_live = result["first_live_date"]
        self.assertAlmostEqual(result["turnover"].loc[first_live], 1.0)
        self.assertAlmostEqual(result["transaction_costs"].loc[first_live], 15.0 / 10000.0)
        self.assertAlmostEqual(result["diagnostics"].iloc[0]["transaction_cost"], 15.0 / 10000.0)

    def test_net_return_equals_gross_return_minus_transaction_cost(self):
        result = portfolios.oos_backtest(
            asymmetric_returns(70),
            method="equal_weight",
            estimation_window=20,
            transaction_cost_bps=10.0,
        )
        expected = result["gross_daily_returns"].rename("portfolio_return") - result["transaction_costs"].rename("portfolio_return")
        pd.testing.assert_series_equal(result["daily_returns"], expected)
        pd.testing.assert_series_equal(result["growth"], (1.0 + result["daily_returns"]).cumprod().rename("growth_of_one_dollar"))


    def test_auto_caps_resolve_by_asset_count(self):
        cases = [(12, 0.30), (13, 0.18), (31, 0.10)]
        for n_assets, expected_cap in cases:
            with self.subTest(n_assets=n_assets):
                sample = many_asset_returns(n_assets)
                result = portfolios.optimise_weights(sample, method="equal_weight", max_weight="auto")
                self.assertEqual(result.diagnostics["requested_max_weight"], "auto")
                self.assertAlmostEqual(result.diagnostics["resolved_max_weight"], expected_cap)
                self.assertLessEqual(result.weights.max(), expected_cap + 1e-8)

        backtest = portfolios.oos_backtest(many_asset_returns(13, n_obs=80), method="equal_weight", estimation_window=20, max_weight="auto")
        self.assertEqual(backtest["settings"]["requested_max_weight"], "auto")
        self.assertAlmostEqual(backtest["settings"]["resolved_max_weight"], 0.18)

    def test_max_weight_none_remains_unconstrained(self):
        sample = many_asset_returns(2)
        result = portfolios.optimise_weights(sample, method="equal_weight", max_weight=None)
        self.assertIsNone(result.diagnostics["requested_max_weight"])
        self.assertAlmostEqual(result.diagnostics["resolved_max_weight"], 1.0)
        self.assertTrue(np.allclose(result.weights.to_numpy(), [0.5, 0.5]))

    def test_winsorisation_uses_only_current_estimation_window(self):
        returns = asymmetric_returns(70)
        changed = returns.copy()
        baseline = portfolios.oos_backtest(returns, method="maximum_sharpe", estimation_window=20)
        first_date = baseline["target_weights"].index[0]
        changed.loc[first_date, "volatile"] = 99.0
        changed.loc[changed.index > first_date, "weak"] = -99.0
        changed_result = portfolios.oos_backtest(changed, method="maximum_sharpe", estimation_window=20)
        pd.testing.assert_series_equal(
            baseline["target_weights"].loc[first_date],
            changed_result["target_weights"].loc[first_date],
        )

    def test_fixed_step_future_returns_cannot_change_formed_target_weight(self):
        returns = asymmetric_returns(120)
        baseline = portfolios.oos_backtest(
            returns,
            method="maximum_sharpe",
            estimation_window=40,
            rebalance_step=21,
        )
        formed_date = baseline["target_weights"].index[1]
        changed = returns.copy()
        changed.loc[changed.index >= formed_date, "volatile"] = 50.0
        changed_result = portfolios.oos_backtest(
            changed,
            method="maximum_sharpe",
            estimation_window=40,
            rebalance_step=21,
        )
        pd.testing.assert_series_equal(
            baseline["target_weights"].loc[formed_date],
            changed_result["target_weights"].loc[formed_date],
        )

    def test_transaction_costs_occur_only_on_fixed_step_rebalance_dates(self):
        returns = asymmetric_returns(110)
        result = portfolios.oos_backtest(
            returns,
            method="equal_weight",
            estimation_window=20,
            rebalance_step=21,
            transaction_cost_bps=25.0,
        )
        expected = pd.DatetimeIndex(returns.index[range(20, len(returns), 21)])
        pd.testing.assert_index_equal(result["turnover"].index, expected)
        non_rebalance_costs = result["transaction_costs"].drop(index=expected)
        self.assertTrue((non_rebalance_costs == 0.0).all())
        self.assertTrue((result["transaction_costs"].loc[expected] > 0.0).all())

    def test_invalid_rebalance_step_values_raise_clear_errors(self):
        returns = asymmetric_returns(50)
        for invalid in (True, np.bool_(False), 0, -1, 1.5, "21"):
            with self.subTest(rebalance_step=invalid):
                with self.assertRaisesRegex((TypeError, ValueError), "rebalance_step.*positive integer"):
                    portfolios.oos_backtest(
                        returns,
                        method="equal_weight",
                        estimation_window=10,
                        rebalance_step=invalid,
                    )

    def test_robust_covariance_and_sharpe_mean_shrinkage_match_manual_calculation(self):
        sample = pd.DataFrame(
            {
                "A": [-0.20, 0.01, 0.02, 0.03, 0.50],
                "B": [0.04, 0.03, 0.02, 0.01, -0.10],
                "C": [0.00, 0.02, 0.04, 0.06, 0.08],
            },
            index=pd.date_range("2022-01-01", periods=5),
        )
        robust = portfolios._robust_estimation_inputs(
            sample,
            periods_per_year=1,
            method="maximum_sharpe",
            winsorise_lower_quantile=0.20,
            winsorise_upper_quantile=0.80,
            covariance_shrinkage=0.10,
            covariance_epsilon=1e-6,
            mean_shrinkage=0.50,
        )
        clipped = sample.clip(lower=sample.quantile(0.20), upper=sample.quantile(0.80), axis=1)
        sample_cov = clipped.cov().to_numpy(dtype=float)
        expected_cov = 0.90 * sample_cov + 0.10 * np.diag(np.diag(sample_cov)) + np.eye(3) * 1e-6
        raw_mean = clipped.mean().to_numpy(dtype=float)
        expected_mu = 0.50 * raw_mean + 0.50 * raw_mean.mean()
        pd.testing.assert_frame_equal(robust.returns, clipped)
        self.assertTrue(np.allclose(robust.cov, expected_cov))
        self.assertTrue(np.allclose(robust.mu, expected_mu))

    def test_realised_oos_asset_returns_are_not_winsorised(self):
        dates = pd.date_range("2020-01-01", periods=12, freq="D")
        returns = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
        returns.loc[dates[5], "A"] = 1.0
        result = portfolios.oos_backtest(
            returns,
            method="equal_weight",
            estimation_window=5,
            winsorise_lower_quantile=0.49,
            winsorise_upper_quantile=0.51,
        )
        self.assertAlmostEqual(result["gross_daily_returns"].loc[dates[5]], 0.50)

    def test_forced_optimiser_failure_uses_inverse_volatility_not_equal_weights(self):
        dates = pd.date_range("2020-01-01", periods=40, freq="D")
        i = np.arange(40, dtype=float)
        sample = pd.DataFrame(
            {
                "low_vol": 0.001 + 0.001 * np.sin(i),
                "high_vol": 0.001 + 0.020 * np.sin(i),
                "mid_vol": 0.001 + 0.005 * np.cos(i),
            },
            index=dates,
        )
        fake = SimpleNamespace(success=False, status=9, message="forced failure", fun=1.0, x=np.array([np.nan, np.nan, np.nan]))
        robust = portfolios._robust_estimation_inputs(sample, periods_per_year=252, method="maximum_sharpe")
        expected = portfolios._inverse_volatility_weights(robust.returns, portfolios._constraint_config(sample.columns))
        with mock.patch.object(portfolios, "minimize", return_value=fake):
            result = portfolios.optimise_weights(sample, method="maximum_sharpe")
        self.assertEqual(result.diagnostics["fallback_method"], "inverse_volatility")
        pd.testing.assert_series_equal(result.weights, expected)
        self.assertFalse(np.allclose(result.weights.to_numpy(), np.full(3, 1.0 / 3.0)))
        self.assertGreater(result.weights["low_vol"], result.weights["high_vol"])

    def test_inverse_volatility_fallback_satisfies_weight_and_crypto_caps(self):
        dates = pd.date_range("2020-01-01", periods=50, freq="D")
        i = np.arange(50, dtype=float)
        sample = pd.DataFrame(
            {
                "BTC": 0.001 + 0.001 * np.sin(i),
                "ETH": 0.001 + 0.002 * np.sin(i / 2.0),
                "EQ1": 0.001 + 0.010 * np.sin(i / 3.0),
                "EQ2": 0.001 + 0.012 * np.cos(i / 4.0),
            },
            index=dates,
        )
        fake = SimpleNamespace(success=False, status=9, message="forced failure", fun=1.0, x=np.full(4, np.nan))
        with mock.patch.object(portfolios, "minimize", return_value=fake):
            result = portfolios.optimise_weights(
                sample,
                method="risk_parity",
                max_weight=0.40,
                crypto_tickers=["BTC", "ETH"],
                max_crypto_weight=0.30,
            )
        self.assertEqual(result.diagnostics["fallback_method"], "inverse_volatility")
        self.assertLessEqual(result.weights.max(), 0.40 + 1e-8)
        self.assertLessEqual(result.weights[["BTC", "ETH"]].sum(), 0.30 + 1e-8)
        self.assertAlmostEqual(result.weights.sum(), 1.0)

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
        expected_drawdown = (growth / growth.cummax().clip(lower=1.0) - 1.0).min()
        self.assertAlmostEqual(metrics["annualised_return"], expected_ann_return)
        self.assertAlmostEqual(metrics["annualised_volatility"], expected_vol)
        self.assertAlmostEqual(metrics["sharpe_ratio"], expected_sharpe)
        self.assertAlmostEqual(metrics["max_drawdown"], expected_drawdown)

    def test_advanced_metrics_match_manual_deterministic_calculations(self):
        returns = pd.Series(
            [0.04, -0.02, 0.00, -0.06, 0.03],
            index=pd.date_range("2020-01-01", periods=5),
        )
        periods_per_year = 5
        metrics = portfolios.performance_metrics(returns, periods_per_year=periods_per_year)
        downside = np.minimum(returns.to_numpy(dtype=float), 0.0)
        daily_downside = float(np.sqrt(np.mean(downside ** 2)))
        q05 = float(np.quantile(returns.to_numpy(dtype=float), 0.05))
        tail = returns.loc[returns <= q05]
        self.assertAlmostEqual(
            metrics["annualised_downside_deviation"],
            daily_downside * np.sqrt(periods_per_year),
        )
        self.assertAlmostEqual(
            metrics["sortino_ratio"],
            returns.mean() / daily_downside * np.sqrt(periods_per_year),
        )
        self.assertAlmostEqual(metrics["daily_var_95"], max(0.0, -q05))
        self.assertAlmostEqual(metrics["daily_cvar_95"], max(0.0, -float(tail.mean())))
        self.assertAlmostEqual(metrics["positive_day_rate"], 2.0 / 5.0)
        self.assertGreaterEqual(metrics["daily_var_95"], 0.0)
        self.assertGreaterEqual(metrics["daily_cvar_95"], 0.0)

    def test_var_and_cvar_are_positive_loss_amounts(self):
        returns = pd.Series([-0.10, -0.04, 0.01, 0.02])
        metrics = portfolios.performance_metrics(returns, periods_per_year=4)
        self.assertGreater(metrics["daily_var_95"], 0.0)
        self.assertGreater(metrics["daily_cvar_95"], 0.0)

    def test_average_rebalance_turnover_matches_series_and_includes_initial_one(self):
        result = portfolios.oos_backtest(
            asymmetric_returns(110),
            method="equal_weight",
            estimation_window=20,
            rebalance_step=21,
        )
        self.assertEqual(result["turnover"].iloc[0], 1.0)
        self.assertAlmostEqual(
            result["metrics"]["average_rebalance_turnover"],
            float(result["turnover"].mean()),
        )
        self.assertIn(
            "including_initial_cash_to_invested_turnover_of_1",
            result["settings"]["average_rebalance_turnover_convention"],
        )

    def test_optimiser_failure_is_reported_and_uses_fallback(self):
        fake = SimpleNamespace(
            success=False,
            status=9,
            message="iteration limit reached",
            fun=123.0,
            x=np.array([np.nan, np.nan, np.nan, np.nan]),
        )
        sample = asymmetric_returns(60)
        robust = portfolios._robust_estimation_inputs(sample, periods_per_year=252, method="minimum_variance")
        config = portfolios._constraint_config(sample.columns, max_weight=None)
        expected = portfolios._inverse_volatility_weights(robust.returns, config)
        with mock.patch.object(portfolios, "minimize", return_value=fake):
            result = portfolios.optimise_weights(sample, method="minimum_variance")
        self.assertTrue(result.diagnostics["fallback_used"])
        self.assertEqual(result.diagnostics["fallback_method"], "inverse_volatility")
        self.assertFalse(result.diagnostics["solver_success"])
        self.assertEqual(result.diagnostics["solver_status"], 9)
        pd.testing.assert_series_equal(result.weights, expected)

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

    def test_drawdown_includes_initial_wealth_of_one_as_peak(self):
        returns = pd.Series([-0.10, 0.05], index=pd.date_range("2020-01-01", periods=2))
        growth = (1.0 + returns).cumprod()
        expected_growth = pd.Series([0.90, 0.945], index=returns.index)
        expected_drawdown = pd.Series([-0.10, -0.055], index=returns.index)

        actual_drawdown = portfolios._drawdown_from_growth(growth)
        metrics = portfolios.performance_metrics(returns, periods_per_year=2)

        pd.testing.assert_series_equal(growth, expected_growth)
        pd.testing.assert_series_equal(actual_drawdown, expected_drawdown)
        self.assertAlmostEqual(metrics["max_drawdown"], -0.10)


if __name__ == "__main__":
    unittest.main()
