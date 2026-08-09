from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_part_b  # noqa: E402
from src import portfolios  # noqa: E402


class PipelineArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = run_part_b.load_saved_artifacts(PROJECT_ROOT)
        cls.diagnostics = run_part_b.validate_artifacts(cls.artifacts)

    def test_all_named_files_exist_and_are_non_empty(self):
        self.assertEqual(set(self.artifacts), set(run_part_b.ARTIFACT_PATHS))
        for path in run_part_b.ARTIFACT_PATHS.values():
            self.assertTrue(path.is_file(), path)
            self.assertGreater(path.stat().st_size, 0, path)

    def test_exact_funds_columns_and_primary_keys(self):
        returns = self.artifacts["fund_returns"]
        weights = self.artifacts["fund_weights"]
        sectors = self.artifacts["sector_sentiment_index"]
        metrics = self.artifacts["performance_metrics"]
        self.assertEqual(set(returns["fund"]), set(run_part_b.EXPECTED_FUNDS))
        self.assertEqual(len(set(returns["fund"])), 14)
        self.assertTrue(set(run_part_b.RETURN_COLUMNS).issubset(returns.columns))
        self.assertTrue(set(run_part_b.WEIGHT_COLUMNS).issubset(weights.columns))
        self.assertTrue(set(run_part_b.METRIC_COLUMNS).issubset(metrics.columns))
        self.assertFalse(returns.duplicated(["fund", "date"]).any())
        self.assertFalse(weights.duplicated(["fund", "rebalance_date", "ticker"]).any())
        self.assertFalse(sectors.duplicated(["trading_date", "sector"]).any())

    def test_numeric_outputs_are_finite_where_required(self):
        returns = self.artifacts["fund_returns"]
        weights = self.artifacts["fund_weights"]
        metrics = self.artifacts["performance_metrics"]
        self.assertTrue(np.isfinite(returns.select_dtypes(include=np.number)).all().all())
        required = ["weight", "base_weight", "tilt_multiplier", "weight_change_from_sentiment"]
        self.assertTrue(np.isfinite(weights[required]).all().all())
        self.assertTrue(np.isfinite(metrics.select_dtypes(include=np.number)).all().all())

    def test_long_only_budget_caps_and_combined_crypto_sleeve(self):
        weights = self.artifacts["fund_weights"]
        settings = self.artifacts["fund_settings"].set_index("fund")
        self.assertGreaterEqual(weights["weight"].min(), -1e-10)
        sums = weights.groupby(["fund", "rebalance_date"])["weight"].sum()
        self.assertTrue(np.allclose(sums, 1.0, atol=1e-8))
        caps = weights["fund"].map(settings["resolved_max_weight"])
        self.assertTrue((weights["weight"] <= caps + 1e-8).all())
        sleeve = weights.loc[
            weights["asset_family"].eq("Combined") & weights["asset_type"].eq("Crypto")
        ].groupby(["fund", "rebalance_date"])["weight"].sum()
        self.assertLessEqual(sleeve.max(), 0.25 + 1e-8)
        self.assertAlmostEqual(self.diagnostics["combined_crypto_sleeve_max"], sleeve.max())

    def test_enhanced_combined_crypto_exactly_matches_baseline(self):
        weights = self.artifacts["fund_weights"]
        crypto = weights.loc[weights["asset_type"].eq("Crypto")]
        baseline = crypto.loc[
            crypto["fund"].eq("Combined Minimum Variance"),
            ["rebalance_date", "ticker", "weight"],
        ]
        enhanced = crypto.loc[
            crypto["fund"].eq("Combined Minimum Variance + Sentiment"),
            ["rebalance_date", "ticker", "weight"],
        ]
        matched = baseline.merge(
            enhanced, on=["rebalance_date", "ticker"],
            suffixes=("_base", "_enhanced"), validate="one_to_one",
        )
        self.assertEqual(len(matched), len(baseline))
        self.assertTrue(np.array_equal(
            matched["weight_base"].to_numpy(), matched["weight_enhanced"].to_numpy()
        ))

    def test_growth_drawdown_and_net_returns_recompute(self):
        for fund, group in self.artifacts["fund_returns"].groupby("fund"):
            group = group.sort_values("date")
            growth = (1.0 + group["daily_return"]).cumprod()
            running_peak = growth.cummax().clip(lower=1.0)
            drawdown = growth / running_peak - 1.0
            self.assertTrue(np.allclose(group["growth_of_one"], growth, rtol=1e-10, atol=1e-12), fund)
            self.assertTrue(np.allclose(group["drawdown"], drawdown, rtol=1e-10, atol=1e-12), fund)
            self.assertTrue(np.allclose(
                group["daily_return"], group["gross_daily_return"] - group["transaction_cost"],
                rtol=1e-10, atol=1e-12,
            ), fund)

    def test_negative_first_return_drawdown_uses_initial_wealth_peak(self):
        returns = self.artifacts["fund_returns"]
        checked = 0
        for fund, group in returns.groupby("fund"):
            first = group.sort_values("date").iloc[0]
            if first["daily_return"] < 0.0:
                checked += 1
                self.assertAlmostEqual(first["growth_of_one"], 1.0 + first["daily_return"], places=12, msg=fund)
                self.assertAlmostEqual(first["drawdown"], first["growth_of_one"] - 1.0, places=12, msg=fund)
        self.assertGreater(checked, 0)

    def test_performance_metrics_recompute(self):
        metrics = self.artifacts["performance_metrics"].set_index("fund")
        mapping = {
            "annualised_return": "annualised_return",
            "annualised_volatility": "annualised_volatility",
            "sharpe_ratio": "sharpe_ratio", "maximum_drawdown": "max_drawdown",
            "downside_deviation": "annualised_downside_deviation",
            "sortino_ratio": "sortino_ratio", "var_95": "daily_var_95",
            "cvar_95": "daily_cvar_95", "positive_day_rate": "positive_day_rate",
        }
        for fund, group in self.artifacts["fund_returns"].groupby("fund"):
            row = metrics.loc[fund]
            expected = portfolios.performance_metrics(
                group.sort_values("date")["daily_return"], int(row["periods_per_year"])
            )
            for saved, calculated in mapping.items():
                self.assertAlmostEqual(row[saved], expected[calculated], places=10, msg=f"{fund}: {saved}")

    def test_calendar_rebalance_and_cost_settings(self):
        expected_periods = {"Equity": 252, "Combined": 252, "Crypto": 365}
        expected_steps = {"Equity": 21, "Combined": 21, "Crypto": 30}
        for row in self.artifacts["performance_metrics"].itertuples(index=False):
            self.assertEqual(row.periods_per_year, expected_periods[row.asset_family])
            self.assertEqual(row.rebalance_step, expected_steps[row.asset_family])
            self.assertEqual(row.transaction_cost_bps, 10.0)

    def test_sector_sentiment_and_no_raw_data_leakage(self):
        sectors = self.artifacts["sector_sentiment_index"]
        self.assertEqual(sectors["sector"].nunique(), 10)
        self.assertFalse(sectors.duplicated(["trading_date", "sector"]).any())
        self.assertTrue(sectors["signal_available"].astype(bool).equals(
            sectors["lagged_sentiment_signal"].notna()
        ))
        forbidden = {
            "title", "headline_date", "open", "high", "low", "close",
            "adjClose", "volume", "url", "publisher",
        }
        for name, frame in self.artifacts.items():
            self.assertFalse(forbidden.intersection(frame.columns), name)


if __name__ == "__main__":
    unittest.main()
