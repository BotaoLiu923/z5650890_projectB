import unittest

import numpy as np
import pandas as pd

from src import fusion, portfolios


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.date = pd.Timestamp("2022-01-10")
        self.weights = pd.DataFrame(
            [[0.4, 0.4, 0.2]], index=[self.date], columns=["A", "B", "BTC"]
        )
        self.mapping = {"A": "Tech", "B": "Health"}
        self.sentiment = pd.DataFrame({
            "trading_date": [pd.Timestamp("2022-01-07")] * 2,
            "sector": ["Tech", "Health"],
            "lagged_sentiment_signal": [0.8, -0.8],
            "signal_available": [True, True],
        })

    def apply(self, **kwargs):
        settings = dict(ticker_sectors=self.mapping, crypto_tickers=["BTC"], max_weight=0.6)
        settings.update(kwargs)
        return fusion.apply_sentiment(self.weights, self.sentiment, **settings)

    def test_alpha_zero_reproduces_baseline_targets(self):
        out = self.apply(alpha=0).set_index("ticker")
        pd.testing.assert_series_equal(
            out["weight"].sort_index(), self.weights.iloc[0].sort_index(),
            check_names=False,
        )

    def test_positive_and_negative_signals_change_relative_equity_allocation(self):
        out = self.apply().set_index("ticker")
        self.assertGreater(out.loc["A", "weight"] / out.loc["B", "weight"], 1.0)
        self.assertGreater(out.loc["A", "weight"], out.loc["A", "base_weight"])
        self.assertLess(out.loc["B", "weight"], out.loc["B", "base_weight"])

    def test_crypto_and_budgets_are_exactly_preserved(self):
        out = self.apply()
        crypto = out[out["asset_family"].eq("Crypto")]
        equity = out[out["asset_family"].eq("Equity")]
        self.assertEqual(crypto.iloc[0]["weight"], crypto.iloc[0]["base_weight"])
        self.assertAlmostEqual(equity["weight"].sum(), equity["base_weight"].sum())
        self.assertAlmostEqual(out["weight"].sum(), 1.0)

    def test_weights_remain_long_only_and_capped(self):
        out = self.apply(max_weight=0.45)
        self.assertGreaterEqual(out["weight"].min(), 0.0)
        self.assertLessEqual(out["weight"].max(), 0.45 + 1e-10)

    def test_missing_and_unavailable_signals_are_neutral(self):
        signals = self.sentiment.iloc[:1].copy()
        signals.loc[:, "signal_available"] = False
        out = fusion.apply_sentiment(
            self.weights, signals, ticker_sectors=self.mapping,
            crypto_tickers=["BTC"], max_weight=0.6,
        ).set_index("ticker")
        self.assertEqual(out.loc["A", "tilt_multiplier"], 1.0)
        self.assertEqual(out.loc["B", "tilt_multiplier"], 1.0)
        self.assertFalse(out.loc["A", "signal_available"])
        self.assertFalse(out.loc["B", "signal_available"])

    def test_pd_na_sectors_are_filled_from_ticker_mapping(self):
        weights = pd.DataFrame({
            "rebalance_date": [self.date] * 3,
            "ticker": ["A", "B", "BTC"],
            "weight": [0.4, 0.4, 0.2],
            "sector": [pd.NA, "Health", pd.NA],
        })
        out = fusion.apply_sentiment(
            weights, self.sentiment, ticker_sectors=self.mapping,
            crypto_tickers=["BTC"], max_weight=0.6,
        ).set_index("ticker")
        self.assertEqual(out.loc["A", "sector"], "Tech")
        self.assertEqual(out.loc["B", "sector"], "Health")

    def test_non_missing_sector_conflict_still_raises(self):
        weights = pd.DataFrame({
            "rebalance_date": [self.date] * 3,
            "ticker": ["A", "B", "BTC"],
            "weight": [0.4, 0.4, 0.2],
            "sector": ["Energy", "Health", pd.NA],
        })
        with self.assertRaisesRegex(ValueError, "conflicting ticker sector mappings"):
            fusion.apply_sentiment(
                weights, self.sentiment, ticker_sectors=self.mapping,
                crypto_tickers=["BTC"], max_weight=0.6,
            )

    def test_future_mutation_cannot_change_earlier_weights(self):
        future = pd.concat([self.sentiment, pd.DataFrame({
            "trading_date": [pd.Timestamp("2022-01-11")] * 2,
            "sector": ["Tech", "Health"],
            "lagged_sentiment_signal": [-1.0, 1.0],
            "signal_available": [True, True],
        })], ignore_index=True)
        changed = future.copy()
        changed.loc[changed["trading_date"].eq("2022-01-11"), "lagged_sentiment_signal"] *= -1
        first = fusion.apply_sentiment(self.weights, future, ticker_sectors=self.mapping,
                                       crypto_tickers=["BTC"], max_weight=0.6)
        second = fusion.apply_sentiment(self.weights, changed, ticker_sectors=self.mapping,
                                        crypto_tickers=["BTC"], max_weight=0.6)
        pd.testing.assert_series_equal(first["weight"], second["weight"])

    def test_backward_matching_never_reads_after_rebalance(self):
        signals = self.sentiment.assign(trading_date=pd.Timestamp("2022-01-11"))
        out = fusion.apply_sentiment(self.weights, signals, ticker_sectors=self.mapping,
                                     crypto_tickers=["BTC"], max_weight=0.6)
        equity = out[out["asset_family"].eq("Equity")]
        self.assertTrue((~equity["signal_available"]).all())
        self.assertTrue(equity["matched_signal_date"].isna().all())
        self.assertTrue((equity["tilt_multiplier"] == 1.0).all())

    def test_invalid_inputs_raise_clear_errors(self):
        for alpha in (-0.1, 1.1, np.nan, "0.35"):
            with self.subTest(alpha=alpha):
                with self.assertRaises((TypeError, ValueError)):
                    self.apply(alpha=alpha)
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            fusion.apply_sentiment(self.weights, self.sentiment.drop(columns="lagged_sentiment_signal"),
                                   ticker_sectors=self.mapping, crypto_tickers=["BTC"], max_weight=0.6)
        duplicate = pd.concat([self.sentiment, self.sentiment.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fusion.apply_sentiment(self.weights, duplicate, ticker_sectors=self.mapping,
                                   crypto_tickers=["BTC"], max_weight=0.6)
        long = pd.DataFrame({"rebalance_date": [self.date, self.date],
                             "ticker": ["A", "A"], "weight": [0.5, 0.5], "sector": ["Tech", "Tech"]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fusion.apply_sentiment(long, self.sentiment, max_weight=None)
        with self.assertRaisesRegex(ValueError, "cap"):
            self.apply(max_weight=0.3)

    def test_same_dates_costs_and_returns_when_alpha_zero(self):
        dates = pd.bdate_range("2022-01-03", periods=12)
        i = np.arange(len(dates))
        returns = pd.DataFrame({
            "A": 0.001 + 0.002 * np.sin(i),
            "B": 0.001 + 0.003 * np.cos(i),
        }, index=dates)
        baseline = portfolios.oos_backtest(
            returns, method="equal_weight", estimation_window=3,
            rebalance_step=4, transaction_cost_bps=10.0, max_weight=None,
        )
        signals = pd.DataFrame({
            "trading_date": dates, "sector": ["Tech"] * len(dates),
            "lagged_sentiment_signal": [0.5] * len(dates),
            "signal_available": [True] * len(dates),
        })
        result = fusion.evaluate_sentiment_fusion(
            returns, baseline, signals, ticker_sectors={"A": "Tech", "B": "Tech"},
            alpha=0, max_weight=None, transaction_cost_bps=10.0,
        )
        pd.testing.assert_index_equal(result["enhanced"]["daily_returns"].index,
                                      baseline["daily_returns"].index)
        pd.testing.assert_series_equal(result["enhanced"]["daily_returns"],
                                       baseline["daily_returns"])
        pd.testing.assert_series_equal(result["enhanced"]["transaction_costs"],
                                       baseline["transaction_costs"])
        pd.testing.assert_series_equal(result["enhanced"]["turnover"], baseline["turnover"])

    def test_comparison_metrics_come_from_actual_daily_series(self):
        dates = pd.bdate_range("2022-01-03", periods=12)
        returns = pd.DataFrame({"A": np.linspace(-0.01, 0.02, 12),
                                "B": np.linspace(0.015, -0.005, 12)}, index=dates)
        baseline = portfolios.oos_backtest(returns, method="equal_weight",
                                           estimation_window=3, rebalance_step=4,
                                           transaction_cost_bps=10, max_weight=None)
        signals = pd.DataFrame({"trading_date": dates, "sector": ["Tech"] * 12,
                                "lagged_sentiment_signal": [0.0] * 12})
        result = fusion.evaluate_sentiment_fusion(
            returns, baseline, signals, ticker_sectors={"A": "Tech", "B": "Tech"},
            max_weight=None, transaction_cost_bps=10,
        )
        manual = portfolios.performance_metrics(result["enhanced"]["daily_returns"], 252)
        self.assertAlmostEqual(result["comparison"].loc["enhanced", "annualised_return"],
                               manual["annualised_return"])
        self.assertAlmostEqual(result["comparison"].loc["enhanced", "maximum_drawdown"],
                               manual["max_drawdown"])
        self.assertEqual(
            set(result["comparison"].columns),
            {"annualised_return", "annualised_volatility", "sharpe_ratio",
             "maximum_drawdown", "sortino_ratio", "var_95", "cvar_95",
             "average_rebalance_turnover"},
        )


if __name__ == "__main__":
    unittest.main()
