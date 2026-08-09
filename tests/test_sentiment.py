from __future__ import annotations

import inspect
import pathlib
import sys
import unittest
from unittest import mock

import pandas as pd
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import sentiment  # noqa: E402


class FakeAnalyser:
    def __init__(self, compounds: dict[str, float] | None = None):
        self.compounds = compounds or {}
        self.calls: list[str] = []

    def polarity_scores(self, title: str) -> dict[str, float]:
        self.calls.append(title)
        compound = self.compounds.get(title, 0.0)
        if compound > 0:
            return {"neg": 0.0, "neu": 0.25, "pos": 0.75, "compound": compound}
        if compound < 0:
            return {"neg": 0.75, "neu": 0.25, "pos": 0.0, "compound": compound}
        return {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0}


def headline_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "headline_date": pd.to_datetime(
                ["2023-01-09", "2023-01-06", "2023-01-07"]
            ),
            "trading_date": pd.to_datetime(
                ["2023-01-09", "2023-01-06", "2023-01-09"]
            ),
            "ticker": ["B", "A", "A"],
            "sector": ["Tech", "Tech", "Tech"],
            "title": ["Mixed Case!", "Profit BEATS!!!", "Mixed Case!"],
        }
    )


def single_sector_scores(
    values: list[float],
    dates: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    if dates is None:
        dates = pd.date_range("2023-01-02", periods=len(values), freq="B")
    return pd.DataFrame(
        {
            "trading_date": dates,
            "ticker": ["A"] * len(values),
            "sector": ["Tech"] * len(values),
            "sentiment_score": values,
        }
    )


class SentimentTests(unittest.TestCase):
    def test_required_columns_are_validated(self):
        with self.assertRaisesRegex(ValueError, "missing required columns.*title"):
            sentiment.score_headlines(
                headline_panel().drop(columns="title"), analyser=FakeAnalyser()
            )
        with self.assertRaisesRegex(
            ValueError, "missing required columns.*sentiment_score"
        ):
            sentiment.aggregate_ticker_day_sentiment(
                pd.DataFrame(
                    {
                        "trading_date": ["2023-01-03"],
                        "ticker": ["A"],
                        "sector": ["Tech"],
                    }
                )
            )

    def test_raw_titles_are_unchanged_and_unique_titles_are_scored_once(self):
        panel = headline_panel()
        analyser = FakeAnalyser(
            {"Profit BEATS!!!": 0.8, "Mixed Case!": -0.2}
        )

        scored = sentiment.score_headlines(panel, analyser=analyser)

        self.assertEqual(
            analyser.calls,
            ["Mixed Case!", "Profit BEATS!!!"],
        )
        self.assertCountEqual(scored["title"], panel["title"])
        self.assertEqual(
            scored.loc[scored["title"] == "Mixed Case!", "sentiment_score"].tolist(),
            [-0.2, -0.2],
        )
        self.assertEqual(scored.attrs["diagnostics"]["unique_titles_scored"], 2)

    def test_score_headlines_does_not_mutate_input_and_has_deterministic_schema(self):
        panel = headline_panel()
        before = panel.copy(deep=True)

        scored = sentiment.score_headlines(panel, analyser=FakeAnalyser())

        assert_frame_equal(panel, before)
        self.assertEqual(scored.columns.tolist(), sentiment.HEADLINE_COLUMNS)
        expected_keys = list(
            scored[["trading_date", "ticker", "headline_date", "title"]].itertuples(
                index=False, name=None
            )
        )
        self.assertEqual(expected_keys, sorted(expected_keys))

    def test_missing_lexicon_error_gives_install_command(self):
        with mock.patch.object(
            sentiment,
            "SentimentIntensityAnalyzer",
            side_effect=LookupError("resource missing"),
        ):
            with self.assertRaisesRegex(
                LookupError, "python -m nltk.downloader vader_lexicon"
            ):
                sentiment.score_headlines(headline_panel())

    def test_module_never_attempts_runtime_nltk_download(self):
        source = inspect.getsource(sentiment)
        self.assertNotIn("nltk.download(", source)
        self.assertNotIn("downloader.download(", source)

    def test_ticker_day_means_headlines_and_marks_no_news_neutral(self):
        scores = pd.DataFrame(
            {
                "trading_date": pd.to_datetime(
                    ["2023-01-03", "2023-01-03", "2023-01-03", "2023-01-03"]
                ),
                "ticker": ["A", "A", "A", "B"],
                "sector": ["Tech", "Tech", "Tech", "Tech"],
                "sentiment_score": [0.9, 0.3, -0.3, -0.6],
            }
        )
        calendar = pd.to_datetime(["2023-01-03", "2023-01-05"])

        ticker_days = sentiment.aggregate_ticker_day_sentiment(scores, calendar)

        first_a = ticker_days.loc[
            (ticker_days["trading_date"] == pd.Timestamp("2023-01-03"))
            & (ticker_days["ticker"] == "A")
        ].iloc[0]
        self.assertAlmostEqual(first_a["sentiment_score"], 0.3)
        self.assertEqual(first_a["headline_count"], 3)
        self.assertTrue(first_a["has_news"])
        no_news = ticker_days.loc[
            ticker_days["trading_date"] == pd.Timestamp("2023-01-05")
        ]
        self.assertTrue((no_news["sentiment_score"] == 0.0).all())
        self.assertTrue((no_news["headline_count"] == 0).all())
        self.assertTrue((~no_news["has_news"]).all())

    def test_sector_index_is_equal_weighted_across_tickers_not_headlines(self):
        scores = pd.DataFrame(
            {
                "trading_date": pd.to_datetime(["2023-01-03"] * 4),
                "ticker": ["A", "A", "A", "B"],
                "sector": ["Tech"] * 4,
                "sentiment_score": [0.9, 0.9, 0.9, -0.9],
            }
        )

        index = sentiment.sector_sentiment_index(
            scores, pd.to_datetime(["2023-01-03"])
        )

        self.assertAlmostEqual(index.loc[0, "sentiment_score"], 0.0)
        self.assertNotAlmostEqual(
            index.loc[0, "sentiment_score"], scores["sentiment_score"].mean()
        )
        self.assertEqual(index.loc[0, "ticker_count"], 2)
        self.assertEqual(index.loc[0, "covered_ticker_count"], 2)
        self.assertEqual(index.loc[0, "headline_count"], 4)
        self.assertEqual(index.loc[0, "coverage_ratio"], 1.0)

    def test_conflicting_ticker_sector_mapping_raises(self):
        scores = pd.DataFrame(
            {
                "trading_date": pd.to_datetime(["2023-01-03", "2023-01-04"]),
                "ticker": ["A", "A"],
                "sector": ["Tech", "Energy"],
                "sentiment_score": [0.1, 0.2],
            }
        )
        with self.assertRaisesRegex(
            ValueError, "exactly one sector.*conflicting tickers.*A"
        ):
            sentiment.aggregate_ticker_day_sentiment(scores)

    def test_aggregation_does_not_mutate_input_and_sorts_with_fixed_schemas(self):
        scores = pd.DataFrame(
            {
                "trading_date": pd.to_datetime(["2023-01-05", "2023-01-03"]),
                "ticker": ["B", "A"],
                "sector": ["Finance", "Tech"],
                "sentiment_score": [-0.2, 0.4],
            }
        )
        before = scores.copy(deep=True)
        calendar = pd.to_datetime(["2023-01-05", "2023-01-03"])

        ticker_days = sentiment.aggregate_ticker_day_sentiment(scores, calendar)
        index = sentiment.sector_sentiment_index(scores, calendar)

        assert_frame_equal(scores, before)
        self.assertEqual(ticker_days.columns.tolist(), sentiment.TICKER_DAY_COLUMNS)
        self.assertEqual(index.columns.tolist(), sentiment.SECTOR_INDEX_COLUMNS)
        ticker_keys = list(
            ticker_days[["trading_date", "ticker"]].itertuples(index=False, name=None)
        )
        sector_keys = list(
            index[["trading_date", "sector"]].itertuples(index=False, name=None)
        )
        self.assertEqual(ticker_keys, sorted(ticker_keys))
        self.assertEqual(sector_keys, sorted(sector_keys))

    def test_monday_news_is_first_available_tuesday_on_irregular_calendar(self):
        calendar = pd.to_datetime(
            ["2023-01-06", "2023-01-09", "2023-01-10", "2023-01-13"]
        )
        scores = pd.DataFrame(
            {
                "trading_date": pd.to_datetime(
                    ["2023-01-06", "2023-01-09", "2023-01-09", "2023-01-10"]
                ),
                "ticker": ["A", "A", "A", "A"],
                "sector": ["Tech"] * 4,
                "sentiment_score": [0.1, 0.6, 0.2, -0.4],
            }
        )

        index = sentiment.sector_sentiment_index(scores, calendar).set_index(
            "trading_date"
        )

        self.assertTrue(pd.isna(index.loc[pd.Timestamp("2023-01-06"), "lagged_sentiment_score"]))
        self.assertAlmostEqual(index.loc[pd.Timestamp("2023-01-09"), "sentiment_score"], 0.4)
        self.assertAlmostEqual(index.loc[pd.Timestamp("2023-01-10"), "lagged_sentiment_score"], 0.4)
        self.assertAlmostEqual(index.loc[pd.Timestamp("2023-01-13"), "lagged_sentiment_score"], -0.4)

    def test_lag_equals_exact_previous_observation_for_every_sector(self):
        calendar = pd.to_datetime(
            ["2023-01-06", "2023-01-09", "2023-01-12", "2023-01-17"]
        )
        rows = []
        for sector, ticker, values in [
            ("Finance", "F", [0.1, 0.2, 0.3, 0.4]),
            ("Tech", "T", [-0.1, -0.2, -0.3, -0.4]),
        ]:
            rows.extend(
                {
                    "trading_date": date,
                    "ticker": ticker,
                    "sector": sector,
                    "sentiment_score": value,
                }
                for date, value in zip(calendar, values)
            )
        index = sentiment.sector_sentiment_index(pd.DataFrame(rows), calendar)

        for _, sector_rows in index.groupby("sector", sort=False):
            expected = sector_rows["sentiment_score"].shift(1)
            pd.testing.assert_series_equal(
                sector_rows["lagged_sentiment_score"].reset_index(drop=True),
                expected.reset_index(drop=True),
                check_names=False,
            )

    def test_historical_standardisation_uses_strictly_prior_observations(self):
        scores = single_sector_scores([1.0, 3.0, 5.0, 7.0])

        index = sentiment.sector_sentiment_index(scores, minimum_history=2)

        first_valid = index.iloc[2]
        self.assertAlmostEqual(first_valid["historical_sentiment_mean"], 2.0)
        self.assertAlmostEqual(
            first_valid["historical_sentiment_std"], 2.0 ** 0.5
        )
        self.assertAlmostEqual(
            first_valid["standardised_sentiment_score"], 3.0 / (2.0 ** 0.5)
        )
        next_row = index.iloc[3]
        self.assertAlmostEqual(next_row["historical_sentiment_mean"], 3.0)
        self.assertAlmostEqual(next_row["historical_sentiment_std"], 2.0)
        self.assertAlmostEqual(next_row["standardised_sentiment_score"], 2.0)
        self.assertTrue(
            index.loc[:1, "standardised_sentiment_score"].isna().all()
        )

    def test_standardised_observation_becomes_tradable_next_observation(self):
        dates = pd.to_datetime(
            [
                "2023-01-05",
                "2023-01-06",
                "2023-01-09",
                "2023-01-10",
                "2023-01-13",
            ]
        )
        scores = single_sector_scores([1.0, 3.0, 5.0, 7.0, 9.0], dates)

        index = sentiment.sector_sentiment_index(
            scores, dates, minimum_history=2
        ).set_index("trading_date")

        self.assertFalse(index.loc[dates[2], "signal_available"])
        self.assertTrue(index.loc[dates[3], "signal_available"])
        expected = (3.0 / (2.0 ** 0.5)) / 2.5
        self.assertAlmostEqual(
            index.loc[dates[3], "lagged_sentiment_signal"], expected
        )
        self.assertTrue(index.loc[:dates[2], "lagged_sentiment_signal"].isna().all())
        self.assertAlmostEqual(
            index.loc[dates[4], "lagged_sentiment_signal"], 2.0 / 2.5
        )

    def test_date_t_and_future_mutation_cannot_change_date_t_signal(self):
        dates = pd.date_range("2023-01-02", periods=6, freq="B")
        original = single_sector_scores([1.0, 3.0, 5.0, 7.0, 9.0, 11.0], dates)
        mutated = original.copy(deep=True)
        mutated.loc[3:, "sentiment_score"] = [700.0, -900.0, 1200.0]

        baseline = sentiment.sector_sentiment_index(
            original, dates, minimum_history=2
        )
        changed = sentiment.sector_sentiment_index(
            mutated, dates, minimum_history=2
        )

        for column in [
            "historical_sentiment_mean",
            "historical_sentiment_std",
            "standardised_sentiment_score",
        ]:
            self.assertAlmostEqual(baseline.loc[2, column], changed.loc[2, column])
        self.assertAlmostEqual(
            baseline.loc[3, "lagged_sentiment_signal"],
            changed.loc[3, "lagged_sentiment_signal"],
        )
        self.assertNotAlmostEqual(
            baseline["sentiment_score"].mean(), changed["sentiment_score"].mean()
        )

    def test_signal_is_clipped_to_unit_interval(self):
        dates = pd.date_range("2023-01-02", periods=4, freq="B")
        positive = single_sector_scores([0.0, 0.01, 100.0, 100.0], dates)
        negative = single_sector_scores([0.0, -0.01, -100.0, -100.0], dates)

        positive_index = sentiment.sector_sentiment_index(
            positive, dates, minimum_history=2
        )
        negative_index = sentiment.sector_sentiment_index(
            negative, dates, minimum_history=2
        )

        self.assertEqual(positive_index.loc[3, "lagged_sentiment_signal"], 1.0)
        self.assertEqual(negative_index.loc[3, "lagged_sentiment_signal"], -1.0)
        for index in [positive_index, negative_index]:
            available = index.loc[index["signal_available"], "lagged_sentiment_signal"]
            self.assertTrue(available.between(-1.0, 1.0).all())

    def test_zero_volatility_and_insufficient_history_remain_unavailable(self):
        scores = single_sector_scores([0.0, 0.0, 1.0, 2.0, 3.0])

        index = sentiment.sector_sentiment_index(scores, minimum_history=2)

        self.assertTrue(index.loc[:1, "historical_sentiment_mean"].isna().all())
        self.assertEqual(index.loc[2, "historical_sentiment_std"], 0.0)
        self.assertTrue(pd.isna(index.loc[2, "standardised_sentiment_score"]))
        self.assertTrue(index.loc[:3, "lagged_sentiment_signal"].isna().all())
        self.assertTrue(index.loc[4, "signal_available"])
        pd.testing.assert_series_equal(
            index["signal_available"],
            index["lagged_sentiment_signal"].notna(),
            check_names=False,
        )

    def test_historical_benchmark_is_not_recomputed_from_full_sample(self):
        dates = pd.date_range("2023-01-02", periods=5, freq="B")
        short = single_sector_scores([1.0, 3.0, 5.0], dates[:3])
        extended = single_sector_scores([1.0, 3.0, 5.0, 1000.0, -1000.0], dates)

        short_index = sentiment.sector_sentiment_index(
            short, dates[:3], minimum_history=2
        )
        extended_index = sentiment.sector_sentiment_index(
            extended, dates, minimum_history=2
        )

        for column in [
            "historical_sentiment_mean",
            "historical_sentiment_std",
            "standardised_sentiment_score",
        ]:
            self.assertAlmostEqual(short_index.loc[2, column], extended_index.loc[2, column])
        self.assertAlmostEqual(extended_index.loc[2, "historical_sentiment_mean"], 2.0)

    def test_invalid_standardisation_parameters_raise_clear_errors(self):
        scores = single_sector_scores([0.1, 0.2, 0.3])

        for invalid in [0, -1, 1.5, True]:
            with self.subTest(minimum_history=invalid):
                with self.assertRaisesRegex(
                    ValueError, "minimum_history must be a positive integer"
                ):
                    sentiment.sector_sentiment_index(
                        scores, minimum_history=invalid
                    )
        for invalid in [0.0, -1.0, float("inf"), float("nan"), True]:
            with self.subTest(signal_scale=invalid):
                with self.assertRaisesRegex(
                    ValueError, "signal_scale must be positive and finite"
                ):
                    sentiment.sector_sentiment_index(
                        scores, signal_scale=invalid
                    )


if __name__ == "__main__":
    unittest.main()
