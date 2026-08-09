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


if __name__ == "__main__":
    unittest.main()
