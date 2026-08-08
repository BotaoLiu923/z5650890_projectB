from __future__ import annotations

import pathlib
import sys
import unittest
from unittest import mock

import pandas as pd
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import etl, features  # noqa: E402


def price_frame(rows, include_sector=True):
    data = []
    for row in rows:
        ticker, date, adj_close = row[:3]
        sector = row[3] if len(row) > 3 else "Tech"
        record = {
            "ticker": ticker,
            "date": date,
            "open": adj_close,
            "high": adj_close,
            "low": adj_close,
            "close": adj_close * 10,
            "adjClose": adj_close,
            "volume": 100,
        }
        if include_sector:
            record["sector"] = sector
        data.append(record)
    return pd.DataFrame(data)


class FoundationTests(unittest.TestCase):
    def test_loader_outputs_are_copied_not_mutated(self):
        raw = price_frame([
            ("B", "2020-01-02", 20.0, "Finance"),
            ("A", "2020-01-01", 10.0, "Tech"),
        ])
        raw_before = raw.copy(deep=True)

        with mock.patch.object(etl.data_access, "load_equity_prices", return_value=raw):
            cleaned = etl.load_clean_equities()

        assert_frame_equal(raw, raw_before)
        self.assertEqual(cleaned["ticker"].tolist(), ["A", "B"])
        cleaned.loc[0, "adjClose"] = 999.0
        self.assertEqual(raw.loc[1, "adjClose"], raw_before.loc[1, "adjClose"])

    def test_required_columns_are_validated(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            features.daily_returns(pd.DataFrame({"ticker": ["A"], "date": ["2020-01-01"]}))

    def test_deterministic_sorting_and_price_uniqueness(self):
        raw = price_frame([
            ("B", "2020-01-03", 20.0, "Finance"),
            ("A", "2020-01-02", 10.0, "Tech"),
            ("A", "2020-01-01", 9.0, "Tech"),
        ])
        with mock.patch.object(etl.data_access, "load_equity_prices", return_value=raw):
            cleaned = etl.load_clean_equities()
        self.assertEqual(list(cleaned[["ticker", "date"]].itertuples(index=False, name=None)), [
            ("A", pd.Timestamp("2020-01-01")),
            ("A", pd.Timestamp("2020-01-02")),
            ("B", pd.Timestamp("2020-01-03")),
        ])

        duplicated = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
        with mock.patch.object(etl.data_access, "load_equity_prices", return_value=duplicated):
            with self.assertRaisesRegex(ValueError, "duplicate rows"):
                etl.load_clean_equities()

    def test_news_exact_duplicate_removal_and_valid_multiple_headlines_retained(self):
        raw = pd.DataFrame({
            "date": ["2020-01-02", "2020-01-02", "2020-01-02"],
            "ticker": ["A", "A", "A"],
            "sector": ["Tech", "Tech", "Tech"],
            "title": ["Profit rises!", "Profit rises!", "Costs do not fall."],
            "url": ["u1", "u1", "u2"],
            "publisher": ["p", "p", "p"],
        })
        with mock.patch.object(etl.data_access, "load_news_headlines", return_value=raw):
            cleaned = etl.load_clean_news()
        self.assertEqual(len(cleaned), 2)
        self.assertIn("Costs do not fall.", cleaned["title"].tolist())
        self.assertEqual(cleaned.attrs["diagnostics"].duplicate_rows_removed, 1)

    def test_crypto_is_capped_at_2023_12_31(self):
        raw = price_frame([
            ("BTC-USD", "2023-12-31", 100.0),
            ("BTC-USD", "2024-01-01", 101.0),
        ], include_sector=False)
        with mock.patch.object(etl.data_access, "load_crypto_prices", return_value=raw):
            cleaned = etl.load_clean_crypto()
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned["date"].max(), pd.Timestamp("2023-12-31"))
        self.assertEqual(cleaned.attrs["diagnostics"].post_cap_rows_removed, 1)

    def test_daily_returns_use_adjclose_do_not_cross_tickers_and_keep_first_missing(self):
        prices = pd.DataFrame({
            "ticker": ["A", "A", "B", "B"],
            "date": ["2020-01-01", "2020-01-02", "2020-01-01", "2020-01-02"],
            "open": [100.0, 125.0, 200.0, 240.0],
            "high": [100.0, 125.0, 200.0, 240.0],
            "low": [100.0, 125.0, 200.0, 240.0],
            "close": [100.0, 150.0, 200.0, 300.0],
            "adjClose": [100.0, 125.0, 200.0, 240.0],
            "volume": [100, 100, 100, 100],
        })
        returns = features.daily_returns(prices)
        self.assertTrue(pd.isna(returns.loc[pd.Timestamp("2020-01-01"), "A"]))
        self.assertTrue(pd.isna(returns.loc[pd.Timestamp("2020-01-01"), "B"]))
        self.assertAlmostEqual(returns.loc[pd.Timestamp("2020-01-02"), "A"], 0.25)
        self.assertAlmostEqual(returns.loc[pd.Timestamp("2020-01-02"), "B"], 0.20)
        self.assertNotAlmostEqual(returns.loc[pd.Timestamp("2020-01-02"), "A"], 0.50)

    def test_daily_returns_do_not_fill_missing_prices(self):
        prices = price_frame([
            ("A", "2020-01-01", 100.0),
            ("A", "2020-01-02", float("nan")),
            ("A", "2020-01-03", 120.0),
        ])
        returns = features.daily_returns(prices)
        self.assertTrue(returns["A"].isna().all())

    def test_combined_panel_dates_match_equity_and_crypto_returns_are_precomputed(self):
        equities = price_frame([
            ("A", "2020-01-03", 100.0),
            ("A", "2020-01-06", 110.0),
        ])
        crypto = price_frame([
            ("BTC-USD", "2020-01-01", 100.0),
            ("BTC-USD", "2020-01-02", 110.0),
            ("BTC-USD", "2020-01-03", 121.0),
            ("BTC-USD", "2020-01-04", 133.1),
            ("BTC-USD", "2020-01-05", 146.41),
            ("BTC-USD", "2020-01-06", 161.051),
        ], include_sector=False)
        panels = features.build_return_panels(equities, crypto)
        self.assertEqual(panels["combined_returns"].index.tolist(), panels["equity_returns"].index.tolist())
        self.assertEqual(panels["crypto_returns_full_calendar"].shape, (6, 1))
        self.assertIn(pd.Timestamp("2020-01-04"), panels["crypto_returns_full_calendar"].index)
        self.assertIn(pd.Timestamp("2020-01-05"), panels["crypto_returns_full_calendar"].index)
        self.assertAlmostEqual(panels["combined_returns"].loc[pd.Timestamp("2020-01-03"), "BTC-USD"], 0.10)
        self.assertAlmostEqual(panels["crypto_returns_full_calendar"].loc[pd.Timestamp("2020-01-06"), "BTC-USD"], 0.10)
        self.assertAlmostEqual(panels["combined_returns"].loc[pd.Timestamp("2020-01-06"), "BTC-USD"], 0.10)

    def test_headline_mapping_preserves_dates_and_creates_no_sentiment(self):
        headlines = pd.DataFrame({
            "date": ["2020-01-03", "2020-01-04", "2020-01-20", "2020-01-31"],
            "ticker": ["A", "A", "A", "A"],
            "sector": ["Tech", "Tech", "Tech", "Tech"],
            "title": ["Trading day", "Weekend", "Holiday", "After sample"],
            "url": ["u1", "u2", "u3", "u4"],
            "publisher": ["p", "p", "p", "p"],
        })
        calendar = pd.to_datetime(["2020-01-03", "2020-01-06", "2020-01-21"])
        panel = features.assemble_headline_panel(headlines, calendar)
        mapped = dict(zip(panel["title"], panel["trading_date"]))

        self.assertEqual(mapped["Trading day"], pd.Timestamp("2020-01-03"))
        self.assertEqual(mapped["Weekend"], pd.Timestamp("2020-01-06"))
        self.assertEqual(mapped["Holiday"], pd.Timestamp("2020-01-21"))
        self.assertIn("headline_date", panel.columns)
        self.assertIn("trading_date", panel.columns)
        self.assertNotIn("sentiment", panel.columns)
        self.assertNotIn("sentiment_score", panel.columns)
        self.assertEqual(panel.attrs["unmapped_headlines"], 1)

    def test_timezone_aware_headlines_map_to_naive_trading_calendar(self):
        headlines = pd.DataFrame({
            "date": [pd.Timestamp("2020-01-04 01:00:00", tz="UTC")],
            "ticker": ["A"],
            "sector": ["Tech"],
            "title": ["Weekend UTC headline"],
        })
        calendar = pd.to_datetime(["2020-01-03", "2020-01-06"])
        panel = features.assemble_headline_panel(headlines, calendar)

        self.assertEqual(len(panel), 1)
        self.assertEqual(panel.loc[0, "headline_date"], pd.Timestamp("2020-01-04"))
        self.assertEqual(panel.loc[0, "trading_date"], pd.Timestamp("2020-01-06"))
        self.assertIsNone(panel["headline_date"].dt.tz)
        self.assertIsNone(panel["trading_date"].dt.tz)

    def test_full_data_foundation_evidence_when_data_available(self):
        try:
            equities = etl.load_clean_equities()
            crypto = etl.load_clean_crypto()
            news = etl.load_clean_news()
        except Exception as exc:  # pragma: no cover - environment dependent data access
            self.skipTest(f"course data unavailable: {exc}")

        self.assertEqual(len(equities), 50300)
        self.assertEqual(equities["ticker"].nunique(), 50)
        self.assertEqual(equities["date"].min(), pd.Timestamp("2020-01-02"))
        self.assertEqual(equities["date"].max(), pd.Timestamp("2023-12-29"))
        self.assertEqual(etl.duplicate_count(equities, ["ticker", "date"]), 0)

        self.assertEqual(len(crypto), 14610)
        self.assertEqual(crypto["ticker"].nunique(), 10)
        self.assertEqual(crypto["date"].max(), pd.Timestamp("2023-12-31"))
        self.assertEqual(etl.duplicate_count(crypto, ["ticker", "date"]), 0)

        self.assertEqual(len(news), 146836)
        self.assertEqual(news.attrs["diagnostics"].duplicate_rows_removed, 2847)
        self.assertEqual(etl.duplicate_count(news, ["ticker", "date", "title"]), 0)

        panels = features.build_return_panels(equities, crypto)
        self.assertEqual(panels["equity_returns"].shape, (1006, 50))
        self.assertEqual(panels["crypto_returns_full_calendar"].shape, (1461, 10))
        self.assertEqual(panels["combined_returns"].shape, (1006, 60))
        self.assertEqual(panels["combined_returns"].index.tolist(), panels["equity_returns"].index.tolist())

        mapped_headlines = features.map_headlines_to_trading_days(news, panels["equity_returns"].index)
        unmapped = mapped_headlines.loc[mapped_headlines["trading_date"].isna()]
        mapped = mapped_headlines.loc[mapped_headlines["trading_date"].notna()]
        max_equity_date = panels["equity_returns"].index.max()

        self.assertEqual(len(unmapped), 6)
        self.assertTrue((unmapped["headline_date"] > max_equity_date).all())
        self.assertTrue((mapped["trading_date"] >= mapped["headline_date"]).all())

        headline_panel = features.assemble_headline_panel(news, panels["equity_returns"].index)
        self.assertNotIn("sentiment", headline_panel.columns)
        self.assertNotIn("sentiment_score", headline_panel.columns)
        self.assertEqual(headline_panel.attrs["unmapped_headlines"], 6)
        self.assertEqual(len(headline_panel), len(news) - len(unmapped))


if __name__ == "__main__":
    unittest.main()
