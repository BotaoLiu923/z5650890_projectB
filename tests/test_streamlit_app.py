"""Tests for the results-only AssetPulse app."""
from __future__ import annotations
import ast
import tempfile
import tomllib
import unittest
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
import streamlit_app as app

ROOT = Path(__file__).resolve().parents[1]

class ArtifactTests(unittest.TestCase):
    def test_all_seven_paths(self):
        expected = {
            "results/data/fund_returns.csv",
            "results/data/fund_weights.csv",
            "results/data/sector_sentiment_index.csv",
            "results/tables/performance_metrics.csv",
            "results/tables/current_holdings.csv",
            "results/tables/fund_settings.csv",
            "results/tables/fusion_comparison.csv",
        }
        self.assertEqual({spec.relative_path for spec in app.REQUIRED_ARTIFACTS.values()}, expected)
        self.assertEqual(len(app.REQUIRED_ARTIFACTS), 7)

    def test_required_columns(self):
        frame = pd.DataFrame({"fund":["Example"],"return":[.1]})
        self.assertIs(app.validate_required_columns(frame,("fund","return"),"example"),frame)
        with self.assertRaisesRegex(app.ArtifactError,"missing columns: return"):
            app.validate_required_columns(frame[["fund"]],("fund","return"),"example")

    def test_date_parsing(self):
        parsed = app.parse_date_columns(pd.DataFrame({"date":["2023-12-29"]}),("date",),"example")
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(parsed["date"]))
        self.assertEqual(parsed.loc[0,"date"],pd.Timestamp("2023-12-29"))
        with self.assertRaisesRegex(app.ArtifactError,"invalid values"):
            app.parse_date_columns(pd.DataFrame({"date":["bad-date"]}),("date",),"example")

    def test_all_14_funds_in_metrics(self):
        frame = app.load_artifact(app.REQUIRED_ARTIFACTS["performance_metrics"])
        self.assertEqual(len(frame),14)
        self.assertEqual(frame["fund"].nunique(),14)

    def test_missing_artifact_error(self):
        spec = app.ArtifactSpec("results/data/missing.csv",("date",),("date",))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(app.ArtifactError,"unavailable"):
                app.load_artifact(spec,Path(directory))

    def test_malformed_schema_error(self):
        spec = app.ArtifactSpec("results/data/example.csv",("date","fund"),("date",))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/spec.relative_path
            path.parent.mkdir(parents=True)
            path.write_text("date\n2023-01-01\n",encoding="utf-8")
            with self.assertRaisesRegex(app.ArtifactError,"malformed"):
                app.load_artifact(spec,Path(directory))

class HelperTests(unittest.TestCase):
    def test_percentage_and_ratio_formatting(self):
        self.assertEqual(app.format_percent(.1234),"12.3%")
        self.assertEqual(app.format_percent(-.205,2),"-20.50%")
        self.assertEqual(app.format_ratio(1.234),"1.23")

    def test_allocation_totals_and_dollars(self):
        allocations = {"Fund A":40.,"Fund B":60.}
        self.assertEqual(app.allocation_total(allocations),100.)
        self.assertEqual(app.calculate_allocation_dollars(25_000.,allocations),
                         {"Fund A":10_000.,"Fund B":15_000.})

    def test_allocation_display_uses_real_currency_strings(self):
        funds = ["Fund A","Fund B","Fund C"]
        allocations = {"Fund A":33.33,"Fund B":33.33,"Fund C":33.34}
        dollars = app.calculate_allocation_dollars(100_000.,allocations)
        table = app.allocation_display_table(funds,allocations,dollars)
        rendered = table["Dollar amount"].tolist()
        self.assertEqual(rendered,["$33,330.00","$33,330.00","$33,340.00"])
        self.assertFalse(any("{" in value or "}" in value for value in rendered))

    def test_missing_sector_displays_as_na(self):
        for value in (None,float("nan"),"None","",pd.NA):
            with self.subTest(value=value):
                self.assertEqual(app.display_sector(value),"N/A")
        self.assertEqual(app.display_sector("Technology"),"Technology")

    def test_concise_fund_labels_preserve_exact_identifiers(self):
        metrics = app.load_artifact(app.REQUIRED_ARTIFACTS["performance_metrics"])
        exact_names = metrics["fund"].tolist()
        label_to_fund = {app.fund_display_label(fund):fund for fund in exact_names}
        self.assertEqual(len(label_to_fund),14)
        self.assertEqual(app.fund_display_label("Equity Minimum Variance"),"Equity - Min Variance")
        self.assertEqual(label_to_fund["Combined - Min Var + Sentiment"],
                         "Combined Minimum Variance + Sentiment")

    def test_lagged_signal_metadata_has_scaled_clipped_semantics(self):
        self.assertEqual(app.LAGGED_SIGNAL_LABEL,"Lagged scaled signal (-1 to 1)")
        explanation = app.LAGGED_SIGNAL_EXPLANATION.lower()
        for phrase in ("historical observations only","lagged by one equity observation",
                       "configured scale","clipped to [-1, 1]"):
            self.assertIn(phrase,explanation)
        self.assertNotIn("standard deviations",app.LAGGED_SIGNAL_LABEL.lower())

    def test_rejects_total_not_100(self):
        with self.assertRaisesRegex(ValueError,"exactly 100%"):
            app.calculate_allocation_dollars(10_000.,{"Fund A":40.,"Fund B":50.})

    def test_raw_sentiment_facets_are_complete_and_unobscured(self):
        sentiment = app.load_artifact(app.REQUIRED_ARTIFACTS["sector_sentiment"])
        selected = ["Comm", "Consumer", "Energy"]
        figure = app._raw_sentiment_figure(sentiment, selected)
        try:
            figure.canvas.draw()
            axes = figure.axes
            self.assertEqual(len(axes), len(selected))
            self.assertEqual([axis.get_title(loc="left") for axis in axes], selected)
            self.assertTrue(axes[0].get_shared_x_axes().joined(axes[0], axes[-1]))

            for upper, lower in zip(axes, axes[1:]):
                self.assertGreater(upper.get_position().y0, lower.get_position().y1)
            self.assertTrue(any(label.get_visible() and label.get_text()
                                for label in axes[-1].get_xticklabels()))
            self.assertEqual(axes[-1].get_xlabel(), "Date")

            self.assertEqual(figure.patches, [])
            self.assertEqual(figure.artists, [])
            for axis, sector in zip(axes, selected):
                expected = sentiment.loc[sentiment["sector"].eq(sector)].sort_values("trading_date")
                data_line = axis.lines[0]
                np.testing.assert_array_equal(data_line.get_xdata(), expected["trading_date"].to_numpy())
                np.testing.assert_array_equal(data_line.get_ydata(), expected["sentiment_score"].to_numpy())
                self.assertEqual(len(axis.lines), 2)
                self.assertFalse(axis.patch.get_visible())
                self.assertEqual(len(axis.patches), 0)
                self.assertEqual(len(axis.artists), 0)
                self.assertEqual(len(axis.images), 0)
                self.assertEqual(len(axis.collections), 0)
                self.assertIsNone(axis.get_legend())
        finally:
            plt.close(figure)

class BoundaryAndStartupTests(unittest.TestCase):
    def test_official_name_drives_browser_and_visible_titles(self):
        self.assertEqual(app.APP_NAME,"AssetPulse")
        source = (ROOT/"streamlit_app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree) if isinstance(node,ast.Call)]
        page_config = next(node for node in calls
                           if isinstance(node.func,ast.Attribute)
                           and node.func.attr == "set_page_config")
        page_title = next(keyword.value for keyword in page_config.keywords
                          if keyword.arg == "page_title")
        visible_title = next(node for node in calls
                             if isinstance(node.func,ast.Attribute)
                             and node.func.attr == "title")
        self.assertIsInstance(page_title,ast.Name)
        self.assertEqual(page_title.id,"APP_NAME")
        self.assertIsInstance(visible_title.args[0],ast.Name)
        self.assertEqual(visible_title.args[0].id,"APP_NAME")

    def test_streamlit_theme_config_is_valid(self):
        with (ROOT/".streamlit"/"config.toml").open("rb") as handle:
            config = tomllib.load(handle)
        self.assertEqual(config["theme"]["base"],"light")
        self.assertEqual(config["theme"]["primaryColor"],app.COLOURS["Combined"])

    def test_source_has_no_pipeline_imports(self):
        source = (ROOT/"streamlit_app.py").read_text(encoding="utf-8").lower()
        forbidden = ("import src.data_access","from src import data_access",
                     "import nltk","from nltk","run_part_b")
        for token in forbidden:
            with self.subTest(token=token):
                self.assertNotIn(token,source)

    def test_apptest_startup(self):
        result = AppTest.from_file(str(ROOT/"streamlit_app.py")).run(timeout=30)
        self.assertEqual(list(result.exception),[])
        self.assertEqual(len(result.tabs),4)
        self.assertEqual(result.title[0].value,app.APP_NAME)
        allocation_table = result.dataframe[4].value
        rendered_dollars = allocation_table["Dollar amount"].tolist()
        self.assertEqual(rendered_dollars,["$33,330.00","$33,330.00","$33,340.00"])
        self.assertFalse(any("{" in value or "}" in value for value in rendered_dollars))
        self.assertIn("N/A",result.dataframe[2].value["Sector"].tolist())

    def test_apptest_blocks_invalid_allocation_total(self):
        result = AppTest.from_file(str(ROOT/"streamlit_app.py")).run(timeout=30)
        result.number_input[1].set_value(30.0)
        result = result.run(timeout=30)
        self.assertEqual(list(result.exception),[])
        self.assertTrue(any("exactly 100%" in item.value for item in result.error))

if __name__ == "__main__":
    unittest.main()
