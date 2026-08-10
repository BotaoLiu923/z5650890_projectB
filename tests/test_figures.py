from __future__ import annotations

import inspect
import pathlib
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from matplotlib.text import Annotation

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import generate_figures  # noqa: E402


def png_dimensions(path: pathlib.Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        signature = stream.read(8)
        if signature != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"invalid PNG signature: {path}")
        length = struct.unpack(">I", stream.read(4))[0]
        chunk_type = stream.read(4)
        if length != 13 or chunk_type != b"IHDR":
            raise ValueError(f"missing PNG IHDR: {path}")
        return struct.unpack(">II", stream.read(8))


class FigureGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = generate_figures.load_figure_data(PROJECT_ROOT)
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.temp_root = pathlib.Path(cls.tempdir.name)
        for relative_path in generate_figures.INPUT_PATHS.values():
            source = PROJECT_ROOT / relative_path
            target = cls.temp_root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        cls.outputs = generate_figures.generate_all_figures(cls.temp_root)

    @classmethod
    def tearDownClass(cls):
        cls.tempdir.cleanup()

    def test_all_seven_filenames_are_generated(self):
        self.assertEqual(tuple(path.name for path in self.outputs), generate_figures.OUTPUT_FILENAMES)
        self.assertEqual(len(self.outputs), 7)
        for path in self.outputs:
            self.assertTrue(path.is_file(), path)
            self.assertGreater(path.stat().st_size, 0, path)

    def test_png_signature_and_minimum_dimensions(self):
        for path in self.outputs:
            with self.subTest(path=path.name):
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                width, height = png_dimensions(path)
                self.assertGreaterEqual(width, 1600)
                self.assertGreaterEqual(height, 900)

    def test_generation_reads_only_named_precomputed_csvs(self):
        original = pd.read_csv
        calls: list[pathlib.Path] = []

        def recording_read_csv(path, *args, **kwargs):
            calls.append(pathlib.Path(path).resolve())
            return original(path, *args, **kwargs)

        with mock.patch.object(generate_figures.pd, "read_csv", side_effect=recording_read_csv):
            generate_figures.load_figure_data(PROJECT_ROOT)
        expected = [(PROJECT_ROOT / path).resolve() for path in generate_figures.INPUT_PATHS.values()]
        self.assertEqual(calls, expected)
        self.assertTrue(all(path.suffix == ".csv" for path in calls))

    def test_exactly_14_funds_and_ten_sectors_are_validated(self):
        diagnostics = generate_figures.validate_figure_data(self.frames)
        self.assertEqual(diagnostics, {"fund_count": 14, "sector_count": 10})
        broken = {name: frame.copy() for name, frame in self.frames.items()}
        sector = broken["sector_sentiment_index"]["sector"].iloc[0]
        broken["sector_sentiment_index"] = broken["sector_sentiment_index"].loc[
            broken["sector_sentiment_index"]["sector"].ne(sector)
        ]
        with self.assertRaisesRegex(ValueError, "exactly ten sectors"):
            generate_figures.validate_figure_data(broken)

    def test_duplicate_keys_and_missing_columns_raise_clear_errors(self):
        duplicate = {name: frame.copy() for name, frame in self.frames.items()}
        duplicate["performance_metrics"] = pd.concat([
            duplicate["performance_metrics"], duplicate["performance_metrics"].iloc[[0]]
        ], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate fund metric keys"):
            generate_figures.validate_figure_data(duplicate)

        missing = {name: frame.copy() for name, frame in self.frames.items()}
        missing["fund_returns"] = missing["fund_returns"].drop(columns="drawdown")
        with self.assertRaisesRegex(ValueError, "fund_returns is missing required columns.*drawdown"):
            generate_figures.validate_figure_data(missing)

    def test_crypto_sleeve_is_sum_of_observed_crypto_target_weights(self):
        weights = self.frames["fund_weights"]
        actual = generate_figures.derive_crypto_sleeve(weights).sort_values(
            ["rebalance_date", "fund", "method"]
        ).reset_index(drop=True)
        expected = (
            weights.loc[
                weights["asset_family"].eq("Combined")
                & weights["method"].isin(generate_figures.BASELINE_METHODS)
                & weights["asset_type"].eq("Crypto")
            ].groupby(["rebalance_date", "fund", "method"], as_index=False)["weight"]
            .sum().rename(columns={"weight": "crypto_sleeve_weight"})
            .sort_values(["rebalance_date", "fund", "method"]).reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(actual, expected)

    def test_25_percent_cap_is_reference_not_an_observation(self):
        sleeve = generate_figures.derive_crypto_sleeve(self.frames["fund_weights"])
        source_groups = self.frames["fund_weights"].loc[
            self.frames["fund_weights"]["asset_family"].eq("Combined")
            & self.frames["fund_weights"]["method"].isin(generate_figures.BASELINE_METHODS)
            & self.frames["fund_weights"]["asset_type"].eq("Crypto")
        ].groupby(["rebalance_date", "fund", "method"]).ngroups
        self.assertEqual(len(sleeve), source_groups)
        self.assertNotIn("reference_cap", sleeve.columns)
        self.assertNotIn("25% permitted sleeve cap", set(sleeve["fund"]))

    def test_fusion_comparisons_use_identical_dates(self):
        pairs = generate_figures.fusion_date_pairs(self.frames)
        returns = self.frames["fund_returns"]
        for family, pair in pairs.items():
            comparison = self.frames["fusion_comparison"].loc[
                self.frames["fusion_comparison"]["asset_family"].eq(family)
                & self.frames["fusion_comparison"]["comparison_type"].eq("baseline")
            ].iloc[0]
            base_dates = returns.loc[returns["fund"].eq(comparison["baseline_fund"]), "date"].sort_values().reset_index(drop=True)
            enhanced_dates = returns.loc[returns["fund"].eq(comparison["enhanced_fund"]), "date"].sort_values().reset_index(drop=True)
            pd.testing.assert_series_equal(base_dates, enhanced_dates)
            self.assertEqual(len(pair), len(base_dates))

    def test_risk_return_coordinates_exactly_match_metrics(self):
        metrics = self.frames["performance_metrics"].sort_values("fund").reset_index(drop=True)
        coordinates = generate_figures.risk_return_coordinates(metrics).sort_values("fund").reset_index(drop=True)
        np.testing.assert_array_equal(coordinates["volatility_pct"], metrics["annualised_volatility"] * 100.0)
        np.testing.assert_array_equal(coordinates["return_pct"], metrics["annualised_return"] * 100.0)

    def test_all_funds_are_partitioned_once_into_correct_family_panels(self):
        panels = generate_figures.risk_return_panel_data(self.frames["performance_metrics"])
        self.assertEqual(list(panels), ["Equity", "Crypto", "Combined"])
        self.assertEqual({family: len(panel) for family, panel in panels.items()}, {
            "Equity": 5, "Crypto": 4, "Combined": 5,
        })
        combined = pd.concat(panels.values(), ignore_index=True)
        self.assertEqual(len(combined), 14)
        self.assertFalse(combined["fund"].duplicated().any())
        self.assertEqual(set(combined["fund"]), set(self.frames["performance_metrics"]["fund"]))
        for family, panel in panels.items():
            self.assertTrue(panel["asset_family"].eq(family).all())
        self.assertEqual(set(panels["Crypto"]["method"]), set(generate_figures.BASELINE_METHODS))
        for family in ("Equity", "Combined"):
            self.assertEqual(
                set(panels[family]["method"]),
                {*generate_figures.BASELINE_METHODS, "minimum_variance_sentiment"},
            )

    def test_exactly_two_sentiment_comparison_pairs_are_derived(self):
        pairs = generate_figures.sentiment_comparison_pairs(self.frames["performance_metrics"])
        self.assertEqual(pairs["asset_family"].tolist(), ["Equity", "Combined"])
        self.assertEqual(len(pairs), 2)
        self.assertTrue(pairs["method_baseline"].eq("minimum_variance").all())
        self.assertTrue(pairs["method_enhanced"].eq("minimum_variance_sentiment").all())
        self.assertEqual(
            set(pairs["fund_baseline"]),
            {"Equity Minimum Variance", "Combined Minimum Variance"},
        )
        self.assertEqual(
            set(pairs["fund_enhanced"]),
            {
                "Equity Minimum Variance + Sentiment",
                "Combined Minimum Variance + Sentiment",
            },
        )

    def test_sentiment_pair_coordinates_exactly_match_metrics(self):
        metrics = self.frames["performance_metrics"].set_index("fund")
        pairs = generate_figures.sentiment_comparison_pairs(self.frames["performance_metrics"])
        for pair in pairs.itertuples(index=False):
            for stage in ("baseline", "enhanced"):
                source = metrics.loc[getattr(pair, f"fund_{stage}")]
                self.assertEqual(getattr(pair, f"volatility_pct_{stage}"), source["annualised_volatility"] * 100.0)
                self.assertEqual(getattr(pair, f"return_pct_{stage}"), source["annualised_return"] * 100.0)
                self.assertEqual(getattr(pair, f"drawdown_magnitude_{stage}"), abs(source["maximum_drawdown"]))
                self.assertEqual(getattr(pair, f"sharpe_ratio_{stage}"), source["sharpe_ratio"])

    def test_reported_sharpe_values_and_ranking_are_unchanged(self):
        metrics = self.frames["performance_metrics"]
        ranked = generate_figures.sharpe_ranking(metrics)
        expected = metrics.sort_values("sharpe_ratio", ascending=True, kind="mergesort").reset_index(drop=True)
        self.assertEqual(ranked["fund"].tolist(), expected["fund"].tolist())
        np.testing.assert_array_equal(ranked["sharpe_ratio"], expected["sharpe_ratio"])

    def test_sharpe_label_uses_arithmetic_mean_definition(self):
        self.assertEqual(
            generate_figures.SHARPE_AXIS_LABEL,
            "Sharpe ratio (annualised arithmetic mean / annualised volatility; rf = 0%)",
        )
        module_source = pathlib.Path(generate_figures.__file__).read_text(encoding="utf-8")
        self.assertNotIn("Sharpe ratio (annualised return / annualised volatility)", module_source)

    def test_risk_return_map_does_not_present_cagr_rays_as_sharpe(self):
        source = inspect.getsource(generate_figures.plot_risk_return_map)
        self.assertNotIn("Sharpe 0.5", source)
        self.assertNotIn("Sharpe 1.0", source)
        self.assertNotIn("sharpe * x", source)
        self.assertNotIn("Sharpe rays", generate_figures.RISK_RETURN_SOURCE_NOTE)
        self.assertIn("365-observation annualisation", generate_figures.RISK_RETURN_SOURCE_NOTE)

    def test_three_panel_map_has_equal_markers_and_exactly_two_sentiment_arrows(self):
        captured = []
        original_save = generate_figures._save
        try:
            generate_figures._save = lambda fig, path: captured.append(fig)
            generate_figures._set_style()
            generate_figures.plot_risk_return_map(self.frames, pathlib.Path("unused.png"))
        finally:
            generate_figures._save = original_save
        self.assertEqual(len(captured), 1)
        fig = captured[0]
        try:
            self.assertEqual([ax.get_title() for ax in fig.axes], ["Equity", "Crypto", "Combined"])
            point_collections = [collection for ax in fig.axes for collection in ax.collections]
            self.assertEqual(len(point_collections), 14)
            for collection in point_collections:
                np.testing.assert_array_equal(collection.get_sizes(), [generate_figures.RISK_RETURN_MARKER_SIZE])
            arrow_panels = []
            point_label_count = 0
            for ax in fig.axes:
                annotations = [item for item in ax.texts if isinstance(item, Annotation)]
                point_label_count += sum(bool(item.get_text()) for item in annotations)
                arrow_panels.extend(ax.get_title() for item in annotations if not item.get_text() and item.arrow_patch is not None)
            self.assertEqual(point_label_count, 14)
            self.assertEqual(arrow_panels, ["Equity", "Combined"])
        finally:
            generate_figures.plt.close(fig)

    def test_old_risk_map_guide_bubbles_and_detail_panel_are_absent(self):
        source = inspect.getsource(generate_figures.plot_risk_return_map)
        self.assertNotIn("drawdown_magnitude", source)
        self.assertNotIn("Encoding guide", source)
        self.assertNotIn("Maximum drawdown magnitude", source)
        self.assertNotIn("detail_ax", source)
        self.assertNotIn("add_gridspec", source)
        self.assertNotIn("Bubble area", generate_figures.RISK_RETURN_SOURCE_NOTE)

    def test_rerun_has_deterministic_filenames_and_valid_outputs(self):
        rerun = generate_figures.generate_all_figures(self.temp_root)
        self.assertEqual(tuple(path.name for path in rerun), generate_figures.OUTPUT_FILENAMES)
        self.assertEqual(rerun, self.outputs)
        for path in rerun:
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
