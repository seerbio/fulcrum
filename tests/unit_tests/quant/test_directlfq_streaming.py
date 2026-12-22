import importlib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

directlfq_mod = importlib.import_module("fulcrum.quant.rollup.directlfq")


class TestDirectLFQStreamingFixes(unittest.TestCase):
    def test_non_empty_track_runs_with_directlfq_and_float32_pivot(self):
        captured = {}
        orig_fn = __import__(
            "directlfq.protein_intensity_estimation",
            fromlist=["calculate_peptide_and_protein_intensities"],
        ).calculate_peptide_and_protein_intensities

        def _spy(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            df = kwargs["peptide_intensity_df"]
            captured["dtypes"] = df.dtypes.to_dict()
            return orig_fn(*args, **kwargs)

        pdf = pd.DataFrame(
            {
                "__entity_id": [1, 1, 1, 1],
                "__feature_id": ["p1", "p1", "p2", "p2"],
                "sample": ["s1", "s2", "s1", "s2"],
                "intensity": [100.0, 200.0, 50.0, 100.0],
            }
        )
        with patch(
            "directlfq.protein_intensity_estimation.calculate_peptide_and_protein_intensities",
            side_effect=_spy,
        ):
            out = directlfq_mod._estimate_directlfq_track(
                pdf,
                sample_column="sample",
                intensity_column="intensity",
                intensity_output_column="protein_intensity",
                directlfq_log_level=40,
                entity_label={"__entity_id": 1},
            )

        self.assertEqual(captured["args"], ())
        self.assertEqual(captured["kwargs"]["num_samples_quadratic"], 10)
        self.assertEqual(captured["kwargs"]["min_nonan"], 1)
        self.assertTrue(
            all(dt == np.float32 for dt in captured["dtypes"].values())
        )
        self.assertEqual(set(out["sample"]), {"s1", "s2"})
        self.assertEqual(out["protein_intensity"].dtype, np.float64)
        vals = out.set_index("sample")["protein_intensity"]
        self.assertAlmostEqual(vals["s2"] / vals["s1"], 2.0, places=5)

    def test_nan_profile_entries_are_dropped_not_zeroed(self):
        pdf = pd.DataFrame(
            {
                "__entity_id": [7, 7],
                "__feature_id": ["p1", "p2"],
                "sample": ["s1", "s2"],
                "intensity": [100.0, 400.0],
            }
        )
        # Return NaN for s2 and verify s2 is omitted instead of emitted as 0.0
        with patch(
            "directlfq.protein_intensity_estimation.calculate_peptide_and_protein_intensities",
            return_value=(np.array([4.0, np.nan], dtype=np.float32), None),
        ):
            out = directlfq_mod._estimate_directlfq_track(
                pdf,
                sample_column="sample",
                intensity_column="intensity",
                intensity_output_column="protein_intensity",
                directlfq_log_level=40,
                entity_label={"__entity_id": 7},
            )

        self.assertEqual(list(out["sample"]), ["s1"])
        self.assertAlmostEqual(float(out["protein_intensity"].iloc[0]), 16.0)

    def test_all_nan_profile_returns_empty_frame(self):
        pdf = pd.DataFrame(
            {
                "__entity_id": [9],
                "__feature_id": ["p1"],
                "sample": ["s1"],
                "intensity": [100.0],
            }
        )
        with patch(
            "directlfq.protein_intensity_estimation.calculate_peptide_and_protein_intensities",
            return_value=(np.array([np.nan], dtype=np.float32), None),
        ):
            out = directlfq_mod._estimate_directlfq_track(
                pdf,
                sample_column="sample",
                intensity_column="intensity",
                intensity_output_column="protein_intensity",
                directlfq_log_level=40,
                entity_label={"__entity_id": 9},
            )

        self.assertTrue(out.empty)
        self.assertEqual(
            list(out.columns), ["__entity_id", "sample", "protein_intensity"]
        )

    def test_duplicate_feature_sample_keeps_first_and_filters_null_sample(
        self,
    ):
        captured = {}

        def _spy(*args, **kwargs):
            captured["wide"] = kwargs["peptide_intensity_df"].copy()
            return (np.array([4.0, 5.0], dtype=np.float32), None)

        pdf = pd.DataFrame(
            {
                "__entity_id": [3, 3, 3, 3],
                "__feature_id": ["p1", "p1", "p1", "p1"],
                "sample": ["s1", "s1", None, "s2"],
                "intensity": [16.0, 999.0, 50.0, 32.0],
            }
        )
        with patch(
            "directlfq.protein_intensity_estimation.calculate_peptide_and_protein_intensities",
            side_effect=_spy,
        ):
            out = directlfq_mod._estimate_directlfq_track(
                pdf,
                sample_column="sample",
                intensity_column="intensity",
                intensity_output_column="protein_intensity",
                directlfq_log_level=40,
                entity_label={"__entity_id": 3},
            )

        wide = captured["wide"]
        self.assertEqual(list(wide.columns), ["s1", "s2"])
        self.assertAlmostEqual(float(wide.loc[(3, "p1"), "s1"]), 4.0)
        self.assertEqual(set(out["sample"]), {"s1", "s2"})

    def test_roll_up_directlfq_deterministic_on_duplicate_rows(self):
        from pyspark.sql import SparkSession
        from wheely.mammoth import PsmIntensityDataset

        spark = (
            SparkSession.builder.master("local[2]")
            .appName("test-directlfq-det")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .getOrCreate()
        )
        try:
            rows = [
                ("P1", "pep1", "s1", 200.0, True),
                ("P1", "pep1", "s1", 100.0, True),
                ("P1", "pep1", "s2", 400.0, True),
                ("P1", "pep2", "s1", 50.0, True),
                ("P1", "pep2", "s2", 100.0, True),
            ]
            results = []
            for parts in (1, 4):
                df = spark.createDataFrame(
                    rows,
                    schema=[
                        "protein",
                        "peptide",
                        "sample",
                        "intensity",
                        "target",
                    ],
                ).repartition(parts)
                ds = PsmIntensityDataset(
                    df,
                    protein_column="protein",
                    protein_delim=";",
                    peptide_column="peptide",
                    sample_column="sample",
                    intensity_column="intensity",
                    intensity_columns=["intensity"],
                    target_column="target",
                    score_columns=[],
                    spectrum_columns=[],
                )
                out = directlfq_mod.roll_up_directlfq(
                    ds,
                    entity_key_columns=["protein"],
                    sample_column="sample",
                    feature_key_columns=["peptide"],
                    intensity_columns={"intensity": "prot_int"},
                ).collect()
                results.append(
                    sorted(
                        (r["protein"], r["sample"], float(r["prot_int"]))
                        for r in out
                    )
                )
            self.assertEqual(results[0], results[1])
        finally:
            spark.stop()


if __name__ == "__main__":
    unittest.main()
