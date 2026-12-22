import logging
import unittest

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)
from wheely.mammoth import PsmIntensityDataset

from fulcrum.quant.normalization.median import (
    MedianDenseNormalizer,
    MedianNormalizer,
)


class TestMedianNormalizationFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[2]")
            .appName("test-median-norm-fixes")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .getOrCreate()
        )
        logging.getLogger("py4j").setLevel(logging.WARN)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def _make_dataset(self, rows, extra_cols=False):
        fields = [
            StructField("sample", StringType(), True),
            StructField("peptide", StringType(), True),
            StructField("charge", IntegerType(), True),
            StructField("target", BooleanType(), True),
            StructField("intensity", DoubleType(), True),
        ]
        if extra_cols:
            fields.extend(
                [
                    StructField("__norm_sample", StringType(), True),
                    StructField("__norm_int", DoubleType(), True),
                    StructField("__norm_scale", DoubleType(), True),
                ]
            )
        df = self.spark.createDataFrame(rows, schema=StructType(fields))
        return PsmIntensityDataset(
            df,
            sample_column="sample",
            peptide_column="peptide",
            charge_column="charge",
            target_column="target",
            intensity_column="intensity",
            intensity_columns=["intensity"],
            score_columns=[],
            spectrum_columns=[],
        )

    def test_median_normalizer_collision_null_sample_and_bit_exact_order(self):
        # Use values (1.0, 3.0, 10.0) where (i / s_med) * g_med can differ by 1 ulp
        rows = [
            ("s1", "A", 2, True, 1.0, "keep_s", 99.0, 7.0),
            ("s1", "B", 2, True, 3.0, "keep_s", 99.0, 7.0),
            ("s2", "A", 2, True, 3.0, "keep_s", 99.0, 7.0),
            ("s2", "B", 2, True, 3.0, "keep_s", 99.0, 7.0),
            (None, "A", 2, True, 10.0, "keep_s", 99.0, 7.0),
            (None, "B", 2, True, 10.0, "keep_s", 99.0, 7.0),
        ]
        ds = self._make_dataset(rows, extra_cols=True)
        norm = MedianNormalizer()
        res = norm(ds, global_scaling_relative_error=0.0)
        ref_col = norm.get_normalized_column(
            ds, global_scaling_relative_error=0.0
        )
        ref_df = ds.data.withColumn("ref", ref_col)

        self.assertIn("__norm_sample", res.data.columns)
        self.assertIn("__norm_int", res.data.columns)
        self.assertIn("__norm_scale", res.data.columns)
        self.assertIn(
            "ResolvedHint",
            res.data._jdf.queryExecution().logical().toString(),
        )

        actual = [
            (r["sample"], r["peptide"], r[res.intensity_column])
            for r in res.data.collect()
        ]
        expected = [
            (r["sample"], r["peptide"], r["ref"]) for r in ref_df.collect()
        ]
        actual.sort(key=lambda x: ("" if x[0] is None else x[0], x[1]))
        expected.sort(key=lambda x: ("" if x[0] is None else x[0], x[1]))

        for (sa, pa, va), (se, pe, ve) in zip(actual, expected):
            self.assertEqual((sa, pa), (se, pe))
            self.assertIsNotNone(va)
            self.assertEqual(
                float(va),
                float(ve),
                f"Expected bit-exact match for ({sa}, {pa}): {va!r} != {ve!r}",
            )

    def test_mediandense_normalizer_collision_and_null_keys(self):
        rows = [
            ("s1", "A", 2, True, 1.0, "k1", 1.0, 2.0),
            ("s2", "A", 2, True, 3.0, "k2", 1.0, 2.0),
            ("s1", None, 2, True, 10.0, "k3", 1.0, 2.0),
            ("s2", None, 2, True, 20.0, "k4", 1.0, 2.0),
            ("s1", "C", None, True, 7.0, "k5", 1.0, 2.0),
            ("s2", "C", None, True, 14.0, "k6", 1.0, 2.0),
            (None, "A", 2, True, 5.0, "k7", 1.0, 2.0),
            (None, None, 2, True, 15.0, "k8", 1.0, 2.0),
        ]
        ds = self._make_dataset(rows, extra_cols=True)
        norm = MedianDenseNormalizer()
        res = norm(ds, density_thresh=0.5, global_scaling_relative_error=0.0)
        ref_col = norm.get_normalized_column(
            ds, density_thresh=0.5, global_scaling_relative_error=0.0
        )
        ref_df = ds.data.withColumn("ref", ref_col)

        self.assertIn("__norm_sample", res.data.columns)
        self.assertIn("__norm_scale", res.data.columns)

        actual = [
            (r["sample"], r["peptide"], r["charge"], r[res.intensity_column])
            for r in res.data.collect()
        ]
        expected = [
            (r["sample"], r["peptide"], r["charge"], r["ref"])
            for r in ref_df.collect()
        ]
        key_fn = lambda x: (
            "" if x[0] is None else x[0],
            "" if x[1] is None else x[1],
            -1 if x[2] is None else x[2],
        )
        actual.sort(key=key_fn)
        expected.sort(key=key_fn)

        for (sa, pa, ca, va), (se, pe, ce, ve) in zip(actual, expected):
            self.assertEqual((sa, pa, ca), (se, pe, ce))
            self.assertIsNotNone(va)
            self.assertEqual(float(va), float(ve))


if __name__ == "__main__":
    unittest.main()
