import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)
from wheely.mammoth import ConfidenceDataset
from wheely.mammoth.spectra import SpectraDatasetBase

from fulcrum.output.library.write import write_library
from fulcrum.workflow import mbr as mbr_mod


class _DummySpectraConfidence(ConfidenceDataset, SpectraDatasetBase):
    def __init__(
        self,
        data,
        peptide_column,
        charge_column,
        mz_column,
        rt_column,
        target_column,
        qvalue_column,
        peaklist_column,
        spectrum_columns,
        score_columns,
    ):
        ConfidenceDataset.__init__(
            self,
            data,
            peptide_column=peptide_column,
            target_column=target_column,
            qvalue_column=qvalue_column,
            spectrum_columns=spectrum_columns,
            score_columns=score_columns,
        )
        SpectraDatasetBase.__init__(
            self,
            data,
            spectrum_columns=spectrum_columns,
            charge_column=charge_column,
            mz_column=mz_column,
            rt_column=rt_column,
            peaklist_column=peaklist_column,
        )

    def with_data(self, data, **kwargs):
        params = dict(
            peptide_column=self.peptide_column,
            charge_column=self.charge_column,
            mz_column=self.mz_column,
            rt_column=self.rt_column,
            target_column=self.target_column,
            qvalue_column=self.qvalue_column,
            peaklist_column=self.peaklist_column,
            spectrum_columns=self.spectrum_columns,
            score_columns=self.score_columns,
        )
        params.update(kwargs)
        return _DummySpectraConfidence(data, **params)


class TestFulcrum99Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[2]")
            .appName("test-fulcrum-99")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .getOrCreate()
        )
        logging.getLogger("py4j").setLevel(logging.WARN)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def _make_dataset(self, rows):
        schema = StructType(
            [
                StructField("peptide", StringType(), True),
                StructField("charge", IntegerType(), True),
                StructField("mz", DoubleType(), True),
                StructField("rt", DoubleType(), True),
                StructField("target", BooleanType(), True),
                StructField("qval", DoubleType(), True),
                StructField("spec", StringType(), True),
                StructField("peaks", ArrayType(ArrayType(DoubleType())), True),
            ]
        )
        df = self.spark.createDataFrame(rows, schema=schema)
        return _DummySpectraConfidence(
            df,
            peptide_column="peptide",
            charge_column="charge",
            mz_column="mz",
            rt_column="rt",
            target_column="target",
            qvalue_column="qval",
            peaklist_column="peaks",
            spectrum_columns=["spec"],
            score_columns=[],
        )

    def test_empty_filtered_psms_at_info_level_does_not_fail_filter_guard(
        self,
    ):
        ds = self._make_dataset(
            [("PEPTIDEK", 2, 500.0, 10.0, True, 0.5, "s1", [[100.0, 1.0]])]
        )
        logger = logging.getLogger("fulcrum.output.library.write")
        prev_level = logger.level
        logger.setLevel(logging.INFO)
        try:
            # Passes the initial INFO n_filt >= 0 check; fails only downstream at n_rows > 0
            # (instead of failing on assert not psms.data.isEmpty() at line 194).
            with patch(
                "fulcrum.output.library.write.filter_psms",
                wraps=__import__(
                    "fulcrum.output.util", fromlist=["filter_psms"]
                ).filter_psms,
            ), self.assertRaises(AssertionError) as ctx:
                with self.assertLogs(
                    "fulcrum.output.library.write", level="INFO"
                ) as cm:
                    write_library(ds, qval_thresh=0.01)
            self.assertTrue(
                any("Building library from 0 PSMs" in m for m in cm.output)
            )
            self.assertNotIn("psms.data.isEmpty", str(ctx.exception))
        finally:
            logger.setLevel(prev_level)

    def test_io_error_propagates_without_pandas_fallback(self):
        ds = self._make_dataset(
            [("PEPTIDEK", 2, 500.0, 10.0, True, 0.001, "s1", [[100.0, 1.0]])]
        )
        with tempfile.TemporaryDirectory() as td:
            out_path = str(Path(td) / "lib.tsv")
            with patch(
                "fulcrum.output.library.write._fsspec.open",
                side_effect=PermissionError("no write access"),
            ), patch(
                "pyspark.sql.DataFrame.toPandas",
                side_effect=AssertionError(
                    "toPandas fallback must not run on I/O error"
                ),
            ):
                with self.assertRaises(PermissionError):
                    write_library(
                        ConfidenceDataset(
                            ds.data.drop("charge", "mz", "rt", "peaks"),
                            peptide_column="peptide",
                            target_column="target",
                            qvalue_column="qval",
                            spectrum_columns=["spec"],
                            score_columns=[],
                        ),
                        spectra_backend=lambda _p, **_: ds,
                        location=out_path,
                        qval_thresh=0.01,
                    )

    def test_maybe_broadcast_lookup_respects_unit_suffixed_threshold(self):
        df = self.spark.createDataFrame(
            [("PEPTIDEK", 2, 0.01)], schema=["peptide", "charge", "qval"]
        ).cache()
        df.count()
        prev = self.spark.conf.get("spark.sql.autoBroadcastJoinThreshold")
        try:
            # Fitting unit-suffixed threshold -> broadcast hint applied
            self.spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "10MB")
            hinted = mbr_mod._maybe_broadcast_lookup(df)
            self.assertIn(
                "ResolvedHint",
                hinted._jdf.queryExecution().logical().toString(),
            )

            # Disabled threshold (-1) -> no broadcast hint
            self.spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
            disabled = mbr_mod._maybe_broadcast_lookup(df)
            self.assertNotIn(
                "ResolvedHint",
                disabled._jdf.queryExecution().logical().toString(),
            )

            # Oversized (tiny 1b threshold) -> no broadcast hint
            self.spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "1b")
            oversized = mbr_mod._maybe_broadcast_lookup(df)
            self.assertNotIn(
                "ResolvedHint",
                oversized._jdf.queryExecution().logical().toString(),
            )
        finally:
            self.spark.conf.set("spark.sql.autoBroadcastJoinThreshold", prev)
            df.unpersist()

    def test_mode_kwarg_not_forwarded_to_spectra_backend(self):
        ds = self._make_dataset(
            [("PEPTIDEK", 2, 500.0, 10.0, True, 0.001, "s1", [[100.0, 1.0]])]
        )
        seen_kwargs = {}

        def _backend(_p, **kw):
            seen_kwargs.update(kw)
            return ds

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "lib.parquet"
            write_library(
                ConfidenceDataset(
                    ds.data.drop("charge", "mz", "rt", "peaks"),
                    peptide_column="peptide",
                    target_column="target",
                    qvalue_column="qval",
                    spectrum_columns=["spec"],
                    score_columns=[],
                ),
                spectra_backend=_backend,
                location=str(out_path),
                qval_thresh=0.01,
                mode="overwrite",
            )
            self.assertTrue(out_path.is_dir())
        self.assertNotIn("mode", seen_kwargs)

    def test_parquet_output_mode_writes_directory_and_is_documented(self):
        ds = self._make_dataset(
            [("PEPTIDEK", 2, 500.0, 10.0, True, 0.001, "s1", [[100.0, 1.0]])]
        )
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "lib.parquet"
            write_library(
                ConfidenceDataset(
                    ds.data.drop("charge", "mz", "rt", "peaks"),
                    peptide_column="peptide",
                    target_column="target",
                    qvalue_column="qval",
                    spectrum_columns=["spec"],
                    score_columns=[],
                ),
                spectra_backend=lambda _p, **_: ds,
                location=str(out_path),
                qval_thresh=0.01,
            )
            self.assertTrue(out_path.is_dir())
        self.assertIn(".parquet", write_library.__doc__)


if __name__ == "__main__":
    unittest.main()
