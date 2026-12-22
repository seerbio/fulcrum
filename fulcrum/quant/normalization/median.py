"""
Implementations of median normalization.
"""

from pyspark.sql import (
    Column as _Column,
    functions as _fns,
    Window as _Window,
)

from wheely.mammoth import PsmIntensityDataset as _PsmIntensityDataset

from .base import BasicNormalizer
from .util import get_filtered_intensities as _get_filtered_intensities

__all__ = [
    "run_median_normalization",
    "run_mediandense_normalization",
    "run_median_approx_normalization",
    "run_mediandense_approx_normalization",
    "MedianNormalizer",
    "MedianDenseNormalizer",
    "MedianApproxNormalizer",
    "MedianDenseApproxNormalizer",
]


def _make_temp_col_names(existing_columns, count: int, prefix: str = "__norm_tmp_") -> list[str]:
    used = set(existing_columns)
    names: list[str] = []
    idx = 0
    while len(names) < count:
        cand = f"{prefix}{idx}"
        idx += 1
        if cand not in used:
            used.add(cand)
            names.append(cand)
    return names


class MedianNormalizer(BasicNormalizer):
    """
    Computes median normalization
    """

    def __init__(self):
        self.__name__ = "median"

    def __call__(
        self,
        dataset: _PsmIntensityDataset,
        *_,
        qval_thresh=None,
        include_decoys=False,
        global_scaling_relative_error: float = 0.001,
        **kwargs,
    ) -> _PsmIntensityDataset:
        if _:
            raise TypeError("Unsupported: additional positional arguments!")

        norm_col_name = (
            dataset.intensity_column + "_normalized_" + self.__name__
        )

        intensities = _get_filtered_intensities(
            dataset,
            qval_thresh=qval_thresh if qval_thresh is not None else 1.0,
            include_decoys=include_decoys,
        )

        sample_col, int_col, med_col = _make_temp_col_names(
            dataset.data.columns, 3
        )

        narrow = dataset.data.select(
            dataset.samples.alias(sample_col),
            intensities.alias(int_col),
        ).filter(_fns.col(int_col).isNotNull())

        global_median = narrow.approxQuantile(
            int_col, [0.5], relativeError=global_scaling_relative_error
        )[0]

        sample_meds_pdf = (
            narrow.groupBy(sample_col)
            .agg(
                self.get_median_column(_fns.col(int_col), **kwargs)
                .cast("double")
                .alias(med_col)
            )
            .toPandas()
        )
        sample_type = dataset.data.schema[
            dataset.sample_column
        ].dataType.simpleString()
        sample_meds = dataset.data.sparkSession.createDataFrame(
            sample_meds_pdf,
            schema=f"`{sample_col}` {sample_type}, `{med_col}` double",
            verifySchema=False,
        )

        normalized_df = (
            dataset.data.join(
                _fns.broadcast(sample_meds),
                dataset.samples.eqNullSafe(_fns.col(sample_col)),
                how="leftouter",
            )
            .withColumn(
                norm_col_name,
                dataset.intensities
                / _fns.col(med_col)
                * _fns.lit(global_median),
            )
            .drop(sample_col, med_col)
        )

        return dataset.with_data(
            normalized_df,
            intensity_column=norm_col_name,
            intensity_columns=[norm_col_name, *dataset.intensity_columns],
        )

    def get_normalized_column(
        self,
        dataset: _PsmIntensityDataset,
        *_,
        qval_thresh=None,
        include_decoys=False,
        global_scaling_relative_error: float = 0.001,
        **kwargs,
    ) -> _Column:
        """
        Return a :py:class:`~pyspark.sql.Column` that computes median normalization.

        Parameters
        ----------
        dataset : PsmIntensityDataset
            The dataset to normalize.
        qval_thresh : float, optional
            If specified, the median will be computed from only PSMs with *q*-values less than or equal to this value.
        include_decoys : bool, optional
            If ``False`` (default), the median will be computed from only target PSMs.
        global_scaling_relative_error : float, optional
            The relative error allowed when estimating the global scaling factor applied to normalized intensities.
            Passed to :py:func:`pyspark.sql.DataFrame.approxQuantile`.
            Default: 0.001
        kwargs : dict
            Additional keyword arguments. Passed to :py:func:`get_median_column`.
        """
        if _:
            raise TypeError("Unsupported: additional positional arguments!")

        intensities = _get_filtered_intensities(
            dataset,
            qval_thresh=qval_thresh if qval_thresh is not None else 1.0,
            include_decoys=include_decoys,
        )

        # After scaling intensities to the median, we will scale them globally to maintain the same
        # overall magnitude of the intensities. The exact value used for global scaling is unimportant,
        # so we use an efficient estimate of the overall median, with accuracy controlled by the
        # `global_scaling_relative_error` parameter.
        global_median = dataset.data.select(
            intensities.alias("intensity")
        ).approxQuantile(
            "intensity", [0.5], relativeError=global_scaling_relative_error
        )[
            0
        ]

        return (
            dataset.intensities
            / self.get_median_column(intensities, **kwargs).over(
                _Window.partitionBy(dataset.samples)
            )
            * _fns.lit(global_median)
        )

    def get_median_column(self, intensity_col: _Column) -> _Column:
        """
        Return a :py:class:`~pyspark.sql.Column` that computes the median of the given intensity column.

        This method is called by `get_normalized_column`, and the result's `over()` method is used to construct
        an appropriate window function for median normalization. To change the median computation, override this
        method in a subclass.
        """
        return _fns.median(intensity_col)


def run_median_normalization(
    dataset: _PsmIntensityDataset,
    *args,
    **kwargs,
) -> _PsmIntensityDataset:
    """
    Apply median normalization to a :py:class:`~wheely.mammoth.PsmIntensityDataset`.

    This function normalizes intensities in the dataset by dividing each intensity by the median intensity for its sample, then scales all normalized intensities by a global median to preserve the overall intensity magnitude.

    Parameters
    ----------
    dataset : PsmIntensityDataset
        The dataset to normalize.
    qval_thresh : float, optional
        If specified, the median is computed from only PSMs with *q*-values less than or equal to this value.
    include_decoys : bool, optional
        If ``False`` (default), the median is computed from only target PSMs.
    global_scaling_relative_error : float, optional
        The relative error allowed when estimating the global scaling factor applied to normalized intensities.
        Passed to :py:func:`pyspark.sql.DataFrame.approxQuantile`. Default: 0.001

    Returns
    -------
    PsmIntensityDataset
        A new dataset with normalized intensities.
    """
    return MedianNormalizer()(dataset, *args, **kwargs)


class MedianApproxNormalizer(MedianNormalizer):
    """
    Computes median normalization using an approximate median.
    """

    def __init__(self):
        super().__init__()
        self.__name__ = "median_approx"

    def get_median_column(
        self, intensity_col: _Column, median_approx_relative_error=0.0001
    ) -> _Column:
        """
        Return a :py:class:`~pyspark.sql.Column` that computes the approximate median of the given intensity column.

        Parameters
        ----------
        intensity_col : pyspark.sql.Column
            The column containing the intensities for which to compute the median.
        median_approx_relative_error : float, optional
            The relative error allowed when estimating the median. Default: 0.0001
        """
        return _fns.percentile_approx(
            intensity_col,
            0.5,
            accuracy=int(1.0 / median_approx_relative_error),
        )


def run_median_approx_normalization(
    dataset: _PsmIntensityDataset,
    *args,
    **kwargs,
) -> _PsmIntensityDataset:
    """
    Apply median normalization to a :py:class:`~wheely.mammoth.PsmIntensityDataset`.

    This function normalizes intensities in the dataset by dividing each intensity by the median intensity for its sample,
    then scales all normalized intensities by a global median to preserve the overall intensity magnitude.

    When computing per-sample medians, this function uses an approximate median to improve performance. The accuracy
    of this approximation can be controlled with the `median_approx_relative_error` parameter. Larger values will improve
    performance at the cost of accuracy.

    Parameters
    ----------
    dataset : PsmIntensityDataset
        The dataset to normalize.
    qval_thresh : float, optional
        If specified, the median is computed from only PSMs with *q*-values less than or equal to this value.
    include_decoys : bool, optional
        If ``False`` (default), the median is computed from only target PSMs.
    global_scaling_relative_error : float, optional
        The relative error allowed when estimating the global scaling factor applied to normalized intensities.
        Passed to :py:func:`pyspark.sql.DataFrame.approxQuantile`. Default: 0.001
    median_approx_relative_error : float, optional
        The relative error allowed when estimating the median. Default: 0.0001

    Returns
    -------
    PsmIntensityDataset
        A new dataset with normalized intensities.
    """
    return MedianApproxNormalizer()(dataset, *args, **kwargs)


class MedianDenseNormalizer(MedianNormalizer):
    """
    Computes median normalization
    """

    def __init__(self):
        super().__init__()
        self.__name__ = "mediandense"

    def __call__(
        self,
        dataset: _PsmIntensityDataset,
        *_,
        qval_thresh=None,
        include_decoys=False,
        density_thresh: float = 0.8,
        global_scaling_relative_error: float = 0.001,
        **kwargs,
    ) -> _PsmIntensityDataset:
        if _:
            raise TypeError("Unsupported: additional positional arguments!")

        if getattr(dataset, "charge_column", None) is None:
            raise TypeError("MedianDenseNormalizer requires a charge_column!")

        norm_col_name = (
            dataset.intensity_column + "_normalized_" + self.__name__
        )

        intensities = _get_filtered_intensities(
            dataset,
            qval_thresh=qval_thresh if qval_thresh is not None else 1.0,
            include_decoys=include_decoys,
        )

        sample_col, pep_col, chg_col, int_col, cnt_col, med_col, r_pep_col, r_chg_col = _make_temp_col_names(
            dataset.data.columns, 8
        )

        narrow = dataset.data.select(
            dataset.samples.alias(sample_col),
            dataset.peptides.alias(pep_col),
            dataset.charges.alias(chg_col),
            intensities.alias(int_col),
        )

        n_samples = narrow.select(_fns.countDistinct(sample_col)).collect()[0][0]

        dense_precs = (
            narrow.groupBy(pep_col, chg_col)
            .agg(_fns.count(sample_col).alias(cnt_col))
            .filter(_fns.col(cnt_col) >= density_thresh * n_samples)
            .select(
                _fns.col(pep_col).alias(r_pep_col),
                _fns.col(chg_col).alias(r_chg_col),
            )
        )

        dense_cond = _fns.col(pep_col).eqNullSafe(
            _fns.col(r_pep_col)
        ) & _fns.col(chg_col).eqNullSafe(_fns.col(r_chg_col))

        dense_ints = (
            narrow.filter(_fns.col(int_col).isNotNull())
            .join(
                _fns.broadcast(dense_precs),
                on=dense_cond,
                how="inner",
            )
            .drop(r_pep_col, r_chg_col)
        )

        global_median = dense_ints.approxQuantile(
            int_col, [0.5], relativeError=global_scaling_relative_error
        )[0]

        sample_meds_pdf = (
            dense_ints.groupBy(sample_col)
            .agg(
                self.get_median_column(_fns.col(int_col), **kwargs)
                .cast("double")
                .alias(med_col)
            )
            .toPandas()
        )
        sample_type = dataset.data.schema[dataset.sample_column].dataType.simpleString()
        sample_meds = dataset.data.sparkSession.createDataFrame(
            sample_meds_pdf,
            schema=f"`{sample_col}` {sample_type}, `{med_col}` double",
            verifySchema=False,
        )

        normalized_df = (
            dataset.data.join(
                _fns.broadcast(sample_meds),
                dataset.samples.eqNullSafe(_fns.col(sample_col)),
                how="leftouter",
            )
            .withColumn(
                norm_col_name,
                dataset.intensities
                / _fns.col(med_col)
                * _fns.lit(global_median),
            )
            .drop(sample_col, med_col)
        )

        return dataset.with_data(
            normalized_df,
            intensity_column=norm_col_name,
            intensity_columns=[norm_col_name, *dataset.intensity_columns],
        )

    def get_normalized_column(
        self,
        dataset: _PsmIntensityDataset,
        *_,
        qval_thresh=None,
        include_decoys=False,
        density_thresh: float = 0.8,
        global_scaling_relative_error: float = 0.001,
        **kwargs,
    ) -> _Column:
        """
        Return a :py:class:`~pyspark.sql.Column` that computes median normalization using only precursors with a density
        above a threshold, as computed by the number of samples with detections.

        Parameters
        ----------
        dataset : PsmIntensityDataset
            The dataset to normalize.
        qval_thresh : float, optional
            If specified, the median will be computed from only PSMs with *q*-values less than or equal to this value.
        include_decoys : bool, optional
            If ``False`` (default), the median will be computed from only target PSMs.
        density_thresh : float, optional
            The density level required for precursors to be used for normalization. Default: 0.8
        global_scaling_relative_error : float, optional
            The relative error allowed when estimating the global scaling factor applied to normalized intensities.
            Passed to :py:func:`pyspark.sql.DataFrame.approxQuantile`.
            Default: 0.001
        kwargs : dict
            Additional keyword arguments. Passed to :py:func:`get_median_column`.
        """
        if _:
            raise TypeError("Unsupported: additional positional arguments!")

        if getattr(dataset, "charge_column", None) is None:
            raise TypeError("MedianDenseNormalizer requires a charge_column!")

        intensities = _get_filtered_intensities(
            dataset,
            qval_thresh=qval_thresh if qval_thresh is not None else 1.0,
            include_decoys=include_decoys,
        )

        n_samples = (
            dataset.data.select(_fns.countDistinct(dataset.samples))
            .toPandas()
            .iloc[0, 0]
        )

        intensities = _fns.when(
            _fns.count(dataset.samples).over(
                _Window.partitionBy(dataset.peptides, dataset.charges)
            )
            >= density_thresh * n_samples,
            intensities,
        ).otherwise(_fns.lit(None))

        # After scaling intensities to the median, we will scale them globally to maintain the same
        # overall magnitude of the intensities. The exact value used for global scaling is unimportant,
        # so we use an efficient estimate of the overall median, with accuracy controlled by the
        # `global_scaling_relative_error` parameter.
        global_median = dataset.data.select(
            intensities.alias("intensity")
        ).approxQuantile(
            "intensity", [0.5], relativeError=global_scaling_relative_error
        )[
            0
        ]

        return (
            dataset.intensities
            / self.get_median_column(intensities, **kwargs).over(
                _Window.partitionBy(dataset.samples)
            )
            * _fns.lit(global_median)
        )


def run_mediandense_normalization(
    dataset: _PsmIntensityDataset,
    *args,
    **kwargs,
) -> _PsmIntensityDataset:
    """
    Apply median normalization using only precursors with sufficient detection density to a :py:class:`~wheely.mammoth.PsmIntensityDataset`.

    This function normalizes intensities in the dataset by dividing each intensity by the median intensity for its sample, computed using only precursors detected in at least a fraction `density_thresh` of samples. All normalized intensities are then scaled by a global median to preserve the overall intensity magnitude.

    Parameters
    ----------
    dataset : PsmIntensityDataset
        The dataset to normalize.
    qval_thresh : float, optional
        If specified, the median is computed from only PSMs with *q*-values less than or equal to this value.
    include_decoys : bool, optional
        If ``False`` (default), the median is computed from only target PSMs.
    density_thresh : float, optional
        The density level required for precursors to be used for normalization. Default: 0.8
    global_scaling_relative_error : float, optional
        The relative error allowed when estimating the global scaling factor applied to normalized intensities.
        Passed to :py:func:`pyspark.sql.DataFrame.approxQuantile`. Default: 0.001

    Returns
    -------
    PsmIntensityDataset
        A new dataset with normalized intensities.
    """
    return MedianDenseNormalizer()(dataset, *args, **kwargs)


class MedianDenseApproxNormalizer(MedianDenseNormalizer):
    """
    Computes median normalization using an approximate median.
    """

    def __init__(self):
        super().__init__()
        self.__name__ = "mediandense_approx"

    def get_median_column(
        self, intensity_col: _Column, median_approx_relative_error=0.0001
    ) -> _Column:
        """
        Return a :py:class:`~pyspark.sql.Column` that computes the approximate median of the given intensity column.

        Parameters
        ----------
        intensity_col : pyspark.sql.Column
            The column containing the intensities for which to compute the median.
        median_approx_relative_error : float, optional
            The relative error allowed when estimating the median. Default: 0.0001
        """
        return _fns.percentile_approx(
            intensity_col,
            0.5,
            accuracy=int(1.0 / median_approx_relative_error),
        )


def run_mediandense_approx_normalization(
    dataset: _PsmIntensityDataset,
    *args,
    **kwargs,
) -> _PsmIntensityDataset:
    """
    Apply median normalization using only precursors with sufficient detection density to a :py:class:`~wheely.mammoth.PsmIntensityDataset`.

    This function normalizes intensities in the dataset by dividing each intensity by the median intensity for its sample,
    computed using only precursors detected in at least a fraction `density_thresh` of samples. All normalized
    intensities are then scaled by a global median to preserve the overall intensity magnitude.

    When computing per-sample medians, this function uses an approximate median to improve performance. The accuracy
    of this approximation can be controlled with the `median_approx_relative_error` parameter. Larger values will improve
    performance at the cost of accuracy.

    Parameters
    ----------
    dataset : PsmIntensityDataset
        The dataset to normalize.
    qval_thresh : float, optional
        If specified, the median is computed from only PSMs with *q*-values less than or equal to this value.
    include_decoys : bool, optional
        If ``False`` (default), the median is computed from only target PSMs.
    density_thresh : float, optional
        The density level required for precursors to be used for normalization. Default: 0.8
    global_scaling_relative_error : float, optional
        The relative error allowed when estimating the global scaling factor applied to normalized intensities.
        Passed to :py:func:`pyspark.sql.DataFrame.approxQuantile`. Default: 0.001
    median_approx_relative_error : float, optional
        The relative error allowed when estimating the median. Default: 0.0001

    Returns
    -------
    PsmIntensityDataset
        A new dataset with normalized intensities.
    """
    return MedianDenseApproxNormalizer()(dataset, *args, **kwargs)
