# -*- coding: utf-8 -*-
"""
MAST — shared constants.

Kept free of any QGIS / Qt import so that :mod:`mast.core` can be imported
and unit-tested with a bare Python + NumPy + SciPy environment.
"""

PLUGIN_NAME    : str   = "MAST"
PLUGIN_TITLE   : str   = "Mann-Kendall And Sen's Slope Trend Analyzer"
PLUGIN_VERSION : str   = "1.0.1"

#: Sentinel written into every output raster for pixels without a result.
NODATA_VALUE   : float = -9999.0

#: Hard lower bound on the number of time steps.  Below five observations the
#: exact Mann-Kendall null distribution cannot produce a two-tailed p-value
#: under 0.05 for *any* series, so the test is vacuous.
MIN_TIME_STEPS : int = 5

#: Number of time steps below which the run is flagged as low-power.
LOW_POWER_TIME_STEPS : int = 10

#: Default per-pixel minimum number of non-missing observations.
DEFAULT_MIN_OBS : int = 5

#: Largest n for which the exact Mann-Kendall null distribution is tabulated.
#: n = 12 needs 12! = 4.79e8 permutations counted through a 67-term
#: polynomial — instant.  Above this the normal approximation is accurate.
EXACT_MK_MAX_N : int = 12

#: Upper bound on the number of pixels processed per chunk in the streaming
#: engine.  The chunk size itself comes from ``engine._auto_chunk``, which fits
#: the Theil-Sen pair matrix and its median scratch space
#: (n(n-1)/2 x 8 bytes x 3 per pixel) into a 256 MiB budget, with a floor of
#: 20 000 pixels; at n = 40 the floor applies (about 357 MiB per chunk).  This
#: bound binds only for very short records (n <= 7).
CHUNK_PIXELS : int = 500_000

#: Default ensemble weights (Sen | OLS | ITA).  All three are slopes in
#: units per year, so the weighted mean is dimensionally well defined.
ENSEMBLE_WEIGHTS : tuple = (0.40, 0.35, 0.25)

#: Default false discovery rate for the Benjamini-Hochberg report.
DEFAULT_FDR_Q : float = 0.05

#: Lower bound of the Hamed & Rao factor n/n*.  At 1 the correction can only
#: inflate Var(S); see :func:`mast.core.stats.hamed_rao_inflation`.
HR_MIN_FACTOR : float = 1.0
