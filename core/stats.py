# -*- coding: utf-8 -*-
"""
MAST — statistical core.

Every routine here is vectorised over pixels: the leading axis of the input
matrices is time (``n`` steps) and the trailing axis is pixels (``V``).  All
routines accept a boolean ``valid`` mask of the same shape so that missing
observations are handled *pairwise* — a pixel is never discarded because one
time step is absent.

No QGIS, Qt, GDAL or matplotlib import appears in this module; it is pure
NumPy + SciPy and is exercised directly by ``mast/tests/test_core.py``.

References
----------
Mann, H. B. (1945). Nonparametric tests against trend. Econometrica,
    13(3), 245-259.
Kendall, M. G. (1975). Rank Correlation Methods (4th ed.). Griffin, London.
Sen, P. K. (1968). Estimates of the regression coefficient based on
    Kendall's tau. JASA, 63(324), 1379-1389.
Theil, H. (1950). A rank-invariant method of linear and polynomial
    regression analysis. Proc. Roy. Neth. Acad. Sci., 53, 386-392.
Hamed, K. H., & Rao, A. R. (1998). A modified Mann-Kendall trend test for
    autocorrelated data. Journal of Hydrology, 204, 182-196.
    https://doi.org/10.1016/S0022-1694(97)00125-X
Sen, Z. (2012). Innovative trend analysis methodology. Journal of Hydrologic
    Engineering, 17(9), 1042-1046.
Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate.
    JRSS-B, 57(1), 289-300.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as _sps

from .constants import EXACT_MK_MAX_N, HR_MIN_FACTOR


# =============================================================================
#  RANKING AND TIE BOOKKEEPING
# =============================================================================

def average_ranks(X: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    Mid-rank (tie-averaged) ranks of every column of *X* along the time axis.

    This is the ranking convention Spearman's rho and the Mann-Kendall
    variance formula both assume.  An ``argsort``-based ordinal ranking breaks
    ties arbitrarily and is *not* interchangeable with it.

    Missing entries (``valid == False``) are excluded from the ranking and
    receive rank ``NaN``.

    Parameters
    ----------
    X     : (n, V) float array - observations, time along axis 0.
    valid : (n, V) bool array  - True where the observation is present.

    Returns
    -------
    (n, V) float array of mid-ranks in 1 ... m (m = per-pixel valid count),
    ``NaN`` at missing entries.

    Notes
    -----
    Implemented as ``rank_i = 1 + #{j : x_j < x_i} + (#{j : x_j == x_i} - 1)/2``
    which is the definition of the mid-rank.  The ``O(n^2)`` loop runs over
    time steps only (n is a handful of rasters), never over pixels.
    """
    n = X.shape[0]
    ranks = np.full(X.shape, np.nan, dtype=np.float64)
    Xf = np.where(valid, X, np.nan)

    for i in range(n):
        xi = Xf[i]
        less = np.zeros(X.shape[1], dtype=np.float64)
        equal = np.zeros(X.shape[1], dtype=np.float64)
        for j in range(n):
            both = valid[i] & valid[j]
            less += np.where(both & (Xf[j] < xi), 1.0, 0.0)
            equal += np.where(both & (Xf[j] == xi), 1.0, 0.0)
        r = 1.0 + less + (equal - 1.0) / 2.0
        ranks[i] = np.where(valid[i], r, np.nan)

    return ranks


def tie_correction_term(X: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    The tie term ``sum_g t_g (t_g - 1)(2 t_g + 5)`` of the Mann-Kendall
    variance, evaluated per pixel.

    ``t_g`` is the size of the g-th group of equal values among the *valid*
    observations of that pixel.  The identity used is

        sum_g t_g * f(t_g)  ==  sum_over_elements f(t_element)

    with ``f(t) = (t - 1)(2 t + 5)``, so the group sizes never have to be
    materialised.

    Returns
    -------
    (V,) float array.  Zero where a pixel has no ties.
    """
    n = X.shape[0]
    Xf = np.where(valid, X, np.nan)
    term = np.zeros(X.shape[1], dtype=np.float64)

    for i in range(n):
        xi = Xf[i]
        t = np.zeros(X.shape[1], dtype=np.float64)
        for j in range(n):
            both = valid[i] & valid[j]
            t += np.where(both & (Xf[j] == xi), 1.0, 0.0)
        contrib = (t - 1.0) * (2.0 * t + 5.0)
        term += np.where(valid[i], contrib, 0.0)

    return term


# =============================================================================
#  MANN-KENDALL S STATISTIC AND VARIANCE
# =============================================================================

def mk_s_statistic(X: np.ndarray, valid: np.ndarray) -> tuple:
    """
    Mann-Kendall ``S`` and the per-pixel count of compared pairs.

    Only pairs in which *both* observations are present contribute, which is
    the standard pairwise-deletion treatment of missing data for a rank test.

    Returns
    -------
    S     : (V,) float - sum of sign(x_j - x_i) over all i < j.
    npair : (V,) float - number of contributing pairs.
    """
    n = X.shape[0]
    V = X.shape[1]
    S = np.zeros(V, dtype=np.float64)
    npair = np.zeros(V, dtype=np.float64)

    for i in range(n - 1):
        for j in range(i + 1, n):
            both = valid[i] & valid[j]
            d = np.where(both, X[j] - X[i], 0.0)
            S += np.sign(d)
            npair += both

    return S, npair


def mk_variance(m: np.ndarray, tie_term: np.ndarray) -> np.ndarray:
    """
    Tie-aware null variance of ``S``.

        Var(S) = [ m(m-1)(2m+5) - sum_g t_g(t_g-1)(2t_g+5) ] / 18

    *m* is the per-pixel number of valid observations, not the number of
    rasters, so pixels with gaps get their own (smaller) variance.

    The no-ties formula ``m(m-1)(2m+5)/18`` is recovered when *tie_term* is
    zero.  Ignoring ties inflates Var(S) and makes the test conservative,
    which is why the term is carried explicitly rather than dropped.
    """
    return (m * (m - 1.0) * (2.0 * m + 5.0) - tie_term) / 18.0


# =============================================================================
#  EXACT MANN-KENDALL NULL DISTRIBUTION (small n)
# =============================================================================

def _inversion_distribution(m: int) -> np.ndarray:
    """
    Probability mass function of the number of inversions of a random
    permutation of *m* distinct items (the Mahonian distribution).

    Generating function::

        Q_m(x) = prod_{k=1..m} (1 + x + ... + x^{k-1})

    Returned as a length ``C+1`` array (``C = m(m-1)/2``) that sums to 1.
    """
    poly = np.array([1.0])
    for k in range(1, m + 1):
        poly = np.convolve(poly, np.ones(k))
    return poly / poly.sum()


def exact_mk_pvalue_table(m: int) -> np.ndarray:
    """
    Two-tailed exact p-values of the Mann-Kendall test for *m* untied,
    complete observations, indexed by the inversion count.

    With no ties ``S = C - 2I`` where ``C = m(m-1)/2`` and ``I`` is the
    inversion count, so ``I = (C - S) / 2`` indexes the returned table
    directly and is always an integer.

    Returns
    -------
    (C+1,) float array; entry ``I`` is ``P(|S'| >= |S|)`` under H0.
    """
    C = m * (m - 1) // 2
    pmf = _inversion_distribution(m)
    cdf = np.cumsum(pmf)

    S_vals = C - 2 * np.arange(C + 1)
    idx = (C - np.abs(S_vals)) // 2          # lower-tail index for |S|
    p = 2.0 * cdf[idx]
    return np.minimum(p, 1.0)


def mk_pvalue(S: np.ndarray,
              var_s: np.ndarray,
              m: np.ndarray,
              tie_term: np.ndarray,
              use_exact: bool = True,
              exact_max_n: int = EXACT_MK_MAX_N) -> tuple:
    """
    Continuity-corrected Z statistic and two-tailed p-value.

    For pixels that are short (``m <= exact_max_n``), untied and unaffected by
    any variance correction, the p-value is taken from the *exact* null
    distribution instead of the normal approximation.  The normal
    approximation is poor in that range: for m = 3 and m = 4 it can never
    yield p < 0.05 for any series, and the exact values (0.333 and 0.083 for a
    perfectly monotonic series) are the honest answers.

    Parameters
    ----------
    S        : (V,) Mann-Kendall S statistic.
    var_s    : (V,) variance of S actually used (may include the Hamed & Rao
               inflation factor).
    m        : (V,) per-pixel number of valid observations.
    tie_term : (V,) tie correction term; the exact table is only valid where
               this is zero.
    use_exact : bool - disable to force the normal approximation everywhere.
    exact_max_n : int - largest m for which the exact table is built.

    Returns
    -------
    Z : (V,) continuity-corrected standard normal statistic.
    p : (V,) two-tailed p-value.
    exact_used : (V,) bool - True where the exact distribution supplied p.
    """
    sqrt_var = np.sqrt(np.maximum(var_s, 1e-30))
    Z = np.where(S > 0, (S - 1.0) / sqrt_var,
                 np.where(S < 0, (S + 1.0) / sqrt_var, 0.0))
    p = 2.0 * _sps.norm.sf(np.abs(Z))

    exact_used = np.zeros(S.shape, dtype=bool)
    if not use_exact:
        return Z, p, exact_used

    # The exact table assumes the untouched null variance, so it may only be
    # applied where no tie term and no variance inflation are in play.
    var_plain = mk_variance(m, np.zeros_like(m))
    untouched = (np.abs(var_s - var_plain) <= 1e-9 * np.maximum(var_plain, 1.0))
    eligible = untouched & (tie_term == 0) & (m >= 3) & (m <= exact_max_n)

    if not eligible.any():
        return Z, p, exact_used

    for mm in np.unique(m[eligible].astype(int)):
        sel = eligible & (m == mm)
        if not sel.any():
            continue
        table = exact_mk_pvalue_table(int(mm))
        C = mm * (mm - 1) // 2
        idx = ((C - S[sel]) / 2.0)
        # Guard against float drift; S and C always share parity here.
        idx = np.clip(np.rint(idx).astype(np.int64), 0, C)
        p[sel] = table[idx]
        exact_used[sel] = True

    return Z, p, exact_used


# =============================================================================
#  THEIL-SEN SLOPE
# =============================================================================

def theil_sen_slope(X: np.ndarray,
                    valid: np.ndarray,
                    years: np.ndarray) -> np.ndarray:
    """
    Theil-Sen slope: the median of all pairwise slopes, per pixel.

    Pairs involving a missing observation are excluded pixel-by-pixel via
    ``NaN`` propagation through :func:`numpy.nanmedian`, so a gap costs only
    the pairs it touches.

    Returns
    -------
    (V,) float array in units per year; ``NaN`` where no pair survives.
    """
    n = X.shape[0]
    pairs = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            dt = years[j] - years[i]
            if dt == 0:
                continue
            both = valid[i] & valid[j]
            s = np.where(both, (X[j] - X[i]) / dt, np.nan)
            pairs.append(s)

    if not pairs:
        return np.full(X.shape[1], np.nan)

    stack = np.stack(pairs, axis=0)
    with np.errstate(invalid='ignore'):
        allnan = np.all(np.isnan(stack), axis=0)
        out = np.full(X.shape[1], np.nan)
        if (~allnan).any():
            out[~allnan] = np.nanmedian(stack[:, ~allnan], axis=0)
    return out


# =============================================================================
#  AUTOCORRELATION AND THE HAMED & RAO VARIANCE CORRECTION
# =============================================================================

def _masked_pearson(A: np.ndarray, B: np.ndarray,
                    mask: np.ndarray) -> tuple:
    """
    Column-wise Pearson correlation of *A* and *B* over the rows where
    *mask* is True.  Returns ``(r, count)``.
    """
    w = mask.astype(np.float64)
    cnt = w.sum(axis=0)
    safe = np.maximum(cnt, 1.0)
    Az = np.where(mask, A, 0.0)
    Bz = np.where(mask, B, 0.0)
    ma = Az.sum(axis=0) / safe
    mb = Bz.sum(axis=0) / safe
    Ac = np.where(mask, A - ma, 0.0)
    Bc = np.where(mask, B - mb, 0.0)
    num = (Ac * Bc).sum(axis=0)
    den = np.sqrt((Ac ** 2).sum(axis=0) * (Bc ** 2).sum(axis=0))
    r = np.where((den > 1e-12) & (cnt >= 3), num / np.maximum(den, 1e-30), 0.0)
    return r, cnt


def calendar_positions(years: np.ndarray) -> np.ndarray:
    """
    Position of each time step on a regular calendar grid.

    The grid step is the greatest common divisor of the year differences, so
    an annual record with a missing year (e.g. 1985-2025 without 2012) gets
    positions 0..40 with 27 skipped, and five-year composites get 0, 1, 2, ...
    Lags measured on these positions are calendar separations, not offsets in
    the layer list.  Non-integer or non-increasing years fall back to the
    layer order.
    """
    t = np.asarray(years, dtype=np.float64)
    if t.size < 2:
        return np.arange(t.size)
    d = np.diff(t)
    if np.any(d <= 0) or not np.allclose(t, np.round(t)):
        return np.arange(t.size)
    step = int(np.gcd.reduce(np.round(d).astype(np.int64)))
    return np.round((t - t[0]) / step).astype(np.int64)


def _lag_pairs(positions: np.ndarray, lag: int) -> tuple:
    """Row indices (i, j) of the time steps that are *lag* grid steps apart."""
    i, j = np.nonzero(positions[None, :] - positions[:, None] == lag)
    return i, j


def rank_acf(ranks: np.ndarray, valid: np.ndarray, lag: int,
             positions: np.ndarray | None = None) -> tuple:
    """
    Lag-*lag* Spearman rank autocorrelation, per pixel.

    With *positions* (from :func:`calendar_positions`) the lag is a calendar
    separation: only pairs of time steps that lie *lag* grid steps apart are
    used, so a year missing from the whole stack does not make its
    neighbours adjacent.  Without it the lag is the offset in the layer list.

    Returns ``(rho, n_pairs)``; ``rho`` is 0 where fewer than three usable
    pairs exist.
    """
    n = ranks.shape[0]
    if positions is None:
        if lag < 1 or lag >= n:
            return np.zeros(ranks.shape[1]), np.zeros(ranks.shape[1])
        mask = valid[:n - lag] & valid[lag:]
        return _masked_pearson(ranks[:n - lag], ranks[lag:], mask)
    i, j = _lag_pairs(np.asarray(positions), lag)
    if lag < 1 or i.size == 0:
        return np.zeros(ranks.shape[1]), np.zeros(ranks.shape[1])
    return _masked_pearson(ranks[i], ranks[j], valid[i] & valid[j])


def detrend(X: np.ndarray,
            valid: np.ndarray,
            years: np.ndarray,
            slope: np.ndarray) -> np.ndarray:
    """
    Remove a per-pixel linear trend of the given *slope* from *X*.

    Hamed & Rao (1998) compute the rank autocorrelation of the **detrended**
    series.  Skipping this step is not a simplification but an error: the
    trend itself induces rank autocorrelation, so the inflation factor grows
    with the strength of the trend and the correction then suppresses
    significance precisely where a trend exists.
    """
    t = np.asarray(years, dtype=np.float64)[:, None]
    sl = np.where(np.isfinite(slope), slope, 0.0)[None, :]
    return np.where(valid, X - sl * t, np.nan)


def hamed_rao_inflation(X: np.ndarray,
                        valid: np.ndarray,
                        years: np.ndarray,
                        slope: np.ndarray,
                        max_lag: int | None = None,
                        min_factor: float = HR_MIN_FACTOR,
                        positions: np.ndarray | None = None) -> tuple:
    """
    Hamed & Rao (1998) variance inflation factor ``n / n*``, per pixel.

        n/n* = 1 + 2 / (n(n-1)(n-2)) * sum_k (n-k)(n-k-1)(n-k-2) * rho_k

    where ``rho_k`` is the lag-k Spearman autocorrelation of the ranks of the
    **detrended** series, and only autocorrelations lying outside the
    Anderson (1942) 95 % bounds for a random series,

        ( -1 +/- 1.96 * sqrt(n_k - 1) ) / n_k,

    with n_k the number of valid pairs at lag k (n - k for a complete
    series), are included.  Both provisions are part of the published method.

    Lags are calendar separations on the grid of :func:`calendar_positions`
    (computed from *years* unless *positions* is given): ``rho_k`` and its
    Anderson bound use the pairs of valid values that lie k grid steps apart,
    so a year missing from the stack does not make its neighbours adjacent.
    The weights keep the published form with n = the number of valid values
    of the pixel.  For a complete, regularly spaced series the factor is
    exactly the published one.  (Weights from the number of pairs at each
    lag were tested and rejected: with values missing at random they shrink
    the factor towards one.)

    The factor is floored at *min_factor*.  With the default of 1 the
    correction can only inflate Var(S): chance negative autocorrelation in a
    short detrended series would otherwise shrink the variance, and in Monte
    Carlo runs on white noise (n = 40) that raised the rejection rate at
    alpha = 0.05 from 4.7 % to 7.9 %.  A floor of 0.1 reproduces the
    unrestricted published form while keeping the variance positive.

    Returns
    -------
    factor    : (V,) inflation factor, floored at *min_factor*.
    used_lags : (V,) number of lags that passed the significance filter and
                carry a non-zero weight, i.e. that enter the factor.
    """
    V = X.shape[1]
    if positions is None:
        positions = calendar_positions(years)
    positions = np.asarray(positions)
    span = int(positions[-1] - positions[0]) + 1 if positions.size else 0
    if max_lag is None:
        max_lag = span - 3       # weights vanish when fewer than three pairs remain
    max_lag = int(min(max(max_lag, 0), max(span - 1, 0)))

    Xd = detrend(X, valid, years, slope)
    ranks = average_ranks(Xd, valid)

    m = valid.sum(axis=0).astype(np.float64)
    total = np.zeros(V, dtype=np.float64)
    used = np.zeros(V, dtype=np.float64)

    for k in range(1, max_lag + 1):
        rho, cnt = rank_acf(ranks, valid, k, positions)
        eff = np.maximum(cnt, 3.0)                 # pairs actually available
        half = 1.96 * np.sqrt(np.maximum(eff - 1.0, 1.0))
        lo = (-1.0 - half) / eff
        hi = (-1.0 + half) / eff
        significant = (cnt >= 3) & ((rho < lo) | (rho > hi))
        w = np.maximum(m - k, 0.0)
        weight = w * np.maximum(w - 1.0, 0.0) * np.maximum(w - 2.0, 0.0)
        total += np.where(significant, weight * rho, 0.0)
        used += (significant & (weight > 0)).astype(np.float64)

    denom = np.maximum(m * (m - 1.0) * (m - 2.0), 1e-12)
    factor = 1.0 + (2.0 / denom) * total
    return np.maximum(factor, max(float(min_factor), 0.1)), used


def effective_sample_size(rho1: np.ndarray, n: np.ndarray) -> np.ndarray:
    """
    First-order effective sample size ``n_eff = n (1 - rho1) / (1 + rho1)``.

    Used in the standard error and the degrees of freedom of the CTE Welch
    test, whose nominal form assumes independent observations within each half-period.
    Clipped to ``[2, n]`` so the correction can only ever cost information.
    """
    r = np.clip(rho1, -0.99, 0.99)
    ne = n * (1.0 - r) / (1.0 + r)
    return np.clip(ne, 2.0, n)


# =============================================================================
#  ORDINARY LEAST SQUARES AND QUADRATIC CURVATURE
# =============================================================================

def ols_slope(X: np.ndarray,
              valid: np.ndarray,
              years: np.ndarray) -> np.ndarray:
    """
    Ordinary least-squares slope of ``y`` on ``t``, per pixel, from the
    weighted normal equations so that missing observations simply drop out.

    Returns ``NaN`` where fewer than two distinct time points survive.
    """
    t = np.asarray(years, dtype=np.float64)
    tc = (t - t.mean())[:, None]
    w = valid.astype(np.float64)
    y = np.where(valid, X, 0.0)

    m0 = w.sum(axis=0)
    st = (w * tc).sum(axis=0)
    stt = (w * tc * tc).sum(axis=0)
    sy = y.sum(axis=0)
    sty = (y * tc).sum(axis=0)

    den = m0 * stt - st * st
    ok = (m0 >= 2) & (np.abs(den) > 1e-12)
    out = np.full(X.shape[1], np.nan)
    out[ok] = ((m0 * sty - st * sy) / den)[ok]
    return out


def quadratic_curvature(X: np.ndarray,
                        valid: np.ndarray,
                        years: np.ndarray) -> tuple:
    """
    Quadratic term ``c`` of ``y = a + b t + c t^2`` and its two-tailed
    p-value, per pixel, solved in closed form from the weighted normal
    equations (Cramer's rule) so that gaps are handled per pixel.

    This is the *trend-shape* diagnostic: ``c > 0`` accelerates an increase or
    decelerates a decrease, ``c < 0`` the reverse (read with the direction of
    the trend); a non-significant ``c`` says the record is adequately
    described by a single monotonic slope.  It answers the non-linearity question in closed form,
    from the same weighted normal equations as :func:`ols_slope`, so it costs
    one extra pass and carries an exact standard error.

    Returns
    -------
    c : (V,) curvature in units per year squared (``NaN`` where undetermined).
    p : (V,) two-tailed p-value from a t test on ``c`` with ``m - 3`` df.
    """
    t = np.asarray(years, dtype=np.float64)
    tc = t - t.mean()
    w = valid.astype(np.float64)
    y = np.where(valid, X, 0.0)

    T1 = tc[:, None]
    T2 = (tc ** 2)[:, None]

    m0 = w.sum(axis=0)
    m1 = (w * T1).sum(axis=0)
    m2 = (w * T2).sum(axis=0)
    m3 = (w * T1 * T2).sum(axis=0)
    m4 = (w * T2 * T2).sum(axis=0)

    b0 = y.sum(axis=0)
    b1 = (y * T1).sum(axis=0)
    b2 = (y * T2).sum(axis=0)

    det = (m0 * (m2 * m4 - m3 * m3)
           - m1 * (m1 * m4 - m2 * m3)
           + m2 * (m1 * m3 - m2 * m2))
    det_a = (b0 * (m2 * m4 - m3 * m3)
             - m1 * (b1 * m4 - m3 * b2)
             + m2 * (b1 * m3 - m2 * b2))
    det_b = (m0 * (b1 * m4 - m3 * b2)
             - b0 * (m1 * m4 - m2 * m3)
             + m2 * (m1 * b2 - b1 * m2))
    det_c = (m0 * (m2 * b2 - b1 * m3)
             - m1 * (m1 * b2 - b1 * m2)
             + b0 * (m1 * m3 - m2 * m2))

    ok = (m0 >= 4) & (np.abs(det) > 1e-12)
    safe_det = np.where(ok, det, 1.0)

    a = det_a / safe_det
    b = det_b / safe_det
    c = det_c / safe_det

    # Residual sum of squares -> sigma^2 -> standard error of c.
    fit = a[None, :] + b[None, :] * T1 + c[None, :] * T2
    rss = (w * (np.where(valid, X, 0.0) - np.where(valid, fit, 0.0)) ** 2
           ).sum(axis=0)
    df = np.maximum(m0 - 3.0, 1.0)
    sigma2 = rss / df
    cof22 = m0 * m2 - m1 * m1                 # (3,3) cofactor of the moment matrix
    var_c = sigma2 * np.where(ok, cof22 / safe_det, np.nan)

    se = np.sqrt(np.maximum(var_c, 0.0))
    tstat = np.where(se > 1e-30, c / np.maximum(se, 1e-30), 0.0)
    p = 2.0 * _sps.t.sf(np.abs(tstat), df)

    c_out = np.where(ok, c, np.nan)
    p_out = np.where(ok & (m0 >= 4), p, np.nan)
    return c_out, p_out


# =============================================================================
#  INNOVATIVE TREND ANALYSIS  (Sen 2012)
# =============================================================================

def ita_slope(X: np.ndarray,
              valid: np.ndarray,
              years: np.ndarray) -> np.ndarray:
    """
    Innovative Trend Analysis slope, **normalised to units per year**.

    The record is split at its midpoint, both halves are ordered, matched
    quantile against quantile, and the median of the paired differences is
    divided by the time separation of the two half-period centroids::

        ita = median( Q2(p) - Q1(p) )  /  ( mean(t2) - mean(t1) )

    The divisor is what makes the result a rate.  Without it the quantity is a
    *level difference* accumulated over half the record - larger than the
    per-year slope by a factor of roughly ``n/2`` - and cannot be averaged
    with Sen or OLS slopes.  For a perfectly linear series ``y = beta t`` the
    expression returns exactly ``beta``, and on such a series it coincides
    with Sen's (2012) ``2(ybar2 - ybar1)/n`` for evenly spaced records; for a
    non-linear series the quantile-matched median and the mean contrast
    generally differ.

    Quantiles are matched with ``numpy.nanquantile`` at ``linspace(0, 1, k)``,
    which reproduces the sorted values exactly when a half is complete and
    degrades gracefully when it is not, so pixels with gaps still get an
    estimate.
    """
    n = X.shape[0]
    mid = n // 2
    if mid < 2:
        return np.full(X.shape[1], np.nan)

    t = np.asarray(years, dtype=np.float64)
    dt = float(t[mid:].mean() - t[:mid].mean())
    if abs(dt) < 1e-9:
        return np.full(X.shape[1], np.nan)

    Xf = np.where(valid, X, np.nan)
    probs = np.linspace(0.0, 1.0, mid)

    h1 = Xf[:mid]
    h2 = Xf[mid:]

    n1 = np.sum(valid[:mid], axis=0)
    n2 = np.sum(valid[mid:], axis=0)
    ok = (n1 >= 2) & (n2 >= 2)

    out = np.full(X.shape[1], np.nan)
    if not ok.any():
        return out

    with np.errstate(invalid='ignore'):
        q1 = np.nanquantile(h1[:, ok], probs, axis=0)
        q2 = np.nanquantile(h2[:, ok], probs, axis=0)
        out[ok] = np.nanmedian(q2 - q1, axis=0) / dt
    return out


# =============================================================================
#  CONTRASTIVE TREND ESTIMATION  (two-period mean contrast)
# =============================================================================

def cte_slope(X: np.ndarray,
              valid: np.ndarray,
              years: np.ndarray,
              rho1: np.ndarray | None = None) -> tuple:
    """
    Two-period mean-contrast slope and its Welch p-value.

        slope = ( mu2 - mu1 ) / ( tbar2 - tbar1 )

    This is a plain two-sample contrast of the first and second half of the
    record; it is not a named method from the literature and is reported here
    as a descriptive complement to the rank tests, not as an independent
    published estimator.

    The Welch two-sample t test assumes the observations within each half are
    independent.  Serial correlation violates that and makes the nominal
    p-value anti-conservative.  When *rho1* (the lag-1 rank autocorrelation)
    is supplied, each half's sample size is replaced by the first-order
    effective sample size ``n(1-rho)/(1+rho)`` in both the standard error and
    the Welch-Satterthwaite degrees of freedom, which restores approximately
    nominal coverage under AR(1)-like dependence.

    Returns
    -------
    slope : (V,) units per year.
    p     : (V,) two-tailed Welch p-value.
    """
    n = X.shape[0]
    mid = n // 2
    if mid < 2 or n - mid < 2:
        nan = np.full(X.shape[1], np.nan)
        return nan, nan.copy()

    t = np.asarray(years, dtype=np.float64)
    dt = float(t[mid:].mean() - t[:mid].mean())
    if abs(dt) < 1e-9:
        nan = np.full(X.shape[1], np.nan)
        return nan, nan.copy()

    Xf = np.where(valid, X, np.nan)
    h1, h2 = Xf[:mid], Xf[mid:]
    v1, v2 = valid[:mid], valid[mid:]

    n1 = v1.sum(axis=0).astype(np.float64)
    n2 = v2.sum(axis=0).astype(np.float64)
    ok = (n1 >= 2) & (n2 >= 2)

    slope = np.full(X.shape[1], np.nan)
    pval = np.full(X.shape[1], np.nan)
    if not ok.any():
        return slope, pval

    with np.errstate(invalid='ignore', divide='ignore'):
        mu1 = np.nanmean(h1, axis=0)
        mu2 = np.nanmean(h2, axis=0)
        s1 = np.nanvar(h1, axis=0, ddof=1)
        s2 = np.nanvar(h2, axis=0, ddof=1)

    e1, e2 = n1, n2
    if rho1 is not None:
        e1 = effective_sample_size(rho1, n1)
        e2 = effective_sample_size(rho1, n2)

    s1n = s1 / np.maximum(e1, 1e-9)
    s2n = s2 / np.maximum(e2, 1e-9)
    se = np.sqrt(np.maximum(s1n + s2n, 0.0))
    tstat = np.where(se > 1e-12, (mu2 - mu1) / np.maximum(se, 1e-30), 0.0)

    num_df = (s1n + s2n) ** 2
    den_df = (s1n ** 2 / np.maximum(e1 - 1.0, 1e-9)
              + s2n ** 2 / np.maximum(e2 - 1.0, 1e-9))
    df = np.maximum(np.where(den_df > 1e-30, num_df / den_df, 1.0), 1.0)

    slope[ok] = ((mu2 - mu1) / dt)[ok]
    pval[ok] = (2.0 * _sps.t.sf(np.abs(tstat), df))[ok]
    return slope, pval


# =============================================================================
#  MULTIPLE TESTING
# =============================================================================

def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """
    Benjamini-Hochberg (1995) adjusted p-values (q-values).

    A pixel-wise significance map over a raster scene is a multiple-testing
    problem with as many hypotheses as valid pixels; at alpha = 0.05 roughly
    one pixel in twenty is expected to look significant with no trend present
    at all.  Rejecting where ``q <= alpha`` instead controls the expected
    proportion of false discoveries among the rejected pixels at ``alpha``.

    Parameters
    ----------
    p : 1-D array of raw p-values.  Non-finite entries are ignored and
        returned as ``NaN``.

    Returns
    -------
    Array of the same shape holding adjusted p-values in ``[0, 1]``.
    """
    p = np.asarray(p, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    pv = p[finite]
    m = pv.size
    if m == 0:
        return out

    order = np.argsort(pv, kind='mergesort')
    ranked = pv[order]
    factor = m / np.arange(1, m + 1, dtype=np.float64)
    adj = np.minimum.accumulate((ranked * factor)[::-1])[::-1]
    adj = np.minimum(adj, 1.0)

    restored = np.empty(m, dtype=np.float64)
    restored[order] = adj
    out[finite] = restored
    return out
