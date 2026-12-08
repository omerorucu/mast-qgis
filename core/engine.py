# -*- coding: utf-8 -*-
"""
MAST — analysis engine.

Drives the routines in :mod:`mast.core.stats` over a raster stack in pixel
chunks, so the pairwise work is bounded by the chunk size rather than by the
scene. The binding cost is the Theil-Sen pairwise-slope matrix, ``n(n-1)/2 x V``
doubles: materialising it for the whole scene at once would need about 38 GB
for a 5000x5000 raster with 20 time steps, whereas the chunked driver holds it
to a fixed budget whatever the scene size. The input stack and the output
layers are still held in memory, so peak memory grows with the scene.

Products
--------
====================== =========================================================
trend_map_zscore.tif   Mann-Kendall Z (tie-aware variance, continuity corrected)
p_value.tif            raw two-tailed p (exact null for small n without H&R)
p_value_fdr.tif        Benjamini-Hochberg adjusted p across all tested pixels
sens_slope.tif         Theil-Sen slope, units/yr
total_change.tif       Theil-Sen slope x record length, units
autocorr_lag1.tif      lag-1 Spearman rank ACF of the *detrended* series
ols_slope.tif          ordinary least-squares slope, units/yr
ita_slope.tif          Innovative Trend Analysis slope, units/yr
ensemble_slope.tif     weighted mean of Sen / OLS / ITA, units/yr
ensemble_spread.tif    max-min of the three estimators, units/yr
cte_slope.tif          two-period mean-contrast slope, units/yr
cte_pvalue.tif         Welch p for that contrast
curvature.tif          quadratic term of y = a + b t + c t^2, units/yr^2
curvature_pvalue.tif   two-tailed p for the quadratic term
statistics.json        machine-readable run report
====================== =========================================================
"""

from __future__ import annotations

import json
import os

import numpy as np

from . import stats as st
from .constants import (NODATA_VALUE, PLUGIN_NAME, PLUGIN_TITLE,
                        PLUGIN_VERSION, DEFAULT_MIN_OBS, DEFAULT_FDR_Q,
                        ENSEMBLE_WEIGHTS, CHUNK_PIXELS, EXACT_MK_MAX_N,
                        HR_MIN_FACTOR)
from .rio import write_geotiff


#: Working-set budget for the pairwise-slope matrix of a single chunk.
_CHUNK_BYTE_BUDGET = 256 * 1024 * 1024

#: Every file the engine can write; used to flag leftovers of earlier runs.
PRODUCT_FILES = (
    'trend_map_zscore.tif', 'p_value.tif', 'p_value_fdr.tif',
    'sens_slope.tif', 'total_change.tif', 'autocorr_lag1.tif',
    'hr_inflation.tif', 'ols_slope.tif', 'ita_slope.tif',
    'ensemble_slope.tif', 'ensemble_spread.tif', 'cte_slope.tif',
    'cte_pvalue.tif', 'curvature.tif', 'curvature_pvalue.tif')


class AnalysisCancelled(Exception):
    """Raised between chunks when the caller asks the run to stop."""


def _auto_chunk(n: int, n_pixels: int) -> int:
    """
    Chunk size that keeps the Theil-Sen pair matrix inside the budget.

    The floor of 20 000 pixels can exceed the budget for long records
    (about 357 MiB at n = 40); below the floor the per-chunk overhead would
    dominate the run time.
    """
    npairs = max(n * (n - 1) // 2, 1)
    per_pixel = npairs * 8 * 3      # pair matrix + nanmedian scratch
    size = int(_CHUNK_BYTE_BUDGET // max(per_pixel, 1))
    return int(np.clip(size, 20_000, min(CHUNK_PIXELS, max(n_pixels, 1))))


def _summary(label: str, arr: np.ndarray, log) -> dict:
    v = arr[np.isfinite(arr)]
    if not len(v):
        return {}
    d = {'min': float(np.min(v)), 'max': float(np.max(v)),
         'mean': float(np.mean(v)), 'median': float(np.median(v)),
         'std': float(np.std(v)), 'n': int(v.size)}
    log(f"\n  {label}:")
    log(f"    Min    : {d['min']:.6g}")
    log(f"    Max    : {d['max']:.6g}")
    log(f"    Mean   : {d['mean']:.6g}")
    log(f"    Median : {d['median']:.6g}")
    log(f"    Std    : {d['std']:.6g}")
    return d


def run_analysis(arrays: list,
                 years: list,
                 output_path: str,
                 geo_transform,
                 projection: str,
                 *,
                 min_obs: int = DEFAULT_MIN_OBS,
                 apply_autocorr: bool = True,
                 hr_min_factor: float = HR_MIN_FACTOR,
                 use_exact: bool = True,
                 fdr_q: float = DEFAULT_FDR_Q,
                 run_ols: bool = False,
                 run_ita: bool = False,
                 run_ensemble: bool = False,
                 run_cte: bool = False,
                 run_curvature: bool = False,
                 ensemble_weights: tuple = ENSEMBLE_WEIGHTS,
                 chunk_pixels: int | None = None,
                 log_func=None,
                 progress_func=None,
                 cancel_func=None) -> dict:
    """
    Run the full pixel-wise trend analysis over a raster stack.

    Parameters
    ----------
    arrays : list of (rows, cols) float arrays, chronological order, missing
        observations marked ``NaN``.
    years : list of int, same length and order as *arrays*.
    output_path : directory that will receive the GeoTIFFs and the JSON report.
    geo_transform, projection : GDAL grid definition shared by all inputs.
    min_obs : per-pixel minimum number of non-missing observations.  Pixels
        below it are written as NoData; pixels at or above it are analysed
        using pairwise deletion, so a single cloudy date costs only the
        comparisons it touches rather than the whole pixel.
    apply_autocorr : apply the Hamed & Rao (1998) variance correction, and
        deflate the CTE Welch degrees of freedom to the lag-1 effective
        sample size.
    hr_min_factor : lower bound of the Hamed & Rao factor.  The default 1
        lets the correction only inflate Var(S); 0.1 gives the unrestricted
        published form.
    use_exact : use the exact Mann-Kendall null distribution where it applies.
    fdr_q : false discovery rate reported alongside the raw alpha = 0.05 count.
    cancel_func : optional callable; if it returns True between two chunks the
        run stops with :class:`AnalysisCancelled` before anything is written.
    """
    def log(msg=""):
        if log_func:
            log_func(msg)

    def progress(v):
        if progress_func:
            progress_func(int(v))

    rows, cols = arrays[0].shape
    n = len(arrays)
    P = rows * cols
    t = np.asarray(years, dtype=np.float64)
    span = float(t[-1] - t[0])
    # autocorrelation lags are calendar separations, not offsets in the layer list
    pos = st.calendar_positions(t)
    grid_gaps = sorted(set(range(int(pos[-1]) + 1)) - set(int(q) for q in pos))

    os.makedirs(output_path, exist_ok=True)

    log("=" * 66)
    log(f"  {PLUGIN_NAME} {PLUGIN_VERSION} — {PLUGIN_TITLE}")
    log("=" * 66)
    log(f"  Grid                : {rows} rows × {cols} columns  ({P:,} pixels)")
    log(f"  Time steps          : {n}   {years[0]}–{years[-1]}")
    log(f"  Missing-data policy : pairwise deletion, min {min_obs} obs/pixel")
    step = (t[-1] - t[0]) / pos[-1] if pos[-1] > 0 else 0.0
    log(f"  Autocorrelation lags: calendar, step {step:g} yr"
        + (f"; time steps absent from the stack: "
           + ", ".join(f"{t[0] + q * step:g}" for q in grid_gaps) if grid_gaps else ""))
    log("  MK variance         : tie-aware"
        + (f"  +  Hamed & Rao (1998) on the detrended series, "
           f"n/n* ≥ {hr_min_factor:g}"
           if apply_autocorr else "  (no autocorrelation correction)"))
    # The exact null assumes independent observations, so with the Hamed &
    # Rao correction every pixel uses the normal approximation with the
    # corrected variance; mixing the two would make p jump where the factor
    # moves away from one.
    use_exact = use_exact and not apply_autocorr
    log("  Small-sample p      : "
        + (f"exact null distribution for m ≤ {EXACT_MK_MAX_N}" if use_exact
           else "normal approximation (corrected variance)" if apply_autocorr
           else "normal approximation only"))
    log(f"  Multiple testing    : Benjamini-Hochberg, q = {fdr_q:g}")

    # ── Pixel matrix ------------------------------------------------------
    X = np.empty((n, P), dtype=np.float64)
    for k, a in enumerate(arrays):
        X[k] = a.ravel()
    valid = np.isfinite(X)
    m_all = valid.sum(axis=0).astype(np.float64)

    with np.errstate(invalid='ignore'):
        vmax = np.nanmax(np.where(valid, X, np.nan), axis=0)
        vmin = np.nanmin(np.where(valid, X, np.nan), axis=0)
    constant = (m_all >= min_obs) & np.isfinite(vmax) & (vmax - vmin <= 1e-12)
    testable = (m_all >= min_obs) & ~constant
    analysed = testable | constant

    n_test = int(testable.sum())
    n_const = int(constant.sum())
    n_drop = int(P - analysed.sum())
    log(f"\n  Pixels analysed     : {int(analysed.sum()):,}  "
        f"({analysed.sum() / P * 100:.1f} %)")
    log(f"    tested            : {n_test:,}")
    log(f"    constant series   : {n_const:,}   (no testable hypothesis)")
    log(f"    below min_obs     : {n_drop:,}")
    if n_test == 0:
        raise ValueError(
            f"No pixel has at least {min_obs} valid observations and a "
            f"non-constant series. Lower the minimum observation count or "
            f"check the NoData settings of the input rasters.")

    gaps = int((m_all[analysed] < n).sum())
    if gaps:
        log(f"    with gaps         : {gaps:,}  "
            f"(retained by pairwise deletion)")

    # ── Output accumulators ----------------------------------------------
    def _flat():
        return np.full(P, np.nan, dtype=np.float32)

    z_f, p_f, sen_f, chg_f, acf_f = (_flat() for _ in range(5))
    ols_f = _flat() if (run_ols or run_ensemble) else None
    ita_f = _flat() if (run_ita or run_ensemble) else None
    cte_f = _flat() if run_cte else None
    ctep_f = _flat() if run_cte else None
    cur_f = _flat() if run_curvature else None
    curp_f = _flat() if run_curvature else None
    infl_f = _flat() if apply_autocorr else None
    exact_f = np.zeros(P, dtype=bool)

    # Constant pixels: the statistic is defined and its answer is "no trend".
    z_f[constant] = 0.0
    p_f[constant] = 1.0
    sen_f[constant] = 0.0
    chg_f[constant] = 0.0
    acf_f[constant] = 0.0
    for arr in (ols_f, ita_f, cte_f, cur_f):
        if arr is not None:
            arr[constant] = 0.0
    if ctep_f is not None:
        ctep_f[constant] = 1.0
    if curp_f is not None:
        curp_f[constant] = 1.0

    # ── Chunked pass over tested pixels -----------------------------------
    idx_all = np.flatnonzero(testable)
    chunk = int(chunk_pixels or _auto_chunk(n, idx_all.size))
    n_chunks = int(np.ceil(idx_all.size / chunk))
    log(f"\n  Streaming engine    : {n_chunks} chunk(s) × {chunk:,} pixels "
        f"(bounded working set)")

    infl_used_total = 0.0
    for ci in range(n_chunks):
        if cancel_func is not None and cancel_func():
            raise AnalysisCancelled("Analysis cancelled by the user.")
        sl = idx_all[ci * chunk:(ci + 1) * chunk]
        Xc = X[:, sl]
        vc = valid[:, sl]
        mc = vc.sum(axis=0).astype(np.float64)

        # Mann-Kendall S and tie-aware variance
        S, _ = st.mk_s_statistic(Xc, vc)
        tie = st.tie_correction_term(Xc, vc)
        var0 = st.mk_variance(mc, tie)

        # Theil-Sen slope (needed before the autocorrelation work: the
        # Hamed & Rao ACF must be measured on the detrended series)
        sen = st.theil_sen_slope(Xc, vc, t)

        # Lag-1 rank ACF of the residual series
        resid = st.detrend(Xc, vc, t, sen)
        rranks = st.average_ranks(resid, vc)
        rho1, _ = st.rank_acf(rranks, vc, 1, pos)

        if apply_autocorr:
            factor, used = st.hamed_rao_inflation(Xc, vc, t, sen,
                                                  min_factor=hr_min_factor,
                                                  positions=pos)
            var = var0 * factor
            infl_f[sl] = factor.astype(np.float32)
            infl_used_total += float(used.sum())
        else:
            var = var0

        Z, pv, ex = st.mk_pvalue(S, var, mc, tie,
                                 use_exact=use_exact,
                                 exact_max_n=EXACT_MK_MAX_N)

        z_f[sl] = Z.astype(np.float32)
        p_f[sl] = pv.astype(np.float32)
        sen_f[sl] = sen.astype(np.float32)
        chg_f[sl] = (sen * span).astype(np.float32)
        acf_f[sl] = rho1.astype(np.float32)
        exact_f[sl] = ex

        if ols_f is not None:
            ols_f[sl] = st.ols_slope(Xc, vc, t).astype(np.float32)
        if ita_f is not None:
            ita_f[sl] = st.ita_slope(Xc, vc, t).astype(np.float32)
        if cte_f is not None:
            cs, cp = st.cte_slope(Xc, vc, t,
                                  rho1=rho1 if apply_autocorr else None)
            cte_f[sl] = cs.astype(np.float32)
            ctep_f[sl] = cp.astype(np.float32)
        if cur_f is not None:
            cc, cp2 = st.quadratic_curvature(Xc, vc, t)
            cur_f[sl] = cc.astype(np.float32)
            curp_f[sl] = cp2.astype(np.float32)

        progress(10 + 55 * (ci + 1) / n_chunks)

    del X, valid
    if cancel_func is not None and cancel_func():
        raise AnalysisCancelled("Analysis cancelled by the user.")

    n_exact = int(exact_f.sum())
    if n_exact:
        log(f"  Exact MK p-values   : {n_exact:,} pixel(s) "
            f"({n_exact / max(n_test, 1) * 100:.1f} % of tested)")
    if apply_autocorr:
        med_infl = float(np.nanmedian(infl_f[testable]))
        log(f"  H&R inflation       : median {med_infl:.3f}   "
            f"lags entering the factor {infl_used_total / max(n_test, 1):.2f}/pixel")

    # ── Multiple testing --------------------------------------------------
    # The family is the set of pixels that carry a testable hypothesis.
    # Constant series are excluded: they have no alternative to reject.
    log("\n  Applying Benjamini-Hochberg false discovery rate control …")
    q_f = _flat()
    q_f[testable] = st.benjamini_hochberg(
        p_f[testable].astype(np.float64)).astype(np.float32)
    q_f[constant] = 1.0

    raw_sig = testable & (p_f <= 0.05)
    fdr_sig = testable & (q_f <= fdr_q)
    inc_raw = int((raw_sig & (z_f > 0)).sum())
    dec_raw = int((raw_sig & (z_f < 0)).sum())
    inc_fdr = int((fdr_sig & (z_f > 0)).sum())
    dec_fdr = int((fdr_sig & (z_f < 0)).sum())
    none_fdr = int(analysed.sum()) - inc_fdr - dec_fdr

    log(f"    Raw  α = 0.05      : {inc_raw + dec_raw:,} pixels "
        f"({(inc_raw + dec_raw) / max(n_test, 1) * 100:.1f} % of tested)")
    log(f"    FDR  q ≤ {fdr_q:g}     : {inc_fdr + dec_fdr:,} pixels "
        f"({(inc_fdr + dec_fdr) / max(n_test, 1) * 100:.1f} % of tested)")
    log(f"    Expected false positives at raw α = 0.05: "
        f"≈ {0.05 * n_test:,.0f} pixels — this is why the FDR map, "
        f"not p_value.tif, is the one to interpret as a significance map.")

    progress(70)

    # ── Ensemble ----------------------------------------------------------
    ens_f = None
    spread_f = None
    if run_ensemble and ols_f is not None and ita_f is not None:
        w = np.asarray(ensemble_weights[:3], dtype=np.float64)
        if w.sum() <= 0:
            w = np.asarray(ENSEMBLE_WEIGHTS, dtype=np.float64)
        w = w / w.sum()
        log(f"\n  Ensemble weights    : Sen={w[0]:.2f}  OLS={w[1]:.2f}  "
            f"ITA={w[2]:.2f}   (all three are slopes in units yr⁻¹)")

        M = np.stack([sen_f, ols_f, ita_f], axis=0).astype(np.float64)
        ok = np.isfinite(M)
        W = w[:, None] * ok
        wsum = W.sum(axis=0)
        any_ok = wsum > 0
        ens_f = _flat()
        ens_f[any_ok] = ((W * np.where(ok, M, 0.0)).sum(axis=0)[any_ok]
                         / wsum[any_ok]).astype(np.float32)

        spread_f = _flat()
        with np.errstate(invalid='ignore'):
            hi = np.nanmax(M, axis=0)
            lo = np.nanmin(M, axis=0)
        good = np.isfinite(hi) & np.isfinite(lo)
        spread_f[good] = (hi - lo)[good].astype(np.float32)

    progress(78)

    # ── Statistics --------------------------------------------------------
    log("\n" + "=" * 66)
    log("  OUTPUT RASTER STATISTICS")
    log("=" * 66)
    s_stats = {
        'zscore':      _summary("Mann-Kendall Z-score", z_f, log),
        'p_value':     _summary("p-value (raw)", p_f, log),
        'p_value_fdr': _summary("p-value (BH adjusted)", q_f, log),
        'sens_slope':  _summary("Theil-Sen slope (units yr⁻¹)", sen_f, log),
        'total_change': _summary(
            f"Total change (slope × {span:g} yr)", chg_f, log),
        'autocorr_lag1': _summary(
            "Lag-1 rank ACF of detrended series", acf_f, log),
    }
    if infl_f is not None:
        s_stats['hr_inflation'] = _summary(
            "Hamed & Rao inflation factor n/n*", infl_f, log)
    if run_ols and ols_f is not None:
        s_stats['ols_slope'] = _summary("OLS slope (units yr⁻¹)", ols_f, log)
    if run_ita and ita_f is not None:
        s_stats['ita_slope'] = _summary("ITA slope (units yr⁻¹)", ita_f, log)
    if ens_f is not None:
        s_stats['ensemble_slope'] = _summary(
            "Ensemble slope (units yr⁻¹)", ens_f, log)
        s_stats['ensemble_spread'] = _summary(
            "Ensemble spread (max−min)", spread_f, log)
    if cte_f is not None:
        s_stats['cte_slope'] = _summary("CTE slope (units yr⁻¹)", cte_f, log)
        s_stats['cte_pvalue'] = _summary("CTE p-value (raw)", ctep_f, log)
    if cur_f is not None:
        s_stats['curvature'] = _summary("Curvature (units yr⁻²)", cur_f, log)
        s_stats['curvature_pvalue'] = _summary(
            "Curvature p-value (raw)", curp_f, log)

    # ── Write rasters -----------------------------------------------------
    def R(flat):
        return flat.reshape(rows, cols)

    products = [
        ('trend_map_zscore.tif', z_f,
         'Mann-Kendall Z (tie-aware variance, continuity corrected)'),
        ('p_value.tif', p_f,
         'Two-tailed p, UNCORRECTED for multiple testing'),
        ('p_value_fdr.tif', q_f,
         'Benjamini-Hochberg adjusted p (q-value)'),
        ('sens_slope.tif', sen_f, "Theil-Sen slope (units/yr)"),
        ('total_change.tif', chg_f,
         f'Theil-Sen slope x {span:g} yr record length (units)'),
        ('autocorr_lag1.tif', acf_f,
         'Lag-1 Spearman rank ACF of the Theil-Sen detrended series'),
    ]
    if apply_autocorr:
        products.append(('hr_inflation.tif', infl_f,
                         'Hamed & Rao (1998) variance inflation factor'))
    if run_ols and ols_f is not None:
        products.append(('ols_slope.tif', ols_f,
                         'Ordinary least-squares slope (units/yr)'))
    if run_ita and ita_f is not None:
        products.append(('ita_slope.tif', ita_f,
                         'Innovative Trend Analysis slope (units/yr)'))
    if ens_f is not None:
        products.append(('ensemble_slope.tif', ens_f,
                         'Weighted mean of Sen/OLS/ITA slopes (units/yr)'))
        products.append(('ensemble_spread.tif', spread_f,
                         'Max-min of Sen/OLS/ITA slopes (units/yr)'))
    if cte_f is not None:
        products.append(('cte_slope.tif', cte_f,
                         'Two-period mean-contrast slope (units/yr)'))
        products.append(('cte_pvalue.tif', ctep_f,
                         'Welch two-sample p for the period contrast'))
    if cur_f is not None:
        products.append(('curvature.tif', cur_f,
                         'Quadratic term of y = a + b t + c t^2 (units/yr^2)'))
        products.append(('curvature_pvalue.tif', curp_f,
                         'Two-tailed p for the quadratic term'))

    log(f"\n  Writing {len(products)} GeoTIFFs → {output_path}")
    for fname, flat, desc in products:
        write_geotiff(R(flat), os.path.join(output_path, fname),
                      geo_transform, projection, NODATA_VALUE, desc)
        log(f"    ✓ {fname}")
    written = {fname for fname, _, _ in products}
    stale = [f for f in PRODUCT_FILES
             if f not in written and os.path.exists(os.path.join(output_path, f))]
    if stale:
        log("  ⚠ Files from an earlier run remain in this folder and do not "
            "belong to this run: " + ", ".join(stale))

    # ── JSON report -------------------------------------------------------
    report = {
        'plugin': PLUGIN_NAME,
        'full_name': PLUGIN_TITLE,
        'version': PLUGIN_VERSION,
        'author': 'Ömer K. Örücü',
        'email': 'omerorucu@sdu.edu.tr',
        'years': [int(y) for y in years],
        'autocorrelation_lags': {'definition': 'calendar', 'step_years': float(step),
                                 'absent_time_steps': [float(t[0] + q * step) for q in grid_gaps]},
        'grid': {'rows': int(rows), 'cols': int(cols), 'pixels': int(P)},
        'nodata_value': NODATA_VALUE,
        'total_pixels': int(P),
        'valid_pixels': int(analysed.sum()),
        'tested_pixels': n_test,
        'constant_pixels': n_const,
        'nodata_pixels': n_drop,
        'pixels_with_gaps': gaps,
        'min_obs_per_pixel': int(min_obs),
        'significance_level': 0.05,
        'fdr_q': float(fdr_q),
        'increasing_trend': inc_fdr,
        'decreasing_trend': dec_fdr,
        'no_trend': none_fdr,
        'increasing_trend_raw': inc_raw,
        'decreasing_trend_raw': dec_raw,
        'exact_pvalue_pixels': n_exact,
        'autocorr_correction': bool(apply_autocorr),
        'hr_min_factor': float(hr_min_factor) if apply_autocorr else None,
        'raster_statistics': s_stats,
        'methods': {
            'trend_test': 'Mann-Kendall (Mann 1945; Kendall 1975), '
                          'tie-aware variance, continuity correction, '
                          + ('exact null distribution for small samples'
                             if use_exact else 'normal approximation'),
            'slope_estimator': 'Theil-Sen (Theil 1950; Sen 1968)',
            'missing_data': 'pairwise deletion',
            'multiple_testing': 'Benjamini-Hochberg (1995) FDR over all '
                                'tested pixels; constant series excluded',
            'variance_correction': (
                'Hamed & Rao (1998), rank ACF of the Theil-Sen detrended '
                f'series, Anderson 95 % significance filter, '
                f'n/n* floored at {hr_min_factor:g}'
                if apply_autocorr else 'none'),
            'z_statistic': 'Z uses the normal approximation with the '
                           'continuity correction; where exact p-values are '
                           'reported (exact_pvalue_pixels > 0) p comes from '
                           'the exact null distribution',
        },
        'interpretation_note': (
            'p_value.tif is uncorrected and must not be read as a map of '
            'significant pixels: at alpha = 0.05 roughly 1 tested pixel in 20 '
            'is expected to appear significant under the null. Use '
            'p_value_fdr.tif.'),
    }
    meth = report['methods']
    if run_ols and ols_f is not None:
        meth['ols'] = 'Ordinary least-squares slope (units/yr)'
    if run_ita and ita_f is not None:
        meth['ita'] = ('Sen (2012), quantile-matched half-period contrast '
                       'normalised by the half-period centroid separation '
                       '(units/yr)')
    if ens_f is not None:
        meth['ensemble'] = ('Weighted mean of the Sen, OLS and ITA slopes; '
                            'spread = max - min of the three')
    if cte_f is not None:
        meth['cte'] = ('Two-period mean contrast with a Welch test; '
                       'descriptive complement, not an independent published '
                       'estimator'
                       + (' - lag-1 effective sample size used in the standard '
                          'error and the degrees of freedom'
                          if apply_autocorr else ''))
    if cur_f is not None:
        meth['curvature'] = ('Quadratic least squares, y = a + b t + c t^2; '
                             'trend-shape diagnostic, p-value uncorrected')
    if stale:
        report['files_not_from_this_run'] = stale
    with open(os.path.join(output_path, 'statistics.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    log("    ✓ statistics.json")

    log("\n" + "=" * 66)
    log("  ANALYSIS COMPLETED")
    log("=" * 66 + "\n")
    progress(85)

    return {
        'years': list(years),
        'rows': rows, 'cols': cols,
        'nodata_value': NODATA_VALUE,
        'trend_map':      R(z_f),
        'p_value_map':    R(p_f),
        'p_fdr_map':      R(q_f),
        'slope_map':      R(sen_f),
        'change_map':     R(chg_f),
        'autocorr_map':   R(acf_f),
        'hr_inflation_map': R(infl_f) if infl_f is not None else None,
        'ols_map':        R(ols_f) if (run_ols and ols_f is not None) else None,
        'ita_map':        R(ita_f) if (run_ita and ita_f is not None) else None,
        'ensemble_map':   R(ens_f) if ens_f is not None else None,
        'ensemble_spread_map': R(spread_f) if spread_f is not None else None,
        'cte_map':        R(cte_f) if cte_f is not None else None,
        'cte_pvalue_map': R(ctep_f) if ctep_f is not None else None,
        'curvature_map':  R(cur_f) if cur_f is not None else None,
        'curvature_pvalue_map': R(curp_f) if curp_f is not None else None,
        'statistics':     report,
        'stale_files':    stale,
    }


def correlation_matrix(results: dict) -> dict | None:
    """Pairwise Pearson correlation between the available slope estimators."""
    named = [
        ("Sen", results.get('slope_map')),
        ("OLS", results.get('ols_map')),
        ("ITA", results.get('ita_map')),
        ("CTE", results.get('cte_map')),
        ("Ensemble", results.get('ensemble_map')),
    ]
    available = [(nm, m) for nm, m in named if m is not None]
    if len(available) < 2:
        return None

    labels = [nm for nm, _ in available]
    flats = [m.ravel().astype(np.float64) for _, m in available]
    masks = [np.isfinite(f) for f in flats]
    k = len(labels)
    mat = np.full((k, k), np.nan)

    for i in range(k):
        for j in range(i, k):
            common = masks[i] & masks[j]
            if common.sum() < 10:
                continue
            if i == j:
                mat[i, j] = 1.0
                continue
            a, b = flats[i][common], flats[j][common]
            sa, sb = a.std(), b.std()
            if sa < 1e-30 or sb < 1e-30:
                continue
            r = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
            mat[i, j] = mat[j, i] = r

    return {'labels': labels, 'matrix': mat}
