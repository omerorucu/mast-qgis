# -*- coding: utf-8 -*-
"""
MAST — raster input validation and GeoTIFF output.

:func:`validate_stack` exists because a misaligned stack fails silently rather
than loudly.  Pixel ``[i, j]`` must refer to the same ground location at every
time step; rasters of equal pixel dimensions but different origin, pixel size
or CRS still stack without error and yield a trend map that looks entirely
plausible and is spatially meaningless.  Nothing downstream can detect that,
so it is checked here before a single band is read.
"""

from __future__ import annotations

import os

import numpy as np
from osgeo import gdal, osr

from .constants import (NODATA_VALUE, MIN_TIME_STEPS, LOW_POWER_TIME_STEPS)

gdal.UseExceptions()


class StackValidationError(Exception):
    """Raised when the selected rasters cannot form a valid time series."""


def _gt_close(a, b, px_tol_frac: float = 1e-6) -> bool:
    """Compare two GDAL geotransforms with a tolerance scaled to pixel size."""
    if a is None or b is None:
        return False
    scale = max(abs(a[1]), abs(a[5]), 1e-12)
    tol = max(scale * px_tol_frac, 1e-9)
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def _same_crs(wkt_a: str, wkt_b: str) -> bool:
    if not wkt_a or not wkt_b:
        return False
    a, b = osr.SpatialReference(), osr.SpatialReference()
    if a.ImportFromWkt(wkt_a) != 0 or b.ImportFromWkt(wkt_b) != 0:
        return wkt_a.strip() == wkt_b.strip()
    return bool(a.IsSame(b))


def describe_crs(wkt: str) -> str:
    """Short human-readable CRS label for the log."""
    if not wkt:
        return "(undefined)"
    srs = osr.SpatialReference()
    try:
        if srs.ImportFromWkt(wkt) != 0:
            return wkt[:60] + "…"
    except Exception:
        return wkt[:60] + "…"
    code = srs.GetAuthorityCode(None)
    name = srs.GetName() or ""
    if code:
        return f"EPSG:{code}  ({name})" if name else f"EPSG:{code}"
    return name or (wkt[:60] + "…")


def validate_stack(entries: list, log=None) -> dict:
    """
    Verify that *entries* form a usable raster time series and report the
    common grid definition.

    Parameters
    ----------
    entries : list of ``(year, name, uri)`` tuples, any order.
    log     : optional callable for progress / warning messages.

    Returns
    -------
    dict with keys ``geo_transform``, ``projection``, ``rows``, ``cols``,
    ``years``, ``order`` (indices sorting *entries* by year) and ``warnings``.

    Raises
    ------
    StackValidationError
        On too few time steps, duplicated years, unreadable files, or any
        mismatch of grid dimensions, geotransform or CRS.
    """
    def _log(m):
        if log:
            log(m)

    warnings: list = []

    if len(entries) < MIN_TIME_STEPS:
        raise StackValidationError(
            f"At least {MIN_TIME_STEPS} time steps are required; "
            f"{len(entries)} were supplied.\n\n"
            "Below five observations the exact Mann-Kendall null distribution "
            "cannot produce a two-tailed p-value under 0.05 for any series, "
            "so the test cannot detect a trend however strong it is.")

    order = sorted(range(len(entries)), key=lambda i: entries[i][0])
    years = [int(entries[i][0]) for i in order]

    # ── Duplicate / non-increasing year labels ────────────────────────────
    dupes = {y for y in years if years.count(y) > 1}
    if dupes:
        raise StackValidationError(
            "Duplicate year labels: "
            + ", ".join(str(y) for y in sorted(dupes))
            + ".\n\nEach raster must carry a distinct time label; the "
              "Theil-Sen and OLS slopes divide by the time difference "
              "between observations.")

    if len(years) < LOW_POWER_TIME_STEPS:
        warnings.append(
            f"Only {len(years)} time steps. The Mann-Kendall test has low "
            f"power below {LOW_POWER_TIME_STEPS} observations, and few pixels "
            f"will reach significance even under a strong trend. The exact "
            f"null distribution is used for untied pixels only when its option "
            f"is on and the Hamed & Rao correction is off.")

    gaps = np.diff(years)
    if len(np.unique(gaps)) > 1:
        warnings.append(
            f"Unevenly spaced time steps (gaps: {sorted(set(int(g) for g in gaps))} "
            f"years). Theil-Sen, OLS and the ITA centroid normalisation all "
            f"account for this, but the Mann-Kendall rank test itself ignores "
            f"spacing and treats the record as an ordered sequence.")

    # ── Grid / CRS consistency ────────────────────────────────────────────
    ref = None
    ref_name = ""
    problems: list = []

    for idx in order:
        year, name, uri = entries[idx]
        try:
            ds = gdal.Open(uri)
        except Exception as exc:
            raise StackValidationError(f"Cannot open raster «{name}»:\n{exc}")
        if ds is None:
            raise StackValidationError(f"Cannot open raster «{name}» ({uri}).")

        info = {
            'cols': ds.RasterXSize,
            'rows': ds.RasterYSize,
            'gt':   ds.GetGeoTransform(),
            'wkt':  ds.GetProjection(),
            'bands': ds.RasterCount,
        }
        ds = None

        if info['bands'] > 1:
            warnings.append(
                f"«{name}» has {info['bands']} bands; only band 1 is read. "
                f"Split multi-band stacks into one raster per time step if "
                f"band 1 is not the intended layer.")

        if ref is None:
            ref, ref_name = info, name
            if not info['wkt']:
                raise StackValidationError(
                    f"«{name}» has no coordinate reference system.\n\n"
                    "Assign a CRS to every input raster before running MAST.")
            continue

        if (info['cols'], info['rows']) != (ref['cols'], ref['rows']):
            problems.append(
                f"  • {name}: grid {info['cols']}×{info['rows']} "
                f"≠ {ref['cols']}×{ref['rows']} of «{ref_name}»")
        elif not _gt_close(info['gt'], ref['gt']):
            problems.append(
                f"  • {name}: geotransform {tuple(round(v, 6) for v in info['gt'])} "
                f"≠ {tuple(round(v, 6) for v in ref['gt'])} of «{ref_name}»")
        if not _same_crs(info['wkt'], ref['wkt']):
            problems.append(
                f"  • {name}: CRS {describe_crs(info['wkt'])} "
                f"≠ {describe_crs(ref['wkt'])} of «{ref_name}»")

    if problems:
        raise StackValidationError(
            "The selected rasters are not on a common grid:\n\n"
            + "\n".join(problems)
            + "\n\nPixel [i, j] must refer to the same ground location in "
              "every time step. Reproject or resample the inputs onto a "
              "single grid (Raster ▸ Projections ▸ Warp, or gdalwarp -te -tr "
              "-t_srs) and run MAST again.")

    _log(f"  Grid            : {ref['rows']} rows × {ref['cols']} columns")
    _log(f"  CRS             : {describe_crs(ref['wkt'])}")
    _log(f"  Time steps      : {len(years)}  ({years[0]}–{years[-1]})")
    for w in warnings:
        _log(f"  ⚠ {w}")

    return {
        'geo_transform': ref['gt'],
        'projection':    ref['wkt'],
        'rows':          ref['rows'],
        'cols':          ref['cols'],
        'years':         years,
        'order':         order,
        'warnings':      warnings,
    }


def read_band(uri: str, name: str = "") -> np.ndarray:
    """
    Read band 1 of *uri* as float64 with every NoData representation mapped
    to ``NaN``.  A scale factor or offset stored with the band is applied, so
    the values are in the physical units QGIS displays.

    ``NaN`` is used as the single internal missing-value marker so that the
    analysis engine can treat gaps pairwise.  The declared NoData value, any
    embedded ``NaN``, and the plugin's own ``-9999`` sentinel are all folded
    into it.
    """
    ds = gdal.Open(uri)
    if ds is None:
        raise StackValidationError(f"Cannot open raster «{name or uri}».")
    band = ds.GetRasterBand(1)
    arr = band.ReadAsArray().astype(np.float64)
    nd = band.GetNoDataValue()
    scale = band.GetScale()
    offset = band.GetOffset()
    ds = None

    if nd is not None and np.isfinite(nd):
        arr[arr == nd] = np.nan
    arr[arr == NODATA_VALUE] = np.nan
    scale = 1.0 if scale in (None, 0) else float(scale)
    offset = 0.0 if offset is None else float(offset)
    if scale != 1.0 or offset != 0.0:
        arr = arr * scale + offset
    return arr


def write_geotiff(array: np.ndarray,
                  path: str,
                  geo_transform,
                  projection: str,
                  nodata: float = NODATA_VALUE,
                  description: str = "") -> None:
    """Write a single-band float32 GeoTIFF (LZW, tiled, floating-point predictor)."""
    arr = np.asarray(array, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, np.float32(nodata))
    rows, cols = arr.shape

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds = gdal.GetDriverByName('GTiff').Create(
        path, cols, rows, 1, gdal.GDT_Float32,
        options=['COMPRESS=LZW', 'PREDICTOR=3', 'TILED=YES'])
    ds.SetGeoTransform(geo_transform)
    ds.SetProjection(projection)
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(float(nodata))
    if description:
        band.SetDescription(description)
    band.WriteArray(arr)
    band.FlushCache()
    ds = None
