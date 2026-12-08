# -*- coding: utf-8 -*-
"""
End-to-end tests for the MAST engine and raster-stack validation.

Needs GDAL in addition to NumPy and SciPy, but still no QGIS or Qt.

    python -m mast.tests.test_engine
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest

import numpy as np
from osgeo import gdal, osr

from ..core.engine import run_analysis, AnalysisCancelled
from ..core.rio import StackValidationError, validate_stack, read_band

gdal.UseExceptions()

EPSG_A, EPSG_B = 32636, 4326


def _wkt(epsg: int) -> str:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    return srs.ExportToWkt()


def _write(path, arr, gt=(500000.0, 30.0, 0.0, 4100000.0, 0.0, -30.0),
           epsg=EPSG_A, nodata=-9999.0):
    rows, cols = arr.shape
    ds = gdal.GetDriverByName('GTiff').Create(path, cols, rows, 1,
                                              gdal.GDT_Float32)
    ds.SetGeoTransform(gt)
    ds.SetProjection(_wkt(epsg))
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(nodata)
    b.WriteArray(np.where(np.isfinite(arr), arr, nodata).astype(np.float32))
    b.FlushCache()
    ds = None


class _TempDir(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mast_test_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _stack(self, arrays, years, **kw):
        entries = []
        for a, y in zip(arrays, years):
            p = os.path.join(self.tmp, f"r_{y}.tif")
            _write(p, a, **kw)
            entries.append((y, os.path.basename(p), p))
        return entries


class TestValidation(_TempDir):

    def test_accepts_consistent_stack(self):
        arrays = [np.full((6, 7), float(k)) for k in range(8)]
        entries = self._stack(arrays, range(2000, 2008))
        info = validate_stack(entries)
        self.assertEqual(info['rows'], 6)
        self.assertEqual(info['cols'], 7)
        self.assertEqual(info['years'], list(range(2000, 2008)))

    def test_rejects_too_few_steps(self):
        entries = self._stack([np.zeros((4, 4))] * 3, [2000, 2001, 2002])
        with self.assertRaises(StackValidationError) as cm:
            validate_stack(entries)
        self.assertIn("At least", str(cm.exception))

    def test_rejects_duplicate_years(self):
        entries = self._stack([np.zeros((4, 4))] * 6,
                              [2000, 2001, 2001, 2003, 2004, 2005])
        with self.assertRaises(StackValidationError) as cm:
            validate_stack(entries)
        self.assertIn("Duplicate year", str(cm.exception))

    def test_rejects_grid_mismatch(self):
        """WHY: a misaligned stack is plausible-looking and undetectable later."""
        entries = self._stack([np.zeros((5, 5))] * 5, range(2000, 2005))
        odd = os.path.join(self.tmp, "odd.tif")
        _write(odd, np.zeros((9, 9)))
        entries.append((2005, "odd.tif", odd))
        with self.assertRaises(StackValidationError) as cm:
            validate_stack(entries)
        self.assertIn("common grid", str(cm.exception))

    def test_rejects_geotransform_mismatch(self):
        entries = self._stack([np.zeros((5, 5))] * 5, range(2000, 2005))
        shifted = os.path.join(self.tmp, "shift.tif")
        _write(shifted, np.zeros((5, 5)),
               gt=(500900.0, 30.0, 0.0, 4100000.0, 0.0, -30.0))
        entries.append((2005, "shift.tif", shifted))
        with self.assertRaises(StackValidationError) as cm:
            validate_stack(entries)
        self.assertIn("geotransform", str(cm.exception))

    def test_rejects_crs_mismatch(self):
        entries = self._stack([np.zeros((5, 5))] * 5, range(2000, 2005))
        other = os.path.join(self.tmp, "wgs.tif")
        _write(other, np.zeros((5, 5)), epsg=EPSG_B)
        entries.append((2005, "wgs.tif", other))
        with self.assertRaises(StackValidationError) as cm:
            validate_stack(entries)
        self.assertIn("CRS", str(cm.exception))

    def test_warns_on_uneven_spacing(self):
        entries = self._stack([np.zeros((4, 4))] * 6,
                              [2000, 2001, 2002, 2003, 2004, 2010])
        info = validate_stack(entries)
        self.assertTrue(any('Unevenly spaced' in w for w in info['warnings']))

    def test_nodata_becomes_nan(self):
        a = np.array([[1.0, -9999.0], [3.0, 4.0]])
        p = os.path.join(self.tmp, 'nd.tif')
        _write(p, a)
        got = read_band(p)
        self.assertTrue(np.isnan(got[0, 1]))
        self.assertEqual(got[1, 1], 4.0)

    def test_scale_and_offset_are_applied(self):
        a = np.array([[100.0, -9999.0], [300.0, 400.0]])
        p = os.path.join(self.tmp, 'sc.tif')
        _write(p, a)
        ds = gdal.Open(p, gdal.GA_Update)
        ds.GetRasterBand(1).SetScale(0.01)
        ds.GetRasterBand(1).SetOffset(-1.0)
        ds = None
        got = read_band(p)
        self.assertTrue(np.isnan(got[0, 1]))      # NoData before scaling
        self.assertAlmostEqual(got[1, 1], 3.0)


class TestEngine(_TempDir):

    def _run(self, arrays, years, **kw):
        entries = self._stack(arrays, years)
        info = validate_stack(entries)
        data = [read_band(p) for _, _, p in
                [entries[i] for i in info['order']]]
        out = os.path.join(self.tmp, 'out')
        return run_analysis(data, info['years'], out,
                            info['geo_transform'], info['projection'],
                            **kw), out

    def test_recovers_known_slope(self):
        years = list(range(2000, 2020))
        rng = np.random.default_rng(0)
        truth = np.linspace(-0.1, 0.1, 25).reshape(5, 5)
        arrays = [truth * (y - 2000) + rng.normal(0, 0.01, (5, 5))
                  for y in years]
        res, out = self._run(arrays, years, run_ols=True, run_ita=True,
                             run_ensemble=True, run_curvature=True,
                             log_func=None)
        for key in ('slope_map', 'ols_map', 'ita_map', 'ensemble_map'):
            got = res[key]
            np.testing.assert_allclose(got, truth, atol=0.01,
                                       err_msg=f"{key} off")
        self.assertTrue(os.path.exists(os.path.join(out, 'ols_slope.tif')))
        self.assertFalse(os.path.exists(os.path.join(out, 'rf_slope.tif')))

    def test_total_change_is_slope_times_span(self):
        years = list(range(2000, 2012))
        arrays = [np.full((4, 4), 0.5 * (y - 2000)) for y in years]
        res, _ = self._run(arrays, years)
        np.testing.assert_allclose(res['slope_map'], 0.5, atol=1e-5)
        np.testing.assert_allclose(res['change_map'], 0.5 * 11, atol=1e-4)

    def test_gaps_are_retained(self):
        """WHY: one missing date must not discard the pixel."""
        years = list(range(2000, 2012))
        arrays = [np.full((3, 3), 0.25 * (y - 2000)) for y in years]
        arrays[5][1, 1] = np.nan          # one gap at the centre pixel
        arrays[2][0, 0] = np.nan
        res, _ = self._run(arrays, years, min_obs=5)
        self.assertTrue(np.isfinite(res['slope_map'][1, 1]))
        self.assertAlmostEqual(float(res['slope_map'][1, 1]), 0.25, places=4)
        self.assertEqual(res['statistics']['pixels_with_gaps'], 2)
        self.assertEqual(res['statistics']['nodata_pixels'], 0)

    def test_min_obs_drops_sparse_pixels(self):
        years = list(range(2000, 2012))
        arrays = [np.full((3, 3), 0.25 * (y - 2000)) for y in years]
        for k in range(9):                 # leave the centre with 3 obs
            arrays[k][1, 1] = np.nan
        res, _ = self._run(arrays, years, min_obs=5)
        self.assertFalse(np.isfinite(res['slope_map'][1, 1]))
        self.assertEqual(res['statistics']['nodata_pixels'], 1)

    def test_fdr_is_stricter_than_raw(self):
        rng = np.random.default_rng(3)
        years = list(range(2000, 2016))
        arrays = [rng.normal(0, 1.0, (60, 60)) for _ in years]   # pure null
        res, out = self._run(arrays, years)
        st = res['statistics']
        raw = st['increasing_trend_raw'] + st['decreasing_trend_raw']
        fdr = st['increasing_trend'] + st['decreasing_trend']
        self.assertGreater(raw, 50)        # ~5 % of 3600 under the null
        self.assertLess(fdr, raw)
        self.assertLessEqual(fdr, 10)
        self.assertTrue(os.path.exists(os.path.join(out, 'p_value_fdr.tif')))
        q = res['p_fdr_map']
        p = res['p_value_map']
        good = np.isfinite(p) & np.isfinite(q)
        self.assertTrue(np.all(q[good] >= p[good] - 1e-6))

    def test_constant_pixels_reported_not_tested(self):
        years = list(range(2000, 2012))
        arrays = [np.full((4, 4), 0.3 * (y - 2000)) for y in years]
        for a in arrays:
            a[0, 0] = 7.0                  # constant series
        res, _ = self._run(arrays, years)
        st = res['statistics']
        self.assertEqual(st['constant_pixels'], 1)
        self.assertEqual(st['tested_pixels'], 15)
        self.assertEqual(res['trend_map'][0, 0], 0.0)
        self.assertEqual(res['p_value_map'][0, 0], 1.0)

    def test_chunking_matches_single_pass(self):
        rng = np.random.default_rng(5)
        years = list(range(2000, 2014))
        arrays = [rng.normal(0, 1, (20, 20)) + 0.05 * (y - 2000)
                  for y in years]
        a, _ = self._run(arrays, years, run_ols=True, run_ita=True,
                         chunk_pixels=10_000)
        b, _ = self._run(arrays, years, run_ols=True, run_ita=True,
                         chunk_pixels=37)
        for key in ('trend_map', 'p_value_map', 'slope_map', 'ols_map',
                    'ita_map', 'autocorr_map'):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-5, atol=1e-6,
                                       err_msg=f"{key} chunk-dependent")

    def test_hr_correction_does_not_destroy_clean_trend(self):
        """
        WHY: the correction must not cost power when there is nothing to
        correct.

        With independent noise and a real trend, enabling Hamed & Rao must
        leave the detection rate essentially unchanged.
        """
        rng = np.random.default_rng(7)
        years = list(range(2000, 2020))
        arrays = [0.05 * (y - 2000) + rng.normal(0, 0.3, (40, 40))
                  for y in years]
        plain, _ = self._run(arrays, years, apply_autocorr=False)
        corr, _ = self._run(arrays, years, apply_autocorr=True)
        n_plain = (plain['statistics']['increasing_trend_raw']
                   + plain['statistics']['decreasing_trend_raw'])
        n_corr = (corr['statistics']['increasing_trend_raw']
                  + corr['statistics']['decreasing_trend_raw'])
        self.assertGreater(n_plain, 1000)
        self.assertGreater(n_corr, 0.85 * n_plain)

    def test_json_report_is_complete(self):
        years = list(range(2000, 2012))
        arrays = [np.full((4, 4), 0.3 * (y - 2000)) for y in years]
        _, out = self._run(arrays, years, run_ols=True, run_ita=True,
                           run_ensemble=True, run_cte=True,
                           run_curvature=True)
        with open(os.path.join(out, 'statistics.json'), encoding='utf-8') as f:
            rep = json.load(f)
        for key in ('tested_pixels', 'fdr_q', 'methods', 'raster_statistics',
                    'interpretation_note', 'pixels_with_gaps'):
            self.assertIn(key, rep)
        self.assertIn('Benjamini-Hochberg', rep['methods']['multiple_testing'])
        self.assertIn('pairwise', rep['methods']['missing_data'])

    def test_hr_correction_is_the_default(self):
        years = list(range(2000, 2012))
        arrays = [np.full((4, 4), 0.3 * (y - 2000)) for y in years]
        res, out = self._run(arrays, years)
        self.assertTrue(res['statistics']['autocorr_correction'])
        self.assertTrue(os.path.exists(os.path.join(out, 'hr_inflation.tif')))

    def test_report_summarises_every_written_layer(self):
        rng = np.random.default_rng(3)
        years = list(range(2000, 2016))
        arrays = [0.2 * (y - 2000) + rng.normal(0, 1, (5, 5)) for y in years]
        _, out = self._run(arrays, years, run_cte=True, run_curvature=True)
        with open(os.path.join(out, 'statistics.json'), encoding='utf-8') as f:
            rep = json.load(f)
        stem = {'trend_map_zscore': 'zscore'}
        tifs = [f[:-4] for f in os.listdir(out) if f.endswith('.tif')]
        for t in tifs:
            self.assertIn(stem.get(t, t), rep['raster_statistics'], t)
        # only the estimators that ran are described
        self.assertIn('cte', rep['methods'])
        self.assertIn('curvature', rep['methods'])
        self.assertNotIn('ita', rep['methods'])
        self.assertNotIn('ols_slope', rep['raster_statistics'])

    def test_leftover_files_are_flagged(self):
        years = list(range(2000, 2012))
        arrays = [np.full((4, 4), 0.3 * (y - 2000)) for y in years]
        self._run(arrays, years, run_curvature=True)
        res, out = self._run(arrays, years)
        self.assertIn('curvature.tif', res['stale_files'])
        with open(os.path.join(out, 'statistics.json'), encoding='utf-8') as f:
            rep = json.load(f)
        self.assertIn('curvature.tif', rep['files_not_from_this_run'])

    def test_cancel_stops_before_writing(self):
        years = list(range(2000, 2012))
        arrays = [np.full((4, 4), 0.3 * (y - 2000)) for y in years]
        with self.assertRaises(AnalysisCancelled):
            self._run(arrays, years, cancel_func=lambda: True)
        out = os.path.join(self.tmp, 'out')
        self.assertFalse(os.path.exists(os.path.join(out, 'statistics.json')))

    def test_outputs_carry_crs_and_nodata(self):
        years = list(range(2000, 2012))
        arrays = [np.full((4, 4), 0.3 * (y - 2000)) for y in years]
        arrays[0][3, 3] = np.nan
        for a in arrays[1:6]:
            a[3, 3] = np.nan
        _, out = self._run(arrays, years, min_obs=8)
        ds = gdal.Open(os.path.join(out, 'sens_slope.tif'))
        self.assertEqual(ds.GetRasterBand(1).GetNoDataValue(), -9999.0)
        srs = osr.SpatialReference()
        srs.ImportFromWkt(ds.GetProjection())
        self.assertEqual(srs.GetAuthorityCode(None), str(EPSG_A))
        arr = ds.GetRasterBand(1).ReadAsArray()
        self.assertEqual(float(arr[3, 3]), -9999.0)
        ds = None


if __name__ == '__main__':
    unittest.main(verbosity=2)
