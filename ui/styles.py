# -*- coding: utf-8 -*-
"""
MAST — layer styling.

Builds :class:`QgsSingleBandPseudoColorRenderer` classifications directly
through the QGIS API rather than through the ``.qml`` files, so the class
breaks can follow the actual data range of each run.
"""

from __future__ import annotations

import numpy as np

from qgis.PyQt.QtGui import QColor
from qgis.core import (QgsColorRampShader, QgsRasterShader,
                       QgsSingleBandPseudoColorRenderer)

from ..core.constants import NODATA_VALUE


def valid_pixels(arr: np.ndarray, nodata: float = NODATA_VALUE) -> np.ndarray:
    """Finite, non-sentinel pixels of *arr* as a flat array."""
    a = np.asarray(arr)
    return a[np.isfinite(a) & (a != nodata)].ravel()


def _pct(arr: np.ndarray, p: float) -> float:
    return float(np.percentile(arr, p))


def _apply(layer, renderer):
    layer.setRenderer(renderer)
    layer.setScaleBasedVisibility(False)
    if hasattr(layer, 'styleChanged'):
        layer.styleChanged.emit()
    layer.triggerRepaint()


def _renderer(layer, items, interp=None):
    if interp is None:
        interp = QgsColorRampShader.Discrete
    fn = QgsColorRampShader()
    fn.setColorRampType(interp)
    fn.setClassificationMode(QgsColorRampShader.EqualInterval)
    fn.setColorRampItemList([
        QgsColorRampShader.ColorRampItem(v, c, l) for v, c, l in items])
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(fn)
    return QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)


def _diverging(layer, arr, neg_label, pos_label, pal_neg, pal_pos):
    """Ten-class symmetric classification scaled to the p2/p98 range."""
    v = valid_pixels(arr)
    if not len(v):
        return
    half = max(abs(_pct(v, 2)), abs(_pct(v, 98)))
    if half < 1e-12:
        half = 1.0
    lo, hi = -half, half
    b0, b1, b2, b3, b4 = lo, lo * .60, lo * .30, lo * .10, 0.0
    c0, c1, c2, c3, c4 = hi * .10, hi * .30, hi * .60, hi * .90, hi
    items = [
        (b1, QColor(pal_neg[0]), f'{b0:.4g} … {b1:.4g}  |  {neg_label} (very strong)'),
        (b2, QColor(pal_neg[1]), f'{b1:.4g} … {b2:.4g}  |  {neg_label} (strong)'),
        (b3, QColor(pal_neg[2]), f'{b2:.4g} … {b3:.4g}  |  {neg_label} (moderate)'),
        (b4, QColor(pal_neg[3]), f'{b3:.4g} … 0  |  {neg_label} (slight)'),
        (c0, QColor('#f7f7f7'), '≈ 0  |  No change'),
        (c1, QColor(pal_pos[0]), f'{c0:.4g} … {c1:.4g}  |  {pos_label} (slight)'),
        (c2, QColor(pal_pos[1]), f'{c1:.4g} … {c2:.4g}  |  {pos_label} (moderate)'),
        (c3, QColor(pal_pos[2]), f'{c2:.4g} … {c3:.4g}  |  {pos_label} (strong)'),
        (c4, QColor(pal_pos[3]), f'{c3:.4g} … {c4:.4g}  |  {pos_label} (very strong)'),
        (c4, QColor(pal_pos[4]), f'> {c3:.4g}  |  {pos_label} (maximum)'),
    ]
    _apply(layer, _renderer(layer, items))


# ── Individual products ──────────────────────────────────────────────────

def style_zscore(layer, arr):
    v = valid_pixels(arr)
    if not len(v):
        return
    lo, hi = _pct(v, 1), _pct(v, 99)
    items = []
    if lo < -2.58:
        items.append((-2.58, QColor('#053061'), 'Z < −2.58  |  Strong decrease'))
    if lo < -1.96:
        items.append((-1.96, QColor('#2166ac'), '−2.58 … −1.96  |  Decrease'))
    if lo < -1.28:
        items.append((-1.28, QColor('#74add1'), '−1.96 … −1.28  |  Weak decrease'))
    items.append((-0.00, QColor('#d1e5f0'), '−1.28 … 0  |  Non-significant decrease'))
    items.append((1.28, QColor('#fddbc7'), '0 … +1.28  |  Non-significant increase'))
    if hi > 1.28:
        items.append((1.96, QColor('#f4a582'), '+1.28 … +1.96  |  Weak increase'))
    if hi > 1.96:
        items.append((2.58, QColor('#d6604d'), '+1.96 … +2.58  |  Increase'))
    if hi > 2.58:
        items.append((max(hi, 2.58), QColor('#67001f'), 'Z > +2.58  |  Strong increase'))
    else:
        items[-1] = (max(hi, items[-1][0]), items[-1][1], items[-1][2])
    _apply(layer, _renderer(layer, items))


def style_pvalue_raw(layer, arr):
    """
    Raw p-values, deliberately styled as a *diagnostic* rather than as a
    significance map: the legend says so, because reading this layer as a map
    of significant pixels is the multiple-testing error the FDR layer exists
    to avoid.
    """
    v = valid_pixels(arr)
    if not len(v):
        return
    vmin = float(np.min(v))
    classes = [
        (0.001, QColor('#40004b'), 'p < 0.001  (uncorrected — diagnostic only)'),
        (0.010, QColor('#762a83'), 'p < 0.010  (uncorrected)'),
        (0.050, QColor('#9970ab'), 'p < 0.050  (uncorrected — ~5 % false by chance)'),
        (0.100, QColor('#f1a340'), 'p < 0.100  (uncorrected)'),
        (0.200, QColor('#fee0b6'), 'p < 0.200'),
        (0.500, QColor('#d9d9d9'), 'p < 0.500'),
        (1.000, QColor('#f7f7f7'), 'p ≤ 1.000'),
    ]
    items = [c for c in classes if c[0] > vmin] or [classes[-1]]
    _apply(layer, _renderer(layer, items))


def style_pvalue_fdr(layer, arr):
    """BH-adjusted p — this is the layer meant to be read as significance."""
    v = valid_pixels(arr)
    if not len(v):
        return
    vmin = float(np.min(v))
    classes = [
        (0.010, QColor('#00441b'), 'q ≤ 0.010  |  Significant  (FDR 1 %)  ★'),
        (0.050, QColor('#238b45'), 'q ≤ 0.050  |  Significant  (FDR 5 %)  ★'),
        (0.100, QColor('#74c476'), 'q ≤ 0.100  |  Suggestive  (FDR 10 %)'),
        (0.250, QColor('#c7e9c0'), 'q ≤ 0.250  |  Not significant'),
        (1.000, QColor('#f7f7f7'), 'q > 0.250  |  Not significant'),
    ]
    items = [c for c in classes if c[0] > vmin] or [classes[-1]]
    _apply(layer, _renderer(layer, items))


def style_slope(layer, arr):
    _diverging(layer, arr, 'Decrease', 'Increase',
               ['#543005', '#8c510a', '#bf812d', '#dfc27d', '#f6e8c3'],
               ['#c7eae5', '#80cdc1', '#35978f', '#01665e', '#003c30'])


def style_change(layer, arr):
    _diverging(layer, arr, 'Loss', 'Gain',
               ['#40004b', '#762a83', '#af8dc3', '#c2a5cf', '#e7d4e8'],
               ['#d9f0d3', '#a6dba0', '#5aae61', '#1b7837', '#00441b'])


def style_ols_slope(layer, arr):
    _diverging(layer, arr, 'OLS decrease', 'OLS increase',
               ['#003333', '#00695c', '#26a69a', '#80cbc4', '#b2dfdb'],
               ['#fff3e0', '#ffcc80', '#ffa726', '#ef6c00', '#bf360c'])


def style_ita_slope(layer, arr):
    _diverging(layer, arr, 'ITA decrease', 'ITA increase',
               ['#1a237e', '#283593', '#3949ab', '#7986cb', '#c5cae9'],
               ['#fce4ec', '#f48fb1', '#e91e63', '#ad1457', '#880e4f'])


def style_ensemble_slope(layer, arr):
    _diverging(layer, arr, 'Ensemble decrease', 'Ensemble increase',
               ['#1b0000', '#6a1b1b', '#b71c1c', '#e57373', '#ffcdd2'],
               ['#e8f5e9', '#a5d6a7', '#43a047', '#2e7d32', '#1b5e20'])


def style_cte_slope(layer, arr):
    _diverging(layer, arr, 'CTE decrease', 'CTE increase',
               ['#1a2000', '#33691e', '#558b2f', '#8bc34a', '#dcedc8'],
               ['#e0f7fa', '#4dd0e1', '#0097a7', '#006064', '#002b2e'])


def style_curvature(layer, arr):
    """Quadratic term: concave (decelerating) ↔ linear ↔ convex."""
    _diverging(layer, arr, 'Concave / decelerating', 'Convex / accelerating',
               ['#3f0d0d', '#8c2d04', '#cc4c02', '#fe9929', '#fee391'],
               ['#c6dbef', '#6baed6', '#2171b5', '#08519c', '#08306b'])


def style_autocorr(layer, arr):
    if not len(valid_pixels(arr)):
        return
    items = [
        (-0.50, QColor('#053061'), 'ρ₁ < −0.50  |  Strong negative'),
        (-0.30, QColor('#2166ac'), '−0.50 … −0.30  |  Moderate negative'),
        (-0.10, QColor('#92c5de'), '−0.30 … −0.10  |  Weak negative'),
        (0.10, QColor('#f7f7f7'), '−0.10 … +0.10  |  Uncorrelated'),
        (0.30, QColor('#f4a582'), '+0.10 … +0.30  |  Weak positive'),
        (0.50, QColor('#d6604d'), '+0.30 … +0.50  |  Moderate positive'),
        (1.00, QColor('#67001f'), 'ρ₁ > +0.50  |  Strong positive'),
    ]
    _apply(layer, _renderer(layer, items))


def style_inflation(layer, arr):
    if not len(valid_pixels(arr)):
        return
    items = [
        (1.001, QColor('#f7f7f7'), '= 1.00  |  No correction applied'),
        (1.250, QColor('#fee0b6'), '1.00 … 1.25  |  Slight inflation'),
        (1.750, QColor('#fdb863'), '1.25 … 1.75  |  Moderate inflation'),
        (2.500, QColor('#e08214'), '1.75 … 2.50  |  Strong inflation'),
        (99.00, QColor('#7f3b08'), '> 2.50  |  Very strong inflation'),
    ]
    _apply(layer, _renderer(layer, items))


def style_spread(layer, arr):
    """Ensemble spread — estimator disagreement."""
    v = valid_pixels(arr)
    if not len(v):
        return
    hi = max(_pct(v, 95), 1e-12)
    items = [
        (hi * 0.20, QColor('#f7fcf5'), f'0 … {hi*0.20:.3g}  |  Estimators agree'),
        (hi * 0.45, QColor('#c7e9c0'), f'{hi*0.20:.3g} … {hi*0.45:.3g}  |  Minor disagreement'),
        (hi * 0.70, QColor('#fdae6b'), f'{hi*0.45:.3g} … {hi*0.70:.3g}  |  Moderate disagreement'),
        (hi, QColor('#e6550d'), f'{hi*0.70:.3g} … {hi:.3g}  |  Strong disagreement'),
        (float(np.max(v)), QColor('#7f2704'),
         f'> {hi:.3g}  |  Not described by one monotonic slope'),
    ]
    _apply(layer, _renderer(layer, items))
