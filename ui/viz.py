# -*- coding: utf-8 -*-
"""MAST — tabbed statistical visualisation window."""

from __future__ import annotations

import os

import numpy as np
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel,
                                 QMessageBox, QPushButton, QTabWidget,
                                 QVBoxLayout, QWidget)

from ..core.constants import PLUGIN_NAME, PLUGIN_VERSION

import matplotlib
try:
    matplotlib.use('qtagg')
except Exception:
    pass
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure                              # noqa: E402
import matplotlib.patches as mpatches                             # noqa: E402


class MASTVisualisationDialog(QDialog):
    """Modeless, resizable, one tab per product."""

    def __init__(self, results: dict, output_path: str = "", parent=None):
        super().__init__(parent)
        try:
            self.setWindowFlags(
                Qt.WindowType.Window
                | Qt.WindowType.WindowMinimizeButtonHint
                | Qt.WindowType.WindowMaximizeButtonHint
                | Qt.WindowType.WindowCloseButtonHint)
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except AttributeError:
            self.setWindowFlags(
                Qt.Window | Qt.WindowMinimizeButtonHint
                | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
            self.setAttribute(Qt.WA_DeleteOnClose, True)

        self.setWindowTitle(
            f"{PLUGIN_NAME} {PLUGIN_VERSION} — Statistical Visualisation")
        self.results = results
        self.output_path = output_path
        self._tab_meta: list = []
        self._figs: dict = {}

        self.resize(1040, 780)
        self.setMinimumSize(800, 580)
        self._build_ui()

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _valid(arr):
        if arr is None:
            return np.array([])
        a = np.asarray(arr)
        return a[np.isfinite(a)].ravel()

    @staticmethod
    def _style_ax(ax):
        ax.tick_params(labelsize=10)
        for sp in ax.spines.values():
            sp.set_linewidth(0.8)
            sp.set_color('#333333')

    def _hist(self, fig, arr, *, colour, xlabel, title, unit_note=""):
        ax = fig.add_subplot(111)
        v = self._valid(arr)
        if len(v):
            ax.hist(v, bins=100, color=colour, edgecolor='none', alpha=0.82)
            ax.axvline(0, color='#c62828', ls='--', lw=2.0, label='Zero')
            med = float(np.median(v))
            ax.axvline(med, color='#00695c', ls='--', lw=2.0,
                       label=f'Median = {med:.5g}')
            ax.legend(fontsize=8, framealpha=0.9, edgecolor='#ccc')
            ax.text(0.02, 0.97,
                    f"n = {len(v):,}\nMin  = {np.min(v):.5g}\n"
                    f"Max  = {np.max(v):.5g}\nMean = {np.mean(v):.5g}\n"
                    f"Std  = {np.std(v):.5g}" + unit_note,
                    transform=ax.transAxes, fontsize=8, va='top',
                    family='monospace',
                    bbox=dict(boxstyle='round,pad=0.4', fc='#fffde7',
                              alpha=0.88, ec='#e0e0e0'))
            ax.grid(True, alpha=0.3, linewidth=0.6, axis='y')
        ax.set_xlabel(xlabel, fontsize=11, fontweight='bold')
        ax.set_ylabel('Pixel Count', fontsize=11, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
        self._style_ax(ax)

    # ── build ────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout()
        root.setContentsMargins(6, 6, 6, 6)
        self.tab_widget = QTabWidget()
        self.tab_widget.setDocumentMode(True)
        root.addWidget(self.tab_widget)

        bar = QHBoxLayout()
        ref = QPushButton("⟳  Refresh")
        ref.clicked.connect(self._plot_all)
        bar.addWidget(ref)
        bar.addStretch()
        bar.addWidget(QLabel("Format:"))
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["PNG (300 DPI)", "PNG (600 DPI)",
                                 "JPG (300 DPI)", "JPG (600 DPI)"])
        self.fmt_combo.setFixedWidth(160)
        bar.addWidget(self.fmt_combo)
        cur = QPushButton("💾  Save Active Tab")
        cur.setStyleSheet("background:#0277bd; color:white; font-weight:bold;"
                          " padding:7px 12px; border-radius:4px;")
        cur.clicked.connect(self._save_current)
        bar.addWidget(cur)
        allb = QPushButton("💾  Save All Tabs")
        allb.setStyleSheet("background:#1b5e20; color:white; font-weight:bold;"
                           " padding:7px 12px; border-radius:4px;")
        allb.clicked.connect(self._save_all)
        bar.addWidget(allb)
        root.addLayout(bar)
        self.setLayout(root)

        self._register_tabs()
        self._plot_all()

    def _register_tabs(self):
        r = self.results
        meta = [
            ("Time Series", "timeseries", self._panel_timeseries),
            ("Significance", "significance", self._panel_significance),
            ("Trend Direction", "trend_pie", self._panel_trend_pie),
            ("Z-Score", "zscore", self._panel_zscore),
            ("Theil-Sen Slope", "sen_slope", self._panel_sen),
            ("Residual ACF", "acf", self._panel_acf),
        ]
        if r.get('ols_map') is not None:
            meta.append(("OLS Slope", "ols_slope", self._panel_ols))
        if r.get('ita_map') is not None:
            meta.append(("ITA Slope", "ita_slope", self._panel_ita))
        if r.get('cte_map') is not None:
            meta.append(("Period Contrast", "cte_slope", self._panel_cte))
        if r.get('curvature_map') is not None:
            meta.append(("Curvature", "curvature", self._panel_curvature))
        if r.get('ensemble_spread_map') is not None:
            meta.append(("Estimator Agreement", "spread", self._panel_spread))
        if r.get('corr_matrix') is not None:
            meta.append(("Correlation", "corr_matrix", self._panel_corr))
        n_est = sum(r.get(k) is not None for k in
                    ('ols_map', 'ita_map', 'ensemble_map', 'cte_map'))
        if n_est >= 1:              # Theil-Sen plus at least one other
            meta.append(("Method Comparison", "comparison",
                         self._panel_compare))
        self._tab_meta = meta

        for title, _stem, _fn in meta:
            w = QWidget()
            lay = QVBoxLayout(w)
            lay.setContentsMargins(0, 0, 0, 0)
            self.tab_widget.addTab(w, title)

    def _make_tab(self, stem: str):
        if stem in self._figs:
            return self._figs[stem]
        fig = Figure(figsize=(9.0, 6.0), dpi=96)
        canvas = FigureCanvasQTAgg(fig)
        canvas.setMinimumSize(700, 480)
        self._figs[stem] = (fig, canvas)
        return fig, canvas

    def _plot_all(self):
        for idx, (title, stem, draw_fn) in enumerate(self._tab_meta):
            fig, canvas = self._make_tab(stem)
            fig.clear()
            try:
                draw_fn(fig)
            except Exception as exc:
                ax = fig.add_subplot(111)
                ax.text(0.5, 0.5, f"Render error:\n{exc}", ha='center',
                        va='center', transform=ax.transAxes, color='red',
                        fontsize=10, wrap=True)
            # Lay the panels out first; the logo is a free-floating axes that
            # tight_layout cannot account for, so it is added afterwards.
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            self._draw_logo(fig)
            canvas.draw()
            w = self.tab_widget.widget(idx)
            if w is not None and w.layout() is not None \
                    and w.layout().count() == 0:
                w.layout().addWidget(canvas)

    # ── panels ───────────────────────────────────────────────────────────

    def _panel_timeseries(self, fig):
        from scipy import stats as sp
        ax = fig.add_subplot(111)
        years = self.results['years']
        ts = self.results.get('timeseries') or {}
        means = ts.get('mean') or []
        if not means:
            ax.text(0.5, 0.5, 'Per-date summaries not available.',
                    ha='center', va='center', transform=ax.transAxes)
            return
        counts = ts.get('valid_count') or []
        full = ts.get('mean_complete') or []
        n_full = int(ts.get('complete_pixels', 0))

        ax.plot(years, means, 'o-', lw=2.5, ms=7, color='#1565c0',
                label='Regional mean (all valid pixels of each date)',
                markerfacecolor='white', markeredgewidth=2.0)
        ok = np.isfinite(means)
        yv = np.asarray(years, dtype=float)[ok]
        mv = np.asarray(means, dtype=float)[ok]
        if len(yv) >= 3:
            sl, ic, rr, *_ = sp.linregress(yv, mv)
            ax.plot(years, [sl * y + ic for y in years], '--',
                    color='#c62828', lw=1.8,
                    label=f'OLS: {sl:+.4g} yr⁻¹  (R² = {rr ** 2:.3f})')
        # With gaps the set of pixels behind each date differs; the mean over
        # the pixels valid at every date is a fixed set and shows whether the
        # gaps move the curve.
        if len(set(counts)) > 1 and n_full > 0 and np.all(np.isfinite(full)):
            ax.plot(years, full, 's--', lw=1.4, ms=4, color='#455a64',
                    label=f'Mean of pixels valid at every date '
                          f'(n = {n_full:,})')
        ax.set_xlabel('Year', fontsize=11, fontweight='bold')
        ax.set_ylabel('Mean Value', fontsize=11, fontweight='bold')
        ax.set_title('Regional Mean Time Series', fontsize=13,
                     fontweight='bold', pad=10)
        ax.legend(fontsize=9, framealpha=0.9, edgecolor='#cccccc')
        ax.grid(True, alpha=0.3, linewidth=0.6)

        if len(set(counts)) > 1:
            ax2 = ax.twinx()
            ax2.bar(years, counts, alpha=0.12, color='#607d8b', width=0.6)
            ax2.set_ylabel('Valid pixels per date', fontsize=9,
                           color='#607d8b')
            ax2.tick_params(labelsize=8, colors='#607d8b')
        self._style_ax(ax)

    def _panel_significance(self, fig):
        """Raw versus FDR-adjusted p — the multiple-testing panel."""
        st = self.results['statistics']
        p = self._valid(self.results.get('p_value_map'))
        q = self._valid(self.results.get('p_fdr_map'))

        ax1 = fig.add_subplot(121)
        if len(p):
            ax1.hist(p, bins=50, range=(0, 1), color='#9970ab',
                     edgecolor='none', alpha=0.85)
            ax1.axvline(0.05, color='#c62828', ls='--', lw=2.0,
                        label='α = 0.05')
            ax1.axhline(len(p) / 50.0, color='#333', ls=':', lw=1.4,
                        label='Uniform null expectation')
            # Where BH actually cut: the largest raw p that survived.
            if len(q) == len(p):
                rejected = q <= st.get('fdr_q', 0.05)
                if rejected.any():
                    crit = float(np.max(p[rejected]))
                    ax1.axvline(crit, color='#238b45', ls='-', lw=2.0,
                                label=f'BH cut-off  p ≤ {crit:.2g}')
            ax1.legend(fontsize=8)
        ax1.set_xlabel('Raw p-value', fontsize=10, fontweight='bold')
        ax1.set_ylabel('Pixel Count', fontsize=10, fontweight='bold')
        ax1.set_title('Raw p — NOT a significance map', fontsize=11,
                      fontweight='bold')
        self._style_ax(ax1)

        ax2 = fig.add_subplot(122)
        n_test = max(st.get('tested_pixels', len(p)), 1)
        raw_n = st.get('increasing_trend_raw', 0) + st.get(
            'decreasing_trend_raw', 0)
        fdr_n = st.get('increasing_trend', 0) + st.get('decreasing_trend', 0)
        exp_false = 0.05 * n_test
        bars = ax2.bar(
            ['Raw α = 0.05', 'Expected\nfalse positives',
             f"FDR q ≤ {st.get('fdr_q', 0.05):g}"],
            [raw_n, exp_false, fdr_n],
            color=['#9970ab', '#c62828', '#238b45'], alpha=0.88,
            edgecolor='white')
        for b, v in zip(bars, [raw_n, exp_false, fdr_n]):
            ax2.text(b.get_x() + b.get_width() / 2, v,
                     f'{v:,.0f}', ha='center', va='bottom',
                     fontsize=9, fontweight='bold')
        # headroom so that the note box does not cover the bar labels
        ax2.set_ylim(0, 1.45 * max(raw_n, exp_false, fdr_n, 1))
        ax2.set_ylabel('Pixels declared significant', fontsize=10,
                       fontweight='bold')
        ax2.set_title('Multiple testing over '
                      f'{n_test:,} pixels', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3, linewidth=0.6, axis='y')
        ax2.text(0.5, 0.97,
                 "One hypothesis per pixel: at raw α = 0.05 roughly one\n"
                 "tested pixel in twenty looks significant under the null.\n"
                 "Interpret p_value_fdr.tif.",
                 transform=ax2.transAxes, fontsize=8, ha='center', va='top',
                 bbox=dict(boxstyle='round,pad=0.4', fc='#fff3e0',
                           alpha=0.92, ec='#ffcc80'))
        self._style_ax(ax2)

    def _panel_trend_pie(self, fig):
        ax = fig.add_subplot(111)
        st = self.results['statistics']
        raw = [(st['increasing_trend'], 'Increasing', '#2e7d32', 0.06),
               (st['decreasing_trend'], 'Decreasing', '#c62828', 0.06),
               (st['no_trend'], 'No trend', '#757575', 0.0)]
        flt = [x for x in raw if x[0] > 0]
        if flt:
            sz, lb, co, ex = zip(*flt)
            tot = float(sum(sz))
            # Small slices are labelled in the legend only, so that their
            # labels cannot overlap.
            ax.pie(sz, explode=ex, colors=co, startangle=90,
                   autopct=lambda pc: f'{pc:.1f} %' if pc >= 4 else '',
                   pctdistance=0.72, textprops={'fontsize': 10},
                   wedgeprops={'linewidth': 0.8, 'edgecolor': 'white'})
            ax.legend([f'{l}: {s:,} pixels  ({100 * s / tot:.2f} %)'
                       for s, l in zip(sz, lb)],
                      loc='upper left', bbox_to_anchor=(0.80, 1.0),
                      fontsize=9, frameon=False)
            ax.set_aspect('equal')
        ax.set_title(
            f"Trend Direction — FDR controlled at q ≤ {st.get('fdr_q', 0.05):g}",
            fontsize=13, fontweight='bold', pad=10)

    def _panel_zscore(self, fig):
        ax = fig.add_subplot(111)
        v = self._valid(self.results['trend_map'])
        if len(v):
            ax.hist(v, bins=100, color='#1565c0', edgecolor='none', alpha=0.80)
            ax.axvline(0, color='#c62828', ls='--', lw=2.0, label='Z = 0')
            ax.axvline(-1.96, color='#e65100', ls=':', lw=1.5,
                       label='Z = ±1.96 (raw α = 0.05)')
            ax.axvline(1.96, color='#e65100', ls=':', lw=1.5)
            # where Benjamini-Hochberg actually cut: smallest |Z| rejected
            z_all = np.asarray(self.results['trend_map'], dtype=float)
            q_all = self.results.get('p_fdr_map')
            if q_all is not None:
                q_all = np.asarray(q_all, dtype=float)
                rej = np.isfinite(z_all) & np.isfinite(q_all) & \
                    (q_all <= self.results['statistics'].get('fdr_q', 0.05))
                if rej.any():
                    zc = float(np.min(np.abs(z_all[rej])))
                    ax.axvline(-zc, color='#238b45', ls='-', lw=1.6,
                               label=f'BH cut-off |Z| = {zc:.3f}')
                    ax.axvline(zc, color='#238b45', ls='-', lw=1.6)
            ax.axvline(float(np.median(v)), color='#00695c', ls='--', lw=2.0,
                       label=f'Median = {np.median(v):.3f}')
            ax.legend(fontsize=8, framealpha=0.9, edgecolor='#ccc')
            ax.text(0.02, 0.97,
                    f"n = {len(v):,}\nMean = {np.mean(v):.3f}\n"
                    f"Std  = {np.std(v):.3f}",
                    transform=ax.transAxes, fontsize=8, va='top',
                    family='monospace',
                    bbox=dict(boxstyle='round,pad=0.4', fc='#fffde7',
                              alpha=0.85, ec='#e0e0e0'))
            ax.grid(True, alpha=0.3, linewidth=0.6, axis='y')
        ax.set_xlabel('Z-Score', fontsize=11, fontweight='bold')
        ax.set_ylabel('Pixel Count', fontsize=11, fontweight='bold')
        ax.set_title('Mann-Kendall Z-Score Distribution', fontsize=13,
                     fontweight='bold', pad=10)
        self._style_ax(ax)

    def _panel_sen(self, fig):
        self._hist(fig, self.results['slope_map'], colour='#e65100',
                   xlabel="Theil-Sen slope  (units yr⁻¹)",
                   title="Theil-Sen Slope Distribution")

    def _panel_acf(self, fig):
        ax = fig.add_subplot(111)
        v = self._valid(self.results.get('autocorr_map'))
        on = self.results['statistics'].get('autocorr_correction', False)
        if len(v):
            ax.hist(v, bins=60, color='#6a1b9a', edgecolor='none', alpha=0.80)
            ax.axvline(0, color='#c62828', ls='--', lw=2.0, label='ρ₁ = 0')
            ax.axvline(float(np.median(v)), color='#00695c', ls='--', lw=2.0,
                       label=f'Median = {np.median(v):.3f}')
            ax.legend(fontsize=8, framealpha=0.9, edgecolor='#ccc')
            ax.text(0.02, 0.97,
                    f"n = {len(v):,}\nMean = {np.mean(v):.3f}\n"
                    f"H&R correction = {'ON' if on else 'OFF'}",
                    transform=ax.transAxes, fontsize=8, va='top',
                    family='monospace',
                    bbox=dict(boxstyle='round,pad=0.4', fc='#f3e5f5',
                              alpha=0.9, ec='#ce93d8'))
            ax.grid(True, alpha=0.3, linewidth=0.6, axis='y')
        ax.set_xlabel('Lag-1 Spearman rank ACF of the detrended series (ρ₁)',
                      fontsize=10, fontweight='bold')
        ax.set_ylabel('Pixel Count', fontsize=11, fontweight='bold')
        ax.set_title('Residual Autocorrelation\n'
                     '(measured after removing the Theil-Sen trend, as '
                     'Hamed & Rao 1998 specify)',
                     fontsize=11.5, fontweight='bold', pad=10)
        self._style_ax(ax)

    def _panel_ols(self, fig):
        self._hist(fig, self.results['ols_map'], colour='#00695c',
                   xlabel='OLS slope  (units yr⁻¹)',
                   title='Ordinary Least-Squares Slope Distribution')

    def _panel_ita(self, fig):
        self._hist(fig, self.results['ita_map'], colour='#6a1b9a',
                   xlabel='ITA slope  (units yr⁻¹)',
                   title='ITA Slope Distribution  (Şen 2012, rate-normalised)',
                   unit_note="\n\nNormalised by the half-period\n"
                             "centroid separation → units/yr,\n"
                             "commensurate with Sen and OLS.")

    def _panel_cte(self, fig):
        self._hist(fig, self.results['cte_map'], colour='#0097a7',
                   xlabel='Period-contrast slope  (units yr⁻¹)',
                   title='Two-Period Mean Contrast')

    def _panel_curvature(self, fig):
        ax1 = fig.add_subplot(121)
        c = self._valid(self.results['curvature_map'])
        if len(c):
            ax1.hist(c, bins=90, color='#2171b5', edgecolor='none', alpha=0.85)
            ax1.axvline(0, color='#c62828', ls='--', lw=2.0, label='Linear')
            ax1.legend(fontsize=8)
            ax1.grid(True, alpha=0.3, linewidth=0.6, axis='y')
        ax1.set_xlabel('Quadratic term c  (units yr⁻²)', fontsize=10,
                       fontweight='bold')
        ax1.set_ylabel('Pixel Count', fontsize=10, fontweight='bold')
        ax1.set_title('Trend Shape', fontsize=11, fontweight='bold')
        self._style_ax(ax1)

        ax2 = fig.add_subplot(122)
        # Whether c accelerates or decelerates a trend depends on the trend's
        # direction, so c is combined with the sign of the Theil-Sen slope.
        # The three rasters are compared pixel by pixel on a common mask.
        cm = self.results.get('curvature_map')
        pm = self.results.get('curvature_pvalue_map')
        sm = self.results.get('slope_map')
        if cm is not None and pm is not None and sm is not None:
            cf = np.asarray(cm, dtype=float).ravel()
            pf = np.asarray(pm, dtype=float).ravel()
            sf = np.asarray(sm, dtype=float).ravel()
            ok = np.isfinite(cf) & np.isfinite(pf) & np.isfinite(sf)
            cf, pf, sf = cf[ok], pf[ok], sf[ok]
            sig = pf < 0.05
            up, dn = sf > 0, sf < 0
            cls = [
                ('Accelerating\nincrease', sig & up & (cf > 0), '#08519c'),
                ('Decelerating\nincrease', sig & up & (cf < 0), '#6baed6'),
                ('Single slope\n(c not signif.)', ~sig, '#bdbdbd'),
                ('Decelerating\ndecrease', sig & dn & (cf > 0), '#fd8d3c'),
                ('Accelerating\ndecrease', sig & dn & (cf < 0), '#a63603'),
            ]
            vals = [int(np.count_nonzero(m)) for _, m, _ in cls]
            bars = ax2.bar([n for n, _, _ in cls], vals,
                           color=[k for _, _, k in cls],
                           alpha=0.88, edgecolor='white')
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v, f'{v:,}',
                         ha='center', va='bottom', fontsize=8,
                         fontweight='bold')
            ax2.set_ylim(0, 1.40 * max(max(vals), 1))
            ax2.tick_params(axis='x', labelsize=7.5)
            ax2.text(0.5, 0.97,
                     "Curvature p < 0.05, uncorrected; direction from the\n"
                     "sign of the Theil-Sen slope. A single monotonic slope\n"
                     "describes the grey class adequately.",
                     transform=ax2.transAxes, fontsize=8, ha='center',
                     va='top', bbox=dict(boxstyle='round,pad=0.4',
                                         fc='#e3f2fd', alpha=0.9,
                                         ec='#90caf9'))
            ax2.grid(True, alpha=0.3, linewidth=0.6, axis='y')
        ax2.set_ylabel('Pixel Count', fontsize=10, fontweight='bold')
        ax2.set_title('Departure from a Single Slope', fontsize=11,
                      fontweight='bold')
        self._style_ax(ax2)

    def _panel_spread(self, fig):
        ax = fig.add_subplot(111)
        s = self._valid(self.results['ensemble_spread_map'])
        e = self._valid(self.results.get('ensemble_map'))
        if len(s):
            ax.hist(s, bins=100, color='#e6550d', edgecolor='none', alpha=0.82)
            med = float(np.median(s))
            ax.axvline(med, color='#00695c', ls='--', lw=2.0,
                       label=f'Median spread = {med:.5g}')
            ax.legend(fontsize=8, framealpha=0.9)
            note = ""
            if len(e):
                scale = float(np.median(np.abs(e)))
                if scale > 1e-30:
                    note = (f"\nMedian spread / median |slope|\n"
                            f"  = {med / scale:.2f}")
            ax.text(0.98, 0.80,
                    f"n = {len(s):,}\nMax = {np.max(s):.5g}" + note
                    + "\n\nSmall spread → the trend\n"
                      "description does not depend\n"
                      "on the estimator chosen.",
                    transform=ax.transAxes, fontsize=8, va='top', ha='right',
                    family='monospace',
                    bbox=dict(boxstyle='round,pad=0.4', fc='#fff3e0',
                              alpha=0.9, ec='#ffcc80'))
            ax.grid(True, alpha=0.3, linewidth=0.6, axis='y')
        ax.set_xlabel('max − min of Sen / OLS / ITA  (units yr⁻¹)',
                      fontsize=11, fontweight='bold')
        ax.set_ylabel('Pixel Count', fontsize=11, fontweight='bold')
        ax.set_title('Estimator Agreement', fontsize=13, fontweight='bold',
                     pad=10)
        self._style_ax(ax)

    def _panel_corr(self, fig):
        cm = self.results.get('corr_matrix')
        ax = fig.add_subplot(111)
        if cm is None:
            ax.text(0.5, 0.5, 'Correlation matrix not available.',
                    ha='center', va='center', transform=ax.transAxes)
            return
        labels, mat = cm['labels'], cm['matrix']
        k = len(labels)
        im = ax.imshow(mat, vmin=-1, vmax=1, cmap='RdYlGn', aspect='auto')
        fig.colorbar(im, ax=ax, shrink=0.8, label='Pearson r')
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels(labels, fontsize=10, rotation=30, ha='right')
        ax.set_yticklabels(labels, fontsize=10)
        for i in range(k):
            for j in range(k):
                v = mat[i, j]
                txt = 'n/a' if np.isnan(v) else f'{v:.3f}'
                clr = '#888' if np.isnan(v) else (
                    'white' if abs(v) > 0.6 else '#222')
                ax.text(j, i, txt, ha='center', va='center', fontsize=9,
                        fontweight='bold', color=clr)
        ax.set_title('Pairwise Pearson Correlation — Slope Estimators',
                     fontsize=13, fontweight='bold', pad=10)
        self._style_ax(ax)

    def _panel_compare(self, fig):
        ax = fig.add_subplot(111)
        specs = [("Theil-Sen", 'slope_map', '#e65100'),
                 ("OLS", 'ols_map', '#00695c'),
                 ("ITA\n(Şen 2012)", 'ita_map', '#6a1b9a'),
                 ("Ensemble", 'ensemble_map', '#1565c0'),
                 ("Period\ncontrast", 'cte_map', '#0097a7')]
        labels, meds, colours = [], [], []
        for name, key, colour in specs:
            v = self._valid(self.results.get(key))
            if len(v):
                labels.append(name)
                meds.append(float(np.median(v)))
                colours.append(colour)
        if labels:
            x = np.arange(len(labels))
            bars = ax.bar(x, meds, color=colours, alpha=0.85,
                          edgecolor='white', linewidth=0.8)
            ax.axhline(0, color='#333', lw=1.2)
            for b, v in zip(bars, meds):
                ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.5g}',
                        ha='center', va='bottom' if v >= 0 else 'top',
                        fontsize=9, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=10)
            ax.grid(True, alpha=0.3, linewidth=0.6, axis='y')
        ax.set_ylabel('Median slope  (units yr⁻¹)', fontsize=11,
                      fontweight='bold')
        ax.set_title('Multi-Method Slope Comparison\n'
                     '(every estimator shown is a rate in units per year)',
                     fontsize=12, fontweight='bold', pad=10)
        self._style_ax(ax)

    # ── logo ─────────────────────────────────────────────────────────────

    def _draw_logo(self, fig):
        la = fig.add_axes([0.004, 0.950, 0.086, 0.044])
        la.set_xlim(0, 10)
        la.set_ylim(0, 10)
        la.axis('off')
        la.set_clip_on(False)
        la.add_patch(mpatches.FancyBboxPatch(
            (0.15, 0.15), 9.70, 9.70, boxstyle="round,pad=0.6",
            facecolor='#0d1b5e', edgecolor='#4a90d9', linewidth=1.0,
            zorder=1, transform=la.transData, clip_on=False))
        la.plot([0.9, 1.7, 2.5, 3.3], [3.0, 4.8, 4.0, 6.8], '-',
                color='#64b5f6', lw=0.9, zorder=3, solid_capstyle='round',
                clip_on=False)
        la.plot([0.9, 1.7, 2.5, 3.3], [3.0, 4.8, 4.0, 6.8], 'o',
                color='#90caf9', ms=1.6, zorder=4, clip_on=False)
        la.text(6.7, 5.0, 'MAST', ha='center', va='center', fontsize=7.0,
                fontweight='bold', color='#ffffff', zorder=5, clip_on=False,
                transform=la.transData)

    # ── saving ───────────────────────────────────────────────────────────

    def _save_current(self):
        idx = self.tab_widget.currentIndex()
        if idx < 0 or idx >= len(self._tab_meta):
            return
        title, stem, _ = self._tab_meta[idx]
        if stem in self._figs:
            self._save_one(self._figs[stem][0], stem, title)

    def _save_dir(self):
        """The run's output folder, or one folder asked for once."""
        save_dir = self.output_path
        if not save_dir or not os.path.isdir(save_dir):
            from qgis.PyQt.QtWidgets import QFileDialog
            save_dir = QFileDialog.getExistingDirectory(
                self, "Select Folder to Save Charts")
        return save_dir or None

    def _save_all(self):
        save_dir = self._save_dir()
        if not save_dir:
            return
        saved = []
        for title, stem, _ in self._tab_meta:
            if stem not in self._figs:
                continue
            path = self._save_one(self._figs[stem][0], stem, title,
                                  silent=True, save_dir=save_dir)
            if path:
                saved.append(os.path.basename(path))
        if saved:
            QMessageBox.information(
                self, "All Tabs Saved",
                f"Saved {len(saved)} file(s):\n\n"
                + "\n".join(f"  • {s}" for s in saved)
                + f"\n\nFolder:\n{save_dir}")

    def _save_one(self, fig, stem, title, *, silent=False, save_dir=None):
        fmt = self.fmt_combo.currentText()
        ext = 'png' if fmt.startswith('PNG') else 'jpg'
        dpi = 600 if '600' in fmt else 300
        if save_dir is None:
            save_dir = self._save_dir()
            if not save_dir:
                return None
        out_path = os.path.join(save_dir, f"mast_{stem}.{ext}")
        kw = dict(dpi=dpi, bbox_inches='tight', facecolor='white',
                  edgecolor='none', format=ext)
        if ext == 'png':
            kw['metadata'] = {
                'Title': f'MAST {PLUGIN_VERSION} — {title}',
                'Software': f'MAST {PLUGIN_VERSION}'}
        fig.savefig(out_path, **kw)
        if not silent:
            QMessageBox.information(
                self, "Chart Saved",
                f"Saved ({ext.upper()}, {dpi} DPI):\n\n{out_path}")
        return out_path
