# -*- coding: utf-8 -*-
"""MAST — main dialog."""

from __future__ import annotations

import datetime
import os
import re

from qgis.PyQt.QtCore import QCoreApplication, Qt, QThread
from qgis.PyQt.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QDoubleSpinBox, QFileDialog,
    QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget,
    QMessageBox, QProgressBar, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QTextEdit, QVBoxLayout)
from qgis.core import QgsProject, QgsRasterLayer

from ..core.constants import (DEFAULT_FDR_Q, DEFAULT_MIN_OBS,
                              ENSEMBLE_WEIGHTS, MIN_TIME_STEPS,
                              PLUGIN_NAME, PLUGIN_TITLE, PLUGIN_VERSION)
from . import styles
from .worker import MASTWorker

# SciPy and Matplotlib are hard requirements of the analysis and the
# visualisation window respectively.  Probe them by importing: a module can be
# installed yet unimportable, and only a real import catches that.
try:
    from scipy import stats as _scipy_stats
    import matplotlib as _matplotlib
    SCIPY_AVAILABLE = (_scipy_stats is not None) and (_matplotlib is not None)
except ImportError:
    SCIPY_AVAILABLE = False


#: (filename, layer name, style function, results key)
_LAYER_SPEC = [
    ('trend_map_zscore.tif', 'MK Z-score',
     styles.style_zscore, 'trend_map'),
    ('p_value_fdr.tif', 'p-value — BH adjusted  ★ read this one',
     styles.style_pvalue_fdr, 'p_fdr_map'),
    ('p_value.tif', 'p-value — raw (uncorrected)',
     styles.style_pvalue_raw, 'p_value_map'),
    ("sens_slope.tif", "Theil-Sen slope (units/yr)",
     styles.style_slope, 'slope_map'),
    ('total_change.tif', 'Total change (slope × record length)',
     styles.style_change, 'change_map'),
    ('autocorr_lag1.tif', 'Lag-1 rank ACF (detrended)',
     styles.style_autocorr, 'autocorr_map'),
    ('hr_inflation.tif', 'Hamed && Rao inflation factor',
     styles.style_inflation, 'hr_inflation_map'),
    ('ols_slope.tif', 'OLS slope (units/yr)',
     styles.style_ols_slope, 'ols_map'),
    ('ita_slope.tif', 'ITA slope (units/yr)',
     styles.style_ita_slope, 'ita_map'),
    ('ensemble_slope.tif', 'Ensemble slope (units/yr)',
     styles.style_ensemble_slope, 'ensemble_map'),
    ('ensemble_spread.tif', 'Ensemble spread (estimator disagreement)',
     styles.style_spread, 'ensemble_spread_map'),
    ('cte_slope.tif', 'Period-contrast slope (units/yr)',
     styles.style_cte_slope, 'cte_map'),
    ('cte_pvalue.tif', 'Period-contrast p-value (raw)',
     styles.style_pvalue_raw, 'cte_pvalue_map'),
    ('curvature.tif', 'Curvature (units/yr²)',
     styles.style_curvature, 'curvature_map'),
    ('curvature_pvalue.tif', 'Curvature p-value (raw)',
     styles.style_pvalue_raw, 'curvature_pvalue_map'),
]


class MASTDialog(QDialog):
    """Primary user interface for the MAST plugin."""

    def __init__(self, parent=None):
        super().__init__(parent)
        try:
            self.setWindowFlags(
                Qt.WindowType.Window
                | Qt.WindowType.WindowMinimizeButtonHint
                | Qt.WindowType.WindowMaximizeButtonHint
                | Qt.WindowType.WindowCloseButtonHint)
        except AttributeError:
            self.setWindowFlags(
                Qt.Window | Qt.WindowMinimizeButtonHint
                | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)

        self.setWindowTitle(f"{PLUGIN_NAME} {PLUGIN_VERSION} — {PLUGIN_TITLE}")
        self.setMinimumSize(980, 780)

        if not SCIPY_AVAILABLE:
            QMessageBox.critical(
                self, "Missing Dependencies",
                "MAST requires scipy and matplotlib.\n\n"
                "Install them via the OSGeo4W Shell:\n"
                "  python -m pip install scipy matplotlib\n\n"
                "Then restart QGIS.")
            return

        self.selected_rasters: list = []
        self.output_path: str = ""
        self.results: dict | None = None
        self._viz_dlg = None
        self._thread: QThread | None = None
        self._worker: MASTWorker | None = None

        self._build_ui()

    # ── UI construction ──────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout()

        # ── 1 · inputs ───────────────────────────────────────────────────
        grp1 = QGroupBox("1 · Time Series Raster Layers")
        lay1 = QVBoxLayout()

        info = QLabel(
            "Select rasters of the same variable at successive times "
            "(e.g. NDVI_2000 … NDVI_2024).\n"
            "All layers must share one CRS, extent and grid; this is verified "
            "before the run and a mismatch aborts it.\n"
            f"Missing observations are handled pixel-by-pixel, so a cloudy "
            f"date costs only the comparisons it touches.   "
            f"Minimum {MIN_TIME_STEPS} time steps.")
        info.setWordWrap(True)
        info.setStyleSheet("color:#1a237e; padding:8px; background:#e8eaf6; "
                           "border-radius:4px;")
        lay1.addWidget(info)

        row = QHBoxLayout()

        left = QVBoxLayout()
        left.addWidget(QLabel("Available Project Rasters:"))
        self.avail_list = QListWidget()
        self.avail_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self._load_project_rasters()
        left.addWidget(self.avail_list)

        file_row = QHBoxLayout()
        for label, tip, slot in [
            ("🔄  Refresh", "Reload the layer list from the QGIS project",
             self._load_project_rasters),
            ("📂  Select File(s)…", "Pick raster files from disk",
             self._add_from_files),
            ("🗂  Add from Folder…", "Scan a folder for raster files",
             self._add_from_folder),
        ]:
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            file_row.addWidget(b)
        left.addLayout(file_row)

        mid = QVBoxLayout()
        mid.addStretch()
        for label, slot in [("→  Add", self._add_rasters),
                            ("←  Remove", self._remove_rasters),
                            ("✕  Clear", self._clear_selection)]:
            b = QPushButton(label)
            b.clicked.connect(slot)
            mid.addWidget(b)
        mid.addStretch()

        right = QVBoxLayout()
        right.addWidget(QLabel("Selected Time Series  (Layer | Year):"))
        self.sel_table = QTableWidget()
        self.sel_table.setColumnCount(2)
        self.sel_table.setHorizontalHeaderLabels(["Raster Layer", "Year"])
        self.sel_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        self.sel_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents)
        self.sel_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        right.addWidget(self.sel_table)

        row.addLayout(left, 1)
        row.addLayout(mid, 0)
        row.addLayout(right, 1)
        lay1.addLayout(row)
        grp1.setLayout(lay1)
        root.addWidget(grp1)

        # ── 2 · output ───────────────────────────────────────────────────
        grp2 = QGroupBox("2 · Output")
        lay2 = QVBoxLayout()

        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("Output Directory:"))
        self.out_label = QLabel("— not selected —")
        self.out_label.setStyleSheet(
            "border:1px solid #bbb; padding:5px; background:white;")
        path_row.addWidget(self.out_label, 1)
        browse = QPushButton("📁  Browse …")
        browse.clicked.connect(self._browse_output)
        path_row.addWidget(browse)
        lay2.addLayout(path_row)

        opt_row = QHBoxLayout()
        self.chk_load = QCheckBox("Load output layers into QGIS")
        self.chk_load.setChecked(True)
        self.chk_viz = QCheckBox("Open visualisation after analysis")
        self.chk_viz.setChecked(True)
        opt_row.addWidget(self.chk_load)
        opt_row.addWidget(self.chk_viz)
        opt_row.addStretch()
        lay2.addLayout(opt_row)
        grp2.setLayout(lay2)
        root.addWidget(grp2)

        # ── 3 · statistical settings ─────────────────────────────────────
        grp3 = QGroupBox("3 · Statistical Settings")
        lay3 = QVBoxLayout()

        s1 = QHBoxLayout()
        s1.addWidget(QLabel("Minimum valid observations per pixel:"))
        self.spin_min_obs = QSpinBox()
        self.spin_min_obs.setRange(3, 200)
        self.spin_min_obs.setValue(DEFAULT_MIN_OBS)
        self.spin_min_obs.setFixedWidth(70)
        self.spin_min_obs.setToolTip(
            "Pixels with fewer non-missing observations than this are written "
            "as NoData.\n\n"
            "Missing values are removed PAIRWISE, not listwise: a gap costs "
            "only the\ncomparisons it touches, so a single cloudy date no "
            "longer discards the pixel.\n\n"
            "Below 5 observations the exact Mann-Kendall null distribution "
            "cannot\nproduce p < 0.05 for any series, so a lower setting "
            "yields slope maps\nwithout usable significance.")
        s1.addWidget(self.spin_min_obs)

        s1.addWidget(QLabel("     False discovery rate  q:"))
        self.spin_fdr = QDoubleSpinBox()
        self.spin_fdr.setRange(0.001, 0.500)
        self.spin_fdr.setDecimals(3)
        self.spin_fdr.setSingleStep(0.01)
        self.spin_fdr.setValue(DEFAULT_FDR_Q)
        self.spin_fdr.setFixedWidth(95)
        self.spin_fdr.setToolTip(
            "Benjamini-Hochberg (1995) false discovery rate.\n\n"
            "A pixel-wise significance map is a multiple-testing problem with "
            "one\nhypothesis per pixel: at raw alpha = 0.05 about one tested "
            "pixel in twenty\nlooks significant with no trend present at all. "
            "On a one-megapixel scene\nthat is ~50 000 spurious pixels.\n\n"
            "p_value_fdr.tif holds adjusted p-values (q-values). Reject where "
            "q <= this\nvalue and the expected share of false positives among "
            "the rejected pixels\nis bounded by it.\n\n"
            "p_value.tif is still written, but as a diagnostic — not as a map "
            "of\nsignificant pixels.")
        s1.addWidget(self.spin_fdr)
        s1.addStretch()
        lay3.addLayout(s1)

        self.chk_exact = QCheckBox(
            "Use the exact Mann-Kendall null distribution for short records")
        self.chk_exact.setChecked(True)
        self.chk_exact.setToolTip(
            "For untied, uncorrected pixels with at most 12 valid "
            "observations, take the\np-value from the exact permutation null "
            "distribution of S instead of the\nnormal approximation.\n\n"
            "The approximation is poor there. For a perfectly monotonic "
            "series it gives\n  n = 3 → p = 0.296   n = 4 → p = 0.089\n"
            "so no pixel can ever reach alpha = 0.05, whatever the data. The "
            "exact values\nare 0.333 and 0.083 — the honest answers, and the "
            "reason short records are\nallowed at all.")
        lay3.addWidget(self.chk_exact)

        self.chk_autocorr = QCheckBox(
            "Correct for serial correlation  (Hamed && Rao, 1998)")
        self.chk_autocorr.setChecked(False)
        self.chk_autocorr.setToolTip(
            "Inflates Var(S) by the Hamed & Rao factor derived from the rank "
            "autocorrelation\nfunction, and deflates the period-contrast "
            "Welch degrees of freedom to the\nlag-1 effective sample size.\n\n"
            "The autocorrelation is measured on the THEIL-SEN DETRENDED "
            "series, as the\npublished method specifies. Measured on the raw "
            "series the trend itself\ngenerates rank autocorrelation, so the "
            "inflation factor grows with the\nstrength of the trend and the "
            "correction then suppresses significance\nprecisely where a trend "
            "exists.\n\n"
            "Only lags outside the Anderson 95 % bounds contribute.\n"
            "Writes hr_inflation.tif so the size of the correction is "
            "visible.\n\n"
            "Reference: Hamed & Rao (1998), J. Hydrology 204, 182-196.")
        self.chk_autocorr.setStyleSheet("color:#6a1010; font-style:italic;")
        lay3.addWidget(self.chk_autocorr)

        # Methods
        m_row = QHBoxLayout()
        self.chk_ols = QCheckBox("OLS slope")
        self.chk_ols.setToolTip(
            "Ordinary least-squares slope, solved from the weighted normal "
            "equations so\nthat gaps drop out per pixel.\n\n"
            "slope = Cov(t, y) / Var(t), evaluated for every pixel in a "
            "single matrix pass.\n\n"
            "A useful contrast to Theil-Sen: OLS is efficient under Gaussian "
            "noise but\nsensitive to outliers, while Theil-Sen resists heavy "
            "contamination. Marked\ndisagreement between the two flags pixels "
            "driven by a few extreme dates.\n\n"
            "Output: ols_slope.tif")
        m_row.addWidget(self.chk_ols)

        self.chk_ita = QCheckBox("ITA  (Şen 2012)")
        self.chk_ita.setToolTip(
            "Innovative Trend Analysis: the two half-periods are matched "
            "quantile against\nquantile and the median paired difference is "
            "divided by the time separation\nof the half-period centroids, "
            "giving units per year.\n\n"
            "That divisor is what makes the result a rate. Without it the "
            "quantity is a\nlevel difference accumulated over half the record "
            "— larger than the per-year\nslope by a factor of about n/2 — "
            "which could not be compared with or\naveraged against the Sen "
            "and OLS slopes. For a perfectly linear series\nthis definition "
            "returns the true slope exactly.\n\n"
            "ITA is sensitive to change confined to the low or high part of "
            "the\ndistribution, which the rank tests average over.\n\n"
            "Output: ita_slope.tif")
        m_row.addWidget(self.chk_ita)

        self.chk_ensemble = QCheckBox("Ensemble  (Sen + OLS + ITA)")
        self.chk_ensemble.setToolTip(
            "Weighted mean of the three slope estimators, all in units per "
            "year.\n\n"
            "Also writes ensemble_spread.tif — the max-min of the three. "
            "Agreement means\nthe trend description does not depend on the "
            "estimator; disagreement marks\npixels not adequately described "
            "by a single monotonic slope.\n\n"
            "Enabling this computes OLS and ITA automatically.")
        m_row.addWidget(self.chk_ensemble)

        self.chk_cte = QCheckBox("Period contrast (CTE)")
        self.chk_cte.setToolTip(
            "Contrast of the two half-period means, divided by the separation "
            "of their\ncentroids, with a Welch two-sample test.\n\n"
            "Reported as a descriptive complement rather than as an "
            "independent published\nestimator: it is a plain two-sample mean "
            "contrast, and because it uses only\nthe two period means it "
            "cannot distinguish a steady trend from a single\nstep change.\n\n"
            "The Welch test assumes independence within each half; enable the "
            "serial\ncorrelation option to deflate its degrees of freedom to "
            "the effective\nsample size.\n\n"
            "Outputs: cte_slope.tif, cte_pvalue.tif")
        m_row.addWidget(self.chk_cte)

        self.chk_curv = QCheckBox("Curvature (trend shape)")
        self.chk_curv.setToolTip(
            "Quadratic term c of y = a + b·t + c·t², with a t-test, solved in "
            "closed form.\n\n"
            "c > 0 marks an accelerating or upward-reversing trajectory, "
            "c < 0 a\ndecelerating one; a non-significant c says the record is "
            "adequately\ndescribed by a single monotonic slope.\n\n"
            "Read it together with ensemble_spread.tif: significant curvature "
            "and wide\nestimator disagreement point at the same thing — a "
            "record that no single\nslope summarises well.\n\n"
            "The p-value is uncorrected; apply the same multiple-testing "
            "caution as to\np_value.tif.\n\n"
            "Outputs: curvature.tif, curvature_pvalue.tif")
        m_row.addWidget(self.chk_curv)
        m_row.addStretch()
        lay3.addLayout(m_row)

        # Ensemble weights
        w_row = QHBoxLayout()
        w_row.addWidget(QLabel("Ensemble weights:"))
        self.spin_w_sen = QDoubleSpinBox()
        self.spin_w_ols = QDoubleSpinBox()
        self.spin_w_ita = QDoubleSpinBox()
        for lbl, spin, val in [("Sen", self.spin_w_sen, ENSEMBLE_WEIGHTS[0]),
                               ("OLS", self.spin_w_ols, ENSEMBLE_WEIGHTS[1]),
                               ("ITA", self.spin_w_ita, ENSEMBLE_WEIGHTS[2])]:
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.05)
            spin.setValue(val)
            spin.setFixedWidth(95)
            spin.setToolTip(f"Weight of the {lbl} slope in the ensemble")
            w_row.addWidget(QLabel(lbl))
            w_row.addWidget(spin)
        note = QLabel("  (auto-normalised; all three are units yr⁻¹)")
        note.setStyleSheet("color:#777; font-style:italic; font-size:9pt;")
        w_row.addWidget(note)
        w_row.addStretch()
        lay3.addLayout(w_row)

        grp3.setLayout(lay3)
        root.addWidget(grp3)

        # ── 4 · actions ──────────────────────────────────────────────────
        act = QHBoxLayout()
        self.run_btn = QPushButton("▶  Run MAST Analysis")
        self.run_btn.setStyleSheet(
            "background:#2e7d32; color:white; font-weight:bold; "
            "padding:10px; border-radius:4px;")
        self.run_btn.clicked.connect(self._run)
        act.addWidget(self.run_btn)

        self.viz_btn = QPushButton("📊  Open Visualisation")
        self.viz_btn.setEnabled(False)
        self.viz_btn.clicked.connect(self._show_viz)
        act.addWidget(self.viz_btn)
        root.addLayout(act)

        self.progress = QProgressBar()
        root.addWidget(self.progress)

        # ── 5 · log ──────────────────────────────────────────────────────
        grp5 = QGroupBox("4 · Analysis Log")
        lay5 = QVBoxLayout()
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(190)
        self.log_box.setFontFamily("Courier New")
        lay5.addWidget(self.log_box)

        lb = QHBoxLayout()
        lb.addStretch()
        b = QPushButton("💾  Save Log")
        b.setToolTip("Save the log to a text file (also auto-saved to the "
                     "output directory).")
        b.clicked.connect(self._save_log)
        lb.addWidget(b)
        c = QPushButton("🗑  Clear Log")
        c.clicked.connect(self.log_box.clear)
        lb.addWidget(c)
        lay5.addLayout(lb)
        grp5.setLayout(lay5)
        root.addWidget(grp5)

        self.setLayout(root)

    # ── input helpers ────────────────────────────────────────────────────

    def _load_project_rasters(self):
        self.avail_list.clear()
        for layer in QgsProject.instance().mapLayers().values():
            if isinstance(layer, QgsRasterLayer):
                self.avail_list.addItem(layer.name())

    @staticmethod
    def _raster_extensions():
        return ('.tif', '.tiff', '.img', '.vrt', '.adf', '.nc',
                '.hdf', '.h5', '.jp2', '.ecw', '.ers', '.asc')

    @staticmethod
    def _guess_year(name: str) -> int:
        m = re.findall(r'\b(1[89]\d{2}|20\d{2})\b', name)
        return int(m[0]) if m else 2000

    def _used_years(self) -> set:
        return {r['year'] for r in self.selected_rasters}

    def _ask_year(self, label: str) -> int | None:
        """Prompt for a year, refusing duplicates up front."""
        guess = self._guess_year(label)
        used = self._used_years()
        while guess in used:
            guess += 1
        while True:
            year, ok = QInputDialog.getInt(
                self, "Assign Year", f"Year for «{label}»:", guess, 1800, 2200)
            if not ok:
                return None
            if year in self._used_years():
                QMessageBox.warning(
                    self, "Duplicate Year",
                    f"Year {year} is already assigned to another raster.\n\n"
                    "Each time step needs a distinct label — the Theil-Sen "
                    "and OLS slopes divide by the time difference between "
                    "observations.")
                guess = year + 1
                continue
            return year

    def _add_paths(self, paths: list, source: str):
        added = 0
        for path in paths:
            name = os.path.basename(path)
            if any(r.get('path') == path for r in self.selected_rasters):
                continue
            layer = QgsRasterLayer(path, name)
            if not layer.isValid():
                QMessageBox.warning(self, "Invalid File",
                                    f"Could not open:\n{path}")
                continue
            year = self._ask_year(name)
            if year is None:
                continue
            self.selected_rasters.append(
                {'name': name, 'path': path, 'layer': layer, 'year': year})
            added += 1
        if added:
            self._refresh_table()
            self._log(f"  {added} file(s) added ({source}).")

    def _add_from_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Raster Files", "",
            "Raster files (*.tif *.tiff *.img *.vrt *.nc *.hdf *.h5 "
            "*.jp2 *.ecw *.ers *.asc);;All files (*.*)")
        if paths:
            self._add_paths(paths, "from disk")

    def _add_from_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Raster Folder")
        if not folder:
            return
        ext = self._raster_extensions()
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                       if os.path.splitext(f)[1].lower() in ext)
        if not files:
            QMessageBox.information(
                self, "No Files Found",
                f"No supported raster files in:\n{folder}")
            return
        self._add_paths(files, f"from {folder}")

    def _add_rasters(self):
        for item in self.avail_list.selectedItems():
            name = item.text()
            if any(r['name'] == name and 'path' not in r
                   for r in self.selected_rasters):
                continue
            matches = QgsProject.instance().mapLayersByName(name)
            if not matches:
                continue
            year = self._ask_year(name)
            if year is None:
                continue
            self.selected_rasters.append(
                {'name': name, 'layer': matches[0], 'year': year})
        self._refresh_table()

    def _remove_rasters(self):
        rows = sorted({i.row() for i in self.sel_table.selectedIndexes()},
                      reverse=True)
        ordered = sorted(self.selected_rasters, key=lambda x: x['year'])
        for r in rows:
            if 0 <= r < len(ordered):
                self.selected_rasters.remove(ordered[r])
        self._refresh_table()

    def _clear_selection(self):
        self.selected_rasters = []
        self._refresh_table()

    def _refresh_table(self):
        self.sel_table.setRowCount(0)
        for r in sorted(self.selected_rasters, key=lambda x: x['year']):
            row = self.sel_table.rowCount()
            self.sel_table.insertRow(row)
            self.sel_table.setItem(row, 0, QTableWidgetItem(r['name']))
            self.sel_table.setItem(row, 1, QTableWidgetItem(str(r['year'])))

    def _browse_output(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Directory")
        if folder:
            self.output_path = folder
            self.out_label.setText(folder)

    def _log(self, msg: str):
        self.log_box.append(msg)
        QCoreApplication.processEvents()

    def _save_log(self, *, path: str = ""):
        text = self.log_box.toPlainText()
        if not text.strip():
            if not path:
                QMessageBox.information(self, "Empty Log", "Nothing to save.")
            return ""
        if not path:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            default = os.path.join(self.output_path or "",
                                   f"mast_analysis_log_{ts}.txt")
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Analysis Log", default,
                "Text files (*.txt);;All files (*.*)")
            if not path:
                return ""
        try:
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(text)
            if not path.endswith("_auto.txt"):
                QMessageBox.information(self, "Log Saved", f"Saved to:\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "Save Failed", f"Could not save:\n{exc}")
            return ""
        return path

    # ── run ──────────────────────────────────────────────────────────────

    def _run(self):
        if len(self.selected_rasters) < MIN_TIME_STEPS:
            QMessageBox.warning(
                self, "Insufficient Input",
                f"Select at least {MIN_TIME_STEPS} raster layers.\n\n"
                "Below five observations the exact Mann-Kendall null "
                "distribution cannot produce a two-tailed p-value under 0.05 "
                "for any series, so the test cannot detect a trend however "
                "strong it is.")
            return
        if not self.output_path:
            QMessageBox.warning(self, "No Output Directory",
                                "Select an output directory before running.")
            return

        ordered = sorted(self.selected_rasters, key=lambda x: x['year'])
        run_ens = self.chk_ensemble.isChecked()

        params = {
            'rasters': [(r['year'], r['name'],
                         r['layer'].dataProvider().dataSourceUri())
                        for r in ordered],
            'output_path': self.output_path,
            'min_obs': self.spin_min_obs.value(),
            'fdr_q': self.spin_fdr.value(),
            'use_exact': self.chk_exact.isChecked(),
            'apply_autocorr': self.chk_autocorr.isChecked(),
            'run_ols': self.chk_ols.isChecked() or run_ens,
            'run_ita': self.chk_ita.isChecked() or run_ens,
            'run_ensemble': run_ens,
            'run_cte': self.chk_cte.isChecked(),
            'run_curvature': self.chk_curv.isChecked(),
            'weights': (self.spin_w_sen.value(), self.spin_w_ols.value(),
                        self.spin_w_ita.value()),
            'load_layers': self.chk_load.isChecked(),
            'show_viz': self.chk_viz.isChecked(),
        }

        self.run_btn.setEnabled(False)
        self.viz_btn.setEnabled(False)
        self.progress.setValue(0)
        self.log_box.clear()

        try:
            if self._thread is not None and self._thread.isRunning():
                self._thread.quit()
                self._thread.wait(3000)
        except RuntimeError:
            pass
        self._thread = None
        self._worker = None

        self._worker = MASTWorker(params)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished_signal.connect(self._thread.quit)
        self._worker.error_signal.connect(self._thread.quit)
        self._thread.finished.connect(self._on_thread_finished)
        self._worker.log_signal.connect(self.log_box.append)
        self._worker.progress_signal.connect(self.progress.setValue)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.error_signal.connect(self._on_error)
        self._thread.start()

    def _on_thread_finished(self):
        try:
            if self._thread is not None:
                self._thread.deleteLater()
        except RuntimeError:
            pass
        self._thread = None
        self._worker = None

    def _on_error(self, message: str, tb: str):
        self._log(f"\n  ERROR: {message}")
        if tb:
            self._log(tb)
        QMessageBox.critical(self, "MAST — Analysis Error", message)
        self.run_btn.setEnabled(True)

    def _on_finished(self, results: dict):
        out = results.pop('_output_path')
        load_layers = results.pop('_load_layers')
        show_viz = results.pop('_show_viz')
        results.pop('_geo_transform', None)
        results.pop('_projection', None)
        self.results = results

        if load_layers:
            self._log("\n  Loading output layers into QGIS …")
            for fname, lname, style_fn, key in _LAYER_SPEC:
                arr = results.get(key)
                fpath = os.path.join(out, fname)
                if arr is None or not os.path.exists(fpath):
                    continue
                layer = QgsRasterLayer(fpath, f"{lname}  [MAST]")
                if not layer.isValid():
                    self._log(f"    ✗ {lname}  [invalid layer]")
                    continue
                registered = QgsProject.instance().addMapLayer(layer)
                try:
                    style_fn(registered, arr)
                    self._log(f"    ✓ {lname}")
                except Exception as exc:
                    self._log(f"    ✓ {lname}  [style error: {exc}]")

        self.progress.setValue(100)
        self.viz_btn.setEnabled(True)
        self.run_btn.setEnabled(True)

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._save_log(path=os.path.join(
            out, f"mast_analysis_log_{ts}_auto.txt"))

        st = results['statistics']
        n_test = st['tested_pixels']
        msg = (
            f"{PLUGIN_NAME} {PLUGIN_VERSION} finished.\n\n"
            f"Tested pixels        : {n_test:,}\n"
            f"  with gaps (kept)   : {st['pixels_with_gaps']:,}\n"
            f"  constant series    : {st['constant_pixels']:,}\n\n"
            f"Significant at raw α = 0.05 : "
            f"{st['increasing_trend_raw'] + st['decreasing_trend_raw']:,}\n"
            f"Significant at FDR q ≤ {st['fdr_q']:g}   : "
            f"{st['increasing_trend'] + st['decreasing_trend']:,}\n"
            f"  increasing : {st['increasing_trend']:,}\n"
            f"  decreasing : {st['decreasing_trend']:,}\n\n"
            f"About {0.05 * n_test:,.0f} pixels would look significant at raw "
            f"α = 0.05\nwith no trend present at all — interpret "
            f"p_value_fdr.tif, not p_value.tif.\n\n"
            f"Output directory:\n{out}")
        if results.get('warnings'):
            msg += "\n\nWarnings:\n" + "\n".join(
                f"  • {w}" for w in results['warnings'])
        QMessageBox.information(self, "MAST — Analysis Complete", msg)

        if show_viz:
            self._show_viz()

    def _show_viz(self):
        if not self.results:
            return
        from .viz import MASTVisualisationDialog
        if self._viz_dlg is not None:
            try:
                self._viz_dlg.close()
            except Exception:
                pass
            self._viz_dlg = None
        dlg = MASTVisualisationDialog(self.results, self.output_path,
                                      parent=None)
        try:
            dlg.destroyed.connect(lambda: setattr(self, '_viz_dlg', None))
        except Exception:
            pass
        self._viz_dlg = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def closeEvent(self, event):
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(5000)
        if self._viz_dlg is not None:
            try:
                self._viz_dlg.close()
            except Exception:
                pass
            self._viz_dlg = None
        super().closeEvent(event)
