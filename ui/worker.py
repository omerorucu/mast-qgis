# -*- coding: utf-8 -*-
"""
MAST — background analysis worker.

All heavy computation runs here inside a :class:`QThread` so the QGIS UI stays
responsive.  Every UI value is read on the main thread and handed over in the
``params`` dict; the worker touches no widget.
"""

from __future__ import annotations

import traceback

import numpy as np
from qgis.PyQt.QtCore import QObject, pyqtSignal

from ..core.engine import run_analysis, correlation_matrix
from ..core.rio import read_band, validate_stack, StackValidationError


class MASTWorker(QObject):
    """Runs :func:`mast.core.engine.run_analysis` off the UI thread."""

    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str, str)

    def __init__(self, params: dict):
        super().__init__()
        self.p = params

    def _log(self, msg=""):
        self.log_signal.emit(str(msg))

    def _progress(self, v):
        self.progress_signal.emit(int(v))

    def run(self):
        p = self.p
        out = p['output_path']
        try:
            self._log("=" * 66)
            self._log("  Validating raster stack …")

            info = validate_stack(p['rasters'], log=self._log)
            years = info['years']
            order = info['order']

            self._log("\n  Reading rasters …")
            arrays = []
            for k, idx in enumerate(order):
                year, name, uri = p['rasters'][idx]
                arr = read_band(uri, name)
                gaps = int(np.count_nonzero(~np.isfinite(arr)))
                arrays.append(arr)
                self._log(f"    ✓ {year}  {name}"
                          + (f"   [{gaps:,} missing pixels]" if gaps else ""))
                self._progress(2 + 8 * (k + 1) / len(order))

            results = run_analysis(
                arrays, years, out,
                info['geo_transform'], info['projection'],
                min_obs=p['min_obs'],
                apply_autocorr=p['apply_autocorr'],
                use_exact=p['use_exact'],
                fdr_q=p['fdr_q'],
                run_ols=p['run_ols'],
                run_ita=p['run_ita'],
                run_ensemble=p['run_ensemble'],
                run_cte=p['run_cte'],
                run_curvature=p['run_curvature'],
                ensemble_weights=p['weights'],
                log_func=self._log,
                progress_func=self._progress,
            )

            cm = correlation_matrix(results)
            if cm is not None:
                self._log(f"  Correlation matrix : {len(cm['labels'])}× "
                          f"({', '.join(cm['labels'])})")
            results['corr_matrix'] = cm
            results['arrays'] = arrays
            results['warnings'] = info['warnings']
            results['_geo_transform'] = info['geo_transform']
            results['_projection'] = info['projection']
            results['_output_path'] = out
            results['_load_layers'] = p['load_layers']
            results['_show_viz'] = p['show_viz']
            self._progress(95)
            self.finished_signal.emit(results)

        except StackValidationError as exc:
            self.error_signal.emit(str(exc), "")
        except Exception as exc:
            self.error_signal.emit(str(exc), traceback.format_exc())
