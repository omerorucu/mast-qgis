# -*- coding: utf-8 -*-
"""
MAST — Mann-Kendall And Sen's Slope Trend Analyzer
==================================================
Pixel-wise non-parametric trend analysis of raster time series for QGIS 4.

Author      : Ömer K. Örücü <omerorucu@sdu.edu.tr>
Institution : Süleyman Demirel University
Repository  : https://github.com/omerorucu/mast-qgis

Layout
------
``mast.core``  pure NumPy / SciPy / GDAL analysis; no QGIS or Qt import, so it
               is unit-testable outside QGIS (``python -m mast.tests.test_core``)

  constants.py  shared settings
  stats.py      Mann-Kendall, Theil-Sen, Hamed & Rao, ITA, curvature, BH-FDR
  rio.py        raster-stack validation and GeoTIFF output
  engine.py     chunked driver that produces every raster product

``mast.ui``    QGIS / Qt layer

  styles.py     layer classifications
  worker.py     background QThread worker
  dialog.py     main window
  viz.py        statistical visualisation window

This module keeps only the QGIS plugin wrapper.
"""

from qgis.PyQt.QtWidgets import QAction, QMessageBox

from .core.constants import PLUGIN_NAME, PLUGIN_TITLE, PLUGIN_VERSION
from .ui.dialog import MASTDialog, SCIPY_AVAILABLE


class MASTPlugin:
    """QGIS entry point — registers the menu action and toolbar button."""

    def __init__(self, iface):
        self.iface = iface
        self.action = None
        self.dialog = None

    def initGui(self):
        self.action = QAction(f"📈  {PLUGIN_NAME}", self.iface.mainWindow())
        self.action.setToolTip(
            f"{PLUGIN_NAME} {PLUGIN_VERSION}\n{PLUGIN_TITLE}\n"
            "Pixel-wise Mann-Kendall / Theil-Sen trend analysis with "
            "false discovery rate control")
        self.action.triggered.connect(self.run)
        self.iface.rasterMenu().addAction(self.action)
        self.iface.addRasterToolBarIcon(self.action)

    def unload(self):
        if self.action is not None:
            self.iface.rasterMenu().removeAction(self.action)
            self.iface.removeRasterToolBarIcon(self.action)
        if self.dialog is not None:
            try:
                self.dialog.close()
            except Exception:
                pass
            self.dialog = None

    def run(self):
        if not SCIPY_AVAILABLE:
            QMessageBox.critical(
                self.iface.mainWindow(),
                f"{PLUGIN_NAME} — Missing Dependencies",
                "MAST requires scipy and matplotlib.\n\n"
                "Install via the OSGeo4W Shell:\n"
                "  python -m pip install scipy matplotlib\n\n"
                "Restart QGIS after installation.")
            return
        # Reuse the window: a closed dialog keeps its raster selection and
        # settings (its result rasters are released on close).
        try:
            if self.dialog is not None and self.dialog.isVisible():
                self.dialog.raise_()
                self.dialog.activateWindow()
                return
        except RuntimeError:          # the C++ object is gone
            self.dialog = None
        if self.dialog is None:
            self.dialog = MASTDialog(parent=self.iface.mainWindow())
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()


def classFactory(iface):
    """Called by QGIS when the plugin is loaded."""
    return MASTPlugin(iface)
