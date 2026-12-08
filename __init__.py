# -*- coding: utf-8 -*-
"""
MAST — Mann-Kendall And Sen's Slope Trend Analyzer
==================================================
A QGIS 4 plugin for pixel-wise non-parametric trend analysis of raster
time series.

Author : Ömer K. Örücü <omerorucu@sdu.edu.tr>
"""

__version__ = "1.0.1"


def classFactory(iface):
    from .mast_plugin import MASTPlugin
    return MASTPlugin(iface)
