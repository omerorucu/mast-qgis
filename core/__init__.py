# -*- coding: utf-8 -*-
"""
MAST analysis core.

Pure NumPy / SciPy / GDAL.  Deliberately free of QGIS and Qt imports so the
statistical routines can be unit-tested outside QGIS (see ``mast/tests``).
"""

from .constants import (NODATA_VALUE, PLUGIN_NAME, PLUGIN_TITLE,
                        PLUGIN_VERSION, MIN_TIME_STEPS, LOW_POWER_TIME_STEPS,
                        DEFAULT_MIN_OBS, DEFAULT_FDR_Q, ENSEMBLE_WEIGHTS,
                        EXACT_MK_MAX_N)

__all__ = [
    'NODATA_VALUE', 'PLUGIN_NAME', 'PLUGIN_TITLE', 'PLUGIN_VERSION',
    'MIN_TIME_STEPS', 'LOW_POWER_TIME_STEPS', 'DEFAULT_MIN_OBS',
    'DEFAULT_FDR_Q', 'ENSEMBLE_WEIGHTS', 'EXACT_MK_MAX_N',
]
