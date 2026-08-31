# -*- coding: utf-8 -*-
"""
Run the whole MAST test suite.

    python -m mast.tests.run_all

``test_core`` needs only NumPy and SciPy; ``test_engine`` also needs GDAL, so
run it with the QGIS interpreter (``python-qgis.bat`` on Windows, ``python3``
inside an OSGeo4W / conda-forge QGIS environment).
"""

import sys
import unittest


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromName('mast.tests.test_core'))
    try:
        suite.addTests(loader.loadTestsFromName('mast.tests.test_engine'))
    except Exception as exc:                      # GDAL not importable
        print(f"[skip] mast.tests.test_engine — {exc}", file=sys.stderr)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
