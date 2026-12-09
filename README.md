# MAST — Mann-Kendall And Sen's Slope Trend Analyzer

MAST is a QGIS 4 plugin for pixel-wise trend analysis of raster time series.
For every pixel it runs the Mann-Kendall test and estimates the Theil-Sen
slope. It controls the false discovery rate across all tested pixels with the
Benjamini-Hochberg procedure. By default it also corrects for serial
correlation with the Hamed & Rao (1998) method.

## Features

- **Trend test.** Mann-Kendall with a tie-aware variance and a continuity
  correction. Short, untied records use the exact null distribution of S.
- **Multiple testing.** `p_value_fdr.tif` holds Benjamini-Hochberg adjusted
  p-values (q-values) at a chosen q\*. The raw `p_value.tif` is kept as a
  diagnostic.
- **Serial correlation.** The Hamed & Rao variance correction is on by
  default. It uses the rank autocorrelation of the Theil-Sen detrended series
  and the Anderson 95 % filter, and the factor is floored at 1.
- **Missing data.** Gaps are removed pairwise and each pixel has a
  configurable minimum number of observations.
- **Optional layers:**
  - least-squares slope;
  - Innovative Trend Analysis slope (Şen 2012), normalised to units per year;
  - two-period mean contrast;
  - quadratic curvature term;
  - weighted ensemble slope and its spread.
- **Outputs.** Float32 GeoTIFFs with classified QGIS symbology, a JSON run
  report (`statistics.json`), the analysis log and a chart window with up to 13
  tabs.
- **Input checks.** The stack is checked before reading. Grid size,
  geotransform, CRS and distinct year labels must all match.

## Installation

Requires QGIS 4.0 or later, with NumPy, GDAL, SciPy and Matplotlib. The
standard QGIS installers include all four.

1. Download `mast-1.0.1.zip` from the
   [Releases](https://github.com/omerorucu/mast-qgis/releases) page. The ZIP
   contains the plugin folder `mast/`.
2. In QGIS, open *Plugins ▸ Manage and Install Plugins ▸ Install from ZIP*
   and select the file.
3. Start MAST from *Raster ▸ MAST* or from the Raster toolbar.

## Tests

From the folder that contains `mast/`, run:

```
python -m mast.tests.run_all
```

Use the QGIS Python interpreter (`python-qgis.bat` on Windows) so that GDAL is
available. The core tests need only NumPy and SciPy.

## Citation

Örücü ÖK, Örücü S (2027) MAST: A QGIS plugin for pixel-wise spatiotemporal
trend analysis of raster time series using the Mann-Kendall test and Sen's
slope estimator. *Earth Science Informatics* 20:31.
https://doi.org/10.1007/s12145-026-02350-0

- Software archive (MAST 1.0.1): https://doi.org/10.5281/zenodo.24965648
- Data, scripts and results of the case study: https://doi.org/10.5281/zenodo.24965882
- Reference book (in Turkish): https://sekizgenacademy.com/mast/

## Licence

GNU General Public License v2 or later (see `LICENSE`).
