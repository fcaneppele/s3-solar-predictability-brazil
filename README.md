# Seasonal and synoptic components of daily solar irradiation predictability across Brazil

Code, data and results for:

> Caneppele FL, Tieghi CP, Nogueira CEC, Siqueira JAC, Frigo MM, Díaz-Martínez JG, Alvarez J.
> **Seasonal and synoptic components of daily solar irradiation predictability across Brazil: the roles of cloudiness seasonality, maritime exposure and latitude.**
> Manuscript submitted for publication.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fcaneppele/s3-solar-predictability-brazil/blob/main/notebooks/S3_pipeline.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23708277.svg)](https://doi.org/10.5281/zenodo.23708277)

## In one paragraph
Daily global horizontal irradiation (GHI) at eleven Brazilian state capitals (NASA POWER, 2013–2023) is estimated from near-surface reanalysis variables and astronomical forcing with six regression models, evaluated by year-by-year walk-forward validation (test years 2018–2023). The explained variance is decomposed exactly as R² = f + SS (1 − f), where f is the seasonal share captured by climatology and SS the skill on the remaining day-to-day variance. The seasonal share tracks the phase between the annual cycles of cloudiness and insolation and decreases with distance to the coast; the synoptic skill is strongly associated with latitude.

## Repository structure
```
data/raw/                     11 CSV files, NASA POWER daily data (RE community), 2013-01-01 to 2023-12-31 (analysis input)
data/power_as_retrieved/      the same series as returned by the POWER API on 2026-12-10 (unmodified JSON) + retrieval_log.csv
data/external/                Köppen class of each site from the map of Alvares et al. (2013)
metadata/esm_about.json       title, authors and descriptions written to the 'About' sheet of the Online Resources
notebooks/S3_pipeline.ipynb   single notebook: runs the 11 cities and regenerates every table, figure and Online Resource
src/s3pipe.py                 pipeline functions called by the notebook
src/download_power.py         retrieves the POWER series and checks them against data/raw
vendor/py-earth/              MARS implementation (py-earth 0.1.0, BSD-3), patched for current NumPy/scikit-learn
results/tables/               metrics, decomposition, tests, Tables 1–3, sensitivity analyses, fit logs (CSV)
results/predictions/          daily observed and estimated values per city and design
results/figures/              Figs. 1–5 (TIFF 600 dpi, EPS, PDF, PNG)
results/esm/                  Online Resources 1–2 (ESM_1.xlsx, ESM_2.xlsx)
```

## How to run
**Colab:** click the badge and run all cells (about 25–30 min on 2 CPUs).

**Locally (Python 3.10):**
```bash
pip install -r requirements.txt          # exact versions used for v1.1.1 and v1.1.2: requirements-lock.txt
cd vendor/py-earth && python setup.py build_ext --inplace --cythonize && cd ../..
# Windows with MinGW-w64 gcc instead of MSVC:
#   python setup.py build_ext --inplace --cythonize --compiler=mingw32 --define MS_WIN64
jupyter notebook notebooks/S3_pipeline.ipynb      # or: python src/s3pipe.py
```

**What the notebook produces.** Every table of the article (`Table1.csv`, `Table2.csv`; `Table3.csv` holds the four Hargreaves–Samani values quoted in Section 3.6), every figure, both Online Resources (`results/esm/`), and every statistic quoted in the text, including the Hargreaves–Samani correlations of Section 3.6 (`kRs_tests.csv`), the block-bootstrap intervals (`decomposition_tests.csv`), the drift with test year (`interannual_trend.csv`), the ANN convergence log (`ann_convergence.csv`) and the sensitivity analyses (`distance_open_ocean.csv`, `sensitivity_open_ocean_tests.csv`, `sensitivity_predictors*.csv`).

**Reproducibility across machines.** RF, GBT, SVM, ANN, CART and the reference estimates are reproducible to about 1e-13. MARS (py-earth) is not bit-reproducible across CPUs: its greedy forward pass reacts to the last bits of the BLAS/LAPACK kernels, so the selected basis functions, and therefore the MARS estimates, can change with the machine (see `CHANGELOG.md`, v1.1.0, and its correction in v1.1.1). The ensemble medians and the between-site statistics change at most in the second decimal.

## Data
Columns of `data/raw/*.csv` (daily values, POWER parameter names):

| Column | Description | Unit |
|---|---|---|
| ALLSKY_SFC_SW_DWN | All-sky surface shortwave downward irradiance (target; daily total = daily GHI) | kWh m⁻² day⁻¹ |
| TOA_SW_DWN | Top-of-atmosphere shortwave downward irradiance | kWh m⁻² day⁻¹ |
| CLRSKY_SFC_SW_DWN | Clear-sky surface shortwave downward irradiance | kWh m⁻² day⁻¹ |
| T2M, T2M_MAX, T2M_MIN | 2-m air temperature: mean, maximum, minimum | °C |
| RH2M | 2-m relative humidity | % |
| WS2M | 2-m wind speed | m s⁻¹ |
| WD2M | 2-m wind direction | degrees from north |
| PRECTOTCORR | Bias-corrected precipitation | mm day⁻¹ |

Source: NASA POWER (https://power.larc.nasa.gov), Daily API, point endpoint, Renewable Energy community, local solar time. The analysis files in `data/raw/` were retrieved on 1 October 2026. A second retrieval on 10 December 2026 (API v2.10.5), deposited unmodified in `data/power_as_retrieved/`, returned identical values for all 11 sites, 10 parameters and 4,017 days: `python src/download_power.py --check data/power_as_retrieved` reports `IDENTICAL`, and `--to-raw` rebuilds `data/raw/` byte for byte. POWER products may be reprocessed, so a later download can differ; `--check` reports every difference.
*These data were obtained from the NASA Langley Research Center (LaRC) POWER Project funded through the NASA Earth Science/Applied Science Program.*

Köppen classes (`data/external/koppen_alvares2013_sites.csv`): class of the raster map of Alvares et al. (2013, https://doi.org/10.1127/0941-2948/2013/0507) at the site coordinates, read from the IPEF distribution (`Koppen_Brazil_2013.rar`, raster `koppen_paper`, WGS84, ~100 m cells).

## Licences
- Code: MIT (see `LICENSE`). Vendored py-earth: BSD-3-Clause (see `vendor/py-earth/LICENSE.txt`).
- Result tables and figures: CC BY 4.0.
- NASA POWER data: public, see the POWER acknowledgement above.

## Citation
See `CITATION.cff` (GitHub shows a "Cite this repository" button). Please cite the article and the Zenodo record.

## Funding
National Council for Scientific and Technological Development (CNPq), Brazil, Grant 401718/2023-9 (CNPq/MCTI Call No. 10/2023, Category A, Emerging Groups).
