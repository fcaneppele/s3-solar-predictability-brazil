# Changelog

## v1.1.3 — 2026-12 (accompanies the manuscript submitted for publication)

### Changed (figure layout only)
- Fig. 5: the site codes on the horizontal axes are set in two rows (every other site on a longer minor tick), so that no two codes touch at the printed width of 174 mm; lettering stays at 8 pt.
- Fig. 4: site labels that touched or crossed an axis (Belém in panel c; Cuiabá, Brasília and Belo Horizonte in panel b) were moved, together with the labels of São Paulo and Curitiba in panel b and Brasília in panel c, and the horizontal margins of panels b and c were widened so that every label lies inside the axes without hiding any point; the panel statistics use italic ρ and p, as in the text.
- Fig. 3: the group headings start off the vertical axis, and the axis title is set on two lines so that it stays clear of the figure edge.

No table, value or Online Resource changed: `results/tables/`, `results/predictions/` and `results/esm/` are byte-identical to v1.1.2. Only the 12 files of Figs. 3–5 in `results/figures/` (EPS, PDF, TIFF and PNG; Figs. 1 and 2 are byte-identical to v1.1.2) and `figures()` in `src/s3pipe.py` changed, besides the version metadata.

## v1.1.2 — 2026-12 (accompanies the manuscript submitted for publication)

### Changed (figures only)
- `figures()`: Figures 1–5 now follow the journal artwork format. Each figure has an exact width of 84 mm (Figs. 1 and 3) or 174 mm (Figs. 2, 4 and 5), height ≤ 234 mm; all lettering is Arial 8 pt (panel labels 9 pt); TIFF files are RGB without an alpha channel (600 dpi, LZW); EPS and PDF files carry a fixed creation date (`SOURCE_DATE_EPOCH`). Each figure starts from Matplotlib's default settings and its layout is frozen after one pass, so the notebook, a plain Python session and the checking callback write byte-identical files.
- Label positions in Figs. 1 and 4 were adjusted so that no label touches a marker, a reference line or another label; grey lettering was darkened and the continental colour changed from #c2571a to #b8501a for a text contrast of at least 4.5:1; values printed in the figures use the Unicode minus sign; the phase correlation is labelled r_phase and K_T is set as a subscripted symbol, as in the text; in Fig. 3 the group names are headings inside the plot.
- `figures(check=None)` accepts an optional callback that receives each finished figure before it is saved (used to test lettering size and overlaps).

No table, value or Online Resource changed: `results/tables/`, `results/predictions/` and `results/esm/` are byte-identical to v1.1.1. `Table3.csv` holds the four Hargreaves–Samani values that the article now reports in the text of Section 3.6.

## v1.1.1 — 2026-12 (accompanies the manuscript submitted for publication)

### Fixed
- `coast_distance()`: v1.0.0–v1.1.0 searched square latitude–longitude windows of ±3°, ±8° and ±25° around each site (sampled at 0.01°, 0.02° and 0.05°) and stopped at the first window that contained any ocean pixel. For Manaus the ±8° window contained ocean only near its corner, at 1,242 km, while the nearest ocean pixel of the mask, at 1,003 km, lies just outside that window; the function therefore returned 1,242 km. Distances are now computed on the 1-km azimuthal equidistant grid already used by `open_ocean_distance()` (±2,000 km around each site), which returns the true minimum. Changes in `distance_to_coast.csv`: Manaus 1,241.7 → 1,003.0 km; Cuiabá 1,342.1 → 1,332.4 km (coarse 0.05° sampling); all other sites by 0.7 km or less. The maritime/continental classes are unchanged (maritime ≤ 55.0 km, continental ≥ 319.1 km).
- Effect on the reported statistics (all others, including every model metric, Table 2, Table 3 and the Mann–Whitney tests, are unchanged): Spearman ρ between the seasonal share f and distance −0.716 → −0.688 (p 0.013 → 0.019; block-bootstrap 95% interval −0.79 to −0.50 → −0.74 to −0.47; per-year range −0.38 to −0.71 → −0.35 to −0.68, negative in all six test years; random split −0.734 → −0.706, p 0.010 → 0.015); SS against distance −0.037 → −0.005 (p 0.91 → 0.99; per-year |ρ| ≤ 0.22); R² against distance −0.459 → −0.415; distance against latitude −0.009 → 0.018; kRs against distance p 0.063 → 0.062 (ρ −0.58); SS against distance with the expanded predictor set C −0.11 → −0.08. Fig. 4a and the distance column of Table 1 change accordingly.
- `distance_open_ocean.csv`: the column `d_mask_1km_km` is removed because it now equals `dist_coast_km` (checked by an assertion). The open-ocean distances and `sensitivity_open_ocean_tests.csv` rows R5–R40 are unchanged.

### Added
- Online Resource 2 (`results/esm/ESM_2.xlsx`) includes the convergence log of the 198 ANN fits of the predictor sensitivity analysis (sheet `ann_convergence_sens`).

### Corrections to the v1.1.0 notes
- Environment: the statement that tests across four OpenBLAS kernels "changed no value reported in the paper" is imprecise. Across the computing environments tested, the median inter-model range of R² varies within 0.054–0.055 (0.05 or 0.06 at two decimals). Every other value reported in the paper is unchanged, except the Belo Horizonte lower R² bound in Table 2 (0.44 → 0.43 relative to v1.0.0).
- Analysis: the v1.1.0 note attributed the Manaus difference (1,242 km against 1,003 km) to the 0.01–0.05° sampling of the mask. The cause was the window stopping rule described above; the sampling accounts only for the Cuiabá difference and changes below 1 km.

## v1.1.0 — 2026-12 (accompanies the manuscript submitted for publication)

The main analysis is unchanged in design: same sites, period, predictor sets, models, hyperparameters, walk-forward scheme, seeds and decomposition. Every table and figure is regenerated by `notebooks/S3_pipeline.ipynb`.

### Data
- `src/download_power.py`: re-downloads the 11 NASA POWER daily series (2013–2023, RE community, LST) from the API, saves the JSON responses "as retrieved" with a retrieval log (`data/power_as_retrieved/`), checks them against `data/raw/` (`--check`) and rebuilds `data/raw/` byte for byte (`--to-raw`). Re-retrieved on 10 December 2026 (API v2.10.5): identical to `data/raw/` for all sites, parameters and days.
- `data/external/koppen_alvares2013_sites.csv`: Köppen class of each site read from the Alvares et al. (2013) map at the site coordinates. This corrects five classes in Table 1 (Manaus Af, Brasília Cwa, Belo Horizonte Cwb, Rio de Janeiro Am, São Paulo Cfb).

### Analysis (additions; main results unchanged)
- The pooled bootstrap now resamples calendar test years (block bootstrap; 2,000 resamples). It is computed from per-year sufficient statistics and checked to reproduce the pooled point estimates exactly. It adds the interval for ρ(f, phase correlation).
- ANN convergence is logged (`ann_convergence*.csv`), not suppressed. All other warnings go to `warnings_log.csv`, and global warning suppression was removed.
- New scripted tests: kRs against descriptors (`kRs_tests.csv`) and the interannual trend of the decomposition (`interannual_trend.csv`).
- Open-ocean distance sensitivity (`distance_open_ocean.csv`, `sensitivity_open_ocean_tests.csv`). The coast is taken from the GLOBE ocean mask after removing water bodies narrower than 2R (R = 5, 10, 20, 40 km) that are not connected to the open sea. The same table gives the distance to the unmodified mask on the 1-km grid (`d_mask_1km_km`): `distance_to_coast.csv` samples the mask at 0.01–0.05°, more coarsely farther inland, which places Manaus at 1,242 km instead of 1,003 km. `distance_to_coast.csv` is unchanged and remains the distance used in the main analysis.
- Predictor sensitivity (`sensitivity_predictors*.csv`): set B plus sin/cos of wind direction (C1), plus daily temperature range (C2), and both (C).
- `esm()` writes the Electronic Supplementary Material workbook (`results/esm/`) deterministically from the result tables.
- `Table1.csv` and `Table3.csv` are now produced by `tables()`.

### Environment
- Pinned versions in `requirements.txt`; the full environment of the reference run is in `requirements-lock.txt` (Python 3.10.11, Windows 11, x86-64).
- py-earth: a two-line dtype fix in `_basis.pyx` for Windows/NumPy < 2, and build notes for MinGW (`vendor/README_py-earth.md`).
- MARS fits are not bit-reproducible across BLAS kernels and platforms. Tests across four OpenBLAS kernels on the reference machine changed no value reported in the paper; the largest effect was on the inter-model range, 0.054–0.055 (median) and 0.137–0.139 (maximum). Against v1.0.0 the only reported cell that changes is the Belo Horizonte lower R² bound in Table 2 (0.44 → 0.43).

### Metadata
- Seven authors, the revised title and CNPq funding added to `CITATION.cff`, `.zenodo.json` and `README.md`. The licenses are unchanged: MIT for code, CC BY 4.0 for data and results.

## v1.0.0 — 2026-11-01

- Initial release accompanying the submitted manuscript.
