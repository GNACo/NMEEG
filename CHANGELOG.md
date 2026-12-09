# Changelog

All notable changes to this repository are listed here. Versions follow
[semantic versioning](https://semver.org): MAJOR for changes in the analysis that alter the
reported results, MINOR for new analyses or features that keep them, PATCH for fixes and
documentation.

## [1.0.0] — 2026-12-09

Release that accompanies the manuscript submitted to *Neuroinformatics*. Reproduces all
reported results.

### Analysis (`pipeline_v2.py`)

- FOOOF (fixed aperiodic mode, `peak_width_limits=[1, 8]`, `max_n_peaks=8`) fitted on
  2–40 Hz, outside the transition band of the 1 Hz high-pass filter.
- Spectral feature: mean of the aperiodic-adjusted (flattened) spectrum in each canonical
  band. Not compositional, no logit transform; delta defined as 2–6 Hz.
- Quality control: FOOOF R² ≥ 0.9 in every channel. The TF/IAFp exclusion criterion is no
  longer applied (it removed a larger share of AD than of HC participants).
- Single sample definition (`run_config_params/sample.py`): MCI and AD participants of the
  *PSEN1* E280A kindred (Medellín sites) excluded; Greece included.
- Participant identity defined as (subject code, site).
- Site harmonization with ComBat-GAM (neuroHarmonize) learned on training HC only, smooth
  age term.
- BLR normative model (30 radial basis functions, length-scale 1.5) with calibration checks
  on the held-out HC.
- Group tests: clinical z-scores against age-comparable held-out HC (Mann–Whitney,
  Benjamini–Hochberg FDR). Reference HC aged 20–45 years for ACr and ≥ 47 years for MCI/AD.
- Classification on normative z-scores with and without gamma.

### Reproducibility and data

- `pipeline_v2.py --from-features` runs harmonization, normative model, group tests and
  classification from the shared feature matrix, without local configuration.
- `data/nmeeg_roi_features.csv`: de-identified ROI features of all participants, with data
  dictionary (`data/README.md`) and export script (`data/export_shareable.py`).
- Software version and git commit recorded in `log.json` of every run.
- `CITATION.cff`, `.zenodo.json`, `requirements-harmonize.lock`.

### Repository

- Notebook outputs cleared (they contained participant codes and local paths).
- Manuscript PDF, a fitted HBR model (`.pkl`) and editor settings removed from version
  control.
- Fixed `datasets/brainlat/get_data_ar_synapse.py` (the Synapse token was not used).

## Before 1.0.0 (not released)

First analysis design: relative oscillatory power (compositional, logit-transformed),
TF/IAFp exclusion criterion, Greece excluded. Scripts kept for traceability: `testblr.py`,
`run_figures.py`, `figures/fig*.py` without the `_v2` suffix, and `tables/`.
