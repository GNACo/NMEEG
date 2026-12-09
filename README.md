# NMEEG — Normative low-density EEG models for the Alzheimer's disease continuum

Code and de-identified data for the manuscript

> Zapata Saldarriaga L., Jaramillo Jimenez A., Moreno Rada J., Henao Isaza V., Carvajal B. P.,
> López Núñez N., López M. E., Aguillón Niño D., Hurtado Rúa S., Ochoa Gómez J.
> **Normative Models for the Alzheimer's disease continuum: Insights from low-density EEG in
> preclinical, prodromal, and dementia stages.** Submitted to *Neuroinformatics*.
> (DOI to be added on publication.)

Resting-state EEG from eleven cohorts in ten countries is reduced to a common 8-channel
montage, parameterized with FOOOF, harmonized across sites with ComBat-GAM
(neuroHarmonize, learned on training healthy controls only), and modeled as a function of
age with Bayesian linear regression. The resulting subject-level z-scores are compared
between groups and used to classify MCI, AD and presymptomatic *PSEN1* E280A carriers (ACr)
against healthy controls.

EEG preprocessing is done with [APPLEE](https://github.com/GNACo/APPLEE)
(Automated Preprocessing Pipeline for Low-Electrode Encephalography), maintained in its own
repository.

## Repository layout

| Path | Content |
|------|---------|
| `pipeline_v2.py` | **Main analysis** (reported results): FOOOF features → ROI features → ComBat-GAM → BLR normative model → group tests → classification |
| `paper_outputs_v2.py` | Tables (`.tex`) and figures of the paper from the outputs of `pipeline_v2.py` |
| `figures/figures_v2_data.py`, `figures/*_v2.py` | Data and scripts for the results, spectra and age figures |
| `models/` | Bayesian linear regression (`BLR.py`) and model metrics (MSLL) |
| `classify_blr.py` | Classifiers on normative z-scores (SVM, logistic regression, random forest, decision tree) |
| `run_config_params/` | Analyzed sample (`sample.py`), dataset definitions (`DATASET.py`), paths and local configuration |
| `data/` | De-identified feature matrix, data dictionary and export script ([data/README.md](data/README.md)) |
| `datasets/` | Ingestion scripts for public datasets (CAUEEG, CHBMP, BrainLat) |
| `FOOOF_Analysis/`, `filter_spectrals.ipynb` | Spectral estimation (PSD, IAF/TF) on the APPLEE outputs |
| `harmonize/` | Stand-alone harmonization scripts (neuroHarmonize; ReComBat sensitivity analysis) |
| `analysis/` | Supplementary and sensitivity analyses |
| `Functions/` | Shared helper functions |
| `docs/` | Supplementary material source and design decisions (`decision_harmonization.md`) |
| `tables/`, `testblr.py`, `run_figures.py`, `figures/fig*.py` (without `_v2`) | Previous version of the analysis (relative oscillatory power, logit BLR), kept for traceability |
| `archive/` | Exploratory and superseded material, not needed to reproduce the results ([archive/README.md](archive/README.md)) |
| `VERSION`, `CHANGELOG.md`, `CITATION.cff`, `.zenodo.json` | Version, change history and citation / archiving metadata |

## Installation

Python 3.11. The main analysis uses the harmonization environment, because
neuroHarmonize requires `numpy < 2`:

```bash
python -m venv nh-venv
# Windows: nh-venv\Scripts\activate    Linux/macOS: source nh-venv/bin/activate
pip install -r requirements-harmonize.lock    # exact versions used for the paper
# or: pip install -r requirements-harmonize.txt
```

`requirements.txt` (pinned) is the environment of the previous version of the analysis and
of the notebooks. `requirements-recombat.txt` is only needed for the ReComBat sensitivity
analysis (Python < 3.10).

## Reproduce the results from the shared feature matrix

No configuration is needed. Run from the repository root:

```bash
python pipeline_v2.py --from-features data/nmeeg_roi_features.csv
python paper_outputs_v2.py
python figures/figures_v2_data.py blr
python figures/fig_results_v2.py
```

Outputs are written to `results/pipeline_v2/` (tables and figures in
`results/pipeline_v2/overleaf/`). The full run takes about 15–30 minutes on a laptop.
The shared file contains all eleven sites, so the numbers match the paper.

## Run the full pipeline from the EEG recordings

1. Download the public datasets (accessions in [data/README.md](data/README.md) and in
   Supplementary Table S1) and organize them in BIDS.
2. Preprocess every dataset with [APPLEE](https://github.com/GNACo/APPLEE).
3. Create the local configuration and set the paths of your machine:

   ```bash
   cp run_config_params/config_local.example.py run_config_params/config_local.py
   ```

   - `EEG_ROOT`, `DEMOGRAPHIC_DIR`: BIDS datasets and per-site demographic files.
   - `RESULTS_ROOT`: folder for the processed outputs. It can also be set with the
     environment variable `NMEEG_RESULTS_ROOT`.

4. Spectral estimation: `filter_spectrals.ipynb` and `FOOOF_Analysis/FOOOF_24_scorEpoch.ipynb`
   produce `IAF_<site>_scorEpochs_zscore_long.feather` (multitaper PSD per channel) in
   `RESULTS_ROOT`.
5. Analysis, tables and figures:

   ```bash
   python pipeline_v2.py
   python paper_outputs_v2.py
   python figures/figures_v2_data.py
   python figures/fig_results_v2.py
   python figures/fig3_spectra_zoom_v2.py
   python figures/fig1_age_distribution_v2.py
   ```

6. Export the de-identified feature matrix: `python data/export_shareable.py`.

Fixed choices (all in `pipeline_v2.py`): FOOOF 2–40 Hz, `peak_width_limits=[1, 8]`,
`max_n_peaks=8`, fixed aperiodic mode, R² ≥ 0.9; HC split 80/20 stratified by age quintile
(`random_state=42`); ComBat-GAM with site as batch and a smooth age term, learned on training
HC only; BLR with 30 radial basis functions (length-scale 1.5, k-means centers); 5-fold
stratified cross-validation with 50 out-of-bag bootstrap iterations.

## Versions

The repository follows [semantic versioning](https://semver.org). The version is in `VERSION`,
each release is a git tag (`v1.0.0`) with a GitHub release archived on Zenodo (one DOI per
version), and every run of `pipeline_v2.py` records the version and git commit in
`results/pipeline_v2/log.json`. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

| Version | Content |
|---------|---------|
| 1.0.0 | Analysis reported in the submitted manuscript (`pipeline_v2.py`) |

`pipeline_v2.py` is the name of the analysis script (second analysis design, see
`CHANGELOG.md`), not the software version. To reproduce the paper, use release `v1.0.0`:

```bash
git clone https://github.com/GNACo/NMEEG.git
cd NMEEG
git checkout v1.0.0
```

## Data availability

The de-identified feature matrix of all participants is included in `data/`. Raw EEG is not
distributed here: seven source datasets are public (OpenNeuro, Synapse, or on request to the
original authors) and four are institutional cohorts with restricted access. Sources,
accession numbers and access conditions are described in [data/README.md](data/README.md).

## Citation

If you use this code or data, please cite the paper and the archived release of this
repository (version 1.0.0, Zenodo DOI to be added). GitHub shows a "Cite this repository"
button generated from `CITATION.cff`.

## License

Code: MIT License (see `LICENSE`). The shared feature matrix is derived from third-party
datasets and remains subject to the terms of each source dataset.

## Contact

Luisa María Zapata Saldarriaga — luisazapatasaldarriaga@gmail.com
Grupo de Neurociencias de Antioquia, Universidad de Antioquia, Medellín, Colombia.
