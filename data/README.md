# data/

De-identified, participant-level features needed to reproduce the harmonization,
normative modeling, group tests and classification reported in the paper
(steps 5–8 of `pipeline_v2.py`). No raw EEG is stored in this repository.

| File | Content |
|------|---------|
| `nmeeg_roi_features.csv` | Feature matrix, one row per participant (sites whose data owners allow redistribution, see below) |
| `nmeeg_roi_features.json` | Row count, sites, participants per site and group, and SHA-256 checksum of the CSV |
| `export_shareable.py` | Script that builds both files from the outputs of `pipeline_v2.py` |

Reproduce the analysis from this file:

```bash
python pipeline_v2.py --from-features data/nmeeg_roi_features.csv
python paper_outputs_v2.py
```

Results are written to `results/pipeline_v2/`. Results computed from a subset of sites
differ from the paper, because harmonization and the normative model are fitted on all
training HC. See "Access to the remaining sites" below.

## Data dictionary

| Column | Type | Description |
|--------|------|-------------|
| `subject` | string | Pseudonymous participant code (`NM00001`, …). Not linked to any code in the source datasets. |
| `SITE` | string | Recording site: Argentina, Chile, Cuba, Dortmund, Greece, Medellin_hd, Medellin_ld, Oslo, Poland, Seoul, Spain |
| `group` | string | Diagnostic group: `HC` healthy control, `MCI` mild cognitive impairment, `AD` Alzheimer's disease, `ACr` asymptomatic *PSEN1* E280A carrier |
| `age` | float | Age at recording, years |
| `sex` | string | `F` / `M` as recorded by the site; empty when the site did not provide it |
| `set` | string | Fixed HC partition of the normative model: `train` (80 %) or `test` (20 %); empty for clinical participants |
| `flat_<band>_roi<ROI>` | float | Mean of the aperiodic-adjusted ("flattened") spectrum in the band: log10 PSD − log10 aperiodic fit, averaged over frequency bins and over the ROI channels. Dimensionless (log10 units). Not harmonized. |
| `exponent_roi<ROI>` | float | Aperiodic exponent of the FOOOF fit (fixed mode, 2–40 Hz), averaged over the ROI channels. Not harmonized. |
| `offset_roi<ROI>` | float | Aperiodic offset (log10 power) of the FOOOF fit, averaged over the ROI channels. Not harmonized. |

Bands (Hz): delta 2–6, theta 6–8.5, alpha1 8.5–10.5, alpha2 10.5–12.5, beta1 12.5–18.5,
beta2 18.5–21, beta3 21–30, gamma 30–40.

ROIs: `F` frontal (Fp1, Fp2), `C` central (C3, C4), `P` parietal (P7, P8),
`O` occipital (O1, O2), `PO` parieto-occipital (O1, O2, P7, P8).

How the features were obtained: resting-state, eyes-closed EEG preprocessed with
[APPLEE](https://github.com/GNACo/APPLEE) (8 common channels, 200 Hz, 24 best 5-s epochs);
multitaper PSD per channel; FOOOF (`peak_width_limits=[1, 8]`, `max_n_peaks=8`,
`aperiodic_mode='fixed'`, 2–40 Hz); participants with R² < 0.9 in any channel excluded;
channel values averaged within each ROI. MCI and AD participants from the *PSEN1*
kindred (Medellín sites) are not included (`run_config_params/sample.py`).

## Source datasets and redistribution

| Site | Source (accession) | Access to raw EEG | Features in `nmeeg_roi_features.csv` |
|------|--------------------|-------------------|------------------------------------|
| Dortmund | Dortmund Vital Study, OpenNeuro ds005385 | Open (CC0) | Yes |
| Oslo | SRM, OpenNeuro ds003775 | Open (CC0) | Yes |
| Poland | PEARL-Neuro, OpenNeuro ds004796 | Open (CC0) | Yes |
| Greece | AHEPA, OpenNeuro ds004504 | Open (CC0) | Yes |
| Argentina, Chile | BrainLat, Synapse syn51549340 | Registered access, data use agreement | Pending confirmation |
| Cuba | CHBMP, Synapse syn22283677 | Registered access, data use agreement | Pending confirmation |
| Seoul | CAUEEG | On request to the dataset authors, license agreement | Pending confirmation |
| Medellin_hd, Medellin_ld | Grupo de Neurociencias de Antioquia, Universidad de Antioquia | Restricted (informed consent, ethics committee) | Pending confirmation |
| Spain | C3N, Universidad Complutense de Madrid | Restricted (informed consent, ethics committee) | Pending confirmation |

The sites included in the public file are set in `SHARE` inside `export_shareable.py`.
A site is switched on only after its data owner, or the dataset's data use agreement,
allows redistribution of derived, de-identified features.

### Access to the remaining sites

For sites not included in the public file, the raw EEG is obtained from the original
repository or institution listed above, under its own terms. Running the full pipeline
(see the main README) on those recordings regenerates the same features.

## Privacy

- Original participant codes are replaced by pseudonymous codes. The link table is written
  only to the local results folder (`private_id_map.csv`) and is git-ignored.
- Only age, sex, site and diagnostic group are included as covariates. No education,
  clinical scores, dates or free text.
- `export_shareable.py --round-age` rounds age to whole years if an ethics committee asks
  for it (z-scores then differ slightly from the paper).
