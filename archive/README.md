# archive/

Material kept for transparency but **not required to reproduce the reported results**.
Files were moved here with `git mv`, so their history is preserved.

- `exploratory_notebooks/` — exploratory and superseded notebooks (model comparisons such as
  HBR/PCNtoolkit/GPR, feature importance, early harmonization and figure drafts). Their
  outputs were cleared because they contained participant codes and local paths; re-running
  them requires the original data.
- `exploratory_scripts/` — diagnostic scripts used during analysis to choose the
  logit transform (`prototype_logit_blr.py`) and the BLR hyperparameters
  (`diagnose_logit_hparams.py`).
- `superseded_scripts/` — earlier runners and alternative models superseded by
  `pipeline_v2.py` (`run_BLR.py`, `GPR.py`, `hbr_model.py`, `aproach.py`, and auxiliary
  analyses not used in the manuscript). The fitted HBR model (`NM_1_0_hbr.pkl`) is no longer
  under version control.

Paths inside archived files (for example `prepare_datasets/...`) refer to the repository
layout at the time they were archived. They are kept as they were and are not updated.
