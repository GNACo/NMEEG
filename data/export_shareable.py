"""
Export the de-identified ROI-level feature matrix used by pipeline_v2.py.

The exported file is the input of steps 5-8 of pipeline_v2.py (harmonization,
normative model, group tests and classification), so anyone can reproduce those
results with:

    python pipeline_v2.py --from-features data/nmeeg_roi_features.csv

What is exported
----------------
- One row per participant (subject x site) in the analyzed sample.
- `subject`: pseudonymous code (NM00001, ...). Codes are assigned in the sort order of
  the original (subject, site) pairs, so the cross-validation folds of the
  classification are the same as with the original codes.
- `SITE`, `group` (HC, MCI, AD, ACr), `age` (years), `sex` (when recorded),
  `set` (HC partition used by the normative model: train / test; empty for patients).
- 50 unharmonized features per participant (see data/README.md).
- No raw EEG, no original participant codes, no education, no clinical scores.

The table that links pseudonymous and original codes is written next to the results
(RESULTS_ROOT/pipeline_v2/private_id_map.csv). It must never be committed or shared.

Sites
-----
Only the sites marked True in SHARE are exported by default. Change a site to True
only after the data owner (or the dataset's data use agreement) allows redistribution
of derived, de-identified features. Use --sites to override, e.g. to prepare a file
for a reviewer under a data-sharing agreement.

Usage
-----
    python data/export_shareable.py                     # sites allowed in SHARE
    python data/export_shareable.py --sites all --out data/private/nmeeg_roi_features_all.csv
    python data/export_shareable.py --round-age         # age rounded to whole years
"""
import os
import sys
import json
import hashlib
import argparse
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_config_params.paths import RESULTS_ROOT  # noqa: E402

V2 = os.path.join(RESULTS_ROOT, "pipeline_v2")
HERE = os.path.dirname(os.path.abspath(__file__))

# Redistribution of derived features, per site. Keep False until confirmed in writing.
SHARE = {
    "Dortmund": True,       # OpenNeuro ds005385 (CC0)
    "Oslo": True,           # OpenNeuro ds003775 (CC0)
    "Poland": True,         # OpenNeuro ds004796 (CC0)
    "Greece": True,         # OpenNeuro ds004504 (CC0)
    "Argentina": False,     # BrainLat, Synapse syn51549340 (data use agreement)
    "Chile": False,         # BrainLat, Synapse syn51549340 (data use agreement)
    "Cuba": False,          # CHBMP, Synapse syn22283677 (data use agreement)
    "Seoul": False,         # CAUEEG, on request (license agreement)
    "Medellin_hd": False,   # institutional (GNA, Universidad de Antioquia)
    "Medellin_ld": False,   # institutional (GNA, Universidad de Antioquia)
    "Spain": False,         # institutional (C3N, Universidad Complutense de Madrid)
}

BANDS = ["delta", "theta", "alpha1", "alpha2", "beta1", "beta2", "beta3", "gamma"]
ROIS = ["F", "C", "P", "O", "PO"]
FEATURES = [f"flat_{b}_roi{r}" for r in ROIS for b in BANDS] + \
           [f"{p}_roi{r}" for p in ("exponent", "offset") for r in ROIS]
COLUMNS = ["subject", "SITE", "group", "age", "sex", "set"] + FEATURES


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", default="share",
                    help="'share' (sites allowed in SHARE), 'all', or a comma-separated list of sites")
    ap.add_argument("--out", default=os.path.join(HERE, "nmeeg_roi_features.csv"))
    ap.add_argument("--round-age", action="store_true",
                    help="round age to whole years (z-scores then differ slightly from the paper)")
    args = ap.parse_args()

    unh = pd.read_csv(os.path.join(V2, "features_roi_unharmonized.csv"), dtype={"subject": str})
    har = pd.read_csv(os.path.join(V2, "features_roi_harmonized.csv"), dtype={"subject": str},
                      usecols=["subject", "SITE", "group", "set"])
    missing = [c for c in FEATURES if c not in unh.columns]
    if missing:
        raise SystemExit(f"Missing feature columns in features_roi_unharmonized.csv: {missing}")

    df = unh.merge(har, on=["subject", "SITE", "group"], how="left", validate="one_to_one")
    df.loc[~df["set"].isin(["train", "test"]), "set"] = ""
    if "sex" not in df.columns:
        df["sex"] = pd.NA

    # Pseudonymous codes, monotone in the original (subject, SITE) order.
    keys = sorted(set(zip(df["subject"].astype(str), df["SITE"].astype(str))))
    code = {k: f"NM{i + 1:05d}" for i, k in enumerate(keys)}
    id_map = pd.DataFrame([(c, s, site) for (s, site), c in code.items()],
                          columns=["pseudonym", "subject_original", "SITE"])
    id_map.to_csv(os.path.join(V2, "private_id_map.csv"), index=False)
    df["subject"] = [code[(s, site)] for s, site in zip(df["subject"].astype(str), df["SITE"].astype(str))]

    if args.sites == "share":
        sites = [s for s, ok in SHARE.items() if ok]
    elif args.sites == "all":
        sites = sorted(df["SITE"].unique())
    else:
        sites = [s.strip() for s in args.sites.split(",")]
    unknown = set(sites) - set(df["SITE"].unique()) - set(SHARE)
    if unknown:
        raise SystemExit(f"Unknown sites: {sorted(unknown)}")
    out = df[df["SITE"].isin(sites)][COLUMNS].copy()   # original row order is kept
    if args.round_age:
        out["age"] = out["age"].round().astype(int)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.8g")

    meta = {
        "file": os.path.basename(args.out),
        "sha256": sha256(args.out),
        "rows": int(len(out)),
        "columns": len(COLUMNS),
        "sites": sites,
        "age_rounded": bool(args.round_age),
        "n_by_site_group": {f"{s}|{g}": int(n) for (s, g), n in out.groupby(["SITE", "group"]).size().items()},
        "source": "RESULTS_ROOT/pipeline_v2/features_roi_unharmonized.csv + set from features_roi_harmonized.csv",
    }
    with open(os.path.splitext(args.out)[0] + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta, indent=1))
    print(f"\nPrivate code table (do not share): {os.path.join(V2, 'private_id_map.csv')}")


if __name__ == "__main__":
    main()
