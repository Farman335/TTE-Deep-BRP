"""
Download AlphaFold DB predicted structures for a list of UniProt
accessions, for use by features/structural_features.py.

Usage
-----
    python data/fetch_structures.py --accessions data/accessions.txt \
        --out data/structures

`accessions.txt` should contain one UniProt accession per line.

Sequences without a matching AlphaFold DB entry (rare, e.g. very short
or very long/unusual sequences) will simply be skipped and logged; the
downstream TACFeatureExtractor will raise a clear error naming any
accession still missing a structure rather than silently faking angles.
"""

from __future__ import annotations

import argparse
import os
import time

import requests

ALPHAFOLD_URL_TEMPLATE = "https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v4.pdb"


def fetch_one(accession: str, out_dir: str, retries: int = 3, sleep_s: float = 1.0) -> bool:
    out_path = os.path.join(out_dir, f"{accession}.pdb")
    if os.path.exists(out_path):
        return True
    url = ALPHAFOLD_URL_TEMPLATE.format(accession=accession)
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                with open(out_path, "wb") as f:
                    f.write(resp.content)
                return True
            if resp.status_code == 404:
                return False  # no AlphaFold model for this accession
        except requests.RequestException:
            pass
        time.sleep(sleep_s)
    return False


def main():
    parser = argparse.ArgumentParser(description="Fetch AlphaFold DB structures")
    parser.add_argument("--accessions", type=str, required=True)
    parser.add_argument("--out", type=str, default="data/structures")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(args.accessions) as f:
        accessions = [line.strip() for line in f if line.strip()]

    missing = []
    for i, acc in enumerate(accessions):
        ok = fetch_one(acc, args.out)
        if not ok:
            missing.append(acc)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(accessions)} processed ({len(missing)} missing so far)")

    print(f"Done. {len(accessions) - len(missing)}/{len(accessions)} structures fetched.")
    if missing:
        miss_path = os.path.join(args.out, "_missing.txt")
        with open(miss_path, "w") as f:
            f.write("\n".join(missing))
        print(f"{len(missing)} accessions had no AlphaFold DB model; listed in {miss_path}")


if __name__ == "__main__":
    main()
