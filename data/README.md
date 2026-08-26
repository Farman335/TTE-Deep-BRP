# Dataset Preparation

TTE-Deep-BRP is evaluated on a curated set of bacterial resistance
protein (BRP) and non-BRP sequences described in Section 2.1 of the
manuscript. These sequences are drawn from UniProt and are **not
redistributed in this repository** -- retrieve them using the query
strategy below and place the resulting FASTA files in this folder.

## Uploaded raw datasets (added)

The following files were supplied by the user and placed here:

- `Training_dataset.txt` — combined training sequences (headers: UniProt accession only; 13,282 entries). Labels are not present in this file.
- `Testing_dataset.txt` — combined testing sequences with labels in headers (`>ACCESSION|1` for BRP / positive, `>ACCESSION|2` for non-BRP / negative).
- Parsed independent-test splits derived from `Testing_dataset.txt`:
  - `independent_test_positive.fasta` (821 BRP sequences)
  - `independent_test_negative.fasta` (432 non-BRP sequences)

Feature-importance rankings (NMBAC / ProtBert / TAC) are available at
`../results/feature_importance.xlsx`.

## Expected layout

```
data/
  train_positive.fasta                # 1,209 BRP sequences
  train_negative.fasta                # 1,196 non-BRP sequences
  test_positive.fasta                 # 303 BRP sequences (held-out 20% split)
  test_negative.fasta                 # 299 non-BRP sequences
  independent_test_positive.fasta     # 821 sequences (from uploaded Testing_dataset.txt)
  independent_test_negative.fasta     # 432 sequences (from uploaded Testing_dataset.txt)
  Training_dataset.txt                # raw uploaded training set
  Testing_dataset.txt                 # raw uploaded testing set
  accessions.txt                      # one UniProt accession per line, for fetch_structures.py
  structures/                         # AlphaFold DB .pdb files, populated by fetch_structures.py
```

Each FASTA header must be the UniProt accession (used to fetch the
matching AlphaFold DB structure for TAC extraction):

```
>P0A6E4
MTVITDLR...
```

## Source query (Section 2.1.1)

- **Positive class (BRP):** UniProt sequences annotated with
  antibiotic/bacterial resistance function.
- **Negative class (non-BRP):** UniProt sequences retrieved with a
  complementary query using a "NOT resistance" exclusion condition, to
  avoid functionally related or homologous sequences biasing training.

## Preprocessing (Section 2.1.2)

1. CD-HIT clustering at a 25% sequence-identity threshold (`cdhit -c 0.25`)
   to remove redundancy within each class.
2. Remove sequences containing non-standard residue codes (`X`, `B`, `Z`).
3. Keep only sequences with 50-1,000 residues.
4. Verify all retained sequences use only the 20 canonical amino acids.

## Splitting (Section 2.1.3)

80:20 stratified random split into `train_*` / `test_*` files.

## Independent test set (Section 2.1.4) -- AUTHORS TO COMPLETE

The manuscript's Results section reports a separate "independent
testing dataset" (Table 5) whose provenance is not yet documented (see
the placeholder added to Section 2.1.4 of the manuscript). Before this
loader can be pointed at real independent-test files, document:

1. Where these sequences came from (a later UniProt release, a
   different curated resource, or a held-out portion excluded from the
   CD-HIT clustering above).
2. The exact number of BRP / non-BRP sequences.
3. Confirmation, via CD-HIT or BLAST against the training pool, that
   none of these sequences overlap with `train_*` or `test_*`.

Do not substitute the `test_*` split for this file under a different
name without resolving the numerical discrepancy noted in the
manuscript (Table 3 vs. Table 5 report different GAC-CNN metrics on
what are currently two ambiguously-related "testing" sets).
