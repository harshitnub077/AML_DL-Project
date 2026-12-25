# ToxGraph demo

An interactive front end for the Tox21 study in this repository. Paste a SMILES
string and it screens the molecule against all 12 Tox21 endpoints, showing each
model's held-out accuracy and whether the molecule is close enough to the
training chemistry for the prediction to mean anything.

| | |
| --- | --- |
| **Per-atom explanations** | Each atom is masked in turn and the model re-queried, so you can see which groups drove the score |
| **Read-across** | The nearest measured compounds and what they actually did in that assay |
| **Calibrated scores** | Platt scaling fitted on held-out data, kept only where it improved the Brier score |
| **Applicability domain** | Every prediction labelled in-domain, borderline or out-of-domain before you read it |
| **Batch screening** | Up to 500 molecules from a CSV or pasted list, with a CSV of results back |

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

## What it serves

One Random Forest per endpoint, trained by `demo/train.py`. The pipeline follows
`src/`:

| Step | Detail |
| --- | --- |
| Cleaning | RDKit standardisation, largest organic fragment, canonical SMILES |
| Deduplication | merged on canonical SMILES **before** splitting; conflicting labels dropped |
| Features | Morgan/ECFP4 (radius 2, 2048 bits) + the full RDKit 2D descriptor set |
| Scaling | signed log, median imputation, standardisation — **fitted on train only** |
| Split | balanced Bemis–Murcko scaffold split, so test scaffolds are unseen |
| Model | Random Forest per endpoint, `class_weight='balanced_subsample'`, grid searched on validation ROC-AUC |
| Calibration | Platt scaling fitted on validation, kept per endpoint only where test Brier improved |

Missing labels are never imputed: each endpoint trains and scores only on the
molecules actually measured in that assay.

## Why the scores are calibrated

`class_weight='balanced_subsample'` reweights the classes so the forest can learn
from assays where only 3% of compounds are active. It ranks well, but its raw
scores are not probabilities. A one-dimensional logistic regression fitted on the
validation partition maps them back onto the observed rate. It is kept only for
the endpoints where it actually improved the held-out Brier score, and the raw
score is used for the rest; `demo/train.py` prints both.

## How the per-atom explanation works

Masking an atom means switching off every Morgan bit that atom helped set, then
asking the model again. The fall in predicted probability is that atom's
contribution. Every masked variant goes through the model in one batched call, so
a whole molecule is explained in well under a second. Descriptors are left
untouched, which isolates structure from bulk properties.

This is attribution for one prediction, not a global importance ranking, and it
inherits the fingerprint's blind spots: an atom whose environments collide with
another's in the 2048-bit hash will share the credit.

## Why the demo shows an applicability domain

The study's clearest finding is that every model degrades on unfamiliar
chemistry: ROC-AUC falls from roughly 0.87 for molecules close to the training
set towards chance for novel scaffolds. A screening tool that hides this is
misleading, so the app computes the Tanimoto similarity to the nearest training
molecule and labels each prediction in-domain, borderline, or out-of-domain
before showing any score.

## Rebuilding the models

```bash
python demo/train.py --data data/raw/tox21.csv.gz --out demo/artifacts
```

Takes a few minutes on a laptop CPU and writes `models.joblib`,
`test_metrics.csv` and `stats.json`. The demo's single-seed Random Forest is a
simplification of the full study, which averages three split seeds and adds the
graph networks and the RF + GNN ensemble; see the root `README.md` for those
results.

## Limitations

Tox21 assays are cell-based screens. A high score means a compound looks like
actives in that assay, not that it is harmful to people. This is a research
demo, not a safety assessment.
