"""Train the per-endpoint Random Forests served by demo/app.py.

Follows the pipeline in src/: the same SMILES standardisation and deduplication,
the same Morgan + RDKit descriptor features, the same balanced Bemis-Murcko
scaffold split, and the Random Forest family that scored best among single
models there.

This is a single-seed simplification of the study, which averages three split
seeds and adds the graph networks and the RF + GNN ensemble.

Run:  python demo/train.py --data data/raw/tox21.csv.gz --out demo/artifacts
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)

from toxgraph import (DESC_NAMES, MORGAN_BITS, TASKS, DescriptorScaler,
                      descriptors, design_matrix, morgan_bits, standardise)

FRAC_TRAIN, FRAC_VALID = 0.8, 0.1
SEED = 0
# The grid src/baselines.py searches for Random Forest, scored on validation.
GRID = [{"min_samples_leaf": leaf, "max_features": feat}
        for leaf in (1, 3) for feat in ("sqrt", 0.1)]


def _merge_labels(values):
    """Duplicate labels for one endpoint: agreeing kept, conflicting dropped."""
    v = values.dropna()
    if len(v) == 0:
        return np.nan
    return float(v.iloc[0]) if v.nunique() == 1 else np.nan


def load_clean(path):
    """Standardise, deduplicate before splitting, and attach Murcko scaffolds."""
    raw = pd.read_csv(path)
    raw["smiles_std"] = [standardise(s)[1] for s in raw["smiles"]]
    n_unparseable = int(raw["smiles_std"].isna().sum())
    raw = raw.dropna(subset=["smiles_std"])

    grouped = raw.groupby("smiles_std", sort=False)
    n_merged = int(len(raw) - grouped.ngroups)
    df = grouped[TASKS].agg(_merge_labels).reset_index().rename(columns={"smiles_std": "smiles"})
    df["scaffold"] = [
        MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False)
        for s in df["smiles"]
    ]
    df = df[df[TASKS].notna().any(axis=1)].reset_index(drop=True)
    return df, {"unparseable": n_unparseable, "duplicates_merged": n_merged,
                "compounds": len(df), "unique_scaffolds": int(df["scaffold"].nunique())}


def scaffold_split(df, seed=SEED):
    """Balanced Bemis-Murcko scaffold split, as in src/data.py.

    Whole scaffold groups stay in one partition, so test molecules belong to
    chemical series never seen in training. Groups larger than half the test
    size go to train first, so the big acyclic and benzene groups cannot swamp
    the small validation and test sets.
    """
    n = len(df)
    n_train, n_valid = int(FRAC_TRAIN * n), int(FRAC_VALID * n)
    n_test = n - n_train - n_valid

    groups = defaultdict(list)
    for i, s in enumerate(df["scaffold"].fillna("")):
        groups[s].append(i)
    sets = list(groups.values())
    big = [s for s in sets if len(s) > n_test / 2]
    small = [s for s in sets if len(s) <= n_test / 2]
    rng = random.Random(seed)
    rng.shuffle(big)
    rng.shuffle(small)

    train, valid, test = [], [], []
    for s in big + small:
        if len(train) + len(s) <= n_train:
            train += s
        elif len(valid) + len(s) <= n_valid:
            valid += s
        else:
            test += s
    return np.array(sorted(train)), np.array(sorted(valid)), np.array(sorted(test))


def fit_endpoint(X, y, itr, iva, trees):
    """Grid search on validation ROC-AUC; return (val_auc, params, model)."""
    best = (-np.inf, None, None)
    ytr, yva = y[itr], y[iva]
    for params in GRID:
        model = RandomForestClassifier(
            n_estimators=trees, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED, **params,
        ).fit(X[itr], ytr)
        auc = (roc_auc_score(yva, model.predict_proba(X[iva])[:, 1])
               if 0 < yva.sum() < len(yva) else -np.inf)
        if auc > best[0]:
            best = (auc, params, model)
    return best


def fit_calibrator(p_valid, y_valid):
    """Platt scaling fitted on the validation partition.

    `class_weight='balanced_subsample'` reweights the classes, so the forest's
    raw scores are ranked well but are not probabilities: on an assay with 3%
    actives it will happily output 0.5. A one-dimensional logistic regression on
    held-out scores maps them back onto the real rate. Platt rather than
    isotonic because some endpoints have only a few dozen validation actives.
    """
    if not 0 < y_valid.sum() < len(y_valid):
        return None
    lr = LogisticRegression(C=1e6, solver="lbfgs")  # effectively unregularised
    lr.fit(np.clip(p_valid, 1e-6, 1 - 1e-6).reshape(-1, 1), y_valid)
    return lr


def apply_calibrator(cal, p):
    return p if cal is None else cal.predict_proba(np.clip(p, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="path to tox21.csv.gz")
    ap.add_argument("--out", required=True, help="directory for models.joblib")
    ap.add_argument("--trees", type=int, default=300)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df, stats = load_clean(args.data)
    print(f"{stats['compounds']} compounds after cleaning "
          f"({stats['unparseable']} unparseable, {stats['duplicates_merged']} duplicates merged, "
          f"{stats['unique_scaffolds']} scaffolds)", flush=True)

    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
    fp, desc = morgan_bits(mols), descriptors(mols)
    y = df[TASKS].to_numpy(dtype=float)
    mask = ~np.isnan(y)
    print(f"featurised in {time.time() - t0:.0f}s", flush=True)

    tr, va, te = scaffold_split(df)
    shared = len(set(df["scaffold"].iloc[tr]) & set(df["scaffold"].iloc[te]))
    print(f"scaffold split: train {len(tr)}, valid {len(va)}, test {len(te)}, "
          f"shared train/test scaffolds {shared}", flush=True)

    scaler = DescriptorScaler().fit(desc[tr])  # train only, no leakage
    X = design_matrix(fp, desc, scaler)

    models, calibrators, rows = {}, {}, []
    for t, task in enumerate(TASKS):
        itr, iva, ite = tr[mask[tr, t]], va[mask[va, t]], te[mask[te, t]]
        val_auc, params, model = fit_endpoint(X, y[:, t], itr, iva, args.trees)
        p = model.predict_proba(X[ite])[:, 1]
        yte, yva = y[ite, t], y[iva, t]
        ok = 0 < yte.sum() < len(yte)

        cal = fit_calibrator(model.predict_proba(X[iva])[:, 1], yva)
        p_cal = apply_calibrator(cal, p)
        brier_raw = brier_score_loss(yte, p) if ok else float("nan")
        brier_cal = brier_score_loss(yte, p_cal) if ok else float("nan")
        # Keep the calibrator only where it actually helps on held-out data.
        if not (ok and brier_cal < brier_raw):
            cal, brier_cal = None, brier_raw

        auc = roc_auc_score(yte, p) if ok else float("nan")
        pr = average_precision_score(yte, p) if ok else float("nan")
        models[task], calibrators[task] = model, cal
        rows.append({"endpoint": task, "n_train": len(itr), "n_test": len(ite),
                     "prevalence": float(y[itr, t].mean()), "roc_auc": float(auc),
                     "pr_auc": float(pr), "val_roc_auc": float(val_auc),
                     "brier_raw": float(brier_raw), "brier_calibrated": float(brier_cal),
                     "calibrated": cal is not None,
                     **{k: str(v) for k, v in params.items()}})
        print(f"  {task:15s} ROC-AUC={auc:.3f}  PR-AUC={pr:.3f}  "
              f"Brier {brier_raw:.3f}->{brier_cal:.3f}{'' if cal else ' (kept raw)'}  "
              f"(val={val_auc:.3f}, {params})", flush=True)

    metrics = pd.DataFrame(rows)
    mean_auc = float(metrics["roc_auc"].mean())
    print(f"\nmean test ROC-AUC over 12 endpoints: {mean_auc:.4f}")
    print(f"mean test Brier: {metrics['brier_raw'].mean():.4f} raw -> "
          f"{metrics['brier_calibrated'].mean():.4f} calibrated "
          f"({int(metrics['calibrated'].sum())}/12 endpoints kept a calibrator)")
    print(f"total {time.time() - t0:.0f}s")

    joblib.dump(
        {
            "models": models,
            "calibrators": calibrators,
            "scaler": scaler,
            "desc_names": DESC_NAMES,
            "metrics": metrics,
            "mean_roc_auc": mean_auc,
            "mean_brier_raw": float(metrics["brier_raw"].mean()),
            "mean_brier_calibrated": float(metrics["brier_calibrated"].mean()),
            # Packed training fingerprints for the app's applicability-domain check.
            "train_fp_packed": np.packbits(fp[tr], axis=1),
            "train_smiles": df["smiles"].to_numpy()[tr],
            "train_y": y[tr],  # for the app's read-across panel
            "feature_importances": {k: v.feature_importances_[:MORGAN_BITS].astype(np.float32)
                                    for k, v in models.items()},
            "stats": stats,
            "tasks": TASKS,
        },
        out / "models.joblib",
        compress=3,
    )
    metrics.to_csv(out / "test_metrics.csv", index=False)
    (out / "stats.json").write_text(json.dumps({**stats, "mean_roc_auc": mean_auc}, indent=2))
    print(f"saved {out / 'models.joblib'} "
          f"({(out / 'models.joblib').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
