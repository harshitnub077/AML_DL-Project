"""Featurisation shared by demo/train.py and demo/app.py.

Training and serving must featurise molecules identically, so both import from
here. Keeping DescriptorScaler in this module (rather than in the training
script) also means the saved models unpickle anywhere this package is importable.

Mirrors src/features.py for the fingerprint path.
"""
from collections import defaultdict

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]
MORGAN_RADIUS, MORGAN_BITS = 2, 2048
DESC_NAMES = [n for n, _ in Descriptors.descList]

_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
_fragment_chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)


def standardise(smiles):
    """RDKit cleanup, largest organic fragment, canonical SMILES.

    Returns (mol, canonical_smiles), or (None, None) if RDKit cannot parse it.
    Salts and counter-ions are stripped, exactly as in training.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:  # RDKit parses "" into an empty mol
        return None, None
    try:
        mol = _fragment_chooser.choose(rdMolStandardize.Cleanup(mol))
    except Exception:
        return None, None
    if mol is None or mol.GetNumAtoms() == 0:
        return None, None
    return mol, Chem.MolToSmiles(mol, canonical=True)


def morgan_bits(mols):
    """(n, MORGAN_BITS) uint8 Morgan/ECFP4 fingerprint matrix."""
    X = np.zeros((len(mols), MORGAN_BITS), dtype=np.uint8)
    for i, m in enumerate(mols):
        DataStructs.ConvertToNumpyArray(_morgan.GetFingerprint(m), X[i])
    return X


def descriptors(mols):
    """(n, len(DESC_NAMES)) matrix of RDKit 2D physicochemical descriptors."""
    X = np.zeros((len(mols), len(DESC_NAMES)), dtype=np.float64)
    for i, m in enumerate(mols):
        d = Descriptors.CalcMolDescriptors(m)
        X[i] = [d[n] for n in DESC_NAMES]
    return X


class DescriptorScaler:
    """Signed log, median imputation, standardisation, clipping.

    Fitted on the training partition only, so no test information leaks in.
    """

    def fit(self, X):
        X = self._log(X)
        self.median_ = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), self.median_, X)
        self.keep_ = X.std(axis=0) > 1e-8  # drop constant columns
        self.scaler_ = StandardScaler().fit(X[:, self.keep_])
        return self

    def transform(self, X):
        X = self._log(X)
        X = np.where(np.isnan(X), self.median_, X)
        return np.clip(self.scaler_.transform(X[:, self.keep_]), -10, 10).astype(np.float32)

    @staticmethod
    def _log(X):
        X = np.where(np.isfinite(X), X, np.nan)
        return np.sign(X) * np.log1p(np.abs(X))


def design_matrix(fp, desc, scaler):
    """Fingerprint bits beside scaled descriptors: the models' input."""
    return np.hstack([fp.astype(np.float32), scaler.transform(desc)])


def atom_bit_map(mol):
    """Which fingerprint bits each atom contributes to.

    A Morgan bit stands for a circular environment: a centre atom and every atom
    within `radius` bonds of it. Inverting that relation tells us, for one atom,
    exactly which columns of the feature vector it switched on.
    """
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    _morgan.GetFingerprint(mol, additionalOutput=ao)

    atom_bits = defaultdict(set)
    for bit, environments in ao.GetBitInfoMap().items():
        for centre, radius in environments:
            if radius == 0:
                atom_bits[centre].add(bit)
                continue
            bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, centre)
            atom_bits[centre].add(bit)
            for b in bonds:
                bond = mol.GetBondWithIdx(b)
                atom_bits[bond.GetBeginAtomIdx()].add(bit)
                atom_bits[bond.GetEndAtomIdx()].add(bit)
    return atom_bits


def atom_attributions(mol, X_row, model):
    """How much each atom supports the model's score, by occlusion.

    Masking an atom means switching off every fingerprint bit that atom helped
    set, then asking the model again. The fall in probability is that atom's
    contribution: positive means the atom pushes the prediction up, negative
    means it pushes it down. Descriptors are left untouched, so the comparison
    isolates structure.

    All masked variants go through the model in a single batched call.
    """
    n_atoms = mol.GetNumAtoms()
    atom_bits = atom_bit_map(mol)
    masked = np.repeat(X_row.reshape(1, -1), n_atoms, axis=0)
    for i in range(n_atoms):
        bits = list(atom_bits.get(i, ()))
        if bits:
            masked[i, bits] = 0.0

    base = model.predict_proba(X_row.reshape(1, -1))[0, 1]
    dropped = model.predict_proba(masked)[:, 1]
    return base - dropped


def tanimoto_to_library(fp_row, library_fp, library_popcount):
    """Tanimoto similarity of one fingerprint against a whole library.

    |A ∩ B| / (|A| + |B| − |A ∩ B|), vectorised as one matrix product.
    """
    q = fp_row.astype(np.float32)
    inter = library_fp @ q
    union = library_popcount + q.sum() - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
