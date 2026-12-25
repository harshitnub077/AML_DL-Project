"""ToxGraph demo: screen a molecule against the 12 Tox21 toxicity endpoints.

Serves the per-endpoint Random Forests trained by demo/train.py, which follow
the pipeline in src/: Morgan fingerprints plus RDKit descriptors, a leakage-safe
Bemis-Murcko scaffold split, one model per assay.

A score on its own is not useful, so every prediction is shown with three things
that say how much to trust it:

  * the endpoint's held-out ROC-AUC, so a weak assay cannot look confident;
  * an applicability-domain check, because the study found accuracy collapses on
    chemistry unlike the training set;
  * the nearest measured compounds and what they actually did in that assay.

Run:  streamlit run demo/app.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

sys.path.insert(0, str(Path(__file__).parent))  # so `streamlit run demo/app.py` works
from toxgraph import (MORGAN_BITS, atom_attributions, descriptors, design_matrix,
                      morgan_bits, standardise, tanimoto_to_library)

ARTIFACTS = Path(__file__).parent / "artifacts" / "models.joblib"
BATCH_LIMIT = 500

ASSAYS = {
    "NR-AR": ("Androgen receptor", "Disrupts testosterone signalling"),
    "NR-AR-LBD": ("Androgen receptor (LBD)", "Binds the androgen receptor directly"),
    "NR-AhR": ("Aryl hydrocarbon receptor", "The pathway dioxins trigger"),
    "NR-Aromatase": ("Aromatase", "Blocks oestrogen synthesis"),
    "NR-ER": ("Oestrogen receptor", "Mimics or blocks oestrogen"),
    "NR-ER-LBD": ("Oestrogen receptor (LBD)", "Binds the oestrogen receptor directly"),
    "NR-PPAR-gamma": ("PPAR-gamma", "Disturbs fat and glucose regulation"),
    "SR-ARE": ("Antioxidant response", "Triggers oxidative-stress defences"),
    "SR-ATAD5": ("ATAD5 (genotoxicity)", "Signals DNA damage"),
    "SR-HSE": ("Heat-shock response", "Triggers the protein-damage response"),
    "SR-MMP": ("Mitochondrial toxicity", "Disrupts mitochondrial membrane potential"),
    "SR-p53": ("p53 pathway", "Activates the p53 damage response"),
}
NR_LABEL = "Nuclear receptor (hormone) pathways"
SR_LABEL = "Stress response pathways"

EXAMPLES = {
    "Bisphenol A (plastics, known oestrogenic)": "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
    "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Genistein (soy isoflavone)": "Oc1ccc(cc1)-c1coc2cc(O)cc(O)c2c1=O",
    "Paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "Rotenone (mitochondrial poison)": "COc1cc2c(cc1OC)C1(O)COc3cc(OC)c(OC)cc3C1O2",
}


# --------------------------------------------------------------------------- #
# Model loading and prediction
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading models…")
def load_artifacts():
    if not ARTIFACTS.exists():
        return None
    a = joblib.load(ARTIFACTS)
    train_fp = np.unpackbits(a["train_fp_packed"], axis=1)[:, :MORGAN_BITS]
    a["train_fp"] = train_fp.astype(np.float32)
    a["train_popcount"] = train_fp.sum(axis=1, dtype=np.float32)
    a["auc_by_endpoint"] = dict(zip(a["metrics"]["endpoint"], a["metrics"]["roc_auc"]))
    a.setdefault("calibrators", {})
    return a


def featurise(mol, art):
    """Featurise exactly as training did, via the shared module."""
    fp = morgan_bits([mol])
    return design_matrix(fp, descriptors([mol]), art["scaler"]), fp[0]


def predict(X, art):
    """Calibrated probability per endpoint, for one or many molecules."""
    out = {}
    for task in art["tasks"]:
        p = art["models"][task].predict_proba(X)[:, 1]
        cal = art["calibrators"].get(task)
        if cal is not None:
            p = cal.predict_proba(np.clip(p, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]
        out[task] = p
    return out


def neighbours(fp, art, k=3):
    """The k closest training molecules by Tanimoto, with their measured labels."""
    sims = tanimoto_to_library(fp, art["train_fp"], art["train_popcount"])
    idx = np.argsort(sims)[::-1][:k]
    return [(float(sims[i]), art["train_smiles"][i], art["train_y"][i]) for i in idx]


def domain_verdict(sim):
    if sim >= 0.999:
        return ("in the training set", "ℹ️",
                "This exact molecule is one the models trained on, so its scores recall "
                "the training labels rather than test the models.")
    if sim >= 0.7:
        return ("in domain", "✅",
                "Close to the training set, where the models scored about 0.87 ROC-AUC.")
    if sim >= 0.4:
        return ("borderline", "⚠️",
                "Moderately similar to the training set. Treat these scores as indicative.")
    return ("out of domain", "🚫",
            "Unlike anything in the training set. The study found accuracy collapses here — "
            "treat this as a guess, not a prediction.")


def draw_attribution(mol, weights, size=(420, 330)):
    """Colour atoms by how much they push the prediction up (red) or down (blue)."""
    scale = float(np.abs(weights).max()) or 1.0
    colors, atoms = {}, []
    for i, w in enumerate(weights):
        v = abs(w) / scale
        if v < 0.12:  # leave near-neutral atoms uncoloured
            continue
        atoms.append(i)
        colors[i] = (1.0, 1.0 - 0.75 * v, 1.0 - 0.75 * v) if w > 0 else \
                    (1.0 - 0.75 * v, 1.0 - 0.75 * v, 1.0)
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    d.drawOptions().useBWAtomPalette()
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol, highlightAtoms=atoms, highlightAtomColors=colors)
    d.FinishDrawing()
    return d.GetDrawingText()


# --------------------------------------------------------------------------- #
st.set_page_config(page_title="ToxGraph — Tox21 toxicity screening", page_icon="🧪",
                   layout="wide")
st.title("🧪 ToxGraph")
st.caption("Screens a molecule against the 12 Tox21 toxicity endpoints, and tells you "
           "when it should not be trusted.")

art = load_artifacts()
if art is None:
    st.error("Models not found. Build them first:\n\n```bash\n"
             "python demo/train.py --data data/raw/tox21.csv.gz --out demo/artifacts\n```")
    st.stop()

with st.sidebar:
    st.header("About")
    n_cal = int(art["metrics"]["calibrated"].sum()) if "calibrated" in art["metrics"] else 0
    st.markdown(
        f"""
**{art['stats']['compounds']:,} compounds** across {art['stats']['unique_scaffolds']:,}
scaffolds, 12 assays. A Random Forest per endpoint on Morgan fingerprints plus
{len(art['desc_names'])} RDKit descriptors.

Evaluated on a **Bemis–Murcko scaffold split**, so test molecules have structures the
model never saw. Duplicates were merged before splitting, so no compound sits on both
sides.

**Mean test ROC-AUC: {art['mean_roc_auc']:.3f}**

Scores are Platt-scaled on held-out data, kept only for the {n_cal} of 12 endpoints
where it improved the Brier score.

In the full study, this model family beat the graph neural networks on unseen
scaffolds, and an RF + GNN ensemble reached 0.844.
        """
    )
    st.markdown("[Source and full study](https://github.com/harshitnub077/AML_DL-Project)")

single, batch = st.tabs(["Single molecule", "Batch screening"])

# --------------------------------------------------------------------------- #
with single:
    choice = st.selectbox("Start from an example, or type your own below", list(EXAMPLES))
    smiles_in = st.text_input("SMILES", EXAMPLES[choice],
                              help="A SMILES string, e.g. CCO for ethanol")

    mol, canonical = standardise(smiles_in)
    if mol is None:
        st.error("That is not a SMILES string RDKit can parse. Try one of the examples.")
        st.stop()

    X, fp = featurise(mol, art)
    probs = {t: float(v[0]) for t, v in predict(X, art).items()}
    nn = neighbours(fp, art)
    sim, nn_smiles, _ = nn[0]
    verdict, icon, verdict_text = domain_verdict(sim)

    left, right = st.columns([1, 2])

    with left:
        st.image(Draw.MolToImage(mol, size=(330, 280)), caption=canonical)
        st.metric("Closest training molecule", f"{sim:.2f} Tanimoto")
        st.markdown(f"{icon} **{verdict.capitalize()}** — {verdict_text}")

    with right:
        table = pd.DataFrame([
            {"Endpoint": ASSAYS[t][0], "Probability": probs[t],
             "Model ROC-AUC": art["auc_by_endpoint"][t], "What it means": ASSAYS[t][1],
             "Group": NR_LABEL if t.startswith("NR") else SR_LABEL, "key": t}
            for t in art["tasks"]
        ]).sort_values("Probability", ascending=False)

        if verdict == "out of domain":
            st.warning("This molecule is outside the training chemistry — read the "
                       "scores below with that in mind.")
        flagged = table[table["Probability"] >= 0.5]
        if len(flagged) == 0:
            st.success("No endpoint scored above 0.5.")
        else:
            st.info(f"**{len(flagged)} of 12 endpoints scored above 0.5** — highest: "
                    f"{', '.join(flagged['Endpoint'].head(3))}.")

        for group in (NR_LABEL, SR_LABEL):
            part = table[table["Group"] == group].drop(columns=["Group", "key"])
            st.markdown(f"**{group}**")
            st.dataframe(
                part, hide_index=True, use_container_width=True,
                column_config={
                    "Probability": st.column_config.ProgressColumn(
                        "Probability", min_value=0.0, max_value=1.0, format="%.2f"),
                    "Model ROC-AUC": st.column_config.NumberColumn(
                        "Model ROC-AUC", format="%.3f",
                        help="Accuracy on held-out scaffolds. 0.5 is a coin flip."),
                },
            )

    st.divider()
    st.subheader("Why the model said that")
    focus_label = st.selectbox(
        "Endpoint to explain", list(table["Endpoint"]),
        help="Ordered by probability, so the highest-scoring endpoint comes first.")
    focus = table.set_index("Endpoint").loc[focus_label, "key"]

    exp_left, exp_right = st.columns([1, 1])
    with exp_left:
        weights = atom_attributions(mol, X[0], art["models"][focus])
        try:
            st.image(draw_attribution(mol, weights),
                     caption="Red pushes the score up, blue pulls it down")
        except Exception:
            st.info("Structure highlighting needs RDKit's Cairo drawing support.")
        st.caption(
            "Each atom is switched off in turn — every fingerprint bit it helped set is "
            "zeroed — and the model is asked again. The change in probability is that "
            "atom's contribution."
        )
    with exp_right:
        st.markdown(f"**Nearest measured compounds — {ASSAYS[focus][0]}**")
        t_index = art["tasks"].index(focus)
        for s, smi, labels in nn:
            label = labels[t_index]
            measured = ("not measured" if np.isnan(label)
                        else ("active" if label == 1 else "inactive"))
            nn_mol = Chem.MolFromSmiles(smi)
            cols = st.columns([1, 2])
            with cols[0]:
                if nn_mol:
                    st.image(Draw.MolToImage(nn_mol, size=(150, 120)))
            with cols[1]:
                st.markdown(f"**{s:.2f} Tanimoto** — measured **{measured}**")
                st.caption(smi)
        st.caption("Read-across: what the closest measured compounds actually did in "
                   "this assay. If they disagree with the score above, trust them.")

    with st.expander("How to read these numbers"):
        st.markdown(
            """
* **Probability** is the model's score that the compound is active in that assay. It is
  not a probability of harm to a person: Tox21 assays are cell-based screens, not
  toxicity verdicts.
* **Model ROC-AUC** is that endpoint's accuracy on molecules whose scaffolds were held
  out. Endpoints with few positives score worse, so a high probability on a weak
  endpoint means less.
* **Tanimoto similarity** compares the molecule to the closest one the model trained on.
  The study found ROC-AUC falls from about 0.87 for close matches to near chance for
  novel chemistry, which is why the domain check comes first.
* This is a research demo on public Tox21 data, not a safety assessment.
            """
        )

# --------------------------------------------------------------------------- #
with batch:
    st.markdown(
        f"Screen up to {BATCH_LIMIT} molecules at once. Upload a CSV with a "
        "`smiles` column, or paste one SMILES per line."
    )
    up = st.file_uploader("CSV file", type="csv")
    pasted = st.text_area("…or paste SMILES, one per line", height=120,
                          placeholder="CCO\nCC(=O)Oc1ccccc1C(=O)O")

    smiles_list = []
    if up is not None:
        frame = pd.read_csv(up)
        col = next((c for c in frame.columns if c.strip().lower() == "smiles"), None)
        if col is None:
            st.error(f"No `smiles` column found. Columns: {', '.join(map(str, frame.columns))}")
        else:
            smiles_list = frame[col].dropna().astype(str).tolist()
    elif pasted.strip():
        smiles_list = [s.strip() for s in pasted.splitlines() if s.strip()]

    if smiles_list:
        if len(smiles_list) > BATCH_LIMIT:
            st.warning(f"{len(smiles_list)} molecules given; screening the first {BATCH_LIMIT}.")
            smiles_list = smiles_list[:BATCH_LIMIT]

        with st.spinner(f"Screening {len(smiles_list)} molecules…"):
            parsed = [(s, *standardise(s)) for s in smiles_list]
            good = [(s, m, c) for s, m, c in parsed if m is not None]
            bad = [s for s, m, _ in parsed if m is None]

            if good:
                mols = [m for _, m, _ in good]
                fps = morgan_bits(mols)
                Xb = design_matrix(fps, descriptors(mols), art["scaler"])
                preds = predict(Xb, art)
                sims = np.array([
                    tanimoto_to_library(f, art["train_fp"], art["train_popcount"]).max()
                    for f in fps
                ])
                out = pd.DataFrame({
                    "input": [s for s, _, _ in good],
                    "canonical_smiles": [c for _, _, c in good],
                    "nearest_tanimoto": sims.round(3),
                    "domain": [domain_verdict(s)[0] for s in sims],
                })
                for t in art["tasks"]:
                    out[t] = preds[t].round(3)
                out.insert(4, "endpoints_over_0.5",
                           (np.column_stack([preds[t] for t in art["tasks"]]) >= 0.5).sum(axis=1))

        if bad:
            st.warning(f"{len(bad)} could not be parsed: {', '.join(bad[:5])}"
                       f"{'…' if len(bad) > 5 else ''}")
        if good:
            n_out = int((out["domain"] == "out of domain").sum())
            st.success(f"Screened {len(out)} molecules. "
                       f"{n_out} fell outside the training chemistry.")
            st.dataframe(out, hide_index=True, use_container_width=True)
            st.download_button("Download results as CSV",
                               out.to_csv(index=False).encode(),
                               "toxgraph_predictions.csv", "text/csv")
