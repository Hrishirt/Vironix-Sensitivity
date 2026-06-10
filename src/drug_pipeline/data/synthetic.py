"""Synthetic GDSC-shaped data for offline development and CI.

Generates data with the *same schema* as the real GDSC files plus genuine
latent structure, so the full pipeline (PCA -> features -> models -> SHAP ->
API) runs end-to-end and the models learn a real (synthetic) signal.

Real chemistry: SMILES are genuine approved oncology drugs, so RDKit produces
valid Morgan fingerprints.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from drug_pipeline.data import schema as S

# (drug_name, canonical_smiles) for real small-molecule oncology drugs.
REAL_DRUGS: list[tuple[str, str]] = [
    ("Erlotinib", "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"),
    ("Gefitinib", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"),
    ("Imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
    ("Lapatinib", "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1"),
    ("Sorafenib", "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"),
    ("Sunitinib", "CCN(CC)CCNC(=O)c1c(C)[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c1C"),
    ("Dasatinib", "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1"),
    ("Nilotinib", "Cc1cn(-c2cc(NC(=O)c3ccc(C)c(Nc4nccc(-c5cccnc5)n4)c3)cc(C(F)(F)F)c2)cn1"),
    ("Vemurafenib", "CCCS(=O)(=O)Nc1ccc(F)c(C(=O)c2c[nH]c3ncc(-c4ccc(Cl)cc4)cc23)c1F"),
    ("Crizotinib", "CC(Oc1cc(-c2cnn(C3CCNCC3)c2)cnc1N)c1c(Cl)ccc(F)c1Cl"),
    ("Paclitaxel", "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(c1ccccc1)NC(=O)c1ccccc1)O)O)OC(=O)c1ccccc1)(CO4)OC(=O)C)O)C)OC(=O)C"),
    ("Doxorubicin", "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)CC(O)(C(=O)CO)CC3OC1CC(N)C(O)C(C)O1"),
    ("Gemcitabine", "Nc1ccn(C2OC(CO)C(O)C2(F)F)c(=O)n1"),
    ("Cisplatin", "N.N.Cl[Pt]Cl"),
    ("Tamoxifen", "CC/C(=C(\\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1"),
    ("Olaparib", "O=C(c1ccc(CC2=NNC(=O)c3ccccc32)cc1F)N1CCN(C(=O)C2CC2)CC1"),
    ("Bortezomib", "CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)c1cnccn1)B(O)O"),
    ("Trametinib", "Cc1ccc2c(c1)C(=O)N(c1ccccc1)C(=O)N2C1CC1Nc1ncc(I)cc1F"),
    ("Palbociclib", "CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCNCC4)nc3)nc2n(C2CCCC2)c1=O"),
    ("Axitinib", "CNC(=O)c1ccccc1Sc1ccc2[nH]nc(/C=C/c3ccccn3)c2c1"),
]


def generate(
    n_cell_lines: int = 220,
    n_genes: int = 1800,
    n_latent: int = 12,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Return synthetic ``response``, ``drugs`` and ``expression`` frames.

    Returns
    -------
    dict with keys ``response``, ``drugs``, ``expression``.
    """
    rng = np.random.default_rng(seed)

    # ---- Cell lines & latent biology ----
    cosmic_ids = (900000 + np.arange(n_cell_lines)).astype(int)
    cell_names = [f"CL-{i:04d}" for i in range(n_cell_lines)]
    latent = rng.normal(size=(n_cell_lines, n_latent))

    # Genes are linear combinations of latent factors + noise (so PCA recovers them).
    gene_loadings = rng.normal(size=(n_latent, n_genes))
    expr = latent @ gene_loadings + rng.normal(scale=0.4, size=(n_cell_lines, n_genes))
    expr = expr + 7.0  # shift to roughly RMA-like positive range
    gene_cols = [f"{S.GENE_PREFIX}G{j:05d}" for j in range(n_genes)]
    expression = pd.DataFrame(expr, index=cosmic_ids, columns=gene_cols)
    expression.index.name = S.COSMIC_ID

    # ---- Drugs ----
    drug_ids = list(range(1, len(REAL_DRUGS) + 1))
    drugs = pd.DataFrame(
        {
            S.DRUG_ID: pd.array(drug_ids, dtype="Int64"),
            S.DRUG_NAME: [d[0] for d in REAL_DRUGS],
            S.PUBCHEM_ID: ["" for _ in REAL_DRUGS],
            S.SMILES: [d[1] for d in REAL_DRUGS],
        }
    )

    # Each drug responds to a subset of latent factors.
    drug_weights = rng.normal(size=(len(REAL_DRUGS), n_latent)) * (
        rng.random(size=(len(REAL_DRUGS), n_latent)) < 0.5
    )
    drug_bias = rng.normal(scale=1.0, size=len(REAL_DRUGS))

    # ---- Drug response (full cross of cell lines x drugs, then subsample) ----
    records = []
    for d_idx, d_id in enumerate(drug_ids):
        signal = latent @ drug_weights[d_idx] + drug_bias[d_idx]
        ln_ic50 = signal + rng.normal(scale=0.7, size=n_cell_lines)
        # AUC loosely anti-correlated with ln_ic50, bounded to [0, 1].
        auc = 1.0 / (1.0 + np.exp(-(ln_ic50 - ln_ic50.mean()) / ln_ic50.std()))
        for c_idx in range(n_cell_lines):
            # Keep ~70% of pairs to mimic missing screens.
            if rng.random() < 0.7:
                records.append(
                    {
                        S.COSMIC_ID: int(cosmic_ids[c_idx]),
                        S.CELL_LINE: cell_names[c_idx],
                        S.DRUG_ID: int(d_id),
                        S.DRUG_NAME: REAL_DRUGS[d_idx][0],
                        S.LN_IC50: float(ln_ic50[c_idx]),
                        S.AUC: float(auc[c_idx]),
                    }
                )
    response = pd.DataFrame.from_records(records)
    response[S.COSMIC_ID] = response[S.COSMIC_ID].astype("Int64")
    response[S.DRUG_ID] = response[S.DRUG_ID].astype("Int64")

    return {"response": response, "drugs": drugs, "expression": expression}
