"""Research-grade evaluation of drug-sensitivity models.

Goes beyond a single held-out split to provide the kind of rigour expected in a
pharmacogenomics study:

* **Baselines** - global mean and per-drug mean, so model lift is interpretable.
* **Two generalisation regimes**, each with grouped K-fold cross-validation:
    - *leave-cell-lines-out* (predict for unseen tumours)
    - *leave-drugs-out*      (predict for unseen compounds; much harder)
* **Per-drug correlation** distribution (how the model does drug-by-drug),
  the standard GDSC reporting unit.

Reported metrics are mean +/- std across folds for Pearson, RMSE and R^2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from drug_pipeline.config import get_settings
from drug_pipeline.data import schema as S
from drug_pipeline.features.assemble import FeatureMatrix, build_feature_matrix
from drug_pipeline.features.expression import ExpressionReducer
from drug_pipeline.features.fingerprints import compute_fingerprints
from drug_pipeline.logging_conf import get_logger
from drug_pipeline.models.gbm import GBMRegressor
from drug_pipeline.models.metrics import RegressionMetrics, evaluate
from drug_pipeline.pipeline.prepare import prepare

logger = get_logger(__name__)


@dataclass
class FoldResult:
    method: str
    regime: str
    pearson: list[float] = field(default_factory=list)
    rmse: list[float] = field(default_factory=list)
    r2: list[float] = field(default_factory=list)

    def add(self, m: RegressionMetrics) -> None:
        self.pearson.append(m.pearson)
        self.rmse.append(m.rmse)
        self.r2.append(m.r2)

    def summary(self) -> dict:
        def ms(xs: list[float]) -> dict:
            arr = np.asarray(xs, dtype=float)
            return {"mean": float(arr.mean()), "std": float(arr.std())}

        return {
            "method": self.method,
            "regime": self.regime,
            "n_folds": len(self.pearson),
            "pearson": ms(self.pearson),
            "rmse": ms(self.rmse),
            "r2": ms(self.r2),
        }


# ----------------------- baselines -----------------------
def _global_mean_pred(y_train: np.ndarray, n_test: int) -> np.ndarray:
    return np.full(n_test, float(y_train.mean()), dtype=float)


def _per_drug_mean_pred(
    y_train: np.ndarray, drug_train: np.ndarray, drug_test: np.ndarray
) -> np.ndarray:
    """Predict each test row with the mean ln(IC50) of its drug in train."""
    global_mean = float(y_train.mean())
    means = pd.Series(y_train).groupby(drug_train).mean().to_dict()
    return np.array([means.get(d, global_mean) for d in drug_test], dtype=float)


# ----------------------- CV core -----------------------
def _cv_regime(
    fm: FeatureMatrix,
    groups: np.ndarray,
    regime: str,
    n_splits: int,
    seed: int,
    run_gbm: bool,
) -> list[FoldResult]:
    gkf = GroupKFold(n_splits=n_splits)
    results = {
        "global_mean": FoldResult("global_mean", regime),
        "per_drug_mean": FoldResult("per_drug_mean", regime),
        "ridge": FoldResult("ridge", regime),
    }
    if run_gbm:
        results["gbm"] = FoldResult("gbm", regime)

    drug_ids = fm.meta[S.DRUG_ID].to_numpy()

    for fold, (tr, te) in enumerate(gkf.split(fm.X, fm.y, groups=groups)):
        X_tr, X_te = fm.X[tr], fm.X[te]
        y_tr, y_te = fm.y[tr], fm.y[te]

        results["global_mean"].add(evaluate(y_te, _global_mean_pred(y_tr, len(te))))
        results["per_drug_mean"].add(
            evaluate(y_te, _per_drug_mean_pred(y_tr, drug_ids[tr], drug_ids[te]))
        )

        ridge = Ridge(alpha=10.0, random_state=seed)
        ridge.fit(X_tr, y_tr)
        results["ridge"].add(evaluate(y_te, ridge.predict(X_te)))

        if run_gbm:
            gbm = GBMRegressor(random_state=seed).fit(X_tr, y_tr)
            results["gbm"].add(evaluate(y_te, gbm.predict(X_te)))

        logger.info("[%s] fold %d/%d done", regime, fold + 1, n_splits)

    return list(results.values())


def per_drug_correlation(
    fm: FeatureMatrix, groups_cellline: np.ndarray, seed: int
) -> pd.DataFrame:
    """Train once (cell-line holdout) and report Pearson r per drug on test."""
    gkf = GroupKFold(n_splits=5)
    tr, te = next(gkf.split(fm.X, fm.y, groups=groups_cellline))
    gbm = GBMRegressor(random_state=seed).fit(fm.X[tr], fm.y[tr])
    pred = gbm.predict(fm.X[te])

    df = fm.meta.iloc[te].copy()
    df["_y"] = fm.y[te]
    df["_pred"] = pred
    rows = []
    for drug_id, g in df.groupby(S.DRUG_ID):
        if len(g) >= 10 and g["_y"].std() > 0 and g["_pred"].std() > 0:
            r = float(np.corrcoef(g["_y"], g["_pred"])[0, 1])
            rows.append(
                {
                    S.DRUG_ID: int(drug_id),
                    S.DRUG_NAME: g[S.DRUG_NAME].iloc[0],
                    "n": int(len(g)),
                    "pearson": r,
                }
            )
    return pd.DataFrame(rows).sort_values("pearson", ascending=False).reset_index(drop=True)


def run_evaluation(
    n_splits: int = 5,
    seed: int | None = None,
    run_gbm: bool = True,
    max_rows: int | None = None,
) -> dict:
    """Full evaluation; returns a JSON-serialisable report dict.

    ``max_rows`` optionally subsamples the (cell-line, drug) pairs to keep CV
    tractable on very large matrices.
    """
    settings = get_settings()
    seed = seed if seed is not None else settings.random_seed

    data = prepare()
    reducer = ExpressionReducer.fit(data.expression, settings.pca_components, seed)
    pca_all = reducer.transform(data.expression)
    fp = compute_fingerprints(data.drugs)
    fm = build_feature_matrix(data.response, pca_all, fp)

    if max_rows is not None and len(fm.y) > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(fm.y), size=max_rows, replace=False)
        fm = FeatureMatrix(
            X=fm.X[idx],
            y=fm.y[idx],
            feature_names=fm.feature_names,
            groups=fm.groups[idx],
            meta=fm.meta.iloc[idx].reset_index(drop=True),
            pca_columns=fm.pca_columns,
            fp_columns=fm.fp_columns,
        )
        logger.info("Subsampled to %d rows for evaluation", len(fm.y))

    cellline_groups = fm.groups
    drug_groups = fm.meta[S.DRUG_ID].to_numpy()

    logger.info("=== CV: leave-cell-lines-out ===")
    cl_results = _cv_regime(fm, cellline_groups, "leave_cell_lines_out", n_splits, seed, run_gbm)
    logger.info("=== CV: leave-drugs-out ===")
    dr_results = _cv_regime(fm, drug_groups, "leave_drugs_out", n_splits, seed, run_gbm)

    logger.info("=== Per-drug correlation ===")
    per_drug = per_drug_correlation(fm, cellline_groups, seed)

    report = {
        "n_samples": int(len(fm.y)),
        "n_features": len(fm.feature_names),
        "n_cell_lines": int(len(np.unique(cellline_groups))),
        "n_drugs": int(len(np.unique(drug_groups))),
        "cv_results": [r.summary() for r in cl_results + dr_results],
        "per_drug_correlation": {
            "median": float(per_drug["pearson"].median()) if len(per_drug) else None,
            "mean": float(per_drug["pearson"].mean()) if len(per_drug) else None,
            "n_drugs_scored": int(len(per_drug)),
            "best": per_drug.head(10).to_dict(orient="records"),
            "worst": per_drug.tail(10).to_dict(orient="records"),
        },
    }

    out_path = settings.artifacts_path / "evaluation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)
    per_drug.to_csv(settings.artifacts_path / "per_drug_correlation.csv", index=False)
    logger.info("Evaluation report -> %s", out_path)
    return report


if __name__ == "__main__":  # pragma: no cover
    run_evaluation()
