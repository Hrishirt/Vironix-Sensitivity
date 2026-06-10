# Drug Sensitivity Prediction Pipeline

An end-to-end AI pipeline that predicts how sensitive a cancer cell line is to a
drug (ln IC50), classifies it **sensitive / resistant**, explains *which genes
and drug substructures drove the prediction* with SHAP, and writes a
plain-English rationale with an LLM.

Built on **GDSC2** drug-response data + **RMA-normalised gene expression**, with
**RDKit** Morgan fingerprints for chemistry, **PCA** for gene compression,
**Gradient Boosting** + a **PyTorch MLP** for prediction, **SHAP** for
explainability, **LangChain** for natural-language summaries, **FastAPI** for
serving, and **PostgreSQL** for an audit log — all runnable via **Docker**.

---

## Architecture

```
                ┌──────────────────────────────────────────────────────────┐
   GDSC2 ─────► │ data/        download → loaders → SMILES (PubChem)        │
   expression ► │ features/    Morgan FP (RDKit) + PCA(genes→256)           │
                │ pipeline/    merge → split by cell line → train → eval    │
                └───────────────┬──────────────────────────────────────────┘
                                │ artifacts/ (reducer, gbm, mlp, manifest…)
                                ▼
   request ──► FastAPI /predict ──► InferenceService
                                      ├─ predict ln(IC50)  (GBM | MLP)
                                      ├─ classify sensitive/resistant
                                      ├─ SHAP top genes + drug features
                                      └─ LangChain plain-English summary
                                      └─ log → PostgreSQL
```

### Feature design
- **Genes**: ~17k RMA-normalised genes → `StandardScaler` → **PCA → 256 components**
  (fit on **training cell lines only** to avoid leakage).
- **Drug**: **Morgan fingerprint** (radius 2, 2048 bits) from the drug SMILES.
- **Input** = `[256 PCA gene features | 2048 fingerprint bits]` = 2304 features.
- **Target** = `ln(IC50)`.

### Leakage control
Train/test split is **by cell line** (held-out cell lines), and PCA is fit only
on training cell lines — so evaluation reflects generalisation to unseen tumors.

---

## Project layout

```
src/drug_pipeline/
  config.py            # pydantic-settings config (.env)
  logging_conf.py
  data/                # download, loaders, PubChem SMILES, synthetic fallback, schema
  features/            # fingerprints (RDKit), expression PCA, feature assembly
  models/              # gbm (HistGradientBoosting), mlp (PyTorch), metrics
  explain/             # SHAP + PCA→gene back-projection
  db/                  # SQLAlchemy models, session, repository
  pipeline/            # prepare, train orchestration, artifact paths/manifest
  llm/                 # LangChain summarizer (+ offline template fallback)
  api/                 # FastAPI app, schemas, inference service
scripts/               # download_data.py, train.py, predict.py
tests/                 # unit + end-to-end integration tests
Dockerfile  docker-compose.yml  Makefile  requirements.txt
```

---

## Quickstart

### 1. Install

```bash
make install              # creates .venv and installs requirements
cp .env.example .env      # then edit as needed
```

> Requires Python 3.10+. RDKit, PyTorch, SHAP and LangChain are installed from
> PyPI wheels.

### 2A. Run offline with synthetic data (no downloads, fastest path)

The pipeline ships with a synthetic data generator that mirrors the GDSC schema
and contains **real chemistry** (genuine oncology-drug SMILES) plus latent
biological signal, so everything runs end-to-end without network access.

```bash
make train-synth          # trains GBM + MLP on synthetic data, writes artifacts/
make predict              # example single prediction
make api                  # serve on http://localhost:8000  (docs at /docs)
```

### 2B. Run on real GDSC data

```bash
make download             # GDSC2 response + compounds (auto)
make train                # resolves SMILES via PubChem, trains, evaluates
make api
```

Data sources (from <https://www.cancerrxgene.org/downloads/bulk_download>):
- **GDSC2 fitted dose-response** (ln IC50 per cell-line × drug) — auto-downloaded
- **Screened-compounds list** (drug name + target + pathway) — auto-downloaded;
  SMILES are resolved by **PubChem name lookup** (the 8.x file has no PubChem column)
- **Gene expression** — RMA-normalised basal expression (~17.7k genes). The
  historical public URL has been retired upstream, so download
  `Cell_line_RMA_proc_basalExp.txt` manually (Cell Model Passports / ArrayExpress
  **E-MTAB-3610**) and drop it into `data/raw/`. The pipeline detects and uses it.

#### Real-data results (held-out by cell line)

| Model | Pearson r | RMSE | R² |
|---|---|---|---|
| Gradient Boosting | 0.883 | 1.35 | 0.78 |
| PyTorch MLP | 0.888 | 1.34 | 0.78 |

200,070 screens · 244 drugs · 941 cell lines · 2,304 features. See
`artifacts/EVALUATION_REPORT.md` for the full cross-validated benchmark.

---

## Web UI

A **React studio dashboard** (Vironix Sensitivity) is served at the root URL
(`http://localhost:8000/`) once the API is running. It loads cell lines and drug
presets from the API, runs live inference on `/predict`, and displays IC50,
sensitive/resistant classification, SHAP gene & structure driver bars, pathway
chips, and the LLM rationale. No separate `npm build` step — React + Tailwind via
CDN, sources in `src/drug_pipeline/api/static/studio/`.

## API

Start it with `make api` (or Docker, below), then open **`/`** for the web UI or
**`/docs`** for the interactive Swagger UI.

### `POST /predict`

```bash
curl -s http://localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "cell_line": "MCF7",
  "smiles": "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
  "model": "gbm",
  "drug_name": "Erlotinib"
}' | jq
```

Response (abridged):

```json
{
  "cell_line": "MCF7",
  "drug_name": "Erlotinib",
  "model": "gbm",
  "predicted_ln_ic50": 2.41,
  "predicted_ic50_um": 11.1,
  "sensitivity": "resistant",
  "threshold_ln_ic50": 2.10,
  "top_genes": [{"name": "EGFR", "value": null, "shap": -0.31}, ...],
  "top_drug_features": [{"name": "fp__1024", "value": 1.0, "shap": -0.12}, ...],
  "summary": "The model predicts that MCF7 is likely resistant to Erlotinib ..."
}
```

Other endpoints: `GET /health`, `GET /cell-lines`, `GET /drugs`.

### Sensitivity classification
A prediction is **sensitive** when `ln(IC50) < threshold`, else **resistant**.
The threshold defaults to the **median training ln(IC50)** and can be overridden
with `SENSITIVITY_LNIC50_THRESHOLD` in `.env`.

### LLM summary
If `OPENAI_API_KEY` is set, the summary is generated by a LangChain
`ChatOpenAI` model (`LLM_MODEL`, default `gpt-4o-mini`). Otherwise a
deterministic template summary is returned, so the API works fully offline.

---

## Docker

```bash
# Build images
docker compose build

# Train inside the container (writes to ./artifacts, seeds Postgres)
docker compose --profile train run --rm train

# Start Postgres + API
docker compose up
```

`docker-compose.yml` brings up:
- **db** — PostgreSQL 16 (audit log of every prediction)
- **train** — one-shot training job (profile `train`)
- **api** — FastAPI service on port 8000

Set `USE_SYNTHETIC_DATA=true` in `.env` to train without real downloads.

---

## PostgreSQL

Three tables (created automatically on startup / training):
- `cell_lines` — `cosmic_id`, `name`, `tissue`
- `drugs` — `drug_id`, `name`, `smiles`, `pubchem_id`
- `predictions` — full audit log: inputs, predicted ln/μM IC50, classification,
  top SHAP features (JSON), and the LLM summary

The database is **optional**: if it is unreachable, the API still serves
predictions and simply skips logging.

---

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `PCA_COMPONENTS` | 256 | Gene PCA dimensionality |
| `MORGAN_RADIUS` / `MORGAN_NBITS` | 2 / 2048 | Fingerprint params |
| `SENSITIVITY_LNIC50_THRESHOLD` | median | Sensitive/resistant cutoff |
| `USE_SYNTHETIC_DATA` | false | Use synthetic data instead of GDSC |
| `OPENAI_API_KEY` | – | Enables LangChain LLM summaries |
| `LLM_MODEL` / `LLM_TEMPERATURE` | gpt-4o-mini / 0.2 | LLM settings |
| `DATABASE_URL` / `POSTGRES_*` | – | Postgres connection |
| `RANDOM_SEED` | 42 | Reproducibility |

---

## Testing

```bash
make test
```

Covers fingerprint generation, PCA + feature assembly, metrics, and a full
**train → serve → predict** integration test (on synthetic data, no network).

---

## Evaluation (research-grade)

```bash
make evaluate     # cross-validated benchmark + drug-holdout + target recovery
```

This produces `artifacts/EVALUATION_REPORT.md` covering:

1. **Held-out performance** (single split, by cell line) for GBM and MLP.
2. **Cross-validated benchmark vs. baselines** (`global_mean`, `per_drug_mean`,
   Ridge, GBM) under two regimes:
   - *leave-cell-lines-out* — predict for unseen tumours
   - *leave-drugs-out* — predict for unseen compounds (much harder)
3. **Per-drug correlation** — the within-drug, across-cell-line signal (the honest
   metric; the global Pearson is inflated by drug-level potency differences).
4. **Biological validation** — do SHAP gene drivers recover *known drug targets*?

On real GDSC2, leave-cell-lines-out GBM reaches **Pearson 0.88 / R² 0.78**,
beating a strong per-drug-mean baseline (0.85), and the model places canonical
targets in the extreme top percentiles of ~17k genes — e.g. **BCL2** for
venetoclax/navitoclax, **BTK** for ibrutinib, **MET** for foretinib — evidence it
has learned real pharmacology rather than noise.

---

## Disclaimer

This is a **research / engineering demonstration**, not a medical device. The
gene and drug "drivers" reflect the model's learned statistical associations,
not established clinical evidence. Do not use for clinical decision-making.
